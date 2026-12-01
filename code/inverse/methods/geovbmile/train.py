# -*- coding: utf-8 -*-
"""Geo-VBMILE —— 训练模式。

网络 + 负 ELBO + 优化器。**仅训练期使用**，产出权重后交
:class:`~.evaluator.GeoVBMILEEvaluator` 做评估。

损失
----
负 ELBO（``VBELBOCore``，来自 vbmile-open）：

    neg_elbo = nll_well + seismic_nll + λ_z·KL(z) + λ_θ·KL(θ)

其中 ``seismic_nll`` 需要把采样的参数正演回道集，因此本类持有可微
正演算子（``forward.AkiRichardsForward``）。这一步正是"物理闭环"。
"""
from __future__ import annotations


import numpy as np

import torch

from ...base import TrainableMethod
from ...geo_prior import (EXPERT_WEIGHT, GATE_WEIGHT, KL_THETA_WEIGHT,
                          KL_Z_WEIGHT, PRIOR_MODE, load_gmm_prior,
                          responsibility, summarize)
from .loss import VBELBOLoss
from .model import VAR_CLAMP_MIN, build_model

# ================================================================ 训练配方
# 三项取值都由 code/geovb2/ 的独立实验确定（每项在 3 个种子上单独验证），
# 详见 geovb2/EXPERIMENTS.md 的「增益来源链」与「回写记录」。
#: 学习率。全项目其余深度方法统一用 ``dl_defaults.DEFAULT_LR = 3e-4``，
#: 本方法此前是唯一用 1e-4 的；对齐后 R² +0.003（vp）、+0.006（rho）。
LR = 3e-4
#: 编码器基础宽度。16 -> 24 使 R² +0.0025；参数量约翻倍，训练耗时增加约 30%。
BASE_CHANNELS = 24
#: 横向翻转增强概率。窗口以中心道为中心，翻转只改上下文方向、不改中心道标签。
#: R² +0.004。对照实验：纵向翻转（物理上违反层序）R² −0.018，两者同开也低于基线，
#: 说明收益来自"横向上下文方向近似对称"这个先验，而非通用扩样。
HFLIP = 0.5

# ================================================================ σ 下界课程
# 上游把 logσ² 截断在 [-3, 3]，实测 83% 的像素正好贴在下界：σ 恒为 exp(-3)/2=0.223
# （vp 约 206 m/s），而且 clamp 在饱和区**梯度为零**——σ 头收不到梯度，σ 不是学出来的。
# 三种放宽方式实测（exp_s30，seed 0）：
#   全程线性（1000 轮）  R² 0.9803，1σ 0.816，CRPS 60.1
#   前 600 轮固定 + 后 400 轮放宽  R² 0.9836，1σ 0.829，CRPS 53.0  ← 采用
#   一开始就 -8           R² 0.9708，1σ 0.535，CRPS 76.1（σ 早期塌缩把 μ 带偏）
# 即：先用窄界把 μ 收敛到好解，最后 400 轮再放开让 σ 由似然决定。
CLAMP_START = -3.0
CLAMP_END = VAR_CLAMP_MIN          # = -8.0
CLAMP_DELAY = 600                  # 前 600 轮保持 CLAMP_START
CLAMP_ANNEAL_EPOCHS = 400          # 之后用 400 轮线性放宽到 CLAMP_END


class GeoVBMILETrainer(TrainableMethod):
    #: 覆写了 `fit`（自定义训练循环），不支持 --resume
    supports_resume = False
    """Geo-VBMILE 的训练实现。"""

    name = "Geo-VBMILE"
    provides_uq = True
    provides_moe = True

    def __init__(self, cfg: dict | None = None, device: str = "cuda"):
        super().__init__(cfg=cfg, device=device)
        # "专家 k ↔ GMM 组分 k" 的监督强度；置 0 即退回无监督门控
        self.gate_weight = float(self.cfg.get("gate_weight", GATE_WEIGHT))
        self.expert_weight = float(self.cfg.get("expert_weight", EXPERT_WEIGHT))
        #: 横向翻转增强概率（0 = 关闭，用于消融）
        self.hflip = float(self.cfg.get("hflip", HFLIP))
        self.criterion = VBELBOLoss(
            gate_weight=self.gate_weight,
            expert_weight=self.expert_weight,
            kl_z_weight=float(self.cfg.get("kl_z_weight", KL_Z_WEIGHT)),
            # KL(θ) 用 GMM 全协方差先验，强耦合（vp–rho 相关 0.89）。权重 1.0 会压过
            # 井位似然，把密度拽向先验均值——实测 rho 的 R² 从 0.943 掉到 0.853。
            kl_theta_weight=float(self.cfg.get("kl_theta_weight",
                                              KL_THETA_WEIGHT)),
            # 地震闭环默认关闭：其余方法都是纯井位监督（见 loss.py 的说明）。
            seismic_weight=float(self.cfg.get("seismic_weight", 0.0)),
            noise_mode=self.cfg.get("noise_mode", "learned"),
            # 噪声初值必须显式给出：损失类自带的默认值来自上游单道配方
            # （地震 1.0），而本数据归一化后残差尺度约 0.1，用 1.0 会让地震
            # 项几乎不起约束作用。
            seismic_obs_noise_init=float(
                self.cfg.get("seismic_obs_noise_init", 0.1)),
            well_obs_noise_init=float(
                self.cfg.get("well_obs_noise_init", 0.1)),
        ).to(device)

        # 可微正演算子，用于地震似然项（物理闭环）。
        # 角度数必须与观测道集一致，延迟到首次前向时按数据推断。
        self._forward_op = None
        self._angles = tuple(
            self.cfg.get("angles", (5, 10, 15, 20, 25, 30)))
        self._f0 = float(self.cfg.get("f0", 20.0))

    def _get_forward_op(self, n_angles: int):
        """按观测角度数构造（或复用）可微正演算子。"""
        from forward import build_forward
        if (self._forward_op is not None
                and len(self._forward_op.angles) == n_angles):
            return self._forward_op

        angles = self._angles
        if len(angles) != n_angles:
            # 配置角度数与数据不符时，退化为等间隔角度（仅保证维度可用）
            angles = tuple(np.linspace(5.0, 30.0, n_angles))
        self._forward_op = build_forward("aki", angles=angles, f0=self._f0)
        # 正演核内部的子波等缓冲默认建在 CPU；不搬设备会与 GPU 上的张量
        # 混算出 "found at least two devices"。
        core = getattr(self._forward_op, "core", None)
        if core is not None and hasattr(core, "to"):
            core.to(self.device)
        return self._forward_op

    def build_model(self):
        """构建网络；默认用井位 GMM 的组分作逐专家先验。

        ``arch.prior`` 可设 ``"zero"`` 做「无地质先验」的消融。先验写在 buffer 里，
        随权重一起存盘，因此评估端不需要读 npz。
        """
        kwargs = dict(self.cfg.get("arch", {}))
        mode = kwargs.pop("prior", PRIOR_MODE)
        # 编码器宽度：默认取本方法实测的 BASE_CHANNELS（见文件头的配方说明）；
        # cfg.arch.base_channels 仍可显式覆盖（消融用）。
        kwargs.setdefault("base_channels", BASE_CHANNELS)
        if mode == "gmm":
            # 与 Geo-MILE 共用同一份 npz、同一套读取与正定保护
            num = kwargs.get("num_experts", 3)
            exp = self.cfg.get("exp", "exp_s30")
            means, covs, w_ = load_gmm_prior(exp, num)
            kwargs.update(prior_means=means, prior_vars=covs)
            self._gmm = (means, covs, w_)
            if not getattr(self, "_prior_printed", False):
                print(f"  先验（井位 GMM 全协方差）: {summarize(exp, num)}")
                self._prior_printed = True
        return build_model(**kwargs)

    # ------------------------------------------------------------ 优化器
    def build_optimizer(self, model):
        """网络与损失中的可学习噪声参数一起优化。"""
        params = list(model.parameters()) + list(self.criterion.parameters())
        lr = float(self.cfg.get("lr", LR))
        wd = float(self.cfg.get("weight_decay", 1e-5))
        return torch.optim.Adam(params, lr=lr, weight_decay=wd)

    # ------------------------------------------------------------ 损失
    def _seismic_pair(self, model_output: dict, batch, stats: dict):
        """把网络输出正演成**归一化域**道集，返回 (syn_norm, seismic)。

        入口与出口都在归一化域，与网络输出/标签可直接比较；中间的正演
        在物理量纲下进行（Aki--Richards 需要正的物理量）。

        Parameters
        ----------
        model_output : dict
            模型 forward 的输出。
        batch : tuple
            `(x, y)`；`x` 前 6 通道是归一化道集。
        stats : dict
            归一化统计量。
        """
        from ...forward_norm import NormalizedForward

        x = batch[0]
        n_seis = 6
        seismic = x[:, :n_seis]                       # (B, A, H, W) 归一化
        n_ang = seismic.shape[1]

        if model_output.get("theta_sample") is None:
            return None, seismic

        mu = model_output["final_pred"][:, :3]         # 归一化真值
        fwd = self._get_forward_op(n_ang)

        # 网络输出是归一化真值而非残差，正演只需反归一化，不叠加低频
        # （低频已作为输入通道进入网络，见 STANDARD.md §2.2 / §5）。
        nfwd = NormalizedForward(fwd, stats)
        syn = nfwd(mu)                                # (B, A, H, W) 归一化
        return syn, seismic

    def compute_loss(self, pred, target, batch=None, stats=None, mask=None,
                     **kwargs):
        """计算负 ELBO。

        Parameters
        ----------
        pred : dict
            模型 forward 的输出字典。
        target : (B,3,H,W)
            归一化标签。
        batch : tuple, optional
            ``(x, y)``。仅在启用地震闭环时使用。
        mask : (B,1,H,W), optional
            井位标记。``STANDARD.md`` §3 要求只在井位算损失；这里必须往下传，
            否则井位项会在整个窗口上平均。
        """
        syn = seismic = None
        if self.criterion.uses_seismic and batch is not None and stats is not None:
            syn, seismic = self._seismic_pair(pred, batch, stats)

        gate_target = None
        if self._gmm is not None and self.gate_weight + self.expert_weight > 0:
            gate_target = self._responsibility(target)

        return self.criterion(pred, target, syn_norm=syn, seismic=seismic,
                              mask=mask, gate_target=gate_target)

    def _responsibility(self, target: torch.Tensor) -> torch.Tensor:
        """GMM 对每个采样点的后验责任度 ``r_k(x)``。

        实现放在 ``inverse/geo_prior.py`` 里与另两个 Geo 方法共用——三者必须
        用同一份组分归属，否则"专家 k 对应组分 k"的语义会各不相同。
        """
        return responsibility(target, *self._gmm)

    # ------------------------------------------------------------ 训练
    def fit(self, train_loader, val_loader=None, epochs: int | None = None,
            out_path=None):
        """训练循环，覆盖基类版本。

        与基类的唯一差别：把 ``batch`` 与归一化统计量一起交给
        :meth:`compute_loss`。地震似然项需要原始道集做正演，拿不到 ``batch``
        时该项会被**静默跳过**——那等于退化成纯监督训练，所以这里必须传。
        """
        from pathlib import Path

        from ...dataset import load_stats

        epochs = epochs or int(self.cfg.get("epochs", 100))
        stats = None
        if self.criterion.uses_seismic:
            stats = self.cfg.get("stats") or load_stats(
                self.cfg.get("exp", "exp_s30"))
        model = self.build_model().to(self.device)
        opt = self.build_optimizer(model)
        sched = self.build_scheduler(opt)
        best = float("inf")

        for ep in range(epochs):
            model.train()
            # σ 下界课程：前 CLAMP_DELAY 轮保持窄界，再用 CLAMP_ANNEAL_EPOCHS 轮放宽
            _ep = max(0, ep - CLAMP_DELAY)
            frac = min(1.0, float(_ep + 1) / max(CLAMP_ANNEAL_EPOCHS, 1))
            for mod in model.modules():
                if hasattr(mod, "var_clamp_min"):
                    mod.var_clamp_min = CLAMP_START + (CLAMP_END - CLAMP_START) * frac
            total = 0.0
            for batch in train_loader:
                x = batch[0].to(self.device)
                y = batch[1].to(self.device)
                mask = batch[2].to(self.device) if len(batch) > 2 else None

                opt.zero_grad()
                # 横向翻转增强：窗口以中心道为中心，翻转后中心道仍在中心，
                # mask 无需改动；标签取窗内中心列，翻转不改变标签值。
                if self.hflip > 0 and torch.rand(1).item() < self.hflip:
                    x = torch.flip(x, dims=[-1])
                    y = torch.flip(y, dims=[-1])
                pred = model(x)
                loss, _ = self.compute_loss(pred, y, mask=mask,
                                            batch=(x, y), stats=stats)
                loss.backward()
                opt.step()
                total += float(loss)

            if val_loader is not None:
                v = self.validate(model, val_loader)
                if v < best and out_path:
                    best = v
                    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
                    torch.save(model.state_dict(), out_path)

            if sched:
                sched.step()
            print(f"  epoch {ep + 1}/{epochs}  loss={total / max(len(train_loader), 1):.4f}")

        return Path(out_path) if out_path else None


Adapter = GeoVBMILETrainer