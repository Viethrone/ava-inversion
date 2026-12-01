# -*- coding: utf-8 -*-
"""v2 训练器：铺在 ``inverse.base.TrainableMethod`` 上的自定义训练循环。

与主干 ``geovbmile/train.py`` 的差别（默认关，全部由 cfg 控制）
---------------------------------------------------------------
1. **门控温度退火**：模型自带 ``set_temperature``，主干训练循环从未调用它，
   温度一直停在 ``initial_temperature=1.0``。``anneal_temperature=True``
   时按余弦退火到 ``final_temperature``（默认 0.1），让门控随时间锐化。
2. **地震项权重预热**：``seismic_warmup>0`` 时前若干轮把 ``seismic_weight``
   从 0 线性升到目标值。早期井位项还没把参数拉到合理区间，一上来就加物理
   约束会把网络推向"正演自洽但偏离井"的解——主干实测 R^2 掉到 0.758 的
   机制之一。
3. **验证只用井位项**：验证集衡量的是"标签拟合"，若把地震项也算进去，
   验证曲线会奖励正演自洽而与泛化无关。基线口径下两者等价（地震项本来就关）。
4. **噪声参数随权重落盘**：``<权重>.calib.json`` 记 ``well_var`` /
   ``seismic_var``。评估端要用它才能把 σ 换算成预测分布口径，主干丢了这份信息。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from inverse.base import TrainableMethod
from inverse.geo_prior import (EXPERT_WEIGHT, GATE_WEIGHT, KL_THETA_WEIGHT,
                               KL_Z_WEIGHT, PRIOR_MODE, load_gmm_prior,
                               responsibility, summarize)

from .loss import ELBOLossV2
from .model import build_model


class V2Trainer(TrainableMethod):
    """Geo-VBMILE v2 训练器。"""

    name = "Geo-VBMILE-v2"
    provides_uq = True
    provides_moe = True
    supports_resume = False

    def __init__(self, cfg: dict | None = None, device: str = "cuda"):
        super().__init__(cfg=cfg, device=device)
        c = self.cfg
        self.gate_weight = float(c.get("gate_weight", GATE_WEIGHT))
        self.expert_weight = float(c.get("expert_weight", EXPERT_WEIGHT))
        self.criterion = ELBOLossV2(
            gate_weight=self.gate_weight,
            expert_weight=self.expert_weight,
            kl_z_weight=float(c.get("kl_z_weight", KL_Z_WEIGHT)),
            kl_theta_weight=float(c.get("kl_theta_weight", KL_THETA_WEIGHT)),
            seismic_weight=float(c.get("seismic_weight", 0.0)),
            noise_mode=c.get("noise_mode", "learned"),
            seismic_obs_noise_init=float(c.get("seismic_obs_noise_init", 0.1)),
            well_obs_noise_init=float(c.get("well_obs_noise_init", 0.1)),
            clip_diff=float(c.get("clip_diff", 10.0)),
            seismic_noise=c.get("seismic_noise", "scalar"),
            seismic_likelihood=c.get("seismic_likelihood", "gauss"),
            seismic_nu=float(c.get("seismic_nu", 5.0)),
            well_likelihood=c.get("well_likelihood", "gauss"),
            well_nu=float(c.get("well_nu", 5.0)),
        ).to(device)

        self._forward_op = None
        self._angles = tuple(c.get("angles", (5, 10, 15, 20, 25, 30)))
        self._f0 = float(c.get("f0", 20.0))
        self._gmm = None
        self._last_seen = {}          # 最后一个 batch 的分项损失，供日志用

    # ------------------------------------------------------------ 模型
    def build_model(self):
        kwargs = dict(self.cfg.get("arch", {}))
        mode = kwargs.pop("prior", PRIOR_MODE)
        if mode == "gmm":
            num = kwargs.get("num_experts", 3)
            exp = self.cfg.get("exp", "exp_s30")
            means, covs, w = load_gmm_prior(exp, num)
            # 先验形式：full（默认，携带 vp–vs–rho 相关性）或 diag（丢掉相关）
            prior_form = str(self.cfg.get("prior_form", "full"))
            if prior_form == "diag":
                model_covs = covs.diagonal(dim1=-2, dim2=-1).contiguous()   # (K,3)
            elif prior_form == "full":
                model_covs = covs
            else:
                raise ValueError(f"prior_form 只能是 full/diag，收到 {prior_form!r}")
            kwargs.update(prior_means=means, prior_vars=model_covs)
            # 组分责任度（门控监督）必须用**全协方差**：r_k ∝ w_k·N(y;m_k,Σ_k)，
            # 退化成一维方差会在求逆时直接报错。
            self._gmm = (means, covs, w)
            if not getattr(self, "_prior_printed", False):
                print(f"  先验（井位 GMM {prior_form}）: {summarize(exp, num)}")
                self._prior_printed = True
        return build_model(**kwargs)

    # ------------------------------------------------------------ 优化器
    def build_optimizer(self, model):
        params = list(model.parameters()) + list(self.criterion.parameters())
        return torch.optim.Adam(
            params,
            lr=float(self.cfg.get("lr", 1e-4)),
            weight_decay=float(self.cfg.get("weight_decay", 1e-5)))

    # ------------------------------------------------------------ 正演闭环
    def _get_forward_op(self, n_angles: int):
        from forward import build_forward
        if (self._forward_op is not None
                and len(self._forward_op.angles) == n_angles):
            return self._forward_op
        angles = self._angles
        if len(angles) != n_angles:
            angles = tuple(np.linspace(5.0, 30.0, n_angles))
        self._forward_op = build_forward("aki", angles=angles, f0=self._f0)
        core = getattr(self._forward_op, "core", None)
        if core is not None and hasattr(core, "to"):
            core.to(self.device)
        return self._forward_op

    def _seismic_pair(self, model_output: dict, batch, stats: dict):
        """把参数正演成**归一化域**道集，返回 ``(syn_norm, seismic)``。"""
        from inverse.forward_norm import NormalizedForward

        x = batch[0]
        n_seis = 6
        seismic = x[:, :n_seis]
        n_ang = seismic.shape[1]

        use_sample = self.cfg.get("seismic_theta", "mean") == "sample"
        theta = (model_output.get("theta_sample") if use_sample
                 else model_output["final_pred"][:, :3])
        if theta is None:
            return None, seismic

        fwd = self._get_forward_op(n_ang)
        nfwd = NormalizedForward(fwd, stats)
        return nfwd(theta), seismic

    # ------------------------------------------------------------ 损失
    def compute_loss(self, pred, target, batch=None, stats=None, mask=None,
                     seismic_weight=None, **kwargs):
        syn = seismic = None
        if (batch is not None and stats is not None
                and self.criterion.uses_seismic):
            syn, seismic = self._seismic_pair(pred, batch, stats)

        gate_target = None
        if self._gmm is not None and self.gate_weight + self.expert_weight > 0:
            gate_target = responsibility(target, *self._gmm)

        loss, parts = self.criterion(
            pred, target, syn_norm=syn, seismic=seismic, mask=mask,
            gate_target=gate_target, seismic_weight=seismic_weight)
        self._last_seen = parts
        return loss, parts

    # ------------------------------------------------------------ 训练
    def _seismic_weight_at(self, epoch: int) -> float:
        """当前轮的地震项权重（预热：0 -> 目标值，线性）。"""
        target = float(self.cfg.get("seismic_weight", 0.0))
        warm = int(self.cfg.get("seismic_warmup", 0) or 0)
        if target <= 0.0:
            return 0.0
        if warm <= 0:
            return target
        return target * min(1.0, float(epoch + 1) / float(warm))

    def _val_loss(self, model, loader) -> float:
        """验证损失：只用井位项（见模块文档第 3 条）。"""
        model.eval()
        total, n = 0.0, 0
        with torch.no_grad():
            for batch in loader:
                x = batch[0].to(self.device)
                y = batch[1].to(self.device)
                mask = batch[2].to(self.device) if len(batch) > 2 else None
                pred = model(x)
                loss, _ = self.compute_loss(pred, y, mask=mask,
                                            seismic_weight=0.0)
                total += float(loss)
                n += 1
        model.train()
        return total / max(n, 1)

    def fit(self, train_loader, val_loader=None, epochs: int | None = None,
            out_path=None):
        from inverse.dataset import load_stats

        epochs = epochs or int(self.cfg.get("epochs", 100))
        need_stats = float(self.cfg.get("seismic_weight", 0.0)) > 0.0
        stats = self.cfg.get("stats") or (load_stats(self.cfg.get("exp", "exp_s30"))
                                          if need_stats else None)
        model = self.build_model().to(self.device)
        opt = self.build_optimizer(model)
        sched = self.build_scheduler(opt)
        anneal = bool(self.cfg.get("anneal_temperature", False))
        hflip = float(self.cfg.get("hflip", 0.0))
        from .model import VAR_CLAMP_MIN
        clamp_end = float(self.cfg.get("arch", {}).get("var_clamp_min", VAR_CLAMP_MIN))
        clamp_anneal_epochs = int(self.cfg.get("clamp_anneal_epochs", 0))
        clamp_start = float(self.cfg.get("clamp_start", -3.0))
        vflip = float(self.cfg.get("vflip", 0.0))
        noise_aug = float(self.cfg.get("noise_aug", 0.0))
        best = float("inf")

        if anneal:
            print(f"  门控温度退火：{model.inner.initial_temperature} -> "
                  f"{model.inner.final_temperature}（余弦）")
        if need_stats:
            print(f"  物理闭环：weight={self.cfg.get('seismic_weight')}"
                  f" 预热={self.cfg.get('seismic_warmup', 0)} 轮"
                  f" 似然={self.cfg.get('seismic_likelihood')}"
                  f" 噪声={self.cfg.get('seismic_noise')}"
                  f" 正演={self.cfg.get('seismic_theta')}")

        for ep in range(epochs):
            model.train()
            # σ 下界课程：先用窄界保住 μ 的收敛，再逐步放宽让 σ 真正由似然决定。
            # 直接放宽会让 σ 早期塌缩、NLL 爆掉，进而把 μ 带偏（实测 R2 -0.012/-0.041）。
            if clamp_anneal_epochs > 0:
                _ep = max(0, ep - int(self.cfg.get("clamp_delay", 0)))
                frac = min(1.0, float(_ep + 1) / float(clamp_anneal_epochs))
                lo = clamp_start + (clamp_end - clamp_start) * frac
                for m in model.modules():
                    if hasattr(m, "var_clamp_min"):
                        m.var_clamp_min = float(lo)
            if anneal:
                # 模型是 WidthSafeGeoVBMILE 包装，退火方法在内层 GeoVBMILE 上
                model.inner.set_temperature(ep, epochs)
            w_seis = self._seismic_weight_at(ep)
            total, n = 0.0, 0
            for batch in train_loader:
                x = batch[0].to(self.device)
                y = batch[1].to(self.device)
                mask = batch[2].to(self.device) if len(batch) > 2 else None

                opt.zero_grad()
                # 横向翻转增强（opt-in）：训练样本只有 12 个窗口，翻转让网络
                # 见到"镜像的同一道"，是唯一不引入新物理假设的免费扩样。
                # 窗口以中心道为中心，翻转后中心道仍在中心，mask 无需改。
                if hflip > 0 and torch.rand(1).item() < hflip:
                    x = torch.flip(x, dims=[-1])
                    y = torch.flip(y, dims=[-1])
                # 纵向（深度向）翻转：**对照组**。物理上深度方向是有序的（上覆/下伏），
                # 所以这条增强不应对精度有帮助。若 hflip 与 vflip 效果相同，说明
                # hflip 的收益只是"样本翻倍"的通用正则化，而不是"上下文方向不变性"。
                if vflip > 0 and torch.rand(1).item() < vflip:
                    x = torch.flip(x, dims=[-2])
                    y = torch.flip(y, dims=[-2])
                # 观测噪声增强（opt-in）：只给 6 个角度道集加噪，低频先验保持干净。
                # 数据本身是精确 Zoeppritz 正演、无噪声，网络因此在"无噪"输入上过拟合；
                # 加噪等价于教网络对 5%-10% 的观测扰动不敏感。
                if noise_aug > 0:
                    x = x.clone()
                    x[:, :6] = x[:, :6] + noise_aug * torch.randn_like(x[:, :6])
                pred = model(x)
                loss, _ = self.compute_loss(pred, y, mask=mask, batch=(x, y),
                                            stats=stats, seismic_weight=w_seis)
                loss.backward()
                opt.step()
                total += float(loss)
                n += 1

            avg = total / max(n, 1)
            if not np.isfinite(avg):
                print(f"  [停止] 第 {ep + 1} 轮训练损失 = {avg}（发散），保留 best")
                break

            if val_loader is not None:
                v = self._val_loss(model, val_loader)
                if not np.isfinite(v):
                    print(f"  [停止] 第 {ep + 1} 轮验证损失 = {v}（发散），保留 best")
                    break
                if v < best and out_path:
                    best = v
                    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
                    torch.save(model.state_dict(), out_path)

            if sched:
                sched.step()

            if (ep + 1) % 50 == 0 or ep == 0:
                p = self._last_seen
                print(f"  epoch {ep + 1}/{epochs}  loss={avg:.4f}"
                      f"  well={float(p.get('nll_well', float('nan'))):.4f}"
                      f"  seis={float(p.get('seismic_nll', 0.0)):.4f}"
                      f"  ce={float(p.get('gate_ce', 0.0)):.4f}"
                      f"  klz={float(p.get('kl_z', 0.0)):.4f}"
                      f"  klt={float(p.get('kl_theta', 0.0)):.4f}"
                      f"  w_seis={w_seis:.3f}")

        if out_path:
            self.save_calibration(out_path)
        return Path(out_path) if out_path else None

    # ------------------------------------------------------------ 落盘
    def save_calibration(self, out_path) -> Path:
        """把可学习噪声与版本信息写到 ``<权重>.calib.json``。"""
        import json

        p = Path(str(out_path) + ".calib.json")
        payload = {
            "variant": self.cfg.get("variant"),
            "method": self.name,
            "exp": self.cfg.get("exp"),
            "epochs": self.cfg.get("epochs"),
            "noise": self.criterion.noise_state(),
            # 评估端要按同一个似然口径把尺度换成标准差（t 分布要乘 sqrt(nu/(nu-2))）
            "well_likelihood": self.criterion.well_likelihood,
            "well_nu": self.criterion.well_nu,
            "seismic": {
                "weight": float(self.cfg.get("seismic_weight", 0.0)),
                "likelihood": self.cfg.get("seismic_likelihood"),
                "noise": self.cfg.get("seismic_noise"),
                "theta": self.cfg.get("seismic_theta"),
                "warmup": self.cfg.get("seismic_warmup", 0),
            },
            "cfg": {k: v for k, v in self.cfg.items() if k != "stats"},
        }
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                     encoding="utf-8")
        return p


Adapter = V2Trainer

__all__ = ["V2Trainer"]
