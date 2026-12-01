# -*- coding: utf-8 -*-
"""Geo-MILE —— 训练模式。

网络 + 确定性回归损失 + 优化器。**仅训练期使用**，产出权重后交
:class:`~.evaluator.GeoMILEEvaluator` 做评估。

与 Geo-VBMILE 的差异
--------------------
网络结构完全相同，但损失不同：

| | Geo-MILE | Geo-VBMILE |
|---|---|---|
| 损失 | L1 + MSE（只用混合均值） | 负 ELBO（井似然 + 地震似然 + KL） |
| KL 项 | 无 | 有 |
| 地震似然 | 无 | 有（物理闭环） |
| 不确定性 | 无 | 有 |

因此两者的对比是干净的：同一网络，只换目标函数。
"""
from __future__ import annotations

from ...base import TrainableMethod
from ...geo_prior import (EXPERT_WEIGHT, GATE_WEIGHT, PRIOR_MODE,
                          load_gmm_prior, responsibility, summarize)
from .loss import GeoMILELoss
from .model import build_model

# ================================================================ 训练配方
# 与 Geo-VBMILE 严格对齐（见 geovbmile/train.py 的同名常量）：同一网络、同一配方，
# 只差目标函数。三者任一不同，"确定性 vs 变分"的对比就会混入别的变量。
#: 学习率（全项目统一值）
LR = 3e-4
#: 编码器基础宽度（与 Geo-VBMILE 一致，否则参数量不可比）
BASE_CHANNELS = 24
#: 横向翻转增强概率（纵向翻转实测有害，故两种方法都只用横向）
HFLIP = 0.5


class GeoMILETrainer(TrainableMethod):
    """Geo-MILE 的训练实现。"""

    name = "Geo-MILE"
    provides_uq = False
    provides_moe = True

    def __init__(self, cfg: dict | None = None, device: str = "cuda"):
        super().__init__(cfg=cfg, device=device)
        # 先验基线与 Geo-VBMILE 一致（inverse/geo_prior.py）：同一份
        # 井位 GMM 先验，同样用组分责任度监督门控，专家各管一块
        self.gate_weight = float(self.cfg.get("gate_weight", GATE_WEIGHT))
        self.expert_weight = float(self.cfg.get("expert_weight", EXPERT_WEIGHT))
        #: 横向翻转增强概率（0 = 关闭，用于消融）
        self.hflip = float(self.cfg.get("hflip", HFLIP))
        self.criterion = GeoMILELoss(
            beta=float(self.cfg.get("smooth_l1_beta", 0.1)),
            gate_weight=self.gate_weight,
            expert_weight=self.expert_weight,
        ).to(device)

    def build_model(self):
        """构建网络；先验默认取井位 GMM 的组分（与另两个 Geo 方法一致）。"""
        kwargs = dict(self.cfg.get("arch", {}))
        mode = kwargs.pop("prior", PRIOR_MODE)
        kwargs.setdefault("base_channels", BASE_CHANNELS)
        if mode == "gmm":
            num = kwargs.get("num_experts", 3)
            exp = self.cfg.get("exp", "exp_s30")
            means, covs, w_ = load_gmm_prior(exp, num)
            kwargs.update(prior_means=means, prior_vars=covs)
            self._gmm = (means, covs, w_)
            if not getattr(self, "_prior_printed", False):
                print(f"  先验（井位 GMM 全协方差）: {summarize(exp, num)}")
                self._prior_printed = True
        return build_model(**kwargs)

    def build_optimizer(self, model):
        """默认学习率取 :data:`LR`（3e-4），与 Geo-VBMILE 一致。"""
        import torch

        return torch.optim.Adam(
            model.parameters(),
            lr=float(self.cfg.get("lr", LR)),
            weight_decay=float(self.cfg.get("weight_decay", 1e-5)))

    def augment_batch(self, x, y):
        """横向翻转增强：与 Geo-VBMILE 同一实现、同一概率。

        窗口以中心道为中心，翻转后中心道仍在中心（窗宽 ``2r+1`` 恒为奇数），
        ``mask`` 与中心列标签都不变，只改上下文方向。
        """
        import torch

        if self.hflip > 0 and torch.rand(1).item() < self.hflip:
            x = torch.flip(x, dims=[-1])
            y = torch.flip(y, dims=[-1])
        return x, y

    def compute_loss(self, pred, target, mask=None, **kwargs):
        """Smooth L1（Huber）损失 + 先验基线的组分监督，只在井位计算。

        与其他确定性方法统一（``STANDARD.md`` §3.1）。模型 forward 返回字典，
        这里取混合后验均值 ``final_pred[:, :3]``；``mask`` 在训练道位置为 1、
        其余为 0。``gate_target`` 是 GMM 对井位真值的组分责任度。
        """
        gate_target = None
        gmm = getattr(self, "_gmm", None)
        if gmm is not None and (self.gate_weight + self.expert_weight) > 0:
            gate_target = responsibility(target, *gmm)
        return self.criterion(pred, target, mask=mask, gate_target=gate_target)


Adapter = GeoMILETrainer