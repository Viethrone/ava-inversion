# -*- coding: utf-8 -*-
"""Evidential —— 训练模式。

网络 + 损失函数 + 优化器。仅训练期使用，产出权重后交
:class:`~.evaluator.EvidentialEvaluator` 做评估。

损失
----
NIG 分布的负对数似然，加一项证据正则（Amini 等的做法），只在训练道计算：

```text
Ω   = 2β(1 + ν)
NLL = 0.5·log(π/ν) − α·log Ω + (α + 0.5)·log((y − μ)²·ν + Ω)
      + lgamma(α) − lgamma(α + 0.5)
reg = |y − μ| · (2ν + α)
loss = Σ[(NLL + λ·reg) · mask] / Σ(mask)
```

正则项的作用是在残差大时**抑制证据**（ν、α 一起被压小），避免模型"既错得
离谱又非常自信"——只用 NLL 时这一组合反而可能降低损失。

与其他方法一样用加权平均而非乘零后整体平均：NLL 含与 y 无关的常量项，
按全图平均会摊薄梯度。

优化器
------
AdamW，lr ``1e-3``，weight_decay ``1e-5``。
"""
from __future__ import annotations

import torch

from ...base import TrainableMethod
from .model import PARAM_CHANNELS, build_model

LR = 1e-3
WEIGHT_DECAY = 1e-5
OPTIMIZER = "AdamW"
LAMBDA_EVIDENCE = 0.05      # 证据正则权重
LOG_PI = 1.1447298858494002  # log(π)


class EvidentialTrainer(TrainableMethod):
    """证据回归的训练实现。"""

    name = "Evidential"
    provides_uq = True
    provides_moe = False

    def build_model(self):
        return build_model(**self.cfg.get("arch", {}))

    def build_optimizer(self, model):
        """AdamW，默认 lr 1e-3，可用 ``cfg`` 覆盖。"""
        lr = float(self.cfg.get("lr", LR))
        wd = float(self.cfg.get("weight_decay", WEIGHT_DECAY))
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)

    def compute_loss(self, pred: torch.Tensor, target: torch.Tensor,
                     mask: torch.Tensor | None = None, **kwargs):
        """NIG 负对数似然 + 证据正则，只在训练道位置计算。

        Parameters
        ----------
        pred : (N, 12, H, W)
            通道块依次为 ``μ, ν, α, β``，后三者已过激活保证为正。
        target : (N, 3, H, W)
            归一化真值。
        mask : (N, 1, H, W) | None
            训练道标记；为 ``None`` 时在全图上算。

        Returns
        -------
        (loss, parts)
            ``parts`` 供日志观察证据量是否塌缩。
        """
        mu = pred[:, :PARAM_CHANNELS]
        nu = pred[:, PARAM_CHANNELS:2 * PARAM_CHANNELS]
        alpha = pred[:, 2 * PARAM_CHANNELS:3 * PARAM_CHANNELS]
        beta = pred[:, 3 * PARAM_CHANNELS:]

        if target.shape != mu.shape:
            raise RuntimeError(
                f"Evidential 的均值通道与标签尺寸不一致: {tuple(mu.shape)} "
                f"vs {tuple(target.shape)}")

        err2 = (target - mu) ** 2
        omega = 2.0 * beta * (1.0 + nu)
        nll = (
            0.5 * (LOG_PI - torch.log(nu.clamp(min=1e-6)))
            - alpha * torch.log(omega.clamp(min=1e-6))
            + (alpha + 0.5) * torch.log((err2 * nu + omega).clamp(min=1e-6))
            + torch.lgamma(alpha)
            - torch.lgamma(alpha + 0.5)
        )

        lam = float(self.cfg.get("lambda_evidence", LAMBDA_EVIDENCE))
        # sqrt 在 0 处导数无穷，残差恰为 0 时会让反向传播出 NaN；
        # 加一个微小常数把它变成有界的光滑近似。
        reg = torch.sqrt(err2 + 1e-12) * (2.0 * nu + alpha)
        per_point = nll + lam * reg

        if mask is not None:
            denom = mask.sum().clamp(min=1.0) * PARAM_CHANNELS
            loss = (per_point * mask).sum() / denom
            masked = True
        else:
            loss = per_point.mean()
            masked = False

        return loss, {
            "nll": float(loss),
            "nu": float(nu.mean()),
            "alpha": float(alpha.mean()),
            "masked": masked,
        }


Adapter = EvidentialTrainer

__all__ = ["EvidentialTrainer", "Adapter", "LR", "WEIGHT_DECAY", "OPTIMIZER",
           "LAMBDA_EVIDENCE"]