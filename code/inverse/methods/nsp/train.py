# -*- coding: utf-8 -*-
"""NSP —— 训练模式。

网络 + 损失函数 + 优化器。仅训练期使用，产出权重后交
:class:`~.evaluator.NSPEvaluator` 做评估。

损失
----
高斯负对数似然，只在训练道（井位）计算：

```text
nll = 0.5 · [ log σ² + (y − μ)² / σ² ]
loss = Σ(nll · mask) / Σ(mask)
```

用**加权平均**而不是像其他方法那样把非井位乘零后整体取平均——NLL 里含
`log σ²` 项，若也按全图平均，非井位处的 log 项会摊薄梯度、把 σ 往大推。

方差用对数方差输出（见 :mod:`.model`），`σ² = exp(logvar)`，训练时把
`logvar` 限制在 ``[-10, 10]`` 内，避免早期 σ² 爆掉或塌到 0。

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
LOGVAR_MIN, LOGVAR_MAX = -10.0, 10.0


class NSPTrainer(TrainableMethod):
    """无采样预测的训练实现。"""

    name = "NSP"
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
        """高斯负对数似然，只在训练道位置计算。

        Parameters
        ----------
        pred : (N, 6, H, W)
            前三个通道是均值，后三个是对数方差。
        target : (N, 3, H, W)
            归一化真值。
        mask : (N, 1, H, W) | None
            训练道标记；为 ``None`` 时在全图上算。

        Returns
        -------
        (loss, parts)
            ``parts`` 仅用于日志，含平均 σ 便于观察方差是否塌缩。
        """
        mu = pred[:, :PARAM_CHANNELS]
        logvar = pred[:, PARAM_CHANNELS:].clamp(LOGVAR_MIN, LOGVAR_MAX)

        if target.shape != mu.shape:
            raise RuntimeError(
                f"NSP 的均值通道与标签尺寸不一致: {tuple(mu.shape)} "
                f"vs {tuple(target.shape)}")

        inv_var = torch.exp(-logvar)
        nll = 0.5 * (logvar + (target - mu) ** 2 * inv_var)

        if mask is not None:
            denom = mask.sum().clamp(min=1.0) * PARAM_CHANNELS
            loss = (nll * mask).sum() / denom
            masked = True
        else:
            loss = nll.mean()
            masked = False

        sigma = (0.5 * logvar).exp()
        return loss, {
            "nll": float(loss),
            "sigma": float(sigma.mean()),
            "masked": masked,
        }


Adapter = NSPTrainer

__all__ = ["NSPTrainer", "Adapter", "LR", "WEIGHT_DECAY", "OPTIMIZER",
           "LOGVAR_MIN", "LOGVAR_MAX"]