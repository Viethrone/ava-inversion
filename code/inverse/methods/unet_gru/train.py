# -*- coding: utf-8 -*-
"""UNet-GRU —— 训练模式。

网络 + 损失函数 + 优化器。仅训练期使用，产出权重后交
:class:`~.evaluator.UNetGRUEvaluator` 做评估。

损失为 Smooth L1，只在训练道（井位）计算（``STANDARD.md`` §3.1）：
``SmoothL1(pred·mask, target·mask)``。井间不参与损失——网络靠横向感受野把
井位学到的映射插值到井间。
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from ...base import TrainableMethod
from .model import build_model

# 本方法的训练超参。写成本模块常量而非引用 dl_defaults，
# 是为了让基线的超参可以独立于其他方法调整。
LR = 1e-3
WEIGHT_DECAY = 1e-5
OPTIMIZER = "AdamW"
SMOOTH_L1_BETA = 0.1


class UNetGRUTrainer(TrainableMethod):
    """U-Net 编码器级联 GRU 的训练实现。"""

    name = "UNet-GRU"
    provides_uq = False
    provides_moe = False

    def build_model(self):
        return build_model(**self.cfg.get("arch", {}))

    def build_optimizer(self, model):
        """AdamW，默认 lr 1e-3。

        ``cfg`` 里给出 ``lr`` / ``weight_decay`` 时覆盖模块默认值。
        """
        lr = float(self.cfg.get("lr", LR))
        wd = float(self.cfg.get("weight_decay", WEIGHT_DECAY))
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)

    def compute_loss(self, pred: torch.Tensor, target: torch.Tensor,
                     mask: torch.Tensor | None = None, **kwargs):
        """Smooth L1 损失，只在训练道位置计算。

        Parameters
        ----------
        pred, target : (N, 3, H, W)
            预测与标签，均为归一化真值，空间尺寸必须一致。
        mask : (N, 1, H, W) | None
            训练道标记。为 ``None`` 时退化为全剖面监督（不推荐）。

        Returns
        -------
        (loss, parts)
            ``parts`` 仅用于日志。
        """
        if pred.shape != target.shape:
            raise RuntimeError(
                f"UNet-GRU 的预测与标签尺寸不一致: pred {tuple(pred.shape)} "
                f"vs target {tuple(target.shape)}；"
                f"网络应输出与输入同尺寸（见 model.py）")

        beta = float(self.cfg.get("smooth_l1_beta", SMOOTH_L1_BETA))
        if mask is not None:
            loss = F.smooth_l1_loss(pred * mask, target * mask, beta=beta)
            return loss, {"smooth_l1": float(loss), "masked": True}

        loss = F.smooth_l1_loss(pred, target, beta=beta)
        return loss, {"smooth_l1": float(loss), "masked": False}


Adapter = UNetGRUTrainer

__all__ = ["UNetGRUTrainer", "Adapter", "LR", "WEIGHT_DECAY", "OPTIMIZER",
           "SMOOTH_L1_BETA"]