# -*- coding: utf-8 -*-
"""xLSTM-Unet —— 训练模式。

网络 + 损失函数 + 优化器。仅训练期使用，产出权重后交
:class:`~.evaluator.xLSTMEvaluator` 做评估。

损失为 Smooth L1，只在训练道（井位）计算（``STANDARD.md`` §3.1）：
``SmoothL1(pred·mask, target·mask)``。

注意：网络在每个编码层都跑一遍序列模型，第 1 层的序列长度等于整条深度
（1220 个采样），单轮耗时远高于其他方法，见 ``README.md`` 的耗时说明。
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from ...base import TrainableMethod
from .model import build_model

LR = 1e-3
WEIGHT_DECAY = 1e-5
OPTIMIZER = "AdamW"
SMOOTH_L1_BETA = 0.1


class xLSTMTrainer(TrainableMethod):
    """四层卷积编解码 + xLSTM 块的训练实现。"""

    name = "xLSTM"
    provides_uq = False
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
        """Smooth L1 损失，只在训练道位置计算。

        Parameters
        ----------
        pred, target : (N, 3, H, W)
            预测与标签，均为归一化真值。
        mask : (N, 1, H, W) | None
            训练道标记；为 ``None`` 时退化为全剖面监督。

        Returns
        -------
        (loss, parts)
            ``parts`` 仅用于日志。
        """
        if pred.shape != target.shape:
            raise RuntimeError(
                f"xLSTM 的预测与标签尺寸不一致: pred {tuple(pred.shape)} "
                f"vs target {tuple(target.shape)}")

        beta = float(self.cfg.get("smooth_l1_beta", SMOOTH_L1_BETA))
        if mask is not None:
            loss = F.smooth_l1_loss(pred * mask, target * mask, beta=beta)
            return loss, {"smooth_l1": float(loss), "masked": True}

        loss = F.smooth_l1_loss(pred, target, beta=beta)
        return loss, {"smooth_l1": float(loss), "masked": False}


Adapter = xLSTMTrainer

__all__ = ["xLSTMTrainer", "Adapter", "LR", "WEIGHT_DECAY", "OPTIMIZER",
           "SMOOTH_L1_BETA"]