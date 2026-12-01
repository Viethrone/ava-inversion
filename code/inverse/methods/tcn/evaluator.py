# -*- coding: utf-8 -*-
"""TCN —— 评估模式。

只依赖网络结构与权重，不含损失函数、优化器、反向传播。

``(N, 9, H, W)`` → ``(N, 3, H, W)``，与输入同尺寸，不需要任何重采样。
滑窗拼接与中心列提取由基类 :class:`~inverse.base.Evaluator` 统一处理。
"""
from __future__ import annotations

from ...base import Evaluator
from .model import IN_CHANNELS, OUT_CHANNELS, build_model


class TCNEvaluator(Evaluator):
    """深度方向膨胀的二维卷积网络。"""

    name = "TCN"
    provides_uq = False
    provides_moe = False
    in_channels = IN_CHANNELS
    out_channels = OUT_CHANNELS

    def build_model(self):
        return build_model(**self.cfg.get("arch", {}))

    def forward(self, model, x):
        """``(N, 9, H, W)`` → ``(N, 3, H, W)``。"""
        return model(x)


Adapter = TCNEvaluator

__all__ = ["TCNEvaluator", "Adapter"]