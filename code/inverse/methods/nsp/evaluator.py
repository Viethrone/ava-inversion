# -*- coding: utf-8 -*-
"""NSP —— 评估模式。

只依赖网络结构与权重，不含损失函数、优化器、反向传播。

``(N, 9, H, W)`` → 六个通道，拆成：

- ``mean``：``(N, 3, H, W)`` 归一化域的均值预测
- ``std``：``(N, 3, H, W)`` 归一化域的标准差，即不确定性

`std` 由基类按 target 的统计量放大回物理量纲，与三参数剖面逐采样对齐。
滑窗拼接与中心列提取由基类统一处理。
"""
from __future__ import annotations

from ...base import Evaluator
from .model import IN_CHANNELS, PARAM_CHANNELS, build_model, split_output


class NSPEvaluator(Evaluator):
    """一次前向直接给出均值与方差。"""

    name = "NSP"
    provides_uq = True
    provides_moe = False
    in_channels = IN_CHANNELS
    out_channels = PARAM_CHANNELS

    def build_model(self):
        return build_model(**self.cfg.get("arch", {}))

    def forward(self, model, x):
        """``(N, 9, H, W)`` → ``(N, 6, H, W)``。"""
        return model(x)

    def _forward(self, chunk):
        """六通道输出拆成均值与标准差。"""
        mu, sigma = split_output(self._model(chunk))
        return {"mean": mu, "std": sigma}


Adapter = NSPEvaluator

__all__ = ["NSPEvaluator", "Adapter"]