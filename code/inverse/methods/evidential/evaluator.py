# -*- coding: utf-8 -*-
"""Evidential —— 评估模式。

只依赖网络结构与权重，不含损失函数、优化器、反向传播。

``(N, 9, H, W)`` → 十二个通道，按 NIG 分解成四组：

- ``mean``：预测均值 ``(N, 3, H, W)``
- ``std``：总标准差 = sqrt(偶然 + 认知)
- ``aleatoric``：偶然分量（数据噪声）
- ``epistemic``：认知分量（证据不足）

三者都是标准差，都以归一化域给出，由基类按 target 的统计量放大回物理量纲。
滑窗拼接与中心列提取由基类统一处理。
"""
from __future__ import annotations

from ...base import Evaluator
from .model import IN_CHANNELS, PARAM_CHANNELS, build_model, split_output


class EvidentialEvaluator(Evaluator):
    """证据回归：一次前向给出均值与两类不确定性。"""

    name = "Evidential"
    provides_uq = True
    provides_moe = False
    in_channels = IN_CHANNELS
    out_channels = PARAM_CHANNELS

    def build_model(self):
        return build_model(**self.cfg.get("arch", {}))

    def forward(self, model, x):
        """``(N, 9, H, W)`` → ``(N, 12, H, W)``。"""
        return model(x)

    def _forward(self, chunk):
        """十二通道按 NIG 拆成均值、总标准差与两分量。"""
        mu, std, aleatoric, epistemic = split_output(self._model(chunk))
        return {"mean": mu, "std": std,
                "aleatoric": aleatoric, "epistemic": epistemic}


Adapter = EvidentialEvaluator

__all__ = ["EvidentialEvaluator", "Adapter"]