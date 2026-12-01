# -*- coding: utf-8 -*-
"""WGAN-2D 评估模式：加载权重 → 前向 → 三参数剖面。

**不含损失函数、不含优化器、不反向传播。**

输入 9 通道：6 个角度道集 + 3 个低频参数（Vp / Vs / Rho）。
输出 3 通道：三参数剖面。
"""
from __future__ import annotations

from ...base import Evaluator
from .model import IN_CHANNELS, build_model


class WGANEvaluator(Evaluator):
    """生成对抗网络的反演生成器（推理专用）。"""

    name = "WGAN"
    provides_uq = False
    provides_moe = False
    in_channels = IN_CHANNELS

    def build_model(self):
        return build_model(**self.cfg.get("arch", {}))

    def forward(self, model, x):
        return model(x)


# 兼容旧接口
Adapter = WGANEvaluator