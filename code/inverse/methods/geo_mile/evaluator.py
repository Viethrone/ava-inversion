# -*- coding: utf-8 -*-
"""Geo-MILE —— 评估模式（确定性，无不确定性输出）。

**只依赖网络结构与权重**，不含损失、优化器、反向传播。

遵循 ``inverse/STANDARD.md``：

- 张量布局 ``(N, C, H, W)``，``H`` 为深度、``W`` 为道
- 评估走基类的滑窗拼接（§4）
- 还原由基类 ``_postprocess`` 统一做（§5）

本类只提供 :meth:`_forward`，把网络字典输出整理成基类要的形式：

| 键 | 形状（道轴在最后） | 含义 |
|----|-------------------|------|
| ``mean`` | ``(n, 3, H, W_win)`` | 混合后验均值 ``final_pred[:, :3]`` |
| ``experts`` | ``(n, K, 3, H, W_win)`` | 各专家均值，供诊断 |
| ``gating`` | ``(n, K, H, W_win)`` | 门控权重 |
"""
from __future__ import annotations

from ...base import Evaluator
from .model import IN_CHANNELS, build_model


class GeoMILEEvaluator(Evaluator):
    """地质引导的混合专家网络（确定性版本）。"""

    name = "Geo-MILE"
    provides_uq = False
    provides_moe = True
    in_channels = IN_CHANNELS

    def build_model(self):
        return build_model(**self.cfg.get("arch", {}))

    def forward(self, model, x):
        """``(N, 9, H, W)`` → 字典。前 6 通道道集，后 3 通道低频。"""
        n_seis = 6
        return model(x[:, :n_seis], low_freq_model=x[:, n_seis:])

    def _forward(self, chunk):
        out = self.forward(self._model, chunk)
        return {
            "mean": out["final_pred"][:, :3],
            "experts": out["expert_mus"],
            "gating": out["z_soft"],
        }


Adapter = GeoMILEEvaluator

__all__ = ["GeoMILEEvaluator", "Adapter"]