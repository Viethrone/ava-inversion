# -*- coding: utf-8 -*-
"""Geo-VBMILE —— 评估模式。

**只依赖网络结构与权重**，不含损失、优化器、反向传播。

遵循 ``inverse/STANDARD.md``：

- 张量布局 ``(N, C, H, W)``，``H`` 为深度、``W`` 为道
- 评估走基类的滑窗拼接（§4）
- 还原由基类 ``_postprocess`` 统一做（§5）

输出映射
--------
模型 forward 返回字典，这里整理成基类要的形式（道轴在最后）：

| 键 | 形状 | 含义 |
|----|------|------|
| ``mean`` | ``(n,3,H,W_win)`` | 混合后验均值 ``final_pred[:, :3]`` |
| ``std`` | ``(n,3,H,W_win)`` | 后验标准差 |
| ``experts`` | ``(n,K,3,H,W_win)`` | 各专家均值 |
| ``gating`` | ``(n,K,H,W_win)`` | 门控权重（逐点和为 1） |

后验标准差按混合分布的方差分解：

    Var = Σ_k π_k (σ_k² + μ_k²) − μ²

其中 ``μ = Σ_k π_k μ_k``。这同时包含专家内方差（σ_k²）与专家间分歧
（μ_k − μ 的二阶矩），与本文的不确定性分解一致。

``low_freq_model`` 既是输入通道，也是门控的先验来源，因此 forward 需要
显式传入。
"""
from __future__ import annotations

from ...base import Evaluator
from .model import IN_CHANNELS, build_model


class GeoVBMILEEvaluator(Evaluator):
    """地质引导的变分贝叶斯混合专家网络。"""

    name = "Geo-VBMILE"
    provides_uq = True
    provides_moe = True
    in_channels = IN_CHANNELS

    def build_model(self):
        return build_model(**self.cfg.get("arch", {}))

    # ------------------------------------------------------------ 前向
    def forward(self, model, x):
        """``(N,9,H,W)`` → 字典（含 final_pred / expert_mus 等）。

        前 6 通道是道集，后 3 通道是低频模型，需分开传入。
        """
        n_seis = 6
        return model(x[:, :n_seis], low_freq_model=x[:, n_seis:])

    def _forward(self, chunk):
        """一个窗口批的前向，返回 ``mean`` / ``std`` / ``experts`` / ``gating``。"""
        out = self.forward(self._model, chunk)

        # final_pred 是 6 通道：[0:3] 后验均值，[3:6] 后验对数方差
        final = out["final_pred"]
        mean = final[:, :3]
        std = (0.5 * final[:, 3:]).exp()        # σ = exp(logvar / 2)

        return {
            "mean": mean,
            "std": std,
            "experts": out["expert_mus"],
            "gating": out["z_soft"],
        }


Adapter = GeoVBMILEEvaluator

__all__ = ["GeoVBMILEEvaluator", "Adapter"]