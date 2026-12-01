# -*- coding: utf-8 -*-
"""正演模块：把弹性参数剖面正演为地震角道集。

为什么需要两种正演
------------------
反演的训练与评价对正演的要求不同：

**可微正演**（:mod:`forward.differentiable`）
    Aki--Richards 近似，纯 PyTorch 实现，支持反向传播。用于训练时
    计算「正演闭环」损失——反演预测 → 正演 → 与观测道集比对。
    近似带来的误差在训练中可接受，因为梯度只需方向正确。

**精确正演**（:mod:`forward.exact`）
    精确 Zoeppritz 方程求出界面反射系数，再与深度域子波褶积。用于生成
    合成数据与评价反演结果，要求振幅关系准确，不要求可微。

两者共用同一套输入输出约定，可互换。

统一接口
--------
    >>> from forward import build_forward
    >>> fwd = build_forward("exact", angles=[5, 15, 25], f0=20.0)
    >>> gathers = fwd(vp, vs, rho, dz=2.5)

输入 ``vp/vs/rho`` 为 ``(nz, nx)`` 的物理量纲数组，输出 ``(n_angles, nz, nx)``
的深度域角道集，与模型逐采样对齐。
"""
from __future__ import annotations

from .base import ForwardModel, ForwardResult
from .differentiable import AkiRichardsForward
from .exact import ExactZoeppritzForward

__all__ = [
    "ForwardModel", "ForwardResult",
    "ExactZoeppritzForward", "AkiRichardsForward",
    "build_forward", "FORWARD_TYPES",
]

# ================================================================ 类型表
FORWARD_TYPES = {
    "exact": ExactZoeppritzForward,
    "aki": AkiRichardsForward,
}


def build_forward(kind: str = "exact", **kwargs) -> ForwardModel:
    """按名字构造正演算子。

    Parameters
    ----------
    kind : {"exact", "aki"}
        ``exact`` 为精确 Zoeppritz，``aki`` 为可微 Aki--Richards 近似。
    **kwargs
        传给具体实现的参数（angles / f0 / dt 等）。
    """
    key = kind.lower()
    if key not in FORWARD_TYPES:
        raise KeyError(f"未知正演类型 {kind!r}；可用：{sorted(FORWARD_TYPES)}")
    return FORWARD_TYPES[key](**kwargs)