# -*- coding: utf-8 -*-
"""正演算子的公共接口与结果容器。

两种正演（精确 Zoeppritz / 可微 Aki--Richards）都实现 :class:`ForwardModel`，
因此反演框架可以在不改代码的前提下互换。
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np

# ================================================================ 结果
@dataclass
class ForwardResult:
    """正演输出（深度域）。

    统一约定：两种正演的 ``gathers`` 都在**深度域**，第 i 个采样对应
    模型第 i 层，因此道集与输入模型逐采样点对齐，可直接做闭环比对。

    Attributes
    ----------
    gathers : ndarray
        ``(n_angles, nz, nx)`` 深度域角道集。``nz`` 等于模型深度采样数。
    reflectivity : ndarray | None
        ``(n_angles, nz, nx)`` 界面反射系数。
    depth : ndarray
        ``(nz,)`` 深度轴（m）。
    angles : tuple[float]
        入射角（度）。
    meta : dict
        子波类型、频率、正演方法等。
    """

    gathers: np.ndarray
    reflectivity: np.ndarray | None = None
    depth: np.ndarray | None = None
    angles: tuple[float, ...] = ()
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def n_angles(self) -> int:
        return self.gathers.shape[0]

    @property
    def shape(self) -> tuple[int, int]:
        """``(nz, nx)``，深度采样数 × 道数。"""
        return self.gathers.shape[1:]

    @property
    def axis(self) -> str:
        return "depth"

    def validate(self) -> "ForwardResult":
        if self.gathers.ndim != 3:
            raise ValueError(f"gathers 应为 3D，实际 {self.gathers.ndim}D")
        if not np.all(np.isfinite(self.gathers)):
            raise ValueError("gathers 含 NaN/Inf")
        if self.reflectivity is not None:
            if self.reflectivity.shape != self.gathers.shape:
                raise ValueError(
                    f"reflectivity {self.reflectivity.shape} 与 "
                    f"gathers {self.gathers.shape} 形状不符")
        return self


# ================================================================ 接口
class ForwardModel(ABC):
    """正演算子接口。

    子类实现 :meth:`compute`。输入统一为 ``(nz, nx)`` 的物理量纲数组。
    """

    kind: str = "base"
    differentiable: bool = False

    def __init__(self, angles: tuple[float, ...] | list[float] = (5, 15, 25),
                 f0: float = 30.0, dt: float = 0.002, **kwargs):
        self.angles = tuple(float(a) for a in angles)
        self.f0 = float(f0)
        self.dt = float(dt)
        self.cfg = kwargs

    # ------------------------------------------------------------ 主方法
    @abstractmethod
    def compute(self, vp: np.ndarray, vs: np.ndarray, rho: np.ndarray,
                dz: float, dx: float = 1.0) -> ForwardResult:
        """由三参数剖面生成角道集。"""

    def __call__(self, vp, vs, rho, dz: float, dx: float = 1.0) -> ForwardResult:
        """便捷调用，自动校验输入。"""
        vp, vs, rho = (np.asarray(a, dtype=np.float64) for a in (vp, vs, rho))
        if not (vp.shape == vs.shape == rho.shape):
            raise ValueError(f"三参数形状不一致: {vp.shape}, {vs.shape}, {rho.shape}")
        if vp.ndim != 2:
            raise ValueError(f"期望 2D 剖面，实际 {vp.ndim}D")
        return self.compute(vp, vs, rho, dz, dx).validate()


__all__ = ["ForwardModel", "ForwardResult"]