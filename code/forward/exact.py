# -*- coding: utf-8 -*-
"""精确 Zoeppritz 正演（深度域）。

物理
----
精确 PP 波反射系数（非 Aki--Richards 近似），振幅关系在强对比界面仍准确。
道集在**深度域**输出：第 i 个采样对应模型第 i 层，与输入逐点对齐。

子波
----
按**主频**定义（见 :mod:`forward.wavelet`）：主波长 ``λ = velocity / f0``，
与采样间隔无关。子波半宽由 ``f0``、``dz``、``velocity`` 自动计算，保证两侧
旁瓣被完整包含。与可微正演共用同一套参数，两者波形可直接比对。

物理边界
--------
``vp`` 300--7000、``vs`` 150--4000、``rho`` 1.0--3.5。越界直接报错，
**不做截断**——截断会掩盖数据问题。流体单元由调用方把 vs 替换为
``FLUID_VS``。
"""
from __future__ import annotations

import numpy as np
import torch

from .base import ForwardModel, ForwardResult
from .wavelet import convolve_depth, ricker_depth, wavelet_info

# ================================================================ 常量
BOUNDS = {"vp": (300.0, 7000.0), "vs": (150.0, 4000.0), "rho": (1.0, 3.5)}
FLUID_VS = 1.0


# ================================================================ 反射系数
def zoeppritz_pp(vp, vs, den, angles_deg) -> torch.Tensor:
    """精确 PP 反射系数（校验而非截断）。

    返回形状 ``(*vp.shape, n_angles)``，第一个深度采样无上界面故为零。
    """
    for name, t in (("vp", vp), ("vs", vs), ("rho", den)):
        lo, hi = BOUNDS[name]
        tmin, tmax = float(t.min()), float(t.max())
        if tmin < lo or tmax > hi:
            ok_fluid = False
            if name == "vs" and tmax <= hi:
                below = t[t < lo]
                ok_fluid = bool(below.numel() > 0 and
                                torch.all(torch.abs(below - FLUID_VS) < 1e-6))
            if not ok_fluid:
                raise ValueError(
                    f"{name} 越界 [{lo}, {hi}]，实际 [{tmin:.4g}, {tmax:.4g}]")

    th = angles_deg * (np.pi / 180.0)
    vp1, vp2 = vp[..., :-1].unsqueeze(-1), vp[..., 1:].unsqueeze(-1)
    vs1, vs2 = vs[..., :-1].unsqueeze(-1), vs[..., 1:].unsqueeze(-1)
    de1, de2 = den[..., :-1].unsqueeze(-1), den[..., 1:].unsqueeze(-1)
    av = th.reshape((1,) * vp1.ndim + (-1,))

    sin_t = torch.sin(av)
    cos1 = torch.cos(av)
    p = sin_t / vp1
    p2 = p ** 2

    cos_th2 = torch.cos(torch.arcsin(torch.clamp((vp2 / vp1) * sin_t, -1, 1)))
    cos_sp1 = torch.cos(torch.arcsin(torch.clamp((vs1 / vp1) * sin_t, -1, 1)))
    cos_sp2 = torch.cos(torch.arcsin(torch.clamp((vs2 / vp1) * sin_t, -1, 1)))

    v1s2, v2s2 = vs1 ** 2, vs2 ** 2
    a = de2 * (1 - 2 * v2s2 * p2) - de1 * (1 - 2 * v1s2 * p2)
    b = de2 * (1 - 2 * v2s2 * p2) + 2 * de1 * v1s2 * p2
    c = de1 * (1 - 2 * v1s2 * p2) + 2 * de2 * v2s2 * p2
    d = 2 * (de2 * v2s2 - de1 * v1s2)

    E = (b * cos1 / vp1) + (c * cos_th2 / vp2)
    F = (b * cos_sp1 / vs1) + (c * cos_sp2 / vs2)
    G = a - d * cos1 * cos_sp2 / (vp1 * vs2)
    H = a - d * cos_th2 * cos_sp1 / (vp2 * vs1)
    D = E * F + G * H * p2
    num = ((b * cos1 / vp1) - (c * cos_th2 / vp2)) * F \
        - (a + d * cos1 * cos_sp2 / (vp1 * vs2)) * H * p2

    r = torch.real(num / torch.where(D.abs() < 1e-12,
                                     torch.full_like(D, 1e-12), D))
    r = torch.nan_to_num(r, nan=0.0, posinf=0.0, neginf=0.0)
    out = torch.zeros(vp.shape + (len(th),), device=vp.device, dtype=r.dtype)
    out[..., 1:, :] = r
    return out


# ================================================================ 实现
class ExactZoeppritzForward(ForwardModel):
    """精确 Zoeppritz + 深度域子波褶积。"""

    kind = "exact"
    differentiable = False

    def __init__(self, angles=(5, 15, 25), f0=20.0, dt=0.002,
                 velocity: float = 3000.0, half_width: int | None = None,
                 **kwargs):
        """初始化。

        Parameters
        ----------
        angles : sequence
            入射角（度）。
        f0 : float
            子波主频（Hz）。深度域主波长 ``λ = velocity / f0``。
        dt : float
            时间采样间隔（s），仅作记录；深度域计算不用它。
        velocity : float
            参考速度（m/s），把主频换算到深度尺度，通常取模型中值。
        half_width : int, optional
            强制指定子波半宽（采样点数）；省略则按 ``f0`` 与 ``velocity``
            自动计算，保证子波两侧旁瓣被完整包含。
        """
        super().__init__(angles=angles, f0=f0, dt=dt, **kwargs)
        self.velocity = float(velocity)
        self.half_width = half_width          # None = 自动计算

    # ------------------------------------------------------------ 反射系数
    def reflectivity(self, vp, vs, rho) -> np.ndarray:
        """``(n_angles, nz, nx)`` 的精确 PP 反射系数。"""
        vs_op = np.where(vs <= 1e-6, FLUID_VS, vs)
        ang = torch.as_tensor(list(self.angles), dtype=torch.float32)
        r = zoeppritz_pp(
            torch.from_numpy(np.ascontiguousarray(vp.T)),
            torch.from_numpy(np.ascontiguousarray(vs_op.T)),
            torch.from_numpy(np.ascontiguousarray(rho.T)),
            ang)                                            # (W, H, A)
        return r.permute(2, 1, 0).numpy()                   # (A, H, W)

    # ------------------------------------------------------------ 主方法
    def compute(self, vp, vs, rho, dz, dx=1.0) -> ForwardResult:
        """生成**深度域**道集，与输入模型逐采样对齐。"""
        H, W = vp.shape
        R = self.reflectivity(vp, vs, rho)                  # (A, H, W)

        w = ricker_depth(self.f0, dz, self.velocity, self.half_width)
        gathers = convolve_depth(R, w)                      # (A, H, W)

        return ForwardResult(
            gathers=gathers, reflectivity=R, depth=np.arange(H) * dz,
            angles=self.angles,
            meta={"method": "exact Zoeppritz, depth-domain",
                  "axis": "depth", "f0": self.f0, "dz": dz, "dx": dx,
                  "velocity": self.velocity,
                  "wavelet": wavelet_info(w, dz, self.velocity)})



__all__ = ["ExactZoeppritzForward", "zoeppritz_pp", "FLUID_VS"]
