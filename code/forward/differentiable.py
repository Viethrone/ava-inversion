# -*- coding: utf-8 -*-
"""可微 Aki--Richards 正演（PyTorch）。

用途
----
训练时的**正演闭环**：反演网络预测 → 正演合成道集 → 与观测道集比对，
把残差作为无标签区域的额外监督。这条路径必须可微，因此用 Aki--Richards
近似而非精确 Zoeppritz。

Aki--Richards 三阶近似
----------------------
    R(theta) = 0.5 (1 - 4 k sin^2 theta) d(rho)/rho
             + 0.5 sec^2 theta  d(vp)/vp
             - 4 k sin^2 theta  d(vs)/vs,      k = (vs/vp)^2

对 ``dv``、``drho`` 线性，梯度解析可导，数值稳定。

与精确 Zoeppritz 的差别
-----------------------
近似在 (1) 大角度、(2) 强弹性对比、(3) 高 vs/vp 比 时误差增大。
用于训练可接受（梯度只需方向对），用于生成数据与评价则应用
:class:`~.exact.ExactZoeppritzForward`。
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from .base import ForwardModel, ForwardResult

# ================================================================ 核心算子
class AkiRichardsCore(nn.Module):
    """Aki--Richards 反射系数 + 深度域子波褶积，纯 PyTorch，可微。

    子波按**主频**定义（见 :mod:`forward.wavelet`），与精确正演共用同一套
    参数，因此两者的深度域波形可直接比对。主波长 ``λ = velocity / f0``，
    不随采样间隔变化。
    """

    def __init__(self, angles_deg=(5, 10, 15, 20, 25, 30),
                 f0: float = 20.0, dz: float = 2.5,
                 velocity: float = 3000.0, half_width: int | None = None):
        """初始化。

        Parameters
        ----------
        angles_deg : sequence
            入射角（度）。
        f0 : float
            子波主频（Hz）。
        dz : float
            深度采样间隔（m），用于把主频换算到深度尺度。
        velocity : float
            参考速度（m/s）。
        half_width : int, optional
            强制指定半宽；省略则自动计算。
        """
        super().__init__()
        from .wavelet import ricker_depth
        wavelet = torch.from_numpy(
            ricker_depth(f0, dz, velocity, half_width)).float()
        self.register_buffer("wavelet", wavelet.view(1, 1, -1))
        deg = torch.as_tensor(list(angles_deg), dtype=torch.float32)
        self.register_buffer("angles_rad", deg * (np.pi / 180.0))

    def reflectivity(self, vp, vs, rho) -> torch.Tensor:
        """``(B,H,W)`` 三参数 → ``(B,n_angles,H,W)`` 反射系数。

        深度轴为倒数第二维，界面沿深度方向取差分，因此切 ``[..., :-1, :]``。
        """
        eps = 1e-6
        vp1, vp2 = vp[..., :-1, :], vp[..., 1:, :]
        vs1, vs2 = vs[..., :-1, :], vs[..., 1:, :]
        r1, r2 = rho[..., :-1, :], rho[..., 1:, :]

        vp_a = torch.clamp((vp1 + vp2) / 2.0, min=eps)
        vs_a = torch.clamp((vs1 + vs2) / 2.0, min=eps)
        r_a = torch.clamp((r1 + r2) / 2.0, min=eps)

        # 角度维插在深度维之前 → (B,A,H-1,W)
        th = self.angles_rad.view(1, -1, 1, 1)
        sin_t = torch.sin(th)
        cos_t = torch.cos(th)

        p2 = (sin_t / (vp_a.unsqueeze(1) + eps)) ** 2      # (B,A,H-1,W)
        k = (vs_a.unsqueeze(1) ** 2) * p2

        t1 = 0.5 * (1 - 4 * k) * ((r2 - r1) / (r_a + eps)).unsqueeze(1)
        t2 = (0.5 / (cos_t ** 2 + eps)
              * ((vp2 - vp1) / (vp_a + eps)).unsqueeze(1))
        t3 = -4 * k * ((vs2 - vs1) / (vs_a + eps)).unsqueeze(1)
        r = t1 + t2 + t3                                   # (B,A,H-1,W)

        # 首采样无上界面，补零 → (B,A,H,W)
        pad = torch.zeros_like(r[..., :1, :])
        return torch.cat([pad, r], dim=-2)

    def forward(self, mu: torch.Tensor) -> torch.Tensor:
        """``(B,3,H,W)`` 物理参数 → ``(B,n_angles,H,W)`` 深度域道集。

        子波沿**深度轴**（H）做零相位对称褶积。卷积核 ``(1,1,L,1)`` 的
        中心抽头对齐当前采样，因此峰值位置与界面深度一致、旁瓣对称。
        """
        vp, vs, rho = mu[:, 0], mu[:, 1], mu[:, 2]
        r = self.reflectivity(vp, vs, rho)               # (B,A,H,W)

        # conv2d 要求 (N, C, H, W)，把 (B,A) 合为 N，单通道
        L = self.wavelet.shape[-1]
        pad = L // 2
        B, A, H, W = r.shape
        rr = r.reshape(B * A, 1, H, W)
        # 对称补零：上下各补 pad，保证输出与输入同高且相位对齐
        rr = torch.nn.functional.pad(rr, (0, 0, pad, pad))
        # 用 cross-correlation（conv2d）实现褶积需翻转核；Ricker 为偶函数，
        # 翻转与否相同，故直接用。
        out = torch.nn.functional.conv2d(
            rr, self.wavelet.view(1, 1, L, 1), padding=0)
        return out.reshape(B, A, H, W)


# ================================================================ 适配器
class AkiRichardsForward(ForwardModel):
    """可微 Aki--Richards 正演，供反演训练的正演闭环使用。"""

    kind = "aki"
    differentiable = True

    def __init__(self, angles=(5, 10, 15, 20, 25, 30), f0=20.0, dt=0.002,
                 dz: float = 2.5, velocity: float = 3000.0,
                 half_width: int | None = None, **kwargs):
        """初始化。

        Parameters
        ----------
        angles : sequence
            入射角（度）。
        f0 : float
            子波主频（Hz）。与 :class:`~forward.exact.ExactZoeppritzForward`
            用同一参数，两者波形可直接对齐。
        dt : float
            时间采样间隔（s），仅作记录。
        dz : float
            深度采样间隔（m）。
        velocity : float
            参考速度（m/s）。
        half_width : int, optional
            强制指定半宽；省略则按 ``f0``、``dz``、``velocity`` 自动计算。
        """
        super().__init__(angles=angles, f0=f0, dt=dt, **kwargs)
        self.core = AkiRichardsCore(angles_deg=self.angles,
                                    f0=f0, dz=dz, velocity=velocity,
                                    half_width=half_width)

    # ------------------------------------------------------------ numpy 接口
    def compute(self, vp, vs, rho, dz, dx=1.0) -> ForwardResult:
        """生成**深度域**道集，与输入模型逐采样对齐。"""
        mu = torch.from_numpy(
            np.stack([vp, vs, rho])[None].astype(np.float32))
        with torch.no_grad():
            rec = self.core(mu)[0].numpy()                    # (A, nz, nx)
            refl = self.core.reflectivity(
                mu[0, 0:1], mu[0, 1:2], mu[0, 2:3])[0].numpy()

        depth = np.arange(vp.shape[0]) * dz
        return ForwardResult(
            gathers=rec, reflectivity=refl, depth=depth, angles=self.angles,
            meta={"method": "Aki-Richards approximation, depth domain",
                  "axis": "depth", "f0": self.f0, "dt": self.dt,
                  "dz": dz, "dx": dx})

    # ------------------------------------------------------------ torch 接口
    def to_torch(self, mu: torch.Tensor) -> torch.Tensor:
        """``(B,3,H,W)`` 物理参数 → ``(B,n_angles,H,W)`` 道集（可微）。"""
        return self.core(mu)


__all__ = ["AkiRichardsForward", "AkiRichardsCore"]