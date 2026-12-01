# -*- coding: utf-8 -*-
"""通用 AVO 方法：按临界角给道集逐道加权（超临界部分抑制）。

与具体反演网络无关——凡是在叠前道集上做反演、且入射角可能超过临界角
的方法都适用，因此放在 ``inverse/`` 下而不是某个方法目录里。

**当前未接入任何训练流程**：本数据的最大入射角 30°，远低于临界角
（常见 50°–70°），启用它没有实际作用，只是多一个超参。本方法
章节介绍了它作为扩展方向，代码保留以便换到宽角数据时直接使用。

梯度遮蔽（超临界角抑制）：按临界角给每个角度加可靠性权重。

叠前 AVO 反演的通行做法，但**常规角度范围一般不用**：临界角由
`sin(theta_c) = v1 / v2` 决定，普通沉积层序里多在 50–70 度；只有当下层速度
显著高于上层时，临界角才会落进常用角度区间。入射角接近或超过临界角时
Aki–Richards 近似迅速失效，此时才需要把超临界部分按权重压下去。

**本工作未启用**：数据角度为 5/10/15/20/25/30 度，距 45 度仍有 15 度余量，
`VBELBOLoss` 也不调用本模块。保留实现是为入射角大于 45 度时能直接接上。

用法（需要时）：

`python
w = critical_angle_weights(vp_phys, angles_deg, taper_deg=5.0, floor=0.0)
w = w.detach()                        # 当作掩码用时必须 detach
seismic_nll = (nll * w).sum() / w.sum().clamp(min=1e-6)
`

主体原样搬自 vbmile-open 的 `src/forward/reliability.py`。上游同文件里还有掩码
统计工具，本工作未使用（损失在 `loss.py` 内自行归约），已随迁移一并丢弃。
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Union

import torch
import torch.nn.functional as F

__all__ = [
    "smooth_depth",
    "critical_angle_deg",
    "critical_angle_weights",
    "AngleLike",
]

AngleLike = Union[Sequence[float], torch.Tensor]

_EPS = 1e-8


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _gaussian_kernel1d(sigma: float, *, device, dtype) -> torch.Tensor:
    """Normalised 1-D Gaussian kernel truncated at +-4 sigma (length ``2*ceil(4 sigma)+1``)."""
    radius = max(1, int(math.ceil(4.0 * float(sigma))))
    x = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
    k = torch.exp(-0.5 * (x / float(sigma)) ** 2)
    return k / k.sum()


def _as_angles(angles: AngleLike, like: torch.Tensor) -> torch.Tensor:
    """Angles in degrees -> 1-D tensor on ``like``'s device/dtype."""
    if torch.is_tensor(angles):
        return angles.to(device=like.device, dtype=like.dtype).reshape(-1)
    return torch.as_tensor([float(a) for a in angles], dtype=like.dtype, device=like.device)


def smooth_depth(x: torch.Tensor, sigma: float, *, depth_dim: int = -1) -> torch.Tensor:
    """Gaussian smoothing along ``depth_dim``; ``sigma <= 0`` returns ``x`` unchanged (bit-wise).

    Args:
        x: tensor of any shape whose ``depth_dim`` axis is depth.
        sigma: standard deviation **in samples** (a physical scale, independent of the
            sampling interval).
        depth_dim: depth-axis index (``-1`` in 1-D; ``-2`` for the ``(B, H, W)`` layout of
            2-D data).

    Note:
        Boundaries use reflect padding (replicate when the axis is too short), so the two
        ends of the profile are not flattened into a constant, which would lower the
        ``theta_c`` of the shallow/deep samples.
    """
    if sigma is None or float(sigma) <= 0.0:
        return x
    d = x.dim()
    dd = depth_dim % d
    n = x.shape[dd]
    if n < 2:
        return x
    x_m = x.movedim(dd, -1)
    flat = x_m.reshape(-1, 1, n)
    k = _gaussian_kernel1d(sigma, device=x.device, dtype=x.dtype).view(1, 1, -1)
    r = k.shape[-1] // 2
    mode = "reflect" if n > r else "replicate"
    y = F.conv1d(F.pad(flat, (r, r), mode=mode), k)
    return y.reshape(x_m.shape).movedim(-1, dd)


def critical_angle_deg(vp: torch.Tensor, *, depth_dim: int = -1,
                       layer_sigma: float = 0.0) -> torch.Tensor:
    """Analytic critical angle (degrees) of every interface; same shape as ``vp`` but one
    sample shorter along the depth axis.

    Output sample j refers to the interface between samples j-1 and j, matching the
    reflection-coefficient stencil of ``SeismicForward``.

    Args:
        vp: P-wave velocity with depth along ``depth_dim`` (any unit, positive and
            dimensionally consistent).
        depth_dim: depth-axis index.
        layer_sigma: ``> 0`` smooths ``vp`` along depth first (layer-scale view);
            ``0`` keeps the adjacent-sample view.
    """
    if vp.dim() < 2:
        raise ValueError(
            f"critical_angle_deg needs at least 2 dims (batch + depth), got {tuple(vp.shape)}")
    d = vp.dim()
    dd = depth_dim % d
    n = vp.shape[dd]
    if n < 2:
        raise ValueError(f"the depth axis needs at least 2 samples, got {n}")
    vp_s = smooth_depth(vp, layer_sigma, depth_dim=dd)
    vp1 = vp_s.narrow(dd, 0, n - 1)          # overburden (incident side)
    vp2 = vp_s.narrow(dd, 1, n - 1)          # underburden (transmitted side)
    # vp2 <= vp1 => ratio >= 1 => clamped to 1 => arcsin(1) = 90 deg (no critical angle)
    ratio = torch.clamp(vp1 / vp2.clamp_min(_EPS), min=0.0, max=1.0)
    return torch.rad2deg(torch.asin(ratio))


def critical_angle_weights(vp: torch.Tensor, angles_deg: AngleLike, *,
                           layer_sigma: float = 0.0, taper_deg: float = 5.0,
                           floor: float = 0.0, depth_dim: int = -1) -> torch.Tensor:
    """Per-angle reliability weights with shape ``(B, n_angles, *spatial)`` (the shape of the
    likelihood tensor).

    Args:
        vp: P-wave velocity ``(B, *spatial)`` with depth along ``depth_dim``.
        angles_deg: incidence angle of every trace (degrees); its length must equal the
            angle-axis length of the likelihood.
        layer_sigma: depth smoothing scale in samples; ``0`` = adjacent-sample view
            (exactly consistent with the forward stencil).
        taper_deg: width of the cosine transition band in degrees; ``0`` gives a hard step
            (weight 1 below ``theta_c``, ``floor`` above).
        floor: smallest weight kept beyond the critical region, in ``[0, 1]``; the default
            0 masks the gradient completely.
        depth_dim: depth-axis index (``-1`` in 1-D; ``-2`` for ``(B, H, W)`` in 2-D).

    Returns:
        Weight tensor with ``vp``'s dtype/device and shape ``(B, A, *spatial)``. The first
        depth sample reuses the weight of the first interface, because the forward
        operator zeroes its reflection coefficient (it carries only the wavelet tail, so
        there is no independent interface to judge).

    Note:
        The result is **not** detached (smoothing itself is differentiable). The caller
        should detach it when using it as a mask, so that "whether to mask" is decided by
        the forward physical quantities and not by the backward pass.
    """
    floor = float(floor)
    if not 0.0 <= floor <= 1.0:
        raise ValueError(f"floor must be in [0, 1], got {floor!r}")
    taper = float(taper_deg)
    if taper < 0.0:
        raise ValueError(f"taper_deg must be >= 0, got {taper!r}")

    theta_c = critical_angle_deg(vp, depth_dim=depth_dim, layer_sigma=layer_sigma)  # (..., n-1)
    ang = _as_angles(angles_deg, vp)                                               # (A,)
    th = ang.view(*([1] * theta_c.dim()), -1)                                      # (..., 1, A)
    tc = theta_c.unsqueeze(-1)                                                     # (..., n-1, 1)
    if taper > 0.0:
        # x=0 at theta = theta_c - taper (weight 1), x=1 at theta = theta_c (weight floor);
        # outside the band x is clamped and the weight is constant.
        x = ((th - (tc - taper)) / taper).clamp(0.0, 1.0)
        w = floor + (1.0 - floor) * 0.5 * (1.0 + torch.cos(math.pi * x))
    else:
        ones = torch.full_like(th, 1.0)
        zeros = torch.full_like(th, floor)
        w = torch.where(th < tc, ones, zeros)

    d = theta_c.dim()
    dd = depth_dim % d
    # pad the depth axis back by one sample (the difference operator consumed one);
    # the first interface's weight is repeated.
    w = torch.cat([w.narrow(dd, 0, 1), w], dim=dd)
    return w.movedim(-1, 1)


# ---------------------------------------------------------------------------
# reduction and statistics (used by the loss; the convention is fixed here so the
# reported definition stays identical to the paper)
# ---------------------------------------------------------------------------
