# -*- coding: utf-8 -*-
"""深度域子波：按物理频率定义，供两种正演共用。

为什么按频率而非采样点数
------------------------
深度域道集的第 i 个采样对应模型第 i 层。若把子波固定成「若干采样点」，
它的物理波长会随 ``dz`` 变化——dz=2.5 m 时 5 个采样只有 12.5 m，远低于
地震频带（通常主波长 50--150 m），正演出的道集就成了不现实的超高频剖面。

按**主频**（Hz）定义则与 ``dz`` 无关：主波长 ``λ = v / f0``，速度取模型
中值。这样无论采样间隔如何变化，子波的物理尺度都保持一致。

子波长度
--------
Ricker 子波在 ``|t| > 1.5/f0`` 之后已衰减到千分之一以下。取半宽
``half = ceil(1.5 / (f0 * dz / v))`` 个采样，保证主瓣与两侧旁瓣都被
完整包含，而不是像固定 10 点那样把长周期子波截断。

与时间域的关系
--------------
时间域 Ricker 为 ``(1 - 2(π f0 t)^2) exp(-(π f0 t)^2)``。深度域只需把
``t`` 换成双程时差 ``2·Δz / v``，即 ``f0·t → f0·2·dz·k / v``。
"""
from __future__ import annotations

import numpy as np

# 默认主频（Hz）。Marmousi 类模型的常规地震主频在 20--30 Hz。
DEFAULT_F0 = 20.0

# 子波半宽的截断系数：Ricker 在 |f0·t| ≈ 1.5 后衰减到 1e-3 以下
HALF_WIDTH_FACTOR = 1.5

# 允许的最小/最大半宽（采样点数），避免退化为 0 或过长
MIN_HALF_WIDTH = 4
MAX_HALF_WIDTH = 200


def half_width_for(f0: float, dz: float, velocity: float) -> int:
    """按主频计算子波半宽（采样点数）。

    Parameters
    ----------
    f0 : float
        主频（Hz）。
    dz : float
        深度采样间隔（m）。
    velocity : float
        参考速度（m/s），通常取模型中值。

    Returns
    -------
    int
        单侧采样点数；总长 ``2*half+1``。
    """
    if f0 <= 0 or dz <= 0 or velocity <= 0:
        raise ValueError(f"参数须为正: f0={f0}, dz={dz}, velocity={velocity}")

    # 主周期对应的采样点数
    period_samples = velocity / (f0 * dz)
    half = int(np.ceil(HALF_WIDTH_FACTOR * period_samples))
    return int(np.clip(half, MIN_HALF_WIDTH, MAX_HALF_WIDTH))


def ricker_depth(f0: float = DEFAULT_F0, dz: float = 2.5,
                 velocity: float = 3000.0,
                 half_width: int | None = None) -> np.ndarray:
    """按主频生成深度域 Ricker 子波，峰值归一化为 1。

    Parameters
    ----------
    f0 : float
        主频（Hz）。
    dz : float
        深度采样间隔（m）。
    velocity : float
        参考速度（m/s），用于把频率换算到深度尺度。
    half_width : int, optional
        强制指定半宽；省略时由 :func:`half_width_for` 自动计算。

    Returns
    -------
    w : (2*half_width+1,) ndarray
        对称、峰值为 1 的子波。
    """
    half = (int(half_width) if half_width is not None
            else half_width_for(f0, dz, velocity))

    k = np.arange(-half, half + 1, dtype=np.float64)
    # 双程时差：tau = 2 * dz * k / v
    # 无量纲自变量：f0 * tau
    u = f0 * 2.0 * dz * k / velocity
    x = (np.pi * u) ** 2

    w = (1.0 - 2.0 * x) * np.exp(-x)
    peak = np.abs(w).max()
    return w / peak if peak > 0 else w


def wavelet_info(w: np.ndarray, dz: float, velocity: float) -> dict:
    """给出子波的物理尺度，供日志与自检使用。

    Ricker 子波有两种常被混用的尺度，这里分别给出：

    - ``oscillation_m``：**主瓣振荡跨度**（左谷 → 峰 → 右谷），
      即波形自身的尺度，决定反射界面的分辨能力。
    - ``wavelength_m``：**主波长** ``λ = velocity / f0``，
      即波场传播的尺度，用于频带分析。

    两者相差约 2.7 倍（Ricker 的峰值频率 ``f0`` 与振荡周期对应的频率
    不同），比较时须指明用的是哪一个。
    """
    peak = int(np.argmax(w))
    left = int(np.argmin(w[:peak])) if peak > 0 else peak
    right = peak + 1 + int(np.argmin(w[peak + 1:])) if peak + 1 < len(w) else peak

    osc = (right - left) * dz
    # 由振荡跨度反推等效中心频率：峰到谷约半个周期
    half_period_m = (peak - left) * dz
    f_eff = velocity / (4.0 * half_period_m) if half_period_m > 0 else 0.0

    return {
        "half_width": (len(w) - 1) // 2,
        "length": len(w),
        "oscillation_m": float(osc),
        "wavelength_m": float(velocity / max(f_eff, 1e-9)) if f_eff else 0.0,
        "f_eff_hz": float(f_eff),
        "velocity_used": float(velocity),
    }


def convolve_depth(reflectivity: np.ndarray, wavelet: np.ndarray) -> np.ndarray:
    """沿深度轴（倒数第二维）做零相位褶积。

    Parameters
    ----------
    reflectivity : (A, H, W)
        反射系数。
    wavelet : (L,) 对称子波，L 为奇数。

    Returns
    -------
    (A, H, W) 深度域道集，与输入同形状，相位对齐。

    Notes
    -----
    用 ``scipy.ndimage.convolve1d`` 在 C 层卷积。子波按主频定义后长度可达
    181 采样（f0=20 Hz 时），若用逐抽头移位累加需分配 181 次全量数组，
    极慢；C 层实现快约两个数量级。

    边界用 ``mode="constant"``（零填充），与地震道两端无反射的物理假设一致。
    """
    from scipy.ndimage import convolve1d

    # convolve1d 默认改变相位起点；由于子波对称，相关与卷积等价
    out = convolve1d(reflectivity.astype(np.float64, copy=False),
                     wavelet.astype(np.float64, copy=False),
                     axis=-2, mode="constant", cval=0.0)
    return out


__all__ = [
    "DEFAULT_F0", "HALF_WIDTH_FACTOR",
    "half_width_for", "ricker_depth", "wavelet_info", "convolve_depth",
]