# -*- coding: utf-8 -*-
"""BLI 两个版本共用的正演算子。

只有三样东西，两个求解器都从这里取，避免各写一份：

1. :func:`conv_matrix` —— **零相位**子波褶积矩阵 ``W``
2. :func:`avo_coeffs` —— Aki–Richards 逐角度系数 ``(a, b, c)``
3. :func:`difference` —— 一阶差分 ``D``（反射系数是界面量）

线性版本把三者拼成 ``G = block_diag(W) · C · block_diag(D)``（见
:func:`linear_operator`）；非线性版本（``dls.py``）只用 ``W``，反射系数由
精确 Zoeppritz 现算。

两个易错点（都踩过，改前先读）
------------------------------
1. **子波必须零相位**：``W[i, j] = w[i-j+half]``，峰值对齐到反射系数所在
   采样。单边（因果）核会把整道延迟 ``half`` 个采样（f0=20 Hz 时约 90），
   与 ``forward.convolve_depth`` 错开半个子波长度。改后 ``W @ x`` 与正演
   一致到 8e-15。
2. **必须有差分 D**：模型是层内相对变化量 ``δ``，反射系数是相邻层之差
   （``(Dδ)[i] = δ[i] − δ[i−1]``，首个采样取 0，与 ``forward.zoeppritz_pp``
   的界面约定一致）。少了它，正演等于把 ``δ`` 本身当反射系数。
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

__all__ = ["conv_matrix", "avo_coeffs", "difference", "linear_operator"]


def conv_matrix(wavelet: np.ndarray, nz: int, mask_top: int = 0):
    """零相位子波褶积矩阵 ``(nz, nz)``，与 ``forward.convolve_depth`` 同口径。

    Parameters
    ----------
    wavelet : ndarray
        对称 Ricker 子波。补零到道长也无妨，内部截到最后一个非零抽头。
    nz : int
        道长。
    mask_top : int
        前多少个采样置零（数据侧屏蔽：裁掉界面的褶积尾巴）。
    """
    w = np.asarray(wavelet, dtype=np.float64).ravel()
    nz_idx = np.flatnonzero(w)
    if nz_idx.size:
        w = w[:int(nz_idx[-1]) + 1]
    half = (len(w) - 1) // 2
    diags, offs = [], []
    for k in range(-half, half + 1):
        diags.append(np.full(nz - abs(k), w[half - k]))
        offs.append(k)
    W = sp.diags(diags, offs, (nz, nz), format="csr").tolil()
    if mask_top:
        W[:int(mask_top), :] = 0.0
    return W.tocsr()


def avo_coeffs(angles_deg, k: float):
    """逐角度的 Aki–Richards 系数 ``(a, b, c)``，``k = (vs/vp)²``。

    ``a = ½(1+tan²θ)``、``b = −4k·sin²θ``、``c = ½(1 − 4k·sin²θ)``。
    """
    out = []
    for th in np.radians(np.asarray(angles_deg, dtype=np.float64)):
        sin2, tan2 = np.sin(th) ** 2, np.tan(th) ** 2
        out.append((0.5 * (1.0 + tan2),
                    -4.0 * k * sin2,
                    0.5 * (1.0 - 4.0 * k * sin2)))
    return out


def difference(nz: int):
    """一阶差分 ``D``：``(Dδ)[i] = δ[i] − δ[i−1]``，首个采样为 0。"""
    return sp.eye(nz, format="csr") - sp.eye(nz, k=-1, format="csr")


def linear_operator(angles_deg, wavelet, nz: int, k: float,
                    mask_top: int = 0):
    """线性正演 ``G = block_diag([W]×A) · C · block_diag([D]×3)``。

    ``G`` 的形状是 ``(A·nz, 3·nz)``，作用在 ``δ = [δvp; δvs; δρ]`` 上，
    得到 ``A`` 个角度的合成道集。``C`` 是按角度堆叠的 AVO 系数块。
    """
    D = difference(nz)
    C_list = []
    for a, b, c in avo_coeffs(angles_deg, k):
        C_list.append(sp.hstack([a * D, b * D, c * D], format="csr"))
    C = sp.vstack(C_list, format="csr")
    W = sp.block_diag([conv_matrix(wavelet, nz, mask_top)
                       for _ in range(len(angles_deg))], format="csr")
    return (W @ C).tocsr()
