# -*- coding: utf-8 -*-
"""预测分布的"形状"工具：不假设高斯，直接算 PIT / CRPS / 分位覆盖。

为什么需要
----------
现有指标（±lσ 覆盖率、ECE）**都以"预测分布是单个高斯"为前提**。而 Geo-VBMILE 的
预测其实是 K 个专家的混合，评估端却把它矩匹配成了单个高斯再报 σ。于是有两件事
混在一起分不开：

1. **模型形状**：真实混合分布对不对（PIT 是否均匀）；
2. **报告近似**：把混合压成单高斯损失了多少。

本模块同时支持两种口径，用来把这两件事拆开：

- ``gauss``  ：单高斯 ``N(μ, σ²)``，σ 取混合的二阶矩（= 现行做法）
- ``mix``    ：真正的 ``Σ_k π_k N(μ_k, σ_k²)``

核心公式（对 ``N(m, s²)`` 有闭式，避免蒙特卡罗）：

- ``PIT = F(y) = Σ w_i Φ((y−μ_i)/σ_i)``
- ``CRPS = E|X−y| − ½E|X−X'|``，其中 ``E|N(m,s²)| = m·erf(m/(s√2)) + s√(2/π)·e^{−m²/(2s²)}``
- 中心区间覆盖：对 F 做向量化二分求分位（分布自由，跨方法可比）
"""
from __future__ import annotations

import math

import numpy as np

SQRT2 = math.sqrt(2.0)
INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)


def _phi(z: np.ndarray) -> np.ndarray:
    return np.exp(-0.5 * z * z) * INV_SQRT_2PI


def _Phi(z: np.ndarray) -> np.ndarray:
    """标准正态 CDF（用 erf，numpy 向量化）。"""
    from scipy.special import erf
    return 0.5 * (1.0 + erf(z / SQRT2))


def _E_abs_normal(m: np.ndarray, s: np.ndarray) -> np.ndarray:
    """``E|X|``，X ~ N(m, s²)：闭式，无需求积分。"""
    return m * _Phi(m / s) * 2.0 - m + s * SQRT_2_OVER_PI * np.exp(
        -0.5 * (m / s) ** 2)
    # 上式等价于 m·erf(m/(s√2)) + s√(2/π)e^{−m²/(2s²)}，用 2Φ−1=erf 展开


def pit(comps, y: np.ndarray) -> np.ndarray:
    """``F(y)``。comps = [(w, mu, sigma), ...]，逐元素等形状。"""
    out = np.zeros_like(y, dtype=np.float64)
    for w, mu, sigma in comps:
        out += w * _Phi((y - mu) / np.maximum(sigma, 1e-12))
    return out


def crps(comps, y: np.ndarray) -> np.ndarray:
    """逐点 CRPS（闭式，适用于高斯混合）。"""
    term1 = np.zeros_like(y, dtype=np.float64)
    for w, mu, sigma in comps:
        s = np.maximum(sigma, 1e-12)
        term1 += w * _E_abs_normal(mu - y, s)
    term2 = np.zeros_like(y, dtype=np.float64)
    for i, (wi, mui, si) in enumerate(comps):
        for j, (wj, muj, sj) in enumerate(comps):
            s = np.sqrt(np.maximum(si, 1e-12) ** 2 + np.maximum(sj, 1e-12) ** 2)
            term2 += wi * wj * _E_abs_normal(mui - muj, s)
    return term1 - 0.5 * term2


def central_coverage(comps, y: np.ndarray, level: float,
                     n_iter: int = 40, span: float = 12.0) -> float:
    """名义 ``level`` 中心区间的**实测**覆盖率（对 F 向量化二分求分位）。

    分布自由：不管预测是单高斯还是混合，都按各自的 F 求 ± 分位，
    因此不同方法之间可比，也不会把"混合被压成高斯"的误差算到模型头上。
    """
    mu0 = comps[0][1]
    target = 0.5 * (1.0 + level)
    lo = np.full_like(y, -span, dtype=np.float64)
    hi = np.full_like(y, span, dtype=np.float64)
    scale = np.ones_like(y, dtype=np.float64)
    for w, _, sigma in comps:
        scale = np.maximum(scale, sigma)          # 用最大分量尺度定搜索范围
    lo *= scale
    hi *= scale
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        f = pit(comps, mu0 + mid)
        too_low = f < target
        lo = np.where(too_low, mid, lo)
        hi = np.where(too_low, hi, mid)
    q = 0.5 * (lo + hi)
    return float((np.abs(y - mu0) <= np.abs(q)).mean())


def ks_uniform(p: np.ndarray) -> float:
    """PIT 与 U(0,1) 的 KS 距离（手算，避免 scipy 对大数组的兼容问题）。"""
    v = np.sort(np.asarray(p, dtype=np.float64).ravel())
    n = v.size
    if n == 0:
        return float("nan")
    i = np.arange(1, n + 1, dtype=np.float64)
    return float(max(np.abs(i / n - v).max(), np.abs((i - 1) / n - v).max()))


def summarize(comps, y: np.ndarray, mu: np.ndarray, levels=(0.5, 0.683, 0.9, 0.95)) -> dict:
    """一次算齐：PIT-KS、CRPS、各名义水平的中心覆盖、σ 与 MAE。"""
    p = pit(comps, y)
    out = {
        "pit_ks": ks_uniform(p),
        "pit_mean": float(p.mean()),
        "crps": float(crps(comps, y).mean()),
        "mae": float(np.abs(mu - y).mean()),
    }
    for L in levels:
        out[f"cov{int(round(L * 100))}"] = central_coverage(comps, y, L)
    return out


def components_from_gaussian(mu, sigma):
    return [(np.ones_like(mu), mu, sigma)]


def components_from_mixture(pi, mus, sigmas):
    """``pi``:(K,...), ``mus``/``sigmas``:(K,...) -> [(w_k, mu_k, sigma_k)]。"""
    return [(pi[k], mus[k], sigmas[k]) for k in range(pi.shape[0])]


def components_from_contam(pi, mus, sigma_low, eps, ratio):
    """两层：专家混合 × 每像素污染分量，共 2K 个高斯分量。"""
    comps = []
    r = float(ratio)
    for k in range(pi.shape[0]):
        wk, mk, sk, ek = pi[k], mus[k], sigma_low[k], eps[k]
        comps.append((wk * (1.0 - ek), mk, sk))
        comps.append((wk * ek, mk, sk * r))
    return comps


__all__ = ["pit", "crps", "central_coverage", "summarize",
           "components_from_gaussian", "components_from_mixture",
           "components_from_contam"]
