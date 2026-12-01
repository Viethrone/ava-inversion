# -*- coding: utf-8 -*-
"""不确定性审计：给"给了误差棒"的方法一次体检。

输入是评估结果里的均值与标准差，以及真值，输出一组可横向比较的指标。
所有方法（NSP / DeepEns / Geo-VBMILE / Evidential）共用本模块，
差异只来自各自的 σ。

指标与用途
----------
| 指标 | 回答的问题 |
|------|-----------|
| `coverage[l]` | 落在 ±l·σ 内的比例是否符合理论（1σ≈0.683、2σ≈0.954、3σ≈0.997） |
| `ece` | 区间覆盖率与名义水平的平均偏差，越小越校准 |
| `pit_ks` | PIT 直方图偏离均匀分布的 KS 统计量，越小越校准 |
| `crps` | 连续分级概率评分，**与 y 同量纲**，可跨方法比较 |
| `sharpness` | σ 的均值，越小越锐利（但过小会牺牲覆盖） |
| `spearman` | σ 与 \|误差\| 的秩相关，检验 σ 是否真的指示误差大小 |

校准与锐利是一对矛盾：只追求覆盖可以无限放大 σ，只追求锐利会让覆盖崩掉。
两个一起看才有意义。

口径
----
全部在物理量纲下计算，因此 `crps` / `sharpness` 可读、`coverage` / `ece` /
`pit_ks` 无量纲。`nll` 不在此列——它依赖 y 的单位，跨参数不可比。
"""
from __future__ import annotations

import numpy as np

PARAMS = ("vp", "vs", "rho")
PARAM_LABEL = {"vp": "Vp", "vs": "Vs", "rho": "rho"}

# 名称里带这些标记的方法视为提供了不确定性
PROVIDES_UQ_ATTR = "provides_uq"


def _crps_gaussian(z: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """高斯分布的 CRPS 闭式解。``z = (y − μ)/σ``。"""
    from scipy.stats import norm
    return sigma * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))


def audit_param(mu: np.ndarray, sigma: np.ndarray, truth: np.ndarray,
                levels=(1, 2, 3), max_points: int = 400_000) -> dict:
    """单个参数的审计指标。"""
    from scipy import stats

    mu = np.asarray(mu, dtype=np.float64).ravel()
    sigma = np.asarray(sigma, dtype=np.float64).ravel()
    truth = np.asarray(truth, dtype=np.float64).ravel()

    ok = np.isfinite(mu) & np.isfinite(sigma) & np.isfinite(truth) & (sigma > 0)
    mu, sigma, truth = mu[ok], sigma[ok], truth[ok]
    if mu.size == 0:
        return {"n": 0}

    z = (truth - mu) / sigma
    abs_z = np.abs(z)
    abs_err = np.abs(truth - mu)

    # 子采样只用于秩相关与 KS，避免 160 万点重复排序
    step = max(1, mu.size // max_points)
    z_s, sigma_s, err_s = z[::step], sigma[::step], abs_err[::step]

    coverage = {int(l): float((abs_z <= l).mean()) for l in levels}
    theory = {int(l): float(np.tanh(l / np.sqrt(2))) for l in levels}

    # ECE：在名义覆盖率网格上看实际覆盖率偏离多少
    nominal = np.array([0.50, 0.60, 0.70, 0.80, 0.90, 0.95])
    zq = stats.norm.ppf(0.5 + nominal / 2)
    actual = np.array([(abs_z <= q).mean() for q in zq])
    ece = float(np.abs(actual - nominal).mean())

    pit = stats.norm.cdf(z_s)
    pit_ks = float(stats.kstest(pit, "uniform").statistic)
    crps = float(_crps_gaussian(z, sigma).mean())
    spearman = float(stats.spearmanr(sigma_s, err_s).statistic)

    return {
        "n": int(mu.size),
        "coverage": coverage,
        "theory": theory,
        "ece": ece,
        "pit_ks": pit_ks,
        "crps": crps,
        "sharpness": float(sigma.mean()),
        "mae": float(np.abs(truth - mu).mean()),
        "spearman": spearman,
        "_pit": pit,
        "_z": z_s,
        "_sigma": sigma_s,
        "_abserr": err_s,
    }


def audit(result, truth: dict, levels=(1, 2, 3)) -> dict:
    """整份评估结果的审计。``result`` 需带 ``std``。"""
    if getattr(result, "std", None) is None:
        raise ValueError("该结果没有 std，无法审计不确定性")
    return {k: audit_param(result.mean[k], result.std[k], truth[k], levels)
            for k in PARAMS}


def format_audit(report: dict) -> str:
    """把审计结果排成可直接贴进日志/报告的表格。"""
    head = (f"{'参数':<6}{'N':>10}{'σ均值':>10}{'MAE':>10}"
            f"{'CRPS':>10}{'ECE':>8}{'PIT-KS':>8}{'ρ(σ,|e|)':>10}"
            f"{'1σ':>7}{'2σ':>7}{'3σ':>7}")
    lines = [head, "-" * len(head)]
    for k in PARAMS:
        r = report[k]
        if r.get("n", 0) == 0:
            lines.append(f"{PARAM_LABEL[k]:<6}{'--':>10}")
            continue
        c = r["coverage"]
        lines.append(
            f"{PARAM_LABEL[k]:<6}{r['n']:>10d}{r['sharpness']:>10.4g}"
            f"{r['mae']:>10.4g}{r['crps']:>10.4g}{r['ece']:>8.3f}"
            f"{r['pit_ks']:>8.3f}{r['spearman']:>10.3f}"
            f"{c[1]:>7.3f}{c[2]:>7.3f}{c[3]:>7.3f}")
    lines.append("")
    lines.append("理论覆盖：1σ=0.683  2σ=0.954  3σ=0.997；"
                 "ECE / PIT-KS 越小越校准，ρ(σ,|e|) 越大说明 σ 越能指示误差")
    return "\n".join(lines)


__all__ = ["PARAMS", "PARAM_LABEL", "audit_param", "audit", "format_audit"]