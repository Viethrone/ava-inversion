# -*- coding: utf-8 -*-
"""不确定性专用出图：看 σ 落在哪里、校准得怎么样。

两张图：

- ``<method>_uncertainty.png``：三参数 × 三列 —— σ 剖面、|误差| 剖面、
  归一化残差 ``(y−μ)/σ``。前两张对照看 σ 是否跟着误差走；第三张应当接近
  标准正态，既不该有整片同号（偏差）也不该有明显条纹（σ 结构不真实）。
- ``<method>_calibration.png``：上排校准曲线（实际覆盖 vs 名义覆盖，对角
  线为理想），下排 PIT 直方图（均匀才是校准好的）。

指标计算在 :mod:`inverse.uncertainty`，这里只画。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .plot_common import section_extent, setup_agg
from .uncertainty import PARAMS, PARAM_LABEL, audit

FS = {"size": 9}
DPI = 115


def _draw_sections(plt, out_path: Path, method: str, exp: str, data, result):
    """σ、|误差|、归一化残差 三联剖面。"""
    n_h, n_w = result.mean[PARAMS[0]].shape
    extent = section_extent(data, n_h, n_w)

    fig, axes = plt.subplots(3, 3, figsize=(14, 11.5))
    for row, k in enumerate(PARAMS):
        mu, sd, y = result.mean[k], result.std[k], data.truth[k]
        err = np.abs(y - mu)
        znorm = (y - mu) / np.maximum(sd, 1e-12)

        s_hi = np.percentile(sd, 99) or 1.0
        e_hi = np.percentile(err, 99) or 1.0
        z_hi = np.percentile(np.abs(znorm), 99) or 1.0

        panels = (
            (sd, f"{k}: σ (predicted)", "viridis", 0.0, s_hi),
            (err, f"{k}: |error|", "viridis", 0.0, e_hi),
            (znorm, f"{k}: (y−μ)/σ", "RdBu_r", -z_hi, z_hi),
        )
        for col, (field, title, cmap, lo, hi) in enumerate(panels):
            ax = axes[row, col]
            im = ax.imshow(field, aspect="auto", cmap=cmap, origin="upper",
                           extent=extent, vmin=lo, vmax=hi)
            ax.set_title(title, fontweight="bold", **FS)
            ax.set_ylabel("Depth (km)" if col == 0 else "", **FS)
            if row == 2:
                ax.set_xlabel("Distance (km)", **FS)
            plt.colorbar(im, ax=ax, fraction=0.035, pad=0.02)

    fig.suptitle(f"{method} uncertainty on Marmousi ({exp})",
                 fontweight="bold", fontsize=14)
    fig.tight_layout()
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"保存: {out_path}")


def _draw_calibration(plt, out_path: Path, method: str, report: dict):
    """校准曲线 + PIT 直方图。"""
    from scipy import stats

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    nominal = np.linspace(0.05, 0.99, 40)

    for col, k in enumerate(PARAMS):
        r = report[k]
        if r.get("n", 0) == 0:
            continue
        z = r["_z"]
        sigma = r["_sigma"]

        # 上排：实际覆盖 vs 名义覆盖
        ax = axes[0, col]
        zq = stats.norm.ppf(0.5 + nominal / 2)
        actual = [(np.abs(z) <= q).mean() for q in zq]
        ax.plot(nominal, actual, "o-", ms=3, lw=1.2,
                label=f"empirical (ECE={r['ece']:.3f})")
        ax.plot([0, 1], [0, 1], "k--", lw=0.8, label="ideal")
        ax.set_xlabel("nominal coverage", **FS)
        ax.set_ylabel("empirical coverage" if col == 0 else "", **FS)
        ax.set_title(f"{PARAM_LABEL[k]}  σ̄={sigma.mean():.4g}", **FS)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7, loc="lower right")

        # 下排：PIT 直方图，均匀才是校准好的
        ax = axes[1, col]
        ax.hist(r["_pit"], bins=20, range=(0, 1), density=True,
                color="steelblue", alpha=0.8)
        ax.axhline(1.0, color="k", ls="--", lw=0.8)
        ax.set_xlabel("PIT", **FS)
        ax.set_ylabel("density" if col == 0 else "", **FS)
        ax.set_title(f"{PARAM_LABEL[k]}  KS={r['pit_ks']:.3f}", **FS)
        ax.grid(alpha=0.25)

    fig.suptitle(f"{method} calibration", fontweight="bold", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"保存: {out_path}")


def _draw_decomposition(plt, out_path: Path, method: str, exp: str,
                        data, result):
    """偶然 / 认知两分量的剖面（仅有分解能力的方法）。"""
    n_h, n_w = result.mean[PARAMS[0]].shape
    extent = section_extent(data, n_h, n_w)

    fig, axes = plt.subplots(3, 3, figsize=(14, 11.5))
    for row, k in enumerate(PARAMS):
        total, alea, epis = result.std[k], result.aleatoric[k], result.epistemic[k]
        hi = np.percentile(total, 99) or 1.0
        share = epis ** 2 / np.maximum(alea ** 2 + epis ** 2, 1e-30)

        panels = (
            (alea, f"{k}: aleatoric σ", "viridis", 0.0, hi),
            (epis, f"{k}: epistemic σ", "viridis", 0.0, hi),
            (share, f"{k}: epistemic share", "magma", 0.0, 1.0),
        )
        for col, (field, title, cmap, lo, h) in enumerate(panels):
            ax = axes[row, col]
            im = ax.imshow(field, aspect="auto", cmap=cmap, origin="upper",
                           extent=extent, vmin=lo, vmax=h)
            ax.set_title(title, fontweight="bold", **FS)
            ax.set_ylabel("Depth (km)" if col == 0 else "", **FS)
            if row == 2:
                ax.set_xlabel("Distance (km)", **FS)
            plt.colorbar(im, ax=ax, fraction=0.035, pad=0.02)

    fig.suptitle(f"{method} uncertainty decomposition ({exp})",
                 fontweight="bold", fontsize=14)
    fig.tight_layout()
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"保存: {out_path}")


def save_uncertainty_figures(out_dir: str | Path, method: str, exp: str,
                             data, result, prefix: str | None = None
                             ) -> list[Path]:
    """出不确定性图并返回路径。结果须带 ``std``。

    结果若另带 ``aleatoric`` / ``epistemic``（Evidential 这类能分解的方法），
    额外出一张分量图。

    ``prefix`` 是文件名干；调用方应传 :func:`inverse.run.slug`，
    与权重文件名保持一致（否则 ``Geo-VBMILE`` 会出现 ``geo_vbmile``
    与 ``geovbmile`` 两套图名）。
    """
    if data.truth is None:
        raise ValueError("不确定性出图需要真值：请用 with_truth=True 组装输入")
    if getattr(result, "std", None) is None:
        raise ValueError("该结果没有 std，无法画不确定性与校准图")

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = prefix or method.lower().replace("-", "_").replace(" ", "_")

    report = audit(result, data.truth)
    plt = setup_agg()
    paths = [out / f"{stem}_uncertainty.png", out / f"{stem}_calibration.png"]
    _draw_sections(plt, paths[0], method, exp, data, result)
    _draw_calibration(plt, paths[1], method, report)

    if getattr(result, "aleatoric", None) is not None and \
            getattr(result, "epistemic", None) is not None:
        dec = out / f"{stem}_decomposition.png"
        _draw_decomposition(plt, dec, method, exp, data, result)
        paths.append(dec)

    return paths


__all__ = ["save_uncertainty_figures"]