# -*- coding: utf-8 -*-
"""各深度反演方法共用的结果出图。

一个方法跑完 :meth:`~inverse.base.Evaluator.predict` 之后，把
``(data, result)`` 交给 :func:`save_result_figures` 即可得到两张图：

- ``<method>_sections.png``：低频 / 真值 / 预测 / 残差 四列 × 三参数
- ``<method>_traces.png``：三参数 × 三道，真值 / 预测 / 低频三条曲线

只做可视化，不参与任何指标计算——指标走 :mod:`inverse.util`。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .plot_common import section_extent, setup_agg

PARAMS = ("vp", "vs", "rho")
PARAM_LABEL = {"vp": "$V_p$ (m/s)",
               "vs": "$V_s$ (m/s)",
               "rho": r"$\rho$ (g/cm$^3$)"}
FS = {"size": 9}
DPI = 115


def _draw_sections(plt, out_path: Path, method: str, exp: str,
                   data, result) -> None:
    """四列剖面：低频、真值、预测、残差。"""
    n_h, n_w = result.mean[PARAMS[0]].shape
    extent = section_extent(data, n_h, n_w)

    fig, axes = plt.subplots(3, 4, figsize=(19, 11.5))
    for row, k in enumerate(PARAMS):
        truth = data.truth[k]
        pred = result.mean[k]
        resid = pred - truth
        vmin, vmax = np.percentile(truth, [1, 99])
        rmax = np.percentile(np.abs(resid), 99) or 1.0

        panels = (
            (data.lowfreq[k], "low-frequency", "jet", vmin, vmax),
            (truth, "true model", "jet", vmin, vmax),
            (pred, f"{method} prediction", "jet", vmin, vmax),
            (resid, "residual (pred - true)", "RdBu_r", -rmax, rmax),
        )
        for col, (field, title, cmap, lo, hi) in enumerate(panels):
            ax = axes[row, col]
            im = ax.imshow(field, aspect="auto", cmap=cmap, origin="upper",
                           extent=extent, vmin=lo, vmax=hi)
            ax.set_title(f"{k}: {title}", fontweight="bold", **FS)
            ax.set_ylabel("Depth (km)" if col == 0 else "", **FS)
            if row == 2:
                ax.set_xlabel("Distance (km)", **FS)
            plt.colorbar(im, ax=ax, fraction=0.032, pad=0.02)

    fig.suptitle(f"{method} on Marmousi ({exp})", fontweight="bold",
                 fontsize=14)
    fig.tight_layout()
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"保存: {out_path}")


def _draw_traces(plt, out_path: Path, method: str, data, result) -> None:
    """三参数 × 三道：真值 / 预测 / 低频。"""
    n_h, n_w = result.mean[PARAMS[0]].shape
    z = np.arange(n_h) * data.dz / 1000.0
    picks = [n_w // 6, n_w // 2, 5 * n_w // 6]

    fig, axes = plt.subplots(3, 3, figsize=(14, 12))
    for row, k in enumerate(PARAMS):
        truth, pred, low = data.truth[k], result.mean[k], data.lowfreq[k]
        for col, pick in enumerate(picks):
            ax = axes[row, col]
            ax.plot(truth[:, pick], z, "k-", lw=1.5, label="true")
            ax.plot(pred[:, pick], z, "r-", lw=1.2, label=method)
            ax.plot(low[:, pick], z, "b--", lw=0.9, label="low-freq")
            ax.invert_yaxis()
            ax.set_xlabel(PARAM_LABEL[k], **FS)
            ax.set_ylabel("Depth (km)" if col == 0 else "", **FS)
            ax.set_title(f"trace {pick}", fontweight="bold", **FS)
            ax.grid(alpha=0.25)
            if row == 0 and col == 0:
                ax.legend(fontsize=7, loc="lower right")

    fig.suptitle(f"{method} single-trace comparison", fontweight="bold",
                 fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"保存: {out_path}")


def save_result_figures(out_dir: str | Path, method: str, exp: str,
                        data, result, prefix: str | None = None) -> list[Path]:
    """出两张图并返回路径。

    Parameters
    ----------
    out_dir : 输出目录（通常是 ``outputs/experiments/<exp>/figures``）。
    method : 图上显示的方法名。
    exp : 数据集名，写进标题。
    data : :class:`~inverse.base.InversionInput`，需带 ``truth``。
    result : :class:`~inverse.base.InversionResult`。
    prefix : 文件名前缀，默认用方法名转小写、``-`` 换 ``_``。
    """
    if data.truth is None:
        raise ValueError("出图需要真值：请用 with_truth=True 组装输入")

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = prefix or method.lower().replace("-", "_")

    plt = setup_agg()
    sec = out / f"{stem}_sections.png"
    trc = out / f"{stem}_traces.png"
    _draw_sections(plt, sec, method, exp, data, result)
    _draw_traces(plt, trc, method, data, result)
    return [sec, trc]


__all__ = ["PARAMS", "PARAM_LABEL", "save_result_figures"]