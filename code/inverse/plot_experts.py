# -*- coding: utf-8 -*-
"""混合专家（MoE）的专家分配可视化。

适用对象：``provides_moe = True`` 的方法。``InversionResult`` 里

- ``gating``：``(K, H, W)`` 逐像素专家概率，K 个和为 1
- ``experts``：``(K, 3, H, W)`` 各专家自己的三参数图（参数序同 ``PARAMS``）

产出 ``<prefix>_experts.png``，3 行 × K 列：

| 行 | 内容 |
|----|------|
| 1 | 硬分配 ``argmax z_k`` / 门控熵 / 专家间分歧 ``std_k μ_vp`` |
| 2 | 各专家 ``z_k − 1/K``（偏离均匀分布的量） |
| 3 | 各专家 ``μ_vp``（共用色标） |

三点版式经验
------------
1. **纵横比**：剖面是 17 km × 3.05 km，宽高比 5.6:1。用 ``aspect="auto"`` 时必须
   让每张子图约 4.9×2.3 英寸（垂向放大约 2.8 倍），否则会被拉成近似方形。
2. **z_k 要画偏离量**：门控通常在 ``1/K`` 附近浮动百分之几，直接画 0–1 是一片
   平色；画 ``z_k − 1/K`` 才看得见结构。
3. **注释只用英文**：等宽字体没有中文字形，中文会渲染成方块。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .plot_common import section_extent, setup_agg
from .uncertainty import PARAMS

FS = {"size": 9}
DPI = 115


def save_expert_figures(out_dir: str | Path, method: str, exp: str,
                        data, result, prefix: str | None = None) -> list[Path]:
    """出专家分配图并返回路径；结果没有门控时返回空列表。"""
    gating = getattr(result, "gating", None)
    experts = getattr(result, "experts", None)
    if gating is None or experts is None:
        return []

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = prefix or method.lower().replace("-", "_").replace(" ", "_")

    gate = np.asarray(gating, dtype=np.float64)
    if gate.ndim == 2:                      # 单专家或漏了 K 轴
        gate = gate[None]
    expert_arr = np.asarray(experts, dtype=np.float64)
    if expert_arr.ndim == 3:                # 只有单参数
        expert_arr = expert_arr[:, None]

    k_eff = gate.shape[0]
    ks = list(range(k_eff))
    n_h, n_w = gate.shape[1:]
    extent = section_extent(data, n_h, n_w)

    # 归一化熵：0 = 决断（单一专家），1 = K 个专家平分
    ent = -(gate * np.log(np.clip(gate, 1e-12, 1.0))).sum(axis=0) / np.log(k_eff)
    hard = gate.argmax(axis=0)

    p0 = 0                                  # PARAMS[0] = vp
    stack = expert_arr[:, p0]               # (K, H, W)
    spread = stack.std(axis=0)

    from matplotlib.colors import BoundaryNorm, ListedColormap

    plt = setup_agg()
    # 每张约 4.9×2.3 英寸：宽高比 ~2，相当于垂向放大 2.8 倍
    fig, axes = plt.subplots(3, k_eff, figsize=(4.9 * k_eff, 8.6))
    fig.suptitle(f"{method} expert partition on Marmousi ({exp})",
                 fontweight="bold", fontsize=14)

    def panel(ax, field, title, cmap, lo=None, hi=None, kind="cont",
              tick_labels=None):
        if kind == "hard":
            norm = BoundaryNorm(np.arange(-0.5, k_eff + 0.5), k_eff)
            im = ax.imshow(field, aspect="auto", origin="upper", extent=extent,
                           cmap=cmap, interpolation="nearest", norm=norm)
        else:
            im = ax.imshow(field, aspect="auto", origin="upper", extent=extent,
                           cmap=cmap, vmin=lo, vmax=hi, interpolation="nearest")
        ax.set_title(title, fontweight="bold", **FS)
        ax.set_ylabel("Depth (km)", **FS)
        ax.set_xlabel("Distance (km)", **FS)
        ticks = range(k_eff) if kind == "hard" else None
        cb = plt.colorbar(im, ax=ax, fraction=0.038, pad=0.02, ticks=ticks)
        if tick_labels:
            cb.ax.set_yticklabels(tick_labels, fontsize=8)
        return im

    # ---------------- 第 1 行
    cmap_hard = ListedColormap(plt.cm.tab10(np.arange(k_eff) / 10.0))
    panel(axes[0, 0], hard, "hard assignment  argmax $z_k$",
          cmap_hard, kind="hard", tick_labels=[f"K{k}" for k in ks])

    if k_eff >= 2:
        e_lo = min(0.9, float(np.percentile(ent, 1)))
        panel(axes[0, 1], ent,
              f"gate entropy (mean {ent.mean():.3f}, min {ent.min():.3f})",
              "magma", e_lo, 1.0)
    if k_eff >= 3:
        d_hi = float(np.percentile(spread, 99)) or 1.0
        panel(axes[0, 2], spread,
              f"expert spread  std$_k\\,\\mu_{{{PARAMS[p0]}}}$",
              "viridis", 0.0, d_hi)
    for j in range(min(3, k_eff), k_eff):
        axes[0, j].axis("off")

    # ---------------- 第 2 行：z_k − 1/K
    dev = gate - 1.0 / k_eff
    dev_hi = float(np.percentile(np.abs(dev), 99.5)) or 1e-3
    for j, k in enumerate(ks):
        panel(axes[1, j], dev[j], f"$z_{{{k}}}-1/K$  (K{k})",
              "RdBu_r", -dev_hi, dev_hi)

    # ---------------- 第 3 行：各专家 μ
    lo = float(np.percentile(stack, 1))
    hi2 = float(np.percentile(stack, 99))
    for j, k in enumerate(ks):
        panel(axes[2, j], expert_arr[k, p0],
              f"expert K{k}: $\\mu_{{{PARAMS[p0]}}}$", "jet", lo, hi2)

    # ---------------- 统计摘要（图外底部留白）
    lines = [f"{method}  ({exp})"]
    for kk in ks:
        share = float((hard == kk).mean())
        lines.append(f"K{kk}  argmax {share * 100:5.1f}%"
                     f"   mean z {float(gate[kk].mean()):.4f}"
                     f"   std z {float(gate[kk].std()):.4f}")
    lines += ["",
              f"gate entropy  mean {float(ent.mean()):.4f}"
              f"  min {float(ent.min()):.4f}",
              f"deviation from 1/K  rms {float(np.sqrt((dev ** 2).mean())):.4f}"
              f"  max {float(np.abs(dev).max()):.4f}",
              f"expert spread $\\mu_{{{PARAMS[p0]}}}$  median "
              f"{float(np.median(spread)):.4f}"
              f"  99% {float(np.percentile(spread, 99)):.4f}"]
    fig.text(0.01, 0.005, "\n".join(lines), va="bottom", ha="left",
             fontsize=8.5, family="monospace", linespacing=1.45)

    fig.tight_layout(rect=(0, 0.20, 1, 0.95))
    path = out / f"{stem}_experts.png"
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return [path]


__all__ = ["save_expert_figures"]