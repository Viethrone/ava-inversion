# -*- coding: utf-8 -*-
"""BLI 反演、验证与可视化（一站式）。

分两步，可独立执行
------------------
1. **solve**：在整个剖面上求解并存下结果 ``outputs/inverse/bli_<exp>.npz``
2. **plot**：从结果文件出图，不重算

这样全剖面反演（约 3 小时）只需做一次，之后重画图是秒级的。

用法
----
```bash
# 全流程（会先求解再出图）
python -m inverse.methods.bli.run_bli --exp exp_s30

# 只出图（需已有结果文件）
python -m inverse.methods.bli.run_bli --exp exp_s30 --plot-only

# 先小规模验证流程（7 道，约 40 秒）
python -m inverse.methods.bli.run_bli --exp exp_s30 --stride 200

# 自定义先验强度
python -m inverse.methods.bli.run_bli --prior-std 0.18 0.29 0.10
```

输出
----
``outputs/inverse/bli_<exp>.npz``
    反演结果：``pred_*`` / ``std_*`` / ``truth_*`` / ``low_*``（物理量纲）
``outputs/experiments/<exp>/figures/bli_sections.png``
    低频 / 真值 / 预测 / 残差 四列
``outputs/experiments/<exp>/figures/bli_traces.png``
    三个位置的单道对比与 95% 置信区间
``outputs/experiments/<exp>/figures/bli_uncertainty.png``
    后验标准差剖面
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

ROOT = Path(__file__).resolve().parents[4]
OUT_RES = ROOT / "outputs" / "inverse"
# 图按实验分目录（与 inverse.run 的 figure_dir 保持一致）
FIG_ROOT = ROOT / "outputs" / "experiments"

KEYS = ("vp", "vs", "rho")
LABEL = {"vp": "$V_p$ (m/s)", "vs": "$V_s$ (m/s)",
         "rho": "$\\rho$ (g/cm$^3$)"}
FS = {"size": 9}


# ================================================================ 求解
def solve(exp: str, stride: int = 1, cfg: dict | None = None) -> Path:
    """在整个剖面上求解 BLI 并保存结果。

    Parameters
    ----------
    exp : str
        实验数据集名。
    stride : int
        抽道间隔；``1`` 为全部道。
    cfg : dict, optional
        传给 :class:`BLIEvaluator` 的配置（``prior_std`` / ``noise_var``）。
    """
    from inverse.dataset import ExperimentDataset
    from inverse.methods.bli import evaluator as _ev

    ds = ExperimentDataset(exp, split="test")
    n_all = ds.seismic.shape[2]
    idx = list(range(0, n_all, stride))
    print(f"{exp}: {len(idx)} / {n_all} 道 (stride={stride})")

    # 解析方法的算子是物理量纲的：必须用父数据集的原始 syn。
    # 归一化流程含分位裁剪 + log1p（二者不可逆），de-normalize 也恢复不了
    # 被削平的强反射峰。
    data = ds.as_input(with_truth=True, max_traces=len(idx), stride=stride,
                       raw_seismic=True)
    kind = (cfg or {}).get("solver", "closed")
    init_kind = (cfg or {}).get("dls_init", "lowfreq")
    if kind == "closed":
        cls = _ev.BLIEvaluator
    elif init_kind == "closed":
        cls = _ev.BLIDLSEvaluatorClosedInit
    else:
        cls = _ev.BLIDLSEvaluator
    ev = cls(cfg=cfg or {}, device="cpu")
    ev.load()

    t0 = time.time()
    res = ev.predict(data)
    el = time.time() - t0
    print(f"耗时 {el:.1f}s ({el / len(idx) * 1000:.0f} ms/道)")

    OUT_RES.mkdir(parents=True, exist_ok=True)
    # 抽道试跑不要覆盖全剖面结果：stride>1 时文件名带后缀
    if kind == "closed":
        tag = ""
    elif init_kind == "closed":
        tag = "_dls_closed"
    else:
        tag = "_dls"
    suffix = ("" if stride == 1 else f"_stride{stride}") + tag
    out = OUT_RES / f"bli_{exp}{suffix}.npz"
    payload = {"angles": np.array(data.angles), "dz": data.dz,
               "dx": data.dx, "traces": np.array(idx),
               # 审计字段：证明"逐道真算"，而不是抽样推算
               "solver": np.array([kind]), "elapsed_s": np.array([el]),
               "n_traces": np.array([len(idx)]),
               "per_trace_ms": np.array([el / max(len(idx), 1) * 1000])}
    if res.meta.get("iters"):
        payload["iters"] = np.array(res.meta["iters"], dtype=np.int32)
    for k in KEYS:
        payload[f"truth_{k}"] = data.truth[k]
        payload[f"low_{k}"] = data.lowfreq[k]
        payload[f"pred_{k}"] = res.mean[k]
        payload[f"std_{k}"] = res.std[k]
    np.savez_compressed(out, **payload)
    print(f"保存: {out}")
    return out


# ================================================================ 绘图
def plot(exp: str, path: Path) -> None:
    """从结果文件出三张图并打印指标。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = np.load(path)
    # 图名后缀直接取权重文件名里 exp 之后的部分：
    #   bli_exp_s30                        -> ""            （closed）
    #   bli_exp_s30_dls                    -> "_dls"
    #   bli_exp_s30_stride200_dls_closed   -> "_stride200_dls_closed"
    # 早前用正则只匹配 "_stride<N>"，导致全剖面的 DLS 图覆盖了 closed 的图。
    stem = Path(path).stem
    suf = stem.split(exp, 1)[1] if exp in stem else ""
    dz, dx = float(d["dz"]), float(d["dx"])
    traces = d["traces"]
    nz, nx = d["truth_vp"].shape
    x_km = traces * dx / 1000.0
    z_km = nz * dz / 1000.0
    ext = [x_km[0], x_km[-1], z_km, 0]
    z = np.arange(nz) * dz / 1000.0

    out_dir = FIG_ROOT / exp / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------- 图 1
    fig, axes = plt.subplots(3, 4, figsize=(19, 11.5))
    for r, k in enumerate(KEYS):
        truth, pred = d[f"truth_{k}"], d[f"pred_{k}"]
        low, resid = d[f"low_{k}"], pred - truth
        vmin, vmax = np.percentile(truth, [1, 99])
        rv = np.percentile(np.abs(resid), 99) or 1.0

        panels = [
            (low, "low-frequency", "jet", vmin, vmax),
            (truth, "true model", "jet", vmin, vmax),
            (pred, "BLI prediction", "jet", vmin, vmax),
            (resid, "residual (pred - true)", "RdBu_r", -rv, rv),
        ]
        for c, (dat, title, cmap, lo_, hi_) in enumerate(panels):
            ax = axes[r, c]
            im = ax.imshow(dat, aspect="auto", cmap=cmap, origin="upper",
                           extent=ext, vmin=lo_, vmax=hi_)
            ax.set_title(f"{k}: {title}", fontweight="bold", **FS)
            ax.set_ylabel("Depth (km)" if c == 0 else "", **FS)
            if r == 2:
                ax.set_xlabel("Distance (km)", **FS)
            plt.colorbar(im, ax=ax, fraction=0.032, pad=0.02)

    fig.suptitle(f"BLI on Marmousi ({exp})", fontweight="bold", fontsize=14)
    fig.tight_layout()
    out = out_dir / f"bli{suf}_sections.png"
    fig.savefig(out, dpi=115, bbox_inches="tight")
    plt.close(fig)
    print(f"保存: {out}")

    # ---------------------------------------------------------- 图 2
    fig, axes = plt.subplots(3, 3, figsize=(14, 12))
    picks = [nx // 6, nx // 2, 5 * nx // 6]

    for r, k in enumerate(KEYS):
        truth, pred = d[f"truth_{k}"], d[f"pred_{k}"]
        std, low = d[f"std_{k}"], d[f"low_{k}"]
        for c, ti in enumerate(picks):
            ax = axes[r, c]
            ax.plot(truth[:, ti], z, "k-", lw=1.5, label="true")
            ax.plot(pred[:, ti], z, "r-", lw=1.2, label="BLI")
            ax.plot(low[:, ti], z, "b--", lw=0.9, label="low-freq")
            ax.fill_betweenx(z, pred[:, ti] - 1.96 * std[:, ti],
                             pred[:, ti] + 1.96 * std[:, ti],
                             color="r", alpha=0.18, label="95% CI")
            ax.invert_yaxis()
            ax.set_xlabel(LABEL[k], **FS)
            ax.set_ylabel("Depth (km)" if c == 0 else "", **FS)
            ax.set_title(f"trace {traces[ti]}", fontweight="bold", **FS)
            ax.grid(alpha=0.25)
            if r == 0 and c == 0:
                ax.legend(fontsize=7, loc="lower right")

    fig.suptitle("BLI single-trace comparison", fontweight="bold", fontsize=13)
    fig.tight_layout()
    out = out_dir / f"bli{suf}_traces.png"
    fig.savefig(out, dpi=115, bbox_inches="tight")
    plt.close(fig)
    print(f"保存: {out}")

    # ---------------------------------------------------------- 图 3
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    for i, k in enumerate(KEYS):
        ax = axes[i]
        im = ax.imshow(d[f"std_{k}"], aspect="auto", cmap="magma",
                       origin="upper", extent=ext)
        ax.set_title(f"{k}: posterior std", fontweight="bold", **FS)
        ax.set_xlabel("Distance (km)", **FS)
        ax.set_ylabel("Depth (km)" if i == 0 else "", **FS)
        plt.colorbar(im, ax=ax, fraction=0.032, pad=0.02)
    fig.suptitle("BLI uncertainty", fontweight="bold", fontsize=13)
    fig.tight_layout()
    out = out_dir / f"bli{suf}_uncertainty.png"
    fig.savefig(out, dpi=115, bbox_inches="tight")
    plt.close(fig)
    print(f"保存: {out}")

    # ---------------------------------------------------------- 指标
    print(f"\n{'参数':<6}{'PCC':>8}{'相对误差':>10}{'RMSE':>10}"
          f"{'平均 std':>10}{'95% 覆盖':>10}")
    print("-" * 56)
    for k in KEYS:
        p, t, sd = d[f"pred_{k}"], d[f"truth_{k}"], d[f"std_{k}"]
        pcc = np.corrcoef(p.ravel(), t.ravel())[0, 1]
        rel = np.mean(np.abs(p - t) / np.maximum(np.abs(t), 1e-6))
        rmse = np.sqrt(np.mean((p - t) ** 2))
        cover = np.mean(np.abs(p - t) <= 1.96 * sd)
        print(f"{k:<6}{pcc:>8.3f}{rel:>10.3f}{rmse:>10.1f}"
              f"{sd.mean():>10.1f}{cover:>10.1%}")


# ================================================================ 入口
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="BLI 反演与可视化")
    ap.add_argument("--exp", default="exp_s30")
    ap.add_argument("--solver", default=None,
                    choices=["closed", "dls"],
                    help="closed = 闭式高斯后验（bli-closed）；"
                         "dls = 在精确 Zoeppritz 上做阻尼最小二乘（bli-dls）。"
                         "省略时取 --cfg 里的 solver，再无则 closed")
    ap.add_argument("--init", default=None, choices=["lowfreq", "closed"],
                    help="dls 的初值：lowfreq（默认，低频模型）或 closed（闭式解）")
    ap.add_argument("--stride", type=int, default=1,
                    help="抽道间隔（1 = 全部道）")
    ap.add_argument("--plot-only", action="store_true",
                    help="只出图，不重算")
    ap.add_argument("--prior-std", type=float, nargs=3, default=None,
                    metavar=("VP", "VS", "RHO"),
                    help="逐参数先验标准差")
    ap.add_argument("--noise-var", type=float, default=None,
                    help="观测噪声方差；省略则按道集方差自适应")
    # 最常用的四个 cfg 键给一等公民开关：PowerShell 下传 JSON 需要转义双引号，
    # 容易踩坑（--cfg '{"a":1}' 会被剥掉引号），所以常用项直接做成独立参数。
    ap.add_argument("--dls-iters", type=int, default=None, metavar="N",
                    help="DLS 最大迭代次数（默认 3）")
    ap.add_argument("--dls-tol", type=float, default=None, metavar="TOL",
                    help="DLS 相对目标下降停止阈值（默认 3e-3）")
    ap.add_argument("--mask-top", type=int, default=None, metavar="N",
                    help="顶部屏蔽采样数（默认子波主瓣 half//2；0 表示不屏蔽）")
    ap.add_argument("--progress-every", type=int, default=None, metavar="N",
                    help="每多少道打一行进度（默认 200；0 = 不打印）")
    ap.add_argument("--cfg", default=None, metavar="JSON",
                    help="其余配置，JSON 覆盖。可用键：dls_iters(默认 3)、"
                         "dls_tol(3e-3)、mask_top_samples(默认子波主瓣)、"
                         "progress_every(200)、f0、wavelet、prior_std、"
                         "noise_var、solver、dls_init。"
                         "例: --cfg {\"dls_iters\": 5, \"progress_every\": 50}")
    args = ap.parse_args(argv)

    # 优先级：--cfg 打底 → 显式命令行开关覆盖 → 方法默认值兜底
    cfg: dict = {}
    if args.cfg:
        try:
            cfg = json.loads(args.cfg)
        except json.JSONDecodeError as exc:
            ap.error(f"--cfg 不是合法 JSON：{exc}")
        if not isinstance(cfg, dict):
            ap.error("--cfg 必须是 JSON 对象，如 '{\"dls_iters\":5}'")
    if args.prior_std:
        cfg["prior_std"] = tuple(args.prior_std)
    if args.noise_var is not None:
        cfg["noise_var"] = args.noise_var
    if args.dls_iters is not None:
        cfg["dls_iters"] = args.dls_iters
    if args.dls_tol is not None:
        cfg["dls_tol"] = args.dls_tol
    if args.mask_top is not None:
        cfg["mask_top_samples"] = args.mask_top
    if args.progress_every is not None:
        cfg["progress_every"] = args.progress_every
    if args.solver:
        cfg["solver"] = args.solver
    if args.init:
        cfg["dls_init"] = args.init
    cfg.setdefault("solver", "closed")
    cfg.setdefault("dls_init", "lowfreq")

    tag = ("" if cfg["solver"] == "closed" else
           ("_dls_closed" if cfg["dls_init"] == "closed" else "_dls"))
    suffix = ("" if args.stride == 1 else f"_stride{args.stride}") + tag
    path = OUT_RES / f"bli_{args.exp}{suffix}.npz"
    print(f"  配置: solver={cfg['solver']} init={cfg['dls_init']} "
          f"iters={cfg.get('dls_iters', 3)} tol={cfg.get('dls_tol', 3e-3)} "
          f"mask_top={cfg.get('mask_top_samples', 'auto')} "
          f"progress={cfg.get('progress_every', 200)}")
    if args.plot_only:
        if not path.exists():
            print(f"结果不存在: {path}，请先运行求解")
            return 1
    else:
        path = solve(args.exp, args.stride, cfg)

    plot(args.exp, path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())