# -*- coding: utf-8 -*-
"""实验准备：归一化 + 划分训练/验证/测试道。

流程
----
1. 读取下采样数据集（``vp`` / ``vs`` / ``den`` / ``syn``）
2. 选择低频模型数据集（可配置 sigma）
3. 归一化：分位数裁剪 + zscore（见下）
4. 抽取伪井：从剖面中选若干道作训练道与验证道
5. 整个剖面作为测试集
6. 落盘为可训练格式

归一化策略
----------
纯 zscore 在道集上不合适：地震振幅呈长尾分布，少数强振幅把标准差拉高，
弱反射被压成接近零。改为：**先按分位数裁剪，再用裁剪后数据的统计量做
zscore**：:

    lo, hi = percentile(x, [q_low, q_high])
    x_clip = clip(x, lo, hi)
    mean, std = mean(x_clip), std(x_clip)
    x_norm = (x_clip - mean) / std

统计量按**通道**计算，形状 ``(C,1,1)`` 以便对 ``(C,H,W)`` 广播。

- ``seismic``：6 个角度道集，按角度分别统计；默认 ``q = (0.1, 99.9)``
- ``target``：vp / vs / den 三参数，分别统计；默认不裁剪（``q = (0, 100)``），
  因为物性参数没有离群点
- ``target_low``：低频模型用 **target 的统计量**归一化，保证同一量纲空间

产出
----
```
data/<exp_name>/
├── seismic.npy        (6, nz, nx)  float32  归一化道集
├── target.npy         (3, nz, nx)  float32  归一化真值
├── target_low.npy     (3, nz, nx)  float32  归一化低频
├── norm_stats.json    mean/std/clip 边界，每通道
├── splits/{train,val,test}.txt
└── meta.json
```
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

ROOT = Path(__file__).resolve().parent.parent.parent
DATA = ROOT / "data"

PARAMS = ("vp", "vs", "den")


# ================================================================ 归一化
def fit_norm(cube: np.ndarray, q_low: float = 0.0, q_high: float = 100.0,
             compress: float = 0.0, eps: float = 1e-8) -> dict:
    """按通道拟合归一化参数。

    两种模式
    --------
    **zscore**（``compress=0``）
        可选先按分位数裁剪，再做 ``(x - mean) / std``。

    **zscore + log1p 压缩**（``compress > 0``）
        先 zscore 得到 ``z``，再用 ``sign(z)·log1p(|z|·k)`` 压缩动态范围，
        然后对压缩结果再 zscore 一次。

        为什么需要压缩：地震振幅呈长尾分布，强反射可达标准差的 30 倍。
        纯 zscore 后范围是 ±30，网络难以训练；分位数裁剪虽能压范围，
        但会**切掉强反射**，破坏振幅之间的物理关系（反演方法正依赖这一
        关系）。``log1p`` 是单调变换，完整保留大小顺序与相对强弱，只是
        压低极端值的占比。

    Parameters
    ----------
    cube : (C, H, W)
        多通道数据。
    q_low, q_high : float
        裁剪分位（百分位）。``(0, 100)`` 表示不裁剪。
    compress : float
        log1p 压缩系数 ``k``；``0`` 表示不压缩。

    Returns
    -------
    dict
        含 ``mean`` / ``std``（最终归一化用）、``mean_z`` / ``std_z``
        （中间 zscore 用，仅 ``compress > 0`` 时存在）、``lo`` / ``hi``、
        ``compress``。
    """
    a = np.asarray(cube, dtype=np.float64)
    axes = tuple(range(1, a.ndim))

    # ---- 1. 裁剪
    if q_low <= 0.0 and q_high >= 100.0:
        lo = a.min(axis=axes, keepdims=True)
        hi = a.max(axis=axes, keepdims=True)
    else:
        lo = np.percentile(a, q_low, axis=axes, keepdims=True)
        hi = np.percentile(a, q_high, axis=axes, keepdims=True)
    clipped = np.clip(a, lo, hi)

    # ---- 2. 第一次 zscore
    mean_z = clipped.mean(axis=axes, keepdims=True)
    std_z = np.maximum(clipped.std(axis=axes, keepdims=True), eps)

    out = {
        "lo": lo.astype(np.float32),
        "hi": hi.astype(np.float32),
        "compress": float(compress),
    }

    if compress <= 0:
        out["mean"] = mean_z.astype(np.float32)
        out["std"] = std_z.astype(np.float32)
        return out

    # ---- 3. log1p 压缩后再 zscore
    z = (clipped - mean_z) / std_z
    s = np.sign(z) * np.log1p(np.abs(z) * compress)
    out["mean_z"] = mean_z.astype(np.float32)
    out["std_z"] = std_z.astype(np.float32)
    out["mean"] = s.mean(axis=axes, keepdims=True).astype(np.float32)
    out["std"] = np.maximum(s.std(axis=axes, keepdims=True),
                            eps).astype(np.float32)
    return out


def apply_norm(x: np.ndarray, p: dict) -> np.ndarray:
    """按拟合参数归一化（裁剪 → 可选压缩 → zscore）。"""
    a = np.clip(np.asarray(x, dtype=np.float32), p["lo"], p["hi"])
    k = float(p.get("compress", 0.0))

    if k > 0:
        z = (a - p["mean_z"]) / p["std_z"]
        a = np.sign(z) * np.log1p(np.abs(z) * k)

    return ((a - p["mean"]) / p["std"]).astype(np.float32)


def invert_norm(xn: np.ndarray, p: dict) -> np.ndarray:
    """归一化 → 原始振幅（``apply_norm`` 的逆）。"""
    a = np.asarray(xn, dtype=np.float64) * p["std"] + p["mean"]
    k = float(p.get("compress", 0.0))

    if k > 0:
        # 反 log1p：s = sign(z)·log1p(|z|k)  =>  |z| = (exp(|s|)-1)/k
        a = np.sign(a) * np.expm1(np.abs(a)) / k
        a = a * p["std_z"] + p["mean_z"]

    return a.astype(np.float32)


def describe(name: str, x: np.ndarray, xn: np.ndarray, p: dict) -> str:
    """单行描述某通道归一化前后的分布。"""
    return (f"    {name}: 原始 [{x.min():+.4g}, {x.max():+.4g}] → "
            f"裁剪 [{float(p['lo'].ravel()[0]):+.4g}, "
            f"{float(p['hi'].ravel()[0]):+.4g}] → "
            f"归一化 [{xn.min():+.2f}, {xn.max():+.2f}]")


# ================================================================ 抽道
def select_traces(nx: int, n_train: int, n_val: int,
                  mode: str = "uniform", seed: int = 0) -> tuple[list, list]:
    """选训练道与验证道。

    Parameters
    ----------
    mode : {"uniform", "random"}
        ``uniform`` 在横向均匀铺开（覆盖全区）；
        ``random`` 随机抽（换种子得到不同划分）。
    """
    total = n_train + n_val
    if total >= nx:
        raise ValueError(f"请求 {total} 道但横向只有 {nx} 道")

    if mode == "uniform":
        margin = max(int(nx * 0.02), 1)
        idx = np.unique(np.linspace(margin, nx - 1 - margin,
                                    total).round().astype(int))
    elif mode == "random":
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(nx, size=total, replace=False))
    else:
        raise KeyError(f"未知抽道方式 {mode!r}")

    # 验证道从训练道里等间隔抽，剩下的作训练道
    step = max(len(idx) // max(n_val, 1), 1)
    val = [int(v) for v in idx[::step]][:n_val]
    train = [int(i) for i in idx if int(i) not in set(val)]
    return train, val


# ================================================================ 主流程
def build(exp_name: str = "exp_s30",
          sub_dataset: str = "marmousi2_sub",
          lowfreq_dataset: str = "marmousi2_lowf_s30",
          n_train: int = 12, n_val: int = 5,
          mode: str = "uniform", seed: int = 0,
          seismic_q: tuple[float, float] = (0.0, 100.0),
          target_q: tuple[float, float] = (0.0, 100.0),
          seismic_compress: float = 8.0,
          out_root: Path | None = None) -> Path:
    """构建实验数据集。

    Parameters
    ----------
    exp_name : str
        输出目录名。
    sub_dataset : str
        下采样数据集名（含 vp/vs/den/syn）。
    lowfreq_dataset : str
        低频模型数据集名（含 low_vp/low_vs/low_den）。
    n_train, n_val : int
        训练/验证道数。
    mode : {"uniform", "random"}
        抽道方式。
    seismic_q : (float, float)
        道集裁剪分位。
    target_q : (float, float)
        物性参数裁剪分位，默认不裁剪。

    Returns
    -------
    Path
        输出目录。
    """
    out_dir = (out_root or DATA) / exp_name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "splits").mkdir(exist_ok=True)

    # ---------------- 1. 读数据
    print("[1] 读取数据")
    src = np.load(DATA / sub_dataset / f"{sub_dataset}.npz")
    low = np.load(DATA / lowfreq_dataset / f"{lowfreq_dataset}.npz")

    syn = np.asarray(src["syn"], dtype=np.float32)
    target = np.stack([src[k] for k in PARAMS]).astype(np.float32)

    lk = [f"low_{k}" for k in PARAMS]
    missing = [k for k in lk if k not in low.files]
    if missing:
        raise KeyError(f"{lowfreq_dataset} 缺少 {missing}")
    target_low = np.stack([low[k] for k in lk]).astype(np.float32)

    n_ang, nz, nx = syn.shape
    print(f"    seismic {syn.shape}, target {target.shape}")
    print(f"    lowfreq {lowfreq_dataset}, {target_low.shape}")

    # ---------------- 2. 归一化
    print("[2] 归一化（裁剪 + zscore）")
    print(f"    seismic 分位 {seismic_q}, target 分位 {target_q}")

    sp = fit_norm(syn, *seismic_q, compress=seismic_compress)
    tp = fit_norm(target, *target_q)

    seismic_n = apply_norm(syn, sp)
    target_n = apply_norm(target, tp)
    # 低频用 target 的参数，保证与真值同一归一化空间
    target_low_n = apply_norm(target_low, tp)

    for i in range(n_ang):
        sl = slice(i, i + 1)
        print(describe(f"angle{i}", syn[i], seismic_n[i],
                       {"lo": sp["lo"][sl], "hi": sp["hi"][sl],
                        "mean": sp["mean"][sl], "std": sp["std"][sl]}))
    for i, k in enumerate(PARAMS):
        sl = slice(i, i + 1)
        print(describe(k, target[i], target_n[i],
                       {"lo": tp["lo"][sl], "hi": tp["hi"][sl],
                        "mean": tp["mean"][sl], "std": tp["std"][sl]}))

    # ---------------- 3. 抽道
    print(f"[3] 抽道 ({mode}): 训练 {n_train} / 验证 {n_val} / 测试全剖面 {nx}")
    train, val = select_traces(nx, n_train, n_val, mode=mode, seed=seed)
    test = list(range(nx))
    print(f"    训练 {len(train)} 道, 范围 [{min(train)}, {max(train)}]")
    print(f"    验证 {len(val)} 道, 位置 {val[:8]}{'...' if len(val) > 8 else ''}")
    print(f"    测试 {len(test)} 道（全剖面）")

    # ---------------- 4. 保存
    print("[4] 保存")
    np.save(out_dir / "seismic.npy", seismic_n)
    np.save(out_dir / "target.npy", target_n)
    np.save(out_dir / "target_low.npy", target_low_n)

    # 统计量：反归一化需要完整链路。
    #   compress=0 : x = x_norm * std + mean
    #   compress>0 : 先反 log1p（用 mean/std），再反 zscore（用 mean_z/std_z）
    # var 一并给出便于计算不确定性的方差传播。
    def _stats(p: dict) -> dict:
        d = {
            "mean": p["mean"].squeeze().tolist(),
            "std": p["std"].squeeze().tolist(),
            "var": (p["std"] ** 2).squeeze().tolist(),
            "clip_lo": p["lo"].squeeze().tolist(),
            "clip_hi": p["hi"].squeeze().tolist(),
            "compress": float(p.get("compress", 0.0)),
        }
        if "mean_z" in p:                  # 压缩模式才有
            d["mean_z"] = p["mean_z"].squeeze().tolist()
            d["std_z"] = p["std_z"].squeeze().tolist()
        return d

    stats = {
        "method": ("zscore + log1p compression, per channel"
                   if seismic_compress > 0
                   else "zscore, per channel"),
        "seismic": _stats(sp),
        "target": _stats(tp),
        "channels": {"seismic": n_ang, "target": len(PARAMS)},
        "seismic_quantiles": list(seismic_q),
        "seismic_compress": float(seismic_compress),
        "target_quantiles": list(target_q),
        "target_columns": list(PARAMS),
        "note": ("seismic 与 target 的统计量相互独立；"
                 "target_low 复用 target 的 mean/std，保证同一归一化空间"),
    }
    (out_dir / "norm_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    for name, idx in (("train", train), ("val", val), ("test", test)):
        (out_dir / "splits" / f"{name}.txt").write_text(
            "\n".join(str(i) for i in idx) + "\n", encoding="utf-8")
        print(f"    splits/{name}.txt ({len(idx)} 道)")

    sub_meta = json.loads((DATA / sub_dataset / "meta.json")
                          .read_text(encoding="utf-8"))
    meta = {
        "exp_name": exp_name,
        "angles": sub_meta.get("angles"),
        "sub_dataset": sub_dataset,
        "lowfreq_dataset": lowfreq_dataset,
        "shape": [nz, nx],
        "n_angles": n_ang,
        "axis": "depth",
        "dz": sub_meta["dz"],
        "dx": sub_meta["dx"],
        # 子波口径随数据源下传：道集由它合成，反演算子必须与之一致
        "wavelet": sub_meta.get("wavelet"),
        "split": {"n_train": len(train), "n_val": len(val),
                  "n_test": len(test), "mode": mode, "seed": seed},
        "normalization": "quantile clip + zscore",
        "files": {
            "seismic": "seismic.npy",
            "target": "target.npy",
            "target_low": "target_low.npy",
            "stats": "norm_stats.json",
        },
    }
    (out_dir / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n完成: {out_dir}")
    return out_dir


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="实验准备：归一化 + 抽道划分")
    ap.add_argument("--exp", default="exp_s30", help="实验名（输出目录）")
    ap.add_argument("--sub", default="marmousi2_sub")
    ap.add_argument("--lowfreq", default="marmousi2_lowf_s30")
    ap.add_argument("--n-train", type=int, default=12)
    ap.add_argument("--n-val", type=int, default=5)
    ap.add_argument("--mode", default="uniform", choices=["uniform", "random"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seismic-q", type=float, nargs=2, default=[0.0, 100.0],
                    help="道集裁剪分位；默认不裁剪")
    ap.add_argument("--seismic-compress", type=float, default=8.0,
                    help="log1p 压缩系数；0 表示只做 zscore")
    ap.add_argument("--target-q", type=float, nargs=2, default=[0.0, 100.0])
    args = ap.parse_args(argv)

    build(exp_name=args.exp, sub_dataset=args.sub,
          lowfreq_dataset=args.lowfreq, n_train=args.n_train,
          n_val=args.n_val, mode=args.mode, seed=args.seed,
          seismic_q=tuple(args.seismic_q), target_q=tuple(args.target_q),
                     seismic_compress=args.seismic_compress)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())