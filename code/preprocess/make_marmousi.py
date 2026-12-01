# -*- coding: utf-8 -*-
"""构建完整尺寸的 Marmousi 数据集。

输出
----
``data/marmousi2/marmousi.npz`` 包含四个键：

- ``vp``  (2801, 13601)  纵波速度 m/s
- ``vs``  (2801, 13601)  横波速度 m/s（水层为 0）
- ``den`` (2801, 13601)  密度 g/cm³
- ``syn`` (n_angles, 2801, 13601)  深度域合成角道集

网格：dz = dx = 1.25 m（AGL Elastic Marmousi 原始网格）

用法
----
```bash
python -m preprocess.make_marmousi
python -m preprocess.make_marmousi --angles 5 15 25 --no-syn
```
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from forward import build_forward      # noqa: E402
from forward.wavelet import ricker_depth, wavelet_info   # noqa: E402

# ================================================================ 流体替换
def prepare_fluid(vs: np.ndarray, fluid_vs: float = 1.0) -> np.ndarray:
    """把 `vs ~ 0` 的水层替换为 `fluid_vs`。

    精确 Zoeppritz 要求 vs 在物理边界内，水层必须替换后才能正演。
    只替换正演用的 vs，真值保持原样。
    """
    out = np.array(vs, dtype=np.float64, copy=True)
    out[vs <= 1e-6] = fluid_vs
    return out

# ================================================================ 常量
DATA_ROOT = Path(__file__).resolve().parent.parent.parent / "data"
#: 原始模型目录（含 Vp.npy / Vs.npy / Den.npy）。原始数据不随仓发布，
#: 见 data/ATTRIBUTION.md；用 --src 指向本地解压位置。
#: 默认取 <仓库根>/data/raw/Marmousi2。
SRC = DATA_ROOT / "raw" / "Marmousi2"
SRC_FILES = {"vp": "Vp.npy", "vs": "Vs.npy", "den": "Den.npy"}
DZ = 1.25
DX = 1.25


def build(out_name: str = "marmousi2", angles=(5, 10, 15, 20, 25, 30),
          kind: str = "exact", f0: float = 20.0,
          velocity: float = 3000.0, half_width: int | None = None,
          with_syn: bool = True, compress: bool = True,
          src: Path | str | None = None) -> Path:
    """构建完整 Marmousi 数据集。

    Parameters
    ----------
    out_name : str
        输出目录名，产物为 ``data/<out_name>/marmousi.npz``。
    angles : sequence of float
        入射角。
    kind : {"exact", "aki"}
        正演类型。
    f0 : float
        子波主频（Hz）。深度域主波长 ``λ = velocity / f0``，
        25 Hz 在 3000 m/s 下对应 120 m，属常规地震频带。
    velocity : float
        参考速度（m/s），把主频换算到深度尺度。
    half_width : int, optional
        强制指定子波半宽（采样点数）；省略则按 f0 自动计算。
    with_syn : bool
        为 ``False`` 时只保存三参数模型。
    src : path-like, optional
        原始模型目录（含 Vp.npy / Vs.npy / Den.npy）；省略则用模块级 ``SRC``。

    Returns
    -------
    Path
        产物路径。
    """
    src = Path(src) if src is not None else SRC
    out_dir = DATA_ROOT / out_name
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---------------- 1. 加载原始模型
    print(f"[1] 加载 AGL Elastic Marmousi 原始模型 (src={src})")
    model = {}
    for k, fn in SRC_FILES.items():
        arr = np.load(src / fn)
        model[k] = np.asarray(arr, dtype=np.float32)
        print(f"    {k}: {model[k].shape} "
              f"[{float(model[k].min()):.3f}, {float(model[k].max()):.3f}]")

    nz, nx = model["vp"].shape
    wm = float((model["vs"] <= 1e-6).mean())
    print(f"    网格 dz=dx={DZ} m, 水层占比 {wm * 100:.1f}%")

    payload = {
        "vp": model["vp"],
        "vs": model["vs"],
        "den": model["den"],
    }

    # ---------------- 2. 合成道集
    if with_syn:
        print(f"[2] 合成道集 ({kind}, {len(angles)} 角度, 全尺寸)")
        vs_fluid = prepare_fluid(model["vs"]).astype(np.float64)
        fwd = build_forward(kind, angles=angles, f0=f0,
                            dz=DZ, velocity=velocity,
                            half_width=half_width)

        t0 = time.time()
        res = fwd(model["vp"].astype(np.float64), vs_fluid,
                  model["den"].astype(np.float64), dz=DZ)
        elapsed = time.time() - t0
        syn = res.gathers.astype(np.float32)

        print(f"    syn: {syn.shape} "
              f"[{float(syn.min()):.4f}, {float(syn.max()):.4f}]")
        print(f"    耗时 {elapsed:.1f}s "
              f"({elapsed / nx * 1000:.2f} ms/道)")
        payload["syn"] = syn

        # 正演实际用的子波：按主频构造后记录其物理尺度
        w_info = wavelet_info(ricker_depth(f0, DZ, velocity, half_width),
                              DZ, velocity)

    # ---------------- 3. 保存
    print("[3] 保存")
    out_path = out_dir / "marmousi.npz"
    if compress:
        np.savez_compressed(out_path, **payload)
    else:
        np.savez(out_path, **payload)

    size_gb = out_path.stat().st_size / 1024 ** 3
    print(f"    {out_path}  ({size_gb:.2f} GB)")

    meta = {
        "name": out_name,
        "source": "AGL Elastic Marmousi (Marmousi2)",
        "keys": list(payload),
        "shape": [nz, nx],
        "axis": "depth",
        "dz": DZ,
        "dx": DX,
        "units": {"vp": "m/s", "vs": "m/s", "den": "g/cm3", "syn": "-"},
        "angles": list(angles) if with_syn else None,
        "forward": kind if with_syn else None,
        "half_width": half_width if with_syn else None,
        "velocity": velocity if with_syn else None,
        # 子波口径：主频与长度都记下来，否则 f0 只活在代码默认值里，
        # 任何依赖子波的量（分辨率、信息谱、正演一致性）都无法从数据复核。
        "wavelet": ({"kind": "ricker_depth", "f0_hz": float(f0),
                     "dz_m": float(DZ), **w_info} if with_syn else None),
        "water_fraction": wm,
        "note": "vs 水层保留为 0，正演时由调用方替换",
    }
    (out_dir / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n完成: {out_path}")
    return out_path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="构建完整 Marmousi 数据集")
    ap.add_argument("--out", default="marmousi2", help="输出目录名")
    ap.add_argument("--angles", type=float, nargs="+",
                    default=[5, 10, 15, 20, 25, 30])
    ap.add_argument("--kind", default="exact", choices=["exact", "aki"])
    ap.add_argument("--no-syn", action="store_true", help="只存模型不做正演")
    ap.add_argument("--no-compress", action="store_true")
    ap.add_argument("--src", default=None,
                    help="原始模型目录（含 Vp.npy/Vs.npy/Den.npy）；"
                         "默认 <仓库根>/data/raw/Marmousi2")
    args = ap.parse_args(argv)

    build(out_name=args.out, angles=args.angles, kind=args.kind,
          with_syn=not args.no_syn, compress=not args.no_compress,
          src=args.src)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())