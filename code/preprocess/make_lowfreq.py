# -*- coding: utf-8 -*-
"""由下采样数据集生成独立的低频模型数据集。

目录结构
--------
```
data/
├── marmousi2_sub/            原始下采样数据（vp/vs/den/syn）
├── marmousi2_lowf_s30/       低频模型 sigma=30
└── marmousi2_lowf_s100/      低频模型 sigma=100
```

低频模型数据集含三个键：

- ``low_vp`` / ``low_vs`` / ``low_den``  低通后的三参数剖面
- 另存 ``resid_*`` 残差，便于检查频带划分是否合理

``sigma`` 以**采样点数**为单位。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

DATA = Path(__file__).resolve().parent.parent.parent / "data"

PARAMS = ("vp", "vs", "den")


def gaussian_lowpass(arr: np.ndarray, sigma_z: float,
                     sigma_x: float) -> np.ndarray:
    """二维高斯低通，边界用最近值延拓（水层/浅层不被拉低）。"""
    return gaussian_filter(np.asarray(arr, dtype=np.float64),
                           sigma=(sigma_z, sigma_x), truncate=4.0,
                           mode="nearest")


def build(src: str = "marmousi2_sub", sigma: float = 30.0,
          sigma_x: float | None = None,
          name: str | None = None) -> Path:
    """从 ``src`` 生成低频模型数据集。

    Parameters
    ----------
    src : str
        源数据集目录名（须含 ``<src>.npz``）。
    sigma : float
        深度向高斯核标准差（采样点数）。
    sigma_x : float, optional
        横向标准差；``None`` 时与 ``sigma`` 相同。
    name : str, optional
        输出目录名，默认 ``<源名>_lowf_s<sigma>``。

    Returns
    -------
    Path
        输出 npz 路径。
    """
    sigma_x = sigma if sigma_x is None else sigma_x
    name = name or f"{src.split('_sub')[0]}_lowf_s{int(sigma)}"

    src_dir = DATA / src
    src_npz = src_dir / f"{src}.npz"
    if not src_npz.exists():
        raise FileNotFoundError(f"未找到 {src_npz}")

    src_meta = (json.loads((src_dir / "meta.json").read_text(encoding="utf-8"))
                if (src_dir / "meta.json").exists() else {})
    dz = float(src_meta.get("dz", 1.0))
    dx = float(src_meta.get("dx", 1.0))

    out_dir = DATA / name
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1] 读取 {src_npz.name}")
    s = np.load(src_npz)
    nz, nx = s["vp"].shape
    print(f"    {nz}x{nx}, dz={dz} m, dx={dx} m")

    print(f"[2] 高斯低通 sigma_z={sigma} ({sigma * dz:.0f} m), "
          f"sigma_x={sigma_x} ({sigma_x * dx:.0f} m)")

    payload = {}
    stats = {}
    for k in PARAMS:
        if k not in s.files:
            continue
        arr = np.asarray(s[k], dtype=np.float64)
        low = gaussian_lowpass(arr, sigma, sigma_x)
        resid = arr - low

        payload[f"low_{k}"] = low.astype(np.float32)
        payload[f"resid_{k}"] = resid.astype(np.float32)

        stats[k] = {
            "low_min": float(low.min()),
            "low_max": float(low.max()),
            "resid_std": float(resid.std()),
            "resid_max_abs": float(np.abs(resid).max()),
        }
        print(f"    {k}: 低频 [{low.min():.1f}, {low.max():.1f}], "
              f"残差 std {resid.std():.1f}, "
              f"max|resid| {np.abs(resid).max():.1f}")

    print("[3] 保存")
    out_npz = out_dir / f"{name}.npz"
    np.savez_compressed(out_npz, **payload)
    print(f"    {out_npz}  ({out_npz.stat().st_size / 1024 ** 2:.1f} MB)")

    meta = {
        "name": name,
        "source": f"{src}/{src}.npz",
        "method": "gaussian lowpass, mode=nearest, truncate=4",
        "sigma_z_samples": sigma,
        "sigma_x_samples": sigma_x,
        "sigma_z_m": sigma * dz,
        "sigma_x_m": sigma_x * dx,
        "shape": [nz, nx],
        "axis": "depth",
        "dz": dz,
        "dx": dx,
        "keys": list(payload),
        "stats": stats,
    }
    (out_dir / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n完成: {out_npz}")
    return out_npz


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="生成低频模型数据集")
    ap.add_argument("--src", default="marmousi2_sub", help="源数据集名")
    ap.add_argument("--sigma", type=float, default=30.0,
                    help="深度向高斯标准差（采样点数）")
    ap.add_argument("--sigma-x", type=float, default=None,
                    help="横向标准差，默认与 --sigma 相同")
    ap.add_argument("--name", default=None, help="输出目录名")
    args = ap.parse_args(argv)
    build(src=args.src, sigma=args.sigma, sigma_x=args.sigma_x,
          name=args.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())