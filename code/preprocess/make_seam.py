# -*- coding: utf-8 -*-
"""构建 SEAM 盐丘数据集：三参数模型 + 六角度深度域合成道集。

对应 ``make_marmousi``，只是源数据换成 SEAM 公开数据的二维盐丘子集，
正演设置与 Marmousi 保持一致（六角度 5--30°、20 Hz Ricker、精确 Zoeppritz、
深度域），保证两个数据集的实验结果可比。

源数据
------
``Vp.npy`` / ``Vs.npy`` / ``Den.npy``，各 ``(1501, 1751)``，轴序 ``(深度, 横向)``。
物理尺度 15 km × 35 km ⇒ **dz = 10 m、dx = 20 m**（横向与纵向不同，容易搞错）。

水层
----
顶部 ``vs == 0`` 约占 9%，是真水体、不是缺失值。海底**有地形起伏**
（逐道水底在 73--162 采样之间，即 730--1620 m），因此不能像 Marmousi 那样
按单一水底整层裁剪；这里按**最深水底**截齐：``--trim-water`` 时从第
``max(水底)`` 个采样开始，浅水道的上部地层会被一并去掉，换来全数据集无流体单元
（``vs`` 最小值升到 605 m/s），正演不需要流体替换。

用法
----
```bash
python -m preprocess.make_seam                  # 默认裁水层 + 正演
python -m preprocess.make_seam --no-trim-water  # 保留水体（正演时 vs→1.0）
python -m preprocess.make_seam --no-syn         # 只存模型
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

from forward import build_forward                        # noqa: E402
from forward.wavelet import ricker_depth, wavelet_info    # noqa: E402
from preprocess.make_marmousi import prepare_fluid        # noqa: E402

# ================================================================ 常量
DATA_ROOT = Path(__file__).resolve().parent.parent.parent / "data"
#: 原始 SEAM 模型目录（含 Vp.npy / Vs.npy / Den.npy）。
#: SEAM 受 SEG/SEAM 许可限制，不随本仓发布；用 --src 指向本地解压位置。
SRC = DATA_ROOT / "raw" / "SEAM"
DZ, DX = 10.0, 20.0          # SEAM 子集的网格（深度 10 m，横向 20 m）


def water_bottom(vs: np.ndarray) -> int:
    """最深的水底采样索引（海底有起伏，取最大值）。"""
    wb = np.argmax(vs > 1e-6, axis=0)
    return int(wb.max())


def build(out_name: str = "seam", angles=(5, 10, 15, 20, 25, 30),
          f0: float = 20.0, velocity: float | None = None,
          trim_water: bool = True, with_syn: bool = True,
          compress: bool = True, src: Path | str | None = None) -> Path:
    """构建 SEAM 数据集：``data/<out_name>/`` 下存 npz 与 meta.json。

    Parameters
    ----------
    out_name : str
        输出目录名。
    angles : sequence of float
        入射角（度）。
    f0 : float
        子波主频（Hz）。与 Marmousi 一致取 20 Hz。
    velocity : float, optional
        子波参考速度（m/s），把主频换算到深度尺度；省略取裁剪后 ``vp`` 中位数。
    trim_water : bool
        是否裁掉顶部水层（按最深水底截齐）。
    with_syn : bool
        是否正演合成道集。
    src : path-like, optional
        原始模型目录（含 Vp.npy / Vs.npy / Den.npy）；省略则用模块级 ``SRC``。
    """
    src = Path(src) if src is not None else SRC
    print(f"[1] 读取 {src}")
    vp = np.load(src / "Vp.npy").astype(np.float32)
    vs = np.load(src / "Vs.npy").astype(np.float32)
    den = np.load(src / "Den.npy").astype(np.float32)
    nz0, nx = vp.shape
    print(f"    原始 {nz0} × {nx}，dz = {DZ} m，dx = {DX} m"
          f"（{nz0 * DZ / 1000:.0f} km × {nx * DX / 1000:.0f} km）")

    wb = water_bottom(vs)
    water_frac = float((vs <= 1e-6).mean())
    print(f"    水体占 {water_frac * 100:.2f}%；水底逐道 {np.argmax(vs > 1e-6, axis=0).min()}"
          f"--{wb} 采样（{wb * DZ:.0f} m 最深）")

    z0 = wb if trim_water else 0
    vp, vs, den = vp[z0:], vs[z0:], den[z0:]
    nz = vp.shape[0]
    if trim_water:
        print(f"[2] 按最深水底裁齐：去掉顶部 {z0} 采样（{z0 * DZ:.0f} m）→ {nz} × {nx}")
        print(f"    裁后 vs 最小 {vs.min():.0f} m/s，已无流体单元")
    else:
        print("[2] 保留水体：正演时把 vs≈0 换成 FLUID_VS")

    payload = {"vp": vp, "vs": vs, "den": den}

    if with_syn:
        vel = float(velocity if velocity is not None else np.median(vp))
        print(f"[3] 合成道集：精确 Zoeppritz，{len(angles)} 角度，f0 = {f0} Hz，"
              f"v_ref = {vel:.0f} m/s")
        vs_op = prepare_fluid(vs).astype(np.float64)
        fwd = build_forward("exact", angles=tuple(angles), f0=f0,
                            dz=DZ, velocity=vel)
        t0 = time.time()
        res = fwd(vp.astype(np.float64), vs_op, den.astype(np.float64), dz=DZ)
        syn = res.gathers.astype(np.float32)
        print(f"    syn {syn.shape} [{float(syn.min()):.4f}, {float(syn.max()):.4f}]"
              f"，耗时 {time.time() - t0:.1f}s")
        payload["syn"] = syn
        w_info = wavelet_info(ricker_depth(f0, DZ, vel), DZ, vel)   # half_width 自动
    else:
        vel = float(velocity if velocity is not None else np.median(vp))
        w_info = None
        print("[3] 跳过正演")

    out_dir = DATA_ROOT / out_name
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{out_name}.npz"
    (np.savez_compressed if compress else np.savez)(out_path, **payload)
    print(f"[4] 保存 {out_path}（{out_path.stat().st_size / 1024 ** 2:.1f} MB）")

    meta = {
        "name": out_name,
        "source": "SEAM Phase I 2D elastic model subset（盐丘）",
        "keys": list(payload),
        "shape": [nz, nx],
        "axis": "depth",
        "dz": DZ,
        "dx": DX,
        "units": {"vp": "m/s", "vs": "m/s", "den": "g/cm3", "syn": "-"},
        "angles": list(angles) if with_syn else None,
        "forward": "exact" if with_syn else None,
        "velocity": vel if with_syn else None,
        "wavelet": ({"kind": "ricker_depth", "f0_hz": float(f0),
                     "dz_m": float(DZ), **w_info} if with_syn else None),
        "water": {
            "trim": bool(trim_water),
            "cut_samples": int(z0),
            "cut_m": float(z0 * DZ),
            "fraction_before": water_frac,
            "note": ("海底有起伏（水底 73--162 采样），按最深水底截齐，"
                     "浅水道上部地层随水层一起去掉" if trim_water
                     else "保留水体，正演前 vs≈0 换为 1.0"),
        },
    }
    (out_dir / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"    完成：{out_dir}")
    return out_path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="构建 SEAM 盐丘数据集")
    ap.add_argument("--out", default="seam", help="输出目录名")
    ap.add_argument("--angles", type=float, nargs="+", default=[5, 10, 15, 20, 25, 30])
    ap.add_argument("--f0", type=float, default=20.0, help="子波主频（Hz）")
    ap.add_argument("--velocity", type=float, default=None,
                    help="子波参考速度；省略取 vp 中位数")
    ap.add_argument("--no-trim-water", action="store_true", help="保留水体")
    ap.add_argument("--no-syn", action="store_true", help="只存模型不做正演")
    ap.add_argument("--no-compress", action="store_true")
    args = ap.parse_args(argv)

    build(out_name=args.out, angles=args.angles, f0=args.f0,
          velocity=args.velocity, trim_water=not args.no_trim_water,
          with_syn=not args.no_syn, compress=not args.no_compress)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())