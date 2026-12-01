# -*- coding: utf-8 -*-
"""按预设把 Marmousi 原始模型抽稀。

抽稀规则
--------
- **深度向**：先裁去顶部水体（361 采样），再 2 抽 1
- **横向**：10 抽 1

原始 2801 × 13601（dz = dx = 1.25 m）
  → 裁水层 (2440 × 13601)
  → 深度 2 抽 1 (1220)
  → 横向 10 抽 1 (1361)
  = **1220 × 1361**，dz = 2.5 m，dx = 12.5 m

产出
----
``data/<name>/<name>.npz``，键与原始数据集一致（vp / vs / den / syn），
另附 ``meta.json`` 记录各项参数。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

DATA_ROOT = Path(__file__).resolve().parent.parent.parent / "data"
SRC_DIR = "marmousi2"
SRC_FILE = "marmousi.npz"

# ================================================================ 预设
PRESETS = {
    # 默认：裁水层 + 深度 1/2 + 横向 1/10
    "default": dict(trim_water=True, z_step=2, x_step=10),
    # 轻量：更激进的下采样，便于快速训练
    "light": dict(trim_water=True, z_step=4, x_step=20),
    # 完整：只裁水层，不抽稀
    "full": dict(trim_water=True, z_step=1, x_step=1),
    # 原始：不做任何处理
    "raw": dict(trim_water=False, z_step=1, x_step=1),
    # SEAM：海底有地形起伏（水底 73--162 采样），按最深水底截齐，原生网格不抽稀
    "seam": dict(trim_water=True, z_step=1, x_step=1, trim_mode="max"),
}

DZ0 = DX0 = 1.25


def water_bottom(vs: np.ndarray, mode: str = "flat") -> int:
    """水层底界的采样索引。

    ``mode="flat"``（默认）要求水底水平，不一致就报错——整层裁剪只有在水底
    平坦时才是无损的。``mode="max"`` 取最深水底截齐，用于海底有起伏的模型
    （如 SEAM）：换全数据集无流体单元，代价是浅水道上部地层随水层一起去掉。
    """
    wb = np.argmax(vs > 1e-6, axis=0)
    if wb.min() == wb.max():
        return int(wb[0])
    if mode == "max":
        print(f"    [注意] 水底在横向起伏 {wb.min()}--{wb.max()} 采样，"
              f"按最深 {wb.max()} 截齐")
        return int(wb.max())
    raise ValueError(
        f"水层底界在横向不一致（{wb.min()}–{wb.max()}），"
        "不能按整层裁剪。请改用 trim_mode='max' 或先做地形校正。")


def _decimated_wavelet(src: dict | None, dz: float,
                       z_step: int) -> dict | None:
    """把父数据集的子波记录换算到抽稀后的网格。

    ``syn`` 按 ``z_step`` 抽稀，子波随之同步降采样：采样点数除以
    ``z_step``，物理尺度（主波长、振荡跨度）不变。
    """
    if not src:
        return None
    half = int(round(src.get("half_width", 0) / z_step))
    out = dict(src)
    out["dz_m"] = dz
    out["half_width"] = half
    out["length"] = 2 * half + 1
    out["note"] = f"父数据集按 z_step={z_step} 抽稀，子波同步降采样"
    return out


def make_subset(name: str = "marmousi2_sub",
                preset: str = "default",
                out_dir: str | None = None,
                src_dir: str = SRC_DIR,
                src_file: str = SRC_FILE) -> Path:
    """按预设抽稀并保存。

    Parameters
    ----------
    name : str
        输出目录名。
    preset : str
        :data:`PRESETS` 中的键。
    out_dir : str, optional
        输出根目录，默认为 ``data/``。

    Returns
    -------
    Path
        产物路径。
    """
    if preset not in PRESETS:
        raise KeyError(f"未知预设 {preset!r}；可用：{sorted(PRESETS)}")
    cfg = PRESETS[preset]

    src = DATA_ROOT / src_dir / src_file
    if not src.exists():
        raise FileNotFoundError(f"未找到 {src}；先运行 make_marmousi / make_seam")

    src_meta_path = DATA_ROOT / src_dir / "meta.json"
    src_meta = (json.loads(src_meta_path.read_text(encoding="utf-8"))
                if src_meta_path.exists() else {})
    dz0 = float(src_meta.get("dz", DZ0))
    dx0 = float(src_meta.get("dx", DX0))

    root = Path(out_dir) if out_dir else DATA_ROOT
    out_path = root / name
    out_path.mkdir(parents=True, exist_ok=True)

    print(f"[1] 读取 {src.name}")
    d = np.load(src)
    vs_src = d["vs"]
    nz0, nx0 = vs_src.shape
    print(f"    原始 {nz0} x {nx0}, dz = {dz0} m, dx = {dx0} m")

    # ---------------- 裁水层
    z0 = 0
    if cfg["trim_water"]:
        z0 = water_bottom(vs_src, cfg.get("trim_mode", "flat"))
        print(f"[2] 裁去水体：顶部 {z0} 采样 "
              f"({z0 * dz0:.1f} m)")
    else:
        print("[2] 保留水体")

    # ---------------- 抽稀
    zs, xs = cfg["z_step"], cfg["x_step"]
    sl = (slice(z0, None, zs), slice(None, None, xs))
    print(f"[3] 抽稀：深度 1/{zs}，横向 1/{xs}")

    payload = {}
    for k in ("vp", "vs", "den"):
        payload[k] = np.asarray(d[k][sl], dtype=np.float32)
    if "syn" in d:
        payload["syn"] = np.asarray(d["syn"][:, sl[0], sl[1]], dtype=np.float32)

    nz, nx = payload["vp"].shape
    dz, dx = dz0 * zs, dx0 * xs
    print(f"    → {nz} x {nx}, dz = {dz} m, dx = {dx} m")

    # ---------------- 校验
    wm = float((payload["vs"] <= 1e-6).mean())
    print("[4] 校验")
    print(f"    vp  [{payload['vp'].min():.0f}, {payload['vp'].max():.0f}] m/s")
    print(f"    vs  [{payload['vs'].min():.0f}, {payload['vs'].max():.0f}] m/s "
          f"(零值 {wm * 100:.1f}%)")
    print(f"    den [{payload['den'].min():.2f}, {payload['den'].max():.2f}]")
    if "syn" in payload:
        s = payload["syn"]
        print(f"    syn {s.shape} [{s.min():.4f}, {s.max():.4f}]")

    # ---------------- 保存
    print("[5] 保存")
    npz = out_path / f"{name}.npz"
    np.savez_compressed(npz, **payload)
    print(f"    {npz}  ({npz.stat().st_size / 1024 ** 2:.1f} MB)")

    meta = {
        "name": name,
        "source": f"{src_dir}/{src_file}",
        "preset": preset,
        "shape": [nz, nx],
        "axis": "depth",
        "dz": dz,
        "dx": dx,
        "trim_water": cfg["trim_water"],
        "water_cut_samples": z0,
        "water_cut_m": z0 * DZ0,
        "z_step": zs,
        "x_step": xs,
        "angles": src_meta.get("angles"),
        "wavelet": _decimated_wavelet(src_meta.get("wavelet"), dz, zs),
        "water_fraction": wm,
        "keys": list(payload),
    }
    (out_path / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n完成: {npz}")
    return npz


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="按预设抽稀（Marmousi / SEAM）")
    ap.add_argument("--name", default="marmousi2_sub", help="输出目录名")
    ap.add_argument("--preset", default="default", choices=list(PRESETS))
    ap.add_argument("--src", default=SRC_DIR, help="父数据集目录名")
    ap.add_argument("--src-file", default=SRC_FILE, help="父数据集 npz 文件名")
    ap.add_argument("--z-step", type=int, default=None, help="覆盖预设的深度步长")
    ap.add_argument("--x-step", type=int, default=None, help="覆盖预设的横向步长")
    ap.add_argument("--keep-water", action="store_true", help="保留水体")
    args = ap.parse_args(argv)

    # 命令行覆盖
    if args.z_step or args.x_step or args.keep_water:
        base = dict(PRESETS[args.preset])
        PRESETS["_cli"] = dict(
            base,
            trim_water=not args.keep_water,
            z_step=args.z_step or base["z_step"],
            x_step=args.x_step or base["x_step"])
        args.preset = "_cli"

    make_subset(name=args.name, preset=args.preset,
                src_dir=args.src, src_file=args.src_file)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())