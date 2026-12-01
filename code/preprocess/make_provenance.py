# -*- coding: utf-8 -*-
"""为一个实验目录生成溯源元数据 ``provenance.json``。

为什么要它
----------
``meta.json`` 记的是"这个实验是什么"（角度、子波、划分），但不足以回答
"这份数据现在还是当初那份吗""低频模型是 sigma 多少滤出来的""这次结果对应哪一版
代码"。换用另一组低频先验（``marmousi2_lowf_s100``）或换到 SEAM 之后，实验之间
必须能凭文件本身区分开，而不是靠记忆。

产出 ``data/<exp>/provenance.json``：

| 段 | 内容 |
|----|------|
| ``identity`` | 实验名、数据集族（marmousi2 / seam）、``fingerprint`` |
| ``code`` | 生成时的 git 提交与是否有未提交改动 |
| ``arrays`` | 三个数组的形状/类型/sha256/归一化统计/物理量程 |
| ``lowfreq`` | 低频模型来源数据集、sigma、滤波方法、低频与残差统计 |
| ``normalization`` | 分位数裁剪范围、逐参数 mean/std |
| ``splits`` | 各划分的道数与文件 sha256 |
| ``acquisition`` | 角度、dz/dx、子波 |

``fingerprint`` 是把「数据集族 + 数组 sha256 + 低频 sigma + 划分 sha256」一起
哈希得到的短串，引用实验时用它最省事。
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
PARAMS = ("vp", "vs", "rho")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_state() -> dict:
    """当前代码版本；拿不到就返回 unknown，不抛异常。"""
    def run(*args):
        try:
            return subprocess.run(args, cwd=ROOT, capture_output=True, text=True,
                                  timeout=10).stdout.strip()
        except Exception:
            return ""
    commit = run("git", "rev-parse", "--short", "HEAD")
    dirty = run("git", "status", "--porcelain")
    return {"commit": commit or "unknown",
            "dirty": bool(dirty),
            "dirty_files": len(dirty.splitlines()) if dirty else 0}


def _array_info(arr: np.ndarray) -> dict:
    a = np.asarray(arr)
    return {"shape": list(a.shape), "dtype": str(a.dtype),
            "mean": float(a.mean()), "std": float(a.std()),
            "min": float(a.min()), "max": float(a.max())}


def _family(sub_dataset: str) -> str:
    """数据族：用于区分 Marmousi 与 SEAM 这类不同工区。"""
    s = sub_dataset.lower()
    if "marmousi" in s:
        return "marmousi2"
    if "seam" in s:
        return "seam"
    return "unknown"


def _sigma_from_name(name: str) -> float | None:
    m = re.search(r"lowf_s(\d+(?:\.\d+)?)", name)
    return float(m.group(1)) if m else None


def build(exp: str) -> dict:
    base = DATA / exp
    meta = json.loads((base / "meta.json").read_text(encoding="utf-8"))
    stats = json.loads((base / "norm_stats.json").read_text(encoding="utf-8"))

    seismic = np.load(base / "seismic.npy")
    target = np.load(base / "target.npy")
    target_low = np.load(base / "target_low.npy")

    # 低频在**物理量纲**下的量程与残差（target_low 与 target 都已归一化，
    # 用同一套统计量反归一化，残差才有物理含义）
    t_mean = np.asarray(stats["target"]["mean"], dtype=np.float64)
    t_std = np.asarray(stats["target"]["std"], dtype=np.float64)
    shape = (3,) + (1,) * (target.ndim - 1)
    target_phys = target.astype(np.float64) * t_std.reshape(shape) + t_mean.reshape(shape)
    low_phys = target_low.astype(np.float64) * t_std.reshape(shape) + t_mean.reshape(shape)
    residual = target_phys - low_phys

    lowfreq_name = meta.get("lowfreq_dataset", "")
    low = {
        "dataset": lowfreq_name,
        "sigma_samples": _sigma_from_name(lowfreq_name),
        "method": "gaussian lowpass, mode=nearest, truncate=4 "
                  "（见 preprocess/make_lowfreq.py）",
        "normalized_by": "target 的 mean/std（与 target 同一归一化空间）",
        "per_param_phys": {
            k: {"low_min": float(low_phys[i].min()),
                "low_max": float(low_phys[i].max()),
                "residual_std": float(residual[i].std()),
                "residual_max": float(np.abs(residual[i]).max())}
            for i, k in enumerate(PARAMS)},
    }

    splits = {}
    for split in ("train", "val", "test"):
        p = base / "splits" / f"{split}.txt"
        if not p.exists():
            continue
        wells = [int(x) for x in p.read_text(encoding="utf-8").split()]
        splits[split] = {"n": len(wells), "first": wells[:5], "last": wells[-5:],
                         "sha256": _sha256(p)}

    # 指纹：只放"换掉就该算另一个实验"的要素
    key = json.dumps({
        "family": _family(meta.get("sub_dataset", "")),
        "seismic": _sha256(base / "seismic.npy"),
        "target": _sha256(base / "target.npy"),
        "target_low": _sha256(base / "target_low.npy"),
        "lowfreq": lowfreq_name,
        "splits": {k: v["sha256"] for k, v in splits.items()},
    }, sort_keys=True)
    fingerprint = hashlib.sha256(key.encode()).hexdigest()[:16]

    return {
        "identity": {
            "exp": exp,
            "dataset_family": _family(meta.get("sub_dataset", "")),
            "sub_dataset": meta.get("sub_dataset"),
            "lowfreq_dataset": lowfreq_name,
            "fingerprint": fingerprint,
        },
        "code": _git_state(),
        "created": datetime.now().isoformat(timespec="seconds"),
        "arrays": {
            "seismic": {**_array_info(seismic), "sha256": _sha256(base / "seismic.npy")},
            "target": {**_array_info(target), "sha256": _sha256(base / "target.npy")},
            "target_low": {**_array_info(target_low),
                           "sha256": _sha256(base / "target_low.npy")},
        },
        "lowfreq": low,
        "normalization": {
            "mode": stats.get("mode", meta.get("normalization")),
            "q_low": stats.get("q_low"),
            "q_high": stats.get("q_high"),
            "target_mean": dict(zip(PARAMS, stats["target"]["mean"])),
            "target_std": dict(zip(PARAMS, stats["target"]["std"])),
        },
        "splits": splits,
        "acquisition": {
            "angles_deg": meta.get("angles"),
            "n_angles": meta.get("n_angles"),
            "shape": meta.get("shape"),
            "dz_m": meta.get("dz"),
            "dx_m": meta.get("dx"),
            "wavelet": meta.get("wavelet"),
        },
    }


def main(argv=None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="生成实验溯源元数据")
    ap.add_argument("--exp", default="exp_s30")
    ap.add_argument("--out", default=None, help="输出路径（默认 <exp>/provenance.json）")
    args = ap.parse_args(argv)

    payload = build(args.exp)
    out = Path(args.out) if args.out else DATA / args.exp / "provenance.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                   encoding="utf-8")

    ident = payload["identity"]
    print(f"实验 {args.exp}")
    print(f"  数据族 {ident['dataset_family']}  低频 {ident['lowfreq_dataset']} "
          f"(sigma={payload['lowfreq']['sigma_samples']})")
    print(f"  指纹 {ident['fingerprint']}   代码 {payload['code']['commit']}"
          f"{'（有未提交改动）' if payload['code']['dirty'] else ''}")
    for k, v in payload["lowfreq"]["per_param_phys"].items():
        print(f"  低频 {k}: 残差 std {v['residual_std']:.4f}  "
              f"物理量程 [{v['low_min']:.1f}, {v['low_max']:.1f}]")
    print("  划分: " + "  ".join(f"{k}={v['n']}" for k, v in payload["splits"].items()))
    print(f"保存: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())