# -*- coding: utf-8 -*-
"""数据读写与结果落盘。

约定
----
- 输入：``data/<数据集>/`` 下有 ``gathers.npy``、``lowfreq_{vp,vs,rho}.npy``，
  合成数据另有 ``model_{vp,vs,rho}.npy``；
- 输出：``outputs/<数据集>/<方法>.npz``，含 ``mean_*`` / ``std_*`` /
  ``experts`` / ``gating`` / ``metrics`` 等字段。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .base import InversionInput, InversionResult

# ================================================================ 路径
ROOT = Path(__file__).resolve().parent.parent.parent   # 仓库根
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "outputs"

PARAMS = ("vp", "vs", "rho")


# ================================================================ 读
def load_dataset(name: str, dt: float = 0.002, dx: float = 12.5,
                 angles: list[float] | None = None,
                 with_truth: bool = True,
                 axis: str | None = None) -> InversionInput:
    """从 ``data/<name>/`` 读取一个数据集。

    ``meta.json`` 中的 ``axis`` / ``dz`` / ``dt`` / ``dx`` / ``angles``
    优先于函数参数的默认值。深度域数据集用 ``dz``（米），时间域用
    ``dt``（秒），两者不会混用。
    """
    base = DATA_DIR / name
    if not base.exists():
        raise FileNotFoundError(f"数据集目录不存在: {base}")

    gathers = np.load(base / "gathers.npy")
    lowfreq = {k: np.load(base / f"lowfreq_{k}.npy") for k in PARAMS}

    truth = None
    if with_truth and (base / "model_vp.npy").exists():
        truth = {k: np.load(base / f"model_{k}.npy") for k in PARAMS}

    meta_file = base / "meta.json"
    meta = (json.loads(meta_file.read_text(encoding="utf-8"))
            if meta_file.exists() else {})

    if angles is None:
        angles = meta.get("angles",
                          list(range(5, 5 * gathers.shape[0] + 1, 5)))

    # 轴向：显式参数 > meta.json > 按字段推断
    axis = axis or meta.get("axis")
    if axis is None:
        axis = "depth" if ("dz" in meta and "dt" not in meta) else "time"

    dz = float(meta.get("dz", 0.0)) or None
    dt_val = float(meta["dt"]) if "dt" in meta else None

    if axis == "depth":
        if dz is None:
            raise ValueError(f"{name}: 深度域数据集缺少 dz")
        dt_val = None
    else:
        dt_val = dt_val if dt_val is not None else dt

    dx = float(meta.get("dx", dx))

    return InversionInput(gathers=gathers, lowfreq=lowfreq, angles=angles,
                          dz=dz or 0.0, dx=dx, dt=dt_val, axis=axis,
                          truth=truth, name=name)


# ================================================================ 写
def save_result(result: InversionResult, out_dir: Path | None = None) -> Path:
    """把结果存为 npz，文件名 ``<数据集>__<方法>.npz``。"""
    out_dir = out_dir or OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{result.meta.get('dataset','unknown')}__{result.meta.get('method','unknown')}"
    path = out_dir / f"{tag}.npz"

    payload: dict[str, np.ndarray] = {}
    for k in PARAMS:
        payload[f"mean_{k}"] = np.asarray(result.mean[k], dtype=np.float32)
        if result.std is not None:
            payload[f"std_{k}"] = np.asarray(result.std[k], dtype=np.float32)
    if result.experts is not None:
        payload["experts"] = np.asarray(result.experts, dtype=np.float32)
    if result.gating is not None:
        payload["gating"] = np.asarray(result.gating, dtype=np.float32)
    if result.gating_prior is not None:
        payload["gating_prior"] = np.asarray(result.gating_prior,
                                             dtype=np.float32)

    np.savez_compressed(path, **payload)
    (out_dir / f"{tag}.json").write_text(
        json.dumps({"metrics": result.metrics, "meta": result.meta},
                   ensure_ascii=False, indent=2),
        encoding="utf-8")
    return path


def load_result(dataset: str, method: str,
                out_dir: Path | None = None) -> InversionResult:
    """读回 npz 为一个 :class:`InversionResult`。"""
    out_dir = out_dir or OUT_DIR
    tag = f"{dataset}__{method}"
    data = np.load(out_dir / f"{tag}.npz")
    jf = out_dir / f"{tag}.json"
    info = json.loads(jf.read_text(encoding="utf-8")) if jf.exists() else {}

    mean = {k: data[f"mean_{k}"] for k in PARAMS}
    std = ({k: data[f"std_{k}"] for k in PARAMS}
           if "std_vp" in data else None)

    return InversionResult(
        mean=mean, std=std,
        experts=data["experts"] if "experts" in data else None,
        gating=data["gating"] if "gating" in data else None,
        gating_prior=data["gating_prior"] if "gating_prior" in data else None,
        metrics=info.get("metrics", {}),
        meta=info.get("meta", {"dataset": dataset, "method": method}),
    )


__all__ = ["DATA_DIR", "OUT_DIR", "load_dataset", "save_result", "load_result"]