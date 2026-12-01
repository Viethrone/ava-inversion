# -*- coding: utf-8 -*-
"""事后温度缩放：在**验证井**上拟合一个逐参数的 σ 缩放，写进 calib.json。

为什么需要
----------
诊断 2（``diagnose_uq``）在基线权重上量到：

| 参数 | σ总 | σ内 | σ间 | 1σ 覆盖 | ρ(σ,\|e\|) | k* |
|------|-----|-----|-----|---------|-----------|-----|
| vp | 217 | 206 | 50 | 0.906 | 0.448 | 0.62 |
| vs | 168 | 160 | 40 | 0.903 | 0.430 | 0.63 |
| rho | 0.042 | 0.039 | 0.012 | 0.862 | 0.463 | 0.83 |

两条结论：

1. **专家间方差只占 10-18%**，σ 主要由专家内 σ_k 决定 —— 不是"先验差异撑大了 σ"，
   而是"高斯似然为了包住少数难预测的像素必须把 σ 抬到 2.5×MAE"。
   z=e/σ 的分布是"尖峰 + 相对薄的尾"：1σ 覆盖 0.906（理论 0.683）而 3σ 已接近理论值。
   这是**单个高斯装不下"多数极准、少数很错"**的典型症状。
2. **k* = 0.62/0.63/0.83**，但按 k* 缩放后 1σ 覆盖仍有 0.82 —— 说明纯尺度修正
   只能拿走一部分，剩下的是**形状**问题（σ 与误差不同构，ρ 仅 0.45）。

所以本脚本只做它该做的那一半：**用留出的 5 条验证道拟合 k，拿掉尺度偏差**。
它不碰训练、不碰测试集，符合"验证集选参"的规范。

用法::

    python -m geovb2.calibrate --weights <pth> [--exp exp_s30] [--eval]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]   # 仓库根（本文件在 code/geovb2/<子包>/ 下）
PARAMS = ("vp", "vs", "rho")


def _predict(weights: Path, exp: str, split: str, device: str | None, radius: int):
    """在 ``split`` 的**道**上做滑窗推理（与训练几何一致），返回 (mean, std, truth)。

    注意不能用 ``ExperimentDataset(..., split=...).as_input()``：那个方法取的是
    整剖面（``self.seismic``），会把测试道也带进来。这里走
    ``SectionDataset(mode="slice")``：以 ``split`` 的每一条道为中心取窗、
    只取中心列，与 ``STANDARD.md`` §4 的评估几何相同。
    """
    import torch

    from geovb2.evaluator import V2Evaluator
    from inverse import dl_defaults as DL
    from inverse.dataset import load_stats
    from inverse.section_dataset import SectionDataset

    dev = DL.pick_device(device)
    ds = SectionDataset(exp, split=split, mode="slice", radius=radius)
    stats = load_stats(exp)
    mean_t = np.asarray(stats["target"]["mean"], dtype=np.float64).reshape(3, 1)
    std_t = np.asarray(stats["target"]["std"], dtype=np.float64).reshape(3, 1)

    ev = V2Evaluator(weights=str(weights), device=dev,
                     cfg={"window_radius": radius})
    ev.load()

    n = len(ds)
    h = ds.nz
    means = np.empty((3, h, n), dtype=np.float64)
    sigmas = np.empty((3, h, n), dtype=np.float64)
    truth = np.empty((3, h, n), dtype=np.float64)
    with torch.no_grad():
        for i in range(n):
            x, y, _ = ds[i]
            out = ev._forward(x[None].to(dev))
            means[:, :, i] = out["mean"][0, :, :, radius].cpu().numpy()
            sigmas[:, :, i] = out["std"][0, :, :, radius].cpu().numpy()
            truth[:, :, i] = y[:, :, radius].numpy()

    phys = lambda a, i: a * float(std_t[i, 0]) + float(mean_t[i, 0])   # noqa: E731
    mean_phys = {k: phys(means[i], i) for i, k in enumerate(PARAMS)}
    std_phys = {k: sigmas[i] * float(std_t[i, 0]) for i, k in enumerate(PARAMS)}
    truth_phys = {k: phys(truth[i], i) for i, k in enumerate(PARAMS)}
    return mean_phys, std_phys, truth_phys, n


def fit(weights: Path, exp: str = "exp_s30", device: str | None = None,
        radius: int = 7, write: bool = True) -> dict:
    mean, std, truth, n = _predict(weights, exp, "val", device, radius)
    scale, detail = [], {}
    for k in PARAMS:
        err = np.asarray(mean[k], dtype=np.float64) - np.asarray(truth[k])
        sig = np.maximum(np.asarray(std[k], dtype=np.float64), 1e-12)
        # 高斯 NLL 对全局缩放有闭式最优：k* = sqrt(mean((e/σ)^2))
        k_star = float(np.sqrt(np.mean((err / sig) ** 2)))
        scale.append(k_star)
        detail[k] = {"k_star": k_star, "n_val_traces": int(n),
                     "mae": float(np.abs(err).mean()),
                     "mean_sigma": float(sig.mean())}
        print(f"  {k:<4} k* = {k_star:.3f}   （验证道 {n} 条，MAE {detail[k]['mae']:.4g}，"
              f"σ 均值 {detail[k]['mean_sigma']:.4g}）")

    payload = {"calib_scale": scale, "calib_source": f"{exp}/val",
               "calib_detail": detail}
    if write:
        p = Path(str(weights) + ".calib.json")
        cur = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
        cur.update(payload)
        p.write_text(json.dumps(cur, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"  已写入 {p.name}（calib_scale={scale}）")
    return payload


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="验证集温度缩放（σ 事后校准）")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--exp", default="exp_s30")
    ap.add_argument("--device", default=None)
    ap.add_argument("--radius", type=int, default=7)
    ap.add_argument("--no-write", action="store_true")
    args = ap.parse_args(argv)
    print(f"[校准] {args.exp} 用 val 划分拟合全局缩放")
    fit(Path(args.weights), args.exp, args.device, args.radius,
        write=not args.no_write)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
