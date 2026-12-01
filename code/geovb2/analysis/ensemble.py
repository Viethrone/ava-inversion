# -*- coding: utf-8 -*-
"""多种子集成：把同一配置不同种子的后验合并成一个预测。

为什么先试这个
--------------
诊断 3 量到同配置跨种子的 R² 极差 0.0054（vp）、0.0068（rho）—— 也就是说
单个种子的点位误差里有相当一部分是**初始化带来的随机性**，不是系统偏差。
这部分恰好是集成能免费拿掉的东西：

- 集成均值：``mu = (1/M) Σ mu_i``（随机误差相消，系统偏差保留）
- 集成方差：全方差公式 ``Var = (1/M)Σ(σ_i² + mu_i²) − mu²``
  = 平均的"单模型方差" + 模型间分歧（后者是标准的认知不确定性代理）

代价是 **0 次训练**（权重已有），只有 M 次前向。
与主干 ``DeepEns`` 的区别：DeepEns 集成的是确定性网络、只有分歧项；
这里集成的是变分混合专家，同时有专家内方差与专家间分歧。

用法::

    python -m geovb2.ensemble --exp exp_s30 \
        --weights ../outputs/lab/geovb2/exp_s30/weights/baseline_base.pth \
                  ../outputs/lab/geovb2/exp_s30/weights/baseline_s1.pth \
                  ../outputs/lab/geovb2/exp_s30/weights/baseline_s2.pth
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]   # 仓库根（本文件在 code/geovb2/<子包>/ 下）
LAB = ROOT / "outputs" / "lab" / "geovb2"
PARAMS = ("vp", "vs", "rho")


def run(weights: list[Path], exp: str = "exp_s30", device: str | None = None,
        radius: int = 7, save: bool = False) -> dict:
    from geovb2.evaluator import V2Evaluator
    from inverse import dl_defaults as DL
    from inverse.dataset import ExperimentDataset
    from inverse.uncertainty import audit, format_audit
    from inverse.util import compute_metrics, format_metrics

    dev = DL.pick_device(device)
    ds = ExperimentDataset(exp, split="test")
    data = ds.as_input(with_truth=True, stride=1)

    mus, sigmas = {}, {}
    print(f"[集成] {len(weights)} 个模型")
    for w in weights:
        ev = V2Evaluator(weights=str(w), device=dev,
                         cfg={"window_radius": radius})
        res = ev(data)
        for k in PARAMS:
            mus.setdefault(k, []).append(np.asarray(res.mean[k], dtype=np.float64))
            sigmas.setdefault(k, []).append(np.asarray(res.std[k], dtype=np.float64))
        single = compute_metrics(res.mean, data.truth)
        print(f"  {Path(w).name:<28} R2 {single['vp']['r2']:.4f}/"
              f"{single['vs']['r2']:.4f}/{single['rho']['r2']:.4f}")

    m = len(weights)
    mean_ens, std_ens, agree = {}, {}, {}
    for k in PARAMS:
        mu = np.mean(mus[k], axis=0)
        second = np.mean([s ** 2 + u ** 2 for s, u in zip(sigmas[k], mus[k])], axis=0)
        var = np.maximum(second - mu ** 2, 1e-12)
        mean_ens[k] = mu.astype(np.float32)
        std_ens[k] = np.sqrt(var).astype(np.float32)
        agree[k] = np.sqrt(np.maximum(
            np.mean([(u - mu) ** 2 for u in mus[k]], axis=0), 0.0)).astype(np.float32)

    metrics = compute_metrics(mean_ens, data.truth)
    print("\n集成指标  [win15_center]")
    print(format_metrics(metrics, protocol="win15_center"))
    print()
    print("集成不确定性审计")
    print(format_audit(audit(type("R", (), {
        "mean": mean_ens, "std": std_ens})(), data.truth)))

    corr = {}
    for k in PARAMS:
        e = np.abs(mean_ens[k].astype(np.float64) - np.asarray(data.truth[k], dtype=np.float64))
        corr[k] = {
            "rho_sigma": float(np.corrcoef(e.ravel(), std_ens[k].ravel())[0, 1]),
            "rho_agreement": float(np.corrcoef(e.ravel(), agree[k].ravel())[0, 1]),
        }
    print("\n  rho(|e|, sigma_ens) " + "  ".join(
        f"{k}={corr[k]['rho_sigma']:.3f}" for k in PARAMS))
    print("  rho(|e|, disagreement) " + "  ".join(
        f"{k}={corr[k]['rho_agreement']:.3f}" for k in PARAMS))

    out = {"n_models": m, "members": [str(p) for p in weights],
           "metrics": {k: {a: float(b) for a, b in d.items()}
                       for k, d in metrics.items()},
           "corr": corr}
    if save:
        import json
        p = LAB / exp / "diagnostics" / "ensemble.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n已保存 {p}")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="多种子集成评估")
    ap.add_argument("--exp", default="exp_s30")
    ap.add_argument("--weights", nargs="+", required=True)
    ap.add_argument("--device", default=None)
    ap.add_argument("--radius", type=int, default=7)
    ap.add_argument("--save", action="store_true")
    args = ap.parse_args(argv)
    run([Path(w) for w in args.weights], args.exp, args.device, args.radius,
        args.save)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
