# -*- coding: utf-8 -*-
"""诊断 2：不确定性为什么偏宽、为什么指示性弱。

背景
----
主干实测：1σ 覆盖 0.845-0.879（理论 0.683），σ ≈ 2.2×MAE，ECE 0.12-0.16，
ρ(σ,|e|) 只有 0.44-0.50。三个候选成因，代价从低到高：

1. **口径**：训练时优化的是 ``Var_marg + well_var``，评估只报 ``sqrt(Var_marg)``；
2. **结构**：``Var_marg = Σπ σ_k² + Σπ(μ_k−μ)²``。三个专家的先验均值相差很大
   （GMM 组分均值约 −0.78 / +0.79 / +0.83），若门控接近均匀，第二项就是由
   **先验差异**决定的近常量 —— 与数据无关，却占掉大部分方差。
3. **尺度**：只是整体放大了一个倍数。

本脚本一次把三者分开量：

- ``σ_within`` = sqrt(Σπ σ_k²)（专家内，随数据变化）
- ``σ_between`` = sqrt(Σπ(μ_k−μ)²)（专家间，`between share` 就是它的方差占比）
- ``k*`` = sqrt(mean((e/σ)²))：使高斯 NLL 最小的**全局缩放**（闭式解）。
  只用乘一个常数就能把 1σ 覆盖率拉回 0.683 —— 那说明问题主要在尺度。

用法::

    python -m geovb2.diagnose_uq                          # 默认查主干权重
    python -m geovb2.diagnose_uq --weights <pth> --save
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]   # 仓库根（本文件在 code/geovb2/<子包>/ 下）
#: 主干权重（诊断默认看它；本区权重用 --weights 指定）
TRUNK = ROOT / "outputs" / "experiments" / "exp_s30" / "weights" / "geovbmile.pth"
LAB = ROOT / "outputs" / "lab" / "geovb2"

PARAMS = ("vp", "vs", "rho")


def _stats(err: np.ndarray, sigma: np.ndarray) -> dict:
    """覆盖率 / CRPS / 指示性，全部在给定 σ 上算一遍（复用主干审计口径）。"""
    from inverse.uncertainty import audit_param

    sigma = np.maximum(np.asarray(sigma, dtype=np.float64), 1e-12)
    a = audit_param(np.zeros_like(err), sigma, -err)
    cov = a["coverage"]
    return {
        "cov1": float(cov[1]),
        "cov2": float(cov[2]),
        "crps": float(a["crps"]),
        "ece": float(a["ece"]),
        "corr": float(np.corrcoef(np.abs(err).ravel(), sigma.ravel())[0, 1]),
        "mean_sigma": float(sigma.mean()),
        "mae": float(np.abs(err).mean()),
    }


def run(weights: Path, exp: str = "exp_s30", device: str | None = None,
        save: bool = False) -> dict:
    from geovb2.evaluator import V2Evaluator
    from inverse import dl_defaults as DL
    from inverse.dataset import ExperimentDataset

    device = DL.pick_device(device)
    ds = ExperimentDataset(exp, split="test")
    data = ds.as_input(with_truth=True, stride=1)
    ev = V2Evaluator(weights=str(weights), device=device,
                     cfg={"window_radius": 7})
    result = ev(data)
    print(f"[权重] {weights}")
    print(f"[口径] {result.meta.get('protocol')}  "
          f"{data.gathers.shape[2]} 道\n")

    rows = {}
    print(f"{'参数':<6}{'σ总':>9}{'σ内':>9}{'σ间':>9}{'间占比':>9}"
          f"{'1σ总':>8}{'1σ仅内':>9}{'ρ(σ总)':>9}{'ρ(σ间)':>9}{'k*':>7}")
    for k in PARAMS:
        err = np.asarray(result.mean[k], dtype=np.float64) - np.asarray(data.truth[k])
        s_tot = np.asarray(result.std[k], dtype=np.float64)
        s_in = np.asarray(result.aleatoric[k], dtype=np.float64)
        s_bt = np.asarray(result.epistemic[k], dtype=np.float64)
        st = _stats(err, s_tot)
        si = _stats(err, np.maximum(s_in, 1e-12))
        k_star = float(np.sqrt(np.mean((err / np.maximum(s_tot, 1e-12)) ** 2)))
        scaled = _stats(err, s_tot * k_star)
        rows[k] = {
            "mean_sigma_total": st["mean_sigma"],
            "mean_sigma_within": si["mean_sigma"],
            "mean_sigma_between": float(s_bt.mean()),
            "between_share": float(np.mean(s_bt ** 2) / max(np.mean(s_tot ** 2), 1e-12)),
            "cov1_total": st["cov1"],
            "cov2_total": st["cov2"],
            "cov1_within_only": si["cov1"],
            "corr_total": st["corr"],
            "corr_between": _stats(err, np.maximum(s_bt, 1e-12))["corr"],
            "k_star": k_star,
            "cov1_scaled": scaled["cov1"],
            "cov2_scaled": scaled["cov2"],
            "crps": st["crps"],
            "crps_scaled": scaled["crps"],
            "crps_within_only": si["crps"],
        }
        r = rows[k]
        print(f"{k:<6}{r['mean_sigma_total']:>9.4g}{r['mean_sigma_within']:>9.4g}"
              f"{r['mean_sigma_between']:>9.4g}{r['between_share']:>9.2f}"
              f"{r['cov1_total']:>8.3f}{r['cov1_within_only']:>9.3f}"
              f"{r['corr_total']:>9.3f}{r['corr_between']:>9.3f}{r['k_star']:>7.2f}")

    print("\n[解读]")
    share = float(np.mean([rows[k]["between_share"] for k in PARAMS]))
    if share > 0.5:
        print(f"  专家间方差占 {share * 100:.0f}%：σ 主要由**专家分歧**撑着，"
              "而专家分歧又由先验均值差决定 -> 这是结构问题，"
              "改尺度只能治标（见 C 组：方差结构 / 先验）")
    else:
        print(f"  专家内方差占 {(1 - share) * 100:.0f}%：σ 主要由似然噪声与专家内 σ_k 决定")
    ks = [rows[k]["k_star"] for k in PARAMS]
    covs = ", ".join(f"{rows[k]['cov1_scaled']:.3f}" for k in PARAMS)
    print(f"  最优全局缩放 k* = {', '.join(f'{v:.2f}' for v in ks)}"
          f"；缩放后 1σ 覆盖 {covs}（理论 0.683）")
    if all(abs(k - 1.0) > 0.15 for k in ks):
        print("  -> k* 明显偏离 1：至少一部分偏宽**只是尺度**，"
              "事后温度缩放即可修正（不改训练）")
    else:
        print("  -> k* 接近 1：σ 的整体尺度其实对得上，"
              "问题在**形**（与误差不同构）而不是量")

    summary = {"weights": str(weights), "exp": exp,
               "protocol": result.meta.get("protocol"), "params": rows}
    if save:
        p = LAB / exp / "diagnostics"
        p.mkdir(parents=True, exist_ok=True)
        out = p / f"uq_{Path(weights).stem}.json"
        out.write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                       encoding="utf-8")
        print(f"\n已保存 {out}")
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="不确定性分解与校准诊断")
    ap.add_argument("--weights", default=str(TRUNK))
    ap.add_argument("--exp", default="exp_s30")
    ap.add_argument("--device", default=None)
    ap.add_argument("--save", action="store_true")
    args = ap.parse_args(argv)
    run(Path(args.weights), args.exp, args.device, args.save)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
