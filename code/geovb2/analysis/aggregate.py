# -*- coding: utf-8 -*-
"""汇总 ``results.jsonl``：按变体聚合成 均值 ± 标准差，并标出种子噪声。

为什么需要：实测 **同配置不同种子** 的 R² 差到 0.005–0.007，比绝大多数变体
之间的差异还大（``inverse/STANDARD.md`` §3.0 早有警告）。单种子比较基本没有
统计意义，本脚本把"几个种子、均值多少、波动多大"摆在一起，避免拿噪声当结论。

用法::

    python -m geovb2.aggregate                 # 全表
    python -m geovb2.aggregate --min-seeds 2   # 只看有种子重复的变体
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]   # 仓库根（本文件在 code/geovb2/<子包>/ 下）
LAB = ROOT / "outputs" / "lab" / "geovb2"
PARAMS = ("vp", "vs", "rho")


def load(exp: str = "exp_s30") -> list[dict]:
    p = LAB / exp / "results.jsonl"
    if not p.exists():
        raise FileNotFoundError(f"没有结果文件 {p}")
    return [json.loads(line) for line in
            p.read_text(encoding="utf-8").splitlines() if line.strip()]


def summarize(rows: list[dict]) -> dict:
    """按 (variant) 聚合；同变体不同 tag/seed 视为重复实验。"""
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        # 按 "变体 + tag 去尾数字" 分组：tag 编码了实验系列（d0/d1/d2 是一组，
        # g0/g1/g2 是另一组）。只按 variant 分会把不同 clamp/轮数的 run 混在一起。
        stem = re.sub(r"\d+$", "", str(r.get("tag") or ""))
        groups[f"{r['variant']}/{stem or '-'}"].append(r)
    out = {}
    for v, rs in groups.items():
        seeds = sorted({int(r.get("seed", -1)) for r in rs})
        item = {"n": len(rs), "seeds": seeds}
        for k in PARAMS:
            vals = [float(r["metrics"][k]["r2"]) for r in rs]
            item[f"R2_{k}"] = (sum(vals) / len(vals),
                               (max(vals) - min(vals)) / 2 if len(vals) > 1 else 0.0)
            covs = [float(r["uq"][k]["coverage"]["1"]) for r in rs]
            item[f"cov1_{k}"] = sum(covs) / len(covs)
            crps = [float(r["uq"][k]["crps"]) for r in rs]
            item[f"crps_{k}"] = sum(crps) / len(crps)
            rho = [float(r.get("sigma_error_corr", {}).get(k, float("nan")))
                   for r in rs]
            item[f"rho_{k}"] = sum(rho) / len(rho)
        out[v] = item
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="按变体聚合实验结果")
    ap.add_argument("--exp", default="exp_s30")
    ap.add_argument("--min-seeds", type=int, default=1)
    ap.add_argument("--all-radius", action="store_true",
                    help="默认只统计协议半径 7；加此开关统计全部")
    args = ap.parse_args(argv)

    rows = load(args.exp)
    if not args.all_radius:
        rows = [r for r in rows if int(r.get("radius") or 7) == 7]
    table = summarize(rows)
    items = [(v, d) for v, d in table.items() if len(d["seeds"]) >= args.min_seeds]
    items.sort(key=lambda kv: -kv[1]["R2_vp"][0])

    print(f"{'变体':<12}{'n':>3} {'种子':<12}"
          f"{'R2 vp':>14}{'R2 vs':>14}{'R2 rho':>14}"
          f"{'1s_vp':>7}{'CRPS_vp':>9}{'rho_s':>7}")
    print("-" * 92)
    for v, d in items:
        r2 = "".join(f"{d[f'R2_{k}'][0]:>9.4f}±{d[f'R2_{k}'][1]:.4f}"
                     for k in PARAMS)
        print(f"{v:<12}{d['n']:>3} {str(d['seeds']):<12}{r2}"
              f"{d['cov1_vp']:>7.3f}{d['crps_vp']:>9.1f}{d['rho_vp']:>7.3f}")

    # 种子噪声：取有 ≥2 个种子的变体，看同变体内的极差
    spreads = [d["R2_vp"][1] * 2 for d in table.values() if len(d["seeds"]) > 1]
    if spreads:
        print(f"\n同变体跨种子的 R² 极差：最大 {max(spreads):.4f}、"
              f"平均 {sum(spreads) / len(spreads):.4f}")
        print("判据：变体间差异小于这个极差时，**不能**下结论（除非多种子均值同向）。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
