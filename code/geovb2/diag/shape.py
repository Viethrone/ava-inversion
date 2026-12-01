# -*- coding: utf-8 -*-
"""形状评估：把"模型形状"与"报告近似"分开量。

对同一个权重，同时算两种口径的 PIT-KS / CRPS / 中心区间覆盖：

1. ``gauss``：把 K 个专家混合**矩匹配成单个高斯**——这就是现行上报方式；
2. ``mix``  ：用**真正的 K 分量混合** ``Σ_k π_k N(μ_k, σ_k²)``。

两者的差 = "把混合压成单高斯"损失了多少；``mix`` 的绝对水平 = 模型真实形状。
如果 ``mix`` 明显好于 ``gauss``，说明形状问题有一部分出在**报告**而不是模型，
零训练成本即可改进。

用法::

    python -m geovb2.shape_eval --weights <pth> [--exp exp_s30] [--arch 24]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ..analysis import dist

ROOT = Path(__file__).resolve().parents[3]   # 仓库根（本文件在 code/geovb2/<子包>/ 下）
LAB = ROOT / "outputs" / "lab" / "geovb2"
PARAMS = ("vp", "vs", "rho")


def collect(weights: Path, exp: str = "exp_s30", radius: int = 7,
            device: str | None = None, base_channels: int | None = None,
            batch: int = 16, var_clamp_min: float | None = None) -> dict:
    """按评估协议（逐道滑窗、只取中心列）收集逐像素的分布参数。"""
    from geovb2.evaluator import V2Evaluator
    from inverse import dl_defaults as DL
    from inverse.dataset import ExperimentDataset, load_stats
    from inverse.section_dataset import SectionDataset

    dev = DL.pick_device(device)
    arch = {}
    if base_channels:
        arch["base_channels"] = base_channels
    if var_clamp_min is not None:
        arch["var_clamp_min"] = var_clamp_min
    ev = V2Evaluator(weights=str(weights), device=dev,
                     cfg={"window_radius": radius, **({"arch": arch} if arch else {})})
    ev.load()

    ds = SectionDataset(exp, split="test", mode="slice", radius=radius)
    stats = load_stats(exp)
    mean_t = np.array(stats["target"]["mean"], dtype=np.float64).reshape(3, 1)
    std_t = np.array(stats["target"]["std"], dtype=np.float64).reshape(3, 1)
    n, h = len(ds), ds.nz

    mu = np.zeros((3, h, n)); sg = np.zeros((3, h, n))
    emu = np.zeros((3, 3, h, n)); esg = np.zeros((3, 3, h, n)); gate = np.zeros((3, h, n))
    truth = np.zeros((3, h, n))

    chunk_x, idx = [], []
    def flush():
        if not chunk_x:
            return
        x = torch.stack(chunk_x).to(dev)
        with torch.no_grad():
            out = ev.forward(ev._model, x)
        final = out["final_pred"].cpu().numpy()            # (B,6,H,W)
        emus = out["expert_mus"].cpu().numpy()             # (B,K,3,H,W)
        elv = out["expert_logvars"].cpu().numpy()
        zsoft = out["z_soft"].cpu().numpy()                # (B,K,H,W)
        for j, i in enumerate(idx):
            mu[:, :, i] = final[j, :3, :, radius]
            sg[:, :, i] = np.exp(0.5 * final[j, 3:, :, radius])
            emu[:, :, :, i] = emus[j, :, :, :, radius]
            esg[:, :, :, i] = np.exp(0.5 * elv[j, :, :, :, radius])
            gate[:, :, i] = zsoft[j, :, :, radius]
        chunk_x.clear(); idx.clear()

    with torch.no_grad():
        for i in range(n):
            x, y, _ = ds[i]
            chunk_x.append(x); idx.append(i)
            truth[:, :, i] = y[:, :, radius].numpy()
            if len(chunk_x) >= batch:
                flush()
        flush()

    phys = lambda a, k: a * float(std_t[k, 0]) + float(mean_t[k, 0])   # noqa: E731
    out = {"radius": radius, "n_traces": n}
    for k, name in enumerate(PARAMS):
        out[name] = {
            "truth": phys(truth[k], k),
            "mu_gauss": phys(mu[k], k),
            "sigma_gauss": sg[k] * float(std_t[k, 0]),
            "mu_experts": np.stack([phys(emu[kk, k], k) for kk in range(3)]),
            "sigma_experts": np.stack([esg[kk, k] * float(std_t[k, 0])
                                       for kk in range(3)]),
            "gate": np.stack([gate[kk] for kk in range(3)]),
        }
    return out


def _stats(comps, y, mu):
    return dist.summarize(comps, y, mu)


def run(weights: Path, exp: str = "exp_s30", device: str | None = None,
        base_channels: int | None = None, var_clamp_min: float | None = None,
        save: bool = True) -> dict:
    from inverse.util import compute_metrics

    d = collect(weights, exp, device=device, base_channels=base_channels,
                var_clamp_min=var_clamp_min)
    res = {"weights": str(weights), "exp": exp, "n_traces": d["n_traces"]}
    print(f"[权重] {Path(weights).name}   留出测试道 {d['n_traces']} 条\n")
    print(f"{'参数':<5}{'口径':<7}{'R2':>8}{'PIT-KS':>8}{'CRPS':>9}"
          f"{'cov50':>7}{'cov68':>7}{'cov90':>7}{'cov95':>7}{'σ/MAE':>7}")
    for k in PARAMS:
        g = d[k]; y = g["truth"]; mu = g["mu_gauss"]
        r2 = compute_metrics({k: mu}, {k: y})[k]["r2"]
        mu3 = np.stack([g["mu_experts"][i] for i in range(3)])
        sg3 = np.stack([g["sigma_experts"][i] for i in range(3)])
        for label, comps in (
            ("gauss", dist.components_from_gaussian(mu, g["sigma_gauss"])),
            ("mix", dist.components_from_mixture(g["gate"], mu3, sg3)),
        ):
            s = _stats(comps, y, mu)
            res.setdefault(k, {})[label] = s
            print(f"{k:<5}{label:<7}{r2:>8.4f}{s['pit_ks']:>8.3f}{s['crps']:>9.2f}"
                  f"{s['cov50']:>7.3f}{s['cov68']:>7.3f}{s['cov90']:>7.3f}"
                  f"{s['cov95']:>7.3f}{float(np.mean(g['sigma_gauss']))/max(s['mae'],1e-9):>7.2f}")
    if save:
        p = LAB / exp / "diagnostics"
        p.mkdir(parents=True, exist_ok=True)
        out = p / f"shape_{Path(weights).stem}.json"
        out.write_text(json.dumps(res, ensure_ascii=False, indent=2, default=str),
                       encoding="utf-8")
        print(f"\n已保存 {out}")
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="形状评估（PIT/CRPS/分位覆盖）")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--exp", default="exp_s30")
    ap.add_argument("--device", default=None)
    ap.add_argument("--base-channels", type=int, default=None)
    ap.add_argument("--var-clamp-min", type=float, default=None)
    args = ap.parse_args(argv)
    run(Path(args.weights), args.exp, args.device, args.base_channels,
        args.var_clamp_min)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
