# -*- coding: utf-8 -*-
"""v2 实验入口：训练 / 评估 / 记账。

与主干 ``inverse/run.py`` 的关系：只借它的**协议**（滑窗几何、还原、指标、
不确定性审计），不借它的产物目录与注册表。产物全部落在
``outputs/lab/geovb2/<exp>/``，与主干 ``outputs/experiments/`` 物理隔离，
互不覆盖。

用法::

    python -m geovb2.runner --list-variants
    python -m geovb2.runner --variant baseline --tag base
    python -m geovb2.runner --variant loop_full --tag lf1 --epochs 1000
    python -m geovb2.runner --eval-only --weights outputs/lab/.../baseline_base.pth
    python -m geovb2.runner --variant baseline --tag probe --epochs 30 --no-save

每次评估都会往 ``results.jsonl`` 追加一行，便于多轮实验后横向对比；
不要手改这个文件，它是实验日志的唯一机读来源。
"""
from __future__ import annotations

import argparse
import json
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
LAB_ROOT = ROOT / "outputs" / "lab" / "geovb2"


# ---------------------------------------------------------------- 路径
def weight_path(exp: str, variant: str, tag: str | None = None) -> Path:
    stem = variant + (f"_{tag}" if tag else "")
    return LAB_ROOT / exp / "weights" / f"{stem}.pth"


def _json_default(o):
    """numpy 标量/数组 -> 原生类型（审计结果里会混进 np.float32）。"""
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"不可序列化: {type(o).__name__}")


def results_path(exp: str) -> Path:
    return LAB_ROOT / exp / "results.jsonl"


# ---------------------------------------------------------------- 种子
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    import torch
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = True
    print(f"  随机种子 {seed}（cuDNN 自动调优，非逐位确定）")


# ---------------------------------------------------------------- 训练
def train(variant: str, args, cfg: dict) -> Path | None:
    from geovb2.trainer import V2Trainer
    from inverse import dl_defaults as DL
    from inverse.section_dataset import make_section_loaders

    device = DL.pick_device(args.device)
    print(f"\n[1] 数据  exp={args.exp}")
    loaders = make_section_loaders(args.exp, radius=cfg["radius"],
                                   batch_size=cfg["batch"])
    n_train = len(loaders["train"].dataset)
    n_val = len(loaders["val"].dataset)
    print(f"  train {n_train} 窗口 x {2 * cfg['radius'] + 1} 道 (slice)，"
          f"val {n_val} 窗口，评估逐道滑窗取中心列")

    out = None if args.no_save else weight_path(args.exp, variant, args.tag)
    if out is not None and out.exists() and not args.force:
        print(f"  已有权重 {out.name}，跳过训练（需要替换加 --force）")
        return out

    print(f"\n[2] 训练 {cfg['epochs']} 轮  variant={variant}")
    cfg = dict(cfg)
    cfg["exp"] = args.exp
    trainer = V2Trainer(cfg=cfg, device=device)
    t0 = time.time()
    trainer.fit(loaders["train"], loaders["val"], epochs=cfg["epochs"],
                out_path=out)
    dt = time.time() - t0
    print(f"\n耗时 {dt:.1f}s ({dt / max(cfg['epochs'], 1):.2f}s/轮)")
    if out is not None and out.exists():
        print(f"权重: {out}")
        print(f"校准: {out}.calib.json")
    return out


# ---------------------------------------------------------------- 评估
def evaluate(weights: Path, args, cfg: dict) -> dict:
    from geovb2.evaluator import V2Evaluator
    from inverse import dl_defaults as DL
    from inverse.dataset import ExperimentDataset
    from inverse.uncertainty import audit, format_audit
    from inverse.util import compute_metrics, format_metrics

    device = DL.pick_device(args.device)
    print(f"\n[3] 评估（滑窗拼接）  {Path(weights).name}")
    ds = ExperimentDataset(args.exp, split="test")
    data = ds.as_input(with_truth=True, stride=args.stride)
    print(f"  {data.gathers.shape[2]} 道，设备 {device}")

    ev_cfg = {"window_radius": cfg["radius"],
              # arch 里的 "prior" 只给训练器用（决定读哪份 GMM），评估端用不到；
              # 权重里已带先验 buffer，传进去会被 build_model 拒绝。
              "arch": {k: v for k, v in cfg["arch"].items() if k != "prior"},
              "calib_scale": cfg.get("calib_scale"),
              "report_obs_noise": cfg.get("report_obs_noise", False)}
    ev = V2Evaluator(weights=str(weights), device=device, cfg=ev_cfg)
    t0 = time.time()
    result = ev(data)
    print(f"  耗时 {time.time() - t0:.1f}s  口径 {result.meta.get('protocol')}")

    metrics = compute_metrics(result.mean, data.truth)
    lowfreq = compute_metrics(data.lowfreq, data.truth)
    print()
    print(format_metrics(metrics, protocol=str(result.meta.get("protocol"))))
    print()
    print(format_metrics(lowfreq, protocol="low-frequency"))
    print()
    print("不确定性审计")
    rep = audit(result, data.truth)
    print(format_audit(rep))
    # audit() 会把逐像素中间量（_pit/_z/_sigma/_abserr）一起返回，那是给人看的
    # 诊断数据（百万级元素）。写进 jsonl 会让每行上百 MB（实测单文件 2.3 GB），
    # 因此记账只保留标量结果。
    rep = {k: ({kk: vv for kk, vv in v.items()
                if not str(kk).startswith("_")}
               if isinstance(v, dict) else v)
           for k, v in rep.items() if not str(k).startswith("_")}

    # 学术口径：σ 与误差的空间对应能力（ρ(σ,|e|)），主干 README 用它判断
    # "σ 有没有指示性"，但审计表里没有这一项，这里补上。
    corr = {}
    for k in ("vp", "vs", "rho"):
        err = np.abs(np.asarray(result.mean[k]) - np.asarray(data.truth[k]))
        sig = np.asarray(result.std[k])
        corr[k] = float(np.corrcoef(err.ravel(), sig.ravel())[0, 1])
    print("\n  rho(sigma, |error|)  " +
          "  ".join(f"{k}={v:.3f}" for k, v in corr.items()))

    row = {
        "time": datetime.now().isoformat(timespec="seconds"),
        "variant": cfg.get("variant"),
        "tag": args.tag,
        "exp": args.exp,
        "seed": cfg.get("seed"),
        "epochs": cfg.get("epochs"),
        # 半径必须记：改半径会同时改训练与评估几何，混在一起聚合会污染均值
        "radius": cfg.get("radius"),
        "arch_base_channels": cfg.get("arch", {}).get("base_channels"),
        "weights": str(Path(weights).name),
        "protocol": result.meta.get("protocol"),
        "calib_scale": cfg.get("calib_scale"),
        "report_obs_noise": cfg.get("report_obs_noise", False),
        "metrics": {k: {m: float(v) for m, v in d.items()} for k, d in metrics.items()},
        "lowfreq": {k: {m: float(v) for m, v in d.items()} for k, d in lowfreq.items()},
        "uq": rep,
        "sigma_error_corr": corr,
        "cfg": {k: v for k, v in cfg.items() if k != "stats"},
    }
    p = results_path(args.exp)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False, default=_json_default) + "\n")
    print(f"\n  记账: {p}")
    return row


# ---------------------------------------------------------------- 入口
def main(argv=None) -> int:
    from geovb2 import config as C

    ap = argparse.ArgumentParser(description="Geo-VBMILE v2 实验区")
    ap.add_argument("--variant", default="baseline")
    ap.add_argument("--tag", default=None, help="权重名后缀（同一变体的多次尝试）")
    ap.add_argument("--exp", default="exp_s30")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--radius", type=int, default=None)
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--stride", type=int, default=1,
                    help="评估抽道间隔；正式指标必须为 1")
    ap.add_argument("--set", dest="overrides", action="append", default=None,
                    help="临时覆盖，如 --set seismic_weight=0.05 --set arch.num_experts=4")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--weights", default=None, help="--eval-only 时的权重路径")
    ap.add_argument("--force", action="store_true", help="覆盖已有权重")
    ap.add_argument("--no-save", action="store_true", help="只训练不落盘（冒烟）")
    ap.add_argument("--list-variants", action="store_true")
    args = ap.parse_args(argv)

    if args.list_variants:
        for v in C.variants():
            d = C._DELTAS[v]
            print(f"{v:12s} {json.dumps(d, ensure_ascii=False)}")
        return 0

    cfg = C.get(args.variant, C.parse_overrides(args.overrides))
    if args.epochs is not None:
        cfg["epochs"] = args.epochs
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.radius is not None:
        cfg["radius"] = args.radius
    if args.batch is not None:
        cfg["batch"] = args.batch

    print(f"变体 {args.variant}  " + C.describe(cfg))
    cfg["seed"] = int(cfg.get("seed", 0))
    set_seed(cfg["seed"])

    if args.eval_only:
        w = Path(args.weights) if args.weights else weight_path(
            args.exp, args.variant, args.tag)
        if not w.exists():
            print(f"权重不存在: {w}")
            return 1
        evaluate(w, args, cfg)
        return 0

    w = train(args.variant, args, cfg)
    if w is None:
        print("  --no-save：跳过评估")
        return 0
    if not Path(w).exists():
        print(f"权重不存在: {w}")
        return 1
    evaluate(w, args, cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
