# -*- coding: utf-8 -*-
"""重建 ``results.jsonl``：对每个已有权重重跑一次评估，只写标量结果。

为什么需要：早先的记账把 ``inverse.uncertainty.audit`` 返回的逐像素中间量
（``_pit`` / ``_z`` / ``_sigma`` / ``_abserr``，百万级元素）也写进了 jsonl，
单文件涨到 2.3 GB。现在 runner 已经过滤掉这些键，但历史文件要重做一遍。

每个权重旁的 ``<权重>.calib.json`` 里存了完整的 cfg，所以不需要重新猜配置：
直接按它重建评估器，跑一次评估，写一行。

用法::

    python -m geovb2.rebuild_results --exp exp_s30 [--dry-run]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]   # 仓库根（本文件在 code/geovb2/<子包>/ 下）
LAB = ROOT / "outputs" / "lab" / "geovb2"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="重建结果日志")
    ap.add_argument("--exp", default="exp_s30")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    wdir = LAB / args.exp / "weights"
    weights = sorted(wdir.glob("*.pth"))
    if not weights:
        print(f"没有权重: {wdir}")
        return 1

    rows = []
    for w in weights:
        calib_p = Path(str(w) + ".calib.json")
        if not calib_p.exists():
            print(f"  跳过 {w.name}（没有 calib.json，无法重建配置）")
            continue
        calib = json.loads(calib_p.read_text(encoding="utf-8"))
        cfg = dict(calib.get("cfg", {}))
        cfg.setdefault("variant", calib.get("variant", w.stem))
        cfg.setdefault("seed", 0)
        rows.append((w, cfg))
    print(f"待重建 {len(rows)} 个权重")
    if args.dry_run:
        for w, cfg in rows:
            print(f"  {w.name:<28} variant={cfg.get('variant')} seed={cfg.get('seed')}")
        return 0

    # 直接复用 runner 的评估函数（它内部已过滤私有键并追加一行）
    from geovb2.runner import evaluate

    class _A:
        exp = args.exp
        stride = 1
        tag = None
        device = None

    out = LAB / args.exp / "results.jsonl"
    if out.exists():
        out.unlink()
        print(f"  已删除旧文件（原来包含逐像素中间量）")
    for w, cfg in rows:
        a = _A()
        a.tag = w.stem.split("_", 1)[1] if "_" in w.stem else None
        print(f"\n=== {w.name} ({cfg.get('variant')}, seed={cfg.get('seed')}) ===")
        try:
            evaluate(w, a, cfg)
        except Exception as exc:            # 单个权重失败不该中断整体重建
            print(f"  [跳过] {type(exc).__name__}: {exc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
