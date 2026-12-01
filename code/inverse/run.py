# -*- coding: utf-8 -*-
"""所有反演方法共用的训练 / 评估 / 出图入口。

各方法目录下的 ``run_train.py`` / ``run_plot.py`` 只是薄封装，真正的流程
在这里，避免 11 个方法各写一份重复的 150 行脚本。

统一的滑窗策略与设备选择来自 :mod:`inverse.dl_defaults`：

- **训练/验证**：``slice`` 模式，每条训练道以其为中心取半径 ``radius`` 的窗口
- **评估**：同一几何做滑窗拼接，只取中心列（``STANDARD.md`` §4）
- **设备**：有 GPU 就用 GPU

优化器超参的默认值取各方法 ``train.py`` 里的 ``LR`` / ``WEIGHT_DECAY``；
模块里没有定义时不传，用方法自己的默认值。

用法
----
```python
# 方法目录下的 run_train.py
from ..run import run
if __name__ == "__main__":
    raise SystemExit(run("WGAN"))
```

```bash
python -m inverse.methods.wgan.run_train --epochs 1000
python -m inverse.methods.wgan.run_train --eval-only
python -m inverse.methods.wgan.run_plot --stride 1
```
"""
from __future__ import annotations

import argparse
import importlib
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
#: 每个实验的产物根目录：outputs/experiments/<exp>/
EXPERIMENTS_DIR = ROOT / "outputs" / "experiments"
#: 兼容旧布局（只读回退用；新结果一律写 EXPERIMENTS_DIR）
LEGACY_WEIGHT_DIR = ROOT / "outputs" / "weights"
#: 临时权重区。默认训练写这里——跑冒烟、调超参、验证 bug 时都不该动正式权重。



#: 目录名与方法名不按规则对应时在此登记（slug 只能处理 ``-`` / 空格的替换）
_SLUG_OVERRIDES = {"Geo-VBMILE": "geovbmile"}


def slug(method: str) -> str:
    """方法名转文件名词干：``Geo-MILE`` → ``geo_mile``。

    ``Geo-VBMILE`` 的目录是 ``geovbmile``（无下划线），由
    :data:`_SLUG_OVERRIDES` 显式指定。
    """
    if method in _SLUG_OVERRIDES:
        return _SLUG_OVERRIDES[method]
    return method.lower().replace("-", "_").replace(" ", "_")


def _eval_cfg(args, base: dict | None = None) -> dict:
    """训练/评估/出图共用的 cfg：基础项 + ``--cfg`` 覆盖。

    三处必须是同一份覆盖，否则消融权重（如去掉专家适配器）在评估时会被装进
    带适配器的模型，报「权重缺少 N 个张量」。
    """
    cfg: dict = dict(base or {})
    if getattr(args, "cfg", None):
        _deep_update(cfg, json.loads(args.cfg))
    return cfg


def _deep_update(dst: dict, src: dict) -> dict:
    """把 ``src`` 深合并进 ``dst``（嵌套 dict 递归，其余直接覆盖）。"""
    for k, v in src.items():
        if isinstance(v, dict) and isinstance(dst.get(k), dict):
            _deep_update(dst[k], v)
        else:
            dst[k] = v
    return dst


def _set_seed(seed: int) -> None:
    """固定 python / numpy / torch / cuda 的随机种子。"""
    import random

    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        # 速度优先：打开 cuDNN 自动调优、不强求确定性。
        # 代价是同一 seed 的两次训练仍有 ~1e-3 量级漂移（实测整网重复运行
        # 差 2e-4）；要逐位复现时再开 deterministic=True 并接受约 2 倍变慢。
        torch.backends.cudnn.benchmark = True
    print(f"  随机种子 {seed}（cuDNN 自动调优，非逐位确定）")


def weight_dir(exp: str) -> Path:
    """本实验的权重目录：``outputs/experiments/<exp>/weights``。"""
    return EXPERIMENTS_DIR / exp / "weights"


def figure_dir(exp: str) -> Path:
    """本实验的出图目录：``outputs/experiments/<exp>/figures``。"""
    return EXPERIMENTS_DIR / exp / "figures"


def weight_path(method: str, exp: str, tag: str | None = None) -> Path:
    """权重文件路径（按实验分目录，不同实验互不覆盖）。

    ``tag`` 为空时是主结果 ``<method>.pth``；给 ``tag`` 则 ``<method>_<tag>.pth``，
    供消融实验单独落盘。
    """
    stem = slug(method) + (f"_{tag}" if tag else "")
    return weight_dir(exp) / f"{stem}.pth"


def legacy_weight_path(method: str, exp: str) -> Path:
    """旧布局路径（``outputs/weights/<method>_<exp>.pth``，已迁移），仅用于只读回退。"""
    return LEGACY_WEIGHT_DIR / f"{slug(method)}_{exp}.pth"


def resolve_weight(method: str, exp: str, tag: str | None = None) -> Path:
    """读权重时的实际路径：优先新布局，找不到再回退旧布局。"""
    p = weight_path(method, exp, tag)
    if p.exists() or tag is not None:
        return p
    legacy = legacy_weight_path(method, exp)
    return legacy if legacy.exists() else p


def _method_module(method: str, leaf: str):
    """取方法目录下的模块；不存在则返回 None。"""
    pkg = f"inverse.methods.{slug(method)}"
    try:
        return importlib.import_module(f"{pkg}.{leaf}")
    except ModuleNotFoundError:
        return None


def _defaults(method: str) -> dict:
    """方法自带的学习率 / 权重衰减默认值。"""
    mod = _method_module(method, "train")
    return {
        "lr": getattr(mod, "LR", None) if mod else None,
        "weight_decay": getattr(mod, "WEIGHT_DECAY", None) if mod else None,
        "optimizer": getattr(mod, "OPTIMIZER", None) if mod else None,
    }


def build_loaders(exp: str, radius: int, batch_size: int):
    """构造 train / val / test 三个 DataLoader。"""
    from inverse.section_dataset import make_section_loaders

    loaders = make_section_loaders(exp, radius=radius, batch_size=batch_size)
    n_train = len(loaders["train"].dataset)
    n_val = len(loaders["val"].dataset)
    width = 2 * radius + 1
    print(f"  train {n_train:3d} 窗口 × {width} 道  (slice)")
    print(f"  val   {n_val:3d} 窗口 × {width} 道  (slice)")
    print(f"  评估  逐道滑窗 × {width} 道，取中心列拼接")
    if n_train < 8:
        print(f"  [注意] 训练样本仅 {n_train} 个，可能欠拟合")
    return loaders["train"], loaders["val"], loaders["test"]


def train(method: str, args) -> Path:
    """训练并保存权重。"""
    from inverse import dl_defaults as DL
    from inverse import registry

    device = DL.pick_device(args.device)
    # 未显式给 --seed 时用全项目统一默认值，保证方法之间可比
    seed = args.seed if args.seed is not None else DL.DEFAULT_SEED
    _set_seed(seed)
    args.seed = seed          # 元数据里记的就是实际用的种子

    defaults = _defaults(method)

    from inverse.prior_meta import dataset_info as _ds_info

    _ds = _ds_info(args.exp)
    print(f"[1] 数据（{method}）")
    if _ds.get("fingerprint"):
        print(f"  数据集 {_ds['dataset_family']} / 低频 {_ds['lowfreq_dataset']}"
              f"（sigma={_ds['lowfreq_sigma']}）  指纹 {_ds['fingerprint']}")
    else:
        print(f"  数据集指纹缺失：{_ds.get('hint', '未知')}")
    train_dl, val_dl, _ = build_loaders(args.exp, args.radius, args.batch)

    print("\n[2] 模型")
    cfg: dict = {"epochs": args.epochs,
                 "ckpt_every": args.ckpt_every,
                 # 只固定输入通道；输出通道由各方法自己决定
                 # （确定性方法 3，NSP 之类带方差头的是 6）
                 "arch": {"in_channels": 9}}

    _eval_cfg(args, cfg)      # 与评估/出图共用同一份 --cfg 覆盖
    if getattr(args, "cfg", None):
        print(f"  配置覆盖: {args.cfg}")
    if args.lr is not None:
        cfg["lr"] = args.lr
    elif defaults["lr"] is not None:
        cfg["lr"] = defaults["lr"]
    if args.weight_decay is not None:
        cfg["weight_decay"] = args.weight_decay
    elif defaults["weight_decay"] is not None:
        cfg["weight_decay"] = defaults["weight_decay"]

    trainer = registry.create_trainer(method, cfg=cfg, device=device)
    model = trainer.build_model()
    print(f"  参数量 {sum(p.numel() for p in model.parameters()):,}")
    print(f"  设备   {DL.device_info(device)}")

    lr = cfg.get("lr", "方法默认")
    wd = cfg.get("weight_decay", "方法默认")
    opt = defaults["optimizer"] or "方法默认"
    print(f"\n[3] 训练 {args.epochs} 轮, {opt} lr={lr}, wd={wd}, "
          f"batch={args.batch}")

    weight_dir(args.exp).mkdir(parents=True, exist_ok=True)
    # 唯一一条产物规则：已有权重默认不覆盖。冒烟、调参、验证 bug 都不会误伤
    # 已验收的 checkpoint；确认要替换时加 --force。
    out_path = weight_path(method, args.exp, args.tag)
    if getattr(args, "no_save", False):
        out_path = None                     # 明确要求不写盘，照常训练（冒烟用）
    elif out_path.exists() and not args.force:
        # 不覆盖已有权重时**不训练**：以前是照训一场、最后不落盘，
        # DeepEns 这种在 fit 里靠 out_path 收集成员的实现会白跑 40 分钟还什么都不剩。
        print(f"  已有权重 {out_path.name}，跳过训练（需要替换请加 --force）")
        return out_path

    t0 = time.time()
    supports_resume = bool(getattr(trainer, "supports_resume", False))
    fit_kwargs: dict = {"epochs": args.epochs, "out_path": out_path}
    if supports_resume:
        fit_kwargs["resume"] = args.resume
    elif args.resume:
        print(f"  {method} 覆写了训练循环，不支持断点续训；忽略 --resume")
    trainer.fit(train_dl, val_dl, **fit_kwargs)
    elapsed = time.time() - t0
    print(f"\n耗时 {elapsed:.1f}s ({elapsed / max(args.epochs, 1):.2f}s/轮)")

    if str(device).startswith("cuda"):
        print(DL.cuda_memory_report())
    if out_path is not None and out_path.exists():
        size = out_path.stat().st_size / 1024 / 1024
        print(f"权重: {out_path} ({size:.1f} MB)" if size >= 1
              else f"权重: {out_path} ({size * 1024:.0f} KB)")
    # 训练元数据：方法/种子/轮数/配置 + 数据集指纹 + 先验（含全协方差）
    if out_path is not None:
        from datetime import datetime as _dt

        from inverse import prior_meta

        run_info = {
            "method": method,
            "exp": args.exp,
            "tag": args.tag,
            "seed": args.seed,
            "epochs": args.epochs,
            "cfg": cfg,
            "created": _dt.now().isoformat(timespec="seconds"),
            "dataset": prior_meta.dataset_info(args.exp),
        }
        prior = {"used": False, "reason": "该方法不使用先验"}
        if hasattr(trainer, "criterion"):
            try:
                model_ = locals().get("model")
                prior = prior_meta.from_model(
                    model_, method,
                    mode=getattr(model_, "prior_mode", "diag"),
                    kl_theta_weight=float(getattr(
                        trainer.criterion, "kl_theta_weight", 0.0)) or None,
                    exp=args.exp)
            except Exception as exc:      # 元数据不该阻断训练结果
                prior = {"used": False,
                         "error": f"{type(exc).__name__}: {exc}"}
        side = prior_meta.save_meta(out_path, run_info, prior)
        print(f"元数据: {side.name}")

    return out_path


def _report_uq(method: str, exp: str, data, result,
               out_dir: Path | None = None) -> None:
    """有不确定性的方法：打印审计表；给了 ``out_dir`` 就顺带出两张图。"""
    if getattr(result, "std", None) is None:
        return
    from inverse.plot_uncertainty import save_uncertainty_figures
    from inverse.uncertainty import audit, format_audit

    print()
    print(f"不确定性审计  [{method}]")
    print(format_audit(audit(result, data.truth)))

    if out_dir is not None:
        print()
        save_uncertainty_figures(out_dir, method, exp, data, result,
                                 prefix=slug(method))


def evaluate(method: str, args, weights: Path | None) -> None:
    """整剖面评估：滑窗拼接 + R² 为主指标（``STANDARD.md`` §4 / §6）。"""
    from inverse import dl_defaults as DL
    from inverse import registry
    from inverse.dataset import ExperimentDataset
    from inverse.util import compute_metrics, format_metrics

    device = DL.pick_device(args.device)
    print("\n[4] 评估（滑窗拼接）")

    ds = ExperimentDataset(args.exp, split="test")
    # 解析方法（无 train 模块，如 BLI）的正演算子是物理量纲的：归一化流程含
    # 分位裁剪 + log1p，二者不可逆，会把强反射削平。这里给它们原始道集。
    analytic = _method_module(method, "train") is None
    data = ds.as_input(with_truth=True, max_traces=args.eval_traces,
                       stride=args.stride, raw_seismic=analytic)
    print(f"  {data.gathers.shape[2]} 道, 设备 {device}"
          + ("（解析方法：使用原始道集）" if analytic else ""))

    evaluator = registry.create_evaluator(
        method, weights=str(weights) if weights else None, device=device,
        cfg=_eval_cfg(args, {"window_radius": args.radius}))
    t0 = time.time()
    result = evaluator(data)
    print(f"  耗时 {time.time() - t0:.1f}s  口径 {result.meta.get('protocol')}")

    print()
    print(format_metrics(compute_metrics(result.mean, data.truth),
                         protocol=str(result.meta.get("protocol"))))
    print()
    print(format_metrics(compute_metrics(data.lowfreq, data.truth),
                         protocol="low-frequency"))
    _report_uq(method, args.exp, data, result)


def plot(method: str, args) -> int:
    """出两张结果图；指标始终在完整测试集上算（``STANDARD.md`` §4.2）。"""
    from inverse import dl_defaults as DL
    from inverse import registry
    from inverse.dataset import ExperimentDataset
    from inverse.plot_section import save_result_figures
    from inverse.util import compute_metrics, format_metrics

    analytic = _method_module(method, "train") is None
    weights = resolve_weight(method, args.exp, args.tag)
    if not analytic and not weights.exists():
        print(f"权重不存在: {weights}，请先训练")
        return 1

    device = DL.pick_device(args.device)
    ds = ExperimentDataset(args.exp, split="test")
    evaluator = registry.create_evaluator(
        method, weights=str(weights) if not analytic else None, device=device,
        cfg=_eval_cfg(args, {"window_radius": args.radius}))

    data = ds.as_input(with_truth=True, stride=args.stride)
    t0 = time.time()
    result = evaluator(data)
    print(f"{data.gathers.shape[2]} 道出图, 推理 {time.time() - t0:.1f}s")
    # 带 tag 的消融实验，图名前缀加上 tag，避免覆盖主结果
    fig_prefix = slug(method) + (f"_{args.tag}" if args.tag else "")
    save_result_figures(figure_dir(args.exp), method, args.exp, data, result,
                        prefix=fig_prefix)
    # 混合专家方法：出专家分配图（硬分配 / 各专家概率 / 熵 / 专家分歧）
    from inverse.plot_experts import save_expert_figures

    for p in save_expert_figures(figure_dir(args.exp), method, args.exp, data,
                                 result, prefix=fig_prefix):
        print(f"保存: {p}")
    _report_uq(method, args.exp, data, result, out_dir=figure_dir(args.exp))

    if args.stride != 1:
        print(f"\n[注意] 出图用了 stride={args.stride}，指标改在完整测试集上计算")
        data = ds.as_input(with_truth=True)
        t0 = time.time()
        result = evaluator(data)
        print(f"完整剖面推理 {time.time() - t0:.1f}s")

    print()
    print(format_metrics(compute_metrics(result.mean, data.truth),
                         protocol=str(result.meta.get("protocol"))))
    print()
    print(format_metrics(compute_metrics(data.lowfreq, data.truth),
                         protocol="low-frequency"))
    return 0


def run(method: str, mode: str = "train", argv=None) -> int:
    """入口分发。``mode="plot"`` 时只出图。"""
    from inverse import dl_defaults as DL

    ap = argparse.ArgumentParser(description=f"{method} 训练与评估")
    ap.add_argument("--exp", default="exp_s30", help="实验数据集名")
    ap.add_argument("--epochs", type=int, default=DL.DEFAULT_EPOCHS)
    ap.add_argument("--lr", type=float, default=None, help="学习率；省略用方法默认")
    ap.add_argument("--weight-decay", type=float, default=None,
                    help="权重衰减；省略用方法默认")
    ap.add_argument("--radius", type=int, default=DL.DEFAULT_RADIUS,
                    help="窗口半径；窗宽 = 2*radius+1")
    ap.add_argument("--batch", type=int, default=DL.DEFAULT_BATCH)
    ap.add_argument("--device", default=None, help="cpu / cuda；省略则自动选 GPU")
    ap.add_argument("--eval-traces", type=int, default=None,
                    help="评估道数；None 为全部")
    ap.add_argument("--stride", type=int, default=1,
                    help="评估抽道间隔（1 = 全部）")
    ap.add_argument("--resume", action="store_true",
                    help="从 <权重>.ckpt 断点接着训练（含优化器与轮次）；"
                         "仅对使用基类训练循环的方法有效（如 xLSTM）")
    ap.add_argument("--ckpt-every", type=int, default=10,
                    help="每多少轮写一次断点（默认 10）")
    ap.add_argument("--cfg", default=None,
                    help='覆盖配置的 JSON，如 \'{"arch": {"expert_adapters": false}}\'')
    ap.add_argument("--tag", default=None,
                    help="权重文件名后缀，用于消融实验（如 --tag noadapt），不影响主结果")
    ap.add_argument("--seed", type=int, default=None, help="随机种子（不设则不可复现）")
    ap.add_argument("--force", action="store_true",
                    help="覆盖已有权重（默认不覆盖，避免冒烟训练毁掉正式 checkpoint）")
    ap.add_argument("--eval-only", action="store_true",
                    help="跳过训练，直接用已有权重评估")
    args = ap.parse_args(argv)

    if mode == "plot":
        return plot(method, args)

    weights = resolve_weight(method, args.exp, args.tag)
    if args.eval_only:
        if not weights.exists():
            print(f"权重不存在: {weights}")
            return 1
    elif _method_module(method, "train") is None:
        print(f"{method} 无需训练（解析方法），直接评估")
    else:
        weights = train(method, args)

    evaluate(method, args,
             weights if (weights is not None and weights.exists()) else None)
    return 0


__all__ = ["run", "train", "evaluate", "plot", "slug", "weight_path"]