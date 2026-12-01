# -*- coding: utf-8 -*-
"""判别器能力审计：能不能把真值剖面和生成器输出分开。

训练日志里判别器给出的分数可以是任意大的数，但**分数大不等于有判别力**。
一个只会喊"±100"、对真值和假值给出同样分布的判别器，对生成器没有任何
约束作用。所以这里直接量化分离能力。

判据
----
- **AUC**（真值 vs 生成器输出）：0.5 = 完全分不开，1.0 = 完美分开。
  这是最核心的一条——AUC≈0.5 时，对抗项只是在给生成器加噪声。
- **Wasserstein 估计** `E[D(real)] − E[D(fake)]`：生成器要最小化的量。
- **对照**：低频模型（应当被判为"假"）、真值加噪（应当被判为"假"但仍像真值）。
  若判别器对加噪真值毫无反应，说明它抓的不是"地质合理性"，而是别的捷径。

用法
----
```bash
python -m inverse.methods.wgan.audit_discriminator
python -m inverse.methods.wgan.audit_discriminator --split val
```
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

ROOT = Path(__file__).resolve().parents[4]
WEIGHT_DIR = ROOT / "outputs" / "weights"
FIG_DIR = ROOT / "figures" / "inverse"


def auc(scores_pos: np.ndarray, scores_neg: np.ndarray) -> float:
    """AUC = P(正样本分数 > 负样本分数)，用秩统计算，不依赖 sklearn。"""
    n_pos, n_neg = len(scores_pos), len(scores_neg)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    allscores = np.concatenate([scores_pos, scores_neg])
    order = allscores.argsort()
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(allscores) + 1)
    # 处理并列：同分取平均秩
    _, inv, counts = np.unique(allscores, return_inverse=True, return_counts=True)
    if (counts > 1).any():
        sums = np.zeros(len(counts))
        np.add.at(sums, inv, ranks)
        ranks = (sums / counts)[inv]
    rank_pos = ranks[:n_pos].sum()
    return float((rank_pos - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def collect(method="WGAN", exp="exp_s30", split="test", radius=7,
            max_windows=512, device=None) -> dict:
    """在同一批窗口上给真值、生成器输出、低频模型、加噪真值打分。"""
    from inverse import dl_defaults as DL
    from torch.utils.data import DataLoader

    from inverse.methods.wgan.model import (build_discriminator, build_model)
    from inverse.section_dataset import SectionDataset

    device = DL.pick_device(device)
    path = WEIGHT_DIR / f"{method.lower()}_{exp}.pth"
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not (isinstance(payload, dict) and "discriminator" in payload):
        raise RuntimeError(
            f"{path} 里没有 discriminator。需要先用新版 train.py 训练一次，"
            f"它会把生成器与判别器一起存。")

    gen = build_model().to(device)
    disc = build_discriminator().to(device)
    gen.load_state_dict(payload["model"])
    disc.load_state_dict(payload["discriminator"])
    gen.eval()
    disc.eval()
    print(f"权重来自第 {payload.get('epoch', '?')} 轮"
          f"（val={payload.get('val', float('nan')):.4f}）")

    # 必须按训练时的几何切窗（W = 2r+1）：判别器只见过这么宽的剖面，拿整
    # 剖面（W=1361）喂它既是分布外，又只算一个样本，AUC 在 n=1 上没有意义。
    ds = SectionDataset(exp, split=split, mode="slice", radius=radius)
    loader = DataLoader(ds, batch_size=16, shuffle=False)
    print(f"{split} 集 {len(ds)} 个窗口（宽 {2 * radius + 1} 道），"
          f"取前 {max_windows} 个")

    groups = {"真值": [], "生成器": [], "低频模型": [], "真值+噪声": []}
    seen = 0
    with torch.no_grad():
        for batch in loader:
            x = batch[0].to(device)
            y = batch[1].to(device)
            fake = gen(x)
            low = x[:, -3:]                       # 最后 3 通道是归一化低频
            noisy = y + 0.3 * torch.randn_like(y) * y.std()

            groups["真值"].append(disc(y).cpu().numpy())
            groups["生成器"].append(disc(fake).cpu().numpy())
            groups["低频模型"].append(disc(low).cpu().numpy())
            groups["真值+噪声"].append(disc(noisy).cpu().numpy())
            seen += x.shape[0]
            if seen >= max_windows:
                break

    return {k: np.concatenate(v) for k, v in groups.items()}


def report(scores: dict) -> None:
    real, fake = scores["真值"], scores["生成器"]
    a = auc(real, fake)
    w = float(real.mean() - fake.mean())

    print()
    print(f"{'来源':<12}{'样本':>8}{'D 均值':>12}{'D 标准差':>12}")
    print("-" * 46)
    for k, v in scores.items():
        print(f"{k:<12}{len(v):>8}{v.mean():>12.2f}{v.std():>12.2f}")
    print()
    print(f"真值 vs 生成器：AUC = {a:.3f}   Wasserstein = {w:+.2f}")
    print(f"真值 vs 低频模型：AUC = {auc(scores['真值'], scores['低频模型']):.3f}")
    print(f"真值 vs 真值+噪声：AUC = {auc(scores['真值'], scores['真值+噪声']):.3f}")
    print()
    if a < 0.6:
        print("判读：AUC 接近 0.5，判别器已分不开真假。这有两种解释，"
              "必须结合生成器质量区分：")
        print("  (a) 生成器已逼近真值、D 无从区分 —— 这是对抗训练的均衡态，"
              "也是期望结果；")
        print("  (b) 生成器崩坏（输出趋同）而 D 也退化 —— 假均衡。")
        print("  对照下方多样性与剖面的 R²：前者高、后者接近 1 即为 (a)。")
    elif a > 0.95:
        print("判读：判别器完胜——生成器远未骗过它。对抗项仍在强力拉扯，"
              "重建项会被压制，通常对应生成器崩坏或训练早期。")
    else:
        print("判读：判别器有中等判别力，对抗信号有效且尚未饱和。")


def plot(scores: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.5))
    en = {"真值": "real", "生成器": "generated",
          "低频模型": "low-frequency", "真值+噪声": "real+noise"}
    colors = {"真值": "#2b6cb0", "生成器": "#c53030",
              "低频模型": "#dd6b20", "真值+噪声": "#38a169"}
    lo = min(v.min() for v in scores.values())
    hi = max(v.max() for v in scores.values())
    bins = np.linspace(lo, hi, 40)
    for k, v in scores.items():
        ax.hist(v, bins=bins, alpha=0.55, label=f"{en[k]} (μ={v.mean():.1f})",
                color=colors[k])
    ax.set_xlabel("discriminator score")
    ax.set_ylabel("count")
    ax.set_title("WGAN discriminator: real vs generated", fontweight="bold")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"保存: {path}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="WGAN 判别器能力审计")
    ap.add_argument("--exp", default="exp_s30")
    ap.add_argument("--split", default="test", choices=("train", "val", "test"))
    ap.add_argument("--radius", type=int, default=7)
    ap.add_argument("--max-windows", type=int, default=512)
    ap.add_argument("--device", default=None)
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args(argv)

    scores = collect(exp=args.exp, split=args.split, radius=args.radius,
                     max_windows=args.max_windows, device=args.device)
    report(scores)
    if not args.no_plot:
        FIG_DIR.mkdir(parents=True, exist_ok=True)
        plot(scores, FIG_DIR / "wgan_discriminator.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())