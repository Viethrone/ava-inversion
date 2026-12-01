# -*- coding: utf-8 -*-
"""损失配比审计：重建项是否被对抗项淹没。

**不能看损失数值判断**。对抗损失是无界的实数分数（−200 ~ +500 都常见），
重建损失是归一化域的 Smooth L1（量级 0.03），两者单位不同、数值不可比。
真正决定谁主导训练的是**回传到生成器的梯度**。

本工具分别计算两项对生成器参数的梯度，报告：

| 指标 | 含义 |
|------|------|
| `‖g_adv‖` / `‖g_rec‖` | 两项的梯度范数，比值即"淹没"程度 |
| `cos(g_adv, g_rec)` | 两个方向是否互相抵触：接近 −1 说明在拔河 |
| 分组范数 | 分歧最大的参数组，通常是瓶颈 GRU 与输出头 |

判读经验：比值在 1 附近两项势均力敌；>10 就是淹没；<0.1 说明对抗项形同虚设。

用法
----
```bash
python -m inverse.methods.wgan.audit_balance
```
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

ROOT = Path(__file__).resolve().parents[4]
WEIGHT_DIR = ROOT / "outputs" / "weights"


def grad_norm(loss, params):
    """某一项损失对参数的梯度范数与向量。"""
    grads = torch.autograd.grad(loss, params, retain_graph=True,
                                allow_unused=True)
    vec = torch.cat([(g if g is not None else torch.zeros_like(p)).reshape(-1)
                     for g, p in zip(grads, params)])
    return float(vec.norm()), vec


def group_stats(gen, g_adv_vec, g_rec_vec) -> list[tuple[str, float, float]]:
    """按参数名前缀分组，看哪一组的分歧最大。"""
    params = [p for p in gen.parameters() if p.requires_grad]
    names = [n for n, p in gen.named_parameters() if p.requires_grad]
    out, offset = [], 0
    for n, p in zip(names, params):
        k = p.numel()
        a = g_adv_vec[offset:offset + k].norm()
        r = g_rec_vec[offset:offset + k].norm()
        out.append((n, float(a), float(r)))
        offset += k
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="WGAN 损失配比审计")
    ap.add_argument("--exp", default="exp_s30")
    ap.add_argument("--radius", type=int, default=7)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lambda-rec", type=float, default=None,
                    help="覆盖 λ_rec；省略则用方法默认值")
    ap.add_argument("--device", default=None)
    args = ap.parse_args(argv)

    from inverse import dl_defaults as DL
    from inverse import registry
    from inverse.methods.wgan import train as WT
    from inverse.methods.wgan.model import build_discriminator, build_model
    from inverse.section_dataset import make_section_loaders

    device = DL.pick_device(args.device)
    payload = torch.load(WEIGHT_DIR / f"wgan_{args.exp}.pth",
                         map_location="cpu", weights_only=False)
    gen = build_model().to(device)
    gen.load_state_dict(payload["model"] if "model" in payload else payload)
    gen.train()

    disc = build_discriminator().to(device)
    if isinstance(payload, dict) and "discriminator" in payload:
        disc.load_state_dict(payload["discriminator"])
    disc.eval()
    for p in disc.parameters():
        p.requires_grad_(False)

    lam_rec = args.lambda_rec
    if lam_rec is None:
        trainer = registry.create_trainer("WGAN", device=device)
        lam_rec = float(trainer.cfg.get("lambda_rec", WT.LAMBDA_REC))
    else:
        trainer = registry.create_trainer("WGAN", device=device)

    loaders = make_section_loaders(args.exp, radius=args.radius,
                                   batch_size=args.batch_size)
    batch = next(iter(loaders["train"]))
    x = batch[0].to(device)
    y = batch[1].to(device)
    mask = batch[2].to(device) if len(batch) > 2 else None

    params = [p for p in gen.parameters() if p.requires_grad]
    fake = gen(x)
    adv_loss = -disc(fake).mean()
    rec_loss, _ = trainer.compute_loss(fake, y, mask=mask)
    total_rec = lam_rec * rec_loss

    n_adv, v_adv = grad_norm(adv_loss, params)
    n_rec, v_rec = grad_norm(total_rec, params)
    cos = float(torch.nn.functional.cosine_similarity(
        v_adv.unsqueeze(0), v_rec.unsqueeze(0)))

    print(f"λ_rec = {lam_rec:g}")
    print()
    print(f"{'项':<18}{'损失值':>12}{'梯度范数':>14}")
    print("-" * 46)
    print(f"{'对抗项 −D(fake)':<18}{float(adv_loss):>12.3f}{n_adv:>14.4f}")
    print(f"{'重建项 λ_rec·rec':<18}{float(total_rec):>12.3f}{n_rec:>14.4f}")
    print()
    print(f"梯度范数比  ‖g_adv‖ / ‖g_rec‖ = {n_adv / max(n_rec, 1e-12):.1f} : 1")
    print(f"方向余弦    cos(g_adv, g_rec) = {cos:+.3f}")
    print()
    if n_adv > 10 * n_rec:
        print("判读：重建项的梯度被对抗项压制一个量级以上，重建项形同虚设。")
    elif n_adv > n_rec:
        print("判读：对抗项略占主导，但未到压倒性程度。")
    else:
        print("判读：重建项占主导，对抗项影响有限。")
    if cos < -0.2:
        print("      两项方向明显相抵触，训练会在两者之间来回摆动。")

    groups = group_stats(gen, v_adv, v_rec)
    groups.sort(key=lambda t: t[1] / max(t[2], 1e-12), reverse=True)
    print()
    print("分歧最大的参数组（对抗/重建 梯度范数比）")
    print(f"{'参数':<34}{'对抗':>10}{'重建':>10}{'比值':>9}")
    print("-" * 63)
    for name, a, r in groups[:6]:
        print(f"{name:<34}{a:>10.4f}{r:>10.4f}{a / max(r, 1e-12):>9.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())