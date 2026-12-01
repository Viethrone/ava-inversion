# -*- coding: utf-8 -*-
"""WGAN —— 训练模式。

生成器 + 判别器的对抗训练。仅训练期使用，产出**生成器权重**后交
:class:`~.evaluator.WGANEvaluator` 做评估；判别器不进入评估。

对抗目标
--------
Wasserstein 距离 + 梯度惩罚（WGAN-GP）：

```text
L_D = E[D(fake)] - E[D(real)] + λ_gp · GP
L_G = -E[D(fake)] + λ_rec · SmoothL1(fake·mask, target·mask)
```

``λ_rec`` 保证生成器除了骗过判别器，还要在井位贴合标签——纯对抗目标对
反演这种逐点回归问题是欠约束的。``GP`` 是在真假样本连线上采点、罚其梯度
范数偏离 1。

每个迭代先更新 ``n_critic`` 次判别器，再更新一次生成器。选最优权重仍按
验证集上的**重建损失**（不是判别器分数），这样保存的模型对反演任务是好的。

优化器
------
生成器与判别器各一个 AdamW，lr 见模块常量。
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from ...base import TrainableMethod
from .model import build_discriminator, build_model

LR = 1e-3
WEIGHT_DECAY = 1e-5
OPTIMIZER = "AdamW"
SMOOTH_L1_BETA = 0.1

LAMBDA_GP = 10.0      # 梯度惩罚权重。WGAN-GP 的常用默认值。
                      # 它把 critic 的梯度尺度钉在 1，使 λ_rec 可迁移；
                      # 代价是二阶反向，见 fit() 里的显存处理。
LAMBDA_REC = 100.0    # 重建项权重
N_CRITIC = 1          # 每个生成器步对应的判别器步数。
                      # 判别器容量是生成器的 5 倍、样本只有 12 个窗口，
                      # 取 5 会让它完胜，因此降到 1。
WARMUP_EPOCHS = 300   # 纯重建预热轮数，之后才引入对抗项


class WGANTrainer(TrainableMethod):
    #: 覆写了 `fit`（自定义训练循环），不支持 --resume
    supports_resume = False
    """WGAN 的对抗训练实现。"""

    name = "WGAN"
    provides_uq = False
    provides_moe = False

    def build_model(self):
        """生成器（评估只用它）。"""
        return build_model(**self.cfg.get("arch", {}))

    def build_optimizer(self, model):
        """生成器优化器。"""
        lr = float(self.cfg.get("lr", LR))
        wd = float(self.cfg.get("weight_decay", WEIGHT_DECAY))
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)

    # ------------------------------------------------------------ 损失
    def wasserstein_loss(self, d_real: torch.Tensor,
                         d_fake: torch.Tensor) -> torch.Tensor:
        """判别器视角的 Wasserstein 距离（越小越好）。"""
        return d_fake.mean() - d_real.mean()

    def gradient_penalty(self, discriminator, real: torch.Tensor,
                         fake: torch.Tensor) -> torch.Tensor:
        """真假样本连线上的梯度范数偏离 1 的惩罚。"""
        n = real.size(0)
        alpha = torch.rand(n, 1, 1, 1, device=real.device)
        interp = (alpha * real + (1 - alpha) * fake).requires_grad_(True)
        score = discriminator(interp)
        grads = torch.autograd.grad(
            outputs=score, inputs=interp,
            grad_outputs=torch.ones_like(score),
            create_graph=True, retain_graph=True)[0]
        penalty = ((grads.reshape(n, -1).norm(2, dim=1) - 1) ** 2).mean()
        del grads, score, interp
        return penalty

    def compute_loss(self, pred: torch.Tensor, target: torch.Tensor,
                     mask: torch.Tensor | None = None, **kwargs):
        """Smooth L1 重建损失，只在训练道位置计算（``STANDARD.md`` §3.1）。

        Parameters
        ----------
        pred, target : (N, 3, H, W)
            预测与标签，均为归一化真值。
        mask : (N, 1, H, W) | None
            训练道标记；为 ``None`` 时退化为全剖面监督。

        Returns
        -------
        (loss, parts)
            ``parts`` 仅用于日志。
        """
        if pred.shape != target.shape:
            raise RuntimeError(
                f"WGAN 的预测与标签尺寸不一致: pred {tuple(pred.shape)} "
                f"vs target {tuple(target.shape)}")

        beta = float(self.cfg.get("smooth_l1_beta", SMOOTH_L1_BETA))
        if mask is not None:
            loss = F.smooth_l1_loss(pred * mask, target * mask, beta=beta)
            return loss, {"smooth_l1": float(loss), "masked": True}

        loss = F.smooth_l1_loss(pred, target, beta=beta)
        return loss, {"smooth_l1": float(loss), "masked": False}

    # ------------------------------------------------------------ 训练
    def fit(self, train_loader, val_loader=None, epochs=None, out_path=None):
        """对抗训练循环，覆盖基类的单优化器版本。

        每个迭代：``N_CRITIC`` 次判别器更新 → 1 次生成器更新。最优权重按
        验证集重建损失挑选，不用判别器分数。
        """
        from pathlib import Path

        epochs = epochs or int(self.cfg.get("epochs", 100))
        lam_gp = float(self.cfg.get("lambda_gp", LAMBDA_GP))
        lam_rec = float(self.cfg.get("lambda_rec", LAMBDA_REC))
        n_critic = int(self.cfg.get("n_critic", N_CRITIC))
        warmup = int(self.cfg.get("warmup_epochs", WARMUP_EPOCHS))

        gen = self.build_model().to(self.device)
        disc = build_discriminator(self.cfg.get("arch", {}).get(
            "out_channels", 3)).to(self.device)
        opt_g = self.build_optimizer(gen)
        opt_d = torch.optim.AdamW(disc.parameters(),
                                  lr=float(self.cfg.get("lr", LR)),
                                  weight_decay=float(self.cfg.get("weight_decay",
                                                                 WEIGHT_DECAY)))
        best = float("inf")

        for ep in range(epochs):
            gen.train()
            disc.train()
            warming = ep < warmup
            rec_sum = d_sum = g_sum = 0.0

            for batch in train_loader:
                x = batch[0].to(self.device)
                y = batch[1].to(self.device)
                mask = batch[2].to(self.device) if len(batch) > 2 else None

                # ---- 重建预热：只有重建项，判别器完全不参与
                # 判别器 1.03M 参数对生成器 218K、训练样本只有 12 个窗口，
                # 一上来就对抗会让它必然完胜，生成器随即退缩到均值。
                # 先让生成器在纯监督下立住基座，再交给对抗项精修。
                if warming:
                    opt_g.zero_grad()
                    fake_warm = gen(x)
                    rec_warm, _ = self.compute_loss(fake_warm, y, mask=mask)
                    rec_warm.backward()
                    opt_g.step()
                    rec_sum += float(rec_warm)
                    continue

                # ---- 判别器：最大化 D(real) - D(fake)
                # fake 在判别器循环内不变（生成器这一步不更新），只算一次；
                # 真/假拼成一个 2N 批前向，省掉一半的启动开销。
                with torch.no_grad():
                    fake_detached = gen(x)
                for _ in range(n_critic):
                    opt_d.zero_grad()
                    scores = disc(torch.cat([y, fake_detached], dim=0))
                    n_real = y.shape[0]
                    w_dist = scores[n_real:].mean() - scores[:n_real].mean()
                    del scores
                    gp = None
                    if lam_gp > 0:
                        gp = self.gradient_penalty(disc, y, fake_detached)
                        d_loss = w_dist + lam_gp * gp
                    else:
                        d_loss = w_dist
                    d_loss.backward()
                    opt_d.step()
                    d_last = float(d_loss)
                    # 二阶图必须立刻放掉，否则显存随训练累积并最终 OOM
                    del d_loss, w_dist, gp

                # ---- 生成器：-D(fake) + λ_rec·重建
                # 冻结判别器参数，梯度只回到生成器；否则每个迭代还会给
                # 判别器算一份用不上的梯度，显存与时间都白花。
                disc.requires_grad_(False)
                opt_g.zero_grad()
                fake = gen(x)
                rec, _ = self.compute_loss(fake, y, mask=mask)
                g_loss = -disc(fake).mean() + lam_rec * rec
                g_loss.backward()
                opt_g.step()
                disc.requires_grad_(True)

                rec_sum += float(rec)
                d_sum += d_last
                g_sum += float(g_loss)

            n_batch = max(len(train_loader), 1)
            rec_avg = rec_sum / n_batch
            if self.device != "cpu":
                torch.cuda.empty_cache()

            if val_loader is not None:
                v = self.validate(gen, val_loader)
                if v < best and out_path:
                    best = v
                    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
                    # 键名用 "model"：基类的权重加载器取 state_dict/model 键，
                    # 因此评估端仍只拿到生成器；判别器存在旁边供审计脚本用。
                    torch.save({
                        "model": gen.state_dict(),
                        "discriminator": disc.state_dict(),
                        "val": v,
                        "epoch": ep + 1,
                    }, out_path)
                tag = "[warmup] " if warming else ""
                print(f"  epoch {ep + 1}/{epochs}  {tag}rec={rec_avg:.4f}  "
                      f"D={d_sum / n_batch:+.3f}  G={g_sum / n_batch:+.3f}  "
                      f"val={v:.4f}")
            else:
                tag = "[warmup] " if warming else ""
                print(f"  epoch {ep + 1}/{epochs}  {tag}rec={rec_avg:.4f}  "
                      f"D={d_sum / n_batch:+.3f}  G={g_sum / n_batch:+.3f}")

        return Path(out_path) if out_path else None


Adapter = WGANTrainer

__all__ = ["WGANTrainer", "Adapter", "LR", "WEIGHT_DECAY", "OPTIMIZER",
           "SMOOTH_L1_BETA", "LAMBDA_GP", "LAMBDA_REC", "N_CRITIC",
           "WARMUP_EPOCHS"]