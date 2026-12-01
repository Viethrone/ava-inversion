# -*- coding: utf-8 -*-
"""DeepEns —— 训练模式。

网络 + 损失函数 + 优化器。仅训练期使用，产出**多成员权重**后交
:class:`~.evaluator.DeepEnsEvaluator` 做评估。

训练方式
--------
M 个成员**独立**训练：各自不同的随机初始化（不同随机种子），同一份数据、
同一套损失与优化器。成员之间不共享参数、不互相看输出——分歧完全来自
初始化与训练轨迹的差异，这正是深度集成据以度量不确定性的来源。

损失为 Smooth L1，只在井位计算（``STANDARD.md`` §3.1）。

权重保存
--------
一个文件装全部成员，与统一入口的单文件约定一致：

```python
{"members": [sd_0, ...], "seeds": [...], "epochs": [...]}
```
"""
from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F

from ...base import TrainableMethod
from .model import NUM_MEMBERS, build_model

LR = 1e-3
WEIGHT_DECAY = 1e-5
OPTIMIZER = "AdamW"
SMOOTH_L1_BETA = 0.1

BASE_SEED = 2024


class DeepEnsTrainer(TrainableMethod):
    #: 覆写了 `fit`（自定义训练循环），不支持 --resume
    supports_resume = False
    """深度集成的训练实现。"""

    name = "DeepEns"
    provides_uq = True
    provides_moe = False

    def build_model(self):
        """单个成员。"""
        return build_model(**self.cfg.get("arch", {}))

    def build_optimizer(self, model):
        """AdamW，默认 lr 1e-3，可用 ``cfg`` 覆盖。"""
        lr = float(self.cfg.get("lr", LR))
        wd = float(self.cfg.get("weight_decay", WEIGHT_DECAY))
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)

    def compute_loss(self, pred: torch.Tensor, target: torch.Tensor,
                     mask: torch.Tensor | None = None, **kwargs):
        """Smooth L1 损失，只在训练道位置计算。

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
                f"DeepEns 的预测与标签尺寸不一致: pred {tuple(pred.shape)} "
                f"vs target {tuple(target.shape)}")

        beta = float(self.cfg.get("smooth_l1_beta", SMOOTH_L1_BETA))
        if mask is not None:
            loss = F.smooth_l1_loss(pred * mask, target * mask, beta=beta)
            return loss, {"smooth_l1": float(loss), "masked": True}

        loss = F.smooth_l1_loss(pred, target, beta=beta)
        return loss, {"smooth_l1": float(loss), "masked": False}

    # ------------------------------------------------------------ 训练
    def fit(self, train_loader, val_loader=None, epochs=None, out_path=None):
        """逐成员独立训练，最后把 M 份权重存进一个文件。

        每个成员从不同随机种子重新初始化，训练循环与基类一致（同一损失、
        同一优化器、按验证集最优保存）。
        """
        epochs = epochs or int(self.cfg.get("epochs", 100))
        n_members = int(self.cfg.get("num_members", NUM_MEMBERS))
        # 成员种子由 base_seed 派生（成员之间必须不同），
        # 而 base_seed 默认取全项目统一种子，保证与其他方法可比
        base_seed = int(self.cfg.get("base_seed", BASE_SEED))

        members, seeds = [], []
        # 成员权重写临时目录：即使调用方没给 out_path（冒烟 / --no-save），
        # 也照样把每个成员训完并收进内存，不会因为拿不到路径就白训一场。
        tmpdir = Path(tempfile.mkdtemp(prefix="deepens_members_"))
        try:
            for i in range(n_members):
                seed = base_seed + i
                seeds.append(seed)
                print(f"\n  ---- 成员 {i + 1}/{n_members}（种子 {seed}）----")

                torch.manual_seed(seed)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(seed)

                # 成员各自独立训练，借基类的单模型循环（按验证集最优保存）
                single_path = tmpdir / f"m{i}.pth"
                super().fit(train_loader, val_loader, epochs=epochs,
                            out_path=single_path)
                if single_path.exists():
                    members.append(torch.load(single_path, map_location="cpu",
                                              weights_only=False))
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

        if out_path and members:
            Path(out_path).parent.mkdir(parents=True, exist_ok=True)
            torch.save({"members": members, "seeds": seeds, "epochs": epochs},
                       out_path)
            return Path(out_path)
        return None


Adapter = DeepEnsTrainer

__all__ = ["DeepEnsTrainer", "Adapter", "LR", "WEIGHT_DECAY", "OPTIMIZER",
           "SMOOTH_L1_BETA", "BASE_SEED"]