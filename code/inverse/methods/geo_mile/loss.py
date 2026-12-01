# -*- coding: utf-8 -*-
"""Geo-MILE 的损失：确定性 Smooth L1 + 先验基线的组分监督。

Geo-MILE 是 Geo-VBMILE 的确定性特例——同一个网络、同一份井位 GMM 先验，只取
混合后验均值做监督，没有 KL(θ)（也就没有变分后验），不报不确定性。

三个 Geo 方法共用 ``inverse/geo_prior.py`` 的先验基线，所以这里同样有门控监督
与逐专家项。否则"专家是地质分区"这件事在 Geo-MILE 上无从体现，对比就变成
"一个有分区、一个没有"，而不是"确定性 vs 变分后验"。

```text
loss = SmoothL1(μ, y)                                     β = 0.1，仅井位
     + gate_weight   · CE(z, r)
     + expert_weight · Σ_k r_k·SmoothL1(μ_k, y) / Σ_k r_k
```

逐专家项用 Smooth L1 而非高斯 NLL：Geo-MILE 没有方差输出。
``mask`` 为 ``None`` 时退化为全剖面平均。
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...geo_prior import gate_ce, masked_mean


class GeoMILELoss(nn.Module):
    """井位 Smooth L1（与其余确定性方法口径一致）+ 组分监督。

    参数
    ----
    beta : float
        Smooth L1 在 ``|x| < beta`` 区间内取平方、之外取线性；默认 0.1。
    gate_weight : float
        门控监督 ``CE(z, r)`` 的权重；``0`` 关闭。
    expert_weight : float
        逐专家项权重；``0`` 关闭。
    """

    def __init__(self, beta: float = 0.1, gate_weight: float = 0.0,
                 expert_weight: float = 0.0):
        super().__init__()
        self.beta = float(beta)
        self.gate_weight = float(gate_weight)
        self.expert_weight = float(expert_weight)

    def _l1_experts(self, expert_mus, target, r, mask) -> torch.Tensor:
        """逐专家 Smooth L1：专家 k 只对 ``r_k`` 大的井样本负责。"""
        diff = target.unsqueeze(1) - expert_mus                 # (B,K,3,H,W)
        per = F.smooth_l1_loss(diff, torch.zeros_like(diff),
                               beta=self.beta, reduction="none").mean(dim=2)
        weight = r * mask                                       # (B,K,H,W)
        return (per * weight).sum() / (weight.sum() + 1e-8)

    def forward(self, model_output: dict, target: torch.Tensor,
                mask: torch.Tensor | None = None,
                gate_target: torch.Tensor | None = None,
                **kwargs) -> tuple[torch.Tensor, dict]:
        """``model_output["final_pred"][:, :3]`` 与归一化标签比对。"""
        if isinstance(model_output, dict):
            mu = model_output["final_pred"][:, :3]
        else:
            mu = model_output
            model_output = {"final_pred": mu}

        # 逐元素算 Smooth L1 再按掩码求平均；不能先把两边乘 mask 再整体平均，
        # 那会把损失按井位比例缩小（STANDARD.md §3）
        diff = mu - target
        per_elem = F.smooth_l1_loss(diff, torch.zeros_like(diff),
                                    beta=self.beta, reduction="none")
        loss = masked_mean(per_elem.mean(dim=1, keepdim=True), mask)

        ce_term = torch.zeros((), device=mu.device)
        l1_expert = torch.zeros((), device=mu.device)
        if gate_target is not None and (self.gate_weight or self.expert_weight):
            if self.gate_weight and "z_soft" in model_output:
                ce_term = gate_ce(model_output["z_soft"], gate_target, mask)
            if self.expert_weight and "expert_mus" in model_output:
                l1_expert = self._l1_experts(model_output["expert_mus"],
                                             target, gate_target, mask)

        total = (loss + self.gate_weight * ce_term
                 + self.expert_weight * l1_expert)
        return total, {
            "total": total,
            "smooth_l1": loss.detach(),
            "gate_ce": ce_term.detach(),
            "l1_expert": l1_expert.detach(),
            "masked": mask is not None,
        }


__all__ = ["GeoMILELoss"]