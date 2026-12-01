# -*- coding: utf-8 -*-
"""Geo-VBMILE 的负 ELBO。

::

    neg_elbo = nll_well + seismic_weight · seismic_nll + λ_z·KL(z) + λ_θ·KL(θ)

四块分开实现，见下面的四个小节：

| 块 | 作用 | 默认 |
|----|------|------|
| 井位项 | 井标签的高斯 NLL（矩匹配边缘 ``N(y; μ, σ_y²+Var)``），只在井位算 | 开 |
| 地震项 | 采样参数正演回道集与观测道集的 NLL，即物理闭环 | **关**（``seismic_weight=0``） |
| KL(z) | 门控后验与空间分配先验 | 开 |
| KL(θ) | 专家参数后验与先验 | 开 |

地震项默认关闭的理由：**其余方法都没有地震闭环**（UNet-GRU / TCN / CNN / WGAN /
NSP / Evidential / DeepEns 都是纯井位监督），开着它就等于在对比里多给本方法一路
信息，比出来的差异说不清来自方法还是来自多出来的约束。需要做「物理闭环是否
有用」的消融时，把 ``seismic_weight`` 设为正数即可。

观测噪声方差是可学习参数（``noise_mode="learned"``），初值须按归一化后数据的残差
尺度标定——归一化标签 std 约为 1，残差 0.1 对应 10% 相对误差。
"""
from __future__ import annotations

import math
from typing import List, Optional, Union

import torch
import torch.nn as nn

from ...geo_prior import gate_ce, masked_mean
def _gaussian_nll(mu: torch.Tensor, var: torch.Tensor, target: torch.Tensor,
                  clip_diff: float) -> torch.Tensor:
    """逐元素高斯 NLL：``0.5·((y−μ)²/var + log 2π + log var)``。

    残差先按 ``clip_diff`` 截断，抑制离群点把损失拉爆。
    """
    diff = (target - mu).clamp(-clip_diff, clip_diff)
    return 0.5 * (diff ** 2 / var + math.log(2 * math.pi) + torch.log(var))


# ================================================================ 损失
class VBELBOLoss(nn.Module):
    """Geo-VBMILE 的负 ELBO。

    参数
    ----
    seismic_weight : float
        地震项权重，**默认 0（关闭）**。设为正数即启用物理闭环——此时训练器
        必须提供正演结果，否则会报错而不是静默跳过。
    seismic_obs_noise_init / well_obs_noise_init : float
        观测噪声标准差初值。
    clip_diff : float
        残差截断幅值。
    kl_z_weight / kl_theta_weight : float
        两个 KL 项的权重。
    expert_lambdas : list[float] | str | None
        逐专家的 ``KL(θ)`` 权重；``None`` 为均匀。
    noise_mode : {"learned", "fixed"}
        ``learned`` 时方差是参数、进优化器；``fixed`` 时作为 buffer 固定在初值。
    """

    def __init__(self,
                 seismic_weight: float = 0.0,
                 gate_weight: float = 0.0,
                 expert_weight: float = 0.0,
                 seismic_obs_noise_init: float = 0.1,
                 well_obs_noise_init: float = 0.1,
                 clip_diff: float = 10.0,
                 kl_z_weight: float = 1.0,
                 kl_theta_weight: float = 1.0,
                 expert_lambdas: Optional[Union[List[float], str]] = None,
                 noise_mode: str = "learned"):
        super().__init__()
        if noise_mode not in ("learned", "fixed"):
            raise ValueError(f"noise_mode 只能是 learned 或 fixed，收到 {noise_mode!r}")
        self.noise_mode = str(noise_mode)

        log_seismic = torch.tensor(math.log(seismic_obs_noise_init ** 2))
        log_well = torch.tensor(math.log(well_obs_noise_init ** 2))
        if self.noise_mode == "fixed":
            # 固定 σ_y 时似然尺度是硬的，初值必须按训练残差 RMS 标定。
            self.register_buffer("log_seismic_var", log_seismic)
            self.register_buffer("log_well_var", log_well)
        else:
            self.log_seismic_var = nn.Parameter(log_seismic)
            self.log_well_var = nn.Parameter(log_well)

        self.seismic_weight = float(seismic_weight)
        self.gate_weight = float(gate_weight)
        self.expert_weight = float(expert_weight)
        self.clip_diff = float(clip_diff)
        self.kl_z_weight = float(kl_z_weight)
        self.kl_theta_weight = float(kl_theta_weight)

        if isinstance(expert_lambdas, str):
            expert_lambdas = [float(v) for v in expert_lambdas.split(",")]
        if expert_lambdas is not None:
            expert_lambdas = torch.as_tensor(list(expert_lambdas), dtype=torch.float32)
            if expert_lambdas.dim() != 1:
                raise ValueError("expert_lambdas 应为一维")
        self.expert_lambdas = expert_lambdas

    # ------------------------------------------------------------ 噪声方差
    @property
    def seismic_var(self) -> torch.Tensor:
        return torch.exp(self.log_seismic_var)

    @property
    def well_var(self) -> torch.Tensor:
        return torch.exp(self.log_well_var)

    @property
    def uses_seismic(self) -> bool:
        """是否启用地震闭环。训练器据此决定要不要做正演。"""
        return self.seismic_weight > 0.0

    # ------------------------------------------------------------ 井位项
    def _nll_well(self, mu, logvar, target, mask):
        """井标签的高斯 NLL，用矩匹配边缘分布 ``N(y; μ, σ_y² + Var_marg)``。"""
        var = torch.exp(logvar) + self.well_var
        return masked_mean(_gaussian_nll(mu, var, target, self.clip_diff), mask)

    # ------------------------------------------------------------ 地震项
    def _nll_seismic(self, syn, obs):
        """地震似然：``p(d | θ_sample)`` 在逐元素独立高斯下的 NLL。"""
        nll = _gaussian_nll(syn, self.seismic_var, obs, self.clip_diff)
        return torch.nan_to_num(nll, nan=0.0, posinf=1e6, neginf=-1e6).mean()

    def _nll_experts(self, model_output, target, r, mask) -> torch.Tensor:
        """逐专家似然：专家 k 只对 ``r_k`` 大的井样本负责。"""
        mu = model_output["expert_mus"]                       # (B,K,3,H,W)
        var = torch.exp(model_output["expert_logvars"]) + self.well_var
        diff = (target.unsqueeze(1) - mu).clamp(-self.clip_diff, self.clip_diff)
        nll = 0.5 * (diff ** 2 / var + math.log(2 * math.pi)
                     + torch.log(var)).mean(dim=2)
        weight = r * mask                                     # (B,K,H,W)
        return (nll * weight).sum() / (weight.sum() + 1e-8)

    # ------------------------------------------------------------ 两个 KL 项
    def _kl_terms(self, model_output):
        """KL(z) 与 KL(θ)；``KL(θ)`` 给了 ``expert_lambdas`` 就逐专家加权。"""
        kl_z = model_output["kl_z"]

        if self.expert_lambdas is not None and "kl_theta_per_expert" in model_output:
            z_soft = model_output["z_soft"]
            lambdas = self.expert_lambdas.to(z_soft.device).view(
                1, -1, *([1] * (z_soft.dim() - 2)))
            kl_theta = (lambdas * z_soft
                        * model_output["kl_theta_per_expert"]).sum(dim=1).mean()
        elif "kl_theta" in model_output:
            kl_theta = model_output["kl_theta"]
        else:
            z_soft = model_output["z_soft"]
            kl_theta = (z_soft * model_output["kl_theta_per_expert"]).sum(dim=1).mean()
        return kl_z, kl_theta

    # ------------------------------------------------------------ 前向
    def forward(self, model_output, target, syn_norm=None, seismic=None,
                mask=None, gate_target=None):
        """计算负 ELBO。

        参数
        ----
        model_output : dict
            :meth:`GeoVBMILE.forward` 的返回值。
        target : (B, 3, …)
            归一化的三参数标签。
        syn_norm : (B, A, …) | None
            ``θ_sample`` 的正演结果（归一化地震域）。``seismic_weight > 0``
            时必填。
        seismic : (B, A, …) | None
            观测道集（归一化）。``seismic_weight > 0`` 时必填。
        mask : (B, 1, …) | None
            井位标记；``None`` 时在全图求平均。
        gate_target : (B, K, …) | None
            GMM 对井位真值的后验责任度 ``r_k(x)``。给出时启用门控监督与逐专家
            似然（权重分别由 ``gate_weight`` / ``expert_weight`` 控制）。

        返回
        ----
        (neg_elbo, loss_dict)
        """
        mu = model_output["final_pred"][:, :3]
        logvar = model_output["final_pred"][:, 3:]

        nll_well = self._nll_well(mu, logvar, target, mask)

        # 地震项：权重为 0 时完全不进入损失；配置成启用却拿不到正演结果时
        # 直接报错，避免「声明开启、实际静默跳过」。
        if self.uses_seismic:
            if syn_norm is None or seismic is None:
                raise ValueError(
                    f"seismic_weight={self.seismic_weight} 表示启用地震闭环，"
                    "但调用方没有提供 syn_norm / seismic——检查训练器是否"
                    "构造了可微正演算子。")
            seismic_nll = self.seismic_weight * self._nll_seismic(syn_norm, seismic)
        else:
            seismic_nll = torch.zeros((), device=mu.device)

        # 组分监督：门控学会"这个采样点属于哪个 GMM 组分"，专家各管一块
        ce_term = torch.zeros((), device=mu.device)
        nll_expert = torch.zeros((), device=mu.device)
        if gate_target is not None and (self.gate_weight or self.expert_weight):
            r = gate_target
            if self.gate_weight:
                ce_term = gate_ce(model_output["z_soft"], r, mask)
            if self.expert_weight:
                nll_expert = self._nll_experts(model_output, target, r, mask)

        kl_z, kl_theta = self._kl_terms(model_output)

        neg_elbo = (nll_well + seismic_nll
                    + self.gate_weight * ce_term
                    + self.expert_weight * nll_expert
                    + self.kl_z_weight * kl_z + self.kl_theta_weight * kl_theta)

        # 井位处的监控 MSE（不参与优化）
        if mask is not None:
            masked_diff = (mu - target) * mask
            mse_monitor = (masked_diff ** 2).sum() / (mask.sum() + 1e-8)
        else:
            mse_monitor = torch.zeros((), device=mu.device)

        return neg_elbo, {
            "total": neg_elbo,
            "nll_well": nll_well,
            "seismic_nll": seismic_nll,
            "kl_z": kl_z,
            "kl_theta": kl_theta,
            "gate_ce": ce_term,
            "nll_expert": nll_expert,
            "well_var": self.well_var.detach(),
            "seismic_var": self.seismic_var.detach(),
            "mse_monitor": mse_monitor,
        }


__all__ = ["VBELBOLoss"]