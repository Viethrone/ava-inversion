# -*- coding: utf-8 -*-
"""v2 负 ELBO：主干口径 + 可开关的 v2 修正项。

    neg_elbo = nll_well + seismic_weight * seismic_nll
               + gate_weight * CE(z, r) + expert_weight * nll_expert
               + kl_z_weight * KL(z) + kl_theta_weight * KL(theta)

``config.BASELINE`` 下本文件与主干 ``inverse/methods/geovbmile/loss.py``
**逐项等价**（同样的公式、同样的归约方式、同样的可学习噪声参数化），
因此 ``variant=baseline`` 复现主干数字是硬要求，见 ``README.md`` 的验收表。

v2 修正项（默认全关）
--------------------
``seismic_noise="per_angle"``
    逐角度可学习噪声方差。主干用一个标量 σ_d 覆盖 6 个角度，而 Aki-Richards
    近似误差随入射角增大而增大，各角度的残差尺度差一个量级，单标量只能取折中：
    小角度被压得没有梯度，大角度主导损失。
``seismic_likelihood="student_t"``
    Student-t 似然。正演失配的残差是**重尾**的（界面处近似失效、子波旁瓣、
    深度-时间离散化），高斯似然会被这些离群点主导——这正是主干开地震项后
    R^2 掉到 0.758 的机制之一。
``seismic_theta="sample"``
    用后验采样值正演（严格 ELBO），主干用后验均值。均值口径方差更小、更稳，
    但把 ELBO 的期望项换成了点估计，需在文档里说明或改正。
``seismic_warmup``
    权重预热（由 trainer 施加）：早期井位项尚未定位到合理参数区间，
    直接开物理约束会把网络推向"满足正演但偏离井"的解。

口径提醒
--------
训练时的似然方差是 ``Var_marg + noise``（见 ``_nll_well``），评估上报的 σ
在主干里只有 ``sqrt(Var_marg)``。两者是否一致决定了覆盖率的意义，
由 ``evaluator.py`` 的 ``report_obs_noise`` 控制。
"""
from __future__ import annotations

import math
from typing import List, Optional, Union

import torch
import torch.nn as nn

from inverse.geo_prior import gate_ce, masked_mean


def _gaussian_nll(mu: torch.Tensor, var: torch.Tensor, target: torch.Tensor,
                  clip_diff: float) -> torch.Tensor:
    """逐元素高斯 NLL：``0.5*((y-mu)^2/var + log 2pi + log var)``。"""
    diff = (target - mu).clamp(-clip_diff, clip_diff)
    return 0.5 * (diff ** 2 / var + math.log(2 * math.pi) + torch.log(var))


def _student_t_nll(mu: torch.Tensor, var: torch.Tensor, target: torch.Tensor,
                   nu: float, clip_diff: float) -> torch.Tensor:
    """逐元素 Student-t 负对数似然（``var`` 为尺度参数的平方）。"""
    diff = (target - mu).clamp(-clip_diff, clip_diff)
    const = (math.lgamma(0.5 * (nu + 1)) - math.lgamma(0.5 * nu)
             - 0.5 * math.log(nu * math.pi))
    return -(const - 0.5 * torch.log(var)
             - 0.5 * (nu + 1) * torch.log1p(diff ** 2 / (nu * var)))


class ELBOLossV2(nn.Module):
    """v2 负 ELBO。参数含义见模块文档。"""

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
                 noise_mode: str = "learned",
                 seismic_noise: str = "scalar",
                 seismic_angles: int = 6,
                 seismic_likelihood: str = "gauss",
                 seismic_nu: float = 5.0,
                 well_likelihood: str = "gauss",
                 well_nu: float = 5.0):
        super().__init__()
        if noise_mode not in ("learned", "fixed"):
            raise ValueError(f"noise_mode 只能是 learned/fixed，收到 {noise_mode!r}")
        if seismic_noise not in ("scalar", "per_angle"):
            raise ValueError(f"seismic_noise 只能是 scalar/per_angle，收到 {seismic_noise!r}")
        if seismic_likelihood not in ("gauss", "student_t"):
            raise ValueError(f"seismic_likelihood 只能是 gauss/student_t，收到 {seismic_likelihood!r}")
        if well_likelihood not in ("gauss", "student_t"):
            raise ValueError(f"well_likelihood 只能是 gauss/student_t，收到 {well_likelihood!r}")

        self.noise_mode = str(noise_mode)
        self.seismic_noise = str(seismic_noise)
        self.seismic_likelihood = str(seismic_likelihood)
        self.well_likelihood = str(well_likelihood)
        self.seismic_nu = float(seismic_nu)
        self.well_nu = float(well_nu)

        log_well = torch.tensor(math.log(well_obs_noise_init ** 2))
        if self.seismic_noise == "per_angle":
            k = int(seismic_angles)
            init = seismic_obs_noise_init
            if isinstance(init, (list, tuple)):      # 按诊断给出的逐角度残差初始化
                if len(init) != k:
                    raise ValueError(
                        f"seismic_obs_noise_init 有 {len(init)} 个角度值，"
                        f"但 seismic_angles={k}")
                log_seis = torch.log(torch.as_tensor(
                    [float(v) ** 2 for v in init], dtype=torch.float32))
            else:
                log_seis = torch.full((k,), math.log(float(init) ** 2))
        else:
            log_seis = torch.tensor(math.log(float(seismic_obs_noise_init) ** 2))

        if self.noise_mode == "fixed":
            self.register_buffer("log_seismic_var", log_seis)
            self.register_buffer("log_well_var", log_well)
        else:
            self.log_seismic_var = nn.Parameter(log_seis)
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

    # ------------------------------------------------------------ 噪声
    @property
    def seismic_var(self) -> torch.Tensor:
        return torch.exp(self.log_seismic_var)

    @property
    def well_var(self) -> torch.Tensor:
        return torch.exp(self.log_well_var)

    @property
    def uses_seismic(self) -> bool:
        return self.seismic_weight > 0.0

    def noise_state(self) -> dict:
        """可学习噪声的当前值，训练结束后写进 ``<权重>.calib.json``。

        评估端要用它把 σ 换算成**预测分布**口径（见 evaluator），所以它必须
        随权重落盘；主干只存 ``state_dict``，噪声参数因此丢失。
        """
        return {
            "well_var": float(self.well_var.detach().cpu()),
            "seismic_var": [float(v) for v in
                            self.seismic_var.detach().cpu().reshape(-1)],
            "seismic_noise": self.seismic_noise,
            "noise_mode": self.noise_mode,
        }

    # ------------------------------------------------------------ 污染高斯似然
    def _expert_contam_nll(self, model_output, target) -> torch.Tensor:
        """逐专家的"污染高斯"负对数似然，形状 ``(B,K,H,W)``（对 3 个参数取平均）。

        ``p(y) = (1-ε)·N(y; μ, σ_l²+σ_obs²) + ε·N(y; μ, r²(σ_l²+σ_obs²))``

        两个分量**共享均值**只差尺度：均值由数据定，尺度承担"难/易像素"的混合，
        这样避免在 12 列监督下出现均值不可辨识的问题。
        用 logaddexp 在 log 域合成，避免 ε 很小时下溢。
        """
        mu = model_output["expert_mus"]                       # (B,K,3,H,W)
        var = torch.exp(model_output["expert_logvars"]) + self.well_var
        eps = model_output["expert_eps"].clamp(1e-6, 1.0 - 1e-6)
        r = model_output["contam_ratio"].to(var.device)
        diff = (target.unsqueeze(1) - mu).clamp(-self.clip_diff, self.clip_diff)
        var2 = var * (r ** 2)
        log2pi = math.log(2 * math.pi)
        lp1 = torch.log1p(-eps) - 0.5 * (log2pi + torch.log(var) + diff ** 2 / var)
        lp2 = torch.log(eps) - 0.5 * (log2pi + torch.log(var2) + diff ** 2 / var2)
        return -torch.logaddexp(lp1, lp2).mean(dim=2)         # (B,K,H,W)

    def _nll_well_contam(self, model_output, target, mask) -> torch.Tensor:
        """对专家做边缘化后的井位 NLL：``-log Σ_k π_k p_k(y)``。"""
        nll_k = self._expert_contam_nll(model_output, target)  # (B,K,H,W)
        z = model_output["z_soft"].clamp_min(1e-8)
        joint = torch.log(z) - nll_k
        return masked_mean(-torch.logsumexp(joint, dim=1, keepdim=True), mask)

    def _nll_experts_contam(self, model_output, target, r, mask) -> torch.Tensor:
        nll_k = self._expert_contam_nll(model_output, target)
        weight = r * mask
        return (nll_k * weight).sum() / (weight.sum() + 1e-8)

    # ------------------------------------------------------------ 井位项
    def _nll_well(self, mu, logvar, target, mask):
        var = torch.exp(logvar) + self.well_var
        if self.well_likelihood == "student_t":
            elem = _student_t_nll(mu, var, target, self.well_nu, self.clip_diff)
        else:
            elem = _gaussian_nll(mu, var, target, self.clip_diff)
        return masked_mean(elem, mask)

    # ------------------------------------------------------------ 地震项
    def _seismic_var_tensor(self, n_angles: int) -> torch.Tensor:
        var = self.seismic_var
        if self.seismic_noise != "per_angle":
            return var
        if var.numel() != n_angles:
            # 角度数与初始化不符（换数据集时常见）：退化为标量均值，不静默错位
            return var.mean().expand(n_angles)
        return var

    def _nll_seismic(self, syn, obs):
        """地震似然：``p(d | theta)`` 在逐角度（可选）独立高斯/t 下。"""
        n_ang = syn.shape[1]
        var = self._seismic_var_tensor(n_ang).to(syn.device)
        var = var.view(1, -1, *([1] * (syn.dim() - 2)))
        if self.seismic_likelihood == "student_t":
            nll = _student_t_nll(syn, var, obs, self.seismic_nu, self.clip_diff)
        else:
            nll = _gaussian_nll(syn, var, obs, self.clip_diff)
        nll = torch.nan_to_num(nll, nan=0.0, posinf=1e6, neginf=-1e6)
        return nll.mean()

    def _nll_experts(self, model_output, target, r, mask) -> torch.Tensor:
        """逐专家似然：专家 k 只对 ``r_k`` 大的井样本负责。"""
        mu = model_output["expert_mus"]
        var = torch.exp(model_output["expert_logvars"]) + self.well_var
        diff = (target.unsqueeze(1) - mu).clamp(-self.clip_diff, self.clip_diff)
        nll = 0.5 * (diff ** 2 / var + math.log(2 * math.pi)
                     + torch.log(var)).mean(dim=2)
        weight = r * mask
        return (nll * weight).sum() / (weight.sum() + 1e-8)

    # ------------------------------------------------------------ KL
    def _kl_terms(self, model_output):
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
                mask=None, gate_target=None, seismic_weight=None):
        """计算负 ELBO；``seismic_weight`` 给定时临时覆盖配置值（预热用）。"""
        mu = model_output["final_pred"][:, :3]
        logvar = model_output["final_pred"][:, 3:]

        # 污染高斯模型走"真混合似然"；否则与主干一致走矩匹配单高斯。
        contam = model_output.get("expert_eps") is not None
        if contam:
            nll_well = self._nll_well_contam(model_output, target, mask)
        else:
            nll_well = self._nll_well(mu, logvar, target, mask)

        w_seis = (self.seismic_weight if seismic_weight is None
                  else float(seismic_weight))
        if w_seis > 0.0:
            if syn_norm is None or seismic is None:
                raise ValueError(
                    f"seismic_weight={w_seis} 表示启用地震闭环，但调用方没有提供 "
                    "syn_norm / seismic——检查训练器是否构造了可微正演算子。")
            seismic_nll = w_seis * self._nll_seismic(syn_norm, seismic)
        else:
            seismic_nll = torch.zeros((), device=mu.device)

        ce_term = torch.zeros((), device=mu.device)
        nll_expert = torch.zeros((), device=mu.device)
        if gate_target is not None and (self.gate_weight or self.expert_weight):
            r = gate_target
            if self.gate_weight:
                ce_term = gate_ce(model_output["z_soft"], r, mask)
            if self.expert_weight:
                nll_expert = (self._nll_experts_contam(model_output, target, r, mask)
                              if contam else
                              self._nll_experts(model_output, target, r, mask))

        kl_z, kl_theta = self._kl_terms(model_output)

        neg_elbo = (nll_well + seismic_nll
                    + self.gate_weight * ce_term
                    + self.expert_weight * nll_expert
                    + self.kl_z_weight * kl_z + self.kl_theta_weight * kl_theta)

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


__all__ = ["ELBOLossV2"]
