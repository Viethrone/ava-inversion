# -*- coding: utf-8 -*-
"""三个 Geo 方法共用的**先验基线**。

为什么要有这个模块
------------------
Geo-MILE / Geo-VBMILE 是同一族方法（UNet-GRU 主干 + 地质引导的
混合专家），对比时必须只差一件事。此前的先验处理各搞一套：

| 方法 | 先验 | KL(θ) | 门控监督 | 逐专家项 |
|------|------|-------|---------|---------|
| Geo-MILE | 无 | — | 无 | 无 |
| Geo-VBMILE | GMM 全协方差 | 0.01 | 0.5 | 1.0 |

这样比出来的差异说不清来自方法还是来自先验口径。现在统一到本模块：

- 先验一律**井位 GMM 的全协方差**（``data/<exp>/prior_gmm.npz``），第 k 个专家
  对应第 k 个组分；均值/方差作为 buffer 存进权重，评估时从权重读，不依赖 npz
- 门控一律用**组分责任度** ``r_k(x)`` 监督（``GATE_WEIGHT``）
- 每个专家一律只对自己组分那份样本负责（``EXPERT_WEIGHT``）
- 专家输出偏置一律用先验均值/方差初始化（``PRIOR_BIAS_INIT``）
- ``KL_THETA_WEIGHT`` 统一取 0.01：全协方差的耦合很强，权重 1.0 会压过井位似然
  （实测 rho 的 R² 从 0.943 掉到 0.853）

**三个方法唯一的差别应当是「有没有变分后验与 KL」**：
Geo-MILE 只有确定性输出（无 KL(θ)、无方差），另两个有。

这里只放"三个方法都要用"的东西；各方法的网络与损失仍在各自目录里，不互相 import。
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch

# ================================================================ 统一超参
#: 先验口径：``"gmm"``（井位 GMM 全协方差）/ ``"lowfreq"`` / ``"zero"``（消融用）
PRIOR_MODE = "gmm"
#: 门控监督 ``CE(z, r)`` 的权重
GATE_WEIGHT = 0.5
#: 逐专家项权重（专家 k 只对 ``r_k`` 大的样本负责）
EXPERT_WEIGHT = 1.0
#: ``KL(z)`` 权重
KL_Z_WEIGHT = 1.0
#: ``KL(θ)`` 权重（只对带变分后验的方法有意义）
KL_THETA_WEIGHT = 0.01
#: 是否用先验均值/方差初始化专家输出偏置
PRIOR_BIAS_INIT = True
#: 先验协方差特征值下限（归一化单位）；与 make_prior 的 min_var 保持一致
PRIOR_MIN_VAR = 0.02

#: 数据根目录（``<仓库根>/data``）；本文件在 ``code/inverse/``
DATA_ROOT = Path(__file__).resolve().parents[2] / "data"


# ================================================================ 读取
def prior_path(exp: str) -> Path:
    """GMM 先验文件路径。"""
    return DATA_ROOT / exp / "prior_gmm.npz"


def load_gmm_prior(exp: str = "exp_s30", num_experts: int = 3,
                   min_var: float = PRIOR_MIN_VAR
                   ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """读 ``prior_gmm.npz``，按专家数对齐成 ``(K,3)`` / ``(K,3,3)``。

    组分按权重降序排列，使"专家 k"与"第 k 个重要组分"一一对应；专家数少于组分
    数时取前 K 个，多于时用加权全局均值/协方差补齐。协方差做特征值下限保护。

    返回 ``(means, covs, weights)``。
    """
    path = prior_path(exp)
    if not path.exists():
        raise FileNotFoundError(
            f"找不到 GMM 先验 {path}；先跑 "
            f"`python -m preprocess.make_prior --exp {exp}`")

    d = np.load(path)
    means = np.asarray(d["means"], dtype=np.float64)
    covs = np.asarray(d["covariances"], dtype=np.float64)
    weights = np.asarray(d["weights"], dtype=np.float64)

    order = np.argsort(weights)[::-1]
    means, covs, weights = means[order], covs[order], weights[order]
    if len(means) > num_experts:
        means, covs, weights = (means[:num_experts], covs[:num_experts],
                                weights[:num_experts])
    while len(means) < num_experts:
        w = weights / weights.sum()
        gm = (w[:, None] * means).sum(axis=0)
        gc = (np.einsum("k,kij->ij", w, covs)
              + np.einsum("k,ki,kj->ij", w, means - gm, means - gm))
        means = np.vstack([means, gm[None, :]])
        covs = np.concatenate([covs, gc[None, :, :]], axis=0)
        weights = np.append(weights, 1.0e-6)

    fixed = []
    for c in covs:
        c = 0.5 * (c + c.T)
        evals, evecs = np.linalg.eigh(c)
        evals = np.clip(evals, min_var, None)
        fixed.append(evecs @ np.diag(evals) @ evecs.T)
    covs = np.stack(fixed, axis=0)

    return (torch.as_tensor(means, dtype=torch.float32),
            torch.as_tensor(covs, dtype=torch.float32),
            torch.as_tensor(weights, dtype=torch.float32))


def summarize(exp: str = "exp_s30", num_experts: int = 3) -> str:
    """一行摘要，训练开始时打印，便于日志里核对先验。"""
    m, c, w = load_gmm_prior(exp, num_experts)
    parts = []
    for k in range(m.shape[0]):
        corr = c[k] / torch.sqrt(torch.outer(c[k].diagonal(), c[k].diagonal()))
        parts.append(f"组分{k}: w={float(w[k]):.3f} 均值={[round(float(v), 2) for v in m[k]]} "
                     f"ρ(vp,rho)={float(corr[0, 2]):.2f}")
    return " | ".join(parts)


# ================================================================ 责任度
def responsibility(target: torch.Tensor, means: torch.Tensor,
                   covs: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """GMM 对每个采样点的后验责任度 ``r_k(x)``，形状 ``(B, K, H, W)``。

    ``r_k ∝ w_k·N(y; m_k, Σ_k)``，``y`` 是归一化真值（与 GMM 拟合时同一空间）。
    门控监督与逐专家项都用它，三个 Geo 方法共用同一份计算。
    """
    means = means.to(target.device)
    covs = covs.to(target.device)
    weights = weights.to(target.device)

    b, d = target.shape[0], target.shape[1]
    y = target.permute(0, 2, 3, 1).reshape(-1, d)          # (B·H·W, 3)
    logp = []
    for j in range(means.shape[0]):
        prec = torch.linalg.inv(covs[j])
        diff = y - means[j]
        qf = (diff @ prec * diff).sum(dim=1)
        logdet = torch.linalg.slogdet(covs[j]).logabsdet
        logp.append(torch.log(weights[j].clamp_min(1e-12))
                    - 0.5 * (qf + logdet + d * math.log(2 * math.pi)))
    r = torch.softmax(torch.stack(logp, dim=1), dim=1)
    return r.reshape(b, *target.shape[2:], means.shape[0]).permute(0, 3, 1, 2)


# ================================================================ 损失小工具
def masked_mean(x: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    """在 ``mask`` 为 1 的位置求平均；``None`` 时取全图平均。

    必须逐元素相乘再按掩码总数归约，不能用「先乘 mask 再整体平均」——那会把损失
    按井位比例缩小（``STANDARD.md`` §3）。三个 Geo 方法的损失共用这一份。
    """
    if mask is None:
        return x.mean()
    if mask.shape[1] == 1:
        mask = mask.expand_as(x)
    return (x * mask).sum() / (mask.sum() + 1e-8)


def gate_ce(z_soft: torch.Tensor, r: torch.Tensor,
            mask: torch.Tensor | None) -> torch.Tensor:
    """门控与组分责任度的交叉熵 ``CE(z, r)``，只在井位算。

    ``r`` 是 ``responsibility()`` 的输出。三个 Geo 方法都要用同一份口径，
    否则"专家 k 对应组分 k"的监督强度会各不相同。
    """
    ce = -(r * torch.log(z_soft.clamp_min(1e-8))).sum(dim=1, keepdim=True)
    return masked_mean(ce, mask)


__all__ = [
    "PRIOR_MODE", "GATE_WEIGHT", "EXPERT_WEIGHT", "KL_Z_WEIGHT",
    "KL_THETA_WEIGHT", "PRIOR_BIAS_INIT", "PRIOR_MIN_VAR",
    "load_gmm_prior", "prior_path", "summarize", "responsibility",
    "masked_mean", "gate_ce", "DATA_ROOT",
]