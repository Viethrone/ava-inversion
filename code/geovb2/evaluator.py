# -*- coding: utf-8 -*-
"""v2 评估器：在主干口径上补三件事。

1. **不确定性分解**：混合后验的方差按全方差公式拆成两项

   ``Var_marg = sum_k pi_k*sigma_k^2  +  sum_k pi_k*(mu_k - mu)^2``
   ``            = within（专家内/偶然） + between（专家间/认知-多模态）``

   主干只上报合成后的 σ，读者无法判断"不确定"是来自观测噪声还是来自
   专家分歧。分解后可以直接检验全协方差分解式是否成立，
   也给 ``inverse.uncertainty`` 的审计提供 aleatoric/epistemic 两列。

2. **口径统一**：训练时的似然方差是 ``Var_marg + well_var``（可学习观测噪声），
   评估却只报 ``sqrt(Var_marg)``。``report_obs_noise=True`` 时把 ``well_var``
   并进上报的 σ，使"训练优化的量"与"评估上报的量"是同一个预测分布。
   噪声值从 ``<权重>.calib.json`` 读（主干没存，所以只对 v2 权重可用）。

3. **事后校准**：``calib_scale`` 逐参数乘在 σ 上。对已训练好的权重做温度缩放
   是零成本操作，用来判断"覆盖率偏宽"里有百分之多少只是尺度问题、
   有多少是结构性（σ 与误差不同构）问题——这个区分决定了该改损失还是改后处理。
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import torch

from inverse.base import Evaluator

from .model import IN_CHANNELS, build_model, model_info  # noqa: F401


class V2Evaluator(Evaluator):
    """Geo-VBMILE v2 评估器（含方差分解与可选校准）。"""

    name = "Geo-VBMILE-v2"
    provides_uq = True
    provides_moe = True
    in_channels = IN_CHANNELS

    def __init__(self, weights=None, device: str = "cpu", cfg: dict | None = None):
        super().__init__(weights=weights, device=device, cfg=cfg)
        self.calib = self._read_calib(weights)
        scale = self.cfg.get("calib_scale")
        if scale is None:
            scale = self.calib.get("calib_scale", [1.0, 1.0, 1.0])
        self.calib_scale = [float(v) for v in scale]
        self.report_obs_noise = bool(
            self.cfg.get("report_obs_noise",
                         self.calib.get("report_obs_noise", False)))
        if self.report_obs_noise and "well_var" not in self.calib:
            raise FileNotFoundError(
                "report_obs_noise=True 需要 <权重>.calib.json 里的 well_var；"
                f"未找到 {weights}.calib.json。"
                "主干权重没有这份信息，请用 v2 训练器重新训练。")

        # 重尾似然的口径换算：训练用的是 Student-t 的**尺度** s（logvar = log s^2），
        # 而所有指标（覆盖率 / CRPS / 跨方法比较）都按"预测标准差"定义。
        # t 分布的方差是 s^2·ν/(ν−2)，因此上报 σ 前乘 sqrt(ν/(ν−2))，
        # 使不同似然下的数字是同一个二阶矩口径。ν<=2 时方差不存在，直接报错。
        wl = (self.cfg.get("well_likelihood")
              or self.calib.get("well_likelihood") or "gauss")
        self.well_nu = float(self.cfg.get("well_nu")
                             or self.calib.get("well_nu") or 5.0)
        self.t_scale = 1.0
        if str(wl) == "student_t":
            if self.well_nu <= 2.0:
                raise ValueError(f"Student-t 需要 nu > 2 才有有限方差，收到 {self.well_nu}")
            self.t_scale = math.sqrt(self.well_nu / (self.well_nu - 2.0))

    # ------------------------------------------------------------ 元信息
    @staticmethod
    def _read_calib(weights) -> dict:
        if not weights:
            return {}
        p = Path(str(weights) + ".calib.json")
        if not p.exists():
            return {}
        return json.loads(p.read_text(encoding="utf-8"))

    def build_model(self):
        # 结构参数优先取调用方给的 cfg；没给就退回权重旁 calib.json 里记录的那一份
        # （同一套权重必须用同一套 arch 重建，否则形状对不上——cap24 之类）。
        arch = self.cfg.get("arch")
        if not arch:
            arch = (self.calib.get("cfg") or {}).get("arch") or {}
        arch = {k: v for k, v in arch.items() if k != "prior"}
        return build_model(**arch)

    def forward(self, model, x):
        n_seis = 6
        return model(x[:, :n_seis], low_freq_model=x[:, n_seis:])

    # ------------------------------------------------------------ 前向
    def _forward(self, chunk):
        out = self.forward(self._model, chunk)

        final = out["final_pred"]
        mean = final[:, :3]
        total_var = (final[:, 3:]).exp()                 # Var_marg = within + between

        experts = out["expert_mus"]                      # (B,K,3,H,W)
        logvars = out["expert_logvars"]
        z = out["z_soft"]                                # (B,K,H,W)

        within = (z.unsqueeze(2) * logvars.exp()).sum(dim=1)      # (B,3,H,W)
        between = (total_var - within).clamp_min(0.0)

        if self.report_obs_noise:
            obs = float(self.calib["well_var"])
            within = within + obs
            total_var = within + between

        total_var = total_var.clamp_min(1e-12)
        # t 似然：把尺度换算成标准差口径（全局一个常数，不改变空间结构）
        if self.t_scale != 1.0:
            k2 = self.t_scale ** 2
            within = within * k2
            between = between * k2
            total_var = total_var * k2
        std = total_var.sqrt()
        # 逐参数事后校准（温度缩放）
        scale = torch.as_tensor(self.calib_scale, dtype=std.dtype,
                                device=std.device).view(1, -1, 1, 1)
        std = std * scale

        return {
            "mean": mean,
            "std": std,
            "aleatoric": within.clamp_min(1e-12).sqrt(),
            "epistemic": between.clamp_min(0.0).sqrt(),
            "experts": experts,
            "gating": z,
        }


Adapter = V2Evaluator

__all__ = ["V2Evaluator", "Adapter", "model_info"]
