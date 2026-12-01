# -*- coding: utf-8 -*-
"""变体配置：所有实验差异集中在这里，训练/评估只认一份 cfg。

原则
----
1. ``baseline`` 必须与主干 ``inverse.methods.geovbmile`` 的默认口径**逐项相同**，
   否则后续任何对比都失去参照（见 ``inverse/STANDARD.md`` 先验基线一节）。
2. 一个变体只改一件事。变体名即实验名，权重文件名与日志都带这个名字。
3. cfg 是普通 dict，可直接被 ``runner --set key=value`` 覆盖，便于临时试探。

超参来源
--------
主干口径（``inverse.methods.geovbmile/{train,loss}.py`` + ``inverse/geo_prior.py``）::

    lr=1e-4  weight_decay=1e-5  batch=2  radius=7  epochs=1000  seed=0
    gate_weight=0.5  expert_weight=1.0  kl_z_weight=1.0  kl_theta_weight=0.01
    seismic_weight=0.0（物理闭环关闭）  noise_mode=learned  obs_noise_init=0.1
"""
from __future__ import annotations

import copy
import json

# ================================================================ 主干口径
BASELINE: dict = {
    "epochs": 1000,
    "batch": 2,
    "radius": 7,
    "seed": 0,
    "lr": 1e-4,
    "weight_decay": 1e-5,
    "arch": {
        "base_channels": 16,
        "num_experts": 3,
        "variational_covariance": "diag",
        "in_channels": 9,          # 框架层通用键，模型侧会忽略
        "prior": "gmm",            # 井位 GMM 全协方差先验
    },
    # --- 损失（与主干逐项相同） ---
    "gate_weight": 0.5,
    "expert_weight": 1.0,
    "kl_z_weight": 1.0,
    "kl_theta_weight": 0.01,
    "noise_mode": "learned",
    "well_obs_noise_init": 0.1,
    "seismic_obs_noise_init": 0.1,
    "clip_diff": 10.0,
    # --- 物理闭环：主干默认关闭 ---
    "seismic_weight": 0.0,
    # --- v2 开关，默认即主干行为 ---
    "seismic_noise": "scalar",       # scalar | per_angle
    "seismic_likelihood": "gauss",   # gauss | student_t
    "seismic_nu": 5.0,
    "well_likelihood": "gauss",      # gauss | student_t
    "well_nu": 5.0,
    "seismic_theta": "mean",         # mean | sample（严格按 ELBO 应为 sample）
    "seismic_warmup": 0,             # >0 时前若干轮线性升到 seismic_weight
    "anneal_temperature": False,     # 门控温度退火（模型自带，主干未调用）
    "two_phase": None,               # None | "experts_only" 分阶段解冻
    # --- 评估期校准（不影响训练） ---
    "calib_scale": [1.0, 1.0, 1.0],  # 逐参数乘在 σ 上，事后温度缩放用
    "report_obs_noise": False,       # σ 是否并入似然噪声（预测分布口径）
}

# ================================================================ 变体
#: 每个变体只覆盖相对 BASELINE 的差异
#:
#: 2026-11-27 决定：**不做地震项物理闭环，只做纯井位监督反演**。
#: 因此原 B 组（loop_*）全部撤下——诊断 1 已证明即便噪声标定对，闭环能带来的
#: 也只是"把 1.25 m 母网格的信息补回 2.5 m 网格"，属于数据侧问题，不属于
#: 方法贡献。loss.py 里的地震项开关保留（默认关，与主干同），但不再排实验。
_DELTAS: dict[str, dict] = {
    # ---- 参照：复现主干基线 ----
    "baseline": {},

    # ---- A. 不确定性口径（不改训练，只改报告） ----
    # 主干上报的 σ 只是混合后验的边际标准差，**不含**训练时 NLL 里那个可学习的
    # 观测噪声；训练优化的是 Var_marg + well_var，评估报的是 sqrt(Var_marg)。
    # 覆盖率偏宽（1σ 0.845-0.879）有一部分可能只是这个口径差。
    "calib": {
        "report_obs_noise": True,
    },

    # ---- B. 网络结构细节（优先级 1） ----
    # 主干把一组结构超参写死在默认值上（group norm、16 通道、K=3、dilation 7），
    # 这些默认值来自上游单道配方，没有在本数据上验证过。逐个单独动。
    "norm_batch": {      # GroupNorm -> BatchNorm（batch=2，小批量易不稳，作为对照）
        "arch": {"norm_type": "batch"},
    },
    "norm_inst": {       # GroupNorm -> InstanceNorm（逐样本，缓解小批量统计噪声）
        "arch": {"norm_type": "instance"},
    },
    "cap24": {           # 编码器宽度 16 -> 24（参数量约 2 倍）
        "arch": {"base_channels": 24},
    },
    "k4": {              # 专家数 3 -> 4（GMM 只有 3 组分，第 4 个用加权全局补齐）
        "arch": {"num_experts": 4},
    },
    "dil": {             # 逐专家感受野多样化：全部 7 -> 3/7/15
        "arch": {"expert_dilations": [3, 7, 15]},
    },
    "film16": {          # FiLM 隐层 8 -> 16（门控->专家调制的容量）
        "arch": {"film_hidden_dim": 16},
    },
    "ztemp": {           # 温度同时作用于门控软权重与 KL(z)
        "arch": {"z_temperature": True},
    },
    # ---- B2. 结构补强（v2 新增模块，动机见 model.py 的 DepthGRU2D） ----
    # 同骨干的确定性 UNet-GRU 高 0.005-0.008，差别集中在两件事上：
    #   (a) 它沿**深度轴**做 GRU（层序垂向连续性），Geo-VBMILE 只有卷积；
    #   (b) 它用 dropout 0.2（12 条训练道的正则化），Geo-VBMILE 没有任何 dropout。
    "gru": {             # 编码器后接双向 GRU（残差叠加，沿深度）
        "arch": {"depth_gru": True},
    },
    "drop": {            # 专家解码器 dropout 0.2
        "arch": {"expert_dropout": 0.2},
    },
    "gru_drop": {        # 两者叠加
        "arch": {"depth_gru": True, "expert_dropout": 0.2},
    },
    "gru2": {            # GRU 两层
        "arch": {"depth_gru": True, "gru_layers": 2},
    },
    # ---- B3. σ 结构（诊断 2 指向的主攻方向） ----
    # σ 由专家内 σ_k 决定（占 87-90%），但空间指示性只有 ρ≈0.45：σ 几乎是常数。
    # 让 σ 有自己的分支 + 更大的感受野，才有机会学出"哪里该大"。
    "varhead": {
        "arch": {"split_var_head": True},
    },
    "varhead5": {        # σ 分支感受野小一些（dilation 5）
        "arch": {"split_var_head": True, "var_dilation": 5},
    },
    "vctx": {            # σ 分支 + 全图难度特征（地震包络/梯度、先验梯度）
        "arch": {"split_var_head": True, "sigma_ctx": True},
    },
    "vctx5": {
        "arch": {"split_var_head": True, "sigma_ctx": True, "var_dilation": 5},
    },
    "vnn": {             # σ 分支不做归一化（保留绝对难度信息）
        "arch": {"split_var_head": True, "var_norm": False},
    },
    "vctx_nn": {         # 难度特征 + σ 分支不做归一化
        "arch": {"split_var_head": True, "sigma_ctx": True, "var_norm": False},
    },
    "vlinear": {         # logσ² += W·难度特征（仅 9 个参数，零初始化）
        "arch": {"var_ctx_linear": True},
    },
    # ---- B5. 第二阶段：污染高斯（spike-and-tail） ----
    # 形状诊断：cov50 实测 0.88（应 0.50）、cov95 0.985（应 0.95）——中间鼓包、
    # 尾部偏薄。单尺度装不下"多数像素极准 + 少数很错"，用第二个宽带分量承担后者。
    "contam": {
        "arch": {"contam": True, "contam_ratio": 5.0},
    },
    "contam_r10": {
        "arch": {"contam": True, "contam_ratio": 10.0},
    },
    "vh_gd": {           # σ 分支 + GRU + dropout（B2+B3 叠加）
        "arch": {"split_var_head": True, "depth_gru": True,
                 "expert_dropout": 0.2},
    },
    # ---- B4. 重尾似然 × σ 结构（诊断 2 的两条结论叠加） ----
    "st_vh": {
        "well_likelihood": "student_t",
        "well_nu": 4.0,
        "arch": {"split_var_head": True},
    },
    "st_vh5": {
        "well_likelihood": "student_t",
        "well_nu": 5.0,
        "arch": {"split_var_head": True},
    },
    "st_vh8": {          # ν=8：更接近高斯，作为 ν 的敏感性对照
        "well_likelihood": "student_t",
        "well_nu": 8.0,
        "arch": {"split_var_head": True},
    },

    # ---- C. 损失函数细节（优先级 2） ----
    "anneal": {          # 门控温度退火 1.0 -> 0.1（模型自带，主干从未调用）
        "anneal_temperature": True,
    },
    "st": {              # 井位标签用 Student-t 似然（测井有尖峰/离群）
        "well_likelihood": "student_t",
        "well_nu": 4.0,
    },
    "wvfix": {           # 观测噪声固定而不是可学习
        "noise_mode": "fixed",
    },

    # ---- D. 先验细节（优先级 3） ----
    "kt": {              # KL(θ) 权重 0.01 -> 0.05（更强先验耦合）
        "kl_theta_weight": 0.05,
    },
    "kt0": {             # 关掉 KL(θ)：隔离"变分先验"对点估计精度的影响
        "kl_theta_weight": 0.0,
    },
    "kt001": {           # 弱化 KL(θ) 到 0.001
        "kl_theta_weight": 0.001,
    },
    "pdiag": {           # 先验用对角协方差：丢掉 vp–vs–rho 相关性（ρ≈0.89–0.92）
        "prior_form": "diag",
    },
    "gw025": {           # 门控监督 CE 权重 0.5 -> 0.25
        "gate_weight": 0.25,
    },
    "ew05": {            # 逐专家似然权重 1.0 -> 0.5
        "expert_weight": 0.5,
    },
    # ---- C2. 数据侧增强（12 条训练道是硬约束，这是唯一免费的扩样） ----
    "hflip": {
        "hflip": 0.5,
    },
    "vflip": {           # 对照：纵向翻转（物理上不成立，用于区分"通用正则"与"方向不变性"）
        "vflip": 0.5,
    },
    "hvflip": {          # 两种翻转都开
        "hflip": 0.5,
        "vflip": 0.5,
    },
    "shrink": {          # 全协方差先验向球面目标收缩 0.1（缓解 cond~100 的病态）
        "arch": {"prior_cov_shrinkage": 0.1},
    },

    # ---- E. 超参数（优先级 4，前四类没空间时再做） ----
    "cos": {             # 余弦学习率退火（主干固定 lr）
        "scheduler": True,
    },
    "calib": {           # 上报 σ 并入观测噪声（校准口径，不改训练）
        "report_obs_noise": True,
    },
}


def get(variant: str = "baseline", overrides: dict | None = None) -> dict:
    """取变体 cfg：``BASELINE`` + 变体增量 + 临时覆盖（深合并）。"""
    if variant not in _DELTAS:
        raise KeyError(f"未知变体 {variant!r}；可选：{sorted(_DELTAS)}")
    cfg = copy.deepcopy(BASELINE)
    _deep_update(cfg, copy.deepcopy(_DELTAS[variant]))
    if overrides:
        _deep_update(cfg, overrides)
    cfg["variant"] = variant
    return cfg


def _deep_update(dst: dict, src: dict) -> dict:
    for k, v in src.items():
        if isinstance(v, dict) and isinstance(dst.get(k), dict):
            _deep_update(dst[k], v)
        else:
            dst[k] = v
    return dst


def parse_overrides(items: list[str] | None) -> dict:
    """``["seismic_weight=0.05", "arch.base_channels=24"]`` -> 嵌套 dict。

    值按 JSON 解析（数字/布尔/null/数组），解析失败就当字符串。
    """
    out: dict = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"覆盖项必须形如 key=value，收到 {item!r}")
        key, _, raw = item.partition("=")
        try:
            val = json.loads(raw)
        except json.JSONDecodeError:
            val = raw
        node = out
        parts = key.strip().split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = val
    return out


def variants() -> list[str]:
    return sorted(_DELTAS)


def describe(cfg: dict) -> str:
    """一行摘要，写进日志便于回看这次到底改了什么。"""
    keys = ("seismic_weight", "seismic_likelihood", "seismic_noise",
            "seismic_theta", "seismic_warmup", "anneal_temperature",
            "report_obs_noise", "kl_theta_weight", "gate_weight")
    parts = [f"{k}={cfg.get(k)}" for k in keys]
    return f"[{cfg.get('variant')}] " + " ".join(parts)


__all__ = ["BASELINE", "get", "variants", "describe", "parse_overrides"]
