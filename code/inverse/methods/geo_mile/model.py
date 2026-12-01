# -*- coding: utf-8 -*-
"""Geo-MILE 网络结构定义（确定性版本）。

与 Geo-VBMILE 的关系
--------------------
Geo-MILE 是 Geo-VBMILE 的**确定性特例**：网络结构完全相同（同样的编码器、
变分分区层、专家解码器），差别只在**输出取用**：

- Geo-VBMILE：输出混合后验的均值与方差（6 通道）
- Geo-MILE：只用混合后验的均值（前 3 通道），不报不确定性

这样两者可以直接对比，唯一差异是「是否使用变分后验」。

实现方式
--------
不新建网络类，直接复用 :func:`geovbmile.model.build_model`（本地移植的 2-D
``GeoVBMILE``）。``evaluator`` 只取 ``final_pred[:3]``。这样做的好处：

1. 结构与 Geo-VBMILE 严格一致，对比实验只有一个变量
2. 可以加载 Geo-VBMILE 的权重做「去掉 UQ」的消融
3. 无需维护第二份网络定义
"""
from __future__ import annotations

# 复用本仓库本地移植的 Geo-VBMILE（同一份定义，避免两份结构漂移）
from ..geovbmile.model import (
    IN_CHANNELS,
    NUM_EXPERTS,
    OUT_CHANNELS,
    build_model as _build_vbmile,
)

# ================================================================ 常量
OUTPUT_KEYS = ("final_pred", "expert_mus", "z_soft")



#: 编码器基础宽度。与 Geo-VBMILE 保持一致（24），否则两个方法的参数量不可比，
#: 且评估端若按旧默认 16 重建网络会与权重形状不符。训练与评估共用此默认值。
BASE_CHANNELS = 24


def build_model(base_channels: int = BASE_CHANNELS,
                num_experts: int = NUM_EXPERTS,
                variational_covariance: str = "diag",
                **kwargs):
    """构建确定性版网络（结构同 Geo-VBMILE 的 2-D 变体）。

    返回的模型仍会输出 6 通道 ``final_pred``；``evaluator`` 只取前 3 通道。
    """
    return _build_vbmile(base_channels=base_channels,
                         num_experts=num_experts,
                         variational_covariance=variational_covariance,
                         **kwargs)


def model_info() -> dict:
    """返回结构信息（不加载权重）。"""
    m = build_model()
    return {
        "name": "Geo-MILE",
        "in_channels": IN_CHANNELS,
        "out_channels": OUT_CHANNELS,
        "experts": NUM_EXPERTS,
        "params": sum(p.numel() for p in m.parameters()),
        "note": "确定性特例：结构与 Geo-VBMILE 相同，只取混合后验均值",
    }