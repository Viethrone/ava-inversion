# -*- coding: utf-8 -*-
"""归一化域的正演闭环。

为什么不能直接正演归一化值
--------------------------
Aki–Richards 反射系数需要**物理量纲**的 vp/vs/rho（内部含除法、开方、
差分）。归一化后的值约在 ±2，且存在负值，直接送入会：

- 触发 ``clamp(min=1e-6)``，把负值全压成极小正数
- 反射系数量级与归一化道集完全不匹配

所以「全在归一化域」的正确含义是：

- **网络输入输出**：归一化域
- **损失比较**：归一化域（网络输出 vs 归一化标签）
- **正演算子**：内部必须回到物理量纲，但**入口与出口都是归一化域**

本模块把这两层封装好，调用方只需给归一化值。
"""
from __future__ import annotations

import numpy as np
import torch


class NormalizedForward:
    """归一化域的正演闭环：归一化参数 → 归一化道集。

    内部流程：

    ```
    m_norm  --反归一化-->  m_phys  --正演-->  d_phys  --归一化-->  d_norm
    ```

    因此入口与出口都是归一化域，与网络输出、标签可直接比较；
    中间的正演仍在物理量纲下进行，数学上成立。

    Parameters
    ----------
    forward_op : ForwardModel
        可微正演算子（``build_forward("aki", ...)``）。
    stats : dict
        ``norm_stats.json``；``target`` 用于参数还原，``seismic`` 用于道集归一化。
    lowfreq_phys : torch.Tensor, optional
        **不参与计算，仅为接口兼容保留。** 网络输出是归一化真值而非残差
        （``STANDARD.md`` §2.2），还原只有 ``m_norm·std + mean``，不需要叠加
        低频；低频模型由网络作为输入通道读取。
    """

    def __init__(self, forward_op, stats: dict,
                 lowfreq_phys: torch.Tensor | None = None):
        self.op = forward_op
        # 网络输出是**归一化真值**（``STANDARD.md`` §2.2），不是残差，
        # 因此还原只有 ``m_norm·std + mean``，不需要再加低频。
        # 参数保留是为了接口兼容，仅用于形状/设备参考，不参与计算。
        self.lowfreq_phys = lowfreq_phys

        t = stats["target"]
        self.t_mean = torch.tensor(
            np.array(t["mean"], dtype=np.float32)).view(1, -1, 1, 1)
        self.t_std = torch.tensor(
            np.array(t["std"], dtype=np.float32)).view(1, -1, 1, 1)

        # seismic 可能带 log1p 压缩：此时 mean/std 是压缩域的统计量，
        # 归一化需先 zscore 再压缩再 zscore（见 preprocess.apply_norm）。
        s = stats["seismic"]
        self.s_mean = torch.tensor(
            np.array(s["mean"], dtype=np.float32)).view(1, -1, 1, 1)
        self.s_std = torch.tensor(
            np.array(s["std"], dtype=np.float32)).view(1, -1, 1, 1)
        self.s_compress = float(s.get("compress", 0.0))
        if self.s_compress > 0:
            self.s_mean_z = torch.tensor(
                np.array(s["mean_z"], dtype=np.float32)).view(1, -1, 1, 1)
            self.s_std_z = torch.tensor(
                np.array(s["std_z"], dtype=np.float32)).view(1, -1, 1, 1)

    @staticmethod
    def _like(const: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        """把常驻常量搬到 `ref` 的设备与精度上。

        常量在构造时落在 CPU；训练/评估的张量可能在 GPU 上，直接相乘会报
        "found at least two devices"。
        """
        if const.device == ref.device and const.dtype == ref.dtype:
            return const
        return const.to(device=ref.device, dtype=ref.dtype)

    def to_phys(self, m_norm: torch.Tensor) -> torch.Tensor:
        """归一化参数 → 物理量纲。

        训练标签是归一化真值，网络直接回归它，所以只做反归一化。低频模型
        已作为输入通道进入网络，这里**不再叠加**（``STANDARD.md`` §5）。
        """
        return m_norm * self._like(self.t_std, m_norm) + self._like(self.t_mean, m_norm)

    def to_norm(self, d_phys: torch.Tensor) -> torch.Tensor:
        """物理量纲道集 → 归一化域（含 log1p 压缩，与 preprocess 一致）。"""
        if self.s_compress <= 0:
            return ((d_phys - self._like(self.s_mean, d_phys))
                / self._like(self.s_std, d_phys))

        z = ((d_phys - self._like(self.s_mean_z, d_phys))
             / self._like(self.s_std_z, d_phys))
        s = torch.sign(z) * torch.log1p(torch.abs(z) * self.s_compress)
        return ((s - self._like(self.s_mean, d_phys))
                / self._like(self.s_std, d_phys))

    def __call__(self, m_norm: torch.Tensor) -> torch.Tensor:
        """``(B,3,H,W)`` 归一化参数 → ``(B,A,H,W)`` 归一化道集。"""
        m_phys = self.to_phys(m_norm)
        vp, vs, rho = m_phys[:, 0], m_phys[:, 1], m_phys[:, 2]
        d_phys = self.op.to_torch(torch.stack([vp, vs, rho], dim=1))
        return self.to_norm(d_phys)


__all__ = ["NormalizedForward"]