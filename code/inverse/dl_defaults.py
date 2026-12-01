# -*- coding: utf-8 -*-
"""深度学习的统一默认设置：滑窗训练策略与设备选择。

滑窗策略（来自 ``vbmile-open``）
--------------------------------
``slice`` 模式：以**每条训练道为中心**取半径 ``radius`` 的窗口，宽度
``2·radius+1``，边界 ``reflect`` 填充。样本数 = 训练道数。

这解决了一个关键问题：Marmousi 只有 12 条训练道，若按「连续块滑动」
切窗口，宽度 16 时只有 1 个样本，网络无法训练；而按「每道一个窗口」
则有 12 个样本。

参考实现用 ``radius=7``（窗宽 15）。

推理时用 ``full`` 模式：整剖面一次前向，不需要滑窗拼接。
"""
from __future__ import annotations

import torch

# ================================================================ 滑窗
DEFAULT_RADIUS = 7          # 参考实现的值，窗宽 15
DEFAULT_MODE = "slice"      # 训练/验证用 slice，测试用 full
DEFAULT_PAD = "reflect"

# ================================================================ 训练
DEFAULT_EPOCHS = 1000       # 200 轮尚未收敛；600 轮后进入平台
DEFAULT_LR = 3e-4
DEFAULT_BATCH = 2
DEFAULT_SMOOTH_L1_BETA = 0.1

#: 全项目统一随机种子。方法之间、消融之间必须用同一个值，否则
#: 同配置两次训练 vp 的 R² 能差 0.007，比多数方法间差异还大。
DEFAULT_SEED = 0


def pick_device(prefer: str | None = None) -> str:
    """选设备：优先 GPU。

    Parameters
    ----------
    prefer : str, optional
        显式指定 ``"cpu"`` / ``"cuda"``。省略时自动选：有 GPU 就用 GPU。

    Returns
    -------
    str
        ``"cuda"`` 或 ``"cpu"``。
    """
    if prefer:
        if prefer.startswith("cuda") and not torch.cuda.is_available():
            print("  [警告] 指定了 cuda 但不可用，回退到 cpu")
            return "cpu"
        return prefer
    return "cuda" if torch.cuda.is_available() else "cpu"


def device_info(device: str) -> str:
    """设备的一句话描述，供日志打印。"""
    if device.startswith("cuda") and torch.cuda.is_available():
        i = torch.cuda.current_device()
        name = torch.cuda.get_device_name(i)
        mem = torch.cuda.get_device_properties(i).total_memory / 1024 ** 3
        return f"{device} ({name}, {mem:.0f} GB)"
    return "cpu"


def cuda_memory_report() -> str:
    """当前显存占用，用于排查 OOM。"""
    if not torch.cuda.is_available():
        return "无 GPU"
    alloc = torch.cuda.memory_allocated() / 1024 ** 3
    peak = torch.cuda.max_memory_allocated() / 1024 ** 3
    return f"已分配 {alloc:.2f} GB / 峰值 {peak:.2f} GB"


__all__ = [
    "DEFAULT_RADIUS", "DEFAULT_MODE", "DEFAULT_PAD",
    "DEFAULT_EPOCHS", "DEFAULT_LR", "DEFAULT_BATCH",
    "DEFAULT_SMOOTH_L1_BETA",
    "pick_device", "device_info", "cuda_memory_report",
]