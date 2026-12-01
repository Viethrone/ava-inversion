# -*- coding: utf-8 -*-
"""TCN 网络结构定义（训练与评估共用）。

只定义网络，不含损失函数或优化器。

结构
----
```text
输入 (N, 9, H, W)
  → 5 个 TemporalBlock，深度膨胀率 1,2,4,8,16；通道 10,30,60,90,120
  → GroupNorm(groups=1, channels=120)
  → 输出头：Conv(120→20,(1,3)) → Conv(20→10,(1,3)) → Conv(10→3,1)
输出 (N, 3, H, W)
```

张量布局
--------
`(N, C, H, W)`：`H` 深度、`W` 道号。输入输出同尺寸，任意 `W` 可跑。

设计取舍、与参考实现的差异、实测数据见 `README.md`。
"""
from __future__ import annotations

import torch
import torch.nn as nn

# ================================================================ 常量
IN_CHANNELS = 9          # 6 角度道集 + 3 低频参数
OUT_CHANNELS = 3         # vp / vs / rho

NUM_CHANNELS = (10, 30, 60, 90, 120)   # 5 个残差块的输出通道
KERNEL_SIZE = 9          # 深度方向核长
WIDTH_KERNEL = 3         # 横向核宽
DROPOUT = 0.4

HEAD = ((3, 20), (3, 10))   # 输出头：((横向核宽, 输出通道), ...)


def _weight_norm(conv: nn.Conv2d) -> nn.Module:
    """权重归一化。

    用 ``parametrizations`` 接口；旧的 ``torch.nn.utils.weight_norm`` 已弃用，
    前向等价但会刷 FutureWarning。
    """
    return nn.utils.parametrizations.weight_norm(conv)


class TemporalBlock(nn.Module):
    """两层膨胀卷积 + 残差，输出尺寸与输入相同。

    膨胀只加在深度轴（``dilation=(d, 1)``），横向用 3 宽小核提取局部连续性；
    ``padding`` 取 ``(k-1)//2·d`` 与 ``D``，两个方向都保持长度。
    """

    def __init__(self, n_in: int, n_out: int,
                 kernel_size: int = KERNEL_SIZE,
                 width_kernel: int = WIDTH_KERNEL,
                 dilation: int = 1, dropout: float = DROPOUT):
        super().__init__()
        pad = ((kernel_size - 1) // 2 * dilation, (width_kernel - 1) // 2)
        conv_kw = dict(kernel_size=(kernel_size, width_kernel), padding=pad,
                       dilation=(dilation, 1))
        self.conv1 = _weight_norm(nn.Conv2d(n_in, n_out, **conv_kw))
        self.conv2 = _weight_norm(nn.Conv2d(n_out, n_out, **conv_kw))
        self.net = nn.Sequential(
            self.conv1, nn.ReLU(), nn.Dropout2d(dropout),
            self.conv2, nn.ReLU(), nn.Dropout2d(dropout),
        )
        # 通道数变化时把残差支路对齐
        self.downsample = (nn.Conv2d(n_in, n_out, 1) if n_in != n_out else None)
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.net(x)
        res = x if self.downsample is None else self.downsample(x)
        return self.relu(out + res)


class TCN2D(nn.Module):
    """深度方向膨胀的二维卷积网络。"""

    def __init__(self, in_channels: int = IN_CHANNELS,
                 out_channels: int = OUT_CHANNELS):
        super().__init__()
        blocks = []
        for i, n_out in enumerate(NUM_CHANNELS):
            n_in = in_channels if i == 0 else NUM_CHANNELS[i - 1]
            blocks.append(TemporalBlock(n_in, n_out, KERNEL_SIZE,
                                        WIDTH_KERNEL, 2 ** i, DROPOUT))
        self.tcn = nn.Sequential(*blocks)

        # groups=1 等价于在整张特征图上做归一化
        self.norm = nn.GroupNorm(num_groups=1, num_channels=NUM_CHANNELS[-1])

        head, n_prev = [], NUM_CHANNELS[-1]
        for width, n_out in HEAD:
            head += [
                nn.Conv2d(n_prev, n_out, kernel_size=(1, width),
                          padding=(0, (width - 1) // 2)),
                nn.ReLU(),
                nn.GroupNorm(num_groups=1, num_channels=n_out),
            ]
            n_prev = n_out
        head.append(nn.Conv2d(n_prev, out_channels, kernel_size=1))
        self.head = nn.Sequential(*head)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``(N, C, H, W)`` → ``(N, out_channels, H, W)``。"""
        return self.head(self.norm(self.tcn(x)))


# ================================================================ 接口
def build_model(in_channels: int = IN_CHANNELS,
                out_channels: int = OUT_CHANNELS, **kwargs) -> nn.Module:
    """构建 TCN。``kwargs`` 中的未知键被忽略，便于统一传递配置。"""
    return TCN2D(in_channels=in_channels, out_channels=out_channels)


def model_info() -> dict:
    """返回结构信息（不加载权重）。"""
    m = build_model()
    return {
        "name": "TCN",
        "in_channels": IN_CHANNELS,
        "out_channels": OUT_CHANNELS,
        "params": sum(p.numel() for p in m.parameters()),
    }


__all__ = [
    "IN_CHANNELS", "OUT_CHANNELS", "NUM_CHANNELS", "KERNEL_SIZE",
    "WIDTH_KERNEL", "DROPOUT", "HEAD", "TemporalBlock", "TCN2D",
    "build_model", "model_info",
]