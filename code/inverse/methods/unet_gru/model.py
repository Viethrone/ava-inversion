# -*- coding: utf-8 -*-
"""UNet-GRU 网络结构定义（训练与评估共用）。

只定义网络，不含损失函数或优化器。

结构
----
```text
输入 (N, 9, H, W)
  → input       Conv(9→8, k=1) + BN + ReLU
  → encoder1    BasicBlock + CBAM → skip1，再下采样(stride 2)
  → encoder2    同上               → skip2，再下采样
  → bottleneck  GRU(32→64) + BasicBlock(64→64)
  → decoder2    ConvTranspose 上采样 + GRU(skip2) 拼接 + BasicBlock + CBAM
  → decoder1    同上
  → head        GRU(16→32) + Conv(32→3, k=1)
输出 (N, 3, H, W)
```

张量布局
--------
`(N, C, H, W)`：`H` 深度、`W` 道号。GRU 沿 `H` 递推，每条道一条独立序列；
横向连续性由卷积提供。

跳跃连接为何取下采样前、上采样后为何要裁补对齐，见 `README.md`。
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

# ================================================================ 常量
IN_CHANNELS = 9            # 6 角度道集 + 3 低频参数
OUT_CHANNELS = 3           # vp / vs / rho

STEM_CHANNELS = 8          # input 层输出通道
STAGE_CHANNELS = (16, 32)  # 两级编码器的输出通道
BRIDGE_CHANNELS = 64       # 瓶颈层通道

GRU_LAYERS = 3             # 所有 GRU 的层数
CBAM_RATIO = 4             # 通道注意力的压缩比
DROPOUT = 0.2              # BasicBlock 内的 dropout

# 下采样 / 上采样的核、步长、补齐
DOWN_KERNEL, DOWN_STRIDE, DOWN_PAD = 4, 2, 2
# 3×3 卷积：padding 5 + dilation 5 使输出尺寸不变（等效 11×11 感受野）
CONV3_PAD, CONV3_DILATION = 5, 5
# 空间注意力：padding 10 + dilation 10 同样保持尺寸
SPATIAL_PAD, SPATIAL_DILATION = 10, 10


# ================================================================ 尺寸公式
def down_size(length: int) -> int:
    """``Conv(k=4, s=2, p=2)`` 的输出长度。"""
    return (length + 2 * DOWN_PAD - DOWN_KERNEL) // DOWN_STRIDE + 1


def up_size(length: int) -> int:
    """``ConvTranspose(k=4, s=2, p=2)`` 的输出长度。"""
    return (length - 1) * DOWN_STRIDE - 2 * DOWN_PAD + DOWN_KERNEL


def output_size(height: int, width: int) -> tuple[int, int]:
    """网络的输出 ``(H', W')``，与输入同尺寸。"""
    return height, width


# ================================================================ 注意力
class ChannelAttention(nn.Module):
    """通道注意力：平均池化与最大池化各过一层共享 MLP，相加后取 sigmoid。

    两层 1×1 卷积不带偏置。返回 ``(N, C, 1, 1)``。
    """

    def __init__(self, channels: int, ratio: int = CBAM_RATIO):
        super().__init__()
        hidden = max(channels // ratio, 1)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=False),
        )
        self.act = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.mlp(self.avg_pool(x)) + self.mlp(self.max_pool(x)))


class SpatialAttention(nn.Module):
    """空间注意力：沿通道取均值与最大值，拼成 2 通道后过 3×3 空洞卷积。

    ``padding=10, dilation=10`` 使输出尺寸与输入一致，等效感受野 21×21。
    返回 ``(N, 1, H, W)``。
    """

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=3, stride=1,
                              padding=SPATIAL_PAD, dilation=SPATIAL_DILATION)
        self.act = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_avg = torch.mean(x, dim=1, keepdim=True)
        x_max, _ = torch.max(x, dim=1, keepdim=True)
        return self.act(self.conv(torch.cat([x_avg, x_max], dim=1)))


class CBAM(nn.Module):
    """通道 + 空间注意力，带残差连接。``out = x + spatial(channel(x)·x)``。"""

    def __init__(self, channels: int):
        super().__init__()
        self.channel_attn = ChannelAttention(channels)
        self.spatial_attn = SpatialAttention()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn = self.channel_attn(x) * x
        attn = self.spatial_attn(attn) * attn
        return x + attn


# ================================================================ 基础块
class BasicBlock(nn.Module):
    """1×1 卷积与 3×3 空洞卷积并联后直接相加。

    没有可学习权重，两条支路等权求和。``padding=5, dilation=5`` 保证输出
    尺寸不变（等效 11×11 感受野）。
    """

    def __init__(self, n_in: int, n_out: int, dropout: float = DROPOUT):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(n_in, n_out, kernel_size=1, padding=0),
            nn.BatchNorm2d(n_out),
            nn.ReLU(),
            nn.Dropout2d(dropout),
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(n_in, n_out, kernel_size=3, padding=CONV3_PAD,
                      dilation=CONV3_DILATION),
            nn.BatchNorm2d(n_out),
            nn.ReLU(),
            nn.Dropout2d(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv1(x) + self.conv3(x)


def _gru_axis(x: torch.Tensor, gru: nn.GRU) -> torch.Tensor:
    """把 ``(N, C, H, W)`` 沿深度维 ``H`` 送入 GRU，再还原同形状。

    每条道视为一条独立序列：``(N·W, H, C)`` → GRU → ``(N·W, H, 2H')``。
    进入 GRU 时 ``H`` 在第 1 维（``batch_first=True`` 的序列维），``C``
    在第 2 维（特征维）。
    """
    n, c, h, w = x.shape
    seq = x.permute(0, 3, 2, 1).reshape(-1, h, c)      # (N·W, H, C)
    out, _ = gru(seq)                                  # (N·W, H, 2H')
    return out.reshape(n, w, h, -1).permute(0, 3, 2, 1).contiguous()


# ================================================================ 编解码
class EncoderBlock(nn.Module):
    """BasicBlock + CBAM，分两路输出：原分辨率特征与下采样结果。

    原分辨率的特征同时充当解码端的跳跃连接，下采样只走主路。
    """

    def __init__(self, n_in: int, n_out: int):
        super().__init__()
        self.block = BasicBlock(n_in, n_out)
        self.attn = CBAM(n_out)
        self.down = nn.Conv2d(n_out, n_out, kernel_size=DOWN_KERNEL,
                              stride=DOWN_STRIDE, padding=DOWN_PAD)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """返回 ``(down, skip)``。"""
        skip = self.attn(self.block(x))
        return self.down(skip), skip


class DecoderBlock(nn.Module):
    """ConvTranspose 上采样 + 跳跃连接 GRU 增强 + 拼接 + BasicBlock + CBAM。

    两个设计要点：

    1. 转置卷积参与前向，不用双线性插值。
    2. GRU 作用在跳跃连接上而不是上采样后的特征上，拼接的是
       ``[up, gru(skip)]``。
    """

    def __init__(self, n_in: int, n_out: int):
        super().__init__()
        self.upsample = nn.ConvTranspose2d(n_in, n_out, kernel_size=DOWN_KERNEL,
                                           stride=DOWN_STRIDE, padding=DOWN_PAD)
        self.gru = nn.GRU(input_size=n_out, hidden_size=n_out // 2,
                          num_layers=GRU_LAYERS, batch_first=True,
                          bidirectional=True)
        self.block = BasicBlock(n_out * 2, n_out)
        self.attn = CBAM(n_out)

    @staticmethod
    def _align_to(feat: torch.Tensor, target: torch.Size) -> torch.Tensor:
        """把 ``feat`` 的空间尺寸对齐到 ``target``（裁切或补齐，不重采样）。"""
        if feat.shape[2:] == tuple(target):
            return feat
        diff_h = feat.size(2) - target[0]
        diff_w = feat.size(3) - target[1]
        if diff_h > 0:
            feat = feat[:, :, :target[0]]
        if diff_w > 0:
            feat = feat[..., :target[1]]
        pad_h, pad_w = max(-diff_h, 0), max(-diff_w, 0)
        if pad_h or pad_w:
            feat = F.pad(feat, (0, pad_w, 0, pad_h))
        return feat

    def forward(self, down: torch.Tensor,
                skip: torch.Tensor) -> torch.Tensor:
        up = self._align_to(self.upsample(down), skip.shape[2:])
        skip_feat = _gru_axis(skip, self.gru)          # (N, n_out, H, W)
        out = self.block(torch.cat([up, skip_feat], dim=1))
        return self.attn(out)


class UNetGRU2D(nn.Module):
    """U-Net 编码器级联 GRU，兼顾空间特征与垂向依赖。"""

    def __init__(self, in_channels: int = IN_CHANNELS,
                 out_channels: int = OUT_CHANNELS):
        super().__init__()
        c1, c2 = STAGE_CHANNELS

        self.input = nn.Sequential(
            nn.Conv2d(in_channels, STEM_CHANNELS, kernel_size=1, padding=0),
            nn.BatchNorm2d(STEM_CHANNELS),
            nn.ReLU(),
        )
        self.encoder1 = EncoderBlock(STEM_CHANNELS, c1)
        self.encoder2 = EncoderBlock(c1, c2)

        # 瓶颈：GRU 把通道升到 BRIDGE，再过一个同宽 BasicBlock
        self.bottleneck_gru = nn.GRU(input_size=c2,
                                     hidden_size=BRIDGE_CHANNELS // 2,
                                     num_layers=GRU_LAYERS, batch_first=True,
                                     bidirectional=True)
        self.bottleneck_block = BasicBlock(BRIDGE_CHANNELS, BRIDGE_CHANNELS)

        self.decoder2 = DecoderBlock(BRIDGE_CHANNELS, c2)
        self.decoder1 = DecoderBlock(c2, c1)

        self.head_gru = nn.GRU(input_size=c1, hidden_size=c1,
                               num_layers=GRU_LAYERS, batch_first=True,
                               bidirectional=True)
        self.head_conv = nn.Conv2d(c1 * 2, out_channels, kernel_size=1,
                                   padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``(N, in_channels, H, W)`` → ``(N, out_channels, H, W)``。"""
        x = self.input(x)

        down1, skip1 = self.encoder1(x)               # (N,16,H/2,W/2)
        down2, skip2 = self.encoder2(down1)           # (N,32,H/4,W/4)

        bottom = _gru_axis(down2, self.bottleneck_gru)   # (N,64,H/4,W/4)
        bottom = self.bottleneck_block(bottom)

        up2 = self.decoder2(bottom, skip2)            # (N,32,H/2,W/2)
        up1 = self.decoder1(up2, skip1)               # (N,16,H,W)
        return self.head_conv(_gru_axis(up1, self.head_gru))


# ================================================================ 接口
def build_model(in_channels: int = IN_CHANNELS,
                out_channels: int = OUT_CHANNELS, **kwargs) -> nn.Module:
    """构建 UNet-GRU。``kwargs`` 中的未知键被忽略，便于统一传递配置。"""
    return UNetGRU2D(in_channels=in_channels, out_channels=out_channels)


def model_info() -> dict:
    """返回结构信息（不加载权重）。"""
    m = build_model()
    return {
        "name": "UNet-GRU",
        "in_channels": IN_CHANNELS,
        "out_channels": OUT_CHANNELS,
        "params": sum(p.numel() for p in m.parameters()),
    }


__all__ = [
    "IN_CHANNELS", "OUT_CHANNELS",
    "ChannelAttention", "SpatialAttention", "CBAM", "BasicBlock",
    "EncoderBlock", "DecoderBlock", "UNetGRU2D",
    "build_model", "model_info",
    "down_size", "up_size", "output_size",
]