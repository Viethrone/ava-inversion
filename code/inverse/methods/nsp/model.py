# -*- coding: utf-8 -*-
"""NSP 网络结构定义（训练与评估共用）。

只定义网络，不含损失函数或优化器。

NSP（无采样预测）就是**一次前向直接给出正态分布的均值与方差**，不做采样、
不做集成、不做证据参数的分解。骨干是 UNet-GRU 的**本地移植**（不 import 其他
方法目录），只把输出头从 3 通道改成 6 通道：

```text
输出 (N, 6, H, W) = [μ_vp, μ_vs, μ_ρ, log σ²_vp, log σ²_vs, log σ²_ρ]
```

用对数方差而不是标准差，是为了让 NLL 里的 `log σ²` 项直接可得，且不必约束
输出的正负号。

张量布局
--------
`(N, C, H, W)`：`H` 深度、`W` 道号。GRU 沿 `H` 递推，每条道一条独立序列；
横向连续性由卷积提供。输入 `(N, 9, H, W)`，输出 `(N, 6, H, W)`，空间尺寸一致。
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

# ================================================================ 常量
PARAM_CHANNELS = 3         # vp / vs / rho
IN_CHANNELS = 9            # 6 角度道集 + 3 低频参数
OUT_CHANNELS = 2 * PARAM_CHANNELS   # 6：均值 3 + 对数方差 3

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
    """通道注意力：平均池化与最大池化各过一层共享 MLP，相加后取 sigmoid。"""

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

    def forward(self, x):
        return self.act(self.mlp(self.avg_pool(x)) + self.mlp(self.max_pool(x)))


class SpatialAttention(nn.Module):
    """空间注意力：沿通道取均值与最大值，拼成 2 通道后过空洞卷积。"""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=3, stride=1,
                              padding=SPATIAL_PAD, dilation=SPATIAL_DILATION)
        self.act = nn.Sigmoid()

    def forward(self, x):
        x_avg = x.mean(dim=1, keepdim=True)
        x_max, _ = x.max(dim=1, keepdim=True)
        return self.act(self.conv(torch.cat([x_avg, x_max], dim=1)))


class CBAM(nn.Module):
    """通道 + 空间注意力，带残差连接。"""

    def __init__(self, channels: int):
        super().__init__()
        self.channel_attn = ChannelAttention(channels)
        self.spatial_attn = SpatialAttention()

    def forward(self, x):
        attn = self.channel_attn(x) * x
        attn = self.spatial_attn(attn) * attn
        return x + attn


# ================================================================ 基础块
class BasicBlock(nn.Module):
    """1×1 卷积与 3×3 空洞卷积并联后直接相加。"""

    def __init__(self, n_in: int, n_out: int, dropout: float = DROPOUT):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(n_in, n_out, kernel_size=1, padding=0),
            nn.BatchNorm2d(n_out), nn.ReLU(), nn.Dropout2d(dropout),
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(n_in, n_out, kernel_size=3, padding=CONV3_PAD,
                      dilation=CONV3_DILATION),
            nn.BatchNorm2d(n_out), nn.ReLU(), nn.Dropout2d(dropout),
        )

    def forward(self, x):
        return self.conv1(x) + self.conv3(x)


def _gru_axis(x, gru):
    """把 ``(N, C, H, W)`` 沿深度维 ``H`` 送入 GRU，再还原同形状。"""
    n, c, h, w = x.shape
    seq = x.permute(0, 3, 2, 1).reshape(-1, h, c)      # (N·W, H, C)
    out, _ = gru(seq)
    return out.reshape(n, w, h, -1).permute(0, 3, 2, 1).contiguous()


# ================================================================ 编解码
class EncoderBlock(nn.Module):
    """BasicBlock + CBAM，分两路输出：原分辨率特征与下采样结果。"""

    def __init__(self, n_in: int, n_out: int):
        super().__init__()
        self.block = BasicBlock(n_in, n_out)
        self.attn = CBAM(n_out)
        self.down = nn.Conv2d(n_out, n_out, kernel_size=DOWN_KERNEL,
                              stride=DOWN_STRIDE, padding=DOWN_PAD)

    def forward(self, x):
        """返回 ``(down, skip)``。"""
        skip = self.attn(self.block(x))
        return self.down(skip), skip


class DecoderBlock(nn.Module):
    """转置卷积上采样 + 跳跃连接 GRU 增强 + 拼接 + BasicBlock + CBAM。"""

    @staticmethod
    def _align_to(feat, target):
        """把 ``feat`` 的空间尺寸对齐到 ``target``（裁切或补齐，不重采样）。"""
        if feat.shape[2:] == tuple(target):
            return feat
        dh = feat.size(2) - target[0]
        dw = feat.size(3) - target[1]
        if dh > 0:
            feat = feat[:, :, :target[0]]
        if dw > 0:
            feat = feat[..., :target[1]]
        pad_h, pad_w = max(-dh, 0), max(-dw, 0)
        if pad_h or pad_w:
            feat = F.pad(feat, (0, pad_w, 0, pad_h))
        return feat

    def __init__(self, n_in: int, n_out: int):
        super().__init__()
        self.upsample = nn.ConvTranspose2d(n_in, n_out, kernel_size=DOWN_KERNEL,
                                           stride=DOWN_STRIDE, padding=DOWN_PAD)
        self.gru = nn.GRU(input_size=n_out, hidden_size=n_out // 2,
                          num_layers=GRU_LAYERS, batch_first=True,
                          bidirectional=True)
        self.block = BasicBlock(n_out * 2, n_out)
        self.attn = CBAM(n_out)

    def forward(self, down, skip):
        up = self._align_to(self.upsample(down), skip.shape[2:])
        out = self.block(torch.cat([up, _gru_axis(skip, self.gru)], dim=1))
        return self.attn(out)


class NSPNet(nn.Module):
    """UNet-GRU 骨干 + 均值/方差双头输出。"""

    def __init__(self, in_channels: int = IN_CHANNELS,
                 out_channels: int = OUT_CHANNELS):
        super().__init__()
        c1, c2 = STAGE_CHANNELS
        self.input = nn.Sequential(
            nn.Conv2d(in_channels, STEM_CHANNELS, kernel_size=1, padding=0),
            nn.BatchNorm2d(STEM_CHANNELS), nn.ReLU(),
        )
        self.encoder1 = EncoderBlock(STEM_CHANNELS, c1)
        self.encoder2 = EncoderBlock(c1, c2)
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
        self.head_conv = nn.Conv2d(c1 * 2, out_channels, kernel_size=1)
        self.out_channels = out_channels

    def forward(self, x):
        """``(N, 9, H, W)`` → ``(N, 6, H, W)``。"""
        x = self.input(x)
        down1, skip1 = self.encoder1(x)
        down2, skip2 = self.encoder2(down1)
        bottom = self.bottleneck_block(_gru_axis(down2, self.bottleneck_gru))
        up2 = self.decoder2(bottom, skip2)
        up1 = self.decoder1(up2, skip1)
        return self.head_conv(_gru_axis(up1, self.head_gru))


# ================================================================ 接口
def build_model(in_channels: int = IN_CHANNELS,
                out_channels: int = OUT_CHANNELS, **kwargs) -> nn.Module:
    """构建 NSP。``kwargs`` 中的未知键被忽略。"""
    return NSPNet(in_channels=in_channels, out_channels=out_channels)


def split_output(out):
    """把 ``(N, 6, H, W)`` 拆成 ``(均值, 标准差)``，各 ``(N, 3, H, W)``。"""
    mu = out[:, :PARAM_CHANNELS]
    logvar = out[:, PARAM_CHANNELS:]
    return mu, (0.5 * logvar).exp()


def model_info() -> dict:
    """返回结构信息（不加载权重）。"""
    m = build_model()
    return {
        "name": "NSP (UNet-GRU 骨干 + 方差头)",
        "in_channels": IN_CHANNELS,
        "out_channels": OUT_CHANNELS,
        "param_channels": PARAM_CHANNELS,
        "params": sum(p.numel() for p in m.parameters()),
    }


__all__ = [
    "IN_CHANNELS", "OUT_CHANNELS", "PARAM_CHANNELS", "NSPNet",
    "build_model", "split_output", "model_info",
    "down_size", "up_size", "output_size",
]