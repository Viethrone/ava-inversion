# -*- coding: utf-8 -*-
"""WGAN 网络结构定义（训练与评估共用）。

只定义网络，不含损失函数或优化器。含两部分：

- **生成器** ``InverseGenerator``：U-Net 编解码 + GRU，输入 9 通道输出 3 通道，
  与 UNet-GRU 同源。WGAN 与它的差别在**训练方式**（对抗），不在骨干，
  这样两者的对比才只反映对抗损失的作用。
- **判别器** ``Discriminator``：谱归一化二维卷积，沿深度用大核、跨 3 道取上下文，
  输出实数分数（WGAN 风格，无 Sigmoid）。

张量布局
--------
统一 `(N, C, H, W)`：`H` 深度、`W` 道号。GRU 沿 `H` 递推，每条道一条独立
序列（``STANDARD.md`` §1）。输入输出同尺寸。

判别器只比较**归一化域**的三参数剖面，不参与评估。
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

# ================================================================ 常量
IN_CHANNELS = 9          # 6 角度道集 + 3 低频参数
OUT_CHANNELS = 3         # vp / vs / rho

STEM_CHANNELS = 8
STAGE_CHANNELS = (16, 32)
BRIDGE_CHANNELS = 64
GRU_LAYERS = 3
CBAM_RATIO = 4
DROPOUT = 0.2

DOWN_KERNEL, DOWN_STRIDE, DOWN_PAD = 4, 2, 2
CONV3_PAD, CONV3_DILATION = 3, 3
SPATIAL_PAD, SPATIAL_DILATION = 10, 10

# 判别器：沿深度的大核、跨 3 道的核宽
DISC_CHANNELS = (64, 128, 256)
DISC_KERNELS = (15, 11, 7)


# ================================================================ 生成器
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.mlp(self.avg_pool(x)) + self.mlp(self.max_pool(x)))


class SpatialAttention(nn.Module):
    """空间注意力：沿通道取均值与最大值，拼成 2 通道后过空洞卷积。"""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=3, padding=SPATIAL_PAD,
                              dilation=SPATIAL_DILATION)
        self.act = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_avg = torch.mean(x, dim=1, keepdim=True)
        x_max, _ = torch.max(x, dim=1, keepdim=True)
        return self.act(self.conv(torch.cat([x_avg, x_max], dim=1)))


class CBAM(nn.Module):
    """通道 + 空间注意力，带残差连接。"""

    def __init__(self, channels: int):
        super().__init__()
        self.channel_attn = ChannelAttention(channels)
        self.spatial_attn = SpatialAttention()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn = self.channel_attn(x) * x
        attn = self.spatial_attn(attn) * attn
        return x + attn


class BasicBlock(nn.Module):
    """1×1 卷积与 3×3 空洞卷积并联相加，第三支路带可学习权重 ``gamma``。"""

    def __init__(self, n_in: int, n_out: int, dropout: float = DROPOUT):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(n_in, n_out, kernel_size=1),
            nn.BatchNorm2d(n_out), nn.ReLU(), nn.Dropout2d(dropout),
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(n_in, n_out, kernel_size=3, padding=CONV3_PAD,
                      dilation=CONV3_DILATION),
            nn.BatchNorm2d(n_out), nn.ReLU(), nn.Dropout2d(dropout),
        )
        self.gamma = nn.Parameter(torch.ones(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv1(x) + self.gamma * self.conv3(x)


def _gru_axis(x: torch.Tensor, gru: nn.GRU) -> torch.Tensor:
    """把 ``(N, C, H, W)`` 沿深度维 ``H`` 送进 GRU，再还原同形状。"""
    n, c, h, w = x.shape
    seq = x.permute(0, 3, 2, 1).reshape(-1, h, c)      # (N·W, H, C)
    out, _ = gru(seq)
    return out.reshape(n, w, h, -1).permute(0, 3, 2, 1).contiguous()


class EncoderBlock(nn.Module):
    """BasicBlock + CBAM，分两路输出：原分辨率特征与下采样结果。"""

    def __init__(self, n_in: int, n_out: int):
        super().__init__()
        self.block = BasicBlock(n_in, n_out)
        self.attn = CBAM(n_out)
        self.down = nn.Conv2d(n_out, n_out, kernel_size=DOWN_KERNEL,
                              stride=DOWN_STRIDE, padding=DOWN_PAD)

    def forward(self, x: torch.Tensor):
        """返回 ``(down, skip)``。"""
        skip = self.attn(self.block(x))
        return self.down(skip), skip


def _align_to(feat: torch.Tensor, target) -> torch.Tensor:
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


class DecoderBlock(nn.Module):
    """转置卷积上采样 + 跳跃连接 GRU 增强 + 拼接 + BasicBlock + CBAM。"""

    def __init__(self, n_in: int, n_out: int):
        super().__init__()
        self.upsample = nn.ConvTranspose2d(n_in, n_out, kernel_size=DOWN_KERNEL,
                                           stride=DOWN_STRIDE, padding=DOWN_PAD)
        self.gru = nn.GRU(input_size=n_out, hidden_size=n_out // 2,
                          num_layers=GRU_LAYERS, batch_first=True,
                          bidirectional=True)
        self.block = BasicBlock(n_out * 2, n_out)
        self.attn = CBAM(n_out)

    def forward(self, down: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        up = _align_to(self.upsample(down), skip.shape[2:])
        out = self.block(torch.cat([up, _gru_axis(skip, self.gru)], dim=1))
        return self.attn(out)


class InverseGenerator(nn.Module):
    """反演生成器：U-Net 编码器级联 GRU。"""

    def __init__(self, in_channels: int = IN_CHANNELS,
                 out_channels: int = OUT_CHANNELS):
        super().__init__()
        c1, c2 = STAGE_CHANNELS
        self.input = nn.Sequential(
            nn.Conv2d(in_channels, STEM_CHANNELS, kernel_size=1),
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``(N, in_channels, H, W)`` → ``(N, out_channels, H, W)``。"""
        x = self.input(x)
        down1, skip1 = self.encoder1(x)
        down2, skip2 = self.encoder2(down1)
        bottom = self.bottleneck_block(_gru_axis(down2, self.bottleneck_gru))
        up2 = self.decoder2(bottom, skip2)
        up1 = self.decoder1(up2, skip1)
        return self.head_conv(_gru_axis(up1, self.head_gru))


# ================================================================ 判别器
class Discriminator(nn.Module):
    """谱归一化二维卷积，输出实数分数（无 Sigmoid）。

    沿深度用大核（15/11/7）覆盖长程层理，横向核宽 3 取邻道上下文；每次
    下采样把两个空间维各减半，最后全局平均池化成一个分数。
    """

    def __init__(self, in_channels: int = OUT_CHANNELS):
        super().__init__()
        layers, n_prev = [], in_channels
        for n_out, kernel in zip(DISC_CHANNELS, DISC_KERNELS):
            layers += [
                nn.utils.parametrizations.spectral_norm(
                    nn.Conv2d(n_prev, n_out, kernel_size=(kernel, 3),
                              stride=(2, 2), padding=(kernel // 2, 1))),
                nn.LeakyReLU(0.2, inplace=True),
            ]
            n_prev = n_out
        layers += [nn.AdaptiveAvgPool2d(1), nn.Flatten()]
        self.features = nn.Sequential(*layers)
        self.score = nn.Sequential(
            nn.utils.parametrizations.spectral_norm(nn.Linear(n_prev, n_prev)),
            nn.LeakyReLU(0.2, inplace=True),
            nn.utils.parametrizations.spectral_norm(nn.Linear(n_prev, 1)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``(N, 3, H, W)`` → ``(N,)`` 实数分数。"""
        return self.score(self.features(x)).squeeze(-1)


# ================================================================ 接口
def build_model(in_channels: int = IN_CHANNELS,
                out_channels: int = OUT_CHANNELS, **kwargs) -> nn.Module:
    """构建生成器。``kwargs`` 中的未知键被忽略。"""
    return InverseGenerator(in_channels=in_channels, out_channels=out_channels)


def build_discriminator(in_channels: int = OUT_CHANNELS) -> nn.Module:
    """构建判别器。"""
    return Discriminator(in_channels=in_channels)


def model_info() -> dict:
    """返回结构信息（不加载权重）。"""
    m = build_model()
    d = build_discriminator()
    return {
        "name": "WGAN",
        "in_channels": IN_CHANNELS,
        "out_channels": OUT_CHANNELS,
        "params": sum(p.numel() for p in m.parameters()),
        "disc_params": sum(p.numel() for p in d.parameters()),
    }


__all__ = [
    "IN_CHANNELS", "OUT_CHANNELS", "DISC_CHANNELS", "DISC_KERNELS",
    "InverseGenerator", "Discriminator", "build_model",
    "build_discriminator", "model_info",
]