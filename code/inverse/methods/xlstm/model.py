# -*- coding: utf-8 -*-
"""xLSTM-Unet 网络结构定义（训练与评估共用）。

只定义网络，不含损失函数或优化器。

结构
----
四层卷积编解码 + xLSTM 块。每个编码层的二维特征图按**深度方向**展开成序列
送入 xLSTM，横向并入批量：

```text
输入 (N, 9, H, W)
  → 补齐到 16 的倍数
  → enc1  ConvIN(9→32)   + xLSTMBlock   H
  → pool → enc2  ConvIN(32→64)  + xLSTMBlock   H/2
  → pool → enc3  ConvIN(64→128) + xLSTMBlock   H/4
  → pool → enc4  ConvIN(128→256)+ xLSTMBlock   H/8
  → pool → bottleneck ConvIN(256→512) + xLSTMBlock  H/16
  → dec1..dec4  上采样 + 跳跃 + ConvIN   256/128/64/32
  → 输出头 Conv(32→32,1) → FC → 三个分支堆叠
  → 裁回原尺寸
输出 (N, 3, H, W)
```

`xLSTMBlock` 按 mLSTM → sLSTM → mLSTM 堆叠：

- `sLSTM`：标量记忆，指数输入门 + sigmoid 遗忘门，log-space 稳定化，
  头内 memory mixing，按时间步循环
- `mLSTM`：矩阵记忆，协方差更新写成并行形式（log-space cumsum + 注意力式
  累加），无循环
- 两者前面都接一个 depthwise 因果卷积 + Swish

张量布局
--------
`(N, C, H, W)`：`H` 深度、`W` 道号。循环沿 `H`，横向并入批量（见
``STANDARD.md`` §1）。输入输出同尺寸。

补齐到 16 的倍数是 4 次 ``MaxPool2d(2)`` 的要求，出口裁回，对外不可见。
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

# ================================================================ 常量
IN_CHANNELS = 9          # 6 角度道集 + 3 低频参数
OUT_CHANNELS = 3         # vp / vs / rho

NUM_HEADS = 4            # xLSTM 头数
ENC_CHANNELS = (32, 64, 128, 256)   # 四级编码器
BRIDGE_CHANNELS = 512               # 瓶颈层
POOL_FACTOR = 2 ** len(ENC_CHANNELS)   # 4 次池化 → 16

#: mLSTM 因果累加的分块长度。只影响显存与速度，不改变数学结果：
#: 整条序列 t=1232 时一次算完要 t² 的权重矩阵，分块后是 t×chunk。
MLSTM_CHUNK = 256


# ================================================================ sLSTM
def _slstm_scan(z_tilde, i_tilde, f_tilde, o_tilde, R):
    """sLSTM 的时间步循环（独立成函数，便于 ``torch.jit.script``）。

    形状：``z/i/f/o`` 为 ``(N, heads, T, d_head)``，``R`` 为
    ``(4, heads, d_head, d_head)``（依次 z/i/f/o 的块对角递推矩阵），
    返回 ``(N, heads, T, d_head)``。

    循环是**启动开销主导**的：每步 ~20 个算子、张量却只有 (batch,head,d_head)
    这么大。写成独立函数后用 ``torch.jit.script`` 编译，TorchScript 会把
    每步的算子融合成更少的 kernel，前向约 2.5 倍、前向+反向约 1.45 倍，
    数值与逐算子写法逐位相同（实测差 0.0）。
    """
    batch, heads, steps, d_head = z_tilde.shape
    c = torch.zeros(batch, heads, d_head, device=z_tilde.device)
    nrm = torch.zeros(batch, heads, d_head, device=z_tilde.device)
    h = torch.zeros(batch, heads, d_head, device=z_tilde.device)
    m = torch.zeros(batch, heads, d_head, device=z_tilde.device)   # 稳定化因子

    outputs = []
    for step in range(steps):
        # memory mixing：四路激活一次算完，mix[:, k] 依次是 z/i/f/o
        mix = torch.einsum("khij,bhj->bkhi", R, h)
        z_t = z_tilde[:, :, step] + mix[:, 0]
        i_t = i_tilde[:, :, step] + mix[:, 1]
        f_t = f_tilde[:, :, step] + mix[:, 2]
        o_t = o_tilde[:, :, step] + mix[:, 3]

        z = torch.tanh(z_t)

        # log-space 稳定化：m_t = max(log σ(f_t) + m_{t-1}, i_t)
        log_f = F.logsigmoid(f_t)
        m_new = torch.maximum(log_f + m, i_t)
        i_stable = torch.exp(i_t - m_new)
        f_stable = torch.exp(log_f + m - m_new)

        c = f_stable * c + i_stable * z
        nrm = f_stable * nrm + i_stable
        h = torch.sigmoid(o_t) * (c * torch.rsqrt(torch.clamp(nrm, min=1e-6)))
        m = m_new
        outputs.append(h)

    return torch.stack(outputs, dim=2)


try:                                    # 编译失败就退回逐算子写法
    _slstm_scan_compiled = torch.jit.script(_slstm_scan)
except Exception:                       # pragma: no cover - 依赖 TorchScript 版本
    _slstm_scan_compiled = _slstm_scan


class sLSTM(nn.Module):
    """标量记忆 sLSTM，按时间步循环。输入 ``(N, T, D)``。"""

    def __init__(self, d_model: int, num_heads: int = NUM_HEADS,
                 conv_kernel: int = 4):
        super().__init__()
        if d_model % num_heads:
            raise ValueError(f"d_model={d_model} 须能被 num_heads={num_heads} 整除")
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_head = d_model // num_heads

        # depthwise 因果卷积（padding=kernel-1 后截断，只看过去）
        self.conv = nn.Conv1d(d_model, d_model, kernel_size=conv_kernel,
                              padding=conv_kernel - 1, groups=d_model)
        self.swish = nn.SiLU()

        self.W_z = nn.Linear(d_model, d_model, bias=True)
        self.W_i = nn.Linear(d_model, d_model, bias=True)
        self.W_f = nn.Linear(d_model, d_model, bias=True)
        self.W_o = nn.Linear(d_model, d_model, bias=True)
        # 头内 memory mixing：每个头一个块对角递推矩阵
        self.R_z = nn.Parameter(torch.zeros(num_heads, self.d_head, self.d_head))
        self.R_i = nn.Parameter(torch.zeros(num_heads, self.d_head, self.d_head))
        self.R_f = nn.Parameter(torch.zeros(num_heads, self.d_head, self.d_head))
        self.R_o = nn.Parameter(torch.zeros(num_heads, self.d_head, self.d_head))

        # 遗忘门偏置取正，使初始 sigmoid 接近 1，避免早期记忆被清零
        nn.init.uniform_(self.W_f.bias, 3.0, 6.0)

    def forward(self, x: torch.Tensor):
        n, t, d = x.shape

        xc = self.conv(x.transpose(1, 2))[:, :, :t].transpose(1, 2)
        x = x + self.swish(xc)

        def project(linear):
            return (linear(x).view(n, t, self.num_heads, self.d_head)
                    .permute(0, 2, 1, 3))

        # 四组递推矩阵在循环外堆叠一次，循环内用一次 einsum 算完四路混合。
        # 参数仍是 R_z / R_i / R_f / R_o 四个，权重键不变。
        R = torch.stack([self.R_z, self.R_i, self.R_f, self.R_o])

        h_seq = _slstm_scan_compiled(project(self.W_z), project(self.W_i),
                                     project(self.W_f), project(self.W_o), R)
        return h_seq.permute(0, 2, 1, 3).reshape(n, t, d)


# ================================================================ mLSTM
def _mlstm_chunk(q, k, v, cum, i_t, row_max, idx, j0, j1, acc_v, acc_t):
    """把 ``[j0, j1)`` 这一段因果权重累加进 ``(acc_v, acc_t)``，供分块调用。

    ``w_ij = (q_i·k_j)·exp(cum_i - cum_j + i_j - row_max_i)``，只保留 ``j ≤ i``。
    """
    log_w = (cum[:, :, None] - cum[:, None, j0:j1] + i_t[:, None, j0:j1]
             - row_max[:, :, None])
    keep = idx[:q.shape[1], None] >= idx[None, j0:j1]
    # 先掩掉未来步再取 exp，否则 exp(正数) 会溢出成 inf、乘零得 nan
    w = torch.exp(log_w.masked_fill(~keep, float("-inf")))
    w = w * torch.bmm(q, k[:, j0:j1].transpose(1, 2))
    return (acc_v + torch.bmm(w, v[:, j0:j1]),
            acc_t + w.sum(dim=-1, keepdim=True))


def _mlstm_memory(q, k, v, i_t, f_t, chunk: int = MLSTM_CHUNK):
    """矩阵记忆的因果累加，按 ``j`` 分块（``q,k,v``: ``(nh, t, d_head)``）。

    数学与「一次算整个 t×t 权重矩阵」逐项相同，只是把 ``j`` 方向切成若干块
    累加，显存从 ``O(t²)`` 降到 ``O(t·chunk)``。训练时每块再套
    ``checkpoint``，反向不保存权重中间量。

    行最大值（数值稳定化）用 ``cummax`` 一次求出，不需要构造 ``t×t`` 矩阵：
    ``max_{j≤i}(cum_i - cum_j + i_j) = cum_i + max_{j≤i}(i_j - cum_j)``。
    """
    nh, t, d_head = q.shape
    cum = torch.cumsum(F.logsigmoid(f_t), dim=1)
    row_max = cum + torch.cummax(i_t - cum, dim=1).values
    exp_neg = torch.exp(-row_max)
    idx = torch.arange(t, device=q.device)

    acc_v = q.new_zeros(nh, t, d_head)
    acc_t = q.new_zeros(nh, t, 1)

    # 训练时逐块 checkpoint：否则自动求导会把每块的权重都留着，
    # 显存又回到 O(t²)，分块就白做了。
    ckpt = torch.is_grad_enabled() and torch.is_grad_enabled()
    use_ckpt = ckpt and any(x.requires_grad for x in (q, k, v, i_t, f_t))
    for j0 in range(0, t, chunk):
        j1 = min(j0 + chunk, t)
        args = (q, k, v, cum, i_t, row_max, idx, j0, j1, acc_v, acc_t)
        if use_ckpt:
            acc_v, acc_t = checkpoint(_mlstm_chunk, *args, use_reentrant=False)
        else:
            acc_v, acc_t = _mlstm_chunk(*args)

    denom = torch.maximum(acc_t.abs(), exp_neg.unsqueeze(-1))
    return acc_v / denom


class mLSTMParallel(nn.Module):
    """矩阵记忆 mLSTM 的并行写法，无时间步循环。输入 ``(N, T, D)``。"""

    def __init__(self, d_model: int, num_heads: int = NUM_HEADS,
                 conv_kernel: int = 4, chunk: int = MLSTM_CHUNK):
        super().__init__()
        if d_model % num_heads:
            raise ValueError(f"d_model={d_model} 须能被 num_heads={num_heads} 整除")
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_head = d_model // num_heads
        self.chunk = chunk

        self.conv = nn.Conv1d(d_model, d_model, kernel_size=conv_kernel,
                              padding=conv_kernel - 1, groups=d_model)
        self.swish = nn.SiLU()

        self.W_q = nn.Linear(d_model, d_model, bias=True)
        self.W_k = nn.Linear(d_model, d_model, bias=True)
        self.W_v = nn.Linear(d_model, d_model, bias=True)
        self.W_i = nn.Linear(d_model, num_heads, bias=True)   # 每头一个标量
        self.W_f = nn.Linear(d_model, num_heads, bias=True)
        self.W_o = nn.Linear(d_model, d_model, bias=True)

        nn.init.uniform_(self.W_f.bias, 3.0, 6.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n, t, d = x.shape
        heads, d_head = self.num_heads, self.d_head

        xc = self.conv(x.transpose(1, 2))[:, :, :t].transpose(1, 2)
        x = x + self.swish(xc)

        def project(linear, width):
            return (linear(x).view(n, t, heads, width)
                    .permute(0, 2, 1, 3))

        # 合并批量与头，一次算完
        nh = n * heads
        q = project(self.W_q, d_head).reshape(nh, t, d_head) / (d_head ** 0.5)
        k = project(self.W_k, d_head).reshape(nh, t, d_head)
        v = project(self.W_v, d_head).reshape(nh, t, d_head)
        o_tilde = project(self.W_o, d_head).reshape(nh, t, d_head)
        i_t = self.W_i(x).permute(0, 2, 1).reshape(nh, t)
        f_t = self.W_f(x).permute(0, 2, 1).reshape(nh, t)

        h_tilde = _mlstm_memory(q, k, v, i_t, f_t, self.chunk)

        out = torch.sigmoid(o_tilde) * h_tilde
        return out.reshape(n, heads, t, d_head).permute(0, 2, 1, 3).reshape(n, t, d)


# ================================================================ xLSTM 块
class sLSTMBlock(nn.Module):
    """LayerNorm → sLSTM → GroupNorm → MLP，两段残差。"""

    def __init__(self, d_model: int, num_heads: int = NUM_HEADS):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.slstm = sLSTM(d_model, num_heads)
        self.gn = nn.GroupNorm(num_heads, d_model)
        d_ff = int(d_model * 4 / 3)
        self.ln2 = nn.LayerNorm(d_model)
        self.up = nn.Linear(d_model, d_ff)
        self.down = nn.Linear(d_ff, d_model)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.slstm(self.ln1(x))
        h = self.gn(h.transpose(1, 2)).transpose(1, 2)
        x = x + h
        return x + self.down(self.act(self.up(self.ln2(x))))


class mLSTMBlock(nn.Module):
    """LayerNorm → 上投影 → mLSTM → GroupNorm → 可学习 skip → 外部门控 → 下投影。"""

    def __init__(self, d_model: int, num_heads: int = NUM_HEADS):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        d_up = d_model * 2
        self.up = nn.Linear(d_model, d_up)
        self.up_gate = nn.Linear(d_model, d_up)
        self.mlstm = mLSTMParallel(d_up, num_heads)
        self.gn = nn.GroupNorm(num_heads, d_up)
        self.skip = nn.Linear(d_up, d_up)
        self.down = nn.Linear(d_up, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.ln1(x)
        h_up = self.up(h)
        gate = self.up_gate(h)
        h_seq = self.gn(self.mlstm(h_up).transpose(1, 2)).transpose(1, 2)
        h_seq = (h_seq + self.skip(h_up)) * torch.sigmoid(gate)
        return x + self.down(h_seq)


class xLSTMBlock(nn.Module):
    """mLSTM → sLSTM → mLSTM。"""

    def __init__(self, d_model: int, num_heads: int = NUM_HEADS):
        super().__init__()
        self.mlstm1 = mLSTMBlock(d_model, num_heads)
        self.slstm = sLSTMBlock(d_model, num_heads)
        self.mlstm2 = mLSTMBlock(d_model, num_heads)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlstm2(self.slstm(self.mlstm1(x)))


# ================================================================ 编解码
class ConvIN(nn.Module):
    """卷积 + 实例归一化 + SiLU。"""

    def __init__(self, in_ch: int, out_ch: int, kernel: int = 3):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel, padding=kernel // 2)
        self.norm = nn.InstanceNorm2d(out_ch, affine=True)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(self.conv(x)))


class EncoderLayer(nn.Module):
    """ConvIN + xLSTM。二维特征图以 ``H`` 为序列、``W`` 并入批量。"""

    def __init__(self, in_ch: int, out_ch: int, num_heads: int = NUM_HEADS):
        super().__init__()
        self.conv = ConvIN(in_ch, out_ch)
        self.xlstm = xLSTMBlock(out_ch, num_heads)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)                                    # (N, C, H, W)
        n, c, h, w = x.shape
        seq = x.permute(0, 3, 2, 1).reshape(n * w, h, c)    # (N·W, H, C)
        seq = self.xlstm(seq)
        return seq.reshape(n, w, h, c).permute(0, 3, 2, 1).contiguous()


class DecoderLayer(nn.Module):
    """上采样 + 跳跃拼接 + ConvIN。"""

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        self.conv = ConvIN(in_ch + skip_ch, out_ch)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:     # 奇尺寸兜底
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear",
                              align_corners=True)
        return self.conv(torch.cat([x, skip], dim=1))


# ================================================================ 顶层
class xLSTMUnet(nn.Module):
    """四层卷积编解码 + xLSTM 块的地震弹性参数反演网络。"""

    def __init__(self, in_channels: int = IN_CHANNELS,
                 out_channels: int = OUT_CHANNELS,
                 num_heads: int = NUM_HEADS):
        super().__init__()
        c1, c2, c3, c4 = ENC_CHANNELS
        self.enc1 = EncoderLayer(in_channels, c1, num_heads)
        self.enc2 = EncoderLayer(c1, c2, num_heads)
        self.enc3 = EncoderLayer(c2, c3, num_heads)
        self.enc4 = EncoderLayer(c3, c4, num_heads)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = EncoderLayer(c4, BRIDGE_CHANNELS, num_heads)

        self.dec1 = DecoderLayer(BRIDGE_CHANNELS, c4, c4)
        self.dec2 = DecoderLayer(c4, c3, c3)
        self.dec3 = DecoderLayer(c3, c2, c2)
        self.dec4 = DecoderLayer(c2, c1, c1)

        self.head_conv = nn.Conv2d(c1, c1, 1)
        self.head_fc = nn.Linear(c1, c1)
        self.fc_vp = nn.Linear(c1, 1)
        self.fc_vs = nn.Linear(c1, 1)
        self.fc_rho = nn.Linear(c1, 1)
        self.out_channels = out_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``(N, C, H, W)`` → ``(N, out_channels, H, W)``。"""
        n, c, h, w = x.shape
        # 四次 MaxPool2d(2) 要求两个空间维都能被 16 整除；出口裁回原尺寸
        h_pad = -(-h // POOL_FACTOR) * POOL_FACTOR
        w_pad = -(-w // POOL_FACTOR) * POOL_FACTOR
        if (h_pad, w_pad) != (h, w):
            x = F.pad(x, (0, w_pad - w, 0, h_pad - h))

        s1 = self.enc1(x)
        s2 = self.enc2(self.pool(s1))
        s3 = self.enc3(self.pool(s2))
        s4 = self.enc4(self.pool(s3))
        bottom = self.bottleneck(self.pool(s4))

        d1 = self.dec1(bottom, s4)
        d2 = self.dec2(d1, s3)
        d3 = self.dec3(d2, s2)
        d4 = self.dec4(d3, s1)

        feat = self.head_fc(self.head_conv(d4).permute(0, 2, 3, 1))
        params = [self.fc_vp(feat), self.fc_vs(feat), self.fc_rho(feat)]
        out = torch.cat([p.squeeze(-1).unsqueeze(1) for p in params], dim=1)
        return out[:, :self.out_channels, :h, :w]


# ================================================================ 接口
def build_model(in_channels: int = IN_CHANNELS,
                out_channels: int = OUT_CHANNELS, **kwargs) -> nn.Module:
    """构建 xLSTM-Unet。``kwargs`` 中的未知键被忽略。"""
    return xLSTMUnet(in_channels=in_channels, out_channels=out_channels,
                     num_heads=int(kwargs.get("num_heads", NUM_HEADS)))


def model_info() -> dict:
    """返回结构信息（不加载权重）。"""
    m = build_model()
    return {
        "name": "xLSTM",
        "in_channels": IN_CHANNELS,
        "out_channels": OUT_CHANNELS,
        "params": sum(p.numel() for p in m.parameters()),
    }


__all__ = [
    "IN_CHANNELS", "OUT_CHANNELS", "NUM_HEADS", "ENC_CHANNELS",
    "BRIDGE_CHANNELS", "POOL_FACTOR", "sLSTM", "mLSTMParallel",
    "sLSTMBlock", "mLSTMBlock", "xLSTMBlock", "ConvIN", "EncoderLayer",
    "DecoderLayer", "xLSTMUnet", "build_model", "model_info",
]