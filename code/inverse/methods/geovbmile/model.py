# -*- coding: utf-8 -*-
"""Geo-VBMILE 网络结构（训练与评估共用）。

变分贝叶斯混合专家：完全独立的专家 + 空间 FiLM，支持三阶段训练与温度退火。
这是唯一的网络文件——不再有独立的「移植副本」，上游代码已就地维护。

张量布局 ``(B, C, H, W)``：``H`` 深度、``W`` 道。输入 ``(B, 9, H, W)``
（6 角度道集 + 3 低频参数），forward 返回字典，其中 ``final_pred`` 是
``(B, 6, H, W)``（均值 3 + 对数方差 3）。

先验：``forward(..., prior=None)`` 用模型内置参数；从井数据拟合的 GMM 先验
由 ``preprocess/make_prior.py`` 产出，按约定传入即可。

窄窗口：编码器沿道轴下采样两次且用 3×3 卷积，宽度 < 13 会报错；
:class:`WidthSafeGeoVBMILE` 在入口补齐、出口裁回，对外尺寸保持。
"""

from __future__ import annotations

import math
import types
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

#: logσ² 的下界。上游配方的 -3 会把 σ 钉死在地板上：实测 83% 的像素恰好等于
#: exp(-3)/2 = 0.223（归一化），对 vp 即 206 m/s；而 clamp 在饱和区梯度为零，
#: 于是 σ 头从训练一开始就收不到"把 σ 压下去"的梯度——σ 实质是常数截断值而非学出来的。
#: 放开到 -8 后 σ 由似然决定：PIT-KS 0.26 -> 0.14、CRPS 70 -> 60（R² 在种子噪声内）。
#: 训练用课程（train.py 的 CLAMP_START -> CLAMP_END），评估直接用这个默认值。
VAR_CLAMP_MIN = -8.0

from .fullcov import (

# 本文件自用的常量与公共入口在末尾（见 build_model / model_info）

    build_chol,
    chol_apply,
    chol_columns,
    chol_diag,
    chol_trace_term,
    qform,
)



# ============================================================================
# 归一化工厂
# ============================================================================


class NormFactory2D:
    """归一化层工厂：batch / group / instance / layer / none。"""

    @staticmethod
    def create_norm(norm_type: str, channels: int, groups: int = 8) -> nn.Module:
        norm_type = norm_type.lower()
        if norm_type == "batch":
            return nn.BatchNorm2d(channels)
        if norm_type == "group":
            actual_groups = min(groups, channels)
            while channels % actual_groups != 0 and actual_groups > 1:
                actual_groups -= 1
            return nn.GroupNorm(actual_groups, channels)
        if norm_type == "instance":
            return nn.InstanceNorm2d(channels, affine=True)
        if norm_type == "layer":
            return nn.GroupNorm(1, channels)  # LayerNorm 等价于 GroupNorm(1)
        if norm_type == "none":
            return nn.Identity()
        raise ValueError(f"Unsupported norm type: {norm_type}")


# ============================================================================
# 注意力模块
# ============================================================================


def _manual_reflect_pad_axis(x: torch.Tensor, pad: int, dim: int) -> torch.Tensor:
    """用拷贝算子（``narrow`` / ``flip`` / ``cat``）对单轴做 reflect 填充。

    CUDA 的 ``reflection_pad2d_backward`` 没有确定性实现，严格模式下会被拒绝；
    这里用纯拷贝算子复现 ``F.pad(mode="reflect")``，数值逐位相同而反向确定。

    reflect 语义（边缘元素不重复）::

        输入 [a b c d]，pad=2  =>  [c b | a b c d | c b]

    ``pad`` 可以超过轴长（与 ``F.pad`` 一致），镜像重复
    ``(pad - 1) // (n - 1) + 1`` 次。
    """
    n = int(x.shape[dim])
    if pad <= 0:
        return x
    if n == 1 or pad >= n:
        # single-element axis / pad >= axis length: reflect is undefined (F.pad errors),
        # so fall back to replication; ``_pad_axes`` already routes this case to replicate.
        return torch.cat([x] * (2 * pad + 1), dim=dim)

    left = torch.flip(x.narrow(dim, 1, pad), dims=[dim])
    right = torch.flip(x.narrow(dim, n - 1 - pad, pad), dims=[dim])
    return torch.cat([left, x, right], dim=dim)


def _pad_axes(x: torch.Tensor, pad_h: int, pad_w: int, mode: str,
              manual_reflect: bool = False) -> torch.Tensor:
    """逐轴填充（``F.conv2d`` 不接 ``padding_mode``）。

    ``mode`` 与 ``nn.Conv2d.padding_mode`` 一致；某个轴不合法（``pad >=`` 该轴
    长度）时该轴退回 replicate，另一轴保持原模式。

    ``manual_reflect=True`` 时 reflect 走 :func:`_manual_reflect_pad_axis`，
    在 CUDA 上确定且数值与 ``F.pad(mode="reflect")`` 逐位相同。
    """

    def _pad1d(t: torch.Tensor, p: int, dim: int) -> torch.Tensor:
        n = int(t.shape[dim])
        m = mode if (mode != "reflect" or n > p) else "replicate"
        if m == "reflect" and manual_reflect and n > 1:
            return _manual_reflect_pad_axis(t, p, dim)
        return F.pad(t, (p, p, 0, 0) if dim == -1 else (0, 0, p, p),
                     mode="constant" if m == "zeros" else m)

    if pad_w > 0:
        x = _pad1d(x, pad_w, -1)
    if pad_h > 0:
        x = _pad1d(x, pad_h, -2)
    return x


def _manual_reflect_forward(self, x: torch.Tensor) -> torch.Tensor:
    """普通 ``nn.Conv2d`` 的手写 reflect 前向。

    由 :func:`_install_manual_reflect` 按实例绑定（不改类，别的实例不受影响）；
    数值与 ``F.conv2d(..., padding_mode="reflect")`` 相同。
    """
    ph, pw = self.padding if isinstance(self.padding, tuple) else (self.padding, self.padding)
    y = _pad_axes(x, ph, pw, self.padding_mode, manual_reflect=True)
    return F.conv2d(y, self.weight, self.bias, self.stride, 0, self.dilation, self.groups)


def _install_manual_reflect(module: nn.Module) -> int:
    """把 ``module`` 内所有 ``nn.Conv2d`` 的 reflect 填充换成拷贝算子。

    返回被替换的卷积层数。
    """
    n = 0
    for m in module.modules():
        if isinstance(m, nn.Conv2d) and m.padding_mode == "reflect":
            if isinstance(m, _AdaptiveConv2d):
                m.manual_reflect = True
            else:
                m.forward = types.MethodType(_manual_reflect_forward, m)
            n += 1
    return n


class _AdaptiveConv2d(nn.Conv2d):
    """尺寸自适应补边的 Conv2d（参数形状与键名同 nn.Conv2d）。

    ``aniso=False``（默认）：forward 与父类逐位一致。
    ``aniso=True``：逐轴检查原 padding 的合法性——
      * 输出尺寸 < 1（膨胀卷积落在窄窗上）→ 该轴 padding 提升为 dilation（k=3, s=1
        时尺寸保持不变）；
      * reflect 补边不合法（pad ≥ 该轴尺寸）→ 该轴退回 replicate。
    两项都不触发时走父类原路径，数值不变。

    ``manual_reflect=True``（确定性协议）：reflect 改走 ``_manual_reflect_pad_axis``，
    数值与 ``F.pad(mode="reflect")`` 逐位相同但 CUDA 上确定。
    """

    def __init__(self, *args, aniso: bool = False, manual_reflect: bool = False, **kwargs):
        super().__init__(*args, **kwargs)
        self.aniso = bool(aniso)
        self.manual_reflect = bool(manual_reflect)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.aniso and not self.manual_reflect:
            return super().forward(x)
        h, w = x.shape[-2:]
        (dh, dw) = self.dilation
        (kh, kw) = self.kernel_size
        (sh, sw) = self.stride
        ph, pw = self.padding
        if self.aniso:
            if (h + 2 * ph - dh * (kh - 1) - 1) // sh + 1 < 1:
                ph = dh * (kh - 1) // 2
            if (w + 2 * pw - dw * (kw - 1) - 1) // sw + 1 < 1:
                pw = dw * (kw - 1) // 2
        reflect_illegal = self.padding_mode == "reflect" and (h <= ph or w <= pw)
        if (ph == self.padding[0] and pw == self.padding[1]
                and not reflect_illegal and not (self.manual_reflect
                                                 and self.padding_mode == "reflect")):
            return super().forward(x)
        y = _pad_axes(x, ph, pw, self.padding_mode, manual_reflect=self.manual_reflect)
        return F.conv2d(y, self.weight, self.bias, self.stride, 0, self.dilation, self.groups)


class EncoderBlock2D(nn.Module):
    """下采样块：BasicBlock2D + stride-2 卷积。

    ``downsample_mode``：

    * ``"iso"``（默认）——两个轴都减半；
    * ``"aniso"``——逐轴判断：减半后会小于 ``min_down_size`` 的轴保持原宽
      （pad 1、stride 1）。深度轴（如 1200）总是减半，因此窄道窗口（如宽 5）
      不会塌掉；``"iso"`` 下最小可用宽度是 13。
    """

    def __init__(self, in_channels: int, out_channels: int, norm_type: str = "group",
                 downsample_mode: str = "iso", min_down_size: int = 3):
        super().__init__()
        if downsample_mode not in ("iso", "aniso"):
            raise ValueError(f"downsample_mode must be iso/aniso, got {downsample_mode!r}")
        self.downsample_mode = downsample_mode
        self.min_down_size = min_down_size
        self.conv_block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=0, bias=False, padding_mode="reflect"),
            NormFactory2D.create_norm(norm_type, out_channels),
            nn.GELU(),
        )
        self.downsample = nn.Conv2d(out_channels, out_channels, 3, stride=2, bias=False)

    def _axis_plan(self, n: int) -> tuple:
        """单轴 (padding, stride) 决策：减半后仍 ≥ ``min_down_size`` 才减半。

        减半链路 = conv_block(pad0, n→n-2) + downsample(stride2, →(n-5)//2+1)。
        """
        if n >= 5 and (n - 5) // 2 + 1 >= self.min_down_size:
            return 0, 2
        return 1, 1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.downsample_mode == "iso":
            return self.downsample(self.conv_block(x))
        h, w = x.shape[-2:]
        ph, sh = self._axis_plan(h)
        pw, sw = self._axis_plan(w)
        conv = self.conv_block[0]
        # deterministic protocol: this branch bypasses the module forward and calls
        # F.conv2d directly, so manual_reflect must be forwarded explicitly (otherwise
        # reflection_pad2d_backward_cuda is still hit)
        mr = bool(getattr(conv, "manual_reflect", False)) or (
            getattr(conv.forward, "__func__", None) is _manual_reflect_forward)
        y = _pad_axes(x, ph, pw, conv.padding_mode, manual_reflect=mr)
        y = F.conv2d(y, conv.weight, None, stride=1, padding=0)
        y = self.conv_block[1](y)
        y = self.conv_block[2](y)
        ds = self.downsample
        y = _pad_axes(y, ph, pw, ds.padding_mode)
        return F.conv2d(y, ds.weight, None, stride=(sh, sw), padding=0)


class UNetEncoder2D(nn.Module):
    """二维 U-Net 编码器，输出多尺度特征：

        skip1: (B, base*2, H/2, W/2)
        skip2: (B, base*4, H/4, W/4)
        global_feat: (B, base, H, W)

    ``downsample_mode="aniso"`` 时各轴下采样程度自适应（见 EncoderBlock2D）：
    深度轴照常 /2、/4，窄道轴（< min_down_size 可下采样阈值）保持原宽。
    """

    def __init__(self, in_channels: int, base_channels: int = 8, norm_type: str = "group",
                 downsample_mode: str = "iso", min_down_size: int = 3):
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Conv2d(in_channels, in_channels * 2, 3, padding=1,
                      bias=False, padding_mode="replicate"),
            NormFactory2D.create_norm(norm_type, in_channels * 2),
            nn.GELU(),
            nn.Conv2d(in_channels * 2, base_channels, 1, bias=False),
            NormFactory2D.create_norm(norm_type, base_channels),
            nn.GELU(),
        )
        self.enc1 = EncoderBlock2D(base_channels, base_channels * 2, norm_type,
                                   downsample_mode, min_down_size)
        self.enc2 = EncoderBlock2D(base_channels * 2, base_channels * 4, norm_type,
                                   downsample_mode, min_down_size)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        global_feat = self.input_proj(x)
        skip1 = self.enc1(global_feat)
        skip2 = self.enc2(skip1)
        return skip1, skip2, global_feat


# ============================================================================
# 变分分区层（门控网络，2D）
# ============================================================================


class VariationalPartitionLayer2D(nn.Module):
    """输出 q(z|x) 的 logits，并提供 KL(q(z) || p(z))。

    输入：低频模型 + 全局特征（拼接后通道数 = low_freq_channels + base_channels）。
    """

    def __init__(self, in_channels: int, num_experts: int = 3, norm_type: str = "group",
                 tau: float = 0.7, aniso: bool = False):
        super().__init__()
        self.num_experts = num_experts
        self.tau = tau  # 温度参数
        # aniso=True 时膨胀卷积在窄窗（宽 ≤ padding）上自动退回 replicate 补边；
        # aniso=False（默认）时与父类逐位一致。
        self.net = nn.Sequential(
            _AdaptiveConv2d(in_channels, num_experts, 3, padding=1, bias=False,
                            padding_mode="reflect", aniso=aniso),
            NormFactory2D.create_norm(norm_type, num_experts),
            nn.GELU(),
            _AdaptiveConv2d(num_experts, num_experts, 3, dilation=5, padding=5, bias=False,
                            padding_mode="reflect", aniso=aniso),
            NormFactory2D.create_norm(norm_type, num_experts),
            nn.GELU(),
            nn.Conv2d(num_experts, num_experts, 1, bias=False),
        )

    def forward(self, low_freq: torch.Tensor, global_feat: torch.Tensor,
                prior: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            low_freq: (B, C_low, H, W)
            global_feat: (B, C_global, H, W)
            prior: (B, K, H, W) 空间先验概率，可选
        Returns:
            logits: (B, K, H, W)
            kl_z: scalar
        """
        x = torch.cat([low_freq, global_feat], dim=1)
        logits = self.net(x) / self.tau
        probs = F.softmax(logits, dim=1)
        log_probs = F.log_softmax(logits, dim=1)

        if prior is not None:
            log_prior = torch.log(prior + 1e-12)
        else:
            log_prior = -math.log(self.num_experts) * torch.ones_like(log_probs)

        kl_per_pixel = (probs * (log_probs - log_prior)).sum(dim=1)
        kl_z = kl_per_pixel.mean()
        return logits, kl_z


# ============================================================================
# 专家解码器（2D，空间 FiLM 调制）
# ============================================================================


class SpatialFiLMGenerator(nn.Module):
    """空间 FiLM 参数生成器：根据门控概率生成 scale 和 shift。"""

    def __init__(self, out_channels: int, hidden_dim: int = 8,
                 kernel_size: int = 3, modulation_scale: float = 1.0):
        super().__init__()
        self.modulation_scale = modulation_scale
        padding = kernel_size // 2
        self.conv1 = nn.Conv2d(1, hidden_dim, kernel_size, padding=padding, bias=False,
                               padding_mode="reflect")
        self.norm = nn.GroupNorm(min(4, hidden_dim), hidden_dim)
        self.relu = nn.GELU()
        self.conv2 = nn.Conv2d(hidden_dim, out_channels * 2, 1)

    def forward(self, w_prob: torch.Tensor) -> torch.Tensor:
        """
        Args:
            w_prob: (B, 1, H, W) 门控概率
        Returns:
            (B, out_channels*2, H, W) 拼接的 scale 和 shift
        """
        x = self.conv1(w_prob)
        x = self.norm(x)
        x = self.relu(x)
        out = self.conv2(x)
        scale, shift = out.chunk(2, dim=1)
        scale = scale * self.modulation_scale
        return torch.cat([scale, shift], dim=1)


class FiLMBasicBlock2D(nn.Module):
    """带空间 FiLM 调制的双路径残差块，每个专家有独立的调制生成器。"""

    def __init__(self, in_channels: int, out_channels: int, dropout: float = 0.0,
                 norm_type: str = "group", dilation: int = 3, film_hidden_dim: int = 8,
                 film_kernel_size: int = 3, modulation_scale: float = 1.0):
        super().__init__()
        self.conv1x1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            NormFactory2D.create_norm(norm_type, out_channels),
        )
        self.conv3_dilated = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=dilation, dilation=dilation,
                      bias=False, padding_mode="replicate"),
            NormFactory2D.create_norm(norm_type, out_channels),
        )
        self.relu = nn.GELU()
        self.dropout = nn.Dropout(dropout)

        self.film_generator = SpatialFiLMGenerator(
            out_channels, film_hidden_dim, film_kernel_size, modulation_scale
        )

    def forward(self, x: torch.Tensor, w_prob: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, H, W)
            w_prob: (B, 1, H, W) 当前专家的门控概率
        Returns:
            (B, out_channels, H, W)
        """
        out = self.conv1x1(x) + self.conv3_dilated(x)
        film_params = self.film_generator(w_prob)
        scale, shift = film_params.chunk(2, dim=1)
        out = out * (1 + torch.tanh(scale)) + torch.tanh(shift)
        out = self.relu(out)
        out = self.dropout(out)
        return out


class ExpertDecoder2D(nn.Module):
    """完全独立的专家解码器（每专家一套权重，三参数解耦）。

    每个专家独立处理 skip1 / skip2 / global_feat，输出 6 通道：
    μ_vp, μ_vs, μ_ρ, logσ²_vp, logσ²_vs, logσ²_ρ。

    * ``skip2`` 先在原生分辨率上卷积再上采样——参数量与插值顺序无关，卷积算力
      减半（道轴仍在低分辨率时做卷积）；
    * ``final_convs`` / ``global_residual`` 用 ``padding = dilation`` 保持 ``(H, W)``；
    * 每专家一个 6 通道输出头（``[μ×3, logσ²×3]``）；
    * ``expert_dilations`` 是逐专家感受野（默认全为 7），只改 dilation，不改
      参数量与 state-dict 键集。
    """

    def __init__(self, skip_channels: List[int], num_experts: int, norm_type: str = "group",
                 prior_means: Optional[torch.Tensor] = None,
                 prior_logvars: Optional[torch.Tensor] = None,
                 film_hidden_dim: int = 8, film_kernel_size: int = 3,
                 modulation_scale: float = 0.5, aniso: bool = False,
                 expert_dilations: Optional[List[int]] = None,
                 full_covariance: bool = False,
                 var_clamp_min: float = VAR_CLAMP_MIN):
        super().__init__()
        self.num_experts = num_experts
        # 逐专家感受野（在 conv_fuses 构建循环读取之前完成校验）
        if expert_dilations is not None:
            if len(expert_dilations) != num_experts:
                raise ValueError(f"expert_dilations has {len(expert_dilations)} entries "
                                 f"!= num_experts {num_experts}")
            for d in expert_dilations:
                if int(d) < 1:
                    raise ValueError(f"expert_dilations entries must be >= 1, got {d!r}")
        self.expert_dilations = (None if expert_dilations is None
                                 else [int(d) for d in expert_dilations])
        self.aniso = bool(aniso)
        self.full_covariance = bool(full_covariance)
        #: logσ² 下界；训练期由 train.py 的课程动态改这个属性（不进 state_dict）
        self.var_clamp_min = float(var_clamp_min)
        c1, c2, c4 = skip_channels  # skip1, skip2, global

        # ---------- 全局残差分支（共享）----------
        # padding=dilation（dil=3 ⇒ pad=3）⇒ 输出保持 (H, W)；
        # aniso=True 时窄窗上自动退回 replicate 补边。
        self.global_residual = nn.Sequential(
            _AdaptiveConv2d(c4, c4, 3, dilation=3, padding=3, bias=False, aniso=aniso),
            NormFactory2D.create_norm(norm_type, c4),
            nn.GELU(),
            nn.Conv2d(c4, 6, 1, bias=True),  # 输出 6 通道，与专家输出格式一致
        )

        # ---------- 每个专家独立的组件 ----------
        self.skip2_convs = nn.ModuleList()
        self.final_convs = nn.ModuleList()
        self.conv_fuses = nn.ModuleList()
        # 每专家一个 6 通道输出头：[μ_vp, μ_vs, μ_ρ, logσ²_vp, logσ²_vs, logσ²_ρ]
        self.out_merged = nn.ModuleList()

        for k in range(num_experts):
            skip2_conv = nn.Sequential(
                _AdaptiveConv2d(c2, c2, 3, dilation=3, padding=3, bias=False,
                                padding_mode="replicate", aniso=aniso),
                NormFactory2D.create_norm(norm_type, c2),
                nn.GELU(),
            )
            self.skip2_convs.append(skip2_conv)

            final_conv = nn.Sequential(
                # padding=dilation=5 ⇒ 输出保持 (H,W)，无需插值回写；aniso 窄窗自动补边
                _AdaptiveConv2d(c1, c1, 3, dilation=5, padding=5, bias=False, aniso=aniso),
                NormFactory2D.create_norm(norm_type, c1),
                nn.GELU(),
            )
            self.final_convs.append(final_conv)

            conv_fuse = FiLMBasicBlock2D(
                in_channels=c2 + c1,
                out_channels=c1,
                norm_type=norm_type,
                # per-expert receptive field (default 7 for every expert)
                dilation=(self.expert_dilations[k] if self.expert_dilations else 7),
                film_hidden_dim=film_hidden_dim,
                film_kernel_size=film_kernel_size,
                modulation_scale=modulation_scale,
            )
            self.conv_fuses.append(conv_fuse)

            self.out_merged.append(nn.Sequential(
                nn.Conv2d(c1, c1, 3, padding=1, bias=False),
                NormFactory2D.create_norm(norm_type, c1),
                nn.GELU(),
                nn.Conv2d(c1, 6, 1, bias=True),
            ))

        # ---------- 先验初始化（6 通道头的 μ / logσ² bias）----------
        # 通道序：[μ_vp, μ_vs, μ_ρ, logσ²_vp, logσ²_vs, logσ²_ρ]
        if prior_means is not None and prior_logvars is not None:
            with torch.no_grad():
                for k in range(num_experts):
                    b = self.out_merged[k][-1].bias.data
                    b[0], b[1], b[2] = (prior_means[k, 0], prior_means[k, 1],
                                        prior_means[k, 2])
                    b[3], b[4], b[5] = (prior_logvars[k, 0], prior_logvars[k, 1],
                                        prior_logvars[k, 2])

        # 全协方差 off-diagonal 头（默认关闭 = 对角后验）。Σ = LLᵀ 的三个自由量
        # b1→L[1,0]、b2→L[2,0]、b3→L[2,1]。单独一个 3 通道头（不与 μ/σ 混在
        # 一个 9 通道卷积里：exp 量纲与原始量纲混在一个头里收敛差）。
        # zero-init（权重与偏置）⇒ 第 0 步前向与对角路径逐位相同。
        if self.full_covariance:
            self.off_heads = nn.ModuleList()
            for _ in range(num_experts):
                head = nn.Sequential(
                    nn.Conv2d(c1, c1, 3, padding=1, bias=False),
                    NormFactory2D.create_norm(norm_type, c1),
                    nn.GELU(),
                    nn.Conv2d(c1, 3, 1, bias=True),
                )
                with torch.no_grad():
                    head[-1].weight.zero_()
                    head[-1].bias.zero_()
                self.off_heads.append(head)
            # 与 μ/σ 的 global_residual 同源、但独立一条（zero-init）
            self.global_residual_off = nn.Conv2d(c4, 3, 1, bias=False)
            with torch.no_grad():
                self.global_residual_off.weight.zero_()

    def forward(self, features: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
                target_size: Tuple[int, int], z_soft: torch.Tensor) -> torch.Tensor:
        """
        Args:
            features: (skip1, skip2, global_feat) 每个形状 (B, C, H, W)
            target_size: (H_out, W_out) 最终输出的空间尺寸
            z_soft: (B, num_experts, H, W) 门控概率（软分配）
        Returns:
            expert_outputs: (B, num_experts, 6, H_out, W_out)
                6 通道依次为: μ_vp, μ_vs, μ_ρ, logσ²_vp, logσ²_vs, logσ²_ρ
        """
        skip1, skip2, global_feat = features

        # 全局残差（共享）：padding=dilation ⇒ 顶层分辨率下尺寸即 (H, W)
        global_out = self.global_residual(global_feat)

        expert_outputs = []
        for k in range(self.num_experts):
            w_prob = z_soft[:, k:k + 1]  # (B,1,H,W)
            w_prob_s1 = F.interpolate(w_prob, size=skip1.shape[-2:], mode="bilinear")

            # skip2：先在原生分辨率卷积，再上采样到 skip1 尺寸
            s2 = self.skip2_convs[k](skip2)
            up_skip2 = F.interpolate(s2, size=skip1.shape[-2:], mode="bilinear",
                                     align_corners=False)

            # 融合 skip1 和 up_skip2
            x = torch.cat([up_skip2, skip1], dim=1)  # (B, c2+c1, H, W)
            x = self.conv_fuses[k](x, w_prob_s1)

            # 上采样到最终目标尺寸；final_convs 保持尺寸
            x = F.interpolate(x, size=target_size, mode="bilinear", align_corners=False)
            x = self.final_convs[k](x)  # (B, c1, H_out, W_out)

            o = self.out_merged[k](x)   # (B,6,H_out,W_out)
            mu, logvar = o[:, :3], o[:, 3:]

            # 添加全局残差
            mu = mu + global_out[:, :3]
            logvar = logvar + global_out[:, 3:]
            logvar = logvar.clamp(min=self.var_clamp_min, max=3)

            out = torch.cat([mu, logvar], dim=1)
            if self.full_covariance:
                # off-diagonal 半支（zero-init ⇒ 初始恒等）。global_residual_off 与
                # μ/σ 的共享残差独立，避免 b 被 μ 的空间结构绑定。
                off = self.off_heads[k](x) + self.global_residual_off(global_feat)
                out = torch.cat([out, off], dim=1)
            expert_outputs.append(out)

        # 堆叠所有专家输出: (B, num_experts, 6|9, H, W)
        return torch.stack(expert_outputs, dim=1)


# ============================================================================
# 主模型：变分贝叶斯混合专家
# ============================================================================


def _cov_diagonal(cov: torch.Tensor) -> torch.Tensor:
    """取协方差的（先验）对角：full (K,D,D) -> (K,D)，diag (K,D) 原样返回。"""
    if cov.ndim == 3:
        return torch.diagonal(cov, dim1=-2, dim2=-1)
    return cov


def _tempered_gate(logits: torch.Tensor, temperature, prior=None):
    """按指定温度重算门控软权重与 KL(q(z|x)||p(z))。

    与 :class:`VariationalPartitionLayer2D` 的尾部（softmax + log_softmax 分开算、
    同一 KL 式）逐位一致，使 ``temperature == 1`` 时与分区层原生输出**逐位相同**；
    分区层本体不动（保 state-dict 与默认路径回归）。

    Args:
        logits: (B, K, ...) 分区层输出（2D 已含其自有 ``tau=0.7`` 缩放）。
        temperature: 退火温度（标量张量或 float），作用于 **z_soft** 而非仅 STE 梯度。
        prior: (B, K, ...) 可选先验空间分布。
    Returns:
        (probs, kl_z)：软门控 (B, K, ...) 与标量 KL。
    """
    scaled = logits / temperature
    probs = F.softmax(scaled, dim=1)
    log_probs = F.log_softmax(scaled, dim=1)

    if prior is not None:
        log_prior = torch.log(prior + 1e-12)
    else:
        log_prior = -math.log(logits.shape[1]) * torch.ones_like(log_probs)

    kl_per_pixel = (probs * (log_probs - log_prior)).sum(dim=1)
    return probs, kl_per_pixel.mean()


class GeoVBMILE(nn.Module):
    """变分贝叶斯混合专家网络：完全独立的专家 + 空间 FiLM。

    支持三阶段训练（``set_phase``）与温度退火（``set_temperature``）。

    参数
    ----
    seismic_channels : int
        角度道集数，默认 6。
    low_freq_channels : int
        低频模型通道数，默认 3（Vp / Vs / ρ）。
    base_channels : int
        编码器基础宽度。
    num_experts : int
        专家数 K。
    prior_means / prior_vars
        参数先验，注册为 buffer 并用于初始化输出偏置。``prior_vars`` 可为对角
        ``(K, 3)`` 或全协方差 ``(K, 3, 3)``，``KL(θ)`` 按 ``ndim`` 分支。
    encoder_downsample : {"iso", "aniso"}
        ``"iso"``（默认）两轴都减半；``"aniso"`` 让减半后会低于
        ``min_down_size`` 的轴保持原宽，窄道窗口才可用（``iso`` 下最小宽度 13）。
    z_temperature : bool
        ``True`` 时温度同时作用于门控软权重与 ``kl_z``。分区层自带 ``tau=0.7``，
        因此 2-D 的有效温度是 ``0.7·τ``；末端温度别低于 0.1，否则门控梯度区间
        过窄。
    prior_cov_shrinkage : float
        全协方差先验向球面目标收缩：``Σ ← (1−d)Σ + d·(tr(Σ)/D)I``。
    expert_dilations : list[int] | None
        逐专家融合层空洞率，如 ``[7, 15, 7]``；默认全为 7。不改参数量与
        state-dict 键集。
    variational_covariance : {"diag", "full"}
        ``"diag"`` 为 ``q(θ|z=k) = N(μ_k, diag(σ_k²))``，输出头 6 通道；
        ``"full"`` 增加三个非对角通道（``b1→L[1,0]``、``b2→L[2,0]``、
        ``b3→L[2,1]``）建模 ``Σ_k = L_k L_kᵀ``，非对角头零初始化，所以新建的
        ``"full"`` 与 ``"diag"`` 在第 0 步逐位相同。
    """

    def __init__(self,
                 seismic_channels: int = 6,
                 low_freq_channels: int = 3,
                 base_channels: int = 16,
                 norm_type: str = "group",
                 num_experts: int = 3,
                 initial_temperature: float = 1.0,
                 final_temperature: float = 0.1,
                 prior_means: Optional[torch.Tensor] = None,
                 prior_vars: Optional[torch.Tensor] = None,
                 film_hidden_dim: int = 8,
                 film_kernel_size: int = 3,
                 modulation_scale: float = 1.0,
                 encoder_downsample: str = "iso",
                 min_down_size: int = 3,
                 z_temperature: bool = False,
                 prior_cov_shrinkage: float = 0.0,
                 expert_dilations: Optional[List[int]] = None,
                 variational_covariance: str = "diag",
                 var_clamp_min: float = VAR_CLAMP_MIN):
        super().__init__()
        if variational_covariance not in ("diag", "full"):
            raise ValueError(
                f"variational_covariance 只能是 diag/full，收到 {variational_covariance!r}")
        if encoder_downsample not in ("iso", "aniso"):
            raise ValueError(f"encoder_downsample 只能是 iso/aniso，收到 {encoder_downsample!r}")
        if not 0.0 <= float(prior_cov_shrinkage) < 1.0:
            raise ValueError(
                f"prior_cov_shrinkage 需在 [0, 1)，收到 {prior_cov_shrinkage!r}")
        # 普通属性（非 buffer）：不进 state_dict
        self.z_temperature = bool(z_temperature)
        self.prior_cov_shrinkage = float(prior_cov_shrinkage)
        self.variational_covariance = str(variational_covariance)
        self.num_experts = num_experts
        self.initial_temperature = initial_temperature
        self.final_temperature = final_temperature
        self.low_freq_channels = low_freq_channels
        self.register_buffer("current_temperature", torch.tensor(initial_temperature))

        # 先验（注册为 buffer，供 KL(θ) 与输出偏置初始化使用）。
        # prior_vars 可为对角 (K, 3) 或全协方差 (K, 3, 3)；
        # KL(θ) 在前向里按 ndim 分支。
        if prior_means is not None:
            assert prior_vars is not None
            prior_means = torch.as_tensor(prior_means, dtype=torch.float32)
            prior_vars = torch.as_tensor(prior_vars, dtype=torch.float32)
            # 协方差收缩（opt-in，默认 0.0 = 逐位不变）：
            # 实测 GMM 全协方差先验在归一化空间近乎奇异（cond 最高 5804、λ_min 3e-4），
            # Σp⁻¹ 的最坏方向增益因此达 3220 → KL 被放大两个数量级（单位先验 KL≈1，
            # GMM 先验 KL≈900）。有限样本拟合出的全协方差本就过自信，标准做法是向
            # 「按维度均摊的球面目标」收缩：Σ ← (1−δ)Σ + δ·(tr(Σ)/d)·I。
            if self.prior_cov_shrinkage > 0.0 and prior_vars.ndim == 3:
                d_attr = prior_vars.shape[-1]
                eye = torch.eye(d_attr, dtype=prior_vars.dtype)
                scale = prior_vars.diagonal(dim1=-2, dim2=-1).mean(dim=-1)   # (K,) = tr/d
                prior_vars = ((1.0 - self.prior_cov_shrinkage) * prior_vars
                              + self.prior_cov_shrinkage * scale[:, None, None] * eye)
            self.register_buffer("prior_means", prior_means)          # (K, 3)
            self.register_buffer("prior_vars", prior_vars)            # (K, 3) 或 (K, 3, 3)
            prior_logvars = torch.log(
                torch.clamp(_cov_diagonal(prior_vars), min=1e-12)     # (K, 3)
            )
        else:
            self.register_buffer("prior_means", torch.zeros(num_experts, 3))
            self.register_buffer("prior_vars", torch.ones(num_experts, 3))
            prior_logvars = torch.zeros(num_experts, 3)

        # 编码器（输入：地震 + 低频）
        encoder_in = seismic_channels + low_freq_channels
        self.encoder = UNetEncoder2D(encoder_in, base_channels, norm_type,
                                     downsample_mode=encoder_downsample,
                                     min_down_size=min_down_size)
        self.skip_channels = [base_channels * 2, base_channels * 4, base_channels]

        # 分区层（2D 额外拼接 global 特征）
        partition_in = low_freq_channels + base_channels
        self.partition_layer = VariationalPartitionLayer2D(
            partition_in, num_experts, norm_type,
            aniso=(encoder_downsample == "aniso"),
        )

        # 专家解码器
        self.experts = ExpertDecoder2D(
            self.skip_channels, num_experts, norm_type,
            prior_means=prior_means, prior_logvars=prior_logvars,
            film_hidden_dim=film_hidden_dim, film_kernel_size=film_kernel_size,
            modulation_scale=modulation_scale,
            aniso=(encoder_downsample == "aniso"),
            expert_dilations=expert_dilations,
            full_covariance=(self.variational_covariance == "full"),
            var_clamp_min=float(var_clamp_min),
            )

        # 确定性协议：把 reflect 补边全部换成纯拷贝算子（数值与 F.pad 逐位相同）。
        self.n_manual_reflect_pads = _install_manual_reflect(self)

    # ---- 训练阶段与温度 ----
    def set_phase(self, phase: int) -> None:
        """设置训练阶段。

        1 —— 联合训练（全部可训练）；
        2 —— 冻结门控，只训编码器与解码器；
        3 —— 联合微调（全部可训练，门控解冻）。
        """
        if phase in (1, 3):
            self.train()
            for p in self.parameters():
                p.requires_grad = True
        elif phase == 2:
            self.encoder.train()
            self.experts.train()
            self.partition_layer.eval()
            for p in self.encoder.parameters():
                p.requires_grad = True
            for p in self.partition_layer.parameters():
                p.requires_grad = False
            for p in self.experts.parameters():
                p.requires_grad = True
        else:
            raise ValueError("phase must be 1, 2 or 3")

    def set_temperature(self, epoch: int, total_epochs: int) -> None:
        """余弦退火更新 Gumbel-Softmax 温度。"""
        if total_epochs <= 0:
            return
        cos_val = (1 + math.cos(math.pi * epoch / total_epochs)) / 2
        new_temp = (self.final_temperature
                    + (self.initial_temperature - self.final_temperature)
                    * cos_val)
        self.current_temperature.fill_(new_temp)

    def _prior_precision_and_logdet(self):
        """先验精度 ``Σ_p⁻¹`` 与 ``ln|Σ_p|``，形状 ``(K,3,3)`` / ``(K,)``。

        仅全协方差路径使用。先验是常量，按 ``prior_vars`` 的版本号缓存，避免每步
        求逆。
        """
        key = (id(self.prior_vars), int(getattr(self.prior_vars, "_version", 0)))
        cached = getattr(self, "_prior_prec_cache", None)
        if cached is not None and cached[0] == key:
            return cached[1], cached[2]
        if self.prior_vars.ndim == 3:
            # Same operators as the diagonal branch (inv + slogdet) so that
            # "full with b=0 == diag" can be verified at floating-point level. A 1e-6
            # jitter is added only if the prior is numerically singular -- never silently.
            cov = self.prior_vars
            prec = torch.linalg.inv(cov)
            _, logdet_p = torch.linalg.slogdet(cov)
            if not torch.isfinite(prec).all() or not torch.isfinite(logdet_p).all():
                eye = torch.eye(cov.shape[-1], dtype=cov.dtype, device=cov.device)
                cov = cov + 1e-6 * eye
                prec = torch.linalg.inv(cov)
                _, logdet_p = torch.linalg.slogdet(cov)
        else:
            var = self.prior_vars
            prec = torch.diag_embed(1.0 / var.clamp_min(1e-12))          # (K,3,3)
            logdet_p = torch.log(var.clamp_min(1e-12)).sum(dim=-1)        # (K,)
        self._prior_prec_cache = (key, prec, logdet_p)
        return prec, logdet_p

    # ---- 前向 ----
    def forward(self, seismic, low_freq_model=None, prior=None, num_samples=1) -> dict:
        """前向计算。剖面输入 `(B, A, H, W)`。

        Returns:
            dict 包含 final_pred / theta_sample / expert_mus / expert_logvars /
            z_soft / logits / kl_z，以及中间特征与 kl_theta_per_expert。
        """
        return self._forward_2d(seismic, low_freq_model, prior, num_samples)

    def _forward_2d(self, seismic, low_freq_model, prior, num_samples):
        B, _, H, W = seismic.shape
        if low_freq_model is None:
            low_freq_model = torch.zeros(B, self.low_freq_channels, H, W, device=seismic.device)

        # 编码
        features = self.encoder(torch.cat([seismic, low_freq_model], dim=1))
        skip1, skip2, global_feat = features

        # 门控
        logits, kl_z = self.partition_layer(low_freq_model, global_feat, prior=prior)
        if self.z_temperature:
            # 分区层自带 tau=0.7 → 有效温度 0.7·τ
            z_soft, kl_z = _tempered_gate(logits, self.current_temperature, prior)
        else:
            z_soft = F.softmax(logits, dim=1)

        # 专家解码
        expert_out = self.experts([skip1, skip2, global_feat], (H, W), z_soft)
        expert_mus = expert_out[:, :, :3]      # (B, K, 3, H, W)
        expert_logvars = expert_out[:, :, 3:6]  # (B, K, 3, H, W)
        expert_off = (expert_out[:, :, 6:] if self.variational_covariance == "full"
                      else None)  # (B, K, 3, H, W) 或 None
        full_cov = expert_off is not None

        # KL(θ) 计算
        var = torch.exp(expert_logvars)
        if full_cov:
            # full q 闭式；除以 D 与对角口径的 mean(dim=2) 尺度一致。
            cols = chol_columns(expert_logvars, expert_off)
            prec, logdet_p = self._prior_precision_and_logdet()          # (K,3,3), (K,)
            logdet_q = expert_logvars.sum(dim=2)                         # (B,K,H,W)
            tr_t = chol_trace_term(cols, prec)                          # (B,K,H,W)
            delta = expert_mus - self.prior_means[None, :, :, None, None]
            qf = qform(delta, prec)                                     # (B,K,H,W)
            d_attr = expert_mus.shape[2]
            kl_theta_per_expert = 0.5 * (
                tr_t + qf - d_attr - logdet_q + logdet_p[None, :, None, None]
            ) / d_attr  # (B, K, H, W)
            diag_var = chol_diag(expert_logvars, expert_off)            # (B,K,3,H,W)
        elif self.prior_vars.ndim == 3:
            # 全协方差先验；除以 D 与对角口径的
            # mean(dim=2) 尺度一致。
            cov_inv = torch.linalg.inv(self.prior_vars)                  # (K, 3, 3)
            _, logdet_p = torch.linalg.slogdet(self.prior_vars)          # (K,)
            d_attr = expert_mus.shape[2]
            tr_t = torch.einsum("bkdhw,kd->bkhw", var,
                                cov_inv.diagonal(dim1=-2, dim2=-1))
            delta = expert_mus - self.prior_means[None, :, :, None, None]
            qf = torch.einsum("bkdhw,kde,bkehw->bkhw", delta, cov_inv, delta)
            kl_theta_per_expert = 0.5 * (
                tr_t + qf - d_attr - expert_logvars.sum(dim=2)
                + logdet_p[None, :, None, None]
            ) / d_attr  # (B, K, H, W)
            diag_var = var
        else:
            prior_means_exp = self.prior_means[None, :, :, None, None]
            prior_vars_exp = self.prior_vars[None, :, :, None, None]
            kl_theta_per_expert = 0.5 * (
                var / prior_vars_exp
                + (expert_mus - prior_means_exp).pow(2) / prior_vars_exp
                - 1.0 - expert_logvars + torch.log(prior_vars_exp)
            ).mean(dim=2)  # (B, K, H, W)
            diag_var = var

        # 边际分布（diag(Σ_marg) 用 Σ_k 的对角；full 时含 b² 项）
        mu_marginal = (z_soft.unsqueeze(2) * expert_mus).sum(dim=1)  # (B, 3, H, W)
        second_moment = (z_soft.unsqueeze(2) * (diag_var + expert_mus ** 2)).sum(dim=1)
        var_marginal = second_moment - mu_marginal ** 2
        var_marginal = torch.clamp(var_marginal, min=1e-6)
        logvar_marginal = torch.log(var_marginal)
        final_pred = torch.cat([mu_marginal, logvar_marginal], dim=1)  # (B, 6, H, W)

        # 采样（Gumbel-Softmax 硬采样 + 重参数化）
        # 注意顺序：先重参数化噪声 `eps`、后 Gumbel 门控采样。这决定了两条 RNG 流
        # 的消耗顺序，是统一口径的固定约定。
        theta_sample = None
        if num_samples > 0:
            eps = torch.randn_like(expert_mus)
            if full_cov:
                # full：θ̃ = μ + Lε（全协方差路径唯一影响梯度的公式）
                theta_samples = expert_mus + chol_apply(
                    build_chol(expert_logvars, expert_off), eps)
            else:
                theta_samples = expert_mus + torch.exp(0.5 * expert_logvars) * eps
            z_hard = F.gumbel_softmax(logits, tau=self.current_temperature, hard=True, dim=1)
            theta_sample = (z_hard.unsqueeze(2) * theta_samples).sum(dim=1)  # (B, 3, H, W)

        out = {
            "final_pred": final_pred,
            "theta_sample": theta_sample,
            "expert_mus": expert_mus,
            "expert_logvars": expert_logvars,
            "z_soft": z_soft,
            "logits": logits,
            "kl_z": kl_z,
            "kl_theta_per_expert": kl_theta_per_expert,
            "skip1": skip1,
            "skip2": skip2,
            "global": global_feat,
        }
        if full_cov:
            out["expert_off"] = expert_off
            out["expert_diag_var"] = diag_var
            out["expert_tr_sigma"] = diag_var.sum(dim=2)                 # (B,K,H,W)
        return out


# 本地移植：不向 vbmile-open 的 MODELS 注册表登记，
# 由同目录 model.py 的 build_model 直接构造。

# ================================================================ 常量
IN_CHANNELS = 9         # 6 角度道集 + 3 低频参数
OUT_CHANNELS = 3        # vp / vs / rho
SEISMIC_CHANNELS = 6
LOW_FREQ_CHANNELS = 3
NUM_EXPERTS = 3
#: 编码器基础宽度。16 -> 24（2026-11-27，见 train.py 的配方说明与 geovb2/README.md）：
#: 3 种子均值 R² +0.0025。定义在此处使**训练与评估共用同一默认值**，否则评估端
#: 会按旧默认 16 重建网络，与权重形状不符。
BASE_CHANNELS = 24

# 编码器沿道轴下采样两次、卷积核 3，宽度小于 13 时卷积核会大于特征图。
MIN_WIDTH = 13

# forward 返回字典中本框架用到的键
OUTPUT_KEYS = ("final_pred", "expert_mus", "expert_logvars", "z_soft")


class WidthSafeGeoVBMILE(torch.nn.Module):
    """对窄窗口透明的包装：宽度不足时补齐、出口裁回。

    上游网络沿道轴下采样两次（每次减半）且用 3×3 卷积，宽度 < ``MIN_WIDTH``
    时卷积核会大于特征图而报错。评估协议用 15 道窗口本来够宽，但窄窗口
    （自检里的 `W=1`、`W=5`）会触发。这里在入口用 reflect 补到最小宽度、
    出口把张量裁回原宽，**对外表现为尺寸保持**，不需要声明偏离。
    """

    def __init__(self, inner: torch.nn.Module):
        super().__init__()
        self.inner = inner

    def forward(self, seismic, low_freq_model=None, **kwargs):
        # 两种调用约定都接受：评估器/训练器把 9 通道拆开传，基类 `fit`
        # 直接 `model(x)` 传合并的 9 通道。后者在此自动拆分。
        if low_freq_model is None and seismic.shape[1] == IN_CHANNELS:
            seismic, low_freq_model = (seismic[:, :SEISMIC_CHANNELS],
                                       seismic[:, SEISMIC_CHANNELS:])

        width = seismic.shape[-1]
        pad = max(MIN_WIDTH - width, 0)
        if pad:
            # 用索引钳位做复制填充：reflect 要求 pad < 输入宽度，
            # W=1 时无法使用；钳位对任意宽度都成立。
            left = pad // 2
            idx = torch.arange(-left, width + pad - left,
                               device=seismic.device).clamp_(0, width - 1)
            seismic = seismic[..., idx]
            if low_freq_model is not None:
                low_freq_model = low_freq_model[..., idx]
        out = self.inner(seismic, low_freq_model=low_freq_model, **kwargs)
        if pad:
            padded = seismic.shape[-1]
            out = {k: (v[..., :width]
                       if torch.is_tensor(v) and v.dim() >= 2
                       and v.shape[-1] == padded else v)
                   for k, v in out.items()}
        return out


def build_model(base_channels: int = BASE_CHANNELS,
                num_experts: int = NUM_EXPERTS,
                variational_covariance: str = "diag",
                **kwargs):
    """构建 Geo-VBMILE（仅剖面 2-D 变体）。

    Parameters
    ----------
    base_channels : int
        编码器基础宽度。
    num_experts : int
        专家数 K。
    variational_covariance : {"diag", "full"}
        专家后验的变分族。

    Returns
    -------
    nn.Module
        ``WidthSafeGeoVBMILE``，内部是 GeoVBMILE。
    """
    inner = GeoVBMILE(
        seismic_channels=SEISMIC_CHANNELS,
        low_freq_channels=LOW_FREQ_CHANNELS,
        base_channels=base_channels,
        num_experts=num_experts,
        variational_covariance=variational_covariance,
        **_drop_generic(kwargs),
    )
    return WidthSafeGeoVBMILE(inner)


def _drop_generic(kwargs: dict) -> dict:
    """丢掉框架层的通用键，避免与上游的参数名冲突。

    统一的运行器会传 ``in_channels`` / ``out_channels``；本网络的通道数由
    ``seismic_channels`` + ``low_freq_channels`` 决定，输出固定 6 通道
    （均值 3 + 对数方差 3），因此这两个键直接忽略。
    """
    return {k: v for k, v in kwargs.items()
            if k not in ("in_channels", "out_channels")}


def model_info() -> dict:
    """返回结构信息（不加载权重）。"""
    m = build_model()
    return {
        "name": "Geo-VBMILE",
        "in_channels": IN_CHANNELS,
        "out_channels": OUT_CHANNELS,
        "experts": NUM_EXPERTS,
        "params": sum(p.numel() for p in m.parameters()),
    }


__all__ = ["build_model", "model_info", "GeoVBMILE",
           "WidthSafeGeoVBMILE", "MIN_WIDTH", "BASE_CHANNELS",
           "IN_CHANNELS", "OUT_CHANNELS", "NUM_EXPERTS", "OUTPUT_KEYS"]