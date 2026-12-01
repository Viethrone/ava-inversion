# UNet-GRU — U-Net 级联门控循环单元

外部基线方法。U-Net 提取横向空间特征，GRU 建模垂向长程依赖。

**输入 `(N, 9, H, W)`，输出 `(N, 3, H, W)`，尺寸一致；参数量 218,319。**

## 引用与出处

本人既往工作：

> Fu Z., Li Y. *GRU-Unet for pre-stack three-parameter inversion.* SEG Near-Surface
> Geophysical Exploration and Geo-Disaster Prevention Technology Workshop, Chengdu,
> China, 4–6 July 2025.（扩展摘要）

出处汇总见仓库根 [`THIRD_PARTY.md`](../../../../THIRD_PARTY.md)。

## 网络结构

```text
输入 (N, 9, H, W)
  → input       Conv(9→8, k=1) + BN + ReLU
  → encoder1    BasicBlock + CBAM → skip1，再下采样(k=4,s=2,p=2)
  → encoder2    同上               → skip2，再下采样
  → bottleneck  GRU(32→64) + BasicBlock(64→64)
  → decoder2    ConvTranspose(64→32) + GRU(skip2) 拼接 + BasicBlock + CBAM
  → decoder1    同上
  → head        GRU(16→32) + Conv(32→3, k=1)
输出 (N, 3, H, W)
```

### 模块

| 模块 | 配置 |
|------|------|
| `BasicBlock` | `conv1(k=1)` 与 `conv3(k=3, padding=5, dilation=5)` 并联后直接相加。无可学习权重。`padding=5, dilation=5` 保证尺寸不变（等效 11×11 感受野） |
| `CBAM` | 通道注意力两层 1×1 卷积不带偏置；空间注意力 `Conv(2→1, k=3, padding=10, dilation=10)`；带残差 |
| `EncoderBlock` | BasicBlock → CBAM → 分两路：`skip`（原分辨率）与 `down`（降采样） |
| `Bottleneck` | GRU 把通道升到 64，再过同宽 BasicBlock；这一级没有注意力 |
| `DecoderBlock` | `ConvTranspose` 上采样 → 尺寸对齐 → 与 `GRU(skip)` 拼接 → BasicBlock → CBAM |
| `OutputHead` | 双向 GRU → `Conv(k=1)` |

解码器的 GRU 作用在**跳跃连接**上，不是上采样后的特征上；拼接的是
`[up, gru(skip)]`。这一点容易看错。

### 跳跃连接的位置

`EncoderBlock` 把 `BasicBlock + CBAM` 的结果另存为跳跃连接，下采样只走主路。
若跳跃连接取下采样**之后**的特征，它会与解码器输入同分辨率，那一级的上采样
会被压回原尺寸而失效，最终输出只有输入的一半。按现在的接法，两级解码器各
翻一倍，正好抵消两级编码的下采样：

```
H 1220 → 611 → 306 → 上采 612 → 对齐 611 → 上采 1222 → 对齐 1220
W 1361 → 681 → 341 → 上采 682 → 对齐 681 → 上采 1362 → 对齐 1361
```

### 尺寸对齐

下采样 `⌊L/2⌋+1` 与上采样 `2L` 不严格互逆（`1220 → 611 → 1222`），上采样后
与跳跃连接差 1~2 个采样。用裁切 / 补齐精确对齐，不做重采样，避免边界被插值
抹平。

## 张量布局

遵循 `inverse/STANDARD.md` §1：`(N, C, H, W)`，`H` 深度、`W` 道号。

**GRU 沿 `H` 递推**，每条道一条独立序列，道间不共享状态：

```text
(N, C, H, W)
    ↓ permute(0, 3, 2, 1) → reshape(-1, H, C)
(N·W, H, C)                  最后一维是 C，H 才是序列维
    ↓ nn.GRU(batch_first=True)
(N·W, H, 2H')
```

实测（单层单向 GRU，`N=1, W=5, H=20`）：只扰动「道 0、深度 6」，道 0 有
**14** 个采样点变化（正是 `H=6…19`），其余 4 道变化 **0.0**。

## 训练

| 项 | 值 |
|----|-----|
| 损失 | **Smooth L1，只在井位**：`SmoothL1(pred*mask, target*mask)`，`beta=0.1` |
| 优化器 | **AdamW**，lr **1e-3**，wd 1e-5 |
| 滑窗 | `slice`，radius 7（宽 15 道），`reflect` 填充 |
| 批量 | 2 |
| 轮数 | 1000 |
| 设备 | 有 GPU 就用 GPU |

井间不参与损失——网络靠横向感受野把井位学到的映射插值到井间。

优化器参数写在本方法目录的 `train.py` 常量里（`LR` / `WEIGHT_DECAY` /
`OPTIMIZER`），不引用 `dl_defaults`，这样调基线超参不会牵动其他方法。

## 评估

训练用什么几何，评估就用什么几何：逐道滑窗、只取中心列、拼回整剖面
（`STANDARD.md` §4）。整剖面一次前向会改变各层看到的空间上下文，与训练
口径不可比。

| 步 | 做法 |
|----|------|
| 1 | 每条测试道以其为中心取宽 15 的窗口，边界 `reflect` |
| 2 | 每窗一次前向，**只取中心列** |
| 3 | 按道号铺回，拼成 `(3, H, W)` |
| 4 | 还原 `m_phys = y·std + mean`（不叠加低频） |

指标以 **R²** 为主（`STANDARD.md` §6）。评估**不得抽道**：窗口是连续
`2r+1` 道，抽道会让"相邻道"物理上相隔 `stride·dx`。实测 `stride=1` 时
R²=0.970，`stride=60` 掉到 0.857。

## 使用

```bash
# 训练（默认 1000 轮）
python -m inverse.methods.unet_gru.run_train

# 只评估已有权重
python -m inverse.methods.unet_gru.run_train --eval-only

# 出图（stride=1 为全道，体积大；指标始终在完整测试集上算）
python -m inverse.methods.unet_gru.run_plot --stride 1
```

## 输出

| 文件 | 内容 |
|------|------|
| `outputs/experiments/<exp>/weights/unet_gru.pth` | 权重（904 KB） |
| `outputs/experiments/<exp>/figures/unet_gru_sections.png` | 低频 / 真值 / 预测 / 残差 四列 |
| `outputs/experiments/<exp>/figures/unet_gru_traces.png` | 单道对比曲线 |

## 验证

形状自检（未随仓发布） 用 forward hook 记录每一层的输入输出，
期望值由通道数与取整规则独立推导。四组尺寸、14 条结构性不变量全部通过，
其中包含「GRU 序列维 = H」与「decoder2 输出 ≠ bottleneck 输出（证明真的
翻了一倍）」两条专项断言。

## 实测

Marmousi2 `exp_s30`，12 条训练道、5 条验证道、1361 道测试，口径 `win15_center`：

| 参数 | R² | PCC | NRMSE | SSIM | RMSE |
|------|-----|-----|-------|------|------|
| vp | 0.9802 | 0.9901 | 0.1406 | 0.9095 | 130.08 |
| vs | 0.9793 | 0.9896 | 0.1438 | 0.8871 | 102.84 |
| rho | 0.9513 | 0.9757 | 0.2207 | 0.8996 | 0.04 |
| 低频基线 | 0.8952 / 0.8961 / 0.8454 | | 0.3238 / 0.3224 / 0.3932 | | |

收敛情况：150 轮时 R² 约 0.97 / 0.967 / 0.929，尚未收敛；600 轮后进入平台。
损失用 Smooth L1（全部确定性方法的统一口径）时比 MSE 略好，vp/vs 各提升约
0.0025，rho 基本持平。

井间（排除 12 条训练道）R² 与整体相差 0.0001~0.0003，说明不是背训练道。

## 文件

| 文件 | 内容 |
|------|------|
| `model.py` | 完整网络定义 |
| `evaluator.py` | 评估模式：网络 + 权重 |
| `train.py` | 训练模式：MSE + mask 监督 + AdamW |
| `run_train.py` | 训练与评估入口 |
| `run_plot.py` | 剖面与单道出图 |