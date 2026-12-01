# TCN — 深度方向膨胀的二维卷积网络

外部基线方法。沿深度方向做空洞卷积、横向用 3 宽核提取局部连续性，把
「井稀疏、道密集」的横向上下文直接卷进特征。

**输入 `(N, 9, H, W)`，输出 `(N, 3, H, W)`，尺寸一致；参数量 1,256,333。**

## 网络结构

```text
输入 (N, 9, H, W)
  → 5 个 TemporalBlock，深度膨胀率 1,2,4,8,16；通道 10,30,60,90,120
  → GroupNorm(groups=1, channels=120)
  → 输出头：Conv(120→20, k=(1,3)) → ReLU → GN
            Conv(20→10,  k=(1,3)) → ReLU → GN
            Conv(10→3,   k=1)
输出 (N, 3, H, W)
```

`TemporalBlock` 是两层膨胀卷积加残差：

```text
out = ReLU( net(x) + x )
net = conv1 → ReLU → Dropout(0.4) → conv2 → ReLU → Dropout(0.4)
```

卷积配置：`Conv2d(n_in, n_out, kernel_size=(9,3), padding=(4·d, 1),
dilation=(d, 1))`，`d = 2^i`。两层都做权重归一化；通道数变化时残差支路用
1×1 卷积对齐。

### 为什么不做展平

把窗口展平成 `C·W` 个特征通道也能让横向信息进网，但第一层会变成
`C·W → c1`：**每个 (通道, 道号) 组合一套独立权重**，权重随窗口宽度线性
增长、在横向位置之间不共享、训练与推理的宽度必须完全一致。

改用二维卷积、只沿 `H` 加膨胀率，横向留 3 宽核：

- 权重在所有道之间共享，参数量与 `W` 无关；
- 任意窗口宽度都能跑（实测 `W = 1 / 5 / 15 / 31 / 1361`）；
- 横向感受野随层数累积：5 块 × 2 卷积 × 核半宽 1 = **±10 道**，覆盖
  radius=7 的 15 道窗口。

纵向长程依赖交给空洞卷积，局部横向连续性交给 3 宽核，两者正交。

## 引用与出处

网络结构改写自 Mustafa & AlRegib（SEG 2020）的公开实现，原实现为 MIT 许可
（Copyright 2021 Ahmad Mustafa）。本仓的改动与完整许可原文见仓库根
[`THIRD_PARTY.md`](../../../../THIRD_PARTY.md)。

> Ahmad Mustafa, Ghassan AlRegib. *Joint learning for seismic inversion: An acoustic
> impedance estimation case study.* SEG Technical Program Expanded Abstracts 2020,
> pp. 1686–1690. doi:10.1190/segam2020-3428378.1

### 与参考实现的一处差异

参考实现（Mustafa & AlRegib, SEG 2020）用 `width=7` 的窗口，输出头末端是
`Conv2d(·, ·, kernel_size=(1, 7), padding=0)`——用一个宽度**等于窗口宽**的
valid 卷积把 7 道压成 1 道，得到 1D 输出。

本实现保留同样的横向加权作用（卷积核学出来的），但输出头核宽固定为 3 +
padding，输出保持宽度，中心列由框架的滑窗拼接协议取。区别只在「横向加权
是否写死进权重形状」：参考实现改了 `width` 就得重训，这里可以直接改
`radius`。

### 长度天然保持

深度方向 `padding = (k-1)//2 · d`，单层输出 `L + 2·padding − d·(k−1) = L`；
横向 `padding = 1`、`dilation = 1`，同样保持。任意深度长度、任意宽度都
不需要裁切或补齐，这一点和 UNet-GRU 的「裁切对齐」不同。

### 感受野

第 `i` 块的深度膨胀率为 `2^i`，单块有效纵向感受野 `2·(k−1)·2^i = 16·2^i`。
五块串起来覆盖 `16·(2^5−1) = 496` 个采样，约为 Marmousi 1220 个深度采样
的 40%。

## 张量布局

遵循 `inverse/STANDARD.md` §1：`(N, C, H, W)`，`H` 深度、`W` 道号，
输入输出尺寸一致。无需偏离声明。

## 训练

| 项 | 值 |
|----|-----|
| 损失 | **Smooth L1，只在井位**：`SmoothL1(pred·mask, target·mask)`，`beta=0.1` |
| 优化器 | **AdamW**，lr **1e-3**，wd 1e-5 |
| 滑窗 | `slice`，radius 7（宽 15 道），`reflect` 填充 |
| 批量 | 2 |
| 轮数 | 1000 |
| 设备 | 有 GPU 就用 GPU |

Smooth L1 是全部确定性方法的统一损失（`STANDARD.md` §3.1）。

## 评估

与训练同几何：逐道滑窗、只取中心列、拼回整剖面（`STANDARD.md` §4）。
还原 `m_phys = y·std + mean`，不叠加低频。指标以 **R²** 为主，评估不得抽道。

## 使用

```bash
python -m inverse.methods.tcn.run_train                # 训练 1000 轮
python -m inverse.methods.tcn.run_train --eval-only    # 只评估
python -m inverse.methods.tcn.run_plot --stride 1      # 全道出图
```

## 输出

| 文件 | 内容 |
|------|------|
| `outputs/experiments/<exp>/weights/tcn.pth` | 权重（约 4.8 MB） |
| `outputs/experiments/<exp>/figures/tcn_sections.png` | 低频 / 真值 / 预测 / 残差 |
| `outputs/experiments/<exp>/figures/tcn_traces.png` | 单道对比曲线 |

## 实测

Marmousi2 `exp_s30`，12 条训练道、5 条验证道、1361 道测试，口径
`win15_center`，1000 轮（287 s，0.29 s/轮）：

| 参数 | R² | PCC | NRMSE | SSIM | RMSE |
|------|-----|-----|-------|------|------|
| vp | 0.9801 | 0.9901 | 0.1411 | 0.9102 | 130.48 |
| vs | 0.9781 | 0.9892 | 0.1479 | 0.8798 | 105.76 |
| rho | 0.9328 | 0.9665 | 0.2593 | 0.8873 | 0.04 |
| 低频基线 | 0.8952 / 0.8961 / 0.8454 | | 0.3238 / 0.3224 / 0.3932 | | |

### 三种横向处理方式的对照

| 结构 | vp | vs | rho | 参数量 |
|------|-----|-----|-----|--------|
| 纯逐道（`W` 折进批量，无横向） | 0.9738 | 0.9712 | 0.9067 | 4,156 |
| 展平（`C·W` 个特征通道） | 0.9684 | 0.9670 | 0.9239 | 7,936 |
| **直接卷积（本实现）** | **0.9801** | **0.9781** | **0.9328** | 1,256,333 |

展平比纯逐道还差（vp 降 0.005）——位置相关的输入权重在只有 12 条训练道时
泛化不起来。直接卷积把横向权重做成共享的卷积核，配合 GroupNorm，三个
参数全面提升。

与 UNet-GRU（218,319 参数）对比：vp 0.9801 vs 0.9802、vs 0.9781 vs 0.9793，
基本持平；rho 0.9328 vs 0.9513，仍差 0.019——U-Net 的多尺度 2D 特征对
密度更有利。

## 验证

形状自检（未随仓发布） 的 TCN 部分覆盖 11 条：

- 第一块输入通道 = 9（不展平）
- 5 个残差块，每块输出 `(H, W)` 均保持
- TCN 输出 120 通道，输出头 3 通道
- **输出与输入同尺寸**（不压成 1 列）
- `W = 15 / 5 / 1 / 31` 都能跑（权重与宽度无关）
- 改邻道会影响中心列输出（横向上下文生效）

## 文件

| 文件 | 内容 |
|------|------|
| `model.py` | 完整网络定义 |
| `evaluator.py` | 评估模式：网络 + 权重 |
| `train.py` | 训练模式：Smooth L1 + mask 监督 + AdamW |
| `run_train.py` | 训练与评估入口 |
| `run_plot.py` | 剖面与单道出图 |