# xLSTM-Unet — 卷积编解码 + 扩展长短期记忆

外部基线方法。四层二维卷积编解码提取空间特征，每个编码层接一个 xLSTM 块
沿**深度方向**建模长程依赖；xLSTM 块由 mLSTM 与 sLSTM 交替组成。

**输入 `(N, 9, H, W)`，输出 `(N, 3, H, W)`，尺寸一致；参数量 24,870,075。**

## 引用与出处

按 *A pre-stack elastic parameter seismic inversion method based on xLSTM-Unet* 复现；
xLSTM 单元算法出自 Beck et al., NeurIPS 2024。本实现为自行编写，未使用 xLSTM 官方
（AGPL-3.0）代码。出处与许可汇总见仓库根 [`THIRD_PARTY.md`](../../../../THIRD_PARTY.md)。

## 网络结构

```text
输入 (N, 9, H, W)
  → 补齐到 16 的倍数
  → enc1    ConvIN(9→32)    + xLSTMBlock          H
  → pool → enc2    ConvIN(32→64)   + xLSTMBlock    H/2
  → pool → enc3    ConvIN(64→128)  + xLSTMBlock    H/4
  → pool → enc4    ConvIN(128→256) + xLSTMBlock    H/8
  → pool → bottleneck ConvIN(256→512) + xLSTMBlock H/16
  → dec1..dec4   上采样 + 跳跃拼接 + ConvIN（256/128/64/32）
  → 输出头 Conv(32→32,1) → FC → 三个分支
  → 裁回原尺寸
输出 (N, 3, H, W)
```

### xLSTM 块

`xLSTMBlock = mLSTM → sLSTM → mLSTM`，两个组件都先接一个 depthwise 因果卷积
（核长 4，只看过去）+ Swish：

| 组件 | 记忆 | 门控 | 实现 |
|------|------|------|------|
| `sLSTM` | 标量 | 指数输入门 + sigmoid 遗忘门 | 按时间步循环，头内 memory mixing，log-space 稳定化 |
| `mLSTM` | 矩阵 | 每头标量 i/f，向量输出门 | 协方差更新写成并行形式（log-space cumsum + 注意力式累加），无循环 |

`sLSTMBlock` 取 post up-projection（先循环再上投影），`mLSTMBlock` 取 pre
up-projection（先上投影再算，投影维度加倍）。

### 循环沿深度

`EncoderLayer` 把二维特征图展开成序列时**以 `H` 为序列轴、`W` 并入批量**：

```python
seq = x.permute(0, 3, 2, 1).reshape(n * w, h, c)   # (N·W, H, C)
```

`STANDARD.md` §1 要求建模垂向依赖的算子沿 `H`，与 UNet-GRU 的 GRU 一致。
参考实现把 `W` 当序列轴、`H` 并入批量——那是横向递推，本实现未沿用。

### 尺寸保持

四次 `MaxPool2d(2)` 要求两个空间维都能被 16 整除。网络在入口把 `H`、`W`
补到 16 的倍数、出口裁回原尺寸，因此**对外表现为尺寸保持**，`W = 1` 也能跑，
不需要偏离声明。

## 张量布局

遵循 `inverse/STANDARD.md` §1：`(N, C, H, W)`，`H` 深度、`W` 道号，
输入输出尺寸一致。

## 训练

| 项 | 值 |
|----|-----|
| 损失 | **Smooth L1，只在井位**：`SmoothL1(pred·mask, target·mask)`，`beta=0.1` |
| 优化器 | **AdamW**，lr **1e-3**，wd 1e-5 |
| 滑窗 | `slice`，radius 7（宽 15 道），`reflect` 填充 |
| 批量 | 2 |
| 设备 | 有 GPU 就用 GPU |

### 耗时

本方法比同尺寸的网络慢一个量级以上，原因在第 1 级编码器：序列模型作用在
**全深度**（1220 个采样）上，而 sLSTM 是逐步 Python 循环。实测（RTX 4060 Ti，
`H=1220, W=15`）。

优化前的单窗口前向分段（留作对照）：

| 段 | 序列长度 | 耗时 |
|----|---------|------|
| enc1 | 1232 | 874 ms |
| enc2 | 616 | 376 ms |
| enc3 | 308 | 182 ms |
| enc4 | 154 | 117 ms |
| bottleneck | 77 | 52 ms |
| decoder × 4 | — | 1.7 ms |
| **整网** | | **1570 ms** |

编码器占 102%（解码器几乎免费），其中 sLSTM 五级合计约 1350 ms ≈ 整网的 86%。

**瓶颈是每步的启动开销，不是计算量**：sLSTM 每步约 600 µs 且与序列长度、
批量都无关——`T=16` 与 `T=1232` 每步同价，`n=8` 与 `n=240` 整段只差
907 vs 934 ms。所以优化方向是减少每步的 kernel 数，而不是加快单步计算。

已做的优化（数学等价，权重键不变）：

| 改动 | 效果 |
|------|------|
| 四路 memory mixing 合并成一次 `einsum` | 每步少 3 次 kernel 启动 |
| `log(sigmoid)` → `F.logsigmoid` | 少一次加法与一次 log |
| `1/sqrt` → `rsqrt` | 少一次除法 |
| **把循环抽成独立函数后用 `torch.jit.script` 编译** | TorchScript 把每步 ~20 个算子融合成更少的 kernel |

`torch.jit.script` 这条是最大的一步。此前结论「无法 script」是**误判**：
受阻的是整个 `nn.Module`（含 `nn.Linear`），而循环本身写成纯张量函数
`_slstm_scan(z_t, i_t, f_t, o_t, R)` 就能编译，前向 **2.5×**、前向+反向
**1.45×**，输出与逐算子写法**逐位相同**（实测差 0.0）。脚本化失败时自动
退回逐算子实现，行为不变。

累计效果（相对未优化）：

| 项 | 优化前 | 现在 | 加速 |
|----|-------|------|------|
| 单窗口前向 | 1570 ms | **431 ms** | 3.6× |
| 批 4 前向 | 339 ms/窗口 | **163 ms/窗口** | 2.1× |
| 训练步（批量 2） | 4790 ms（2395 ms/样本） | **3269 ms（1634 ms/样本）** | 1.46× |
| 全剖面评估（1361 道） | 641 s（无图） | **110 s**（有图） | 5.8× |

数值等价性实测最大差 1.07e-06（合并 einsum）与 0.0（脚本化）。
实测脚本见 `code/tests/bench/bench_xlstm_slstm.py`。

### 评估阶段的 CUDA Graph

`sLSTM` 循环的成本几乎全是启动开销，所以把整段前向捕获成一张图后重放，
收益最大。仅用于**评估**（图不支持反向）。

`evaluator.py` 里的做法：按 `(N, C, H, W)` 各捕获一份图并缓存，每次调用把
数据拷进静态缓冲区再重放，输出克隆一份带出（否则下次重放会覆盖）。捕获前
先预热 3 次，捕获后自检重放结果与逐次前向一致；任一环节失败就永久退回逐次
前向，行为不变。可用 `cfg={"cuda_graph": False}` 关闭。

实测（`exp_s30`，`radius=7`）：

| 项 | 逐次前向 | CUDA Graph | 加速 |
|----|---------|-----------|------|
| 40 道 | 337 ms/道 | **111 ms/道** | 3.0× |
| 全剖面 1361 道 | 641 s | **205 s** | 3.1× |

两种路径的输出**逐位相同**（最大差 0.00e+00），指标不变。接入 TorchScript
之后全剖面进一步降到 **110 s**（窗口批仍是 4，捕获两张图）。

### 训练还能怎么快（都已实测，按需选用）

| 方案 | 实测 | 结论 |
|------|------|------|
| 加大批量 | 批量 4 → 1366 ms/样本、批量 8 → 1036 ms/样本、批量 16 → 1024 ms/样本（批量 2 为 2395） | 1.75×–2.3×，但每轮更新次数变少，会改变训练动态。**不设默认**，需要时用 `--batch 4`/`--batch 8`（显存 3.5/6.4 GB） |
| 分块计算 mLSTM 因果矩阵 | 显存 0.93 → 0.51 GB（chunk=64），耗时 +8% | 整网峰值没降（瓶颈不在这个 t×t 矩阵），已回退，不值得 |
| `make_graphed_callables`（训练用图） | 前向 16.8×，但前向+反向仅 1.12× | 反向没被有效重放，不采用 |
| 继续压循环里的算子数（门预叠 + `addcmul`） | 单独测 `_slstm_scan`：前向 224 → 180 ms、前向+反向 1.25× | **整网反而略慢**（批 1 472 → 556 ms）。门从 (N,H,T,d) 叠成 (T,N,4,H,d) 要一次 `contiguous` 拷贝，抵掉了省下的算子，而且 TorchScript 对切片门的融合更差。已回退 |

因此默认轮数是 50，完整训练需要显式给 `--epochs`；现有权重只训练了约
30 轮（见下方实测）。

## 评估

与训练同几何：逐道滑窗、只取中心列、拼回整剖面（`STANDARD.md` §4）。
还原 `m_phys = y·std + mean`，不叠加低频。指标以 **R²** 为主，评估不得抽道。

## 使用

```bash
python -m inverse.methods.xlstm.run_train --epochs 50    # 默认 50 轮
python -m inverse.methods.xlstm.run_train --eval-only    # 只评估
python -m inverse.methods.xlstm.run_plot --stride 1      # 全道出图
```

## 输出

| 文件 | 内容 |
|------|------|
| `outputs/experiments/<exp>/weights/xlstm.pth` | 权重（约 95 MB） |
| `outputs/experiments/<exp>/figures/xlstm_sections.png` | 低频 / 真值 / 预测 / 残差 |
| `outputs/experiments/<exp>/figures/xlstm_traces.png` | 单道对比曲线 |

## 实测

Marmousi2 `exp_s30`，12 条训练道、5 条验证道、1361 道测试，口径
`win15_center`。

**当前权重只训练了约 30 轮，远未收敛**（计划的 50 轮被时间预算截断）。指标
全部低于低频基线，说明网络还在学低频趋势，尚未拟合细节：

| 参数 | R² | PCC | NRMSE | SSIM | RMSE |
|------|-----|-----|-------|------|------|
| vp | 0.8947 | 0.9467 | 0.3244 | 0.7711 | 300.09 |
| vs | 0.8919 | 0.9449 | 0.3287 | 0.7204 | 235.05 |
| rho | 0.7951 | 0.8936 | 0.4526 | 0.7960 | 0.08 |
| 低频基线 | **0.8952 / 0.8961 / 0.8454** | | 0.3238 / 0.3224 / 0.3932 | | |

对照其他方法同样轮数下的表现（都训到收敛）：UNet-GRU 0.9802 / 0.9793 /
0.9513，TCN 0.9801 / 0.9781 / 0.9328，CNN 0.9626 / 0.9605 / 0.8826。xLSTM
的差距来自训练不足，不是结构问题——但它确实需要比其他方法多得多的轮数。

**待办**：完整跑 1000 轮（约 11 小时，可挂夜间），重出全道图与指标。下图
是 14 道抽样，锯齿是抽道造成的，不代表实际分辨率。

评估阶段显存注意：`mLSTM` 的并行写法要建 `(N·H, T, T)` 的加权矩阵，第 1 级
`T` 等于整条深度，显存是平方级。基类默认每批 16 个窗口会 OOM，本方法
把 `window_batch` 降到 4（见 `evaluator.py`），全剖面评估约 10 分钟。

## 验证

形状自检（未随仓发布） 覆盖：

- 入口补齐后各层空间尺寸
- **序列轴 = `H`**：`EncoderLayer` 展开后最后一维是通道，第 1 维是深度
- 输出与输入同尺寸（含 `H=1219`、`W=1` 等非 16 倍数）

## 文件

| 文件 | 内容 |
|------|------|
| `model.py` | 完整网络定义（sLSTM / mLSTM / 块 / 编解码） |
| `evaluator.py` | 评估模式：网络 + 权重 |
| `train.py` | 训练模式：Smooth L1 + mask 监督 + AdamW |
| `run_train.py` | 训练与评估入口 |
| `run_plot.py` | 剖面与单道出图 |