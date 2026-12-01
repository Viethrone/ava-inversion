# 数据预处理

地质模型 → 反演实验数据集。

## 流水线

```
模型 npy（D:/数据/.../Marmousi2）
   │  make_marmousi
   ▼
data/marmousi2/           完整 2801×13601，含 6 角度道集
   │  make_subset
   ▼
data/marmousi2_sub/       1220×1361（裁水层 + 抽稀）
   │  make_lowfreq  ──┐
   ▼                  │
data/marmousi2_lowf_s30/   低频模型
data/marmousi2_lowf_s100/
   │  prepare_experiment
   ▼
data/exp_s30/             归一化 + 抽道划分
data/exp_s100/
```

## 四个脚本

| 脚本 | 输入 | 输出 | 关键参数 |
|------|------|------|---------|
| `make_marmousi` | 原始 npy | `marmousi2/` | `--angles` |
| `make_subset` | `marmousi2/` | `marmousi2_sub/` | `--preset` |
| `make_lowfreq` | `marmousi2_sub/` | `*_lowf_sNN/` | `--sigma` |
| `prepare_experiment` | sub + lowfreq | `exp_*/` | `--n-train` `--n-val` |
| `make_provenance` | `exp_*/` | `provenance.json` | 无（读数组算 sha256 与指纹） |
| `migrate_artifacts` | 旧 `outputs/weights`、`figures/inverse` | 按实验分目录的新布局 + 补 `.meta.json` | 无 |
| `make_prior` | `exp_*/` | `prior_gmm.npz` | `--experts` `--shrinkage` `--min-var` |

各层目录下的 `meta.json` 记录了生成配方与数组哈希，可据此确认磁盘数据与记录一致。

## 1. make_marmousi — 合成道集

加载 AGL Elastic Marmousi（2801 × 13601，dz = dx = 1.25 m），用精确
Zoeppritz 正演合成深度域角道集。

水层 `vs = 0` 在正演时替换为 `FLUID_VS = 1.0`，**真值保持原样**。

```bash
python -m preprocess.make_marmousi                   # 默认 6 角度 5-30 度
python -m preprocess.make_marmousi --angles 5 15 25  # 自定角度
python -m preprocess.make_marmousi --no-syn          # 只存模型
```

输出 `data/marmousi2/marmousi.npz`：

| 键 | 形状 | 说明 |
|----|------|------|
| `vp` / `vs` / `den` | (2801, 13601) | 物理量纲 |
| `syn` | (6, 2801, 13601) | 深度域道集 |

## 2. make_subset — 抽稀

| 预设 | 裁水 | 深度步长 | 横向步长 | 结果 |
|------|------|---------|---------|------|
| `default` | ✓ | 2 | 10 | 1220 × 1361 |
| `light` | ✓ | 4 | 20 | 610 × 681 |
| `full` | ✓ | 1 | 1 | 2440 × 13601 |
| `raw` | — | 1 | 1 | 2801 × 13601 |

```bash
python -m preprocess.make_subset                    # 默认
python -m preprocess.make_subset --preset light
python -m preprocess.make_subset --z-step 4 --x-step 20 --name my_sub
```

裁去顶部 361 采样（451 m 水体）后 `vs` 最小值升到 271 m/s，**不再需要
流体替换**。

含水层底界一致性检查：各道水底深度不同会报错，而非错误地整层裁剪。

## 3. make_lowfreq — 低频模型

二维高斯低通，`sigma` 以**采样点数**为单位（深度向与横向可分别指定）。

```bash
python -m preprocess.make_lowfreq --sigma 30      # → marmousi2_lowf_s30
python -m preprocess.make_lowfreq --sigma 100     # → marmousi2_lowf_s100
python -m preprocess.make_lowfreq --sigma 30 --sigma-x 6
```

| sigma | 垂向尺度 | 横向尺度 | `vp` 残差 std |
|-------|---------|---------|--------------|
| 30 | 75 m | 375 m | 299.5 |
| 100 | 250 m | 1250 m | 407.4 |

输出含 `low_*`（低频）与 `resid_*`（残差），残差便于检查频带划分。

> 边界用 `mode="nearest"` 延拓，避免浅层被零值拉低。

## 4. prepare_experiment — 归一化与划分

### 归一化：zscore + log1p 压缩

地震振幅呈长尾分布，强反射可达标准差的 30 倍。三种方案对比：

| 方案 | 归一化范围 | 问题 |
|------|-----------|------|
| 纯 zscore | ±30 | 网络难训练 |
| 分位裁剪 (1,99) + zscore | ±5 | **切掉强反射，破坏振幅物理关系** |
| **zscore + log1p(k=8)** | **±3** | 无 |

裁剪的问题在反演中会暴露：BLI 这类依赖振幅关系的方法，面对「少数 ±5
尖峰 + 大量 ±0.02 背景」的数据时，宁可退回低频模型也不拟合尖峰，导致
反演无增益。

`log1p` 是单调变换，完整保留大小顺序与相对强弱，只压缩极端值占比：

```python
z = (x - mean) / std
s = sign(z) · log1p(|z| · k)      # k 越大压缩越强
out = (s - mean_s) / std_s
```

`k=8` 时归一化范围为 ±3，且弱反射幅度是裁剪方案的 4 倍。

### 三类数据分别处理

| 数据 | 统计量来源 | 压缩 | 归一化后 |
|------|-----------|------|---------|
| seismic | 道集自身，逐角度 | k=8 | [−2.6, +3.2] |
| target | 真值自身，逐参数 | 无 | [−3.7, +2.3] |
| target_low | **复用 target** | 同 target | [−1.6, +1.8] |

target_low 复用 target 的统计量是关键：低频与真值必须在同一归一化空间，
否则网络无法把低频作为先验叠加到输出。

### 抽道划分

```bash
python -m preprocess.prepare_experiment --exp exp_s30
python -m preprocess.prepare_experiment --exp exp_s100 --lowfreq marmousi2_lowf_s100
```

| 集 | 道数 | 说明 |
|----|------|------|
| 训练 | 12（默认） | 横向均匀铺开 |
| 验证 | 5（默认） | 从训练序列等间隔抽，不重叠 |
| 测试 | 1361 | 全剖面 |

`--mode random --seed N` 可换随机划分做重复实验。

## 产出格式

```
data/exp_s30/
├── seismic.npy        (6, 1220, 1361)  归一化道集
├── target.npy         (3, 1220, 1361)  归一化真值
├── target_low.npy     (3, 1220, 1361)  归一化低频
├── norm_stats.json    mean / std / var / 裁剪边界，逐通道
├── splits/{train,val,test}.txt
└── meta.json
```

### meta.json 记什么

除形状、网格、角度、抽道划分之外，还记录**子波口径**（`wavelet` 块）：
`kind`、`f0_hz`、`dz_m`、半宽 `half_width`、总长 `length`、主波长
`wavelength_m`、振荡跨度 `oscillation_m`、`velocity_used`。

道集是这支子波合成的，反演算子必须与之一致；不记下来，f0 就只活在代码
默认值里，分辨率、信息谱、正演一致性都没法从磁盘复核。子波随 `syn` 同步
抽稀（`make_subset` 里半宽与长度按 `z_step` 换算），实验目录直接继承。
数据集自检的第 6 项会按记录复算子波并核对。

### 反归一化

```python
import json
import numpy as np

root = "data/exp_s30"
target = np.load(f"{root}/target.npy")
stats = json.load(open(f"{root}/norm_stats.json", encoding="utf-8"))

mean = np.array(stats["target"]["mean"]).reshape(-1, 1, 1)
std = np.array(stats["target"]["std"]).reshape(-1, 1, 1)

target_phys = target * std + mean          # 归一化 → 物理量纲

# 道集含 log1p 压缩，需两步还原（用 prepare_experiment.invert_norm）
#   x = x_norm * std + mean          → 压缩域
#   x = sign(x)·expm1(|x|)/k         → zscore 域
#   x = x * std_z + mean_z           → 原始振幅
```

## 检查图

```bash
python -m preprocess.plots.plot_marmousi      # 完整模型 + 道集
python -m preprocess.plots.plot_subset        # 下采样数据
python -m preprocess.plots.plot_lowfreq       # s30 vs s100 低频对比
python -m preprocess.plots.plot_experiment    # 归一化结果 + 抽道位置
python -m preprocess.plots.plot_normalized    # 归一化前后的分布与压缩曲线
```

输出到 `figures/preprocess/`。

## 与反演模块的衔接

实验数据集是 `.npy` + `splits/*.txt` 格式，反演侧由 `inverse` 的两个类读取，
**不需要在预处理里再包一层**：

| 类 | 用途 |
|---|---|
| `inverse.dataset.ExperimentDataset` | 整剖面 → `InversionInput`（逐道/解析方法用） |
| `inverse.section_dataset.SectionDataset` | 按 `splits/*.txt` 取单道滑窗样本（深度学习方法训练用） |

```python
from inverse.dataset import ExperimentDataset

data = ExperimentDataset("exp_s30").as_input()   # gathers + lowfreq + truth
```

## 待补充

- [ ] 实际资料预处理（SEGY 读取、子波提取）
- [ ] 数据增强（横向翻转、随机窗口）