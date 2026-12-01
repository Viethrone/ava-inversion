# 叠前 AVA 反演：统一基线对比实验

同一套数据、同一套协议、同一套指标，对 **11 个叠前 AVA / 弹性参数反演方法**做横向对比。

本仓只做 **2-D 剖面**反演：输入六角度叠前道集与低频模型，输出 vp / vs / rho 剖面
（含不确定性方法的后验标准差、混合专家方法的专家剖面与门控）。

协议（张量布局、滑窗训练与评估、归一化还原、指标定义、符合性清单、各方法实测指标）
只在 [`code/inverse/STANDARD.md`](code/inverse/STANDARD.md) 写一次；本文件只讲怎么跑、
产物在哪、以及方法分组。

## 目录

```
ava-inversion/
├── code/
│   ├── inverse/     反演方法（11 个，训练/评估双模式）+ 统一协议
│   ├── forward/     正演（深度域，精确 Zoeppritz / 可微 Aki–Richards）
│   └── preprocess/  数据预处理（地质模型 → 实验数据集）
├── data/exp_s30/    实验数据集（已随仓发布）
├── outputs/         权重元数据（可复现性记录；权重本体不随仓发布）
├── requirements.txt
└── LICENSE
```

保留 `code/` 这一层，是为了让包内已有的相对路径约定（`parents[2]` 之类）原样生效：
数据与产物固定在**仓库根**，代码放在 `code/` 下。

## 数据

`data/exp_s30/` 已随仓发布（约 89 MB），开箱可跑，**不需要**先做预处理：

| 文件 | 形状 | 内容 |
|------|------|------|
| `seismic.npy` | (6, 1220, 1361) | 六角度（5/10/15/20/25/30°）叠前道集 |
| `target.npy` | (3, 1220, 1361) | 真值 vp / vs / rho |
| `target_low.npy` | (3, 1220, 1361) | 低频模型（高斯低通，sigma = 30 采样 ≈ 75 m） |
| `prior_gmm.npz` | — | 井位 GMM 先验（3 组分） |
| `splits/` | 12 / 5 / 1361 | 井位训练道 / 验证道 / 全剖面测试道 |
| `meta.json`、`provenance.json`、`norm_stats.json` | — | 采集参数、数组 sha256、归一化统计 |

- 网格：dz = 2.5 m、dx = 12.5 m
- 子波：20 Hz 深度域 Ricker（半宽 90 采样、长度 181）
- 归一化：quantile clip + zscore；`target_low` 复用 `target` 的 mean/std，保证同一空间

`seismic` / `target` / `target_low` 三个数组的 sha256 记在 `provenance.json` 里，
可直接校验下载完整性。数据来源与许可见 [`data/ATTRIBUTION.md`](data/ATTRIBUTION.md)。

## 安装

```bash
pip install -r requirements.txt
```

Python ≥ 3.9；建议 CUDA 版 PyTorch（2-D 训练在 CPU 上很慢）。代码按深度域计算，
不需要时深转换。

## 快速开始

所有入口都是 `python -m <包>.<子目录>.<脚本>`，工作目录在 `code/`：

```bash
cd code

# 1. 解析法 BLI：无网络、无训练，先跑这个确认环境与数据都对
python -m inverse.methods.bli.run_bli --exp exp_s30

# 2. 训练一个确定性方法（1000 轮，默认批量 2、窗口半径 7）
python -m inverse.methods.unet_gru.run_train --exp exp_s30 --seed 2024

# 3. 只评估已有权重（不训练）
python -m inverse.methods.unet_gru.run_train --exp exp_s30 --eval-only

# 4. 出图（--stride 1 = 全剖面不抽道）
python -m inverse.methods.unet_gru.run_plot --exp exp_s30 --stride 1
```

主方法 Geo-VBMILE 用地质先验，需要 `data/exp_s30/prior_gmm.npz`（已提供）：

```bash
python -m inverse.methods.geovbmile.run_train --exp exp_s30 --seed 2024
```

`inverse/run.py` 本身**不是**命令行入口，必须经方法目录下的 `run_train.py` /
`run_plot.py` 调用。

## 方法

| 组 | 方法 | 说明 |
|----|------|------|
| 解析 | BLI | 逐道贝叶斯线性化，无网络、无训练 |
| 确定性深度 | CNN / TCN / UNet-GRU / xLSTM / WGAN / Geo-MILE | 输出点估计 |
| 不确定性 | NSP / Evidential / DeepEns / Geo-VBMILE | 输出均值与标准差 |

每个方法目录下是 `model.py`（网络）、`evaluator.py`（只加载权重前向）、`train.py`
（损失 + 优化器 + 循环）、`run_train.py` / `run_plot.py`（入口）与 `README.md`
（方法说明、局限与待办）。

各方法的**局限**写在其目录 README 里（例如 BLI 后验区间偏宽、强反射处线性化失效；
Geo-VBMILE 的 1σ 覆盖 0.83 对理论 0.683、σ 的空间指示性 ρ≈0.45；DeepEns 的 2–3σ
覆盖偏窄），不做粉饰。

主方法 Geo-VBMILE 的配方由独立消融实验确定，验证通过的取值才回写到
`inverse/methods/geovbmile/`，因此基线目录里的数字始终对应同一套配方。

## 产物与可复现性

一次实验一个目录：

```
outputs/experiments/<exp>/
├── weights/<method>.pth              权重（不随仓发布）
├── weights/<method>.pth.meta.json    方法 / 轮数 / 种子 / 配置 / 数据集指纹 / 先验
└── figures/                          图（不随仓发布）
```

`outputs/experiments/exp_s30/weights/*.meta.json` **已随仓发布**（16 个文件、共 72 KB）：
它们记录了每个方法的超参、种子、轮数，以及数据集的 `fingerprint` 与低频 sigma，
是"这个结果是用什么配方跑出来的"的凭据。权重本体（含 xLSTM 的 97 MB）不发布，
需要时按上面的命令重训即可。

三条与结论强度相关的约定，详见 `STANDARD.md`：

1. **已有权重默认不覆盖**：训练发现目标权重已存在会跳过，要替换必须加 `--force`，
   或用 `--tag` 写到另一个名字，避免误伤已验收的权重。
2. **种子只保证初始化与数据顺序可复现**：GPU 卷积非逐位确定，同种子两次训练有
   ~1e-3 量级漂移。因此**小于 0.01 的方法间 R² 差异不足以排序**。
3. **必须标注口径**：未标口径（归一化方式、滑窗、还原基准）的数字不可横向比较，
   `util.py` 的 `protocol` 字段会写进表头。

## 数据流水线（可选）

`data/exp_s30/` 已提供，正常使用不需要重跑。要换数据集或重建时：

```bash
cd code
python -m preprocess.make_marmousi              # 完整模型 + 道集（约 2 分钟）
python -m preprocess.make_subset                # 抽稀 → 1220×1361
python -m preprocess.make_lowfreq --sigma 30    # 低频模型
python -m preprocess.prepare_experiment --exp exp_s30   # 归一化 + 划分
```

各层目录下的 `meta.json` 记录了生成配方与数组哈希，可据此确认磁盘数据与记录一致。

## 许可与引用

代码以 [MIT](LICENSE) 发布。各部分代码与文献来源见
[`THIRD_PARTY.md`](THIRD_PARTY.md)——其中 TCN 改写自 Mustafa & AlRegib 的 MIT 许可
实现（原始许可已逐字保留），其余为论文复现或作者自有工作。

引用本工作：

> Fu Z., Li Y. *GRU-Unet for pre-stack three-parameter inversion.* SEG Near-Surface
> Geophysical Exploration and Geo-Disaster Prevention Technology Workshop, Chengdu,
> China, 4–6 July 2025.

若使用了 `data/` 中的数据，请同时引用原始模型来源，见
[`data/ATTRIBUTION.md`](data/ATTRIBUTION.md)。数据为基于公开学术数据集（AGL Elastic Marmousi2）生成的
派生数据集，其来源与引用要求见 [`data/ATTRIBUTION.md`](data/ATTRIBUTION.md) ——
**引用本研究时请同时引用原始模型来源**。
