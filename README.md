# 叠前 AVA 反演：统一基线对比实验

11 个叠前 AVA 反演方法在同一数据、同一协议、同一指标下横向对比，只做 **2-D 剖面**：
输入六角度道集与低频模型，输出 vp / vs / rho（含后验标准差、专家与门控）。

协议细节见 [`code/inverse/STANDARD.md`](code/inverse/STANDARD.md)，本文只讲怎么跑。

## 目录

```
code/inverse/     11 个方法 + 统一协议
code/forward/     正演（精确 Zoeppritz / 可微 Aki–Richards）
code/preprocess/  数据流水线
data/exp_s30/     实验数据集（已随仓发布）
outputs/          权重元数据（权重本体不发布）
```

数据与产物在仓库根，代码在 `code/` 下（保持包内相对路径约定不变）。

## 数据

`data/exp_s30/` 开箱可跑，无需预处理：六角度道集 `seismic.npy`（6, 1220, 1361）、
真值 `target.npy`、σ=30 低频模型 `target_low.npy`（3 者均归一化）、井位 GMM 先验
`prior_gmm.npz`、划分 12 / 5 / 1361 道。网格 dz = 2.5 m、dx = 12.5 m，子波 20 Hz
深度域 Ricker。

`data/marmousi2_sub/` 是父数据集，含未裁剪原始振幅——解析法 BLI 必须用它。
数组 sha256 记在 `provenance.json`。来源与引用见 [`data/ATTRIBUTION.md`](data/ATTRIBUTION.md)。

## 安装

```bash
pip install -r requirements.txt
```

Python ≥ 3.9，建议 CUDA 版 PyTorch。

## 快速开始

入口为 `python -m <包>.<子目录>.<脚本>`，工作目录在 `code/`：

```bash
cd code

python -m inverse.methods.bli.run_bli --exp exp_s30                    # 解析法，无训练
python -m inverse.methods.unet_gru.run_train --exp exp_s30 --seed 2024 # 训练
python -m inverse.methods.unet_gru.run_train --exp exp_s30 --eval-only # 只评估
python -m inverse.methods.unet_gru.run_plot --exp exp_s30 --stride 1   # 出图
```

`inverse/run.py` 不是命令行入口，须经方法目录的 `run_train.py` / `run_plot.py` 调用。

## 方法

| 组 | 方法 |
|---|---|
| 解析 | BLI |
| 确定性 | CNN / TCN / UNet-GRU / xLSTM / WGAN / Geo-MILE |
| 不确定性 | NSP / Evidential / DeepEns / Geo-VBMILE |

各方法的局限写在其目录 README（如 BLI 区间偏宽、Geo-VBMILE 的 1σ 覆盖 0.83 对理论
0.683、DeepEns 的 2–3σ 偏窄），不做粉饰。

## 产物与复现

```
outputs/experiments/<exp>/weights/<method>.pth            权重（不发布）
outputs/experiments/<exp>/weights/<method>.pth.meta.json  方法/轮数/种子/配置/数据指纹
```

`exp_s30` 的 16 个 `.meta.json` 已随仓发布，用于核对每个结果的配方。三条约定：

1. 已有权重默认不覆盖，替换需 `--force`，或用 `--tag` 另存；
2. 种子只保证初始化与数据顺序，GPU 卷积非逐位确定（漂移 ~1e-3），
   **小于 0.01 的 R² 差异不足以排序**；
3. 未标口径的数字不可横向比较，`util.py` 的 `protocol` 会写进表头。

## 重建数据（可选）

```bash
cd code
python -m preprocess.make_marmousi
python -m preprocess.make_subset
python -m preprocess.make_lowfreq --sigma 30
python -m preprocess.prepare_experiment --exp exp_s30
```

原始模型不随仓发布，用 `--src` 指向本地目录（默认 `data/raw/<数据集>`）。

## 许可与引用

代码 [MIT](LICENSE)；各部分来源见 [`THIRD_PARTY.md`](THIRD_PARTY.md)。

> Fu Z., Li Y. *GRU-Unet for pre-stack three-parameter inversion.* SEG NSGP Workshop,
> Chengdu, 2025.

用 `data/` 请同时引用原始模型来源。
