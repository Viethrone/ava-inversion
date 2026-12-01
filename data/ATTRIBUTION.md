# 数据来源与引用

本仓 `data/exp_s30/` 是**派生数据集**：由公开的 AGL Elastic Marmousi2 弹性模型
出发，经本仓 `code/preprocess/` 的四步流水线（正演合成 → 抽稀 → 低频模型 → 归一化
与划分）生成。数据集本身不含任何实测资料。

## 原始模型

- 名称：AGL Elastic Marmousi2
- 提供方：Allied Geophysical Laboratories (AGL), University of Houston
- 原始网格：2801 × 13601，dz = dx = 1.25 m

**使用、再分发或引用本仓数据时，请引用原始模型出处：**

> Martin, G. S., Wiley, R., & Marfurt, K. J. (2006).
> Marmousi2: An elastic upgrade for Marmousi.
> *The Leading Edge*, 25(1), 61–69.

原始模型的下载与许可条款以 AGL 官方发布为准；本仓只做学术研究与可复现性用途。

## 派生数据集清单

| 文件 | 内容 | 生成步骤 |
|------|------|----------|
| `seismic.npy` | 六角度（5/10/15/20/25/30°）叠前深度域道集 | `make_marmousi` → `make_subset` |
| `target.npy` | 真值 vp / vs / rho | `make_subset` |
| `target_low.npy` | 高斯低通 sigma = 30 采样的低频模型 | `make_lowfreq --sigma 30` |
| `prior_gmm.npz` | 井位 3 组分 GMM 先验 | `make_prior` |
| `splits/` | 12 训练道 / 5 验证道 / 1361 测试道 | `prepare_experiment` |

网格 1220 × 1361（dz = 2.5 m、dx = 12.5 m）。生成参数、数组 sha256 与划分哈希记录在
`provenance.json`，可直接校验数据完整性。

## 未包含的数据

SEAM 盐丘数据集（`exp_seam_*`）**不在本仓发布范围内**：其许可不允许转载，
相关代码路径保留在 `code/preprocess/make_seam.py`，需要者请自行从 SEG/SEAM 获取并
按官方流程生成。

## 代码许可

代码以 MIT 许可发布，见仓库根 `LICENSE`。MIT 只覆盖**代码**，不改变上述原始模型与
派生数据的引用要求。
