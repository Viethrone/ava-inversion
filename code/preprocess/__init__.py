# -*- coding: utf-8 -*-
"""数据预处理：地质模型 → 反演实验数据集。

流水线
------
```
模型 (npy)
  ↓ make_marmousi      正演合成道集
完整数据集 (2801×13601, 含 syn)
  ↓ make_subset        裁水层 + 抽稀
下采样数据集 (1220×1361)
  ↓ make_lowfreq       高斯低通
低频模型数据集 ×N (sigma 可选)
  ↓ prepare_experiment 归一化 + 抽道划分
实验数据集 (exp_*)
```

脚本
----
| 文件 | 职责 |
|------|------|
| ``make_marmousi`` | 加载 AGL Elastic Marmousi，正演 6 角度道集 |
| ``make_subset`` | 裁水层、深度 1/2、横向 1/10 抽稀 |
| ``make_lowfreq`` | 高斯低通生成低频模型数据集 |
| ``prepare_experiment`` | zscore + log1p 压缩，抽训练/验证道，全剖面作测试 |
| ``check_rebuild`` | 按各层 meta 重跑并逐字节比对，验证数据可复现 |
| ``compare_wavelet`` | 磁盘道集 vs 按 meta 记录重演的道集（正演一致性） |
| ``plot_*`` | 各阶段的检查图 |

数据目录
--------
```
data/
├── marmousi2/            完整模型 + 道集
├── marmousi2_sub/        下采样（vp/vs/den/syn）
├── marmousi2_lowf_s30/   低频模型 sigma=30
├── marmousi2_lowf_s100/  低频模型 sigma=100
├── exp_s30/              实验数据集
└── exp_s100/
```

完整流程
--------
```bash
python -m preprocess.make_marmousi
python -m preprocess.make_subset
python -m preprocess.make_lowfreq --sigma 30
python -m preprocess.make_lowfreq --sigma 100
python -m preprocess.prepare_experiment --exp exp_s30
python -m preprocess.prepare_experiment --exp exp_s100 \
       --lowfreq marmousi2_lowf_s100
```
"""
from __future__ import annotations

__all__ = [
    "make_marmousi",
    "make_subset",
    "make_lowfreq",
    "prepare_experiment",
    "check_rebuild",
    "compare_wavelet",
]