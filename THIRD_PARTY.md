# 代码与文献来源

代码以 [MIT](LICENSE) 发布。下表按来源分类。

## 第三方代码（须遵守原始许可）

| 目录 | 来源 | 许可 |
|---|---|---|
| `code/inverse/methods/tcn/` | Mustafa & AlRegib, *Joint learning for seismic inversion*, SEG 2020, doi:10.1190/segam2020-3428378.1 | MIT, © 2021 Ahmad Mustafa |

本仓改动：输出改为 3 通道（vp / vs / rho）、去掉联合学习的合成支路、改用
`parametrizations.weight_norm`、输出头不把窗口宽度写死。差异详见该目录 README。

```
Copyright 2021 Ahmad Mustafa

Permission is hereby granted, free of charge, to any person obtaining a copy of this
software and associated documentation files (the "Software"), to deal in the Software
without restriction, including without limitation the rights to use, copy, modify,
merge, publish, distribute, sublicense, and/or sell copies of the Software, and to
permit persons to whom the Software is furnished to do so, subject to the following
conditions:

The above copyright notice and this permission notice shall be included in all copies
or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A
PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT
HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF
CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE
OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
```

## 论文复现（自行实现，无第三方代码）

| 方法 | 出处 |
|---|---|
| BLI | Buland & Omre (2003), *Bayesian linearized AVO inversion*, Geophysics 68(1):185–198 |
| xLSTM | *A pre-stack elastic parameter seismic inversion method based on xLSTM-Unet*；单元算法出自 Beck et al., NeurIPS 2024。未使用 xLSTM 官方实现（AGPL-3.0）的代码 |
| WGAN | Arjovsky et al., *Wasserstein GAN*, ICML 2017 |

## 作者自有工作

| 方法 | 说明 |
|---|---|
| UNet-GRU | Fu Z., Li Y. *GRU-Unet for pre-stack three-parameter inversion*, SEG NSGP 2025 |
| DeepEns / Evidential / NSP | 骨干为对 UNet-GRU 的本地移植 |
| Geo-MILE / Geo-VBMILE | 本仓主方法 |

## 数据

`data/` 为 AGL Elastic Marmousi2 的派生数据集，引用要求见
[`data/ATTRIBUTION.md`](data/ATTRIBUTION.md)。
