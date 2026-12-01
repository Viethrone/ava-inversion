# 代码与文献来源

本仓以 MIT 许可发布（见 `LICENSE`）。按来源分三类：**第三方代码**须同时遵守其原始
许可；**论文复现**与**作者自有工作**为自行实现，无第三方代码约束，但应引用文献。
使用、再分发时请一并遵守对应条款。

## 一、第三方代码（须遵守原始许可）

### TCN（`code/inverse/methods/tcn/`）

网络结构改写自 Mustafa & AlRegib 的公开实现：

- 论文：Ahmad Mustafa, Ghassan AlRegib.
  *Joint learning for seismic inversion: An acoustic impedance estimation case study.*
  SEG Technical Program Expanded Abstracts 2020, pp. 1686–1690.
  doi: [10.1190/segam2020-3428378.1](https://doi.org/10.1190/segam2020-3428378.1) ·
  预印本：[arXiv:2006.15474](https://arxiv.org/abs/2006.15474)
- 代码许可：MIT，Copyright 2021 Ahmad Mustafa（原文见下）

本仓的改动：输出由单通道阻抗改为 3 通道（vp / vs / rho）、去掉联合学习的合成支路、
权重归一化改用 `torch.nn.utils.parametrizations.weight_norm`、输出头不再把窗口宽度
写死进卷积核。逐项差异见 `code/inverse/methods/tcn/README.md`。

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

## 二、论文复现（自行实现，无第三方代码）

### xLSTM（`code/inverse/methods/xlstm/`）

按下列文献复现实现，代码为本仓自行编写；**未使用 xLSTM 官方实现
（nx-ai/xlstm，AGPL-3.0）的任何代码**。

- 反演框架：*A pre-stack elastic parameter seismic inversion method based on
  xLSTM-Unet*（本仓为该文的复现实现）
- xLSTM 单元算法出处：Maximilian Beck, Korbinian Pöppel, Markus Spanring, et al.
  *xLSTM: Extended Long Short-Term Memory.* NeurIPS 2024.
  [arXiv:2405.04517](https://arxiv.org/abs/2405.04517)

### WGAN（`code/inverse/methods/wgan/`）

本仓自行实现的复现，无第三方代码。

- 算法出处：Martin Arjovsky, Soumith Chintala, Léon Bottou.
  *Wasserstein Generative Adversarial Networks.* ICML 2017, PMLR 70:214–223.
  [arXiv:1701.07875](https://arxiv.org/abs/1701.07875)

## 三、作者自有工作

### UNet-GRU（`code/inverse/methods/unet_gru/`）

本人既往工作，本仓为其二维三参数版本的实现：

> Fu Z., Li Y. *GRU-Unet for pre-stack three-parameter inversion.*
> SEG Near-Surface Geophysical Exploration and Geo-Disaster Prevention Technology
> Workshop, Chengdu, China, 4–6 July 2025.（扩展摘要）

`deepens/`、`evidential/`、`nsp/` 的网络骨干是**对该 UNet-GRU 的本地移植**
（各目录内独立定义，不 import 其它方法目录），因此其骨干部分同源于上述工作。

## 四、数据

`data/exp_s30/` 与 `data/marmousi2_sub/` 是基于 **AGL Elastic Marmousi2** 生成的派生
数据集。原始模型由 Allied Geophysical Laboratories（University of Houston）发布，
引用要求与生成细节见 [`data/ATTRIBUTION.md`](data/ATTRIBUTION.md)。
