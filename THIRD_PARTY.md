# 第三方代码与数据

本仓以 MIT 许可发布（见 `LICENSE`）。若某部分代码改写自其它项目，其原始许可如下
保留。使用、再分发时请同时遵守对应条款。

## TCN（`code/inverse/methods/tcn/`）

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

## 数据

`data/exp_s30/` 与 `data/marmousi2_sub/` 是基于 **AGL Elastic Marmousi2** 生成的派生
数据集。原始模型由 Allied Geophysical Laboratories（University of Houston）发布，
引用要求与生成细节见 [`data/ATTRIBUTION.md`](data/ATTRIBUTION.md)。
