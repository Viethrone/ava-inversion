# -*- coding: utf-8 -*-
"""反演方法框架：训练与评估双模式。

设计
----
每个方法分两套模式，依赖的东西完全不同：

- **训练模式** :class:`~inverse.base.TrainableMethod`
  网络 + 损失 + 优化器。产出权重。仅开发期使用。
- **评估模式** :class:`~inverse.base.Evaluator`
  只依赖**网络结构 + 权重**，无损失、无优化器、无反向传播。

模块
----
| 文件 | 职责 |
|------|------|
| ``base`` | 双模式接口与结果容器 |
| ``registry`` | 方法注册表（按模式分别注册） |
| ``dataset`` | 实验数据集的 PyTorch 包装 |
| ``io`` | 数据集读写（旧接口） |
| ``util`` | 公用工具（模块加载 / 指标 / 归一化） |
| ``loss`` | 正演闭环损失 |
| ``run`` | 批量执行入口 |

用法
----
```python
from inverse import registry
from inverse.dataset import make_loaders, load_stats, denorm

# 评估模式：需要权重
ev = registry.create_evaluator("WGAN", weights="outputs/experiments/<exp>/weights/wgan.pth")
result = ev(data)

# 训练模式
tr = registry.create_trainer("CNN", cfg={"lr": 3e-4, "epochs": 100})
tr.fit(train_loader, val_loader, out_path="outputs/experiments/<exp>/weights/cnn.pth")
```

数据来源
--------
实验数据集由 ``preprocess.prepare_experiment`` 生成：

```bash
python -m preprocess.prepare_experiment --exp exp_s30
```
"""
from __future__ import annotations

from . import base, dataset, io, registry, util
from .base import (
    MODE_EVAL,
    MODE_TRAIN,
    Evaluator,
    InversionInput,
    InversionResult,
    TrainableMethod,
)

__all__ = [
    "base", "dataset", "io", "registry", "util",
    "Evaluator", "TrainableMethod", "InversionInput", "InversionResult",
    "MODE_TRAIN", "MODE_EVAL",
]

__version__ = "0.3.0"