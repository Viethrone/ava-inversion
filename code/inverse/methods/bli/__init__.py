# -*- coding: utf-8 -*-
"""贝叶斯线性反演（BLI）：三个版本，均无需训练。

| 版本 | 类 | 正演 | 初值 |
|---|---|---|---|
| bli-closed | :class:`.evaluator.BLIEvaluator` | Aki–Richards 线性 | 不需要 |
| bli-dls | :class:`.evaluator.BLIDLSEvaluator` | 精确 Zoeppritz | 低频模型（默认） |
| bli-dls-closed | :class:`.evaluator.BLIDLSEvaluatorClosedInit` | 精确 Zoeppritz | 闭式解 |

求解器在 :mod:`.closed` / :mod:`.dls`，共用算子见 :mod:`.operators`。
"""
from .evaluator import (BLIEvaluator, BLIDLSEvaluator,
                        BLIDLSEvaluatorClosedInit)

__all__ = ["BLIEvaluator", "BLIDLSEvaluator", "BLIDLSEvaluatorClosedInit"]
