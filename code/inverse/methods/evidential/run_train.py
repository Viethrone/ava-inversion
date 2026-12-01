# -*- coding: utf-8 -*-
"""Evidential —— 训练与评估入口。

流程在 :mod:inverse.run，本文件只绑定方法名。

用法
----
```bash
python -m inverse.methods.evidential.run_train --epochs 1000
python -m inverse.methods.evidential.run_train --eval-only
```
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from inverse.run import run   # noqa: E402

if __name__ == "__main__":
    raise SystemExit(run("Evidential"))
