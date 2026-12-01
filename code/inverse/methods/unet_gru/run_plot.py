# -*- coding: utf-8 -*-
"""UNet-GRU —— 结果可视化。

流程在 :mod:inverse.run，本文件只绑定方法名。

用法
----
```bash
python -m inverse.methods.unet_gru.run_plot
python -m inverse.methods.unet_gru.run_plot --stride 1     # 全道剖面
```
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from inverse.run import run   # noqa: E402

if __name__ == "__main__":
    raise SystemExit(run("UNet-GRU", mode="plot"))
