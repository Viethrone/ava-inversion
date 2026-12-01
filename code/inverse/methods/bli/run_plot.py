# -*- coding: utf-8 -*-
"""BLI —— 结果可视化（薄封装）。

流程在 :mod:`inverse.run`，本文件只绑定方法名。真正的求解/出图入口是
:mod:`inverse.methods.bli.run_bli`；这个封装存在是为了与其它方法保持同一套
``run_train`` / ``run_plot`` 调用方式。

用法
----
    python -m inverse.methods.bli.run_plot
    python -m inverse.methods.bli.run_plot --stride 1     # 全道剖面
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from inverse.run import run   # noqa: E402

if __name__ == "__main__":
    raise SystemExit(run("BLI", mode="plot"))