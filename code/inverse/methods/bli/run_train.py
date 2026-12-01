# -*- coding: utf-8 -*-
"""BLI —— 求解与评估（薄封装）。

BLI 没有训练环节：这里走 :mod:`inverse.run` 的"解析方法"分支，直接评估已有
结果。真正的求解/出图入口是 :mod:`inverse.methods.bli.run_bli`。

用法
----
    python -m inverse.methods.bli.run_train --exp exp_s30
    python -m inverse.methods.bli.run_train --exp exp_s30 --eval-only
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from inverse.run import run   # noqa: E402

if __name__ == "__main__":
    raise SystemExit(run("BLI"))