# -*- coding: utf-8 -*-
"""生成对抗网络（WGAN-2D）。"""
from .evaluator import WGANEvaluator
from .train import WGANTrainer

__all__ = ["WGANEvaluator", "WGANTrainer"]
