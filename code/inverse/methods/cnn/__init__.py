# -*- coding: utf-8 -*-
"""单网络直接映射：最基础的深度学习基线"""
from .evaluator import CNNEvaluator
from .train import CNNTrainer

__all__ = ["CNNEvaluator", "CNNTrainer"]
