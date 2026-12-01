# -*- coding: utf-8 -*-
"""无采样预测：直接回归正态分布参数"""
from .evaluator import NSPEvaluator
from .train import NSPTrainer

__all__ = ["NSPEvaluator", "NSPTrainer"]
