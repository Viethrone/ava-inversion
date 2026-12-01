# -*- coding: utf-8 -*-
"""证据回归：NIG 分布参数化，单次前向给出两类方差"""
from .evaluator import EvidentialEvaluator
from .train import EvidentialTrainer

__all__ = ["EvidentialEvaluator", "EvidentialTrainer"]
