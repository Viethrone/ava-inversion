# -*- coding: utf-8 -*-
"""方法注册表：按「评估 / 训练」两种模式分别注册。

新增方法需在 :data:`EVALUATORS` 与 :data:`TRAINERS` 中各加一行
（传统方法只需评估模式，训练模式填 ``None``）。
"""
from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

if TYPE_CHECKING:            # 仅供类型标注，运行时不导入
    from .base import Evaluator, TrainableMethod

# ================================================================ 评估模式
# 名字 → "模块路径:类名"。评估模式只需网络 + 权重。
EVALUATORS: dict[str, str] = {
    # 传统方法：解析求解，无训练
    # BLI 的三个版本（解析方法，均无训练）：
    #   BLI / BLI-Closed    闭式高斯后验（同一实现，"BLI" 为向后兼容的别名）
    #   BLI-DLS             精确 Zoeppritz 上的阻尼最小二乘，**初值=低频模型**
    #   BLI-DLS-Closed      同上，但初值=闭式解（收敛到另一个盆地）
    "BLI":             "inverse.methods.bli.evaluator:BLIEvaluator",
    "BLI-Closed":      "inverse.methods.bli.evaluator:BLIEvaluator",
    "BLI-DLS":         "inverse.methods.bli.evaluator:BLIDLSEvaluator",
    "BLI-DLS-Closed":  "inverse.methods.bli.evaluator:BLIDLSEvaluatorClosedInit",
    # 确定性深度学习
    "CNN":        "inverse.methods.cnn.evaluator:CNNEvaluator",
    "TCN":        "inverse.methods.tcn.evaluator:TCNEvaluator",
    "UNet-GRU":   "inverse.methods.unet_gru.evaluator:UNetGRUEvaluator",
    "xLSTM":      "inverse.methods.xlstm.evaluator:xLSTMEvaluator",
    "WGAN":       "inverse.methods.wgan.evaluator:WGANEvaluator",
    "Geo-MILE":   "inverse.methods.geo_mile.evaluator:GeoMILEEvaluator",
    # 不确定性方法
    "Geo-VBMILE": "inverse.methods.geovbmile.evaluator:GeoVBMILEEvaluator",
    "DeepEns":    "inverse.methods.deepens.evaluator:DeepEnsEvaluator",
    "Evidential": "inverse.methods.evidential.evaluator:EvidentialEvaluator",
    "NSP":        "inverse.methods.nsp.evaluator:NSPEvaluator",
}

# ================================================================ 训练模式
# None 表示该方法无需训练（如解析方法）
TRAINERS: dict[str, str | None] = {
    "BLI":            None,
    "BLI-Closed":     None,
    "BLI-DLS":        None,
    "BLI-DLS-Closed": None,
    "CNN":        "inverse.methods.cnn.train:CNNTrainer",
    "TCN":        "inverse.methods.tcn.train:TCNTrainer",
    "UNet-GRU":   "inverse.methods.unet_gru.train:UNetGRUTrainer",
    "xLSTM":      "inverse.methods.xlstm.train:xLSTMTrainer",
    "WGAN":       "inverse.methods.wgan.train:WGANTrainer",
    "Geo-MILE":   "inverse.methods.geo_mile.train:GeoMILETrainer",
    "Geo-VBMILE": "inverse.methods.geovbmile.train:GeoVBMILETrainer",
    "DeepEns":    "inverse.methods.deepens.train:DeepEnsTrainer",
    "Evidential": "inverse.methods.evidential.train:EvidentialTrainer",
    "NSP":        "inverse.methods.nsp.train:NSPTrainer",
}

# ================================================================ 分组
GROUPS: dict[str, list[str]] = {
    "det": ["CNN", "TCN", "UNet-GRU", "xLSTM", "WGAN", "Geo-MILE"],
    "uq": ["BLI", "DeepEns", "Evidential", "NSP", "Geo-VBMILE"],
    "classic": ["BLI"],
    "all": list(EVALUATORS.keys()),
}


# ================================================================ 解析
def _resolve(path: str, kind: str):
    module_path, cls_name = path.split(":")
    module = importlib.import_module(module_path)
    try:
        return getattr(module, cls_name)
    except AttributeError as exc:
        raise ImportError(f"{kind} 类 {cls_name} 不存在于 {module_path}") from exc


def resolve_evaluator(name: str) -> type["Evaluator"]:
    """解析评估模式类。"""
    if name not in EVALUATORS:
        raise KeyError(f"未注册的评估方法 {name!r}；可用：{sorted(EVALUATORS)}")
    return _resolve(EVALUATORS[name], "评估")


def resolve_trainer(name: str) -> type["TrainableMethod"] | None:
    """解析训练模式类；无训练的方法返回 None。"""
    path = TRAINERS.get(name)
    if path is None:
        return None
    return _resolve(path, "训练")


def create_evaluator(name: str, weights: str | None = None,
                     device: str = "cpu", cfg: dict | None = None):
    """实例化评估模式。"""
    return resolve_evaluator(name)(weights=weights, device=device, cfg=cfg)


def create_trainer(name: str, cfg: dict | None = None, device: str = "cuda"):
    """实例化训练模式。"""
    cls = resolve_trainer(name)
    if cls is None:
        raise KeyError(f"{name} 无需训练（解析方法）")
    return cls(cfg=cfg, device=device)


# ================================================================ 状态
def status(name: str) -> dict:
    """检查某方法两种模式是否可用。"""
    out = {"name": name, "eval": "-", "train": "-"}
    try:
        resolve_evaluator(name)
        out["eval"] = "OK"
    except Exception as exc:                            # noqa: BLE001
        out["eval"] = f"{type(exc).__name__}"
    if TRAINERS.get(name) is None:
        out["train"] = "不需要"
    else:
        try:
            resolve_trainer(name)
            out["train"] = "OK"
        except Exception as exc:                        # noqa: BLE001
            out["train"] = f"{type(exc).__name__}"
    return out


__all__ = [
    "EVALUATORS", "TRAINERS", "GROUPS",
    "resolve_evaluator", "resolve_trainer",
    "create_evaluator", "create_trainer", "status",
]