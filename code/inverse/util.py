# -*- coding: utf-8 -*-
"""适配器公用工具：外部模块加载、指标计算、标准化、波形生成。

各方法 adapter 只应关注「如何调用自己的模型」，加载与指标统一走这里。
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import numpy as np

PARAMS = ("vp", "vs", "rho")


# ================================================================ 模块加载
def load_module(path: str | Path, alias: str) -> ModuleType:
    """按文件路径加载外部 .py，返回模块对象。

    用独立别名注册到 ``sys.modules``，不会污染正常的包导入。
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"模块不存在: {p}")
    spec = importlib.util.spec_from_file_location(alias, p)
    if spec is None or spec.loader is None:
        raise ImportError(f"无法加载模块: {p}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[alias] = module
    spec.loader.exec_module(module)
    return module


def load_notebook_code(path: str | Path, alias: str) -> dict:
    """从 .ipynb 中提取代码单元并执行，返回执行后的命名空间。

    用于仅有 notebook 形式实现的基线（如 UNet-GRU）。
    """
    import json

    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"notebook 不存在: {p}")
    nb = json.loads(p.read_text(encoding="utf-8"))
    code = "\n".join(
        "".join(cell["source"]) for cell in nb["cells"]
        if cell.get("cell_type") == "code")
    namespace: dict = {"__name__": alias}
    exec(compile(code, str(p), "exec"), namespace)     # noqa: S102
    return namespace


# ================================================================ 波形
def ricker(n: int, dt: float, f0: float = 20.0) -> np.ndarray:
    """Ricker 子波。"""
    t = (np.arange(n) - (n - 1) / 2) * dt
    a = (np.pi * f0 * t) ** 2
    return (1 - 2 * a) * np.exp(-a)


# ================================================================ 标准化
def zscore_fit(arr: np.ndarray) -> tuple[float, float]:
    return float(arr.mean()), float(arr.std() + 1e-8)


def zscore(arr: np.ndarray, mean: float, std: float) -> np.ndarray:
    return (arr - mean) / std


def to_physical(norm: np.ndarray, mean: float, std: float) -> np.ndarray:
    return norm * std + mean


# ================================================================ 指标
def compute_metrics(pred: dict[str, np.ndarray],
                    truth: dict[str, np.ndarray]) -> dict[str, dict[str, float]]:
    """逐参数计算 R² / PCC / NRMSE / SSIM / RMSE / MAE。

    口径见 ``inverse/STANDARD.md`` §6：逐参数、在**重建剖面的全部像素**上
    计算；``R²`` 为主指标，``PCC`` 只作辅助（它对整体缩放平移不变，会掩盖
    幅值错误）。

    R² 为负表示不如直接用真值均值，如实返回。
    """
    from skimage.metrics import structural_similarity as ssim

    out: dict[str, dict[str, float]] = {}
    for k in PARAMS:
        if k not in pred or k not in truth:
            continue
        p = np.asarray(pred[k], dtype=np.float64)
        t = np.asarray(truth[k], dtype=np.float64)
        pf, tf = p.ravel(), t.ravel()

        t_std = float(tf.std())
        ss_tot = float(np.sum((tf - tf.mean()) ** 2))
        rmse = float(np.sqrt(np.mean((pf - tf) ** 2)))

        r2 = (1.0 - float(np.sum((pf - tf) ** 2)) / ss_tot
              if ss_tot > 0 else float("nan"))
        pcc = (float(np.corrcoef(pf, tf)[0, 1])
               if pf.std() > 0 and t_std > 0 else float("nan"))
        nrmse = rmse / t_std if t_std > 0 else float("nan")

        # SSIM 要求 data_range > 0，在 [0,1] 归一化剖面上计算
        rng = float(tf.max() - tf.min())
        ssim_v = (float(ssim(t / rng, p / rng, data_range=1.0))
                  if rng > 0 and min(t.shape) >= 7 else float("nan"))

        out[k] = {
            "r2": r2,
            "pearson": pcc,
            "nrmse": nrmse,
            "ssim": ssim_v,
            "rmse": rmse,
            "mae": float(np.mean(np.abs(pf - tf))),
        }
    return out


def format_metrics(metrics: dict[str, dict[str, float]],
                   protocol: str = "") -> str:
    """把 :func:`compute_metrics` 的结果排成表（R2 在最前）。

    ``protocol`` 是口径标记，必须写进表头——未标口径的数字不得进正式结果
    （``STANDARD.md`` §6）。

    表头用 ``R2`` 而不是 ``R²``：Windows 控制台在管道/重定向时按 cp936 编码，
    上标字符会抛 ``UnicodeEncodeError``，把日志输出打断。
    """
    head = f"{'参数':<6}{'R2':>9}{'PCC':>8}{'NRMSE':>9}{'SSIM':>8}{'RMSE':>10}{'MAE':>9}"
    title = "指标" + (f"  [{protocol}]" if protocol else "")
    lines = [title, head, "-" * len(head)]
    for k, m in metrics.items():
        lines.append(f"{k:<6}{m['r2']:>9.4f}{m['pearson']:>8.4f}"
                     f"{m['nrmse']:>9.4f}{m['ssim']:>8.4f}"
                     f"{m['rmse']:>10.2f}{m['mae']:>9.2f}")
    return "\n".join(lines)


def uq_metrics(err: np.ndarray, sig: np.ndarray,
               levels: np.ndarray | None = None) -> dict[str, float]:
    """覆盖率 / 区间宽度 / ECE / CRPS（高斯近似闭式）。"""
    from scipy.stats import norm

    levels = np.linspace(0.1, 0.95, 10) if levels is None else levels
    e = np.asarray(err, dtype=np.float64).ravel()
    s = np.maximum(np.asarray(sig, dtype=np.float64).ravel(), 1e-9)

    cov95 = float(np.mean(np.abs(e) <= 1.959964 * s))
    width = float(np.mean(2 * 1.959964 * s))

    emp = np.array([np.mean(np.abs(e) <= norm.ppf(0.5 + lv / 2) * s)
                    for lv in levels])
    ece = float(np.mean(np.abs(emp - levels)))

    z = e / s
    crps = float(np.mean(s * (z * (2 * norm.cdf(z) - 1)
                              + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))))

    return {"Cov95": cov95, "width": width, "ECE": ece, "CRPS": crps}


__all__ = [
    "PARAMS", "load_module", "load_notebook_code", "ricker",
    "zscore_fit", "zscore", "to_physical",
    "compute_metrics", "format_metrics", "uq_metrics",
]