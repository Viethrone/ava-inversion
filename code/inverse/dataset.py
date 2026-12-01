# -*- coding: utf-8 -*-
"""实验数据集的 PyTorch 包装。

读取 ``preprocess.prepare_experiment`` 产出的目录，按 ``splits/*.txt``
逐道取样。单样本为一道：

    x : (n_angles, nz)   归一化角道集
    y : (3, nz)          归一化三参数真值

低频模型作为额外输入时通过 ``return_low=True`` 一并返回。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent.parent.parent
DATA = ROOT / "data"

PARAMS = ("vp", "vs", "den")


class ExperimentDataset(Dataset):
    """按道索引读取实验数据集。

    Parameters
    ----------
    exp : str
        ``data/`` 下的实验目录名，如 ``exp_s30``。
    split : {"train", "val", "test"}
        使用 ``splits/<split>.txt`` 中的道索引。
    return_low : bool
        为 ``True`` 时同时返回归一化低频模型 ``(3, nz)``。
    """

    def __init__(self, exp: str = "exp_s30", split: str = "train",
                 return_low: bool = False, root: Path | None = None):
        base = (root or DATA) / exp
        if not base.exists():
            raise FileNotFoundError(f"实验目录不存在: {base}")

        self.exp = exp
        self.split = split
        self.return_low = return_low

        self.seismic = np.load(base / "seismic.npy")      # (A, nz, nx)
        self.target = np.load(base / "target.npy")        # (3, nz, nx)
        self.target_low = np.load(base / "target_low.npy")

        split_file = base / "splits" / f"{split}.txt"
        if not split_file.exists():
            raise FileNotFoundError(f"划分文件不存在: {split_file}")
        self.indices = [int(x) for x in
                        split_file.read_text(encoding="utf-8").split()]

        # 形状校验
        n_ang, nz, nx = self.seismic.shape
        if self.target.shape[1:] != (nz, nx):
            raise ValueError(
                f"seismic {self.seismic.shape} 与 target "
                f"{self.target.shape} 空间维不一致")
        if max(self.indices, default=-1) >= nx:
            raise ValueError(f"道索引 {max(self.indices)} 超出 nx={nx}")

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int):
        c = self.indices[i]
        x = torch.from_numpy(np.ascontiguousarray(self.seismic[:, :, c]))
        y = torch.from_numpy(np.ascontiguousarray(self.target[:, :, c]))
        if self.return_low:
            low = torch.from_numpy(
                np.ascontiguousarray(self.target_low[:, :, c]))
            return x, y, low
        return x, y

    def return_batch(self, n_traces: int = 8):
        """取一个小剖面作为单个训练样本。

        Returns
        -------
        x : (9, H, W) ndarray
            6 角度道集 + 3 低频参数（已归一化）。
        y : (3, H, W) ndarray
            归一化三参数标签。
        low : (3, H, W) ndarray
            归一化低频模型（供需要时使用）。
        """
        idx = self.indices[:n_traces]
        x = np.concatenate(
            [self.seismic[:, :, idx],
             np.stack([self.target_low[i][:, idx] for i in range(3)])],
            axis=0).astype(np.float32)
        y = np.stack([self.target[i][:, idx] for i in range(3)]).astype(np.float32)
        low = np.stack([self.target_low[i][:, idx] for i in range(3)]).astype(np.float32)
        return x, y, low

    def as_input(self, with_truth: bool = True,
                 max_traces: int | None = None, stride: int = 1,
                 raw_seismic: bool = False):
        """把整剖面组装成 :class:~inverse.base.InversionInput。

        道集取 `seismic`，低频取 `target_low` 反归一化到物理量纲
        （反演方法的先验是物理量纲的低频模型）。

        Parameters
        ----------
        max_traces : int, optional
            限制道数。逐道求解的方法（如 BLI）在全剖面上很慢，
            测试时可只取前若干道。
        stride : int
            抽道间隔，用于取代表性子集而不仅前几道。
        """
        from .base import InversionInput

        st = self.stats
        low_phys = denorm(self.target_low, "target", st)
        # 数据文件用 den，接口统一用 rho
        keys = ("vp", "vs", "rho")
        lowfreq = {k: low_phys[i].astype(np.float32)
                   for i, k in enumerate(keys)}

        truth = None
        if with_truth:
            t_phys = denorm(self.target, "target", st)
            truth = {k: t_phys[i].astype(np.float32)
                     for i, k in enumerate(keys)}

        meta = json.loads((DATA / self.exp / "meta.json")
                          .read_text(encoding="utf-8"))

        sl = slice(None, None, stride)
        if max_traces is not None:
            sl = slice(None, max_traces * stride, stride)

        if raw_seismic:
            # 归一化含分位数裁剪 + log1p，二者不可逆：强反射的峰值被削平过。
            # 解析方法（BLI）要完整振幅，直接读父数据集的原始 syn。
            sub = meta.get("sub_dataset")
            npz = DATA / str(sub) / f"{sub}.npz"
            if not npz.exists():
                raise FileNotFoundError(f"原始道集不存在: {npz}")
            gathers = np.load(npz)["syn"][:, :, sl].astype(np.float32)
        else:
            gathers = self.seismic[:, :, sl]

        return InversionInput(
            gathers=gathers,
            gathers_physical=bool(raw_seismic),
            lowfreq={k: v[:, sl] for k, v in lowfreq.items()},
            angles=meta.get("angles", list(range(self.seismic.shape[0]))),
            dz=float(meta.get("dz", 2.5)),
            # 抽道后相邻两道的实际间距变成 stride·dx，否则出图的横轴会标错
            dx=float(meta.get("dx", 12.5)) * stride,
            axis="depth",
            truth=({k: v[:, sl] for k, v in truth.items()}
                   if truth else None),
            name=self.exp,
            stats=st,
            meta=meta,
        )

    @property
    def stats(self) -> dict:
        """归一化统计量路径（供反归一化用）。"""
        p = (DATA / self.exp) / "norm_stats.json"
        return json.loads(p.read_text(encoding="utf-8"))


def load_stats(exp: str = "exp_s30", root: Path | None = None) -> dict:
    """读取实验的归一化统计量。

    Returns
    -------
    dict
        含 ``seismic`` / ``target`` 两组 ``mean`` / ``std`` / ``var``。
    """
    p = ((root or DATA) / exp) / "norm_stats.json"
    return json.loads(p.read_text(encoding="utf-8"))


def denorm(x: np.ndarray, key: str, stats: dict) -> np.ndarray:
    """归一化 → 物理量纲（含 log1p 压缩的逆，``compress`` > 0 时）。

    Parameters
    ----------
    x : (C, ...) ndarray
        归一化数据，第 0 维为通道。
    key : {"seismic", "target"}
        用哪一组的统计量。

    Notes
    -----
    道集的归一化是两步：先分位数裁剪 + z-score，再 ``s = sign(z)·log1p(|z|·k)``。
    只做线性逆会得到**压缩后**的振幅（量纲对、数值小得多），解析反演（如 BLI）
    直接吃这种数据会因尺度差一到两个量级而几乎不更新模型。
    """
    m = np.array(stats[key]["mean"]).reshape(-1, *([1] * (x.ndim - 1)))
    s = np.array(stats[key]["std"]).reshape(-1, *([1] * (x.ndim - 1)))
    a = np.asarray(x, dtype=np.float64) * s + m
    k = float(stats[key].get("compress", 0.0) or 0.0)
    if k > 0:
        mz = np.array(stats[key]["mean_z"]).reshape(-1, *([1] * (x.ndim - 1)))
        sz = np.array(stats[key]["std_z"]).reshape(-1, *([1] * (x.ndim - 1)))
        a = np.sign(a) * np.expm1(np.abs(a)) / k
        a = a * sz + mz
    return a.astype(np.float32)


def make_loaders(exp: str = "exp_s30", batch_size: int = 4,
                 num_workers: int = 0, return_low: bool = False
                 ) -> dict[str, DataLoader]:
    """构造 train / val / test 三个 DataLoader。"""
    out = {}
    for split in ("train", "val", "test"):
        ds = ExperimentDataset(exp, split=split, return_low=return_low)
        out[split] = DataLoader(
            ds, batch_size=batch_size,
            shuffle=(split == "train"), num_workers=num_workers)
    return out


__all__ = [
    "PARAMS", "ExperimentDataset",
    "load_stats", "denorm", "make_loaders",
]