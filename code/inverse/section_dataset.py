# -*- coding: utf-8 -*-
"""二维窗口数据集。

两种取窗方式
------------
- ``mode="slice"``（训练/验证/评估）：以**每一道为中心**取半径 ``radius`` 的
  窗口，宽度 ``2·radius+1``，边界用 ``reflect`` 填充。样本数 = 道数。
- ``mode="full"``：整个剖面作为单条样本。**仅供调试**，不是评估口径——
  整剖面一次前向会改变各层看到的空间上下文，与训练时不一致（见
  ``STANDARD.md`` §4）。

这与「连续块滑动」不同：后者在训练道稀疏时只能切出极少窗口，而前者让
**每一道都成为窗口中心**。

默认 ``radius=7``（窗宽 15）。

归一化
------
全部在归一化域：

- 输入：归一化道集 + 归一化低频
- 标签：归一化真值（不是残差）
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

PARAMS = ("vp", "vs", "rho")
DATA = Path(__file__).resolve().parents[2] / "data"


class SectionDataset(Dataset):
    """二维剖面数据集，支持 slice / full 两种模式。

    Parameters
    ----------
    exp : str
        实验数据集名。
    split : {"train", "val", "test"}
        使用哪一份道索引。``slice`` 模式下每条索引道都是一个样本。
    mode : {"slice", "full"}
        ``slice`` 以每道为中心取窗；``full`` 用整剖面。
    radius : int
        窗口半径（道数）。窗宽 = ``2·radius+1``。
    pad : str
        边界填充方式，默认 ``reflect``（与参考实现一致）。
    """

    def __init__(self, exp: str = "exp_s30", split: str = "train",
                 mode: str = "slice", radius: int = 7,
                 pad: str = "reflect"):
        base = DATA / exp
        if not base.exists():
            raise FileNotFoundError(f"实验目录不存在: {base}")

        self.exp = exp
        self.split = split
        self.mode = mode
        self.radius = int(radius)
        self.pad = pad

        if mode not in ("slice", "full"):
            raise ValueError(f"mode 必须是 'slice' 或 'full'，实际 {mode!r}")

        self.seismic = np.load(base / "seismic.npy")        # (A,H,W)
        self.target = np.load(base / "target.npy")          # (3,H,W)
        self.target_low = np.load(base / "target_low.npy")  # (3,H,W)

        idx_file = base / "splits" / f"{split}.txt"
        if not idx_file.exists():
            raise FileNotFoundError(f"划分文件不存在: {idx_file}")
        self.indices = [int(x) for x in
                        idx_file.read_text(encoding="utf-8").split()]

        self.meta = json.loads((base / "meta.json").read_text(encoding="utf-8"))
        self.nz = self.seismic.shape[1]

    def __len__(self) -> int:
        # full 模式只有一条样本
        return 1 if self.mode == "full" else len(self.indices)

    def _window(self, cube: np.ndarray, trace: int) -> np.ndarray:
        """以 ``trace`` 为中心取窗，边界 reflect 填充。"""
        r = self.radius
        w = cube.shape[-1]
        lo, hi = max(0, trace - r), min(w, trace + r + 1)
        left, right = max(0, r - trace), max(0, trace + r + 1 - w)

        widths = [(0, 0)] * cube.ndim
        widths[-1] = (left, right)
        return np.pad(cube[:, :, lo:hi], widths, mode=self.pad).astype(np.float32)

    def __getitem__(self, i: int):
        """返回 ``(x, y, mask)``，均为 ``(C, H, W)`` 布局（见 ``STANDARD.md`` §1）。

        ``H`` 是深度采样（纵向），``W`` 是道号（横向）。数据文件本身就是
        ``(C, H, W)``，**不做转置**。
        """
        if self.mode == "full":
            seis = self.seismic.astype(np.float32)      # (A, H, W)
            tgt = self.target.astype(np.float32)
            low = self.target_low.astype(np.float32)

            n_h, n_w = seis.shape[1], seis.shape[2]
            mask = np.zeros((1, n_h, n_w), dtype=np.float32)
            for tr in self.indices:
                mask[0, :, tr] = 1.0                    # 井位列整列标记
        else:
            tr = self.indices[i]
            seis = self._window(self.seismic, tr)       # (A, H, W_win)
            tgt = self._window(self.target, tr)
            low = self._window(self.target_low, tr)

            n_h, n_w = seis.shape[1], seis.shape[2]
            mask = np.zeros((1, n_h, n_w), dtype=np.float32)
            mask[0, :, n_w // 2] = 1.0                  # 中心井位列

        x = np.concatenate([seis, low], axis=0)         # (A+3, H, W)
        x = np.ascontiguousarray(x, dtype=np.float32)
        tgt = np.ascontiguousarray(tgt, dtype=np.float32)
        mask = np.ascontiguousarray(mask, dtype=np.float32)

        return (torch.from_numpy(x),        # (A+3, H, W)
                torch.from_numpy(tgt),      # (3, H, W)
                torch.from_numpy(mask))     # (1, H, W)

    def center_trace(self, i: int) -> int:
        """第 i 个样本的中心道索引（full 模式返回 -1）。"""
        return -1 if self.mode == "full" else self.indices[i]


def make_section_loaders(exp: str = "exp_s30", radius: int = 7,
                         batch_size: int = 2, num_workers: int = 0
                         ) -> dict[str, DataLoader]:
    """构造 train / val / test 三个 DataLoader。

    train / val 用 ``slice``（每道一个窗口），test 用 ``full``（整剖面）。
    """
    out = {}
    for split in ("train", "val"):
        ds = SectionDataset(exp, split=split, mode="slice", radius=radius)
        out[split] = DataLoader(ds, batch_size=batch_size,
                                shuffle=(split == "train"),
                                num_workers=num_workers)

    ds_full = SectionDataset(exp, split="test", mode="full")
    out["test"] = DataLoader(ds_full, batch_size=1, shuffle=False,
                             num_workers=num_workers)
    return out


__all__ = ["SectionDataset", "make_section_loaders"]