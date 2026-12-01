# -*- coding: utf-8 -*-
"""反演方法的双模式接口：训练（train）与评估（eval）。

设计原则
--------
深度学习方法天然分两段，两段依赖的东西完全不同：

**训练模式**（:class:`TrainableMethod`）
    需要训练集、损失函数、优化器、调度器、早停。产出权重文件。
    只在开发阶段用，与正式实验结果无关。

**评估模式**（:class:`Evaluator`）
    只需要**网络结构 + 权重**。不含损失、不含优化器、不反向传播。
    可完全离线运行，是正式实验与部署使用的唯一模式。

因此每个方法目录下有：

```
methods/<name>/
├── model.py      网络结构（两模式共用，纯前向定义）
├── train.py      训练：损失、优化器、循环（仅训练期用）
├── evaluator.py  评估：加载权重 → 前向 → 三参数剖面（无损失）
└── config.yaml   超参与权重路径
```

关键约定：``model.py`` 不得 import 任何损失或优化器相关代码，
保证评估模式可以只依赖 ``model.py`` + 权重离线运行。
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

# ================================================================ 常量
PARAMS = ("vp", "vs", "rho")
PARAM_UNIT = {"vp": "m/s", "vs": "m/s", "rho": "g/cm^3"}

MODE_TRAIN = "train"
MODE_EVAL = "eval"


# ================================================================ 输入
@dataclass
class InversionInput:
    """统一输入：地震角道集 + 三参数低频模型。

    Attributes
    ----------
    gathers : ndarray
        ``(n_angles, nz, nx)`` 角度道集。深度域时 nz 为深度采样数，
        时间域时为时间采样数。
    lowfreq : dict[str, ndarray]
        ``{"vp","vs","rho"} -> (nz, nx)``，物理量纲。
    angles : list[float]
        入射角（度）。
    dz : float
        深度采样间隔（m）。**深度域数据的采样间隔**。
    dx : float
        道间距（m）。
    dt : float | None
        时间采样间隔（s）。时间域数据才有效；深度域时为 ``None``。
    axis : str
        ``"depth"`` 或 ``"time"``，标明道集的纵向轴。
    truth : dict[str, ndarray] | None
        真值，仅合成数据提供。
    name : str
        数据集名。
    """

    gathers: np.ndarray
    lowfreq: dict[str, np.ndarray]
    angles: list[float]
    dz: float
    dx: float
    dt: float | None = None
    axis: str | None = None
    truth: dict[str, np.ndarray] | None = None
    name: str = "unknown"
    # 归一化统计量（norm_stats.json 的内容）。给出时统一按它归一化/
    # 反归一化；为 None 时退化为逐道低频统计量（旧行为，不推荐）。
    stats: dict | None = None
    # gathers 是否已是物理量纲（未归一化）。归一化流程含分位数裁剪与 log1p
    # 压缩，二者都不可逆——裁剪会把强反射削平。解析方法需要完整振幅时用
    # 原始道集（as_input(raw_seismic=True)）。
    gathers_physical: bool = False
    # 实验数据集的 meta.json（angles / dz / dx / wavelet …）。解析方法要用
    # wavelet 块里记录的**生成时**参数（f0、velocity_used、half_width），
    # 不能自己按低频中位数估——否则子波形状与数据不一致。
    meta: dict | None = None

    def __post_init__(self):
        # axis 未显式给出时按 dt/dz 推断
        if self.axis is None:
            self.axis = "time" if self.dt else "depth"

    @property
    def shape(self) -> tuple[int, int]:
        return self.gathers.shape[1:]

    @property
    def n_angles(self) -> int:
        return self.gathers.shape[0]

    @property
    def sample_interval(self) -> float:
        """纵向采样间隔，按 axis 返回 dz 或 dt。"""
        if self.axis == "time":
            return float(self.dt or 0.0)
        return float(self.dz)

    @property
    def is_depth(self) -> bool:
        return self.axis == "depth"

    @property
    def axis_label(self) -> str:
        return "Depth (km)" if self.is_depth else "Time (s)"

    # ------------------------------------------------------------ 张量化
    def to_tensor(self, device: str = "cpu", with_lowfreq: bool = True):
        """组装为网络输入张量。

        ``with_lowfreq=True`` 时通道数 = n_angles + 3（道集 + 三参数低频），
        这是统一基线要求的输入形式。
        """
        import torch

        parts = [self.gathers]
        if with_lowfreq:
            for i, k in enumerate(PARAMS):
                lf = np.asarray(self.lowfreq[k], dtype=np.float32)
                if self.stats is not None:
                    # 低频转入归一化域，与道集量纲一致
                    m = float(np.array(self.stats["target"]["mean"])[i])
                    sd = float(np.array(self.stats["target"]["std"])[i])
                    lf = (lf - m) / sd
                parts.append(lf[None])
        x = np.concatenate(parts, axis=0)
        return torch.from_numpy(x[None].astype(np.float32)).to(device)

    @property
    def in_channels(self) -> int:
        """道集 + 三参数低频的通道数。"""
        return self.n_angles + len(PARAMS)


# ================================================================ 输出
@dataclass
class InversionResult:
    """统一输出：三参数剖面。

    ``mean`` 必填且为物理量纲；其余为可选。
    """

    mean: dict[str, np.ndarray]
    std: dict[str, np.ndarray] | None = None
    # 不确定性的两分量（标准差）：仅有能力分解的方法提供
    aleatoric: dict[str, np.ndarray] | None = None
    epistemic: dict[str, np.ndarray] | None = None
    experts: np.ndarray | None = None
    gating: np.ndarray | None = None
    gating_prior: np.ndarray | None = None
    metrics: dict[str, dict[str, float]] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> "InversionResult":
        shapes = set()
        for k in PARAMS:
            if k not in self.mean:
                raise ValueError(f"{self.meta.get('method')}: 缺少参数 {k}")
            arr = np.asarray(self.mean[k])
            if arr.ndim != 2:
                raise ValueError(f"{k} 应为 2D，实际 {arr.ndim}D")
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"{k} 含 NaN/Inf")
            shapes.add(arr.shape)
        if len(shapes) != 1:
            raise ValueError(f"三参数形状不一致: {shapes}")

        if self.std is not None:
            for k in PARAMS:
                if self.std[k].shape != self.mean[k].shape:
                    raise ValueError(f"{k} 的 std 形状与 mean 不符")
                if np.any(np.asarray(self.std[k]) < 0):
                    raise ValueError(f"{k} 的 std 有负值")

        for name in ("aleatoric", "epistemic"):
            part = getattr(self, name)
            if part is not None:
                for k in PARAMS:
                    if part[k].shape != self.mean[k].shape:
                        raise ValueError(f"{k} 的 {name} 形状与 mean 不符")

        if self.gating is not None:
            s = self.gating.sum(axis=0)
            if not np.allclose(s, 1.0, atol=1e-3):
                raise ValueError(f"gating 未归一化 [{s.min():.4f}, {s.max():.4f}]")
        return self

    @property
    def has_uq(self) -> bool:
        return self.std is not None

    def summary(self) -> str:
        nz, nx = next(iter(self.mean.values())).shape
        tags = []
        if self.has_uq:
            tags.append("UQ")
        for name in ("aleatoric", "epistemic"):
            part = getattr(self, name)
            if part is not None:
                for k in PARAMS:
                    if part[k].shape != self.mean[k].shape:
                        raise ValueError(f"{k} 的 {name} 形状与 mean 不符")

        if self.gating is not None:
            tags.append(f"K={self.gating.shape[0]}")
        return (f"{self.meta.get('method','?')} @ {self.meta.get('dataset','?')}"
                f": {nz}x{nx}" + (f" [{', '.join(tags)}]" if tags else ""))


# ================================================================ 评估模式
class Evaluator(ABC):
    """评估模式：只依赖网络结构与权重。

    子类实现 :meth:`build_model`（建网络）与 :meth:`forward`（前向）。
    基类负责权重加载、设备管理、结果校验。

    本类**不包含**任何损失函数、优化器或反向传播逻辑。
    """

    name: str = "base"
    provides_uq: bool = False
    provides_moe: bool = False
    in_channels: int | None = None      # None 表示由输入决定

    # ------------------------------------------------------------ 标准声明
    # 见 inverse/STANDARD.md §8：偏离标准的项必须登记在这里。
    standard: str = "v1"
    deviations: list[str] = []

    # ------------------------------------------------------------ 滑窗拼接
    # 见 inverse/STANDARD.md §4：评估几何必须与训练一致。
    # 训练用 radius=7 的滑窗，评估也必须逐道滑窗、只取中心列。
    # 置 None 表示整剖面一次前向（仅供调试，不得用于正式指标）。
    window_radius: int | None = 7
    window_batch: int = 16              # 一次前向的窗口数

    def __init__(self, weights: str | Path | None = None,
                 device: str = "cpu", cfg: dict | None = None):
        self.weights = weights
        self.device = device
        self.cfg = cfg or {}
        self._model = None
        self._loaded = False

    # ------------------------------------------------------------ 必须实现
    @abstractmethod
    def build_model(self):
        """构建网络结构（不加载权重）。"""

    @abstractmethod
    def forward(self, model, x):
        """纯前向：返回模型原始输出张量 ``(N, C, H, W)``。"""

    # ------------------------------------------------------------ 生命周期
    def load(self) -> "Evaluator":
        """构建网络、加载权重、移到设备上。权重缺失时抛错。"""
        if not self.weights:
            raise FileNotFoundError(f"{self.name}: 评估模式必须提供权重路径")
        self._model = self.build_model()
        self._load_state(self.weights)
        self._model.to(self.device)          # 与输入张量同设备
        self._model.eval()
        self._loaded = True
        return self

    def _load_state(self, path: str | Path) -> None:
        """加载权重；**先验 buffer 一律以权重里的为准**。

        为什么：先验（GMM 组分均值 + 全协方差）是训练时的选择，存在权重里。
        若评估端按默认参数重建模型，buffer 形状可能与权重不符（对角 (K,3) vs
        全协方差 (K,3,3)），或者内容不同却形状相同——后者更危险，会静默用错
        先验。所以这里把先验键单独取出，按名字直接写进模型，不走形状校验。
        """
        import torch
        state = torch.load(path, map_location="cpu")
        state = state.get("state_dict", state.get("model", state))

        prior_keys = [k for k in state if k.split(".")[-1].startswith("prior_")]
        main = {k: v for k, v in state.items() if k not in prior_keys}

        missing, unexpected = self._model.load_state_dict(main, strict=False)
        # 先验键是单独写入的，不该算作"缺失"
        missing = [m for m in missing if not m.split(".")[-1].startswith("prior_")]
        if missing:
            raise RuntimeError(f"{self.name}: 权重缺少 {len(missing)} 个张量，"
                               f"如 {list(missing)[:3]}")

        for key in prior_keys:
            obj, _, leaf = key.rpartition(".")
            target = self._model
            for part in obj.split(".") if obj else []:
                target = getattr(target, part)
            if leaf in target._buffers:          # 形状可能不同，先摘掉再注册
                del target._buffers[leaf]
            target.register_buffer(leaf, state[key].clone())

    # ------------------------------------------------------------ 单窗前向
    def _forward(self, chunk):
        """一个窗口批的前向，返回字典，**各张量的道轴在最后一维**。

        Parameters
        ----------
        chunk : (n_win, C, H, W_win)
            连续若干个窗口。

        Returns
        -------
        dict[str, Tensor]
            ``{"mean": (n_win, 3, H, W_win)}``；需要额外输出的方法（标准差、
            专家、门控）在这里追加键，形状中 ``W_win`` 必须是最后一维。
        """
        return {"mean": self.forward(self._model, chunk)}

    # ------------------------------------------------------------ 主方法
    def predict(self, data: InversionInput) -> InversionResult:
        """评估：滑窗拼接 → 反归一化 → 三参数剖面。"""
        if not self._loaded:
            self.load()
        buf = self._infer_windowed(data)
        return self._postprocess(buf, data)

    def _infer_windowed(self, data: InversionInput) -> dict[str, np.ndarray]:
        """按训练几何做滑窗推理并拼接，返回各输出的完整剖面。

        每条道以其为中心取宽 ``2·radius+1`` 的窗口，边界 ``reflect`` 填充，
        每窗一次前向，**只取中心列**，再按道号铺回。这样网络看到的空间
        上下文与训练时一致，两种口径才可比（``STANDARD.md`` §4）。
        """
        import torch
        import torch.nn.functional as F

        x = data.to_tensor(self.device, with_lowfreq=self.cfg.get(
            "use_lowfreq", True))                   # (1, C, H, W)
        n_w = x.shape[-1]
        radius = self.window_radius

        if not radius or n_w < 2:                   # 整剖面前向（调试用）
            with torch.no_grad():
                out = self._forward(x)
            return {k: v[0].detach().cpu().numpy() for k, v in out.items()}

        radius = int(radius)
        # reflect 模式对 4D 张量要求给出 4 元组：只横向（W）补，纵向（H）补 0
        padded = F.pad(x, (radius, radius, 0, 0), mode="reflect")
        win = padded.unfold(-1, 2 * radius + 1, 1)[0]   # (C, H, n_w, 2r+1)
        win = win.permute(2, 0, 1, 3).contiguous()      # (n_w, C, H, 2r+1)

        h_in, w_in = win.shape[2], win.shape[3]
        buf: dict[str, np.ndarray] = {}
        for lo in range(0, n_w, self.window_batch):
            hi = min(lo + self.window_batch, n_w)
            chunk = win[lo:hi].to(self.device)
            with torch.no_grad():
                out = self._forward(chunk)
            for key, val in out.items():
                # 多数方法输出整窗宽度，取中心列；少数方法（如 TCN）模型内部
                # 已经把窗口压成中心道，最后一维长为 1。两种情形分别处理，
                # 不能先按 W 补齐再去索引中心列——那会取到补出来的零。
                if val.shape[-1] == 1:
                    val = self._align_like(val, h_in, 1)
                    centre = val[..., 0]
                else:
                    val = self._align_like(val, h_in, w_in)
                    centre = val[..., radius]
                centre = centre.detach().cpu().numpy()
                centre = np.moveaxis(centre, 0, -1)          # (..., H, b)
                if key not in buf:
                    buf[key] = np.empty(centre.shape[:-1] + (n_w,),
                                        dtype=np.float32)
                buf[key][..., lo:hi] = centre
        return buf

    @staticmethod
    def _align_like(val, h: int, w: int):
        """把输出张量的 ``(H, W)`` 对齐到输入窗口尺寸。

        个别网络的解码器上采样后尺寸会与输入差 1~2（如 ``2L`` vs ``2L-1``），
        而中心列提取要求尺寸严格一致。这里裁掉或补齐尾部，保证中心列索引
        ``radius`` 始终对应窗口中心那道。
        """
        import torch.nn.functional as F

        dh, dw = val.shape[-2] - h, val.shape[-1] - w
        if dh > 0:
            val = val[..., :h, :]
        if dw > 0:
            val = val[..., :w]
        ph, pw = max(-dh, 0), max(-dw, 0)
        if ph or pw:
            val = F.pad(val, (0, pw, 0, ph))
        return val

    def _postprocess(self, buf: dict[str, np.ndarray],
                     data: InversionInput) -> InversionResult:
        """把滑窗拼接后的归一化输出还原为三参数物理剖面。

        训练标签是**归一化真值** ``target_norm``，网络直接回归它，所以还原
        只需反归一化一步（``STANDARD.md`` §5）：

            m_phys = y * std + mean

        **不再叠加低频模型**。低频模型已经作为输入通道喂给网络，若在这里
        再加一次，低频分量会被算两遍，预测的整体形态会退化成低频模型本身。

        统计量取 ``data.stats`` 里的 **target 全局统计量**（逐参数
        ``mean`` / ``std``），不用逐道统计量——逐道基准会让不同道的输出被
        放大不同倍数。

        Parameters
        ----------
        buf : dict[str, ndarray]
            :meth:`_infer_windowed` 的输出。``"mean"`` 必填，形状
            ``(3, H, W)``；``"std"`` ``(3, H, W)``、``"experts"``
            ``(K, 3, H, W)``、``"gating"`` ``(K, H, W)`` 可选。
        """
        y = np.asarray(buf["mean"], dtype=np.float64)
        stats = data.stats

        def _scales(i: int, k: str) -> tuple[float, float]:
            if stats is not None:
                return (float(np.array(stats["target"]["mean"])[i]),
                        float(np.array(stats["target"]["std"])[i]))
            lf = np.asarray(data.lowfreq[k], dtype=np.float64)
            return float(lf.mean()), float(lf.std())

        means = {}
        for i, k in enumerate(PARAMS):
            m, sd = _scales(i, k)
            means[k] = (y[i] * sd + m).astype(np.float32)

        def _scale_map(key):
            """把归一化域的标准差按 target 的 std 放大成物理量纲。"""
            if buf.get(key) is None:
                return None
            arr = np.asarray(buf[key], dtype=np.float64)
            return {k: (arr[i] * _scales(i, k)[1]).astype(np.float32)
                    for i, k in enumerate(PARAMS)}

        stds = _scale_map("std")
        aleatoric = _scale_map("aleatoric")
        epistemic = _scale_map("epistemic")

        radius = self.window_radius
        return InversionResult(
            mean=means, std=stds,
            aleatoric=aleatoric, epistemic=epistemic,
            experts=(np.asarray(buf["experts"], dtype=np.float32)
                     if buf.get("experts") is not None else None),
            gating=(np.asarray(buf["gating"], dtype=np.float32)
                    if buf.get("gating") is not None else None),
            meta={"method": self.name, "dataset": data.name,
                  "mode": MODE_EVAL,
                  "norm": "global" if stats else "per-trace",
                  "protocol": (f"win{2 * int(radius) + 1}_center"
                               if radius else "full"),
                  "standard": self.standard,
                  "deviations": list(self.deviations)})

    def __call__(self, data: InversionInput) -> InversionResult:
        return self.predict(data).validate()

    # ------------------------------------------------------------ 自检
    def describe(self) -> dict:
        n_par = (sum(p.numel() for p in self._model.parameters())
                 if self._model is not None else None)
        return {
            "name": self.name,
            "mode": MODE_EVAL,
            "provides_uq": self.provides_uq,
            "provides_moe": self.provides_moe,
            "in_channels": self.in_channels,
            "params": n_par,
            "weights": str(self.weights) if self.weights else None,
        }


# ================================================================ 训练模式
class TrainableMethod(ABC):
    """训练模式：网络 + 损失 + 优化器。

    与 :class:`Evaluator` 复用同一套网络结构（``build_model``），
    但额外定义损失与训练循环。训练完成后产出权重，交给 Evaluator。
    """

    name: str = "base"
    provides_uq: bool = False
    provides_moe: bool = False

    def __init__(self, cfg: dict | None = None, device: str = "cuda"):
        self.cfg = cfg or {}
        self.device = device

    # ------------------------------------------------------------ 必须实现
    @abstractmethod
    def build_model(self):
        """与 Evaluator 共用同一网络结构定义。"""

    @abstractmethod
    def compute_loss(self, pred, target, **kwargs):
        """损失函数。返回标量 loss 与用于日志的分项字典。"""

    # ------------------------------------------------------------ 优化器
    def build_optimizer(self, model):
        import torch
        lr = float(self.cfg.get("lr", 1e-4))
        wd = float(self.cfg.get("weight_decay", 1e-5))
        return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)

    def build_scheduler(self, optimizer):
        import torch
        if not self.cfg.get("scheduler"):
            return None
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=int(self.cfg.get("epochs", 100)))

    # ------------------------------------------------------------ 训练期增强
    def augment_batch(self, x, y):
        """训练期的批量增强钩子（默认不变）。子类可覆写。

        基类标准训练循环在 `opt.zero_grad()` 之前调用它，因此子类不必为了
        加一个数据增强就去覆写整个 `fit`。Geo-MILE 与 Geo-VBMILE 共用同一个
        "横向翻转"增强，保证两者的对比只差目标函数。
        """
        return x, y

    # ------------------------------------------------------------ 训练循环
    #: 基类训练循环支持断点续训与 NaN 早停。覆写 `fit` 的方法需显式声明
    #: `supports_resume = False`，否则运行器的 `--resume` 会传进它们不认识的
    #: 参数。目前只有 xLSTM（用基类循环）需要这个能力。
    supports_resume = True

    def fit(self, train_loader, val_loader=None, epochs: int | None = None,
            out_path: str | Path | None = None,
            resume: bool = False) -> Path | None:
        """标准训练循环。返回保存的权重路径。

        三种保护
        --------
        ``--resume``
            从 ``<out_path>.ckpt`` 接着训练（含优化器状态、轮次、best）。
            断点每 ``cfg["ckpt_every"]`` 轮（默认 10）写一次，训练正常结束时
            再写一次；中途断电/手动杀进程最多丢这么多轮。
        ``NaN 早停``
            训练或验证损失一旦变成 NaN/Inf 就停下，**不覆盖**已有的 best 权重，
            也不再写断点（避免把发散后的权重存成可恢复的断点）。
        ``best 跟踪``
            权重只在验证损失变好时落盘，早停不会破坏最好的那一份。
        """
        import math

        import torch

        epochs = epochs or int(self.cfg.get("epochs", 100))
        model = self.build_model().to(self.device)
        opt = self.build_optimizer(model)
        sched = self.build_scheduler(opt)
        best = float("inf")

        ckpt_path = (Path(out_path).with_suffix(".ckpt")
                     if out_path is not None else None)
        ckpt_every = max(int(self.cfg.get("ckpt_every", 10)), 1)
        start_ep = 0

        if resume and ckpt_path is not None and ckpt_path.exists():
            ck = torch.load(ckpt_path, map_location=self.device)
            model.load_state_dict(ck["model"])
            if ck.get("optimizer") is not None:
                opt.load_state_dict(ck["optimizer"])
            best = float(ck.get("best", float("inf")))
            start_ep = int(ck.get("epoch", 0))
            print(f"  [resume] {ckpt_path.name}：已完成 {start_ep}/{epochs} 轮，"
                  f"best={best:.6f}")
            if start_ep >= epochs:
                print("  已到目标轮数，无需继续")
                return Path(out_path) if out_path else None
        elif resume:
            print(f"  [resume] 未找到断点 {ckpt_path}，从头开始")

        done = start_ep          # 已完成的轮数
        last_ckpt = start_ep     # 上次写断点时的轮数
        diverged = False

        for ep in range(start_ep, epochs):
            model.train()
            total = 0.0
            for batch in train_loader:
                x = batch[0].to(self.device)
                y = batch[1].to(self.device)
                # 三元组时第三项是 mask（井位标记），只在井位算损失
                mask = batch[2].to(self.device) if len(batch) > 2 else None

                x, y = self.augment_batch(x, y)
                opt.zero_grad()
                pred = model(x)
                loss, parts = self.compute_loss(pred, y, mask=mask)
                loss.backward()
                opt.step()
                total += float(loss)

            avg = total / max(len(train_loader), 1)
            if not math.isfinite(avg):
                print(f"  [停止] 第 {ep + 1} 轮训练损失 = {avg}（发散）。"
                      f"保留 best 权重，不写断点")
                diverged = True
                break

            if val_loader is not None:
                v = self.validate(model, val_loader)
                if not math.isfinite(v):
                    print(f"  [停止] 第 {ep + 1} 轮验证损失 = {v}（发散）。"
                          f"保留 best 权重，不写断点")
                    diverged = True
                    break
                if v < best and out_path:
                    best = v
                    torch.save(model.state_dict(), out_path)

            if sched:
                sched.step()
            done = ep + 1
            print(f"  epoch {done}/{epochs}  loss={avg:.4f}")

            if ckpt_path is not None and done % ckpt_every == 0:
                self._save_ckpt(ckpt_path, model, opt, done, best)
                last_ckpt = done

        # 正常结束（或不是发散）时补一份断点，保证 --resume 能接上最新进度
        if ckpt_path is not None and not diverged and done > last_ckpt:
            self._save_ckpt(ckpt_path, model, opt, done, best)

        return Path(out_path) if out_path else None

    @staticmethod
    def _save_ckpt(path, model, opt, epoch: int, best: float) -> None:
        """写断点：模型 + 优化器 + 轮次 + best（用于 ``--resume``）。"""
        import torch
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model": model.state_dict(),
                    "optimizer": opt.state_dict(),
                    "epoch": int(epoch),
                    "best": float(best)}, path)
        print(f"  [ckpt] 已写断点 {Path(path).name}（第 {epoch} 轮）")

    def validate(self, model, loader) -> float:
        """验证集损失。"""
        import torch
        model.eval()
        total = 0.0
        with torch.no_grad():
            for batch in loader:
                x = batch[0].to(self.device)
                y = batch[1].to(self.device)
                mask = batch[2].to(self.device) if len(batch) > 2 else None
                loss, _ = self.compute_loss(model(x), y, mask=mask)
                total += float(loss)
        return total / max(len(loader), 1)


__all__ = [
    "PARAMS", "PARAM_UNIT", "MODE_TRAIN", "MODE_EVAL",
    "InversionInput", "InversionResult",
    "Evaluator", "TrainableMethod",
]