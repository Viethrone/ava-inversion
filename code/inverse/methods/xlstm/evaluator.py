# -*- coding: utf-8 -*-
"""xLSTM-Unet —— 评估模式。

只依赖网络结构与权重，不含损失函数、优化器、反向传播。

``(N, 9, H, W)`` → ``(N, 3, H, W)``，与输入同尺寸。多级下采样要求两个空间维
能被 16 整除，这在网络内部补齐并在出口裁回，对外不可见。滑窗拼接与中心列
提取由基类统一处理。

CUDA Graph
----------
sLSTM 是逐步循环，每步约 600 µs 且与序列长度无关——整网八成的耗时是 kernel
启动开销而非计算。评估阶段用 CUDA Graph 把整段前向捕获成一张图，重放时没有
启动开销，实测 sLSTM 快 10.6 倍、整网约 4.5 倍。

图要求输入形状固定，因此按 ``(N, C, H, W)`` 各捕获一份并缓存。每次调用把数据
拷进静态缓冲区再重放，输出克隆一份带出（否则下次重放会覆盖）。捕获失败或
不在 CUDA 上时自动退回逐次前向，行为不变。
"""
from __future__ import annotations

import torch

from ...base import Evaluator
from .model import IN_CHANNELS, OUT_CHANNELS, build_model


class xLSTMEvaluator(Evaluator):
    """四层卷积编解码 + xLSTM 块。"""

    name = "xLSTM"
    provides_uq = False
    provides_moe = False
    in_channels = IN_CHANNELS
    out_channels = OUT_CHANNELS

    # mLSTM 的并行写法要建 (N·H, T, T) 的加权矩阵，第 1 级 T 等于整条深度，
    # 显存是平方级。基类默认每批 16 个窗口会 OOM，这里降到 4。
    window_batch = 4

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._graphs: dict = {}          # (shape, dtype) -> (graph, static_in, static_out)
        self._graph_ok = True            # 捕获失败一次后不再尝试

    def build_model(self):
        return build_model(**self.cfg.get("arch", {}))

    def forward(self, model, x):
        """``(N, 9, H, W)`` → ``(N, 3, H, W)``。"""
        return model(x)

    # ------------------------------------------------------------ 前向
    def _forward(self, chunk):
        """一个窗口批的前向；CUDA 上优先走已捕获的图。"""
        return {"mean": self._run(chunk)}

    def _run(self, x: torch.Tensor) -> torch.Tensor:
        """有图走图，否则逐次前向。"""
        use_graph = (self.cfg.get("cuda_graph", True)
                     and self._graph_ok
                     and x.is_cuda)
        if not use_graph:
            return self._model(x)

        key = (tuple(x.shape), x.dtype)
        entry = self._graphs.get(key)
        if entry is None:
            entry = self._capture(x)
            if entry is None:
                return self._model(x)
            self._graphs[key] = entry

        graph, static_in, static_out = entry
        static_in.copy_(x)
        graph.replay()
        return static_out.clone()

    def _capture(self, x: torch.Tensor):
        """为这个形状捕获一张图；失败返回 None 并永久退回逐次前向。"""
        try:
            static_in = x.detach().clone()
            # 捕获前先跑几次，让 cuDNN 选好算法、显存池预热
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream), torch.no_grad():
                for _ in range(3):
                    self._model(static_in)
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()

            graph = torch.cuda.CUDAGraph()
            with torch.no_grad():
                with torch.cuda.graph(graph):
                    static_out = self._model(static_in)

            # 自检：重放结果与逐次前向一致
            with torch.no_grad():
                graph.replay()
                replay = static_out.clone()
                eager = self._model(static_in)
            if not torch.allclose(replay, eager, atol=1e-3, rtol=1e-3):
                raise RuntimeError("CUDA Graph 重放结果与逐次前向不一致")
            print(f"  [xLSTM] 已捕获 CUDA Graph，输入 {tuple(x.shape)}")
            return graph, static_in, static_out
        except Exception as exc:                              # noqa: BLE001
            print(f"  [xLSTM] CUDA Graph 不可用，退回逐次前向: "
                  f"{type(exc).__name__}: {str(exc)[:80]}")
            self._graph_ok = False
            return None


Adapter = xLSTMEvaluator

__all__ = ["xLSTMEvaluator", "Adapter"]