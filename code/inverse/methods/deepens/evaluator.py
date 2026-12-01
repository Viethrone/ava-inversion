# -*- coding: utf-8 -*-
"""DeepEns —— 评估模式。

只依赖网络结构与权重，不含损失函数、优化器、反向传播。

输入输出
--------
``(N, 9, H, W)`` → 三参数剖面，同时给出成员间分歧：

- ``mean``：M 个成员预测的平均，``(N, 3, H, W)``
- ``std``：成员间的标准差，``(N, 3, H, W)``，即**认知不确定性**
- ``experts``：各成员自己的预测，``(N, M, 3, H, W)``，便于画分歧图

权重文件
--------
一个文件装 M 个成员的 ``state_dict``：

```python
{"members": [sd_0, sd_1, ...], "seeds": [...], "epochs": [...]}
```

这样与统一入口的单文件约定一致，不需要额外的目录扫描逻辑。
"""
from __future__ import annotations

from pathlib import Path

import torch

from ...base import Evaluator
from .model import IN_CHANNELS, OUT_CHANNELS, build_model


class DeepEnsEvaluator(Evaluator):
    """深度集成：多成员分歧作为不确定性。"""

    name = "DeepEns"
    provides_uq = True
    provides_moe = False
    in_channels = IN_CHANNELS
    out_channels = OUT_CHANNELS

    def build_model(self):
        """单个成员。多成员在 :meth:`load` 里构建。"""
        return build_model(**self.cfg.get("arch", {}))

    def forward(self, model, x):
        """单个成员的前向。"""
        return model(x)

    # ------------------------------------------------------------ 加载
    def load(self) -> "DeepEnsEvaluator":
        """构建 M 个成员并各自加载权重。"""
        if not self.weights:
            raise FileNotFoundError(f"{self.name}: 评估模式必须提供权重路径")

        payload = torch.load(Path(self.weights), map_location="cpu")
        if isinstance(payload, dict) and payload.get("members"):
            states = payload["members"]
        else:
            # 退化情形：文件里只有一个 state_dict，当作单成员集成处理
            # （M=1 时成员分歧恒为 0，仅用于接口自检）
            state = payload.get("state_dict", payload) if isinstance(
                payload, dict) else payload
            states = [state]

        self._members = []
        for i, state in enumerate(states):
            model = self.build_model()
            missing, unexpected = model.load_state_dict(state, strict=False)
            if missing:
                raise RuntimeError(
                    f"{self.name}: 第 {i} 个成员缺少 {len(missing)} 个张量，"
                    f"如 {list(missing)[:3]}")
            model.to(self.device).eval()
            self._members.append(model)

        self._model = self._members[0]      # 供基类统计参数量
        self._loaded = True
        return self

    # ------------------------------------------------------------ 前向
    def _forward(self, chunk):
        """一个窗口批：所有成员各跑一次，返回均值、标准差与各成员结果。"""
        preds = torch.stack([m(chunk) for m in self._members])  # (M, n, 3, H, W)
        return {
            "mean": preds.mean(dim=0),
            # 成员间标准差就是认知不确定性；无偏估计，M=1 时退化为 0
            "std": preds.std(dim=0, unbiased=len(self._members) > 1),
            "experts": preds.permute(1, 0, 2, 3, 4),
        }


Adapter = DeepEnsEvaluator

__all__ = ["DeepEnsEvaluator", "Adapter"]