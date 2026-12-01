# -*- coding: utf-8 -*-
"""``geovb2`` —— 主方法 Geo-VBMILE 的**独立优化实验区**（v2）。

为什么单独立项
--------------
主干 ``inverse/`` 是「12 个方法 + 统一协议 + 结果表」的**已验收基线**，
任何改动都会让已跑出来的对比表失去基准。主方法的优化属于探索性工作，
变量多、收敛慢、多数尝试会失败，因此放在这里：

- **本包不注册进** ``inverse.registry``，主干代码一行都不改
- 依赖是**单向只读**的：本包 ``import inverse.*``（数据集、滑窗协议、指标、
  不确定性审计、GMM 先验），反之永不成立。删掉 ``geovb2/`` 主干仍完整可用
- 产物写在 ``outputs/lab/geovb2/<exp>/``，与 ``outputs/experiments/`` 物理隔离
- 每条实验结论先进 ``README.md`` 的实验日志；**只有达标的实现才回写主干**

验收后再替代
------------
``code/inverse/methods/geovbmile/`` 仍是当前统一口径。当本包的某个变体在
「同种子 + win15_center + 完整测试集」下同时赢过主干基线（精度不降、校准更好）
时，才把该变体的 ``model/loss/train`` 回写主干并更新 README / STANDARD / 结果表。

用法::

    python -m geovb2.runner --variant baseline --tag base     # 复现主干基线
    python -m geovb2.runner --variant loop --tag loop1        # 修好的物理闭环
    python -m geovb2.runner --eval-only --weights <pth>       # 只评估
    python -m geovb2.diagnose_forward                          # 正演残差地板诊断
"""

__all__ = ["config", "loss", "trainer", "evaluator", "runner"]
