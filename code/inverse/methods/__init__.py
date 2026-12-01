# -*- coding: utf-8 -*-
"""各反演方法的实现。

每个子包提供 ``adapter.py``，内含继承 :class:`inverse.base.BaseInverter`
的适配器类，并在 ``__init__.py`` 中导出为 ``Adapter``。

目录
----
传统方法
    ``bli``          贝叶斯线性反演（解析高斯后验）
确定性深度方法
    ``cnn``          单网络直接映射
    ``tcn``          时间卷积网络
    ``unet_gru``     U-Net + GRU 级联
    ``xlstm``        扩展长短期记忆网络
    ``wgan``         生成对抗网络
    ``geo_mile``     地质引导混合专家（确定性版）
不确定性方法
    ``geovbmile``    本文方法（变分贝叶斯混合专家）
    ``deepens``      深度集成
    ``evidential``   证据回归
    ``nsp``          无采样预测
"""
from __future__ import annotations

import pkgutil

__all__ = ["available"]


def available() -> list[str]:
    """列出已实现的方法子包名。"""
    return sorted(m.name for m in pkgutil.iter_modules(__path__)
                  if not m.name.startswith("_"))