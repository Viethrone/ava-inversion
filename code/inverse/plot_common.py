# -*- coding: utf-8 -*-
"""反演结果成图的公共底座。

只放"三张图都要用"的极小的东西：切到无界面后端、算剖面的公里坐标范围。
具体成图逻辑仍在各自模块里（``plot_section`` / ``plot_uncertainty`` /
``plot_experts``），互不依赖。

之所以单独一个文件：这三处原本各写了一份完全相同的 ``_setup``，其中两处还各写
了一份完全相同的 ``_extent``。改其中一处忘改另外两处时，图上会出现坐标不一致
而没有任何报错。
"""
from __future__ import annotations

import numpy as np


def setup_agg():
    """切到 Agg 后端并返回 ``pyplot``。

    必须在任何 pyplot 导入之前调用（服务器无显示器时用 ``Agg`` 才不会阻塞）。
    延迟导入是为了让 ``import inverse`` 本身不依赖 matplotlib。
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def section_extent(data, n_h: int, n_w: int) -> tuple[float, float, float, float]:
    """由 ``InversionInput`` 的网格间距算出 ``imshow`` 的 ``extent``（公里）。

    返回 ``(x0, x1, z1, z0)``，配合 ``origin="upper"``：横轴为横向距离、纵轴为
    深度且向下增大。``data.dz`` / ``data.dx`` 单位是米。
    """
    x_km = np.arange(n_w) * data.dx / 1000.0
    z_km = n_h * data.dz / 1000.0
    return (x_km[0], x_km[-1], z_km, 0.0)


__all__ = ["setup_agg", "section_extent"]