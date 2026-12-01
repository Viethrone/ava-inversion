# -*- coding: utf-8 -*-
"""bli-dls：精确正演上的阻尼最小二乘（BLI 的非线性版本）。

与 ``closed.py``（**bli-closed**：Aki–Richards 一阶线性化 + 闭式高斯后验）
的区别只在"正演"这一侧：

| | bli-closed | bli-dls（本模块） |
|---|---|---|
| 正演 | 线性算子 ``G·δ`` | **精确 Zoeppritz** ``W·R(m₀(1+δ))`` |
| 求解 | 一次分解 + 每道回代 | 迭代（Gauss–Newton + LM 阻尼 + 线搜索） |
| 后验 | 解析协方差 | 只给点估计；协方差沿用闭式解（一阶近似） |
| 初值 | 不需要 | 用闭式解 |

为什么需要它
------------
一阶线性化在强界面处失效：用真值的 δm 经雅可比回代，与观测道集的相关只有
0.58–0.88、幅度差 5–6 倍（见 ``README.md`` §4.6）。本模块把线性解当起点，
再在**精确正演**上做阻尼最小二乘，把这部分非线性残差吸收掉。

目标函数（与闭式解同一个贝叶斯目标，只把正演换成精确式）

    L(δ) = ||d − W·R(m₀(1+δ))||² / σ²  +  Σ_i (δ_i / prior_std_i)²

迭代格式（Levenberg–Marquardt，阻尼加在 ``diag(JᵀJ)`` 上）

    (JᵀJ/σ² + λ·diag(JᵀJ)/σ² + Σ₀⁻¹)·Δ = Jᵀr/σ² − Σ₀⁻¹δ
    δ ← δ + α·Δ     α 由线搜索决定（要求 L 单调下降，否则加大 λ）

雅可比
------
反射系数是**界面**量，``R[i]`` 只依赖第 ``i-1``、``i`` 两层，所以 ``J`` 在模型
下标上带宽为 1。用**奇偶层扰动**把上下层导数分开：扰动偶数层时，偶数行的变化
量即"对下层"的导数、奇数行即"对上层"的导数，交换奇偶再算一次就得到另一半。
共 3 参数 × 2 次正演。

注意事项
--------
- 雅可比只在**小增量**下可信。用真值 δm 直接乘 J 会差 5–6 倍——那是线性化的
  固有限制（δm 在强界面处可达几十个百分点），不是雅可比算错。验证时应把
  δm 缩小（如 ×0.05）再比对。
- ``J`` 随该道的当前模型变化，**必须逐道重建**；这正是它比闭式解慢两个量级
  的原因（闭式解的算子与道集无关，全剖面只分解一次）。
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from . import operators

PARAMS = ("vp", "vs", "rho")
__all__ = ["DampedLeastSquares"]


class DampedLeastSquares:
    """逐道阻尼最小二乘反演（精确 Zoeppritz 正演）。

    Parameters
    ----------
    angles : sequence of float
        入射角（度）。
    wavelet : ndarray
        零相位子波。
    prior_std : tuple[float, float, float]
        逐参数相对变化的先验标准差（与闭式解一致）。
    noise_var : float
        噪声方差 ``σ²``。
    nz : int
        道长（采样点数）。
    dz, velocity : float
        深度采样间隔与子波参考速度（构造精确正演用）。
    half_width : int
        子波半宽（采样点数）。
    mask_top : int
        顶部屏蔽的采样数（裁掉界面的褶积尾巴，与闭式解同一约定）。
    iters : int
        最大迭代次数。
    lam0 : float
        初始 LM 阻尼（相对 ``diag(JᵀJ)``）。
    tol : float
        相对目标函数下降小于此值即停。
    delta_max : float
        δ 的物理护栏（默认 0.6，即 ±60%）。线搜索的试探点会被裁剪到这个
        区间内——走出量程时精确正演会抛 ``ValueError``，这里直接判该步失败。
    verbose : bool
        打印每次迭代的目标值与阻尼。
    """

    def __init__(self, angles, wavelet, prior_std, noise_var, nz, dz, velocity,
                 half_width, mask_top: int = 0, iters: int = 5,
                 lam0: float = 1e-2, tol: float = 1e-3,
                 delta_max: float = 0.6, verbose: bool = False):
        from forward import build_forward

        self.angles = tuple(float(a) for a in angles)
        self.n_angles = len(self.angles)
        self.T = int(nz)
        self.noise_var = float(noise_var)
        self.prior_std = tuple(float(s) for s in prior_std)
        self.iters, self.lam0, self.tol = int(iters), float(lam0), float(tol)
        self.verbose = bool(verbose)
        self.mask_top = int(mask_top)
        # δ 的物理护栏：|δ| ≤ delta_max，避免线性化失效时模型越界
        self.delta_max = float(delta_max)
        self.W = operators.conv_matrix(wavelet, self.T, self.mask_top)
        self.fwd = build_forward("exact", angles=self.angles, f0=20.0,
                                 dz=float(dz), velocity=float(velocity),
                                 half_width=int(half_width))

    # ------------------------------------------------------------ 正演
    def _R(self, m: dict) -> np.ndarray:
        """单道精确反射系数 ``(n_angles, T)``。"""
        r = self.fwd.reflectivity(m["vp"][:, None], m["vs"][:, None],
                                  m["rho"][:, None])
        return r[:, :, 0]

    def _pred(self, m: dict) -> np.ndarray:
        """合成道集 ``(n_angles, T)``。"""
        R = self._R(m)
        return np.stack([self.W @ R[a] for a in range(self.n_angles)])

    def _obj(self, m: dict, d: np.ndarray, delta: np.ndarray) -> float:
        r = (d - self._pred(m)).ravel()
        prior = np.concatenate([delta[i] / self.prior_std[i]
                                for i in range(len(PARAMS))])
        return float(r @ r / self.noise_var + prior @ prior)

    # ------------------------------------------------------------ 雅可比
    def jacobian(self, m: dict, m0: dict, eps: float = 1e-5) -> sp.csr_matrix:
        """``∂(W·R)/∂δ``，形状 ``(n_angles·T, 3T)``，带宽 1。

        参数化是 ``m = m0·(1+δ)``，扰动沿 **m0** 方向：``m ← m + eps·m0``，
        于是 ``∂R/∂δ = ΔR / eps``。

        装配用 COO 直接给 (行, 列, 值)：每道每个参数只贡献两条对角（本层与
        上层），总非零约 ``n_angles·3·2T``。不用稠密中间数组——那需要
        ``(n_angles·T) × 3T``（26.8M 元素 ≈ 214 MB），实测是主要耗时点。
        """
        A, T = self.n_angles, self.T
        base = self._R(m)
        rows, cols, vals = [], [], []
        for pi, p in enumerate(PARAMS):
            lower = np.zeros((A, T))
            upper = np.zeros((A, T))
            for parity in (0, 1):
                mp = {k: v.copy() for k, v in m.items()}
                idx = np.zeros(T, bool)
                idx[parity::2] = True
                mp[p][idx] = mp[p][idx] + eps * m0[p][idx]
                dr = (self._R(mp) - base) / eps
                if parity == 0:
                    lower[:, 0::2] = dr[:, 0::2]
                    upper[:, 1::2] = dr[:, 1::2]
                else:
                    lower[:, 1::2] = dr[:, 1::2]
                    upper[:, 0::2] = dr[:, 0::2]
            for a in range(A):
                r0 = a * T
                rows.append(np.arange(r0, r0 + T)); cols.append(np.arange(pi * T, (pi + 1) * T)); vals.append(lower[a])
                rows.append(np.arange(r0 + 1, r0 + T)); cols.append(np.arange(pi * T, pi * T + T - 1)); vals.append(upper[a][1:])
        J = sp.coo_matrix((np.concatenate(vals),
                           (np.concatenate(rows), np.concatenate(cols))),
                          shape=(A * T, 3 * T)).tocsr()
        return (sp.block_diag([self.W] * A, format="csr") @ J).tocsr()

    # ------------------------------------------------------------ 求解
    def solve(self, m0: dict, d_obs: np.ndarray,
              delta0: np.ndarray | None = None) -> tuple[dict, dict]:
        """从 ``delta0``（通常为闭式解）出发做阻尼最小二乘。

        Returns
        -------
        delta : ndarray, (3, T)
        info : dict
            ``iters`` 实际迭代数；``obj0`` / ``obj`` 初始与最终目标值；
            ``rel`` 最后一次被接受的相对下降；``converged`` 是否因 ``tol`` 提前停；
            ``lam`` 结束时的 LM 阻尼。
        """
        T = self.T
        delta = (np.zeros((3, T)) if delta0 is None
                 else np.asarray(delta0, dtype=np.float64).reshape(3, T).copy())
        pv = np.concatenate([(self.prior_std[i] * m0[PARAMS[i]])**2
                             for i in range(3)])
        prior_prec = sp.diags(1.0 / pv)

        def model_of(dv):
            return {k: m0[k] * (1.0 + dv[i]) for i, k in enumerate(PARAMS)}

        rel_hist = []
        lam = self.lam0
        converged = False
        obj_cur = self._obj(model_of(delta), np.asarray(d_obs), delta)
        obj0 = obj_cur
        it = 0
        for it in range(1, self.iters + 1):
            m_cur = model_of(delta)
            r = (np.asarray(d_obs) - self._pred(m_cur)).ravel()
            J = self.jacobian(m_cur, m0)
            JTJ = (J.T @ J) / self.noise_var
            dvec = delta.ravel()
            rhs = (J.T @ r) / self.noise_var - (prior_prec @ dvec)
            accepted = False
            for _ in range(4):                       # 最多放大 4 次阻尼
                A = (JTJ + lam * sp.diags(JTJ.diagonal()) + prior_prec).tocsr()
                # 共轭梯度 + Jacobi 预条件：A 是带状稀疏（带宽约子波半宽），
                # 但 3×3 参数块把有效带宽抬到 ~T，直接 LU 的填充很重
                # （实测每道 ~12 s）；CG 只做矩阵-向量乘，快一个量级。
                diag = A.diagonal()
                pre = sp.diags(1.0 / np.maximum(diag, 1e-30))
                # CG 的返回码不判失败：子问题解得粗糙只会让线搜索多试几次，
                # 真正的把关是"目标必须下降"，见下面的 else 分支。
                step, _ = spla.cg(A, np.asarray(rhs), rtol=1e-6, atol=0.0,
                                  maxiter=200, M=pre)
                step = np.asarray(step)
                for alpha in (1.0, 0.5, 0.25, 0.1):  # 线搜索
                    trial = np.clip((dvec + alpha * step).reshape(3, T),
                                    -self.delta_max, self.delta_max)
                    try:
                        obj_try = self._obj(model_of(trial), np.asarray(d_obs),
                                            trial)
                    except ValueError:               # 走出物理量程，直接判失败
                        continue
                    if obj_try < obj_cur:
                        rel = (obj_cur - obj_try) / max(obj_cur, 1e-30)
                        delta, obj_cur = trial, obj_try
                        rel_hist.append(rel)
                        lam = max(lam * 0.5, 1e-8)
                        accepted = True
                        break
                if accepted:
                    break
                lam *= 10.0
            if not accepted:                          # 连 0.1 步都降不下去：停
                break
            if rel_hist and rel_hist[-1] < self.tol:
                converged = True
                break
            if self.verbose:
                print(f"    it {it}: L={obj_cur:.4e}  rel={rel_hist[-1]:.2e}  lam={lam:.1e}")

        return delta, {"iters": it, "obj0": obj0, "obj": obj_cur,
                       "rel": rel_hist[-1] if rel_hist else 0.0,
                       "converged": converged, "lam": lam}
