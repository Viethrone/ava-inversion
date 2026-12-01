# -*- coding: utf-8 -*-
"""bli-closed：解析线性高斯 AVA 后验（BLI 的闭式版本）。

无网络、无权重、无损失、无优化器：正演是线性的，后验可闭式积出。

数学
----
Aki--Richards 一阶线性化，每个角度 ``θ`` 的反射系数为

    R(θ) = a·Δvp/vp + b·Δvs/vs + c·Δρ/ρ
    a = 0.5(1 + tan²θ),  b = -4k·sin²θ,  c = 0.5(1 - 4k·sin²θ),  k = (vs/vp)²

未知量取**相对变化量** ``δ = (m - m0)/m0``（``m0`` 为低频模型），
反射系数是**界面**量，所以算子含一阶差分 ``D``：

    d = G·δ + n,   G = block_diag([W] × n_angles) @ C @ block_diag([D] × 3)

``C`` 是按角度堆叠的 AVO 系数块，``D`` 是一阶差分（``(Dδ)[i] = δ[i] - δ[i-1]``，
首个采样取 0，与 ``forward.zoeppritz_pp`` 的界面约定一致），``W`` 是零相位
子波褶积矩阵。后验为闭式高斯：

    Σ⁻¹ = (1/σ²)·GᵀG + Σ₀⁻¹
    μ   = Σ·((1/σ²)·Gᵀd + Σ₀⁻¹μ₀)

``μ`` 复原成 ``(3, T)``，行序 ``[Vp, Vs, Den]``。

采样域
------
实现里只有子波褶积与 AVO 系数，**不含 dt 或双程时**，因此算子与采样域
无关，可直接在深度域求解。

与正演的对应关系（两处都出过错，改前请先读）
--------------------------------------------
1. **子波必须零相位**：``W`` 的每条对角线是常数，``W[i, j] = w[i-j+half]``，
   即子波峰值对齐到反射系数所在采样。用单边（因果）核会把整道延迟
   ``half`` 个采样（f0=20 Hz 时约 90），与 ``forward.convolve_depth``
   错开半个子波长度。改后 ``W @ x`` 与正演一致到 8e-15。
2. **必须有差分 ``D``**：模型是层内相对变化，反射系数是相邻层之差。

线性化的能力边界
----------------
一阶 Taylor 展开在**强反差界面**处失效：用真值的 ``δm`` 经雅可比正演回代，
与观测道集的相关只有 0.58–0.88、幅度差 5–6 倍（``δm`` 在强界面处可达几十
个百分点）。因此本方法的残差集中在强界面，属方法本身的限制而非实现错误，
详见 ``README.md`` §4.5–§4.6。
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from . import operators

__all__ = ["BayesianAVOInversion"]


class BayesianAVOInversion:
    """解析线性高斯 AVA 反演：逐道闭式后验。

    Parameters
    ----------
    angles : array_like, (n_angles,)
        入射角，单位为**度**；内部转为弧度。
    wavelet : ndarray
        子波系数（对称 Ricker）。按**零相位**方式使用，峰值对齐到反射系数
        所在采样，见模块说明「与正演的对应关系」。补零到道长也无妨，内部
        会截到最后一个非零抽头。
    prior_mean : ndarray, (3, T)
        先验均值，行序 ``[Vp, Vs, Den]``，内部按行优先展平。
    prior_var : ndarray, (3T,), optional
        先验方差（对角先验，推荐）。给定时不构造 3T×3T 稠密矩阵。
    prior_cov : ndarray, (3T, 3T), optional
        一般先验协方差（稠密）。``prior_var`` 与 ``prior_cov`` 二选一。
    noise_var : float
        观测噪声方差 ``σ²``。
    vs_vp_ratio : float, default 0.5
        ``vs/vp``，进入 AVO 系数的 ``k = (vs/vp)²``。

    Notes
    -----
    后验精度 ``A = (1/σ²)GᵀG + Σ₀⁻¹`` 与**具体道集无关**，整条剖面共用：
    ``precision()`` 只算一次，``factorize()`` 只分解一次，之后每道只做
    右端项与三角回代；``posterior_diag()``（后验标准差）同样只算一次。
    """

    def __init__(self, angles, wavelet, prior_mean, prior_cov=None,
                 noise_var: float = 1.0, vs_vp_ratio: float = 0.5,
                 prior_var=None, mask_top: int = 0):
        self.angles_deg = tuple(float(a) for a in angles)
        self.mask_top = int(mask_top)
        self.angles = np.radians(angles)
        self.wavelet = np.asarray(wavelet).flatten()
        self.num_angles = len(angles)
        self.T = prior_mean.shape[1]
        self.prior_mean = prior_mean.flatten()
        self.prior_var = (None if prior_var is None
                          else np.asarray(prior_var, dtype=np.float64).ravel())
        self.prior_cov = prior_cov
        if self.prior_var is None and prior_cov is None:
            raise ValueError("需要 prior_var（对角）或 prior_cov（稠密）之一")
        if self.prior_var is not None and prior_cov is not None:
            raise ValueError("prior_var 与 prior_cov 只能给一个")
        if self.prior_var is not None and self.prior_var.size != 3 * self.T:
            raise ValueError(
                f"prior_var 长度应为 3T={3 * self.T}，实际 {self.prior_var.size}")
        self.noise_var = noise_var
        self.vs_vp_ratio = vs_vp_ratio
        self.k = vs_vp_ratio ** 2
        self.G = self._build_forward_operator()
        self._A = None          # 后验精度（与数据无关）
        self._lu = None         # A 的 LU 分解
        self._diag = None       # diag(Σ)，与数据无关

    # ------------------------------------------------------------ 算子
    def _build_forward_operator(self):
        """线性正演算子 ``G``，由 :mod:`.operators` 统一构造。

        ``G`` 里已经含零相位子波褶积 ``W``、AVO 系数 ``C`` 与一阶差分 ``D``；
        三者为什么必须是这个样子，见 ``operators`` 模块说明。
        """
        return operators.linear_operator(self.angles_deg, self.wavelet,
                                         self.T, self.k, self.mask_top)

    # ------------------------------------------------------------ 求解
    def _prior_precision(self):
        """``Σ₀⁻¹``：对角先验直接取倒数，一般先验才做稠密求逆。"""
        if self.prior_var is not None:
            return sp.diags(1.0 / self.prior_var, format="csr")
        return sp.csr_matrix(np.linalg.inv(self.prior_cov))

    def precision(self):
        """后验精度 ``A = (1/σ²)GᵀG + Σ₀⁻¹``，稀疏 CSR。

        ``G``、先验、``noise_var`` 都与具体道集无关，因此整条剖面只需一次。
        """
        if self._A is None:
            self._A = ((1.0 / self.noise_var) * (self.G.T @ self.G)
                       + self._prior_precision()).tocsr()
        return self._A

    def factorize(self):
        """分解 ``A``（一次），之后 :meth:`solve` 只做三角回代。"""
        if self._lu is None:
            self._lu = spla.splu(self.precision().tocsc())
        return self

    def solve(self, seismic_data) -> np.ndarray:
        """后验均值 ``(3, T)``：共用已分解的 ``A``，每道只算右端项与回代。"""
        d = np.asarray(seismic_data).flatten()
        rhs = (1.0 / self.noise_var) * (self.G.T @ d)
        if self.prior_mean.any():
            rhs = rhs + self._prior_precision() @ self.prior_mean
        if self._lu is None:
            self.factorize()
        return self._lu.solve(rhs).reshape(3, self.T)

    def posterior_diag(self) -> np.ndarray:
        """``diag(Σ)``，``Σ = A⁻¹``，形状 ``(3T,)``。

        后验协方差与数据无关，整条剖面只算一次。用 Cholesky 求对角
        （``diag(A⁻¹) = Σ_k (L⁻¹)_{k,i}²``），比稠密求逆快且数值更稳。
        """
        if self._diag is None:
            L = np.linalg.cholesky(self.precision().toarray())
            self._diag = (np.linalg.inv(L) ** 2).sum(axis=0)
        return self._diag

    def invert(self, seismic_data, return_cov: bool = False
               ) -> tuple[np.ndarray, np.ndarray | None]:
        """闭式后验 ``(posterior_mean, posterior_cov)``（逐道一次性接口）。

        Parameters
        ----------
        seismic_data : array_like, (n_angles, T)
            观测道集，展平后按**角度优先**排列，与 ``C`` 的行顺序一致。
        return_cov : bool
            为 True 时额外返回稠密协方差 ``(3T, 3T)``。

        Returns
        -------
        posterior_mean : ndarray, (3, T)
        posterior_cov : ndarray, (3T, 3T) 或 None

        Notes
        -----
        整条剖面求逆时请用 :meth:`factorize` + :meth:`solve` +
        :meth:`posterior_diag`：``A`` 与 ``Σ`` 都与数据无关，逐道重建会白算。
        """
        posterior_mean = self.solve(seismic_data)
        posterior_cov = None
        if return_cov:
            posterior_cov = np.linalg.inv(self.precision().toarray())
        return posterior_mean, posterior_cov