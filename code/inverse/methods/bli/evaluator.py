# -*- coding: utf-8 -*-
"""贝叶斯线性反演（BLI）—— 评估模式。

解析方法，**无训练环节**：给定道集与先验，后验由闭式公式直接算出。
因此本模块既是「评估」，也是「求解」，不含网络、权重、损失或优化器。

数学
----
Aki--Richards 一阶线性化，未知量为**相对变化量** ``x = (m - m0)/m0``，
``m0`` 取低频模型（低频模型即初始模型与先验中心）：

    G = block_diag([W] x n_angles) @ C @ block_diag([D] x 3)
    Sigma^-1 = (1/sigma^2) G^T G + Sigma_0^-1
    mu       = Sigma ((1/sigma^2) G^T d + Sigma_0^-1 mu_0)

其中 ``D`` 是一阶差分（反射系数是界面量），``W`` 是**零相位**子波褶积矩阵。

先验均值 ``mu_0 = 0``（相对变化量域的中心即低频模型），先验协方差为
**逐参数对角**：

    Sigma_0 = diag([std_vp^2, std_vs^2, std_rho^2]) ⊗ I

三个参数的相对偏差尺度差异很大（实测 rho 约 0.10、vs 约 0.29），
因此 ``prior_std`` 支持逐参数取值，默认为实测 95% 分位。

还原到物理量纲：``m = (1 + mu) * m0``，``std = sd_mu * |m0|``。

数据侧的三个硬要求（都踩过坑，改前先读）
----------------------------------------
1. **道集必须是物理量纲**。实验数据集存的 ``seismic.npy`` 是归一化后的
   （分位裁剪 + z-score + ``log1p`` 压缩），直接喂进解析算子会差约 19 倍，
   后验几乎不离开先验。这里优先用 ``as_input(raw_seismic=True)`` 的原始道集；
   没有时按 ``data.stats`` 反归一化。
2. **子波取数据集 ``meta.json`` 记录的生成参数**（``f0_hz`` / ``velocity_used``
   / ``half_width``）。按低频中位数估速度会得到不同长度与形状的子波。
3. **顶部 2×半宽内的数据要屏蔽**。实验数据集是从全尺寸结果里切出来的，
   顶部仍带着被裁掉的上覆界面的褶积尾巴，用裁剪后模型算不出来（实测前
   60 个采样与精确正演的相关 < 0.999）。屏蔽长度取子波主瓣 ``half//2``：
   屏蔽过多会让浅部退化成低频模型。

采样域说明
----------
实现中只有子波褶积与 Aki--Richards 系数，**不含 dt 或双程时**，因此
算子与采样域无关，可直接在**深度域**求解。

求解器在 :mod:`.model`，本模块只负责数据适配与量纲还原。
"""
from __future__ import annotations

import numpy as np

from ...base import Evaluator, InversionInput, InversionResult, PARAMS
from .closed import BayesianAVOInversion

# ================================================================ 常量

# 逐参数先验标准差：取 Marmousi 相对偏差的 95% 分位（实测）
#   exp_s30:  vp 0.167, vs 0.247, rho 0.053
#   exp_s100: vp 0.181, vs 0.288, rho 0.099
# 取两者较大值，保证先验覆盖主要分布。
DEFAULT_PRIOR_STD = (0.18, 0.29, 0.10)

#: 默认主频（Hz），与 ``forward.wavelet.DEFAULT_F0`` 一致。
#: 数据子波口径见 ``meta.json`` 的 ``wavelet`` 块，不再从这里推断。
DEFAULT_F0 = 20.0

# 噪声方差：相对**物理道集**方差的比例。
# Marmousi2 上物理道集的方差约 2.7e-3（反射系数量级），取 ratio=1 相当于
# "噪声与信号同能量"，是先验/数据两项尺度相当的粗标定。
# 实测（README §4.6）：coverage 主要由先验宽度决定，收紧 ratio 能提 vp/vs
# 但 rho 会从 0.85 掉到 0.41，故默认保持 1.0。
NOISE_RATIO = 1.0


def _build_prior_var(std: tuple[float, ...], nz: int) -> np.ndarray:
    """先验方差向量 ``(3*nz,)``。

    排列顺序为 ``[vp 全部采样, vs 全部采样, rho 全部采样]``，
    与反演实现内部 ``delta.reshape(3, nz)`` 的顺序一致。
    对角先验只需这个向量，不必构造 3T×3T 的稠密矩阵。
    """
    return np.concatenate([np.full(nz, s ** 2) for s in std])


class BLIEvaluator(Evaluator):
    """解析贝叶斯反演：逐道闭式求解，无需权重。"""

    name = "BLI"                # 版本：bli-closed（闭式高斯后验）
    solver_kind = "closed"      # "closed" | "dls"，见 dls.py
    provides_uq = True
    provides_moe = False
    in_channels = None          # 不走张量通道约定

    # 解析方法没有训练/评估口径差异：每道独立求解，天然是"逐道"的，
    # 不存在滑窗训练与整剖面推理不一致的问题（STANDARD.md §4 只约束
    # 深度学习方法）。这里显式关掉滑窗拼接，走自己的 predict。
    window_radius = None
    deviations = ("analytic_per_trace",)   # 不可变，避免类属性被就地修改

    def build_model(self):
        """本项目无网络：解析求解器就是「模型」。"""
        return BayesianAVOInversion

    def forward(self, model, x):
        raise NotImplementedError("BLI 为解析方法，请使用 predict()")

    def load(self) -> BLIEvaluator:
        """解析方法无需权重，直接标记就绪。"""
        self._cls = self.build_model()
        self._loaded = True
        return self

    # ------------------------------------------------------------ 求解
    def predict(self, data: InversionInput) -> InversionResult:
        if not self._loaded:
            self.load()

        _, nz, nx = data.gathers.shape

        # 噪声方差按数据尺度自适应：未显式给出时取道集方差的若干倍
        # 道集在存储时被归一化过（分位数裁剪 + z-score + log1p）。
        # BLI 的正演算子是**物理量纲**的（反射系数），必须先把道集还原，
        # 否则数据与算子差一到两个量级，后验几乎不离开先验——实测表现为
        # "预测≈低频模型、更新量与真值修正不相关（corr≈0）"。
        from inverse.dataset import denorm

        if getattr(data, "gathers_physical", False):
            gathers_phys = np.asarray(data.gathers, dtype=np.float64)
        elif getattr(data, "stats", None):
            gathers_phys = denorm(data.gathers, "seismic", data.stats)
        else:
            gathers_phys = data.gathers

        if "noise_var" in self.cfg:
            noise_var = float(self.cfg["noise_var"])
        else:
            noise_var = NOISE_RATIO * float(np.var(gathers_phys))

        # 逐参数先验标准差
        prior_std = self.cfg.get("prior_std", DEFAULT_PRIOR_STD)
        if np.isscalar(prior_std):
            prior_std = (float(prior_std),) * len(PARAMS)
        prior_std = tuple(float(s) for s in prior_std)

        # 子波：按物理主频定义，与 forward/ 共用一套
        wavelet = self.cfg.get("wavelet")
        if wavelet is None:
            from forward.wavelet import ricker_depth, half_width_for
            # 优先用数据集 meta.json 里记录的**生成时**子波参数：子波形状
            # 由 (f0, dz, velocity, half_width) 共同决定，自己按低频中位数
            # 估速度会得到不同长度/形状的子波，与数据对不上。
            w_meta = (getattr(data, "meta", None) or {}).get("wavelet") or {}
            v_ref = float(w_meta.get("velocity_used")
                          or np.median(data.lowfreq["vp"]))
            hw = w_meta.get("half_width")
            f0_used = float(self.cfg.get("f0", w_meta.get("f0_hz", DEFAULT_F0)))
            w = ricker_depth(f0=f0_used, dz=float(data.dz), velocity=v_ref,
                             half_width=(int(hw) if hw else None))
            m = min(nz, len(w))
            # 只截断、不补零：零相位褶积矩阵要靠子波自身长度确定半宽
            wavelet = np.asarray(w[:m], dtype=np.float64)
            w_info = {
                "f0_hz": f0_used,
                "dz_m": float(data.dz),
                "reference_velocity": v_ref,
                "half_width_samples": int(hw) if hw else int(
                    half_width_for(f0_used, float(data.dz), v_ref)),
                "length_samples": int(m),
                "source": "forward.wavelet.ricker_depth",
            }
        else:
            w_info = {"source": "cfg['wavelet'] (explicit)"}

        # 后验精度 A 与后验协方差 Σ 都与具体道集无关（G、先验、noise_var 全道相同），
        # 因此分解与标准差只在循环外算一次，循环内每道只做右端项与三角回代。
        # 逐道重建的话每道要白算一次 inv(稠密对角先验)、一次 GᵀG 与一次稠密求逆，
        # 实测占单道耗时 90% 以上。
        solver = self._cls(angles=data.angles, wavelet=wavelet,
                           prior_mean=np.zeros((len(PARAMS), nz)),
                           prior_var=_build_prior_var(prior_std, nz),
                           noise_var=noise_var)
        # 顶部 2×半宽采样的数据里含"被裁掉的上覆界面"的褶积尾巴（子波长度
        # 那么长），用裁剪后的模型怎么都算不出来——实测该段与精确正演的
        # 相关只有 0.35，其余段 0.99–1.00。把这几行数据权重置零，只保留
        # 与模型一致的部分。
        mask_top = self.cfg.get("mask_top_samples")
        if mask_top is None:
            # 屏蔽范围取**子波主瓣**（half//2）：被裁掉的上覆界面在边界处
            # 的褶积尾巴按子波包络衰减，实测前 60 个采样相关系数 < 0.999、
            # 100 采样以后 0.994–1.000。屏蔽多了会把本可辨识的浅部一起抹掉
            # （0–500 m 的 R²：屏蔽 0 → −1.59（被污染数据带偏）、45 → 0.639、
            #  90 → 0.534（退化成低频模型）、180 → 0.74 假象）。
            half = int(w_info.get("half_width_samples", 0) or 0)
            mask_top = max(half // 2, 0)
        mask_top = int(mask_top)
        if 0 < mask_top < nz:
            G = solver.G.tolil()
            rows = [a * nz + s for a in range(len(data.angles))
                    for s in range(mask_top)]
            G[rows, :] = 0.0
            solver.G = G.tocsr()
            solver._A = None
            print(f"  [BLI] 顶部 {mask_top} 个采样不参与数据项（裁掉界面的褶积尾巴）")

        solver.factorize()
        sd = np.sqrt(np.maximum(solver.posterior_diag(), 0.0))   # (3*nz,)

        means = {k: np.zeros((nz, nx), np.float32) for k in PARAMS}
        stds = {k: np.zeros((nz, nx), np.float32) for k in PARAMS}

        # DLS 版本：以闭式解为初值，在**精确 Zoeppritz** 上做阻尼最小二乘。
        # 雅可比逐道重建（随该道当前模型变化），比闭式解慢两个量级。
        dls = None
        if self.solver_kind == "dls":
            from .dls import DampedLeastSquares
            dls = DampedLeastSquares(
                angles=data.angles, wavelet=wavelet, prior_std=prior_std,
                noise_var=noise_var, nz=nz, dz=float(data.dz),
                velocity=float(w_info.get("reference_velocity", 3000.0)),
                half_width=int(w_info.get("half_width_samples", 0) or 0),
                mask_top=mask_top if 0 < mask_top < nz else 0,
                iters=int(self.cfg.get("dls_iters", 3)),
                tol=float(self.cfg.get("dls_tol", 3e-3)))
            n_conv, obj_gain, iters = 0, [], []
            progress = int(self.cfg.get("progress_every", 200))

        for ix in range(nx):
            # 低频模型：既作初始模型，也作相对变化量的基准
            m0 = {k: data.lowfreq[k][:, ix].astype(np.float64)
                  for k in PARAMS}

            delta = np.asarray(solver.solve(gathers_phys[:, :, ix]))
            delta = delta.reshape(len(PARAMS), nz)

            if dls is not None:
                # 初值有两种，**默认低频模型**（δ=0）：实测它与闭式初值落在
                # 不同盆地，低初值在 vp/vs 上更好。两者以方法名区分，见下。
                init_kind = self.cfg.get("dls_init", self.default_init)
                init = delta if init_kind == "closed" else None
                delta, info = dls.solve(m0, gathers_phys[:, :, ix],
                                        delta0=init)
                n_conv += int(info["converged"])
                obj_gain.append((info["obj0"] - info["obj"])
                                / max(info["obj0"], 1e-30))
                iters.append(int(info["iters"]))
                if progress and (ix + 1) % progress == 0:
                    print(f"  [BLI-DLS] {ix + 1}/{nx} 道，"
                          f"累计目标降幅均值 "
                          f"{100 * float(np.mean(obj_gain)):.2f}%，"
                          f"本轮 {iters[-progress:]}", flush=True)

            for i, k in enumerate(PARAMS):
                means[k][:, ix] = (1.0 + delta[i]) * m0[k]
                stds[k][:, ix] = sd[i * nz:(i + 1) * nz] * np.abs(m0[k])

        return InversionResult(
            mean=means, std=stds,
            meta={"method": self.name, "dataset": data.name,
                  "mode": "eval", "domain": data.axis,
                  "prior_std": prior_std,
                  "noise_var": noise_var,
                  "wavelet": w_info,
                  "solver": self.solver_kind,
                  "iters": iters if dls is not None else None,
                  "note": ("低频模型作初始模型与先验中心；深度域直接求解"
                           if dls is None else
                           "以闭式解为初值、在精确 Zoeppritz 上做阻尼最小二乘；"
                           f"{n_conv}/{nx} 道因目标下降 < tol 提前停，"
                           f"平均目标降幅 {100 * float(np.mean(obj_gain)):.2f}%")})


class BLIDLSEvaluator(BLIEvaluator):
    """BLI-DLS：闭式解作初值 + 精确正演上的阻尼最小二乘（见 ``dls.py``）。

    与 :class:`BLIEvaluator`（bli-closed）唯一的区别是**正演**：这里用精确
    Zoeppritz 迭代求解，把一阶线性化在强界面处的残差吸收掉。后验协方差仍
    沿用闭式解（一阶近似）——迭代解没有解析协方差。
    """

    name = "BLI-DLS"
    solver_kind = "dls"
    default_init = "lowfreq"      # 默认从低频模型出发


class BLIDLSEvaluatorClosedInit(BLIDLSEvaluator):
    """BLI-DLS 的「闭式解作初值」版本（另一种盆地，见 README「两个版本」）。"""

    name = "BLI-DLS-Closed"
    default_init = "closed"


Adapter = BLIEvaluator