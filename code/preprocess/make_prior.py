# -*- coding: utf-8 -*-
"""从井数据拟合 GMM 先验，并生成空间门控先验图。

预处理环节，不属于任何方法的训练/评估代码。产出 ``data/<exp>/prior_gmm.npz``：

| 键 | 形状 | 含义 |
|----|------|------|
| ``means`` | ``(K, 3)`` | 井样本 GMM 的分量均值（归一化空间） |
| ``covariances`` | ``(K, 3, 3)`` | 收缩后的分量协方差 |
| ``weights`` | ``(K,)`` | 混合权重 |
| ``spatial`` | ``(K, H, W)`` | 低频模型逐像素的专家概率，行和为 1 |
| ``perm`` | ``(K,)`` | 低频簇到井分量的 Hungarian 排列 |
| ``well_traces`` | ``(n,)`` | 参与拟合的道号 |

为什么在预处理里做
------------------
先验只由**训练井与该工区的低频模型**决定，与网络结构和训练过程无关；把它
放在这里，方法代码就只负责"读先验"，换工区时重跑本脚本即可。

两个 GMM
--------
1. 井样本 GMM：在归一化空间对井位真值 (N, 3) 拟合，``full`` 协方差 + 收缩
   （``(1-s)·Σ_k + s·Σ_global + eps·I``，取 ``s=0.1``），避免小样本下奇异。
2. 低频 cube GMM：对低频模型 ``(3, H, W)`` 展平后拟合，再用 **Hungarian**
   按均值距离把低频簇排到井分量的顺序上，逐像素取后验即为空间先验。

两个 GMM 的分量数必须一致（``K``），否则无法对齐。
"""
from __future__ import annotations

import argparse
import os
from datetime import datetime
import sys

# sklearn 的 joblib 在受限环境里探测物理核数会失败并打警告，这里直接给定
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"

PARAMS = ("vp", "vs", "rho")


# ================================================================ 井样本 GMM
def fit_well_prior(X_norm: np.ndarray, K: int = 3, seed: int = 42,
                   shrinkage: float = 0.1, eps: float = 1e-4,
                   n_restarts: int = 8, n_init: int = 5,
                   min_var: float = 0.02) -> Dict[str, object]:
    """在归一化空间的井样本 ``(N, 3)`` 上拟合 GMM。

    三处必须做对的细节：

    1. **多次重启并按 BIC 选最优**。``GaussianMixture`` 默认只跑一次初值，
       实测换随机种子会落到完全不同的解（分量均值相差 2.3），先验就撞运气了。
    2. **协方差收缩**：``(1−s)·Σ_k + s·Σ_global + eps·I``，把井样本（几千点、
       3 维）的小分量协方差拉向全局协方差。
    3. **特征值下限**：收缩后最小特征值仍可能小到 2e-4（条件数 8000+）。下游
       ``KL(θ)`` 用 ``Σ⁻¹``，该方向会被放大成上千倍的硬约束。这里显式把特征值
       下限抬到 ``min_var``（默认 0.02，对应 σ≈0.14 个归一化单位）。

    返回字典里除 ``means`` / ``covariances`` / ``weights`` 外，还有诊断项
    ``bic``、``restart_spread``、``cond_before``、``cond_after``。
    """
    from sklearn.mixture import GaussianMixture

    X = np.asarray(X_norm, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError(f"X 应为 (N, 3)，实际 {X.shape}")

    # ---- 1) 多次重启，按 BIC 选最优
    best, best_bic, runs = None, np.inf, []
    for r in range(n_restarts):
        gmm = GaussianMixture(n_components=K, covariance_type="full",
                              random_state=seed + r, reg_covar=1e-6,
                              max_iter=500, n_init=n_init, init_params="kmeans")
        gmm.fit(X)
        bic = float(gmm.bic(X))
        runs.append((bic, np.sort(gmm.means_, axis=0)))
        if bic < best_bic:
            best, best_bic = gmm, bic

    # 稳定性只看「与最优解 BIC 差别在容差内」的重启——落到差局部最优的重启
    # 说明搜索没到最优，不代表选出的解不稳定。同时报成功率。
    tol = 1.0 + 1e-3 * abs(best_bic)
    near = [m for bic, m in runs if bic - best_bic <= tol]
    ref = np.sort(best.means_, axis=0)
    spread = max(float(np.abs(m - ref).max()) for m in near) if near else float("nan")
    hit_rate = len(near) / len(runs)

    # ---- 2) 收缩
    global_cov = np.cov(X, rowvar=False, ddof=1)
    cov_raw = ((1.0 - shrinkage) * np.asarray(best.covariances_, dtype=np.float64)
               + shrinkage * global_cov + eps * np.eye(X.shape[1]))

    # ---- 3) 特征值下限
    cov, cond_before, cond_after = [], [], []
    for c in cov_raw:
        ev, vec = np.linalg.eigh(0.5 * (c + c.T))
        cond_before.append(float(ev[-1] / max(ev[0], 1e-12)))
        ev = np.clip(ev, min_var, None)
        c2 = vec @ np.diag(ev) @ vec.T
        cond_after.append(float(ev[-1] / max(ev[0], 1e-12)))
        cov.append(c2)
    cov = np.stack(cov, axis=0)

    return {"means": np.asarray(best.means_, dtype=np.float64),
            "covariances": cov,
            "weights": np.asarray(best.weights_, dtype=np.float64),
            "bic": best_bic,
            "restart_spread": spread,
            "restart_hit_rate": hit_rate,
            "restarts": n_restarts,
            "cond_before": np.asarray(cond_before),
            "cond_after": np.asarray(cond_after)}


# ================================================================ 空间先验
def generate_spatial_prior(low_norm: np.ndarray, well_prior: Dict[str, np.ndarray],
                           K: int = 3, seed: int = 42,
                           max_iter: int = 200, n_init: int = 5
                           ) -> Tuple[np.ndarray, np.ndarray]:
    """低频 cube ``(3, H, W)`` → 空间先验 ``(K, H, W)`` 与排列 ``perm``。

    Hungarian 的代价用**均值间的平方距离**：两个 GMM 的标签是任意的，不对齐
    的话"专家 0"在井侧与低频侧可能指不同的相。
    """
    from scipy.optimize import linear_sum_assignment
    from sklearn.mixture import GaussianMixture

    C, H, W = low_norm.shape
    X = np.asarray(low_norm, dtype=np.float64).transpose(1, 2, 0).reshape(H * W, C)

    gmm = GaussianMixture(n_components=K, covariance_type="diag",
                          random_state=seed, max_iter=max_iter, n_init=n_init)
    gmm.fit(X)

    means_low = np.asarray(gmm.means_, dtype=np.float64)
    means_well = np.asarray(well_prior["means"], dtype=np.float64)
    cost = np.sum((means_low[:, None, :] - means_well[None, :, :]) ** 2, axis=2)
    row_idx, col_idx = linear_sum_assignment(cost)
    perm = col_idx[np.argsort(row_idx)]

    prob = gmm.predict_proba(X).reshape(H, W, K).transpose(2, 0, 1)[perm]
    return prob.astype(np.float32), perm.astype(np.int64)


# ================================================================ 主流程
def load_experiment(exp: str):
    """读一个实验的**已归一化**数据。

    ``data/<exp>/target.npy`` 与 ``target_low.npy`` 在 ``prepare_experiment``
    阶段已经写成归一化空间（均值≈0、std≈1），**不要再次标准化**。
    ``norm_stats.json`` 里的 ``target.mean/std`` 是物理量纲下的换算常数，只用于
    反归一化回物理值。
    """
    base = DATA / exp
    target_norm = np.load(base / "target.npy").astype(np.float64)
    low_norm = np.load(base / "target_low.npy").astype(np.float64)
    for name, arr in (("target", target_norm), ("target_low", low_norm)):
        if abs(float(arr.mean())) > 0.5 or not (0.3 < float(arr.std()) < 3.0):
            raise ValueError(
                f"{name}.npy 看起来不在归一化空间（均值 {arr.mean():+.3f}、"
                f"std {arr.std():.3f}），请检查 prepare_experiment 的产出")
    return target_norm, low_norm, base


def read_splits(base: Path, split: str) -> list[int]:
    p = base / "splits" / f"{split}.txt"
    if not p.exists():
        raise FileNotFoundError(f"缺少划分文件: {p}")
    return [int(x) for x in p.read_text(encoding="utf-8").split()]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="拟合 GMM 先验并生成空间先验图")
    ap.add_argument("--exp", default="exp_s30")
    ap.add_argument("--split", default="train",
                    help="用哪个划分的井拟合先验（默认 train）")
    ap.add_argument("--experts", type=int, default=3, help="分量数 K")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--shrinkage", type=float, default=0.1)
    ap.add_argument("--min-var", type=float, default=0.02,
                    help="协方差特征值下限（归一化单位，默认 0.02）")
    ap.add_argument("--out", default=None, help="输出 npz 路径")
    args = ap.parse_args(argv)

    target_norm, low_norm, base = load_experiment(args.exp)
    wells = read_splits(base, args.split)
    print(f"实验 {args.exp}：低频模型 {low_norm.shape}，井 {len(wells)} 条（{args.split}）")

    # 井位逐像素样本：(n_well × H, 3)
    X = target_norm[:, :, wells].transpose(0, 2, 1).reshape(3, -1).T
    print(f"井样本 {X.shape[0]} 个点，归一化空间")

    prior = fit_well_prior(X, K=args.experts, seed=args.seed,
                           shrinkage=args.shrinkage, min_var=args.min_var)
    order = np.argsort(-prior["weights"])
    print(f"\n井样本 GMM（K={args.experts}），按权重排序：")
    print(f"  BIC {prior['bic']:.1f}；{prior['restarts']} 次重启中 "
          f"{prior['restart_hit_rate'] * 100:.0f}% 达到最优，"
          f"这些解的均值最大差异 {prior['restart_spread']:.4f}")
    for i in order:
        mu = prior["means"][i]
        c = prior["covariances"][i]
        corr = c / np.sqrt(np.outer(np.diag(c), np.diag(c)))
        print(f"  分量 {i}: 权重 {prior['weights'][i]:.3f}  "
              f"均值 [{mu[0]:+.2f}, {mu[1]:+.2f}, {mu[2]:+.2f}]（归一化）")
        print(f"          相关 vp-vs {corr[0,1]:+.3f}  vp-rho {corr[0,2]:+.3f}  "
              f"vs-rho {corr[1,2]:+.3f}")
        print(f"          条件数 {prior['cond_before'][i]:.0f} → "
              f"{prior['cond_after'][i]:.0f}（特征值下限 {args.min_var}）")

    spatial, perm = generate_spatial_prior(low_norm, prior, K=args.experts,
                                           seed=args.seed)
    frac = np.bincount(spatial.argmax(axis=0).ravel(),
                       minlength=args.experts) / spatial[0].size
    print(f"\n空间先验 {spatial.shape}：行和 "
          f"[{spatial.sum(axis=0).min():.4f}, {spatial.sum(axis=0).max():.4f}]")
    print("  各专家占优面积比：" + "  ".join(
        f"K{i}={frac[i]:.3f}" for i in range(args.experts)))
    print(f"  Hungarian 排列 perm = {perm.tolist()}")

    out = Path(args.out) if args.out else base / "prior_gmm.npz"
    np.savez_compressed(
        out,
        means=prior["means"].astype(np.float32),
        covariances=prior["covariances"].astype(np.float32),
        weights=prior["weights"].astype(np.float32),
        spatial=spatial,
        perm=perm,
        well_traces=np.asarray(wells, dtype=np.int64),
        split=np.asarray(args.split),
        # ---- 拟合超参：让先验可追溯（inverse/prior_meta.py 会读这些）
        fit_n_components=np.asarray(args.experts),
        fit_seed=np.asarray(args.seed),
        fit_shrinkage=np.asarray(args.shrinkage),
        fit_min_var=np.asarray(args.min_var),
        fit_bic=np.asarray(prior["bic"]),
        fit_restart_hit_rate=np.asarray(prior["restart_hit_rate"]),
        fit_restart_spread=np.asarray(prior["restart_spread"]),
        fit_exp=np.asarray(args.exp),
        fit_created=np.asarray(datetime.now().isoformat(timespec="seconds")),
    )
    print(f"\n保存: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())