# -*- coding: utf-8 -*-
"""诊断 1：物理闭环的残差地板。

问题
----
主干把地震项打开后，``seismic_nll`` 一开始就比井位项大两个量级（132 对 1.6），
训练在两项之间来回拉扯，R^2 从 0.9677 掉到 0.7580。要判断这是
「超参没调好」还是「物理模型本身对不上数据」，必须先量一件事：

    **用真值参数正演出来的道集，与磁盘上的观测道集差多少？**

如果连真值都差得远，那地震似然的极小值点就不在真值附近，任何权重、
任何调度都救不回来——问题在正演算子/归一化/子波，而不在损失设计。

本脚本在测试道（或均匀抽道）上量三组残差（全部在归一化域，与损失同域）：

| 量 | 含义 |
|----|------|
| ``aki - obs`` | 训练时实际用的可微正演与观测的差（含近似误差） |
| ``exact - obs`` | 精确 Zoeppritz 与观测的差（生成数据用的算子） |
| ``aki - exact`` | 纯线性化误差，与数据无关 |

用法::

    python -m geovb2.diagnose_forward --exp exp_s30
    python -m geovb2.diagnose_forward --exp exp_s30 --step 40 --save

结论直接给出 ``seismic_obs_noise_init`` 应该取多少（残差 RMS 的平方），
以及是否必须改用逐角度噪声 / 稳健似然。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]   # 仓库根（本文件在 code/geovb2/<子包>/ 下）
DATA = ROOT / "data"


def _load(exp: str):
    base = DATA / exp
    meta = json.loads((base / "meta.json").read_text(encoding="utf-8"))
    stats = json.loads((base / "norm_stats.json").read_text(encoding="utf-8"))
    seis = np.load(base / "seismic.npy")
    tgt = np.load(base / "target.npy")
    low = np.load(base / "target_low.npy")
    return meta, stats, seis, tgt, low


def _to_norm(phys: np.ndarray, stats: dict) -> np.ndarray:
    """物理量纲道集 -> 归一化域（与 preprocess 同一套变换）。"""
    import torch

    from inverse.forward_norm import NormalizedForward

    class _NoOp:
        """只借 NormalizedForward 的 to_norm，不需要正演算子。"""

        def to_torch(self, x):        # pragma: no cover - 不会被调用
            return x

    nf = NormalizedForward(_NoOp(), stats)
    # to_norm 的 mean/std 是 (1,A,1,1)，必须给 4D 输入，否则会静默广播成 4D
    t = torch.as_tensor(np.ascontiguousarray(phys[None], dtype=np.float32))
    return nf.to_norm(t).numpy()[0]


def _denorm(m_norm: np.ndarray, stats: dict) -> np.ndarray:
    t = stats["target"]
    mean = np.asarray(t["mean"], dtype=np.float64).reshape(-1, 1, 1)
    std = np.asarray(t["std"], dtype=np.float64).reshape(-1, 1, 1)
    return m_norm.astype(np.float64) * std + mean


def run(exp: str = "exp_s30", step: int = 25, f0: float | None = None,
        save: bool = False) -> dict:
    from forward import build_forward

    meta, stats, seis, tgt, low = _load(exp)
    dz = float(meta["dz"])
    angles = tuple(meta["angles"])
    f0 = float(f0 if f0 is not None else meta.get("wavelet", {}).get("f0_hz", 20.0))

    n_tr = seis.shape[2]
    traces = np.arange(0, n_tr, max(int(step), 1))
    print(f"[数据] {exp}  {seis.shape}  角度 {angles}  dz={dz}  f0={f0}")
    print(f"[抽道] {len(traces)} 条（每 {step} 道取一条），用于正演诊断\n")

    obs = seis[:, :, traces].astype(np.float64)                 # (A,H,nt) 归一化
    m_true = _denorm(tgt[:, :, traces], stats)                   # (3,H,nt) 物理
    m_low = _denorm(low[:, :, traces], stats)

    fwd_aki = build_forward("aki", angles=angles, f0=f0, dz=dz)
    fwd_exact = build_forward("exact", angles=angles, f0=f0, dz=dz)

    def synth(m_phys: np.ndarray):
        vp, vs, rho = m_phys[0], m_phys[1], m_phys[2]
        res_aki = fwd_aki(vp, vs, rho, dz=dz)
        res_exact = fwd_exact(vp, vs, rho, dz=dz)
        return (_to_norm(res_aki.gathers, stats),
                _to_norm(res_exact.gathers, stats),
                res_exact.reflectivity)

    syn_aki, syn_exact, refl = synth(m_true)
    low_aki, _, _ = synth(m_low)

    rows = []
    for i, ang in enumerate(angles):
        r_aki = syn_aki[i] - obs[i]
        r_exact = syn_exact[i] - obs[i]
        r_lin = syn_aki[i] - syn_exact[i]
        rows.append({
            "angle": ang,
            "rms_obs": float(np.sqrt((obs[i] ** 2).mean())),
            "rms_aki_obs": float(np.sqrt((r_aki ** 2).mean())),
            "rms_exact_obs": float(np.sqrt((r_exact ** 2).mean())),
            "rms_aki_exact": float(np.sqrt((r_lin ** 2).mean())),
            "corr_aki_obs": float(np.corrcoef(syn_aki[i].ravel(), obs[i].ravel())[0, 1]),
            "corr_exact_obs": float(np.corrcoef(syn_exact[i].ravel(), obs[i].ravel())[0, 1]),
            "rms_lowfreq_obs": float(np.sqrt(((low_aki[i] - obs[i]) ** 2).mean())),
        })

    print(f"{'angle':>6}{'RMSobs':>10}{'aki-obs':>10}{'exact-obs':>11}"
          f"{'aki-exact':>11}{'corr_aki':>10}{'corr_exact':>11}{'lowf-obs':>10}")
    for r in rows:
        print(f"{r['angle']:>6.0f}{r['rms_obs']:>10.3f}{r['rms_aki_obs']:>10.3f}"
              f"{r['rms_exact_obs']:>11.3f}{r['rms_aki_exact']:>11.3f}"
              f"{r['corr_aki_obs']:>10.3f}{r['corr_exact_obs']:>11.3f}"
              f"{r['rms_lowfreq_obs']:>10.3f}")

    rms_aki = np.array([r["rms_aki_obs"] for r in rows])
    rms_exact = np.array([r["rms_exact_obs"] for r in rows])
    summary = {
        "exp": exp,
        "angles": list(angles),
        "trace_step": int(step),
        "f0": f0,
        "rows": rows,
        "suggest": {
            # 训练里 seismic_obs_noise_init 是**标准差**，损失里用它的平方。
            "scalar_from_aki": float(rms_aki.mean() ** 2) ** 0.5,
            "per_angle_from_aki": [float(v) for v in rms_aki],
            "per_angle_from_exact": [float(v) for v in rms_exact],
            "ratio_exact_over_aki": float(rms_exact.mean() / max(rms_aki.mean(), 1e-9)),
        },
    }

    print(f"\n[残差地板] Aki-Richards  RMS = {rms_aki.mean():.4f}"
          f"（逐角度 {', '.join(f'{v:.3f}' for v in rms_aki)}）")
    print(f"[残差地板] 精确 Zoeppritz RMS = {rms_exact.mean():.4f}"
          f"（逐角度 {', '.join(f'{v:.3f}' for v in rms_exact)}）")
    print(f"[结论] seismic_obs_noise_init 建议取 {rms_aki.mean():.4f}"
          f"（主干默认 0.1）；若逐角度，见上表")
    if rms_aki.max() / max(rms_aki.min(), 1e-9) > 2.0:
        print("[结论] 各角度残差尺度相差 "
              f"{rms_aki.max() / max(rms_aki.min(), 1e-9):.1f} 倍 -> 应使用逐角度噪声")
    if rms_exact.mean() > 0.5 * rms_aki.mean():
        print("[结论] 精确解与观测同样差得多 -> 残差主要不是线性化误差，"
              "而是子波/归一化/观测噪声，需先查数据侧")
    else:
        print("[结论] 精确解的残差明显小于近似解 -> 残差主要来自线性化近似，"
              "稳健似然 + 逐角度噪声是对的方向")

    # ---- 残差结构：异方差？集中在界面？ ----
    # 这两件事决定似然该用固定方差还是随幅值变化的方差、该用高斯还是重尾。
    resid = syn_aki - obs                                    # (A,H,nt)
    ar = np.abs(resid)
    struct: dict = {}
    if refl is not None:
        a_refl = np.abs(refl)
        struct["corr_absresid_absrefl"] = float(np.corrcoef(ar.ravel(), a_refl.ravel())[0, 1])
        struct["corr_absresid_absobs"] = float(np.corrcoef(ar.ravel(), np.abs(obs).ravel())[0, 1])
        # 按反射系数分位切三段，看残差能量是否集中在界面
        q = np.quantile(a_refl, [1 / 3, 2 / 3])
        bands = []
        for name, m in (("平滑段", a_refl <= q[0]),
                        ("过渡段", (a_refl > q[0]) & (a_refl <= q[1])),
                        ("强界面", a_refl > q[1])):
            bands.append((name, float(ar[m].mean()) if m.any() else float("nan"),
                          float(m.mean())))
        struct["bands"] = [{"name": n, "mean_abs_resid": v, "fraction": f}
                           for n, v, f in bands]
        print("\n[残差结构]")
        print(f"  corr(|r|, |反射系数|) = {struct['corr_absresid_absrefl']:.3f}"
              f"   corr(|r|, |观测幅值|) = {struct['corr_absresid_absobs']:.3f}")
        for b in struct["bands"]:
            print(f"  {b['name']}  平均|r| = {b['mean_abs_resid']:.4f}"
                  f"   占比 {b['fraction'] * 100:.0f}%")
        if struct["corr_absresid_absrefl"] > 0.3:
            print("  -> 残差随界面增强：固定方差的高斯似然会系统性高估平滑段的惩罚，"
                  "应改用重尾（Student-t）或随幅值变化的方差")
    summary["structure"] = struct

    if save:
        p = ROOT / "outputs" / "lab" / "geovb2" / exp / "diagnostics"
        p.mkdir(parents=True, exist_ok=True)
        out = p / "forward_floor.json"
        out.write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                       encoding="utf-8")
        print(f"\n已保存 {out}")
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="物理闭环残差地板诊断")
    ap.add_argument("--exp", default="exp_s30")
    ap.add_argument("--step", type=int, default=25, help="抽道间隔")
    ap.add_argument("--f0", type=float, default=None)
    ap.add_argument("--save", action="store_true")
    args = ap.parse_args(argv)
    run(args.exp, args.step, args.f0, args.save)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
