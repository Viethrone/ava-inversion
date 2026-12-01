# -*- coding: utf-8 -*-
"""先验元数据：让"这个权重到底用了什么先验"可追溯。

为什么要单独存
--------------
全协方差先验本身作为 buffer 存进了 state_dict，但那是**不透明**的：看权重看不出
它来自哪个 npz、用什么超参拟合、条件数是否被下限抬过、专家与哪个组分对应。
复核结果或换工区重跑时，这些恰恰是必须知道的。

产出
----
训练完成后，在权重旁边写 ``<权重名>.prior.json``：

```json
{
  "source": "data/exp_s30/prior_gmm.npz",
  "source_sha256": "...",
  "source_mtime": "2026-11-21T21:40:12",
  "fit": {"n_components": 3, "seed": 42, "shrinkage": 0.1, "min_var": 0.02,
          "bic": -131693.5, "restart_hit_rate": 0.5, "restart_spread": 0.0002},
  "used_by": {"method": "Geo-VBMILE", "mode": "gmm", "kl_theta_weight": 0.01,
              "eigen_floor_applied": 0.02},
  "components": [
     {"expert": 0, "weight": 0.505, "mean": [...],
      "covariance": [[...]], "correlation": [[...]],
      "eigenvalues": [...], "condition_number": 44.1}, ...
  ]
}
```

拟合超参由 ``preprocess/make_prior.py`` 写进 npz（键 ``fit_*``），这里读出来原样
转存，不重新推断。
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import torch


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def describe(prior_path: str | Path, num_experts: int | None = None) -> dict:
    """把一个先验 npz 的完整信息整理成可序列化的字典。"""
    p = Path(prior_path)
    d = np.load(p)

    means = np.asarray(d["means"], dtype=np.float64)
    covs = np.asarray(d["covariances"], dtype=np.float64)
    weights = np.asarray(d["weights"], dtype=np.float64)
    order = np.argsort(weights)[::-1]           # 专家顺序 = 权重降序
    if num_experts is not None:
        order = order[:num_experts]

    comps = []
    for rank, k in enumerate(order):
        c = covs[k]
        corr = c / np.sqrt(np.outer(np.diag(c), np.diag(c)))
        ev = np.linalg.eigvalsh(0.5 * (c + c.T))
        comps.append({
            "expert": rank,
            "component_index": int(k),
            "weight": float(weights[k]),
            "mean": [float(v) for v in means[k]],
            "covariance": [[float(v) for v in row] for row in c],
            "correlation": [[float(v) for v in row] for row in corr],
            "eigenvalues": [float(v) for v in ev],
            "condition_number": float(ev[-1] / max(ev[0], 1e-12)),
        })

    fit = {}
    for key in d.files:
        if key.startswith("fit_"):
            v = d[key]
            fit[key[4:]] = v.item() if getattr(v, "size", 1) == 1 else v.tolist()

    return {
        "source": str(p),
        "source_sha256": _sha256(p),
        "source_mtime": datetime.fromtimestamp(p.stat().st_mtime).isoformat(
            timespec="seconds"),
        "num_experts": len(comps),
        "fit": fit,
        "components": comps,
    }


def save(path: str | Path, payload: dict) -> Path:
    """写 ``<权重名>.prior.json``（仅先验）。一般用 :func:`save_meta`。"""
    out = Path(str(path) + ".prior.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    return out


def save_meta(path: str | Path, run: dict, prior: dict | None = None) -> Path:
    """写 ``<权重名>.meta.json``：训练信息 + 数据集指纹 + 先验，一份文件说清。"""
    out = Path(str(path) + ".meta.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {"run": run}
    if prior is not None:
        payload["prior"] = prior
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    return out


def dataset_info(exp: str) -> dict:
    """从 ``data/<exp>/provenance.json`` 摘出与实验身份相关的字段。"""
    from pathlib import Path as _P

    root = _P(__file__).resolve().parents[2]
    p = root / "data" / exp / "provenance.json"
    if not p.exists():
        return {"provenance": "missing",
                "hint": f"python -m preprocess.make_provenance --exp {exp}"}
    d = json.loads(p.read_text(encoding="utf-8"))
    ident = d.get("identity", {})
    return {
        "fingerprint": ident.get("fingerprint"),
        "dataset_family": ident.get("dataset_family"),
        "sub_dataset": ident.get("sub_dataset"),
        "lowfreq_dataset": ident.get("lowfreq_dataset"),
        "lowfreq_sigma": d.get("lowfreq", {}).get("sigma_samples"),
        "provenance_created": d.get("created"),
    }


def from_model(model, method: str, mode: str = "gmm",
               kl_theta_weight: float | None = None,
               exp: str | None = None) -> dict:
    """从**模型里实际生效的 buffer** 反推先验信息（比读 npz 更可靠）。

    buffer 已经过加载时的数值保护（特征值下限等），与训练时真正用的那一份一致。
    """
    # 有些方法是包装类（如 Geo-VBMILE 的 WidthSafeGeoVBMILE），buffer 在 .inner 上
    inner = getattr(model, "inner", model)
    means = getattr(inner, "prior_means", None)
    covs = getattr(inner, "prior_covs", getattr(inner, "prior_vars", None))
    if means is None or covs is None:
        return {"used": False, "method": method, "mode": mode}

    means = torch.as_tensor(means).detach().cpu().double()
    covs = torch.as_tensor(covs).detach().cpu().double()
    if covs.ndim == 2:                       # 对角先验 (K,3) → 升成 (K,3,3)
        covs = torch.diag_embed(covs)

    comps = []
    for k in range(means.shape[0]):
        c = covs[k].numpy()
        corr = c / np.sqrt(np.outer(np.diag(c), np.diag(c)))
        ev = np.linalg.eigvalsh(0.5 * (c + c.T))
        comps.append({
            "expert": k,
            "mean": [float(v) for v in means[k]],
            "covariance": [[float(v) for v in row] for row in c],
            "correlation": [[float(v) for v in row] for row in corr],
            "eigenvalues": [float(v) for v in ev],
            "condition_number": float(ev[-1] / max(ev[0], 1e-12)),
        })

    payload = {
        "used": True,
        "method": method,
        "mode": mode,
        "exp": exp,
        "kl_theta_weight": kl_theta_weight,
        "components": comps,
        "note": "数值取自模型 buffer（已含特征值下限等保护），即训练时真正生效的先验",
    }
    if exp:
        try:
            from inverse.geo_prior import prior_path
            payload["source"] = describe(prior_path(exp), len(comps))
        except Exception as exc:            # 先验文件缺失不应阻断训练
            payload["source_error"] = f"{type(exc).__name__}: {exc}"
    return payload


__all__ = ["describe", "save", "save_meta", "dataset_info", "from_model"]