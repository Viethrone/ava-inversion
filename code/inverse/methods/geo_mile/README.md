# Geo-MILE — 地质引导的混合专家（确定性）

Geo-VBMILE 的**确定性特例**。两者网络结构完全相同，差别只在输出取用与
损失函数。

## 引用与出处

本仓作者自有工作：主方法 Geo-VBMILE 的确定性同构版本，无第三方代码。
出处汇总见仓库根 [`THIRD_PARTY.md`](../../../../THIRD_PARTY.md)。

## 与 Geo-VBMILE 的关系

| 项 | Geo-MILE | Geo-VBMILE |
|----|----------|------------|
| 网络 | 完全相同（含宽度） | 完全相同（含宽度） |
| 训练配方 | hflip + lr3e-4 + 24 通道 | 同左（严格对齐） |
| 参数量 | 750,069 | 750,069 |
| 输出 | `final_pred[:3]`（混合均值） | `[0:3]` 均值 + `[3:6]` 对数方差 |
| 损失 | Smooth L1（井位） | 负 ELBO |
| KL 项 | 无 | `λ_z·KL(z) + λ_θ·KL(θ)` |
| 地震项 | 无 | 有（需可微正演） |
| 不确定性 | 无（`std=None`） | 有 |
| 权重 | **可与 Geo-VBMILE 互换**（`missing=0`） | 同 |

## 实现方式

不新建网络类，直接复用 `GeoVBMILE(dim=2)`：

```python
# model.py
from ..geovbmile.model import build_model as _build_vbmile

def build_model(**kwargs):
    return _build_vbmile(**kwargs)
```

评估时只取均值通道：

```python
mu = out["final_pred"][0, :3]      # 混合后验均值
return InversionResult(mean=..., std=None, experts=..., gating=...)
```

## 为什么这样设计

1. **结构与 Geo-VBMILE 严格一致**，对比实验只有一个变量
2. **可直接加载 Geo-VBMILE 的权重**，构成「去掉 UQ」的消融
3. 不需要维护第二份网络定义

这是 Geo-MILE → Geo-VBMILE 对比干净的前提：同一网络，只加变分后验。

## 损失

```
loss = SmoothL1(μ · mask, y · mask)      β = 0.1
```

只用 `final_pred[:, :3]`，无 KL、无地震项、无噪声学习。

## 使用

```python
from inverse import registry

ev = registry.create_evaluator("Geo-MILE", weights="path.pth")
result = ev(data)          # 含 mean / experts / gating，std 为 None

tr = registry.create_trainer("Geo-MILE", cfg={"smooth_l1_beta": 0.1})   # lr 默认 3e-4
```

---

# 实测

Marmousi2 `exp_s30`，12 训练 / 5 验证 / 1361 测试道，`win15_center`，1000 轮。
**2026-11-28 起与 Geo-VBMILE 严格同配方**（hflip 0.5 + lr 3e-4 + 24 通道），
因此两者的比较只差目标函数：

| 参数 | R²（3 种子均值） | 区间 | PCC | NRMSE | SSIM |
|------|-----------------|------|-----|-------|------|
| vp | **0.9811** | 0.9800–0.9819 | 0.9905 | 0.1368 | 0.909 |
| vs | **0.9810** | 0.9802–0.9815 | 0.9904 | 0.1373 | 0.889 |
| rho | **0.9615** | 0.9608–0.9620 | 0.9806 | 0.1960 | 0.914 |
| 低频基线 | 0.8952 / 0.8961 / 0.8454 | | 0.9465 | 0.3238 | 0.828 |

高于低频基线 0.086–0.116。

## 与 Geo-VBMILE 的对照（同配方、同 3 种子）

| 参数 | Geo-MILE（确定性） | Geo-VBMILE（变分） | 差 |
|------|-------------------|-------------------|-----|
| vp | 0.9811 | 0.9819 | +0.0008 |
| vs | 0.9810 | 0.9814 | +0.0004 |
| rho | 0.9615 | 0.9616 | +0.0001 |

**变分后验没有精度代价**（差异 ≤0.0008，远小于跨种子极差 0.0016–0.0024）。
这直接否掉了旧 README 里"比确定性方法低 0.005–0.008 是 VB 的代价"的说法——那一差距
其实来自配方（学习率、增强、宽度）而不是变分本身。

代价在训练时间与显存：Geo-VBMILE 多出采样、KL 与门控计算。

# 局限与待办

## 已知局限

### 1. 精度与 Geo-VBMILE 相当，差距在噪声内

见上方实测。同配方下 R² 差 ≤0.0008，与重复训练的波动同量级，不能据此排序。

### 2. 训练信号弱于 Geo-VBMILE

Geo-MILE 只监督井标签（Smooth L1），没有地震似然项。这意味着：

- 井位稀疏时（当前只有 12 道训练），约束严重不足
- 井间区域完全靠网络插值，缺少物理约束

Geo-VBMILE 原本用 `seismic_nll`（物理闭环）补这一点，但该默认已关闭——理由
是其余方法都没有地震闭环，开着它就等于多给一路信息，对比不公平。所以**当前
两者都只监督井位**，上表的差异只反映「有无变分后验与 KL 正则」。

要做「物理闭环是否有用」的消融，把 Geo-VBMILE 的 `seismic_weight` 设正数即可
（此时它与 Geo-MILE 的差别就同时包含变分与闭环，需要另一组只加闭环的实验才能
分开）。

### 3. 不报不确定性

`std=None`。下游若需要误差棒（如风险评估），必须换用 Geo-VBMILE。

### 4. 门控塌缩风险

与 Geo-VBMILE 相同。确定性版本的损失不包含 `KL(z)`，**门控缺少正则**，
塌缩风险更高。训练时需监控 `z_soft` 分布。

## 待办

- [x] 训练并产出权重（指标见「实测」）
- [ ] 考虑加入地震似然项（保留确定性、去掉 KL 与方差）
- [ ] 监控门控分布

## 文件

| 文件 | 内容 |
|------|------|
| `model.py` | 复用 Geo-VBMILE 的网络定义 |
| `loss.py` | `GeoMILELoss`：井位 Smooth L1 |
| `evaluator.py` | 只取混合均值，`std=None` |
| `train.py` | L1 + MSE，无 KL 无地震项 |