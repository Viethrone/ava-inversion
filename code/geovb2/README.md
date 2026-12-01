# geovb2 — Geo-VBMILE 优化实验台账

> 本文件是配方台账：每个取值来自哪次运行、哪个配置、为什么这样判。
> 已验收基线的结论见
> `inverse/methods/geovbmile/README.md` 与 `inverse/STANDARD.md` §10。
> 代码按用途分三处：本目录顶层是**核心实现与入口**，`diag/` 是**诊断**，
> `analysis/` 是**统计与分析**。

## 1. 这个目录为什么存在

主干 `code/inverse/` 是已验收的对比基线，任何改动都会让已跑出来的表格失去基准。
主方法的优化变量多、多数尝试会失败，因此放在这里：**主干零改动**、单向依赖
（本包 `import inverse.*`，从不反向）、产物写 `outputs/lab/geovb2/`。
一条实验只有在两套数据、≥3 个种子上成立，才回写主干。

## 2. 目录

```
code/geovb2/
├── README.md            本文件：定位、边界、跑法
├── EXPERIMENTS.md       实验台账（分组、配置、数字、负结果、回写记录）
├── config.py            变体表（baseline 与主干口径逐项相同）
├── model.py  loss.py  trainer.py  evaluator.py  fullcov.py   核心实现
├── runner.py            CLI：训练 / 评估 / 记账（results.jsonl）
├── diag/
│   ├── forward_floor.py 物理闭环残差地板诊断
│   ├── uq.py            方差分解与校准诊断
│   └── shape.py         预测分布形状（PIT/CRPS/分位覆盖，单高斯 vs 真混合）
└── analysis/
    ├── dist.py          分布自由指标（PIT、混合高斯 CRPS、中心区间覆盖）
    ├── aggregate.py     多结果聚合（按 变体+tag 分组，默认只统计半径 7）
    ├── calibrate.py     验证集温度缩放（实测在本数据上不可靠，见台账）
    ├── ensemble.py      多种子集成（附录材料，不替代主方法）
    └── rebuild_results.py 结果日志重建
```

## 3. 与主干的关系（单向）

| 方向 | 内容 |
|------|------|
| 本包 → 主干 | 只读复用 `inverse.dataset` / `section_dataset` / `util` / `uncertainty` / `geo_prior` / `forward_norm` |
| 主干 → 本包 | **不存在**。删掉 `geovb2/` 主干仍完整可用 |
| 产物 | `outputs/lab/geovb2/<exp>/`，与 `outputs/experiments/` 物理隔离 |

## 4. 判据（贯穿全部实验）

- 同配置**跨种子 R² 极差 0.0054**（Marmousi2）/ 0.0016（SEAM）→
  **差异 <0.006 一律视为打平**；要宣称某变体更好，必须 ≥3 个种子均值同向。
- 指标口径固定：`win15_center`、stride=1、全 1361 测试道；R² 为主指标。
- UQ 用**分布自由**指标：PIT-KS、CRPS、中心区间覆盖（cov50/68/90/95）。
  ±lσ 覆盖率以"预测是高斯的"为前提，只在 σ 为单高斯时才有意义（见台账 §6）。

## 5. 跑法

```bash
cd code

# 看变体
python -m geovb2.runner --list-variants

# 训练 + 评估 + 记账（产物写 outputs/lab/geovb2/<exp>/）
python -m geovb2.runner --variant baseline --tag base --exp exp_s30
python -m geovb2.runner --variant hflip --tag f0 --seed 0 \
    --set "lr=0.0003" --set "arch.base_channels=24"      # 第一阶段定稿配方
python -m geovb2.runner --variant hflip --tag dl0 --seed 0 \
    --set "lr=0.0003" --set "arch.base_channels=24" \
    --set "clamp_delay=600" --set "clamp_anneal_epochs=400"   # 第二阶段定稿配方

# 诊断
python -m geovb2.diag.forward_floor --exp exp_s30 --save
python -m geovb2.diag.uq --weights <pth> --save
python -m geovb2.diag.shape --weights <pth> --base-channels 24

# 分析
python -m geovb2.analysis.aggregate --exp exp_s30 --min-seeds 2
python -m geovb2.analysis.ensemble --exp exp_s30 --weights a.pth b.pth c.pth
```

## 6. 产物与清理

实验期产物在 `outputs/lab/geovb2/`（权重 + `<权重>.calib.json` + `results.jsonl`
+ `diagnostics/*.json`）。**定稿后这些中间产物全部删除**，只保留：

- 主干权重 `outputs/experiments/<exp>/weights/geovbmile*.pth`（最终产物）
- 本文件与 `EXPERIMENTS.md`（台账，记录每个数字来自哪次运行）
