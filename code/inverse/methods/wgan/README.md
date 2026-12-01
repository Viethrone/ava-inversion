# WGAN — 对抗训练的反演网络

外部基线方法。**生成器与 UNet-GRU 同源**，差别在训练方式：额外引入一个判别器，
用 Wasserstein 距离 + 梯度惩罚引导生成器输出"像真值"的剖面，并叠加井位的
重建损失。判别器只在训练期存在，**评估阶段完全不用**。

**输入 `(N, 9, H, W)`，输出 `(N, 3, H, W)`，尺寸一致。生成器 218,324 参数，
判别器 1,033,601 参数。**

## 引用与出处

本仓自行实现的复现，无第三方代码。WGAN 算法出自 Arjovsky et al.,
ICML 2017。
出处汇总见仓库根 [`THIRD_PARTY.md`](../../../../THIRD_PARTY.md)。

## 结构

### 生成器 `InverseGenerator`

```text
输入 (N, 9, H, W)
  → input       Conv(9→8, 1) + BN + ReLU
  → encoder1    BasicBlock + CBAM → skip1，再下采样
  → encoder2    同上               → skip2，再下采样
  → bottleneck  GRU(32→64) + BasicBlock(64→64)
  → decoder2    ConvTranspose 上采样 + GRU(skip2) 拼接 + BasicBlock + CBAM
  → decoder1    同上
  → head        GRU(16→32) + Conv(32→3, 1)
输出 (N, 3, H, W)
```

与 UNet-GRU 的两处差别：`BasicBlock` 的 3×3 支路带可学习权重 `gamma`，且空洞率
为 3（UNet-GRU 是 5）。参数量差 5，就是 5 个 `gamma` 标量。

### 判别器 `Discriminator`

```text
(N, 3, H, W) → Conv(3→64,  k=(15,3), s=2) → LeakyReLU(0.2)
             → Conv(64→128, k=(11,3), s=2) → LeakyReLU
             → Conv(128→256, k=(7,3), s=2) → LeakyReLU
             → 全局平均池化 → Linear(256→256) → Linear(256→1)
输出 (N,) 实数分数（无 Sigmoid）
```

沿深度用大核覆盖长程层理，横向核宽 3 取邻道上下文；所有权重做谱归一化。

## 训练

| 项 | 值 |
|----|-----|
| 判别器目标 | `L_D = E[D(fake)] − E[D(real)] + λ_gp·GP` |
| 生成器目标 | `L_G = −E[D(fake)] + λ_rec·SmoothL1(fake·mask, target·mask)` |
| `λ_gp` / `λ_rec` | 10 / 100 |
| 梯度惩罚 | 插值点上的 `(‖∇D‖₂ − 1)²` |
| 每步判别器次数 | 1 |
| **重建预热** | 前 **300** 轮只有 `λ_rec·SmoothL1`，判别器不参与 |
| 优化器 | 两个独立的 **AdamW**，lr 1e-3，wd 1e-5 |
| 滑窗 | `slice`，radius 7（宽 15 道），`reflect` 填充 |
| 批量 | 2 |
| 轮数 | 1000 |

`λ_rec` 不能省：纯对抗目标对逐点回归问题是欠约束的，只有"像真值"这一个要求
会把生成器推向任一符合数据分布的剖面。

### 为什么要有重建预热

判别器的容量是生成器的 4.7 倍（1.03M 对 218K），而训练样本只有 12 个窗口。
若一开始就对抗，判别器必然完胜，生成器在"怎么改都骗不过"的环境下最省力的
策略是输出接近均值的剖面。预热让生成器先在纯监督下立住基座，再交给对抗项
精修。

预热结束时的重建损失是两条曲线的接点：预热末 `rec≈0.0032`，对抗介入后先
反弹，随后降到 `0.0012`——对抗项在基座存在时提供的是正向增益。

### 显存处理

梯度惩罚需要二阶反向，每个判别器步都会建一张二阶图。若图不及时释放，显存
会随训练累积并最终 OOM。因此 `fit()` 在每步 `backward` 之后显式 `del` 二阶图
引用的张量，并在每轮结束调用一次 `torch.cuda.empty_cache()`；全程显存稳定在
1.5–1.8 GB。

### 权重选择

**按验证集的 Smooth L1 重建损失挑选，不按判别器分数**——判别器分数只反映
"真假可分性"，与反演精度不是一回事。权重文件同时保存判别器，供审计脚本使用；
基类加载器取 `model` 键，评估只拿到生成器。

## 评估

与训练同几何：逐道滑窗、只取中心列、拼回整剖面（`STANDARD.md` §4）。
还原 `m_phys = y·std + mean`，不叠加低频。指标以 **R²** 为主。

## 实测

Marmousi2 `exp_s30`，12 训练 / 5 验证 / 1361 测试道，口径 `win15_center`，
1000 轮（419 s，预热阶段不跑判别器，均摊 0.42 s/轮）：

| 参数 | R² | PCC | NRMSE | SSIM | RMSE |
|------|-----|-----|-------|------|------|
| vp | 0.9745 | 0.9875 | 0.1598 | 0.8871 | 147.83 |
| vs | 0.9737 | 0.9871 | 0.1623 | 0.8582 | 116.06 |
| rho | 0.9362 | 0.9686 | 0.2525 | 0.8795 | 0.04 |
| 低频基线 | 0.8952 / 0.8961 / 0.8454 | | 0.3238 / 0.3224 / 0.3932 | | |

与同骨干的 UNet-GRU（0.9802 / 0.9793 / 0.9513）相差 0.006–0.015；比低频基线
高 0.08–0.09。对抗训练本身有随机性，同一配置两次独立训练 vp 的 R² 可差 0.005 左右。

### 判别器的状态

| 指标 | 值 | 说明 |
|------|-----|------|
| AUC（真值 vs 生成器） | 0.513 | 判别器已分不开真假 |
| AUC（真值 vs 真值+噪声） | 0.931 | 对扰动依然敏感，没有退化成常数 |
| Wasserstein 估计 | ≈0 | 已到对抗均衡 |

AUC≈0.5 在这里是**均衡态**：生成器输出已逼近真值，判别器无从区分。要区分
"均衡"与"生成器崩坏导致的假均衡"，必须同时看生成器多样性：

| 参数 | 生成器逐像素标准差 / 真值 |
|------|--------------------------|
| vp | 1.18 |
| vs | 1.21 |
| rho | 0.95 |

多样性接近真值，说明不是趋同均值。`audit_discriminator.py` 因此把这两项一起
打印。

## 审计工具

```bash
python -m inverse.methods.wgan.audit_balance          # 两项损失的梯度配比
python -m inverse.methods.wgan.audit_discriminator    # 判别器的判别力与多样性
```

`audit_balance` 判断重建项是否被对抗项压制。**不能看损失数值**——对抗损失是
无界实数，重建是归一化域 L1，单位不同；要比的是两者回传到生成器参数的
**梯度范数**。当前配置：`‖g_adv‖/‖g_rec‖ = 0.6 : 1`，`cos = −0.69`，说明两项
量级相当且方向相抵，是诚实的对抗关系。

`audit_discriminator` 给真值、生成器输出、低频模型、加噪真值打分，报告 AUC、
Wasserstein 估计与生成器多样性；运行时输出 `outputs/experiments/<exp>/figures/wgan_discriminator.png`。

## 使用

```bash
python -m inverse.methods.wgan.run_train --epochs 1000
python -m inverse.methods.wgan.run_train --eval-only
python -m inverse.methods.wgan.run_plot --stride 1
```

## 输出

| 文件 | 内容 |
|------|------|
| `outputs/experiments/<exp>/weights/wgan.pth` | 生成器 + 判别器 + 轮次与 val |
| `outputs/experiments/<exp>/figures/wgan_sections.png` | 低频 / 真值 / 预测 / 残差 |
| `outputs/experiments/<exp>/figures/wgan_traces.png` | 单道对比曲线 |
| `outputs/experiments/<exp>/figures/wgan_discriminator.png` | 判别器打分分布 |

## 耗时构成

实测（batch=2，`H=1220, W=15`）：生成器前向 25.3 ms、前向+反向 74.5 ms；
判别器前向 3.0 ms、拼批（真+假）前向+反向 13.7 ms。判别器本身不贵，成本主要
来自每个迭代要多次经过生成器。两点实现约定：判别器循环内 `fake` 只算一次
（该循环里生成器不更新），且真/假拼成一个 `2N` 批前向。

## 已知问题

1. **判别器不是条件判别器**。它只看 3 通道剖面、不看输入地震，约束的是
   "像不像真实剖面"而非"给定这道地震输出对不对"。参考实现（闭环条件 WGAN）
   把地震一起喂进 D。当前结果说明这一点不致命，但确实是简化，文档里要说明。
2. **11 层 BatchNorm + batch=2**。GAN 中小批量 BN 的统计量噪声大；当前没出
   问题，换数据时要留意。
3. **最优权重按单轮 val 挑**，rec 在对抗阶段仍有 0.0012–0.0026 的起伏，
   保存的是第 670 轮。更稳的做法是固定轮数或取末 N 轮平均。
4. **预热轮数 300 是经验值**，未做敏感性分析。

## 验证

形状自检（未随仓发布） 覆盖生成器与判别器：

- 生成器输出与输入同尺寸（含 `H=1219`、`W=1`）
- GRU 沿 `H` 递推，窗口拼接在 `W` 上正确
- 判别器对 `(N,3,H,W)` 输出 `(N,)` 实数分数

## 文件

| 文件 | 内容 |
|------|------|
| `model.py` | 生成器 `InverseGenerator` 与判别器 `Discriminator` |
| `evaluator.py` | 评估模式，只用生成器 |
| `train.py` | 对抗训练：WGAN-GP + 重建预热 |
| `audit_balance.py` | 两项损失的梯度配比审计 |
| `audit_discriminator.py` | 判别器判别力与生成器多样性审计 |
| `run_train.py` | 训练与评估入口（薄封装 `inverse.run`） |
| `run_plot.py` | 结果出图（薄封装 `inverse.run`） |