# 反演方法

统一接口、统一输出。11 个方法，每个分**训练**与**评估**两种模式。

协议（张量布局、滑窗、还原、指标定义、符合性清单、各方法实测指标）**只在
[`STANDARD.md`](STANDARD.md)** 写一次；本文件只讲怎么跑、产物在哪、
以及方法分组。

## 目录

```
inverse/
├── base.py             双模式接口（Evaluator / TrainableMethod）
├── registry.py         方法注册表（按模式分别注册）
├── run.py              训练 / 评估 / 出图的共用流程（各方法的 run_*.py 只是薄封装）
├── dl_defaults.py      默认轮数、批量、窗口半径、设备选择
├── section_dataset.py  滑窗数据集（训练 15 道切片 / 评估逐道拼接）
├── dataset.py          实验数据集的 PyTorch 包装
├── io.py               结果存取（npz / 图）
├── util.py             公用工具（模块加载 / 指标 / 归一化）
├── forward_norm.py     归一化域与物理量纲的互转
├── geo_prior.py        地质先验（GMM 组分 → 门控目标 / 专家先验）
├── prior_meta.py       先验与训练元数据（<权重>.meta.json / .prior.json）
├── uncertainty.py      不确定性审计（覆盖、CRPS、ECE、PIT）
├── gradient_shield.py  梯度屏蔽（井位稀疏标签用）
├── plot_section.py     剖面 / 单道图
├── plot_uncertainty.py 不确定性三联图与校准图
├── plot_experts.py     专家与门控图
├── plot_common.py      出图公用（配色、坐标）
└── methods/            11 个方法，每个是 run_train.py / run_plot.py + 四件套
```

每个方法目录四个文件：

| 文件 | 内容 | 依赖 |
|------|------|------|
| `model.py` | 网络结构 | 无损失、无优化器 |
| `evaluator.py` | 加载权重 → 前向 | 仅 `model.py` + 权重 |
| `train.py` | 损失 + 优化器 + 循环 | 训练期用 |
| `README.md` | 方法说明、**局限与待办** | 仅在已完善的方法下 |

## 快速开始

入口在各方法目录，`run_train` 训练并自动评估，`run_plot` 出图：

```bash
# 训练（1000 轮，默认批量 2、窗口半径 7）
python -m inverse.methods.unet_gru.run_train --exp exp_s30 --seed 2024

# 只评估已有权重（不训练）
python -m inverse.methods.unet_gru.run_train --exp exp_s30 --eval-only

# 出图（--stride 1 = 不抽道，全剖面）
python -m inverse.methods.unet_gru.run_plot --exp exp_s30 --stride 1

# 换数据集（SEAM）
python -m inverse.methods.tcn.run_train --exp exp_seam_s30 --seed 2024
```

`inverse/run.py` 本身**不是**命令行入口（它的 `__main__` 只出现在文档字符串的
示例里），必须经方法目录的 `run_train.py` / `run_plot.py` 调用。

## 常用开关

| 开关 | 作用 |
|------|------|
| `--exp` | 实验数据集名（`exp_s30` / `exp_s100` / `exp_seam_s30` / `exp_seam_s100`） |
| `--epochs` / `--batch` / `--radius` | 轮数、批量、窗口半径（窗宽 `2r+1`） |
| `--lr` / `--weight-decay` | 省略则用方法 `train.py` 里的 `LR` / `WEIGHT_DECAY` |
| `--seed` | 固定随机种子（写进 `<权重>.meta.json` 的 `run.seed`） |
| `--tag` | 权重名后缀，消融实验单独落盘（`<method>_<tag>.pth`） |
| `--force` | 允许覆盖已有权重；**不加时不训练、直接跳过**（见下文） |
| `--resume` / `--ckpt-every` | 断点续训；仅对使用基类训练循环的方法有效（xLSTM 等），覆写 `fit` 的方法会声明 `supports_resume = False` 并忽略 |
| `--cfg` | JSON 覆盖配置，训练/评估/出图共用同一份 |
| `--eval-only` / `--stride` | 只评估、评估抽道间隔 |

## 产物与元数据

一个实验一个目录，权重与图都在里面：

```
outputs/experiments/<exp>/
├── weights/
│   ├── <method>.pth              权重
│   ├── <method>.pth.meta.json    方法 / 轮数 / 种子 / 配置 / 数据集指纹 / 先验
│   └── <method>.pth.prior.json   仅用地先验的方法：组分均值协方差、条件数、来源
└── figures/<method>_{sections,traces,...}.png
```

数据集侧还有 `data/<exp>/provenance.json`（数组 sha256、低频 sigma、划分 sha256、
代码提交、`fingerprint`）。三者合起来能回答"这个权重是哪份数据、什么配置、
哪个先验训练出来的"。

旧布局 `outputs/weights/<method>_<exp>.pth` 仍可读（`resolve_weight` 回退），
但新训练一律写新目录。

**唯一一条产物规则：已有权重默认不覆盖。** 训练命令发现目标权重已存在时直接
跳过训练并提示，要替换必须加 `--force`。这样跑冒烟、调超参、复现 bug 都不会
误伤已验收的 checkpoint。冒烟试代码时用 `--tag` 写到另一个文件名更省事。

## 接口

### 输入 `InversionInput`

```python
InversionInput(
    gathers,        # (n_angles, nz, nx) 深度域
    lowfreq,        # {"vp","vs","rho"} -> (nz, nx)，物理量纲
    angles, dz, dx,
    dt=None,        # 时间域才有
    axis="depth",   # "depth" | "time"
    truth=None, name="exp_s30",
)
```

**全流程在深度域**：正演输出深度域，反演在深度域，结果与真值同网格，
不需要任何时深转换。

### 输出 `InversionResult`

```python
InversionResult(
    mean={"vp":..., "vs":..., "rho":...},   # 必填，物理量纲
    std={...} | None,                        # 有 UQ 时填
    experts=(K,nz,nx) | None,                # MoE 类填
    gating=(K,nz,nx) | None,                 # 逐点和为 1
)
```

`validate()` 自动检查形状一致、无 NaN、std 非负、门控归一化。

## 两种模式

### 评估模式 `Evaluator`

```python
class MyEvaluator(Evaluator):
    name = "MyMethod"
    in_channels = 9

    def build_model(self):        # 只有网络结构
        return build_model()

    def forward(self, model, x):  # 纯前向
        return model(x)
```

基类负责：权重加载、设备管理、滑窗拼接、结果校验。

### 训练模式 `TrainableMethod`

```python
class MyTrainer(TrainableMethod):
    def build_model(self):
        return build_model()

    def compute_loss(self, pred, target, **kw):
        return F.l1_loss(pred, target), {"l1": ...}
```

基类负责：优化器、调度器、训练循环、验证、按验证集最优存权重、断点续训、
NaN 早停。覆写 `fit` 的方法（DeepEns / WGAN / Geo-VBMILE 等）需要自己声明
`supports_resume = False`。

## 数据来源

数据由 `preprocess` 生成，反演侧只读：

| 实验 | 数据集 | 说明 |
|------|--------|------|
| `exp_s30` / `exp_s100` | Marmousi2（AGL Elastic） | 1220×1361，dz=2.5 / dx=12.5；两档低频 sigma=30 / 100 采样 |
| `exp_seam_s30` / `exp_seam_s100` | SEAM 盐丘 | 1339×1751，dz=10 / dx=20；同样两档 sigma |

```python
from inverse.dataset import ExperimentDataset

ds = ExperimentDataset("exp_s30", split="train")
x, y = ds[0]                        # (6, 1220), (3, 1220)

data = ds.as_input()                # 整剖面，含物理量纲低频
data = ds.as_input(max_traces=8)    # 只取 8 道（逐道方法用）
```

SEAM 的纵向分辨率是 Marmousi2 的 1/4、横向 1/1.6，**低频 sigma 用采样点数
对齐**（两个数据集都取 30 / 100 采样），因此物理平滑尺度不同：Marmousi2 是
75 m / 250 m，SEAM 是 300 m / 1000 m。

## 方法状态

11 个方法全部实现并可训练/评估。**权威的实测指标与符合性检查见
[`STANDARD.md`](STANDARD.md) §9–§10**，此处只给分组：

| 组 | 方法 |
|----|------|
| 解析 | BLI（逐道贝叶斯线性化，无训练） |
| 确定性深度 | CNN / TCN / UNet-GRU / xLSTM / WGAN / Geo-MILE |
| 不确定性 | NSP / Evidential / DeepEns / Geo-VBMILE |

用到「地质先验」的两个方法（Geo-MILE / Geo-VBMILE）会从
`data/<exp>/prior_gmm.npz` 读井位 GMM，并把实际生效的先验写进
`<权重>.prior.json`；先验本身也作为 buffer 存进权重，评估时从权重读，不依赖
数据集目录当时的状态。

## 种子与确定性

`--seed` 会固定 python / numpy / torch / cuda 的种子，并打开 cuDNN 自动调优
（**速度优先**）。这保证**初始化与数据顺序**可复现，但 GPU 卷积仍非逐位确定，
同种子两次训练会有 ~1e-3 量级漂移（实测整网重复运行差 2e-4）。

需要逐位复现时开 `torch.backends.cudnn.deterministic = True`，代价约 2 倍变慢
（SEAM 上 TCN 从 0.31 s/轮 变 1.5 s/轮）。这一项留待专门实验再开。

因此：**小于 0.01 的方法间 R² 差异不足以排序**，见 STANDARD.md §10 的说明。

## 主方法的局限

各方法的**局限与待办**写在其目录下的 README，便于单独查看：

| 方法 | 主要局限 |
|------|---------|
| [BLI](methods/bli/README.md) | 后验区间偏宽（95% 覆盖 100%）、强反射处线性化失效、输出偏平滑、单道独立求解 |
| [UNet-GRU](methods/unet_gru/README.md) | 尺寸需 4 的倍数、BatchNorm 小批量不稳 |
| [Geo-VBMILE](methods/geovbmile/README.md) | 1σ 仍偏宽（0.83 对 0.683）、σ 的空间指示性 ρ≈0.45（受输入信息量限制）；地震闭环默认关闭 |
| [Geo-VBMILE](methods/geovbmile/README.md) | 门控须靠 GMM 组分责任度监督才会分化，KL(z) 权重不起作用 |
| [Geo-MILE](methods/geo_mile/README.md) | 不报不确定性、无 KL 正则；与 Geo-VBMILE 同配方，精度差 ≤0.0008（噪声内） |
| [xLSTM](methods/xlstm/README.md) | 参数量 24.9 M、收敛慢 |
| [DeepEns](methods/deepens/README.md) | 2–3σ 覆盖偏窄（0.84 / 0.92，尾部误差未被认知分歧覆盖）；训练代价约 5 倍 |

## 全局待办

- [x] xLSTM 断点续训（`--resume` + `<权重>.ckpt`，NaN 自动早停）
- [x] BLI 全剖面（后验精度与协方差与数据无关，只算一次：3.4 小时 → 约 30 秒）
- [x] SEAM 数据集接入（`make_seam` + `make_subset --src seam`）
- [ ] **各方法按统一种子（`--seed 2024`）重训后重测**：SEAM 已按种子重跑，
      Marmousi2 的 `exp_s30` / `exp_s100` 仍有未设种子的权重
- [ ] 确定性实验：`--seed` + `cudnn.deterministic` 下验证逐位复现，量化变慢幅度
