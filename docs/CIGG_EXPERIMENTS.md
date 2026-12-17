# 分类头诱导的梯度几何（CIGG）：B0–B3 与梯度几何诊断

[返回 README](../README.md) · [实验手册](research_guide_zh.md#cigg) · [训练入口](../semi/FixMatchCIGG.py) · [启动脚本](../scripts/run_cigg_ablation.sh) · [实现](../utils/cigg.py) · [测试](../tests/test_cigg.py)

状态：实现与数值验证已完成，**尚未运行任何完整训练**。第 5–10 节的读法与顺序是方案，不是观察到的结果。

![无监督特征梯度的来源、四种处理，以及保持不变的量](figures/paper/07-cigg.svg)

**图 1　只有一处梯度被替换。** A 从强视图 logits 的误差回溯到解码器特征。B 列出四种处理。C 列出与 FixMatch 保持一致的量，以及 FLARE10 前 25 步的诊断读数（第 5.1 节）。图中的数值是初始化附近的快照。

## 1. 要回答的问题

FixMatch 把无监督损失在类别空间的误差 e 经分类头映射到特征：`g_f = Wᵀ e`。如果分类头的类别方向高度相关、权重范数悬殊，不同语义错误产生的学习信号就会系统性不同。CIGG 在类别空间做一个带岭项的度量变换 `A = (Ŵ Ŵᵀ + εI)^(-1/2)`，再令 `g_f^new = Ŵᵀ A e`。它不修改前向预测，只修改无监督损失传向特征网络的梯度。

本方案有一个先决问题：**原始梯度几何是否确有系统性问题**。若类方向近似正交、范数相近，则 `A ≈ I`，预条件什么也没做，B2、B3 与 B0 的差别只能来自范数或噪声。所以第一步是读 B0 的诊断（第 5 节），不是直接比较四个臂的 Dice。

两点保留：

- 这个度量变换是候选算法。`A` 只由分类头的类方向 Gram 矩阵定义，不含 Fisher 信息，也不随损失曲率变化，对 `A` 本身也不求导。未经验证，不应把它称为自然梯度或最优语义梯度。
- 医学分割中的器官语义关系本来就不对称，强行白化可能放大噪声方向。因此用带岭项 ε 的局部预条件，并配上梯度范数匹配的对照 B3，用来区分收益来自方向改善还是有效学习率的变化。

## 2. 记号与四种处理

`e = ∂L_U/∂z_u` 是无监督损失在强视图 logit 上的梯度（含 λᵤ 与损失归一化），形状 `[N, C, D, H, W]`。`W ∈ R^(C×F)` 是分类头的类别权重（1×1×1 卷积核展平），`ŵ_c = w_c / ‖w_c‖`，`Ŵ` 是行单位化后的 `W`。`G = Ŵ Ŵᵀ` 是类方向的余弦 Gram 矩阵，迹为 C，平均特征值为 1。`A = (G + εI)^(-1/2)`，ε 由 `--cigg_eps` 给出，默认 0.1。

| ID | `--u_grad_mode` | 无监督损失传向解码器特征的梯度 | 含义 |
|---|---|---|---|
| B0 | `original` | `Wᵀ e` | 对照，FixMatch 自身的梯度 |
| B1 | `norm` | `Wᵀ e / ‖Wᵀ e‖` | 整步的无监督特征梯度归一化为单位范数，方向不变 |
| B2 | `precond` | `Ŵᵀ A e` | 类别空间预条件：同时去掉权重范数、解相关类方向 |
| B3 | `precond_match` | `(‖Wᵀ e_i‖ / ‖Ŵᵀ A e_i‖) · Ŵᵀ A e_i`，逐体素 | B2 的方向，B0 的逐体素范数 |

四臂都保留原有监督梯度与分类头自身的无监督梯度，λᵤ = 1.0。`--u_grad_mode` 也接受 ID（`B0` 到 `B3`，不分大小写）。

怎么读：

- **范数匹配按体素。** 体素 i 处的梯度是 F 维向量。B3 让每个体素的梯度范数等于 FixMatch 会给的范数，只改方向；体素之间谁的信号更强的分布不变。公式里的 ε 只是防除零：FixMatch 的单体素梯度只有约 1e-8，任何绝对常数相对它都不小，实现里按精确的零保护处理（[utils/cigg.py](../utils/cigg.py) 的 `_ratio`）。
- **B1 是粗对照。** 归一化针对整步的整个梯度张量，它把 ‖g_U‖ 强制为 1，而 ‖g_L‖ 由数据决定，等于每一步都在改无监督梯度与监督梯度的相对权重。读 B1 时必须同时看 `feat_grad_u_over_l`。
- **B2 一次改两件事。** 相对 B0，它同时去掉了每类的 `1/‖w_c‖` 并做解相关。诊断量 `u_grad_cos_wnorm`（只去权重范数）与 `u_grad_cos_white`（完整预条件）分开报告，用来看是哪一项在起作用。只去范数的臂（`Ŵᵀ e`）没有实现。
- **预条件子不参与求导。** `A` 由当前 `W` 算出，当作固定的线性映射，这是预条件 SGD 的做法，不是对变换本身的优化。
- **岭项的作用。** 对 `G` 的特征方向 λ，B2 的缩放是 `sqrt(λ / (λ + ε))`：强方向缩小，弱方向放大但不超过 `1/sqrt(ε)`（ε = 0.1 时约 3.2 倍）。相关系数 0.9998 的两个类方向（λ ≈ 2 与 0.0002）在 ε = 0.1 下几乎不被解相关。这是有意的限制，不是遗漏；它由 `tests/test_cigg.py` 的 `test_whitening_untangles_correlated_class_directions_and_the_ridge_caps_it` 固定下来。

## 3. 实现：只动一处梯度

- **模型不变。** 分类头仍是 `unet_3D_wtcls` 的带偏置 1×1×1 卷积。同一种子下四臂的权重逐位相同，前向也相同，教师产生伪标签的机制不变。
- **训练步不变。** 入口把 [utils/semi_runner.py](../utils/semi_runner.py) 的 `_step_ema_teacher` 原样包起来调用。[utils/cigg.py](../utils/cigg.py) 只在学生的分类头上挂一个前向钩子：给无监督样本的 logit 加一个精确的零（fp32），数值不变，但让反向钩子能读到 fp32 的 `e`；再在解码器输出上挂一个张量钩子，把无监督行的梯度整体替换为处理后的梯度（B0 不替换）。监督行的梯度、分类头自身的无监督梯度、EMA 和教师都不经过这个钩子。
- **替换而不是抵消。** 处理后的梯度直接替换原值，不做“先减后加”，避免 bf16 下的抵消误差。它到达 bf16 的特征张量时舍入一次；fast 协议的特征梯度本来就以 bf16 计算。
- **已验证的性质**（[tests/test_cigg.py](../tests/test_cigg.py)）：四臂的前向、带标注行的梯度、分类头的权重与偏置梯度与原版逐位相同；无监督特征梯度与闭式解一致；B3 的逐体素范数保持到 1e-7；B0 经过训练器真实的 EMA 步，与 `semi/FixMatch.py` 的 fast 协议逐位相同（CPU fp32、CPU bf16 autocast，以及 CUDA bf16 autocast 确定性模式下 5 步 38/38 个参数相同，学生与教师皆是）。
- **只支持 `--protocol fast`。** 钩子依赖合并的学生前向，其中最后 `n_u` 个样本是强视图。`reference` 协议按定义是未改动的步，入口在创建任何目录之前就拒绝它；`--paradigm` 只支持 `ema_teacher`。
- **开销**（完整尺寸冒烟，2026-12-17）。FLARE10 真实数据，`64×128×128`，batch 4 + 4，bf16，GPU 增强，经真实的训练循环各跑 25 步（前 5 步不计），每臂两轮。整步的峰值已分配显存：FixMatch 9.48 GiB，B0–B3 均为 9.92 GiB（四臂记录同一组诊断量，所以开销相同）。钩子的临时张量出现在反向后期，此时前向的激活大多还在，所以峰值增加约 0.44 GiB，而不是临时张量的总和；步后的显存平稳，不随步数增长。四臂每步都比 FixMatch 多约 35–55 ms，臂之间没有可分辨的差别（与他人共用 GPU 时测得，仅供参考）。默认分配器下 FixMatch 这一步预留到 14.0 GiB（`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 时 10.5 GiB），在 24 GB 的卡上与别的任务共用时要留出这个余量。

## 4. 各臂的共同条件

- FLARE10，75 个 epoch，λᵤ = 1.0，阈值取 YAML 的 0.95，`--protocol fast`，同一种子。
- 数据顺序、增强、AMP、AdamW、多项式学习率、EMA 和验证都来自共享训练循环。互相比较的臂必须用同一协议；B0 不与 reference 协议的 FixMatch 混用。
- ε 取默认的 0.1。`Ŵ Ŵᵀ` 的平均特征值为 1，0.1 把任一类方向的放大限制在约 3.2 倍。改变 ε 用新的运行目录（实验名带 `_e<ε>`）。

## 5. 先读诊断：原始梯度几何有没有系统性问题

每步记录，逐 epoch 取均值，写入 `epoch_metrics.csv`、TensorBoard 的 `epoch/*` 和 `summary.json` 的 `last_*`。四臂都记录同一组量，所以 B0 的行回答的是“沿着基线轨迹，预条件会做什么”。

| 量 | 含义 | 回答什么 |
|---|---|---|
| `gram_eig_min` / `gram_eig_max` | `Ŵ Ŵᵀ` 的最小、最大特征值（均值 1） | 类方向是否相关：最小远小于 1、最大远大于 1 才是 |
| `gram_offdiag_abs_mean` | 两个不同类方向的 \|cos\| 的均值 | 同上，更直观 |
| `w_norm_min` / `w_norm_max` | 类权重范数的最小、最大值 | 权重范数是否悬殊 |
| `u_grad_cos_wnorm` | `cos(Wᵀ e, Ŵᵀ e)` | 只去权重范数会把梯度转多少 |
| `u_grad_cos_white` | `cos(Wᵀ e, Ŵᵀ A e)` | 完整预条件会把梯度转多少 |
| `u_grad_cos_applied` | `cos(Wᵀ e, 本臂实际送入的梯度)` | 本臂实际转了多少；B0、B1 恒为 1 |
| `u_grad_norm_orig` / `_white` / `_applied` | `‖Wᵀ e‖`、`‖Ŵᵀ A e‖`、实际送入的范数 | 有效学习率变了多少 |
| `feat_grad_l_norm` / `feat_grad_u_norm` / `feat_grad_u_over_l` | 到达解码器特征的监督梯度范数、处理后的无监督梯度范数、二者之比 | 无监督梯度在特征梯度里占多大份额 |
| `select_rate`、`select_fg_share`、`feat_norm_mean`、`head_w_norm_mean`、`head_bias_abs_mean` | 与 SCD-Head 相同的量和口径 | 伪标签的剂量与分类头的状态 |

余弦都是整步张量的全局余弦，不是逐体素平均；范数是各步范数的均值，不是合并后的范数。

读 B0 的那一行：

- `u_grad_cos_white` 一直接近 1（例如 ≥ 0.99）：预条件几乎不改方向，B2、B3 与 B0 的差别只可能来自范数或噪声，不值得训练它们。
- `feat_grad_u_over_l` 很小（例如 < 0.1）：无监督梯度在特征处本就是小头，处理它的影响有限，应结合 GradPath 的 R1、R2 一起读。
- `u_grad_cos_wnorm` 已经明显低于 1，而 `u_grad_cos_white` 与它接近：起作用的是权重范数，不是类方向的相关，这更接近 SCD-Head 的 A1。
- 只有 `u_grad_cos_white` 明显低于 1、且 `feat_grad_u_over_l` 不小，“原始梯度几何有系统性问题”才成立，B2、B3 的对照才有意义。

### 5.1 冒烟前 25 步的读数（B0 对照）

完整尺寸冒烟（第 3 节）两轮各 25 步，B0 臂逐步记录的诊断取均值如下。这是随机初始化附近的快照，只说明各个量在同一尺度上的读数，不是训练结论；论文图 07 的 C 面板引用其中三行。

| 量 | 第 1 轮 | 第 2 轮 | 读法 |
|---|---:|---:|---|
| `gram_eig_min` / `gram_eig_max` | 0.0070 / 8.18 | 0.0066 / 8.21 | `Ŵ Ŵᵀ` 的谱，均值 1，两端相差约三个数量级 |
| `gram_offdiag_abs_mean` | 0.523 | 0.528 | 不同类方向的平均 \|cos\| |
| `w_norm_min` / `w_norm_max` | 1.48 / 3.75 | 1.49 / 3.76 | 类权重范数的范围 |
| `u_grad_cos_wnorm` | 0.995 | 0.996 | 只去掉类权重范数几乎不转动梯度 |
| `u_grad_cos_white` | 0.804 | 0.810 | 完整预条件把梯度转开约 37° |
| `u_grad_norm_wnorm` / `u_grad_norm_orig` | 0.374 | 0.367 | 只去掉类权重范数后的范数比 |
| `u_grad_norm_white` / `u_grad_norm_orig` | 0.248 | 0.238 | B2 相对 B0 的范数比 |
| `feat_grad_u_over_l` | 0.105 | 0.124 | 无监督与监督梯度在解码器特征处的范数比 |

按第 5 节的规则读这两列：`u_grad_cos_white` 明显低于 1，而 `u_grad_cos_wnorm` 接近 1，转动的来源是类方向的相关，不是权重范数；`feat_grad_u_over_l` 刚过 0.1，无监督梯度在特征处只占一成左右。初始化附近读数成立，训练中期是否仍成立要看 B0 完整训练的逐 epoch 轨迹。

## 6. 对照阶段：命令

```bash
export PY=/home/hongyu/miniconda3/envs/new/bin/python   # 或任意带 CUDA 的 torch 环境

# 先只打印命令
bash scripts/run_cigg_ablation.sh --python $PY --dry-run

# 第一步：只跑 B0，读它的诊断（第 5 节）。几何没有系统性问题时到此为止
bash scripts/run_cigg_ablation.sh --python $PY --arms B0

# 四臂，种子 2026，阈值取数据集 YAML 的 0.95
bash scripts/run_cigg_ablation.sh --python $PY

# 扩到三个种子，在 GPU 5 和 6 上排队
bash scripts/run_cigg_ablation.sh --python $PY --gpus 5,6 --seeds 2026,1024,2027

# 单次运行
python semi/FixMatchCIGG.py --cli_dataset FLARE10 --device cuda:1 --u_grad_mode B3 --exp cigg_check

# CPU 回归
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 python -m pytest -q tests/test_cigg.py
```

同一个种子的四个臂相邻启动，初值相同。已完成的运行会被跳过，中断的运行从 `latest.pth` 续训。启动器只接受 `--protocol fast`。

汇总表 `cigg_<数据集>_seeds<种子>_thresh<阈值>.md` 在启动器结束时写出：每个种子的最优 Dice（学生与教师）、末期的 HD95、入选率、U/L 梯度范数比、两个余弦、U 范数比、Gram 特征值与类权重范数，以及跨种子的均值与标准差。先用一个种子核对诊断是否合理，确认后再加种子。

## 7. 剂量核对：接受率匹配

处理只改梯度、不改前向，但学生学得不同，教师随之不同，0.95 下的接受率也可能不同。若 B2、B3 与 B0 的 `select_rate` 相差明显，固定阈值下的 Dice 差异可能只是伪标签数量的差异。做法与 SCD-Head 第二阶段相同：

```bash
# B0 与 B3 各在四个额外阈值下跑一次；0.95 的运行沿用第 6 节的结果
bash scripts/run_cigg_ablation.sh --python $PY --gpus 5,6 --arms B0,B3 --thresholds 0.8,0.9,0.98,0.99

# 与参照（B0，YAML 阈值）匹配。离线，不需要 GPU
python scripts/scd_acceptance_match.py --family cigg --ckpt-root ./checkpoints/CIGG \
    --seeds 2026 --arms B3 --thresholds yaml,0.8,0.9,0.98,0.99
```

匹配的口径与边界见 [SCD 第一阶段实验](SCD_HEAD_STAGE1_EXPERIMENTS.md) 第 5 节：接受率取全程各 epoch `select_rate` 的均值，匹配是近似的，不做外推，按构造匹配的做法没有实现。

## 8. 判读

| 观察 | 读法 |
|---|---|
| B0 的 `u_grad_cos_white` 接近 1 | 原始梯度几何没有本方法能修的问题。到此为止，不把 B2、B3 的任何差异当作证据。 |
| B2 与 B0 不同，B3 与 B0 接近 | 差异来自范数，即有效学习率，不是方向。 |
| B3 与 B0 不同 | 方向确有影响。B3 更好说明预条件的方向有益；B3 更差说明白化放大了噪声方向，先试更大的 ε。 |
| B1 与 B0 差异大 | 只改范数就改变了结果，该设置对无监督梯度的尺度敏感。B2 的收益要与 B1 的方向比较后再下结论。 |
| B2 与 B3 同向，B3 的跨种子方差更小 | 范数匹配去掉了不稳定因素，保留 B3。 |
| `u_grad_cos_wnorm` 低，`u_grad_cos_white` 与它接近 | 起作用的是权重范数，不是解相关。与 SCD-Head 的 A1 对照。 |
| 匹配接受率后差距消失 | 收益来自伪标签的数量，不是梯度几何。 |
| 匹配接受率后差距保留 | 收益与数量无关。用更多种子确认，再看各器官的 Dice。 |

单种子的差异不作为结论。B0 就是 FixMatch fast 协议的逐位复现，已有的 FixMatch fast 基线在数值上可以当作 B0，但它没有诊断列，回答第 5 节的问题仍要跑一次 B0。

## 9. 与其他方向的关系和边界

- GradPath 的 R0、R1、R2 决定无监督梯度流向哪些参数；CIGG 在 R0 的基础上决定它流进特征网络时的方向与范数。两者可以叠加，本方案没有做。
- 这里的度量变换不是自然梯度：`A` 不含 Fisher 信息，也不随损失变化；“最优语义梯度”没有定义。B2、B3 的结果只能说明这一种预条件在该设置下有没有用。
- B2 把去权重范数与解相关绑在一起；只去范数的臂未实现，靠 `u_grad_cos_wnorm` 与 `u_grad_cos_white` 的差别来分辨。
- 范数匹配只实现了逐体素的版本；每步一个标量的整体匹配未实现。
- 四臂只改变无监督梯度。监督梯度的几何（Dice 与交叉熵之和、带标注批的构成）不在这组实验的范围内。
- 没有任何完整训练结果。第 8 节是预先写下的规则，不是观察。

## 10. 顺序与预算

1. 种子 2026 的 B0：1 次运行，读第 5 节的诊断，决定是否继续。
2. 同一种子的 B1、B2、B3：3 次运行。
3. 把前两步扩展到三个种子。
4. 接受率相差明显时，B0、B3 的扫描：8 次运行。

沿用 SCD-Head 的估计：FLARE10 的 fast 协议约每次迭代 0.7–0.9 秒，一次 75 个 epoch 的运行约 8–10 小时，仅为估计，以第一次运行 `summary.json` 里的 `total_train_time_sec` 为准。每步比 FixMatch 多约 35–55 ms（共用 GPU 时测得，见第 3 节；四臂相同），约占一步的 3–5%。四臂一个种子约 32–40 GPU 小时。

## 11. 产出文件

- 运行目录：`<checkpoint-path>/FixMatchCIGG/Ep75bs4_flare22_seed<种子>_label10/thresh<阈值>_FixMatchCIGG_<臂>[_e<ε>][_t<阈值>]_<数据集>_seed<种子>/`。`epoch_metrics.csv` 是逐 epoch 的入选率、特征范数、类权重范数与梯度几何诊断；`summary.json` 保存最优 Dice 和末期的这些量；`log/` 是文本日志和 TensorBoard。
- 启动器：`summaries/<实验名>.json`、`ablation_logs/<实验名>.log` 和汇总表 `cigg_<数据集>_seeds<种子>_thresh<阈值>.md`，默认在 `./checkpoints/CIGG` 下。
- 匹配分析：`cigg_acceptance_match_<数据集>.md`。
