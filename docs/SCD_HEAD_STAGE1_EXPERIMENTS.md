# 分类头第一阶段实验：A0–A3 与接受率匹配

[返回 README](../README.md) · [实验手册](research_guide_zh.md#scd-head) · [训练入口](../semi/FixMatchSCD.py) · [启动脚本](../scripts/run_scd_head_ablation.sh) · [匹配分析](../scripts/scd_acceptance_match.py)

状态：配置与计划已就绪，下列运行尚未执行。文中的实测数字来自实现时的短探针（FLARE10，种子 2026，前 150–250 次迭代），不是本实验的结果。

## 1. 要回答的问题

标准分类头的 logit 同时依赖特征的方向和范数。FixMatch 用教师置信度不低于 0.95 筛选伪标签，而置信度可以靠增大范数抬高，不需要改变方向。于是“入选了更多伪标签”和“方向学得更好”在结果里混在一起。本阶段把两件事分开：

1. 把分类头改成归一化的参数化之后，分割结果是否变化。
2. 如果有变化，它是否只是来自入选的伪标签变多或变少。

## 2. 四个头与特征梯度

| ID | Feature | Head | 体素 i、类别 c 的 logit | `--head` |
|---|---|---|---|---|
| A0 | 原 U-Net | Linear | `w_cᵀ f_i + b_c` | `linear` |
| A1 | 原 U-Net | Weight-normalized Linear | `ŵ_cᵀ f_i + b_c`，其中 `ŵ_c = w_c / ‖w_c‖` | `w_norm_linear` |
| A2 | 原 U-Net | Cosine | `s · ŵ_cᵀ f̂_i`，其中 `f̂_i = f_i / ‖f_i‖`，`s` 固定 | `scd_fixed` |
| A3 | 原 U-Net | Cosine + learnable scale | 同上，`s` 可学习且恒为正 | `scd` |

`--head` 也接受 ID（`A0` 到 `A3`，不分大小写）。`f_i` 是解码器最后一层在体素 i 的特征，`w_c` 是类别 c 的分类权重。

对单个 voxel 的交叉熵 ℓ（`p = softmax(z)`，`y` 为 one-hot），特征梯度为：

- A0：`∇_f ℓ = W (p − y)`
- A1：`∇_f ℓ = Ŵ (p − y)`
- A2、A3：`∇_f ℓ = (s / ‖f‖) (I − f̂ f̂ᵀ) Ŵ (p − y)`

怎么读：

- A1 与 A0 的梯度只差每一类的 `1 / ‖w_c‖` 缩放。类权重范数不再进入 logit，特征范数仍然线性进入：`f → κ f` 时，偏置以外的部分放大 κ 倍。
- A2、A3 的梯度被投影到特征方向的切空间，`f̂ᵀ ∇_f ℓ = 0`。方向不变时 logit 对 `‖f‖` 不敏感，沿 `f` 自身的方向移动不改变 logit，所以分类头传回的这一项梯度所引起的 logit 变化只能来自角度。梯度幅值与 `s / ‖f‖` 成正比。
- 监督项里的 Dice 损失只是把残差 `p − y` 换成另一个向量，投影结构不变。
- 这些都是单步梯度的性质。训练是否因此更多体现为方向的改变而不是范数放大，是待验证的假设，看各臂的 `epoch/feat_norm_mean` 轨迹。

三个公式在 [tests/test_scd_head.py](../tests/test_scd_head.py) 中与自动微分逐项核对（`test_feature_gradient_matches_the_closed_form`）。

## 3. 各臂的共同条件

- **特征网络**：四个臂都是 `unet_3D_wtcls` 的编码器和解码器。同一种子下，四个臂的编码器、解码器和类权重（A0、A1 还有偏置）的初值逐位相同，只有头的函数形式不同。
- **训练流程**：数据顺序、增强、AMP、AdamW、多项式学习率、EMA 和验证都来自 [utils/semi_runner.py](../utils/semi_runner.py)。A0 的训练步与 `semi/FixMatch.py` 逐位一致。
- **数据与预算**：FLARE10，75 个 epoch，λᵤ = 1.0，`--protocol fast`。互相比较的臂必须用同一协议。
- **尺度**：A2、A3 的初值 `--scd_scale_init 8`，依据见实验手册的 SCD-Head 一节。A3 的尺度不做权重衰减。
- **相邻两臂的差别**：A0→A1 去掉类权重范数；A1→A2 去掉特征范数和偏置，并把尺度固定；A2→A3 让尺度可学习。A1→A2 一次改了三处。去掉偏置是因为余弦头的定义里没有偏置，偏置会给每一类一个不经过角度的平移。如果 A1 与 A2 的差异无法归因，需要再补一个带偏置的余弦臂，目前没有实现。

## 4. 第一阶段：固定阈值的正式对照

```bash
export PY=/home/hongyu/miniconda3/envs/new/bin/python   # 或任意带 CUDA 的 torch 环境

# 先只打印命令
bash scripts/run_scd_head_ablation.sh --python $PY --dry-run

# 种子 2026：A0 到 A3 各一次，阈值取数据集 YAML 的 0.95
bash scripts/run_scd_head_ablation.sh --python $PY

# 扩到三个种子，在 GPU 5 和 6 上排队
bash scripts/run_scd_head_ablation.sh --python $PY --gpus 5,6 --seeds 2026,1024,2027
```

同一个种子的四个臂相邻启动，初值相同。已完成的运行会被跳过，中断的运行从 `latest.pth` 续训。

汇总表 `scd_head_<数据集>_seeds<种子>_thresh<阈值>.md` 在启动器结束时写出：每个种子的最优 Dice（学生与教师）和末期的 HD95，以及跨种子的均值与标准差。

先用一个种子核对实现：各臂的入选率和 A3 的尺度轨迹是否合理。确认无误后再加种子。

## 5. 第二阶段：接受率匹配的诊断

为什么必须做：换头之后，0.95 对应的接受率可能剧烈变化。短探针里，尺度从 4 起步的余弦头前 90 次迭代的接受率为 0，而线性头前 25 次迭代的平均接受率约 30%。固定阈值下看到的 Dice 差异，可能只是伪标签数量的差异。

**接受率**指教师置信度不低于阈值的弱视图体素比例，逐 epoch 写在每次运行的 `epoch_metrics.csv` 的 `select_rate` 列。一次运行的接受率取全程各 epoch 的均值。`select_fg_share` 是入选体素中非背景的比例。

1. **先看第一阶段的数据。** 如果各臂在 0.95 下的接受率已经接近，固定阈值对照本身就近似是匹配对照；如果相差明显，做下一步。
2. **阈值扫描。** 每个臂在若干固定阈值下各跑一次，每个阈值有自己的运行目录。
3. **匹配。** 对每个臂、每个种子，取接受率最接近参照运行的那一次，参照运行默认是同一种子的 A0（YAML 阈值）；再用夹住参照接受率的两次运行做线性插值。
4. **读数。** 把固定阈值下的 ΔDice 与匹配接受率后的 ΔDice 并排看。

```bash
# 扫描：A0 与 A3 各在四个额外阈值下跑一次，一个种子共 8 次运行
bash scripts/run_scd_head_ablation.sh --python $PY --gpus 5,6 \
    --arms A0,A3 --thresholds 0.8,0.9,0.98,0.99

# 与参照（A0，YAML 阈值）匹配。yaml 把第一阶段的运行纳入；离线，不需要 GPU
python scripts/scd_acceptance_match.py --ckpt-root ./checkpoints/SCD_Head --dataset FLARE10 \
    --seeds 2026 --arms A3 --thresholds yaml,0.8,0.9,0.98,0.99
```

每个阈值有自己的运行目录和实验名。显式的 `0.95` 与 YAML 的 0.95 是两次不同的运行（实验名多一个 `_t0.95`），所以扫描列表里不要重复列出 YAML 已有的阈值；第一阶段的运行就是 0.95 下的结果。若想让启动器把 0.95 下的运行一起补齐，在列表里写 `yaml`，它沿用第一阶段的实验名，已完成的会被跳过。

反方向也可以比：`--reference A3 --arms A0` 把 A0 的扫描匹配到 A3 在 0.95（YAML 阈值）下的接受率。`--reference-thresh` 只在参照是某个显式阈值的运行时才需要。

读数时的边界：

- **匹配是近似的。** 接受率随训练变化，全程均值相同的两次运行，前期和后期的剂量仍可能不同。报告的 Runs 表同时给出最后一个 epoch 的接受率，用来检查这一点。
- **余弦头的置信度有上限。** logit 不超过 `s`，高阈值下接受率可能一直是 0。这样的运行仍列在表里，用来说明扫描到了哪里。
- **不做外推。** 参照接受率落在某个臂的扫描范围之外时，这个臂只有最近邻一列有数。
- **按构造匹配的做法没有实现。** 每个批次按置信度取前 q 比例的体素，可以让各臂的接受率严格相等，但它把绝对阈值换成了相对排序，是另一种筛选规则。

## 6. 判读

| 观察 | 读法 |
|---|---|
| A0 与 A1 接近，匹配后仍如此 | 类权重范数不是置信度膨胀的有效通道。 |
| A1 与 A0 不同 | 权重范数起作用，对照 `epoch/head_w_norm_mean` 的轨迹。 |
| A2 或 A3 与 A1 不同 | 特征范数（或偏置）起作用，对照 `epoch/feat_norm_mean` 的轨迹。 |
| A3 好于 A2 | 尺度需要自适应，同时报告 A3 末期的 `s`。 |
| A3 好于 A0，匹配后差距消失 | 收益来自伪标签的数量，不作为结构改进，转向剂量本身。 |
| A3 好于 A0，匹配后差距保留 | 收益与数量无关，用更多种子确认，再看各器官的 Dice。 |

匹配之后还要看 `select_fg_share`：接受率相同时前景占比更高，说明选中的伪标签构成更好。

## 7. 顺序与预算

1. 种子 2026 的第一阶段：4 次运行。
2. 接受率相差明显时，A0、A3 的扫描：8 次运行。
3. 把前两步扩展到三个种子。

冒烟测试里 FLARE10 的 `fast` 协议约为每次迭代 0.7–0.9 秒（含从磁盘读取），一次 75 个 epoch 的运行估计 8–10 小时，仅为估计，以第一次运行 `summary.json` 里的 `total_train_time_sec` 为准。按此估计，第一阶段一个种子的 4 次运行约 32–40 GPU 小时。

## 8. 产出文件

- 运行目录：`<checkpoint-path>/FixMatchSCD/Ep75bs4_flare22_seed<种子>_label10/thresh<阈值>_FixMatchSCD_<臂>[_s8][_t<阈值>]_<数据集>_seed<种子>/`。`epoch_metrics.csv` 是逐 epoch 的尺度、特征范数、类权重范数、入选率和前景占比；`summary.json` 保存最优 Dice 和末期的这些量；`log/` 是文本日志和 TensorBoard。
- 启动器：`summaries/<实验名>.json`、`ablation_logs/<实验名>.log` 和汇总表 `scd_head_<数据集>_seeds<种子>_thresh<阈值>.md`。
- 匹配分析：`scd_acceptance_match_<数据集>.md`。
