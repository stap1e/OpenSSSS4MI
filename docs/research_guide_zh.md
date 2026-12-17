# OpenSSSS4MI 实验手册

[返回 README](../README.md) · [U-Gain V2 规格](U_GAIN_MECHANISM_V2_ALGORITHM_SPEC.md) · [LoopUNet 对照设计](loop_unet.md) · [LoopUNet FLARE10 初步结果](loop_unet_flare10_results.md)

## 如何选择实验

[配置与数据](setup_zh.md) · [论文图解](paper_atlas_zh.md) · [离线图册](index.html) · [GradPath](#gradpath) · [SCD](#scd-head) · [MoE](#moe-head) · [CIGG](#cigg)

| 研究问题 | 先看的对照 | 需要共同报告的量 |
| --- | --- | --- |
| 无标签梯度在哪部分有效 | [GradPath](#gradpath) R0 / R1 / R2 | 末轮 EMA、特征和头部的梯度 |
| 高置信是否主要来自尺度 | [SCD](#scd-head) A0 / A3，再匹配入选率 | 覆盖率、前景占比、尺度 |
| 门控是否需要输入信息 | [MoE](#moe-head) H1 / H4 | 门控变化、专家一致率、逐器官 Dice |
| 是否需要调整体素选择 | [ThreshGuide](#threshguide) 或 [Voxel Detox](#voxel-detox) | 各类阈值、有效分母、入选量 |
| 计算深度与参数量能否分开 | [LoopUNet](#loopunet) R2 / R2U | 同深度结果、参数量、耗时 |
| 无监督梯度的几何是否有系统问题 | [CIGG](#cigg) 先读 B0 的诊断，再 B2 / B3 | 梯度夹角、无监督与监督梯度的范数比、入选率 |

> 公开 FLARE10 示例使用两轮和阈值 0.90。头部研究中的 75 轮和 0.95 来自实验配置。运行前用 `python scripts/check_presets.py --dataset FLARE10` 查看生效值。

先建立一个可重放的对照。研究无标签收益时从 U-Gain 开始，固定有标签批次和增强，再用 SGDyna 分解更新。研究器官漂移时先观察同一病例的时间序列，再分别修改 ThreshGuide 的入选规则或 Voxel Detox 的权重。LoopUNet 改变计算图，建议单独验证后再与半监督方法组合。

以下示例假设从仓库根目录启动，已按 README 安装环境。脚本中的 `cuda:0` 仅为示例。标有“训练”的命令会实际使用 GPU。首次检查可在命令末尾加 `--help`。

```bash
export PYTHONPATH="."
export OPENSSSS_CKPT="./checkpoints"
```

## GradPath

![有标签分支保持完整，无标签梯度按参数组分流](figures/paper/02-gradpath.svg)

R0 同时更新特征与头，R1 只让 U 梯度进入特征，R2 只让 U 梯度进入头。三臂统一使用 fast。R1 在分类操作中分离头参数，保留到特征的导数。R2 在进入分类头前分离特征。这里的 R2 与下文全监督 LoopUNet 两步共享模型属于不同研究。

```bash
# 仅打印三条训练命令
bash scripts/run_grad_path_ablation.sh --python python --gpus 0 --dataset FLARE10 --seed 2026 --modes R0,R1,R2 --dry-run
# 仅检查路由
CUDA_VISIBLE_DEVICES="" python -m pytest -q tests/test_fixmatch_grad_path.py
```

[实现](../semi/FixMatchGradPath.py) · [启动器](../scripts/run_grad_path_ablation.sh) · [原流程图](figures/gradpath.svg)

## U-Gain

[训练入口](../semi/experiments/train_u_gain.py) 定义实验变量，[共享训练循环](../semi/experiments/common/train_core.py) 管理数据流、反向传播、优化器、EMA 和保存。[V2 干预](../semi/experiments/common/umech_v2.py) 处理语义扰动、梯度分解及真实更新量。[TriggerMatchV2](../semi/TriggerMatchV2.py) 为研究框架提供参数和状态接口，保留它是为了兼容实验协议。比较纯 FixMatch 时须核对实际启用的掩码。

```bash
# 只查看可用开关和 V2 实验清单
python semi/experiments/train_u_gain.py --cli_dataset FLARE10 --help
python semi/experiments/train_u_mech.py --cli_dataset FLARE10 --help
bash semi/scripts/run_umech_v2.sh --list
```

1. 在 `common/u_term.py` 核对选择掩码、损失分母和 λ。除以有效体素数时，覆盖率参与决定梯度强度。除以权重和时，低覆盖率下单个体素的相对作用可能变大。
2. 在 `umech_v2_harness.py` 对齐输入、教师和起始状态。语义扰动应同时报告覆盖率、实际目标改变率与器官组成。
3. 比较监督梯度与已乘 λ 的无监督梯度。分别记录夹角、范数比、正交能量及优化器更新范数。仅凭正交能量不能判断方向有益。
4. 查看 [V2 实验定义](../semi/experiments/umech_v2_arms.py) 中的参考路径。生成清单不产生权重。分叉实验需要先生成对应参考模型和优化器状态。

## SGDyna

[训练干预](../semi/experiments/sgdyna_harness.py) 通过 `train_u_mech.py` 的 `--sgdyna_mode` 进入。[离线入口](../semi/experiments/sgdyna_diagnostics.py) 从已有检查点出发。不要将单步验证损失的变化直接外推到完整训练。

| 模式 | 送入优化器的无标签梯度 | 建议对照 |
|---|---|---|
| D0 | 随机取组内一个实际梯度 | 自然波动基准 |
| D1 | 组均值 | D0 与 D1 比较平均化影响 |
| D2 | 组均值加分块各向同性噪声 | 与 D1 比较噪声强度 |
| D3 | 组均值加结构化低秩噪声 | 与 D2 比较协方差结构 |

默认每组 4 个无标签批次，记录实际前向次数和计算成本。离线实验 C 同时生成 AdamW 与函数空间诊断。检查 [config.py](../semi/experiments/sgdyna/config.py) 中 `REF_DIR`、`CHECKPOINTS` 和 `UGAIN_REF_DIR`，确认数据和参考权重存在后再运行第二行。

```bash
python semi/experiments/sgdyna_diagnostics.py --help
python semi/experiments/sgdyna_diagnostics.py --experiment C --device cuda:0
```

[虚拟更新](../semi/experiments/sgdyna/optimizer_counterfactual.py) 为每个候选复制模型和 AdamW 状态，防止候选间污染。结果目录为 `results/structured_gradient_dynamics/`。`sgdyna_queue.py` 是原服务器的调度器，使用前先检查 GPU 列表、CPU 亲和性、可用内存和状态文件。

## Foreground Erosion

先运行只读数据检查。`--audit-only` 不需要模型，也不执行推理。

```bash
python invest/probe_train_h5.py --dataset FLARE10 --audit-only --out results/audit_flare10
```

看 `audit.json` 的病例数、顺序哈希、标签键、异常索引和形状范围。正式分析时传入同一分支、同一目录、按 epoch 递增的文件。以下路径需换成实际保存的权重。

```bash
python invest/probe_train_h5.py --dataset FLARE10 --roles train_l train_u \
  --checkpoints ./checkpoints/run/ep10_model.pth ./checkpoints/run/ep34_model.pth \
  --limit 1 --device cpu --out results/paired_flare10
```

[迁移矩阵](../invest/train_h5_metrics.py) 按低置信背景、高置信背景、低置信前景、高置信前景编码为 0 至 3，行对应较早时刻，列对应较晚时刻。同步报告 3→1、1→3、预测体积比与小器官表现。没有 GT 的病例只能说明模型改变了预测。只有已知真值时才可归因于纠错或遗忘。

[压力测试](../invest/stress_test_anti_erosion.py) 包含分类头分离、背景软化和对称软目标等干预。历史 AMOS 结果曾受 DiceLoss 实现影响。复现时从同一修复版本和同一锚点分叉，核对 λ、步数与学习率，避免混用旧权重。

## ThreshGuide

![左图展示同一置信度场，中图比较门控，右图演示类阈值搜索](figures/paper/06-selection.svg)

只读 C 面板即可理解本节。A、B 共用合成置信度，B 的线性门控单独归入下一节。

```bash
# 训练
python semi/ThreshGuide.py --cli_dataset FLARE10 --device cuda:0 --exp tg_ref --seed 2026
python semi/ThreshGuide_ablation.py --cli_dataset FLARE10 --help
```

[共享校准器](../semi/thresholds.py) 将教师在有标签体素上的预测按类别降序排列。在第 k 个位置计算 `2 TP(k) / (k + GT 数量)`，只在同分组末尾取候选，以匹配实际的 `>=` 规则。无有效候选时保留旧阈值。校准质量来自标注批次，泛化效果仍需在独立验证集检查。

`semi/ThreshGuide.py` 使用 SemiOrgan 管线，`methods/ThreshGuide.py` 保留另一套加载及计算量记录逻辑。两者共享搜索与更新，消融入口保留独立扩展版本。比较时固定加载管线，记录每类阈值、覆盖率和验证 Dice。

## Voxel Detox

```bash
# 三个训练实验。除指定开关和实验名外保持参数相同
python semi/FixMatch_detox.py --cli_dataset FLARE10 --device cuda:0 --seed 2026 --exp fm_ref
python semi/FixMatch_detox.py --cli_dataset FLARE10 --device cuda:0 --seed 2026 --exp wide --detox_wide_gate
python semi/FixMatch_detox.py --cli_dataset FLARE10 --device cuda:0 --seed 2026 --exp wide_ts --detox_wide_gate --detox_disagree_mode ts
```

[损失实现](../semi/experiments/common/voxel_detox.py) 先计算有效掩码和交叉熵，再组合置信门控、分歧权重、边界裁剪与远背景调节。关闭干预时走原始硬阈值路径。比较 `wide_ts` 和 `wide` 可隔离分歧权重的增量贡献。检查有效权重总量、边界占比、拟合参数触顶比例。使用真实梯度的诊断应单列，避免将隐藏真值用于正常伪标签筛选。

## LoopUNet

```bash
# 默认只打印计划。明确加 --execute 才会训练
bash scripts/run_loop_unet.sh --arms L1,L2,L5,L6,L8 --device cuda:0 --cli_dataset FLARE10
# 小规模合成 HDF5 回归，包含网络与逐轮评估
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 python -m pytest -q tests/test_recurrent_unet_3d_smoke.py
```

L1 与 L2 比较共享网络的循环次数，L2 与 L5 比较共享和非共享参数，L6 与 L8 分别反馈预测或只更新瓶颈。另有 [直接编码器与解码器循环](recurrent_unet_supervised.md)，通过 `recurrent_unet` 和 `stacked_unet` 进行配对。报告训练深度、评估深度、归一化、参数量、计算量、峰值显存与病例配对差异。全监督和 FixMatch 模式分开汇总。

### FLARE10 初步结果（全监督 R 系列）

已完成 9 组：R0、R2、R2U、R3、R3U、R4、R4U、R5、R5U（10 例标注、20 例验证，seed 2026，75 轮 × 500 更新）。完整表格、验证曲线与分器官结果见 [FLARE10 结果记录](loop_unet_flare10_results.md)。R2 仍最好，末轮 mDice 76.319%、最佳 76.580%（第 70 轮）；R5U（5 块独立）为 75.366% / 76.133%（第 45 轮最佳），比 R4U 高 0.267 / 0.380 pp、比 R2 低 0.953 / 0.447 pp；参数量 29,467,470，训练 8.945 h，末轮与最佳轮均无整器官漏检。R5（5 块共享）末轮 71.955% 即其最佳，是 9 组中最低的，比 R5U 低 3.411 pp、比 R0 低 2.080 pp；共享组随深度单调下降。R6U、R6、R7U、R7 尚未完成，不计入结果表。

配对病例区间与推理深度见[主记录 §6](loop_unet_flare10_results.md)；数据来源与复核见[§7](loop_unet_flare10_results.md)。末轮配对病例 bootstrap 95% 区间（§6.1）：R5U−R4U 为 [−1.315, +1.695]、R5U−R2 为 [−2.506, +0.215]，两者均跨 0；R5U−R0 为 [+0.057, +2.680]；R4−R4U 为 [−3.608, −1.038]、R4−R2 为 [−5.041, −2.180]，均低于 0；R5−R5U 为 [−6.058, −1.337]、R5−R2 为 [−7.384, −1.933]，均低于 0；R5−R4 为 [−3.479, +1.106]，跨 0。区间只覆盖病例抽样，不覆盖种子方差。推理深度与额外步数分析（§6.2）：只有训练深度可靠，R4 的额外步在 T6/T8 仍部分保持 71.99% / 68.46%，R5 的额外步在 T7/T9 部分保持 71.35% / 67.33%，独立组在非训练深度接近 0；逐图块延迟与 FLOPs 同节给出。各模型最佳轮（`best.pth`）的配对区间、推理深度与分器官图已于 2026-12-17 补评，与末轮版本并列（主记录 §3–§6），结论一致：R2−R0 为 +2.249 pp（[+1.321, +3.246]），R5−R0 为 −2.376 pp（[−5.101, −0.120]），R5−R5U 为 −4.178 pp（[−7.897, −1.382]），R5U−R2 与 R5U−R4U 仍跨 0。以上均为单种子、无独立测试集的初步结果。

```bash
# R 系列全监督单组示例（FLARE10 初步运行使用 --mode supervised，预算同上）
python methods/LoopUNet.py --cli_dataset FLARE10 --mode supervised --variant stacked_unet \
  --steps 5 --min-steps 5 --norm group --seed 2026 --epochs 75 --iterations 500 \
  --lr 0.001 --batch-size 4 --val-every 5 --device cuda:0 \
  --checkpoint_path ./checkpoints --exp flare10_full500_R5U_5blk_untied --checkpointing --cache-ram
```

其他组改用对应 `--variant`（`recurrent_unet`/`stacked_unet`）、`--steps`/`--min-steps` 与新的 `--exp`。若用 `scripts/run_loop_unet.sh` 预览 R0、R1、R2、R3、R4、R4U、R13、R14 等预置臂，须另行传入 `--iterations 500 --lr 0.001` 等预算参数才能与上表口径一致；该脚本默认只打印计划，加 `--execute` 才训练。

## SCD-Head

[角度与尺度图](figures/paper/04-scd.svg) · [短探针与匹配方案](SCD_HEAD_STAGE1_EXPERIMENTS.md)

默认模型 `unet_3D_wtcls` 的分类头是单个带偏置的 `1×1×1 Conv3d`。省略 `--head` 时，SCD 入口使用 `linear`（A0）。指定 A1 才构建 `unet_3D_wtcls_wn`，指定 A2 或 A3 才构建 `unet_3D_wtcls_scd`。单独设置 `--scd_scale_init` 不会切换模型。五组早期入选率和监督损失见[尺度初值短探针](SCD_HEAD_STAGE1_EXPERIMENTS.md#31-尺度初值短探针)。

[训练入口](../semi/FixMatchSCD.py) 只替换分类头（`models/model.py` 中的 `WeightNormHead` 和 `SCDHead`）。数据顺序、增强、AMP、AdamW、多项式学习率、EMA 和验证都与 `semi/FixMatch.py` 共用 [训练循环](../utils/semi_runner.py)。对照设计、特征梯度分析和判读规则见[第一阶段实验](SCD_HEAD_STAGE1_EXPERIMENTS.md)。

| ID | `--head` | 体素 i、类别 c 的 logit | 尺度 s |
|---|---|---|---|
| A0 | `linear` | `w_cᵀ f_i + b_c` | 无。对照，与 FixMatch 逐步相同 |
| A1 | `w_norm_linear` | `w_cᵀ f_i / ‖w_c‖ + b_c` | 无 |
| A2 | `scd_fixed` | `s · (w_cᵀ f_i) / (‖w_c‖ ‖f_i‖)` | 固定为 `--scd_scale_init` |
| A3 | `scd` | 同上 | 可学习，恒为正 |

`--head` 也接受 ID（`A0` 到 `A3`，不分大小写）。

```bash
# 默认 A0 到 A3，FLARE10，种子 2026，阈值来自当前 YAML，实验方案为 0.95，自动选择空闲 GPU。加 --dry-run 只打印命令
bash scripts/run_scd_head_ablation.sh --python python
# 四个臂、三个种子，在 GPU 5 和 6 上排队
bash scripts/run_scd_head_ablation.sh --gpus 5,6 --seeds 2026,1024,2027
# 接受率匹配：在 0.95 之外再扫四个阈值（0.95 的运行沿用上一条命令的结果），随后离线匹配
bash scripts/run_scd_head_ablation.sh --python python --arms A0,A3 --thresholds 0.8,0.9,0.98,0.99
python scripts/scd_acceptance_match.py --ckpt-root ./checkpoints/SCD_Head --seeds 2026 --arms A3 --thresholds yaml,0.8,0.9,0.98,0.99
# 单次运行。--conf_thresh 覆盖 YAML 的阈值，运行目录随之带上自己的 thresh 标签
python semi/FixMatchSCD.py --cli_dataset FLARE10 --device cuda:1 --head A3 --exp scd_check
# CPU 回归
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 python -m pytest -q tests/test_scd_head.py
```

同一个种子下，四种头的编码器、解码器和类权重初值逐位相同，只有头的函数形式不同。A2、A3 的余弦相似度落在 `[-1, 1]`，logit 不超过 `s`，体素的置信度只由特征与各类权重的夹角决定：增大特征范数或类权重范数不再能单独抬高某个体素的置信度。`s` 是全局标量，仍能整体升降置信度，所以它本身就是需要观察的量。尺度参数不做权重衰减，头内计算固定使用 fp32。

1. 初值不宜过大。随机初始化的方向在 `s` 较大时同样越过 0.95。FLARE10 种子 2026、前 150 次迭代的探针（不是完整训练；2026-12-17 用修正后的统计复测，见[尺度初值短探针](SCD_HEAD_STAGE1_EXPERIMENTS.md#31-尺度初值短探针)）中，首个弱视图批次上的初始入选率在 `s=8` 时为 0.1%，`s=16` 约 14%，`s=30` 约 41%（原记录中 `s=12` 约 1%，未复测）。因此默认初值取 8：`s=8` 起步时前 25 次迭代的入选率为 66%，全是背景，与线性头的 24% 属同一类；`s=16` 及以上起步时，首批就混入随机方向给出的伪标签（`s=30` 时前 25 步入选体素中前景占 2.6%）。`s` 在 Adam 下移动很慢，初值会影响前几百次迭代：从 8 起步约 50 次迭代到 7 附近，从 4 起步 150 次迭代升到约 6（教师 5.0），从 16 起步 150 次迭代才降到约 13.6（原记录中从 12 起步为 10.1，未复测）。换数据集或阈值时，先看第一个 epoch 的 `epoch/select_rate` 与 `epoch/scd_scale_ema`。
2. `epoch/select_rate` 是教师在弱视图上置信度不低于 `conf_thresh` 的体素比例，`epoch/select_fg_share` 是这些体素中非背景的比例，按每个批次 1/32 的抽样体素估计。若 `scd` 的 `s` 持续上升且入选率同步上升，说明置信度的膨胀从特征范数转移到了全局尺度上。
3. 比较各臂的 `epoch/feat_norm_mean` 与 `epoch/head_w_norm_mean`。线性头和 `w_norm_linear` 的特征范数直接进入 logit；`w_norm_linear` 和两个余弦头的类权重先归一化再使用，记录的原始范数只用于与线性头对照，不进入 logit；余弦头里特征范数只影响梯度。`epoch/scd_scale` 是每个 epoch 的学生尺度均值，`epoch/scd_scale_ema` 是 epoch 末的教师尺度。TensorBoard 逐 epoch 保存，每次运行目录下的 `epoch_metrics.csv` 是同样的逐 epoch 数值，`summary.json` 保存末期的值。
4. `scd` 与 `scd_fixed` 的差别是尺度能否自适应。先跑 `scd` 并读取末期的 `s`，再把它作为 `scd_fixed` 的 `--scale`。
5. 更换头、尺度、阈值、协议或 λ 都使用新的 `--exp`。脚本按臂、尺度、阈值和种子生成实验名，已完成的运行会跳过，中断的运行从 `latest.pth` 续训。汇总表给出最优 Dice、末期尺度、入选率、特征范数和类权重范数，多种子时另附均值与标准差。

## CIGG

[无监督特征梯度图](figures/paper/07-cigg.svg) · [实验文档与诊断读法](CIGG_EXPERIMENTS.md)

SCD-Head 改的是分类头的前向。CIGG（分类头诱导的梯度几何）保留前向，只改无监督损失传向特征网络的梯度。模型仍是 `unet_3D_wtcls`，分类头是带偏置的 `1×1×1 Conv3d`。设 `e = ∂L_U/∂z_u`，`Ŵ` 是行单位化的类权重，`A = (Ŵ Ŵᵀ + εI)^(-1/2)`。问题、诊断量与判读规则见 [CIGG 实验](CIGG_EXPERIMENTS.md)。

[训练入口](../semi/FixMatchCIGG.py) 把[共享训练循环](../utils/semi_runner.py) 的 EMA 步原样包起来，只在学生的分类头上挂钩子（[utils/cigg.py](../utils/cigg.py)）；数据顺序、增强、AMP、AdamW、多项式学习率、EMA 和验证都不变。入口只支持 `--protocol fast` 与 `--paradigm ema_teacher`：`reference` 协议按定义是未改动的步。

| ID | `--u_grad_mode` | 无监督损失传向解码器特征的梯度 |
|---|---|---|
| B0 | `original` | `Wᵀ e`。对照，与 FixMatch 的 fast 步逐位相同 |
| B1 | `norm` | `Wᵀ e / ‖Wᵀ e‖`。整步归一化，方向不变 |
| B2 | `precond` | `Ŵᵀ A e` |
| B3 | `precond_match` | `Ŵᵀ A e` 逐体素保持 B0 的范数 |

`--u_grad_mode` 也接受 ID（`B0` 到 `B3`，不分大小写）。

```bash
# 只打印命令；默认 B0 到 B3、FLARE10、种子 2026、阈值来自当前 YAML，实验方案为 0.95、自动选择空闲 GPU
bash scripts/run_cigg_ablation.sh --python python --dry-run
# 第一步只跑 B0，读它的梯度几何诊断
bash scripts/run_cigg_ablation.sh --python python --arms B0
# 四个臂、三个种子，在 GPU 5 和 6 上排队
bash scripts/run_cigg_ablation.sh --gpus 5,6 --seeds 2026,1024,2027
# 接受率匹配：在 0.95 之外再扫四个阈值，随后离线匹配。与 SCD 用同一脚本，加 --family cigg
bash scripts/run_cigg_ablation.sh --python python --arms B0,B3 --thresholds 0.8,0.9,0.98,0.99
python scripts/scd_acceptance_match.py --family cigg --ckpt-root ./checkpoints/CIGG --seeds 2026 --arms B3 --thresholds yaml,0.8,0.9,0.98,0.99
# 单次运行
python semi/FixMatchCIGG.py --cli_dataset FLARE10 --device cuda:1 --u_grad_mode B3 --exp cigg_check
# CPU 回归
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 python -m pytest -q tests/test_cigg.py
```

1. 先证明问题存在。四臂都记录“假如预条件”的量：`epoch/u_grad_cos_white` 是 FixMatch 的无监督特征梯度与预条件后梯度的夹角余弦，`epoch/feat_grad_u_over_l` 是无监督梯度与监督梯度在解码器特征处的范数比。前者一直接近 1，或后者很小时，原始梯度几何没有本方法能修的问题，不必训练 B2、B3。
2. `epoch/u_grad_cos_wnorm`（只去权重范数）与 `epoch/u_grad_cos_white`（完整预条件）分开记录。B2 同时做了这两件事，二者的差说明起作用的是哪一项；只去范数的臂没有实现。
3. `--cigg_eps` 是岭项 ε，默认 0.1。`Ŵ Ŵᵀ` 的平均特征值为 1，0.1 把任一类方向的放大限制在约 3.2 倍。B2、B3 的实验名带 `_e<ε>`，改变 ε 自动得到新的运行目录。
4. 这个度量变换是候选算法，不是自然梯度：`A` 不含 Fisher 信息，也不对它求导。器官语义本来不对称，白化可能放大噪声方向。B3 的逐体素范数匹配和 B1 的整体归一化是为了区分“方向改善”与“有效学习率变化”。
5. 完整尺寸冒烟（FLARE10，`64×128×128`，batch 4 + 4，bf16，GPU 共用）：四臂每步都比 FixMatch 多约 35–55 ms，整步的峰值已分配显存从 9.48 GiB 升到 9.92 GiB；默认分配器下预留显存可达 14 GiB，与别的任务共用 24 GB 的卡时要留出余量。统计量在 `torch.no_grad()` 下累计，不保留计算图。逐 epoch 的量写入运行目录的 `epoch_metrics.csv` 和 TensorBoard 的 `epoch/*`，`summary.json` 保存末期值。

## MoE-Head

[四专家并行结构图](figures/paper/03-moe.svg) · [预注册设计](MOE_HEAD_EXPERIMENT_DESIGN.md) · [初始化与路由探针记录](MOE_HEAD_EXPERIMENT_RECORD.md)

省略 `--head` 时，MoE 入口使用 `single`（H0），保留原始模型和单卷积头。显式指定 `avg`、`concat`、`split` 或 `adaptive` 才构建 `unet_3D_wtcls_moe`。两个消融脚本会按实验臂明确传入 `--head`。

[训练入口](../semi/FixMatchMoE.py) 只替换分类头（`models/moe_head.py` 的 `MoEHead`），数据顺序、增强、AMP、AdamW、多项式学习率、EMA 和验证仍由 [共享训练循环](../utils/semi_runner.py) 管理；[启动脚本](../scripts/run_moe_head_ablation.sh) 按 arm × seed 配对运行。问题、假设、判读规则与预注册判据见 [MoE 实验设计](MOE_HEAD_EXPERIMENT_DESIGN.md)；环境、已执行的检查/冒烟/探针数字与默认值决策见 [实验记录](MOE_HEAD_EXPERIMENT_RECORD.md)。它与 SCD-Head 是两条独立研究线，共用数据划分与训练循环，但各有入口、实验名和运行目录。

| `--head` | 融合 | 初始函数（`variance`，全通道） |
|---|---|---|
| `single` | 基线线性头 | H0：`unet_3D_wtcls` 原分类卷积 |
| `avg` | K 个线性头直接平均 | H1：`(1/√K) Σ z_k` |
| `concat` | K 个头 logits 拼接后线性组合 | H2：组合器初值 `(1/√K)[I\|…\|I]`，输出同左 |
| `split` | 16 通道分 4 组、各组分类后求和 | H3：`Σ z_k`（强制 `grouped`，每块 4 通道） |
| `adaptive` | 逐体素门控 `α = softmax((U f + c)/τ)` 加权 | H4 主臂为 `√K Σ α_k z_k`，仅初始时 `α_k = 1/K` |

`--head` 默认 `single`（与 `semi/FixMatch.py` 基线一致）；启动脚本始终显式传入 `--head`。`--head` 也接受别名（`linear→single`、`average→avg`、`concatenate→concat`、`split4→split`、`moe→adaptive`）。`--num_heads` 默认 4；`--expert_prior grouped` 让每个专家只读 4 个通道；`--head_scale unit` 去掉方差保持系数（`H4_UNIT`）；门控还有 `--gate_scope`、`--gate_hidden`、`--gate_temp`、`--gate_init_std`、`--gate_norm`。

```bash
# 只打印计划（不训练）；默认 H0 到 H4、seed 2026、自动选择空闲 GPU
bash scripts/run_moe_head_ablation.sh --python python --dry-run
# 单次运行
python semi/FixMatchMoE.py --cli_dataset FLARE10 --device cuda:0 --head adaptive --exp moe_check
# 机制臂 H5 与全部消融臂
bash scripts/run_moe_head_ablation.sh --python python --gpus 0,1 \
  --arms H5,H4_K2,H4_K8,H4_T05,H4_T2,H4_GH16,H4_GSAMPLE,H4_GROUPED,H4_UNIT,H4_DIV,H4_BAL,H4_DIVBAL
# CPU 回归（探针测试文件以实际交付为准）
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 python -m pytest -q tests/test_moe_head.py tests/test_moe_probe.py
```

1. 同一个种子下，各臂的编码器、解码器与原分类卷积权重逐位相同，构造后的 RNG 状态一致；只有新增的头参数和函数形式不同。`avg`/`concat`/`adaptive`（全通道、`variance`）在 step 0 函数相同，`H4 − H1` 只来自门控随训练变得依赖输入；`H4_UNIT` 是初始尺度对照；`H4_GROUPED` 同时改变每头输入维度与初始方差，不能只归因于分组（见设计文档 §3.4）。
2. 每 epoch 的诊断写入运行目录 `epoch_metrics.csv`、TensorBoard `epoch/*` 与 `summary.json` 的 `last_*`：`select_rate`/`select_fg_share`（教师弱视图，所有臂含 H0）、`head_corr_*`/`head_agree_*`/`head_wcos_*`、`aux_div`（MoE 臂）、`alpha_*`/`gate_w_norm`/`aux_balance`/`aux_entropy`（仅 adaptive）。采样步长 `(2,4,4)`，只采集学生训练前向与教师弱视图，验证前向不计入；H0 没有 alpha/头间/aux 指标。`alpha_max_share` 是各专家边际均值中的最大值（≥ `1/K`），不是逐体素最大值的均值。
3. 默认 `--protocol fast`、`--paradigm ema_teacher`（入口只支持 `ema_teacher`）。辅助损失（`--div_weight` 权重多样性、`--balance_weight` 路由均衡、`--gate_entropy_weight` 熵）仅 `adaptive` 且要求 `fast`；`H5`/`H4_DIV`/`H4_BAL`/`H4_DIVBAL` 的权重由冒烟定量后冻结（见记录）。`H5` 与 `H4_DIVBAL` 是同一配置的两次运行，不能当独立证据；`balance`/`entropy` 在均匀 `alpha` 处对门控梯度为零，需主损失先打破对称。
4. 机制验证先用 `scripts/analyze_moe_routing.py` 在随机初始化模型上确认探针能报告"无路由"（`α` 均匀、shuffle 不改变 `alpha`、`gate_w_norm = 0`），再在训练检查点上检查 `alpha` 的输入相关性（体素 shuffle）、边界/内部/背景区域均值及与图像梯度、局部纹理、局部均值的相关。`H4_GSAMPLE` 的 patch 内 shuffle 不变是构造性质，应看跨样本差异。`H6` 的证据分层与阈值见设计文档 §4.5、§9.2；"边界/形态/纹理/上下文"是待验证的涌现角色，不是硬编码先验，四头不必对应四种角色。
5. 正式对比从 seed 2026 开始，核心臂扩到 `2026,1024,2027`；报告按 arm×seed 给出 `Primary mDice`、`Last mHD95 (EMA)`、`Head Params`、`Select rate`、`FG share`、`Alpha Entropy/Max Share`、`Head Corr/WCos`，`Across seeds` 给均值 ± 样本标准差。`reference` 只用于纯臂独立核对，不与 `fast` 主表混用；已完成运行会被跳过，中断运行从 `latest.pth` 续训。H5/辅助权重或任何臂参数变更都必须换新实验名，并写入记录的变更记录。

## 迁移边界与复现建议

- 来源为 SemiGen 工作目录，迁移时 HEAD 为 `83b420d`，含本地未提交修改。目标仓库原有模型、数据加载器、验证函数和基线保持原样。迁移后的数值等价性需要完整训练验证。
- `semi/experiments/ref/` 只包含小型参考统计，不能替代训练检查点。`docs/U_GAIN*` 与循环网络设计文档保留原实验上下文，示例以本手册为准。
- 在新机器上先检查 `utils/datasets.py` 和 YAML。部分离线脚本保留 FLARE 目录、固定种子、轮次和 GPU 拓扑。`OPENSSSS_CKPT` 控制研究权重根目录，不负责改写数据集地址。
- 建议每个实验记录提交号、未提交差异、划分哈希、随机种子、教师和学生、最终轮与最优轮、训练预算及日志目录。推荐先运行 1 个种子核对实现，再用多个种子与同一验证病例做配对。
- 测试分两套。`python -m pytest -q tests semi/experiments/tests` 覆盖目标仓库和迁入的测试。`python semi/experiments/tests/run_all_tests.py` 是研究模块独立检查，存在重叠，不能把通过数相加。部分旧测试会返回说明字符串，pytest 会提示返回值警告。
