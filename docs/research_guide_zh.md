# 六个研究方向的实验手册

[返回 README](../README.md) · [U-Gain V2 规格](U_GAIN_MECHANISM_V2_ALGORITHM_SPEC.md) · [LoopUNet 对照设计](loop_unet.md)

## 如何选择实验

先建立一个可重放的对照。研究无标签收益时从 U-Gain 开始，固定有标签批次和增强，再用 SGDyna 分解更新。研究器官漂移时先观察同一病例的时间序列，再分别修改 ThreshGuide 的入选规则或 Voxel Detox 的权重。LoopUNet 改变计算图，建议单独验证后再与半监督方法组合。

以下示例假设从仓库根目录启动，已按 README 安装环境。脚本中的 `cuda:0` 仅为示例。标有“训练”的命令会实际使用 GPU。首次检查可在命令末尾加 `--help`。

```bash
export PYTHONPATH="."
export OPENSSSS_CKPT="./checkpoints"
```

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

## 迁移边界与复现建议

- 来源为 SemiGen 工作目录，迁移时 HEAD 为 `83b420d`，含本地未提交修改。目标仓库原有模型、数据加载器、验证函数和基线保持原样。迁移后的数值等价性需要完整训练验证。
- `semi/experiments/ref/` 只包含小型参考统计，不能替代训练检查点。`docs/U_GAIN*` 与循环网络设计文档保留原实验上下文，示例以本手册为准。
- 在新机器上先检查 `utils/datasets.py` 和 YAML。部分离线脚本保留 FLARE 目录、固定种子、轮次和 GPU 拓扑。`OPENSSSS_CKPT` 控制研究权重根目录，不负责改写数据集地址。
- 建议每个实验记录提交号、未提交差异、划分哈希、随机种子、教师和学生、最终轮与最优轮、训练预算及日志目录。推荐先运行 1 个种子核对实现，再用多个种子与同一验证病例做配对。
- 测试分两套。`python -m pytest -q tests semi/experiments/tests` 覆盖目标仓库和迁入的测试。`python semi/experiments/tests/run_all_tests.py` 是研究模块独立检查，存在重叠，不能把通过数相加。部分旧测试会返回说明字符串，pytest 会提示返回值警告。
