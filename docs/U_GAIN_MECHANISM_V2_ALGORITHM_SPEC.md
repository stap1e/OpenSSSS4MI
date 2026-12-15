# Research Task V2：算法规格

> 对应设计：`docs/U_GAIN_MECHANISM_V2_DESIGN.md`。实现位置与一一对应：
>
| 内容 | 文件 |
|---|---|
| 统一梯度干预模块、真实更新量诊断、伪标签统计、U4-A/B 破坏 | `semi/experiments/common/umech_v2.py` |
| V2 harness（把上面的东西接进训练循环的钩子） | `semi/experiments/umech_v2_harness.py`（`train_u_mech.py --umech_v2`） |
| 注册表（臂、命令、YAML） | `semi/experiments/umech_v2_arms.py` |
| 调度器 / 启动脚本 | `semi/experiments/umech_v2_dispatch.py`、`semi/scripts/run_umech_v2.sh` |
| 测试 | `semi/experiments/tests/test_umech_v2.py` |

训练循环 `semi/experiments/common/train_core.py` **一行未改**：所有干预都通过已有的 harness 钩子完成，默认（不带 `--umech_v2`）行为与之前完全相同。

---

## 1. 记号

- `g_s = ∇θ L_s`，`L_s = (CE + Dice)/2`，标注批，不做 mask。
- `g_u = λu · ∇θ L_u`，`L_u = Σ_v 1[conf_v ≥ 0.95 ∧ valid_v]·CE_v / Σ_v valid_v`，**λu = 1.0**。
- `r = ‖g_u‖/‖g_s‖`，`ρ = ‖g_u‖²/(‖g_s‖²+‖g_u‖²)`，`c = ⟨g_s,g_u⟩/(‖g_s‖‖g_u‖)`。
- `g_⊥ = g_u − (⟨g_u,g_s⟩/‖g_s‖²) g_s`；`g_∥⁺ = max(⟨g_u,g_s⟩,0)/‖g_s‖² · g_s`；`g_∥⁻ = min(⟨g_u,g_s⟩,0)/‖g_s‖² · g_s`；`g_u = g_∥⁺ + g_∥⁻ + g_⊥`；`E_⊥ = ‖g_⊥‖²/‖g_u‖²`。

所有内积与范数按参数张量逐个累加，float64，在张量所在设备上计算，不拼平整个模型。

---

## 2. `GradientIntervention`

```python
op = GradientIntervention(mode, r_ref=None, orth_rel_eps=1e-2)
h_tilde, info = op.transform(supervised_grads, unsupervised_grads,
                             training_state=None, named=None, generator=None)
# 调用方：p.grad <- g_s + h_tilde（combine_gradients / u_mech.write_grads），然后一次 optimizer.step()
```

辅助函数：`gradient_dot`、`gradient_norm`、`gradient_cosine`、`project_parallel`、`project_orthogonal`、`match_gradient_norm`、`combine_gradients`、`decompose_gradient`。

| mode | 返回的 U 梯度 g̃ | λ_eff = ‖g̃‖/‖g_u‖ |
|---|---|---|
| `natural` | `g_u` | 1 |
| `v2_supervised_aligned` (G2) | `‖g_u‖ · g_s/‖g_s‖` | 1 |
| `v2_natural_orthogonal` (G3) | `‖g_u‖ · g_⊥/‖g_⊥‖` | 1 |
| `v2_random_orthogonal` (G4) | 见 §2.1 | 1 |
| `v2_remove_conflict` (G5) | `⟨g_s,g_u⟩ < 0` 时 `g_⊥`，否则 `g_u` | 冲突步 `‖g_⊥‖/‖g_u‖`，否则 1 |
| `v2_magnitude_regulated` (G6) | `r_ref · ‖g_s‖ · g_u/‖g_u‖` | `r_ref‖g_s‖/‖g_u‖`（记为 α_t） |
| `supervised_aligned_totalnorm`（离线对照） | `α · g_s/‖g_s‖`，`α = ‖g_s+g_u‖ − ‖g_s‖`（保持该步合成范数） | `|α|/‖g_u‖` |
| `remove_conflict_normrestored`（离线对照） | 冲突步 `‖g_u‖·g_⊥/‖g_⊥‖` | 1 |

没有监督梯度的参数张量（本网络不存在）保留其自然 U 梯度。

### 2.1 G4 的随机正交梯度

每步、每个参数张量 b：
1. `target_b = ‖g_u‖ · ‖g_⊥,b‖ / ‖g_⊥‖`——G3 在该张量上的范数；
2. `z_b = N(0,1) · target_b / √numel_b`（RMS 与 G3 相同），随机数来自**独立的** `torch.Generator`（按 seed 与 iteration 播种，不碰全局 RNG；缺 generator 直接报错）；
3. 一次**全局** Gram–Schmidt：`z ← z − (⟨z,g_s⟩/‖g_s‖²) g_s`；
4. 一次**全局**范数匹配到 `‖g_u‖`。

记录：逐张量相对误差（最大 / 平均）、每个网络部分与四个块的 `g3_norm` / `g4_norm` / 误差。

### 2.2 固定退化规则（`info['fallback']`，按 epoch 计数）

| 情况 | 行为 |
|---|---|
| `‖g_u‖ = 0`（`no_u`） | 不构造额外方向，保持原样 |
| `‖g_s‖ = 0`（`no_s`） | 保留自然 U 梯度 |
| G3 / G4 且 `‖g_⊥‖ < 1e-2‖g_u‖`（`no_perp`） | 回退自然梯度 |
| 统计量非有限（`nonfinite`） | 回退自然梯度 |
| G4 投影后范数为 0（`zero_noise`） | 回退自然梯度 |

本代码库没有 AMP 和梯度裁剪：诊断里记为不适用，不编造。

---

## 3. 训练循环里的接入

每一步（`train_core.py` 未改，经既有钩子）：

1. **干预臂**（`--grad_mode v2_*`）：`u_mech.backward_intervene` 拆分反传得到 `g_s, h_u`，调用 `compose_grads`（V2 名字派发到 `v2_compose`），把 `g_s + g̃` 写回 `p.grad`，然后循环照常 `optimizer.step()` 一次。每步都记干预后的统计；每 100 iter 另加分块统计。
2. **自然臂**（REF / U4 / T 的自然分支）：每 100 iter 走 `backward_split_probe`（只是多算诊断，优化器看到的梯度不变）。
3. **真实更新量**：探针步上 `probe_extra` 在 `optimizer.step()` 之前保留这一步的 `g_s`、`g_u`、实际 `g̃` 和参数快照；`note_grad_step` 在 step 之后算 `update_stats`，写 `v2_update.csv`；每 epoch 汇总到 `v2_update_epoch.csv`。
4. **伪标签统计**：每 25 iter 在 `u_select` 里算 `pseudo_label_stats`，写 `v2_pseudo_label.csv`。
5. **U4-A / U4-B**：`_make_targets` 调 `structured_corruption`，每步累计计数（含原目标 × 新目标的 14×14 混淆矩阵），每 epoch 写 `v2_corruption_epoch.csv`。每 100 iter 另算同一步**自然硬标签 CE** 的 U 梯度作参照（幅值比、余弦）。

随机干预的 RNG：`torch.Generator(device).manual_seed(mask_rng_seed·1000003 + iters·17 + salt)`，每步每个用途一个新 generator，`--resume` 后可复现，不消耗全局 RNG。

---

## 4. U4-A / U4-B：结构化局部破坏

```
输入：伪标签 y（teacher argmax）、valid、selected（conf ≥ 0.95 ∧ valid）
M_c = coarse_region_mask(y, valid, selected, coverage=0.2, cell=(8,16,16))
```

**M_c**：patch 切成 8×16×16 体素的单元；每个样本抽一组单元随机值作为排名。前景层：在被选中的**伪标签前景**体素中，按单元计数从高排名开始累加，取累计数最接近 20% 的前 n 个单元；背景层：在被选中的背景体素中独立做同样的事。`M_c` = 两层选中单元内对应层的体素。

**U4-A**：每个样本的位移 `s = sign · (6, 13, 13)`（patch 尺寸的 10%，每轴符号由 RNG 决定）。`ỹ(p) = y(p − s)`；`p − s` 落在 patch 外时保留 `y(p)`（不环绕、不引入新标签）。`Ỹ = M_c ? ỹ : y`。

**U4-B**：`Ỹ_B = Ỹ_A`，然后在 `M_c ∩ selected` 内随机置换标签。区域、覆盖、类直方图与 U4-A 完全相同。

图像、teacher、置信度 mask、有效体素分母不变；干预发生在增强对齐之后；不用其它图像；不增加 teacher 前向。

---

## 5. U6-T 的分叉

`--init_checkpoint <REF>/fork_ep{10|34}.pth --fork_continue --lr_mode const --lr_restart_frac {0.466667 | 0.8} --max_epochs {21 | 45} [--grad_mode v2_supervised_aligned]`

- checkpoint 含：学生、EMA teacher、AdamW 状态、trigger 状态、python / numpy / torch CPU+CUDA RNG、全局 step、epoch。
- `fork_continue`：沿用父轨迹的时间线（epoch、iteration、EMA 的衰减计数）。
- 分叉后第一步的 LR 由 `lr_override` 设为常量；之后每步都是该常量。
- 窗口：早期 epoch 11–20，中期 epoch 35–44；验证每 2 epoch。

---

## 6. 离线分析（0 训练）

### 6.1 反事实梯度探针（`umech_v2_probe.py`）

对每个 checkpoint（REF 的 10 / 34 / 52 / 74；历史运行的 60，仅梯度层面）：
1. 载入学生与 teacher（全状态 checkpoint 同时载入 AdamW 状态）；固定 K 个标注 batch 与 K 个无标注 batch（来自真实训练池，固定 RNG）。
2. 每个 batch：算 `g_s`、`g_u`（自然），并对固定的验证 batch 算诊断梯度 `g_v`。
3. 构造 G1–G6 与两个离线对照；记录范数、余弦、分解、与 `g_v` 的内积 / 余弦（`A_v`），以及逐部分的同类量。
4. 虚拟更新：在模型 + 优化器状态的副本上，用该 epoch 的原生 LR 走一步，记录 `Δθ`、`cos(−Δθ, ·)`，再在固定诊断样本（标注 batch、无标注 batch、验证探针 batch）上算损失。
5. 所有虚拟更新只用来自训练池的梯度；`g_v` 只被观察，不参与任何更新方向。

### 6.2 U7-Q：验证集作为模拟无标注诊断集（`umech_v2_quality.py`）

**隔离**：验证集 GT 只被离线评估器读取；不进训练的 dataloader、目标、优化器、控制器、投影、权重、checkpoint 选择或超参；模型副本冻结，不更新 BN。

- 质量随训练：整例滑窗推理（与验证协议相同的前向），teacher 伪标签对 GT 的 Dice（总体 / 逐类）、精确率 / 召回率、混淆矩阵、FP / FN、置信度与熵分布。
- 置信度—正确性：10 个等宽 bin 的可靠性图、ECE（总体 / 仅前景 / 边界 / 内部）、高置信错误占比、每个 bin 的前景占比。
- 边界 vs 内部：距离变换，约 2 mm 带（z 1 层 + xy 2 体素，即重采样间距下的各向异性核）。
- 梯度：在预先固定位置的少量验证 patch 上，同一图像 / 模型 / mask / 归约下算 Q-Natural、Q-Oracle（GT 为目标）、Q-Corrupted（U4-A / U4-B 规则）的 U 梯度；与 oracle 梯度的余弦与范数；正确 / 错误体素分解（公共分母）、边界 / 内部 / 背景分解；离线质量干预阶梯（自然 / 破坏 20% / 修正一半错误 / 原 mask 内 oracle）→ 质量—对齐关系。
- 不做：整集逐体素全参数梯度、大量逐器官反传、重训、大 Hessian。

### 6.3 表征（`umech_v2_representation.py`）

REF 与 G2–G6 的终态 checkpoint，在固定标注样本上取 bottleneck 特征：特征方差、类内 / 类间距离与比值、边界与内部的可分性。

---

## 7. 测试（`test_umech_v2.py`，18 项，CPU）

自然梯度 ≡ 原始联合 backward；分解还原 g_u（范数、E_⊥ 一致）；投影 / 匹配辅助函数；G2 余弦 1、范数保持、总范数对照；G3 / G4 正交且范数匹配、块误差记录；G4 独立 generator、可复现、不碰全局 RNG；G5 只去负平行分量（范数不恢复）与范数恢复对照；G6 方向保持、`‖g̃‖ = r_ref‖g_s‖`、缺 r_ref 报错；四种退化回退；一次 AdamW step 的参数变化可复算、更新量余弦有限；每个训练臂 λu=1.0、seed 2026、训练不用验证集与 GT、harness 从不 step；U6-T 的分叉文件 / 常量 LR / 方向对照；V2 harness 默认等价于 V1 harness 并拒绝非法组合；M_c ≈ 20%；平移不环绕；U4-A/B 改变目标且 B 置换 A 的标签；伪标签统计可复算；自然硬标签参照梯度的范数与块和。

全量：`python semi/experiments/tests/run_all_tests.py` → 109/109。

---

## 8. 离线分析与编排（2026-12-09 18:17 UTC 补记）

| 内容 | 文件 |
|---|---|
| 离线反事实梯度探针（pass 2：REF 10 / 34 / 52 / 74 全状态 + 历史 20 / 60；批大小 4 = 训练批大小；候选 **G0**、G1–G6、G2tn、G5nr） | `semi/experiments/umech_v2_probe.py` |
| U7-Q（验证集作模拟无标注集；整例质量、可靠性、边界/内部、梯度阶梯、逐器官损失质量、各臂终态质量 + HD95） | `semi/experiments/umech_v2_quality.py` |
| 表征分析（终态 bottleneck 特征的余弦几何） | `semi/experiments/umech_v2_representation.py` |
| 图 1 的数据（训练代码自己产生的 U4-A / U4-B 目标） | `semi/experiments/umech_v2_fig1.py` |
| 选定臂的 12-iteration 冒烟（一次性根目录，不碰真实 checkpoint）：用于最后一次修复之后、真实启动之前再验证早先冒烟过的臂 | `semi/experiments/umech_v2_smoke_arms.py --gpu N --arms U4-C,U4-D,T1,…,T6` |
| 单卡离线编排：等 REF 完成 → 探针 pass 2 → U7-Q → REF 终态质量 → 表征 → 重启该卡的调度 worker | `semi/scripts/umech_v2_offline_after_ref.sh [GPU] [RESTART_WORKER]` |
| 汇总管线：18+ 个 sheet 的工作簿、CSV / JSONL、19 份逐实验记录、4 份分组报告、最终报告骨架、25 张图与索引 | `semi/experiments/umech_v2_analyze.py`（表格与图）+ `semi/experiments/umech_v2_report.py`（记录 / 报告 / 工作簿 / `main`） |

**G0（仅离线对照）**：`g~ = 0`，即只有监督梯度的同状态更新。它给问题 B / C 提供"没有任何 U 梯度"的基线；不进入任何训练臂，注册表 `changes` 已记录。

**探针的固定输入（pass 2）**：10 组 batch，每组 4 个标注 crop + 4 个无标注 crop（有放回抽取，因为标注池只有 10 例；训练时同样是循环使用的）+ 2 个验证 crop（覆盖全部 20 个验证病例）。`g_v` 只用于诊断。

**配对比较**：探针的原始余弦在 batch 之间波动很大（同一 checkpoint 上 cos(g_s, g_v) 可在正负之间变化），所以每个候选都与**同一 batch 上的自然梯度 G1**做配对差（均值、范围、更低的 batch 数），并报告一次虚拟 AdamW step 后验证 crop 损失变化的配对差。工作簿 sheet：`Gradient_Oracle`（按 checkpoint 汇总）、`Probe_Steps`（逐 batch）、`Gradient_Oracle_Layerwise`（逐部分）。

**隔离核对**：汇总管线读取每个运行保存的 `config_effective.json`，核对 `u_gt_diagnostic = False`、`select_mode = binary`、`lambda_u = 1.0`、seed 2026；只有全部成立时，报告里才写"任何训练臂都没有读无标注数据的 ground truth"。

**数值约定**：没有跑完的运行只报告状态和已有的中间值，并标注"非最终结果"；缺失的量写 `n/a`，不插值、不猜测。图只在有数据时生成，索引（`figures/INDEX.md`）列出未生成的图和原因。

---

## 9. 隔离核对的加强（2026-12-09 19:40 UTC 补记）

**起因**：审计 REF 运行日志时看到 `mastered: 4, disabled_vox: 0.000` 与逐 epoch 的 `[TriggerEpoch] class=… state=MASTERED | raw_gt=… correct=… wrong=…`。这些行需要解释，否则"无任何置信度门以外的杠杆"的说法不完整。

**核查结论（读代码 + 读两个代码快照）**：

- 这些计数来自 `train_core.py` 里继承自 TriggerMatchV2 的**逐类触发器记账**：每步用 EMA teacher 在**有标注 batch** 上的高置信预测对**有标注 GT** 统计召回 / 错误率（`compute_trigger_batch_metrics`），按阈值把类标成 `MASTERED` / `LABELED_ACTIVE`。它**不读取无标注数据的 GT**（`gt_u` 仅在 `--u_gt_diagnostic` 下存在，全部运行为 False）。
- 该状态在本任务里**不路由任何东西**：有标注损失的权重恒为 `mask_weight_nomask`（`UGainHarness.build_mask`，"labelled loss: never masked"；`UMechHarness` / `UMechV2Harness` 都没有覆盖它）；`loss_u_mode = fixed` 使 `effective_w_u = loss_u_weight = 1.0`；`u_class_mode = all` 使 `_class_mask` 返回 None。因此触发器状态只被写进日志，不改变任何梯度。REF 的两个快照（epoch 0–47 的 V1 harness、48–74 的 V2 harness）都如此。
- 该循环与项目基线 `methods/FixMatch.py` 的损失一致：`loss_l = (CE + Dice)/2`、EMA teacher 伪标签、`conf ≥ thresh & valid` 的 CE 除以有效体素数、`loss = loss_l + loss_u * loss_u_weight`、EMA 系数 `min(1 − 1/(iters+1), 0.996)`（基线脚本的默认 `loss_u_weight` 是 0.1，本任务固定为 1.0）。

**自动核对（`umech_v2_report.isolation_report`）**：对每个已存在的训练运行，读 `config_effective.json` **并读该运行自己的代码快照**：

1. 配置：`u_gt_diagnostic` False；`select_mode` binary、`norm` valid、`class_mode` all、`balance` none、`boundary_mode` all、`teacher` ema、`targets` teacher、`student_view` strong、`schedule` constant；`keep_frac` 1；`lambda_u` 1.0；`loss_u_mode` fixed；seed 2026；`epochs` 75、`conf_thresh` 0.95；`max_iterations` 0。
2. 与注册表一致：`grad_mode`、`v2_corrupt`、`lr_mode`、`loss_u_weight`、`max_epochs`、`fork_continue`、`init_checkpoint` 逐项等于该臂注册命令里的值（未写的取代码默认值）。
3. 代码快照（AST）：`train_u_gain.py` 的 `UGainHarness.build_mask` 调用 `mask_weight_nomask`；`train_u_mech.py` / `umech_v2_harness.py` 中继承它们的类不覆盖 `build_mask`；`common/train_core.py` 含原样的置信度门与固定权重两行。REF 同时核对 `code/` 与 `epochs0-47_v1_harness/code/`。

任何一项不成立，报告里不再写"已隔离"，而是列出例外。**反向测试**：在内存中把 G3 的 `class_mode` 改成 `non_mastered`、`loss_u_mode` 改成 `sigmoid`、`grad_mode` 改成 natural、打开 `u_gt_diagnostic`，并在快照副本里让 `UMechHarness` 覆盖 `build_mask`，核对全部报出；真实数据（REF、G2、G3）全部通过。

**REF 中断的准确表述**：`latest.pth` 在每个 epoch 末尾原子写入，含学生、EMA teacher、AdamW 矩、触发器状态与 python / numpy / torch（CPU / CUDA）RNG 状态；日志为 `Restored RNG states from research checkpoint`。自然循环不消耗这些状态以外的随机数（采样器用全局 numpy RNG，DataLoader worker 种子取全局 torch RNG）。"续训后 batch 顺序是否与不中断的运行逐次相同"没有通过重跑验证，报告里如实写明。

---

## 10. 汇总阶段的数值约定（2026-12-09 19:35 UTC 补记；只改分析与报告，不改任何实验）

审计自动生成的记录与报告时定下以下约定，全部写进 `umech_v2_analyze.py` / `umech_v2_report.py`：

1. **数值无效的虚拟步不报**：探针的"一步 AdamW"用 checkpoint 的原生学习率。末轮（epoch 74）的 lr 是 7.6e-6，一步的相对参数变化 1.7e-7、验证 crop 损失变化约 3e-6，属数值噪声。规则：lr < 1e-4 的 checkpoint 不报告虚拟步的余弦与损失差（表中标 `n/a (void step)`），并写明原因。
2. **同状态比较读配对差**：原始余弦在 batch 间可正可负，每个候选都与同一 batch 上的自然梯度做差（均值、最小–最大、更低的 batch 数）。新增图 13b 画出每个 checkpoint 的配对差及其范围。
3. **符号提醒**：监督梯度本身与 g_v 的平均余弦为负的 checkpoint（early −0.108、hist20 −0.118、final −0.176）上，候选的"更高余弦"只表示错位更小，不表示有益；候选的解读以监督对齐为正的 checkpoint（middle、hist60，及 late≈0）为准。
4. **逐层**：每层的余弦按 batch 逐个计算（该层梯度与该层 g_v 的夹角）再对 batch 平均；不展示"带符号内积的份额"（各层相互抵消，会出现 ±800% 这类无意义的数）。改为展示该层占 ‖g_u‖² 与 ‖g_v‖² 的份额。
5. **G2（及 U6 的对齐分支）的有效步长混杂**：G2 臂把 U 梯度换成 ‖g_u‖·g_s/‖g_s‖，而该臂自己的 r 不再被压低，且随训练增大（epoch 0–30 采样步的中位数 4.4、均值 6.9；到 epoch 0–51 为中位数 6.45、均值 11.04，20:55 UTC 时的读数；REF 同期 0.56 / 0.73），优化器实际收到的监督梯度约为平常的 8–12 倍。报告里的数字每次重建时按 G2 已完成的 epoch 重新计算。`G2 − REF` 因此混合了"失去 U 方向"与"有效步长变大"两件事；离线 G2tn 是同一方向、自然总范数的对照。记录与报告把这一点列为 H2 的混杂因素。
6. **同 seed 重跑参考由数据计算**：U-gain 研究 6 对同 seed、同 λu 的完整重跑，终轮 EMA Dice 差 0.02–0.91 点（中位数 0.34；最大为 seed 1026、λu=1：85.28 对 84.36）。它只是读数的经验参考，不是显著性阈值；报告中不再用"band"一词。seed 2026 的三个 λu=1.0 运行（85.00、84.66、84.44）跨 0.56 点。
7. **真实算力**：训练运行按其运行日志里逐 epoch 用时求和（续训的 REF 不被截断：75 epoch 共 5.62 GPU 小时），离线 pass 按脚本计时，一次性根目录下的冒烟与被中止的 pass 单列（不产生结果）。
8. **离线记录**：PROBE / Q / REP 的记录各写自己的动机、受控变量与实际配置（批、crop、checkpoint、GPU 时间），探针为 pass 2，pass 1 的数字不再使用（文件保留在 `offline/probe_pass1/`）。

---

## 11. U7-Q 汇总的定义、更正与事故（2026-12-09 20:55 UTC 补记；只改分析与报告，不改任何实验）

在真实 U7-Q 输出上逐图、逐表核对时定下以下约定并改正了四处分析代码的错误。离线输出文件与所有训练结果不变。

1. **两种 Dice**。训练协议 `utils/val.py::evaluate_3d`：逐例对 13 个器官取均值，GT 与预测里都没有的器官记为 0。U7-Q 的离线 `dice`（`dice_teacher`）只对 GT 或预测中出现的器官取均值。同一权重、同一进程下（REF 终轮）：协议 0.844392、仅在场器官 0.847360。三个验证病例有缺席器官：FLARE22_Tr_0070_0000（胆囊）、FLARE22_Tr_0081_0000（左肾上腺）、FLARE22_Tr_0094_0000（右肾上腺）。各训练臂的主指标始终是训练日志里的协议值；离线值一律标为 "Dice (organs present)"，旁边列出训练日志在同一 epoch 的协议值（epoch 10 / 34 / 52 两者到四位小数相同：0.7893 / 0.8385 / 0.8438；差别只在终轮出现）。
2. **分解份额在单个 patch 内定义**。把自然 U 梯度按互斥的体素子集拆开（边界 / 内部 / 背景；正确 / 错误）时，每个份额在一个 patch 内计算：‖g_k‖² / Σ_j‖g_j‖²，再对 12 个固定 patch 取均值与中位数（`quality_shares`）。各部分平方范数之和对自然梯度平方范数之比为 0.67–1.36，差额是各部分之间的交叉项，所以这些份额是"各部分平方范数之和"的份额，不是 ‖g_u‖² 的份额。此前的两种做法都不再使用：图 23 旧版用五个部分（含 correct / incorrect）的均值范数做分母（份额之和只有约 50%），报告旧版给出"逐 patch 比值 ‖g_k‖²/‖g_nat‖² 的均值"（`sqnorm_ratio_nat`，重尾、不求和为 1）。
3. **hist checkpoint**。`hist20` / `hist60` 来自同 seed 较早的 λu=1.0 运行，是另一条轨迹上的点：图中用空心标记，不连入参考轨迹的折线。
4. **逐器官表**。Dice / precision / recall 是 20 例计数合并后的 pooled 值；损失质量表给所选体素交叉熵的原始和（patch 等大），并按正确 / 错误体素拆分。更正：旧版把份额写在了"正确体素质量"一栏；逐器官质量表取了文件最后一行（`hist60`），现在取 epoch 最大的 checkpoint（`final74`）。
5. **编排脚本的返回码**。`umech_v2_offline_after_ref.sh` 旧版把 `rc=$?` 写在与 `$(date)` 同一个 echo 里，命令替换把 `$?` 重置为 0，崩溃的终态质量步骤因此被记成 `rc=0`。现在每一步的返回码先存入变量再写日志，任一步失败则脚本以非零码退出、不重启 worker。
6. **显存上限**。整卷推断要物化协议几何下的完整 score map（2.14 GiB），3 GB 上限在第一例就 OOM；与一个训练运行同卡时用 4.5 GB，独占卡时用 14 GB。
7. 以上事故（终态质量崩溃约 13 GPU 分钟、表征首遍写出 NaN、冒烟检查器误报、GPU 0 空闲 23 分钟、84.74 / 84.44 的核查、分析代码的四处更正）都记在工作簿 `Failures` 表。

---

## 12. 优化器尺度的核查、监督梯度尖峰与各臂离线跟进（2026-12-10 05:05 UTC 补记；只增加离线核查与报告，不改任何训练）

G 组五个臂全部完成后（G6 于 04:07 UTC 结束），读数暴露出两个注册时没有度量过的问题，于是补了两项零训练的离线核查（注册表 `SCALE`、`EPS`，变更日志 2026-12-10 04:24），并写明它们是在五个 G 臂结果已知之后才设计和运行的：它们只做度量，不做任何选择。

1. **同一 AdamW 状态下的一步（`umech_v2_adam_scale.py`，注册表 SCALE）**。问题：Adam 是否吸收梯度的尺度？如果不吸收，G2（自己的 r 不再被压低，全程采样步的中位数 9.88、均值 19.73，REF 0.55 / 0.76）和 G4（各阶段的平均 r 8.3–18.8）实际收到的梯度就是平常的十倍以上，`G2 − REF`、`G4 − REF` 里混入了"步长变大"。做法：取 REF 的四个完整 checkpoint（epoch 10 / 34 / 52 / 74，含优化器状态），10 个固定训练 batch（每个 4 标注 + 4 未标注 crop；每批分两组各 2 crop 计算后取平均，以便与一个训练运行同卡），在模型的深拷贝上对每个候选梯度走一步，再比较参数变化。候选：`g_s`、natural、G2–G6、G2tn，以及 `g_s` 的三种重标度（×0.1、×10、×(1+r)）。先用 `model(template)` 做一次无梯度前向，让 weight-norm 参数在深拷贝里是叶节点。不用任何验证数据，不往任何运行目录写东西。GPU 2 上 90 秒，峰值 3.57 GB。输出 `offline/adam_scale{,_summary,_groups}.csv`、`adam_scale_meta.json`；工作簿 `Adam_Scale_Steps`、`Adam_Scale_Groups`；U5 报告 §7.2。
   读数：`g_s` 放大 10 倍，一步的范数变为 2.4–3.9 倍（与原步的余弦 0.64–0.70）；缩小到 0.1 倍，范数为原来的 0.87–0.93 倍。**这个网络里的 AdamW 不是尺度不变的。**
2. **ε 状态（`adam_epsilon`，注册表 EPS）**。在 CPU 上读保存的 AdamW 状态：每个参数的 √v̂，按 checkpoint 汇总全体与逐网络部分的分位数、低于 ε 与 100ε 的参数占比、`m̂/(√v̂+ε)` 对 `m̂/√v̂` 的范数比（ε 把这一步缩小到多少），以及各部分占 ‖m̂‖² 的份额。结果缓存在 `offline/adam_epsilon.csv`，checkpoint 的 mtime 变了才重读。REF 的读数：√v̂ 的中位数 5.1e-7（epoch 10）→ 4.1e-8（epoch 74）；√v̂ 低于 100ε 的参数占比 78% → 96%；有 ε 时的一步范数是无 ε 时的 0.977 → 0.833（bottleneck 0.959 → 0.694）；输出头只有 238 个参数，却占 ‖m̂‖² 的 49–81%；bottleneck（45% 的参数）与第四解码级（30%）合计不到 0.5%。各臂终态：G2 √v̂ 中位数 6.5e-7（62.5% 低于 100ε），G4 3.4e-6（0.0%），G3 / G5 / G6 与 REF 相当（约 96%）。
   两个后果写进了报告：(i) 梯度的大小不会被优化器吸收，U 项既通过方向也通过大小起作用；(ii) 第 4–6 节的原始梯度范数由输出头主导，而 U 项让参数实际移动的地方在第四解码级（一步变化的 35–40%）与 bottleneck（23–30%），输出头为 0.0%。
3. **同状态一步的相似度排序与 Dice 排序一致**：与自然一步的余弦 G5 0.999–1.000 > G3 0.987–1.000 > G6 0.959–0.995 > `g_s`（无 U）0.924–0.993 ≈ G2 0.910–0.990 > G4 0.857–0.982；终态 Dice G5 85.03 > G3 83.94 ≈ G6 83.61 ≈ REF 84.44 > G2 78.46 > G4 71.83。这是一个 checkpoint × 10 个 batch 的描述性对应，不是因果证明，也不构成新的假设检验。
4. **监督梯度尖峰（`spike_scan`，工作簿 `Gradient_Spikes`）**。臂内监督梯度超过中位数 50 倍的步（去掉第一步）：G2 在第 3151、12701 步，G4 在第 12701、26376 步，G5 在第 12701 步，G6 在第 9901 步（epoch 19，32.0，是中位数的 7121 倍）；REF 与 G3 没有。在这种步上自然的比值 r 崩缩（G6：0.0003），自然 U 梯度保持很小——这是一种保护。G6 把 U 的幅度绑在**瞬时**的监督幅度上，于是把 U 梯度放大了 1596 倍（施加 16.18，自然 0.0101），更新范数 570（中位数 13），EMA Dice 从 77.93（epoch 18）跌到 24.66（epoch 20），epoch 30 回到 76.37。第 12701 步在 G2 / G4 / G5 三臂同时出现、在 REF / G3 不出现：同一 seed 的数据顺序相同，所以尖峰取决于参数状态，不取决于那个 batch 本身。
   G6 在崩溃之前就已经落后：epoch 0–18 的验证点上 G6 − REF 为 −4.2 到 −15.8 点（同 seed 较早的自然运行在这些点上是 −0.5 到 +2.1）；全程固定比值给 U 梯度的范数是自然值的 0.31–2.51 倍（10–90 分位，中位数 0.83），而自然的比值与监督梯度的大小反耦合（REF 采样步上 log‖g_s‖ 与 log r 的 Spearman 相关 −0.285）——固定比值恰好去掉了这个耦合。这两点都写进了 G6 的证据（`g6_lag_text`），结论仍是“Partially supported”。
5. **G6 的臂级结论由带状规则改为"Partially supported"，并作为事后偏离写明**。只看与 REF 的差（−0.83，落在 0.9 点参考之内）时，注册时的标签规则会给出"Supported in current setting"。但注册表的单 seed 规则写明参考是 seed 2026 的三个 λu=1.0 自然运行（85.00、84.66、84.44）的离散度，G6（83.61）比其中较早的两个低 1.39 和 1.06 点，而且规则本身造成了一次训练崩溃。记录、U5 报告与最终报告都保留两句：带状规则给出的标签，以及改判的理由。其余四臂的臂级标签没有改变；G2 的记录在结论旁补写了有效步长的混杂。
6. **各臂的离线跟进（`semi/scripts/umech_v2_after_arm.py`）**。每个训练臂一结束就自动做 REF 做过的三项：终态质量（协议 Dice、precision / recall、HD95，20 例整卷滑窗；与一个训练运行同卡时显存上限 4.5 GB）、表征（8 个 crop）、重建。只用 GPU 0 / 1 / 2（GPU 5 / 6 上是生产链，不碰），且只挑该卡上的训练运行还剩 ≥30 分钟的卡（调度器的 worker 每次启动前检查卡的空闲显存，一个离线任务占着卡会推迟下一次训练启动）。每个 GPU 上只取最老的进程来估计剩余时间（DataLoader 的 worker 与主进程命令行相同）。日志 `logs/after_arm.log`，失败写 `logs/after_arm_failures.json`，同一臂最多 3 次。全部臂完成并评估后退出码为 0。
7. **报告文字的更正**（不改任何数据）：
   - 梯度诊断的采样说明：原来写"自然臂每 100 次迭代采样、干预臂记录全部步"，实际是自然臂每 100 次、干预臂每 25 次迭代记录一次（干预本身在每一步都施加）；一个阶段的均值基于 125 或 500 个采样步。
   - G5 的干预占比：21.0% 是训练循环对全部 37,500 步的计数，19.9% 是 1,500 个采样行的均值；报告只使用前者并注明口径。
   - 图 10 末尾的上升不是采样假象：REF 在 epoch 74 的 5 个采样步全部冲突，G5 在 epoch 72 的 20 个采样步中有 10 个；训练后期冲突频率确实升高（自然臂 late 阶段 30.4%，early 20.0%）。
   - 臂级结论的句子以句号结束；G6 的崩溃句不重复臂名、不大写化其余字母；U5 报告第 4 节末尾的交叉引用由"第 9 节"改为"第 8 节"。
   - 缺席器官：§11 第 1 条写的"三个验证病例各有一个缺席器官"不完整。直接读标签卷（`labeled_h5/<case>.h5`）核对后，验证集 GT 里没有体素的 (病例, 器官) 单元共 5 个：FLARE22_Tr_0070_0000 胆囊；FLARE22_Tr_0081_0000 左肾上腺与左肾；FLARE22_Tr_0094_0000 右肾与右肾上腺。协议对这 5 个单元一律记 0（GT 里没有、预测里有的也是 0）；离线的 "Dice (organs present)" 只排除 GT 与预测里都没有的单元。U7 报告的 `Final_Case_Organ` 追踪文字相应改为"GT 里没有体素的单元"与"其中预测里也没有的单元"两层数字。这只改说明文字，不改任何数值。
8. **事故**（都在工作簿 `Failures` 表里）：一步 AdamW 检查三次启动失败——batch 4 在 4.5 GB 上限下 OOM（改为 `--split 2`）、weight-norm 参数深拷贝后不是叶节点（先做一次无梯度前向）、缺少 `os.makedirs`；watcher 起初找不到任何训练进程（对路径元素做列表成员判断），修好后发现调度器的 `_train_pid` 有同一个潜在缺陷，一并修正，对已完成的运行无影响。
