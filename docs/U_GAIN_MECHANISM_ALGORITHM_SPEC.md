# U-gain 机制研究：算法规格

> 对应代码：`semi/experiments/common/u_mech.py`（纯函数）、`semi/experiments/train_u_mech.py`（harness）、`semi/experiments/common/train_core.py`（研究循环里的 default-off 钩子）、`semi/experiments/u_mech_arms.py`（注册表）、`semi/experiments/u_mech_dispatch.py`（调度）。
> 单元测试：`semi/experiments/tests/test_u_mech.py`（16 项），`run_all_tests.py` 共 90 项通过。

## 0. 参考循环与钩子

参考 U 项（与 U-gain 研究逐位一致）：

```
teacher logits = EMA(img_w)                         （无梯度）
(conf, pseudo)  = softmax(logits).max(dim=1)
selected        = (conf >= tau) & valid_u           （tau = 0.95）
loss_u          = sum(CE(student(img_s), pseudo) * selected) / sum(valid_u)
loss            = loss_l + lambda_u * loss_u        （loss_l = (CE + Dice) / 2，从不加掩码）
```

研究循环 `run_training` 新增的钩子，默认全部为空操作（`ResearchHarness` 基类）：

| 钩子 | 默认 | 作用点 |
|---|---|---|
| `grad_mode(ctx)` | `None` | 非 `None` 且非 `'natural'` 时，反向传播改走 `u_mech.backward_intervene` |
| `lr_override(iters, native_lr, ctx)` | `None` | 返回浮点则替换原始 poly 学习率 |
| `u_loss_override(model, model_ema, img_w, img_s, valid_u, ctx)` | `None` | 返回 `(student_logits, loss_u)` 则替代 CE-on-pseudo-labels |
| `probe_extra(g_s, h_u, ctx)` | `{}` | 采样 step 上的附加梯度统计 |
| `note_grad_step(split_stats, interv_stats, update_norm, ctx)` | `None` | 每次 optimizer step 之后 |
| `fork_extra(args, model, model_ema, optimizer, info)` | `None` | `--init_checkpoint` 加载之后 |
| 循环级开关 | 全关 | `--log_grad_layer_every`、`--log_update_norm_every`、`--schedule_epochs`、`--fork_continue`、`--fork_rng_from`、`--fork_teacher_from`、`--save_full_epochs` |

**基线不变性的验证**：改动前后用生产参数各跑 3 次迭代，第 0 次迭代逐位一致（loss 2.60023 / loss_u 9.49091e-04）；第 1 次迭代起在第 5 位有效数字上分叉，分叉幅度与"新代码自己跑两遍"相同，是循环固有的 GPU 非确定性。既有测试 74 项全部通过。

反向传播块（默认路径逐字保留）：

```
zero_grad
if grad_mode ∉ {None, natural}:  split_backward → compose_grads → write_grads   （每一步都干预）
elif split_due or layer_due:     backward_split（只改日志，不改 optimizer 梯度）
else:                            loss.backward()
optimizer.step()
```

## 1. Teacher 目标干预

所有干预都作用在 `harness.u_targets` / `u_loss_override` 上：选择掩码 `selected`、图像、λu、损失类型、归一化不变。

### 1.1 跨图伪标签置换（U4-A，复用 U-gain 的 `permute_batch`）

`(x_i, ŷ_i) → (x_i, ŷ_{i+1 mod B})`，即 `torch.roll(pseudo, 1, dim=0)`。teacher 前向不变；每个样本保留自己的掩码，目标换成批次里下一个样本的伪标签。批次级类别直方图不变，器官形状完整。无标注 batch = 4，不出现单样本情形。

### 1.2 图像内体素置换（U4-B）— `voxel_permute(pseudo, valid, generator)`

对每个样本 b：`idx = nonzero(valid_b)`，`perm = randperm(|idx|)`，`pseudo_b[idx] ← pseudo_b[idx[perm]]`。无效体素不动，类别直方图逐样本精确不变。RNG 是独立生成器，按 `(mask_rng_seed, iters, salt)` 逐次重新播种，不消耗全局训练 RNG，`--resume` 后可复现。

记录：`mech_targets_epoch.csv`——改变体素数、前景体素中被改变的比例、逐类选中质量（干预前后）、逐类直方图、连通域数、边界体素数（每 400 iter 采样一次，scipy 26 连通标记）。

### 1.3 软目标（U4-C）

`loss_u = Σ_v m_v · H(q_v, p_v) / Σ valid_u`，`q = softmax(teacher logits)`，T = 1。实现上把 `q` 直接交给 `CrossEntropyLoss(reduction='none')`（PyTorch 支持概率目标，结果即 −Σ_c q_c log p_c，逐类 CE 的 q 加权平均）。掩码与分母与硬目标完全相同。

### 1.4 特征一致性（U4-D）— `feature_consistency_loss(f_s, f_t, valid, downsample=16)`

```
f̂ = f / ||f||_2          （逐体素，沿通道维）
d²(v) = ||f̂_s(v) − f̂_t(v)||²   = 2 − 2 cos   ∈ [0, 4]
cell  = {特征格点 : 其 16³ 个体素全部有效}      （avg_pool3d(valid) > 1 − 1e-6）
loss_u = Σ_{v ∈ cell} d²(v) / |cell|
```

`f_t` 取 EMA teacher 在弱视图上的 encoder bottleneck 输出（`Encoder.forward` 返回列表的第 5 项，即 `center`卷积 + dropout 之后的 256 × 4 × 8 × 8 特征；teacher 处于 eval 模式，无 dropout），`detach`；`f_s` 取 student 在强视图上的同一特征（train 模式，dropout 开启）。通过在 `model.encoder` 上注册前向钩子获得，模型的 forward 不变。逐体素归一化使特征范数不进入损失；只取完全有效的格点，避免 cut-out 空洞边缘的错位特征。记录 student–teacher 特征余弦、student 特征在格点间的方差（坍塌 → 趋近 0）。

### 1.5 Q 系列（U7，需要 GT，Diagnostic / Oracle）— `q1_fix50` / `q3_degrade` / `q4_boundary_interior`

记 S 为原始掩码，g 为 GT（255 忽略，填充处按背景处理），t₂ 为 teacher 在该体素上的第二高概率类别。

- **Q1**：`wrong = S ∧ (pseudo ≠ g)`；`fix = wrong ∧ (rand < 0.5)`；目标 `= where(fix, g, pseudo)`。
- **Q3**：每个样本新增的错误体素数 `n = min(2 · |wrong|, 0.5 · |pool|)`，`pool = {v ∈ S : pseudo(v) = g(v) > 0}`（原本正确的前景选中体素）；从 pool 均匀抽 n 个，改成 t₂。自然错误率 ×3。
- **Q4-A / Q4-B**：边界带 `B = foreground_boundary(pseudo, usable)`——前景体素 whose 各向异性邻域 (3,5,5)（z 1 层、y/x 2 像素，对应重采样 spacing 2.5 / 1.25 / 1.25 mm 的 2.5 mm）内存在别的类别；内部 = 前景 ∧ ¬B。两臂用同一条规则取 `n = min(n_B, n_I)`，分别从 B 与内部池抽取，因此按构造数量匹配（同一 teacher 状态下）。

数值保护：候选池为空则不翻转；上限 0.5·pool 防止"teacher 已完全正确的卷"被凭空破坏；GT 的 255 不参与任何比较。记录实际数量而不是名义比例。

## 2. 梯度分解与合成（U5-G）

记 `g_s = ∇θ L_s`，`h_u = λu · ∇θ L_u`，逐参数张量累加：`S2 = Σ‖g_s,b‖²`，`U2 = Σ‖h_u,b‖²`，`D = Σ⟨g_s,b, h_u,b⟩`（double 累加，最后一次同步）。

```
ns = √S2,  nu = √U2,  r = nu / ns,  ρ = U2 / (S2 + U2)
c  = D / (ns · nu),  cross = 2D
h∥ = (D / S2) · g_s,   h⊥ = h_u − h∥,   n⊥ = √max(U2 − D²/S2, 0)
```

`split_backward`：先 `backward(L_s)`，克隆得到 g_s；再 `backward(w·L_u)`（两个损失的图不相交，autograd 累加），`h_u = p.grad − g_s`。此时 `p.grad = g_s + h_u = ∇(L_s + w·L_u)`（测试验证）。随后：

| 模式 | 写入的 h̃ | 干预后范数 / 余弦 |
|---|---|---|
| aligned | (nu/ns)·g_s | nu / 1 |
| aligned_normmatch | ((‖g_s+h_u‖ − ns)/ns)·g_s | 可为负系数；总范数 = 自然值 |
| orthogonal | (nu/n⊥)·h⊥ | nu / 0 |
| random_orthogonal | 逐张量：z_b ~ N(0,1)·‖h_u,b‖/√n_b；z_b ← z_b − (⟨z_b,g_s,b⟩/‖g_s,b‖²)·g_s,b；再放大到 ‖h_u,b‖ | nu / 0（全局）；逐块范数误差 < 1e-10 |
| conflict_remove | D < 0 时 h⊥，否则 h_u | n⊥ 或 nu |
| ratio_hold[_ref] | (r_target·ns/nu)·h_u | r_target·ns |

`write_grads`：`p.grad ← g_s + h̃`（原地写入）。每一步都真正执行，不只在采样 step。

**数值保护**：`U2 = 0`（该步没有 U 梯度）或 `S2 = 0` 时不干预并标记 `no_u` / `no_s`；orthogonal 模式下 `n⊥ < 10⁻²·nu`（h_u 几乎与 g_s 平行）时不放大（系数 1），标记 `degenerate`。随机方向的 Gram–Schmidt 只会缩小范数，不存在除以极小值；`‖g_s,b‖ = 0` 的张量不做投影。所有退化事件的频率按 epoch 记录。

**随机方向的 RNG**：独立生成器，按 `(mask_rng_seed, iters, 51)` 播种，与训练 RNG 无关，可复现。

**记录**（干预臂每一步都统计，`mech_grad.csv` 每 25 iter 一行，`mech_grad_epoch.csv` 为全 step 的均值）：`grad_norm_l/u`、`grad_ratio_u_l`、`grad_share_u`、`grad_cos_lu`、`grad_cross`、`grad_norm_total`、`grad_norm_parallel/orth`、`grad_conflict`、干预后的 `grad_norm_u_after`、`grad_cos_after`、`grad_norm_total_after`、`lambda_eff`、`norm_match_err`、`removed_norm`、`intervened`、`proj_cos`。每 100 iter 的探针另加：逐网络部件（enc1–4、bottleneck、dec1–4、head）的范数 / 余弦 / 冲突 / U 能量份额；Adam 度量余弦 `Σ g_s·h_u/(√v̂+ε)² / (‖·‖‖·‖)`；`|h_u| > |g_s|` 的参数比例；对实际写入张量的复核范数；对 U4-C / U4-D / U4-B / Q 系列还记录与"同一步硬 CE 的 U 梯度"之间的余弦与范数比（`torch.autograd.grad(..., retain_graph=True)`）；optimizer 实际更新范数 `‖θ_{t+1} − θ_t‖`。

**理论局限**：分解在原始梯度空间；Adam 逐参数归一化后，优化器实际看到的方向与此不同（所以另记录 Adam 度量余弦）。ρ 是梯度能量的占比，不能解释为更新中 U 的贡献比例。全网络一个内积，掩盖了逐层的方向差异（逐层只记录不干预）。

## 3. Checkpoint 分叉（U6-T、U8-L）

`--init_checkpoint <full.pth> --fork_continue`：

1. 加载 student、EMA、AdamW 状态、trigger 状态；
2. `epoch`、`iter_num` 取 checkpoint 的值（而不是归零），循环从 `epoch + 1` 跑到 `--max_epochs`；`--schedule_epochs` 拉伸 `total_iters`（L1 用 150）；
3. RNG：`--fork_rng_from`（默认为该 checkpoint 本身）的 python / numpy / torch CPU / CUDA 状态被恢复，批次顺序、worker 种子、dropout 都从那里继续；
4. `--fork_teacher_from` 用另一 checkpoint 的 `model_ema` 覆盖 teacher（T3-B）；
5. 分支的第一个 optimizer step 使用其调度位置上的学习率（而不是构造时的 0.1）；
6. `--save_full_epochs "10,34,52"` 在这些 epoch 末尾把与 `latest.pth` 相同结构的完整状态另存为 `fork_ep{E}.pth`（先写 `.tmp` 再 `os.replace`，原子）。

分叉只在 epoch 边界发生，所以 worker 内部的 numpy RNG 不需要恢复。GPU 非确定性使两个分支从第 1 次迭代起分叉——配对是"同状态、同数据流"，不是逐位。

## 4. 学习率干预

原始调度：`lr(t) = 0.1 · (1 − t/T)^0.9`，T = 37500。`LR_mid = 0.1 · 0.5^0.9 = 0.0535887`。

| `--lr_mode` | 公式 | 用途 |
|---|---|---|
| native | 原始调度在全局 t 处的值 | T1-A / T1-B（后期低 LR） |
| restart_poly | `LR_mid · (1 − u)^0.9`，u = (t − t_fork)/(t_end − t_fork) | T1-C / T1-D、L1 |
| const | `LR_mid` | T2、T3 |

u 被裁剪到 [0, 1]，越界抛错（测试覆盖）。

## 5. 范数匹配（U4-D-NM）

`--grad_mode ratio_hold_ref --r_ref_table semi/experiments/ref/r_ref_lu1.0.csv`：按 epoch 查表得到 r_ref(t)，每一步 `h̃ = (r_ref · ns / nu)·h_u`。r_ref(t) 是 λu=1.0 三个 seed 逐 epoch 的平均 r（每 epoch 15 个采样）再取 11-epoch 居中滑动平均。

## 6. 数据流（一次迭代，干预臂）

```
batch → teacher(img_w) [无梯度, 钩子抓 bottleneck] → probs, conf, argmax, top-2
      → student(img_l) → loss_l
      → u_select（保存 valid_u 与原始掩码）
      → u_forward_active?
          → u_loss_override：
               student(img_s)（钩子抓 bottleneck）
               targets = _make_targets() 或 soft 或 feature loss
               统计并累加目标变化
               探针 step：g_hard = autograd.grad(硬 CE)
      → effective_w_u
      → zero_grad → backward(L_s) → g_s → backward(w·L_u) → h_u
      → compose_grads(mode) → p.grad = g_s + h̃
      → optimizer.step() → update_norm → note_grad_step
      → lr = native 或 lr_override → EMA 更新（不变）
```

EMA 更新、标注损失、验证协议、数据加载在任何臂里都不改。

## 7. 与原始算法的差别一览

| | 原始 FixMatch / TMV2 | 本研究的改动 |
|---|---|---|
| 伪标签 | EMA argmax | U4-A/B 置换；U4-C 软目标；U4-D 无伪标签；Q 系列用 GT 修改 |
| U 损失 | 掩码 CE / valid_u | U4-D 换成特征距离；其余不变 |
| 梯度 | `backward(loss)` | G 系列先拆再合成后写入 |
| 学习率 | poly | 分叉后 native / restart / const |
| 优化器、EMA、标注损失、数据 | | 不变 |
