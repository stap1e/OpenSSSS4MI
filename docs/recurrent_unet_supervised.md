# Recurrent U-Net｜完整编码器与解码器直接串联的全监督实验

建档 2026-12-14 · R 系列 · **工程检查通过，正式性能待测**

## 1. 研究问题

给定相同的标注病例、训练更新次数和模型参数量，将一个完整的三维 U-Net 依次执行四次，能否提高最终分割质量？提高的幅度是否值得增加的计算成本？

1. **主终点是全监督分割精度。** 在 AMOS240 上比较分别训练的 R4 第四步与 R1 第一步，使用末轮 `latest.pth`，在相同验证病例上配对。FLARE20 作复验。
2. **结构贡献。** 对比普通 U-Net、带输入映射的单步模型、四步共享模型、四步独立模型，区分首层变化、计算深度、权重绑定与容量。
3. **计算外推是次要问题。** 固定 R13 的同一份权重，比较训练范围外的 T4 与训练上限 T3。四步训练优于单步训练不能单独证明推理外推有效。外推失败也不能否定四步网络本身的全监督收益。

R 系列只用真实标签。训练不构造无标签数据集、EMA 教师或伪标签。历史 L 系列保留在 [循环网络实验说明](loop_unet.md)，不以半监督成绩评价本实验。

## 2. 四轮结构与数据流

```text
CT x → S（一次 1×1×1 通道映射）→ h0
h0 → Encoder → Decoder → h1     第 1 轮
h1 → Encoder → Decoder → h2     第 2 轮
h2 → Encoder → Decoder → h3     第 3 轮
h3 → Encoder → Decoder → h4     第 4 轮
h4 → C（一次 1×1×1 分类）→ logits
```

$$
h_0=S_\phi(x),\quad (f_t^1,\ldots,f_t^5)=E_\theta(h_{t-1}),\quad
h_t=D_\theta(f_t^1,\ldots,f_t^5),\quad z_T=C_\psi(h_T).
$$

记 $B_\theta=D_\theta\circ E_\theta$，则 $z_4=C_\psi(B_\theta^4(S_\phi(x)))$。上标 4 表示函数复合。Encoder 和 Decoder 各自有独立参数，四轮共用同一整套参数。R4U 将主体替换成四套独立参数，S、C 仍各只有一份。

| 位置 | 张量形状（省略 batch） | 说明 |
|---|---|---|
| 原图 | 1 × 64 × 128 × 128 | 训练图块，三个空间维度均需被 16 整除 |
| S 和各轮状态 | 16 × 64 × 128 × 128 | 1→16 通道，只在入口映射一次，使首轮和后续轮可使用同一卷积 |
| Encoder 层 1、2 | 16 × 64 × 128 × 128；32 × 32 × 64 × 64 | 每轮重新提取特征 |
| Encoder 层 3、4 | 64 × 16 × 32 × 32；128 × 8 × 16 × 16 | 跳连只供本轮 Decoder 使用 |
| 最深层 | 256 × 4 × 8 × 8 | 保留原瓶颈 Dropout |
| Decoder | 128 → 64 → 32 → 16 通道 | 四次上采样，拼接本轮同尺度特征 |
| C | K × 64 × 128 × 128 | 含背景，AMOS 为 16 类，FLARE 为 14 类 |

**轮间边界。** 正常前向中，上一轮 Decoder 的返回张量原样进入下一轮 Encoder。两轮之间没有附加归一化、图像拼接、残差、门控、投影、分类或 softmax。单元内部保留归一化和 U-Net 跳连。早轮的多尺度特征不会跨轮传递。每个滑窗图块单独初始化，病例间没有状态缓存。

默认末轮只分类一次。打开 `return_steps=True`、中间监督或逐步评估时，同一个分类头读取各轮特征，读出结果不回流。打开 `return_states=True` 会保留全分辨率状态，正式训练无需开启。

| variant | 下一轮实际输入 | 参数 | 推理范围 |
|---|---|---|---|
| recurrent_unet | 上轮 Decoder 的 16 通道输出 | 整套共享 | 默认 4，可外推 |
| stacked_unet | 上轮 Decoder 的 16 通道输出 | 各轮独立 | 可提前退出，禁止超过实例化深度 |
| feature（旧） | 归一化状态与原图嵌入融合，另有投影与残差 | 共享 | 可外推 |
| prediction（旧） | CT 与类别概率拼接 | 共享 | 可外推 |
| bottleneck（旧） | 只迭代低分辨率状态 | 编码一次 | 可外推 |

专用入口为 `scripts/run_recurrent_unet_supervised.sh`。用 Python 或通用 CLI 时，请显式指定 `variant="recurrent_unet"` 或 `--variant recurrent_unet`。默认结构为 feature。R 系列通过数据集原 YAML 和显式 variant 选择新结构。

```python
import torch
from models.recurrent_unet_3d import RecurrentUNet3D

net = RecurrentUNet3D(variant="recurrent_unet", class_num=16, steps=4,
                      norm="group", checkpointing=True)
x = torch.randn(1, 1, 32, 32, 32)
net.eval()
with torch.no_grad():
    final = net(x)
    seq, states = net(x, steps=8, return_steps=True, return_states=True)
    torch.testing.assert_close(final, seq[3])
```

前缀一致性要求相同输入、正常状态和 eval 模式。训练时瓶颈 Dropout 会消耗随机数，不能将两次随机前向直接逐元素比较。

## 3. 全监督协议

$$
\mathcal L_T=\frac{1}{2}\operatorname{CE}(z_T,y)+\frac{1}{2}\operatorname{DiceLoss}(z_T,y).
$$

复用仓库 DiceLoss 与交叉熵，忽略标签 255。默认只监督末轮，完整梯度穿过四轮到达首轮和 S，共享参数累积各展开位置的梯度。激活检查点通过重算节省显存，保持反传路径。可选 `--aux 0.5` 按 $0.5^{T-t}$ 归一化加权中间损失，须单列实验。只监督末轮时禁止 `--truncate`，否则 S 与前期独立主体失去梯度。主实验统一 GroupNorm。

| 划分 | train_l | val | test 清单 | 训练 / 验证图块 | 预算（batch 4） |
|---|---:|---:|---:|---|---|
| AMOS240 主实验 | 240 | 30 | 30 | 64×128×128 / 64×160×160 | 150 轮 × 60 更新 = 9,000 次 |
| FLARE20 复验 | 20 | 20 | 60 | 64×128×128 / 64×128×128 | 75 轮 × 50 更新 = 3,750 次 |

两套数据的 train_l、val 清单均无内部重复，三个清单按 ID 两两交集为 0，训练及验证 HDF5 均存在。test 列只记录清单条数。FLARE 全量指本机当前 train_l.txt 的所有 20 例，不代表整个公开集。不同 ID 的同一患者仍需另行核查。

- 使用原有随机裁剪，AdamW、weight decay 0.001、poly 0.9。专用预设统一指定 LR 0.001，覆盖原 YAML 中的 0.1。相同种子配对病例顺序。FLARE 每遍只有 5 个 batch，预设每轮重复抽样 10 遍，不能把新裁剪当作独立病例。
- 训练前核对标注与验证 ID，存有序清单 SHA256 和数量；恢复时核对清单，评估时核对验证摘要。初筛 seed 2026，再用 1024、2027 重复关键组。修改 batch、更新数、辅助监督时使用新 tag 并同步调整配对组。
- 同更新数不等于同训练成本。另做等耗时复验，固定 GPU、batch、精度与重算策略，预热后测训练每次更新耗时。用共同秒数预算除以每次更新秒数估计各组更新次数，并报告实际耗时。此组单独分析。推理 FLOPs 不能替代训练耗时。

## 4. 预设实验矩阵

| 组 | 结构 | AMOS 参数量 | 主要作用 |
|---|---|---:|---|
| R0 | 常规单步 U-Net，GroupNorm | 5,887,232 | 比较常规骨干 |
| R1 | S + 1 个直接单元 | 5,893,744 | 隔离输入映射与首层变化 |
| R2 / R3 / R4 | 同一单元展开 2 / 3 / 4 次 | 各 5,893,744 | 等参数考察计算深度 |
| R4U | 四套独立 Encoder–Decoder | 23,574,064 | 比较相同深度下权重绑定的效果 |
| R13 | 每次更新均匀随机取 1 至 3 步 | 5,893,744 | 检验未训练过的第 4 步 |
| R14 | 每次更新均匀随机取 1 至 4 步 | 5,893,744 | 比较提前退出与深度外推 |

FLARE 输出头少 2 类，对应参数量各减 34。下表每个数据集、预算和种子各复制一份，填验证 mDice（%）。粗体为训练上限，↗ 为外推，— 为结构不支持，点号待测。固定深度训练默认只有末步受监督，早期输出仅供诊断。

| 组 | T1 | T2 | T3 | T4 | T5 | T6 | T7 | T8 |
|---|---|---|---|---|---|---|---|---|
| R0 | **·** | — | — | — | — | — | — | — |
| R1 | **·** | ↗ · | ↗ · | ↗ · | ↗ · | ↗ · | ↗ · | ↗ · |
| R2 | · | **·** | ↗ · | ↗ · | ↗ · | ↗ · | ↗ · | ↗ · |
| R3 | · | · | **·** | ↗ · | ↗ · | ↗ · | ↗ · | ↗ · |
| R4 | · | · | · | **·** | ↗ · | ↗ · | ↗ · | ↗ · |
| R4U | · | · | · | **·** | — | — | — | — |
| R13 | · | · | **·** | ↗ · | ↗ · | ↗ · | ↗ · | ↗ · |
| R14 | · | · | · | **·** | ↗ · | ↗ · | ↗ · | ↗ · |

### 4.1 假设及反证条件

| 假设 | 比较（前减后） | 支持与解释边界 |
|---|---|---|
| A 主 | **R4 T4 − R1 T1** | 正增益支持等参数、等更新数下多轮计算有效。只优于 R4 自己的 T1，可能只是把预测推迟到末轮 |
| B 实用改善 | R4 T4 − R0 T1，R1 T1 − R0 T1 | 若只优于 R1，不能宣称超过常规监督网络 |
| C 深度趋势 | 分别比较 R1 到 R4 各自训练末步 | 区分持续改善、饱和、退化。报告全部结果，不以最佳列替换主比较 |
| D 权重绑定 | R4 T4 − R4U T4 | 同深度比较参数、精度与时延。差值也包含容量影响，未显著下降不能单独证明等效 |
| E 额外推理 | 同一 R13 的 T4 − T3，再看 R4 的 T5 − T4 | 跨过训练上限后首次改善只支持一次外推，仍需查看 T6–T8 稳定性 |
| F 小器官 | R4 与 R1 的各器官表现 | 报告出现病例 Dice、整器官漏检和高信背景比例，排查总分掩盖的退化 |

**干预解释。** 共享模型在 eval 下每步 reset 回 S(x) 应复现 T1。直连没有后续原图输入，no_image 无定义。两例每轮 swap 会交换整份状态，确定性且样本独立时偶数步跟随另一例、奇数步返回本例。这个现象不能单独解释为病例记忆。打乱和加噪可作鲁棒性诊断；正式成绩只用正常状态。

## 5. 运行和配对分析

```bash
# Run from the repository root
PY=python
bash scripts/run_recurrent_unet_supervised.sh AMOS240 --arms R0,R1,R4 --seeds 2026 --device cuda:6 --evaluate
bash scripts/run_recurrent_unet_supervised.sh FLARE20 --arms R0,R1,R4,R4U --seeds 2026 --device cuda:6 --evaluate
bash scripts/run_recurrent_unet_supervised.sh AMOS240 --arms R2,R3,R4U,R13,R14 --seeds 2026 --device cuda:6 --evaluate
```

上面只预览。确认空闲卡和预算后，在选定命令末尾加 `--execute` 按顺序训练并评估，失败即停止。没有启动后台排队。已存在 latest.pth 时可用相同参数、单个组加 `--resume`。首轮完成后用 `--seeds 1024,2027` 复现关键组。

```bash
# 完成对应训练与评估后再运行。以下采用默认 tag 和 AMOS240 数据。
ROOT=./checkpoints/LoopUNet/AMOS240
R1="$ROOT/supervised_recurrent_unet_1-1_s2026_l240/direct_v1_R1/latest.student_none_T8_n30.json"
R4="$ROOT/supervised_recurrent_unet_4-4_s2026_l240/direct_v1_R4/latest.student_none_T8_n30.json"
R13="$ROOT/supervised_recurrent_unet_1-3_s2026_l240/direct_v1_R13/latest.student_none_T8_n30.json"
"$PY" scripts/analyze_loop_dynamics.py --pair "$R4" "$R1" --depths 4 1
"$PY" scripts/analyze_loop_dynamics.py --pair "$R13" "$R13" --depths 4 3
```

每个种子重复一组 `--pair 左侧JSON 右侧JSON`，两侧顺序不变。检查监督模式、匹配且不重复的种子、训练与验证划分、完整训练预算、完整验证病例以及各侧跨种子结构一致性。手动复核版本、硬件与评估条件。等耗时实验的更新预算不同，另行分析。文件名 T8 表示评估展开上限，取主比较时须读 T4 和 T1；R0 与 R4U 的文件上限分别为 T1、T4。

对每个病例先跨种子平均差值，再以病例为单位重采样：

$$
d_i=\frac{100}{S}\sum_s[\mathrm{mDice}^{R4,T4}_{s,i}-\mathrm{mDice}^{R1,T1}_{s,i}],\qquad
\Delta=\frac{1}{N}\sum_i d_i.
$$

单位为百分点。对 N 个病例差值有放回抽样 5,000 次，取 2.5%、97.5% 分位数。另报各种子总体差值的样本标准差。30 个病例、三个种子仍只有 30 个病例。区间只反映给定种子的病例不确定性。建议把种子方向一致且病例区间下界大于 0 作为较强支持，区间跨零则证据不足。看结果前另填实际可接受收益 ____ pp、延迟上限 ____ ms。没有预设时不作部署价值判断。

## 6. 结果记录

| 比较 | 2026 pp | 1024 pp | 2027 pp | 均值 ± 种子 SD | 病例 95% CI | 胜/平/负 | 判断 |
|---|---|---|---|---|---|---|---|
| AMOS240 R4−R1 | · | · | · | · | · | · | 主终点 |
| AMOS240 R4−R0 | · | · | · | · | · | · | · |
| AMOS240 R4−R4U | · | · | · | · | · | · | · |
| AMOS240 R13 T4−T3 | · | · | · | · | · | · | · |
| FLARE20 R4−R1 | · | · | · | · | · | · | 复验 |

| 组/种子 | mDice % | 出现器官 Dice % | 完全漏检 | 高信背景率 | 训练小时 | 峰值 GiB | GFLOPs/patch | ms/patch | 权重与 JSON |
|---|---|---|---|---|---|---|---|---|---|
| 待填 | · | · | · | · | · | · | · | · | · |

每次保留 config.yaml、metrics.jsonl、commit、权重摘要和逐例 JSON。主 Dice 对前景类别和病例宏平均，GT 与预测均空时计 0；present_mdice 只平均真值出现的病例–器官对。按类别记录 dice、foreground_voxels、predicted_voxels、missed、high_conf_bg。完全漏检指 GT 存在且预测体积为零。高信背景率用各类 GT 内背景概率 ≥0.95 的体素数除以对应 GT 总体素数。相邻轮记录纠正、新错和 JS，不能直接用组内纠错率代替跨组比较。

训练耗时取 train_seconds 按轮求和。clean_patch_profile 提供正常单图块的卷积 FLOPs、预热后三次推理时延中位数与 GPU 峰值，不能当作整例滑窗耗时。若精度提升但相同训练耗时下优势消失，应明确说明成本依赖。

## 7. 工程验证与结论边界

- 124 CPU 已用 AMOS240 和 FLARE20 各一个真实标注训练图块做四轮推理，输入均为 [1,1,64,128,128]，输出分别为 [1,16,64,128,128] 与 [1,14,64,128,128]，数值有限。钩子捕获四对 Encoder/Decoder 和一次末轮分类。
- 29 项 CPU 测试通过，覆盖相邻张量对象身份、同轮跳连、共享与独立主体、手写函数复合、八步前缀一致、重置、末轮梯度到达首轮、无 train_u 清单的监督训练、存档加载、滑窗和统计检查，也包含原有回归测试。
- 正式训练、GPU 成本、跨种子表现和独立测试集分数尚未验证。先跑 R0、R1、R4；若主比较未获益，先检查训练稳定性、末轮梯度和计算预算，保留负结果。

```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 python -m pytest -q tests/test_recurrent_unet_3d_smoke.py
```
