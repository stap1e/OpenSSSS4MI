# MoE 分类头实验记录：环境、检查、冒烟与默认值

[返回 README](../README.md) · [实验手册](research_guide_zh.md) · [实验设计](MOE_HEAD_EXPERIMENT_DESIGN.md) · [训练入口](../semi/FixMatchMoE.py) · [启动脚本](../scripts/run_moe_head_ablation.sh)

状态：实现、单元/探针测试、启动器检查与冒烟测试已完成；**未进行任何完整训练**（FLARE10 75 epoch 训练未运行），因此本文件没有训练结果。运行日期：2026-12-15/16（UTC；北京时间=UTC+8）。完整冒烟首轮完成于 2026-12-15T18:09:50Z，为统一推荐文案重跑后于 **18:13 UTC** 落盘（数据表不变；最终 `smoke.json` 467,607 B、`smoke.md` 32,384 B）。本地 `moe_smoke_results/` 已到达（`smoke.json`、`smoke.md`、`smoke_notes.md`、`probe_summary.md`、`probes/`）。文档已随 `5a4e56e`、`54ac95f`、`a02331e` 与收尾提交（`git log -1`）入库；本文件记录实际执行过的命令、观测到的数字与仍未完成的事项。

## 1. 环境与仓库状态

- 服务器：`10.20.49.124`，源仓库 `/home/hongyu/OpenSSSS4MI`（git）。本地镜像 `C:\Users\16025\PythonProjects\QTrading\OpenSSSS4MI` 在写记录时仍停在 `29fd0f1`，未 fast-forward；文档按服务器工作树与本地同步文件核对，服务器为准。
- 解释器：`/home/hongyu/miniconda3/envs/ecai/bin/python`；Python 3.10.19，torch `2.10.0+cu128`，CUDA 12.8，8×RTX 4090（记录时 GPU 0–3 空闲、4–7 被其他任务占用）。
- 数据：FLARE10（`configs/flare/flare10.yaml`）：`nclass=14`、75 epoch、batch 4、lr 0.1、`conf_thresh=0.95`、crop `64×128×128`、`labelnum=10`；数据目录别名 `data/FLARE22-320`。`mDice` 对 13 个前景类取平均（`nclass−1`，背景不计入）。
- 写记录/收尾时的服务器提交（`git log --oneline`，自新到旧）：
  - `a02331e docs(moe): finalize smoke measurements, routing criteria and verification record`（写记录时 HEAD；随后收尾提交为 `git log -1`）
  - `54ac95f docs(moe): refine routing criteria and update experiment measurements`
  - `06cff19 docs(research): sequence SCD and MoE experiments with paired controls and budgets`
  - `5a4e56e docs(moe): specify fusion scaling, experimental controls and smoke results`（设计/记录初版；另修 `models/moe_head.py` 文档与 `README.md`）
  - `8e2f3de test(moe): exercise gate initialization, auxiliary gradients and routing on CPU`（`scripts/smoke_moe_head.py`）
  - `539a9c7 feat(moe): probe routing and expert diversity with synthetic controls and checkpoints`（`scripts/analyze_moe_routing.py`、`tests/test_moe_probe.py`）
  - `7bfa2e1 fix(moe): sample the teacher volume at spatial strides for acceptance metrics`（`semi/FixMatchMoE.py`、`tests/test_moe_head.py`）
  - `9d1235d docs(research): refresh the ten-page atlas and add an offline viewer`
  - `87ee265 docs(scd): record early scale probe results and explain head selection`
  - `c64e8cc fix(models): keep the single Conv3d classifier unless a head is explicitly selected`
  - `cf7ffd8 docs(research): add SCD and MoE workflows to the experiment guide`
  - `9675eb7 feat(moe): add gated classification heads and paired FixMatch ablations`
- 并发 SCD 工作已合入；MoE 核心/启动器在 `9675eb7`，默认头归一在 `c64e8cc`，teacher 采样修复在 `7bfa2e1`，探针/探针测试在 `539a9c7`，冒烟脚本在 `8e2f3de`，文档在 `5a4e56e`/`54ac95f`/`a02331e` 及收尾提交，研究顺序/预算在 `06cff19`。收尾时服务器工作树干净（`git status` 无输出）。
- **默认分类头归一化**（最终集成）：入口 `--head` 默认值与 `build_moe_model` 默认值改为 `single`（`DEFAULT_HEAD='single'`；`tests/test_moe_head.py` 期望默认 `single`、`default_exp` 为 `FixMatchMoE_single_FLARE10_seed2026`，aux 校验用例显式传 `--head adaptive`）。只改变“不指定头时”的默认行为；启动器始终显式传 `--head`，H0/H1..H5 臂定义不变，基线 H0 仍为 `--head single`。
- 训练入口只支持 `--paradigm ema_teacher`；`cps`/`no_ts` 被 `validate_args` 拒绝（其它入口不受影响）。
- **收尾修复（工作树）**：verifier 发现 `MoEStats` 的教师 pending 采样原为 `sample=(slice(None), slice(None), *self.strides)`，只索引了单个 `(2,4,4)` 体素；已改为逐维步长切片 `[slice(None, None, int(s)) for s in strides]`，测试更新（`teacher_voxels == 8*8*8`）；修复后 28 passed。修复前无任何训练运行，**没有实验结果受影响**；冒烟的教师接受率是整批（full-batch）估计、不经过该 hook，数字不受影响。并发的 SCD `HeadStats`（`semi/FixMatchSCD.py`）存在相同的整数索引模式，本次**未改动**（避免触碰 SCD 工作），建议单独修复。

## 2. 新增/相关文件

| 文件 | 状态 | 作用 |
|---|---|---|
| `models/moe_head.py` | 已提交（`9675eb7`；默认头 `c64e8cc`；docstring 随 `5a4e56e` 修正） | `MoEHead`、`unet_3D_wtcls_moe`、`build_moe_model`、门控/辅助损失/诊断/初始化 |
| `semi/FixMatchMoE.py` | 已提交（`9675eb7`；teacher 采样修复 `7bfa2e1`；concat 注释随 `5a4e56e`） | 训练入口、`MoEStats`（含 H0 教师接受率）、自定义 EMA 步、`validate_args` |
| `tests/test_moe_head.py` | 已提交（`9675eb7`；默认测试 `c64e8cc`；teacher 采样断言 `7bfa2e1`） | **19** 个测试函数（见 §3.1） |
| `scripts/run_moe_head_ablation.sh` | 已提交（`9675eb7`） | 配对启动器；报告含 `Select rate`/`FG share` 列与修正后的 `Alpha Max Share` 说明 |
| `scripts/smoke_moe_head.py` | 已提交（`8e2f3de`） | A–F 六组冒烟（不训练） |
| `scripts/analyze_moe_routing.py` | 已提交（`539a9c7`） | 事后路由探针（`routing.json`/`routing.md`/`alpha_maps.npz`/PNG） |
| `tests/test_moe_probe.py` | 已提交（`539a9c7`） | **9** 个探针/区域/相关性/检查点回退测试 |
| `docs/MOE_HEAD_EXPERIMENT_DESIGN.md`、`docs/MOE_HEAD_EXPERIMENT_RECORD.md` | 已提交（`5a4e56e`、`54ac95f`、`a02331e` 与收尾提交） | 设计（预注册）与本记录 |
| `README.md` | 修改中（lead） | 研究列表/工作流入口（本次不改） |
| `docs/research_guide_zh.md` | 已提交/由 lead 维护 | 实验手册 MoE 入口（本次不改） |

本记录涉及但不改动：`utils/semi_runner.py`（共享训练循环 hooks；MoE 入口只依赖既有 `make_model_fn`/`epoch_metrics_fn`/`config_fn` 等 hooks）、`models/model.py`、`semi/FixMatchSCD.py`、`tests/test_scd_head.py` 等 SCD 文件。

## 3. 实际执行的检查与观测结果

### 3.1 单元/集成测试

```bash
cd /home/hongyu/OpenSSSS4MI
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 /home/hongyu/miniconda3/envs/ecai/bin/python \
    -m pytest -q tests/test_moe_head.py tests/test_moe_probe.py
```

- **最终：28 passed in 50.85s**（docs 实测，约 18:13–18:14 UTC；`tests/test_moe_head.py` **19** 个 + `tests/test_moe_probe.py` **9** 个）。服务器当时 19 个 head 测试含 `test_default_classifier_is_one_pointwise_conv`；lead 早先报告的 18 是新增该默认头测试之前的计数，本地镜像当时也仍为 18。
- teacher 采样修复后该次运行包含更新后的断言（`teacher_voxels == 8*8*8`）；lead/verifier 确认修复后 28 passed。
- lead 另行报告：GPU 环境下的 MoE 头测试通过（该次日志 docs 未直接采集；上述 28 passed 为 CPU 实测，含探针）。
- 覆盖：数学/参考实现、初始化并行与 RNG 状态（11 种组合）、初始 logit 方差匹配、门控变体与校验、辅助损失值与梯度（含均匀点零梯度）、诊断/CSV/summary/checkpoint、H0 接受率、端到端（纯臂与辅助 fast 步）、CLI 默认/别名/校验、参数计数、默认分类头（单 `Conv3d`）；探针侧覆盖 6 邻域区域掩码、rank/相关、已知 handset 路由、零假设、随机门控、合成区域划分、检查点 `moe_config` 重建、无 `moe_config` 的 CLI 回退、随机初始化头参数。

### 3.2 启动器检查（docs 于约 18:14 UTC 复核 + launcher/lead 报告）

```bash
cd /home/hongyu/OpenSSSS4MI
bash -n scripts/run_moe_head_ablation.sh                       # BASH_SYNTAX_OK
bash scripts/run_moe_head_ablation.sh --python /home/hongyu/miniconda3/envs/ecai/bin/python \
    --gpus 0 --dry-run                                          # 默认 5 个任务
bash scripts/run_moe_head_ablation.sh --python /home/hongyu/miniconda3/envs/ecai/bin/python \
    --gpus 0 --dry-run --arms H0,H1,H2,H3,H4,H5,H4_K2,H4_K8,H4_T05,H4_T2,H4_GH16,H4_GSAMPLE,H4_GROUPED,H4_UNIT,H4_DIV,H4_BAL,H4_DIVBAL
```

- `bash -n` 通过；默认 dry-run 输出 `Arms x seeds: H0 H1 H2 H3 H4 x 2026 (5 runs)`、5 行 `[DRY-RUN]`（GPU 0）；17 臂 dry-run 输出 17 行 `[DRY-RUN]`。
- H5 的 dry-run 命令行：`... --head adaptive --paradigm ema_teacher --div_weight 0.05 --balance_weight 0.01 --protocol fast --loss_u_weight 1.0 --seed 2026 --device cuda:0 --exp FixMatchMoE_H5_FLARE10_seed2026 --checkpoint_path ./checkpoints/MoE_Head --summary_file ./checkpoints/MoE_Head/summaries/FixMatchMoE_H5_FLARE10_seed2026.json`。
- launcher 队友与 lead 另行验证：全部 17 臂命令能被 `semi/FixMatchMoE.py` 的 parser/`validate_args` 接受；跳过已完成、`--dry-run`、报告生成与 `PARTIAL`/`MISSING` 逻辑用假 summary 跑通；`H5`/`H4_DIV`/`H4_BAL`/`H4_DIVBAL` 在 `--protocol reference` 下被拒绝。
- 报告文字：`Alpha Max Share` 已修正为最大边际均值口径（"largest marginal mean alpha_k over sampled voxels (>= 1/K; not the mean per-voxel max)"）；H0 的 `Select rate`/`FG share` 正常输出、alpha/头间列为 `-`。

### 3.3 冒烟运行

- **快速 dry validation（不作为记录数据来源）**：`CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 python scripts/smoke_moe_head.py --quick --with-data --with-probe --out results/moe_head_smoke_quick`，89.8s；用于完整运行前核对脚本/字段/探针 F 组。
- **完整冒烟（记录数据来源）**：`CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 python scripts/smoke_moe_head.py --with-data --with-probe --out results/moe_head_smoke`；首轮约 150.2s，18:09:50Z 完成；推荐文案修正后重跑，**18:13 UTC** 落盘（数据表不变）。seeds：synthetic `2026–2030`（5）、real `2026–2028`（3）、gate 3、aux/trajectory 2、diversity 3。输出 `results/moe_head_smoke/smoke.json`（**467,607 B**）、`smoke.md`（**32,384 B**）、`smoke_notes.md`、`probe_summary.md` 与 `probes/`（`routing.json`/`routing.md`/`alpha_maps.npz`/PNG 等）。
- 本文件数字取自最终 `results/moe_head_smoke/smoke.md`/`smoke.json`（18:13 UTC）。本地 `C:\Users\16025\PythonProjects\QTrading\moe_smoke_results\` 与服务器 `results/moe_head_smoke/` 内容一致（含 `smoke_notes.md`、`probe_summary.md`、`probes/`）。
- **没有运行任何完整训练（75 epoch）**。冒烟中的短轨迹（D2：30 步、仅分类头、固定特征、无无标签损失）只是局部机制探测，不是训练结果。

## 4. 冒烟结果

### A. 参数量（FLARE10，14 类，16 通道，K=4）

| Arm | `--head` | 额外参数 | Head params | Total params | Head share |
|---|---|---|---:|---:|---:|
| H0 | `single` | — | 238 | 5,884,254 | 0.000040 |
| H1 | `avg` | — | 952 | 5,884,968 | 0.000162 |
| H2 | `concat` | — | 1,750 | 5,885,766 | 0.000297 |
| H3 | `split` | — | 280 | 5,884,296 | 0.000048 |
| H4 | `adaptive` | — | 1,020 | 5,885,036 | 0.000173 |
| H5 | `adaptive` | div 0.05 + balance 0.01（不增加参数） | 1,020 | 5,885,036 | 0.000173 |
| `H1_GROUPED` / `H3_GROUPED` | `avg`/`split`，`grouped` | — | 280 | 5,884,296 | 0.000048 |
| `H2_GROUPED` | `concat`，`grouped` | — | 1,078 | 5,885,094 | 0.000183 |
| `H4_GROUPED` | `adaptive`，`grouped` | — | 348 | 5,884,364 | 0.000059 |
| `H4_K2` | `adaptive` | `--num_heads 2` | 510 | 5,884,526 | 0.000087 |
| `H4_K8` | `adaptive` | `--num_heads 8` | 2,040 | 5,886,056 | 0.000347 |
| `H4_GH16` | `adaptive` | `--gate_hidden 16` | 1,292 | 5,885,308 | 0.000220 |
| `H4_T05`/`H4_T2`/`H4_GSAMPLE`/`H4_UNIT`/`H4_DIV`/`H4_BAL`/`H4_DIVBAL` | `adaptive` | 见臂表 | 1,020 | 5,885,036 | 0.000173 |

- 主臂期望值（`single 238, avg 952, concat 1750, split 280, adaptive 1020, adaptive grouped 348, avg grouped 280, concat grouped 1078`）全部匹配并标记 verified。全模型 5,884,254–5,886,056（约 5.88M）；head share 0.0040%–0.0347%（H4_K8 最大），性能差异不能解释为参数量增加。`H1_UNIT`/`H2_UNIT`/`H3_UNIT`/`H4_UNIT` 与对应 variance 臂参数量相同；`H1_GROUPED_UNIT`/`H2_GROUPED_UNIT`/`H4_GROUPED_UNIT` 亦然。

### B. 初始化 logit 统计（未训练；真实 FLARE10 批次 = `train_l` 第一例，确定性 `[64,128,128]` crop，GT 前景 0.1280；特征捕获校验 max|feature diff| = 0、max|logit diff| = 0）

完整运行（real 3 seeds、synth 5 seeds）均值±标准差：

- **真实批次**：H0 `1.0040 ± 0.0618`（/H0 1.000，mean max conf 0.2435±0.0173，acc@0.95 0.00058±0.00046）；H1/H2/H4/H5 `0.9776 ± 0.0742`（0.974，conf 0.2416±0.0314，acc@0.95 0.00045±0.00025）；H3/H4_GROUPED `1.0149`（1.011）；H4_UNIT `0.4888`（0.487）；H4_K2 `1.0265`（约 1.022）；H4_K8 `1.0123`（约 1.008）。
- **合成 iid 16 通道特征**：H0 `1.4298 ± 0.1017`（conf 0.3604±0.0211，acc@0.95 0.00051±0.00068）；H1/H2/H4/H5 `1.3928 ± 0.0637`（0.974）；H3/H4_GROUPED `1.4306 ± 0.1021`（1.001）。
- 单头 seed 范围：合成 logit std 1.2579–1.5302、acc@0.95 0.00000–0.00171；真实 0.9675–1.0753、acc@0.95 0.00020–0.00109——单头自身的初始尺度随 seed 波动，佐证“方差匹配是分布级期望”。
- 读法：variance 全通道臂 H1/H2/H4/H5 的初始 logit 完全相同（0.974/0.974）；分组臂 H3/H4_GROUPED 接近基线（1.011/1.001）；`unit` 使全通道 avg/adaptive 降至约 1/2（0.487；grouped 约 1/4，推荐表记 0.253），`split` 在两尺度下均保持基线量级。初始 `unit` 臂在 0.95 下接受率更低。
- 初始接受率极低（真实 H0/H1 约 0.0005、合成约 0.0005；`unit` 更低甚至为 0），这是未训练初始化的行为，不是训练后的入选率；方差保持动机正来自此。

### C. 门控初始化扫描（adaptive K=4；真实特征子采样 `[1,16,32,64,64]`；gate seeds 3）

| `gate_init_std` | alpha mean | entropy | max abs dev | gate norm | gate grad norm | main grad norm | gate/main |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0.00 | 0.250×4 | 1.3863 | 0.0000 | 0.0000 | 0.4290 | 0.8784 | 0.4806 |
| 0.01 | 0.248, 0.248, 0.254, 0.250 | 1.3859 | 0.0847 | 0.0865 | 0.4233 | 0.8735 | 0.4790 |
| 0.05 | 0.239, 0.240, 0.272, 0.249 | 1.3763 | 0.4479 | 0.4325 | 0.4870 | 0.9130 | 0.5238 |
| 0.10 | 0.229, 0.229, 0.295, 0.247 | 1.3492 | 0.6765 | 0.8650 | 0.5497 | 0.9713 | 0.5493 |
| 0.35 | 0.199, 0.187, 0.374, 0.241 | 1.1418 | 0.7500 | 3.0275 | 0.3058 | 0.9681 | 0.3226 |

- `gate_init_std=0`：`α ≡ 1/K` **精确均匀**（max|α−1/K| = 0、entropy = ln4 = 1.3863、`gate_w_norm` 0）；门控在 CE+Dice 下仍有**显著非零梯度**（gate grad norm `0.4290 ± 0.1548`，约头梯度的 48%；gate bias grad 0.144；快速单 seed 示例 0.285，量级一致），因为各专家 logits 不同使 `∂L/∂α_k` 不同。→ 选择 `gate_init_std=0`。
- >0 时初始化 `α` 即非均匀：0.01 已偏离（max dev 0.085），0.05/0.1/0.35 的 max dev 0.448/0.677/0.750，0.35 时部分体素接近 one-hot（entropy 1.142、gate norm 3.03）。→ 默认 0，避免 step 0 随机路由。
- `gate_scope=sample`、`gate_temp`、`gate_hidden` 在 `gate_init_std=0` 时初始 `α` 同样均匀（B 表中 H4_T05/T2/GSAMPLE/GH16 与 H4 相同）。

### D. 辅助损失量级与短轨迹（full 运行；`ratio_*` = ‖∇aux‖/‖∇main(CE+Dice)‖，同一分类头参数）

- **均匀初始化**（`gate_init_std=0`）：`L_balance = 0`、`L_entropy = ln4 = 1.3863`，**对门控/专家梯度均为 0**（零梯度标志：`div=False, balance=True, entropy=True`）；`L_div = 0.00441 ± 0.00219`（随机头近似正交），对专家有非零梯度、对门控为 0（`L_div` 不依赖门控）。`div` 权重 0.01/0.05/0.1/0.5：全部参数梯度比 0.0002/0.0008/0.0016/0.0080、experts 0.0002/0.0009/0.0018/0.0091、gate 0（即 0.05 约主损失的 0.08%）。
- **非均匀门控**（`gate_init_std=0.1`，alpha std ≈ 0.055）：`div` 比率同量级（0.05：all 0.0007、experts 0.0009、gate 0）。`balance`：`L_balance = 0.03547 ± 0.04195`；权重 0.01/0.05/0.1/0.5 的 gate 梯度比 0.0046/0.0231/0.0462/0.2310、全部参数 0.0029/0.0143/0.0286/0.1432、**experts 0**（balance 只依赖 alpha/gate/特征，不经专家权重）；0.01 约为 gate 梯度的 0.46%、总头梯度的 0.29%。`entropy`：`L_ent = 1.33965 ± 0.02727`；权重 0.01/0.05/0.1/0.5 的 gate 梯度比 0.0035/0.0175/0.0350/0.1751、全部参数 0.0020/0.0102/0.0205/0.1025、experts 0；0.01 约为 gate 梯度的 0.35%。
- **短轨迹 D2**（**30 步** AdamW lr=0.1、wd=0.001，仅分类头、固定真实特征子采样 32×64×64、无无标签损失；2 seeds）：

| 配置 | main loss | div | balance | alpha entropy | max share | wcos mean | wcos max |
|---|---:|---:|---:|---:|---:|---:|---:|
| `H4_pure` | 0.6897 ± 0.0005 | 0.4350 | 1.1466 | 0.5565 | 0.6590 | 0.6541 | 0.7458 |
| `H5`（div 0.05 + bal 0.01） | 0.6908 ± 0.0026 | 0.1062 | 0.6422 | 0.7795 | 0.5178 | 0.3008 | 0.4214 |
| `div 0.1` | 0.6889 | 0.0265 | 1.0312 | 0.6106 | 0.6296 | 0.1316 | 0.2368 |
| `div 0.5` | 0.6892 | 0.0011 | 0.9387 | 0.6604 | 0.6099 | -0.0269 | 0.0018 |
| `bal 0.05` | 0.6986 | 0.4623 | 0.1893 | 0.9808 | 0.3503 | 0.6743 | 0.7603 |
| `ent 0.01` | 0.6901 | 0.4365 | 1.3346 | 0.4581 | 0.7073 | 0.6553 | 0.7469 |
| `H5 + ent 0.01` | 0.6906 | 0.1062 | 0.7852 | 0.6836 | 0.5635 | 0.3010 | 0.4155 |

初始状态：`L_div=0.0044 ± 0.0022`、wcos≈0、balance=0、entropy=ln4。轨迹：H4 pure 把头拉向对齐（wcos 0.654）、边际失衡（1.147）、路由较尖锐（entropy 0.556），主损失 0.6897；H5 使 wcos 0.301（低 54%）、balance 0.642（低 44%）、entropy 0.780，主损失 0.6908（几乎不变）。`div 0.1/0.5` 更强（wcos 0.132/-0.027）；`bal 0.05` 使 balance 降到 0.189；`ent 0.01` 使 entropy 降到 0.458；`H5+ent` entropy 0.684。

### E. 初始头多样性（iid 特征，K≥2；3 seeds）与梯度可达

- 初始多样性：H1/H2/H4/H5（及 H*_UNIT、H4_T05/T2/GSAMPLE/GH16）：`wcos_mean ≈ -0.003 ± 0.009`、`wcos_max ≈ 0.079 ± 0.016`、logit corr mean ≈ -0.003、argmax 一致率 ≈ 0.071（接近 1/14 随机水平）、logit std 1.442 ± 0.015。H3/H4_GROUPED 等分组臂：`wcos_mean ≈ 0.043 ± 0.028`、`wcos_max ≈ 0.238 ± 0.016`、logit corr ≈ 0.001、agree ≈ 0.065、logit std 0.735 ± 0.022。H4_K2：wcos 0.046；H4_K8：wcos -0.005、max 0.131。随机头初始已“不同”，但这只是初始化，不是分工证据（设计 §4.4）。
- 梯度可达（单次 CE 反传，真实特征；full 运行）：每个专家的权重/偏置、H2 组合器、H4/H4_GROUPED 的门控权重/偏置均有非零梯度；均匀 `alpha` 下全通道各专家梯度范数相同（H4 min expert w grad ≈0.621±0.009、gate w ≈0.817±0.282、gate b ≈0.288±0.134；H4_GROUPED gate w ≈1.020；H2 combiner ≈4.207），没有专家在门控分化前被“饿死”。（快速运行的 0.542/0.183 等为单 seed 旧值，以 full 为准。）

### F. 探针校验（`scripts/analyze_moe_routing.py`，`--with-probe`，5 个 case 全部 `checks all pass`）

| case | gate mode | alpha mean | entropy | max dev | shuffle delta | gate norm | boundary argmax | interior argmax | corr(a0,grad) | corr(a1,mean) | corr(a2,std) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `synth_null_iid` | init/zero | 0.250×4 | 1.3863 | 0.0000 | 0.00000 | 0.0000 | 0 | 0 | — | — | — |
| `synth_known_handset` | handset | 0.266, 0.237, 0.257, 0.240 | 1.1847 | 0.7386 | 0.15091 | 6.0000 | 0 | 1 | 0.405 | 0.628 | 0.378 |
| `synth_random_gate` | random | 0.245, 0.273, 0.240, 0.242 | 1.2125 | 0.6989 | 0.16098 | 2.7852 | 0 | 0 | 0.770 | -0.635 | 0.074 |
| `data_null` | init/zero | 0.250×4 | 1.3863 | 0.0000 | 0.00000 | 0.0000 | 0 | 0 | — | — | — |
| `data_random_gate` | random | 0.333, 0.165, 0.353, 0.149 | 1.1917 | 0.7499 | 0.13276 | 2.7852 | 2 | 2 | -0.194 | 0.049 | 0.125 |

- 零假设（`synth_null_iid`、`data_null`）：`α` 均匀、shuffle delta 0、gate norm 0、头相关 ≈0、边界/内部 argmax 均为 0；探针正确报告“无路由”。
- 已知模式（`synth_known_handset`：椭球 GT + 带纹理亮前景；门控头 0/1/2/3 分别读梯度/局部均值/局部 std/前景掩码）：**边界 `alpha` 均值约 [0.537, 0.004, 0.425, 0.033]，argmax=头 0（梯度）；内部均值约 [0.021, 0.568, 0.035, 0.377]，argmax=头 1（局部均值），头 3（前景）次之；背景 `alpha` 近均匀；头 2（局部 std/纹理）的峰值在边界（3×3×3 局部 std 也对器官边缘响应），不在内部**；`corr(a0,grad)=0.405`、`corr(a1,mean)=0.628`、`corr(a2,std)=0.378`、shuffle 0.15091、gate norm 6.0。相关为**跨 patch 汇总的体素级** Pearson/Spearman（同一 patch 内体素不独立，仅作描述性/方向性证据，不作显著性推断）。
- 随机非零门控（`synth_random_gate`、`data_random_gate`）：shuffle delta 0.13–0.16、gate norm 2.79；`data_random_gate` 的 `alpha` 分布不均匀（0.333/0.165/0.353/0.149），边界与内部 argmax 均为头 2，说明探针能看见输入相关的非零门控。
- 探针在**训练后的检查点**上尚未运行（无完整训练）；`--random`/合成/真实批次上的校验只证明探针有检出能力，不等于训练后存在分工。

## 5. 默认值决策（据 full 冒烟结果；已冻结）

| 参数 | 取值 | 依据（实测） |
|---|---|---|
| `head_scale` | `variance` | 真实批次初始 logit std 相对 H0：H1/H4 variance 0.974、H1/H4 unit 0.487、H3 split 1.011；grouped adaptive variance 1.011 / unit 0.253；合成 H1 0.974、H3 1.001。`unit` 把 avg/adaptive 初始 std 降约 √K（grouped 约 K），初始置信度/接受率更低；`split` 两模式均方差保持 |
| `gate_init_std` | `0.0` | 0 时 `α=1/K` 精确均匀（max dev 0）；均匀点门控 CE+Dice 梯度显著非零（0.429，约头梯度 48%），路由可由主损失学起；0.01 已随机（max dev 0.085），0.05/0.1/0.35 的 max dev 0.448/0.677/0.750 |
| 纯臂 aux | 0 | `H0..H4` 与 `H4_*` 的 div/balance/entropy 全 0；仅 H5/H4_DIV/H4_BAL/H4_DIVBAL 打开 |
| H5 `div_weight` | `0.05` | 初始 L_div 0.0044（随机头近正交），0.05 约主头梯度 0.08%；30 步轨迹 wcos 0.654→0.301、L_div 0.435→0.106、主损失 0.6897→0.6908；0.1/0.5 更强（wcos 0.132/-0.027）但不必要 |
| H5 `balance_weight` | `0.01` | 均匀点 L_balance=0、梯度 0，不干扰初期；gate_init_std=0.1 时约 gate 梯度 0.46%/总头梯度 0.29%；轨迹 balance 1.147→0.642（低 44%）且不影响主损失；0.05 更强（→0.189），作为可选强平衡臂（不在默认臂表） |
| `gate_entropy_weight` | `0.0` | 均匀点梯度为 0；0.01 约 gate 梯度 0.35%，轨迹 entropy 0.556→0.458（更尖锐，max share 0.659→0.707）并可能塌缩；默认关闭，仅作可选机制臂 |

**结论**：启动脚本 H5/H4_DIV/H4_BAL/H4_DIVBAL 的 `0.05`/`0.01` 经 full 冒烟确认，**无需修改**；`gate_entropy_weight` 保持 0；H5 权重正式训练前冻结。

## 6. 代码/文档一致性、修复与注意事项

1. **已修复**：`models/moe_head.py` 模块 docstring 原写“unit 下 split 为 √K”，已由 lead 修正为“full avg/adaptive ~1/√K、grouped ~1/K、split 两模式 factor 1”；`semi/FixMatchMoE.py` 头部 `concat` 初始化为 `(1/√K)[I|..|I]` 的注释也已修正。实现/测试/设计一致（split 两模式均≈基线，H3 比值 0.96–1.01）。
2. **已修复（verifier 发现）**：`MoEStats` 教师 pending 采样原为 `sample=(slice(None), slice(None), *self.strides)`，只索引单个 `(2,4,4)` 体素（与代码注释“strided subsample”不符）；现改为逐维步长切片 `[slice(None,None,int(s)) for s in strides]`（每批约 1/32 体素）；测试断言 `teacher_voxels == 8*8*8`，28 passed。修复前无训练运行，无实验结果受影响；冒烟 B 的接受率是整批估计，不受影响。**SCD `HeadStats`（`semi/FixMatchSCD.py`）存在相同整数索引模式，本次未改**（避免触碰 SCD 工作），建议单独修复并复核 SCD 的教师接受率相关结果。
3. **`MOE_HEAD_IMPLEMENTATION_SPEC.md` §Arms** 仍写 `split` 为 `(1/√K)Σz_k`，与实现/测试/设计（`split` 直接求和、`s=1`）不符；设计以代码为准；建议后续一并修正规格文档（未改既有文件）。
4. **`Alpha Max Share` 口径**：`MoEStats` 定义为最大边际均值 `max_k mean_vox α_k`；启动器报告文字已由 task-7 修正并与之一致；`alpha_share_max/min` = 边际均值×K。
5. **H0 诊断**：H0 也经 `MoEStats` 记录 `select_rate`/`select_fg_share`（CSV 仅 `epoch,select_rate,select_fg_share`；summary `last_select_rate`/`last_select_fg_share`；TB `epoch/select_rate`/`epoch/select_fg_share`）；没有 alpha/头间/aux/gate 指标。H4−H0 的接受率可比较。
6. **H5 与 H4_DIVBAL 同配置**：命令行除 `--exp` 外相同；两者都跑时是同配置重复，不是独立证据，可用于估计该辅助配置的运行间波动（若同 GPU）。
7. **默认 `--head`**：最终集成时由 `adaptive` 归一为 `single`（`c64e8cc`）；启动器显式传 `--head`，实验臂不变；`--head single` 时没有 gate/alpha/head 配置字段（探针在有 `moe_config` 时以 `moe_config` 为准，否则回退 CLI 头参数）。
8. **测试计数**：最终 19（MoE 头，含 `test_default_classifier_is_one_pointwise_conv`）+ 9（探针）= 28 passed（修复后实测 50.85s）。lead 早先的 18 是新增默认头测试前；本地镜像当时 18。最终以服务器同步后重跑为准。
9. **冒烟输出文件**：服务器 `results/moe_head_smoke/` 与本地 `moe_smoke_results/` 均含 `smoke.json`、`smoke.md`、`smoke_notes.md`、`probe_summary.md`、`probes/`（`probes/` 的 `routing.json`/`routing.md`/`alpha_maps.npz`/PNG 是 F 组校验的产物）。
10. **本地镜像**：本地 git 仍停在 `29fd0f1`（未 fast-forward 到服务器 HEAD）；工作树文件已与服务器同步。文档/文件以服务器工作树与当前提交为准。MoE/探针/冒烟/测试和文档均已入库（`7bfa2e1`、`539a9c7`、`8e2f3de`、`5a4e56e`、`a02331e` 与收尾提交）。
11. **探针/冒烟接口补充**：探针还支持 `--handset-std`、`--synthetic-shape`、`--synthetic-seed`、`--base_dir`、`--no-shuffle`、`--no-save-png`；`--source data` 为确定性中心裁剪（smoke B 的真实批次用 SemiOrgan 固定 crop，`np.random.seed(1234)`，GT 前景 0.1280）；检查点 `moe_config` 优先，无 `moe_config` 时回退 CLI 头参数（单头可由 `classifier.weight` 推断）。合成-only 探针分支单测（约 13.1s，标签掩码 shape 修复后）不影响 full 数据运行；快速冒烟目录已删除，记录只使用 final full 运行。
12. **验证节奏（收尾核对后的实际口径）**：FLARE10 `dataset=flare22` → `val_every=1`，验证为 epoch **52..74 共 23 次**（不是 12 次）；`mHD95` 实际只在 **73、74 两次** 计算（`utils/semi_runner.py::_is_last_n_val_epochs` 对 `every=1` 的既有行为；`last_mhd95_*` 取自 74）。`best_mdice_model`/`best_mdice_ema` 是这 23 次上的最大值。设计 §6/§7.1/§10 已按实际修正；这是共享 runner 的既有行为，MoE 入口未改动它。
13. **探针范围/限制（收尾）**：`--head single`/H0 检查点没有专家与门控，探针以明确错误退出；`--gate-mode auto` 只在 `--random` + 合成结构化 + `adaptive` 时启用 handset，非 adaptive 臂退回 `init`（可测头间/区域 logits，但无 `alpha`/路由判定，`passed=False` 属预期）；`gate_scope=sample` 的 patch 内 shuffle 恒为 0（构造性质），探针未实现跨样本置换，应看跨样本 `alpha` std 与训练期 `alpha_std_mean`/跨 seed 证据；`--dataset` 是 `--cli_dataset` 的别名（两种写法均可用）。设计 §12.4 已注明。
14. **续训风险（verifier 指出，代码未改 runner）**：`training_protocol` 不含 `head`/`fusion`/`num_heads`/`expert_prior`/`head_scale`/`gate_*`/aux 权重；`moe_config` 写入检查点但续训时未校验。同形状配置变更（如 `div_weight 0.05→0.2`、`gate_temp`、`gate_scope`）若复用同一 `--exp` 会静默续训。任何配置变更必须换新 `--exp`；中断续训只用于配置完全相同的运行（设计 §10 已写明）。启动器以 arm 名生成不同 `--exp`，正常流程不受影响。

## 7. 未运行项、计划命令与开放项

**未运行**：FLARE10 75 epoch 完整训练（任何臂）；训练后检查点上的探针；真实 checkpoint 的路由/接受率分析；重复运行噪声底（H0/H4 重复或同 GPU 下 H5 vs H4_DIVBAL）；`reference` 协议的纯臂核对；阈值扫描（本研究不做）；`Synapse`/`AMOS` 数据集；`gate_norm=l2`、`gate_init_std>0`、`gate_entropy_weight>0` 等未入默认臂表变体；逐 case 分析。

**计划命令**（设计 §12.3；尚未运行）：

```bash
cd /home/hongyu/OpenSSSS4MI
export PY=/home/hongyu/miniconda3/envs/ecai/bin/python

# 阶段 1：seed 2026，默认主臂 H0..H4
bash scripts/run_moe_head_ablation.sh --python "$PY" --arms H0,H1,H2,H3,H4 --seeds 2026

# 阶段 2：seed 2026，H5 + 全部消融
bash scripts/run_moe_head_ablation.sh --python "$PY" --seeds 2026 \
    --arms H5,H4_K2,H4_K8,H4_T05,H4_T2,H4_GH16,H4_GSAMPLE,H4_GROUPED,H4_UNIT,H4_DIV,H4_BAL,H4_DIVBAL

# 阶段 3：核心臂扩到三个 seed（2026 已完成自动跳过）
bash scripts/run_moe_head_ablation.sh --python "$PY" --seeds 2026,1024,2027 --arms H0,H1,H2,H3,H4,H5
bash scripts/run_moe_head_ablation.sh --python "$PY" --seeds 2026,1024,2027 --arms H4_DIV,H4_BAL,H4_DIVBAL,H4_GROUPED,H4_UNIT
```

**开放项 / 待办**：

- [ ] 完整训练（阶段 1–3），按设计 §9 判定；未运行前不报任何性能结论。
- [ ] 训练后检查点探针：`scripts/analyze_moe_routing.py --checkpoint <run>/latest.pth --split val --limit <N> --out <dir>`；`ep*_m*_ema*.pth` 需显式给头参数。
- [ ] 单独修复 SCD `HeadStats` 的教师采样整数索引模式（本次未改，避免触碰 SCD 工作）并复核其接受率数值。
- [ ] 采集一次本研究重复波动（`H0` 或 `H4` 在 seed 2026 的重复，或同 GPU 下 `H5` vs `H4_DIVBAL`）。
- [ ] 最终同步后复核测试（28 passed）与 `.pth` 中 `moe_config`/`head` 字段。

## 8. 变更记录

| 日期/时间（UTC） | 变更 | 说明 |
|---|---|---|
| 2026-12-15 约 17:00–18:00 | MoE 核心/入口/测试/启动器完成并提交（`9675eb7`）；教师接受率诊断加入 `MoEStats`；H0 也记录接受率 | 早期 H0 无接受率；后改为所有臂均记录 |
| 2026-12-15 约 18:00 | 启动器报告 `Alpha Max Share` 说明修正为边际均值口径；H5 `0.05/0.01` 维持 | 与 `MoEStats` 一致 |
| 2026-12-15 18:05–18:06 | 快速冒烟 dry validation（89.8s，`--quick`，synthetic 2/real 1 seeds） | 仅用于脚本核对，不作记录数据来源 |
| 2026-12-15 18:07–18:09:50 | 完整冒烟首轮（150.2s；synthetic 5/real 3/gate 3/aux 2/diversity 3 seeds），F 组 5 case 全通过 | 数据表来源 |
| 2026-12-15 18:08 | 默认分类头归一：入口 `--head` 默认 `single`、`build_moe_model` 默认 `single`、`DEFAULT_HEAD='single'`；测试新增默认单 `Conv3d` 检查（`c64e8cc`） | 仅默认行为；臂定义不变；设计已更新 |
| 2026-12-15 约 18:10–18:13 | 完整冒烟重跑（仅统一推荐文案；数据表不变；18:13 落盘 467,607 B / 32,384 B） | 最终记录数字来源 |
| 2026-12-15 约 18:12–18:14 | verifier 发现 `MoEStats` 教师 pending 采样只索引单个体素；改为逐维步长切片；测试断言 `teacher_voxels=8*8*8`；**28 passed** | 无训练运行，无结果受影响；SCD `HeadStats` 同模式未改 |
| 2026-12-15 约 18:13–18:14 | docs 实测 `tests/test_moe_head.py tests/test_moe_probe.py`：**28 passed in 50.85s**；复核 `bash -n` 与 `--dry-run`（默认 5 任务、17 臂 17 任务、H5 权重 0.05/0.01） | 见 §3.1/§3.2 |
| 2026-12-15 约 18:14 | lead 修正 `models/moe_head.py` 模块 docstring（unit/split 尺度）与 `semi/FixMatchMoE.py` 的 concat 初始化注释 | 与实现/设计对齐 |
| 2026-12-15 约 18:14–18:16 | 收尾提交入库：`7bfa2e1`（teacher 采样）、`539a9c7`（探针脚本+探针测试）、`8e2f3de`（冒烟脚本）、`5a4e56e`（文档初版/README/docstring）、`06cff19`（研究顺序与预算）；本地 `moe_smoke_results/` 副本到达 | 与本文档记录一致 |
| 2026-12-15 约 18:15–18:20 | 按 lead/verifier 反馈修订文档：13 个前景类（`nclass−1`）；相关改为跨 patch 汇总的体素级（描述性、不作显著性推断）；handset 映射（边界头 0、内部头 1、边界纹理头 2）；D2 30 步与 full 数字；teacher 采样修复记录；`moe_smoke_results` 状态；commit 状态；重同步到服务器 `docs/` | 完整训练未运行；设计预注册语义不变 |
| 2026-12-15 约 18:20–18:30 | 收尾核对（verifier 终审）：设计验证节奏改为 23 次验证（52..74）、HD95 73/74 两次；探针命令 `--cli_dataset`（并支持 `--dataset` 别名）；探针 `--head single` 明确报错、非 adaptive 自动退回 `init`；记录更新 commit/`smoke_notes` 状态、探针限制、续训风险；提交 `a02331e` + 收尾提交 | 无训练运行；代码行为不变（除探针边界处理与 `--dataset` 别名） |

（后续变更按设计 §11 追加：日期、原配置、原因、影响的对比与结论；已有运行不删除、不覆盖。收尾提交完成后应在 §1/§2 补记 docs 修订的 commit 号。）
