# MoE 分类头实验记录：环境、检查、冒烟与默认值

[返回 README](../README.md) · [实验手册](research_guide_zh.md) · [实验设计](MOE_HEAD_EXPERIMENT_DESIGN.md) · [训练入口](../semi/FixMatchMoE.py) · [启动脚本](../scripts/run_moe_head_ablation.sh)

状态：实现、单元/探针测试、启动器检查与冒烟测试已完成；**未进行任何完整训练**（FLARE10 75 epoch 训练未运行），因此本文件没有训练结果。运行日期：2026-12-15/16（UTC 与北京时间混用处均标注）；冒烟数据生成于 2026-12-15T18:09:50Z 的完整冒烟运行，随后为统一推荐文案重跑（数据表不变）。本文件记录实际执行过的命令、观测到的数字与仍未完成的事项。

## 1. 环境与仓库状态

- 服务器：`10.20.49.124`，源仓库 `/home/hongyu/OpenSSSS4MI`（git）。本地镜像 `C:\Users\16025\PythonProjects\QTrading\OpenSSSS4MI` 在写记录时仍停在 `29fd0f1`，未 fast-forward；文档先按服务器工作树与本地同步文件核对，服务器为准。
- 解释器：`/home/hongyu/miniconda3/envs/ecai/bin/python`；Python 3.10.19，torch `2.10.0+cu128`，CUDA 12.8，8×RTX 4090（记录时 GPU 0–3 空闲、4–7 被其他任务占用）。
- 数据：FLARE10（`configs/flare/flare10.yaml`）：`nclass=14`、75 epoch、batch 4、lr 0.1、`conf_thresh=0.95`、crop `64×128×128`、`labelnum=10`；数据目录别名 `data/FLARE22-320`。
- 写记录时的服务器提交（`git log --oneline`）：
  - `9d1235d docs(research): refresh the ten-page atlas and add an offline viewer`（HEAD）
  - `87ee265 docs(scd): record early scale probe results and explain head selection`
  - `c64e8cc fix(models): keep the single Conv3d classifier unless a head is explicitly selected`
  - `cf7ffd8 docs(research): add SCD and MoE workflows to the experiment guide`
  - `9675eb7 feat(moe): add gated classification heads and paired FixMatch ablations`
  - 更早：`1219103`（依赖拆分）。
- 并发 SCD 工作已随上述提交合入；MoE 核心与启动器在 `9675eb7`。写记录时服务器 `git status` 显示未跟踪：`scripts/smoke_moe_head.py`、`scripts/analyze_moe_routing.py`、`tests/test_moe_probe.py`，以及修改中的 `README.md`。
- **默认分类头归一化**（最终集成时）：入口 `--head` 默认值与 `build_moe_model` 默认值改为 `single`（`DEFAULT_HEAD='single'`；`tests/test_moe_head.py::test_parser_defaults_aliases_and_validation` 期望默认 `single`、`default_exp` 为 `FixMatchMoE_single_FLARE10_seed2026`，aux 校验用例显式传 `--head adaptive`）。这只改变"不指定头时"的默认行为；启动器始终显式传 `--head`，H0/H1..H5 臂定义不变，基线 H0 仍为 `--head single`（与 FixMatch 一致）。设计文档 §1/§3 已按此更新。
- 训练入口只支持 `--paradigm ema_teacher`；`cps`/`no_ts` 被 `validate_args` 拒绝（SCD 头入口等其它入口不受影响）。

## 2. 新增/相关文件

| 文件 | 状态 | 作用 |
|---|---|---|
| `models/moe_head.py` | 已提交（`9675eb7`；默认头随 `c64e8cc` 归一为 `single`） | `MoEHead`、`unet_3D_wtcls_moe`、`build_moe_model`、门控/辅助损失/诊断/初始化 |
| `semi/FixMatchMoE.py` | 已提交（`9675eb7`） | 训练入口、`MoEStats`（含 H0 教师接受率）、自定义 EMA 步、`validate_args` |
| `tests/test_moe_head.py` | 已提交（`9675eb7`；默认相关测试随 `c64e8cc`） | 18→19 个测试函数（见 §3 计数说明） |
| `scripts/run_moe_head_ablation.sh` | 已提交（`9675eb7`） | 配对启动器；报告含 `Select rate`/`FG share` 列与修正后的 `Alpha Max Share` 说明 |
| `scripts/smoke_moe_head.py` | 写记录时未跟踪 | A–F 六组冒烟（不训练） |
| `scripts/analyze_moe_routing.py` | 写记录时未跟踪 | 事后路由探针（`routing.json`/`routing.md`/`alpha_maps.npz`/PNG） |
| `tests/test_moe_probe.py` | 写记录时未跟踪 | 9 个探针/区域/相关性/检查点回退测试 |
| `docs/MOE_HEAD_EXPERIMENT_DESIGN.md`、`docs/MOE_HEAD_EXPERIMENT_RECORD.md` | 本次新增 | 设计（预注册）与本记录 |
| `README.md` | 修改中（lead） | 研究列表/工作流入口（不在本文档改动范围） |
| `docs/research_guide_zh.md` | 已提交/由 lead 维护 | 实验手册 MoE 入口（不在本文档改动范围） |

本记录涉及但不改动：`utils/semi_runner.py`（共享训练循环 hooks 由并发 SCD/集成工作提交；MoE 入口只依赖既有 `make_model_fn`/`epoch_metrics_fn`/`config_fn` 等 hooks）、`models/model.py` 等 SCD 文件。

## 3. 实际执行的检查与观测结果

### 3.1 单元/集成测试

```bash
cd /home/hongyu/OpenSSSS4MI
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 /home/hongyu/miniconda3/envs/ecai/bin/python \
    -m pytest -q tests/test_moe_head.py tests/test_moe_probe.py
```

- docs 在 2026-12-15 约 18:17 UTC 实测：**28 passed in 50.85s**。当时服务器 `tests/test_moe_head.py` 有 19 个测试函数（含新增的 `test_default_classifier_is_one_pointwise_conv`），`tests/test_moe_probe.py` 有 9 个。
- 计数说明：lead 早先报告 **18 passed**（`tests/test_moe_head.py`）与 **9 passed**（探针）；docs 实测时服务器已多一个默认分类头测试（19 个），故两文件合计 28。本地镜像当时仍为 18 个 head 测试（未同步）。最终提交后以服务器重跑为准；本文不把 18/19 的差异当作结论，只记录观测。
- lead 报告：GPU 环境下的 MoE 头测试 18 passed（写记录时未取得该次日志；docs 的实测为 CPU 28 passed 含探针）。
- 覆盖内容：数学/参考实现、初始化并行与 RNG 状态（11 种组合）、初始 logit 方差匹配、门控变体与校验、辅助损失值与梯度（含均匀点零梯度）、诊断/CSV/summary/checkpoint、H0 接受率、自动端到端（纯臂与辅助 fast 步）、CLI 默认/别名/校验、参数计数、默认分类头（单 `Conv3d`）；探针侧覆盖 6 邻域区域掩码、rank/相关、已知 handset 路由、零假设、随机门控、合成区域划分、检查点 `moe_config` 重建、无 `moe_config` 的 CLI 回退、随机初始化头参数。

### 3.2 启动器检查（docs 于约 18:25 UTC 复核 + launcher/lead 报告）

```bash
cd /home/hongyu/OpenSSSS4MI
bash -n scripts/run_moe_head_ablation.sh                       # BASH_SYNTAX_OK
bash scripts/run_moe_head_ablation.sh --python /home/hongyu/miniconda3/envs/ecai/bin/python \
    --gpus 0 --dry-run                                          # 默认 5 个任务
bash scripts/run_moe_head_ablation.sh --python /home/hongyu/miniconda3/envs/ecai/bin/python \
    --gpus 0 --dry-run --arms H0,H1,H2,H3,H4,H5,H4_K2,H4_K8,H4_T05,H4_T2,H4_GH16,H4_GSAMPLE,H4_GROUPED,H4_UNIT,H4_DIV,H4_BAL,H4_DIVBAL
```

- `bash -n` 通过；默认 dry-run 输出 `Arms x seeds: H0 H1 H2 H3 H4 x 2026 (5 runs)`，5 行 `[DRY-RUN]`（GPU 0）；17 臂 dry-run 输出 17 行 `[DRY-RUN]`。
- H5 的命令行（dry-run 实际输出）：`... --head adaptive --paradigm ema_teacher --div_weight 0.05 --balance_weight 0.01 --protocol fast --loss_u_weight 1.0 --seed 2026 --device cuda:0 --exp FixMatchMoE_H5_FLARE10_seed2026 --checkpoint_path ./checkpoints/MoE_Head --summary_file ./checkpoints/MoE_Head/summaries/FixMatchMoE_H5_FLARE10_seed2026.json`；H5 权重为 `0.05`/`0.01`。
- launcher 队友与 lead 另行验证：全部 17 臂命令能被 `semi/FixMatchMoE.py` 的 parser/`validate_args` 接受；跳过已完成、`--dry-run`、报告生成与 `PARTIAL`/`MISSING` 逻辑用假 summary 跑通；`H5`/`H4_DIV`/`H4_BAL`/`H4_DIVBAL` 在 `--protocol reference` 下被拒绝。
- 启动器报告文字：`Alpha Max Share` 已按 `MoEStats` 定义修正为"largest marginal mean alpha_k over sampled voxels (>= 1/K; not the mean per-voxel max)"；H0 的 `Select rate`/`FG share` 正常输出、alpha/头间列为 `-`。

### 3.3 冒烟运行

- **快速 dry validation（不作为记录数据来源）**：`CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 python scripts/smoke_moe_head.py --quick --with-data --with-probe --out results/moe_head_smoke_quick`，89.8s；输出 `smoke.json`/`smoke.md` 与 `probes/`。用于在完整运行前核对脚本、字段与探针 F 组。
- **完整冒烟（记录数据来源）**：`CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 python scripts/smoke_moe_head.py --with-data --with-probe --out results/moe_head_smoke`，约 150.2s，完成于 2026-12-15T18:09:50Z；seeds：synthetic `2026–2030`（5）、real `2026–2028`（3）、gate 3、aux/trajectory 2、diversity 3。输出 `results/moe_head_smoke/smoke.json`（约 461 KB）、`smoke.md`（约 30.8 KB）与 `probes/`（`routing.json`/`routing.md`/`alpha_maps.npz`/PNG 等；无 `smoke_notes.md`）。
- 写记录时，probe-smoke 正在重跑完整冒烟（仅修正推荐文案；数据表不变），并准备把结果复制到本地 `C:\Users\16025\PythonProjects\QTrading\moe_smoke_results\` 与服务器 `results/moe_head_smoke/`；本文件数字取自 lead 转发的完整运行结果与 `smoke.json` 对应字段，若重跑后某项有差异以 `results/moe_head_smoke/smoke.md` 为准。
- 没有运行任何完整训练（75 epoch）。冒烟中的短轨迹（D2，15 步、仅分类头、固定特征、无无标签损失）只是局部机制探测，不是训练结果。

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

- 主臂期望值（`single 238, avg 952, concat 1750, split 280, adaptive 1020, adaptive grouped 348, avg grouped 280, concat grouped 1078`）全部匹配并标记 verified；所有臂的 head/total 参数与公式一致。全模型 5,884,254–5,886,056（约 5.88M）；head share 0.0040%–0.0347%（H4_K8 最大），因此性能差异不能解释为参数量增加。`H1_UNIT`/`H2_UNIT`/`H3_UNIT`/`H4_UNIT` 与对应 variance 臂参数量相同；`H1_GROUPED_UNIT`/`H2_GROUPED_UNIT`/`H4_GROUPED_UNIT` 亦然。

### B. 初始化 logit 统计（未训练；真实 FLARE10 批次 = `train_l` 第一例，确定性 `[64,128,128]` crop，GT 前景 0.1280；特征捕获校验 max|feature diff| = 0、max|logit diff| = 0）

完整运行（real 3 seeds、synth 5 seeds）的关键数值：

- **真实批次**：H0 logit std `1.0040 ± 0.0618`；H1/H2/H4 `0.9776 ± 0.0742`（/H0 = 0.974）；H3/H4_GROUPED `1.0149`（1.011）；H4_UNIT `0.4888`（0.487）；H4_K2 `1.0265`（约 1.022）；H4_K8 `1.0123`（约 1.008）。
- **合成 iid 16 通道特征**：H0 `1.4298`；H1/H2/H4 `1.3928`（0.974）；H3/H4_GROUPED `1.4306`（1.001）。
- 读法：variance 尺度的全通道臂（H1/H2/H4）与基线在平均意义上接近（真实批次 0.974、合成 0.974）；分组臂（H3/H4_GROUPED）也接近（1.011/1.001）；`unit` 把全通道 avg/adaptive 的初始 logit std 降到约 1/2（0.487），grouped unit 约 1/4（快速运行示例 0.240），`split` 在两尺度下均保持基线量级（0.962–1.011）。H1/H2/H4 与 H3/H4_GROUPED 的数值分别相同，符合 §3.2/§3.3 的构造。
- 初始置信度/接受率：未训练头在 0.95 阈值下接受率极低（快速运行单 seed 示例：真实批次 H0 acc@0.95 = 0.0011、H1/H4 = 0.0007、H4_UNIT = 0、H3 = 0.0005；合成特征约 0.0002–0.0008），`unit` 臂更低。这是初始化行为，不是训练后的入选率；设计中的方差保持动机正来自此。

### C. 门控初始化扫描（adaptive K=4；真实特征子采样 `[1,16,32,64,64]`）

完整运行（gate seeds 3）结论：

- `gate_init_std=0`：`α ≡ 1/K` **精确均匀**（max|α−1/K| = 0、entropy = ln4 = 1.3863、`alpha_std_mean` 0、`gate_w_norm` 0）；此时门控在 CE+Dice 下仍有**非零梯度**（gate grad norm ≈ 0.28；快速单 seed 示例 gate/main grad ≈ 0.35），因为各专家 logits 不同使 `∂L/∂α_k` 不同。→ 选择 `gate_init_std=0`。
- `gate_init_std>0`（0.01/0.05/0.1/0.35）：初始化时 `α` 即非均匀，entropy 随 std 下降、max|α−1/K| 上升；0.35 时部分体素接近 one-hot（快速单 seed：entropy 1.185、max dev 0.75、gate norm 3.02；0.05/0.1 时 entropy 1.379/1.359、max dev 0.42/0.67）。→ 默认 0，避免在 step 0 引入随机路由。
- `gate_scope=sample`、`gate_temp`、`gate_hidden` 在 `gate_init_std=0` 时初始 `α` 也为均匀（快速运行 B 表中 H4_T05/T2/GSAMPLE/GH16 与 H4 相同）。

### D. 辅助损失量级与短轨迹

- **均匀初始化**（`gate_init_std=0`）：`L_balance = 0` 且对门控/专家梯度为 **0**；`L_entropy = ln4 = 1.3863` 且对门控/专家梯度为 **0**；`L_div ≈ 0.00595`（随机头），对专家有非零梯度，对门控无梯度（`L_div` 不依赖门控）。`div` 权重 0.01/0.05/0.1/0.5 对主损失的梯度比（全部参数）约 0.0002/0.0010/0.0019/0.0097（即 0.05 约 0.1%）。
- **非均匀门控**（`gate_init_std=0.1`，alpha std ≈ 0.06）：`balance` 权重 0.01/0.05/0.1/0.5 对 experts 的梯度比约 0.0032/0.016/0.032/0.160，对 gate 为 0（均衡项对 alpha 的梯度被 softmax 的零和约束消掉，只经特征/专家侧回传？实测 gate 侧为 0）；`entropy` 权重 0.01/0.05/0.1/0.5 对 experts 约 0.0033/0.0167/0.0335/0.167，对 gate 为 0；`div` 的比率与 `gate_init_std=0` 时基本相同（其梯度只走专家）。
- **短轨迹**（D2：15 步 AdamW lr=0.1，仅分类头、固定真实特征批次、无无标签损失；完整运行 2 seeds）：

| 配置 | main loss | aux loss | div | balance | alpha entropy | max share | wcos mean | wcos max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `H4_pure` | 0.6897 | 0 | — | 1.1466 | 0.5565 | — | 0.6541 | — |
| `H5`（div 0.05 + bal 0.01） | 0.6908 | — | — | 0.6422 | 0.7795 | — | 0.3008 | — |
| `div 0.1` | — | — | — | — | — | — | 0.1316 | — |
| `div 0.5` | — | — | — | — | — | — | -0.0269 | — |
| `bal 0.05` | — | — | — | 0.1893 | — | — | — | — |
| `ent 0.01` | — | — | — | — | 0.4581 | — | — | — |
| `H5 + ent 0.01` | — | — | — | — | 0.6836 | — | — | — |

（`—` 表示本记录未取该列；完整表见 `results/moe_head_smoke/smoke.md` 的 D2 节。初始状态：div ≈0.005、wcos ≈0、balance 0、entropy = ln4。轨迹显示 H5 使 wcos 从 0.65 降到 0.30、balance 从 1.15 降到 0.64，主损失几乎不变；div 0.1/0.5 使头更正交；bal 0.05 使边际接近均衡；ent 0.01 使路由更尖锐。）

### E. 初始头多样性与梯度可达

- 随机初始化（iid 特征）：H1/H2/H4/H5 的 `wcos_mean ≈ -0.006`、`wcos_max ≈ 0.07–0.12`、logit corr ≈ -0.006、argmax 一致率 ≈ 0.07（接近 1/14 随机水平）；H3/H4_GROUPED 略高（wcos mean ≈ 0.024、max ≈ 0.24、logit corr ≈ 0.000、agree ≈ 0.06）；H4_K2 wcos ≈ 0.073；H4_K8 wcos ≈ -0.008。随机头初始已经"不同"，但这只是初始化，不是分工证据（设计 §4.4）。
- 梯度可达（单次 CE 反传，真实特征）：每个专家的权重与偏置、H2 的组合器、H4/H4_GROUPED 的门控权重与偏置均有非零梯度；均匀 `alpha` 下全通道各专家梯度范数相同（H4 gate w grad ≈ 0.542、b ≈ 0.183；H4_GROUPED gate ≈ 0.862/0.263；H2 combiner ≈ 3.92），没有专家在门控分化前被"饿死"。

### F. 探针校验（`scripts/analyze_moe_routing.py`，`--with-probe`，5 个 case 全部 `checks all pass`）

| case | gate mode | alpha mean | entropy | max dev | shuffle delta | gate norm | boundary argmax | corr(a0,grad) | corr(a1,mean) | corr(a2,std) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `synth_null_iid` | init/zero | 0.250×4 | 1.3863 | 0.0000 | 0.00000 | 0.0000 | 0 | — | — | — |
| `synth_known_handset` | handset | 0.266, 0.237, 0.257, 0.240 | 1.1847 | 0.7386 | 0.15091 | 6.0000 | 0（内部 argmax = 头 1，局部均值；头 3 次之） | 0.405 | 0.628 | 0.378 |
| `synth_random_gate` | random | 0.245, 0.273, 0.240, 0.242 | 1.2125 | 0.6989 | 0.16098 | 2.7852 | 0 | — | — | — |
| `data_null` | init/zero | 0.250×4 | 1.3863 | 0.0000 | 0.00000 | 0.0000 | 0 | — | — | — |
| `data_random_gate` | random | 0.333, 0.165, 0.353, 0.149 | 1.1917 | 0.7499 | 0.13276 | 2.7852 | 2 | — | — | — |

- 零假设（`synth_null_iid`、`data_null`）：`α` 均匀、shuffle delta 0、gate norm 0、头相关 ≈0，探针正确报告"无路由"。
- 已知模式（`synth_known_handset`：椭球 GT + 带纹理亮前景；门控头 0/1/2/3 分别读梯度/局部均值/局部 std/前景）：`synth` 上边界处 argmax 为头 0（梯度），内部 argmax 为头 1（局部均值；头 3 次之），`corr(a0,grad)=0.405`、`corr(a1,mean)=0.628`、`corr(a2,std)=0.378`，shuffle 0.15091、gate norm 6.0 → 探针能恢复已知的边界/上下文/纹理结构。
- 随机非零门控（`synth_random_gate`、`data_random_gate`）：shuffle delta 0.13–0.16、gate norm 2.79、真实数据上边界 argmax 由头 2 变头 2 等，说明探针能看见输入相关的非零门控；`data_random_gate` 的 `alpha` 分布不均匀（0.333/0.165/0.353/0.149）。
- 探针在**训练后的检查点**上尚未运行（无完整训练）；`--random`/合成/真实批次上的校验只证明探针有检出能力，不等于训练后存在分工。

### 冒烟给出的默认值建议（lead/probe-smoke 汇总）

`head_scale=variance`；`gate_init_std=0.0`；纯臂三项 aux 权重 0；**H5 = adaptive + `div_weight=0.05` + `balance_weight=0.01` + `gate_entropy_weight=0.0`**；`H5 == H4_DIVBAL`；`gate_entropy_weight` 默认 0（仅作为可选机制臂，通过 `-- EXTRA_ARGS` 开启）。

## 5. 默认值决策（据冒烟结果）

| 参数 | 取值 | 依据（实测） |
|---|---|---|
| `head_scale` | `variance` | variance 臂初始 logit std 贴近单头基线（真实 0.974、合成 0.974；分组 1.011/1.001）；`unit` 把全通道 avg/adaptive 降到约 0.49（grouped 约 0.24），初始置信度/接受率更低；`split` 在两模式下均保持基线量级 |
| `gate_init_std` | `0.0` | 0 时 `α=1/K` 精确均匀且门控在 CE+Dice 下梯度非零（≈0.28），路由可由主损失学起；>0 在 step 0 即随机路由（0.35 时部分体素接近 one-hot），破坏"初始函数=固定平均"的对照 |
| 纯臂 aux | 0 | `H0..H4` 与 `H4_*` 的 `div/balance/entropy` 全 0；只有 `H5`/`H4_DIV`/`H4_BAL`/`H4_DIVBAL` 打开 |
| H5 `div_weight` | `0.05` | 初始 `L_div≈0.006`，对主损失梯度约 0.1%（弱正则）；轨迹中已显著降低 wcos（0.65→0.30），主损失基本不变；0.1/0.5 更强（wcos 0.13/-0.03）但不必要 |
| H5 `balance_weight` | `0.01` | 均匀初始点 `L_balance=0` 且梯度为 0，不会干扰初期；非均匀点约 0.3% 主梯度（experts），轨迹使 balance 1.15→0.64；0.05 更强（→0.19），作为可选强平衡臂（不在默认臂表中） |
| `gate_entropy_weight` | `0.0` | 均匀点梯度为 0；一旦门控移动，0.01 已明显尖锐化（entropy 0.56→0.46 单 seed 轨迹）并可能塌缩；默认关闭，仅作可选机制臂 |

**结论：**启动脚本 H5/H4_DIV/H4_BAL/H4_DIVBAL 的 `0.05`/`0.01` 权重经冒烟确认，**无需修改**；`gate_entropy_weight` 保持 0。H5 权重在正式训练前冻结，后续若改即按新实验名处理。

## 6. 代码/文档不一致与注意事项

1. **`models/moe_head.py` 模块 docstring 第 19–21 行**写"unit 下 avg/adaptive 为基线的 `1/√K`、split 为 `√K`"；与实现/测试不符：`split` 的 `head_scale` 无影响，两种模式下初始 logit 方差都≈基线（冒烟：split/H3 比值 0.96–1.01），`full` 的 unit avg/adaptive 为 `1/√K`（0.49），`grouped` 的 unit avg/adaptive 为 `1/K`（0.24）。设计文档按实现/实测描述；建议后续修正 docstring（本次不改既有文件）。
2. **`MOE_HEAD_IMPLEMENTATION_SPEC.md` §Arms** 写 `split` 为 `(1/√K)Σz_k`、`expert_prior` 节又写 `split = 1`；实现与测试采用后者（`split` 直接求和，`s=1`）。设计文档以代码为准。
3. **`semi/FixMatchMoE.py` 头部注释**写 `concat` 的 `C` "initialised as mean"；实现为 `variance` 下 `full (1/√K)[I|…|I]`、`grouped [I|…|I]`、`unit (1/K)[I|…|I]`（`split` 直接求和）；属注释近似，非行为差异。
4. **`Alpha Max Share` 口径**：`MoEStats` 定义为最大边际均值 `max_k mean_vox α_k`；启动器报告文字已由 task-7 修正并与之一致（不再使用"逐体素最大值的均值"）。`alpha_share_max/min` = 边际均值×K。
5. **H0 诊断**：H0 也经 `MoEStats` 记录 `select_rate`/`select_fg_share`（CSV 仅 `epoch,select_rate,select_fg_share`；summary `last_select_rate`/`last_select_fg_share`；TB `epoch/select_rate`/`epoch/select_fg_share`）；没有 alpha/头间/aux/gate 指标。H4−H0 的接受率可比较。
6. **H5 与 H4_DIVBAL 同配置**：命令行除 `--exp` 外相同；两者都跑时是同配置重复，不是独立证据，可用于估计该辅助配置的运行间波动（若同 GPU）。
7. **默认 `--head`**：最终集成时由 `adaptive` 归一为 `single`（见 §1）；启动器显式传 `--head`，实验臂不变；`--head single` 时没有 gate/alpha/head 配置字段（探针在有 `moe_config` 时以 `moe_config` 为准，否则回退到 CLI 头参数）。
8. **测试计数**：lead 报告 18（MoE 头）+ 9（探针）通过；docs 在 18:17 UTC 实测 28 passed（服务器当时 19 个 head 测试含默认头测试 + 9 个探针测试）；本地镜像当时为 18 个。合并/同步后以服务器重跑为准。
9. **冒烟输出文件**：`smoke.json`、`smoke.md`、`probes/`（无 `smoke_notes.md`；设计 §12.1 已按此写）。`moe_smoke_results/` 本地副本在写记录时尚未到达，lead/probe-smoke 随后复制。
10. **本地镜像滞后**：本地 git 仍在 `29fd0f1`，服务器已到 `9d1235d`；文档/文件以服务器工作树与当前提交为准。probe-smoke 的 smoke/probe 脚本与 `tests/test_moe_probe.py` 在写记录时未跟踪（服务器 `git status`），后续需提交。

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
- [ ] H5/辅助权重已冻结为 `0.05`/`0.01`；若 verifier 要求不同，需先记录变更再跑。
- [ ] 提交 `scripts/smoke_moe_head.py`、`scripts/analyze_moe_routing.py`、`tests/test_moe_probe.py`；同步本地镜像到服务器 HEAD；提交 `docs/MOE_HEAD_*`。
- [ ] 修正 `models/moe_head.py` 模块 docstring 的 `split`/`grouped unit` 初始尺度说明（与实现对齐）；修正 `MOE_HEAD_IMPLEMENTATION_SPEC.md` 的 `split` 公式。
- [ ] 把 `results/moe_head_smoke/` 复制到 `moe_smoke_results/` 并在本记录/设计引用最终 `smoke.md`（如与上述数字有差异以最终文件为准）。
- [ ] 采集一次本研究的重复波动（`H0` 或 `H4` 在 seed 2026 的重复，或同 GPU 下 `H5` vs `H4_DIVBAL`）。
- [ ] 测试计数与默认头归一化后的最终测试在同步后复核。

## 8. 变更记录

| 日期/时间（UTC） | 变更 | 说明 |
|---|---|---|
| 2026-12-15 约 17:00–18:00 | MoE 核心/入口/测试/启动器完成并提交（`9675eb7`）；教师接受率诊断加入 `MoEStats`；H0 也记录接受率 | 早期版本 H0 无接受率；后改为所有臂均记录 |
| 2026-12-15 约 18:00 | 启动器报告 `Alpha Max Share` 说明修正为边际均值口径；H5 `0.05/0.01` 维持 | 与 `MoEStats` 一致 |
| 2026-12-15 18:05–18:06 | 快速冒烟 dry validation（89.8s，`--quick`，synthetic 2/real 1 seeds） | 仅用于脚本核对，不作记录数据来源 |
| 2026-12-15 18:07–18:09:50 | 完整冒烟（150.2s；synthetic 5/real 3/gate 3/aux 2/diversity 3 seeds），F 组 5 case 全通过 | 数据来源；推荐文案修正后重跑（数据表不变） |
| 2026-12-15 18:08 | 默认分类头归一：入口 `--head` 默认 `single`、`build_moe_model` 默认 `single`、`DEFAULT_HEAD='single'`；测试新增默认单 `Conv3d` 检查（`c64e8cc`） | 仅默认行为；臂定义不变；设计已更新 |
| 2026-12-15 约 18:17 | docs 实测 `tests/test_moe_head.py tests/test_moe_probe.py`：28 passed in 50.85s | 服务器当时 19+9；同步后复核 |
| 2026-12-15 约 18:25 | docs 复核 `bash -n` 与 `--dry-run`（默认 5 任务、17 臂 17 任务、H5 权重 0.05/0.01） | 见 §3.2 |
| 2026-12-15/16 | 写入 `docs/MOE_HEAD_EXPERIMENT_DESIGN.md`（预注册）与本记录，并同步到服务器 `docs/` | 完整训练未运行 |

（后续变更按设计 §11 追加：日期、原配置、原因、影响的对比与结论；已有运行不删除、不覆盖。）
