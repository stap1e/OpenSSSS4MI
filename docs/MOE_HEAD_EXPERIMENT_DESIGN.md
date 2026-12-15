# MoE 分类头实验设计：4 个线性头、融合方式与输入相关路由

[返回 README](../README.md) · [实验手册](research_guide_zh.md) · [训练入口](../semi/FixMatchMoE.py) · [启动脚本](../scripts/run_moe_head_ablation.sh) · [实现](../models/moe_head.py) · [记录](MOE_HEAD_EXPERIMENT_RECORD.md)

状态：实现、单元测试与冒烟测试已完成；**尚未运行任何完整训练**，本文没有训练结果。实测的初始化/路由/接受率数字见 [记录](MOE_HEAD_EXPERIMENT_RECORD.md)。H5 与辅助权重已由冒烟核对为 `--div_weight 0.05 --balance_weight 0.01`（`gate_entropy_weight=0`，启动脚本默认无需改动），正式训练前冻结。本文件在正式训练启动前写定，作为预注册。

## 1. 研究背景与图示

FixMatch 分割头为逐体素线性分类器：解码器最后一层输出 16 通道 `f_i∈R^16`，`1×1×1` 卷积 `W∈R^{14×16}` 给出 14 类 logit `z_i=Wf_i+b`（FLARE10：背景+13 器官）；教师置信度 `max_c softmax(z_i)_c≥0.95` 决定弱视图伪标签。同一个 `W` 要同时处理边界、器官内部、小/大器官、软组织与周围结构等差异很大的体素，错误类型也随结构变化（边界/形态/纹理/上下文），16 个通道可能同时编码这些线索。实验问题：**用 K 个线性头替代单个线性头，并让融合权重依赖输入体素特征**，能否让不同头自发形成不同判别模式并改善分割；这种“分工”是否真实发生、能否被独立探针验证。

**角色是涌现性质，不是硬编码先验**：没有区域标签、没有按区域分头的损失、没有给某个头指定角色；所有头共享同一份特征（`full` 布局）、同分布初始化、相同训练信号。边界/形态/纹理/上下文只是待检验的假设性标签；若训练后各头仍高度相关、门控接近均匀或对输入不敏感，应报告“未观察到分工”，不能把图上的四个名字当结论。

图 1（论文图结构）：

```text
                    解码器输出 f ∈ R^{N×16×D×H×W}（每体素 16 通道）
                                      │
        ┌───────────────┬─────────────┴─────────────┬───────────────┐
        ▼               ▼                           ▼               ▼
   头 1: z₁=W₁f+b₁   头 2: z₂=W₂f+b₂             头 3: z₃=W₃f+b₃   头 4: z₄=W₄f+b₄
   (14 logits)       (14 logits)                 (14 logits)       (14 logits)
        └───────────────┴─────────────┬─────────────┴───────────────┘
                                      │
                门控 g(f) = softmax((U f + c)/τ) → α₁ … α₄
                （逐体素；U、c 初始化为 0 → α = 1/K；可选逐样本/隐层/L2 归一化）
                                      │
                         z = s · Σ_{k=1}^{4} α_k z_k
                    （主臂；s = √K 全通道专家 / K 通道分组专家；unit 模式 s = 1）
                                      │
                              softmax(z) → 14 类语义预测
```

图到实现：`f` 为 `unet_3D_wtcls` 解码器输出（`feature_chns[0]=16`）；K 个头为 `MoEHead.heads`（`full`）或 `weight_bank` 的通道块（`grouped`）；`C_out=cfg['nclass']`（FLARE10/Synapse 14，AMOS 16）；门控为 `gate`/`_gate_alpha`；融合为 `forward`。入口 `--head` 默认 `single`（基线，与 FixMatch 一致；`build_moe_model` 默认亦为 `single`），启动脚本始终显式传 `--head` 与 `--exp`（H0/H1..H5 不变）。与 [SCD 头研究](SCD_HEAD_STAGE1_EXPERIMENTS.md) 独立（SCD 改 logit 归一化/尺度，本研究保持线性 logit；入口/实验名/协议独立，结果不合并）。

## 2. 研究问题与假设

| ID | 假设 | 核心对比 | 不成立时的读法 |
|---|---|---|---|
| H1 | K=4 个全通道线性头取平均（H1，方差保持尺度）优于单头（H0）：多头平均带来集成/正则收益 | H1 − H0 | 拆分本身无收益；H4 收益不能归因于“多头” |
| H2 | 得到 K 组 logits 后学习类别×头的线性组合（H2，concat）优于固定平均（H1）或单头（H0） | H2 − H1，H2 − H0 | 固定平均已足够，或线性组合无额外价值 |
| H3 | 16 通道分 4 组、每组单独线性分类后求和（H3，split）不差于全通道的 H0/H1/H2：通道高度冗余 | H3 − H0，H3 − H1 | 通道互补，分组损失信息（同时降低每头输入维度） |
| H4 | 输入相关自适应融合（H4）优于相同 K 个全通道头的固定平均（H1）与单头（H0）；H4 与 H1 初始化时函数相同，差异来自门控在训练中变得依赖输入 | H4 − H1（主），H4 − H0 | 路由无性能收益；结合 H4a–H4d 区分“没学到路由”与“路由无益” |
| H5 | 辅助损失（权重多样性 `div`、路由均衡 `balance`；可选熵）改善 H4 的性能或机制，也可能无益/有害；需单损失臂区分 | H5 − H4；H4_DIV/BAL/DIVBAL − H4 | 辅助损失无益或有害；不能笼统归因于“多样性”或“均衡” |
| H6 | 机制假设（独立于性能）：训练后头保持功能差异（H6a）；门控 α 依赖输入而非常量/纯类别先验（H6b）；α 与边界/内部/背景及梯度、纹理、上下文代理系统相关且跨 seed 一致（H6c）；若存在多种 profile，可事后把头描述为边界/形态/纹理/上下文专家（H6d） | 探针 + epoch 诊断（§4） | α 近均匀/常量、shuffle 不改变 α 或头权重/输出塌缩到复制 → 分工不支持；即使 H4 性能提升也不能解释为分工 |

H1–H5 是性能/机制假设，H6 验证“分工”解释；H4 可能提升性能但无可测分化，H6 也可能在 H4 无性能收益时观察到路由结构（只报机制，不宣称方法收益）。H4 子假设：**H4a** 输入相关（体素 shuffle 应改变 `alpha`；`gate_scope=sample` 用跨样本检验）；**H4b** 非塌缩（`alpha_std_mean>0`、`alpha_entropy<ln K`、`gate_w_norm>0`）；**H4c** 初始尺度（`H4_UNIT`）；**H4d** K/门控容量（`H4_K2/K8`、`H4_GH16`）。

## 3. 方法

### 3.1 记号与五种头

`f_i∈R^C`（`C=16`），整幅 `[N,C,D,H,W]`；类别数 `C_out=nclass`；第 `k` 头 `W_k∈R^{C_out×C}`、`b_k∈R^{C_out}`、`z_k(i)=W_k f_i+b_k`；`full` 下 `f_i^{(k)}=f_i`，`grouped` 下 `f_i^{(k)}=f_i[g_k]`（第 k 个通道组，`K|C`）。融合 logits `z_i` 经 `softmax` 得概率，`L_CE`、`L_Dice` 与无标签损失都在 `z_i` 上计算。固定输出系数 `s` 见 §3.2。

| `--head` | 计算（代码实际） | 说明 |
|---|---|---|
| `single` | `z = W_0 f + b_0` | 基线，直接构建 `unet_3D_wtcls`，与 FixMatch 分类头相同 |
| `avg` | `z = (s/K) Σ_k z_k` | K 个线性头平均；`variance` 时 `s/K=1/√K`（`full`）或 `1`（`grouped`）；`unit` 时 `1/K` |
| `concat` | `z = C_lin [z_1;…;z_K] + c_lin` | K 个头 logits 在类别维拼成 `K·C_out` 维，再用可训练 `nn.Linear(K·C_out,C_out)` 组合；**不是**拼特征后再分类。`C_lin` 初值块对角 `β[I|…|I]`，`c_lin=0`；`β=1/√K`（`full`,`variance`）、`1`（`grouped`,`variance`）、`1/K`（`unit`） |
| `split` | `z = Σ_k (W_k f^{(k)} + b_k)` | 16 通道分 4 组、每组 4 通道一个 `C_out×4` 头，logits 相加；`expert_prior` 强制 `grouped`；`s=1`（两种尺度相同） |
| `adaptive` | `z = s · Σ_k α_k(f) z_k`，`α(f)=softmax((Uf+c)/τ)` | 主臂；逐体素（默认）或逐样本门控；`α` 初始 `1/K`；`s=√K`（`full`,`variance`）、`K`（`grouped`,`variance`）；`unit` 时 `s=1` |

“线性头”计算上就是逐体素 `1×1×1` 卷积；主臂专家 0 复用原分类卷积，`full` 的其余专家是普通 `nn.Module` 点式专家（不用 `nn.Conv3d`，§3.5）。`head` 别名：`linear/baseline→single`、`average/mean→avg`、`concatenate/concat_linear→concat`、`split4/group→split`、`moe/moe_adaptive→adaptive`。

### 3.2 输出系数与方差保持初始化

单头在 kaiming-normal 初始化、特征 iid `N(0,1)` 时 logit 方差约 `v=C·(2/C)=2`（偏置贡献约 `1/(3C)`）。K 个头相加/平均若不补偿，初始 logit 标准差会变成基线的 `√K` 或 `1/√K` 倍；固定门限 0.95 下这会改变教师接受率与初始梯度尺度。`head_scale=variance`（默认）用只依赖 `K` 与布局的固定系数把初始化时的融合 logit 方差对齐到单头基线。该系数**不改变函数类**（`avg`/`adaptive` 的常数可吸收进 `W_k,b_k`；`concat` 的 `β` 只在初始化；`split` 系数为 1），只是初始化/优化尺度设计；`unit` 去掉系数（`concat` 块初值改 `1/K`），作 `H4_UNIT` 对照。

| 融合 | 布局 | `variance` 的 `s` | `unit` 的 `s` | `variance` 初始输出 / 方差 | `unit` 初始输出 / 方差 |
|---|---|---:|---:|---|---|
| `single` | — | — | — | `z_0` / `v` | 同左 / `v` |
| `avg` | `full` | `√K` | `1` | `(1/√K) Σ z_k` / `v` | `(1/K) Σ z_k` / `v/K` |
| `avg` | `grouped` | `K` | `1` | `Σ z_k` / `v` | `(1/K) Σ z_k` / `v/K²` |
| `concat` | `full` | `1`（`β=1/√K`） | `1`（`β=1/K`） | `(1/√K) Σ z_k` / `v` | `(1/K) Σ z_k` / `v/K` |
| `concat` | `grouped` | `1`（`β=1`） | `1`（`β=1/K`） | `Σ z_k` / `v` | `(1/K) Σ z_k` / `v/K²` |
| `split` | `grouped` | `1` | `1` | `Σ z_k` / `v` | `Σ z_k` / `v` |
| `adaptive` | `full` | `√K` | `1` | `(1/√K) Σ z_k` / `v` | `(1/K) Σ z_k` / `v/K` |
| `adaptive` | `grouped` | `K` | `1` | `Σ z_k` / `v` | `(1/K) Σ z_k` / `v/K²` |

（`full` 每专家 logit 方差 `v`，`grouped` 每通道块 `v/K`；初始 `α=1/K`。`gate_init_std>0` 时 `α` 非均匀，方差不等于此表；`split` 的 `head_scale` 无影响。）

**关键对照：H1、H2、H4（`full`,`variance`）初始化时函数相同。** 同 seed 三者专家权重相同（专家 0=基线分类卷积，专家 1..3 由独立 CPU 生成器按同序抽取，§3.5），`avg`、`concat`、`adaptive` 的初始输出都等于 `(1/√K)Σz_k`；差别只在 H1 无额外参数、H2 有可训练组合器（FLARE10 798 参数）、H4 有门控（68 参数）。故 H4−H1 只能来自门控随训练变得依赖输入；H2−H1 只能来自组合器变化；H1−H0 来自多头平均本身。H0 与 H3 初始函数不同（H3 为分组块求和），H3−H0/H1 不能只归因于融合权重。方差匹配是分布级期望（单头初始 logit 标准差随 seed 与特征分布变化）；`tests/test_moe_head.py::test_initial_logit_variance_matches_single_head_on_average` 在 6 个 seed 上检查比值在 `[0.85,1.15]`，多 seed 实测见冒烟记录。

### 3.3 专家布局：`full` 与 `grouped`

- **`full`（默认）**：每头读全部 16 通道。专家 0 是原 `Conv3d(16,14,1)`；专家 1..K−1 是 `_Expert`（`weight∈R^{C_out×C}`、`bias`，前向用 `F.conv3d` 等价实现 1×1×1 卷积），权重 `N(0,√(2/C))`、偏置 `U(−1/√C,1/√C)` 初始化，与基线分类卷积同分布。
- **`grouped`**：专家 k 只读第 k 个通道组（`C/K` 通道）。原分类卷积权重作为 `weight_bank`，按通道列切成 K 块 `W_k=W[:,k·C/K:(k+1)·C/K]`；原偏置替换为 `group_bias∈R^{K×C_out}`，按 `U(−1/√(K·C),1/√(K·C))` 初始化。参数量 `C_out·C+K·C_out`（FLARE10 K=4 为 280），与 K 个独立分组卷积相同，但头里只保留一个 `nn.Conv3d`（权库）。
  - 分组块沿用原分类卷积的 fan-in 尺度（元素方差 `2/C`，不是 fan-in 为 `C/K` 的 `2/(C/K)`），每块初始 logit 方差为 `v/K`；`variance` 下 `avg`/`adaptive` 用 `s=K` 补回总方差 `v`，`split` 直接相加（`s=1`）也为 `v`。`grouped` 要求 `K|C`（16），故 `K=2,4,8` 合法；`split` 强制 `grouped`。


### 3.4 门控（adaptive）

- 默认 `gate=nn.Linear(C,K)`，`α_i=softmax((Uf_i+c)/τ)`，fp32 计算（关闭 autocast）再转回 logits dtype；输入是原始特征 `f`，不是专家 logits。`--gate_scope sample`：`x=mean_{D,H,W}(f)`，每样本一个 `α∈R^K` 并广播到该样本全部体素。`--gate_hidden H>0`：`Linear(C,H)→ReLU→Linear(H,K)`，第一层 `U(−1/√C,1/√C)`、偏置 0，最后一层权重 0（或 `N(0,gate_init_std)`）、偏置 0。`--gate_norm l2` 对门控输入做 L2 归一化，不改变专家输入。
- `--gate_init_std`（默认 0）：门控权重与偏置均为 0 → `α≡1/K` 精确均匀；>0 时权重 `N(0,std)`，`α` 初始即依赖输入，但破坏“初始函数=固定平均”的干净对照（冒烟扫描 0/0.01/0.05/0.1/0.35）。`--gate_temp τ`（默认 1）：越小路由越尖锐、门控梯度按 `1/τ` 放大；初始 `U=0` 时 `τ` 不影响 `α=1/K`。
- 初始函数：`gate_init_std=0` 时 H4、H4_GH16、H4_GSAMPLE、H4_T05、H4_T2 初始 `α` 均匀，初始融合输出与 H1 相同；`H4_UNIT` 按 `s=1` 缩放；`H4_GROUPED` 不同（§3.3）。`α` 的梯度既回传到门控 `(U,c)`，也回传到输入特征 `f`；故 H4 的特征表示同时受专家分类梯度与门控路由梯度影响，固定融合臂没有后者。

### 3.5 初始化与随机数一致性

目标：同一 seed 下每个臂的编码器、解码器、原分类卷积权重逐位相同，模型构建结束后的 RNG 状态相同；差异只来自头新增参数与函数形式。

1. `unet_3D_wtcls_moe` 先按 `unet_3D_wtcls` 构造编码器、解码器与原分类卷积；进入 `MoEHead` 前保存 CPU RNG（及已初始化的 CUDA RNG），构造门控/组合器时 `nn.Linear` 消耗的全局 RNG 在构造后恢复快照。`_Expert` 是普通 `nn.Module`，不经过 `nn.Conv3d` 默认构造器。
2. 额外参数（额外专家、组偏置、门控）用独立 CPU 生成器：种子 `(torch.initial_seed()+0x9E3779B1)&0xFFFFFFFFFFFFFFFF`（`torch.initial_seed()` 在入口里等于 `args.seed`）。额外参数是 seed 的确定函数，但不消耗编码器/解码器/原分类卷积的全局随机数流。
3. 运行时 `kaiming_normal_init_weight` 只处理 `nn.Conv3d` 与 `nn.BatchNorm3d`：不改 `_Expert`、`nn.Linear` 门控/组合器或 `group_bias`；每个 MoE 臂分类头里恰好只有一个 `nn.Conv3d`（`full` 的专家 0，或 `grouped` 的权库），构造顺序与基线分类卷积一致。故它的随机数个数/顺序与基线相同，初始化后 RNG 状态相同。
4. 推论：同 seed 所有臂 `encoder.*`、`decoder.*` 与基线逐位相同；`full` 专家 0 等于基线 `classifier.weight/bias`；`grouped` 权库权重等于基线 `classifier.weight`；`full` 的额外专家在 `full` 各臂间相同，`grouped` 的组偏置在 `grouped` 各臂间相同；构造后 RNG 状态与基线相同（入口在模型构造后重新 `seed_everything(args.seed)`），数据顺序与增强随机流从同一点出发。`tests/test_moe_head.py::test_initialisation_parity_and_rng_state` 覆盖 11 种（融合、布局、K、尺度）组合：比较 `encoder.*`/`decoder.*` 与基线逐位相等、专家 0/权库等于基线分类权重、RNG 状态相等。

`grouped` 丢弃原分类卷积偏置（`conv.bias=None`），改用 K 组偏置（组偏置不是基线偏置的逐位复制，不影响 RNG 一致性）。入口默认 `--deterministic False`（`cudnn.benchmark=True`），同 seed 不保证逐位可复现；本研究以 seed 为统计单位，不声称逐位重复。

### 3.6 辅助损失

- **权重多样性**（`--div_weight`，默认 0）：`L_div=mean_{k<l} cos²(W_k,W_l)`，`W_k` 为展平专家权重（`full` 224 维，`grouped` 56 维通道块；同一权库的块并非互不相交向量，`cos²` 一般不为 0）。`L_div∈[0,1]`，0 为两两正交。所有 MoE 融合可用，`single` 不允许。
- **路由均衡**（`--balance_weight`，默认 0，仅 adaptive）：`L_balance=K·Σ_k(mean_voxels α_k)²−1`，`mean` 在该次前向全部体素上取。均匀边际→0；全集中在一个专家→`K−1`。只约束**边际**使用率，不直接约束每体素熵。
- **门控熵**（`--gate_entropy_weight`，默认 0，仅 adaptive）：`L_ent=mean_voxels H(α)`，`H=−Σ_k α_k log α_k`（nats，`α` 下限 `1e-12`）。均匀时 `ln K`，单专家时 0；正权重最小化熵、使路由更尖锐。默认臂未打开，可用 `-- EXTRA_ARGS --gate_entropy_weight <w>` 测试。
- **训练步与梯度**：`L_aux=w_div·L_div+w_bal·L_balance+w_ent·L_ent`；`L=L_l+λ_u·L_u+L_aux`，只在学生前向（`return_aux=True`）计算；默认 fast 步的学生前向是 `cat([img_x,img_s])` 合并批次，`L_balance`/`L_ent` 覆盖有标签+无标签强视图并集，`L_div` 只依赖当前专家权重。`L_div` 从第一步起对每个专家（含 `grouped`/`split` 权库块）有梯度，初始值约 `1/维数` 量级（冒烟实测）。`α≡1/K` 时 `∂L_balance/∂U=0`、`∂L_ent/∂U=0`：softmax Jacobian 在等 logit 处消掉常数梯度，且 `L_balance` 在均匀点取极小值；因此 `balance`/`entropy` 初始不能推动门控，必须由主损失先把门控推离均匀（单元测试验证均匀时 `L_balance=0`、`L_ent=ln K`，而主 CE 下 `gate.weight.grad` 非零）。推论：H5 的 `div` 从第一步生效，`balance` 要等门控离开均匀后才生效；H5−H4 不能只归因于 `balance`，必须看 `H4_DIV`、`H4_BAL`、`H4_DIVBAL`。各辅助项的梯度量级由冒烟测量（见记录），权重全局统一、训练前冻结。

### 3.7 纯臂与辅助臂

- **纯臂**（辅助权重全 0）：`H0..H4`、`H4_K2/K8/T05/T2/GH16/GSAMPLE/GROUPED/UNIT`。入口的 `make_step_ema_teacher_moe` 返回 `None`，训练步使用 `utils/semi_runner.py` 原有的 `_step_ema_teacher`；`single` 与非 MoE 的 FixMatch 一致。
- **辅助臂**：`H5`（`div 0.05+balance 0.01`）、`H4_DIV`（`div 0.05`）、`H4_BAL`（`balance 0.01`）、`H4_DIVBAL`（两者都有）。走自定义 EMA 步：逐行镜像 fast 分支，只把学生前向改为 `model(...,return_aux=True)` 并加 `aux['loss']`，其余与 `_step_ema_teacher` 相同。协议约束：辅助臂要求 `--paradigm ema_teacher --protocol fast`；`validate_args` 对 `reference` 拒绝任何辅助权重（`_step` 内也有防御检查）；本入口只支持 `ema_teacher`（`cps`/`no_ts` 被拒绝）。故全部对比都在 `ema_teacher+fast` 下；`reference` 只对纯臂有意义，若用作独立核对须另起运行，不混入主表。纯臂默认 `fast`，故 H4 与 H5 只在辅助损失上不同。`H5` 与 `H4_DIVBAL` 命令行除 `--exp` 外完全相同，若都跑则构成同配置、同 seed 的重复运行（§8、§9）。

## 4. 机制验证

两类观测：**训练期 epoch 诊断**（学生训练前向、`(2,4,4)` 采样，见 §7.2）与**事后路由探针**（`scripts/analyze_moe_routing.py`，验证/标注 patch 完整前向、不增强，§12.4）。

- **探针校验**：随机初始化 + `gate_init_std=0` 应报告 `α≡1/K`、跨体素 std 0、shuffle 无变化、区域无差异、代理相关≈0、`gate_w_norm=0`。结构化合成数据（`--source synthetic --synthetic structured`，椭球 GT+带纹理亮前景）用 `--gate-mode handset` 把门控行设为已知通道（头 0←梯度、头 1←局部均值、头 2←局部 std、头 3←前景掩码），探针应恢复预期的区域排序与相关：冒烟结果为边界 argmax=头 0、内部 argmax=头 1（局部均值；头 3 次之）、边界纹理/边缘处头 2 响应；`--synthetic iid --gate-mode init` 为零假设，`--gate-mode random` 为随机非零门控；`checks` 块记录 uniform/gate-zero/shuffle-zero/known-pattern。记录已知模式数值范围作参照；若已知模式都检测不到，训练后的“无信号”不能当反证。
- **输入相关性（H4a/H6b）**：在 H4/H5 检查点上，`alpha` 的跨体素 std/熵/最大份额应偏离均匀；**体素 shuffle 检验**在每个 patch 内随机置换体素特征（保持特征集合、破坏位置对应），比较置换前后 `mean|Δα|`：依赖输入时显著>0，塌缩为常量时≈0。`gate_scope=sample` 在 patch 内置换下 `Δα` 按构造为 0，须改用跨样本置换或样本间 `alpha` 方差（正确对照，不是失败）。`gate_w_norm>0` 只说明门控离开初始点，不能区分常量偏置与输入相关。
- **区域与代理（H6c/H6d）**：区域按 GT 的 6 邻域定义——边界=存在不同标签 6 邻域的体素（前景/背景两侧），内部=前景非边界，背景=背景非边界。代理：`|∇I|`（中心差分，边界/对比度）、局部 `3×3×3` 强度 std（纹理）、局部 `3×3×3` 均值（上下文）。对每头报三区域 `mean α_k` 及 `α_k` 与三代理的 Pearson/Spearman 相关：探针计算的是**跨 patch 汇总的体素级相关**（`pooled_alpha` vs `proxy_all`），不是逐 patch 相关；同一 patch 内体素不独立，仅作描述性/方向性证据，不作显著性推断（跨 seed 方向一致性与效应量才是判据）。形态学无直接单体素代理，只能用器官类别/大小分组、控制边界后的内部-背景差、逐器官 Dice 间接讨论；无器官级证据就不把某头命名为“形态头”。角色命名需达 §9.2 阈值、跨 seed 同向、且该头对该代理相关高于其他头；四头不必对应四角色；对应关系是事后探索性的。
- **头分化与塌缩（H6a）**：看 `head_wcos_*`、`head_corr_*`、`head_agree_*`、`aux_div` 轨迹。复制塌缩：`head_wcos_max` 高（如 ≥0.98）、`head_corr_mean` 高（≥0.98）、`head_agree_min` 接近 1、`alpha` 集中；保持差异：`head_corr_mean` 明显低于 1、`head_wcos_mean` 不趋近 1、`head_agree_min` 明显低于 1。随机头初始近似正交（`wcos≈0`）不是分工证据；对照 H1 vs H4 的头指标轨迹及 H4_DIV/BAL/DIVBAL 的影响。
- **梯度与证据等级**：单元测试覆盖主 CE/辅助损失对各专家与门控的梯度（balance/entropy 均匀点对门控为 0，§3.6）；冒烟测量相对主损失的梯度范数。H6 证据按 §9.2 在 3 个 seed 的 H4/H5 检查点上评估：输入相关+区域/代理+非复制均有为支持，仅有路由结构但头间接近复制或仅部分 seed 一致为部分支持，路由近均匀/常量或头塌缩为不支持，缺检查点/探针为无法判定。性能提升不等于分工。

## 5. 实验臂与消融

启动脚本 arm 映射（`--arms` 接受 ID 或主臂名 `single/avg/concat/split/adaptive`，大小写不敏感）：

| Arm | `--head` | 额外参数 | FLARE10 头参数量（K=4） | 回答的问题 / 与谁比较 |
|---|---|---|---:|---|
| `H0` | `single` | — | 238 | 基线；记录教师接受率，无 alpha/头间/aux 诊断 |
| `H1` | `avg` | — | 952 | K=4 全通道头平均；H1−H0 检验多头平均本身 |
| `H2` | `concat` | — | 1750 | K=4 logits 线性拼接；H2−H1 检验可训练组合器 |
| `H3` | `split` | — | 280 | 16 通道分 4 组、分组分类后求和；H3−H0/H1 |
| `H4` | `adaptive` | — | 1020 | 主臂：K=4+逐体素门控；H4−H1（路由）、H4−H0 |
| `H5` | `adaptive` | `--div_weight 0.05 --balance_weight 0.01` | 1020 | 完整机制臂：H4+多样性+均衡；H5−H4；权重经冒烟确认 |
| `H4_K2` | `adaptive` | `--num_heads 2` | 510 | 头数 K=2；K2/K8 是 K 的剂量对照 |
| `H4_K8` | `adaptive` | `--num_heads 8` | 2040 | 头数 K=8（`grouped` 要求 K 整除 16） |
| `H4_T05` | `adaptive` | `--gate_temp 0.5` | 1020 | 门控温度 0.5（更尖锐） |
| `H4_T2` | `adaptive` | `--gate_temp 2.0` | 1020 | 门控温度 2.0（更平滑） |
| `H4_GH16` | `adaptive` | `--gate_hidden 16` | 1292 | 门控 MLP（`16→16→4`）；门控容量/非线性 |
| `H4_GSAMPLE` | `adaptive` | `--gate_scope sample` | 1020 | 逐样本 α；逐体素路由是否必要 |
| `H4_GROUPED` | `adaptive` | `--expert_prior grouped` | 348 | 分组专家（每头 4 通道）+门控；对比 H4（含混杂，§3.3） |
| `H4_UNIT` | `adaptive` | `--head_scale unit` | 1020 | 去掉方差保持系数（全通道）；初始尺度（H4c） |
| `H4_DIV` | `adaptive` | `--div_weight 0.05` | 1020 | 只加权重多样性；H4_DIV−H4 |
| `H4_BAL` | `adaptive` | `--balance_weight 0.01` | 1020 | 只加路由均衡；H4_BAL−H4 |
| `H4_DIVBAL` | `adaptive` | `--div_weight 0.05 --balance_weight 0.01` | 1020 | 两项都加；与 H5 配置相同（拆分与重复性检查） |

`head_params` 为 `model.classifier` 参数量，按代码公式计算（FLARE10：`C=16,C_out=14`）：`single=16·14+14`；`avg=K·(16·14+14)`；`concat` 再加 `K·14·14+14`；`split=16·14+K·14`；`adaptive=K·(16·14+14)+16·K+K`（`full`）或 `16·14+K·14+16·K+K`（`grouped`）；`H4_GH16` 再加 `16·16+16`。基础臂由 `tests/test_moe_head.py::test_head_parameter_counts` 断言，其余按同一公式并由冒烟核对。全模型参数约 5.88M（实测见记录），头参数占比 ≤0.035%（H4_K8 最大），性能差异不能解释为“参数总量增加”。

**消融逻辑**：**H4−H1 是核心**——同 K、同专家初始化、同初始融合函数、同初始 `alpha`，只差门控（68 参数）及训练后的输入相关融合；H4>H1 且探针显示输入相关路由才有资格谈路由收益；H4≈H1 时先看 H4a/H4b；路由存在但无性能差异报“有机制、无收益”。**H2−H1**：组合器有类别×头完整线性权重；H2>H1 而 H4≈H1 说明收益来自可学习固定组合。**H1−H0**：多头平均的集成/正则；**H3−H0/H1**：分组是否足够。**H4_GROUPED−H4**：同时改变每头输入（4 vs 16 通道）、初始方差（`v/K` vs `v`）与权库参数化，不能只归因于分组。**H4_UNIT−H4**：初始 logit 标准差约 1/2（`full`），初始置信度/接受率/梯度尺度都会变；差异大说明方差保持重要，接近也不能反推尺度无关。**H4_K2/K8、H4_T05/T2、H4_GH16、H4_GSAMPLE**：K、温度、门控容量、作用范围的剂量/结构对照，不单独作因果结论。**H4_DIV/BAL/DIVBAL/H5**：`H4_DIV` 从第一步生效；`H4_BAL` 在均匀 `alpha` 处门控梯度为零，需主损失先打破对称；`H5` 与 `H4_DIVBAL` 同配置，两者都跑是重复而非独立证据。

**阶段与顺序**：阶段 0（已完成，无完整训练）：实现、单元测试、冒烟、探针校验；H5/辅助权重按冒烟结果冻结。阶段 1：seed 2026，默认臂 `H0,H1,H2,H3,H4`（5 runs），核对实现与首次方向，不据此决定臂去留或调 H5 权重。阶段 2：seed 2026，`H5`+全部消融（12 runs）；预算紧张时按 `H5,H4_DIV,H4_BAL,H4_DIVBAL,H4_UNIT,H4_GROUPED` 优先。阶段 3：核心臂 `H0..H5` 在 seed `1024,2027` 各跑一次（2026 已完成自动跳过）；关键消融（至少 `H4_DIV,H4_BAL,H4_GROUPED,H4_UNIT`）尽量扩到 3 seed；三 seed 齐全后才按 §9 作正式判定。启动脚本默认 `--arms H0,H1,H2,H3,H4`、`--seeds 2026`、`--protocol fast`、`--lambda-u 1.0`；`H5` 与辅助臂在 `--protocol reference` 下被脚本拒绝。

## 6. 控制变量

| 项 | 取值 |
|---|---|
| 数据、划分与输入 | FLARE10：10 标注/2000 无标注/20 验证；`--labelnum 10`，`--num 2000`；`configs/flare/flare10.yaml`（`nclass=14`）；crop `64×128×128`；`batch_size 4`（4 标注+4 无标注）；TwoStream 采样；`--gpu_aug` 默认开；弱视图给教师；同 seed 各臂的数据顺序与增强随机流从同一 RNG 状态出发 |
| 训练预算与优化器 | 75 epoch，每 epoch 500 次迭代；`--loss_u_weight 1.0`；`--protocol fast`；`--paradigm ema_teacher`（入口只支持它）；AdamW（`lr 0.1`，`betas (0.9,0.999)`，`wd 1e-3`）；poly 衰减 `(1−step/total)^0.9`；EMA `min(1−1/(t+1),0.996)`；门控/组合器/专家与编码器同优化器、同权重衰减 |
| 半监督损失 | 有标签 `L_CE+L_Dice`（各 1/2）；无标签：教师弱视图置信度 ≥`conf_thresh`（YAML 0.95）的体素，`L_u` 权重 1.0；`ignore_mask!=255`；`asU=False`；`--conf_thresh` 可覆盖，本研究不做阈值扫描 |
| 精度与确定性 | `--amp` 默认开（4090 上 auto 选 bf16/fp16；门控与诊断在 fp32）；`--deterministic` 默认 False（`cudnn.benchmark=True`）；不把单次微小差异当效应 |
| 验证与模型选择 | 从 epoch 52 起每个 epoch（52,53,…,74，共 23 次；FLARE10 `dataset=flare22` → `val_every=1`）；`mDice` 每次计算，`mHD95` 只在最后 2 次（73,74，`_is_last_n_val_epochs` 对 `every=1` 的既有行为） |
| 初始化与环境 | `seed_everything(args.seed)` 后构建模型再 `kaiming_normal_init_weight`；同 seed 编码器/解码器/原分类卷积逐位一致、RNG 状态一致（§3.5）；`10.20.49.124`，`/home/hongyu/OpenSSSS4MI`，`ecai` 环境，8×RTX 4090；记录时 GPU 0–3 空闲、4–7 占用（详见记录） |

主表全部用 `fast`，不混入 `reference`；`reference` 只用于纯臂独立核对（若做，单独报告）。启动器 `--gpus auto` 选空闲显存 ≥16000 MiB 且利用率 ≤15% 的卡，显式 `--gpus` 可覆盖；同 seed 各臂按 seed 分组相邻启动，并发运行可能落在不同 GPU，跨 GPU 的微小差异计入运行波动。不改变数据划分、阈值、增强/学习率/EMA；任何这类改变都不是本实验的臂，必须另起实验名并单独报告。

## 7. 指标

### 7.1 验证性能（`summary.json`，所有臂同口径）

| 字段 | 含义 |
|---|---|
| `best_mdice_model` / `best_mdice_ema` | 学生在验证集上的最优 `mDice` / EMA 教师最优 `mDice`（FLARE10：13 个前景类 = `nclass−1`，背景不计入；FLARE10 `nclass=14`）；`best_mdice_primary=max(二者)`，为主比较指标（报告中的 `Primary mDice`） |
| `best_epoch_model` / `best_epoch_ema`、`last_mhd95_model` / `last_mhd95_ema` | 最优 epoch；最后一次验证（epoch 74）的均值 HD95（只在最后 2 次验证，73/74，计算） |
| `epochs_completed` / `total_epochs` | 完成/总 epoch（75）；启动器据此跳过已完成运行、识别 `PARTIAL` |
| `total_train_time_sec`、`peak_gpu_mem_gb`、`last_epoch_throughput_samples_per_sec` | 运行成本 |

`summary.json` 不保存“最后一个 epoch 的 Dice”或逐 case Dice；逐类 Dice 在验证日志中，`best_mdice_*` 即模型选择值。验证只在训练后 30% 进行，`best_*` 是 23 次验证上的最大值，与“最终 epoch”含义不同；各臂同口径，本文不混用 `best` 与“最后”。

### 7.2 路由、分化与接受率（epoch 诊断）

`MoEStats` 在**学生训练前向**上采集，采样步长 `(2,4,4)`（逐维步长切片，不是单点索引；约 1/32 体素，教师接受率同理）；每 epoch 末写到运行目录 `epoch_metrics.csv`（含 `epoch` 列）、TB `epoch/<name>` 与 `summary.json` 的 `last_<name>`。教师接受率来自 EMA 教师**弱视图** logits 的同一逐维步长采样。

| 指标 | 计算（代码定义） | 读法 |
|---|---|---|
| `alpha_h0`…`alpha_h{K-1}`、`alpha_std_mean` | 采样体素上专家 k 的 `alpha` 均值；每专家跨体素 `alpha` 标准差再对 K 取平均 | `1/K`=均匀；std 0=不随体素变化；仅 adaptive |
| `alpha_entropy`、`alpha_max_share` | 采样体素上 `H(α)=−Σ_k α_k log α_k` 的均值（nats）；各专家 `alpha` 的**边际均值** `mean_vox α_k` 的最大值 | `ln K`=均匀（K=4≈1.386）；`alpha_max_share` ≥1/K，不是“逐体素最大 alpha 的均值”；启动器报告文字与代码/本表一致；仅 adaptive |
| `alpha_share_max` / `alpha_share_min`、`gate_w_norm` | `mean_vox α_k × K` 的最大/最小值；门控全部参数（权重+偏置）的 L2 范数 | 1.0=边际均衡，K=全集中；`gate_w_norm` 初始 0；仅 adaptive |
| `head_corr_mean` / `head_corr_max` | 每对专家 logits 在所有采样体素×类别上展平后的 Pearson 相关，再对头对取均值/最大值 | 独立头≈0；复制塌缩→1；MoE 臂（K≥2） |
| `head_agree_mean` / `head_agree_min` | 每对专家在采样体素上的 argmax 一致率，对头对取均值/最小值 | 1=每个采样体素同预测；`min` 为最不一致的一对；MoE 臂 |
| `head_wcos_mean` / `head_wcos_max` | 每对专家展平权重的余弦相似度，对头对取均值/最大值 | 独立初始化≈0；共享训练可能升高；MoE 臂 |
| `aux_div` | `mean_{k<l} cos²(W_k,W_l)`，当前专家权重（非采样）；即 `divergence()` | [0,1]；随机初始化约 1/224（全通道）或 1/56（分组块）量级；MoE 臂 |
| `aux_balance`、`aux_entropy` | `K·Σ_k(mean_vox α_k)²−1`；采样 `alpha` 的 `H(α)` 均值（等于 `alpha_entropy`） | 0=边际均匀，K−1=全集中；仅 adaptive；诊断值，非训练损失值 |
| `select_rate`、`select_fg_share` | 教师弱视图 logits 在采样体素上 `max_c softmax(z)_c ≥ conf_thresh` 的比例；被选体素中 `argmax(z)>0`（非背景）的比例（未选中为 0 时记 0.0） | 0–1；**所有臂（含 H0）都记录** |
| `head_params` / `total_params_m` / `head_param_share` | `model.classifier` 参数量 / 全模型参数量÷10⁶ / 二者之比 | H0 亦计入；FLARE10 全模型约 5.88M，占比 ≤0.035% |

**采样与配对口径**：`alpha`/头间指标来自学生训练步的合并前向（`cat([img_x,img_s])`：有标签视图+无标签强视图），仅在 `torch.is_grad_enabled()` 时采集；验证/教师前向不计入；描述“增强后训练视图上的路由/分化”，不是验证集或干净图像。教师接受率由分类头（`MoEHead` 或 H0 的 `Conv3d`）hook 采集：EMA 教师在弱视图（`img_w`）的 no-grad 前向 logits 按 `(2,4,4)` 采样，并在下一个 grad-enabled 学生前向时结算（验证阶段不计入，单元测试覆盖）；默认 `asU=False` 时只对应弱视图。`alpha_max_share`/`alpha_share_*` 是边际均值；逐体素集中程度看 `alpha_std_mean`、`alpha_entropy` 与探针分布。训练期诊断与事后探针（完整验证 patch、不增强）不必逐位相等，比较看趋势/方向/量级。

- **所有臂（H0–H5 与全部消融）都记录 `select_rate`/`select_fg_share`**（来自教师 hook，与是否 adaptive 无关），H0 可与 H1–H5 比较教师接受率/前景占比；H0 的 `epoch_metrics.csv` 只有 `epoch,select_rate,select_fg_share` 三列。
- **H0 没有路由/头间诊断**：不产生 `alpha_*`、`head_corr_*`、`head_agree_*`、`head_wcos_*`、`aux_div`、`aux_balance`、`aux_entropy`、`gate_w_norm`，启动器报告中这些列为 `-`。H0 接受率在 `summary.json` 为 `last_select_rate`/`last_select_fg_share`，TB 为 `epoch/select_rate`/`epoch/select_fg_share`。
- 对 MoE 臂：`head_corr_*`/`head_agree_*`/`head_wcos_*`/`aux_div` 对所有 MoE 融合（含 `avg`/`concat`/`split`）都有；`alpha_*`/`gate_w_norm`/`aux_balance`/`aux_entropy` 仅 adaptive。
- **汇总与检查点**：`extra_summary_fn` 写出 `head`、`div_weight`、`balance_weight`、`gate_entropy_weight`、`moe_config`、`head_params`、`total_params_m`、`head_param_share` 与上述指标的 `last_*`；`single` 的 `moe_config` 为 `{'fusion':'single','num_heads':1,'num_classes':...,'in_channels':16,'logit_scale':1.0}`。`latest.pth`（及每 epoch checkpoint）含 `moe_config`、`head`、`model`/`model_ema`、优化器等；`ep*_m*_ema*.pth` 只保存 `model`/`model_ema`，不含 `moe_config`——探针用 `latest.pth`，或对最优 checkpoint 显式给头参数。

## 8. 统计分析计划（事先写定）

- **单位与配对**：统计单位是 seed；同 seed 配对 `Δ_s=metric(arm,s)−metric(ref,s)`；报告每 seed 值、均值、样本标准差（n−1）、配对差 min/max 与同号 seed 数。单 seed 阶段只报值。
- **主对比**（优先级）：(1) `H4−H1`（路由净效应，同 K 同初始函数）；(2) `H4−H0`；(3) `H1−H0`；(4) `H2−H1`、`H3−H0`、`H3−H1`；(5) `H5−H4`、`H4_DIV−H4`、`H4_BAL−H4`、`H4_DIVBAL−H4`；(6) `H4_GROUPED/H4_UNIT/H4_GH16/H4_GSAMPLE−H4`、`H4_K2/K8/T05/T2`（探索性）。
- **指标**：主指标 `best_mdice_primary`；次要 `best_mdice_model`、`best_mdice_ema`、`last_mhd95_ema`、`select_rate`、`select_fg_share`、`alpha_entropy`、`alpha_std_mean`、`alpha_share_max/min`、`head_corr_mean`、`head_agree_min`、`head_wcos_mean`、`aux_div`、训练时间。机制指标不替代性能指标。
- **seed 与阶段**：正式判定需 seed `2026,1024,2027` 三 seed 齐全；核心臂 `H0..H5` 三 seed 全跑，不根据第一个 seed 的 Dice 决定去留；不隐藏负面结果。阶段 1 单 seed 只作“初步/方向性”；探索性消融尽量扩到 3 seed，只跑 1–2 seed 时只作探索性报告。
- **噪声底**：目前没有 MoE 臂的重复运行。可参考同环境量级：U-gain 研究同一 FLARE10、75 epoch、同 seed 重跑最大组内极差 0.0091（`docs/U_GAIN_MECHANISM_EXPERIMENT_DESIGN.md`），但来自另一训练入口，不能直接当本研究显著阈值。`H5` 与 `H4_DIVBAL` 同配置，若同 seed 都跑，其差可作为该辅助配置的重复波动（若不同 GPU 还含 GPU 因素）；如需本研究重复估计可另加 `H0`/`H4` 在 seed 2026 的一次重复。在重复数据出现前，`0.0091` 只用于判断效应量级。
- **判定方式**：以配对效应量+跨 seed 方向一致性为主，不以 p 值为主（n=3）；可附配对差均值与区间（描述性），不把“不显著”写成“无差异”。主对比与探索性消融分开报告；不对探索性对比做多重校正后的强结论。机制判定在训练检查点上做探针，性能与机制分别报告；H4 性能提升但 H6 不支持时写“有性能差异、无分工证据”。
- **报告完整性**：每个 run 都进入启动器报告（含 `MISSING`/`PARTIAL`）；`Across seeds` 表只用 `OK` 运行；失败/中断运行保留并说明，不删除、不覆盖。
- **预算**（按 SCD 阶段一同环境估计：`fast` 约 0.7–0.9 s/iter，75 epoch≈37500 iter，约 8–10 h/run；以首次运行 `total_train_time_sec` 为准）：阶段 1 约 5 runs≈40–50 GPU·h；阶段 2 约 12 runs≈96–120 GPU·h；阶段 3 核心 6 臂另 2 seed=12 runs≈96–120 GPU·h，关键消融另 2 seed 约 8 runs≈64–80 GPU·h；合计约 30–40 runs、约 250–400 GPU·h。均为估计，未运行前不作承诺。

## 9. 预注册判据与决策规则

### 9.1 性能假设（H1–H5）

设 `Δ_s` 为同 seed 配对差（arm−ref），`Δ̄` 为 3 个 seed 的均值；以 `best_mdice_primary` 为主，并检查 `best_mdice_model`/`best_mdice_ema` 方向是否一致。

| 判定 | 条件（事先写定） |
|---|---|
| **Supported** | 3/3 seed 方向一致（`Δ_s>0`）；`|Δ̄|≥0.0091`（同环境量级参考；有本研究重复数据则用其极差替换）；且关键混杂已有对照（例如 H4 需有 H4_UNIT/H4_GSAMPLE 等至少排除“初始尺度/逐样本”解释之一的证据） |
| **Partially supported** | ≥2/3 seed 同方向；`Δ̄>0` 但 `<0.0091`，或存在未对照的混杂，或机制证据只在部分 seed 成立 |
| **Inconclusive** | `|Δ̄|<0.005`，或 seed 方向不一致，或不足 3 seed，或缺少必要对照（如 H4 无探针、无 H4_UNIT） |
| **Not supported** | 方向一致地 `Δ̄≤0`（对“更好”的假设），或 3 seed 均无正效应；写“未观察到假设预期的收益” |
| **Contradicted** | 方向一致地显著为负（相对参照臂变差），且有多组对照指向相反解释 |
| **Blocked** | 缺少运行、检查点、探针或协议条件，无法判定 |

`0.0091` 是参考量级，不是显著性阈值；`0.005` 是“小于此值视为不确定”的操作性下限。若阶段 1/2 的观察导致需要修改阈值，只能在尚未看到多种子结果之前修改并写入变更记录；不能看到结果后改判据。各假设判定对比：H1：`H1−H0`。H2：`H2−H1`（主）、`H2−H0`。H3：`H3−H0`、`H3−H1`。H4：`H4−H1`（主）、`H4−H0`，并要求 H4a/H4b 成立（或至少探针显示可测的输入相关路由）；`H4_UNIT−H4` 排除尺度解释；`H4_GSAMPLE−H4` 排除“只需逐样本”；`H4_K2/K8` 看 K 的剂量。H5：`H5−H4`，并看 `H4_DIV−H4`、`H4_BAL−H4`、`H4_DIVBAL−H4` 的符号与大小；若 H5 提升但两项单独都不提升，只报“组合有效”；若 H5 变差，报负面。所有 Supported 都要求 3 个 seed；1 个 seed 只能写“初步/方向性”。

### 9.2 机制假设（H6）的操作性判据

以下为事先写定的操作性阈值（参考量级；同时报告实际数值与跨 seed 一致性；训练前可调整并记录理由，训练后不得修改）：

| 项 | 判据（seed 层面+跨 seed） | 不满足时的读法 |
|---|---|---|
| 路由有效（非均匀、非塌缩） | 末 epoch：`alpha_entropy≤0.90·ln K`（K=4 即 ≤1.25）或 `alpha_max_share≥0.30`；且 `alpha_std_mean≥0.02`；`gate_w_norm>0` | 路由仍近均匀/常量；H4a 不支持 |
| 输入相关 | 探针验证 patch 上：`alpha` 跨体素 std≥0.02，且体素 shuffle 后 `mean|Δα|≥0.02`（逐体素门控）；或 `H4_GSAMPLE` 跨样本 `alpha` std≥0.02 且跨样本置换改变 `alpha`（逐样本门控） | 可能是常量偏置/类别先验，不是输入相关 |
| 区域差异 | 至少一个头在边界/内部/背景的 `mean α_k` 极差≥0.05，且该排序在 ≥2/3 seed 一致 | 无区域结构；H6c 不支持（或仅样本/类别层面） |
| 代理相关 | 至少一个头与一个代理（梯度/局部纹理/局部均值）在跨 patch 汇总的体素级 `|ρ|≥0.10`，方向在 ≥2/3 seed 一致，且该头对该代理的相关高于其他头 | 无系统代理结构；不命名角色 |
| 头分化（非复制） | `head_corr_mean≤0.90` 或 `head_wcos_mean≤0.80`（同时报告初始值），且 `head_wcos_max<0.98`、`head_corr_mean<0.98` | 头塌缩为复制；H6a 不支持 |
| 角色命名 | 某头满足上述代理相关+区域差异+高于其他头；“形态”需器官级/形状级证据（逐器官 alpha 或体积分组差异在 ≥2/3 seed 一致）；否则不命名 | 只报“边界/纹理/上下文”倾向或“未观察到”；不把四类角色当结论 |

**边界**：探针 `alpha` 来自验证 patch，训练期 `alpha_entropy` 来自训练强增强视图；不一致时以方向/结构是否一致为准。代理相关是体素级（跨 patch 汇总）的 Pearson/Spearman：同一 patch 内体素不独立，仅作描述性/方向性证据，不作显著性推断；且相关不是因果（器官类别/位置/边界本身与纹理、局部均值相关）。区域差异+shuffle 输入依赖+代理相关三者同时成立才支持“输入相关的区域分化”。逐样本门控的 patch 内 shuffle 不变是构造性质，不能据此判“不输入相关”。只有 `alpha` 随区域变化但四头相关仍高、`wcos` 仍≈1 时，最多支持“路由按区域变化”，不支持“四个专家有不同判别模式”。负面/无效结果照实报告；不跨 seed、不跨协议、不跨研究直接比较；n=3 不足以证明“等价”；关于 K、温度、辅助权重的结论只适用于本设置（FLARE10、75 epoch、FixMatch fast、64×128×128、K=4 附近）。

## 10. 风险与限制

1. **方差匹配是分布级**：单头初始 logit 标准差随 seed 与真实特征分布变化；`variance` 只保证平均意义一致，H4 与 H0 的初始置信度/接受率可能因 seed 略有差异。H4 vs H1 共享专家与初始化，不受此影响；`H4_UNIT` 只能检验整体去尺度，不能逐 seed 精确匹配。
2. **H0 只有接受率诊断**：H0 记录 `select_rate`/`select_fg_share`，可与 H1–H5 比较；但没有 `alpha_*`、`head_*`、`aux_*`、`gate_w_norm`。H4−H0 差异仍可能混入伪标签数量/前景构成（用接受率检查）；H4−H1 初始函数相同、接受率可比较，是更干净的“路由”对比。
3. **训练期诊断的视图/采样偏差与口径**：`alpha`/头指标在训练强增强视图、`(2,4,4)` 采样、学生上采集；教师接受率在弱视图同一采样上；与验证集/完整 patch 的探针不是同一分布，只比较趋势/方向/量级。`alpha_max_share` 是最大边际均值；`alpha_std_mean` 是“每专家跨体素 std 再对 K 平均”；`aux_balance`/`aux_entropy` 是采样诊断而非训练损失值；`head_corr_*` 跨体素×类别展平。以 §7.2 与代码为准（启动器报告文字已与 §7.2 对齐）。
4. **辅助损失初始梯度结构**：`balance`/`entropy` 在均匀 `alpha` 处对门控梯度为零，需主损失先打破对称；`div` 从第一步生效。故 H5 vs H4 不能简单归因于 `balance`；`H4_DIVBAL` 与 `H5` 配置相同，两者都跑是重复而非独立证据。
5. **头分化不一定发生**：随机头在高维权重空间本来就近似正交，这只是“初始不同”；共享任务梯度可能让头趋同，或门控塌缩为常量/类别先验。四头不一定对应四种角色；“形态”缺少直接单体素代理，只能靠器官级/形状级间接证据；角色命名是事后探索，不能当方法先验或因果结论。
6. **分组/参数化混杂**：`H4_GROUPED` 同时改变每头输入维度（4 vs 16）、每头初始方差（`v/K` vs `v`）、参数量与权库参数化；`variance` 只保证均匀融合总方差一致。`H3` 是辅助对照；`grouped` 要求 `K|C`（16），限制 K。`split` 块沿用原分类卷积 fan-in 的 kaiming 尺度，每块初始方差 `v/K`，K 块相加才为 `v`；`split` 不是“K 个各自方差为 `v` 的独立分组卷积相加”。`grouped` 的 `avg` 等权时等价于“基线权重+K 组偏置和”，没有引入新权重函数类。
7. **辅助权重已冻结**：`div 0.05`、`balance 0.01` 经冒烟确认（启动脚本默认，见记录）；正式训练开始后不再改（改了就是新实验名）。`gate_entropy_weight` 不在默认臂中（默认 0；如需，用 `-- EXTRA_ARGS` 另跑并标探索性）。
8. **训练尚未发生**：所有性能结论、H1–H5 判定尚未产生；运行时间估计来自 SCD 阶段一（约 8–10 h/run），实际以首次运行 `summary.json` 为准。GPU 可能被其他任务占用（记录时 4–7 忙），自动选卡可能减少并发，不保证在给定时限内完成全部组合。正式核心只有 3 个 seed；n=3 时均值/标准差极不稳定，`Supported` 门槛仍可能受单次异常运行影响；不用 p 值作硬门槛，不把“未达阈值”写成“无差异”。
9. **模型选择与协议限制**：`best_mdice_primary` 是 23 次验证上的最大值，与“最后 epoch”不同；`summary.json` 不保存最后 epoch Dice 或逐 case Dice，逐类 Dice 只在日志，逐 case 分析需额外推理（未实现）；HD95 只算最后 2 次验证（73/74；`_is_last_n_val_epochs` 对 `every=1` 的既有行为）。辅助臂只能在 `ema_teacher+fast` 下运行；`reference` 不能与辅助权重同用；`cps`/`no_ts` 在本入口被拒绝。主表不能混入 `reference`；H0 的 `reference` 与 `fast` 一致性未在本矩阵中系统检验。**续训风险**：`training_protocol` 不含头/门控/辅助配置，`moe_config` 只写入检查点、不在续训时校验；同形状配置变更（如 `div_weight 0.05→0.2`、`gate_temp`、`gate_scope`）若复用同一 `--exp` 会静默续训。任何配置变更必须使用新 `--exp`（见 §11）；中断续训只用于配置完全相同的运行。
10. **复现、并发编辑与未覆盖变体**：实现基于提交 `29fd0f1`+未提交的共享 runner hook 与 SCD 并行改动（后续已提交为 `9675eb7`/`c64e8cc` 等，见记录）；完整复现需记录仓库状态、运行目录 `code/` 副本与运行戳。默认 `--deterministic False`，同 seed 不保证逐位一致；H5/H4_DIVBAL 若在不同 GPU 上跑，差异含 GPU 因素；8×4090 与其他研究共用，wall-clock 波动不应直接当算法成本差异。`gate_norm=l2`、`gate_init_std>0`、`gate_entropy_weight>0`、`avg/concat` 的 `grouped`/`unit` 变体、非 2/4/8 的 K 不在默认臂表，只能经 `-- EXTRA_ARGS` 临时运行；`H4_UNIT` 只覆盖 `full`，`grouped+unit` 需 `--arms H4_UNIT -- --expert_prior grouped`（未纳入主矩阵）。

## 11. 变更规则

- 本设计在正式训练前写定；H5/辅助权重已由冒烟确认并冻结（`0.05`/`0.01`，见记录）。训练开始后臂表、主指标、判定阈值不再修改。
- 任何必要变更（新增臂、修改权重、修改判据、新增 seed）追加到记录文件的“变更记录”（日期、原配置、原因、影响的对比与结论）；已有运行不删除、不覆盖。
- 改变 `--head`/`--num_heads`/`--expert_prior`/`--head_scale`/`--gate_*`/辅助权重、阈值、协议、数据划分或训练预算，必须使用新的 `--exp`/实验名与新运行目录；不能复用已完成的实验名（启动器按 `summary.json` 完成状态跳过，改配置复用名字会静默沿用旧运行）。`-- EXTRA_ARGS` 覆盖臂参数时，报告/记录须写明覆盖后的实际命令与实验名。
- 代码修复仅当发现实现 bug 时进行；修改后受影响臂需重跑，并在记录中注明修复内容、影响范围与旧结果处理。文档与实现不一致时以代码为准，修正文档并记录。探针/判据调整只能发生在看到多种子训练结果之前；看到部分结果后调整的分析标为“事后探索”，不进入预注册判定。负面/无效结果同样进入记录与报告；不因结论不理想而删运行或换指标；不因第一个 seed 的结果决定后续 seed 是否运行。与 SCD 并行：不修改 SCD 文件/README/research_guide（由 lead 统一处理）；本研究为新增文件，改动限于 `models/moe_head.py`、`semi/FixMatchMoE.py`、`scripts/run_moe_head_ablation.sh`、`scripts/smoke_moe_head.py`、`scripts/analyze_moe_routing.py`、`tests/test_moe_head.py`（及探针测试）、`docs/MOE_HEAD_*`；共享的 `utils/semi_runner.py` 只依赖既有 hooks，不改动。

## 12. 文件、命令与复现

### 12.1 文件

| 文件 | 作用 |
|---|---|
| `models/moe_head.py` | `MoEHead`（五种融合、`full`/`grouped`、门控、辅助损失、诊断、初始化与 RNG 快照）、`unet_3D_wtcls_moe`、`build_moe_model` |
| `semi/FixMatchMoE.py` | 训练入口：CLI、`MoeRun`、`MoEStats`（含 H0 教师接受率）、自定义 EMA 步、`validate_args`、默认实验名 |
| `scripts/run_moe_head_ablation.sh` | 配对启动器：arm 映射、按 seed×arm 排队、GPU 自动选择、`--dry-run`、跳过已完成、续训、报告 `moe_head_<DATASET>_seeds<S>.md` |
| `scripts/smoke_moe_head.py` | 冒烟（不训练）：A 参数量、B 初始 logits/置信度/接受率（合成+真实 FLARE10 批次）、C `gate_init_std` 扫描、D 辅助损失值/梯度量级与短轨迹、E 初始头多样性/梯度可达、F 探针校验；输出 `smoke.json`/`smoke.md` |
| `scripts/analyze_moe_routing.py` | 事后路由探针：`alpha` 分布、shuffle 检验、6 邻域区域均值、梯度/局部 std/局部均值相关、头间指标；输出 `routing.json`/`routing.md`/`alpha_maps.npz`（+PNG） |
| `tests/test_moe_head.py`、`tests/test_moe_probe.py` | 数学、初始化/RNG、门控变体、辅助损失、诊断/CSV/summary/checkpoint、端到端、CLI 校验；探针/冒烟测试 |
| `docs/MOE_HEAD_EXPERIMENT_DESIGN.md` / `MOE_HEAD_EXPERIMENT_RECORD.md` | 本文 / 环境、实际检查与冒烟数字、默认值、未运行项与计划命令 |

### 12.2 环境与检查命令

```bash
cd /home/hongyu/OpenSSSS4MI
export PY=/home/hongyu/miniconda3/envs/ecai/bin/python

# 语法检查与启动器 dry-run（不训练）
bash -n scripts/run_moe_head_ablation.sh
bash scripts/run_moe_head_ablation.sh --python "$PY" --dry-run

# 单元/集成测试（CPU；约 1 分钟）
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 "$PY" -m pytest -q tests/test_moe_head.py
```

实际执行的命令、通过数与环境细节见记录；本文不预先声称结果。

### 12.3 完整训练命令（计划，尚未运行）

```bash
cd /home/hongyu/OpenSSSS4MI
export PY=/home/hongyu/miniconda3/envs/ecai/bin/python

# 阶段 1：seed 2026，默认主臂（H0..H4）
bash scripts/run_moe_head_ablation.sh --python "$PY" --arms H0,H1,H2,H3,H4 --seeds 2026

# 阶段 2：seed 2026，完整机制臂 H5 + 全部消融
bash scripts/run_moe_head_ablation.sh --python "$PY" --seeds 2026 \
    --arms H5,H4_K2,H4_K8,H4_T05,H4_T2,H4_GH16,H4_GSAMPLE,H4_GROUPED,H4_UNIT,H4_DIV,H4_BAL,H4_DIVBAL

# 阶段 3：核心臂扩到三个 seed（2026 已完成的自动跳过；消融按预算补充）
bash scripts/run_moe_head_ablation.sh --python "$PY" --seeds 2026,1024,2027 \
    --arms H0,H1,H2,H3,H4,H5
bash scripts/run_moe_head_ablation.sh --python "$PY" --seeds 2026,1024,2027 \
    --arms H4_DIV,H4_BAL,H4_DIVBAL,H4_GROUPED,H4_UNIT
```

- 启动器默认 `--gpus auto`（显存 ≥16000 MiB 且利用率 ≤15%），也可 `--gpus 0,1`；`--checkpoint-path` 默认 `./checkpoints/MoE_Head`；`--protocol fast`、`--lambda-u 1.0`。
- 运行目录 `<checkpoint-path>/FixMatchMoE/Ep75bs4_flare22_seed<seed>_label10/thresh0.95_FixMatchMoE_<ARM>_<DATASET>_seed<seed>/`（`epoch_metrics.csv`、`summary.json`、`log/`、`latest.pth`、`ep*_m*_ema*.pth`）；汇总 `summaries/<exp>.json`、`ablation_logs/<exp>.log`、报告 `moe_head_<DATASET>_seeds<S>.md`。
- 报告列：`Best mDice (Model/EMA)`、`Primary mDice`、`Last mHD95 (EMA)`、`Head Params`、`Alpha Entropy`、`Alpha Max Share`、`Head Corr Mean`、`Head WCos Mean`、`Select rate`、`FG share`、`Train Time`、`Epochs`、`Status`；`Across seeds` 表给出 `OK` 运行的均值±样本标准差。H0 的 alpha/头间列为 `-`，`Select rate`/`FG share` 有值。真实运行前先 `--dry-run`；失败/中断的运行保留，重跑按 `latest.pth` 续训，完成后由启动器跳过。

### 12.4 冒烟与探针命令

实际命令与输出见记录；以下为脚本接口（以 `--help` 为准）：

```bash
# 冒烟：A–F 六组；--with-data 使用真实 FLARE10 批次；--with-probe 运行 F 组探针校验
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 "$PY" scripts/smoke_moe_head.py \
    --device cpu --seeds 2026,2027,2028,2029,2030 --with-data --with-probe --out results/moe_head_smoke/

# 路由探针：随机模型 / 零假设（α 均匀、无输入依赖）
"$PY" scripts/analyze_moe_routing.py --random --cli_dataset FLARE10 --device cpu \
    --source synthetic --synthetic iid --gate-mode init --out <dir>

# 路由探针：结构化合成特征 + 手工门控（已知模式校验）
"$PY" scripts/analyze_moe_routing.py --random --cli_dataset FLARE10 --device cpu \
    --source synthetic --synthetic structured --gate-mode handset --out <dir>

# 路由探针：训练检查点（H4/H5；--source data 读 split 的 labeled_h5 中心裁剪）
"$PY" scripts/analyze_moe_routing.py --checkpoint <run>/latest.pth --cli_dataset FLARE10 \
    --split val --limit <N> --device cpu --out <dir>
```

- 探针范围与限制：探针面向 MoE 头（`avg`/`concat`/`split`/`adaptive`）；`--head single`/H0 检查点没有专家与门控，脚本以明确错误退出。`--gate-mode auto` 只在 `--random` + 合成结构化 + `adaptive` 时启用 handset，非 adaptive 臂自动退回 `init`；非 adaptive 臂仍可测头间分化/区域 logits，但没有 `alpha`/路由判定（`passed=False` 属预期）。`gate_scope=sample` 的 patch 内体素 shuffle 恒为 0（构造性质），探针未实现跨样本置换；该臂的输入相关性应看 `alpha` 跨样本 std 与训练期 `alpha_std_mean`/跨 seed 证据（§4.2）。`--cli_dataset` 也可写作 `--dataset`（别名）。
- 探针检查点：`--checkpoint` 由 `moe_config` 重建头并加载 `state['model']`（`moe_config` 优先）；`--head/--num_heads/...` 只在检查点无 `moe_config` 或 `--random` 时回退（无 `moe_config` 的单头可由 `classifier.weight` 推断）。`latest.pth` 含 `moe_config`/`head`；`ep*_m*_ema*.pth` 只含权重，须显式给头参数。
- 探针 `--gate-mode auto|init|handset|random`（`handset` 把门控行设为已知通道：头 0 梯度、头 1 局部均值、头 2 局部 std、头 3 前景掩码；`init` 为零假设；`random` 为随机非零门控）与 `--source data|synthetic`、`--synthetic structured|iid`、`--handset-std`、`--synthetic-shape`、`--synthetic-seed`、`--crop D,H,W`、`--seed`、`--gate-random-std`、`--base_dir`、`--no-shuffle`、`--no-save-png` 为相对规格的补充参数；`--source data` 为确定性中心裁剪，`--source synthetic` 生成椭球 GT+带纹理亮前景。输出（JSON+MD）：`alpha` 均值/std/熵/份额、跨体素 std、`max|α−1/K|`、shuffle 前后 `mean|Δα|`、门控权重范数；6 邻域区域（边界/内部/背景）的 `alpha` 均值与计数；`alpha_k` 与梯度/局部 std/局部均值的 Pearson+Spearman（跨 patch 汇总的体素级）；逐头权重余弦、logit 相关、argmax 一致率、logit std；`checks` 块（uniform/gate-zero/shuffle-zero/known-pattern）；`alpha_maps.npz` 与中切片 PNG。
- 数据：`--source data` 读该 split 的 `labeled_h5` 体数据做确定性中心裁剪（不经过 SemiOrgan）；`--source synthetic` 生成椭球 GT+带纹理亮前景；`--random` 用于零假设校验。区域/代理/置换的具体实现以脚本为准；§4 是协议要求，若实现细节不同，记录中列明并以实现为准。

- 复现清单：提交号 `29fd0f1`/`9675eb7`/`c64e8cc`/`9d1235d`（见记录）+ 运行目录 `code/` 副本与运行戳、每个 run 的 arm/seed/实际命令行/GPU/summary/report；FLARE10 划分与 `configs/flare/flare10.yaml`、验证集固定 20 例；环境 `10.20.49.124`、`/home/hongyu/OpenSSSS4MI`、`ecai`、torch 2.10+cu128、8×RTX 4090；两文档同步到服务器 `/home/hongyu/OpenSSSS4MI/docs/` 并保持 LF。文档与代码不一致以代码为准。
