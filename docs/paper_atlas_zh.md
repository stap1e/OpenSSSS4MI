# OpenSSSS4MI 论文图解

[项目首页](../README.md) · [配置手册](setup_zh.md) · [实验命令](research_guide_zh.md) · [七页可编辑源图](figures/paper/paper-figures.drawio) · [十页研究流程图](figures/research.drawio) · [三页分类头流程图](figures/classification_heads.drawio)

读图时先选一个问题。想知道伪标签如何参与训练，看图 1 和图 6。想区分特征与分类头的作用，看图 2 至图 4 和图 7。想研究同一套网络多算一次的价值，看图 5。

图中的切片、器官轮廓、预测和置信度由[数值体模](../scripts/paper_figures/phantom.py)合成，只解释张量的空间对应关系。图 4C、图 5C 与图 7C 引用仓库的实验记录，图 6C 为手算示例。七张图展示不同对照，不能拼成一套同时启用的训练方法。

## 01　FixMatch 如何把弱视图的预测传到强视图

![有标签与无标签样本，学生和 EMA 教师，以及两项损失](figures/paper/01-fixmatch.svg)

**A**　从同一无标签裁块得到弱视图和强视图，保持体素对应。有标签图像送入学生，真值留给监督损失。

**B**　蓝色学生接受反向传播。橙色教师在无梯度模式下预测，学生优化器完成一步后再更新教师。U 形结构中的数字是通道数，同尺度虚线表示跳连。设更新步从 0 起算，教师系数为 $a_t = \min(1-1/(t+1),0.996)$。

**C**　对有效体素集合 $V$，以 $q_i$ 表示教师最大类别概率，$\hat y_i$ 表示对应类别，$z_i$ 表示学生强视图 logits。常规 FixMatch 的无监督项为

$$
\mathcal L_U = \frac{\sum_{i\in V} \mathbf 1[q_i\ge\tau]\,\mathrm{CE}(z_i,\hat y_i)}{\max(1, |V|)}.
$$

如果 100 个有效体素中只有 20 个入选，每个入选体素的 CE 都是 0.5，那么无监督项为 0.1。其余条件相同时，覆盖率减半会让这个损失也减半。比较不同阈值时，同时记录入选率、前景占比和梯度范数。

[训练步 `_step_ema_teacher`](../utils/semi_runner.py) · [教师系数 `teacher_decay`](../utils/fixmatch_protocol.py) · [原流程图](figures/fixmatch.svg)

## 02　GradPath 如何区分特征更新和分类头更新

![上排画共同前向，下排从损失向左画反向梯度，红色短杠表示截断](figures/paper/02-gradpath.svg)

**上排从左向右读，下排从右向左读。** 用 $\theta$ 表示编码器与解码器参数，用 $W,b$ 表示最后一层卷积。下表中的 $g_U$ 已含无监督损失权重，每列只讨论对应参数。

| 模式 | 强视图的分类运算 | 特征网络 | 分类头 |
| --- | --- | --- | --- |
| R0 | `head(f)` | $g_L+g_U$ | $g_L+g_U$ |
| R1 | `conv(f, W.detach(), b.detach())` | $g_L+g_U$ | $g_L$ |
| R2 | `head(f.detach())` | $g_L$ | $g_L+g_U$ |

R1 中即使 $W$ 对优化器的这部分梯度为零，输入梯度依然包含 $W^\top \partial\mathcal L_U/\partial z$。R2 则保留了无监督项对 $W,b$ 的导数。三组有标签分支均完整训练。结论限于梯度通路，不能由此断言某层已经饱和。

[路由函数 `forward_student_with_u_grad_path`](../semi/FixMatchGradPath.py) · [自动微分测试](../tests/test_fixmatch_grad_path.py) · [原流程图](figures/gradpath.svg)

## 03　MoE 的四个头怎样合成一个预测

![同一体素的 16 维向量分给四个线性头和一条平行的门控支路](figures/paper/03-moe.svg)

**A**　方框标出空间位置，每个体素有一个 16 维解码特征。**B**　H4 的四个全通道线性专家各输出 14 个 logits，门控同时读入同一个特征，沿专家维计算 softmax。**C**　先按权重融合 logits，再沿类别维计算 softmax。两次归一化处理不同维度。

$$
z_k=W_k f+b_k,\qquad \alpha=\operatorname{softmax}((Uf+c)/T), \qquad z=\sqrt{K}\sum_{k=1}^{K}\alpha_k z_k.
$$

图中采用 FLARE10、`full`、`variance`、`voxel` 和 $K=4$。因此比例系数为 2。零初始化门控令四个初始权重均为 0.25。H1 与 H4 在这一刻输出相同，训练后能否分化要看证据。

| 对照 | 想分离的因素 | 首先要查什么 |
| --- | --- | --- |
| H0 / H1 | 单头与固定平均 | 初始 logits 尺度、入选率 |
| H1 / H4 | 固定权重与输入相关权重 | `alpha_std_mean`、专家输出一致率、验证结果 |
| H4 / H5 | 辅助正则 | 多样性、均衡项及各自消融 |

头编号没有预设的器官或边界含义。先做特征打乱、路由变化和专家一致性检查，再讨论分工。H2 拼接投影与 H3 分组求和另见设计表。

[`MoEHead.forward`](../models/moe_head.py) · [路由探针](../scripts/analyze_moe_routing.py) · [实验设计](MOE_HEAD_EXPERIMENT_DESIGN.md) · [冒烟记录](MOE_HEAD_EXPERIMENT_RECORD.md)

## 04　SCD 如何拆分方向、范数和尺度

![余弦分类头的向量几何，四种头的公式和早期入选率柱状图](figures/paper/04-scd.svg)

A0 是带偏置的线性头。A1 只归一化类别权重。A2 额外归一化特征、移除偏置并固定尺度，A3 让正尺度可学习。图 B 按研究方案画出初始尺度 8，运行时可改。比较 A1 与 A2 时，三个因素发生了变化，单靠这个差值无法把变化归到特征范数。

**图 C 的两种颜色代表两个统计窗口。** 以 A3 初值 8 为例，随机初始化时入选率为 0.1%，前 25 步入选率为 66%，其中前景占比为 0%。初值 16 和 30 在随机初始化时已有 15% 和 42% 的体素凭随机方向越过阈值。数值为 2026-12-17 用修正后的统计复测的结果（种子 2026，τ = 0.95）。应先核对入选类别构成，再比较分割指标。接受率匹配只控制总体覆盖量，仍可能留下器官比例和空间分布差异。

[短探针复测表（第 3.1 节）](SCD_HEAD_STAGE1_EXPERIMENTS.md) · [A0–A3 映射](../utils/scd_arms.py) · [接受率匹配](../scripts/scd_acceptance_match.py) · [梯度测试](../tests/test_scd_head.py)

## 05　LoopUNet 的第二轮到底读到了什么

![两次完整编解码器串联、参数共享控制和第 75 轮的三个验证点](figures/paper/05-loopunet.svg)

直接循环模式先做一次入口映射，再令 $h_t=D(E(h_{t-1}))$。每轮保留自己的跳连。图中第二轮接收第一轮输出的 16 通道解码特征，只有最后一轮连接分类头。两步 R2 共享主体，R2U 使用两套独立主体。

**图 C 只摘录三组全监督运行。** FLARE10、10 例标注、20 例验证、seed 2026。第 75 轮的验证 mDice 分别为 R0 74.035%、R2 76.319%、R2U 75.794%。同深度的 R2 比 R2U 高 0.525 个百分点。R0 与 R2 的入口结构也有差异。单个种子无法估计跨种子方差，额外增加推理深度需要独立评估。

这里的 R2 表示两轮共享网络。图 2 的 R2 表示无监督梯度只更新头部。记录结果时建议写全 `LoopUNet/R2` 与 `GradPath/R2`。

[直接循环实现](../models/recurrent_unet_3d.py) · [完整结果、逐器官曲线和区间](loop_unet_flare10_results.md) · [原流程图](figures/loopunet.svg)

## 06　阈值选择与体素加权有什么不同

![共同的教师信号、硬门限与线性斜坡，以及每类阈值搜索算例](figures/paper/06-selection.svg)

**图 B** 使用同一组合成置信度。固定阈值设为 0.95，Voxel Detox 的可选宽门控取 $w=\operatorname{clip}((q-0.75)/0.20,0,1)$。例如 $q=0.85$ 时，硬门限权重为 0，线性权重为 0.5。图中只比较门控，未叠加分歧抑制、边界裁剪或远背景调整。

**图 C** 是单独的 ThreshGuide 算例。某类有 3 个真值体素，按置信度从高到低排列，候选前缀依次得到 1、2、2、3、3 个真阳性。取前四个时 Dice 为 $6/7$，最优候选阈值为 0.82。置信度相同的样本必须一起计算。当前步使用更新前的阈值，新候选经平滑和限幅后用于下一步。缺少有效候选的类别保留原值。

[线性门控](../semi/experiments/common/voxel_detox.py) · [阈值搜索](../semi/thresholds.py) · [更新时机](../semi/ThreshGuide.py)

## 07　CIGG 把无监督梯度送进特征之前做了什么

![无监督特征梯度的来源、四种处理，以及保持不变的量](figures/paper/07-cigg.svg)

**A　青色箭头从右向左读。** 设强视图 logits 为 $z$，无监督损失在它上面留下误差 $e=\partial\mathcal L_U/\partial z$。分类头是逐体素的线性映射 $z=Wf+b$，所以到达解码器特征的梯度是 $g_f=W^\top e$。类方向相关或类权重范数悬殊时，这个映射在不同方向上的放缩并不相同。监督分支不经过这条路径。

**B　四种处理只替换这一处梯度。**

| 臂 | `--u_grad_mode` | 进入解码器特征的无监督梯度 | 要分离的因素 |
| --- | --- | --- | --- |
| B0 | `original` | $W^\top e$ | 对照，FixMatch 原步 |
| B1 | `norm` | $W^\top e/\lVert W^\top e\rVert$ | 只改范数 |
| B2 | `precond` | $\hat W^\top Ae$，$A=(\hat W\hat W^\top+\varepsilon I)^{-1/2}$ | 类空间预条件，$\hat W$ 为单位化后的类权重 |
| B3 | `precond_match` | $\lVert W^\top e\rVert/\lVert\hat W^\top Ae\rVert\cdot\hat W^\top Ae$ | B2 的方向配上 B0 的逐体素范数 |

**C　保持不变的量，以及先读的数字。** 前向预测、监督梯度以及无监督损失给分类头自身的梯度都与 FixMatch 逐位相同，B0 的训练步就是 FixMatch 的步。右下角是 FLARE10 前 25 步、B0 对照的诊断均值（[记录](CIGG_EXPERIMENTS.md)）：只去掉类权重范数几乎不转动这段梯度（余弦 0.99），完整预条件把它转开约 37°（余弦 0.80），范数降到原来的 24%。这是初始化附近的快照，不是训练结论。

这个度量变换是候选的预条件子，不是自然梯度：$A$ 不含 Fisher 信息。B2 同时改变方向和范数，B3 保留范数，B1 只保留方向，三者用来区分方向改善与有效学习率的变化。

[处理函数 `treat_gradient`](../utils/cigg.py) · [训练入口](../semi/FixMatchCIGG.py) · [实验文档](CIGG_EXPERIMENTS.md) · [流程图](figures/cigg.svg)

<a id="editing"></a>

## 编辑、导出与复核

- **手动编辑**　在 diagrams.net 打开 [paper-figures.drawio](figures/paper/paper-figures.drawio)。每页可分别改标题、箭头、图例和参数。合成切片与特征块是独立嵌入素材。保存后请逐页导出对应同名 SVG，保留白底，导出全部内容。GitHub 与本地浏览页读取这些 SVG。
- **代码生成**　以下命令把新图写入 `build/paper/`，避免覆盖手工改图。生成器使用固定随机种子，图 4 和图 5 的数值为文档快照。更新实验记录时，同步修改 [build.py](../scripts/paper_figures/build.py) 的 `cosine`、`loop` 与 `cigg`，逐项核对后再替换正式文件。手动编辑和脚本生成是两种维护方式，彼此不会自动回写。
- **离线快照**　`docs/index.html` 读取本地 SVG。[export_atlas.py](../scripts/paper_figures/export_atlas.py) 生成单文件：把页面里空对象 `assets` 换成"相对路径 → data URI"的映射（七张论文图、十三张流程图和三个 Draw.io 文件），并把实验手册、环境说明和本文内嵌为下载链接；页内的 `res()` 会优先使用内嵌资源。只依赖 Python 标准库。
- **流程图维护**　[render_research_diagrams.py](../scripts/render_research_diagrams.py) 生成两本 Draw.io：十页研究流程图（[research.drawio](figures/research.drawio)）和三页分类头流程图（[classification_heads.drawio](figures/classification_heads.drawio)）。新旧两套图源文件互相独立。

```bash
python -m pip install -r requirements-figures.txt
python scripts/paper_figures/build.py
# Check the figures and indexes currently in the repository
python tests/test_paper_figures.py
# One HTML file with every figure, Draw.io book and guide inside
python scripts/paper_figures/export_atlas.py build/OpenSSSS4MI-atlas.html
# Optional export using Inkscape
inkscape build/paper/03-moe.svg --export-filename=build/paper/03-moe.pdf
inkscape build/paper/03-moe.svg --export-width=3600 --export-filename=build/paper/03-moe.png
```

用于论文时，请在图注中保留示意图标识。替换为真实预测时，使用有权公开的去标识化数据，并记录病例、切片位置、模型和检查点的对应关系。
