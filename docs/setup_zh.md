# 从公开模板到可比较的实验

[项目首页](../README.md) · [论文图解](paper_atlas_zh.md) · [实验手册](research_guide_zh.md) · [配置注册表](../utils/datasets.py)

## 选环境

只看图可直接打开本地 `docs/index.html`。需要生成图时，用单独的 CPU 环境安装 [requirements-figures.txt](../requirements-figures.txt)。训练时先从 [PyTorch 安装页面](https://pytorch.org/get-started/locally/) 选择与平台、驱动匹配的 torch 和 torchvision 组合，再安装训练依赖。下面从仓库根目录执行。

```bash
python -m venv .venv
source .venv/bin/activate
# 在此执行所选平台的 PyTorch 安装命令
python -m pip install -r requirements.txt
python -m pip check
python -c "import torch, torchvision; print(torch.__version__, torchvision.__version__, torch.cuda.is_available())"
python scripts/check_presets.py
```

Windows PowerShell 激活环境可用 `.\.venv\Scripts\Activate.ps1`，把下文的 `export PYTHONPATH=.` 换成 `$env:PYTHONPATH = "."`。仓库中的 Bash 调度脚本面向 Linux，先看 dry-run 中的 GPU 编号、`taskset` 和路径。

[研究依赖](../requirements-research.txt) 已包含运行时、制图、表格和 pytest。OpenCV 是可选模糊后端，是否安装会影响增强实现，成对比较需保持一致。版本范围是安装建议。保存实际运行环境、Git 提交与驱动信息后再比较。

## 对齐数据和预算

| 预设 | 类别数含背景 | 默认 U 上限 | 根目录 |
| --- | ---: | ---: | --- |
| FLARE5 / 10 / 20 / 40 / 60 | 14 | 2,000 | `./data/FLARE22-320` |
| AMOS80 / 120 / 240 | 16 | 1,200 | `./data/AMOS` |
| SYP1 / 2 / 4 | 14 | 14 | `./data/Synapse` |

[加载器](../utils/efficient.py) 按清单顺序截取前 `labelnum` 个有标签病例和至多 `num` 个无标签病例。比较实验时保留清单的内容和顺序。共享半监督采样器每步取 B 个标注和 B 个无标注样本，每轮步数为实际 U 数量除以 B 后向下取整。全监督 LoopUNet 的每轮更新数另行指定。

| 清单 | 对应文件 | 必需字段 |
| --- | --- | --- |
| `train_l.txt`、`val.txt`、可选 `test.txt` | `labeled_h5/<id>.h5` | `image`、`label` 同形状 |
| `train_u.txt` | `unlabeled_h5/<id>.h5` | `image` |

每行一个病例 ID，不带扩展名。图像存为 D × H × W。先确认类别编码、裁块形状和体素间距。体素间距必须与预处理后数组轴顺序对应，HD95 尤其依赖这一点。

```bash
cp -n configs/flare/flare10.example.yaml configs/flare/flare10.yaml
git check-ignore configs/flare/flare10.yaml
python scripts/check_presets.py --dataset FLARE10
# 以下命令额外读取本地清单和 HDF5 文件头
python scripts/check_presets.py --dataset FLARE10 --data ./data/FLARE22-320
```

`--config` 可显式选择配置。缺省时先读同名本地 YAML，缺失才回退到公开模板。未传 `--dataset` 的检查器只检查公开模板。带 `--data` 时检查实际截取的 ID、清单交集、图像维度与标签形状，不读取全部体素。类别范围、物理间距和预处理质量仍需从数据源核实。

| 要核对的量 | 公开 FLARE10 模板 | 分类头研究记录的 FLARE10 |
| --- | --- | --- |
| 训练轮数 | 2 | 75 |
| 裁块 | 32 × 64 × 64 | 64 × 128 × 128 |
| 每条流的批量 | 2 | 4 |
| 教师阈值 | 0.90 | 0.95 |
| 学习率字段 | 0.001 | 0.1 |

右列对应 [MoE 记录的本地设置](MOE_HEAD_EXPERIMENT_RECORD.md)。运行 SCD 接受率匹配时，`yaml` 指实际读到的值。复现实验应先核对本地配置。不要把这张表的学习率直接套入全监督 LoopUNet，后者的实际优化器记录见[结果第 2 节](loop_unet_flare10_results.md)。

## 常用运行选项

| 参数 | 共享入口中的作用 |
| --- | --- |
| `--cli_dataset` / `--base_dir` / `--config` | 选择预设、数据目录、YAML。先给数据集别名再查看该入口的帮助 |
| `--device` / `--seed` / `--deterministic` | 默认设备 cuda:7，种子 2026。不同实验显式对齐设备和确定性设置 |
| `--amp_dtype` / `--no-amp` / `--no-gpu_aug` | fast 模式下调整混合精度或取消 GPU 增强 |
| `--loss_u_weight` / `--asU` / `--asU_time` | 默认 λ 为 1。额外打开 asU 后，到指定轮次会用伪标签替换有标签监督，图 1 描述关闭时的常规路径 |
| `--checkpoint_path` / `--exp` / `--summary_file` | 设置输出根目录、单次实验标签和附加摘要路径 |
| `--no-compute_hd95` | 跳过 HD95。默认在最后三个计划验证点计算，实际点数受总轮数限制 |

## 验证与续训

- **验证轮次**　[共享训练器](../utils/semi_runner.py) 从 0 编号。FLARE 和 AMOS 从 `int(0.7 × E)` 开始每轮验证，Synapse 从 `int(0.5 × E)` 开始只验证偶数索引。SYP1、SYP2、SYP4 的公开示例已设为 3 轮，首次验证在索引 2。旧的两轮私有配置仍会优先生效。
- **设备和内存**　显式指定 `--device cuda:0`。已有的 `CUDA_VISIBLE_DEVICES` 会影响设备映射。主机内存紧张时，设置 `export SEMIORGAN_CACHE_GB=0` 关闭预加载。默认缓存预算按数据拆分分别判断。
- **输出目录**　给每个协议、实验臂和种子单独的 `--exp`。共享训练器在相同路径找到 `latest.pth` 时会续训。开始新对照前核对配置、启动参数和旧目录是否一致。研究脚本可有自己的输出路径。
- **比较口径**　同时列出末轮 student、末轮 EMA、各自最佳及所在轮次。`best_mdice_primary` 取两条最佳记录中较大者。只在相同验证集和评估规则下报告逐器官 Dice 与 HD95。保留每轮日志，缺失的指标标为未记录。

```bash
export PYTHONPATH=.
python semi/FixMatch.py --cli_dataset FLARE10 --help
bash scripts/run_grad_path_ablation.sh --gpus 0 --python python --dry-run
bash scripts/run_scd_head_ablation.sh --gpus 0 --python python --dry-run
bash scripts/run_moe_head_ablation.sh --gpus 0 --python python --dry-run
bash scripts/run_cigg_ablation.sh --gpus 0 --python python --dry-run
```

诊断训练问题时先核对是否选错了协议。`reference` 保留原 FixMatch 的学生分开前向、FP32 和 CPU 增强。`fast` 可合并学生前向并使用混合精度和 GPU 增强。GradPath 使用自定义训练步，配对实验统一使用 `fast`。

[原配置与复现流程图](figures/workflow.svg) · [FixMatch 迁移核对](fixmatch_parity.md) · [分类头实验顺序](实验建议顺序.md)
