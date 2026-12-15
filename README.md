# OpenSSSS4MI

**Open Semi-Supervised Semantic Segmentation for 3D Medical Imaging**

OpenSSSS4MI is a lightweight, high-throughput PyTorch framework for 3D semi-supervised multi-organ medical image segmentation. It provides standardized dataset splits, 3D U-Net backbones, FixMatch-based semi-supervised training, and sliding-window 3D evaluation (Dice & HD95) across AMOS, FLARE22, and Synapse benchmarks.

---

## 六个研究方向与快速验证

所有示例从仓库根目录执行。首次使用请查看[本地配置](#local-configuration)。仓库仅发布示例 YAML，正式实验参数保存在 Git 忽略的同名本地文件中。

从这里进入 [中文实验手册](docs/research_guide_zh.md)。先选研究问题，再选择训练入口。下表按使用场景排列，各行可以独立使用。原有 [FixMatch 快速开始](#quick-start) 和 CPS、GradPath 训练入口保持不变。

| 研究问题 | 入口 | 核心实现 |
|---|---|---|
| U-Gain · 无标签收益来自剂量、语义还是更新方向？ | [单因素训练](semi/experiments/train_u_gain.py) · [机制干预](semi/experiments/train_u_mech.py) | [无监督项](semi/experiments/common/u_term.py) · [梯度与目标干预](semi/experiments/common/umech_v2.py) |
| SGDyna · 同一个模型状态下，哪种梯度更新有用？ | [离线诊断](semi/experiments/sgdyna_diagnostics.py) · [训练干预](semi/experiments/sgdyna_harness.py) | [反事实 AdamW](semi/experiments/sgdyna/optimizer_counterfactual.py) · [实验表](semi/experiments/sgdyna/registry.py) |
| Foreground Erosion · 哪些前景体素被遗忘，哪些区域在扩张？ | [病例与时序分析](invest/probe_train_h5.py) · [压力测试](invest/stress_test_anti_erosion.py) | [迁移矩阵与锚点历史](invest/train_h5_metrics.py) |
| ThreshGuide · 如何按器官校准伪标签阈值？ | [训练](semi/ThreshGuide.py) · [消融](semi/ThreshGuide_ablation.py) | [共享 Dice 阈值搜索](semi/thresholds.py) |
| Voxel Detox · 哪些体素的梯度值得抑制？ | [训练](semi/FixMatch_detox.py) · [离线评估](semi/experiments/eval_fixmatch_detox_offline.py) | [门控、分歧与梯度裁剪](semi/experiments/common/voxel_detox.py) |
| LoopUNet · 循环深度和独立参数各贡献多少？ | [训练](methods/LoopUNet.py) · [逐轮评估](scripts/eval_recurrent_unet_steps.py) | [循环网络](models/recurrent_unet_3d.py) · [容量对照](models/unet_3d_capacity.py) |

### 第一次使用

在仓库根目录操作。先按 [Installation](#installation) 安装基础依赖，再安装研究分析与测试依赖。以下命令不会启动正式训练。

```bash
python -m pip install -r requirements-research.txt
export OPENSSSS_CKPT="./checkpoints"
export PYTHONPATH="."
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 python -m pytest -q tests semi/experiments/tests
python semi/ThreshGuide.py --cli_dataset FLARE10 --help
bash semi/scripts/run_umech_v2.sh --list
bash scripts/run_loop_unet.sh --arms L1,L2 --device cuda:0 --cli_dataset FLARE10
```

新研究入口默认写入 `checkpoints/`，可用环境变量 `OPENSSSS_CKPT` 或训练参数 `--checkpoint_path` 指定其他位置。分析结果通常位于 `results/` 或由 `--out` 指定。基线的默认输出也是 `./checkpoints`，做配对实验时请显式给双方传入相同的根目录和不同的 `--exp`。批量脚本沿用部分原实验的 GPU 编号、NUMA 拓扑及数据目录，换机器前请先看[迁移说明](docs/research_guide_zh.md#迁移边界与复现建议)。

本仓库提供算法、诊断、对照和测试。数据、模型权重、历史运行状态和患者级结果需单独准备。历史实验假设不能当作这里已经复现的性能结论。

---

## Research Roadmap

Our research follows a progressive, evidence-driven 4-stage pipeline — starting from a strong baseline, dissecting gradient dynamics, exploring orthogonal masking mechanisms, and synthesizing a principled SSL algorithm without blind module stacking:

```mermaid
flowchart TD
    S1("<b>Stage 1 · Strong Baseline</b><br/>EMA · CPS · GALoss<br/><i>确定最合适的基本学习系统</i>")
    S2("<b>Stage 2 · Gradient Mechanism</b><br/>正确监督 · 缺失监督 · 真实数据覆盖<br/><i>研究什么梯度值得学习</i>")
    S3A("<b>Stage 3A · Target Masking</b><br/><i>改变模型应该学习什么</i>")
    S3B("<b>Stage 3B · Evidence Masking</b><br/><i>改变模型依靠什么学习</i>")
    S4("<b>Stage 4 · New SSL Algorithm</b><br/><i>根据实验结果选择有效机制，不预先堆叠模块</i>")

    S1 --> S2
    S2 --> S3A
    S2 --> S3B
    S3A --> S4
    S3B --> S4

    classDef stage1 fill:#EEF6FF,stroke:#3B82F6,stroke-width:1.5px,color:#1E3A8A;
    classDef stage2 fill:#ECFEFF,stroke:#0891B2,stroke-width:1.5px,color:#164E63;
    classDef stage3a fill:#F5F3FF,stroke:#7C3AED,stroke-width:1.5px,color:#4C1D95;
    classDef stage3b fill:#FFF7ED,stroke:#EA580C,stroke-width:1.5px,color:#7C2D12;
    classDef stage4 fill:#ECFDF5,stroke:#059669,stroke-width:2px,color:#064E3B;

    class S1 stage1;
    class S2 stage2;
    class S3A stage3a;
    class S3B stage3b;
    class S4 stage4;
```

| Stage | Focus | Core Elements | Core Question / Goal |
| :---: | :--- | :--- | :--- |
| **Stage 1** | **Strong Baseline** | `EMA` · `CPS` · `GALoss` | 确定最合适的基本学习系统 *(Establish the strongest foundational SSL system)* |
| **Stage 2** | **Gradient Mechanism** | 正确监督 · 缺失监督 · 真实数据覆盖 | 研究什么梯度值得学习 *(Understand which supervision gradients are worth learning)* |
| **Stage 3A** | **Target Masking** | 输出 / 标签空间掩码机制 | 改变模型应该学习什么 *(Control what targets the model should learn)* |
| **Stage 3B** | **Evidence Masking** | 输入 / 特征证据掩码机制 | 改变模型依靠什么学习 *(Control what visual evidence the model relies on)* |
| **Stage 4** | **New SSL Algorithm** | 基于实验证据的机制组合 | 根据实验结果选择有效机制，不预先堆叠模块 *(Synthesize verified mechanisms cleanly)* |

---

## Key Features

- **3D Semi-Supervised Paradigms**:
  - **FixMatch (`ema_teacher`)** — Student–Teacher EMA pseudo-labeling with weak/strong 3D consistency (`semi/FixMatch.py`).
  - **CPS (`cps`)** — Original Cross Pseudo Supervision between two differently initialized 3D U-Nets without confidence thresholding, single-model evaluation (`semi/CPS.py`).
  - **NoTS (`no_ts`)** — Not Teacher-Student single-model FixMatch where the student itself generates pseudo labels on weak views to supervise strong views (`semi/NoTS.py`).
- **High-Throughput GPU Training Pipeline**:
  - **Automatic Mixed Precision (`--amp`)**: Automatically selects `bfloat16` (or `float16` with `GradScaler`) for 3D convolutions while keeping softmax, CE/Dice losses, and volume reductions in `float32` for numerical stability.
  - **Merged Student Forward Pass**: Concatenates labeled and strong-augmented unlabeled batches in a single forward pass (valid under sample-independent `InstanceNorm3d`) to improve GPU utilization.
  - **Batched GPU 3D Strong Augmentations (`--gpu_aug`)**: Runs multiplicative brightness, contrast, gamma (with statistics retention), and 3D coarse dropout directly on GPU tensors.
  - **Fast HDF5 I/O & RAM Preloading**: Reads only the cropped 3D hyperslab from disk when uncached, or preloads splits into RAM when within `SEMIORGAN_CACHE_GB` (default `16` GB).
  - **Low-Overhead Training Loop**: Vectorized EMA updates (`torch._foreach_*`), fused `AdamW` on CUDA, deferred scalar logging (`LOG_EVERY=100`), non-blocking H2D copies, and chunked sliding-window 3D inference with adaptive OOM halving.
- **Extensible 3D Model Library**: Includes `unet_3D_wtcls` (default), `unet_3D_wtcls_deep`, `unet_3D_mt`, `unet_3D_diffusion`, `unet_3d_skcdf`, `SemiMoHSegmentor`, and `FusionReconUNet` in [models/model.py](models/model.py).

---

## Repository Structure

```text
OpenSSSS4MI/
├── configs/
│   ├── amos/           # amos80.example.yaml and other presets
│   ├── flare/          # flare10.example.yaml and other presets
│   └── synapse/        # syp1.example.yaml and other presets
├── models/
│   └── model.py        # 3D U-Net & semi-supervised segmentation architectures
├── scripts/
│   ├── FixMatch.sh              # Multi-seed / multi-dataset launch script with NUMA binding
│   └── run_flare10_ablation.sh  # Auto GPU-selecting launcher for FixMatch / CPS / NoTS ablation
├── semi/
│   ├── FixMatch.py              # EMA Teacher baseline thin entrypoint
│   ├── CPS.py                   # Original CPS thin entrypoint (no conf thresh, single-net eval)
│   └── NoTS.py                  # Not Teacher-Student thin entrypoint (student weak->strong)
└── utils/
    ├── classes.py      # Organ class definitions (AMOS, FLARE22, Synapse, etc.)
    ├── compute.py      # Hardware/run-stamp & compute reporting utilities
    ├── datasets.py     # Preset dataset registry (DATASET_CONFIGS)
    ├── defaults.py     # Default checkpoint path, device, seed, determinism
    ├── efficient.py    # SemiOrgan dataset, hyperslab crop, TwoStreamBatchSampler
    ├── model_process.py# Weight initialization & legacy U-Net blocks
    ├── semi_runner.py  # Shared semi-supervised training/validation engine
    ├── transform_3d.py # 3D CPU/vectorized/GPU augmentations & tensor conversion
    ├── util.py         # Vectorized DiceLoss, logging helpers, AverageMeter
    └── val.py          # Chunked 3D sliding-window inference, Dice & HD95 metrics
```

---

## Installation

Python 3.10+ and PyTorch 2.x with CUDA are recommended.

```bash
pip install torch torchvision numpy scipy h5py pyyaml tqdm pillow einops tensorboard
```

*(Optional)* `opencv-python` can be installed if using `blur_3d` with OpenCV acceleration.

---

## Dataset Preparation

### Directory Layout

Each dataset directory (`--base_dir`) uses pre-processed `.h5` 3D volumes and split text files (one case ID per line, without the `.h5` suffix):

```text
<base_dir>/
├── labeled_h5/
│   ├── <case_id>.h5      # datasets: "image" (D, H, W), "label" (D, H, W)
│   └── ...
├── unlabeled_h5/
│   ├── <case_id>.h5      # dataset:  "image" (D, H, W)
│   └── ...
├── train_l.txt           # labeled training case IDs
├── train_u.txt           # unlabeled training case IDs
├── val.txt               # validation case IDs
└── test.txt              # test case IDs (optional)
```

### Built-in Dataset Presets

Run commands from the repository root. Put each dataset under the relative directory below, or pass a different directory with `--base_dir`.

| Dataset | Preset keys | Data directory | Example |
|---|---|---|---|
| AMOS | AMOS80, AMOS120, AMOS240 | `./data/AMOS` | [amos80.example.yaml](configs/amos/amos80.example.yaml) |
| FLARE22 | FLARE5, FLARE10, FLARE20, FLARE40, FLARE60 | `./data/FLARE22-320` | [flare10.example.yaml](configs/flare/flare10.example.yaml) |
| Synapse | SYP1, SYP2, SYP4 | `./data/Synapse` | [syp1.example.yaml](configs/synapse/syp1.example.yaml) |

### Local configuration

Only `*.example.yaml` templates are versioned under `configs/`. They use short smoke runs and placeholder voxel spacing. Before measuring performance, set the actual spacing, crop, validation patch, learning rate and training budget in a private copy. For example, to customize FLARE10 without overwriting an existing file, run

```bash
cp -n ./configs/flare/flare10.example.yaml ./configs/flare/flare10.yaml
git check-ignore ./configs/flare/flare10.yaml
```

Resolution order is explicit `--config` (where supported), local preset, then the matching example. Edit the local file only. Keep preset names and split sizes consistent. Save a separate copy of any local configuration before updating a checkout that still tracks real YAML files.

## Quick Start

### Single Run

```bash
python semi/FixMatch.py \
    --cli_dataset FLARE20 \
    --base_dir ./data/FLARE22-320 \
    --checkpoint_path ./checkpoints \
    --device cuda:0 \
    --seed 2026 \
    --exp FixMatch_FLARE20_seed2026
```

### Batch Launch Script (Linux)

Run the **FLARE10 (`seed=2026`)** 3-way ablation (`FixMatch` vs `CPS` vs `NoTS`) with automatic idle GPU selection, NUMA binding, and automatic Markdown comparison summary:

```bash
# Auto-pick up to 3 idle GPUs (default: FLARE10, seed=2026)
bash scripts/run_flare10_ablation.sh

# Manually specify 3 GPUs for parallel execution, or 1 GPU for queued execution
bash scripts/run_flare10_ablation.sh --gpus 0,1,2
bash scripts/run_flare10_ablation.sh --gpus 5

# Preview selected GPUs and commands without launching
bash scripts/run_flare10_ablation.sh --dry-run
```

[scripts/FixMatch.sh](scripts/FixMatch.sh) also supports multi-seed / multi-dataset FixMatch sweeps:

```bash
bash scripts/FixMatch.sh 0 ./checkpoints
```

### Key CLI Arguments & Environment Variables

| Option | Default | Description |
| :--- | :--- | :--- |
| `--cli_dataset` | *(required)* | Dataset preset key from `DATASET_CONFIGS` (e.g., `FLARE20`, `AMOS120`, `SYP1`). |
| `--base_dir` | preset default | Root directory containing `labeled_h5/`, `unlabeled_h5/`, and split `.txt` files. |
| `--config` | preset default | Path to YAML configuration file. |
| `--device` | `cuda:7` | Target CUDA device (e.g., `cuda:0`). |
| `--checkpoint_path` | default path | Root output directory for checkpoints, logs, and code snapshots. |
| `--exp` | `None` | Experiment tag appended to the run directory and log file name. |
| `--seed` | `2026` | Random seed for Python, NumPy, and PyTorch. |
| `--amp` / `--no-amp` | `--amp` | Enable/disable AMP mixed precision for training and validation. |
| `--amp_dtype` | `auto` | `auto` (prefers `bf16`, falls back to `fp16` + `GradScaler`), `bf16`, or `fp16`. |
| `--gpu_aug` / `--no-gpu_aug` | `--gpu_aug` | Run 3D strong augmentations batched on GPU instead of CPU workers. |
| `--pseudo_eval` / `--no-pseudo_eval` | `--pseudo_eval` | Temporarily disable Dropout (`eval()`) during `no_grad` pseudo-label generation in `NoTS` / `CPS`. |
| `--summary_file` | `None` | Optional extra JSON path to export run summary metrics for comparison reports. |
| `--compute_hd95` / `--no-compute_hd95` | `--compute_hd95` | Compute HD95 in addition to Dice on the last 3 validation epochs. |
| `--loss_u_weight` | `1.0` | Weight applied to the unlabeled consistency loss. |
| `--asU` / `--asU_time` | `False` / `0` | Treat labeled samples as unlabeled (EMA pseudo-labels) starting at `--asU_time`. |
| `--deterministic` | `False` | Enable deterministic cuDNN (disables `cudnn.benchmark`). |
| `SEMIORGAN_CACHE_GB` *(env)* | `16` | RAM budget (GB) for preloading dataset splits into memory (`0` disables preloading). |

---

## Validation, Outputs & Resuming

- **Validation Schedule**: Both student (`model`) and teacher (`model_ema`) are evaluated via chunked 3D sliding-window inference starting at 70% of total epochs (every epoch; Synapse starts at 85% every 2 epochs). Per-class and mean **Dice** are logged on every validation epoch; **HD95** is computed on the final 3 validation epochs.
- **Outputs**: Each run saves artifacts under `./checkpoints/FixMatch/Ep<E>bs<B>_<dataset>_seed<S>_label<L>/thresh<T>_<exp>/`:
  - `latest.pth` — full resumable training state (`model`, `model_ema`, `optimizer`, `scaler`, epoch/best metrics)
  - `ep<E>_m<dice>_ema<ema_dice>.pth` — best model checkpoints
  - `log/` — text training log and TensorBoard events (`tensorboard --logdir ./checkpoints`)
  - `code/` — automatic snapshot of `utils/`, `configs/`, `models/`, and `scripts/`
- **Automatic Resume**: Re-running with the same experiment path automatically resumes from `latest.pth` if present.

---

## Acknowledgements

- 3D U-Net components in [models/model.py](models/model.py) build upon the architecture of [Attention-Gated-Networks](https://github.com/ozan-oktay/Attention-Gated-Networks).
- 3D intensity augmentations in [utils/transform_3d.py](utils/transform_3d.py) are adapted from DKFZ's medical image augmentation utilities (Apache-2.0).
