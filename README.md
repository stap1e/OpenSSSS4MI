# OpenSSSS4MI

**Open Semi-Supervised Semantic Segmentation for 3D Medical Imaging**

OpenSSSS4MI is a lightweight, high-throughput PyTorch framework for 3D semi-supervised multi-organ medical image segmentation. It provides standardized dataset splits, 3D U-Net backbones, FixMatch-based semi-supervised training, and sliding-window 3D evaluation (Dice & HD95) across AMOS, FLARE22, and Synapse benchmarks.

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
│   ├── amos/           # amos80.yaml, amos120.yaml, amos240.yaml
│   ├── flare/          # flare5.yaml, flare10.yaml, flare20.yaml, flare40.yaml, flare60.yaml
│   └── synapse/        # syp1.yaml, syp2.yaml, syp4.yaml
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

All presets are registered in [utils/datasets.py](utils/datasets.py) and paired with YAML configs under `configs/`:

| `--cli_dataset` | Classes (`nclass`) | Labeled | Unlabeled (`--num`) | `crop_size` | `val_patch_size` | Epochs | Batch Size (L+U) | Config |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `AMOS80` / `AMOS120` / `AMOS240` | 16 (15 organs) | 80 / 120 / 240 | 1200 | `64×128×128` | `64×160×160` | 150 | 4 + 4 | `configs/amos/amos{80,120,240}.yaml` |
| `FLARE5` / `FLARE10` / `FLARE20` / `FLARE40` / `FLARE60` | 14 (13 organs) | 5 / 10 / 20 / 40 / 60 | 2000 | `64×128×128` | `64×128×128` | 75 | 4 + 4 | `configs/flare/flare{5,10,20,40,60}.yaml` |
| `SYP1` / `SYP2` / `SYP4` | 14 (13 organs) | 1 / 2 / 4 | 14 | `64×128×128` | `64×128×128` | 3000 | 1+1 / 2+2 / 4+4 | `configs/synapse/syp{1,2,4}.yaml` |

> Default `base_dir` and `checkpoint_path` paths in [utils/datasets.py](utils/datasets.py) and [utils/defaults.py](utils/defaults.py) point to a local server path (`/data/lhy_data/...`). Override them via `--base_dir` and `--checkpoint_path` (or update the defaults for your machine).

---

## Quick Start

### Single Run

```bash
python semi/FixMatch.py \
    --cli_dataset FLARE20 \
    --base_dir /path/to/FLARE22-320 \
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
bash scripts/FixMatch.sh 0 /path/to/checkpoints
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
- **Outputs**: Each run saves artifacts under `<checkpoint_path>/FixMatch/Ep<E>bs<B>_<dataset>_seed<S>_label<L>/thresh<T>_<exp>/`:
  - `latest.pth` — full resumable training state (`model`, `model_ema`, `optimizer`, `scaler`, epoch/best metrics)
  - `ep<E>_m<dice>_ema<ema_dice>.pth` — best model checkpoints
  - `log/` — text training log and TensorBoard events (`tensorboard --logdir <checkpoint_path>`)
  - `code/` — automatic snapshot of `utils/`, `configs/`, `models/`, and `scripts/`
- **Automatic Resume**: Re-running with the same experiment path automatically resumes from `latest.pth` if present.

---

## Acknowledgements

- 3D U-Net components in [models/model.py](models/model.py) build upon the architecture of [Attention-Gated-Networks](https://github.com/ozan-oktay/Attention-Gated-Networks).
- 3D intensity augmentations in [utils/transform_3d.py](utils/transform_3d.py) are adapted from DKFZ's medical image augmentation utilities (Apache-2.0).
