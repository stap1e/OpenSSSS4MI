# OpenSSSS4MI

**Open Semi-Supervised Semantic Segmentation for 3D Medical Imaging**

OpenSSSS4MI is a lightweight, high-throughput PyTorch framework for 3D semi-supervised multi-organ medical image segmentation. It provides standardized dataset splits, 3D U-Net backbones, FixMatch-based semi-supervised training, and sliding-window 3D evaluation (Dice & HD95) across AMOS, FLARE22, and Synapse benchmarks.

---

## Key Features

- **3D Semi-Supervised Segmentation (`FixMatch`)**: Student–Teacher EMA pseudo-labeling with weak/strong 3D consistency regularization, supervised CE + vectorized Soft Dice loss, and optional `--asU` mode.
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
│   └── FixMatch.sh     # Multi-seed / multi-dataset launch script with NUMA binding
├── semi/
│   └── FixMatch.py     # FixMatch 3D training & validation entry point
└── utils/
    ├── classes.py      # Organ class definitions (AMOS, FLARE22, Synapse, etc.)
    ├── compute.py      # Hardware/run-stamp & compute reporting utilities
    ├── datasets.py     # Preset dataset registry (DATASET_CONFIGS)
    ├── defaults.py     # Default checkpoint path, device, seed, determinism
    ├── efficient.py    # SemiOrgan dataset, hyperslab crop, TwoStreamBatchSampler
    ├── model_process.py# Weight initialization & legacy U-Net blocks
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

[scripts/FixMatch.sh](scripts/FixMatch.sh) runs multiple seeds and datasets sequentially with automatic NUMA CPU/memory binding:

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
| `--compute_hd95` / `--no-compute_hd95` | `--compute_hd95` | Compute HD95 in addition to Dice on the last 3 validation epochs. |
| `--loss_u_weight` | `0.1` | Weight applied to the unlabeled consistency loss. |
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
