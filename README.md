<div align="center">

# OpenSSSS4MI

**Open Semi-Supervised Semantic Segmentation for 3D Medical Imaging**

A research-oriented PyTorch framework for 3D multi-organ segmentation, controlled semi-supervised experiments, and reproducible mechanism analysis.

![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch 2.x](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![3D segmentation](https://img.shields.io/badge/Task-3D%20Segmentation-087F70?style=flat-square)
![Research tracks](https://img.shields.io/badge/Research-7%20Tracks-7453B8?style=flat-square)

[Quick start](#quick-start) · [Research atlas](#research-atlas) · [Datasets](#dataset-preparation) · [Reproducibility](#reproducibility) · [中文实验手册](docs/research_guide_zh.md)

<img src="docs/figures/overview.svg" alt="OpenSSSS4MI research atlas: foundation and seven independent research tracks" width="100%" />

</div>

## Overview

OpenSSSS4MI investigates **what unlabeled data contributes to 3D segmentation**, how to control its gradients and pseudo-labels, and how to separate architectural capacity from recurrent computation. The repository contains baseline implementations, mechanism-level interventions, offline diagnostics and evaluation tools. The research tracks are independent, not a single stacked algorithm.

| Foundation | Research | Evaluation |
| :--- | :--- | :--- |
| 3D U-Net; EMA FixMatch, CPS, NoTS | Gradient routing, target semantics, stochastic dynamics, voxel selection, recurrent depth | Sliding-window Dice/HD95; paired experiments; logs and checkpoint analysis |
| AMOS, FLARE22, Synapse | Seven focused research tracks | Reference and fast execution protocols |

> **Scope.** This repository supplies code, example configurations and analysis tools. Training datasets, pretrained weights and historical experiment outputs are not bundled. No benchmark ranking or performance gain is claimed here. Example YAML files are smoke-test settings, not full training recipes.

## Quick start

### 1 · Create an environment

Python 3.10+ and a compatible PyTorch 2.x / torchvision pair are recommended. Use the [official PyTorch installation selector](https://pytorch.org/get-started/locally/) to install the correct build for your OS, driver and CUDA support; install both packages together before installing the remaining dependencies. The requirements specify broad compatibility ranges, not an environment lock or guaranteed compatibility matrix.

```bash
git clone https://github.com/stap1e/OpenSSSS4MI.git
cd OpenSSSS4MI
python -m venv .venv
source .venv/bin/activate        # Linux/macOS; Windows: .venv\Scripts\activate
# Install torch and torchvision using the official selector first.
python -m pip install -r requirements.txt
# Optional: research reports, plots, Excel and tests
python -m pip install -r requirements-research.txt
python -m pip check
python -c "import torch, torchvision; print(torch.__version__, torchvision.__version__, torch.cuda.is_available())"
```

For CUDA training, verify that the last value is `True`. Optional OpenCV acceleration: `python -m pip install opencv-python-headless` (do not install multiple OpenCV wheel variants in the same environment). Shell launchers below target Linux; on Windows, use Python entrypoints directly. Commands assume the repository root.

<a id="local-configuration"></a>

### 2 · Configure your dataset

Prepare the HDF5 data layout in [Dataset preparation](#dataset-preparation). Copy the example config **without overwriting an existing local recipe**:

```bash
cp -n configs/flare/flare10.example.yaml configs/flare/flare10.yaml
# Edit configs/flare/flare10.yaml for your real data and training budget.
git check-ignore configs/flare/flare10.yaml
```

The example uses 2 epochs, small crops and placeholder unit spacing; replace spacing before interpreting HD95. Explicit `--config` (where supported) overrides the local preset; otherwise the example is used when the local YAML is absent.

### 3 · Inspect and run

```bash
export PYTHONPATH=.
export OPENSSSS_CKPT=./checkpoints

# Inspection only: no training
python semi/FixMatch.py --cli_dataset FLARE10 --help
python semi/FixMatchGradPath.py --cli_dataset FLARE10 --help
bash semi/scripts/run_umech_v2.sh --list

# Actual GPU training: use an available device and a fresh experiment name.
python semi/FixMatch.py \
  --cli_dataset FLARE10 --base_dir ./data/FLARE22-320 \
  --protocol reference --device cuda:0 --seed 2026 \
  --loss_u_weight 1.0 --checkpoint_path ./checkpoints \
  --exp fm_flare10_reference_s2026
```

<details>
<summary><strong>Linux launchers and experiment planning</strong></summary>

```bash
# Dry-run with an explicit GPU; these launchers may create output directories.
bash scripts/run_flare10_ablation.sh --gpus 0 --dry-run
bash scripts/run_grad_path_ablation.sh --gpus 0 --dry-run
# Actual execution (one GPU queues the GradPath modes)
bash scripts/run_grad_path_ablation.sh --gpus 0 --dataset FLARE10 --seed 2026
# LoopUNet prints a plan unless --execute is supplied.
bash scripts/run_loop_unet.sh --arms L1,L2 --device cuda:0 --cli_dataset FLARE10
```

Review the launchers' GPU selection, memory thresholds, NUMA binding and path assumptions before running on a new machine. For a strict comparison, explicitly align the protocol, dataset config and training budget. Use a fresh `--exp` to avoid resuming an unrelated run.

</details>

## Research atlas

**Choose a research question first, then an entrypoint.** The diagrams are editable in [diagrams.net](https://app.diagrams.net/) ([ten-page Draw.io source](docs/figures/research.drawio)). For an optional offline browser overview, open [the research atlas page](docs/index.html) locally or serve `docs/` as a static site. No Node.js or backend required.

| Track | Question | Entry / implementation |
| :--- | :--- | :--- |
| **GradPath** | Which parameters benefit from U gradients? | [FixMatchGradPath](semi/FixMatchGradPath.py) · [launcher](scripts/run_grad_path_ablation.sh) |
| **U-Gain** | Is the benefit due to target semantics, dose or gradient direction? | [train_u_gain](semi/experiments/train_u_gain.py) · [train_u_mech](semi/experiments/train_u_mech.py) · [V2](semi/experiments/common/umech_v2.py) |
| **SGDyna** | Which statistics of stochastic updates are useful? | [harness](semi/experiments/sgdyna_harness.py) · [diagnostics](semi/experiments/sgdyna_diagnostics.py) |
| **Foreground Erosion** | How do foreground predictions drift over time? | [probe](invest/probe_train_h5.py) · [metrics](invest/train_h5_metrics.py) |
| **ThreshGuide** | Can organ-specific thresholds improve selection? | [training](semi/ThreshGuide.py) · [calibration](semi/thresholds.py) |
| **Voxel Detox** | Which voxel-level updates should be suppressed? | [training](semi/FixMatch_detox.py) · [weighting](semi/experiments/common/voxel_detox.py) |
| **LoopUNet** | What is the contribution of recurrence versus capacity? | [training](methods/LoopUNet.py) · [model](models/recurrent_unet_3d.py) · [FLARE10 results](docs/loop_unet_flare10_results.md) |

### Classification head experiments

The default [`unet_3D_wtcls`](models/model.py) uses one biased 1×1×1 convolution. Both training entries below keep that model when `--head` is omitted. The ablation scripts select each arm explicitly.

| Study | Baseline | Explicit alternatives | Resources |
|---|---|---|---|
| SCD-Head | `linear` (A0) | `w_norm_linear`, `scd_fixed`, `scd` | [Scale probe and protocol](docs/SCD_HEAD_STAGE1_EXPERIMENTS.md) · [Training](semi/FixMatchSCD.py) · [Launcher](scripts/run_scd_head_ablation.sh) |
| MoE-Head | `single` (H0) | `avg`, `concat`, `split`, `adaptive` | [Design](docs/MOE_HEAD_EXPERIMENT_DESIGN.md) · [Record](docs/MOE_HEAD_EXPERIMENT_RECORD.md) · [Guide](docs/research_guide_zh.md#moe-head) · [Model](models/moe_head.py) · [Training](semi/FixMatchMoE.py) · [Launcher](scripts/run_moe_head_ablation.sh) |

### Shared foundation · FixMatch

<img src="docs/figures/fixmatch.svg" alt="FixMatch labeled, weak teacher and strong student pathways" width="100%" />

Labeled supervision uses the mean of cross-entropy and Dice loss. The EMA teacher supplies pseudo-labels and confidence on the weak view. The strong-view student receives masked voxel-wise CE, normalized by **all valid voxels**, not just accepted pseudo-labels. The student is optimized with the combined loss, then the teacher is updated by EMA. See [shared runner](utils/semi_runner.py), [protocol](utils/fixmatch_protocol.py) and [parity notes](docs/fixmatch_parity.md).

| Baseline | Execution / behavior | Code |
| :--- | :--- | :--- |
| FixMatch reference (default for `FixMatch.py`) | FP32, separate student forwards, CPU augmentation, standard AdamW | [FixMatch.py](semi/FixMatch.py) |
| FixMatch fast | Merged forward, optional AMP and GPU augmentation, fused AdamW support | [semi_runner.py](utils/semi_runner.py) |
| CPS | Cross pseudo supervision; no confidence threshold; single-model evaluation | [CPS.py](semi/CPS.py) |
| NoTS | Student weak predictions supervise strong view; no EMA teacher | [NoTS.py](semi/NoTS.py) |

The research default U-loss weight is 1.0; use `--loss_u_weight 0.1` explicitly when reproducing the original SemiGen default. Protocol differences are not a method gain.

### 01 · GradPath — feature vs classifier

<img src="docs/figures/gradpath.svg" alt="R0 R1 R2 unlabeled gradient routing" width="100%" />

| Mode | Encoder + decoder | Classifier | Intervention |
| :--- | :--- | :--- | :--- |
| R0 | gL + gU | gL + gU | Full gradient control |
| R1 | gL + gU | gL | Detach U-branch classifier parameters |
| R2 | gL | gL + gU | Detach U-branch decoded features |

`gL` denotes the supervised gradient; `gU` denotes the weighted unsupervised contribution. The labeled path always updates both parameter groups. Use the same GradPath R0 fast-mode control for paired comparisons, rather than mixing with reference-mode FixMatch. R1/R2 require a model exposing `encoder`, `decoder` and `classifier`. The comparison is a mechanism ablation, not proof that one path is universally better.

### 02–07 · Other research tracks

<details>
<summary><strong>02 · U-Gain — target and update interventions</strong></summary>

![U-Gain](docs/figures/u-gain.svg)

Compare controlled semantic corruption and gradient decomposition separately. Track actual target-change rate, gradient norms, optimizer displacement and final EMA Dice. [V2 specification](docs/U_GAIN_MECHANISM_V2_ALGORITHM_SPEC.md) · [design](docs/U_GAIN_MECHANISM_V2_DESIGN.md).
</details>

<details>
<summary><strong>03 · SGDyna — gradient statistics and local utility</strong></summary>

![SGDyna](docs/figures/sgdyna.svg)

D0 single batch, D1 mean, D2 isotropic noise, D3 structured low-rank noise. Offline candidates copy AdamW state independently; one-step validation utility is not evidence of long-term improvement. [Registry](semi/experiments/sgdyna/registry.py).
</details>

<details>
<summary><strong>04 · Foreground Erosion — temporal prediction drift</strong></summary>

![Foreground Erosion](docs/figures/erosion.svg)

Align cases, coordinates and checkpoints. Compare four-state transitions; without ground truth, describe prediction drift rather than confirmed forgetting. [Metrics](invest/train_h5_metrics.py).
</details>

<details>
<summary><strong>05 · ThreshGuide — class-wise threshold calibration</strong></summary>

![ThreshGuide](docs/figures/threshguide.svg)

Evaluate Dice at tied-confidence group ends and preserve the previous threshold if no valid candidate exists. Current-step selection uses old thresholds. [Calibration](semi/thresholds.py).
</details>

<details>
<summary><strong>06 · Voxel Detox — selective voxel weighting</strong></summary>

![Voxel Detox](docs/figures/detox.svg)

Compare confidence gates, disagreement weights, boundary clipping and far-background adjustments against the unmodified hard gate. Record effective weight mass. [Implementation](semi/experiments/common/voxel_detox.py).
</details>

<details>
<summary><strong>07 · LoopUNet — recurrent computation</strong></summary>

![LoopUNet](docs/figures/loopunet.svg)

Direct feature feedback reuses weights across passes; other variants use prediction feedback or bottleneck loops. Compare single-pass, shared and independently stacked networks at matched budgets. [Method notes](docs/loop_unet.md) · [supervised design](docs/recurrent_unet_supervised.md) · [FLARE10 results](docs/loop_unet_flare10_results.md).

**FLARE10 update:** eight supervised runs are complete (R0, R2, R2U, R3, R3U, R4, R4U, R5U; seed 2026, 10 labeled / 20 validation cases, 75 epochs × 500 updates). R2 remains best at 76.319% last / 76.580% best mDice; the 5-block independent R5U reaches 75.366% / 76.133% at round 45 (+0.267 / +0.380 pp over R4U, -0.953 / -0.447 pp below R2, and both last-round paired case-bootstrap 95% intervals cross zero). R5 (5-block tied) has been running since 2026-12-17 00:07:01 Beijing time; R6U, R6, R7U and R7 are queued. Paired case intervals and inference depth are in §6 of the [results record](docs/loop_unet_flare10_results.md); data provenance, hashes and the run queue are in §7. Single seed, no independent test, and intervals cover case sampling only.
</details>

## Dataset preparation

| Benchmark | Preset aliases | Default root | Example |
| :--- | :--- | :--- | :--- |
| AMOS | AMOS80 / AMOS120 / AMOS240 | `data/AMOS` | [AMOS80](configs/amos/amos80.example.yaml) |
| FLARE22 | FLARE5 / FLARE10 / FLARE20 / FLARE40 / FLARE60 | `data/FLARE22-320` | [FLARE10](configs/flare/flare10.example.yaml) |
| Synapse | SYP1 / SYP2 / SYP4 | `data/Synapse` | [SYP2](configs/synapse/syp2.example.yaml) |

Each preset denotes a configured labeled split size, not a promise that your local dataset contains those cases. Use the project registry [utils/datasets.py](utils/datasets.py) for exact aliases.

```text
<base_dir>/
├── labeled_h5/
│   └── <case_id>.h5       # image + label, each (D,H,W)
├── unlabeled_h5/
│   └── <case_id>.h5       # image (D,H,W)
├── train_l.txt            # labeled case IDs, no .h5 suffix
├── train_u.txt            # unlabeled case IDs
├── val.txt                # validation case IDs
└── test.txt               # optional test IDs
```

Use the expected label encoding, consistent preprocessing, physical spacing and disjoint train/validation/test IDs. Do not publish patient-level data, credentials or private YAML files. Dataset licensing and access remain with the original providers.

## Repository structure

```text
OpenSSSS4MI/
├── configs/                   # example YAML presets (AMOS/FLARE/Synapse)
├── models/                    # 3D U-Net, recurrent/capacity variants
├── semi/                      # SSL baselines and interventions
│   ├── experiments/           # research trainers, common code, diagnostics
│   │   └── sgdyna/             # structured gradient dynamics modules
│   └── scripts/               # research experiment launchers
├── methods/                   # LoopUNet and alternative ThreshGuide entry
├── invest/                    # foreground drift and HDF5 investigations
├── utils/                     # datasets, training, transforms, evaluation
├── scripts/                   # baseline launchers, analysis, figure renderer
├── tests/                     # repository regression tests
├── docs/                      # research guides, editable diagrams and SVGs
├── requirements.txt           # base runtime
└── requirements-research.txt  # runtime + analyses and tests
```

## Reproducibility

<img src="docs/figures/workflow.svg" alt="Configuration, execution and reproducibility workflow" width="100%" />

| Setting | What to specify |
| :--- | :--- |
| `--cli_dataset`, `--base_dir`, `--config` | Dataset alias, real data path, YAML override (where supported) |
| `--device`, `--seed`, `--deterministic` | GPU selection, seed and determinism (baseline defaults to cuda:7; specify explicitly) |
| `--protocol`, `--amp`, `--gpu_aug` | Reference or fast execution; optional fast-mode acceleration |
| `--loss_u_weight`, `--exp`, `--checkpoint_path` | U-loss dose, unique experiment tag, output root |
| `SEMIORGAN_CACHE_GB` | Dataset RAM preload budget (default 16 GB; 0 disables) |
| `OPENSSSS_CKPT` | Research entrypoints' checkpoint root; baseline supports explicit `--checkpoint_path` |

Baseline artifacts include `latest.pth` (resumable state), best-model checkpoints, `log/` (logs/TensorBoard), and `code/` (snapshot). Existing experiment paths may resume automatically. Research diagnostics can use separate `results/` or explicit output paths. Keep endpoint EMA Dice and best Dice separate; verify HD95 and validation scheduling for each method. Never sum overlapping test-suite counts.

```bash
# CPU regression suite; synthetic data tests are included.
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 python -m pytest -q tests semi/experiments/tests
# View training logs, when present.
tensorboard --logdir ./checkpoints
# Rebuild all editable diagrams and SVGs from a single source.
python scripts/render_research_diagrams.py
```

Record commit SHA, full local config, data split hashes, actual hardware, package versions, seed, protocol, training steps, checkpoint and output paths. For same-state counterfactuals, preserve RNG, EMA and optimizer state and compare matched budgets.

<details>
<summary>Research roadmap and baseline reference</summary>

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
| `--amp` / `--no-amp` | fast only | Enable/disable AMP mixed precision for training and validation. |
| `--amp_dtype` | `auto` | `auto` (prefers `bf16`, falls back to `fp16` + `GradScaler`), `bf16`, or `fp16`. |
| `--gpu_aug` / `--no-gpu_aug` | fast only | Run 3D strong augmentations batched on GPU instead of CPU workers. |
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

</details>

## Documentation & credits

[中文实验手册](docs/research_guide_zh.md) · [FixMatch parity](docs/fixmatch_parity.md) · [U-Gain design](docs/U_GAIN_MECHANISM_EXPERIMENT_DESIGN.md) · [LoopUNet](docs/loop_unet.md) · [LoopUNet FLARE10 results](docs/loop_unet_flare10_results.md) · [Editable diagrams](docs/figures/research.drawio)

3D U-Net components build on [Attention-Gated-Networks](https://github.com/ozan-oktay/Attention-Gated-Networks). 3D intensity augmentations are adapted from DKFZ medical image augmentation utilities (Apache-2.0). See the original source attribution in the code. No repository-wide license is asserted by this documentation.
