<div align="center">

# OpenSSSS4MI

**Semi-supervised 3D multi-organ segmentation in PyTorch**

[Quick start](#quick-start) · [Paper figures](#paper-figures) · [Classification heads](#classification-heads) · [Research map](#research-map) · [中文图解](docs/paper_atlas_zh.md) · [实验手册](docs/research_guide_zh.md)

</div>

![FixMatch pairs a labeled volume with strong and weak views of one unlabeled crop. The student takes the labeled image and strong view. The EMA teacher supplies pseudo-labels and their confidence.](docs/figures/paper/01-fixmatch.svg)

**Fig. 1 · What makes a voxel contribute to the update?** The teacher predicts a class and a confidence on the weak view. The strong-view loss uses only valid voxels that clear the threshold. It divides their summed cross-entropy by the number of **all valid voxels**, so changing coverage also changes the strength of the unlabeled update. [Training step](utils/semi_runner.py) · [EMA schedule](utils/fixmatch_protocol.py) · [Protocol checks](docs/fixmatch_parity.md)

The project supports FLARE22, AMOS and Synapse. It separates four questions about semi-supervision. **Which voxels enter the loss? Which parameters receive their gradients? How does the classifier turn features into predictions? What does the classifier do to the gradient that comes back?** A separate supervised study tests repeated U-Net passes.

> All slices, masks and confidence maps in the new figures are synthetic illustrations. Measured values in Figures 4 and 5 come from the linked repository records. Data and checkpoints are supplied separately by the researcher.

## Paper figures

[Open the seven-page Draw.io file](docs/figures/paper/paper-figures.drawio) · [Ten research workflow diagrams](docs/figures/research.drawio) · [Three head-study workflow diagrams](docs/figures/classification_heads.drawio) · [Figure captions and source code](docs/paper_atlas_zh.md) · [Offline viewer](docs/index.html)

### Where does the unlabeled gradient go?

![GradPath separates the derivative through the head operation from the update to head parameters.](docs/figures/paper/02-gradpath.svg)

**Fig. 2 · GradPath.** Read the top row left to right and the lower rows right to left. In R1 the classifier uses detached weights and bias. Its input still receives gradients. In R2 the classifier receives detached features. All three arms retain supervised updates to both sets of parameters. [Implementation](semi/FixMatchGradPath.py) · [Gradient tests](tests/test_fixmatch_grad_path.py)

### Does each voxel need the same classifier?

![Four pointwise experts and a parallel gate read one 16-channel feature. Weighted logits are summed before the class softmax.](docs/figures/paper/03-moe.svg)

**Fig. 3 · MoE head.** In H4, four full-channel experts and a gate read the same feature. The gate starts uniform. H1 fixes that uniform mixture throughout training. Compare H4 with H1 to isolate learned routing, then inspect routing variation and expert agreement before assigning roles to experts. [Model](models/moe_head.py) · [Study design](docs/MOE_HEAD_EXPERIMENT_DESIGN.md) · [Smoke record](docs/MOE_HEAD_EXPERIMENT_RECORD.md)

<details>
<summary><strong>Fig. 4 · How do direction and scale affect pseudo-label acceptance?</strong></summary>

![SCD geometry, four head definitions and a short initialization probe.](docs/figures/paper/04-scd.svg)

At an initial scale of 8, the A3 probe accepted 66% of voxels over the first 25 steps (re-measured 65.6%), with a foreground share of 0%. Report these two quantities together. This short FLARE10 probe cannot establish a final Dice ranking. [Probe table and controls](docs/SCD_HEAD_STAGE1_EXPERIMENTS.md) · [Acceptance matching](scripts/scd_acceptance_match.py)

</details>

<details>
<summary><strong>Fig. 5 · What changes when a U-Net runs twice?</strong></summary>

![Supervised LoopUNet unrolled over two passes and selected FLARE10 validation results.](docs/figures/paper/05-loopunet.svg)

The direct recurrent variant passes decoder features to the next encoder. Shared R2 and untied R2U are two-pass models. The supervised FLARE10 records give 76.319% and 75.794% validation mDice at epoch 75 for seed 2026. These IDs belong to LoopUNet, independently of GradPath. [All eight recorded runs](docs/loop_unet_flare10_results.md) · [Architecture](docs/recurrent_unet_supervised.md)

</details>

<details>
<summary><strong>Fig. 6 · Which voxels get a vote?</strong></summary>

![Hard threshold, linear confidence weights and a separate labeled threshold search.](docs/figures/paper/06-selection.svg)

The hard gate and the optional Voxel Detox ramp use the same synthetic confidence field. ThreshGuide separately searches for a threshold per class on labeled data, then updates thresholds for the next step. [Weights](semi/experiments/common/voxel_detox.py) · [Calibration](semi/thresholds.py)

</details>

<details>
<summary><strong>Fig. 7 · Does the classifier bend the unlabeled gradient?</strong></summary>

![CIGG: where the unlabeled feature gradient comes from, its four treatments, and what stays unchanged](docs/figures/paper/07-cigg.svg)

FixMatch maps the error `e` at the strong-view logits into the decoder features as `Wᵀe`. CIGG replaces only that gradient: B1 normalises its norm, B2 preconditions it in class space with `(ŴŴᵀ + εI)^(−1/2)`, and B3 rescales B2 to B0's norm at every voxel. Forward predictions, the supervised gradient and the classifier's own gradient stay those of FixMatch, and B0 reproduces its step. The transform is a candidate preconditioner, not a natural gradient: read B0's diagnostics first. [Treatment](utils/cigg.py) · [Experiment and diagnostics](docs/CIGG_EXPERIMENTS.md)

</details>

## Classification head experiments

Three paired studies on the classifier of [`unet_3D_wtcls`](models/model.py): one biased 1×1×1 convolution on the 16-channel decoder features. SCD-Head changes the head's functional form, MoE-Head replaces the single head by several, and CIGG keeps the forward pass and treats the gradient that the unlabeled loss sends back through the head. In every study, arms of the same seed start from the same encoder, decoder and class weights; data order, augmentation, AMP, AdamW, poly LR, EMA and validation come from the shared loop. The SCD and MoE entries build the plain head when `--head` is omitted; the launchers select each arm explicitly. None of the three has a completed full training run yet.

| Study | Question | Arms | Documents and code |
|---|---|---|---|
| **SCD-Head** | Can confidence be separated from feature and class-weight norms? | A0 `linear` → A1 `w_norm_linear`, A2 `scd_fixed`, A3 `scd` | [Scale probe and protocol](docs/SCD_HEAD_STAGE1_EXPERIMENTS.md) · [Training](semi/FixMatchSCD.py) · [Launcher](scripts/run_scd_head_ablation.sh) |
| **MoE-Head** | Does input-dependent fusion of several linear heads beat a plain average? | H0 `single` → `avg`, `concat`, `split`, `adaptive`, plus auxiliary arms | [Design](docs/MOE_HEAD_EXPERIMENT_DESIGN.md) · [Record](docs/MOE_HEAD_EXPERIMENT_RECORD.md) · [Guide](docs/research_guide_zh.md#moe-head) · [Model](models/moe_head.py) · [Training](semi/FixMatchMoE.py) · [Launcher](scripts/run_moe_head_ablation.sh) |
| **CIGG** | Does the classifier distort the unlabeled gradient systematically? | B0 `original` → B1 `norm`, B2 `precond`, B3 `precond_match` | [Experiment and diagnostics](docs/CIGG_EXPERIMENTS.md) · [Guide](docs/research_guide_zh.md#cigg) · [Treatment](utils/cigg.py) · [Training](semi/FixMatchCIGG.py) · [Launcher](scripts/run_cigg_ablation.sh) |

The three diagrams come from the same [renderer](scripts/render_research_diagrams.py) as the atlas figures and are editable in diagrams.net as a [three-page Draw.io source](docs/figures/classification_heads.drawio) Figs. 3, 4 and 7 show the same three studies at paper level.

<details>
<summary><strong>SCD-Head — confidence versus norms</strong></summary>

<img src="docs/figures/scd-head.svg" alt="SCD-Head: the shared pipeline, what each of the four heads lets into the logit, and the acceptance-rate check" width="100%" />

| Arm | `--head` | Logit at voxel i, class c | What changes |
| :--- | :--- | :--- | :--- |
| A0 | `linear` | `w_cᵀ f_i + b_c` | Control: FixMatch's own head |
| A1 | `w_norm_linear` | `w_cᵀ f_i / ‖w_c‖ + b_c` | Class-weight norm removed |
| A2 | `scd_fixed` | `s · cos(w_c, f_i)`, `s` fixed | Feature norm and bias removed |
| A3 | `scd` | same, `s` learned and kept positive | Scale adapts |

FixMatch accepts a pseudo-label at a fixed confidence (0.95 in the head-study recipe; the public FLARE10 template ships 0.90). With a linear head that confidence can be raised by growing `‖f_i‖` or `‖w_c‖` without changing any direction. The cosine head bounds every logit by `s`, so a voxel's confidence depends only on the angle between its feature and the class weight. The learned `s` remains a global channel for confidence, which is why it is logged next to the acceptance rate.

Read the arms in order and do not over-attribute: A0→A1 removes the class-weight norm; A1→A2 removes three things at once (feature norm, bias, fixed scale); A2→A3 lets the scale adapt. Changing the head also changes how many voxels clear the threshold, so compare arms at a matched acceptance rate before crediting the structure, and start A2 and A3 at `--scd_scale_init 8` (a larger scale lets the random initial head accept voxels). The scale probe covers only the first 150 iterations (re-measured on 2026-12-17); no full training has been run.

</details>

<details>
<summary><strong>MoE-Head — several heads, fixed or input-dependent fusion</strong></summary>

<img src="docs/figures/moe-head.svg" alt="MoE-Head: four linear heads on the decoder features, the fusion arms, per-voxel gating and the routing checks" width="100%" />

| Arm | `--head` | Fusion | Question |
| :--- | :--- | :--- | :--- |
| H0 | `single` | `W₀ f + b₀` | Baseline: FixMatch's own head |
| H1 | `avg` | `(1/√K) Σ_k z_k` | Does averaging K heads already help? |
| H2 | `concat` | Linear combiner on `[z₁ … z_K]` | Does a learned class × head combination help? |
| H3 | `split` | K channel groups, classified and summed | Are the 16 channels redundant? |
| H4 | `adaptive` | `√K Σ_k α_k(f) z_k`, `α = softmax((Uf + c)/τ)` per voxel | Does input-dependent gating help? |
| H5 | `adaptive` + auxiliaries | H4 plus weight-diversity and load-balance losses | Do the regularisers help? |

`z_k = W_k f + b_k` are K = 4 linear heads on the same decoder features; the FixMatch losses are unchanged. A fixed output factor keeps the initial logit variance equal to the single head, so the 0.95 gate accepts comparable voxels in every arm at step 0; it does not change the function class. With a zero-initialised gate `α ≡ 1/K`, H4 starts as the same function as H1 on the same experts, so **H4 − H1 isolates what the gate learns**, H2 − H1 the combiner and H1 − H0 the averaging itself. Whether heads take different roles is a separate mechanism question, answered by a routing probe (does `α` change when voxels are shuffled; do the experts stay distinct) and by per-epoch routing diagnostics: roles are emergent, not assigned, and a Dice gain is not evidence of specialisation. Auxiliary arms require `--protocol fast`, and their weights are frozen from smoke tests. No full training has been run.

</details>

<details>
<summary><strong>CIGG — gradient geometry of the unlabeled loss</strong></summary>

<img src="docs/figures/cigg.svg" alt="CIGG: where the unlabeled feature gradient comes from, its four treatments, and what stays unchanged" width="100%" />

| Arm | `--u_grad_mode` | Gradient of the unlabeled loss at the decoder features | Question |
| :--- | :--- | :--- | :--- |
| B0 | `original` | `Wᵀ e` | Control: FixMatch's own gradient |
| B1 | `norm` | `Wᵀ e / ‖Wᵀ e‖` | What changes if only the norm is touched? |
| B2 | `precond` | `Ŵᵀ A e`, `A = (Ŵ Ŵᵀ + εI)^(−1/2)` | Does class-space preconditioning help? |
| B3 | `precond_match` | `Ŵᵀ A e` rescaled to B0's norm at every voxel | Direction, or just a different step size? |

`e = ∂L_U/∂z_u` is the error the unlabeled loss leaves at the strong-view logits, and `g_f = Wᵀ e` is how FixMatch maps it into the features; correlated class directions or unequal weight norms make that map anisotropic. CIGG replaces only this gradient, through a hook on the student's classifier: forward predictions, the supervised gradient and the classifier's own gradient stay bit-identical to FixMatch, and B0 reproduces the fast-protocol step exactly. `A` is a candidate preconditioner with ridge `--cigg_eps`, not a natural gradient, and its premise has to be checked first: read B0's diagnostics (the cosine between the original and the preconditioned gradient, and the ratio of unlabeled to supervised gradient norms) and stop if the preconditioning barely turns the gradient. Fast protocol only. No full training has been run.

</details>


## Quick start

Run commands from the repository root. The examples use a Linux shell and Python 3.10 or newer. Open `docs/index.html` locally to browse the diagrams without installing Python.

```bash
git clone https://github.com/stap1e/OpenSSSS4MI.git
cd OpenSSSS4MI
python -m venv .venv
source .venv/bin/activate
```

Select compatible `torch` and `torchvision` builds together using the [PyTorch installation selector](https://pytorch.org/get-started/locally/). Choose the environment that fits your task.

| Task | Command |
| --- | --- |
| Train or evaluate | `python -m pip install -r requirements.txt` |
| Train, analyze results and run tests | `python -m pip install -r requirements-research.txt` |
| Regenerate the paper figures on CPU | `python -m pip install -r requirements-figures.txt` |

```bash
python -m pip check
python scripts/check_presets.py
export PYTHONPATH=.
python semi/FixMatch.py --cli_dataset FLARE10 --help
```

### Dataset preparation

<a id="local-configuration"></a>

| Benchmark | Labeled split aliases | Classes incl. background | Default directory |
| --- | --- | ---: | --- |
| FLARE22 | FLARE5 / [FLARE10](configs/flare/flare10.example.yaml) / FLARE20 / FLARE40 / FLARE60 | 14 | `data/FLARE22-320` |
| AMOS | [AMOS80](configs/amos/amos80.example.yaml) / AMOS120 / AMOS240 | 16 | `data/AMOS` |
| Synapse | SYP1 / [SYP2](configs/synapse/syp2.example.yaml) / SYP4 | 14 | `data/Synapse` |

Use preprocessed HDF5 volumes. Put one case ID per line in `train_l.txt`, `train_u.txt` and `val.txt` without the `.h5` suffix. Labeled and validation cases need `labeled_h5/<id>.h5` with matching `image` and `label` arrays in D × H × W order. Unlabeled cases need `unlabeled_h5/<id>.h5` with `image`. Keep the splits disjoint. [Data loader](utils/efficient.py) · [Presets](utils/datasets.py)

```bash
# Keep existing local overrides. Edit the local copy before a research run.
cp -n configs/flare/flare10.example.yaml configs/flare/flare10.yaml
python scripts/check_presets.py --dataset FLARE10 --data ./data/FLARE22-320
```

The public FLARE10 template uses **two epochs, τ = 0.90 and B = 2 per stream**. Its spacing is a placeholder. The head study records use a separate recipe with τ = 0.95. Check the effective config and data spacing before comparing results. [配置、数据和复现](docs/setup_zh.md)

### Training and dry runs

Preview the experiment commands without launching training. The launchers can create output directories.

```bash
bash scripts/run_grad_path_ablation.sh --python python --gpus 0 --dry-run
bash scripts/run_scd_head_ablation.sh --python python --gpus 0 --dry-run
bash scripts/run_moe_head_ablation.sh --python python --gpus 0 --dry-run
bash scripts/run_cigg_ablation.sh --python python --gpus 0 --dry-run
```

This next command **starts GPU training**. Choose a fresh experiment name. A matching `latest.pth` can trigger automatic resume.

```bash
python semi/FixMatch.py --cli_dataset FLARE10 --base_dir ./data/FLARE22-320 \
  --protocol reference --device cuda:0 --seed 2026 --loss_u_weight 1.0 \
  --checkpoint_path ./checkpoints --exp fm_flare10_reference_s2026
```

Use `reference` to reproduce the original EMA FixMatch execution order. Use `fast` consistently across the GradPath and head comparisons, including their controls. The fast path can merge student forwards and use AMP and GPU augmentation. [Execution details](docs/fixmatch_parity.md)

## Research map

<a id="research-atlas"></a>

| Research question | Code | Reading |
| --- | --- | --- |
| Who creates the targets? | [EMA](semi/FixMatch.py) · [CPS](semi/CPS.py) · [NoTS](semi/NoTS.py) | [Baseline workflow](docs/figures/fixmatch.svg) |
| Where does the gradient go? | [GradPath](semi/FixMatchGradPath.py) | [Three paths](docs/research_guide_zh.md#gradpath) |
| What changes at the head, and what comes back through it? | [SCD](semi/FixMatchSCD.py) · [MoE](semi/FixMatchMoE.py) · [CIGG](semi/FixMatchCIGG.py) | [Head studies](#classification-heads) · [Study order](docs/实验建议顺序.md) |
| What is the effect of target semantics or gradient dose? | [U-Gain](semi/experiments/train_u_gain.py) · [U-Mech](semi/experiments/train_u_mech.py) | [V2 design](docs/U_GAIN_MECHANISM_V2_DESIGN.md) · [Specification](docs/U_GAIN_MECHANISM_V2_ALGORITHM_SPEC.md) |
| How do stochastic updates differ? | [SGDyna](semi/experiments/sgdyna_harness.py) · [Diagnostics](semi/experiments/sgdyna_diagnostics.py) | [D0–D3](docs/research_guide_zh.md#sgdyna) |
| Where does foreground disappear? | [Probe](invest/probe_train_h5.py) · [Metrics](invest/train_h5_metrics.py) | [Temporal drift](docs/research_guide_zh.md#foreground-erosion) |
| Which voxels contribute? | [ThreshGuide](semi/ThreshGuide.py) · [Voxel Detox](semi/FixMatch_detox.py) | [Thresholds](docs/figures/threshguide.svg) · [Weights](docs/figures/detox.svg) |
| Does weight sharing help? | [LoopUNet](methods/LoopUNet.py) · [Recurrent body](models/recurrent_unet_3d.py) | [L and R series](docs/loop_unet.md) |

## Reproducibility

For paired runs, record the commit, resolved YAML, split order, seed, protocol, AMP settings, update count and checkpoint selection. Save the actual environment with `python -m pip freeze > environment.local.txt` outside version control. Keep patient data and local paths private.

The shared runner writes `log/`, `code/`, `latest.pth` and `summary.json` under the run directory. For EMA experiments, `best_mdice_primary` takes the larger of the best student and best teacher values. Read the final EMA event separately for endpoint comparisons.

```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 python -m pytest -q tests semi/experiments/tests
tensorboard --logdir ./checkpoints
```

[Research roadmap archive](https://github.com/stap1e/OpenSSSS4MI/blob/8c6b852efbf74d283c248d46c8187bea786f3515/README.md#research-roadmap) · [Original workflow](docs/figures/workflow.svg) · [Figure editing and export](docs/paper_atlas_zh.md#editing) · [Chinese experiment guide](docs/research_guide_zh.md)

### Credits

The 3D U-Net components build on [Attention-Gated-Networks](https://github.com/ozan-oktay/Attention-Gated-Networks). The intensity augmentations adapt DKFZ medical image augmentation utilities (Apache-2.0). See the source files for attribution and applicable terms.
