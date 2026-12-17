# Full U-Net iteration in OpenSSSS4MI

[Project](../README.md) · [Supervised design](recurrent_unet_supervised.md) · [Full FLARE10 record](loop_unet_flare10_results.md) · [Original workflow](figures/loopunet.svg)

Run from the repository root. The launcher prints a plan unless given `--execute`. Check the device selection and set `PYTHON` for your environment.

## FLARE10 results (R arms)

![Two full passes with tied weights and the selected supervised FLARE10 validation endpoints](figures/paper/05-loopunet.svg)

| Variant | State passed onward | Weights | Epoch 75 mDice |
| --- | --- | --- | ---: |
| R0 | Single standard U-Net | One body | 74.035% |
| R2 | Decoder features | Tied | 76.319% |
| R2U | Decoder features | Independent | 75.794% |

The table selects three of the nine completed runs in the [dated results snapshot](loop_unet_flare10_results.md). All use 10 labeled cases, 20 validation cases, seed 2026 and 75 × 500 supervised updates. R2 exceeds R2U by 0.525 percentage points at depth two. The three-, four- and five-pass comparisons favor independent weights in this snapshot, and the tied models fall monotonically with depth (shared five-step R5 is the lowest of the nine at 71.955%). The case-bootstrap intervals cover sampling of validation cases only. Every final-round figure and table in that record is paired with a best-round (`best.pth`) version; the conclusions are the same and only R2U and the untied five-pass model swap places.

The L-series below also includes feature residuals, prediction feedback and bottleneck variants. Direct R-series comparisons use `recurrent_unet` and `stacked_unet`. Record the training depth and inference depth separately.

## Matched experiments

```bash
# Preview first. Add --execute to train sequentially and evaluate each latest.pth.
bash scripts/run_loop_unet.sh --arms L0,L1,L2,L3,L4,L5,L6,L7 --device cuda:6 \
    --cli_dataset FLARE10 --seeds 2026 --checkpointing --evaluate

# Example ablation preview, teachers take three steps, students take one or two.
bash scripts/run_loop_unet.sh --mode fixmatch --arms L1,L2 --teacher-steps 3 \
    --loss_u_weight 0.1 --tag teacher3 --evaluate
```

| Arm | Network | Train depth |
| --- | --- | --- |
| L0 | Original single-pass U-Net, InstanceNorm | 1 |
| L1/L2/L3 | Tied feature loop, GroupNorm | 1/2/3 |
| L4 | Same model, uniform integer draw per update | 1 to 3 |
| L5 | Independent encoder-decoders, same stem, fusion, projection and readout | 2 |
| L6 | Concatenate last prediction probabilities to CT, zero initial feedback | 2 |
| L7 | Wide U-Net, widths 24/48/88/192/344, near L5 parameter count | 1 |
| L8 | Encode once, repeat a bottleneck block, fixed skips | 3 |
| L9 | Feature loop plus five encoder maps carried across steps | 2 |
| L10/L11 | Fixed and random feature loop | 4 / 1 to 4 |
| L12 | Single-pass U-Net, GroupNorm | 1 |

L1 is the direct control for L2-L4. L0 checks legacy architecture parity.
L5 vs L2 tests independent vs tied U-Net bodies. The wide control matches
parameters approximately, not FLOPs. In L8 one step includes one bottleneck
update. L9 carries the pyramid into the decoder, and the decoder output feeds
the next encoder. Each additional feature step applies the same encoder and
decoder with no learned step index. A bias-free 1x1 projection after the
decoder ReLU permits signed updates. The default recurrence is

    e = stem(x), h0 = e
    d = projection(UNet(fusion(concat(norm(h), e))))
    h_next = h + 0.5 * d
    logits = head(h_next)

The stem is evaluated once per patch. State is local to the current patch.
No recurrence crosses patients, mini-batches or adjacent validation patches.
Training defaults to full BPTT and final supervision. Optional flags include
`--update replace|gated|residual`, `--alpha`, `--truncate`, `--no-inject`,
`--norm instance|group|batch` and `--aux 0.5` (normalized geometric weights
for labeled outputs). Truncation disconnects the recurrent edge, retaining
gradients through repeated input injection. Checkpoint recomputation is
incompatible with running BatchNorm statistics. The attention-free controls
do not use auxiliary step embeddings.

## Training and evaluation

```bash
PY=python
# Standalone training, explicit override of the dataset learning rate.
$PY methods/LoopUNet.py --cli_dataset FLARE10 --device cuda:6 --variant feature \
    --steps 3 --min-steps 1 --checkpointing --lr 0.001 --exp pilot
# Use the same arguments plus --resume to continue an interrupted run.
CK=./checkpoints/LoopUNet/FLARE10/supervised_feature_1-3_s2026_l10/pilot/latest.pth
$PY scripts/eval_recurrent_unet_steps.py "$CK" --max-steps 8 --benchmark --output ./loop_normal.json
$PY scripts/eval_recurrent_unet_steps.py "$CK" --max-steps 8 --intervention reset --output ./loop_reset.json
$PY scripts/analyze_loop_dynamics.py ./loop_normal.json
$PY scripts/analyze_loop_dynamics.py ./loop_normal.json --reference ./loop_reset.json --anchor 3
```

Use distinct --exp or --tag for every setting. Existing directories are
protected. Dataset aliases determine split paths, raw YAML determines default
learning rate, crop, batch and epochs. FLARE10 YAML uses AdamW LR 0.1 in
this harness, so monitor pilot stability and apply any override across arms.
With 10 labels at batch 4, supervised training has three updates per epoch by
default. Use --iterations to set a common update budget per epoch, repeating
the shuffled loader when needed. FixMatch uses TwoStreamBatchSampler,
a frozen EMA teacher, confidence filtering and valid-voxel normalization.
--teacher-steps overrides training teacher depth. Validation always measures
at student maximum training depth, including EMA. Evaluate EMA separately with
--ema and --max-steps. The validation checkpoint best.pth is selected on
student mDice. latest.pth is for fixed-budget comparisons. Keep validation
frequency and cases identical. --val-limit is intended for smoke checks.

Validation computes all prefixes on the same patch unroll. Mean probabilities
are blended over overlaps and padding is excluded. Host memory for scores is
4*T*C*patch_depth*max(H,patch_height)*max(W,patch_width) bytes. The score
slab is recycled along depth. Prediction transitions count unique voxels.
Dice uses the repository's zero when both prediction and target are absent.
present_mdice averages present case-organ pairs only. high_conf_bg_rate is
the fraction of true voxels of each organ assigned background probability
at least 0.95. JS is in nats. relative_update averages patchwise relative
state norms, skipping a zero predecessor. Benchmark uses clean single-patch
forwards, three timed samples after warm-up and Conv3d FLOPs only.

Interventions after the first step include reset, permute, noise, no_image
(zero repeated input) and swap (paired with the next validation case at
matching relative patch coordinates). Swap is a diagnostic involving other
validation images. Exclude it from ordinary segmentation scores.
The analysis pairs cases by split digest and index. Its bootstrap interval
conditions on the checkpoint and does not capture seed variability. Predefine
the extrapolation comparison, e.g. depth 4 vs 3 after training L4, and repeat
across seeds before claiming test-time scaling.

## CPU tests

```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 python -m pytest -q \
  tests/test_recurrent_unet_3d_smoke.py
```
