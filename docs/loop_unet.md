# Full U-Net iteration in OpenSSSS4MI

Run from the repository root. The original model, FixMatch entry point and
augmentations are untouched. The launcher prints commands unless given
`--execute`. Set PYTHON to override the server's new environment.
The default training mode uses labeled cases only. GPU 6 is the default device.
Check availability before launching. No scheduler is installed.

## FLARE10 results (R arms)

This file documents the L-arm feature-loop, prediction-feedback and bottleneck
variants (the launcher's default arms). The FLARE10 results record is the R-arm
supervised recurrent/stacked study; it uses the same `methods/LoopUNet.py` with
`--variant recurrent_unet` or `stacked_unet` and the
[supervised design](recurrent_unet_supervised.md). See the
[FLARE10 results record](loop_unet_flare10_results.md) for tables, curves,
paired case-bootstrap intervals, inference-depth probes and per-patch
latency/FLOPs.

Eight supervised runs are complete (R0, R2, R2U, R3, R3U, R4, R4U, R5U; seed
2026, 10 labeled / 20 validation cases, 75 epochs x 500 updates). R2 remains
best at 76.319% last / 76.580% best mDice; the 5-block independent R5U reaches
75.366% / 76.133% at round 45 (+0.267 / +0.380 pp over R4U, -0.953 / -0.447 pp
below R2). The last-round paired case-bootstrap 95% intervals for R5U-R4U and
R5U-R2 cross zero, while R5U-R0 is [+0.057, +2.680] pp. R5 (5-block tied) has
been running since 2026-12-17 00:07:01 Beijing time; training is expected to
finish around 09:00, followed by T10 evaluation, and R6U, R6, R7U and R7 are
queued. Paired case intervals and inference depth are in §6 of the
[results record](loop_unet_flare10_results.md); data provenance and the queue
are in §7. Only the trained depth is reliable in the inference-depth probes
(R4 retains 71.99% at T6 and 68.46% at T8; untied non-training depths are near
0), and per-patch latency/FLOPs are reported there. Single seed, no independent
test; intervals cover case sampling only.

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
