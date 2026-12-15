"""Arm table of the stage-1 classification-head study (docs/SCD_HEAD_STAGE1_EXPERIMENTS.md).

Pure Python, no torch: the training entry, its offline analysis and tests all need the
arm names and the experiment naming rule, and the analysis must not import the trainer.
"""
import argparse

METHOD_NAME = 'FixMatchSCD'

# Canonical head names, in stage-1 order.
HEADS = ('linear', 'w_norm_linear', 'scd_fixed', 'scd')
ARM_IDS = {'A0': 'linear', 'A1': 'w_norm_linear', 'A2': 'scd_fixed', 'A3': 'scd'}


def normalize_head(value):
    """Canonical head name: one of HEADS, or its stage-1 ID (A0..A3, case-insensitive)."""
    key = str(value).strip()
    if key.upper() in ARM_IDS:
        return ARM_IDS[key.upper()]
    if key in HEADS:
        return key
    raise argparse.ArgumentTypeError(
        f'Unsupported head {value!r}; expected one of {HEADS} or an ID in {tuple(ARM_IDS)}.')


def arm_label(head):
    """'A1 w_norm_linear' for a canonical head name; the name itself if it has no ID."""
    for arm_id, name in ARM_IDS.items():
        if name == head:
            return f'{arm_id} {head}'
    return head


def exp_name(head, dataset, seed, scale_init=None, conf_thresh=None, method_name=METHOD_NAME):
    """Experiment name, hence run directory and summary file. One rule for the entry's default
    --exp, the launcher (scripts/run_scd_head_ablation.sh keeps a bash copy that
    tests/test_scd_head.py checks against this) and the offline analysis.

    `scale_init` is the starting scale of the cosine heads, `conf_thresh` the pseudo-label
    threshold when it overrides the dataset YAML (None: no tag, the YAML's threshold).
    """
    tags = [head]
    if head in ('scd', 'scd_fixed'):
        tags.append(f's{scale_init:g}')
    if conf_thresh is not None:
        tags.append(f't{conf_thresh:g}')
    return f'{method_name}_{"_".join(tags)}_{dataset}_seed{seed}'
