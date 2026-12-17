"""Arm table of the classifier-induced gradient geometry study (docs/CIGG_EXPERIMENTS.md).

Pure Python, no torch: the training entry, its launcher, the offline analysis and the tests
all need the arm names and the experiment naming rule, and the analysis must not import
the trainer.
"""
import argparse

METHOD_NAME = 'FixMatchCIGG'

# Canonical arm names, in table order.
MODES = ('original', 'norm', 'precond', 'precond_match')
ARM_IDS = {'B0': 'original', 'B1': 'norm', 'B2': 'precond', 'B3': 'precond_match'}

# The arms whose treatment depends on the ridge of the preconditioner.
RIDGE_ARMS = ('precond', 'precond_match')
DEFAULT_RIDGE = 0.1


def normalize_mode(value):
    """Canonical arm name: one of MODES, or its ID (B0..B3, case-insensitive)."""
    key = str(value).strip()
    if key.upper() in ARM_IDS:
        return ARM_IDS[key.upper()]
    if key in MODES:
        return key
    raise argparse.ArgumentTypeError(
        f'Unsupported arm {value!r}; expected one of {MODES} or an ID in {tuple(ARM_IDS)}.')


def arm_label(mode):
    """'B2 precond' for a canonical arm name; the name itself if it has no ID."""
    for arm_id, name in ARM_IDS.items():
        if name == mode:
            return f'{arm_id} {mode}'
    return mode


def exp_name(mode, dataset, seed, ridge=None, conf_thresh=None, method_name=METHOD_NAME):
    """Experiment name, hence run directory and summary file. One rule for the entry's default
    --exp, the launcher (scripts/run_cigg_ablation.sh keeps a bash copy that tests/test_cigg.py
    checks against this) and the offline analysis.

    `ridge` is the ε of A = (Ŵ Ŵᵀ + εI)^(-1/2) for the preconditioned arms, `conf_thresh` the
    pseudo-label threshold when it overrides the dataset YAML (None: no tag, the YAML's value).
    """
    tags = [mode]
    if mode in RIDGE_ARMS:
        tags.append(f'e{ridge:g}')
    if conf_thresh is not None:
        tags.append(f't{conf_thresh:g}')
    return f'{method_name}_{"_".join(tags)}_{dataset}_seed{seed}'
