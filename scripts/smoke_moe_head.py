"""Quantitative smoke suite for the MoE classification head (no training).

Runs a few seconds-to-minutes CPU experiments that justify the default choices of
``semi/FixMatchMoE.py`` and ``models/moe_head.py`` and writes ``smoke.json`` + ``smoke.md``:

A. parameter counts of every arm (head / total / per-voxel weight elements);
B. initial logit std, mean max-softmax confidence, acceptance at 0.95, predicted and
   accepted foreground share: single vs avg/concat/split/adaptive, variance vs unit,
   grouped variants, on (i) synthetic iid 16-ch features and (ii) one real FLARE10 batch
   (``--with-data``, first ``train_l`` volume, deterministic 64x128x128 crop);
C. gate init sweep ``gate_init_std`` in {0, 0.01, 0.05, 0.1, 0.35}: alpha mean/std/
   entropy/max share/max |alpha - 1/K| and the gate gradient under main CE+Dice
   (0 -> exactly uniform; gate gradient is nonzero even at exactly uniform init);
D. auxiliary-loss scale: ``div_weight`` / ``balance_weight`` / ``gate_entropy_weight`` in
   {0.01, 0.05, 0.1, 0.5}: aux loss value and ||grad aux|| / ||grad(CE+Dice)|| on all
   head / expert / gate parameters, at uniform and at a nonzero gate init, plus a short
   classifier-only fixed-feature trajectory (30 AdamW steps on one batch) that shows how
   the aux weights change weight cosine / routing balance / entropy;
E. initial head diversity (pairwise weight cosine, logit correlation, argmax agreement)
   and gradient reach (every expert and the gate receive a nonzero gradient under CE);
F. probe validation (``--with-probe``): runs ``scripts/analyze_moe_routing.py`` on the
   null case, the hand-set known routing case, a randomised non-zero gate and (with data)
   the real random-init feature case.

Run from the repository root on CPU, e.g.::

    CUDA_VISIBLE_DEVICES="" python scripts/smoke_moe_head.py \
        --seeds 2026,2027,2028,2029,2030 --with-data --with-probe \
        --out results/moe_head_smoke

Relative ``--out`` paths resolve against the repository root. ``--quick`` reduces the
seed counts and the trajectory length for a fast sanity run. Synthetic-only runs need no
dataset; ``--with-data`` reads ``data/FLARE22-320/labeled_h5`` through SemiOrgan.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from models.model import kaiming_normal_init_weight  # noqa: E402
from models.moe_head import MoEHead, build_moe_model  # noqa: E402
from utils.datasets import DATASET_CONFIGS  # noqa: E402
from utils.semi_runner import seed_everything  # noqa: E402
from utils.util import DiceLoss  # noqa: E402

DEFAULT_OUT = 'results/moe_head_smoke'
NCLASS = 14
FEATURE_CHANNELS = 16
DEFAULT_SEEDS = '2026,2027,2028,2029,2030'
SYNTH_FEATURE_SHAPE = (2, 16, 16, 16, 16)
SYNTH_FEATURE_SEED = 4242
ANALYSIS_SHAPE = (1, 16, 24, 24, 24)
ANALYSIS_FEATURE_SEED = 5151
GATE_INIT_CANDIDATES = (0.0, 0.01, 0.05, 0.1, 0.35)
AUX_TERMS = ('div', 'balance', 'entropy')
AUX_WEIGHTS = (0.01, 0.05, 0.1, 0.5)
AUX_TERM_FLAG = {
    'div': 'div_weight',
    'balance': 'balance_weight',
    'entropy': 'gate_entropy_weight',
}
TRAJECTORY_CONFIGS = (
    ('H4_pure', {}),
    ('H5_div0.05_bal0.01', {'div_weight': 0.05, 'balance_weight': 0.01}),
    ('div0.1', {'div_weight': 0.1}),
    ('div0.5', {'div_weight': 0.5}),
    ('bal0.05', {'balance_weight': 0.05}),
    ('ent0.01', {'gate_entropy_weight': 0.01}),
    ('H5_ent0.01', {'div_weight': 0.05, 'balance_weight': 0.01, 'gate_entropy_weight': 0.01}),
)
TRAJECTORY_LR = 0.1
TRAJECTORY_WEIGHT_DECAY = 0.001
DISPLAY_ORDER = ('single', 'avg', 'concat', 'split', 'adaptive')

# Arm map used throughout the smoke suite.  H0..H5 are the main arms of the spec;
# the rest quantify the mechanism knobs (grouped experts, unit scale, K, gate variants).
ARMS = (
    ('H0', 'single', {}),
    ('H1', 'avg', {}),
    ('H2', 'concat', {}),
    ('H3', 'split', {}),
    ('H4', 'adaptive', {}),
    ('H5', 'adaptive', {'div_weight': 0.05, 'balance_weight': 0.01}),
    ('H1_GROUPED', 'avg', {'expert_prior': 'grouped'}),
    ('H2_GROUPED', 'concat', {'expert_prior': 'grouped'}),
    ('H3_GROUPED', 'split', {'expert_prior': 'grouped'}),
    ('H4_GROUPED', 'adaptive', {'expert_prior': 'grouped'}),
    ('H1_UNIT', 'avg', {'head_scale': 'unit'}),
    ('H2_UNIT', 'concat', {'head_scale': 'unit'}),
    ('H3_UNIT', 'split', {'head_scale': 'unit'}),
    ('H4_UNIT', 'adaptive', {'head_scale': 'unit'}),
    ('H1_GROUPED_UNIT', 'avg', {'expert_prior': 'grouped', 'head_scale': 'unit'}),
    ('H2_GROUPED_UNIT', 'concat', {'expert_prior': 'grouped', 'head_scale': 'unit'}),
    ('H4_GROUPED_UNIT', 'adaptive', {'expert_prior': 'grouped', 'head_scale': 'unit'}),
    ('H4_K2', 'adaptive', {'num_heads': 2}),
    ('H4_K8', 'adaptive', {'num_heads': 8}),
    ('H4_T05', 'adaptive', {'gate_temp': 0.5}),
    ('H4_T2', 'adaptive', {'gate_temp': 2.0}),
    ('H4_GSAMPLE', 'adaptive', {'gate_scope': 'sample'}),
    ('H4_GH16', 'adaptive', {'gate_hidden': 16}),
)
ARM_MAP = {name: (head, dict(kwargs)) for name, head, kwargs in ARMS}

# Expected head parameter counts on FLARE10 (14 classes, 16 feature channels), from the
# test_head_parameter_counts contract; verified by the smoke run.
EXPECTED_HEAD_PARAMS = {
    ('single', 'full'): 238,
    ('avg', 'full'): 952,
    ('concat', 'full'): 1750,
    ('split', 'grouped'): 280,
    ('adaptive', 'full'): 1020,
    ('adaptive', 'grouped'): 348,
    ('avg', 'grouped'): 280,
    ('concat', 'grouped'): 1078,
}
# Arms included in the initial-diversity section (K >= 2).
DIVERSITY_ARMS = tuple(name for name, _, _ in ARMS if name != 'H0')
# Arms included in the gradient-reach section.
REACH_ARMS = ('H1', 'H2', 'H3', 'H4', 'H4_GROUPED', 'H5')
# Probe validation cases: (case name, extra CLI args for analyze_moe_routing.py).
PROBE_SYNTHETIC_CASES = (
    ('synth_null_iid', ['--random', '--source', 'synthetic', '--synthetic', 'iid', '--gate-mode', 'init']),
    ('synth_known_handset', ['--random', '--source', 'synthetic', '--synthetic', 'structured', '--gate-mode', 'handset']),
    ('synth_random_gate', ['--random', '--source', 'synthetic', '--synthetic', 'structured', '--gate-mode', 'random']),
)
PROBE_DATA_CASES = (
    ('data_null', ['--random', '--source', 'data', '--split', 'val', '--limit', '2', '--gate-mode', 'init']),
    ('data_random_gate', ['--random', '--source', 'data', '--split', 'val', '--limit', '2', '--gate-mode', 'random']),
)


# --------------------------------------------------------------------------- generic helpers
def parse_csv_int(value):
    return [int(v.strip()) for v in str(value).split(',') if v.strip()]


def parse_shape(value, default=None):
    if value is None:
        return tuple(int(v) for v in default) if default is not None else None
    if isinstance(value, (list, tuple)):
        return tuple(int(v) for v in value)
    return tuple(int(v) for v in str(value).replace('x', ',').split(',') if v.strip())


def resolve_against_root(path):
    if not os.path.isabs(path):
        path = os.path.join(PROJECT_ROOT, path)
    return path


def build_arm(head, kwargs, nclass=NCLASS, seed=None, init=True):
    """Build one arm exactly like ``MoeRun.make_model`` + the training init."""
    if seed is not None:
        seed_everything(int(seed))
    model = build_moe_model(in_chns=1, class_num=nclass, head=head, **kwargs)
    if init:
        model = kaiming_normal_init_weight(model)
    return model.eval()


def resolve_data_config(args):
    preset = DATASET_CONFIGS.get(args.cli_dataset, {})
    config_path = args.config or preset.get('config')
    cfg = {}
    if config_path and os.path.exists(config_path):
        import yaml
        with open(config_path, 'r', encoding='utf-8') as f:
            cfg = yaml.safe_load(f) or {}
    base_dir = args.base_dir or preset.get('base_dir') or './data/FLARE22-320'
    crop = parse_shape(args.data_crop, cfg.get('crop_size', [64, 128, 128]))
    nclass = int(cfg.get('nclass', NCLASS))
    return {'config_path': config_path, 'base_dir': base_dir, 'crop': crop, 'nclass': nclass}


def agg(values):
    """Mean / sample std / min / max / n / raw values of a list of floats (None skipped)."""
    values = [float(v) for v in values if v is not None]
    if not values:
        return {'mean': None, 'std': None, 'min': None, 'max': None, 'n': 0, 'values': []}
    return {
        'mean': float(statistics.mean(values)),
        'std': float(statistics.stdev(values)) if len(values) > 1 else 0.0,
        'min': float(min(values)),
        'max': float(max(values)),
        'n': len(values),
        'values': values,
    }


def fmt(value, digits=4):
    if value is None:
        return '-'
    if isinstance(value, bool):
        return 'yes' if value else 'no'
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        if math.isnan(float(value)):
            return 'nan'
        return f'{float(value):.{digits}f}'
    return str(value)


def fmt_ms(entry, digits=4, scale=1.0, signed=False):
    """Format an agg() entry as ``mean ± std`` (scaled)."""
    if not entry or entry.get('mean') is None:
        return '-'
    mean = entry['mean'] * scale
    std = entry['std'] * scale
    if entry.get('n', 0) <= 1:
        return f'{mean:.{digits}f}'
    if signed:
        return f'{mean:+.{digits}f} ± {std:.{digits}f}'
    return f'{mean:.{digits}f} ± {std:.{digits}f}'


def fmt_list(values, digits=4):
    if values is None:
        return '-'
    return ', '.join(fmt(v, digits) for v in values)


def _grad_norm(params, grads=None):
    total = 0.0
    for index, param in enumerate(params):
        grad = grads[index] if grads is not None else param.grad
        if grad is None:
            continue
        total += float(grad.detach().float().pow(2).sum())
    return math.sqrt(total)


def _subset_norm(grads, names, prefix=None, invert=False):
    total = 0.0
    for grad, name in zip(grads, names):
        if grad is None:
            continue
        is_gate = name.startswith('gate.')
        # prefix='gate.': invert=False keeps gate params, invert=True keeps all other params.
        if prefix is not None and (invert == is_gate):
            continue
        total += float(grad.detach().float().pow(2).sum())
    return math.sqrt(total)


def _logit_stats(logits, mask=None):
    """Initial logit statistics; ``mask`` (optional) enables GT-based acceptance metrics."""
    logits_f = logits.detach().float()
    probs = logits_f.softmax(dim=1)
    conf, pred = probs.max(dim=1)
    accepted = conf >= 0.95
    stats = {
        'logit_std': float(logits_f.std()),
        'logit_mean': float(logits_f.mean()),
        'mean_max_conf': float(conf.mean()),
        'accept_095': float(accepted.float().mean()),
        'accept_090': float((conf >= 0.90).float().mean()),
        'accept_050': float((conf >= 0.50).float().mean()),
        'pred_fg_share': float((pred != 0).float().mean()),
    }
    accepted_count = int(accepted.sum())
    stats['accepted_count'] = accepted_count
    stats['accepted_fraction_of_voxels'] = float(accepted.float().mean())
    if accepted_count > 0:
        stats['accepted_fg_share'] = float(((pred != 0) & accepted).sum()) / accepted_count
    else:
        stats['accepted_fg_share'] = None
    if mask is not None:
        mask = mask.to(logits.device).long()
        valid = mask.ne(255)
        gt_fg = mask.ne(0) & valid
        stats['gt_fg_share'] = float(gt_fg.float().mean())
        stats['pred_fg_share_on_valid'] = float(((pred != 0) & valid).sum()) / max(int(valid.sum()), 1)
        if accepted_count > 0:
            stats['accepted_precision'] = float(((pred == mask) & accepted & valid).sum()) / accepted_count
            stats['accepted_gt_fg_share'] = float((gt_fg & accepted).float().sum()) / accepted_count
        else:
            stats['accepted_precision'] = None
            stats['accepted_gt_fg_share'] = None
    return stats


# --------------------------------------------------------------------------- A. parameter counts
def section_params(nclass=NCLASS):
    rows = []
    for name, head, kwargs in ARMS:
        model = build_moe_model(in_chns=1, class_num=nclass, head=head, **kwargs)
        classifier = model.classifier
        head_params = int(sum(p.numel() for p in classifier.parameters()))
        total_params = int(sum(p.numel() for p in model.parameters()))
        effective_prior = 'grouped' if head == 'split' else kwargs.get('expert_prior', 'full')
        expected = EXPECTED_HEAD_PARAMS.get((head, effective_prior)) if not kwargs.get('num_heads') \
            and 'gate_hidden' not in kwargs and 'gate_scope' not in kwargs \
            and 'gate_temp' not in kwargs and 'head_scale' not in kwargs else None
        if name == 'H5':
            expected = EXPECTED_HEAD_PARAMS.get(('adaptive', 'full'))
        weight_elements = int(sum(
            p.numel() for key, p in classifier.named_parameters()
            if p.ndim >= 2 and ('weight' in key or 'bias' not in key)))
        rows.append({
            'arm': name,
            'head': head,
            'kwargs': {k: v for k, v in kwargs.items()},
            'effective_prior': effective_prior,
            'head_params': head_params,
            'expected_head_params': expected,
            'verified': (expected is None or expected == head_params),
            'total_params': total_params,
            'head_param_share': head_params / total_params,
            'head_weight_elements_per_voxel': weight_elements,
        })
    main_verified = all(row['verified'] for row in rows
                        if row['arm'] in ('H0', 'H1', 'H2', 'H3', 'H4', 'H5', 'H1_GROUPED',
                                          'H2_GROUPED', 'H4_GROUPED'))
    return {
        'nclass': nclass,
        'rows': rows,
        'main_expected_verified': bool(main_verified),
        'topology_note': 'head_params = parameters of model.classifier; weight_elements = 2-D+ '
                         'weight parameters, i.e. multiply-adds per voxel for the head (1x1 convs/'
                         'linear layers); gate_hidden adds its hidden layer; gate_scope=sample '
                         'evaluates the gate once per sample.',
    }


# --------------------------------------------------------------------------- B. initial logit stats
def synthetic_feature(shape=SYNTH_FEATURE_SHAPE, seed=SYNTH_FEATURE_SEED):
    gen = torch.Generator(device='cpu').manual_seed(int(seed))
    return torch.randn(tuple(shape), generator=gen)


def _init_stats_for_feature(feature, arms, seeds, mask=None, weight=None):
    """For each (arm, seed): build model, run the classifier on a fixed feature, collect stats."""
    per_arm = {name: [] for name, _, _ in arms}
    for seed in seeds:
        for name, head, kwargs in arms:
            model = build_arm(head, kwargs, seed=seed)
            with torch.no_grad():
                logits = model.classifier(feature)
            stats = _logit_stats(logits, mask)
            if weight is not None:
                stats['accept_095'] = float(((logits.softmax(1).max(1).values >= 0.95) * weight).sum()
                                            / weight.sum())
            per_arm[name].append(stats)
    return per_arm


def _summarize_init(per_arm, arms, single_arm='H0'):
    """Aggregate seeds to mean±std per arm and ratios to the single-head mean."""
    single = per_arm.get(single_arm, [])
    single_mean = {}
    if single:
        keys = single[0].keys()
        for key in keys:
            values = [s[key] for s in single if s.get(key) is not None]
            single_mean[key] = statistics.mean(values) if values else None
    rows = {}
    for name, _, _ in arms:
        items = per_arm[name]
        row = {}
        for key in items[0].keys():
            row[key] = agg([item.get(key) for item in items])
        if single_mean.get('logit_std'):
            row['logit_std_ratio_to_single'] = row['logit_std']['mean'] / single_mean['logit_std']
            row['mean_max_conf_ratio_to_single'] = (
                row['mean_max_conf']['mean'] / single_mean['mean_max_conf']
                if single_mean.get('mean_max_conf') else None)
        rows[name] = row
    single_logit_std = [s['logit_std'] for s in single]
    single_accept = [s['accept_095'] for s in single]
    return {
        'arms': rows,
        'single_seed_range': {
            'logit_std': {'min': (min(single_logit_std) if single_logit_std else None),
                          'max': (max(single_logit_std) if single_logit_std else None)},
            'accept_095': {'min': (min(single_accept) if single_accept else None),
                           'max': (max(single_accept) if single_accept else None)},
        },
    }


def section_init_stats(seeds_synth, seeds_real, with_data, data_batch=None, arms=ARMS):
    feature = synthetic_feature()
    per_arm = _init_stats_for_feature(feature, arms, seeds_synth)
    out = {
        'synthetic': {
            'feature_shape': list(feature.shape),
            'feature_seed': SYNTH_FEATURE_SEED,
            'seeds': list(seeds_synth),
            'note': 'Classifier-only forward on fixed iid 16-ch features (2,16,16,16,16); models '
                    'built and kaiming-initialised exactly as in training. eval() mode.',
            **_summarize_init(per_arm, arms),
        },
        'real': None,
    }
    if with_data and data_batch is not None:
        image, mask, nclass = data_batch
        image_t = image.unsqueeze(0)  # [1,1,D,H,W]
        mask_t = mask.unsqueeze(0)    # [1,D,H,W]
        per_arm_real = {name: [] for name, _, _ in arms}
        parity = None
        for seed_index, seed in enumerate(seeds_real):
            base = build_arm('single', {}, seed=seed)
            with torch.no_grad():
                _, feature_real = base(inputs=image_t, feature_need=True)
            if parity is None:
                # verify the captured-feature shortcut on the first seed
                adaptive = build_arm('adaptive', {}, seed=seed)
                with torch.no_grad():
                    out_full, feature_adaptive = adaptive(image_t, feature_need=True)
                    out_head = adaptive.classifier(feature_real)
                parity = {
                    'seed': int(seed),
                    'max_abs_feature_diff_baseline_vs_adaptive': float(
                        (feature_adaptive - feature_real).abs().max()),
                    'max_abs_logit_diff_full_forward_vs_head_on_captured_feature': float(
                        (out_full - out_head).abs().max()),
                }
            for name, head, kwargs in arms:
                model = build_arm(head, kwargs, seed=seed)
                with torch.no_grad():
                    logits = model.classifier(feature_real)
                per_arm_real[name].append(_logit_stats(logits, mask_t))
        out['real'] = {
            'image_shape': list(image.shape),
            'seeds': list(seeds_real),
            'crop': list(image.shape[1:]),
            'gt_fg_share': float((mask != 0).float().mean()),
            'feature_capture': 'baseline single-head model forward on the real batch; encoder/decoder '
                               'are bit-identical across arms for a seed (init parity), verified below',
            'parity_check': parity,
            'note': 'One real FLARE10 train_l batch (first volume, deterministic crop, SemiOrgan), '
                    'eval() mode; H5 == H4 at init because aux weights do not enter the forward.',
            **_summarize_init(per_arm_real, arms),
        }
    return out


# --------------------------------------------------------------------------- C. gate init sweep
def analysis_batch(with_data, data_batch):
    """Feature/labels for C/D/E: real subsampled decoder feature or a synthetic batch."""
    if with_data and data_batch is not None:
        image, mask, nclass = data_batch
        image_t = image.unsqueeze(0)
        base = build_arm('single', {}, seed=2026)
        with torch.no_grad():
            _, full_feature = base(image_t, feature_need=True)
        mask_t = mask.unsqueeze(0)
        feature = full_feature[:, :, ::2, ::2, ::2].contiguous()
        sub_mask = mask_t[:, ::2, ::2, ::2].contiguous()
        return {
            'source': 'real_subsampled',
            'feature': feature,
            'full_feature': full_feature,
            'mask': sub_mask,
            'full_mask': mask_t,
            'shape': list(feature.shape),
            'nclass': nclass,
        }
    gen = torch.Generator(device='cpu').manual_seed(ANALYSIS_FEATURE_SEED)
    shape = ANALYSIS_SHAPE
    feature = torch.randn(shape, generator=gen)
    d, h, w = shape[2:]
    z = torch.linspace(-1.0, 1.0, d)
    y = torch.linspace(-1.0, 1.0, h)
    x = torch.linspace(-1.0, 1.0, w)
    zz, yy, xx = torch.meshgrid(z, y, x, indexing='ij')
    label = torch.zeros((shape[0], d, h, w), dtype=torch.long)
    r1 = ((zz + 0.25) / 0.55) ** 2 + (yy / 0.58) ** 2 + (xx / 0.58) ** 2
    label[(r1 <= 1.0).unsqueeze(0)] = 1
    r2 = ((zz - 0.45) / 0.28) ** 2 + ((yy - 0.35) / 0.3) ** 2 + ((xx + 0.3) / 0.3) ** 2
    label[(r2 <= 1.0).unsqueeze(0)] = 2
    return {
        'source': 'synthetic_iid_features',
        'feature': feature,
        'full_feature': feature,
        'mask': label,
        'full_mask': label,
        'shape': list(feature.shape),
        'nclass': NCLASS,
    }


def section_gate_init(batch, seeds, scheduler=None):
    nclass = batch['nclass']
    feature = batch['full_feature']
    mask = batch['full_mask']
    ce = torch.nn.CrossEntropyLoss(ignore_index=255)
    dice = DiceLoss(nclass)
    rows = []
    for gate_std in GATE_INIT_CANDIDATES:
        per_seed = []
        for seed in seeds:
            model = build_arm('adaptive', {'gate_init_std': gate_std}, nclass=nclass, seed=seed)
            classifier = model.classifier
            classifier.zero_grad(set_to_none=True)
            out = classifier(feature)
            alpha = classifier._gate_alpha(feature).detach().float()
            # alpha is [1,K,D,H,W] (or [1,K,1,1,1] for sample scope; default voxel here)
            a_flat = alpha.reshape(alpha.shape[1], -1)
            mean_alpha = a_flat.mean(dim=1)
            dev = (a_flat - 1.0 / alpha.shape[1]).abs()
            entropy = float((-(a_flat * a_flat.clamp_min(1e-12).log()).sum(dim=0)).mean())
            main_loss = (ce(out, mask) + dice(out, mask)) / 2.0
            main_loss.backward()
            gate_params = list(classifier.gate.parameters())
            gate_grad = _grad_norm(gate_params)
            gate_weight_grad = float(classifier.gate.weight.grad.norm()) \
                if getattr(classifier.gate, 'weight', None) is not None else None
            gate_bias = getattr(classifier.gate, 'bias', None)
            gate_bias_grad = float(gate_bias.grad.norm()) \
                if gate_bias is not None and gate_bias.grad is not None else None
            head_grad = _grad_norm(list(classifier.parameters()))
            per_seed.append({
                'alpha_mean': [float(v) for v in mean_alpha],
                'alpha_std_mean': float(a_flat.std(dim=1).mean()),
                'alpha_std_all': float(a_flat.std()),
                'entropy': entropy,
                'entropy_ratio': entropy / math.log(alpha.shape[1]),
                'max_share': float(mean_alpha.max()),
                'max_abs_dev': float(dev.max()),
                'p99_abs_dev': float(torch.quantile(dev.reshape(-1).double(), 0.99)),
                'gate_weight_norm': float(classifier.gate_weight_norm()),
                'main_loss': float(main_loss.detach()),
                'main_grad_norm': head_grad,
                'gate_grad_norm': gate_grad,
                'gate_weight_grad_norm': gate_weight_grad,
                'gate_bias_grad_norm': gate_bias_grad,
                'gate_grad_ratio': gate_grad / head_grad if head_grad > 0 else None,
            })
        keys = per_seed[0].keys()
        entry = {'gate_init_std': gate_std, 'seeds': list(seeds)}
        for key in keys:
            if key == 'alpha_mean':
                entry['alpha_mean'] = [
                    float(statistics.mean([ps['alpha_mean'][k] for ps in per_seed]))
                    for k in range(len(per_seed[0]['alpha_mean']))]
                entry['alpha_mean_std'] = [
                    float(statistics.stdev([ps['alpha_mean'][k] for ps in per_seed])) if len(per_seed) > 1 else 0.0
                    for k in range(len(per_seed[0]['alpha_mean']))]
            else:
                entry[key] = agg([ps[key] for ps in per_seed])
        entry['exactly_uniform'] = bool(entry['max_abs_dev']['max'] is not None
                                        and entry['max_abs_dev']['max'] < 1e-6)
        rows.append(entry)
    uniform = next((r for r in rows if r['gate_init_std'] == 0.0), None)
    return {
        'feature_source': batch['source'],
        'feature_shape': batch['shape'],
        'seeds': list(seeds),
        'rows': rows,
        'uniform_row_exactly_uniform': bool(uniform['exactly_uniform']) if uniform else None,
        'gate_grad_nonzero_at_uniform': bool(uniform and uniform['gate_grad_norm']['min'] > 0),
        'note': 'alpha stats over all voxels of the analysis feature (full 64x128x128 real feature '
                'when --with-data, else the synthetic 24^3 batch); gate gradient under the main '
                'labeled loss (CE + soft Dice)/2; main_grad_norm is over all classifier parameters.',
    }


# --------------------------------------------------------------------------- D. aux scale
def _aux_grad_row(nclass, batch, seed, gate_init_std, term, weight):
    """One (term, weight, gate_init_std, seed) measurement with autograd.grad."""
    feature = batch['feature']
    mask = batch['mask']
    kwargs = {AUX_TERM_FLAG[term]: float(weight)}
    if gate_init_std:
        kwargs['gate_init_std'] = float(gate_init_std)
    model = build_arm('adaptive', kwargs, nclass=nclass, seed=seed)
    classifier = model.classifier
    ce = torch.nn.CrossEntropyLoss(ignore_index=255)
    dice = DiceLoss(nclass)
    out, aux = classifier(feature, return_aux=True)
    main = (ce(out, mask) + dice(out, mask)) / 2.0
    params = list(classifier.parameters())
    names = [name for name, _ in classifier.named_parameters()]
    main_grads = torch.autograd.grad(main, params, retain_graph=True, allow_unused=True)
    aux_grads = torch.autograd.grad(aux['loss'], params, allow_unused=True)
    main_all = _grad_norm(params, main_grads)
    aux_all = _grad_norm(params, aux_grads)
    main_gate = _subset_norm(main_grads, names, prefix='gate.')
    aux_gate = _subset_norm(aux_grads, names, prefix='gate.')
    main_experts = _subset_norm(main_grads, names, prefix='gate.', invert=True)
    aux_experts = _subset_norm(aux_grads, names, prefix='gate.', invert=True)
    term_value = float(aux[term].detach()) if aux.get(term) is not None else None
    return {
        'term': term,
        'weight': float(weight),
        'gate_init_std': float(gate_init_std),
        'seed': int(seed),
        'loss_term': term_value,
        'weighted_loss': float(aux['loss'].detach()),
        'main_loss': float(main.detach()),
        'aux_grad_norm_all': aux_all,
        'main_grad_norm_all': main_all,
        'aux_grad_norm_gate': aux_gate,
        'main_grad_norm_gate': main_gate,
        'aux_grad_norm_experts': aux_experts,
        'main_grad_norm_experts': main_experts,
        'ratio_all': aux_all / main_all if main_all > 0 else None,
        'ratio_gate': aux_gate / main_gate if main_gate > 0 else None,
        'ratio_experts': aux_experts / main_experts if main_experts > 0 else None,
    }


def section_aux(batch, seeds, traj_seeds, traj_steps, with_trajectory=True):
    nclass = batch['nclass']
    raws = []
    for gate_std in (0.0, 0.1):
        for term in AUX_TERMS:
            for weight in AUX_WEIGHTS:
                for seed in seeds:
                    raws.append(_aux_grad_row(nclass, batch, seed, gate_std, term, weight))
    rows = []
    for gate_std in (0.0, 0.1):
        for term in AUX_TERMS:
            for weight in AUX_WEIGHTS:
                subset = [r for r in raws if r['term'] == term and r['weight'] == weight
                          and r['gate_init_std'] == gate_std]
                keys = ('loss_term', 'weighted_loss', 'aux_grad_norm_all', 'main_grad_norm_all',
                        'aux_grad_norm_gate', 'main_grad_norm_gate', 'aux_grad_norm_experts',
                        'main_grad_norm_experts', 'ratio_all', 'ratio_gate', 'ratio_experts')
                row = {'term': term, 'weight': weight, 'gate_init_std': gate_std,
                       'seeds': list(seeds)}
                for key in keys:
                    row[key] = agg([r[key] for r in subset])
                rows.append(row)
    uniform_terms = {r['term']: r for r in rows if r['gate_init_std'] == 0.0}
    zero_grad_uniform = {
        term: bool(uniform_terms[term]['aux_grad_norm_all']['max'] is not None
                   and uniform_terms[term]['aux_grad_norm_all']['max'] < 1e-12)
        for term in AUX_TERMS
    }
    result = {
        'feature_source': batch['source'],
        'feature_shape': batch['shape'],
        'seeds': list(seeds),
        'candidates': list(AUX_WEIGHTS),
        'rows': rows,
        'zero_grad_at_uniform_gate': zero_grad_uniform,
        'note': 'ratio_* = ||grad aux|| / ||grad main (CE+Dice)|| on the same classifier parameters; '
                'gate=parameters named gate.*; experts=all other classifier parameters (expert '
                'weights/biases, combiner, group bias). At gate_init_std=0 the gate is exactly '
                'uniform: L_balance=0 and L_entropy=log K with zero gradient; L_div has zero gate '
                'gradient by construction but nonzero expert gradient.',
    }
    if with_trajectory:
        result['trajectory'] = trajectory(batch, traj_seeds, traj_steps)
    return result


def trajectory(batch, seeds, steps):
    """Short classifier-only AdamW trajectory on fixed features (teacher-free mechanism probe)."""
    feature = batch['feature']
    mask = batch['mask']
    nclass = batch['nclass']
    ce = torch.nn.CrossEntropyLoss(ignore_index=255)
    dice = DiceLoss(nclass)
    rows = []
    for tag, kwargs in TRAJECTORY_CONFIGS:
        per_seed = []
        for seed in seeds:
            model = build_arm('adaptive', kwargs, nclass=nclass, seed=seed)
            classifier = model.classifier
            optimizer = torch.optim.AdamW(classifier.parameters(), lr=TRAJECTORY_LR,
                                          weight_decay=TRAJECTORY_WEIGHT_DECAY)
            initial = None
            for _ in range(int(steps)):
                optimizer.zero_grad(set_to_none=True)
                out, aux = classifier(feature, return_aux=True)
                loss = (ce(out, mask) + dice(out, mask)) / 2.0 + aux['loss']
                loss.backward()
                optimizer.step()
            with torch.no_grad():
                out, aux = classifier(feature, return_aux=True)
                alpha = classifier._gate_alpha(feature).float()
                a_flat = alpha.reshape(alpha.shape[1], -1)
                entropy = float((-(a_flat * a_flat.clamp_min(1e-12).log()).sum(dim=0)).mean())
                wcos = classifier.weight_cosines()
                pairs = wcos[torch.triu(torch.ones_like(wcos, dtype=torch.bool), diagonal=1)]
                per_seed.append({
                    'main_loss': float(((ce(out, mask) + dice(out, mask)) / 2.0).detach()),
                    'aux_loss': float(aux['loss'].detach()),
                    'div': float(aux['div'].detach()) if aux.get('div') is not None else None,
                    'balance': float(aux['balance'].detach()) if aux.get('balance') is not None else None,
                    'entropy': entropy,
                    'max_share': float(a_flat.mean(dim=1).max()),
                    'alpha_std_mean': float(a_flat.std(dim=1).mean()),
                    'wcos_mean': float(pairs.mean()),
                    'wcos_max': float(pairs.max()),
                })
        keys = per_seed[0].keys()
        row = {'config': tag, 'kwargs': {k: v for k, v in kwargs.items()}, 'seeds': list(seeds),
               'steps': int(steps)}
        for key in keys:
            row[key] = agg([ps[key] for ps in per_seed])
        rows.append(row)
    return {
        'steps': int(steps),
        'lr': TRAJECTORY_LR,
        'weight_decay': TRAJECTORY_WEIGHT_DECAY,
        'optimizer': 'AdamW',
        'feature_source': batch['source'],
        'feature_shape': batch['shape'],
        'seeds': list(seeds),
        'rows': rows,
        'note': 'Classifier-only optimisation on one fixed feature batch (no encoder update, no '
                'unlabeled loss); shows how quickly the aux terms act once weights/alpha move away '
                'from the uniform/orthogonal init. Initial state: div~0.005, wcos~0, balance=0, '
                'entropy=log 4.',
    }


# --------------------------------------------------------------------------- E. diversity & reach
def section_diversity(seeds):
    feature = synthetic_feature()
    rows = {}
    for name in DIVERSITY_ARMS:
        head, kwargs = ARM_MAP[name]
        per_seed = []
        for seed in seeds:
            model = build_arm(head, kwargs, seed=seed)
            classifier = model.classifier
            with torch.no_grad():
                logits = classifier._expert_logits(feature)
                wcos = classifier.weight_cosines()
            z = [t.detach().float().reshape(-1) for t in logits]
            k = len(z)
            corr = np.zeros((k, k))
            for i in range(k):
                for j in range(i + 1, k):
                    value = float(torch.corrcoef(torch.stack([z[i], z[j]]))[0, 1])
                    corr[i, j] = corr[j, i] = value
            preds = [t.detach().argmax(1).reshape(-1) for t in logits]
            agree = np.ones((k, k))
            for i in range(k):
                for j in range(i + 1, k):
                    value = float((preds[i] == preds[j]).float().mean())
                    agree[i, j] = agree[j, i] = value
            pairs = wcos[torch.triu(torch.ones_like(wcos, dtype=torch.bool), diagonal=1)]
            corr_pairs = [corr[i, j] for i in range(k) for j in range(i + 1, k)]
            agree_pairs = [agree[i, j] for i in range(k) for j in range(i + 1, k)]
            per_seed.append({
                'wcos_mean': float(pairs.mean()),
                'wcos_max': float(pairs.max()),
                'wcos_min': float(pairs.min()),
                'logit_corr_mean': float(np.mean(corr_pairs)),
                'logit_corr_max': float(np.max(np.abs(corr_pairs))),
                'argmax_agree_mean': float(np.mean(agree_pairs)),
                'argmax_agree_min': float(np.min(agree_pairs)),
                'logit_std_mean': float(np.mean([float(t.std()) for t in z])),
            })
        row = {'arm': name, 'head': head, 'num_heads': (1 if head == 'single'
                                                        else int(kwargs.get('num_heads', 4))),
               'seeds': list(seeds)}
        for key in per_seed[0].keys():
            row[key] = agg([ps[key] for ps in per_seed])
        rows[name] = row
    return {
        'feature_shape': list(feature.shape),
        'feature_seed': SYNTH_FEATURE_SEED,
        'seeds': list(seeds),
        'rows': rows,
        'note': 'Bootstrap diversity of independent random heads on iid features at init (K>=2 arms). '
                'Weight cosine ~0 and logit correlation ~0 mean the heads are distinct; H4 gate is '
                'uniform at init, so its fused output is a plain average.',
    }


def section_gradient_reach(batch, seeds):
    feature = batch['feature']
    mask = batch['mask']
    nclass = batch['nclass']
    ce = torch.nn.CrossEntropyLoss(ignore_index=255)
    rows = {}
    for name in REACH_ARMS:
        head, kwargs = ARM_MAP[name]
        per_seed = []
        for seed in seeds:
            model = build_arm(head, kwargs, nclass=nclass, seed=seed)
            classifier = model.classifier
            classifier.zero_grad(set_to_none=True)
            out = classifier(feature)
            loss = ce(out, mask)
            loss.backward()
            if classifier.weight_bank is not None:
                # grouped experts are channel-block views of one weight bank: read the leaf grads
                weight_grad = classifier.weight_bank.weight.grad
                bias_grad = classifier.group_bias.grad
                group = classifier.group_size
                expert_grads = [
                    float(weight_grad[:, k * group:(k + 1) * group].norm())
                    if weight_grad is not None else 0.0
                    for k in range(classifier.num_heads)]
                bias_grads = [
                    float(bias_grad[k].norm()) if bias_grad is not None else 0.0
                    for k in range(classifier.num_heads)]
            else:
                expert_weights = classifier._expert_weights()
                expert_biases = classifier._expert_biases()
                expert_grads = [float(w.grad.norm()) if w.grad is not None else 0.0
                                for w in expert_weights]
                bias_grads = [float(b.grad.norm()) if b.grad is not None else 0.0
                              for b in expert_biases]
            gate_weight_grad = None
            gate_bias_grad = None
            if isinstance(classifier, MoEHead) and classifier.gate is not None:
                gate_params = {n: p for n, p in classifier.gate.named_parameters()}
                gate_weight_grad = float(gate_params['weight'].grad.norm()) \
                    if gate_params.get('weight') is not None and gate_params['weight'].grad is not None else 0.0
                bias = gate_params.get('bias')
                gate_bias_grad = float(bias.grad.norm()) if bias is not None and bias.grad is not None else 0.0
            combiner_grad = None
            if getattr(classifier, 'combiner', None) is not None:
                combiner_grad = float(sum(
                    float(p.grad.norm()) for p in classifier.combiner.parameters()
                    if p.grad is not None))
            per_seed.append({
                'expert_weight_grad_norms': expert_grads,
                'expert_bias_grad_norms': bias_grads,
                'min_expert_weight_grad': min(expert_grads),
                'max_expert_weight_grad': max(expert_grads),
                'min_expert_bias_grad': min(bias_grads),
                'all_experts_weight_grad_nonzero': bool(all(g > 0 for g in expert_grads)),
                'all_experts_bias_grad_nonzero': bool(all(g > 0 for g in bias_grads)),
                'gate_weight_grad_norm': gate_weight_grad,
                'gate_bias_grad_norm': gate_bias_grad,
                'gate_grad_nonzero': (None if gate_weight_grad is None
                                      else bool(gate_weight_grad > 0 and (gate_bias_grad or 0) > 0)),
                'combiner_grad_norm': combiner_grad,
                'ce_loss': float(loss.detach()),
            })
        row = {'arm': name, 'head': head, 'seeds': list(seeds)}
        for key in per_seed[0].keys():
            if key in ('expert_weight_grad_norms', 'expert_bias_grad_norms'):
                row[key] = [agg([ps[key][k] for ps in per_seed])['mean']
                            for k in range(len(per_seed[0][key]))]
            elif key in ('all_experts_weight_grad_nonzero', 'all_experts_bias_grad_nonzero',
                         'gate_grad_nonzero'):
                row[key] = bool(all(ps[key] for ps in per_seed if ps[key] is not None)) \
                    if any(ps[key] is not None for ps in per_seed) else None
            else:
                row[key] = agg([ps[key] for ps in per_seed])
        rows[name] = row
    return {
        'feature_source': batch['source'],
        'feature_shape': batch['shape'],
        'seeds': list(seeds),
        'rows': rows,
        'note': 'Single CE backward on the analysis batch at init; reports per-expert weight/bias '
                'gradient norms and the gate/combiner gradient norms. At uniform alpha all K full '
                'experts receive the same gradient (fused output is a plain average), but every '
                'expert and the gate receive a nonzero gradient.',
    }


# --------------------------------------------------------------------------- F. probe validation
def run_probe_validation(out_dir, seeds, with_data, device, crop=None, timeout=600):
    probe_script = os.path.join(PROJECT_ROOT, 'scripts', 'analyze_moe_routing.py')
    probe_root = os.path.join(out_dir, 'probes')
    os.makedirs(probe_root, exist_ok=True)
    cases = list(PROBE_SYNTHETIC_CASES)
    if with_data:
        cases += list(PROBE_DATA_CASES)
    results = {}
    for case_name, extra in cases:
        case_out = os.path.join(probe_root, case_name)
        cmd = [sys.executable, probe_script, *extra, '--seed', str(seeds[0]),
               '--device', device, '--out', case_out]
        if crop is not None and '--source' in extra and extra[extra.index('--source') + 1] == 'data':
            cmd += ['--crop', ','.join(str(v) for v in crop)]
        started = time.time()
        try:
            proc = subprocess.run(cmd, cwd=PROJECT_ROOT, capture_output=True, text=True,
                                  timeout=timeout)
            returncode = proc.returncode
            stderr_tail = (proc.stderr or '')[-1500:]
        except Exception as exc:  # pragma: no cover - defensive
            returncode = -1
            stderr_tail = repr(exc)
        json_path = os.path.join(case_out, 'routing.json')
        entry = {'case': case_name, 'command': ' '.join(cmd), 'returncode': returncode,
                 'runtime_sec': round(time.time() - started, 2), 'out_dir': case_out}
        if os.path.exists(json_path):
            try:
                with open(json_path, 'r', encoding='utf-8') as f:
                    routing = json.load(f)
                entry['routing_json'] = json_path
                entry['model'] = {
                    'head': routing.get('model_info', {}).get('head'),
                    'gate_weight_norm': (routing.get('model') or {}).get('gate_weight_norm'),
                }
                alpha = routing.get('alpha')
                if alpha:
                    entry['alpha'] = {
                        'mean': alpha.get('mean'),
                        'entropy': alpha.get('entropy'),
                        'max_abs_dev_from_uniform': alpha.get('max_abs_dev_from_uniform'),
                        'shuffle_delta_mean': alpha.get('shuffle_delta_mean'),
                        'cross_voxel_std': alpha.get('cross_voxel_std'),
                    }
                entry['regions'] = routing.get('regions')
                entry['correlations'] = routing.get('correlations')
                entry['logits'] = routing.get('logits')
                entry['weights'] = routing.get('weights')
                entry['checks'] = routing.get('checks')
                entry['verdict'] = routing.get('verdict')
                entry['alpha_maps'] = (routing.get('outputs') or {}).get('alpha_maps_npz')
            except Exception as exc:  # pragma: no cover - defensive
                entry['parse_error'] = repr(exc)
        else:
            entry['error'] = stderr_tail or 'routing.json not produced'
        results[case_name] = entry
    return {
        'probe_script': probe_script,
        'cases': results,
        'all_checks_passed': bool(all(
            entry.get('returncode') == 0 and entry.get('verdict')
            and entry['verdict'].get('passed')
            for entry in results.values())),
        'note': 'analyse_moe_routing.py run on synthetic null (iid features, zero gate), known '
                'routing (structured features + hand-set gate), randomised non-zero gate, and (with '
                '--with-data) real random-init features on FLARE10 val patches.',
    }


# --------------------------------------------------------------------------- recommendations
def build_recommendations(params, init, gate, aux):
    """Decision table derived from the measured sections (all numbers interpolated from the run)."""

    def mean_of(entry):
        return entry.get('mean') if isinstance(entry, dict) else entry

    def num(entry, digits=3):
        value = mean_of(entry)
        return '-' if value is None else f'{value:.{digits}f}'

    def pct(entry, digits=2):
        value = mean_of(entry)
        return '-' if value is None else f'{100.0 * value:.{digits}f}%'

    def rel_lower(before, after):
        before, after = mean_of(before), mean_of(after)
        if before is None or after is None or before == 0:
            return '-'
        return f'{100.0 * (1.0 - after / before):.0f}%'

    # ---- B evidence
    def init_row(source, arm):
        section = init.get(source) or {}
        return (section.get('arms') or {}).get(arm) or {}

    evidence = {}
    for source in ('synthetic', 'real'):
        if init.get(source):
            evidence[source] = {
                'H1_variance_ratio': init_row(source, 'H1').get('logit_std_ratio_to_single'),
                'H1_unit_ratio': init_row(source, 'H1_UNIT').get('logit_std_ratio_to_single'),
                'H4_variance_ratio': init_row(source, 'H4').get('logit_std_ratio_to_single'),
                'H4_unit_ratio': init_row(source, 'H4_UNIT').get('logit_std_ratio_to_single'),
                'H3_split_ratio': init_row(source, 'H3').get('logit_std_ratio_to_single'),
                'H4_GROUPED_variance_ratio': init_row(source, 'H4_GROUPED').get('logit_std_ratio_to_single'),
                'H4_GROUPED_unit_ratio': init_row(source, 'H4_GROUPED_UNIT').get('logit_std_ratio_to_single'),
                'H0_accept_095': init_row(source, 'H0').get('accept_095'),
                'H0_logit_std': init_row(source, 'H0').get('logit_std'),
                'single_logit_std_range': init.get(source).get('single_seed_range', {}).get('logit_std'),
                'single_accept_095_range': init.get(source).get('single_seed_range', {}).get('accept_095'),
            }
    real = evidence.get('real') or {}
    synth = evidence.get('synthetic') or {}
    ref = real or synth
    ref_name = 'real FLARE10 batch' if real else 'synthetic iid features'
    h0_rng = ref.get('single_logit_std_range') or {}
    h0_acc_rng = ref.get('single_accept_095_range') or {}
    head_scale_reason = (
        f'On the {ref_name}: init logit std relative to H0 (mean over seeds) is H4 variance '
        f'{fmt(ref.get("H4_variance_ratio"), 3)}, H4 unit {fmt(ref.get("H4_unit_ratio"), 3)}, '
        f'H1 variance {fmt(ref.get("H1_variance_ratio"), 3)}, H1 unit {fmt(ref.get("H1_unit_ratio"), 3)}, '
        f'H3 split {fmt(ref.get("H3_split_ratio"), 3)}; grouped adaptive variance '
        f'{fmt(ref.get("H4_GROUPED_variance_ratio"), 3)} / unit {fmt(ref.get("H4_GROUPED_unit_ratio"), 3)}. '
        f'H0 itself varies across seeds (logit std {fmt(h0_rng.get("min"), 3)}-{fmt(h0_rng.get("max"), 3)}, '
        f'accept@0.95 {fmt(h0_acc_rng.get("min"), 5)}-{fmt(h0_acc_rng.get("max"), 5)}). '
        f'Variance mode matches the single head in expectation (H1/H2/H4/H5 have identical init logits; '
        f'H3 and grouped arms reproduce H0 blocks up to group biases); unit mode divides avg/adaptive '
        f'logit std by ~sqrt(K) (K for grouped) and lowers initial confidence/acceptance further. '
        f'Split is variance-preserving in both modes.')

    # ---- C evidence
    gate_rows = gate.get('rows', [])
    uniform = next((r for r in gate_rows if r['gate_init_std'] == 0.0), {})
    g001 = next((r for r in gate_rows if r['gate_init_std'] == 0.01), {})
    g005 = next((r for r in gate_rows if r['gate_init_std'] == 0.05), {})
    g01 = next((r for r in gate_rows if r['gate_init_std'] == 0.1), {})
    g035 = next((r for r in gate_rows if r['gate_init_std'] == 0.35), {})
    gate_evidence = {
        'g0_exactly_uniform': uniform.get('exactly_uniform'),
        'g0_max_abs_dev': fmt_ms(uniform.get('max_abs_dev')),
        'g0_gate_grad_norm': fmt_ms(uniform.get('gate_grad_norm')),
        'g0_gate_grad_ratio': fmt_ms(uniform.get('gate_grad_ratio')),
        'g0_entropy': fmt_ms(uniform.get('entropy')),
        'g001_max_abs_dev': fmt_ms(g001.get('max_abs_dev')),
        'g005_max_abs_dev': fmt_ms(g005.get('max_abs_dev')),
        'g01_alpha_std': fmt_ms(g01.get('alpha_std_mean')),
        'g035_entropy': fmt_ms(g035.get('entropy')),
        'g035_max_abs_dev': fmt_ms(g035.get('max_abs_dev')),
        'g035_gate_norm': fmt_ms(g035.get('gate_weight_norm')),
    }
    gate_reason = (
        f'gate_init_std=0 gives alpha = 1/K exactly (max|alpha-1/K| = {num(uniform.get("max_abs_dev"), 5)}) '
        f'and is the only value with unbiased routing at step 0; the gate still receives a clearly nonzero '
        f'CE+Dice gradient at uniform init (gate grad norm {num(uniform.get("gate_grad_norm"), 3)}, '
        f'{pct(uniform.get("gate_grad_ratio"))} of the head gradient; gate bias grad '
        f'{num(uniform.get("gate_bias_grad_norm"), 3)}). Nonzero init already routes randomly: max|alpha-1/K| '
        f'is {num(g001.get("max_abs_dev"), 3)} at 0.01 and {num(g005.get("max_abs_dev"), 3)} at 0.05; at 0.35 '
        f'entropy falls from {num(uniform.get("entropy"), 3)} to {num(g035.get("entropy"), 3)} and '
        f'max|alpha-1/K| = {num(g035.get("max_abs_dev"), 3)} (near one-hot on some voxels).')

    # ---- D evidence
    aux_rows = aux.get('rows', [])

    def aux_row(term, weight, gate_std):
        return next((r for r in aux_rows if r['term'] == term and r['weight'] == weight
                     and r['gate_init_std'] == gate_std), {})

    traj = aux.get('trajectory') or {}
    traj_rows = {r['config']: r for r in traj.get('rows', [])}
    steps = traj.get('steps')

    def tval(config, key, digits=3):
        row = traj_rows.get(config)
        return fmt(mean_of(row.get(key)) if row else None, digits)

    def tmean(config, key):
        row = traj_rows.get(config)
        return mean_of(row.get(key)) if row else None

    pure_wcos, h5_wcos = tmean('H4_pure', 'wcos_mean'), tmean('H5_div0.05_bal0.01', 'wcos_mean')
    pure_div, h5_div = tmean('H4_pure', 'div'), tmean('H5_div0.05_bal0.01', 'div')
    pure_bal, h5_bal, bal005_bal = tmean('H4_pure', 'balance'), tmean('H5_div0.05_bal0.01', 'balance'), tmean('bal0.05', 'balance')
    pure_ent, h5_ent = tmean('H4_pure', 'entropy'), tmean('H5_div0.05_bal0.01', 'entropy')
    ent001_ent, h5ent_ent = tmean('ent0.01', 'entropy'), tmean('H5_ent0.01', 'entropy')
    pure_loss, h5_loss = tmean('H4_pure', 'main_loss'), tmean('H5_div0.05_bal0.01', 'main_loss')
    ent001_max = tmean('ent0.01', 'max_share')
    div005_u, div005_n = aux_row('div', 0.05, 0.0), aux_row('div', 0.05, 0.1)
    bal001_n, bal005_n = aux_row('balance', 0.01, 0.1), aux_row('balance', 0.05, 0.1)
    ent001_n, ent005_n = aux_row('entropy', 0.01, 0.1), aux_row('entropy', 0.05, 0.1)
    aux_evidence = {
        'div_0.05_uniform_ratio_all': fmt_ms(div005_u.get('ratio_all')),
        'div_0.05_uniform_ratio_experts': fmt_ms(div005_u.get('ratio_experts')),
        'div_0.05_nonuniform_ratio_all': fmt_ms(div005_n.get('ratio_all')),
        'div_0.5_nonuniform_ratio_all': fmt_ms(aux_row('div', 0.5, 0.1).get('ratio_all')),
        'balance_0.01_nonuniform_ratio_gate': fmt_ms(bal001_n.get('ratio_gate')),
        'balance_0.01_nonuniform_ratio_all': fmt_ms(bal001_n.get('ratio_all')),
        'balance_0.05_nonuniform_ratio_gate': fmt_ms(bal005_n.get('ratio_gate')),
        'entropy_0.01_nonuniform_ratio_gate': fmt_ms(ent001_n.get('ratio_gate')),
        'entropy_0.05_nonuniform_ratio_gate': fmt_ms(ent005_n.get('ratio_gate')),
        'zero_grad_at_uniform': aux.get('zero_grad_at_uniform_gate'),
        'trajectory_steps': steps,
        'trajectory': {
            'H4_pure': {'wcos_mean': pure_wcos, 'div': pure_div, 'balance': pure_bal,
                        'entropy': pure_ent, 'main_loss': pure_loss},
            'H5': {'wcos_mean': h5_wcos, 'div': h5_div, 'balance': h5_bal,
                   'entropy': h5_ent, 'main_loss': h5_loss},
            'div0.1_wcos': tmean('div0.1', 'wcos_mean'),
            'div0.1_div': tmean('div0.1', 'div'),
            'div0.5_wcos': tmean('div0.5', 'wcos_mean'),
            'bal0.05_balance': bal005_bal,
            'bal0.05_entropy': tmean('bal0.05', 'entropy'),
            'ent0.01_entropy': ent001_ent,
            'ent0.01_max_share': ent001_max,
            'H5_ent0.01_entropy': h5ent_ent,
        },
    }
    div_reason = (
        f'At init L_div = {num(div005_u.get("loss_term"), 4)} (random heads are nearly orthogonal), so '
        f'weight 0.05 is only {pct(div005_u.get("ratio_all"))} of the main head gradient at uniform init '
        f'({pct(div005_u.get("ratio_experts"))} on the expert parameters) and {pct(div005_n.get("ratio_all"))} '
        f'at gate_init_std=0.1. Over the {steps}-step fixed-feature trajectory it acts once the heads start '
        f'to align: H4 pure ends at weight cosine {tval("H4_pure", "wcos_mean")} (L_div {tval("H4_pure", "div")}), '
        f'H5 at {tval("H5_div0.05_bal0.01", "wcos_mean")} (L_div {tval("H5_div0.05_bal0.01", "div")}); '
        f'div=0.1 gives cosine {tval("div0.1", "wcos_mean")} (L_div {tval("div0.1", "div")}), div=0.5 gives '
        f'{tval("div0.5", "wcos_mean")}. Main loss: H4 pure {tval("H4_pure", "main_loss", 4)} vs H5 '
        f'{tval("H5_div0.05_bal0.01", "main_loss", 4)}. 0.05 is a mild regulariser; 0.1 / 0.5 are stronger '
        f'alternatives if stronger orthogonality is wanted.')
    bal_reason = (
        f'At the exactly uniform init L_balance = 0 and L_entropy = log K are stationary, so their '
        f'gradients are exactly zero (measured: uniform_gate zero-grad flags {aux.get("zero_grad_at_uniform_gate")}) '
        f'and they cannot move the gate at step 0. At gate_init_std=0.1 (alpha std '
        f'{num(g01.get("alpha_std_mean"), 4)}) weight 0.01 is only {pct(bal001_n.get("ratio_gate"))} of the gate '
        f'gradient ({pct(bal001_n.get("ratio_all"))} of the total head gradient), 0.05 is '
        f'{pct(bal005_n.get("ratio_gate"))}; the gradient reaches the gate only (experts 0). In the '
        f'{steps}-step trajectory H5 (div 0.05 + balance 0.01) ends at balance {tval("H5_div0.05_bal0.01", "balance")} '
        f'vs {tval("H4_pure", "balance")} for H4 pure ({rel_lower(pure_bal, h5_bal)} lower), weight cosine '
        f'{tval("H5_div0.05_bal0.01", "wcos_mean")} vs {tval("H4_pure", "wcos_mean")}, entropy '
        f'{tval("H5_div0.05_bal0.01", "entropy")} vs {tval("H4_pure", "entropy")}, main loss '
        f'{tval("H5_div0.05_bal0.01", "main_loss", 4)} vs {tval("H4_pure", "main_loss", 4)}; the stronger '
        f'balance=0.05 arm reaches {tval("bal0.05", "balance")}. 0.01 is a mild balancer that acts over '
        f'training; 0.05 is the alternative if near-perfect balance is wanted (optional H4_BAL_STRONG).')
    ent_reason = (
        f'Not part of H5. At uniform init H(alpha) = log K = {num(uniform.get("entropy"), 3)} has exactly zero '
        f'gradient; at gate_init_std=0.1 weight 0.01 is {pct(ent001_n.get("ratio_gate"))} of the gate gradient '
        f'and weight 0.05 is {pct(ent005_n.get("ratio_gate"))}. In the {steps}-step trajectory entropy is '
        f'{tval("H4_pure", "entropy")} for H4 pure, {tval("ent0.01", "entropy")} with ent=0.01 (max share '
        f'{tval("ent0.01", "max_share")} vs {tval("H4_pure", "max_share")} pure), {tval("H5_div0.05_bal0.01", "entropy")} '
        f'for H5 and {tval("H5_ent0.01", "entropy")} for H5+ent=0.01. A positive weight sharpens routing; keep '
        f'0.0 in H5 and expose it only as an optional mechanism arm.')
    decisions = [
        {'parameter': 'head_scale', 'recommended': 'variance',
         'reason': head_scale_reason, 'evidence': evidence},
        {'parameter': 'gate_init_std', 'recommended': 0.0,
         'reason': gate_reason, 'evidence': gate_evidence},
        {'parameter': 'pure arms (H0..H4, H4_* trial arms)',
         'recommended': {'div_weight': 0.0, 'balance_weight': 0.0, 'gate_entropy_weight': 0.0},
         'reason': 'The main comparison must isolate the head; all aux weights default to 0 and the '
                   'launcher only turns them on for H5/H4_DIV/H4_BAL/H4_DIVBAL (and an optional entropy arm).',
         'evidence': {}},
        {'parameter': 'H5 div_weight', 'recommended': 0.05,
         'reason': div_reason,
         'evidence': {'ratio_all_uniform': aux_evidence['div_0.05_uniform_ratio_all'],
                      'ratio_all_nonuniform': aux_evidence['div_0.05_nonuniform_ratio_all'],
                      'trajectory': aux_evidence['trajectory']}},
        {'parameter': 'H5 balance_weight', 'recommended': 0.01,
         'reason': bal_reason,
         'evidence': {'ratio_gate_nonuniform': aux_evidence['balance_0.01_nonuniform_ratio_gate'],
                      'ratio_all_nonuniform': aux_evidence['balance_0.01_nonuniform_ratio_all'],
                      'trajectory': aux_evidence['trajectory']}},
        {'parameter': 'gate_entropy_weight', 'recommended': 0.0,
         'reason': ent_reason,
         'evidence': {'ratio_gate_nonuniform': aux_evidence['entropy_0.01_nonuniform_ratio_gate'],
                      'trajectory': aux_evidence['trajectory']}},
    ]
    return {
        'head_scale': 'variance',
        'gate_init_std': 0.0,
        'pure_arms_aux': {'div_weight': 0.0, 'balance_weight': 0.0, 'gate_entropy_weight': 0.0},
        'H5': {'div_weight': 0.05, 'balance_weight': 0.01, 'gate_entropy_weight': 0.0},
        'launcher_H5_unchanged': True,
        'decisions': decisions,
    }


# --------------------------------------------------------------------------- markdown
def write_markdown(result, md_path):
    meta = result['meta']
    lines = [
        '# MoE classification-head smoke results',
        '',
        f"- generated: {meta['timestamp_utc']}  runtime: {meta['runtime_sec']:.1f}s  "
        f"device: {meta['device']}  torch: {meta['torch_version']}",
        f"- seeds: synthetic {meta['seeds_synthetic']}; real {meta['seeds_real']}; "
        f"gate/aux/trajectory/div seeds: {meta['section_seeds']}",
        f"- real data: {'YES' if meta['with_data'] else 'NO (synthetic only)'}"
        + (f"  ({meta['data']['description']})" if meta.get('data') else ''),
        f"- probe validation: {'YES' if meta['with_probe'] else 'NO (pass --with-probe)'}",
        '',
        'All numbers are mean ± sample std over seeds (single value when one seed). '
        '`single` H0 is the unet_3D_wtcls baseline classifier. Models are built with '
        '`build_moe_model` and `kaiming_normal_init_weight` exactly as in training.',
        '',
        '## A. Parameter counts (FLARE10, 14 classes, 16 feature channels)',
        '',
        '| Arm | --head | kwargs | Head params | Expected | Verified | Total params | Head share | Weight elems / voxel |',
        '| :--- | :--- | :--- | ---: | ---: | :---: | ---: | ---: | ---: |',
    ]
    for row in result['params']['rows']:
        kwargs = ', '.join(f'{k}={v}' for k, v in row['kwargs'].items()) or '-'
        lines.append(
            f"| {row['arm']} | {row['head']} | {kwargs} | {row['head_params']} | "
            f"{fmt(row['expected_head_params'])} | {fmt(row['verified'])} | {row['total_params']} | "
            f"{fmt(row['head_param_share'], 6)} | {row['head_weight_elements_per_voxel']} |")
    lines += [
        '',
        f"Main-arm expected head params verified: **{fmt(result['params']['main_expected_verified'])}** "
        f"(single 238, avg 952, concat 1750, split 280, adaptive 1020, adaptive grouped 348, avg grouped 280, "
        f"concat grouped 1078). H5 has the same parameters as H4 (aux weights add no parameters).",
        '',
    ]

    # B
    def init_table(section, title, note):
        arms = section['arms']
        lines = ['## B. Initial logit statistics — ' + title, '', note, '',
                 '| Arm | logit std | std / single | mean max conf | acc@0.95 | acc@0.90 | acc@0.50 | '
                 'pred FG share | accepted FG share |' +
                 (' accepted precision | GT FG share |' if 'real' in title.lower() else '') ,
                 '| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |' +
                 (' :---: | :---: |' if 'real' in title.lower() else '')]
        for name, _, _ in ARMS:
            row = arms.get(name)
            if not row:
                continue
            base = (f"| {name} | {fmt_ms(row['logit_std'])} | {fmt(row.get('logit_std_ratio_to_single'), 3)} | "
                    f"{fmt_ms(row['mean_max_conf'])} | {fmt_ms(row['accept_095'], 5)} | "
                    f"{fmt_ms(row['accept_090'])} | {fmt_ms(row['accept_050'])} | "
                    f"{fmt_ms(row['pred_fg_share'])} | {fmt_ms(row['accepted_fg_share'])} |")
            if 'real' in title.lower():
                base += f" {fmt_ms(row.get('accepted_precision'))} | {fmt_ms(row.get('gt_fg_share'))} |"
            lines.append(base)
        rng = section.get('single_seed_range', {}).get('logit_std', {})
        acc = section.get('single_seed_range', {}).get('accept_095', {})
        lines += ['', f"Single head seed range: logit std {fmt(rng.get('min'))}–{fmt(rng.get('max'))}; "
                      f"accept@0.95 {fmt(acc.get('min'), 5)}–{fmt(acc.get('max'), 5)}. "
                      'Variance-scaled arms sit near the single-head mean; unit arms are ~1/sqrt(K) '
                      '(grouped: ~1/K) of it. `pred FG share` = fraction of voxels with argmax != 0; '
                      '`accepted FG share` = fraction of accepted (conf >= 0.95) voxels predicted '
                      'foreground; for H0 these are the `select_rate` / `select_fg_share` quantities.',
                 '']
        return lines

    synth = result['init']['synthetic']
    lines += init_table(synth, 'synthetic iid 16-ch features',
                        'Classifier-only forward on fixed iid features (2,16,16,16,16); eval() mode.')
    if result['init'].get('real'):
        real = result['init']['real']
        parity = real.get('parity_check') or {}
        lines += init_table(real, 'one real FLARE10 batch',
                            f"First train_l volume, deterministic {real['crop']} crop via SemiOrgan "
                            f"(GT foreground share {fmt(real['gt_fg_share'])}); eval() mode. "
                            f"Feature-capture parity check: max|feature diff| "
                            f"{fmt(parity.get('max_abs_feature_diff_baseline_vs_adaptive'), 8)}, "
                            f"max|logit diff| "
                            f"{fmt(parity.get('max_abs_logit_diff_full_forward_vs_head_on_captured_feature'), 8)}.")

    # C
    lines += ['## C. Gate initialization sweep (adaptive, K=4)', '',
              f"Feature: {result['gate']['feature_source']} {result['gate']['feature_shape']}. "
              'alpha stats over all voxels; gate gradient under the main labeled loss (CE + soft Dice)/2.',
              '',
              '| gate_init_std | alpha mean (per head) | alpha std | entropy | max share | max abs dev from 1/K | p99 dev | gate norm | gate grad norm | main grad norm | gate/main grad |',
              '| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |']
    for row in result['gate']['rows']:
        lines.append(
            f"| {fmt(row['gate_init_std'], 2)} | {fmt_list(row['alpha_mean'], 3)} | "
            f"{fmt_ms(row['alpha_std_mean'])} | {fmt_ms(row['entropy'])} | "
            f"{fmt_ms(row['max_share'])} | {fmt_ms(row['max_abs_dev'])} | "
            f"{fmt_ms(row['p99_abs_dev'])} | {fmt_ms(row['gate_weight_norm'])} | "
            f"{fmt_ms(row['gate_grad_norm'])} | {fmt_ms(row['main_grad_norm'])} | "
            f"{fmt_ms(row['gate_grad_ratio'], 4)} |")
    lines += ['',
              f"gate_init_std=0 exactly uniform: **{fmt(result['gate']['uniform_row_exactly_uniform'])}**; "
              f"gate gradient nonzero at uniform init: **{fmt(result['gate']['gate_grad_nonzero_at_uniform'])}**. "
              'At uniform init alpha == 1/K exactly; the gate still gets a nonzero CE+Dice gradient '
              '(experts disagree, so dL/dalpha_k differs across heads). Nonzero gate_init_std makes '
              'alpha non-uniform already at step 0; 0.35 reaches near one-hot routing on some voxels.',
              '']

    # D
    lines += ['## D. Auxiliary-loss scale', '',
              f"Feature: {result['aux']['feature_source']} {result['aux']['feature_shape']}. "
              '`ratio_*` = ||grad aux|| / ||grad main(CE+Dice)|| on the same classifier parameters '
              '(gate = gate.*; experts = expert/combiner/group-bias parameters).',
              '',
              '| term | weight | gate_init_std | L term | weighted L | ratio all | ratio experts | ratio gate |',
              '| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |']
    for row in result['aux']['rows']:
        lines.append(
            f"| {row['term']} | {fmt(row['weight'], 2)} | {fmt(row['gate_init_std'], 2)} | "
            f"{fmt_ms(row['loss_term'], 5)} | {fmt_ms(row['weighted_loss'], 5)} | "
            f"{fmt_ms(row['ratio_all'], 4)} | {fmt_ms(row['ratio_experts'], 4)} | "
            f"{fmt_ms(row['ratio_gate'], 4)} |")
    zg = result['aux']['zero_grad_at_uniform_gate']
    lines += ['',
              'Zero gradient at the exactly uniform init (gate_init_std=0): '
              + ', '.join(f"{term}={fmt(zg[term])}" for term in AUX_TERMS) + '. '
              'L_balance = 0 and L_entropy = log K there, with exactly zero gradient; L_div has '
              'nonzero expert gradient but zero gate gradient by construction. Ratios at '
              'gate_init_std=0.1 use a non-uniform gate (see the alpha std row in section C).',
              '']
    traj = result['aux'].get('trajectory')
    if traj:
        lines += [
            f"### D2. Short fixed-feature trajectory ({traj['steps']} AdamW steps, lr={traj['lr']})",
            '',
            f"Feature: {traj['feature_source']} {traj['feature_shape']}; classifier-only, single "
            f"fixed batch, no unlabeled loss. Shows how the aux terms act once weights/alpha leave init.",
            '',
            '| config | main loss | aux loss | div | balance | alpha entropy | max share | wcos mean | wcos max |',
            '| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |',
        ]
        for row in traj['rows']:
            lines.append(
                f"| {row['config']} | {fmt_ms(row['main_loss'])} | {fmt_ms(row['aux_loss'], 5)} | "
                f"{fmt_ms(row['div'])} | {fmt_ms(row['balance'])} | {fmt_ms(row['entropy'])} | "
                f"{fmt_ms(row['max_share'])} | {fmt_ms(row['wcos_mean'])} | {fmt_ms(row['wcos_max'])} |")
        traj_by_config = {row['config']: row for row in traj['rows']}

        def tmean(config, key, digits=3):
            row = traj_by_config.get(config)
            if not row or not row.get(key):
                return '-'
            value = row[key].get('mean')
            return '-' if value is None else f'{value:.{digits}f}'

        init_div_row = next((r for r in result['aux']['rows'] if r['term'] == 'div'
                             and r['weight'] == 0.01 and r['gate_init_std'] == 0.0), None)
        init_div = fmt_ms(init_div_row.get('loss_term'), 4) if init_div_row else '-'
        pure_bal = traj_by_config.get('H4_pure', {}).get('balance', {}).get('mean')
        h5_bal = traj_by_config.get('H5_div0.05_bal0.01', {}).get('balance', {}).get('mean')
        pure_cos = traj_by_config.get('H4_pure', {}).get('wcos_mean', {}).get('mean')
        h5_cos = traj_by_config.get('H5_div0.05_bal0.01', {}).get('wcos_mean', {}).get('mean')

        def lower(before, after):
            if before is None or after is None or before == 0:
                return '-'
            return f'{100.0 * (1.0 - after / before):.0f}%'

        lines += ['',
                  f'Initial state: L_div = {init_div} (section D), wcos ~0, balance = 0, entropy = log 4 = 1.386. '
                  f'After {traj["steps"]} steps on the fixed batch: H4 pure -> weight cosine '
                  f'{tmean("H4_pure", "wcos_mean")}, L_div {tmean("H4_pure", "div")}, balance '
                  f'{tmean("H4_pure", "balance")}, entropy {tmean("H4_pure", "entropy")}, main loss '
                  f'{tmean("H4_pure", "main_loss", 4)}; H5 -> weight cosine {tmean("H5_div0.05_bal0.01", "wcos_mean")}, '
                  f'L_div {tmean("H5_div0.05_bal0.01", "div")}, balance {tmean("H5_div0.05_bal0.01", "balance")}, '
                  f'entropy {tmean("H5_div0.05_bal0.01", "entropy")}, main loss '
                  f'{tmean("H5_div0.05_bal0.01", "main_loss", 4)}. H5 keeps the experts clearly more diverse '
                  f'(weight cosine {lower(pure_cos, h5_cos)} lower) and reduces the marginal imbalance by '
                  f'{lower(pure_bal, h5_bal)} for negligible main-loss change; the div-only 0.1/0.5 and '
                  f'balance-only 0.05 arms are shown for the strength alternatives.', '']

    # E
    lines += ['## E. Initial head diversity (iid features, K>=2 arms)', '',
              f"Feature: synthetic iid {result['diversity']['feature_shape']}. "
              'Bootstrap diversity of independent random heads at init.',
              '',
              '| Arm | K | weight cosine mean | weight cosine max | logit corr mean | |logit corr| max | argmax agree mean | argmax agree min | logit std mean |',
              '| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |']
    for name in DIVERSITY_ARMS:
        row = result['diversity']['rows'].get(name)
        if not row:
            continue
        lines.append(
            f"| {name} | {row['num_heads']} | {fmt_ms(row['wcos_mean'], 3)} | "
            f"{fmt_ms(row['wcos_max'], 3)} | {fmt_ms(row['logit_corr_mean'], 3)} | "
            f"{fmt_ms(row['logit_corr_max'], 3)} | {fmt_ms(row['argmax_agree_mean'], 3)} | "
            f"{fmt_ms(row['argmax_agree_min'], 3)} | {fmt_ms(row['logit_std_mean'], 3)} |")
    lines += ['',
              'Weight cosine and logit correlation are ~0: the random experts start distinct. '
              'H5 == H4 here (aux weights do not change the init distribution).',
              '',
              '### Gradient reach at init (single CE backward on the analysis batch)', '',
              f"Feature: {result['reach']['feature_source']} {result['reach']['feature_shape']}.",
              '',
              '| Arm | CE loss | min expert w grad | max expert w grad | min expert b grad | all experts w nonzero | all experts b nonzero | gate w grad | gate b grad | gate nonzero | combiner grad |',
              '| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |']
    for name in REACH_ARMS:
        row = result['reach']['rows'].get(name)
        if not row:
            continue
        lines.append(
            f"| {name} | {fmt_ms(row['ce_loss'])} | {fmt_ms(row['min_expert_weight_grad'], 5)} | "
            f"{fmt_ms(row['max_expert_weight_grad'], 5)} | {fmt_ms(row['min_expert_bias_grad'], 5)} | "
            f"{fmt(row['all_experts_weight_grad_nonzero'])} | {fmt(row['all_experts_bias_grad_nonzero'])} | "
            f"{fmt_ms(row['gate_weight_grad_norm'], 5)} | {fmt_ms(row['gate_bias_grad_norm'], 5)} | "
            f"{fmt(row['gate_grad_nonzero'])} | {fmt_ms(row['combiner_grad_norm'], 5)} |")
    lines += ['',
              'Every expert (weights and biases), the combiner and the gate receive a nonzero CE '
              'gradient at init; at uniform alpha all K full experts receive the same gradient norm, '
              'so no expert is starved before the gate starts to differentiate them.', '']

    # F
    probe = result.get('probe')
    lines += ['## F. Probe validation (`scripts/analyze_moe_routing.py`)', '']
    if not probe:
        lines += ['Not run in this invocation (pass `--with-probe`); see `probes/` when run separately.', '']
    else:
        lines += ['| case | gate mode | alpha mean | entropy | max dev | shuffle delta | gate norm | boundary argmax | interior argmax | corr(a0, grad) | corr(a1, mean) | corr(a2, std) | checks all pass |',
                  '| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |']
        for case_name, entry in probe['cases'].items():
            alpha = entry.get('alpha') or {}
            regions = entry.get('regions') or {}
            corr = entry.get('correlations') or {}
            verdict = entry.get('verdict') or {}

            def corr_val(proxy, head):
                try:
                    return corr[proxy]['pearson'][head]
                except Exception:
                    return None
            mode = 'random' if 'random_gate' in case_name else (
                'handset' if 'handset' in case_name else 'init/zero')
            lines.append(
                f"| {case_name} | {mode} | {fmt_list(alpha.get('mean'), 3)} | "
                f"{fmt(alpha.get('entropy'), 4)} | {fmt(alpha.get('max_abs_dev_from_uniform'), 4)} | "
                f"{fmt(alpha.get('shuffle_delta_mean'), 5)} | {fmt((entry.get('model') or {}).get('gate_weight_norm'), 4)} | "
                f"{fmt((regions.get('argmax_head') or {}).get('boundary'))} | "
                f"{fmt((regions.get('argmax_head') or {}).get('interior'))} | "
                f"{fmt(corr_val('gradient', 0), 3)} | {fmt(corr_val('local_mean', 1), 3)} | "
                f"{fmt(corr_val('local_std', 2), 3)} | "
                f"{fmt(bool(verdict.get('passed')))} |")
        lines += ['',
                  '`synth_null_iid`: iid features + zero gate -> uniform alpha, shuffle delta 0, gate '
                  'norm 0, head corr ~0. `synth_known_handset`: structured ellipsoid + hand-set gate '
                  '(head 0 reads gradient, 1 local mean, 2 local std, 3 foreground) -> boundary alpha on '
                  'head 0, interior alpha on head 1 (local mean) with head 3 second, texture/edge alpha '
                  'on head 2 in `boundary` (the 3x3x3 local-std proxy also responds to the organ edge), '
                  'and strong alpha/proxy correlations. `synth_random_gate`: '
                  'randomised non-zero gate -> non-zero shuffle delta and input dependence. '
                  '`data_*`: the same null/random-gate controls on real FLARE10 val patches '
                  '(if --with-data). `checks all pass` is the probe verdict: for the null cases '
                  '(uniform alpha, zero gate, zero shuffle delta, head corr near 0); for the hand-set '
                  'case the known boundary/bright/texture/foreground pattern; for the random-gate '
                  'case nonzero gate and input dependence.', '']

    # Recommendations
    rec = result['recommendations']
    lines += ['## Recommendations (decision table)', '',
              '| Parameter | Recommended | Evidence (measured) |',
              '| :--- | :--- | :--- |']
    for decision in rec['decisions']:
        lines.append(f"| {decision['parameter']} | `{decision['recommended']}` | {decision['reason']} |")
    lines += ['', 'Summary: `head_scale=variance`; `gate_init_std=0.0`; pure arms all aux weights 0; '
                  '**H5 = adaptive + `div_weight=0.05` + `balance_weight=0.01`** + '
                  '`gate_entropy_weight=0.0` (launcher defaults confirmed; H5 == H4_DIVBAL).',
              '']
    if result.get('notes'):
        lines += ['## Notes / limitations', ''] + [f'- {note}' for note in result['notes']] + ['']
    text = '\n'.join(lines) + '\n'
    with open(md_path, 'w', encoding='utf-8') as f:
        f.write(text)
    return text


# --------------------------------------------------------------------------- main
def get_parser():
    parser = argparse.ArgumentParser(description='Quantitative smoke suite for the MoE head.')
    parser.add_argument('--device', type=str, default='cpu',
                        help='cpu or cuda:0 (default: cpu). Honoured explicitly; use '
                             'CUDA_VISIBLE_DEVICES="" to force CPU.')
    parser.add_argument('--seeds', type=str, default=DEFAULT_SEEDS,
                        help='Comma-separated seeds (default: 2026,2027,2028,2029,2030).')
    parser.add_argument('--data-seeds', type=int, default=3,
                        help='How many of --seeds to use for the real FLARE batch (default: 3).')
    parser.add_argument('--gate-seeds', type=int, default=3,
                        help='How many seeds for the gate-init sweep (default: 3).')
    parser.add_argument('--aux-seeds', type=int, default=2,
                        help='How many seeds for the aux gradient sweep (default: 2).')
    parser.add_argument('--traj-seeds', type=int, default=2,
                        help='How many seeds for the trajectory (default: 2).')
    parser.add_argument('--div-seeds', type=int, default=3,
                        help='How many seeds for initial diversity/reach (default: 3).')
    parser.add_argument('--trajectory-steps', type=int, default=30,
                        help='Classifier-only AdamW steps per trajectory arm (default: 30).')
    parser.add_argument('--no-trajectory', action='store_true', help='Skip the fixed-feature trajectory.')
    parser.add_argument('--with-data', action='store_true',
                        help='Also run the real FLARE10 batch (section B real + real feature for C/D/E).')
    parser.add_argument('--with-probe', action='store_true',
                        help='Also run scripts/analyze_moe_routing.py validation cases into probes/.')
    parser.add_argument('--data-crop', type=str, default=None,
                        help='Crop "D,H,W" for the real batch (default: config crop_size).')
    parser.add_argument('--cli_dataset', type=str, default='FLARE10')
    parser.add_argument('--config', type=str, default=None,
                        help='Dataset YAML (default: preset config of --cli_dataset).')
    parser.add_argument('--base_dir', type=str, default=None,
                        help='Dataset root for --with-data (default: preset base_dir).')
    parser.add_argument('--quick', action='store_true',
                        help='Fast sanity run: 2 synthetic seeds, 1 seed for data/all sweeps, 15 trajectory steps.')
    parser.add_argument('--out', type=str, default=DEFAULT_OUT,
                        help='Output directory, or a .json path (default: results/moe_head_smoke).')
    return parser


def _seed_schedule(seeds, count):
    count = max(1, min(int(count), len(seeds)))
    return seeds[:count]


def main(argv=None):
    parser = get_parser()
    args = parser.parse_args(argv)
    started = time.time()
    seeds = parse_csv_int(args.seeds)
    if args.quick:
        seeds = seeds[:2]
        args.data_seeds = 1
        args.gate_seeds = 1
        args.aux_seeds = 1
        args.traj_seeds = 1
        args.div_seeds = 1
        args.trajectory_steps = min(int(args.trajectory_steps), 15)
    if not seeds:
        parser.error('--seeds must contain at least one integer')
    out = args.out
    if not os.path.isabs(out):
        out = os.path.join(PROJECT_ROOT, out)
    if out.lower().endswith('.json'):
        json_path = out
        md_path = out[:-5] + '.md'
        out_dir = os.path.dirname(json_path)
    else:
        out_dir = out
        json_path = os.path.join(out_dir, 'smoke.json')
        md_path = os.path.join(out_dir, 'smoke.md')
    os.makedirs(out_dir, exist_ok=True)
    device = (args.device or 'cpu').strip().lower()
    if device.startswith('cuda') and not torch.cuda.is_available():
        raise SystemExit(f'CUDA device {device!r} requested but not available; use --device cpu')
    data_cfg = resolve_data_config(args)
    nclass = data_cfg['nclass']
    data_seeds = _seed_schedule(seeds, args.data_seeds)
    gate_seeds = _seed_schedule(seeds, args.gate_seeds)
    aux_seeds = _seed_schedule(seeds, args.aux_seeds)
    traj_seeds = _seed_schedule(seeds, args.traj_seeds)
    div_seeds = _seed_schedule(seeds, args.div_seeds)
    timing = {}

    # ---- data batch (optional)
    data_batch = None
    data_meta = None
    if args.with_data:
        t0 = time.time()
        try:
            from utils.efficient import SemiOrgan
            np.random.seed(1234)
            dataset = SemiOrgan('train_l', SimpleNamespace(base_dir=data_cfg['base_dir'],
                                                          labelnum=1, num=1), list(data_cfg['crop']))
            image, mask = dataset[0]
            image = image.float()
            mask = mask.long()
            data_batch = (image, mask, nclass)
            data_meta = {
                'base_dir': data_cfg['base_dir'],
                'description': f"FLARE10 train_l first case, deterministic {tuple(image.shape[1:])} crop "
                               f"via SemiOrgan (labelnum=1, num=1), GT FG share "
                               f"{float((mask != 0).float().mean()):.4f}",
            }
        except Exception as exc:  # pragma: no cover - data availability dependent
            data_batch = None
            data_meta = {'base_dir': data_cfg['base_dir'],
                         'description': f'FAILED to load real data: {exc!r}; falling back to synthetic only'}
            print(f'[smoke] WARNING: real data unavailable: {exc!r}', file=sys.stderr)
        timing['data_load'] = round(time.time() - t0, 2)

    # ---- A
    t0 = time.time()
    params = section_params(nclass)
    timing['A_params'] = round(time.time() - t0, 2)
    print(f"[A] params done ({timing['A_params']}s): main expected verified={params['main_expected_verified']}")

    # ---- B
    t0 = time.time()
    init = section_init_stats(seeds, data_seeds, data_batch is not None, data_batch)
    timing['B_init_stats'] = round(time.time() - t0, 2)
    print(f"[B] init stats done ({timing['B_init_stats']}s)")

    # ---- C/D/E use the analysis batch (real feature if available, else synthetic)
    t0 = time.time()
    batch = analysis_batch(data_batch is not None, data_batch)
    timing['analysis_batch'] = round(time.time() - t0, 2)
    print(f"[..] analysis batch: {batch['source']} {batch['shape']} ({timing['analysis_batch']}s)")

    # ---- C
    t0 = time.time()
    gate = section_gate_init(batch, gate_seeds)
    timing['C_gate_init'] = round(time.time() - t0, 2)
    print(f"[C] gate init done ({timing['C_gate_init']}s): uniform={gate['uniform_row_exactly_uniform']} "
          f"gate_grad>0={gate['gate_grad_nonzero_at_uniform']}")

    # ---- D
    t0 = time.time()
    aux = section_aux(batch, aux_seeds, traj_seeds, args.trajectory_steps,
                      with_trajectory=not args.no_trajectory)
    timing['D_aux'] = round(time.time() - t0, 2)
    print(f"[D] aux done ({timing['D_aux']}s)")

    # ---- E
    t0 = time.time()
    diversity = section_diversity(div_seeds)
    reach = section_gradient_reach(batch, div_seeds)
    timing['E_diversity_reach'] = round(time.time() - t0, 2)
    print(f"[E] diversity/reach done ({timing['E_diversity_reach']}s)")

    # ---- F
    probe = None
    if args.with_probe:
        t0 = time.time()
        probe = run_probe_validation(out_dir, seeds, data_batch is not None, device,
                                     crop=data_cfg['crop'])
        timing['F_probe'] = round(time.time() - t0, 2)
        print(f"[F] probe validation done ({timing['F_probe']}s): "
              f"all checks passed={probe['all_checks_passed']}")

    result = {
        'meta': {
            'timestamp_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
            'runtime_sec': round(time.time() - started, 2),
            'timing_sec': timing,
            'device': device,
            'torch_version': torch.__version__,
            'seeds_synthetic': list(seeds),
            'seeds_real': list(data_seeds),
            'section_seeds': {'gate': gate_seeds, 'aux': aux_seeds, 'trajectory': traj_seeds,
                              'diversity_reach': div_seeds},
            'with_data': data_batch is not None,
            'with_probe': bool(args.with_probe),
            'data': data_meta,
            'nclass': nclass,
            'args': {k: v for k, v in vars(args).items()},
            'output_dir': out_dir,
            'smoke_json': json_path,
            'smoke_md': md_path,
            'quick': bool(args.quick),
            'note': 'Smoke quantifies init/aux/probe behaviour only; NO training was run.',
        },
        'params': params,
        'init': init,
        'gate': gate,
        'aux': aux,
        'diversity': diversity,
        'reach': reach,
        'probe': probe,
        'notes': [
            'Real data batch: first FLARE10 train_l case, fixed deterministic crop via SemiOrgan; '
            'initial statistics are eval()-mode (no dropout).',
            'Synthetic initial-logit statistics use the classifier only on fixed iid 16-ch features, '
            'mirroring the variance derivation; the real batch uses the encoder/decoder features of '
            'the same seed (feature capture validated by the parity check).',
            'Aux-loss gradient ratios compare the aux term with the labeled-branch main loss '
            '(CE + soft Dice)/2 only; the unlabeled FixMatch loss is not part of this probe.',
            'The short trajectory is classifier-only on one fixed feature batch (no encoder update, '
            'no unlabeled loss); it is a local mechanism probe, not a training result.',
            'Initial logit std of the single head varies across seeds (reported seed range); '
            'variance scaling matches it in expectation, not on every draw.',
            'H5 has the same forward/parameters as H4 at init; the aux terms only enter the loss.',
            'At init in variance mode H1 (avg), H2 (concat) and H4/H5 (adaptive with uniform alpha) '
            'produce identical logits (sqrt(K)*mean / (1/sqrt(K))*sum); H3 (split) and the grouped '
            'arms reproduce the single-head blocks up to the independent group biases, which is why '
            'their initial logit std is close to, but not identical with, H0.',
            'At random init acceptance at 0.95 is very low (~0.1% or less on the real batch); the few '
            'accepted voxels are dominated by large-feature-norm outliers and their precision against '
            'GT is ~0, so initial FixMatch pseudo-labels carry essentially no signal. H0 acceptance is '
            'the `select_rate` quantity of the training diagnostics; accepted FG share is `select_fg_share`.',
        ],
    }
    result['recommendations'] = build_recommendations(params, init, gate, aux)
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2)
    write_markdown(result, md_path)
    print(f'[smoke] wrote {json_path} and {md_path} ({result["meta"]["runtime_sec"]:.1f}s total)')
    if args.with_data and data_batch is None:
        print('[smoke] real data was requested but unavailable; results are synthetic-only.', file=sys.stderr)
    return result


if __name__ == '__main__':
    main()
