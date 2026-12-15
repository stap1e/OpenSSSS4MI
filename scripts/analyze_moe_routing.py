"""Post-hoc routing / mechanism probe for the MoE classification head.

The probe answers one question: *does the adaptive gate actually route on image
structure, and does it do so the way the mechanism claims?*  It rebuilds the head from a
checkpoint's ``moe_config`` (or a random-init model), runs it on real FLARE patches or a
synthetic structured volume, and measures:

* routing weights: per-head alpha mean / std / entropy / share, alpha cross-voxel std,
  max |alpha - 1/K|, and mean |alpha - alpha(voxel-shuffled features)| (input dependence);
* region routing: alpha means in the GT 6-neighbour boundary / interior / background masks;
* proxy correlations: Pearson and Spearman of per-voxel alpha_k with image gradient
  magnitude (boundary proxy), local 3x3x3 intensity std (texture proxy) and local 3x3x3
  mean (context proxy);
* expert diversity: pairwise weight cosine, per-head logit Pearson correlation, pairwise
  argmax agreement and per-head logit std;
* gate parameter norm, plus alpha maps (npz + PNG mid-slices).

Synthetic source (``--source synthetic``) builds a known structure: a bright, textured
ellipsoid with a smooth edge.  Feature channels 0..3 are the standardised image gradient,
local mean, local std and foreground mask.  With ``--gate-mode handset`` the gate rows are
set so that head 0 reads gradient (boundary), head 1 local mean (bright interior), head 2
local std (texture) and head 3 foreground; the probe must then find boundary alpha on
head 0, interior alpha on head 3, and strong alpha_k/proxy correlations.  ``--synthetic
iid`` with ``--gate-mode init`` is the null case (iid features, zero gate -> uniform alpha,
zero shuffle delta, head correlation near 0).  ``--gate-mode random`` installs a
randomised non-zero gate to show that the shuffle test is sensitive to input dependence.

Run from the repository root, e.g.::

    CUDA_VISIBLE_DEVICES="" python scripts/analyze_moe_routing.py \
        --random --source synthetic --gate-mode handset \
        --out results/moe_head_smoke/probes/synth_known
    CUDA_VISIBLE_DEVICES="" python scripts/analyze_moe_routing.py \
        --checkpoint checkpoints/MoE_Head/.../latest.pth --split val --limit 4 \
        --out results/moe_head_smoke/probes/ckpt_val
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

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

IGNORE_INDEX = 255
CONSTRUCTOR_KEYS = (
    'num_heads', 'expert_prior', 'head_scale', 'gate_scope', 'gate_hidden',
    'gate_temp', 'gate_init_std', 'gate_norm', 'div_weight', 'balance_weight',
    'gate_entropy_weight',
)
# Order of synthetic feature channels 0..3 and of the hand-set routing rows.
SYNTHETIC_CHANNELS = ('gradient', 'local_mean', 'local_std', 'foreground')
PROXY_NAMES = ('gradient', 'local_std', 'local_mean')
# Head k -> structure the hand-set gate selects.
HANDSET_HEAD_STRUCTURE = ('gradient', 'local_mean', 'local_std', 'foreground')
SYNTHETIC_SHAPE = (32, 40, 40)
SYNTHETIC_SEED = 1234
HANDSET_STD = 3.0
REGION_NAMES = ('boundary', 'interior', 'background', 'foreground', 'boundary_fg', 'boundary_bg')
DEFAULT_OUT = 'results/moe_head_smoke/probe'


# --------------------------------------------------------------------------- math helpers
def standardize(x, eps=1e-8):
    """Zero-mean, unit-std standardisation over all voxels of a tensor."""
    x = x.float()
    return (x - x.mean()) / x.std().clamp_min(eps)


def gradient_magnitude(image):
    """Central-difference gradient magnitude of a 3-D image ``[D, H, W]`` (replicate pad)."""
    x = image.float()
    xp = F.pad(x[None, None], (1, 1, 1, 1, 1, 1), mode='replicate')[0, 0]
    dz = 0.5 * (xp[2:, 1:-1, 1:-1] - xp[:-2, 1:-1, 1:-1])
    dy = 0.5 * (xp[1:-1, 2:, 1:-1] - xp[1:-1, :-2, 1:-1])
    dx = 0.5 * (xp[1:-1, 1:-1, 2:] - xp[1:-1, 1:-1, :-2])
    return torch.sqrt(dz * dz + dy * dy + dx * dx + 1e-12)


def local_stats(image):
    """3x3x3 local mean and local intensity std (replicate pad, stride 1)."""
    x = image.float()[None, None]
    xp = F.pad(x, (1, 1, 1, 1, 1, 1), mode='replicate')
    mean = F.avg_pool3d(xp, 3, stride=1)
    mean_sq = F.avg_pool3d(xp * xp, 3, stride=1)
    var = (mean_sq - mean * mean).clamp_min(0.0)
    return mean[0, 0], var.sqrt()[0, 0]


def proxy_maps(image):
    """Image proxy maps ``{gradient, local_std, local_mean}`` as ``[D, H, W]`` tensors."""
    mean, std = local_stats(image)
    return {
        'gradient': gradient_magnitude(image),
        'local_std': std,
        'local_mean': mean,
    }


def region_masks(label, ignore_index=IGNORE_INDEX):
    """GT region masks from 6-neighbour label differences.

    ``boundary``: any valid voxel whose label differs from at least one of its six
    (replicate-padded) neighbours; both the foreground and the background side of an
    organ edge belong to it.  ``interior``: foreground (label != 0) and not boundary.
    ``background``: label 0 and not boundary.  ``foreground``: all label != 0.  Ignored
    voxels (label == 255) belong to no region.
    """
    lab = torch.as_tensor(label).long()
    if lab.ndim == 4 and lab.shape[0] == 1:
        lab = lab[0]
    valid = lab.ne(int(ignore_index))
    padded = F.pad(lab[None, None].float(), (1, 1, 1, 1, 1, 1), mode='replicate')[0, 0].long()
    boundary = torch.zeros_like(valid)
    neighbours = (
        padded[2:, 1:-1, 1:-1], padded[:-2, 1:-1, 1:-1],
        padded[1:-1, 2:, 1:-1], padded[1:-1, :-2, 1:-1],
        padded[1:-1, 1:-1, 2:], padded[1:-1, 1:-1, :-2],
    )
    for neighbour in neighbours:
        boundary |= lab.ne(neighbour)
    boundary &= valid
    fg = valid & lab.ne(0)
    return {
        'boundary': boundary,
        'interior': fg & ~boundary,
        'background': valid & lab.eq(0) & ~boundary,
        'foreground': fg,
        'boundary_fg': boundary & fg,
        'boundary_bg': boundary & valid & lab.eq(0),
    }


def rankdata(values):
    """Average ranks (1-based), ties handled exactly; numpy implementation of rankdata."""
    x = np.asarray(values, dtype=np.float64).reshape(-1)
    n = x.size
    if n == 0:
        return x
    order = np.argsort(x, kind='mergesort')
    xs = x[order]
    starts = np.flatnonzero(np.r_[True, xs[1:] != xs[:-1]])
    ends = np.r_[starts[1:], n]
    avg = 0.5 * (starts + ends - 1) + 1.0
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = np.repeat(avg, ends - starts)
    return ranks


def pearson(x, y):
    """Pearson correlation of two equal-length vectors (None when undefined)."""
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    if x.size < 2 or x.size != y.size:
        return None
    xm = x - x.mean()
    ym = y - y.mean()
    denom = math.sqrt(float((xm * xm).sum()) * float((ym * ym).sum()))
    if denom <= 0.0:
        return None
    return float(float((xm * ym).sum()) / denom)


def spearman(x, y):
    """Spearman rank correlation (Pearson on average ranks; None when undefined)."""
    return pearson(rankdata(x), rankdata(y))


# --------------------------------------------------------------------------- synthetic data
def synthetic_volume(shape=SYNTHETIC_SHAPE, kind='structured', seed=SYNTHETIC_SEED,
                     nclass=14, texture=0.16):
    """Synthetic labelled volume + 16-ch features for known-pattern probe validation.

    ``structured``: bright ellipsoid foreground with a smooth edge and a low-frequency
    texture; feature channels 0..3 are the standardised image gradient, local mean, local
    std and foreground mask (channels 4..15 are small noise).  ``iid``: iid Gaussian
    features and a noisy image (null case for the routing statistics).
    """
    gen = torch.Generator(device='cpu').manual_seed(int(seed))
    d, h, w = (int(v) for v in shape)
    z = torch.linspace(-1.0, 1.0, d)
    y = torch.linspace(-1.0, 1.0, h)
    x = torch.linspace(-1.0, 1.0, w)
    zz, yy, xx = torch.meshgrid(z, y, x, indexing='ij')
    radius = torch.sqrt((zz / 0.62) ** 2 + (yy / 0.72) ** 2 + (xx / 0.72) ** 2)
    hard = radius <= 1.0
    label = hard.long()
    if kind == 'iid':
        image = 0.5 + 0.15 * torch.randn((d, h, w), generator=gen)
        features = torch.randn((16, d, h, w), generator=gen)
    else:
        smooth = torch.sigmoid((1.0 - radius) / 0.04)
        wave = (
            0.5 * torch.sin(2 * math.pi * 2.5 * zz + 0.3) * torch.sin(2 * math.pi * 2.0 * yy)
            * torch.sin(2 * math.pi * 2.0 * xx)
            + 0.5 * torch.sin(2 * math.pi * 4.0 * zz + 1.1) * torch.sin(2 * math.pi * 3.0 * yy + 0.4)
            * torch.cos(2 * math.pi * 2.5 * xx)
        )
        image = 0.18 + 0.55 * smooth + texture * wave * smooth + 0.02 * torch.randn((d, h, w), generator=gen)
        proxies = proxy_maps(image)
        channels = [
            standardize(proxies['gradient']),
            standardize(proxies['local_mean']),
            standardize(proxies['local_std']),
            standardize(hard.float()),
        ]
        noise = 0.5 * torch.randn((12, d, h, w), generator=gen)
        features = torch.stack(channels + [noise[i] for i in range(12)], dim=0)
    return {
        'image': image.float(),
        'label': label,
        'features': features.float().unsqueeze(0),
        'nclass': int(nclass),
    }


def handset_gate(classifier, handset_std=HANDSET_STD):
    """Set a linear voxel gate so head k reads synthetic channel k (known routing).

    Rows 0..3 read feature channels 0..3 (gradient, local mean, local std, foreground)
    with weight ``handset_std``; extra heads (K > 4) read channels 4.. with half weight.
    Only defined for a linear per-voxel gate.
    """
    if not isinstance(classifier, MoEHead) or classifier.fusion != 'adaptive':
        raise ValueError('handset gate requires an adaptive MoEHead')
    if classifier.gate_hidden > 0 or not isinstance(classifier.gate, torch.nn.Linear):
        raise ValueError('handset gate requires gate_hidden=0 (linear gate)')
    if classifier.gate_scope != 'voxel':
        raise ValueError('handset gate requires gate_scope=voxel')
    k_heads = classifier.num_heads
    channels = classifier.in_channels
    with torch.no_grad():
        classifier.gate.weight.zero_()
        classifier.gate.bias.zero_()
        for k in range(k_heads):
            if k < len(SYNTHETIC_CHANNELS):
                channel = k
                weight = float(handset_std)
            else:
                channel = 4 + (k - len(SYNTHETIC_CHANNELS)) % max(1, channels - 4)
                weight = 0.5 * float(handset_std)
            classifier.gate.weight[k, channel] = weight
    return classifier


def randomize_gate(classifier, std=0.35, seed=2026):
    """Install a randomised non-zero linear gate (for the input-dependence positive control)."""
    if not isinstance(classifier, MoEHead) or classifier.fusion != 'adaptive':
        raise ValueError('random gate requires an adaptive MoEHead')
    gen = torch.Generator(device='cpu').manual_seed(int(seed) + 4242)
    with torch.no_grad():
        for name, param in classifier.gate.named_parameters():
            if param.ndim == 2:
                param.normal_(0.0, float(std), generator=gen)
            else:
                param.zero_()
    return classifier


# --------------------------------------------------------------------------- model rebuild
def _model_kwargs_from_config(moe_config):
    fusion = str(moe_config.get('fusion', 'adaptive'))
    class_num = moe_config.get('num_classes')
    class_num = int(class_num) if class_num is not None else None
    kwargs = {key: moe_config[key] for key in CONSTRUCTOR_KEYS
              if key in moe_config and moe_config[key] is not None}
    return fusion, class_num, kwargs


def _cli_head_kwargs(args):
    kwargs = {}
    for key in CONSTRUCTOR_KEYS:
        value = getattr(args, key, None)
        if value is not None:
            kwargs[key] = value
    return kwargs


def build_probe_model(args, nclass):
    """Build the probe model: checkpoint (``moe_config`` + ``state['model']``) or random init.

    Returns ``(model, info)``.  With a checkpoint, ``moe_config`` fully determines the head
    (``fusion`` and the constructor kwargs); the CLI head flags are only a fallback for a
    checkpoint without ``moe_config`` or for ``--random``.
    """
    state = None
    moe_config = None
    model_state = None
    if getattr(args, 'checkpoint', None):
        state = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
        model_state = state.get('model')
        if model_state is None:
            raise ValueError(f"checkpoint {args.checkpoint!r} has no 'model' state dict")
        if isinstance(state.get('moe_config'), dict) and state['moe_config']:
            moe_config = dict(state['moe_config'])
    if moe_config is not None:
        fusion, class_num, kwargs = _model_kwargs_from_config(moe_config)
        if class_num is None:
            class_num = int(nclass)
        flags_source = 'checkpoint moe_config (CLI head flags ignored)'
    else:
        fusion = getattr(args, 'head', None)
        if fusion is None:
            if model_state is not None and 'classifier.weight' in model_state \
                    and 'classifier.heads.0.weight' not in model_state:
                fusion = 'single'
            else:
                fusion = 'adaptive'
        class_num = int(nclass)
        kwargs = _cli_head_kwargs(args)
        flags_source = 'CLI head flags (fallback)' if state is not None else 'CLI head flags (--random)'
    if state is None:
        # Training init order: seed the RNG *before* construction, then kaiming-init.
        seed_everything(int(getattr(args, 'seed', 2026)))
    if fusion == 'single':
        model = build_moe_model(in_chns=1, class_num=class_num, head='single')
    else:
        if fusion not in ('avg', 'concat', 'split', 'adaptive'):
            raise ValueError(f'unsupported head {fusion!r}')
        model = build_moe_model(in_chns=1, class_num=class_num, head=fusion, **kwargs)
    if state is not None:
        model.load_state_dict(model_state, strict=True)
    else:
        model = kaiming_normal_init_weight(model)
    model.eval()
    classifier = model.classifier
    info = {
        'source': 'checkpoint' if state is not None else 'random',
        'head': fusion,
        'class_num': class_num,
        'constructor_kwargs': kwargs,
        'head_flags_source': flags_source,
        'moe_config': dict(classifier.config) if isinstance(classifier, MoEHead) else {
            'fusion': 'single', 'num_heads': 1, 'num_classes': class_num,
            'in_channels': 16, 'logit_scale': 1.0,
        },
        'head_params': int(sum(p.numel() for p in classifier.parameters())),
        'total_params': int(sum(p.numel() for p in model.parameters())),
    }
    return model, info


# --------------------------------------------------------------------------- data loading
def _resolve_data_config(args):
    """Config (nclass, crop_size), base_dir and split for the data source."""
    preset = DATASET_CONFIGS.get(getattr(args, 'cli_dataset', 'FLARE10') or 'FLARE10', {})
    config_path = getattr(args, 'config', None) or preset.get('config')
    cfg = {}
    if config_path:
        import yaml
        with open(config_path, 'r', encoding='utf-8') as f:
            cfg = yaml.safe_load(f) or {}
    base_dir = getattr(args, 'base_dir', None) or preset.get('base_dir') or './data/FLARE22-320'
    crop = getattr(args, 'crop', None)
    if crop is None:
        crop = cfg.get('crop_size') or [64, 128, 128]
    elif isinstance(crop, str):
        crop = [int(v) for v in crop.replace('x', ',').split(',') if v.strip()]
    nclass = int(cfg.get('nclass', 14))
    return {
        'config_path': config_path,
        'base_dir': base_dir,
        'crop': tuple(int(v) for v in crop),
        'nclass': nclass,
        'split': getattr(args, 'split', 'val'),
    }


def _center_slices(shape, crop):
    slices = []
    for size, target in zip(shape, crop):
        if size <= target:
            start = 0
            stop = size
        else:
            start = (size - target) // 2
            stop = start + target
        slices.append(slice(start, stop))
    return tuple(slices)


def load_real_patch(base_dir, split, name, crop):
    """Deterministically centre-crop one labelled volume (same float32 normalization as training)."""
    import h5py
    path = os.path.join(base_dir, 'labeled_h5', f'{name}.h5')
    with h5py.File(path, 'r') as f:
        image_ds = f['image']
        label_ds = f['label']
        slices = _center_slices(image_ds.shape, crop)
        image = np.asarray(image_ds[slices], dtype=np.float32)
        label = np.asarray(label_ds[slices], dtype=np.int64)
    if label.shape != image.shape:
        raise ValueError(f'image/label shape mismatch in {path}: {image.shape} vs {label.shape}')
    return image, label


def load_split_names(base_dir, split, limit):
    txt = os.path.join(base_dir, f'{split}.txt')
    with open(txt, 'r', encoding='utf-8') as f:
        names = [line.strip() for line in f if line.strip()]
    if limit is not None and int(limit) > 0:
        names = names[:int(limit)]
    return names


def _resolve_out_path(out):
    out = out or DEFAULT_OUT
    if not os.path.isabs(out):
        out = os.path.join(PROJECT_ROOT, out)
    if out.lower().endswith('.json'):
        json_path = out
        md_path = out[:-5] + '.md'
        out_dir = os.path.dirname(json_path)
    else:
        out_dir = out
        json_path = os.path.join(out_dir, 'routing.json')
        md_path = os.path.join(out_dir, 'routing.md')
    return out_dir, json_path, md_path


# --------------------------------------------------------------------------- core analysis
def _alpha_map(classifier, feature):
    """Per-voxel alpha ``[K, D, H, W]`` (sample-scope weights are expanded over space)."""
    if not isinstance(classifier, MoEHead) or classifier.fusion != 'adaptive':
        return None
    n, _, d, h, w = feature.shape
    alpha = classifier._gate_alpha(feature)
    if alpha.shape[-3:] == (1, 1, 1):
        alpha = alpha.expand(n, -1, d, h, w)
    return alpha


def analyze_item(classifier, feature, image, label, *, name='item', seed=0, shuffle=True):
    """All per-item probe tensors/statistics; no model forward for the encoder/decoder.

    ``feature`` is ``[1, C, D, H, W]`` on the model device; ``image`` / ``label`` are
    ``[D, H, W]`` (CPU is fine).  Alpha and logits are stored at full resolution.
    """
    feature = feature.float()
    device = feature.device
    image = torch.as_tensor(image, dtype=torch.float32)
    label = torch.as_tensor(label).long()
    if image.ndim == 4 and image.shape[0] == 1:
        image = image[0]
    if label.ndim == 4 and label.shape[0] == 1:
        label = label[0]
    n, _, d, h, w = feature.shape
    voxels = d * h * w

    with torch.no_grad():
        alpha_map = _alpha_map(classifier, feature)
        a_np = alpha_map[0].detach().float().cpu().numpy() if alpha_map is not None else None
        shuffle_delta = None
        shuffle_delta_mean = None
        if shuffle and alpha_map is not None:
            gen = torch.Generator(device='cpu').manual_seed(int(seed) + 7919)
            perm = torch.randperm(voxels, generator=gen).to(device)
            shuffled = feature.flatten(2)[:, :, perm].reshape(n, feature.shape[1], d, h, w)
            shuffled_alpha = _alpha_map(classifier, shuffled)
            sh_np = shuffled_alpha[0].detach().float().cpu().numpy()
            diff = np.abs(a_np - sh_np)
            shuffle_delta = diff.mean(axis=(1, 2, 3)).tolist()
            shuffle_delta_mean = float(diff.mean())
        logits = classifier._expert_logits(feature)

    # Per-head logit sufficient statistics (Pearson correlation / argmax agreement / std).
    z_flat = [z.detach().float().reshape(-1) for z in logits]
    k_heads = len(z_flat)
    logit_n = int(z_flat[0].numel())
    s1 = np.array([float(z.sum()) for z in z_flat], dtype=np.float64)
    s2 = np.array([float((z * z).sum()) for z in z_flat], dtype=np.float64)
    gram = np.zeros((k_heads, k_heads), dtype=np.float64)
    for i in range(k_heads):
        for j in range(i + 1, k_heads):
            value = float((z_flat[i] * z_flat[j]).sum())
            gram[i, j] = gram[j, i] = value
    preds = [z.detach().argmax(1).reshape(-1) for z in logits]
    agree = np.zeros((k_heads, k_heads), dtype=np.float64)
    for i in range(k_heads):
        for j in range(i + 1, k_heads):
            value = float((preds[i] == preds[j]).sum())
            agree[i, j] = agree[j, i] = value
    # Image proxies and GT regions (CPU).
    proxies = proxy_maps(image)
    proxy_np = np.stack([proxies[key].numpy() for key in PROXY_NAMES], axis=0)  # [3, D, H, W]
    masks = region_masks(label)
    region_counts = {key: int(masks[key].sum()) for key in REGION_NAMES}
    region_sums = {}
    for key in REGION_NAMES:
        mask = masks[key].numpy()
        if a_np is not None and region_counts[key] > 0:
            region_sums[key] = a_np[:, mask].sum(axis=1)
        else:
            region_sums[key] = np.zeros(k_heads, dtype=np.float64) if a_np is not None else None
    weight_cos = None
    if isinstance(classifier, MoEHead) and classifier.num_heads >= 2:
        matrix = classifier.weight_cosines()
        if matrix.numel():
            weight_cos = matrix.detach().float().cpu().numpy()
    item = {
        'name': name,
        'shape': [int(d), int(h), int(w)],
        'voxels': int(voxels),
        'fg_share': float(masks['foreground'].float().mean()),
        'alpha': a_np if a_np is not None else None,
        'shuffle_delta': shuffle_delta,
        'shuffle_delta_mean': shuffle_delta_mean,
        'proxy': proxy_np,
        'region_sums': region_sums,
        'region_counts': region_counts,
        'logit_s1': s1,
        'logit_s2': s2,
        'logit_n': logit_n,
        'logit_gram': gram,
        'logit_agree': agree,
        'logit_agree_n': int(voxels),
        'head_logit_std': np.sqrt(np.maximum(s2 / logit_n - (s1 / logit_n) ** 2, 0.0)).tolist(),
        'weight_cos': weight_cos,
    }
    return item


def _matrix_summary(matrix):
    if matrix is None or matrix.size == 0:
        return {'matrix': None, 'mean': None, 'max': None, 'min': None}
    k = matrix.shape[0]
    values = [float(matrix[i, j]) for i in range(k) for j in range(i + 1, k)]
    if not values:
        return {'matrix': None, 'mean': None, 'max': None, 'min': None}
    return {
        'matrix': [[round(float(v), 6) for v in row] for row in matrix],
        'mean': float(np.mean(values)),
        'max': float(np.max(values)),
        'min': float(np.min(values)),
    }


def aggregate_items(items, classifier, *, gate_scope='voxel'):
    """Pool per-item probe statistics into the final routing result dict."""
    k_heads = int(len(items[0]['logit_s1']))
    has_alpha = items[0]['alpha'] is not None
    total_voxels = int(sum(it['voxels'] for it in items))
    result = {
        'num_heads': k_heads,
        'num_items': len(items),
        'total_voxels': total_voxels,
        'gate_scope': gate_scope,
    }
    # ---- alpha / routing weights
    alpha_stats = None
    region_report = None
    corr_report = None
    pooled_alpha = None
    if has_alpha:
        pooled_alpha = np.concatenate([it['alpha'].reshape(k_heads, -1) for it in items], axis=1)
        mean = pooled_alpha.mean(axis=1)
        std = pooled_alpha.std(axis=1)
        entropy = float((-(pooled_alpha * np.log(np.clip(pooled_alpha, 1e-12, None))).sum(axis=0)).mean())
        dev = np.abs(pooled_alpha - 1.0 / k_heads)
        shuffle_sum = sum((it['shuffle_delta_mean'] or 0.0) * it['voxels'] for it in items)
        shuffle_per_head = np.zeros(k_heads)
        for it in items:
            if it['shuffle_delta'] is not None:
                shuffle_per_head += np.asarray(it['shuffle_delta']) * it['voxels']
        shuffle_delta_mean = float(shuffle_sum / total_voxels) if total_voxels else None
        shuffle_delta_per_head = (shuffle_per_head / total_voxels).tolist() if total_voxels else None
        alpha_stats = {
            'mean': [float(v) for v in mean],
            'std': [float(v) for v in std],
            'share': [float(v * k_heads) for v in mean],
            'entropy': entropy,
            'max_entropy': float(math.log(k_heads)),
            'entropy_ratio': float(entropy / math.log(k_heads)) if k_heads > 1 else None,
            'max_share': float(mean.max()),
            'min_share': float(mean.min()),
            'max_abs_dev_from_uniform': float(dev.max()),
            'p99_abs_dev_from_uniform': float(np.quantile(dev, 0.99)) if dev.size else None,
            'cross_voxel_std': float(std.mean()),
            'std_all': float(pooled_alpha.std()),
            'shuffle_delta_mean': shuffle_delta_mean,
            'shuffle_delta_per_head': shuffle_delta_per_head,
            'shuffle_delta_max_head': float(max(shuffle_delta_per_head)) if shuffle_delta_per_head else None,
        }

        # ---- region alpha means
        region_sums = {key: np.zeros(k_heads, dtype=np.float64) for key in REGION_NAMES}
        region_counts = {key: 0 for key in REGION_NAMES}
        for it in items:
            for key in REGION_NAMES:
                region_counts[key] += int(it['region_counts'][key])
                if it['region_sums'][key] is not None:
                    region_sums[key] += np.asarray(it['region_sums'][key])
        alpha_mean = {}
        for key in REGION_NAMES:
            count = region_counts[key]
            if count > 0:
                alpha_mean[key] = (region_sums[key] / count).tolist()
            else:
                alpha_mean[key] = None
        region_report = {
            'counts': region_counts,
            'fractions_per_item_total': {
                key: (float(region_counts[key]) / total_voxels if total_voxels else None)
                for key in REGION_NAMES
            },
            'alpha_mean': alpha_mean,
            'argmax_head': {
                key: (int(np.argmax(alpha_mean[key])) if alpha_mean[key] is not None else None)
                for key in REGION_NAMES
            },
        }
        # ---- alpha vs image proxies
        proxy_all = np.concatenate([it['proxy'].reshape(3, -1) for it in items], axis=1)  # [3, V]
        corr_report = {}
        for p_index, proxy_name in enumerate(PROXY_NAMES):
            per_head = {'pearson': [], 'spearman': []}
            for k in range(k_heads):
                per_head['pearson'].append(pearson(pooled_alpha[k], proxy_all[p_index]))
                per_head['spearman'].append(spearman(pooled_alpha[k], proxy_all[p_index]))
            corr_report[proxy_name] = per_head

    # ---- logits
    s1 = np.zeros(k_heads, dtype=np.float64)
    s2 = np.zeros(k_heads, dtype=np.float64)
    gram = np.zeros((k_heads, k_heads), dtype=np.float64)
    agree = np.zeros((k_heads, k_heads), dtype=np.float64)
    logit_n = 0
    agree_n = 0
    for it in items:
        s1 += it['logit_s1']
        s2 += it['logit_s2']
        gram += it['logit_gram']
        agree += it['logit_agree']
        logit_n += it['logit_n']
        agree_n += it['logit_agree_n']
    var = np.maximum(logit_n * s2 - s1 * s1, 0.0)
    corr = np.zeros((k_heads, k_heads), dtype=np.float64)
    for i in range(k_heads):
        for j in range(k_heads):
            denom = math.sqrt(float(var[i] * var[j]))
            if denom > 0:
                corr[i, j] = (logit_n * gram[i, j] - s1[i] * s1[j]) / denom
    logits_report = {
        'std_per_head': np.sqrt(np.maximum(s2 / logit_n - (s1 / logit_n) ** 2, 0.0)).tolist(),
        'corr_matrix': [[round(float(v), 6) for v in row] for row in corr],
        'corr_mean': _matrix_summary(corr)['mean'],
        'corr_max': _matrix_summary(corr)['max'],
        'argmax_agreement_matrix': [[round(float(v), 6) for v in row] for row in (agree / max(agree_n, 1))],
        'argmax_agreement_mean': _matrix_summary(agree / max(agree_n, 1))['mean'],
        'argmax_agreement_min': _matrix_summary(agree / max(agree_n, 1))['min'],
    }
    # ---- head weights
    weight_cos = None
    if items and items[0]['weight_cos'] is not None:
        weight_cos = items[0]['weight_cos']
    weights_report = _matrix_summary(weight_cos)
    # ---- gate parameters
    gate_norm = 0.0
    gate_row_norms = None
    if isinstance(classifier, MoEHead) and classifier.gate is not None:
        gate_norm = float(classifier.gate_weight_norm())
        with torch.no_grad():
            if isinstance(classifier.gate, torch.nn.Linear):
                gate_row_norms = [float(row.norm()) for row in classifier.gate.weight.detach().float()]
    model_report = {
        'gate_weight_norm': gate_norm,
        'gate_row_norms': gate_row_norms,
        'head_weight_norm': float(classifier.head_weight_norm()) if isinstance(classifier, MoEHead) else None,
    }
    result.update({
        'alpha': alpha_stats,
        'regions': region_report,
        'correlations': corr_report,
        'logits': logits_report,
        'weights': weights_report,
        'model': model_report,
    })
    return result


def _handset_checks(result, handset=True):
    """Pass/fail checks of the known routing pattern (hand-set gate on structured data)."""
    checks = {}
    alpha = result.get('alpha')
    regions = result.get('regions')
    corr = result.get('correlations')
    logits = result.get('logits')
    weights = result.get('weights')
    model = result.get('model', {})
    if alpha:
        checks['uniform_alpha'] = bool(alpha['max_abs_dev_from_uniform'] < 1e-5)
        checks['gate_is_zero'] = bool(model.get('gate_weight_norm', 0.0) < 1e-6)
        checks['zero_shuffle_delta'] = bool((alpha['shuffle_delta_mean'] or 0.0) < 1e-6)
        checks['nonzero_gate'] = bool(model.get('gate_weight_norm', 0.0) > 1e-4)
        checks['input_dependent'] = bool((alpha['shuffle_delta_mean'] or 0.0) > 1e-3)
    if logits is not None:
        checks['head_corr_near_zero'] = bool(abs(logits['corr_mean'] or 0.0) < 0.15)
    if weights is not None and weights.get('mean') is not None:
        checks['heads_have_distinct_weights'] = bool(weights['mean'] < 0.5)
    if handset and alpha and regions and corr:
        mean = regions['alpha_mean']
        boundary = mean.get('boundary')
        interior = mean.get('interior')
        background = mean.get('background')
        if boundary and interior and background and len(boundary) >= 4:
            head0_grad = (corr['gradient']['pearson'][0] or 0.0)
            head1_mean = (corr['local_mean']['pearson'][1] or 0.0)
            head2_std = (corr['local_std']['pearson'][2] or 0.0)
            checks['known_boundary_head0'] = bool(
                boundary[0] > interior[0] and boundary[0] > background[0] and head0_grad > 0.2)
            checks['known_bright_head1'] = bool(
                interior[1] > background[1] and interior[1] > boundary[1] and head1_mean > 0.2)
            # The 3x3x3 local-std (texture) proxy is also high on the organ edge, so the
            # texture head peaks on the boundary shell rather than in the smooth interior.
            checks['known_texture_head2'] = bool(
                boundary[2] > interior[2] and head2_std > 0.2)
            checks['known_foreground_head3'] = bool(
                interior[3] > background[3] and interior[3] > boundary[3])
            checks['boundary_argmax_head0'] = bool(regions['argmax_head'].get('boundary') == 0)
            checks['interior_argmax_head1'] = bool(regions['argmax_head'].get('interior') == 1)
    return checks


def compute_verdict(result, applied_mode):
    """Required-check verdict for the probe run (null / input-dependent / known pattern).

    ``init`` mode: a zero gate is expected to be uniform with zero shuffle delta; a non-zero
    gate (checkpoint or ``--gate-init-std``) is expected to be input-dependent.  ``random``
    mode: the gate is non-zero by construction -> non-zero shuffle delta.  ``handset`` mode:
    the known routing pattern checks must pass.
    """
    checks = result['checks']
    if applied_mode == 'handset':
        required = [key for key in checks
                    if key.startswith('known_') or key in
                    ('boundary_argmax_head0', 'interior_argmax_head1', 'nonzero_gate', 'input_dependent')]
    elif checks.get('gate_is_zero', False):
        required = ['uniform_alpha', 'gate_is_zero', 'zero_shuffle_delta']
        if 'head_corr_near_zero' in checks:
            required.append('head_corr_near_zero')
    else:
        required = ['nonzero_gate', 'input_dependent']
    return {
        'mode': applied_mode,
        'regime': ('known_pattern' if applied_mode == 'handset'
                   else ('null_uniform' if checks.get('gate_is_zero', False) else 'input_dependent')),
        'required_checks': required,
        'passed': bool(all(checks.get(key) for key in required)),
    }


# --------------------------------------------------------------------------- reporting
def _fmt(value, digits=4):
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


def _fmt_list(values, digits=4):
    if values is None:
        return '-'
    return ', '.join(_fmt(v, digits) for v in values)


def write_markdown(result, md_path):
    """Human-readable companion of ``routing.json``."""
    lines = []
    meta = result['meta']
    model = result['model_info']
    lines += [
        '# MoE routing probe',
        '',
        f"- model source: `{model['source']}`"
        + (f" (`{meta.get('checkpoint')}`)" if meta.get('checkpoint') else ''),
        f"- head: `{model['head']}`  K={model['moe_config'].get('num_heads', 1)}  "
        f"expert_prior={model['moe_config'].get('expert_prior', '-')}  "
        f"head_scale={model['moe_config'].get('head_scale', '-')}  "
        f"gate_scope={model['moe_config'].get('gate_scope', '-')}  "
        f"gate_init_std={model['moe_config'].get('gate_init_std', '-')}  "
        f"gate_temp={model['moe_config'].get('gate_temp', '-')}",
        f"- head params: {model['head_params']}  total params: {model['total_params']}",
        f"- data: source={meta['source']}"
        + (f"  split={meta.get('split')}  crop={meta.get('crop')}  items={meta.get('items')}"
           if meta['source'] == 'data' else
           f"  synthetic={meta.get('synthetic')}  shape={meta.get('synthetic_shape')}  items={meta.get('items')}"),
        f"- gate mode: `{meta.get('gate_mode_applied')}`  seed: {meta.get('seed')}  "
        f"device: {meta.get('device')}  runtime: {meta.get('runtime_sec'):.1f}s",
        '',
        '## Checks (known pattern / null case)',
        '',
        '| check | result |',
        '| :--- | :---: |',
    ]
    for key, value in result['checks'].items():
        lines.append(f'| {key} | {_fmt(value)} |')
    alpha = result.get('alpha')
    if alpha:
        lines += [
            '',
            '## Routing weights (alpha)',
            '',
            '| metric | value |',
            '| :--- | :--- |',
            f"| alpha mean per head | {_fmt_list(alpha['mean'])} |",
            f"| alpha std per head (across voxels) | {_fmt_list(alpha['std'])} |",
            f"| alpha share per head (mean*K) | {_fmt_list(alpha['share'])} |",
            f"| alpha entropy (mean per voxel) | {_fmt(alpha['entropy'])} / max {_fmt(alpha['max_entropy'])} "
            f"(ratio {_fmt(alpha['entropy_ratio'])}) |",
            f"| alpha max share | {_fmt(alpha['max_share'])} |",
            f"| max abs dev from uniform 1/K | {_fmt(alpha['max_abs_dev_from_uniform'])} "
            f"(p99 {_fmt(alpha['p99_abs_dev_from_uniform'])}) |",
            f"| alpha cross-voxel std (mean over heads) | {_fmt(alpha['cross_voxel_std'])} |",
            f"| shuffle delta mean abs | {_fmt(alpha['shuffle_delta_mean'], 5)} |",
            f"| shuffle delta per head | {_fmt_list(alpha['shuffle_delta_per_head'], 5)} |",
            f"| gate weight norm | {_fmt(result['model'].get('gate_weight_norm'))} |",
        ]
    regions = result.get('regions')
    if regions:
        lines += [
            '',
            '## Region alpha means (GT 6-neighbour boundary)',
            '',
            'Regions: `boundary` = any voxel with a differing 6-neighbour (FG and BG sides); '
            '`interior` = FG non-boundary; `background` = BG non-boundary; '
            '`foreground` = all FG; `boundary_fg` / `boundary_bg` = boundary split by GT.',
            '',
            '| region | voxels | fraction | ' + ' | '.join(f'alpha h{k}' for k in range(result['num_heads'])) + ' | argmax head |',
            '| :--- | ---: | ---: | ' + ' | '.join(':---:' for _ in range(result['num_heads'])) + ' | :---: |',
        ]
        for key in REGION_NAMES:
            count = regions['counts'][key]
            values = regions['alpha_mean'].get(key)
            cells = _fmt_list(values) if values else '-'
            lines.append(
                f"| {key} | {count} | {_fmt(regions['fractions_per_item_total'][key])} | "
                f"{cells} | {_fmt(regions['argmax_head'].get(key))} |")
    corr = result.get('correlations')
    if corr:
        lines += [
            '',
            '## Alpha vs image proxies (per-voxel Pearson / Spearman)',
            '',
            'Proxies: image gradient magnitude (boundary), 3x3x3 local intensity std (texture), '
            '3x3x3 local mean (context).',
            '',
            '| proxy | ' + ' | '.join(f'head {k}' for k in range(result['num_heads'])) + ' |',
            '| :--- | ' + ' | '.join(':---:' for _ in range(result['num_heads'])) + ' |',
        ]
        for proxy_name in PROXY_NAMES:
            cells = []
            for k in range(result['num_heads']):
                cells.append(f"r={_fmt(corr[proxy_name]['pearson'][k], 3)} "
                             f"rho={_fmt(corr[proxy_name]['spearman'][k], 3)}")
            lines.append(f'| {proxy_name} | ' + ' | '.join(cells) + ' |')
    logits = result.get('logits', {})
    weights = result.get('weights', {})
    lines += [
        '',
        '## Expert diversity and logits',
        '',
        '| metric | value |',
        '| :--- | :--- |',
        f"| per-head logit std | {_fmt_list(logits.get('std_per_head'))} |",
        f"| pairwise logit corr mean / max | {_fmt(logits.get('corr_mean'))} / {_fmt(logits.get('corr_max'))} |",
        f"| pairwise argmax agreement mean / min | {_fmt(logits.get('argmax_agreement_mean'))} / "
        f"{_fmt(logits.get('argmax_agreement_min'))} |",
        f"| pairwise weight cosine mean / max / min | {_fmt(weights.get('mean'))} / "
        f"{_fmt(weights.get('max'))} / {_fmt(weights.get('min'))} |",
        f"| head weight norm | {_fmt(result['model'].get('head_weight_norm'))} |",
    ]
    if result.get('alpha'):
        lines += [
            '',
            'Interpretation: uniform alpha => `max abs dev ~ 0`, `shuffle delta ~ 0`, gate weight norm ~ 0. '
            'Input-dependent routing => `shuffle delta > 0` and alpha cross-voxel std > 0. '
            'With the hand-set gate on structured synthetic data, head 0 (gradient) peaks in `boundary`, '
            'head 1 (local mean) in the bright `interior`, head 2 (local std / texture) on the boundary '
            'edge (the 3x3x3 local std also responds to the organ edge), and head 3 (foreground mask) '
            'in the `interior` (second to head 1, since the foreground indicator is larger there).',
        ]
    if result.get('outputs'):
        lines += ['', '## Outputs', '']
        for key, value in result['outputs'].items():
            if value:
                lines.append(f'- {key}: `{value}`')
    text = '\n'.join(lines) + '\n'
    with open(md_path, 'w', encoding='utf-8') as f:
        f.write(text)
    return text


def write_alpha_maps(items, out_dir, nclass=14):
    """Save alpha volumes (npz, float16) and mid-slice PNG panels; returns written paths."""
    outputs = {}
    has_alpha = items[0]['alpha'] is not None
    arrays = {}
    for index, item in enumerate(items):
        arrays[f'item{index}_name'] = np.array(item['name'])
        if item['alpha'] is not None:
            arrays[f'item{index}_alpha'] = item['alpha'].astype(np.float16)
    maps_path = os.path.join(out_dir, 'alpha_maps.npz')
    np.savez_compressed(maps_path, **arrays)
    outputs['alpha_maps_npz'] = maps_path
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except Exception:  # pragma: no cover - optional visual
        return outputs
    proxy_names = list(PROXY_NAMES)
    cols = ['image', 'label'] + proxy_names + ([f'alpha h{k}' for k in range(items[0]['alpha'].shape[0])] if has_alpha else [])
    rows = min(len(items), 3)
    fig, axes = plt.subplots(rows, len(cols), figsize=(2.1 * len(cols), 2.3 * rows), squeeze=False)
    for row in range(rows):
        item = items[row]
        mid = int(item['shape'][0]) // 2
        image = torch.as_tensor(item.get('image')).float() if 'image' in item else None
        label = torch.as_tensor(item.get('label')).float() if 'label' in item else None
        for col, name in enumerate(cols):
            ax = axes[row][col]
            ax.axis('off')
            if name == 'image' and image is not None:
                ax.imshow(image[mid].numpy(), cmap='gray')
            elif name == 'label' and label is not None:
                ax.imshow(label[mid].numpy(), cmap='tab20', vmin=0, vmax=max(1, nclass - 1))
            elif name in proxy_names and 'proxy' in item:
                ax.imshow(item['proxy'][proxy_names.index(name)][mid], cmap='magma')
            elif name.startswith('alpha h') and item['alpha'] is not None:
                k = int(name.split('h')[-1])
                ax.imshow(item['alpha'][k][mid], cmap='viridis', vmin=0.0, vmax=1.0)
            if row == 0:
                ax.set_title(name, fontsize=8)
        axes[row][0].set_ylabel(item['name'], fontsize=6)
    fig.tight_layout()
    png_path = os.path.join(out_dir, 'alpha_maps.png')
    fig.savefig(png_path, dpi=120)
    plt.close(fig)
    outputs['alpha_maps_png'] = png_path
    return outputs


# --------------------------------------------------------------------------- CLI / run
def _resolve_device(spec):
    spec = (spec or 'cpu').strip().lower()
    if spec in ('cpu', ''):
        return torch.device('cpu')
    if spec in ('cuda', 'gpu'):
        spec = 'cuda:0'
    device = torch.device(spec)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise SystemExit('CUDA requested but not available; use --device cpu')
    return device


def _parse_shape(value, default=SYNTHETIC_SHAPE):
    if value is None:
        return tuple(int(v) for v in default)
    if isinstance(value, (list, tuple)):
        return tuple(int(v) for v in value)
    return tuple(int(v) for v in str(value).replace('x', ',').split(',') if v.strip())


def get_parser():
    parser = argparse.ArgumentParser(
        description='Post-hoc routing / mechanism probe for the MoE classification head.')
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='Checkpoint with moe_config and model state (e.g. latest.pth).')
    parser.add_argument('--random', action='store_true',
                        help='Random-init model (training-like kaiming init) instead of a checkpoint.')
    parser.add_argument('--config', type=str, default=None,
                        help='Dataset YAML (default: config of --cli_dataset).')
    parser.add_argument('--cli_dataset', '--dataset', dest='cli_dataset', type=str, default='FLARE10',
                        help='Dataset preset for --config / base_dir / nclass (default: FLARE10; '
                             '--dataset is accepted as an alias).')
    parser.add_argument('--base_dir', type=str, default=None,
                        help='Dataset root containing labeled_h5/ and split txt files.')
    parser.add_argument('--split', choices=('val', 'train_l'), default='val',
                        help='Split for --source data (default: val).')
    parser.add_argument('--limit', type=int, default=4,
                        help='Number of volumes/patches for --source data (default: 4).')
    parser.add_argument('--device', type=str, default='cpu',
                        help='cpu or cuda:0 (default: cpu).')
    # Head fallback flags (used for --random or a checkpoint without moe_config).
    parser.add_argument('--head', type=str, default=None,
                        help='single|avg|concat|split|adaptive (default: checkpoint moe_config.fusion, else adaptive).')
    parser.add_argument('--num_heads', type=int, default=None)
    parser.add_argument('--expert_prior', choices=('full', 'grouped'), default=None)
    parser.add_argument('--head_scale', choices=('variance', 'unit'), default=None)
    parser.add_argument('--gate_scope', choices=('voxel', 'sample'), default=None)
    parser.add_argument('--gate_hidden', type=int, default=None)
    parser.add_argument('--gate_temp', type=float, default=None)
    parser.add_argument('--gate_init_std', type=float, default=None)
    parser.add_argument('--gate_norm', choices=('none', 'l2'), default=None)
    parser.add_argument('--div_weight', type=float, default=None)
    parser.add_argument('--balance_weight', type=float, default=None)
    parser.add_argument('--gate_entropy_weight', type=float, default=None)
    parser.add_argument('--seed', type=int, default=2026,
                        help='Seed for --random model init and synthetic data (default: 2026).')
    # Source options.
    parser.add_argument('--source', choices=('data', 'synthetic'), default='data',
                        help='Real FLARE patches or synthetic known-structure volume.')
    parser.add_argument('--synthetic', choices=('structured', 'iid'), default='structured',
                        help='Synthetic data kind (default: structured known pattern).')
    parser.add_argument('--synthetic-shape', type=str, default=None,
                        help='Synthetic volume shape "D,H,W" (default: 32,40,40).')
    parser.add_argument('--synthetic-seed', type=int, default=SYNTHETIC_SEED)
    parser.add_argument('--crop', type=str, default=None,
                        help='Data crop "D,H,W" (default: config crop_size).')
    parser.add_argument('--gate-mode', choices=('auto', 'init', 'handset', 'random'), default='auto',
                        help='auto: handset for --random --source synthetic --synthetic structured, '
                             'else keep the model gate; init: keep built/checkpoint gate; '
                             'handset: known routing on synthetic channels; random: randomised non-zero gate.')
    parser.add_argument('--gate-random-std', type=float, default=0.35)
    parser.add_argument('--handset-std', type=float, default=HANDSET_STD)
    parser.add_argument('--no-shuffle', action='store_true', help='Skip the voxel-shuffle test.')
    parser.add_argument('--no-save-png', action='store_true', help='Do not write alpha_maps.png.')
    parser.add_argument('--out', type=str, default=DEFAULT_OUT,
                        help='Output directory, or a .json path (default: results/moe_head_smoke/probe).')
    return parser


def run_probe(args):
    """Run the probe, write JSON/MD/maps and return the result dict."""
    started = time.time()
    data_cfg = _resolve_data_config(args)
    device = _resolve_device(args.device)
    model, model_info = build_probe_model(args, data_cfg['nclass'])
    model = model.to(device)
    classifier = model.classifier
    if not isinstance(classifier, MoEHead):
        raise SystemExit('The routing probe requires a MoE head (H1..H5): --head single / an H0 '
                         'checkpoint has a plain Conv3d classifier with no experts or gate to analyze.')
    source = args.source
    synthetic_kind = args.synthetic if source == 'synthetic' else None
    if args.gate_mode == 'auto':
        has_gate = isinstance(classifier, MoEHead) and classifier.fusion == 'adaptive'
        applied_mode = 'handset' if (args.random and source == 'synthetic'
                                     and synthetic_kind == 'structured' and has_gate) else 'init'
    else:
        applied_mode = args.gate_mode
    if applied_mode == 'handset':
        handset_gate(classifier, handset_std=args.handset_std)
    elif applied_mode == 'random':
        randomize_gate(classifier, std=args.gate_random_std, seed=args.seed)
    model.eval()
    gate_scope = getattr(classifier, 'gate_scope', 'voxel') if isinstance(classifier, MoEHead) else 'none'

    items = []
    item_meta = []
    if source == 'synthetic':
        shape = _parse_shape(args.synthetic_shape)
        volume = synthetic_volume(shape=shape, kind=synthetic_kind, seed=args.synthetic_seed,
                                  nclass=data_cfg['nclass'])
        feature = volume['features'].to(device)
        image = volume['image']
        label = volume['label']
        item = analyze_item(classifier, feature, image, label, name=f'synthetic_{synthetic_kind}',
                            seed=args.seed, shuffle=not args.no_shuffle)
        item['image'] = image
        item['label'] = label
        items.append(item)
        item_meta.append({'name': item['name'], 'shape': item['shape'], 'fg_share': item['fg_share']})
    else:
        names = load_split_names(data_cfg['base_dir'], data_cfg['split'], args.limit)
        if not names:
            raise SystemExit(f'no names found in {data_cfg["base_dir"]}/{data_cfg["split"]}.txt')
        for index, name in enumerate(names):
            image_np, label_np = load_real_patch(data_cfg['base_dir'], data_cfg['split'], name, data_cfg['crop'])
            inputs = torch.from_numpy(np.ascontiguousarray(image_np, dtype=np.float32))[None, None].to(device)
            with torch.no_grad():
                _, feature = model(inputs, feature_need=True)
            item = analyze_item(classifier, feature, image_np, label_np, name=name,
                                seed=args.seed + index, shuffle=not args.no_shuffle)
            item['image'] = torch.from_numpy(image_np)
            item['label'] = torch.from_numpy(label_np)
            items.append(item)
            item_meta.append({'name': name, 'shape': item['shape'], 'fg_share': item['fg_share']})

    result = aggregate_items(items, classifier, gate_scope=gate_scope)
    result['checks'] = _handset_checks(result, handset=(applied_mode == 'handset'))
    result['verdict'] = compute_verdict(result, applied_mode)
    result['items'] = item_meta
    result['outputs'] = {}
    out_dir, json_path, md_path = _resolve_out_path(args.out)
    os.makedirs(out_dir, exist_ok=True)
    maps_dir = out_dir
    saved = write_alpha_maps(items, maps_dir, nclass=data_cfg['nclass'])
    if args.no_save_png and saved.get('alpha_maps_png'):
        try:
            os.remove(saved['alpha_maps_png'])
        except OSError:
            pass
        saved.pop('alpha_maps_png', None)
    result['outputs'] = saved
    result['outputs']['routing_json'] = json_path
    result['outputs']['routing_md'] = md_path
    result['meta'] = {
        'timestamp_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'seed': args.seed,
        'device': str(device),
        'checkpoint': os.path.abspath(args.checkpoint) if args.checkpoint else None,
        'source': source,
        'synthetic': synthetic_kind,
        'synthetic_shape': list(_parse_shape(args.synthetic_shape)) if source == 'synthetic' else None,
        'synthetic_seed': args.synthetic_seed if source == 'synthetic' else None,
        'split': data_cfg['split'] if source == 'data' else None,
        'crop': list(data_cfg['crop']) if source == 'data' else None,
        'base_dir': data_cfg['base_dir'] if source == 'data' else None,
        'limit': args.limit if source == 'data' else None,
        'items': len(items),
        'gate_mode_requested': args.gate_mode,
        'gate_mode_applied': applied_mode,
        'gate_random_std': args.gate_random_std,
        'handset_std': args.handset_std,
        'shuffle': not args.no_shuffle,
        'runtime_sec': round(time.time() - started, 2),
        'torch_version': torch.__version__,
    }
    result['model_info'] = model_info
    # clean per-item raw tensors before serialising the JSON
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2)
    write_markdown(result, md_path)
    print(f'[probe] {model_info["head"]} source={source} gate_mode={applied_mode} '
          f'items={len(items)} -> {json_path} ({result["meta"]["runtime_sec"]:.1f}s)')
    if result['alpha']:
        print(f"[probe] alpha={_fmt_list(result['alpha']['mean'])} "
              f"entropy={_fmt(result['alpha']['entropy'])} "
              f"shuffle={_fmt(result['alpha']['shuffle_delta_mean'], 5)} "
              f"gate_norm={_fmt(result['model']['gate_weight_norm'])}")
        for key, value in result['checks'].items():
            print(f'[probe] check {key}: {_fmt(value)}')
        print(f"[probe] verdict: {result['verdict']['regime']} passed={result['verdict']['passed']}")
    return result


def main(argv=None):
    parser = get_parser()
    args = parser.parse_args(argv)
    if not args.checkpoint and not args.random:
        parser.error('one of --checkpoint PATH or --random is required')
    run_probe(args)


if __name__ == '__main__':
    main()
