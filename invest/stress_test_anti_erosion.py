# -*- coding: utf-8 -*-
"""Controlled fast stress-test validation of Anti-Foreground-Erosion interventions.

Supports all three empirically characterized erosion regimes from probe_foreground_erosion.py:
  1. amos_u_only : AMOS240 Motivation6 u_only_sw0p6 forked from ep89 (ep90..105, loss=0.1*loss_u)
                   Tests two-stage BG swallowing cascade (head drift + hard-BG feature collapse).
  2. flare_lu8   : FLARE10 s1026 overweight lambda_u=8.0 from scratch (ep0..12, full train_u)
                   Tests early severe BG swallowing under heavy unlabeled weight.
  3. flare_pool10: FLARE10 s1026 finite 10-case U pool forked from ep10 (ep11..26, lambda_u=1.0)
                   Tests bidirectional finite-pool distortion (Gallbladder FP bloat + BG lock-in).

Interventions (all strictly preserve fixed valid_u denominator and exact fp32 FixMatch baseline):
  - ctrl              : Standard FixMatch hard CE on conf >= 0.95.
  - detach_head       : Stop-grad on 1x1x1 classifier head (W, b) strictly during loss_u
                        (blocks Stage-1 ||w_0|| inflation & ||w_c|| shrinkage while passing
                        100% unlabeled representation gradient into encoder+decoder).
  - asym_soft_bg      : Asymmetric FG-preserving unlabeled loss:
                        Pred=FG & conf>=0.95 -> hard CE (w=1.0);
                        Pred=BG & conf>=bg_conf_thresh (0.99) -> attenuated soft-target CE
                        (bg_alpha=0.25) so BG never forces z_fg -> -inf.
  - combo             : detach_head + asym_soft_bg (two-stage BG swallowing defense).
  - proto_guard       : Labeled-anchor EMA prototype alignment gate on Pred=FG pseudo-labels
                        (suppresses self-confirming FP hallucinations drifting from train_l).
  - combo_proto_guard : detach_head + asym_soft_bg + labeled-anchor prototype FG guard.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import random
import sys
import time
from copy import deepcopy
from types import SimpleNamespace
from typing import Dict, List, Optional, Sequence, Tuple

import h5py
import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import ConcatDataset, DataLoader
import yaml

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(_SCRIPT_DIR, '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)
if _SCRIPT_DIR not in sys.path:
    sys.path.append(_SCRIPT_DIR)

from models.model import kaiming_normal_init_weight, unet_3D_wtcls
from probe_foreground_erosion import (
    AMOS_SMALL_IDS,
    FLARE_SMALL_IDS,
    build_rep_context,
    compute_3d_boundary_mask,
    evaluate_checkpoint_erosion,
    load_h5_volumes,
    read_split_txt,
    sample_features_from_volumes,
)
from utils.classes import CLASSES
from utils.datasets import DATASET_CONFIGS
from utils.efficient import SemiOrgan, TwoStreamBatchSampler, mix_collate_fn
from utils.util import DiceLoss

INTERVENTIONS = (
    'ctrl',
    'detach_head',
    'asym_soft_bg',
    'combo',
    'proto_guard',
    'combo_proto_guard',
    'js_guard',
    'combo_js_guard',
    'sym_soft_all',
    'sym_soft_js',
    'sym_soft_js_detach',
)

DEFAULT_INIT_CKPTS = {
    'amos_u_only': (
        os.path.join(os.environ.get("OPENSSSS_CKPT") or os.path.abspath("checkpoints"), 'Motivation6/Ep150bs4_amos_seed2026_label240/thresh0.95_u_only_sw0p6_Mot6_UOnly_0.6/ep89_m0.768_ema0.797.pth')
    ),
    'flare_lu8': '',
    'flare_pool10': (
        os.path.join(os.environ.get("OPENSSSS_CKPT") or os.path.abspath("checkpoints"), 'TM_Mechanism_V2/train_u_gain/Ep75bs4_flare22_seed1026_label10/thresh0.95_ug_FLARE10_s1026_pool10/ep10_m0.757_ema0.774.pth')
    ),
}

REGIME_DEFAULTS = {
    'amos_u_only': {
        'dataset': 'AMOS240',
        'start_epoch': 90,
        'end_epoch': 105,
        'total_epochs': 150,
        'seed': 2026,
        'loss_u_weight': 0.1,
        'use_labeled': False,
        'val_every': 3,
        'u_pool_size': 0,
        'u_pool_sample': 'first',
        'u_pool_seed': 0,
        'train_l_rep_cases': 12,
        'spotlights': ('Gallbladder', 'RAG', 'LAG', 'Esophagus', 'Duodenum'),
    },
    'flare_lu8': {
        'dataset': 'FLARE10',
        'start_epoch': 0,
        'end_epoch': 12,
        'total_epochs': 75,
        'seed': 1026,
        'loss_u_weight': 8.0,
        'use_labeled': True,
        'val_every': 3,
        'u_pool_size': 0,
        'u_pool_sample': 'first',
        'u_pool_seed': 0,
        'train_l_rep_cases': 10,
        'spotlights': ('Gallbladder', 'RAG', 'LAG', 'Esophagus', 'Duodenum'),
    },
    'flare_pool10': {
        'dataset': 'FLARE10',
        'start_epoch': 11,
        'end_epoch': 26,
        'total_epochs': 75,
        'seed': 1026,
        'loss_u_weight': 1.0,
        'use_labeled': True,
        'val_every': 3,
        'u_pool_size': 10,
        'u_pool_sample': 'random',
        'u_pool_seed': 1026,
        'train_l_rep_cases': 10,
        'spotlights': ('Gallbladder', 'RAG', 'LAG', 'Esophagus', 'Duodenum'),
    },
}


# ---------------------------------------------------------------------------
# Core surgical anti-erosion building blocks (unit-tested on CPU)
# ---------------------------------------------------------------------------

def uses_detach_head(intervention: str) -> bool:
    return intervention in ('detach_head', 'combo', 'combo_proto_guard', 'combo_js_guard', 'sym_soft_js_detach')


def uses_asym_soft_bg(intervention: str) -> bool:
    return intervention in ('asym_soft_bg', 'combo', 'combo_proto_guard', 'combo_js_guard')


def uses_proto_guard(intervention: str) -> bool:
    return intervention in ('proto_guard', 'combo_proto_guard')


def uses_js_fg_guard(intervention: str) -> bool:
    return intervention in ('js_guard', 'combo_js_guard')


def uses_sym_soft(intervention: str) -> bool:
    return intervention in ('sym_soft_all', 'sym_soft_js', 'sym_soft_js_detach')


def uses_sym_js(intervention: str) -> bool:
    return intervention in ('sym_soft_js', 'sym_soft_js_detach')


@torch.no_grad()
def compute_ts_js_divergence(probs_w: torch.Tensor, logits_s: torch.Tensor) -> torch.Tensor:
    """Detached voxel-wise Jensen-Shannon divergence D_JS(p_teacher || p_student) in [0, ln 2]."""
    probs_s = F.softmax(logits_s.detach(), dim=1)
    m = 0.5 * (probs_w + probs_s)
    log_m = m.clamp_min(1e-7).log()
    kl_w = (probs_w * (probs_w.clamp_min(1e-7).log() - log_m)).sum(dim=1)
    kl_s = (probs_s * (probs_s.clamp_min(1e-7).log() - log_m)).sum(dim=1)
    return 0.5 * (kl_w + kl_s)


def forward_student_unlabeled(
    model: nn.Module,
    img_s: torch.Tensor,
    detach_head: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Run student on strong unlabeled view; optionally stop-grad strictly on 1x1x1 head."""
    if detach_head and hasattr(model, 'encoder') and hasattr(model, 'decoder') and hasattr(model, 'classifier'):
        feats_enc = model.encoder(img_s)
        feat_s = model.decoder(feats_enc)
        w = model.classifier.weight.detach()
        b = model.classifier.bias.detach() if model.classifier.bias is not None else None
        logits_s = F.conv3d(feat_s, w, b)
        return logits_s, feat_s
    logits_s, feat_s = model(img_s, feature_need=True)
    return logits_s, feat_s


class LabeledPrototypeBank:
    """L2-normalized EMA feature prototypes maintained strictly from labeled batches.

    Because prototypes are updated ONLY from ground-truth labeled voxels (using model_ema
    features to match teacher feature space), repeated unlabeled FP hallucinations cannot
    drift the prototypes.
    """

    def __init__(self, nclass: int, feat_dim: int, device: torch.device, ema_decay: float = 0.99):
        self.nclass = int(nclass)
        self.feat_dim = int(feat_dim)
        self.device = device
        self.ema_decay = float(ema_decay)
        self.protos = torch.zeros((self.nclass, self.feat_dim), dtype=torch.float32, device=device)
        self.initialized = torch.zeros(self.nclass, dtype=torch.bool, device=device)

    @torch.no_grad()
    def init_from_samples(self, x_feat: torch.Tensor, y_cls: torch.Tensor) -> None:
        """Warm-initialize prototypes from labeled feature samples [N, F], [N]."""
        xf = F.normalize(x_feat.detach().float().to(self.device), dim=1)
        yc = y_cls.detach().long().to(self.device)
        for c in range(self.nclass):
            m = yc == c
            if m.any():
                self.protos[c] = F.normalize(xf[m].mean(dim=0), dim=0)
                self.initialized[c] = True

    @torch.no_grad()
    def update(self, feat_ema: torch.Tensor, mask_gt: torch.Tensor) -> None:
        """Update class prototypes from a labeled batch: feat_ema [B, F, D, H, W], mask_gt [B, D, H, W]."""
        f_flat = feat_ema.detach().float().permute(0, 2, 3, 4, 1).reshape(-1, self.feat_dim)
        m_flat = mask_gt.detach().long().reshape(-1)
        valid = (m_flat >= 0) & (m_flat < self.nclass)
        if not valid.any():
            return
        f_v = F.normalize(f_flat[valid], dim=1)
        m_v = m_flat[valid]
        for c in range(self.nclass):
            cm = m_v == c
            if not cm.any():
                continue
            batch_proto = F.normalize(f_v[cm].mean(dim=0), dim=0)
            if self.initialized[c]:
                merged = self.ema_decay * self.protos[c] + (1.0 - self.ema_decay) * batch_proto
                self.protos[c] = F.normalize(merged, dim=0)
            else:
                self.protos[c] = batch_proto
                self.initialized[c] = True

    @torch.no_grad()
    def foreground_alignment_weights(
        self,
        feat_u_ema: torch.Tensor,
        pred_u: torch.Tensor,
        fg_sel_mask: torch.Tensor,
        gamma: float = 8.0,
        min_weight: float = 0.05,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute per-voxel FG alignment weights in [min_weight, 1.0] for selected FG voxels.

        margin(v) = cos(f_v, mu_c) - max_{k != c, init[k]} cos(f_v, mu_k).
        - If nearest labeled prototype agrees (margin >= 0): weight = 1.0 (zero attenuation).
        - If nearest labeled prototype disagrees (margin < 0): exp(gamma * margin), clamped >= min_weight.
        """
        weights = torch.ones_like(pred_u, dtype=torch.float32)
        stats = {'proto_fg_agree': 1.0, 'proto_fg_mean_w': 1.0, 'proto_fg_mean_margin': 0.0}
        if int(self.initialized.sum().item()) < 2 or not fg_sel_mask.any():
            return weights, stats

        # Gather only selected FG voxels (typically < 3% of volume -> ultra-fast)
        feat_fg = feat_u_ema.detach().float().permute(0, 2, 3, 4, 1)[fg_sel_mask]  # [M, F]
        cls_fg = pred_u[fg_sel_mask].long()  # [M]
        f_unit = F.normalize(feat_fg, dim=1)
        sims = f_unit @ self.protos.T  # [M, C]
        sims[:, ~self.initialized] = -1e9

        s_pred = sims.gather(1, cls_fg.unsqueeze(1)).squeeze(1)
        sims_other = sims.clone()
        sims_other.scatter_(1, cls_fg.unsqueeze(1), -1e9)
        s_other = sims_other.max(dim=1).values

        margin = s_pred - s_other
        c_init = self.initialized[cls_fg]
        w_fg = torch.where(
            (~c_init) | (margin >= 0.0),
            torch.ones_like(margin),
            torch.clamp(torch.exp(gamma * margin), min=float(min_weight)),
        )
        weights[fg_sel_mask] = w_fg
        if c_init.any():
            m_init = margin[c_init]
            w_init = w_fg[c_init]
            stats = {
                'proto_fg_agree': float((m_init >= 0.0).float().mean().item()),
                'proto_fg_mean_w': float(w_init.mean().item()),
                'proto_fg_mean_margin': float(m_init.mean().item()),
            }
        return weights, stats


def compute_anti_erosion_unlabeled_loss(
    logits_s: torch.Tensor,
    logits_w: torch.Tensor,
    valid_u: torch.Tensor,
    intervention: str,
    conf_thresh: float = 0.95,
    bg_conf_thresh: float = 0.99,
    bg_alpha: float = 0.25,
    fg_proto_weights: Optional[torch.Tensor] = None,
    fg_js_beta: float = 10.0,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Compute unlabeled loss with strictly fixed valid_u denominator."""
    if intervention not in INTERVENTIONS:
        raise ValueError(f'Unknown intervention={intervention!r}; choices={INTERVENTIONS}')

    with torch.no_grad():
        probs_w = F.softmax(logits_w.detach(), dim=1)
        conf_w, mask_w = probs_w.max(dim=1)
        valid_f = valid_u.bool()
        denom = torch.clamp(valid_f.sum().float(), min=1.0)
        fg_js_w = None
        if uses_js_fg_guard(intervention) or uses_sym_js(intervention):
            js_ts = compute_ts_js_divergence(probs_w, logits_s)
            fg_js_w = torch.exp(-float(fg_js_beta) * js_ts)

    if uses_sym_soft(intervention):
        sel_all = (conf_w >= conf_thresh) & valid_f
        sel_fg = sel_all & (mask_w > 0)
        sel_bg = sel_all & (mask_w == 0)
        log_p_s = F.log_softmax(logits_s, dim=1)
        ce_soft = -(probs_w * log_p_s).sum(dim=1)
        w_map = sel_all.float()
        if fg_js_w is not None:
            w_map = w_map * fg_js_w
        loss_u = (ce_soft * w_map).sum() / denom
    elif not uses_asym_soft_bg(intervention):
        ce_hard = F.cross_entropy(logits_s, mask_w, reduction='none')
        sel_all = (conf_w >= conf_thresh) & valid_f
        sel_fg = sel_all & (mask_w > 0)
        sel_bg = sel_all & (mask_w == 0)
        w_map = sel_all.float()
        if fg_proto_weights is not None:
            w_map = torch.where(sel_fg, w_map * fg_proto_weights.detach(), w_map)
        if fg_js_w is not None:
            w_map = torch.where(sel_fg, w_map * fg_js_w, w_map)
            log_p_s = F.log_softmax(logits_s, dim=1)
            ce_soft = -(probs_w * log_p_s).sum(dim=1)
            loss_u = (torch.where(sel_fg, ce_soft, ce_hard) * w_map).sum() / denom
        else:
            loss_u = (ce_hard * w_map).sum() / denom
    else:
        ce_hard = F.cross_entropy(logits_s, mask_w, reduction='none')
        sel_fg = (mask_w > 0) & (conf_w >= conf_thresh) & valid_f
        sel_bg = (mask_w == 0) & (conf_w >= bg_conf_thresh) & valid_f
        w_fg = sel_fg.float()
        if fg_proto_weights is not None:
            w_fg = w_fg * fg_proto_weights.detach()
        log_p_s = F.log_softmax(logits_s, dim=1)
        ce_soft = -(probs_w * log_p_s).sum(dim=1)
        if fg_js_w is not None:
            w_fg = w_fg * fg_js_w
            fg_loss_term = ce_soft * w_fg
        else:
            fg_loss_term = ce_hard * w_fg
        w_bg = sel_bg.float() * float(bg_alpha)
        loss_u = (fg_loss_term + ce_soft * w_bg).sum() / denom

    diag = {
        'sel_fg_ratio': sel_fg.sum().float() / denom,
        'sel_bg_ratio': sel_bg.sum().float() / denom,
        'sel_total_ratio': (sel_fg | sel_bg).sum().float() / denom,
        'fg_js_mean_w': (
            fg_js_w[sel_fg].mean()
            if (fg_js_w is not None and sel_fg.any())
            else torch.ones((), device=logits_s.device)
        ),
    }
    return loss_u, diag


def extract_head_norm_summary(model: nn.Module, small_ids: Sequence[int]) -> Dict[str, float]:
    """Extract compact classifier head drift indicators (||w_0||, mean small ||w_c||, b0 - bc)."""
    with torch.no_grad():
        w = model.classifier.weight.detach().float().reshape(model.classifier.out_channels, -1)
        b = (
            model.classifier.bias.detach().float()
            if model.classifier.bias is not None
            else torch.zeros(w.shape[0], device=w.device)
        )
        wn = w.norm(dim=1).cpu().numpy()
        bn = b.cpu().numpy()
        sm_idx = [c for c in small_ids if 0 < c < len(wn)]
        return {
            'w0_norm': float(wn[0]),
            'sm_w_norm': float(np.mean([wn[c] for c in sm_idx])) if sm_idx else float('nan'),
            'b0_minus_sm_bc': float(np.mean([bn[0] - bn[c] for c in sm_idx])) if sm_idx else float('nan'),
            'b0': float(bn[0]),
        }


# ---------------------------------------------------------------------------
# Exact pool10 dataset replicating semi/experiments/common/u_data.py
# ---------------------------------------------------------------------------

def select_pool_names(
    names: Sequence[str],
    pool_size: int,
    pool_sample: str = 'random',
    pool_seed: int = 1026,
) -> List[str]:
    """Exact replica of u_data.pool_subset + cycling to len(names)."""
    n_default = len(names)
    k = min(int(pool_size), n_default)
    if pool_sample == 'random':
        pick = sorted(np.random.RandomState(int(pool_seed)).choice(n_default, k, replace=False))
        unique = [names[int(i)] for i in pick]
    elif pool_sample == 'first':
        unique = list(names[:k])
    else:
        raise ValueError(f'Unknown pool_sample={pool_sample!r}')
    return [unique[i % len(unique)] for i in range(n_default)]


class PooledTrainUDataset(SemiOrgan):
    """Exact SemiOrgan('train_u') over a cycled finite pool, caching unique volumes in RAM."""

    _USE_RAW_CACHE = False

    def __init__(self, args, size, pool_size: int, pool_sample: str, pool_seed: int):
        super().__init__('train_u', args, size)
        self.name_list = select_pool_names(self.name_list, pool_size, pool_sample, pool_seed)
        uniq = sorted(set(self.name_list))
        self._uniq_cache: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        for cid in uniq:
            h5p = os.path.join(self.dir, 'unlabeled_h5', f'{cid}.h5')
            with h5py.File(h5p, 'r') as f:
                img = f['image'][:]
            mask = np.zeros(img.shape, dtype=np.uint8)
            self._uniq_cache[cid] = (img, mask)
        print(
            f'[PooledTrainUDataset] unique={len(uniq)} cycled_len={len(self.name_list)} '
            f'sample={pool_sample} seed={pool_seed} first3={uniq[:3]}',
            flush=True,
        )

    def _load_raw(self, idx):
        cid = self.name_list[idx]
        img, mask = self._uniq_cache[cid]
        return img.copy(), mask.copy()


# ---------------------------------------------------------------------------
# Training & Telemetry Loop
# ---------------------------------------------------------------------------

def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(min(4, os.cpu_count() or 4))


def load_ckpt_into_models(model: nn.Module, model_ema: nn.Module, ckpt_path: str) -> None:
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    sd_m = ckpt.get('model', ckpt.get('model_ema', ckpt))
    sd_e = ckpt.get('model_ema', sd_m)
    clean_m = {(k[7:] if k.startswith('module.') else k): v for k, v in sd_m.items()}
    clean_e = {(k[7:] if k.startswith('module.') else k): v for k, v in sd_e.items()}
    model.load_state_dict(clean_m, strict=True)
    model_ema.load_state_dict(clean_e, strict=True)
    del ckpt, sd_m, sd_e, clean_m, clean_e


def format_val_row(
    epoch: int,
    summary: Dict,
    head_stats: Dict[str, float],
    spotlights: Sequence[str],
    rep_summary: Optional[Dict] = None,
    train_diag: Optional[Dict[str, float]] = None,
) -> Dict[str, object]:
    pc = summary['per_class']
    row: Dict[str, object] = {
        'epoch': int(epoch),
        'mDice': round(summary['mdice_std'], 5),
        'mDice_pres': round(summary['mdice_presence_aware'], 5),
        'Sm_mDice': round(summary['small_mdice_std'], 5),
        'Sm_Recall': round(summary['small_mean_recall'], 5),
        'Sm_Prec': round(summary['small_mean_precision'], 5),
        'Sm_VolRatio': round(summary['small_mean_vol_ratio'], 5),
        'Sm_HC_BG': round(summary['small_mean_hc_bg_erosion'], 5),
        'Sm_HC_OFG': round(summary['small_mean_hc_ofg_erosion'], 5),
        'Sm_Int_HC_BG': round(summary['small_mean_interior_hc_bg'], 5),
        'HC_FN_Share': round(summary['hc_fn_share_of_all_hc_errors'], 5),
        'w0_norm': round(head_stats['w0_norm'], 4),
        'sm_w_norm': round(head_stats['sm_w_norm'], 4),
        'b0_minus_sm_bc': round(head_stats['b0_minus_sm_bc'], 4),
    }
    for sp in spotlights:
        key = sp.replace(' ', '_')
        if sp in pc:
            row[f'{key}_Dice'] = round(pc[sp]['dice_std'], 5)
            row[f'{key}_Rec'] = round(pc[sp]['recall'], 5)
            row[f'{key}_Prec'] = round(pc[sp]['precision'], 5)
            row[f'{key}_VolR'] = round(pc[sp]['vol_ratio'], 5)
            row[f'{key}_HC_BG'] = round(pc[sp]['hc_bg_erosion_rate'], 5)
    if rep_summary is not None:
        row['linDice_sm'] = round(rep_summary['small_mean_linear_dice'], 5)
        row['linRec_sm'] = round(rep_summary['small_mean_linear_recall'], 5)
        row['protoRec_sm'] = round(rep_summary['small_mean_proto_recall'], 5)
        row['er_proto_true'] = round(rep_summary['small_eroded_proto_recover_true'], 5)
        row['er_cos_bg'] = round(rep_summary['small_eroded_cos_bg_proto'], 5)
    else:
        row['linDice_sm'] = ''
        row['linRec_sm'] = ''
        row['protoRec_sm'] = ''
        row['er_proto_true'] = ''
        row['er_cos_bg'] = ''
    if train_diag:
        for k, v in train_diag.items():
            row[k] = round(float(v), 5)
    return row


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description='Anti-Foreground-Erosion Stress-Test Validation')
    p.add_argument('--regime', type=str, required=True, choices=list(REGIME_DEFAULTS.keys()))
    p.add_argument('--intervention', type=str, required=True, choices=list(INTERVENTIONS))
    p.add_argument('--device', type=str, default='cuda:0')
    p.add_argument('--out_dir', type=str, required=True)
    p.add_argument('--init_ckpt', type=str, default=None,
                   help='Override default fork checkpoint; empty string means train from scratch.')
    p.add_argument('--start_epoch', type=int, default=None)
    p.add_argument('--end_epoch', type=int, default=None)
    p.add_argument('--val_every', type=int, default=None)
    p.add_argument('--seed', type=int, default=None)
    p.add_argument('--loss_u_weight', type=float, default=None)
    p.add_argument('--bg_conf_thresh', type=float, default=0.99)
    p.add_argument('--bg_alpha', type=float, default=0.25)
    p.add_argument('--fg_js_beta', type=float, default=10.0)
    p.add_argument('--proto_gamma', type=float, default=8.0)
    p.add_argument('--proto_min_weight', type=float, default=0.05)
    p.add_argument('--proto_ema_decay', type=float, default=0.99)
    p.add_argument('--num_workers', type=int, default=4)
    p.add_argument('--patch_batch_size', type=int, default=4)
    p.add_argument('--eval_rep_probe_final', action='store_true', default=True)
    p.add_argument('--no_rep_probe_final', action='store_false', dest='eval_rep_probe_final')
    p.add_argument('--max_iters_per_epoch', type=int, default=0,
                   help='Optional debug cap on iterations per epoch (0 = full epoch).')
    return p.parse_args()


def main() -> None:
    args = parse_args()
    rdef = REGIME_DEFAULTS[args.regime]
    ds_name = rdef['dataset']
    ds_cfg = DATASET_CONFIGS[ds_name]
    cfg_path = os.path.join(project_root, ds_cfg['config'].lstrip('./'))
    with open(cfg_path, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)

    start_epoch = rdef['start_epoch'] if args.start_epoch is None else int(args.start_epoch)
    end_epoch = rdef['end_epoch'] if args.end_epoch is None else int(args.end_epoch)
    total_epochs = int(rdef['total_epochs'])
    val_every = rdef['val_every'] if args.val_every is None else int(args.val_every)
    seed = rdef['seed'] if args.seed is None else int(args.seed)
    loss_u_weight = rdef['loss_u_weight'] if args.loss_u_weight is None else float(args.loss_u_weight)
    use_labeled = bool(rdef['use_labeled'])
    init_ckpt = DEFAULT_INIT_CKPTS[args.regime] if args.init_ckpt is None else args.init_ckpt

    os.makedirs(args.out_dir, exist_ok=True)
    seed_everything(seed)
    device = torch.device(args.device)
    if device.type == 'cuda':
        torch.cuda.set_device(device)
        cudnn.benchmark = True

    nclass = int(cfg['nclass'])
    class_names = list(CLASSES[cfg['dataset']])
    small_ids = AMOS_SMALL_IDS if cfg['dataset'] == 'amos' else FLARE_SMALL_IDS
    spotlights = rdef['spotlights']
    val_patch_size = tuple(int(x) for x in cfg['val_patch_size'])
    conf_thresh = float(cfg['conf_thresh'])

    print(
        f'=== Anti-Erosion Stress Test: regime={args.regime} intervention={args.intervention} '
        f'device={args.device} epochs={start_epoch}..{end_epoch}/{total_epochs} '
        f'lu={loss_u_weight} bg_tau={args.bg_conf_thresh} bg_alpha={args.bg_alpha} '
        f'seed={seed} ===',
        flush=True,
    )

    # Build models
    model = unet_3D_wtcls(in_chns=1, class_num=nclass).to(device)
    model = kaiming_normal_init_weight(model).to(device)
    model_ema = deepcopy(model).to(device)
    if init_ckpt:
        print(f'[init] Loading fork checkpoint: {init_ckpt}', flush=True)
        load_ckpt_into_models(model, model_ema, init_ckpt)
    model_ema.eval()
    for p in model_ema.parameters():
        p.requires_grad = False

    optimizer = AdamW(
        params=model.parameters(),
        lr=float(cfg['lr']),
        betas=(0.9, 0.999),
        weight_decay=0.001,
    )
    criterion_l = nn.CrossEntropyLoss(ignore_index=255).to(device)
    diceloss = DiceLoss(nclass).to(device)

    # Build datasets & loaders
    ds_args = SimpleNamespace(
        base_dir=ds_cfg['base_dir'],
        labelnum=ds_cfg['labelnum'],
        num=ds_cfg['num'],
    )
    if rdef['u_pool_size'] > 0:
        trainset_u = PooledTrainUDataset(
            ds_args,
            cfg['crop_size'],
            pool_size=int(rdef['u_pool_size']),
            pool_sample=str(rdef['u_pool_sample']),
            pool_seed=int(rdef['u_pool_seed']),
        )
    else:
        trainset_u = SemiOrgan('train_u', ds_args, cfg['crop_size'])

    bs = int(cfg['batch_size'])
    if use_labeled:
        trainset_l = SemiOrgan('train_l', ds_args, cfg['crop_size'])
        train_dataset = ConcatDataset([trainset_l, trainset_u])
        labeled_idxs = list(range(0, len(trainset_l)))
        unlabeled_idxs = list(range(len(trainset_l), len(trainset_l) + len(trainset_u)))
        batch_sampler = TwoStreamBatchSampler(
            primary_indices=unlabeled_idxs,
            secondary_indices=labeled_idxs,
            batch_size=bs * 2,
            secondary_batch_size=bs,
        )
        trainloader = DataLoader(
            train_dataset,
            batch_sampler=batch_sampler,
            num_workers=args.num_workers,
            pin_memory=True,
            persistent_workers=args.num_workers > 0,
            collate_fn=mix_collate_fn,
        )
    else:
        trainloader = DataLoader(
            trainset_u,
            batch_size=bs,
            shuffle=True,
            drop_last=True,
            num_workers=args.num_workers,
            pin_memory=True,
            persistent_workers=args.num_workers > 0,
        )

    iters_per_epoch = len(trainloader)
    total_iters = iters_per_epoch * total_epochs
    print(
        f'[data] iters_per_epoch={iters_per_epoch} total_iters={total_iters} '
        f'use_labeled={use_labeled}',
        flush=True,
    )

    # Preload val volumes (+ small labeled subset for rep probe / proto warm-start)
    val_names = read_split_txt(ds_cfg['base_dir'], 'val')
    val_vols = load_h5_volumes(ds_cfg['base_dir'], val_names, subdir='labeled_h5')
    val_bounds = [compute_3d_boundary_mask(m) for (_, _, m) in val_vols]
    train_l_names = read_split_txt(ds_cfg['base_dir'], 'train_l')[: int(rdef['train_l_rep_cases'])]
    train_l_vols = load_h5_volumes(ds_cfg['base_dir'], train_l_names, subdir='labeled_h5')
    print(f'[eval] preloaded val={len(val_vols)} train_l_rep={len(train_l_vols)}', flush=True)

    # Optional labeled-anchor prototype bank
    proto_bank: Optional[LabeledPrototypeBank] = None
    if uses_proto_guard(args.intervention):
        feat_dim = int(model.classifier.in_channels)
        proto_bank = LabeledPrototypeBank(
            nclass=nclass,
            feat_dim=feat_dim,
            device=device,
            ema_decay=args.proto_ema_decay,
        )
        if init_ckpt:
            x_tr, y_tr = sample_features_from_volumes(
                model_ema,
                train_l_vols,
                nclass=nclass,
                patch_size=val_patch_size,
                device=device,
                max_per_class=1500,
                patch_batch_size=args.patch_batch_size,
            )
            proto_bank.init_from_samples(x_tr, y_tr)
            print(
                f'[proto_bank] warm-initialized {int(proto_bank.initialized.sum().item())}/{nclass} '
                f'class prototypes from train_l ({len(train_l_vols)} vols)',
                flush=True,
            )

    rows: List[Dict[str, object]] = []
    csv_path = os.path.join(args.out_dir, 'metrics.csv')

    def _append_csv(row: Dict[str, object]) -> None:
        write_hdr = not os.path.exists(csv_path)
        with open(csv_path, 'a', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            if write_hdr:
                writer.writeheader()
            writer.writerow(row)

    def _run_eval(eval_ep: int, do_rep: bool = False, train_diag: Optional[Dict[str, float]] = None) -> Dict:
        t0 = time.time()
        model_ema.eval()
        rep_ctx = None
        if do_rep:
            rep_ctx = build_rep_context(
                model_ema,
                train_l_vols,
                nclass=nclass,
                patch_size=val_patch_size,
                device=device,
                patch_batch_size=args.patch_batch_size,
            )
        summary, _, rep_summary = evaluate_checkpoint_erosion(
            model_ema,
            val_vols,
            val_bounds,
            nclass=nclass,
            class_names=class_names,
            small_class_ids=small_ids,
            patch_size=val_patch_size,
            device=device,
            conf_thresh=conf_thresh,
            patch_batch_size=args.patch_batch_size,
            collect_fg_states=False,
            rep_context=rep_ctx,
        )
        head_stats = extract_head_norm_summary(model_ema, small_ids)
        row = format_val_row(
            eval_ep, summary, head_stats, spotlights, rep_summary=rep_summary, train_diag=train_diag
        )
        rows.append(row)
        _append_csv(row)

        sp_str = ' | '.join(
            f"{sp.split()[0][:4]}:{summary['per_class'][sp]['dice_std']:.3f}"
            f"(P{summary['per_class'][sp]['precision']:.2f}/R{summary['per_class'][sp]['recall']:.2f}"
            f"/V{summary['per_class'][sp]['vol_ratio']:.2f})"
            for sp in spotlights if sp in summary['per_class']
        )
        lin_str = f" linDice={rep_summary['small_mean_linear_dice']:.4f}" if rep_summary else ''
        print(
            f"[val ep={eval_ep:3d}] mDice={summary['mdice_std']:.4f} "
            f"SmDice={summary['small_mdice_std']:.4f} "
            f"SmRec={summary['small_mean_recall']:.3f} SmPrec={summary['small_mean_precision']:.3f} "
            f"SmVolR={summary['small_mean_vol_ratio']:.2f} "
            f"SmHC->BG={summary['small_mean_hc_bg_erosion']*100:.2f}% "
            f"||w0||={head_stats['w0_norm']:.2f} sm_w={head_stats['sm_w_norm']:.2f}"
            f"{lin_str} ({time.time()-t0:.1f}s)\n"
            f"             {sp_str}",
            flush=True,
        )
        return {'summary': summary, 'head_stats': head_stats, 'rep_summary': rep_summary, 'row': row}

    # Baseline pre-fork evaluation
    if init_ckpt:
        _run_eval(start_epoch - 1, do_rep=False)

    model_params = list(model.parameters())
    ema_params = list(model_ema.parameters())
    model_buffers = list(model.buffers())
    ema_buffers = list(model_ema.buffers())
    detach_head = uses_detach_head(args.intervention)

    t_start_all = time.time()
    last_eval_bundle = None

    for epoch in range(start_epoch, end_epoch + 1):
        ep_t0 = time.time()
        model.train()
        model_ema.eval()

        loss_l_sum = 0.0
        loss_u_sum = 0.0
        sel_fg_sum = 0.0
        sel_bg_sum = 0.0
        proto_agree_sum = 0.0
        proto_w_sum = 0.0
        proto_cnt = 0
        n_steps = 0

        for i, batch in enumerate(trainloader):
            if args.max_iters_per_epoch > 0 and i >= args.max_iters_per_epoch:
                break
            iters = epoch * iters_per_epoch + i
            lr = float(cfg['lr']) * ((1.0 - iters / float(total_iters)) ** 0.9)
            optimizer.param_groups[0]['lr'] = lr

            if use_labeled:
                (img_x, mask_x), (img_w, img_s, ignore_mask, _) = batch
                img_x = img_x.to(device, non_blocking=True)
                mask_x = mask_x.to(device, non_blocking=True)
            else:
                img_w, img_s, ignore_mask, _ = batch
                img_x = None
                mask_x = None

            img_w = img_w.to(device, non_blocking=True)
            img_s = img_s.to(device, non_blocking=True)
            ignore_mask = ignore_mask.to(device, non_blocking=True)
            valid_u = ignore_mask != 255

            # 1. Labeled branch
            if use_labeled and img_x is not None and mask_x is not None:
                pred_l = model(img_x)
                loss_ce = criterion_l(pred_l, mask_x)
                loss_dice = diceloss(pred_l, mask_x)
                loss_l = 0.5 * (loss_ce + loss_dice)
                if proto_bank is not None:
                    with torch.no_grad():
                        _, feat_l_ema = model_ema(img_x, feature_need=True)
                    proto_bank.update(feat_l_ema, mask_x)
            else:
                loss_l = torch.zeros((), device=device)

            # 2. Teacher weak view
            with torch.no_grad():
                if proto_bank is not None:
                    logits_w, feat_u_ema = model_ema(img_w, feature_need=True)
                else:
                    logits_w = model_ema(img_w)
                    feat_u_ema = None
                probs_w_tmp = F.softmax(logits_w, dim=1)
                conf_w_tmp, mask_w_tmp = probs_w_tmp.max(dim=1)
                fg_proto_w = None
                if proto_bank is not None and feat_u_ema is not None:
                    sel_fg_tmp = (mask_w_tmp > 0) & (conf_w_tmp >= conf_thresh) & valid_u
                    fg_proto_w, pstats = proto_bank.foreground_alignment_weights(
                        feat_u_ema,
                        mask_w_tmp,
                        sel_fg_tmp,
                        gamma=args.proto_gamma,
                        min_weight=args.proto_min_weight,
                    )
                    if sel_fg_tmp.any():
                        proto_agree_sum += pstats['proto_fg_agree']
                        proto_w_sum += pstats['proto_fg_mean_w']
                        proto_cnt += 1

            # 3. Student strong view + anti-erosion unlabeled loss
            logits_s, _ = forward_student_unlabeled(model, img_s, detach_head=detach_head)
            loss_u, u_diag = compute_anti_erosion_unlabeled_loss(
                logits_s=logits_s,
                logits_w=logits_w,
                valid_u=valid_u,
                intervention=args.intervention,
                conf_thresh=conf_thresh,
                bg_conf_thresh=args.bg_conf_thresh,
                bg_alpha=args.bg_alpha,
                fg_proto_weights=fg_proto_w,
                fg_js_beta=args.fg_js_beta,
            )

            loss = loss_l + loss_u_weight * loss_u
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # Vectorized EMA update (identical to Motivation6.py / train_core.py)
            ema_ratio = min(1.0 - 1.0 / (iters + 1.0), 0.996)
            with torch.no_grad():
                torch._foreach_mul_(ema_params, ema_ratio)
                torch._foreach_add_(ema_params, model_params, alpha=1.0 - ema_ratio)
                if ema_buffers:
                    torch._foreach_mul_(ema_buffers, ema_ratio)
                    torch._foreach_add_(ema_buffers, model_buffers, alpha=1.0 - ema_ratio)

            loss_l_sum += float(loss_l.detach().item())
            loss_u_sum += float(loss_u.detach().item())
            sel_fg_sum += float(u_diag['sel_fg_ratio'].detach().item())
            sel_bg_sum += float(u_diag['sel_bg_ratio'].detach().item())
            n_steps += 1

        denom_s = max(n_steps, 1)
        train_diag = {
            'lr': lr,
            'loss_l': loss_l_sum / denom_s,
            'loss_u': loss_u_sum / denom_s,
            'sel_fg_ratio': sel_fg_sum / denom_s,
            'sel_bg_ratio': sel_bg_sum / denom_s,
            'proto_fg_agree': (proto_agree_sum / proto_cnt) if proto_cnt > 0 else float('nan'),
            'proto_fg_mean_w': (proto_w_sum / proto_cnt) if proto_cnt > 0 else float('nan'),
        }
        ep_sec = time.time() - ep_t0
        print(
            f"[train ep={epoch:3d}/{end_epoch}] lr={lr:.5f} loss_l={train_diag['loss_l']:.4f} "
            f"loss_u={train_diag['loss_u']:.4f} selFG={train_diag['sel_fg_ratio']*100:.2f}% "
            f"selBG={train_diag['sel_bg_ratio']*100:.2f}% "
            + (
                f"protoAgree={train_diag['proto_fg_agree']*100:.1f}% "
                f"protoW={train_diag['proto_fg_mean_w']:.3f} "
                if proto_cnt > 0
                else ''
            )
            + f"({ep_sec:.1f}s)",
            flush=True,
        )

        is_last = epoch == end_epoch
        is_val_due = is_last or ((epoch - start_epoch + 1) % val_every == 0)
        if is_val_due:
            torch.cuda.empty_cache()
            last_eval_bundle = _run_eval(
                epoch,
                do_rep=(is_last and bool(args.eval_rep_probe_final)),
                train_diag=train_diag,
            )
            torch.cuda.empty_cache()

    # Save final checkpoint + structured summary
    ckpt_out = os.path.join(args.out_dir, 'final_ema.pth')
    torch.save(
        {
            'epoch': end_epoch,
            'model': model.state_dict(),
            'model_ema': model_ema.state_dict(),
            'regime': args.regime,
            'intervention': args.intervention,
            'seed': seed,
        },
        ckpt_out,
    )
    summary_out = {
        'regime': args.regime,
        'dataset': ds_name,
        'init_ckpt': init_ckpt,
        'intervention': args.intervention,
        'seed': seed,
        'start_epoch': start_epoch,
        'end_epoch': end_epoch,
        'loss_u_weight': loss_u_weight,
        'bg_conf_thresh': args.bg_conf_thresh,
        'bg_alpha': args.bg_alpha,
        'proto_gamma': args.proto_gamma,
        'proto_min_weight': args.proto_min_weight,
        'wall_sec': round(time.time() - t_start_all, 1),
        'trajectory': rows,
        'final_summary': last_eval_bundle['summary'] if last_eval_bundle else None,
        'final_head_stats': last_eval_bundle['head_stats'] if last_eval_bundle else None,
        'final_rep_summary': last_eval_bundle['rep_summary'] if last_eval_bundle else None,
    }
    with open(os.path.join(args.out_dir, 'summary.json'), 'w', encoding='utf-8') as f:
        json.dump(summary_out, f, indent=2)
    print(f"[done] Saved summary -> {os.path.join(args.out_dir, 'summary.json')} ({summary_out['wall_sec']}s)", flush=True)
    gc.collect()


if __name__ == '__main__':
    main()
