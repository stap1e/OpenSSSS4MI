# -*- coding: utf-8 -*-
"""Offline Diagnostic Probe for Foreground Knowledge Erosion.

Tests the Foreground Knowledge Erosion hypothesis without any retraining by
auditing existing multi-epoch checkpoints across:
  1. Full 14x14 / 16x16 high-confidence confusion matrices INCLUDING Row 0
     (Pred = BG, conf >= tau) to expose HC-FN background swallowing alongside
     adjacent-organ swallowing (FG_small -> FG_big).
  2. Per-class Precision / Recall / Pred-to-GT volume ratio, presence-aware vs
     standard Dice, boundary-vs-interior erosion, and foreground logit margin
     z(y_gt) - z(BG).
  3. Exact voxel-level cross-epoch state trajectories on true foreground voxels
     to quantify:
       - Active Erosion Rate (Correct@t0 -> HC_WRONG_BG / HC_WRONG_FG@t_final)
       - Blind-Spot Rescue Rate (Wrong@t0 -> Correct@t_final)
       - Absorbing-State Lock-in Rate (enters HC_WRONG_BG -> never recovers)
     Evaluated on BOTH unseen validation volumes AND the exact hidden-GT
     unlabeled training pool (FLARE10 train_l_hidden).
  4. Representation Erosion vs. Classifier-Bias Erosion decomposition using
     frozen decoder up_concat1 features (labeled-set cosine prototypes,
     classifier weight/bias drift, and a class-balanced linear probe fitted
     strictly on train_l).

Usage (default full suite on server):
    python invest/probe_foreground_erosion.py --suite all --device cuda:4 \
        --out_dir results/foreground_erosion
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import re
import sys
import time
from collections import defaultdict
from types import SimpleNamespace
from typing import Dict, List, Optional, Sequence, Tuple

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from models.model import unet_3D_wtcls
from utils.classes import CLASSES
from utils.datasets import DATASET_CONFIGS
from utils.transform_3d import normalize_3d_new


# Voxel state codes on true foreground voxels (GT > 0)
ST_HC_CORRECT = 0
ST_LC_CORRECT = 1
ST_LC_WRONG_BG = 2
ST_LC_WRONG_FG = 3
ST_HC_WRONG_BG = 4
ST_HC_WRONG_FG = 5
STATE_NAMES = (
    'HC_CORRECT',
    'LC_CORRECT',
    'LC_WRONG_BG',
    'LC_WRONG_FG',
    'HC_WRONG_BG',
    'HC_WRONG_FG',
)

FLARE_SMALL_IDS = [4, 6, 7, 8, 9, 10, 12]  # Panc, IVC, RAG, LAG, Gallb, Esoph, Duod
AMOS_SMALL_IDS = [4, 5, 9, 10, 11, 12, 13, 15]  # Gallb, Esoph, IVC, Panc, RAG, LAG, Duod, Prost


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Offline Foreground Knowledge Erosion Probe')
    parser.add_argument(
        '--suite',
        type=str,
        default='all',
        choices=['all', 'flare', 'amos'],
        help='Which experiment suite to run.',
    )
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--weights', type=str, default='ema', choices=['ema', 'model'])
    parser.add_argument('--conf_thresh', type=float, default=0.95)
    parser.add_argument('--patch_batch_size', type=int, default=2,
                        help='Sliding-window micro-batch size (2 uses ~1.1 GB VRAM).')
    parser.add_argument(
        '--flare_root',
        type=str,
        default=os.path.join(os.environ.get("OPENSSSS_CKPT") or os.path.abspath("checkpoints"), 'TM_Mechanism_V2/train_u_gain/Ep75bs4_flare22_seed1026_label10'),
    )
    parser.add_argument(
        '--flare_arms',
        type=str,
        default='lu0_nofwd,pool10,gt_teacher,gt_oracle,pool50,pool200,lu1.0,lu8',
    )
    parser.add_argument(
        '--flare_hidden_arms',
        type=str,
        default='lu0_nofwd,pool10,gt_teacher,gt_oracle,lu1.0',
        help='Subset of FLARE arms also tracked on the 10 hidden-GT unlabeled cases.',
    )
    parser.add_argument(
        '--flare_target_epochs',
        type=str,
        default='10,20,34,48,74',
        help='Target trajectory epochs (nearest saved checkpoint is chosen; 74=latest).',
    )
    parser.add_argument(
        '--amos_root',
        type=str,
        default=os.path.join(os.environ.get("OPENSSSS_CKPT") or os.path.abspath("checkpoints"), 'Motivation6/Ep150bs4_amos_seed2026_label240'),
    )
    parser.add_argument(
        '--amos_arms',
        type=str,
        default='u_only_sw0p4,u_only_sw0p6,u_only_sw0p8,l_only_sw0p4',
    )
    parser.add_argument('--amos_train_l_cases', type=int, default=12,
                        help='Number of AMOS labeled cases for prototype & linear probe fitting.')
    parser.add_argument('--out_dir', type=str, default='results/foreground_erosion')
    parser.add_argument('--seed', type=int, default=2026)
    return parser.parse_args()


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(min(4, os.cpu_count() or 4))


def read_split_txt(base_dir: str, split_name: str) -> List[str]:
    for cand in (
        os.path.join(base_dir, f'{split_name}.txt'),
        os.path.join(base_dir, 'splits', f'{split_name}.txt'),
    ):
        if os.path.isfile(cand):
            with open(cand, 'r', encoding='utf-8') as f:
                return [ln.strip() for ln in f if ln.strip()]
    raise FileNotFoundError(f'Split file {split_name}.txt not found under {base_dir}')


def load_h5_volumes(
    base_dir: str,
    names: Sequence[str],
    subdir: str = 'labeled_h5',
) -> List[Tuple[str, torch.Tensor, torch.Tensor]]:
    """Load and normalize volumes identically to SemiOrgan('val')."""
    vols: List[Tuple[str, torch.Tensor, torch.Tensor]] = []
    for raw_name in names:
        cid = raw_name[:-3] if raw_name.endswith('.h5') else raw_name
        h5p = os.path.join(base_dir, subdir, f'{cid}.h5')
        with h5py.File(h5p, 'r') as f:
            img = f['image'][:]
            mask = f['label'][:]
        img_t, mask_t = normalize_3d_new(img, mask)
        if img_t.ndim == 3:
            img_t = img_t.unsqueeze(0)
        vols.append((cid, img_t.float().contiguous(), mask_t.long().contiguous()))
    return vols


def compute_3d_boundary_mask(label_map: torch.Tensor) -> torch.Tensor:
    """6-connected 3D boundary mask on [D, H, W] integer tensor."""
    boundary = torch.zeros_like(label_map, dtype=torch.bool)
    diff_d = label_map[1:, :, :] != label_map[:-1, :, :]
    boundary[1:, :, :] |= diff_d
    boundary[:-1, :, :] |= diff_d
    diff_h = label_map[:, 1:, :] != label_map[:, :-1, :]
    boundary[:, 1:, :] |= diff_h
    boundary[:, :-1, :] |= diff_h
    diff_w = label_map[:, :, 1:] != label_map[:, :, :-1]
    boundary[:, :, 1:] |= diff_w
    boundary[:, :, :-1] |= diff_w
    return boundary


def compute_foreground_boundary_zones(
    volumes: Sequence[Tuple[str, torch.Tensor, torch.Tensor]],
) -> List[torch.Tensor]:
    """Precompute 3D boundary bool masks (1-voxel GT surface) per volume."""
    return [compute_3d_boundary_mask(mask) for _, _, mask in volumes]


def discover_arm_checkpoints(
    arm_dir: str,
    target_epochs: Sequence[int],
    final_epoch_hint: int = 74,
) -> List[Tuple[int, str]]:
    """Select nearest available saved checkpoint for each target epoch."""
    if not os.path.isdir(arm_dir):
        return []
    avail: Dict[int, str] = {}
    latest_path = os.path.join(arm_dir, 'latest.pth')
    for fn in os.listdir(arm_dir):
        if not fn.endswith('.pth'):
            continue
        m = re.match(r'^ep(\d+)_', fn)
        if m:
            avail[int(m.group(1))] = os.path.join(arm_dir, fn)
    if os.path.isfile(latest_path):
        try:
            meta = torch.load(latest_path, map_location='cpu', weights_only=False)
            lep = int(meta.get('epoch', final_epoch_hint))
            del meta
        except Exception:
            lep = final_epoch_hint
        avail[lep] = latest_path

    if not avail:
        return []

    avail_eps = sorted(avail.keys())
    selected: List[Tuple[int, str]] = []
    used = set()
    for target in target_epochs:
        best_ep = min(avail_eps, key=lambda e: (abs(e - target), -e))
        if best_ep not in used:
            used.add(best_ep)
            selected.append((best_ep, avail[best_ep]))
    selected.sort(key=lambda x: x[0])
    return selected


def discover_motivation6_endpoints(arm_dir: str) -> List[Tuple[int, str]]:
    """Return [pre_switch_ckpt, final_latest_ckpt] for a Motivation6 run."""
    if not os.path.isdir(arm_dir):
        return []
    ep_files: List[Tuple[int, str]] = []
    for fn in os.listdir(arm_dir):
        m = re.match(r'^ep(\d+)_', fn)
        if m and fn.endswith('.pth'):
            ep_files.append((int(m.group(1)), os.path.join(arm_dir, fn)))
    ep_files.sort(key=lambda x: x[0])

    selected: List[Tuple[int, str]] = []
    if ep_files:
        # Earliest saved epoch in Motivation6 u_only is the pre-switch anchor
        selected.append(ep_files[0])
    latest_path = os.path.join(arm_dir, 'latest.pth')
    if os.path.isfile(latest_path):
        try:
            meta = torch.load(latest_path, map_location='cpu', weights_only=False)
            lep = int(meta.get('epoch', 149))
            del meta
        except Exception:
            lep = 149
        if not selected or lep != selected[-1][0]:
            selected.append((lep, latest_path))
    return selected


def load_unet_from_ckpt(
    ckpt_path: str,
    nclass: int,
    device: torch.device,
    weights_key: str = 'ema',
) -> nn.Module:
    model = unet_3D_wtcls(in_chns=1, class_num=nclass).to(device)
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    if weights_key == 'ema' and 'model_ema' in ckpt:
        sd = ckpt['model_ema']
    elif 'model' in ckpt:
        sd = ckpt['model']
    elif 'model_ema' in ckpt:
        sd = ckpt['model_ema']
    else:
        sd = ckpt
    # Strip DataParallel prefix if present
    cleaned = {
        (k[7:] if k.startswith('module.') else k): v for k, v in sd.items()
    }
    model.load_state_dict(cleaned, strict=True)
    model.eval()
    del ckpt, sd, cleaned
    return model


def _sliding_window_grid(
    orig_d: int, orig_h: int, orig_w: int, patch_size: Sequence[int]
) -> Tuple[Tuple[int, int, int, int, int, int], Tuple[int, int, int], List[Tuple[int, int, int]]]:
    pd, ph, pw = (int(patch_size[0]), int(patch_size[1]), int(patch_size[2]))
    d_pad = max(0, pd - orig_d)
    h_pad = max(0, ph - orig_h)
    w_pad = max(0, pw - orig_w)
    wl, wr = w_pad // 2, w_pad - w_pad // 2
    hl, hr = h_pad // 2, h_pad - h_pad // 2
    dl, dr = d_pad // 2, d_pad - d_pad // 2
    pad_tuple = (wl, wr, hl, hr, dl, dr)

    d, h, w = orig_d + d_pad, orig_h + h_pad, orig_w + w_pad
    num_d = math.ceil(d / pd)
    num_h = math.ceil(h / ph)
    num_w = math.ceil(w / pw)
    stride_d = pd - ((pd * num_d - d) // (num_d - 1) if num_d > 1 else 0)
    stride_h = ph - ((ph * num_h - h) // (num_h - 1) if num_h > 1 else 0)
    stride_w = pw - ((pw * num_w - w) // (num_w - 1) if num_w > 1 else 0)

    d_starts = [min(i * stride_d, d - pd) for i in range(num_d)]
    h_starts = [min(i * stride_h, h - ph) for i in range(num_h)]
    w_starts = [min(i * stride_w, w - pw) for i in range(num_w)]
    coords = [(d0, h0, w0) for d0 in d_starts for h0 in h_starts for w0 in w_starts]
    return pad_tuple, (d, h, w), coords


@torch.inference_mode()
def sliding_window_infer_compact(
    model: nn.Module,
    img_cpu: torch.Tensor,
    mask_cpu: torch.Tensor,
    nclass: int,
    patch_size: Sequence[int],
    device: torch.device,
    patch_batch_size: int = 2,
    rep_context: Optional[Dict] = None,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[np.ndarray]]:
    """OOM-proof sliding-window inference with sparse FG-only margin & feature accumulation.

    Never allocates full-volume [C, D, H, W] logits or [F, D, H, W] features on GPU.
    Peak GPU memory stays < 1.8 GB even on 500x512x512 CT scans.

    Returns:
      prob_out:   [C, orig_d, orig_h, orig_w] float16 (on GPU if <=260MB else CPU)
      margin_fg:  [N_fg] float32 on GPU: exact patch-averaged (logit[gt] - logit[0]) on GT>0
      feat_fg:    [N_fg, F] float32 on GPU (exact averaged up_concat1 on GT>0) if rep_context else None
      lin_bg_fp:  [C] float64 numpy array of linear-probe predictions on GT==0 (for honest Dice) if rep_context else None
    """
    _, orig_d, orig_h, orig_w = img_cpu.shape
    pd, ph, pw = (int(patch_size[0]), int(patch_size[1]), int(patch_size[2]))
    pad_tuple, (d, h, w), coords = _sliding_window_grid(orig_d, orig_h, orig_w, patch_size)
    wl, wr, hl, hr, dl, dr = pad_tuple

    x_cpu = img_cpu.unsqueeze(0)  # [1, 1, orig_d, orig_h, orig_w]
    m_pad = mask_cpu
    if any(pad_tuple):
        x_cpu = F.pad(x_cpu, pad_tuple, mode='constant', value=0.0)
        m_pad = F.pad(mask_cpu, pad_tuple, mode='constant', value=0)

    # Precompute exact overlap count per voxel (1-channel CPU tensor, tiny)
    cnt_pad = torch.zeros((d, h, w), dtype=torch.float32)
    for (d0, h0, w0) in coords:
        cnt_pad[d0:d0 + pd, h0:h0 + ph, w0:w0 + pw] += 1.0
    inv_cnt_pad = 1.0 / cnt_pad.clamp_min(1.0)

    # Pre-index unpadded foreground voxels (GT > 0) -> 0..N_fg-1
    fg_bool_orig = mask_cpu > 0
    n_fg = int(fg_bool_orig.sum().item())
    fg_idx_orig = torch.full((orig_d, orig_h, orig_w), -1, dtype=torch.int32)
    if n_fg > 0:
        fg_idx_orig[fg_bool_orig] = torch.arange(n_fg, dtype=torch.int32)
    fg_idx_pad = F.pad(fg_idx_orig, pad_tuple, mode='constant', value=-1) if any(pad_tuple) else fg_idx_orig

    # Keep prob_acc on GPU only if <= 260 MB in float16, else CPU (zero OOM!)
    prob_bytes = nclass * d * h * w * 2
    acc_dev = device if (device.type == 'cuda' and prob_bytes <= 260_000_000) else torch.device('cpu')
    prob_acc = torch.zeros((nclass, d, h, w), dtype=torch.float16, device=acc_dev)

    margin_fg = torch.zeros(n_fg, dtype=torch.float32, device=device)
    do_rep = rep_context is not None
    feat_fg: Optional[torch.Tensor] = None
    lin_bg_fp: Optional[np.ndarray] = np.zeros(nclass, dtype=np.float64) if do_rep else None
    linear_probe = rep_context['linear_probe'] if do_rep else None

    for b0 in range(0, len(coords), patch_batch_size):
        batch_coords = coords[b0:b0 + patch_batch_size]
        patches = torch.cat(
            [
                x_cpu[:, :, d0:d0 + pd, h0:h0 + ph, w0:w0 + pw]
                for (d0, h0, w0) in batch_coords
            ],
            dim=0,
        ).to(device, non_blocking=True)

        if do_rep:
            logits, feats = model(patches, feature_need=True)
            feats_f = feats.detach().float()
            if feat_fg is None:
                feat_fg = torch.zeros((n_fg, feats_f.shape[1]), dtype=torch.float32, device=device)
        else:
            logits = model(patches)
            feats_f = None

        logits_f = logits.detach().float()
        probs_f = torch.softmax(logits_f, dim=1)

        for k, (d0, h0, w0) in enumerate(batch_coords):
            sl = (slice(d0, d0 + pd), slice(h0, h0 + ph), slice(w0, w0 + pw))
            inv_p_gpu = inv_cnt_pad[sl].to(device, non_blocking=True)  # [pd, ph, pw]
            p_weighted = (probs_f[k] * inv_p_gpu.unsqueeze(0)).half()
            if acc_dev == device:
                prob_acc[:, d0:d0 + pd, h0:h0 + ph, w0:w0 + pw] += p_weighted
            else:
                prob_acc[:, d0:d0 + pd, h0:h0 + ph, w0:w0 + pw] += p_weighted.cpu()

            # Sparse foreground-only logit margin & feature accumulation on GPU
            fg_p = fg_idx_pad[sl].to(device, non_blocking=True).reshape(-1)
            fg_pos = fg_p >= 0
            if fg_pos.any():
                target_idx = fg_p[fg_pos].long()
                gt_p = m_pad[sl].to(device, non_blocking=True).reshape(-1)[fg_pos].long()
                inv_v = inv_p_gpu.reshape(-1)[fg_pos]
                lg_k = logits_f[k].reshape(nclass, -1)[:, fg_pos]  # [C, M]
                lg_true = lg_k.gather(0, gt_p.unsqueeze(0)).squeeze(0)
                margin_fg.index_add_(0, target_idx, (lg_true - lg_k[0]) * inv_v)

                if do_rep and feats_f is not None and feat_fg is not None:
                    fk = feats_f[k].reshape(feats_f.shape[1], -1)[:, fg_pos].T  # [M, F]
                    feat_fg.index_add_(0, target_idx, fk * inv_v.unsqueeze(1))

            # Background linear-probe FP counts (exact inverse-overlap weighted)
            if do_rep and feats_f is not None and linear_probe is not None and lin_bg_fp is not None:
                bg_pos = ~fg_pos
                if bg_pos.any():
                    fk_bg = feats_f[k].reshape(feats_f.shape[1], -1)[:, bg_pos].T  # [M_bg, F]
                    lp_bg = linear_probe(fk_bg).argmax(dim=1)
                    inv_bg = inv_p_gpu.reshape(-1)[bg_pos]
                    bc_bg = torch.bincount(lp_bg, weights=inv_bg, minlength=nclass).double().cpu().numpy()
                    lin_bg_fp += bc_bg

        del patches, logits, logits_f, probs_f, feats_f

    d_sl = slice(dl, dl + orig_d)
    h_sl = slice(hl, hl + orig_h)
    w_sl = slice(wl, wl + orig_w)
    prob_out = prob_acc[:, d_sl, h_sl, w_sl]
    del cnt_pad, inv_cnt_pad, fg_idx_orig, fg_idx_pad, x_cpu, m_pad
    return prob_out, margin_fg, feat_fg, lin_bg_fp


@torch.inference_mode()
def evaluate_checkpoint_erosion(
    model: nn.Module,
    volumes: Sequence[Tuple[str, torch.Tensor, torch.Tensor]],
    boundaries: Sequence[torch.Tensor],
    nclass: int,
    class_names: Sequence[str],
    small_class_ids: Sequence[int],
    patch_size: Sequence[int],
    device: torch.device,
    conf_thresh: float = 0.95,
    patch_batch_size: int = 2,
    collect_fg_states: bool = True,
    rep_context: Optional[Dict] = None,
) -> Tuple[Dict, Optional[np.ndarray], Optional[Dict]]:
    """Audit full confusion (incl. BG row), erosion channels, voxel states, and optional rep probe (OOM-proof)."""
    cm_all = np.zeros((nclass, nclass), dtype=np.int64)
    cm_hc = np.zeros((nclass, nclass), dtype=np.int64)

    n_fg = nclass - 1
    dice_std_sum = np.zeros(n_fg, dtype=np.float64)
    dice_pres_sum = np.zeros(n_fg, dtype=np.float64)
    dice_pres_cnt = np.zeros(n_fg, dtype=np.int64)
    absent_gt_cnt = np.zeros(n_fg, dtype=np.int64)
    absent_fp_cnt = np.zeros(n_fg, dtype=np.int64)

    b_gt_cnt = np.zeros(n_fg, dtype=np.int64)
    i_gt_cnt = np.zeros(n_fg, dtype=np.int64)
    b_hc_bg = np.zeros(n_fg, dtype=np.int64)
    i_hc_bg = np.zeros(n_fg, dtype=np.int64)
    b_hc_ofg = np.zeros(n_fg, dtype=np.int64)
    i_hc_ofg = np.zeros(n_fg, dtype=np.int64)

    p_gt_sum = np.zeros(n_fg, dtype=np.float64)
    margin_bg_sum = np.zeros(n_fg, dtype=np.float64)
    gt_vox_total = np.zeros(n_fg, dtype=np.int64)
    p_bg_on_hc_bg_sum = np.zeros(n_fg, dtype=np.float64)
    hc_bg_vox_total = np.zeros(n_fg, dtype=np.int64)

    do_rep = rep_context is not None
    if do_rep:
        protos_dev = rep_context['protos_dev']
        proto_valid = rep_context['proto_valid']
        linear_probe = rep_context['linear_probe']
        orig_corr_cnt = np.zeros(n_fg, dtype=np.int64)
        proto_corr_cnt = np.zeros(n_fg, dtype=np.int64)
        lin_corr_cnt = np.zeros(n_fg, dtype=np.int64)
        gt_cnt_all = np.zeros(n_fg, dtype=np.int64)
        er_cnt = np.zeros(n_fg, dtype=np.int64)
        er_proto_true = np.zeros(n_fg, dtype=np.int64)
        er_proto_bg = np.zeros(n_fg, dtype=np.int64)
        er_proto_ofg = np.zeros(n_fg, dtype=np.int64)
        er_lin_true = np.zeros(n_fg, dtype=np.int64)
        er_lin_bg = np.zeros(n_fg, dtype=np.int64)
        er_cos_true_sum = np.zeros(n_fg, dtype=np.float64)
        er_cos_bg_sum = np.zeros(n_fg, dtype=np.float64)
        corr_cos_true_sum = np.zeros(n_fg, dtype=np.float64)
        corr_cos_bg_sum = np.zeros(n_fg, dtype=np.float64)
        lin_tp = np.zeros(n_fg, dtype=np.int64)
        lin_pred_tot = np.zeros(n_fg, dtype=np.float64)

    total_voxels = 0
    total_hc_voxels = 0
    fg_state_chunks: List[np.ndarray] = []

    for (cid, img, mask_cpu), bmask_cpu in zip(volumes, boundaries):
        prob_vol, margin_fg, feat_fg, lin_bg_fp = sliding_window_infer_compact(
            model,
            img_cpu=img,
            mask_cpu=mask_cpu,
            nclass=nclass,
            patch_size=patch_size,
            device=device,
            patch_batch_size=patch_batch_size,
            rep_context=rep_context,
        )

        # Slice-chunked GPU reduction (handles both GPU-resident and huge CPU-resident prob_vol cleanly!)
        orig_d = mask_cpu.shape[0]
        z_chunk = orig_d if prob_vol.device == device else 32
        cm_vol = np.zeros((nclass, nclass), dtype=np.int64)
        fg_pred_list, fg_gt_list, fg_hc_list, fg_bnd_list = [], [], [], []
        fg_p_true_list, fg_p_bg_list = [], []

        for z0 in range(0, orig_d, z_chunk):
            z1 = min(z0 + z_chunk, orig_d)
            p_sl = prob_vol[:, z0:z1].to(device, non_blocking=True)  # [C, dz, H, W] fp16
            m_sl = mask_cpu[z0:z1].to(device, non_blocking=True)     # [dz, H, W]
            b_sl = bmask_cpu[z0:z1].to(device, non_blocking=True)

            conf_sl, pred_sl = p_sl.max(dim=0)
            hc_sl = conf_sl >= conf_thresh

            pf = pred_sl.reshape(-1)
            gf = m_sl.reshape(-1)
            hf = hc_sl.reshape(-1)
            bf = b_sl.reshape(-1)

            total_voxels += int(gf.numel())
            total_hc_voxels += int(hf.sum().item())

            idx_all = pf * nclass + gf
            cm_vol += torch.bincount(idx_all, minlength=nclass * nclass).cpu().numpy().reshape(nclass, nclass)
            if hf.any():
                idx_hc = pf[hf] * nclass + gf[hf]
                cm_hc += torch.bincount(idx_hc, minlength=nclass * nclass).cpu().numpy().reshape(nclass, nclass)

            fg_m = gf > 0
            if fg_m.any():
                g_fg_s = gf[fg_m]
                fg_pred_list.append(pf[fg_m])
                fg_gt_list.append(g_fg_s)
                fg_hc_list.append(hf[fg_m])
                fg_bnd_list.append(bf[fg_m])
                p_flat = p_sl.reshape(nclass, -1)[:, fg_m].float()  # [C, M_fg]
                fg_p_true_list.append(p_flat.gather(0, g_fg_s.unsqueeze(0)).squeeze(0))
                fg_p_bg_list.append(p_flat[0])

            del p_sl, m_sl, b_sl, conf_sl, pred_sl, hc_sl

        del prob_vol
        cm_all += cm_vol

        if fg_gt_list:
            p_fg = torch.cat(fg_pred_list, dim=0)
            g_fg = torch.cat(fg_gt_list, dim=0)
            h_fg = torch.cat(fg_hc_list, dim=0)
            b_fg = torch.cat(fg_bnd_list, dim=0)
            pt_fg = torch.cat(fg_p_true_list, dim=0)
            p0_fg = torch.cat(fg_p_bg_list, dim=0)
        else:
            p_fg = torch.empty(0, dtype=torch.long, device=device)
            g_fg = torch.empty(0, dtype=torch.long, device=device)
            h_fg = torch.empty(0, dtype=torch.bool, device=device)
            b_fg = torch.empty(0, dtype=torch.bool, device=device)
            pt_fg = torch.empty(0, dtype=torch.float32, device=device)
            p0_fg = torch.empty(0, dtype=torch.float32, device=device)

        if collect_fg_states and g_fg.numel() > 0:
            corr = p_fg == g_fg
            is_bg = p_fg == 0
            st_gpu = torch.empty_like(g_fg, dtype=torch.uint8)
            st_gpu[corr & h_fg] = ST_HC_CORRECT
            st_gpu[corr & (~h_fg)] = ST_LC_CORRECT
            st_gpu[(~corr) & is_bg & (~h_fg)] = ST_LC_WRONG_BG
            st_gpu[(~corr) & (~is_bg) & (~h_fg)] = ST_LC_WRONG_FG
            st_gpu[(~corr) & is_bg & h_fg] = ST_HC_WRONG_BG
            st_gpu[(~corr) & (~is_bg) & h_fg] = ST_HC_WRONG_FG
            fg_state_chunks.append(st_gpu.cpu().numpy())

        # Sparse FG-only prototype & linear probe inference on GPU (tiny [N_fg, 16]!)
        if do_rep and feat_fg is not None and g_fg.numel() > 0:
            lin_preds_fg = linear_probe(feat_fg).argmax(dim=1)
            f_unit_fg = F.normalize(feat_fg, dim=1)
            sims_fg = f_unit_fg @ protos_dev.T
            sims_fg[:, ~proto_valid] = -1e9
            proto_preds_fg = sims_fg.argmax(dim=1)
            lin_fg_bc = torch.bincount(lin_preds_fg, minlength=nclass).double().cpu().numpy()
            lin_pred_tot += lin_fg_bc[1:]
            if lin_bg_fp is not None:
                lin_pred_tot += lin_bg_fp[1:]
        elif do_rep and lin_bg_fp is not None:
            lin_pred_tot += lin_bg_fp[1:]
            lin_preds_fg = None
            proto_preds_fg = None
            f_unit_fg = None
        else:
            lin_preds_fg = None
            proto_preds_fg = None
            f_unit_fg = None

        for c in range(1, nclass):
            fg_i = c - 1
            gt_cnt = int(cm_vol[:, c].sum())
            pred_cnt = int(cm_vol[c, :].sum())
            inter = int(cm_vol[c, c])
            dice_val = (2.0 * inter) / (pred_cnt + gt_cnt + 1e-7)
            dice_std_sum[fg_i] += dice_val

            if gt_cnt == 0:
                absent_gt_cnt[fg_i] += 1
                if pred_cnt > 0:
                    absent_fp_cnt[fg_i] += 1
                    dice_pres_cnt[fg_i] += 1
                continue

            dice_pres_sum[fg_i] += dice_val
            dice_pres_cnt[fg_i] += 1

            c_m = g_fg == c
            p_c = p_fg[c_m]
            h_c = h_fg[c_m]
            b_c = b_fg[c_m]

            hc_bg_c = (p_c == 0) & h_c
            hc_ofg_c = (p_c > 0) & (p_c != c) & h_c

            b_gt_cnt[fg_i] += int(b_c.sum().item())
            i_gt_cnt[fg_i] += int((~b_c).sum().item())
            b_hc_bg[fg_i] += int((hc_bg_c & b_c).sum().item())
            i_hc_bg[fg_i] += int((hc_bg_c & (~b_c)).sum().item())
            b_hc_ofg[fg_i] += int((hc_ofg_c & b_c).sum().item())
            i_hc_ofg[fg_i] += int((hc_ofg_c & (~b_c)).sum().item())

            p_gt_sum[fg_i] += float(pt_fg[c_m].sum().item())
            margin_bg_sum[fg_i] += float(margin_fg[c_m].sum().item())
            gt_vox_total[fg_i] += gt_cnt

            hc_bg_n = int(hc_bg_c.sum().item())
            if hc_bg_n > 0:
                p_bg_on_hc_bg_sum[fg_i] += float(p0_fg[c_m][hc_bg_c].sum().item())
                hc_bg_vox_total[fg_i] += hc_bg_n

            if do_rep and lin_preds_fg is not None and proto_preds_fg is not None and f_unit_fg is not None:
                gt_cnt_all[fg_i] += gt_cnt
                orig_ok = p_c == c
                ok_n = int(orig_ok.sum().item())
                orig_corr_cnt[fg_i] += ok_n
                pp_c = proto_preds_fg[c_m]
                lp_c = lin_preds_fg[c_m]
                proto_corr_cnt[fg_i] += int((pp_c == c).sum().item())
                lin_ok_n = int((lp_c == c).sum().item())
                lin_corr_cnt[fg_i] += lin_ok_n
                lin_tp[fg_i] += lin_ok_n

                fu_c = f_unit_fg[c_m]
                if ok_n > 0:
                    fu_ok = fu_c[orig_ok]
                    corr_cos_true_sum[fg_i] += float((fu_ok @ protos_dev[c]).sum().item())
                    corr_cos_bg_sum[fg_i] += float((fu_ok @ protos_dev[0]).sum().item())

                if hc_bg_n > 0:
                    er_cnt[fg_i] += hc_bg_n
                    pp_er = pp_c[hc_bg_c]
                    lp_er = lp_c[hc_bg_c]
                    er_proto_true[fg_i] += int((pp_er == c).sum().item())
                    er_proto_bg[fg_i] += int((pp_er == 0).sum().item())
                    er_proto_ofg[fg_i] += int(((pp_er > 0) & (pp_er != c)).sum().item())
                    er_lin_true[fg_i] += int((lp_er == c).sum().item())
                    er_lin_bg[fg_i] += int((lp_er == 0).sum().item())

                    fu_er = fu_c[hc_bg_c]
                    er_cos_true_sum[fg_i] += float((fu_er @ protos_dev[c]).sum().item())
                    er_cos_bg_sum[fg_i] += float((fu_er @ protos_dev[0]).sum().item())

        del margin_fg, feat_fg, p_fg, g_fg, h_fg, b_fg, pt_fg, p0_fg
        if lin_preds_fg is not None:
            del lin_preds_fg, proto_preds_fg, f_unit_fg

    n_cases = max(len(volumes), 1)
    per_class: Dict[str, Dict] = {}
    small_set = set(small_class_ids)

    for c in range(1, nclass):
        fg_i = c - 1
        cname = class_names[fg_i] if fg_i < len(class_names) else f'class_{c}'
        gt_tot = int(cm_all[:, c].sum())
        pred_tot = int(cm_all[c, :].sum())
        tp = int(cm_all[c, c])

        hc_corr = int(cm_hc[c, c])
        hc_bg = int(cm_hc[0, c])
        hc_ofg = int(cm_hc[1:, c].sum() - hc_corr)
        hc_tot_gt_c = int(cm_hc[:, c].sum())
        lc_tot_gt_c = gt_tot - hc_tot_gt_c

        ofg_vec = cm_hc[:, c].copy()
        ofg_vec[0] = 0
        ofg_vec[c] = 0
        top_abs_id = int(np.argmax(ofg_vec))
        top_abs_cnt = int(ofg_vec[top_abs_id])
        top_abs_name = (
            class_names[top_abs_id - 1]
            if (top_abs_id > 0 and top_abs_cnt > 0 and top_abs_id - 1 < len(class_names))
            else 'none'
        )

        denom = max(gt_tot, 1)
        per_class[cname] = {
            'class_id': c,
            'is_small': c in small_set,
            'dice_std': float(dice_std_sum[fg_i] / n_cases),
            'dice_presence_aware': float(dice_pres_sum[fg_i] / max(int(dice_pres_cnt[fg_i]), 1)),
            'absent_gt_cases': int(absent_gt_cnt[fg_i]),
            'absent_fp_cases': int(absent_fp_cnt[fg_i]),
            'gt_voxels': gt_tot,
            'pred_voxels': pred_tot,
            'vol_ratio': float(pred_tot / denom),
            'precision': float(tp / max(pred_tot, 1)),
            'recall': float(tp / denom),
            'hc_correct_rate': float(hc_corr / denom),
            'lowconf_rate': float(lc_tot_gt_c / denom),
            'hc_bg_erosion_rate': float(hc_bg / denom),
            'hc_other_fg_erosion_rate': float(hc_ofg / denom),
            'hc_any_wrong_rate': float((hc_bg + hc_ofg) / denom),
            'hc_bg_erosion_voxels': hc_bg,
            'hc_other_fg_erosion_voxels': hc_ofg,
            'top_fg_absorber': top_abs_name,
            'top_fg_absorber_rate': float(top_abs_cnt / denom),
            'boundary_hc_bg_rate': float(b_hc_bg[fg_i] / max(int(b_gt_cnt[fg_i]), 1)),
            'interior_hc_bg_rate': float(i_hc_bg[fg_i] / max(int(i_gt_cnt[fg_i]), 1)),
            'boundary_hc_ofg_rate': float(b_hc_ofg[fg_i] / max(int(b_gt_cnt[fg_i]), 1)),
            'interior_hc_ofg_rate': float(i_hc_ofg[fg_i] / max(int(i_gt_cnt[fg_i]), 1)),
            'mean_p_gt': float(p_gt_sum[fg_i] / max(int(gt_vox_total[fg_i]), 1)),
            'mean_logit_margin_bg': float(margin_bg_sum[fg_i] / max(int(gt_vox_total[fg_i]), 1)),
            'mean_p_bg_when_eroded': float(
                p_bg_on_hc_bg_sum[fg_i] / max(int(hc_bg_vox_total[fg_i]), 1)
            ) if hc_bg_vox_total[fg_i] > 0 else float('nan'),
        }

    fg_entries = list(per_class.values())
    sm_entries = [v for v in fg_entries if v['is_small']]
    bg_gt_tot = int(cm_all[:, 0].sum())
    bg_pred_tot = int(cm_all[0, :].sum())
    bg_hc_pred_tot = int(cm_hc[0, :].sum())
    bg_hc_wrong_fg = int(cm_hc[0, 1:].sum())
    fg_hc_wrong_bg = int(cm_hc[1:, 0].sum())
    fg_hc_wrong_fg = int(cm_hc[1:, 1:].sum() - np.trace(cm_hc[1:, 1:]))

    summary = {
        'mdice_std': float(np.mean([v['dice_std'] for v in fg_entries])),
        'mdice_presence_aware': float(np.mean([v['dice_presence_aware'] for v in fg_entries])),
        'small_mdice_std': float(np.mean([v['dice_std'] for v in sm_entries])) if sm_entries else float('nan'),
        'small_mdice_presence_aware': float(np.mean([v['dice_presence_aware'] for v in sm_entries])) if sm_entries else float('nan'),
        'small_mean_recall': float(np.mean([v['recall'] for v in sm_entries])) if sm_entries else float('nan'),
        'small_mean_precision': float(np.mean([v['precision'] for v in sm_entries])) if sm_entries else float('nan'),
        'small_mean_vol_ratio': float(np.mean([v['vol_ratio'] for v in sm_entries])) if sm_entries else float('nan'),
        'small_mean_hc_bg_erosion': float(np.mean([v['hc_bg_erosion_rate'] for v in sm_entries])) if sm_entries else float('nan'),
        'small_mean_hc_ofg_erosion': float(np.mean([v['hc_other_fg_erosion_rate'] for v in sm_entries])) if sm_entries else float('nan'),
        'small_mean_boundary_hc_bg': float(np.mean([v['boundary_hc_bg_rate'] for v in sm_entries])) if sm_entries else float('nan'),
        'small_mean_interior_hc_bg': float(np.mean([v['interior_hc_bg_rate'] for v in sm_entries])) if sm_entries else float('nan'),
        'small_mean_p_gt': float(np.mean([v['mean_p_gt'] for v in sm_entries])) if sm_entries else float('nan'),
        'small_mean_logit_margin_bg': float(np.mean([v['mean_logit_margin_bg'] for v in sm_entries])) if sm_entries else float('nan'),
        'total_voxels': int(total_voxels),
        'hc_select_frac': float(total_hc_voxels / max(total_voxels, 1)),
        'gt_bg_frac': float(bg_gt_tot / max(total_voxels, 1)),
        'pred_bg_frac': float(bg_pred_tot / max(total_voxels, 1)),
        'hc_bg_frac': float(bg_hc_pred_tot / max(total_voxels, 1)),
        'hc_fg_frac': float((total_hc_voxels - bg_hc_pred_tot) / max(total_voxels, 1)),
        'hc_fn_fg_to_bg_voxels': bg_hc_wrong_fg,
        'hc_fp_bg_to_fg_voxels': fg_hc_wrong_bg,
        'hc_swap_fg_to_fg_voxels': fg_hc_wrong_fg,
        'hc_fn_share_of_all_hc_errors': float(
            bg_hc_wrong_fg / max(bg_hc_wrong_fg + fg_hc_wrong_bg + fg_hc_wrong_fg, 1)
        ),
        'per_class': per_class,
        'cm_hc': cm_hc.tolist(),
    }

    rep_summary = None
    if do_rep:
        w_norm = rep_context['w_norm']
        b_cls = rep_context['b_cls']
        cos_w_bg = rep_context['cos_w_bg']
        rep_pc = {}
        for c in range(1, nclass):
            fg_i = c - 1
            cname = class_names[fg_i] if fg_i < len(class_names) else f'class_{c}'
            gt_n = max(int(gt_cnt_all[fg_i]), 1)
            er_n = int(er_cnt[fg_i])
            ok_n = max(int(orig_corr_cnt[fg_i]), 1)
            lin_dice = float((2.0 * lin_tp[fg_i]) / max(int(lin_pred_tot[fg_i]) + int(gt_cnt_all[fg_i]), 1))
            rep_pc[cname] = {
                'class_id': c,
                'is_small': c in small_set,
                'head_w_norm': float(w_norm[c].item()),
                'head_w0_norm': float(w_norm[0].item()),
                'head_b_c': float(b_cls[c].item()),
                'head_b0_minus_bc': float((b_cls[0] - b_cls[c]).item()),
                'head_cos_w_bg': float(cos_w_bg[c]),
                'orig_recall': float(orig_corr_cnt[fg_i] / gt_n),
                'proto_recall': float(proto_corr_cnt[fg_i] / gt_n),
                'linear_probe_recall': float(lin_corr_cnt[fg_i] / gt_n),
                'linear_probe_global_dice': lin_dice,
                'hc_bg_eroded_voxels': er_n,
                'eroded_proto_recover_true': float(er_proto_true[fg_i] / er_n) if er_n > 0 else float('nan'),
                'eroded_proto_collapse_bg': float(er_proto_bg[fg_i] / er_n) if er_n > 0 else float('nan'),
                'eroded_proto_collapse_ofg': float(er_proto_ofg[fg_i] / er_n) if er_n > 0 else float('nan'),
                'eroded_linear_recover_true': float(er_lin_true[fg_i] / er_n) if er_n > 0 else float('nan'),
                'eroded_linear_stay_bg': float(er_lin_bg[fg_i] / er_n) if er_n > 0 else float('nan'),
                'eroded_cos_true_proto': float(er_cos_true_sum[fg_i] / er_n) if er_n > 0 else float('nan'),
                'eroded_cos_bg_proto': float(er_cos_bg_sum[fg_i] / er_n) if er_n > 0 else float('nan'),
                'correct_cos_true_proto': float(corr_cos_true_sum[fg_i] / ok_n),
                'correct_cos_bg_proto': float(corr_cos_bg_sum[fg_i] / ok_n),
            }
        sm_r = [v for v in rep_pc.values() if v['is_small']]
        sm_er = [v for v in sm_r if v['hc_bg_eroded_voxels'] > 0]
        rep_summary = {
            'head_w0_norm': float(w_norm[0].item()),
            'head_b0': float(b_cls[0].item()),
            'small_mean_orig_recall': float(np.mean([v['orig_recall'] for v in sm_r])) if sm_r else float('nan'),
            'small_mean_proto_recall': float(np.mean([v['proto_recall'] for v in sm_r])) if sm_r else float('nan'),
            'small_mean_linear_recall': float(np.mean([v['linear_probe_recall'] for v in sm_r])) if sm_r else float('nan'),
            'small_mean_linear_dice': float(np.mean([v['linear_probe_global_dice'] for v in sm_r])) if sm_r else float('nan'),
            'small_eroded_proto_recover_true': float(np.mean([v['eroded_proto_recover_true'] for v in sm_er])) if sm_er else float('nan'),
            'small_eroded_proto_collapse_bg': float(np.mean([v['eroded_proto_collapse_bg'] for v in sm_er])) if sm_er else float('nan'),
            'small_eroded_linear_recover_true': float(np.mean([v['eroded_linear_recover_true'] for v in sm_er])) if sm_er else float('nan'),
            'small_eroded_linear_stay_bg': float(np.mean([v['eroded_linear_stay_bg'] for v in sm_er])) if sm_er else float('nan'),
            'small_eroded_cos_true_proto': float(np.mean([v['eroded_cos_true_proto'] for v in sm_er])) if sm_er else float('nan'),
            'small_eroded_cos_bg_proto': float(np.mean([v['eroded_cos_bg_proto'] for v in sm_er])) if sm_er else float('nan'),
            'small_mean_head_b0_minus_bc': float(np.mean([v['head_b0_minus_bc'] for v in sm_r])) if sm_r else float('nan'),
            'small_mean_head_w_norm': float(np.mean([v['head_w_norm'] for v in sm_r])) if sm_r else float('nan'),
            'per_class': rep_pc,
        }

    fg_states = np.concatenate(fg_state_chunks, axis=0) if collect_fg_states and fg_state_chunks else None
    return summary, fg_states, rep_summary


def compute_trajectory_lockin_stats(
    epochs: Sequence[int],
    state_stack: np.ndarray,  # [T, N_fg] uint8
    gt_fg_labels: np.ndarray,  # [N_fg] uint8 (values 1..C-1)
    gt_fg_is_boundary: np.ndarray,  # [N_fg] bool
    nclass: int,
    class_names: Sequence[str],
    small_class_ids: Sequence[int],
) -> Dict:
    """Compute cross-epoch active erosion, blind-spot rescue, and lock-in rates."""
    t_len, n_vox = state_stack.shape
    assert t_len >= 2

    def _subset_metrics(mask: np.ndarray) -> Dict:
        n = int(mask.sum())
        if n == 0:
            return {'n_voxels': 0}
        sub = state_stack[:, mask]  # [T, n]
        b_sub = gt_fg_is_boundary[mask]
        s0 = sub[0]
        s_end = sub[-1]

        corr0 = (s0 == ST_HC_CORRECT) | (s0 == ST_LC_CORRECT)
        corr_end = (s_end == ST_HC_CORRECT) | (s_end == ST_LC_CORRECT)
        wrong0 = ~corr0
        hc_bg_end = s_end == ST_HC_WRONG_BG
        hc_fg_end = s_end == ST_HC_WRONG_FG
        hc_wrong_end = hc_bg_end | hc_fg_end

        # 1. Active erosion: Correct at t0 -> HC_WRONG at t_final
        n_corr0 = int(corr0.sum())
        act_bg = corr0 & hc_bg_end
        act_fg = corr0 & hc_fg_end
        act_any = corr0 & hc_wrong_end
        act_bg_n = int(act_bg.sum())

        # 2. Blind-spot rescue: Wrong at t0 -> Correct at t_final
        n_wrong0 = int(wrong0.sum())
        rescued = wrong0 & corr_end
        hc_bg0 = s0 == ST_HC_WRONG_BG
        hc_fg0 = s0 == ST_HC_WRONG_FG
        rescued_from_hc_bg0 = hc_bg0 & corr_end
        rescued_from_hc_fg0 = hc_fg0 & corr_end

        # 3. Absorbing-state lock-in:
        # For voxels that are in HC_WRONG_BG at any t < T-1, track whether they
        # NEVER become correct in any later checkpoint (t' > first_entry) AND
        # whether they remain HC_WRONG_BG at final epoch.
        is_hc_bg = sub == ST_HC_WRONG_BG  # [T, n]
        is_hc_fg = sub == ST_HC_WRONG_FG
        is_corr = (sub == ST_HC_CORRECT) | (sub == ST_LC_CORRECT)

        # First entry into HC_WRONG_BG before final step
        ever_hc_bg_early = is_hc_bg[:-1].any(axis=0)
        n_enter_bg = int(ever_hc_bg_early.sum())
        if n_enter_bg > 0:
            first_t = np.argmax(is_hc_bg[:-1, ever_hc_bg_early], axis=0)  # [n_enter_bg]
            corr_sub = is_corr[:, ever_hc_bg_early]
            bg_sub = is_hc_bg[:, ever_hc_bg_early]
            t_grid = np.arange(t_len)[:, None]
            after_mask = t_grid > first_t[None, :]
            never_rec_bg = ~(corr_sub & after_mask).any(axis=0)
            still_bg_end = bg_sub[-1]
            lockin_bg_never_rec = float(never_rec_bg.mean())
            lockin_bg_still_end = float(still_bg_end.mean())
        else:
            lockin_bg_never_rec = float('nan')
            lockin_bg_still_end = float('nan')

        # Same for HC_WRONG_FG (adjacent organ swallowing)
        ever_hc_fg_early = is_hc_fg[:-1].any(axis=0)
        n_enter_fg = int(ever_hc_fg_early.sum())
        if n_enter_fg > 0:
            first_t_fg = np.argmax(is_hc_fg[:-1, ever_hc_fg_early], axis=0)
            corr_sub_fg = is_corr[:, ever_hc_fg_early]
            fg_sub = is_hc_fg[:, ever_hc_fg_early]
            t_grid = np.arange(t_len)[:, None]
            after_mask_fg = t_grid > first_t_fg[None, :]
            never_rec_fg = ~(corr_sub_fg & after_mask_fg).any(axis=0)
            still_fg_end = fg_sub[-1]
            lockin_fg_never_rec = float(never_rec_fg.mean())
            lockin_fg_still_end = float(still_fg_end.mean())
        else:
            lockin_fg_never_rec = float('nan')
            lockin_fg_still_end = float('nan')

        # 6x6 start->end transition counts
        trans = np.zeros((6, 6), dtype=np.int64)
        np.add.at(trans, (s0, s_end), 1)

        return {
            'n_voxels': n,
            'correct_t0_rate': float(n_corr0 / n),
            'correct_tend_rate': float(int(corr_end.sum()) / n),
            'active_erosion_to_hc_bg_rate': float(act_bg_n / max(n_corr0, 1)),
            'active_erosion_to_hc_fg_rate': float(int(act_fg.sum()) / max(n_corr0, 1)),
            'active_erosion_any_hc_wrong_rate': float(int(act_any.sum()) / max(n_corr0, 1)),
            'active_erosion_bg_boundary_share': float(b_sub[act_bg].mean()) if act_bg_n > 0 else float('nan'),
            'active_erosion_bg_interior_share': float((~b_sub[act_bg]).mean()) if act_bg_n > 0 else float('nan'),
            'blindspot_rescue_rate': float(int(rescued.sum()) / max(n_wrong0, 1)),
            'rescue_from_hc_bg_t0_rate': float(int(rescued_from_hc_bg0.sum()) / max(int(hc_bg0.sum()), 1)),
            'rescue_from_hc_fg_t0_rate': float(int(rescued_from_hc_fg0.sum()) / max(int(hc_fg0.sum()), 1)),
            'hc_bg_entries_early': n_enter_bg,
            'lockin_hc_bg_never_recover': lockin_bg_never_rec,
            'lockin_hc_bg_still_hc_bg_end': lockin_bg_still_end,
            'hc_fg_entries_early': n_enter_fg,
            'lockin_hc_fg_never_recover': lockin_fg_never_rec,
            'lockin_hc_fg_still_hc_fg_end': lockin_fg_still_end,
            'transition_6x6': trans.tolist(),
        }

    small_mask = np.isin(gt_fg_labels, np.array(small_class_ids, dtype=np.uint8))
    out = {
        'epochs': [int(e) for e in epochs],
        'all_fg': _subset_metrics(np.ones(n_vox, dtype=bool)),
        'small_organs': _subset_metrics(small_mask),
        'per_class': {},
    }
    for c in range(1, nclass):
        cname = class_names[c - 1] if c - 1 < len(class_names) else f'class_{c}'
        out['per_class'][cname] = _subset_metrics(gt_fg_labels == c)
    return out


@torch.inference_mode()
def sample_features_from_volumes(
    model: nn.Module,
    volumes: Sequence[Tuple[str, torch.Tensor, torch.Tensor]],
    nclass: int,
    patch_size: Sequence[int],
    device: torch.device,
    max_per_class: int = 2500,
    patch_batch_size: int = 2,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Zero-accumulator patch-wise feature sampling on GPU (OOM-proof for any CT size)."""
    if rng is None:
        rng = np.random.default_rng(2026)
    per_cls_feats: Dict[int, List[np.ndarray]] = defaultdict(list)
    pd, ph, pw = (int(patch_size[0]), int(patch_size[1]), int(patch_size[2]))

    for _, img_cpu, mask_cpu in volumes:
        _, orig_d, orig_h, orig_w = img_cpu.shape
        pad_tuple, _, coords = _sliding_window_grid(orig_d, orig_h, orig_w, patch_size)
        x_cpu = img_cpu.unsqueeze(0)
        m_pad = mask_cpu
        if any(pad_tuple):
            x_cpu = F.pad(x_cpu, pad_tuple, mode='constant', value=0.0)
            m_pad = F.pad(mask_cpu, pad_tuple, mode='constant', value=-1)

        per_patch_cap = max(32, (max_per_class * 2) // max(len(volumes) * max(len(coords) // 2, 1), 1))
        for b0 in range(0, len(coords), patch_batch_size):
            batch_coords = coords[b0:b0 + patch_batch_size]
            patches = torch.cat(
                [x_cpu[:, :, d0:d0 + pd, h0:h0 + ph, w0:w0 + pw] for (d0, h0, w0) in batch_coords],
                dim=0,
            ).to(device, non_blocking=True)
            mp = torch.stack(
                [m_pad[d0:d0 + pd, h0:h0 + ph, w0:w0 + pw] for (d0, h0, w0) in batch_coords],
                dim=0,
            ).to(device, non_blocking=True).reshape(-1)
            _, feats = model(patches, feature_need=True)
            f_dim = feats.shape[1]
            ff = feats.detach().permute(0, 2, 3, 4, 1).reshape(-1, f_dim)
            for c in range(nclass):
                idxs = torch.nonzero(mp == c, as_tuple=False).reshape(-1)
                n_c = int(idxs.numel())
                if n_c == 0:
                    continue
                if n_c > per_patch_cap:
                    step = max(1, n_c // per_patch_cap)
                    idxs = idxs[::step][:per_patch_cap]
                per_cls_feats[c].append(ff[idxs].float().cpu().numpy())
            del patches, mp, feats, ff

    xs, ys = [], []
    for c in range(nclass):
        if not per_cls_feats[c]:
            continue
        arr = np.concatenate(per_cls_feats[c], axis=0)
        if arr.shape[0] > max_per_class:
            pick = rng.choice(arr.shape[0], size=max_per_class, replace=False)
            arr = arr[pick]
        xs.append(arr)
        ys.append(np.full(arr.shape[0], c, dtype=np.int64))
    return torch.from_numpy(np.concatenate(xs, axis=0)), torch.from_numpy(np.concatenate(ys, axis=0))


def fit_balanced_linear_probe(
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    nclass: int,
    device: torch.device,
    steps: int = 250,
    lr: float = 0.2,
    wd: float = 1e-3,
) -> nn.Linear:
    """Fit a fast class-balanced multinomial logistic probe on frozen 16-d features."""
    x_tr = x_train.float().to(device)
    y_tr = y_train.long().to(device)
    # Standardize features with training mean/std for fast clean optimization
    mu = x_tr.mean(dim=0, keepdim=True)
    std = x_tr.std(dim=0, keepdim=True).clamp_min(1e-5)
    x_n = (x_tr - mu) / std

    counts = torch.bincount(y_tr, minlength=nclass).float()
    cls_w = torch.where(counts > 0, counts.sum() / (nclass * counts.clamp_min(1.0)), torch.zeros_like(counts))

    probe = nn.Linear(x_tr.shape[1], nclass).to(device)
    nn.init.zeros_(probe.weight)
    nn.init.zeros_(probe.bias)
    opt = torch.optim.AdamW(probe.parameters(), lr=lr, weight_decay=wd)
    for _ in range(steps):
        opt.zero_grad()
        logits = probe(x_n)
        loss = F.cross_entropy(logits, y_tr, weight=cls_w)
        loss.backward()
        opt.step()

    # Fold standardization into probe weights so caller passes raw features
    with torch.no_grad():
        w_eff = probe.weight / std
        b_eff = probe.bias - (mu * w_eff).sum(dim=1)
        probe.weight.copy_(w_eff)
        probe.bias.copy_(b_eff)
    probe.eval()
    return probe


def build_rep_context(
    model: nn.Module,
    train_l_vols: Sequence[Tuple[str, torch.Tensor, torch.Tensor]],
    nclass: int,
    patch_size: Sequence[int],
    device: torch.device,
    patch_batch_size: int = 2,
) -> Dict:
    """Fit labeled prototypes & balanced linear probe strictly on train_l."""
    with torch.no_grad():
        w_cls = model.classifier.weight.detach().float().cpu().reshape(nclass, -1)
        b_cls = model.classifier.bias.detach().float().cpu() if model.classifier.bias is not None else torch.zeros(nclass)
        w_norm = w_cls.norm(dim=1)
        w_unit = F.normalize(w_cls, dim=1)
        cos_w_bg = (w_unit @ w_unit[0]).numpy()

    x_tr, y_tr = sample_features_from_volumes(
        model,
        train_l_vols,
        nclass=nclass,
        patch_size=patch_size,
        device=device,
        max_per_class=2500,
        patch_batch_size=patch_batch_size,
    )
    protos = torch.zeros((nclass, x_tr.shape[1]), dtype=torch.float32)
    proto_valid = torch.zeros(nclass, dtype=torch.bool)
    for c in range(nclass):
        m = y_tr == c
        if m.any():
            protos[c] = F.normalize(x_tr[m].mean(dim=0), dim=0)
            proto_valid[c] = True
    linear_probe = fit_balanced_linear_probe(x_tr, y_tr, nclass=nclass, device=device)
    return {
        'w_norm': w_norm,
        'b_cls': b_cls,
        'cos_w_bg': cos_w_bg,
        'protos_dev': protos.to(device),
        'proto_valid': proto_valid.to(device),
        'linear_probe': linear_probe,
    }


def extract_gt_fg_meta(
    volumes: Sequence[Tuple[str, torch.Tensor, torch.Tensor]],
    boundaries: Sequence[torch.Tensor],
) -> Tuple[np.ndarray, np.ndarray]:
    gt_chunks, b_chunks = [], []
    for (_, _, mask), bmask in zip(volumes, boundaries):
        gt_f = mask.reshape(-1)
        fg_m = gt_f > 0
        gt_chunks.append(gt_f[fg_m].numpy().astype(np.uint8))
        b_chunks.append(bmask.reshape(-1)[fg_m].numpy().astype(bool))
    return np.concatenate(gt_chunks, axis=0), np.concatenate(b_chunks, axis=0)


def run_arm_trajectory(
    arm_name: str,
    ckpts: Sequence[Tuple[int, str]],
    volumes: Sequence[Tuple[str, torch.Tensor, torch.Tensor]],
    boundaries: Sequence[torch.Tensor],
    gt_fg_labels: np.ndarray,
    gt_fg_is_boundary: np.ndarray,
    nclass: int,
    class_names: Sequence[str],
    small_class_ids: Sequence[int],
    patch_size: Sequence[int],
    device: torch.device,
    weights_key: str,
    conf_thresh: float,
    patch_batch_size: int,
    train_l_vols_for_rep: Optional[Sequence[Tuple[str, torch.Tensor, torch.Tensor]]] = None,
) -> Dict:
    t0 = time.time()
    epoch_results: Dict[int, Dict] = {}
    state_list: List[np.ndarray] = []
    epochs_done: List[int] = []
    rep_probes: Dict[int, Dict] = {}

    for idx, (ep, ckpt_path) in enumerate(ckpts):
        te = time.time()
        model = load_unet_from_ckpt(ckpt_path, nclass=nclass, device=device, weights_key=weights_key)
        rep_ctx = None
        if train_l_vols_for_rep is not None and (idx == 0 or idx == len(ckpts) - 1):
            rep_ctx = build_rep_context(
                model,
                train_l_vols=train_l_vols_for_rep,
                nclass=nclass,
                patch_size=patch_size,
                device=device,
                patch_batch_size=patch_batch_size,
            )

        res, fg_states, rep_res = evaluate_checkpoint_erosion(
            model,
            volumes=volumes,
            boundaries=boundaries,
            nclass=nclass,
            class_names=class_names,
            small_class_ids=small_class_ids,
            patch_size=patch_size,
            device=device,
            conf_thresh=conf_thresh,
            patch_batch_size=patch_batch_size,
            collect_fg_states=True,
            rep_context=rep_ctx,
        )
        res['checkpoint'] = os.path.basename(ckpt_path)
        epoch_results[ep] = res
        assert fg_states is not None
        state_list.append(fg_states)
        epochs_done.append(ep)
        if rep_res is not None:
            rep_probes[ep] = rep_res

        print(
            f"    [{arm_name} ep{ep:3d}] mDice={res['mdice_std']:.4f} "
            f"sm={res['small_mdice_std']:.4f} smHC->BG={res['small_mean_hc_bg_erosion']*100:.2f}% "
            f"smHC->FG={res['small_mean_hc_ofg_erosion']*100:.2f}% "
            f"{'(+rep)' if rep_res else ''} ({time.time()-te:.1f}s)",
            flush=True,
        )

        del model, rep_ctx
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    trajectory = None
    if len(state_list) >= 2:
        state_stack = np.stack(state_list, axis=0)
        trajectory = compute_trajectory_lockin_stats(
            epochs=epochs_done,
            state_stack=state_stack,
            gt_fg_labels=gt_fg_labels,
            gt_fg_is_boundary=gt_fg_is_boundary,
            nclass=nclass,
            class_names=class_names,
            small_class_ids=small_class_ids,
        )
        del state_stack

    gc.collect()
    elapsed = time.time() - t0
    print(f'  [done] {arm_name}: {len(epochs_done)} ckpts {epochs_done} in {elapsed:.1f}s', flush=True)
    return {
        'arm': arm_name,
        'epochs': epochs_done,
        'per_epoch': {str(e): epoch_results[e] for e in epochs_done},
        'trajectory': trajectory,
        'rep_probes': {str(e): rep_probes[e] for e in sorted(rep_probes.keys())},
    }


def _fmt(v: float, pct: bool = False) -> str:
    if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
        return 'nan'
    return f'{v * 100:.2f}%' if pct else f'{v:.4f}'


def write_markdown_report(all_results: Dict, out_md: str) -> None:
    lines: List[str] = []
    lines.append('# Foreground Knowledge Erosion — Quantitative Diagnostic Report')
    lines.append('')
    lines.append(f"- Generated: `{time.strftime('%Y-%m-%d %H:%M:%S')}`")
    lines.append(f"- Confidence threshold: `{all_results['meta']['conf_thresh']}`, weights: `{all_results['meta']['weights']}`")
    lines.append('')

    # ---------------- FLARE10 VAL ----------------
    flare_val = all_results.get('flare_val', {})
    if flare_val:
        lines.append('## 1. FLARE10 (`s1026`) Unseen Validation Set (`n=20`) — Erosion Channels & Trajectory Lock-in')
        lines.append('')
        lines.append('### 1.1 Final Epoch (`latest/ep74`) Small-Organ Overview & Global HC Error Split')
        lines.append('| Arm | mDice(Std) | mDice(Pres) | Sm-mDice | Sm-Recall | Sm-Prec | Sm-VolRatio | Sm HC→BG | Sm HC→OtherFG | Bnd HC→BG | Int HC→BG | HC-FN Share |')
        lines.append('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
        for arm, data in flare_val.items():
            e_last = str(data['epochs'][-1])
            s = data['per_epoch'][e_last]
            lines.append(
                f"| `{arm}` | {_fmt(s['mdice_std'])} | {_fmt(s['mdice_presence_aware'])} | "
                f"{_fmt(s['small_mdice_std'])} | {_fmt(s['small_mean_recall'], True)} | "
                f"{_fmt(s['small_mean_precision'], True)} | {_fmt(s['small_mean_vol_ratio'])} | "
                f"**{_fmt(s['small_mean_hc_bg_erosion'], True)}** | {_fmt(s['small_mean_hc_ofg_erosion'], True)} | "
                f"{_fmt(s['small_mean_boundary_hc_bg'], True)} | {_fmt(s['small_mean_interior_hc_bg'], True)} | "
                f"{_fmt(s['hc_fn_share_of_all_hc_errors'], True)} |"
            )
        lines.append('')

        lines.append('### 1.2 Cross-Epoch Voxel-Level Active Erosion, Blind-Spot Rescue & Absorbing Lock-in (Small Organs, `val`)')
        lines.append('| Arm | Epochs | Corr@t0 | Corr@end | ActErode→HC_BG | ActErode→HC_FG | ActBG IntShare | Rescue(Wrong@t0) | Rescue(HC_BG@t0) | Lock-in BG(NeverRec) | Lock-in BG(End) | Lock-in FG(NeverRec) |')
        lines.append('|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
        for arm, data in flare_val.items():
            tr = (data.get('trajectory') or {}).get('small_organs', {})
            if not tr:
                continue
            lines.append(
                f"| `{arm}` | `{data['epochs'][0]}→{data['epochs'][-1]}` | "
                f"{_fmt(tr['correct_t0_rate'], True)} | {_fmt(tr['correct_tend_rate'], True)} | "
                f"**{_fmt(tr['active_erosion_to_hc_bg_rate'], True)}** | {_fmt(tr['active_erosion_to_hc_fg_rate'], True)} | "
                f"{_fmt(tr['active_erosion_bg_interior_share'], True)} | "
                f"{_fmt(tr['blindspot_rescue_rate'], True)} | {_fmt(tr['rescue_from_hc_bg_t0_rate'], True)} | "
                f"**{_fmt(tr['lockin_hc_bg_never_recover'], True)}** | {_fmt(tr['lockin_hc_bg_still_hc_bg_end'], True)} | "
                f"{_fmt(tr['lockin_hc_fg_never_recover'], True)} |"
            )
        lines.append('')

        lines.append('### 1.3 Spotlight Small Organs (`Gallbladder`, `RAG`, `LAG`, `Duodenum`, `Pancreas`, `Esophagus`) at Final Epoch (`val`)')
        for organ in ('Gallbladder', 'RAG', 'LAG', 'Duodenum', 'Pancreas', 'Esophagus'):
            # match actual class name case-insensitively or by substring
            first_arm = next(iter(flare_val.values()))
            ep_k = str(first_arm['epochs'][-1])
            matched = None
            for k in first_arm['per_epoch'][ep_k]['per_class'].keys():
                if organ.lower() in k.lower() or k.lower() in organ.lower():
                    matched = k
                    break
            if matched is None:
                continue
            lines.append(f'#### `{matched}`')
            lines.append('| Arm | Dice(Std) | Dice(Pres) | AbsentFP | Recall | Prec | VolRatio | HC→BG | HC→OtherFG (Top Absorber) | Mean `p(gt)` | Margin `z_c-z_0` | Lock-in BG | ActErode→BG |')
            lines.append('|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|')
            for arm, data in flare_val.items():
                e_last = str(data['epochs'][-1])
                c = data['per_epoch'][e_last]['per_class'][matched]
                ctr = ((data.get('trajectory') or {}).get('per_class') or {}).get(matched, {})
                lines.append(
                    f"| `{arm}` | {_fmt(c['dice_std'])} | {_fmt(c['dice_presence_aware'])} | "
                    f"{c['absent_fp_cases']}/{c['absent_gt_cases']} | "
                    f"{_fmt(c['recall'], True)} | {_fmt(c['precision'], True)} | {_fmt(c['vol_ratio'])} | "
                    f"**{_fmt(c['hc_bg_erosion_rate'], True)}** | "
                    f"{_fmt(c['hc_other_fg_erosion_rate'], True)} (`{c['top_fg_absorber']}` {_fmt(c['top_fg_absorber_rate'], True)}) | "
                    f"{_fmt(c['mean_p_gt'])} | {c['mean_logit_margin_bg']:+.2f} | "
                    f"{_fmt(ctr.get('lockin_hc_bg_never_recover', float('nan')), True)} | "
                    f"{_fmt(ctr.get('active_erosion_to_hc_bg_rate', float('nan')), True)} |"
                )
            lines.append('')

    # ---------------- FLARE10 HIDDEN-GT UNLABELED POOL ----------------
    flare_hid = all_results.get('flare_hidden_u', {})
    if flare_hid:
        lines.append('## 2. Direct Causal Evidence on Training Unlabeled Pool (`train_l_hidden`, `n=10` exact cases of `gt_teacher`/`gt_oracle`)')
        lines.append('| Arm | Epochs | Sm-mDice(end) | Sm HC→BG(end) | Sm HC→FG(end) | ActErode→HC_BG | Rescue(Wrong@t0) | Rescue(HC_BG@t0) | **Lock-in BG(NeverRec)** | Lock-in BG(End) | Lock-in FG(NeverRec) |')
        lines.append('|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
        for arm, data in flare_hid.items():
            e_last = str(data['epochs'][-1])
            s = data['per_epoch'][e_last]
            tr = (data.get('trajectory') or {}).get('small_organs', {})
            lines.append(
                f"| `{arm}` | `{data['epochs'][0]}→{data['epochs'][-1]}` | "
                f"{_fmt(s['small_mdice_std'])} | {_fmt(s['small_mean_hc_bg_erosion'], True)} | "
                f"{_fmt(s['small_mean_hc_ofg_erosion'], True)} | "
                f"{_fmt(tr.get('active_erosion_to_hc_bg_rate', float('nan')), True)} | "
                f"{_fmt(tr.get('blindspot_rescue_rate', float('nan')), True)} | "
                f"{_fmt(tr.get('rescue_from_hc_bg_t0_rate', float('nan')), True)} | "
                f"**{_fmt(tr.get('lockin_hc_bg_never_recover', float('nan')), True)}** | "
                f"{_fmt(tr.get('lockin_hc_bg_still_hc_bg_end', float('nan')), True)} | "
                f"{_fmt(tr.get('lockin_hc_fg_never_recover', float('nan')), True)} |"
            )
        lines.append('')

    # ---------------- REPRESENTATION VS CLASSIFIER PROBE ----------------
    if flare_val:
        lines.append('## 3. Representation Erosion vs. Classifier-Bias Erosion (FLARE10 `up_concat1` Frozen Features, Early vs Final)')
        lines.append('| Arm | Epoch | Orig Sm-Rec | Proto Sm-Rec | LinProbe Sm-Rec (Dice) | Eroded→ProtoTrue | Eroded→ProtoBG | Eroded→LinTrue | Eroded→LinBG | Eroded cos(gt/bg) | Head `b0-bc` |')
        lines.append('|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|')
        for arm, data in flare_val.items():
            for ep_s, rp in data.get('rep_probes', {}).items():
                lines.append(
                    f"| `{arm}` | {ep_s} | {_fmt(rp['small_mean_orig_recall'], True)} | "
                    f"{_fmt(rp['small_mean_proto_recall'], True)} | "
                    f"{_fmt(rp['small_mean_linear_recall'], True)} ({_fmt(rp['small_mean_linear_dice'])}) | "
                    f"**{_fmt(rp['small_eroded_proto_recover_true'], True)}** | "
                    f"{_fmt(rp['small_eroded_proto_collapse_bg'], True)} | "
                    f"**{_fmt(rp['small_eroded_linear_recover_true'], True)}** | "
                    f"{_fmt(rp['small_eroded_linear_stay_bg'], True)} | "
                    f"{rp['small_eroded_cos_true_proto']:+.2f} / {rp['small_eroded_cos_bg_proto']:+.2f} | "
                    f"{rp['small_mean_head_b0_minus_bc']:+.2f} |"
                )
        lines.append('')

    # ---------------- AMOS240 MOTIVATION6 U_ONLY ----------------
    amos_val = all_results.get('amos_val', {})
    if amos_val:
        lines.append('## 4. AMOS240 `Motivation6 u_only` Pure Self-Training Limit (`n=30` val volumes)')
        lines.append('')
        lines.append('### 4.1 Pre-Switch Anchor vs Final (`ep149`) Erosion & Voxel State Transitions (Small Organs)')
        lines.append('| Arm | Epoch | mDice(Std) | Sm-mDice | Sm-Recall | Sm-VolRatio | Sm HC→BG | Sm HC→OtherFG | Pred BG% | HC-FN Share | ActErode→HC_BG | Eroded LinTrue | Eroded ProtoBG |')
        lines.append('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
        for arm, data in amos_val.items():
            tr_sm = (data.get('trajectory') or {}).get('small_organs', {})
            for idx, ep in enumerate(data['epochs']):
                ep_s = str(ep)
                s = data['per_epoch'][ep_s]
                rp = data.get('rep_probes', {}).get(ep_s, {})
                act_s = _fmt(tr_sm.get('active_erosion_to_hc_bg_rate', float('nan')), True) if idx == len(data['epochs']) - 1 else '—'
                lines.append(
                    f"| `{arm}` | {ep} | {_fmt(s['mdice_std'])} | {_fmt(s['small_mdice_std'])} | "
                    f"{_fmt(s['small_mean_recall'], True)} | {_fmt(s['small_mean_vol_ratio'])} | "
                    f"**{_fmt(s['small_mean_hc_bg_erosion'], True)}** | {_fmt(s['small_mean_hc_ofg_erosion'], True)} | "
                    f"{_fmt(s['pred_bg_frac'], True)} | {_fmt(s['hc_fn_share_of_all_hc_errors'], True)} | "
                    f"{act_s} | {_fmt(rp.get('small_eroded_linear_recover_true', float('nan')), True)} | "
                    f"{_fmt(rp.get('small_eroded_proto_collapse_bg', float('nan')), True)} |"
                )
        lines.append('')
        # Per-class AMOS breakdown at final epoch for u_only_sw0p6 & u_only_sw0p8
        for arm_show in ('u_only_sw0p4', 'u_only_sw0p6', 'u_only_sw0p8'):
            if arm_show not in amos_val:
                continue
            data = amos_val[arm_show]
            e0, e1 = str(data['epochs'][0]), str(data['epochs'][-1])
            lines.append(f'### 4.2 Per-Organ Erosion Breakdown (`{arm_show}`, ep{e0} → ep{e1})')
            lines.append('| Organ | Small | Dice(e0→e1) | Recall(e0→e1) | VolRatio(e1) | HC→BG(e0→e1) | HC→OtherFG(e1) | ActErode→BG | Eroded ProtoBG(e1) | Eroded LinTrue(e1) |')
            lines.append('|---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|')
            pe0 = data['per_epoch'][e0]['per_class']
            pe1 = data['per_epoch'][e1]['per_class']
            tr_pc = (data.get('trajectory') or {}).get('per_class', {})
            rp1 = (data.get('rep_probes') or {}).get(e1, {}).get('per_class', {})
            for cname, c1 in pe1.items():
                c0 = pe0[cname]
                tc = tr_pc.get(cname, {})
                rc = rp1.get(cname, {})
                lines.append(
                    f"| `{cname}` | {'Y' if c1['is_small'] else ''} | "
                    f"{_fmt(c0['dice_std'])}→{_fmt(c1['dice_std'])} | "
                    f"{_fmt(c0['recall'], True)}→{_fmt(c1['recall'], True)} | "
                    f"{_fmt(c1['vol_ratio'])} | "
                    f"{_fmt(c0['hc_bg_erosion_rate'], True)}→**{_fmt(c1['hc_bg_erosion_rate'], True)}** | "
                    f"{_fmt(c1['hc_other_fg_erosion_rate'], True)} (`{c1['top_fg_absorber']}`) | "
                    f"{_fmt(tc.get('active_erosion_to_hc_bg_rate', float('nan')), True)} | "
                    f"{_fmt(rc.get('eroded_proto_collapse_bg', float('nan')), True)} | "
                    f"{_fmt(rc.get('eroded_linear_recover_true', float('nan')), True)} |"
                )
            lines.append('')

    with open(out_md, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')


def write_trajectory_csv(all_results: Dict, out_csv: str) -> None:
    fieldnames = [
        'suite', 'arm', 'epoch', 'class_id', 'class_name', 'is_small',
        'dice_std', 'dice_presence_aware', 'absent_gt_cases', 'absent_fp_cases',
        'gt_voxels', 'pred_voxels', 'vol_ratio', 'precision', 'recall',
        'hc_correct_rate', 'lowconf_rate', 'hc_bg_erosion_rate', 'hc_other_fg_erosion_rate',
        'top_fg_absorber', 'top_fg_absorber_rate',
        'boundary_hc_bg_rate', 'interior_hc_bg_rate', 'mean_p_gt', 'mean_logit_margin_bg',
    ]
    with open(out_csv, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for suite_key in ('flare_val', 'flare_hidden_u', 'amos_val'):
            suite_dict = all_results.get(suite_key, {})
            for arm, data in suite_dict.items():
                for ep in data['epochs']:
                    pe = data['per_epoch'][str(ep)]['per_class']
                    for cname, cdict in pe.items():
                        row = {'suite': suite_key, 'arm': arm, 'epoch': ep, 'class_name': cname}
                        for k in fieldnames:
                            if k not in row:
                                row[k] = cdict.get(k, '')
                        w.writerow(row)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f'Running Foreground Knowledge Erosion Probe on {device} (suite={args.suite})', flush=True)

    all_results: Dict = {
        'meta': {
            'device': str(device),
            'weights': args.weights,
            'conf_thresh': args.conf_thresh,
            'patch_batch_size': args.patch_batch_size,
            'seed': args.seed,
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
        },
        'flare_val': {},
        'flare_hidden_u': {},
        'amos_val': {},
    }

    # =========================================================================
    # SUITE 1: FLARE10 s1026 (val + exact hidden-GT unlabeled training pool)
    # =========================================================================
    if args.suite in ('all', 'flare'):
        flare_cfg = yaml.safe_load(open(os.path.join(project_root, DATASET_CONFIGS['FLARE10']['config']), 'r'))
        flare_base = DATASET_CONFIGS['FLARE10']['base_dir']
        flare_nclass = int(flare_cfg['nclass'])
        flare_patch = flare_cfg['val_patch_size']
        flare_names = CLASSES[flare_cfg['dataset']]
        target_eps = [int(x.strip()) for x in args.flare_target_epochs.split(',') if x.strip()]

        train_l_all = read_split_txt(flare_base, 'train_l')
        train_l_ids = train_l_all[:10]
        hidden_u_ids = train_l_all[10:]  # Exact 10 cases of u_names_from=train_l_hidden
        val_ids = read_split_txt(flare_base, 'val')

        print(f'[FLARE10] Loading train_l({len(train_l_ids)}), hidden_u({len(hidden_u_ids)}), val({len(val_ids)})...', flush=True)
        flare_train_l_vols = load_h5_volumes(flare_base, train_l_ids, 'labeled_h5')
        flare_hidden_vols = load_h5_volumes(flare_base, hidden_u_ids, 'labeled_h5')
        flare_val_vols = load_h5_volumes(flare_base, val_ids, 'labeled_h5')

        flare_val_bnds = compute_foreground_boundary_zones(flare_val_vols)
        flare_hid_bnds = compute_foreground_boundary_zones(flare_hidden_vols)
        val_gt_fg, val_bnd_fg = extract_gt_fg_meta(flare_val_vols, flare_val_bnds)
        hid_gt_fg, hid_bnd_fg = extract_gt_fg_meta(flare_hidden_vols, flare_hid_bnds)

        flare_arms = [x.strip() for x in args.flare_arms.split(',') if x.strip()]
        hidden_arm_set = set(x.strip() for x in args.flare_hidden_arms.split(',') if x.strip())

        print(f'[FLARE10] Probing {len(flare_arms)} arms on val (n={len(flare_val_vols)})...', flush=True)
        for arm in flare_arms:
            arm_dir = os.path.join(args.flare_root, f'thresh0.95_ug_FLARE10_s1026_{arm}')
            ckpts = discover_arm_checkpoints(arm_dir, target_eps, final_epoch_hint=74)
            if not ckpts:
                print(f'  [WARN] No checkpoints for {arm} at {arm_dir}', flush=True)
                continue
            all_results['flare_val'][arm] = run_arm_trajectory(
                arm_name=f'flare_val/{arm}',
                ckpts=ckpts,
                volumes=flare_val_vols,
                boundaries=flare_val_bnds,
                gt_fg_labels=val_gt_fg,
                gt_fg_is_boundary=val_bnd_fg,
                nclass=flare_nclass,
                class_names=flare_names,
                small_class_ids=FLARE_SMALL_IDS,
                patch_size=flare_patch,
                device=device,
                weights_key=args.weights,
                conf_thresh=args.conf_thresh,
                patch_batch_size=args.patch_batch_size,
                train_l_vols_for_rep=flare_train_l_vols,
            )

            if arm in hidden_arm_set:
                all_results['flare_hidden_u'][arm] = run_arm_trajectory(
                    arm_name=f'flare_hidden_u/{arm}',
                    ckpts=ckpts,
                    volumes=flare_hidden_vols,
                    boundaries=flare_hid_bnds,
                    gt_fg_labels=hid_gt_fg,
                    gt_fg_is_boundary=hid_bnd_fg,
                    nclass=flare_nclass,
                    class_names=flare_names,
                    small_class_ids=FLARE_SMALL_IDS,
                    patch_size=flare_patch,
                    device=device,
                    weights_key=args.weights,
                    conf_thresh=args.conf_thresh,
                    patch_batch_size=args.patch_batch_size,
                    train_l_vols_for_rep=None,
                )

        del flare_train_l_vols, flare_hidden_vols, flare_val_vols, flare_val_bnds, flare_hid_bnds
        gc.collect()

    # =========================================================================
    # SUITE 2: AMOS240 Motivation6 u_only (pure self-training erosion limit)
    # =========================================================================
    if args.suite in ('all', 'amos'):
        amos_cfg = yaml.safe_load(open(os.path.join(project_root, DATASET_CONFIGS['AMOS240']['config']), 'r'))
        amos_base = DATASET_CONFIGS['AMOS240']['base_dir']
        amos_nclass = int(amos_cfg['nclass'])
        amos_patch = amos_cfg['val_patch_size']
        amos_names = CLASSES[amos_cfg['dataset']]

        amos_train_l_ids = read_split_txt(amos_base, 'train_l')[:args.amos_train_l_cases]
        amos_val_ids = read_split_txt(amos_base, 'val')

        print(f'[AMOS240] Loading train_l_sub({len(amos_train_l_ids)}), val({len(amos_val_ids)})...', flush=True)
        amos_train_l_vols = load_h5_volumes(amos_base, amos_train_l_ids, 'labeled_h5')
        amos_val_vols = load_h5_volumes(amos_base, amos_val_ids, 'labeled_h5')
        amos_val_bnds = compute_foreground_boundary_zones(amos_val_vols)
        amos_gt_fg, amos_bnd_fg = extract_gt_fg_meta(amos_val_vols, amos_val_bnds)

        amos_dir_map = {}
        if os.path.isdir(args.amos_root):
            for d in os.listdir(args.amos_root):
                if os.path.isdir(os.path.join(args.amos_root, d)):
                    amos_dir_map[d] = os.path.join(args.amos_root, d)

        requested_amos = [x.strip() for x in args.amos_arms.split(',') if x.strip()]
        for key in requested_amos:
            # Match folder like thresh0.95_u_only_sw0p4_Mot6_UOnly_0.4
            matched_dir = None
            for dname, dpath in sorted(amos_dir_map.items()):
                if f'_{key}_' in dname or dname.endswith(key):
                    matched_dir = dpath
                    break
            if matched_dir is None:
                print(f'  [WARN] AMOS Motivation6 arm not found: {key}', flush=True)
                continue
            ckpts = discover_motivation6_endpoints(matched_dir)
            if not ckpts:
                print(f'  [WARN] No checkpoints in {matched_dir}', flush=True)
                continue
            all_results['amos_val'][key] = run_arm_trajectory(
                arm_name=f'amos_val/{key}',
                ckpts=ckpts,
                volumes=amos_val_vols,
                boundaries=amos_val_bnds,
                gt_fg_labels=amos_gt_fg,
                gt_fg_is_boundary=amos_bnd_fg,
                nclass=amos_nclass,
                class_names=amos_names,
                small_class_ids=AMOS_SMALL_IDS,
                patch_size=amos_patch,
                device=device,
                weights_key=args.weights,
                conf_thresh=args.conf_thresh,
                patch_batch_size=args.patch_batch_size,
                train_l_vols_for_rep=amos_train_l_vols,
            )

    # Save JSON, CSV, and Markdown Report
    json_path = os.path.join(args.out_dir, 'erosion_summary.json')
    csv_path = os.path.join(args.out_dir, 'erosion_trajectory.csv')
    md_path = os.path.join(args.out_dir, 'EROSION_REPORT.md')

    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    write_trajectory_csv(all_results, csv_path)
    write_markdown_report(all_results, md_path)

    print(f'\n[OK] Saved:\n  {json_path}\n  {csv_path}\n  {md_path}', flush=True)


if __name__ == '__main__':
    main()
