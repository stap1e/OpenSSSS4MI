# -*- coding: utf-8 -*-
"""Generate publication-grade cross-epoch Foreground Knowledge Erosion time-lapse figures.

Produces:
  1. fig1_flare_gallbladder_timelapse.png:
       5 arms (lu0_nofwd, pool10, gt_oracle, lu1.0, lu8) x 5 epochs (10..74)
       on the most illustrative FLARE10 val Gallbladder case (zoomed ROI overlay
       showing TP, HC->BG swallowing, HC->OtherFG swap, low-conf miss, and FP bloat).
  2. fig2_flare_adrenal_duod_timelapse.png:
       Two-block time-lapse for the most illustrative Adrenal (RAG/LAG) case AND
       Duodenum case comparing lu0_nofwd / pool10 / gt_oracle / lu1.0 / lu8.
  3. fig3_erosion_mechanisms_summary.png:
       4-panel quantitative summary figure directly from erosion_summary.json
       covering FLARE10 pool scaling, Gallbladder bidirectional failure,
       representation separability (linDice) + head norm drift, and AMOS u_only
       two-stage cascade.

Usage:
    python invest/plot_erosion_timelapse.py --device cuda:2 \
        --flare_json results/foreground_erosion/flare/erosion_summary.json \
        --amos_json results/foreground_erosion/amos/erosion_summary.json \
        --out_dir results/foreground_erosion/figures
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use('Agg')
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(_SCRIPT_DIR, '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)
if _SCRIPT_DIR not in sys.path:
    sys.path.append(_SCRIPT_DIR)

from probe_foreground_erosion import (
    discover_arm_checkpoints,
    load_h5_volumes,
    load_unet_from_ckpt,
    read_split_txt,
    set_seed,
    sliding_window_infer_compact,
)
from utils.classes import CLASSES
from utils.datasets import DATASET_CONFIGS


ARMS_SHOW = ['lu0_nofwd', 'pool10', 'gt_oracle', 'lu1.0', 'lu8']
ARM_LABELS = {
    'lu0_nofwd': 'SupOnly\n(lu=0)',
    'pool10': 'Pool10\n(10 U cases)',
    'gt_oracle': 'GT-Oracle\n(10 GT cases)',
    'lu1.0': 'Full2000\n(lu=1.0)',
    'lu8': 'Overweight\n(lu=8.0)',
}

# RGB overlay palette (high contrast on grayscale CT)
COLOR_TP = np.array([0.10, 0.85, 0.35], dtype=np.float32)       # Green: True Positive
COLOR_HC_BG = np.array([0.95, 0.15, 0.15], dtype=np.float32)    # Red: HC->BG Swallowing
COLOR_HC_FG = np.array([1.00, 0.58, 0.05], dtype=np.float32)    # Orange: HC->OtherFG Swap
COLOR_LC_MISS = np.array([0.98, 0.90, 0.15], dtype=np.float32)  # Yellow: Low-conf Miss
COLOR_FP = np.array([0.88, 0.18, 0.88], dtype=np.float32)       # Magenta: False Positive Bloat


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description='Render cross-epoch foreground erosion time-lapse figures')
    p.add_argument('--device', type=str, default='cuda:2')
    p.add_argument(
        '--flare_root',
        type=str,
        default=os.path.join(os.environ.get("OPENSSSS_CKPT") or os.path.abspath("checkpoints"), 'TM_Mechanism_V2/train_u_gain/Ep75bs4_flare22_seed1026_label10'),
    )
    p.add_argument('--flare_json', type=str, default='results/foreground_erosion/flare/erosion_summary.json')
    p.add_argument('--amos_json', type=str, default='results/foreground_erosion/amos/erosion_summary.json')
    p.add_argument('--target_epochs', type=str, default='10,20,34,48,74')
    p.add_argument('--conf_thresh', type=float, default=0.95)
    p.add_argument('--patch_batch_size', type=int, default=4)
    p.add_argument('--out_dir', type=str, default='results/foreground_erosion/figures')
    p.add_argument('--dpi', type=int, default=200)
    return p.parse_args()


@torch.inference_mode()
def infer_pred_conf(
    model: torch.nn.Module,
    img_cpu: torch.Tensor,
    mask_cpu: torch.Tensor,
    nclass: int,
    patch_size: Sequence[int],
    device: torch.device,
    patch_batch_size: int = 4,
) -> Tuple[np.ndarray, np.ndarray]:
    prob_vol, _, _, _ = sliding_window_infer_compact(
        model,
        img_cpu=img_cpu,
        mask_cpu=mask_cpu,
        nclass=nclass,
        patch_size=patch_size,
        device=device,
        patch_batch_size=patch_batch_size,
        rep_context=None,
    )
    orig_d = mask_cpu.shape[0]
    z_chunk = orig_d if prob_vol.device == device else 32
    preds, confs = [], []
    for z0 in range(0, orig_d, z_chunk):
        z1 = min(z0 + z_chunk, orig_d)
        p_sl = prob_vol[:, z0:z1].to(device, non_blocking=True)
        c_sl, pr_sl = p_sl.max(dim=0)
        preds.append(pr_sl.cpu().numpy().astype(np.uint8))
        confs.append(c_sl.float().cpu().numpy().astype(np.float16))
        del p_sl, c_sl, pr_sl
    del prob_vol
    return np.concatenate(preds, axis=0), np.concatenate(confs, axis=0)


def organ_case_metrics(pred: np.ndarray, conf: np.ndarray, gt: np.ndarray, cls_id: int, tau: float) -> Dict[str, float]:
    g = gt == cls_id
    p = pred == cls_id
    g_sum = int(g.sum())
    p_sum = int(p.sum())
    inter = int((g & p).sum())
    dice = (2.0 * inter) / max(g_sum + p_sum, 1) if g_sum > 0 else float('nan')
    rec = inter / max(g_sum, 1)
    prec = inter / max(p_sum, 1)
    hc_bg = int((g & (pred == 0) & (conf >= tau)).sum()) / max(g_sum, 1)
    hc_fg = int((g & (pred > 0) & (pred != cls_id) & (conf >= tau)).sum()) / max(g_sum, 1)
    return {
        'dice': dice,
        'rec': rec,
        'prec': prec,
        'hc_bg': hc_bg,
        'hc_fg': hc_fg,
        'gt_vox': g_sum,
        'pred_vox': p_sum,
    }


def select_best_slice_and_bbox(
    gt: np.ndarray,
    preds_by_arm: List[np.ndarray],
    cls_id: int,
    margin: int = 34,
) -> Tuple[int, Tuple[int, int, int, int]]:
    """Choose axial slice with rich GT + error contrast, and square ROI crop."""
    g = gt == cls_id
    gt_per_z = g.sum(axis=(1, 2))
    valid_z = np.flatnonzero(gt_per_z > 0)
    if valid_z.size == 0:
        return gt.shape[0] // 2, (0, gt.shape[1], 0, gt.shape[2])

    # Score slices by GT area + cross-arm disagreement/error area on this class
    best_z = int(valid_z[np.argmax(gt_per_z[valid_z])])
    best_score = -1.0
    max_gt = float(gt_per_z.max())
    for z in valid_z:
        if gt_per_z[z] < 0.35 * max_gt:
            continue
        gz = g[z]
        err_union = np.zeros_like(gz, dtype=bool)
        for pr in preds_by_arm:
            pz = pr[z] == cls_id
            err_union |= (pz ^ gz)
        score = float(gt_per_z[z]) * 0.5 + float(err_union.sum())
        if score > best_score:
            best_score = score
            best_z = int(z)

    # Build bounding box around GT union FP across arms on best_z
    union_mask = g[best_z].copy()
    for pr in preds_by_arm:
        union_mask |= (pr[best_z] == cls_id)
    ys, xs = np.nonzero(union_mask)
    h, w = gt.shape[1], gt.shape[2]
    cy = int((ys.min() + ys.max()) // 2)
    cx = int((xs.min() + xs.max()) // 2)
    half = max(int((ys.max() - ys.min()) // 2), int((xs.max() - xs.min()) // 2), 24) + margin
    half = min(half, min(h, w) // 2)
    y0 = max(0, min(cy - half, h - 2 * half))
    x0 = max(0, min(cx - half, w - 2 * half))
    y1 = min(h, y0 + 2 * half)
    x1 = min(w, x0 + 2 * half)
    return best_z, (y0, y1, x0, x1)


def render_overlay_tile(
    ct_2d: np.ndarray,
    gt_2d: np.ndarray,
    pred_2d: np.ndarray,
    conf_2d: np.ndarray,
    cls_id: int,
    tau: float,
    alpha: float = 0.58,
) -> np.ndarray:
    """Blend CT grayscale with 5-color semantic erosion overlay."""
    lo, hi = np.percentile(ct_2d, [2, 98])
    norm = np.clip((ct_2d - lo) / max(hi - lo, 1e-5), 0.0, 1.0)
    rgb = np.stack([norm, norm, norm], axis=-1).astype(np.float32)

    g = gt_2d == cls_id
    p = pred_2d == cls_id
    hc = conf_2d >= tau

    m_tp = g & p
    m_hc_bg = g & (pred_2d == 0) & hc
    m_hc_fg = g & (pred_2d > 0) & (pred_2d != cls_id) & hc
    m_lc = g & (~p) & (~hc)
    m_fp = (~g) & p

    for mask, col in (
        (m_fp, COLOR_FP),
        (m_tp, COLOR_TP),
        (m_lc, COLOR_LC_MISS),
        (m_hc_fg, COLOR_HC_FG),
        (m_hc_bg, COLOR_HC_BG),
    ):
        if mask.any():
            rgb[mask] = (1.0 - alpha) * rgb[mask] + alpha * col
    return np.clip(rgb, 0.0, 1.0)


def plot_single_organ_timelapse(
    title: str,
    case_id: str,
    organ_name: str,
    cls_id: int,
    ct_vol: np.ndarray,
    gt_vol: np.ndarray,
    arm_epoch_preds: Dict[str, List[Tuple[int, np.ndarray, np.ndarray]]],
    tau: float,
    out_path: str,
    dpi: int = 200,
) -> None:
    final_preds = [arm_epoch_preds[a][-1][1] for a in ARMS_SHOW if a in arm_epoch_preds]
    best_z, (y0, y1, x0, x1) = select_best_slice_and_bbox(gt_vol, final_preds, cls_id, margin=30)

    n_rows = len(ARMS_SHOW)
    n_cols = max(len(arm_epoch_preds[a]) for a in ARMS_SHOW)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.0 * n_cols + 1.2, 2.85 * n_rows + 1.1))
    if n_rows == 1:
        axes = axes[None, :]

    ct_sl = ct_vol[best_z, y0:y1, x0:x1]
    gt_sl = gt_vol[best_z, y0:y1, x0:x1]

    for r, arm in enumerate(ARMS_SHOW):
        seq = arm_epoch_preds[arm]
        for c_idx in range(n_cols):
            ax = axes[r, c_idx]
            if c_idx >= len(seq):
                ax.axis('off')
                continue
            ep, pred_v, conf_v = seq[c_idx]
            m = organ_case_metrics(pred_v, conf_v, gt_vol, cls_id, tau)
            tile = render_overlay_tile(
                ct_sl, gt_sl,
                pred_v[best_z, y0:y1, x0:x1],
                conf_v[best_z, y0:y1, x0:x1],
                cls_id=cls_id, tau=tau,
            )
            ax.imshow(tile, interpolation='nearest')
            # Draw crisp dashed GT contour
            if (gt_sl == cls_id).any():
                ax.contour((gt_sl == cls_id).astype(np.float32), levels=[0.5],
                           colors='white', linewidths=0.9, linestyles='--')
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(f'Epoch {ep}', fontsize=11, fontweight='bold', pad=6)
            if c_idx == 0:
                ax.set_ylabel(ARM_LABELS.get(arm, arm), fontsize=10, fontweight='bold', rotation=0,
                              labelpad=46, va='center')

            # Compact metrics badge in top-left & bottom-left
            badge = f"D={m['dice']:.2f} R={m['rec']*100:.0f}% P={m['prec']*100:.0f}%"
            ax.text(
                0.03, 0.96, badge,
                transform=ax.transAxes, fontsize=7.8, color='white', fontweight='bold',
                va='top', ha='left',
                bbox=dict(boxstyle='round,pad=0.2', facecolor='black', alpha=0.68, edgecolor='none'),
            )
            badge2 = f"BG:{m['hc_bg']*100:.0f}% FG:{m['hc_fg']*100:.0f}%"
            ax.text(
                0.03, 0.04, badge2,
                transform=ax.transAxes, fontsize=7.5, color='#FFE6E6',
                va='bottom', ha='left',
                bbox=dict(boxstyle='round,pad=0.18', facecolor='#550000', alpha=0.65, edgecolor='none'),
            )

    legend_handles = [
        mpatches.Patch(color=COLOR_TP, label='True Positive (TP)'),
        mpatches.Patch(color=COLOR_HC_BG, label='HC→BG Swallowing (conf≥0.95)'),
        mpatches.Patch(color=COLOR_HC_FG, label='HC→OtherFG Swap (conf≥0.95)'),
        mpatches.Patch(color=COLOR_LC_MISS, label='Low-Conf Miss (conf<0.95)'),
        mpatches.Patch(color=COLOR_FP, label='False Positive Bloat (FP)'),
        mpatches.Patch(facecolor='none', edgecolor='white', linestyle='--', label='GT Contour (dashed)'),
    ]
    fig.legend(
        handles=legend_handles,
        loc='lower center',
        ncol=3,
        frameon=True,
        facecolor='#1e1e1e',
        labelcolor='white',
        fontsize=9.2,
        bbox_to_anchor=(0.5, 0.005),
    )
    fig.suptitle(
        f'{title} — Case {case_id} ({organ_name}, axial slice z={best_z})',
        fontsize=13, fontweight='bold', y=0.992,
    )
    plt.tight_layout(rect=[0.04, 0.065, 1.0, 0.97])
    plt.savefig(out_path, dpi=dpi)
    plt.close(fig)
    print(f'[saved] {out_path}', flush=True)


def plot_quantitative_summary_figure(
    flare_json_path: str,
    amos_json_path: str,
    out_path: str,
    dpi: int = 200,
) -> None:
    fl = json.load(open(flare_json_path, 'r', encoding='utf-8'))
    am = json.load(open(amos_json_path, 'r', encoding='utf-8'))
    fv = fl['flare_val']
    av = am['amos_val']

    order = ['lu0_nofwd', 'pool10', 'gt_teacher', 'pool50', 'pool200', 'lu1.0', 'gt_oracle', 'lu8']
    order = [a for a in order if a in fv]
    short = {
        'lu0_nofwd': 'SupOnly',
        'pool10': 'Pool10',
        'gt_teacher': 'GT-Tch\n(10U)',
        'pool50': 'Pool50',
        'pool200': 'Pool200',
        'lu1.0': 'Full2000\n(lu=1)',
        'gt_oracle': 'GT-Orc\n(10GT)',
        'lu8': 'Full2000\n(lu=8)',
    }
    x = np.arange(len(order))
    xlabels = [short[a] for a in order]

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.5))

    # --- Panel (a): Active Erosion vs Blind-Spot Rescue across Pool Scaling ---
    ax = axes[0, 0]
    act_erode = [fv[a]['trajectory']['small_organs']['active_erosion_to_hc_bg_rate'] * 100 for a in order]
    rescue = [fv[a]['trajectory']['small_organs']['blindspot_rescue_rate'] * 100 for a in order]
    ax2 = ax.twinx()
    b1 = ax.bar(x - 0.18, act_erode, width=0.35, color='#D9534F', alpha=0.88, label='Active Erosion → HC-BG (%)')
    b2 = ax2.bar(x + 0.18, rescue, width=0.35, color='#2E86AB', alpha=0.88, label='Blind-Spot Rescue (%)')
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, fontsize=8.5)
    ax.set_ylabel('Active Erosion: Corr@ep10 → HC-BG@ep74 (%)', color='#B52B27', fontweight='bold')
    ax2.set_ylabel('Blind-Spot Rescue: Wrong@ep10 → Corr@ep74 (%)', color='#1D5D7A', fontweight='bold')
    ax.set_title('(a) FLARE10 Small Organs: Finite Pool Erosion vs Large Pool Rescue', fontweight='bold')
    ax.grid(axis='y', alpha=0.25)
    ax.legend(handles=[b1, b2], loc='upper left', fontsize=8.5)

    # --- Panel (b): Gallbladder Bidirectional Failure (Recall vs Precision vs VolRatio) ---
    ax = axes[0, 1]
    gb_rec = [fv[a]['per_epoch'][str(fv[a]['epochs'][-1])]['per_class']['Gallbladder']['recall'] * 100 for a in order]
    gb_prec = [fv[a]['per_epoch'][str(fv[a]['epochs'][-1])]['per_class']['Gallbladder']['precision'] * 100 for a in order]
    gb_vol = [fv[a]['per_epoch'][str(fv[a]['epochs'][-1])]['per_class']['Gallbladder']['vol_ratio'] for a in order]
    ax2 = ax.twinx()
    ax.bar(x - 0.18, gb_rec, width=0.35, color='#3CB371', alpha=0.85, label='Recall (%)')
    ax.bar(x + 0.18, gb_prec, width=0.35, color='#E67E22', alpha=0.85, label='Precision (%)')
    l_vol = ax2.plot(x, gb_vol, 'ko-', linewidth=2.0, markersize=6, label='Pred/GT VolRatio')
    ax2.axhline(1.0, color='gray', linestyle='--', linewidth=1.0, alpha=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, fontsize=8.5)
    ax.set_ylabel('Recall / Precision (%)', fontweight='bold')
    ax2.set_ylabel('Pred / GT Volume Ratio', fontweight='bold')
    ax.set_ylim(0, 105)
    ax2.set_ylim(0, 2.6)
    ax.set_title('(b) Gallbladder Bidirectional Failure: Finite Pools Cause FP Bloat', fontweight='bold')
    ax.grid(axis='y', alpha=0.25)
    h1, lb1 = ax.get_legend_handles_labels()
    h2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, lb1 + lb2, loc='upper right', fontsize=8.3)

    # --- Panel (c): Frozen up_concat1 Linear Probe Dice & Head Weight Norm Drift ---
    ax = axes[1, 0]
    lin_d = [fv[a]['rep_probes'][str(fv[a]['epochs'][-1])]['small_mean_linear_dice'] for a in order]
    w0_n = [fv[a]['rep_probes'][str(fv[a]['epochs'][-1])]['head_w0_norm'] for a in order]
    sm_w = [fv[a]['rep_probes'][str(fv[a]['epochs'][-1])]['small_mean_head_w_norm'] for a in order]
    colors_c = ['#7F8C8D' if a == 'lu0_nofwd' else ('#C0392B' if lin_d[i] < lin_d[0] else '#27AE60') for i, a in enumerate(order)]
    ax.bar(x, lin_d, width=0.52, color=colors_c, alpha=0.88, label='Frozen up1 LinProbe Small-Organ Dice')
    ax.axhline(lin_d[0], color='#555555', linestyle='--', linewidth=1.2, label=f'SupOnly floor ({lin_d[0]:.3f})')
    ax2 = ax.twinx()
    ax2.plot(x, w0_n, 'rs--', linewidth=1.8, markersize=5, label='BG Head ||w_0||')
    ax2.plot(x, sm_w, 'b^:', linewidth=1.8, markersize=5, label='Small-Organ Mean ||w_c||')
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, fontsize=8.5)
    ax.set_ylabel('Linear Probe Global Small-Organ Dice', fontweight='bold')
    ax2.set_ylabel('Classifier Weight L2 Norm', fontweight='bold')
    ax.set_ylim(0.25, 0.62)
    ax2.set_ylim(10.0, 38.0)
    ax.set_title('(c) Representation Erosion: Pool10/GT-Tch/lu8 Drop Below SupOnly', fontweight='bold')
    ax.grid(axis='y', alpha=0.25)
    h1, lb1 = ax.get_legend_handles_labels()
    h2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, lb1 + lb2, loc='upper center', ncol=2, fontsize=7.8, framealpha=0.92)

    # --- Panel (d): AMOS240 Motivation6 u_only Two-Stage Cascade ---
    ax = axes[1, 1]
    am_arms = [a for a in ('u_only_sw0p4', 'u_only_sw0p6', 'u_only_sw0p8', 'l_only_sw0p4',
                           'clean_u_only_sw0p4', 'clean_u_only_sw0p6', 'clean_l_only_sw0p6', 'clean_fixmatch_cont') if a in av]
    if not am_arms:
        am_arms = list(av.keys())
    am_labels = {
        'u_only_sw0p4': 'u_only\nsw=0.4',
        'u_only_sw0p6': 'u_only\nsw=0.6',
        'u_only_sw0p8': 'u_only\nsw=0.8',
        'l_only_sw0p4': 'l_only\n(control)',
        'clean_u_only_sw0p4': 'Clean u_only\nsw=0.4',
        'clean_u_only_sw0p6': 'Clean u_only\nsw=0.6',
        'clean_l_only_sw0p6': 'Clean l_only\nsw=0.6',
        'clean_fixmatch_cont': 'Clean FixMatch\n(L+U λu=1.0)',
    }
    xa = np.arange(len(am_arms))
    hc_bg_end = [av[a]['per_epoch'][str(av[a]['epochs'][-1])]['small_mean_hc_bg_erosion'] * 100 for a in am_arms]
    sm_dice_end = [av[a]['per_epoch'][str(av[a]['epochs'][-1])]['small_mdice_std'] * 100 for a in am_arms]
    lin_end = [av[a]['rep_probes'][str(av[a]['epochs'][-1])]['small_mean_linear_dice'] * 100 for a in am_arms]
    ax.bar(xa - 0.25, hc_bg_end, width=0.24, color='#D9534F', alpha=0.9, label='Small HC→BG Swallowing (%)')
    ax.bar(xa, sm_dice_end, width=0.24, color='#2E86AB', alpha=0.9, label='Small-Organ mDice (×100)')
    ax.bar(xa + 0.25, lin_end, width=0.24, color='#8E44AD', alpha=0.9, label='LinProbe Small Dice (×100)')
    for i in range(len(am_arms)):
        ax.text(xa[i] - 0.25, hc_bg_end[i] + 1.5, f'{hc_bg_end[i]:.1f}%', ha='center', fontsize=8, fontweight='bold', color='#A93226')
        ax.text(xa[i], sm_dice_end[i] + 1.5, f'{sm_dice_end[i]:.1f}', ha='center', fontsize=8, color='#1B4F72')
        ax.text(xa[i] + 0.25, lin_end[i] + 1.5, f'{lin_end[i]:.1f}', ha='center', fontsize=8, color='#5B2C6F')
    ax.set_xticks(xa)
    ax.set_xticklabels([am_labels.get(a, a) for a in am_arms], fontsize=9.5)
    ax.set_ylabel('Percentage / Score (×100)', fontweight='bold')
    ax.set_ylim(0, 95)
    ax.set_title('(d) AMOS240 Pure Self-Training Limit: BG Swallowing & Rep Collapse', fontweight='bold')
    ax.grid(axis='y', alpha=0.25)
    ax.legend(loc='upper right', fontsize=8.3)

    fig.suptitle('Foreground Knowledge Erosion — Quantitative Mechanisms Summary (FLARE10 & AMOS240)',
                 fontsize=14, fontweight='bold', y=0.985)
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.965])
    plt.savefig(out_path, dpi=dpi)
    plt.close(fig)
    print(f'[saved] {out_path}', flush=True)


def main() -> None:
    args = parse_args()
    set_seed(2026)
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')

    # 1. Quantitative summary figure (instant, from existing JSONs)
    if os.path.isfile(args.flare_json) and os.path.isfile(args.amos_json):
        plot_quantitative_summary_figure(
            args.flare_json,
            args.amos_json,
            os.path.join(args.out_dir, 'fig3_erosion_mechanisms_summary.png'),
            dpi=args.dpi,
        )

    # 2. Load FLARE10 val volumes & discover checkpoints for the 5 key arms
    flare_cfg = yaml.safe_load(open(os.path.join(project_root, DATASET_CONFIGS['FLARE10']['config']), 'r'))
    flare_base = DATASET_CONFIGS['FLARE10']['base_dir']
    nclass = int(flare_cfg['nclass'])
    patch_size = flare_cfg['val_patch_size']
    class_names = CLASSES[flare_cfg['dataset']]
    target_eps = [int(x.strip()) for x in args.target_epochs.split(',') if x.strip()]

    val_ids = read_split_txt(flare_base, 'val')
    val_vols = load_h5_volumes(flare_base, val_ids, 'labeled_h5')

    arm_ckpts = {}
    for arm in ARMS_SHOW:
        arm_dir = os.path.join(args.flare_root, f'thresh0.95_ug_FLARE10_s1026_{arm}')
        arm_ckpts[arm] = discover_arm_checkpoints(arm_dir, target_eps, final_epoch_hint=74)

    # Step A: Score all 20 val cases at ep74 on pool10 vs lu1.0 vs gt_oracle to pick best cases!
    print('[Step A] Scanning ep74 on pool10, lu1.0, gt_oracle, lu8 to select highest-contrast cases...', flush=True)
    ep74_preds: Dict[str, List[Tuple[np.ndarray, np.ndarray]]] = {}
    for arm in ('pool10', 'gt_oracle', 'lu1.0', 'lu8'):
        m = load_unet_from_ckpt(arm_ckpts[arm][-1][1], nclass=nclass, device=device, weights_key='ema')
        ep74_preds[arm] = [
            infer_pred_conf(m, img, mask, nclass, patch_size, device, args.patch_batch_size)
            for (_, img, mask) in val_vols
        ]
        del m
        torch.cuda.empty_cache()

    # Select worst Gallbladder case (cls 9: huge lu1.0/gt_oracle - pool10 Dice gap, GT present!)
    gb_cls, rag_cls, lag_cls, duod_cls = 9, 7, 8, 12
    best_gb_idx, best_gb_gap = 0, -999.0
    best_adr_idx, best_adr_cls, best_adr_gap = 0, rag_cls, -999.0
    best_duod_idx, best_duod_gap = 0, -999.0

    for i, (cid, _, mask_t) in enumerate(val_vols):
        gt_np = mask_t.numpy()
        # Gallbladder
        if (gt_np == gb_cls).sum() > 200:
            m_p10 = organ_case_metrics(*ep74_preds['pool10'][i], gt_np, gb_cls, args.conf_thresh)
            m_lu1 = organ_case_metrics(*ep74_preds['lu1.0'][i], gt_np, gb_cls, args.conf_thresh)
            m_orc = organ_case_metrics(*ep74_preds['gt_oracle'][i], gt_np, gb_cls, args.conf_thresh)
            gap = 0.5 * (m_lu1['dice'] + m_orc['dice']) - m_p10['dice']
            if gap > best_gb_gap:
                best_gb_gap = gap
                best_gb_idx = i
        # Adrenal (RAG or LAG): biggest HC->BG swallowing gap on pool10/lu8 vs lu1.0/gt_oracle
        for a_cls in (rag_cls, lag_cls):
            if (gt_np == a_cls).sum() > 80:
                m_p10 = organ_case_metrics(*ep74_preds['pool10'][i], gt_np, a_cls, args.conf_thresh)
                m_lu8 = organ_case_metrics(*ep74_preds['lu8'][i], gt_np, a_cls, args.conf_thresh)
                m_lu1 = organ_case_metrics(*ep74_preds['lu1.0'][i], gt_np, a_cls, args.conf_thresh)
                gap = max(m_p10['hc_bg'], m_lu8['hc_bg']) - m_lu1['hc_bg'] + 0.5 * (m_lu1['dice'] - min(m_p10['dice'], m_lu8['dice']))
                if gap > best_adr_gap:
                    best_adr_gap = gap
                    best_adr_idx = i
                    best_adr_cls = a_cls
        # Duodenum: biggest HC->BG swallowing gap on lu8/pool10 vs lu1.0
        if (gt_np == duod_cls).sum() > 300:
            m_lu8 = organ_case_metrics(*ep74_preds['lu8'][i], gt_np, duod_cls, args.conf_thresh)
            m_lu1 = organ_case_metrics(*ep74_preds['lu1.0'][i], gt_np, duod_cls, args.conf_thresh)
            gap = (m_lu8['hc_bg'] - m_lu1['hc_bg']) + (m_lu1['dice'] - m_lu8['dice'])
            if gap > best_duod_gap:
                best_duod_gap = gap
                best_duod_idx = i

    del ep74_preds
    selected_indices = sorted(set([best_gb_idx, best_adr_idx, best_duod_idx]))
    print(
        f'[Selected cases] Gallbladder={val_vols[best_gb_idx][0]} (gap={best_gb_gap:+.3f}), '
        f'{class_names[best_adr_cls-1]}={val_vols[best_adr_idx][0]} (score={best_adr_gap:+.3f}), '
        f'Duodenum={val_vols[best_duod_idx][0]} (score={best_duod_gap:+.3f})',
        flush=True,
    )

    # Step B: Run all 5 epochs x 5 arms ONLY on the 2-3 selected cases (~20s total!)
    cached: Dict[int, Dict[str, List[Tuple[int, np.ndarray, np.ndarray]]]] = {
        idx: {arm: [] for arm in ARMS_SHOW} for idx in selected_indices
    }
    for arm in ARMS_SHOW:
        for ep, ckpt_path in arm_ckpts[arm]:
            m = load_unet_from_ckpt(ckpt_path, nclass=nclass, device=device, weights_key='ema')
            for idx in selected_indices:
                _, img_t, mask_t = val_vols[idx]
                pr, cf = infer_pred_conf(m, img_t, mask_t, nclass, patch_size, device, args.patch_batch_size)
                cached[idx][arm].append((ep, pr, cf))
            del m
            torch.cuda.empty_cache()
        print(f'  [cached 5 epochs] {arm}', flush=True)

    # Step C: Render Time-Lapse Figures!
    plot_single_organ_timelapse(
        title='Gallbladder Cross-Epoch Erosion Time-Lapse',
        case_id=val_vols[best_gb_idx][0],
        organ_name='Gallbladder',
        cls_id=gb_cls,
        ct_vol=val_vols[best_gb_idx][1].squeeze(0).numpy(),
        gt_vol=val_vols[best_gb_idx][2].numpy(),
        arm_epoch_preds=cached[best_gb_idx],
        tau=args.conf_thresh,
        out_path=os.path.join(args.out_dir, 'fig1_flare_gallbladder_timelapse.png'),
        dpi=args.dpi,
    )
    plot_single_organ_timelapse(
        title=f'{class_names[best_adr_cls-1]} (Adrenal) Cross-Epoch HC→BG Swallowing Time-Lapse',
        case_id=val_vols[best_adr_idx][0],
        organ_name=class_names[best_adr_cls - 1],
        cls_id=best_adr_cls,
        ct_vol=val_vols[best_adr_idx][1].squeeze(0).numpy(),
        gt_vol=val_vols[best_adr_idx][2].numpy(),
        arm_epoch_preds=cached[best_adr_idx],
        tau=args.conf_thresh,
        out_path=os.path.join(args.out_dir, 'fig2a_flare_adrenal_timelapse.png'),
        dpi=args.dpi,
    )
    plot_single_organ_timelapse(
        title='Duodenum Cross-Epoch HC→BG Erosion Time-Lapse',
        case_id=val_vols[best_duod_idx][0],
        organ_name='Duodenum',
        cls_id=duod_cls,
        ct_vol=val_vols[best_duod_idx][1].squeeze(0).numpy(),
        gt_vol=val_vols[best_duod_idx][2].numpy(),
        arm_epoch_preds=cached[best_duod_idx],
        tau=args.conf_thresh,
        out_path=os.path.join(args.out_dir, 'fig2b_flare_duodenum_timelapse.png'),
        dpi=args.dpi,
    )
    print('[DONE] All time-lapse figures rendered cleanly.', flush=True)


if __name__ == '__main__':
    main()
