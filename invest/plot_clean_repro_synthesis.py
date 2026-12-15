# -*- coding: utf-8 -*-
"""Generate fig5_clean_repro_synthesis.png & print exact verification tables for Invest Clean 2026-12-14."""
from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


BASE = Path('results/invest_clean_20261214')
LEGACY_ANTI = Path('results/anti_erosion')


def load_json(p: Path):
    return json.loads(p.read_text(encoding='utf-8'))


def main() -> None:
    # 1. Load AMOS clean erosion summary + anti-erosion summaries
    amos_er = load_json(BASE / 'foreground_erosion/amos/erosion_summary.json')['amos_val']
    flare_er = load_json(BASE / 'foreground_erosion/flare/erosion_summary.json')['flare_val']

    w1_dir = BASE / 'anti_erosion/amos_u_only'
    w1_01_dir = BASE / 'anti_erosion/amos_u_only_lu0p1'
    w2a_dir = BASE / 'anti_erosion/flare_lu8'
    w2b_dir = BASE / 'anti_erosion/flare_pool10'

    w1 = {name: load_json(w1_dir / name / 'summary.json')
          for name in ('U0_ctrl', 'U1_detach_head', 'U2_asym_soft_bg', 'U4_sym_soft_all', 'U5_sym_soft_js')}
    w1_01 = {name: load_json(w1_01_dir / name / 'summary.json')
             for name in ('U0_ctrl_lu0p1', 'U5_sym_soft_js_lu0p1')}
    w2a = {name: load_json(w2a_dir / name / 'summary.json')
           for name in ('L8_ctrl', 'L8_sym_soft_js')}
    w2b = {name: load_json(w2b_dir / name / 'summary.json')
           for name in ('P10_ctrl', 'P10_sym_soft_js')}

    # Legacy Motivation6 Wave 1 U0/U5 for direct comparison
    leg_u0 = load_json(LEGACY_ANTI / 'amos_u_only/U0_ctrl/summary.json')
    leg_u5 = load_json(LEGACY_ANTI / 'amos_u_only/U5_sym_soft_js/summary.json')

    # Print exact clean AMOS erosion summary with linDice
    print('=== EXACT CLEAN AMOS240 EROSION SUMMARY ===')
    for arm, av in amos_er.items():
        eps = av['epochs']
        e0, e1 = str(eps[0]), str(eps[-1])
        p0, p1 = av['per_epoch'][e0], av['per_epoch'][e1]
        r0, r1 = av['rep_probes'][e0], av['rep_probes'][e1]
        print(
            f"{arm:24s} ep {e0:>3s}->{e1:>3s} | "
            f"mDice {p0['mdice_std']:.4f}->{p1['mdice_std']:.4f} | "
            f"SmDice {p0['small_mdice_std']:.4f}->{p1['small_mdice_std']:.4f} | "
            f"SmVolR {p0['small_mean_vol_ratio']:.3f}->{p1['small_mean_vol_ratio']:.3f} | "
            f"SmHC->BG {p0['small_mean_hc_bg_erosion']*100:.2f}%->{p1['small_mean_hc_bg_erosion']*100:.2f}% | "
            f"linDice {r0['small_mean_linear_dice']:.4f}->{r1['small_mean_linear_dice']:.4f}"
        )

    print('\n=== EXACT FLARE10 RE-RUN EROSION SUMMARY (ep74) ===')
    for arm in ('lu0_nofwd', 'pool10', 'gt_teacher', 'gt_oracle', 'pool50', 'pool200', 'lu1.0', 'lu8'):
        if arm not in flare_er:
            continue
        av = flare_er[arm]
        e1 = str(av['epochs'][-1])
        p1 = av['per_epoch'][e1]
        r1 = av['rep_probes'][e1]
        gb = p1['per_class']['Gallbladder']
        print(
            f"{arm:12s} | mDice={p1['mdice_std']:.4f} SmDice={p1['small_mdice_std']:.4f} "
            f"SmHC->BG={p1['small_mean_hc_bg_erosion']*100:.2f}% HC-FN={p1['hc_fn_share_of_all_hc_errors']*100:.2f}% "
            f"linDice={r1['small_mean_linear_dice']:.4f} GB={gb['dice_std']:.4f}(P{gb['precision']*100:.1f}%/V{gb['vol_ratio']:.2f})"
        )

    # ------------------------------------------------------------------
    # Build 6-panel publication-grade synthesis figure (3x2)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(3, 2, figsize=(16.5, 16.5))
    plt.rcParams.update({'font.size': 9.5})

    # --- Panel (a): Clean vs Legacy AMOS240 Trajectories (ep89 -> ep105) ---
    ax = axes[0, 0]
    def _plot_tr(tr, label, color, ls='-', marker='o', lw=2.0, alpha=1.0):
        eps = [r['epoch'] for r in tr]
        vals = [r['mDice'] * 100.0 for r in tr]
        ax.plot(eps, vals, linestyle=ls, marker=marker, color=color, lw=lw, ms=5, alpha=alpha, label=label)

    # Clean FixMatch & L-only endpoints
    ax.plot([89, 105], [82.65, 83.14], '-^', color='#1B7F3A', lw=2.4, ms=6, label='Clean FixMatch L+U (0.8314)')
    ax.plot([89, 105], [82.65, 82.37], '--s', color='#2E86AB', lw=2.0, ms=5, label='Clean L-only ctrl (0.8237)')
    _plot_tr(w1_01['U5_sym_soft_js_lu0p1']['trajectory'], 'Clean U5 sym_soft_js (λu=0.1)', '#00A878', '-', 'o', 2.2)
    _plot_tr(w1_01['U0_ctrl_lu0p1']['trajectory'], 'Clean U0 ctrl (λu=0.1)', '#34495E', '--', 'o', 1.9)
    _plot_tr(w1['U5_sym_soft_js']['trajectory'], 'Clean U5 sym_soft_js (λu=1.0)', '#0B7A75', '-', 'D', 2.2)
    _plot_tr(w1['U0_ctrl']['trajectory'], 'Clean U0 ctrl (λu=1.0)', '#7F8C8D', '--', 'D', 1.8)
    _plot_tr(w1['U1_detach_head']['trajectory'], 'Clean U1 detach_head (λu=1.0)', '#E67E22', ':', 's', 1.8)
    _plot_tr(w1['U2_asym_soft_bg']['trajectory'], 'Clean U2 asym_soft_bg (0.5114)', '#C0392B', '-.', 'x', 2.1)
    # Legacy dashed faint
    _plot_tr(leg_u0['trajectory'], 'Legacy Mot6 U0 ctrl (bugged ep89)', '#95A5A6', ':', '^', 1.5, 0.75)
    _plot_tr(leg_u5['trajectory'], 'Legacy Mot6 U5 sym_soft_js', '#8E44AD', ':', '^', 1.5, 0.75)
    ax.set_title('(a) AMOS240 Clean Post-21d7275 vs Legacy Motivation6 (ep89→105)', fontweight='bold', fontsize=11)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Validation mDice (%)')
    ax.set_ylim(48, 86)
    ax.grid(alpha=0.25)
    ax.legend(loc='lower left', fontsize=7.6, ncol=2, framealpha=0.92)

    # --- Panel (b): Confound Disentanglement Phase Portrait (Sm-VolR vs Sm HC->BG) ---
    ax = axes[0, 1]
    pts = [
        ('Clean ep89 Anchor\n+ FixMatch/L-only', 1.063, 6.66, '#1B7F3A', '*', 220, (0.48, 2.2)),
        ('Clean FixMatch (L+U)', 1.054, 6.35, '#27AE60', '^', 110, None),
        ('Clean L-only', 1.055, 6.46, '#2E86AB', 's', 95, None),
        ('Clean U5 (λu=1.0)', 1.106, 13.24, '#00A878', 'D', 120, (1.62, 16.0)),
        ('Clean U0 (λu=1.0)', 1.150, 10.37, '#5D6D7E', 'D', 115, (1.82, 12.2)),
        ('Clean U0 (λu=0.1)', 1.190, 8.85, '#34495E', 'o', 110, (1.98, 9.1)),
        ('Clean U1 detach_head', 1.380, 7.51, '#E67E22', 's', 120, (2.05, 5.6)),
        ('Clean U2 asym_soft_bg\n(VolR=3.86×, LAG=5.99×)', 3.860, 0.14, '#C0392B', 'X', 165, (2.78, 2.8)),
        ('Legacy Mot6 U0\n(pre-21d7275)', 0.820, 21.80, '#616A6B', 'P', 130, (1.15, 21.2)),
        ('Legacy Mot6 U5\n(pre-21d7275)', 0.850, 12.27, '#8E44AD', 'P', 120, (0.42, 16.2)),
    ]
    ax.axvline(1.0, color='#999999', ls='--', lw=1.1, alpha=0.8)
    ax.axvspan(0.35, 0.95, color='#FADBD8', alpha=0.22, label='Implosion Zone (VolR<1, CE-only artifact)')
    ax.axvspan(1.12, 4.15, color='#FCF3CF', alpha=0.28, label='FP Bloat / Explosion Zone (VolR>1)')
    for lbl, x, y, c, mk, sz, txt_xy in pts:
        ax.scatter(x, y, c=c, marker=mk, s=sz, edgecolors='black', linewidths=0.7, zorder=5)
        if txt_xy is not None:
            ax.annotate(
                lbl, (x, y), xytext=txt_xy, textcoords='data', fontsize=7.8,
                fontweight='bold' if ('Clean U2' in lbl or 'Legacy Mot6 U0' in lbl or 'Anchor' in lbl) else 'normal',
                color=c,
                arrowprops=dict(arrowstyle='->', color=c, lw=0.9, shrinkA=2, shrinkB=5),
            )
    ax.set_title('(b) Erosion Phase Portrait: Pre-21d7275 Implosion vs Clean Bidirectional Drift', fontweight='bold', fontsize=11)
    ax.set_xlabel('Small-Organ Predicted / GT Volume Ratio (Sm-VolR)')
    ax.set_ylabel('Small-Organ HC→BG Swallowing Rate (%)')
    ax.set_xlim(0.35, 4.15)
    ax.set_ylim(-1.0, 25.0)
    ax.grid(alpha=0.25)
    ax.legend(loc='upper right', fontsize=8.0, framealpha=0.92)

    # --- Panel (c): Clean AMOS240 Spotlight Small Organs (Now with Real RAG & LAG!) ---
    ax = axes[1, 0]
    organs = ['Gallbladder', 'RAG', 'LAG', 'Esophagus', 'Duodenum']
    x = np.arange(len(organs))
    w = 0.14
    anchor_r = w1['U0_ctrl']['trajectory'][0]
    arm_series = [
        ('ep89 Anchor', [anchor_r[f'{o}_Dice'] * 100 for o in organs], '#27AE60'),
        ('U0 ctrl (λu=1)', [w1['U0_ctrl']['trajectory'][-1][f'{o}_Dice'] * 100 for o in organs], '#5D6D7E'),
        ('U1 detach_head', [w1['U1_detach_head']['trajectory'][-1][f'{o}_Dice'] * 100 for o in organs], '#E67E22'),
        ('U2 asym_soft_bg', [w1['U2_asym_soft_bg']['trajectory'][-1][f'{o}_Dice'] * 100 for o in organs], '#C0392B'),
        ('U5 sym_soft_js (λu=1)', [w1['U5_sym_soft_js']['trajectory'][-1][f'{o}_Dice'] * 100 for o in organs], '#00A878'),
        ('U5 sym_soft_js (λu=0.1)', [w1_01['U5_sym_soft_js_lu0p1']['trajectory'][-1][f'{o}_Dice'] * 100 for o in organs], '#2E86AB'),
    ]
    for idx, (lbl, vals, col) in enumerate(arm_series):
        offset = (idx - 2.5) * w
        bars = ax.bar(x + offset, vals, width=w * 0.94, color=col, alpha=0.92, label=lbl)
        if idx in (0, 3, 4):
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 1.0, f'{v:.0f}', ha='center', va='bottom', fontsize=6.8)
    ax.set_xticks(x)
    ax.set_xticklabels(organs, fontsize=9.5, fontweight='bold')
    ax.set_ylabel('Dice (%)')
    ax.set_ylim(0, 92)
    ax.set_title('(c) Clean AMOS240 Wave 1 Spotlight Small Organs (incl. Fixed RAG & LAG)', fontweight='bold', fontsize=11)
    ax.grid(axis='y', alpha=0.25)
    ax.legend(loc='upper left', fontsize=7.6, ncol=2, framealpha=0.92)

    # --- Panel (d): FLARE10 L-Anchored SSL Stress Tests (Wave 2A lu8 & Wave 2B pool10) ---
    ax = axes[1, 1]
    metrics_lbl = ['lu8\nmDice', 'lu8\nSm-mDice', 'lu8\nGB Dice', 'lu8\nlinDice',
                   'pool10\nmDice', 'pool10\nSm-mDice', 'pool10\nGB Dice', 'pool10\nlinDice']
    l8c = w2a['L8_ctrl']['trajectory'][-1]
    l8j = w2a['L8_sym_soft_js']['trajectory'][-1]
    p10c = w2b['P10_ctrl']['trajectory'][-1]
    p10j = w2b['P10_sym_soft_js']['trajectory'][-1]
    ctrl_vals = [
        l8c['mDice'] * 100, l8c['Sm_mDice'] * 100, l8c['Gallbladder_Dice'] * 100, l8c['linDice_sm'] * 100,
        p10c['mDice'] * 100, p10c['Sm_mDice'] * 100, p10c['Gallbladder_Dice'] * 100, p10c['linDice_sm'] * 100,
    ]
    js_vals = [
        l8j['mDice'] * 100, l8j['Sm_mDice'] * 100, l8j['Gallbladder_Dice'] * 100, l8j['linDice_sm'] * 100,
        p10j['mDice'] * 100, p10j['Sm_mDice'] * 100, p10j['Gallbladder_Dice'] * 100, p10j['linDice_sm'] * 100,
    ]
    xd = np.arange(len(metrics_lbl))
    bw = 0.36
    b1 = ax.bar(xd - bw / 2, ctrl_vals, width=bw, color='#7F8C8D', label='Hard FixMatch (ctrl)')
    b2 = ax.bar(xd + bw / 2, js_vals, width=bw, color='#00A878', label='sym_soft_js (β=10)')
    ax.axvline(3.5, color='#333333', ls='--', lw=1.0, alpha=0.5)
    for b, v in zip(b1, ctrl_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.0, f'{v:.1f}', ha='center', va='bottom', fontsize=7.5, color='#444444')
    for b, v in zip(b2, js_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.0, f'{v:.1f}', ha='center', va='bottom', fontsize=7.5, fontweight='bold', color='#006B4F')
    ax.set_xticks(xd)
    ax.set_xticklabels(metrics_lbl, fontsize=8.4)
    ax.set_ylabel('Score (×100)')
    ax.set_ylim(0, 95)
    ax.set_title('(d) L-Anchored SSL (FLARE10 lu8 & pool10): Reproducible sym_soft_js Gains', fontweight='bold', fontsize=11)
    ax.grid(axis='y', alpha=0.25)
    ax.legend(loc='upper left', fontsize=8.5, framealpha=0.92)

    # --- Panel (e): Pillar 3 train_h5 — Low-JS vs High-JS Flip Rates (Log Scale) ---
    ax = axes[2, 0]
    cats = [
        'FLARE10 pool10\nhidden (ep10→20)',
        'FLARE10 lu1.0\nhidden (ep10→20)',
        'AMOS trunk\ntrain_u (ep29→59)',
        'AMOS U0_ctrl\ntrain_u (ep89→105)',
        'AMOS U5_js\ntrain_u (ep89→105)',
    ]
    fg_lo = [1.486, 0.439, 0.091, 0.450, 0.683]
    fg_hi = [15.253, 6.780, 3.279, 11.044, 10.322]
    bg_lo = [0.016, 0.009, 0.010, 0.039, 0.020]
    bg_hi = [3.575, 1.477, 1.153, 10.011, 6.126]
    xe = np.arange(len(cats))
    ew = 0.19
    ax.bar(xe - 1.5 * ew, fg_lo, width=ew, color='#AED6F1', edgecolor='#2E86AB', label='FG Low-JS (<0.01)')
    ax.bar(xe - 0.5 * ew, fg_hi, width=ew, color='#2E86AB', label='FG High-JS (≥0.01)')
    ax.bar(xe + 0.5 * ew, bg_lo, width=ew, color='#F5B7B1', edgecolor='#C0392B', label='BG Low-JS (<0.01)')
    ax.bar(xe + 1.5 * ew, bg_hi, width=ew, color='#C0392B', label='BG High-JS (≥0.01)')
    for i in range(len(cats)):
        ax.text(xe[i] - 0.5 * ew, fg_hi[i] * 1.18, f'{fg_hi[i]/fg_lo[i]:.0f}×', ha='center', fontsize=7.5, fontweight='bold', color='#1B4F72')
        ax.text(xe[i] + 1.5 * ew, bg_hi[i] * 1.18, f'{bg_hi[i]/bg_lo[i]:.0f}×', ha='center', fontsize=7.5, fontweight='bold', color='#922B21')
    ax.set_yscale('log')
    ax.set_ylim(0.004, 45.0)
    ax.set_xticks(xe)
    ax.set_xticklabels(cats, fontsize=8.2)
    ax.set_ylabel('Next-Interval Flip Rate (%, log scale)')
    ax.set_title('(e) Pillar 3 train_h5: Teacher–Student D_JS Predicts 10×–306× Higher Flip Rate', fontweight='bold', fontsize=11)
    ax.grid(axis='y', which='both', alpha=0.22)
    ax.legend(loc='upper right', fontsize=7.8, ncol=2, framealpha=0.92)

    # --- Panel (f): Pillar 3 Longitudinal Lock-in (FLARE10) & Seen-Data Forgetting (AMOS240) ---
    ax = axes[2, 1]
    lbls_f = [
        'FLARE10\nHC-BG Lock-in\n(pool10 vs lu1.0)',
        'FLARE10\nHC-FG Lock-in\n(pool10 vs lu1.0)',
        'AMOS240 train_l\nSeen Dice @ep105\n(U0 vs U5)',
        'AMOS240 train_l\nBG High-JS Flip\n(U0 vs U5)',
    ]
    v_left = [90.35, 67.56, 84.44, 8.84]
    v_right = [77.99, 76.37, 85.37, 5.23]
    xf = np.arange(len(lbls_f))
    fw = 0.34
    bl = ax.bar(xf - fw / 2, v_left, width=fw, color='#D9534F', alpha=0.9, label='Finite Pool (pool10) / Unprotected (U0_ctrl)')
    br = ax.bar(xf + fw / 2, v_right, width=fw, color='#00A878', alpha=0.9, label='Full Pool (lu1.0) / Protected (U5_sym_soft_js)')
    for idx_b, (b, v) in enumerate(zip(bl, v_left)):
        if idx_b == 2:
            ax.text(b.get_x() + b.get_width() / 2, v - 5.5, f'{v:.1f}%', ha='center', fontsize=8.3, fontweight='bold', color='white')
        else:
            ax.text(b.get_x() + b.get_width() / 2, v + 1.6, f'{v:.1f}%', ha='center', fontsize=8.3, fontweight='bold', color='#922B21')
    for idx_b, (b, v) in enumerate(zip(br, v_right)):
        if idx_b == 2:
            ax.text(b.get_x() + b.get_width() / 2, v - 5.5, f'{v:.1f}%', ha='center', fontsize=8.3, fontweight='bold', color='white')
        else:
            ax.text(b.get_x() + b.get_width() / 2, v + 1.6, f'{v:.1f}%', ha='center', fontsize=8.3, fontweight='bold', color='#006B4F')
    ax.axhline(89.12, xmin=0.49, xmax=0.75, color='#1B7F3A', ls='--', lw=1.4, label='AMOS240 train_l ep89 anchor (89.12%)')
    ax.set_xticks(xf)
    ax.set_xticklabels(lbls_f, fontsize=8.4)
    ax.set_ylabel('Percentage (%)')
    ax.set_ylim(0, 114)
    ax.set_title('(f) Pillar 3: Pool Diversity Cuts HC-BG Lock-in (-12.4%); U5 Mitigates Forgetting', fontweight='bold', fontsize=11)
    ax.grid(axis='y', alpha=0.25)
    ax.legend(loc='upper right', fontsize=7.6, framealpha=0.92)

    fig.suptitle(
        'SemiGen Clean Invest Reproduction (2026-12-14): Post-21d7275 AMOS240 + Verified FLARE10 Synthesis',
        fontsize=14, fontweight='bold', y=0.99,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.975])
    out_fig = BASE / 'fig5_clean_repro_synthesis.png'
    plt.savefig(out_fig, dpi=200)
    plt.close(fig)
    print(f'\n[saved] {out_fig}')


if __name__ == '__main__':
    main()
