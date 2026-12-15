# -*- coding: utf-8 -*-
"""Summarize and plot Anti-Foreground-Erosion stress-test results across all regimes."""
from __future__ import annotations

import argparse
import csv
import json
import os
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


COLORS = {
    'ctrl': '#C0392B',
    'detach_head': '#E67E22',
    'asym_soft_bg': '#E91E63',
    'combo': '#9C27B0',
    'sym_soft_all': '#2980B9',
    'sym_soft_js': '#27AE60',
    'sym_soft_js_detach': '#16A085',
    'combo_js_guard': '#8E44AD',
    'combo_proto_guard': '#16A085',
    'js_guard': '#D35400',
    'proto_guard': '#1ABC9C',
}

LABELS = {
    'ctrl': 'Control (Vanilla Hard FixMatch)',
    'detach_head': 'I1: Detach Head (loss_u)',
    'asym_soft_bg': 'I2: Asym Soft-BG (tau=0.99, a=0.25)',
    'combo': 'I3: Detach + Asym Soft-BG',
    'sym_soft_all': 'I4: Sym Soft-Target CE (all cls)',
    'sym_soft_js': 'I5: Sym Soft-CE + TS-JS Damp',
    'sym_soft_js_detach': 'I5d: Sym Soft-CE + TS-JS + Detach',
    'combo_js_guard': 'Combo + TS-JS FG Guard',
    'combo_proto_guard': 'Combo + Proto FG Guard',
    'js_guard': 'TS-JS FG Guard',
    'proto_guard': 'Proto FG Guard',
}


def _parse_csv_trajectory(csv_path: str) -> List[Dict]:
    rows: List[Dict] = []
    with open(csv_path, 'r', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            parsed: Dict[str, object] = {}
            for k, v in r.items():
                if k is None or isinstance(v, list):
                    continue
                if v == '' or v is None:
                    parsed[k] = ''
                elif k == 'epoch':
                    parsed[k] = int(float(v))
                else:
                    try:
                        parsed[k] = float(v)
                    except ValueError:
                        parsed[k] = v
            rows.append(parsed)
    return rows


def load_regime(regime_dir: str) -> List[Tuple[str, Dict]]:
    if not os.path.isdir(regime_dir):
        return []
    out: List[Tuple[str, Dict]] = []
    for name in sorted(os.listdir(regime_dir)):
        arm_dir = os.path.join(regime_dir, name)
        sp = os.path.join(arm_dir, 'summary.json')
        cp = os.path.join(arm_dir, 'metrics.csv')
        if os.path.isfile(sp):
            with open(sp, 'r', encoding='utf-8') as f:
                out.append((name, json.load(f)))
        elif os.path.isfile(cp):
            traj = _parse_csv_trajectory(cp)
            if traj:
                # Infer intervention from folder name suffix
                iv = 'ctrl'
                for cand in sorted(COLORS.keys(), key=len, reverse=True):
                    if cand in name:
                        iv = cand
                        break
                out.append((name, {
                    'intervention': iv,
                    'start_epoch': traj[1]['epoch'] if len(traj) > 1 else traj[0]['epoch'],
                    'trajectory': traj,
                }))
    return out


def _fmt(v, pct: bool = False, digits: int = 4) -> str:
    if v is None or v == '' or (isinstance(v, float) and np.isnan(v)):
        return '—'
    val = float(v)
    if pct:
        return f'{val * 100:.2f}%'
    return f'{val:.{digits}f}'



def _sp_cell(row: dict, key: str) -> str:
    alt = {'RAG': 'Right_Adrenal_Gland', 'LAG': 'Left_Adrenal_Gland'}.get(key)
    k = key if (f'{key}_Dice' in row and row.get(f'{key}_Dice') not in (None, '')) else (alt or key)
    return (
        f"{_fmt(row.get(f'{k}_Dice'), digits=3)}("
        f"{_fmt(row.get(f'{k}_Prec'), digits=2)}/"
        f"{_fmt(row.get(f'{k}_Rec'), digits=2)}/"
        f"{_fmt(row.get(f'{k}_VolR'), digits=2)})"
    )

def render_markdown(base_dir: str) -> str:
    lines = ['# Anti-Foreground-Erosion Stress-Test Summary', '']
    for regime, title, sp_keys in [
        ('amos_u_only', 'Wave 1: AMOS240 `u_only_sw0p6` (`ep89 -> ep105`, pure self-training)',
         [('Gallbladder', 'GB'), ('RAG', 'RAG'), ('LAG', 'LAG'), ('Esophagus', 'Esoph'), ('Duodenum', 'Duod')]),
        ('flare_lu8', 'Wave 2A: FLARE10 `lu8` (`ep0 -> ep12`, heavy unlabeled weight)',
         [('Gallbladder', 'GB'), ('RAG', 'RAG'), ('LAG', 'LAG'), ('Esophagus', 'Esoph'), ('Duodenum', 'Duod')]),
        ('flare_pool10', 'Wave 2B: FLARE10 `pool10` (`ep10 -> ep30`, 10-case finite U pool)',
         [('Gallbladder', 'GB'), ('RAG', 'RAG'), ('LAG', 'LAG'), ('Esophagus', 'Esoph'), ('Duodenum', 'Duod')]),
    ]:
        arms = load_regime(os.path.join(base_dir, regime))
        if not arms:
            continue
        lines.append(f'## {title}')
        lines.append('')
        hdr = (
            '| Arm | Ep | mDice | Sm-mDice | Sm-Rec | Sm-Prec | Sm-VolR | Sm HC→BG | ||w0|| | sm_w | linDice_sm | '
            + ' | '.join(f'{lbl} Dice(P/R/V)' for _, lbl in sp_keys)
            + ' |'
        )
        sep = '|' + '---|' * (11 + len(sp_keys))
        lines.append(hdr)
        lines.append(sep)
        for arm_name, data in arms:
            traj = data.get('trajectory', [])
            if not traj:
                continue
            r0 = traj[0]
            rf = traj[-1]
            # Print baseline row once for forked regimes on ctrl
            if arm_name.endswith('ctrl') and len(traj) >= 2 and r0['epoch'] < data['start_epoch']:
                sp_cells0 = [
                    _sp_cell(r0, k)
                    for k, _ in sp_keys
                ]
                lines.append(
                    f"| *Pre-fork anchor* | {r0['epoch']} | {_fmt(r0['mDice'])} | {_fmt(r0['Sm_mDice'])} | "
                    f"{_fmt(r0['Sm_Recall'], True)} | {_fmt(r0['Sm_Prec'], True)} | {_fmt(r0['Sm_VolRatio'], digits=2)} | "
                    f"{_fmt(r0['Sm_HC_BG'], True)} | {_fmt(r0['w0_norm'], digits=2)} | {_fmt(r0['sm_w_norm'], digits=2)} | — | "
                    + ' | '.join(sp_cells0) + ' |'
                )
            sp_cells = [
                _sp_cell(rf, k)
                for k, _ in sp_keys
            ]
            lines.append(
                f"| **{arm_name}** | {rf['epoch']} | **{_fmt(rf['mDice'])}** | {_fmt(rf['Sm_mDice'])} | "
                f"{_fmt(rf['Sm_Recall'], True)} | {_fmt(rf['Sm_Prec'], True)} | {_fmt(rf['Sm_VolRatio'], digits=2)} | "
                f"{_fmt(rf['Sm_HC_BG'], True)} | {_fmt(rf['w0_norm'], digits=2)} | {_fmt(rf['sm_w_norm'], digits=2)} | "
                f"{_fmt(rf.get('linDice_sm'))} | "
                + ' | '.join(sp_cells) + ' |'
            )
        lines.append('')
    return '\n'.join(lines)


def plot_summary_figure(base_dir: str, out_path: str, dpi: int = 200) -> None:
    amos_arms = load_regime(os.path.join(base_dir, 'amos_u_only'))
    lu8_arms = load_regime(os.path.join(base_dir, 'flare_lu8'))
    p10_arms = load_regime(os.path.join(base_dir, 'flare_pool10'))

    active_rows = []
    if amos_arms:
        active_rows.append(('amos', amos_arms))
    if lu8_arms:
        active_rows.append(('lu8', lu8_arms))
    if p10_arms:
        active_rows.append(('pool10', p10_arms))
    if not active_rows:
        return

    nrows = len(active_rows)
    fig, axes = plt.subplots(nrows, 2, figsize=(15.0, 4.7 * nrows), squeeze=False)

    for r_idx, (kind, arms) in enumerate(active_rows):
        ax_l, ax_r = axes[r_idx, 0], axes[r_idx, 1]

        if kind == 'amos':
            for arm_name, d in arms:
                iv = d['intervention']
                c = COLORS.get(iv, '#333333')
                lb = LABELS.get(iv, arm_name)
                tr = d['trajectory']
                eps = [x['epoch'] for x in tr]
                ax_l.plot(eps, [x['mDice'] * 100 for x in tr], 'o-', color=c, lw=2.2, label=lb)
                ax_l.plot(eps, [x['Sm_mDice'] * 100 for x in tr], 's--', color=c, lw=1.4, alpha=0.65)
                ax_r.plot(eps, [x['Sm_HC_BG'] * 100 for x in tr], 'o-', color=c, lw=2.2, label=lb)
            ax_l.set_title('(a) AMOS240 u_only (ep89→105): mDice (solid) & Small-Organ mDice (dashed)', fontweight='bold')
            ax_l.set_xlabel('Epoch'); ax_l.set_ylabel('Dice (%)'); ax_l.grid(alpha=0.25); ax_l.legend(fontsize=8.2)
            ax_r.set_title('(b) AMOS240 u_only: Small-Organ HC→BG Swallowing Rate (%)', fontweight='bold')
            ax_r.set_xlabel('Epoch'); ax_r.set_ylabel('Small HC→BG (%)'); ax_r.grid(alpha=0.25); ax_r.legend(fontsize=8.2)

        elif kind == 'lu8':
            for arm_name, d in arms:
                iv = d['intervention']
                c = COLORS.get(iv, '#333333')
                lb = LABELS.get(iv, arm_name)
                tr = d['trajectory']
                eps = [x['epoch'] for x in tr]
                ax_l.plot(eps, [x['mDice'] * 100 for x in tr], 'o-', color=c, lw=2.2, label=f'{lb} (mDice)')
                ax_l.plot(eps, [x['Sm_mDice'] * 100 for x in tr], 's--', color=c, lw=1.4, alpha=0.65)
                ax_r.plot(eps, [x['Sm_HC_BG'] * 100 for x in tr], 'o-', color=c, lw=2.2, label=lb)
            ax_l.set_title('(c) FLARE10 lu=8.0 (ep0→12): mDice (solid) & Small-Organ mDice (dashed)', fontweight='bold')
            ax_l.set_xlabel('Epoch'); ax_l.set_ylabel('Dice (%)'); ax_l.grid(alpha=0.25); ax_l.legend(fontsize=8.2)
            ax_r.set_title('(d) FLARE10 lu=8.0: Small-Organ HC→BG Swallowing Rate (%)', fontweight='bold')
            ax_r.set_xlabel('Epoch'); ax_r.set_ylabel('Small HC→BG (%)'); ax_r.grid(alpha=0.25); ax_r.legend(fontsize=8.2)

        elif kind == 'pool10':
            for arm_name, d in arms:
                iv = d['intervention']
                c = COLORS.get(iv, '#333333')
                lb = LABELS.get(iv, arm_name)
                tr = d['trajectory']
                eps = [x['epoch'] for x in tr]
                ax_l.plot(eps, [x['Gallbladder_Dice'] * 100 for x in tr], 'o-', color=c, lw=2.2, label=f'{lb} (GB Dice)')
                ax_l.plot(eps, [x['Gallbladder_Prec'] * 100 for x in tr], '^--', color=c, lw=1.5, alpha=0.7)
                ax_r.plot(eps, [x['Gallbladder_VolR'] for x in tr], 'o-', color=c, lw=2.2, label=lb)
            ax_r.axhline(1.0, color='gray', ls='--', lw=1.0, alpha=0.7)
            ax_l.set_title('(e) FLARE10 pool10 (ep10→30): Gallbladder Dice (solid) & Precision (dashed)', fontweight='bold')
            ax_l.set_xlabel('Epoch'); ax_l.set_ylabel('Score (%)'); ax_l.grid(alpha=0.25); ax_l.legend(fontsize=8.2)
            ax_r.set_title('(f) FLARE10 pool10: Gallbladder Pred/GT Volume Ratio (FP Bloat Guard)', fontweight='bold')
            ax_r.set_xlabel('Epoch'); ax_r.set_ylabel('Pred / GT VolRatio'); ax_r.grid(alpha=0.25); ax_r.legend(fontsize=8.2)

    fig.suptitle('Anti-Foreground-Erosion Surgical Interventions — Controlled Stress-Test Validation',
                 fontsize=13.5, fontweight='bold', y=0.99)
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.97])
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=dpi)
    plt.close(fig)
    print(f'[saved] {out_path}', flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--base_dir', type=str, default='results/anti_erosion')
    p.add_argument('--out_md', type=str, default='results/anti_erosion/STRESS_TEST_REPORT.md')
    p.add_argument('--out_fig', type=str, default='results/anti_erosion/fig4_anti_erosion_stress_tests.png')
    args = p.parse_args()

    md = render_markdown(args.base_dir)
    os.makedirs(os.path.dirname(args.out_md), exist_ok=True)
    with open(args.out_md, 'w', encoding='utf-8') as f:
        f.write(md)
    print(md, flush=True)
    plot_summary_figure(args.base_dir, args.out_fig)


if __name__ == '__main__':
    main()
