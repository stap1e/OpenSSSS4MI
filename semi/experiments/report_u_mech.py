#!/usr/bin/env python
# report_u_mech.py — figures and markdown records of the U-mech mechanism
# study, generated from the analyzer's tables (analyze_u_mech.py). Nothing is
# typed in: every number comes from tables/*.csv (which come from the run
# files). A figure or a record whose runs do not exist yet is marked pending
# and carries no number.
#
#   results/u_gain_mechanisms/figures/<name>.png|pdf    figures/INDEX.md
#   reports/experiments/<EXPERIMENT_ID>.md               one record per arm
#   results/u_gain_mechanisms/U4..U8_*_REPORT.md        group reports
#   results/u_gain_mechanisms/U_GAIN_MECHANISM_FINAL_REPORT.md
#       = generated evidence tables + the hand-written SYNTHESIS.md
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from semi.experiments import analyze_u_mech as AN  # noqa: E402
from semi.experiments import u_mech_arms as A  # noqa: E402
from semi.experiments import u_mech_registry as REG  # noqa: E402

SEED_COLOR = {1026: '#1f77b4', 2026: '#d62728', 1024: '#2ca02c'}
DOSE = [('U4-R0', '0'), ('DOSE-0.03', '0.03'), ('U4-R1', '0.1'), ('DOSE-0.3', '0.3'),
        ('DOSE-0.5', '0.5'), ('U4-R2', '1.0'), ('DOSE-2', '2'), ('U8-REF4', '4'), ('U8-REF8', '8')]
PARTS = ('enc1', 'enc2', 'enc3', 'enc4', 'bottleneck', 'dec4', 'dec3', 'dec2', 'dec1', 'head')
GROUPS = {
    'U4': ('U4_SEMANTIC_INFORMATION_REPORT.md',
           'U4 — 语义信息：无标注数据的作用是否需要"图像—语义"的正确对应',
           ['U4-R0', 'U4-R1', 'U4-R2', 'U4-A', 'U4-A2', 'U4-B', 'U4-C', 'U4-D', 'U4-D-NM', 'U4-E',
            'SUP-P10', 'SUP-P50', 'SUP-P200'],
           ('01_dose_response', '02_corrupted_targets', '03_hard_soft_feature', '15_per_organ_heatmap',
            '16_train_val_gap')),
    'U5': ('U5_GRADIENT_MECHANISM_REPORT.md', 'U5 — 梯度机制：大小、方向，还是二者的交互',
           ['U4-R1', 'U4-R2', 'DONOR-HI', 'G2', 'G3', 'G4', 'G5', 'G6', 'G2b', 'U4-D-NM'],
           ('04_grad_norms', '05_grad_cosine', '06_layerwise_gradient', '07_gradient_arms')),
    'U6': ('U6_TRAINING_DYNAMICS_REPORT.md', 'U6 — 训练动力学：为什么训练中段的 U 项更有效',
           ['DONOR-HI', 'DONOR-LO', 'T1-A', 'T1-B', 'T1-C', 'T1-D', 'T1-A-R2', 'T2-A', 'T2-B', 'T2-C',
            'T2-D', 'T2-A-R2', 'T3-A', 'T3-B', 'SUP-TS', 'SUP-F10', 'SUP-F25', 'SUP-VW'],
           ('08_t1_lr_x_lambda', '09_t2_state', '10_t3_teacher')),
    'U7': ('U7_PSEUDO_LABEL_QUALITY_REPORT.md',
           'U7 — 伪标签质量：正确性、置信度与错误结构（隐藏标注池，Diagnostic / Oracle）',
           ['U7-Q0', 'U7-Q1', 'U7-Q2', 'U7-Q3', 'U7-Q4A', 'U7-Q4B', 'SUP-LGT'],
           ('11_quality_vs_dice', '12_boundary_interior', '13_confidence_calibration')),
    'U8': ('U8_EXTENDED_TRAINING_REPORT.md', 'U8 — 延长训练：λu=8 的落差是收敛延迟吗',
           ['U4-R2', 'U8-REF4', 'U8-REF8', 'L1-A', 'L1-B', 'L2-A', 'L2-B'],
           ('01_dose_response', '14_extended_training')),
}
REFERENCES = {'U4-R0', 'U4-R1', 'U4-R2', 'U8-REF4', 'U8-REF8', 'DOSE-0.03', 'DOSE-0.3',
               'DOSE-0.5', 'DOSE-2', 'WIN-0.3_0.5'}
HYP_OF = {'U4': 'H1', 'U5': 'H2', 'U6': 'H3', 'U7': 'H4', 'U8': 'H5'}
SHORT = {'U4-R0': 'λu=0', 'U4-R1': 'λu=0.1', 'U4-R2': 'λu=1.0', 'U8-REF4': 'λu=4', 'U8-REF8': 'λu=8',
         'DOSE-0.03': 'λu=0.03', 'DOSE-0.3': 'λu=0.3', 'DOSE-0.5': 'λu=0.5', 'DOSE-2': 'λu=2',
         'U4-A': 'cross-image perm', 'U4-A2': 'half-field roll', 'U4-B': 'voxel perm', 'U4-C': 'soft target',
         'U4-D': 'feature', 'U4-D-NM': 'feature + norm-match', 'U4-E': 'labelled cases only',
         'G2': 'aligned', 'G2b': 'aligned (norm-matched)', 'G3': 'orthogonal', 'G4': 'random orthogonal',
         'G5': 'conflict removed', 'G6': 'ratio held', 'DONOR-HI': 'donor λu=1.0', 'DONOR-LO': 'donor λu=0.1',
         'U7-Q0': 'natural (hidden pool)', 'U7-Q1': 'half of the errors fixed', 'U7-Q2': 'oracle targets',
         'U7-Q3': 'errors ×3', 'U7-Q4A': 'boundary errors', 'U7-Q4B': 'interior errors',
         'SUP-LGT': 'true labels, labelled cases', 'L1-A': 'λu=1.0 → 150', 'L1-B': 'λu=8 → 150',
         'SUP-TS': 'student as teacher', 'SUP-F10': 'teacher frozen @10%', 'SUP-F25': 'teacher frozen @25%',
         'SUP-VW': 'weak view only', 'SUP-P10': 'pool of 10', 'SUP-P50': 'pool of 50', 'SUP-P200': 'pool of 200'}
_ARMS = None


def arms():
    global _ARMS
    if _ARMS is None:
        _ARMS = A.arms_by_id()
    return _ARMS


def short(aid):
    if aid in SHORT:
        return SHORT[aid]
    a = arms().get(aid)
    return aid if a is None else (a.title if len(a.title) <= 34 else a.title[:33] + '…')


# ---------------------------------------------------------------------------
# accessors
# ---------------------------------------------------------------------------

def done_runs(runs, aid):
    """Completed runs of an arm that have a final EMA Dice."""
    if runs is None or not len(runs) or 'status' not in runs.columns:
        return pd.DataFrame()
    sub = runs[(runs.experiment_id == aid) & (runs.status == 'completed') & runs.final_ema.notna()]
    return sub


def seed_vals(runs, aid):
    """{seed: mean final EMA over the completed replicates of that seed}"""
    d = done_runs(runs, aid)
    return {int(s): float(g.final_ema.astype(float).mean()) for s, g in d.groupby('seed')} if len(d) else {}


def vals(runs, aid):
    return list(seed_vals(runs, aid).values())


def of(table, aid):
    """Rows of a per-epoch table that belong to an arm (empty frame if none)."""
    if table is None or not len(table) or 'experiment_id' not in table.columns:
        return pd.DataFrame()
    return table[table.experiment_id == aid]


def last_stat(table, aid, col):
    """(epoch, mean over seeds) of a per-epoch diagnostic column, taken at the
    last epoch each seed has reached."""
    sub = of(table, aid)
    if not len(sub) or col not in sub.columns or not sub[col].notna().any():
        return None, np.nan
    per = {}
    for s, g in sub[sub[col].notna()].groupby('seed'):
        g = g.sort_values('epoch')
        per[int(s)] = (int(g.epoch.iloc[-1]), float(g[col].iloc[-1]))
    if not per:
        return None, np.nan
    return min(v[0] for v in per.values()), float(np.mean([v[1] for v in per.values()]))


def _fmt4(x):
    x = AN._f(x)
    return '—' if not np.isfinite(x) else '%.4f' % x


def _pct(x):
    x = AN._f(x)
    return '—' if not np.isfinite(x) else '%.1f%%' % (100 * x)


def _table(header, rows):
    return ['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)] + \
        ['| ' + ' | '.join('' if c is None else str(c) for c in r) + ' |' for r in rows]


# ---------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------

class Plots:
    """The 16 figures of the study. A figure without data is listed as pending."""

    def __init__(self, out, data):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        self.plt, self.out, self.d = plt, out, data
        self.dir = os.path.join(out, 'figures')
        os.makedirs(self.dir, exist_ok=True)
        self.made, self.pending = [], []

    def save(self, name, caption, fig=None):
        if fig is None:
            self.plt.close('all')
            self.pending.append(name)
            return None
        fig.savefig(os.path.join(self.dir, name + '.png'), dpi=140, bbox_inches='tight')
        fig.savefig(os.path.join(self.dir, name + '.pdf'), bbox_inches='tight')
        self.plt.close(fig)
        self.made.append((name, caption))
        return name

    def seed_legend(self, ax):
        hs = [self.plt.Line2D([], [], marker='o', linestyle='none', color=c, label=f'seed {s}')
               for s, c in SEED_COLOR.items()]
        ax.legend(handles=hs, fontsize=7, ncol=3, loc='lower right')

    def bars(self, name, aids, title, caption, refs=(), col=None, ylabel='final EMA Dice', need=None):
        """Bar = mean over seeds, one dot per seed. `need` (default: every arm
        that is not an existing reference) must have data, else the figure is
        pending: references alone are not a result."""
        plt, runs = self.plt, self.d['runs']
        have = [a for a in aids if vals(runs, a)]
        need = list(need) if need is not None else [a for a in aids if a not in REFERENCES]
        if not have or not any(a in have for a in need):
            return self.save(name, caption)
        fig, ax = plt.subplots(figsize=(max(5.0, 1.1 * len(have) + 2.4), 4.4))
        for i, aid in enumerate(have):
            if col is None:
                v = np.array(vals(runs, aid))
                ax.bar(i, v.mean(), color='#9ecae1', edgecolor='#3182bd')
                pts = seed_vals(runs, aid)
            else:
                pts = {int(s): float(x) for s, x in done_runs(runs, aid).groupby('seed')[col].mean().items()
                       if np.isfinite(x)}
                v = np.array(list(pts.values()))
                ax.bar(i, v.mean(), color=( '#fdd0a2' if v.mean() >= 0 else '#fc9272'), edgecolor='#e6550d')
            for s, x in pts.items():
                ax.plot(i, x, 'o', color=SEED_COLOR.get(s, 'k'), ms=6, zorder=3)
        if col is None:
            for r in refs:
                v = vals(runs, r)
                if v:
                    ax.axhline(np.mean(v), ls='--', lw=1, color='#888888')
                    ax.text(len(have) - 0.5, np.mean(v), f' {short(r)}', fontsize=7, color='#888888',
                            va='bottom', ha='right')
        ax.set_xticks(range(len(have)))
        ax.set_xticklabels([short(a) for a in have], rotation=25, ha='right', fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.set_ylabel(ylabel)
        ax.grid(axis='y', alpha=0.3)
        self.seed_legend(ax)
        fig.tight_layout()
        return self.save(name, caption, fig)

    def curves(self, name, aids, title, caption, vlines=(), donors=()):
        plt, c = self.plt, self.d['curves']
        have = [a for a in aids if len(of(c, a))]
        if not have or not any(a in have for a in aids if a not in REFERENCES):
            return self.save(name, caption)
        seeds = sorted(set(c[c.experiment_id.isin(have)].seed.astype(int)))
        fig, axes = plt.subplots(1, len(seeds), figsize=(4.3 * len(seeds), 3.9), squeeze=False)
        for ax, seed in zip(axes[0], seeds):
            for aid in list(donors) + have:
                g = c[(c.experiment_id == aid) & (c.seed == seed)].sort_values('epoch')
                if len(g):
                    ax.plot(g.epoch, g.ema, lw=2.4 if aid in donors else 1.4, ls='--' if aid in donors else '-',
                            color='#555555' if aid in donors else None, label=short(aid))
            for x in vlines:
                ax.axvline(x, color='k', ls=':', lw=1)
            ax.set_title(f'seed {seed}', fontsize=9)
            ax.set_xlabel('epoch')
            ax.set_ylabel('EMA Dice')
            ax.grid(alpha=0.3)
        axes[0][0].legend(fontsize=7)
        fig.suptitle(title, fontsize=10)
        fig.tight_layout()
        return self.save(name, caption, fig)

    # ---- individual figures ------------------------------------------------
    def f01(self):
        plt, runs = self.plt, self.d['runs']
        have = [(a, l) for a, l in DOSE if vals(runs, a)]
        if not have:
            return self.save('01_dose_response', 'λu 剂量—响应曲线')
        fig, ax = plt.subplots(figsize=(7, 4.4))
        lam, mean, lo, hi = [], [], [], []
        for aid, l in have:
            v = np.array(vals(runs, aid))
            lam.append(float(l)), mean.append(v.mean()), lo.append(v.min()), hi.append(v.max())
            for s, x in seed_vals(runs, aid).items():
                ax.plot(float(l), x, 'o', color=SEED_COLOR.get(s, 'k'), ms=5, alpha=0.85)
        ax.plot(lam, mean, 'k-', lw=1.5, label='mean over seeds')
        ax.fill_between(lam, lo, hi, color='k', alpha=0.08, label='min–max over seeds')
        ax.set_xscale('symlog', linthresh=0.1)
        ax.set_xlabel('λu')
        ax.set_ylabel('final EMA Dice')
        ax.set_title('λu dose–response (75 epochs, FLARE10)', fontsize=10)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        return self.save('01_dose_response',
                         'λu 剂量—响应：点为各 seed（同 seed 的重复取均值），黑线为均值，阴影为 seed 间极差', fig)

    def _two_panel(self, name, caption, left_specs, left_lab, right_col, right_lab, log_right):
        """(a) reference arms λu = 0.1 / 1 / 8: one line per (column, λu);
        (b) the U gradient as it is APPLIED in the intervention arms."""
        plt = self.plt
        pls, grd = self.d['pseudo_label'], self.d['gradient']
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
        ok = False
        for lam, aid, c in (('0.1', 'U4-R1', '#1b9e77'), ('1.0', 'U4-R2', '#d95f02'), ('8', 'U8-REF8', '#7570b3')):
            sub = of(pls, aid)
            cols = [col for col, _ in left_specs if len(sub) and col in sub.columns and sub[col].notna().any()]
            if not cols:
                continue
            ok = True
            g = sub.groupby('epoch')[cols].mean()
            for k, (col, lab) in enumerate(left_specs):
                if col in cols:
                    axes[0].plot(g.index, g[col], color=c, lw=1.3, ls='-' if k == 0 else '--',
                                 label=f'{lab} λu={lam}')
        axes[0].set_xlabel('epoch')
        axes[0].set_ylabel(left_lab)
        axes[0].grid(alpha=0.3)
        axes[0].set_title('(a) reference arms (sampled steps, mean over seeds)', fontsize=9)
        axes[0].legend(fontsize=6, ncol=2)
        for aid, c, ls in (('U4-R2', 'k', '--'), ('G2', '#66c2a5', '-'), ('G3', '#fc8d62', '-'),
                           ('G4', '#8da0cb', '-'), ('G5', '#e78ac3', '-'), ('G6', '#a6d854', '-')):
            sub = of(pls if aid == 'U4-R2' else grd, aid)
            if len(sub) and right_col in sub.columns and sub[right_col].notna().any():
                ok = True
                g = sub.groupby('epoch')[right_col].mean()
                axes[1].plot(g.index, g.values, color=c, ls=ls, lw=1.4,
                             label='natural (λu=1.0)' if aid == 'U4-R2' else short(aid))
        if log_right:
            axes[1].set_yscale('log')
        axes[1].axhline(0, color='k', lw=0.6)
        axes[1].set_xlabel('epoch')
        axes[1].set_ylabel(right_lab)
        axes[1].grid(alpha=0.3)
        axes[1].set_title('(b) the U gradient as applied (intervention arms; every step)', fontsize=9)
        if axes[1].get_legend_handles_labels()[0]:
            axes[1].legend(fontsize=7)
        else:
            axes[1].text(0.5, 0.5, 'pending: no intervention arm has finished an epoch yet',
                         ha='center', va='center', transform=axes[1].transAxes, fontsize=8, color='#999999')
        fig.tight_layout()
        return self.save(name, caption, fig if ok else None)

    def f06(self):
        plt, grd = self.plt, self.d['gradient']
        src = of(grd, 'DONOR-HI')
        parts = [g for g in PARTS if f'gl_ushare_{g}' in grd.columns]
        if not len(src) or not parts:
            return self.save('06_layerwise_gradient', '逐网络部件的 U/S 梯度范数比、余弦与冲突步比例')
        fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.6))
        ep = src.groupby('epoch')
        num, den = ep[[f'gl_norm_u_{g}' for g in parts]].mean(), ep[[f'gl_norm_s_{g}' for g in parts]].mean()
        for ax, m, title, cmap, v in (
                (axes[0], num / den.replace(0, np.nan), '‖hu,g‖ / ‖gs,g‖', 'viridis', (None, None)),
                (axes[1], ep[[f'gl_cos_{g}' for g in parts]].mean(), 'cos(gs,g, hu,g)', 'coolwarm', (-1, 1)),
                (axes[2], ep[[f'gl_conflict_{g}' for g in parts]].mean(),
                 'fraction of steps with gs,g · hu,g < 0', 'magma', (0, 1))):
            im = ax.imshow(m.to_numpy().T, aspect='auto', origin='lower', cmap=cmap,
                           extent=[m.index.min(), m.index.max(), -0.5, len(parts) - 0.5], vmin=v[0], vmax=v[1])
            ax.set_yticks(range(len(parts)))
            ax.set_yticklabels(parts, fontsize=8)
            ax.set_xlabel('epoch')
            ax.set_title(title, fontsize=9)
            fig.colorbar(im, ax=ax, shrink=0.85)
        fig.tight_layout()
        return self.save('06_layerwise_gradient',
                         '逐网络部件的 U/S 梯度范数比、余弦与冲突步比例（供体 λu=1.0，各 seed 平均）', fig)

    def f11(self):
        plt, r = self.plt, self.d['runs']
        q = ['U7-Q0', 'U7-Q1', 'U7-Q2', 'U7-Q3', 'U7-Q4A', 'U7-Q4B']
        sub = r[r.experiment_id.isin(q) & (r.status == 'completed') & r.pl_sel_acc_end.notna()] if len(r) else r
        if not len(sub):
            return self.save('11_quality_vs_dice', '伪标签质量（掩码内实测准确率）与最终 Dice')
        fig, ax = plt.subplots(figsize=(6.8, 4.5))
        for aid in q:
            g = sub[sub.experiment_id == aid]
            if len(g):
                ax.plot(g.pl_sel_acc_end.astype(float), g.final_ema.astype(float), 'o', ms=8, label=short(aid))
                for _, row in g.iterrows():
                    ax.annotate(str(int(row.seed))[-2:], (row.pl_sel_acc_end, row.final_ema), fontsize=7,
                                xytext=(4, 3), textcoords='offset points')
        ax.set_xlabel('pseudo-label accuracy inside the selection (teacher, end of training, GT-verified)')
        ax.set_ylabel('final EMA Dice')
        ax.set_title('Pseudo-label quality vs final Dice (hidden-label pool)', fontsize=10)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
        fig.tight_layout()
        return self.save('11_quality_vs_dice', '掩码内伪标签准确率（GT 实测）与最终 Dice；标注为 seed 末两位', fig)

    def f15(self):
        plt, pc = self.plt, self.d['per_class']
        if not len(pc):
            return self.save('15_per_organ_heatmap', '逐器官相对 λu=0.1 的 Dice 变化')
        base = of(pc, 'U4-R1')
        bmap = {(int(s), int(c)): float(v) for s, c, v in zip(base.seed, base.class_id, base.dice)}
        rows, names = [], []
        for arm in A.build_arms():
            aid = arm.id
            if aid == 'U4-R1' or not vals(self.d['runs'], aid):
                continue
            sub = of(pc, aid)
            if not len(sub):
                continue
            d = []
            for c in range(1, 14):
                vs = []
                for s, g in sub.groupby('seed'):
                    v = g[g.class_id == c].dice
                    if len(v) and (int(s), c) in bmap:
                        vs.append(float(v.iloc[0]) - bmap[(int(s), c)])
                d.append(100 * np.mean(vs) if vs else np.nan)
            if np.isfinite(d).any():
                rows.append(d)
                names.append(f'{aid}  {short(aid)}')
        if not rows:
            return self.save('15_per_organ_heatmap', '逐器官相对 λu=0.1 的 Dice 变化')
        m = np.array(rows)
        lim = float(np.nanmax(np.abs(m)))
        fig, ax = plt.subplots(figsize=(11.5, 0.42 * len(rows) + 1.6))
        im = ax.imshow(m, aspect='auto', cmap='RdBu_r', vmin=-lim, vmax=lim)
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels(names, fontsize=7)
        org = AN.organs()
        ax.set_xticks(range(13))
        ax.set_xticklabels([o[:10] for o in org[:13]], rotation=40, ha='right', fontsize=7)
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                if np.isfinite(m[i, j]):
                    ax.text(j, i, '%.1f' % m[i, j], ha='center', va='center', fontsize=6)
        ax.set_title('Per-organ ΔDice vs λu=0.1 of the same seed (Dice points, mean over seeds)', fontsize=9)
        fig.colorbar(im, ax=ax, shrink=0.7)
        fig.tight_layout()
        return self.save('15_per_organ_heatmap', '逐器官相对同 seed λu=0.1 的 Dice 变化（Dice 点）', fig)

    def all(self):
        self.f01()
        self.bars('02_corrupted_targets', ['U4-R0', 'U4-R1', 'U4-R2', 'U4-A', 'U4-A2', 'U4-B', 'U4-E'],
                  'Normal vs corrupted pseudo-labels (λu=1.0)',
                  '正常伪标签与被破坏的伪标签（跨图置换、半场平移、图内体素置换），以及只在标注例上做一致性；虚线为参照',
                  refs=('U4-R0', 'U4-R2'))
        self.bars('03_hard_soft_feature', ['U4-R0', 'U4-R1', 'U4-R2', 'U4-C', 'U4-D', 'U4-D-NM'],
                  'Hard vs soft targets vs feature consistency', '硬伪标签、软目标、特征一致性（含范数匹配版）',
                  refs=('U4-R0', 'U4-R2'))
        self._two_panel('04_grad_norms', '监督梯度与无监督梯度的范数轨迹（左，参考臂）；干预臂实际写入优化器的 U/S 范数比（右）',
                        [('grad_norm_l', '‖gs‖'), ('grad_norm_u', '‖λu·∇Lu‖')], 'L2 norm',
                        'grad_ratio_u_l', 'r = ‖hu‖ / ‖gs‖ (as applied)', True)
        self._two_panel('05_grad_cosine', 'gs 与 hu 的余弦轨迹（左，参考臂）；干预后实际写入的 h~u 与 gs 的余弦（右）',
                        [('grad_cos_lu', 'cos(gs, hu)')], 'cos(gs, hu)',
                        'grad_cos_after', 'cos(gs, h~u) (as applied)', False)
        self.f06()
        self.bars('07_gradient_arms', ['U4-R0', 'U4-R1', 'U4-R2', 'G2', 'G3', 'G4', 'G5', 'G6'],
                  'Natural vs aligned vs orthogonal vs random gradient',
                  '自然梯度与监督对齐、正交、随机正交、去冲突、比例控制（λu=1.0）', refs=('U4-R0', 'U4-R2'))
        self.curves('08_t1_lr_x_lambda', ['T1-A', 'T1-B', 'T1-C', 'T1-D'],
                    'T1: fork at epoch 52 × LR × λu',
                    '从 epoch 52 分叉：学习率（原始低值 / 恢复中期值）× λu（0.1 / 1.0）的 2×2 析因；灰虚线为供体 λu=1.0 自身的轨迹',
                    vlines=(52,), donors=('DONOR-HI',))
        self.curves('09_t2_state', ['T2-A', 'T2-B', 'T2-C', 'T2-D'],
                    'T2: matched intervention from the early / middle state of λu=0.1',
                    '从 λu=0.1 的早期（epoch 10）与中期（epoch 34）状态出发的等时长干预；灰虚线为供体 λu=0.1 自身的轨迹',
                    vlines=(10, 34), donors=('DONOR-LO',))
        self.curves('10_t3_teacher', ['T2-B', 'T3-A', 'T3-B'],
                    'T3: early student with a frozen early / middle teacher',
                    '早期 student 配冻结的早期 / 中期 teacher（12 个 epoch，恒定中期学习率）', vlines=(10,),
                    donors=('DONOR-LO',))
        self.f11()
        self.bars('12_boundary_interior', ['U7-Q0', 'U7-Q3', 'U7-Q4A', 'U7-Q4B'],
                  'Boundary vs interior pseudo-label errors (hidden-label pool)',
                  '等量的边界错误与内部错误，以及整体劣化（隐藏标注池，Diagnostic）', refs=('U7-Q0',))
        p = os.path.join(self.dir, '13_confidence_calibration.png')
        if os.path.exists(p):
            self.made.append(('13_confidence_calibration', '置信度—正确性校准（离线分析 confidence_analysis.py 生成）'))
        else:
            self.pending.append('13_confidence_calibration')
        self.curves('14_extended_training', ['L1-A', 'L1-B'],
                    'Extended training: 75 more epochs from the epoch-74 state',
                    '延长训练：从 epoch 74 的完整状态续训 75 个 epoch（λu=1.0 与 λu=8）；灰虚线为原 75 epoch 调度',
                    vlines=(74,), donors=('U4-R2', 'U8-REF8'))
        self.f15()
        self.bars('16_train_val_gap',
                  ['U4-R0', 'U4-R1', 'DOSE-0.5', 'U4-R2', 'DOSE-2', 'U8-REF4', 'U8-REF8', 'U4-A', 'U4-A2', 'U4-B',
                   'U4-C', 'U4-D', 'U4-D-NM', 'U4-E', 'G2', 'G3', 'G4', 'G5', 'G6', 'L1-A', 'L1-B'],
                  'Train − validation gap at the end of training (EMA)',
                  '训练集（3 个标注训练例）与验证集的 Dice 差（train − val）', col='gap_end',
                  ylabel='train Dice − val Dice', need=['U4-R0', 'U4-R1', 'U4-R2'])
        with open(os.path.join(self.dir, 'INDEX.md'), 'w') as fh:
            fh.write('# 图表索引\n\nPNG 与 PDF 同目录，全部由 `analyze_u_mech.py --plots` 从 `tables/` 生成；'
                     '尚无数据的图不画、只列在下面。\n\n')
            fh.write(''.join(f'- `{n}` — {c}\n' for n, c in self.made))
            if self.pending:
                fh.write('\n## 尚无数据（待实验完成）\n\n' + ''.join(f'- `{n}`\n' for n in self.pending))
        return self.made, self.pending


def make_figures(out, data, paired=None, tables=None):
    return Plots(out, data).all()


# ---------------------------------------------------------------------------
# per-arm records
# ---------------------------------------------------------------------------

def contrasts_of(paired, aid):
    """Rows of the paired table with the arm on either side."""
    if paired is None or not len(paired):
        return pd.DataFrame()
    hit = (paired.arm == aid) | (paired.reference == aid) | \
        paired.arm.astype(str).str.contains(r'[(\-]' + aid + r'[-)]', regex=True)
    return paired[hit]


def _hyp_rows(hyp, cids):
    if hyp is None or not len(hyp) or not cids:
        return pd.DataFrame()
    ev = hyp.evidence.map(lambda s: s if isinstance(s, str) else '')   # pandas 3 keeps NA as NA
    return hyp[ev.map(lambda s: any(f'{c}:' in s for c in cids))]


def arm_record(arm, data, paired, hyp, entry):
    runs, curves, pls, grd, targets = (data.get(k) for k in
                                        ('runs', 'curves', 'pseudo_label', 'gradient', 'targets'))
    aid = arm.id
    d = done_runs(runs, aid)
    seeds_done = sorted(seed_vals(runs, aid))
    full = len(seeds_done) >= len(A.SEEDS)
    pc = contrasts_of(paired, aid)
    rows = _hyp_rows(hyp, set(pc.contrast) if len(pc) else set())
    L = [f'# {aid} — {arm.title}', '',
         '*自动生成的实验记录。数字全部来自 `results/u_gain_mechanisms/tables/`；未完成的 run 不填任何数字。*', '',
         '## Experiment ID', '',
         f'`{aid}`（组 {arm.group}；命名空间：{arm.kind}；seed {", ".join(map(str, A.SEEDS))}）', '',
         '## Research Question', '', arm.question, '',
         '## Hypothesis', '', f'{arm.hypothesis}：{REG._hyp_text(arm.hypothesis)}', '',
         '## Motivation', '',
         '已有 U-gain 实验留下的问题、本臂要区分的解释，见 `docs/U_GAIN_MECHANISM_EXPERIMENT_DESIGN.md`；'
         f'预注册的主要比较：{arm.comparison}。', '',
         '## Intervention', '', arm.intervention, '',
         '## Controlled Variables', '', arm.controlled, '',
         '## Reference', '', arm.reference, '',
         '## Configuration', '',
         f'- 独立变量：{arm.independent}', f'- 因变量：{arm.dependent}', f'- 预算：{arm.budget}',
         f'- 初始 checkpoint：{arm.init}',
         f'- 依赖：{", ".join(f"{x} @ epoch {e}" for x, e in arm.deps) or "无"}',
         f'- 优先级 {arm.priority}；核心臂：{"是" if arm.core else "否"}；'
         f'{"**Oracle / Diagnostic 臂**；" if arm.oracle else ""}{"探索性" if arm.exploratory else "预注册"}',
         f'- 状态：**{entry["status"]}**（{", ".join(f"{k}: {v}" for k, v in entry["status_per_run"].items())}）']
    if arm.notes:
        L.append(f'- 备注：{arm.notes}')
    if entry.get('command'):
        cmd = entry['command']
        L += ['- 命令（seed 1026；其余 seed 只改 `--seed` 与目录）：', '', '```bash',
              cmd if len(cmd) < 1500 else cmd[:1500] + ' …', '```']
    L += [f'- run 目录规则：`{entry["run_dir_rule"]}`', '', '## Quantitative Results', '']
    if not len(d):
        L += ['尚无已完成的 run：不填任何数字。', '']
    else:
        L += _table(['seed', 'replica', '最终 epoch', '最终 EMA', 'best EMA', 'student', 'Dice AUC', 'train−val',
                     'GPU·h'],
                    [[int(x.seed), x.replica if isinstance(x.replica, str) and x.replica else 'r1',
                      '%.0f' % AN._f(x.final_epoch), _fmt4(x.final_ema),
                      _fmt4(x.best_ema), _fmt4(x.final_student), _fmt4(x.auc_ema), _fmt4(x.gap_end),
                      _fmt4(x.gpu_hours)] for _, x in d.sort_values(['seed', 'replica']).iterrows()])
        v = np.array(vals(runs, aid))
        L += ['', f'各 seed 均值 {_fmt4(v.mean())}，seed 间标准差 '
              f'{"%.4f" % v.std(ddof=1) if len(v) > 1 else "—"}，范围 [{_fmt4(v.min())}, {_fmt4(v.max())}]，'
              f'n = {len(v)} / {len(A.SEEDS)}。', '']
        if not full:
            L += ['seed 未齐：本记录中的数字只是过程性观察，不构成结论。', '']
        if len(pc):
            L += ['配对比较（同一 seed 内相减，最终 EMA Dice；参考臂的重复取均值）：', '']
            L += _table(['对比', '含义', 's1026', 's2026', 's1024', '均值', '判读'],
                        [[x.contrast, x.meaning, _fmt4(x.s1026), _fmt4(x.s2026), _fmt4(x.s1024), _fmt4(x['mean']),
                          x.level] for _, x in pc.iterrows()])
            L.append('')
    L += ['## Training Dynamics', '']
    if len(d) and curves is not None and len(curves):
        dep = arm.deps[0][0] if arm.deps else None
        for seed in seeds_done:
            first = curves.replica.isna() | (curves.replica.astype(str) == '')     # the first replicate
            g = curves[(curves.experiment_id == aid) & (curves.seed == seed) & first].sort_values('epoch')
            if len(g) < 3:
                continue
            e, y = g.epoch.to_numpy(), g.ema.to_numpy(dtype=float)
            tail = y[e > e.max() - 10]
            if len(tail) > 1:
                dy = tail[-1] - tail[0]
                state = '仍在上升' if dy > 0.004 else ('基本平稳' if abs(dy) <= 0.004 else '下降')
                nrep = int((runs[(runs.experiment_id == aid) & (runs.seed == seed)]['status'] == 'completed').sum())
                L.append(f'- seed {seed}{"（重复 r1；同 seed 另有 r2）" if nrep > 1 else ""}：EMA Dice 从 epoch {int(e[0])} 的 '
                         f'{_fmt4(y[0])} 到 epoch {int(e.max())} 的 {_fmt4(y[-1])}；最后 10 个 epoch 变化 {dy:+.4f}（{state}）。')
            if dep:
                dg = curves[(curves.experiment_id == dep) & (curves.seed == seed)].sort_values('epoch')
                same, at_fork = dg[dg.epoch == e.max()], dg[dg.epoch == e[0] - 1]
                if len(same):
                    L.append(f'  - 对照：供体 `{dep}`（同 seed）在 epoch {int(e.max())} 的 EMA Dice 为 '
                             f'{_fmt4(same.ema.iloc[0])}，分支 − 供体 = {_fmt4(y[-1] - AN._f(same.ema.iloc[0]))}'
                             + (f'；分叉前一刻（epoch {int(e[0]) - 1}）供体为 {_fmt4(at_fork.ema.iloc[0])}。'
                               if len(at_fork) else '。'))
        L.append('')
    else:
        L += ['待实验完成。', '']
    L += ['## Gradient Analysis', '']
    gl = []
    if len(d):
        for _, x in d.sort_values(['seed', 'replica']).iterrows():
            if np.isfinite(AN._f(x.grad_ratio_end)):
                rep = x.replica if isinstance(x.replica, str) and x.replica else 'r1'
                parts = [f'r = ‖λu·∇Lu‖ / ‖∇Ls‖ 中段均值 {_fmt4(x.grad_ratio_mid)}、末段 {_fmt4(x.grad_ratio_end)}',
                         f'cos(gs, hu) 中段 {_fmt4(x.grad_cos_mid)}、末段 {_fmt4(x.grad_cos_end)}']
                for val, text in ((x.grad_conflict_end, '冲突步（gs·hu < 0）比例'),
                                  (x.update_norm_mean, '平均更新范数'), (x.lambda_eff_mean, '干预后的有效 λ'),
                                  (x.degenerate_frac, '退化投影比例')):
                    if np.isfinite(AN._f(val)) and AN._f(val) != 0:
                        parts.append(f'{text} {_pct(val) if val is x.grad_conflict_end or val is x.degenerate_frac else _fmt4(val)}')
                gl.append(f'- seed {int(x.seed)} / {rep}：' + '；'.join(parts) + '。')
        g = of(grd, aid)
        if len(g):
            e = int(g.epoch.max())
            row = g[g.epoch == e]
            for name, col in (('Adam 度量下的 cos(gs, hu)', 'adam_cos_lu'), ('|hu| > |gs| 的参数比例', 'u_dominant_frac'),
                              ('与同一步硬 CE 的 U 梯度的余弦', 'cos_u_hard'),
                              ('与同一步硬 CE 的 U 梯度的范数比', 'norm_ratio_u_hard'),
                              ('student–teacher 特征余弦', 'feat_sim'), ('特征在格点间的方差', 'feat_var')):
                if col in g.columns and row[col].notna().any():
                    gl.append(f'- epoch {e}：{name} = {_fmt4(row[col].mean())}')
            if 'gl_ushare_head' in g.columns:
                sh = sorted(((k[len('gl_ushare_'):], AN._f(row[k].mean())) for k in g.columns
                             if k.startswith('gl_ushare_')), key=lambda t: -t[1])
                gl.append(f'- epoch {e} 的 U 梯度能量份额：' + '、'.join(f'{k} {100 * x:.0f}%' for k, x in sh[:5]))
                lo = sorted(((k[len('gl_cos_'):], AN._f(row[k].mean())) for k in g.columns
                             if k.startswith('gl_cos_') and np.isfinite(AN._f(row[k].mean()))), key=lambda t: t[1])
                if lo:
                    gl.append('- 余弦最低的部件：' + '、'.join(f'{k} {x:+.2f}' for k, x in lo[:3]))
    L += (gl + [''] if gl else (['λu=0：没有无监督梯度。', ''] if aid == 'U4-R0' else ['待实验完成。', '']))
    L += ['## Pseudo-label Analysis', '']
    pl = []
    p = of(pls, aid)
    if len(p):
        for col, name, pct in (('sel_rate', '选择率', True), ('conf_mean', '平均置信度', False),
                               ('conf_p10', '置信度 10% 分位', False), ('entropy_mean', '平均熵', False),
                               ('pseudo_fg_frac', '伪标签前景占比', True)):
            e, x = last_stat(p, aid, col)
            if e is not None:
                pl.append(f'- epoch {e}：{name} = {_pct(x) if pct else _fmt4(x)}')
        for col, name in (('pl_acc_selected', 'GT 实测的掩码内伪标签准确率'), ('pl_acc_all', 'GT 实测的全体积伪标签准确率')):
            if col in p.columns:
                e, x = last_stat(p, aid, col)
                if e is not None:
                    pl.append(f'- epoch {e}：{name} = {_pct(x)}（隐藏标注池）')
        e0, _ = last_stat(p, aid, 'selrate_c1')
        if e0 is not None:
            sub = p[p.epoch == e0]
            rates = {c: AN._f(sub[f'selrate_c{c}'].mean()) for c in range(1, 14) if f'selrate_c{c}' in sub.columns}
            pl.append(f'- epoch {e0} 被选中体素的类别构成（类别占全部选中体素的比例）：' + '、'.join(
                f'{AN.organs()[c - 1]} {100 * v:.1f}%' for c, v in sorted(rates.items(), key=lambda t: -t[1])[:5]
                if np.isfinite(v)) + '（注意：这是选择掩码的类别构成，不是各类别内部的选择率）')
    t = of(targets, aid)
    if len(t):
        e = int(t.epoch.max())
        row = t[t.epoch == e].iloc[0]
        if np.isfinite(AN._f(row.get('n_changed', np.nan))):
            pl.append(f'- 目标干预（epoch {e}）：每个探针 step 平均改变 {AN._f(row["n_changed"]):.0f} 个体素'
                      f'（有效体素 {AN._f(row["n_valid"]):.0f}）'
                      + (f'；前景中被改变 {_pct(row["n_fg_changed"] / row["n_fg_before"])}'
                         if AN._f(row.get('n_fg_before', 0)) > 0 else ''))
            if np.isfinite(AN._f(row.get('n_sel_usable', np.nan))) and AN._f(row.get('n_sel_usable', 0)) > 0:
                pl.append(f'- GT 校验：掩码内正确率 干预前 {_pct(row["n_sel_correct_before"] / row["n_sel_usable"])} → '
                          f'干预后 {_pct(row["n_sel_correct_after"] / row["n_sel_usable"])}')
        if np.isfinite(AN._f(row.get('soft_max_prob', np.nan))) and np.isfinite(AN._f(row.get('soft_kl_hard', np.nan))):
            pl.append(f'- 软目标：平均最大概率 {_fmt4(row["soft_max_prob"])}，KL(one-hot‖soft) = {_fmt4(row["soft_kl_hard"])}')
    L += (pl + [''] if pl else ['待实验完成（或本臂不记录伪标签统计）。', ''])
    L += ['## Interpretation', '']
    if len(rows):
        L += [f'- {x.question}（{x.question_id}）→ **{x.verdict}**：{x.reasoning}' for _, x in rows.iterrows()]
    elif not len(d):
        L.append('无结果，不解释。')
    else:
        L.append('该臂的配对比较尚未进入任何假设的判定规则；数值见上表。')
    L += ['', '## Alternative Explanations', '', arm.alternatives, '', '## Limitations', '',
          '- 训练循环不可逐位复现：同 seed 重复的 Dice 极差可达 0.0091，三个 seed 不足以支撑强的统计推断；'
          '0.0091 是噪声底，不是显著性阈值。',
          '- EMA 验证 Dice 每 2 个 epoch 测一次，相邻两点之间的波动未被观测。']
    if arm.oracle:
        L.append('- 本臂使用了无标注池的真实标注（Oracle / Diagnostic），不是可部署的半监督方法；'
                 '隐藏池只有 10 卷、来自有标注的同域数据。真实 2000 卷无标注池没有标注，其 Oracle 实验为 Blocked。')
    if arm.kind == 'shared':
        L.append('- 本臂与 U-gain 生产链共用同一个 run（命令逐字相同，谁先到谁跑）。')
    L += ['', '## Hypothesis Verdict', '']
    if len(rows) and len(d):
        text = '；'.join(f'{x.question_id} {x.verdict}' for _, x in rows.iterrows())
        L.append(text if full else 'seed 未齐，判定待定；当前规则输出：' + text)
    else:
        L.append(f'{entry["status"]}：待定。')
    L += ['', '## Follow-up', '',
          ('规则给出的后续：' + '；'.join(sorted({str(x.follow_up) for _, x in rows.iterrows()}))
           if len(rows) else '以分组报告的未解问题为准；不为丰富报告而追加实验。'), '']
    return '\n'.join(L) + '\n'


# ---------------------------------------------------------------------------
# group reports and the final report
# ---------------------------------------------------------------------------

def _status_line(e):
    return f'{e["status"]}（{", ".join(f"{k}: {v}" for k, v in e["status_per_run"].items())}）'


def write_reports(out, data, paired, tables, reg):
    runs = data['runs']
    hyp = tables.get('hyp')
    hyp = hyp if hyp is not None and len(hyp) else pd.DataFrame()
    entries = {e['id']: e for e in reg['experiments']}
    rec_dir = os.path.join(A.PROJECT_ROOT, 'reports', 'experiments')
    os.makedirs(rec_dir, exist_ok=True)
    for arm in A.build_arms():
        with open(os.path.join(rec_dir, f'{arm.id}.md'), 'w') as fh:
            fh.write(arm_record(arm, data, paired, hyp, entries[arm.id]))
    stamp = pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')
    for g, (fname, title, aids, figs) in GROUPS.items():
        L = [f'# {title}', '',
             f'> 自动生成（{stamp}）。数据来自 `results/u_gain_mechanisms/tables/`；逐臂记录见 '
             '`reports/experiments/<ID>.md`。未完成的 run 不填数字。', '',
             '## 1. 科学问题与当前判定', '']
        rows = hyp[hyp.hypothesis == HYP_OF[g]] if len(hyp) else hyp
        for _, x in rows.iterrows():
            L += [f'- **{x.question}**（{x.question_id}）→ **{x.verdict}**',
                  f'  - 证据：{x.evidence}', f'  - 理由：{x.reasoning}']
        L += ['', '## 2. 实验设计与流程', '',
              '设计与混杂控制：`docs/U_GAIN_MECHANISM_EXPERIMENT_DESIGN.md`；干预的算法定义与数值保护：'
              '`docs/U_GAIN_MECHANISM_ALGORITHM_SPEC.md`。流程：供体训练 → 从 checkpoint 分叉 → 逐臂训练 → '
              '每个 run 结束后重算配对比较与判定（`analyze_u_mech.py`）。', '',
              '## 3. 全部实验臂与结果', '',
              '| ID | 臂 | 状态 | n | s1026 | s2026 | s1024 | 均值 [min, max] | r 末段 | cos 末段 | train−val |',
              '|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|']
        for aid in aids:
            if aid not in entries:
                continue
            sv = seed_vals(runs, aid)
            v = np.array(list(sv.values()))
            dd = done_runs(runs, aid)
            col = lambda c: _fmt4(dd[c].astype(float).mean()) if len(dd) and dd[c].notna().any() else '—'  # noqa: E731
            L.append(f'| {aid} | {short(aid)} | {entries[aid]["status"]} | {len(v)} | '
                     + ' | '.join(_fmt4(sv.get(s, np.nan)) for s in A.SEEDS)
                     + f' | {_fmt4(v.mean()) if len(v) else "—"} [{_fmt4(v.min()) if len(v) else "—"}, '
                       f'{_fmt4(v.max()) if len(v) else "—"}] | {col("grad_ratio_end")} | {col("grad_cos_end")} | '
                     f'{col("gap_end")} |')
        L += ['', '## 4. 配对比较（同一 seed 内相减，最终 EMA Dice）', '',
              '| 对比 | 含义 | s1026 | s2026 | s1024 | 均值 | 判读 |', '|---|---|---:|---:|---:|---:|---|']
        sel = pd.DataFrame()
        if len(paired):
            sel = paired[paired.arm.isin(aids) | paired.reference.isin(aids)
                         | paired.arm.astype(str).map(lambda s: any(f'({a}-' in s or f'-{a})' in s for a in aids))]
        if len(sel):
            L += [f'| {x.contrast} | {x.meaning} | {_fmt4(x.s1026)} | {_fmt4(x.s2026)} | {_fmt4(x.s1024)} | '
                  f'{_fmt4(x["mean"])} | {x.level} |' for _, x in sel.iterrows()]
        else:
            L.append('| （尚无） | | | | | | |')
        L += ['', '## 5. 图表', '']
        for f in figs:
            if os.path.exists(os.path.join(out, 'figures', f + '.png')):
                L += [f'### {f}', '', f'![](figures/{f}.png)', '']
            else:
                L.append(f'- `{f}`：尚无数据，待实验完成。')
        L += ['', '## 6. 当前最合理的机制解释', '',
              '以第 1 节的判定为准；跨组的综合解释见 `U_GAIN_MECHANISM_FINAL_REPORT.md` 第 5 节。', '',
              '## 7. 仍不能解释的现象', '']
        inc = rows[rows.verdict == 'Inconclusive'] if len(rows) else rows
        L += ([f'- {x.question}（{x.question_id}）：{x.reasoning}' for _, x in inc.iterrows()] if len(inc)
              else ['- 无待定项。'])
        with open(os.path.join(out, fname), 'w') as fh:
            fh.write('\n'.join(L) + '\n')
    write_final(out, data, paired, tables, reg, hyp)


def write_final(out, data, paired, tables, reg, hyp):
    runs = data['runs']
    L = ['# U-gain 机制研究：结果总表（自动生成部分）', '',
         f'> 生成时间 {pd.Timestamp.now().strftime("%Y-%m-%d %H:%M")}。数据表：`tables/` 与 '
         '`U_GAIN_MECHANISM_RESULTS.xlsx`；逐臂记录：`reports/experiments/`；图：`figures/`。未完成的 run 不填数字。'
         '人工综合解释在第 5 节。', '', '## 0. 进度', '']
    if len(runs) and 'status' in runs.columns:
        st = runs.groupby(['group', 'status']).size().unstack(fill_value=0)
        L += ['| 组 | ' + ' | '.join(st.columns) + ' |', '|---|' + '---:|' * len(st.columns)]
        L += [f'| {g} | ' + ' | '.join(str(int(v)) for v in row.values) + ' |' for g, row in st.iterrows()]
    L += ['', '## 1. 已有基线（U-gain，只读）', '',
          '| λu | 最终 EMA（均值） | n | r 中段 | cos 中段 | train−val |', '|---:|---:|---:|---:|---:|---:|']
    for aid, lam in DOSE:
        dd = done_runs(runs, aid)
        if len(dd):
            m = lambda c: _fmt4(dd[c].astype(float).mean())  # noqa: E731
            L.append(f'| {lam} | {m("final_ema")} | {len(dd)} | {m("grad_ratio_mid")} | {m("grad_cos_mid")} | {m("gap_end")} |')
    L += ['', '## 2. 全部配对比较', '', '| 对比 | 含义 | s1026 | s2026 | s1024 | 均值 | 判读 |',
          '|---|---|---:|---:|---:|---:|---|']
    if paired is not None and len(paired):
        L += [f'| {x.contrast} | {x.meaning} | {_fmt4(x.s1026)} | {_fmt4(x.s2026)} | {_fmt4(x.s1024)} | '
              f'{_fmt4(x["mean"])} | {x.level} |' for _, x in paired.iterrows()]
    L += ['', '## 3. 科学假设证据表', '', '| 问题 | 假设 | 证据 | 判定 | 理由 | 后续 |',
          '|---|---|---|---|---|---|']
    if hyp is not None and len(hyp):
        L += [f'| {x.question} | {x.hypothesis} | {x.evidence} | **{x.verdict}** | {x.reasoning} | {x.follow_up} |'
              for _, x in hyp.iterrows()]
    L += ['', '## 4. 图表', '']
    fdir = os.path.join(out, 'figures')
    if os.path.isdir(fdir):
        L += [f'### {n[:-4]}\n\n![](figures/{n})\n' for n in sorted(os.listdir(fdir)) if n.endswith('.png')]
    L += ['## 5. 综合解释', '']
    syn = os.path.join(out, 'SYNTHESIS.md')
    L.append(open(syn).read() if os.path.exists(syn) else
             '（综合解释在各组核心实验的三个 seed 完成后写入 `SYNTHESIS.md`；在那之前不做结论。）')
    L += ['', '## 6. 计算开销', '', '| 组 | 臂 | run 数 | 已完成 | GPU·h | 峰值显存 GB |',
          '|---|---|---:|---:|---:|---:|']
    cost = tables.get('cost')
    if cost is not None and len(cost):
        L += [f'| {x.group} | {x.experiment_id} | {int(x.runs)} | {int(x.completed)} | {_fmt4(x.gpu_hours)} | '
              f'{_fmt4(x.peak_gb)} |' for _, x in cost.iterrows()]
    L += ['', '## 7. 失败与中断的 run', '']
    fails = tables.get('fails')
    if fails is not None and len(fails):
        L += ['| 臂 | seed | 状态 | 停止原因 | 目录 |', '|---|---:|---|---|---|']
        L += [f'| {x.experiment_id} | {x.seed} | {x.status} | {x.stop_reason} | `{x.run_dir}` |'
              for _, x in fails.iterrows()]
    else:
        L.append('无。')
    with open(os.path.join(out, 'U_GAIN_MECHANISM_FINAL_REPORT.md'), 'w') as fh:
        fh.write('\n'.join(L) + '\n')
