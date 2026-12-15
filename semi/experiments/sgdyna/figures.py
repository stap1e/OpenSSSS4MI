# Research Task SGDyna: the 8 main figures (PNG + PDF + CSV of the plotted
# values) and the auxiliary ones. Every panel is drawn from a result table;
# a panel without data is drawn as an empty frame labelled "NA: <reason>".
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from semi.experiments.sgdyna import config as C  # noqa: E402
from semi.experiments.sgdyna import tables as T  # noqa: E402

COL = {'encoder': '#1f77b4', 'bottleneck': '#ff7f0e', 'decoder': '#2ca02c', 'head': '#d62728',
       'L': '#1f77b4', 'H': '#d62728', 'V': '#2ca02c', 'REF': '#000000', 'D0': '#1f77b4', 'D1': '#ff7f0e',
       'D2': '#9467bd', 'D3': '#2ca02c', 'Full2000': '#1f77b4', 'pool200': '#ff7f0e', 'lpool10': '#2ca02c',
       'Full GT (L)': '#1f77b4', 'Masked GT (L)': '#17becf', 'Masked pseudo (L)': '#d62728', 'U': '#2ca02c',
       'Joint': '#7f7f7f', 'U2': '#2ca02c', 'Joint2': '#7f7f7f'}      # paired sets of Experiment P
CK_COL = {'ep10': '#9ecae1', 'ep34': '#4292c6', 'ep52': '#2171b5', 'ep74': '#08306b'}
LBL = dict(C0='C0 g_s', C1='C1 natural', C2='C2 P_s(g_u)', C2m='C2m P_s rescaled', C3='C3 P_perp(g_u)', C3m='C3m P_perp rescaled',
           C4='C4 random', C5='C5 G2 aligned', C6='C6 G5 no-conflict', C7='C7 G5 restored', C8='C8 G5 magnitude',
           S2='S2 held-out S', X0='X0 g_s', X_full='X full GT', X_masked_gt='X masked GT', X_masked_pl='X masked pseudo')


def _save(fig, name, csv):
    fig_dir = C.FIG_DIR
    os.makedirs(fig_dir, exist_ok=True)
    fig.savefig(os.path.join(fig_dir, name + '.png'), dpi=170, bbox_inches='tight')
    fig.savefig(os.path.join(fig_dir, name + '.pdf'), bbox_inches='tight')
    plt.close(fig)
    if csv is not None and len(csv):
        csv.to_csv(os.path.join(fig_dir, name + '.csv'), index=False)
    return os.path.join(fig_dir, name + '.png')


def _empty(ax, why):
    ax.text(0.5, 0.5, f'NA: {why}', ha='center', va='center', transform=ax.transAxes, color='#888888')
    ax.set_xticks([])
    ax.set_yticks([])


def _agg(df, keys, cols):
    g = df.groupby(keys)[cols]
    return pd.concat([g.mean().add_suffix('_mean'), g.std().add_suffix('_std')], axis=1).reset_index()


# ---------------------------------------------------------------------------
def fig1_recovery():
    a = T.a_batch()
    fig, axs = plt.subplots(2, 2, figsize=(10, 7.2))
    csv = pd.DataFrame()
    if len(a):
        d = _agg(a, ['ckpt', 'epoch', 'source'], ['norm_ratio', 'direction_recovery', 'projection_recovery',
                                                     'residual_coverage', 'voxel_coverage'])
        csv = d
        for ax, col, title in ((axs[0, 0], 'norm_ratio', 'Norm recovery  ||g_pseudo|| / ||g_full||'),
                               (axs[0, 1], 'direction_recovery', 'Cosine recovery  cos(g_pseudo, g_full)'),
                               (axs[1, 0], 'projection_recovery', 'Projection recovery  <g_pseudo, g_full> / ||g_full||^2'),
                               (axs[1, 1], 'residual_coverage', 'Residual coverage (solid) vs voxel coverage (dashed)')):
            for s in ('L', 'H', 'V'):
                x = d[d['source'] == s].sort_values('epoch')
                ax.errorbar(x['epoch'], x[f'{col}_mean'], yerr=x[f'{col}_std'], marker='o', color=COL[s],
                            label={'L': 'L: 10 labelled cases', 'H': 'H: 10 hidden-GT cases', 'V': 'V: validation cases'}[s],
                            capsize=3)
                if col == 'residual_coverage':
                    ax.plot(x['epoch'], x['voxel_coverage_mean'], '--', color=COL[s], alpha=0.6)
            ax.set_title(title, fontsize=10)
            ax.set_xlabel('training epoch of the fixed state')
            ax.grid(alpha=0.3)
        axs[0, 0].set_ylim(bottom=0)
        axs[1, 0].set_ylim(bottom=0)
        axs[1, 1].set_ylim(0, 1.02)
        axs[0, 0].legend(fontsize=8)
        axs[1, 1].plot([], [], '--', color='gray', label='voxel coverage')
        axs[1, 1].legend(fontsize=8)
    else:
        for ax in axs.ravel():
            _empty(ax, 'Experiment A has not produced results')
    fig.suptitle('Figure 1. Counterfactual gradient recovery of the FixMatch pseudo-label gradient '
                 '(mean +- s.d. over 16 batches per state and source)', fontsize=11)
    fig.tight_layout()
    return _save(fig, 'fig1_counterfactual_gradient_recovery', csv)


def fig2_missing_error():
    t = T.t09()
    fig, axs = plt.subplots(2, 2, figsize=(10, 7.2))
    csv = pd.DataFrame()
    if len(t) and 'level' in t:
        d = t[(t['level'] == 'batch')]
        d = _agg(d, ['ckpt', 'epoch', 'source'], ['missing_over_full', 'error_over_full', 'cos_missing_error',
                                                     'cos_missing_v', 'cos_error_v', 'cos_full_v', 'cos_pseudo_v'])
        csv = d
        cks = sorted(d['epoch'].unique())
        w = 0.26
        for ax, col, title in ((axs[0, 0], 'missing_over_full', '||g_missing|| / ||g_full||'),
                               (axs[0, 1], 'error_over_full', '||g_error|| / ||g_full||'),
                               (axs[1, 0], 'cos_missing_error', 'cos(g_missing, g_error)'),
                               (axs[1, 1], None, 'first-order alignment with the validation gradient g_V')):
            for i, s in enumerate(('L', 'H', 'V')):
                x = d[d['source'] == s].set_index('epoch').reindex(cks)
                if col:
                    ax.bar(np.arange(len(cks)) + (i - 1) * w, x[f'{col}_mean'], w, yerr=x[f'{col}_std'], color=COL[s],
                           label=s, capsize=2)
                else:
                    for j, (c, ls) in enumerate((('cos_full_v', ''), ('cos_pseudo_v', ''), ('cos_missing_v', ''), ('cos_error_v', ''))):
                        ax.bar(np.arange(len(cks)) + (i - 1) * w + (j - 1.5) * 0.06, x[f'{c}_mean'], 0.06,
                               color=COL[s], alpha=0.35 + 0.2 * j,
                               label=f'{s}: ' + ['full', 'pseudo', 'missing', 'error'][j] if i == 0 else None)
            ax.set_xticks(range(len(cks)))
            ax.set_xticklabels([f'ep{int(e)}' for e in cks])
            ax.axhline(0, color='k', lw=0.6)
            ax.set_title(title, fontsize=10)
            ax.grid(alpha=0.3, axis='y')
        axs[0, 0].legend(fontsize=8)
        axs[1, 1].legend(fontsize=6, ncol=3)
    else:
        for ax in axs.ravel():
            _empty(ax, 'Experiment A has not produced results')
    fig.suptitle('Figure 2. Missing versus erroneous supervision: what confidence filtering removes and what '
                 'wrong pseudo-labels add', fontsize=11)
    fig.tight_layout()
    return _save(fig, 'fig2_missing_vs_erroneous_supervision', csv)


def fig3_spectrum():
    s = T.t12()
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.6))
    csv = pd.DataFrame()
    want = ['Full GT (L)', 'Masked GT (L)', 'Masked pseudo (L)', 'U2', 'Joint2']
    names = {'Full GT (L)': 'Full GT', 'Masked GT (L)': 'Masked GT', 'Masked pseudo (L)': 'Masked pseudo',
             'U2': 'Real U', 'Joint2': 'Joint'}
    d = s[(s['ckpt'] == 'ep34') & (s['set'].isin(want))] if len(s) and 'set' in s else pd.DataFrame()
    if len(d):
        csv = d
        cols = [f'spectrum_{i}' for i in range(10)]
        for r in d.itertuples():
            axs[0].semilogy(range(1, 11), [max(float(getattr(r, c)), 1e-12) for c in cols], marker='o',
                            color=COL.get(r.set, None), label=names.get(r.set, r.set))
        axs[0].set_xlabel('eigenvalue index of the centred covariance (K = 32 batches of 2 crops)')
        axs[0].set_ylabel('share of covariance trace')
        axs[0].set_title('Covariance spectrum at epoch 34', fontsize=10)
        axs[0].legend(fontsize=8)
        e = s[s['set'].isin(want) & (s['source_table'].astype(str).str.contains('Experiment P'))]
        for i, st in enumerate(want):
            x = e[e['set'] == st].sort_values('epoch')
            axs[1].plot(x['epoch'], x['effective_rank'], marker='o', color=COL.get(st, None), label=names[st])
        axs[1].axhline(31, color='gray', ls='--', lw=0.8)
        axs[1].text(10, 30, 'isotropic random reference (K - 1 = 31)', fontsize=7, color='gray', va='top')
        axs[1].set_ylabel('effective rank  (sum L)^2 / sum L^2')
        axs[1].set_xlabel('training epoch of the fixed state')
        axs[1].set_title('Effective rank of the centred gradients', fontsize=10)
        axs[1].legend(fontsize=8)
    else:
        _empty(axs[0], 'Experiment P (paired sets) has not produced results')
        _empty(axs[1], 'Experiment P (paired sets) has not produced results')
    for ax in axs:
        ax.grid(alpha=0.3)
    fig.suptitle('Figure 3. Gradient diversity spectrum: full GT, masked GT, masked pseudo-label and real '
                 'unlabeled gradients on one state', fontsize=11)
    fig.tight_layout()
    return _save(fig, 'fig3_gradient_diversity_spectrum', csv)


def fig4_novelty_utility():
    c = T._many(r'C_adamw_ep\d+\.csv')
    e = T._off('E_pool_summary.csv')
    fig, axs = plt.subplots(1, 2, figsize=(12, 5.2))
    csv = pd.DataFrame()
    frames = []
    fam_of = lambda k: ('real U' if k == 'C1' else 'random (block-matched)' if k == 'C4' else 'real S (held-out)'  # noqa: E731
                        if k == 'S2' else 'counterfactual supervision' if k.startswith('X_') else 'projection' if k != 'C0' else None)
    if len(c):
        # informative states only: at the final state every utility is about 1e-6 and carries no sign
        x = c[c['variant'].isin(['adamw', 'counterfactual']) & (c['ckpt'] != 'ep74') & c['candidate'].isin(
            ['C1', 'C2', 'C3', 'C3m', 'C4', 'S2', 'X_full', 'X_masked_gt', 'X_masked_pl'])]
        d = _agg(x, ['ckpt', 'epoch', 'candidate'], ['novelty', 'marginal_utility_ce'])
        d['family'] = d['candidate'].map(fam_of)
        frames.append(d)
        for fam, mk in (('real U', 'o'), ('projection', 'v'), ('random (block-matched)', 's'), ('real S (held-out)', '^'),
                        ('counterfactual supervision', 'D')):
            for r in d[d['family'] == fam].sort_values('epoch').itertuples():
                axs[0].errorbar(r.novelty_mean, r.marginal_utility_ce_mean, yerr=r.marginal_utility_ce_std, fmt=mk,
                                color=CK_COL.get(r.ckpt, 'k'), capsize=2, ms=7 if r.ckpt == 'ep34' else 5,
                                alpha=1.0 if r.ckpt == 'ep34' else 0.55,
                                label=fam if r.ckpt == 'ep34' else None)
                if r.ckpt == 'ep34':                      # labels for the middle state only (the others are the same markers)
                    axs[0].annotate(r.candidate, (r.novelty_mean, r.marginal_utility_ce_mean), fontsize=7, xytext=(5, 4),
                                    textcoords='offset points')
        axs[0].axhline(0, color='k', lw=0.6)
        axs[0].set_xlabel('novelty outside the supervised subspace (energy fraction)', fontsize=9)
        axs[0].set_ylabel('AdamW marginal utility (validation CE)', fontsize=9)
        axs[0].set_title('one AdamW step per group, mean +- s.d. of 8 groups\n(colour = state epoch 10 / 34 / 52; labels: epoch 34)',
                         fontsize=9)
        handles, labels = axs[0].get_legend_handles_labels()
        by = dict(zip(labels, handles))
        ep = [plt.Line2D([], [], color=CK_COL[k], marker='o', ls='none', label=f'epoch {k[2:]}') for k in ('ep10', 'ep34', 'ep52') if k in CK_COL]
        axs[0].legend(list(by.values()) + ep, list(by.keys()) + [h.get_label() for h in ep], fontsize=7, loc='lower right')
        csv = d
    else:
        _empty(axs[0], 'Experiment C has not produced results')
    if len(e):
        x = e.copy()
        scaled = 'adamw_scaled_utility_ce_mean' in e and e['adamw_scaled_utility_ce_mean'].notna().all()
        col = 'adamw_scaled_utility_ce_mean' if scaled else 'adamw_marginal_utility_ce_mean'
        err = 'adamw_scaled_utility_ce_std' if scaled else 'adamw_marginal_utility_ce_std'
        frames.append(x.assign(ckpt='ep74 (seed 1026)', candidate=x['pool']))
        for r in x.itertuples():
            axs[1].errorbar(r.d_new, getattr(r, col), yerr=getattr(r, err), fmt='*', ms=14, color=COL.get(r.pool, 'k'), capsize=3)
            axs[1].annotate(f'{r.pool} ({int(r.n_cases)} cases)', (r.d_new, getattr(r, col)), fontsize=7, xytext=(6, 4), textcoords='offset points')
        axs[1].axhline(0, color='k', lw=0.6)
        axs[1].set_xlabel('novelty D_new (32 U batches of the pool)', fontsize=9)
        axs[1].set_ylabel('AdamW marginal utility at a common step norm', fontsize=9)
        axs[1].set_title('input pools, seed-1026 final state (mean +- s.d., 8 groups;\n'
                         'equal-step diagnostic, not an optimizer step of that state)', fontsize=9)
    else:
        _empty(axs[1], 'Experiment E has not produced results')
    for ax in axs:
        ax.grid(alpha=0.3)
    fig.suptitle('Figure 4. Novel gradient coverage and independent task utility', fontsize=11)
    fig.tight_layout()
    return _save(fig, 'fig4_novel_coverage_and_task_utility', pd.concat([csv] + frames[1:], ignore_index=True) if frames else csv)


def fig5_adamw():
    c = T._many(r'C_adamw_ep\d+\.csv')
    fig, axs = plt.subplots(2, 2, figsize=(12, 8))
    csv = pd.DataFrame()
    if len(c):
        x = c[c['variant'].isin(['adamw', 'counterfactual'])].copy()
        x['variant2'] = 'adamw'
        d = _agg(x, ['ckpt', 'epoch', 'candidate'], ['update_norm_ratio_vs_natural', 'marginal_utility_ce', 'net_correction',
                                                       'd_margin_fg', 'marginal_displacement_ratio'])
        csv = d
        order = ['C0', 'C1', 'C2', 'C2m', 'C3', 'C3m', 'C4', 'C5', 'C6', 'C7', 'C8', 'S2', 'X_full', 'X_masked_gt', 'X_masked_pl']
        d = d[d['candidate'].isin(order)]
        lab = [LBL.get(k, k) for k in order]
        for ax, col, title in ((axs[0, 0], 'update_norm_ratio_vs_natural', 'actual update norm / natural step'),
                               (axs[0, 1], 'net_correction', 'net corrected voxels (corrected - regressed)'),
                               (axs[1, 0], 'marginal_utility_ce', 'marginal utility: validation CE (mean +- s.d. over groups)'),
                               (axs[1, 1], 'd_margin_fg', 'true-class margin change (foreground)')):
            for j, ck in enumerate(('ep10', 'ep34', 'ep52', 'ep74')):
                y = d[d['ckpt'] == ck].set_index('candidate').reindex(order)
                ax.bar(np.arange(len(order)) + (j - 1.5) * 0.2, y[f'{col}_mean'], 0.2, color=CK_COL[ck], label=f'ep{ck[2:]}')
            ax.set_xticks(range(len(order)))
            ax.set_xticklabels(lab, rotation=40, ha='right', fontsize=7)
            ax.axhline(0, color='k', lw=0.6)
            ax.set_title(title, fontsize=9.5)
            ax.grid(alpha=0.3, axis='y')
        axs[0, 0].legend(fontsize=7, ncol=4)
    else:
        for ax in axs.ravel():
            _empty(ax, 'Experiment C has not produced results')
    fig.suptitle('Figure 5. Real AdamW counterfactual updates C0-C8 (+ held-out S and counterfactual supervision) '
                 'at four fixed states', fontsize=11)
    fig.tight_layout()
    return _save(fig, 'fig5_real_adamw_counterfactual_updates', csv)


def fig6_drift():
    from semi.experiments.sgdyna import collect as CL
    from semi.experiments.sgdyna import drift as DR
    from semi.experiments.sgdyna import endpoint_val_loss as VL
    curves = CL.d_curves()
    ep = DR.endpoint()
    noise = DR.noise_rows()
    fig, axs = plt.subplots(3, 2, figsize=(12, 11.6))
    csv = curves
    if len(curves):
        for arm in ('REF', 'D0', 'D1', 'D2', 'D3'):
            x = curves[(curves['arm'] == arm) & (curves['epoch'] >= 34) & (curves['epoch'] <= 46)].sort_values('epoch')
            if len(x):
                axs[0, 0].plot(x['epoch'], x['ema_dice'], marker='o' if arm != 'REF' else '', ls='-' if arm != 'REF' else '--',
                               color=COL[arm], label=f'{arm}' + (' (own continuation)' if arm == 'REF' else ''))
        axs[0, 0].set_xlabel('epoch')
        axs[0, 0].set_ylabel('validation EMA Dice (sliding window)')
        axs[0, 0].set_title('training curves of the branches (validation every 2 epochs)', fontsize=10)
        axs[0, 0].legend(fontsize=8, loc='lower right')
        e = ep.copy()
        ref44 = float(e['ref_ema_dice_ep44'].iloc[0]) if e['ref_ema_dice_ep44'].notna().any() else np.nan
        arms = [a for a in ('D0', 'D1', 'D2', 'D3')]
        vals = [float(e.loc[e['arm'] == a, 'final_ema_dice'].iloc[0]) for a in arms]
        reach = [int(e.loc[e['arm'] == a, 'endpoint_reached'].iloc[0]) for a in arms]
        axs[0, 1].bar(arms, [v if v == v else 0 for v in vals], color=[COL[a] for a in arms])
        for i, (v, r) in enumerate(zip(vals, reach)):
            axs[0, 1].text(i, (v if v == v else np.nanmean(vals)), ('NA' if v != v else f'{v:.4f}') + ('' if r else '\n(running)'),
                           ha='center', va='bottom', fontsize=8)
        if ref44 == ref44:
            axs[0, 1].axhline(ref44, color='k', ls='--', lw=0.9)
            axs[0, 1].text(3.4, ref44, f'REF ep44 {ref44:.4f}', fontsize=7, va='bottom', ha='right')
        lo = np.nanmin(vals + [ref44]) - 0.004
        axs[0, 1].set_ylim(lo, max(np.nanmax(vals + [ref44]) + 0.004, lo + 0.01))
        axs[0, 1].set_title('EMA Dice at the branch endpoint (epoch 44; last validated epoch if still running)', fontsize=10)
    else:
        _empty(axs[0, 0], 'no validation curve')
        _empty(axs[0, 1], 'no endpoint')

    # validation loss at the endpoint: the pass V on the saved epoch-44 states (the loop logged
    # none); shown as the paired difference to REF on the same validation cases, because the
    # absolute losses (about 0.035) differ far less than they vary between cases
    path = os.path.join(C.OUT_DIR, 'offline', VL.CASES_CSV)
    cases = pd.DataFrame()
    if os.path.exists(path):
        cases = pd.read_csv(path)
        if len(cases):
            have, _ = VL.done_pairs(path)
            cases = cases[[(a, m) in have for a, m in zip(cases['arm'], cases['model'])]]
    ref = cases[(cases['arm'] == 'REF') & (cases['model'] == 'ema')] if len(cases) else pd.DataFrame()
    if len(ref):
        ref = ref.set_index('case')
        arms = [a for a in ('D0', 'D1', 'D2', 'D3')
                if len(cases[(cases['arm'] == a) & (cases['model'] == 'ema')])]
        diffs = {}
        for col in ('ce_all', 'ce_fg'):
            for a in arms:
                x = cases[(cases['arm'] == a) & (cases['model'] == 'ema')].set_index('case')
                j = x[[col]].join(ref[[col]], rsuffix='_ref', how='inner').dropna()
                diffs[(col, a)] = (j[col] - j[f'{col}_ref']).to_numpy()
        spread = np.median(np.abs(np.concatenate([d for d in diffs.values() if len(d)]))) if diffs else np.nan
        scale = 10.0 ** np.floor(np.log10(spread)) if spread == spread and spread > 0 else 1.0
        for ax, col, what in ((axs[1, 0], 'ce_all', 'all voxels'), (axs[1, 1], 'ce_fg', 'annotated foreground voxels')):
            rng = np.random.RandomState(0)
            for i, a in enumerate(arms):
                d = diffs[(col, a)] / scale
                if not len(d):
                    continue
                ax.scatter(i + rng.uniform(-0.22, 0.22, len(d)), d, s=14, color=COL[a], alpha=0.75)
                ax.plot([i - 0.3, i + 0.3], [d.mean()] * 2, color='k', lw=2)
                ax.plot(i, np.median(d), marker='D', ms=5, color='white', markeredgecolor='k', zorder=4)
                ax.text(i, 1.02, f"{int((d > 0).sum())} above / {int((d < 0).sum())} below",
                        transform=ax.get_xaxis_transform(), fontsize=6.5, ha='center', va='bottom')
            ax.axhline(0, color='k', ls='--', lw=0.8)
            ax.set_yscale('symlog', linthresh=1.0)           # a few cases dominate: linear near 0, log far away
            ax.text(0.01, 0.03, f'REF {float(ref[col].mean()):.5f}\ndots: the {len(ref)} validation cases\nblack: their mean, '
                    'white diamond: median\nsymlog axis; above / below = cases against REF',
                    transform=ax.transAxes, fontsize=7, va='bottom', color='#444444',
                    bbox=dict(facecolor='white', alpha=0.85, edgecolor='none', pad=1.5))
            ax.set_xticks(range(len(arms)))
            ax.set_xticklabels(arms)
            ax.set_xlim(-0.5, len(arms) - 0.5)
            ax.set_ylabel(f'validation cross-entropy minus REF on the same case (x 1e{int(np.log10(scale)):+d})', fontsize=9)
            ax.set_title(f'validation loss at the endpoint (EMA, epoch 44): {what}', fontsize=10, pad=28)
        missing = [a for a in ('D0', 'D1', 'D2', 'D3') if a not in arms]
        if missing:
            for ax in (axs[1, 0], axs[1, 1]):
                ax.text(0.99, 0.97, f'NA: {", ".join(missing)}: epoch-44 state not measured yet (pass V)',
                        transform=ax.transAxes, fontsize=7, color='#888888', ha='right', va='top')
        keep = [c for c in cases.columns if c != 'checkpoint']
        csv = pd.concat([csv, cases[keep]], ignore_index=True) if len(csv) else cases[keep]
    else:
        _empty(axs[1, 0], 'the pass V (validation loss of the saved epoch-44 states) has not measured REF yet')
        _empty(axs[1, 1], 'the pass V (validation loss of the saved epoch-44 states) has not measured REF yet')

    if len(noise):
        n = noise[noise['epoch'] == 'all'].set_index('arm')
        csv = pd.concat([csv, n.reset_index()[['arm', 'epoch', 'realized_over_target', 'per_step_ratio_mean', 'per_step_ratio_p10',
                                               'per_step_ratio_median', 'per_step_ratio_p90', 'applied_u_norm_cv', 'coherence_u']]],
                        ignore_index=True)
        bars = [a for a in ('D0', 'D2', 'D3') if a in n.index]          # D1 applies no noise
        x = np.arange(len(bars))
        mean = np.array([float(n.loc[a, 'per_step_ratio_mean']) for a in bars])
        lo = np.array([float(n.loc[a, 'per_step_ratio_p10']) for a in bars])
        hi = np.array([float(n.loc[a, 'per_step_ratio_p90']) for a in bars])
        axs[2, 0].bar(x, mean, color=[COL[a] for a in bars], alpha=0.35, label='per-step mean (matched in expectation)')
        axs[2, 0].errorbar(x, mean, yerr=[np.maximum(mean - lo, 0), np.maximum(hi - mean, 0)], fmt='none', ecolor='k',
                           capsize=5, lw=1.0, label='p10-p90 of the per-step ratio')
        axs[2, 0].axhline(1.0, color='k', ls='--', lw=0.8)
        for b, mk in (('encoder', 'o'), ('bottleneck', 's'), ('decoder', '^'), ('head', 'D')):
            key = {'D3': f'd3_over_target_{b}', 'D2': f'd2_over_target_{b}', 'D0': f'real_anchor_over_target_{b}'}
            axs[2, 0].plot(x, [float(n.loc[a, key[a]]) for a in bars], mk, color=COL.get(b, 'k'), ls='none', label=f'{b} (ratio of sums)')
        axs[2, 0].set_xticks(x)
        axs[2, 0].set_xticklabels(bars)
        axs[2, 0].set_ylabel('applied noise energy / target energy')
        axs[2, 0].set_title('noise matching: energy equal in expectation, per-step spread differs', fontsize=10)
        axs[2, 0].legend(fontsize=7)
        arms2 = [a for a in ('D0', 'D1', 'D2', 'D3') if a in n.index]       # D1 applies the mean (no noise): its norm still varies
        x2 = np.arange(len(arms2))
        axs[2, 1].bar(x2, [n.loc[a, 'applied_u_norm_cv'] for a in arms2], color=[COL[a] for a in arms2],
                      label='CV of the applied U gradient norm (left axis)')
        ax2 = axs[2, 1].twinx()
        ax2.plot(x2, [n.loc[a, 'coherence_u'] for a in arms2], 'k--o', label='coherence of the K = 4 group (right axis)')
        ax2.set_ylim(0, 1)
        ax2.set_ylabel('group coherence  ||mean|| / mean of norms')
        axs[2, 1].set_xticks(x2)
        axs[2, 1].set_xticklabels(arms2)
        axs[2, 1].set_ylabel('coefficient of variation of the applied U gradient norm')
        axs[2, 1].set_title('what the optimizer received: variability of the U term', fontsize=10)
        h1, l1 = axs[2, 1].get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        axs[2, 1].legend(h1 + h2, l1 + l2, fontsize=7, loc='upper left')
    else:
        _empty(axs[2, 0], 'no gradient-group log')
        _empty(axs[2, 1], 'no gradient-group log')
    for ax in axs.ravel():
        ax.grid(alpha=0.3)
    fig.suptitle('Figure 6. Drift and diffusion intervention D0-D3 (10-epoch branches of the REF state at epoch 34)', fontsize=11)
    fig.tight_layout()
    return _save(fig, 'fig6_drift_and_diffusion_intervention', csv)


def fig7_pools():
    from semi.experiments.sgdyna import collect as CL
    from semi.experiments.sgdyna.reports_a import E_REF_RUN, E_REF_REPEAT
    e = T._off('E_pool_summary.csv')
    var = T._off('P_variation_ep34.csv')
    fig = plt.figure(figsize=(15, 8.4))
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 1.15])
    axs = np.empty((2, 4), dtype=object)
    for i in range(2):
        for j in range(4):
            axs[i, j] = fig.add_subplot(gs[i, j])
    csv = e
    pools = ['full2000', 'pool200', 'lpool10']
    label = {'full2000': 'Full2000 (2000 cases)', 'pool200': 'Pool200 (200 cases)', 'lpool10': 'LPool10 (10 cases)'}
    cols = [COL['Full2000'], COL['pool200'], COL['lpool10']]
    if len(e):
        x = e.set_index('pool')
        scaled = 'adamw_scaled_utility_ce_mean' in e and e['adamw_scaled_utility_ce_mean'].notna().all()
        for ax, col, title, nd in ((axs[0, 0], 'd_new', 'novelty outside the supervised subspace (D_new)', 3),
                                   (axs[0, 1], 'effective_rank', 'effective rank of 32 U gradients', 2),
                                   (axs[0, 2], 'mean_of_norms', 'mean norm of the U gradient', 5),
                                   (axs[0, 3], 'adamw_scaled_utility_ce_mean' if scaled else 'adamw_marginal_utility_ce_mean',
                                    ('AdamW marginal utility at one common step norm' if scaled else 'AdamW marginal utility (native step)'), 5)):
            vals = [x.loc[p, col] if p in x.index else np.nan for p in pools]
            if scaled and col.startswith('adamw_scaled'):
                ax.bar(range(3), vals, color=cols, yerr=[x.loc[p, 'adamw_scaled_utility_ce_std'] for p in pools], capsize=4)
            else:
                ax.bar(range(3), vals, color=cols)
            for i, v in enumerate(vals):
                if v == v:
                    ax.text(i, v, f'{v:.{nd}f}', ha='center', va='bottom' if v >= 0 else 'top', fontsize=8)
            ax.axhline(0, color='k', lw=0.6)
            ax.set_xticks(range(3))
            ax.set_xticklabels(['Full2000', 'Pool200', 'LPool10'], fontsize=8)
            ax.set_title(title, fontsize=9.5)
    else:
        for ax in axs.ravel()[:4]:
            _empty(ax, 'Experiment E has not produced results')
    # the two lower panels span two columns each: data variation (left) and the trained models (right)
    for j in range(4):
        fig.delaxes(axs[1, j])
    ax = fig.add_subplot(gs[1, 0:2])
    # 8.6: where the variance of the U gradient comes from (middle state, single crops)
    if len(var):
        fr = var.set_index('level')['fraction_of_total']
        parts = [('augmentation draws', fr.get('augmentation', np.nan), '#9ecae1'),
                 ('patch position inside the patient', fr.get('patch_content', np.nan), '#3182bd'),
                 ('patient identity beyond patches', fr.get('patient_content', np.nan), '#08306b')]
        left = 0.0
        for name, v, colr in parts:
            if v == v:
                ax.barh([0], [100 * v], left=left, color=colr, label=f'{name}: {100 * v:.1f} %')
                left += 100 * v
        ax.set_xlim(0, 100)
        ax.set_ylim(-0.6, 0.6)
        ax.set_yticks([])
        ax.set_xlabel('share of the variance trace of single-crop U gradients (%)')
        ax.set_title('data variation of the U gradient (REF, middle state): nested levels', fontsize=9.5)
        ax.legend(fontsize=8, loc='upper center', bbox_to_anchor=(0.5, -0.25), ncol=1)
    else:
        _empty(ax, 'data variation not measured')
    # the trained models: final EMA Dice where a run is finished, the curve so far where it still runs (epoch by epoch)
    ax = fig.add_subplot(gs[1, 2:4])
    tr, _ = T.t06()
    runs = [('natural run 1: Full2000 pool', E_REF_RUN), ('natural run 2: Full2000 pool', E_REF_REPEAT),
            ('Pool200 (random 200 volumes)', 'ug_FLARE10_s1026_pool200'),
            ('U on the 10 labelled cases (teacher targets)', 'ug_FLARE10_s1026_uonL_teacher'),
            ('hidden-GT pool, teacher targets', 'ug_FLARE10_s1026_gt_teacher'),
            ('hidden-GT pool, masked oracle', 'ug_FLARE10_s1026_gt_oracle'),
            # the data-pool arms the research lead restored on 2026-12-10 (not pre-specified arms of this task): dotted
            ('restored: Pool50 (random 50 volumes)', 'ug_FLARE10_s1026_pool50'),
            ('restored: Pool10 (random 10 volumes)', 'ug_FLARE10_s1026_pool10'),
            ('restored: U on the 10 labelled cases (ground-truth targets)', 'ug_FLARE10_s1026_uonL_gt')]
    curves = []
    drawn = 0
    if len(tr):
        # the two natural runs in black / gray dashes; the pool arms in the colour of their pool above
        st = {E_REF_RUN: ('#000000', (0, (5, 3))), E_REF_REPEAT: ('#7f7f7f', (0, (5, 3))),
              'ug_FLARE10_s1026_pool50': (COL['pool200'], (0, (1, 1))), 'ug_FLARE10_s1026_pool10': (COL['pool200'], (0, (1, 1))),
              'ug_FLARE10_s1026_uonL_gt': ('#9467bd', (0, (1, 1)))}
        cmap = {'ug_FLARE10_s1026_pool200': COL['pool200'], 'ug_FLARE10_s1026_uonL_teacher': '#9467bd',
                'ug_FLARE10_s1026_gt_teacher': '#8c564b', 'ug_FLARE10_s1026_gt_oracle': '#17becf'}
        for name, exp in runs:
            hit = tr[tr['experiment_id'].astype(str).str.endswith(exp)]
            if not len(hit) or not isinstance(hit.iloc[0]['run_dir'], str):
                continue
            m = CL.run_metrics(hit.iloc[0]['run_dir'])
            if not m['curve']:
                continue
            c = pd.DataFrame(m['curve'], columns=['epoch', 'ema_dice', 'student_dice'])
            c['run'] = name
            curves.append(c)
            color, ls = st.get(exp, (cmap.get(exp, '#1f77b4'), '-'))
            ax.plot(c['epoch'], c['ema_dice'], ls=ls, color=color, marker='o', ms=2.5, lw=1.6, markevery=6,
                    label=f'{name}: ' + (f'final {c["ema_dice"].iloc[-1]:.4f}' if str(m['status']) == 'COMPLETED'
                                         else f'running, epoch {int(c["epoch"].iloc[-1])}'))
            drawn += 1
    if drawn:
        ax.set_xlabel('epoch')
        ax.set_ylabel('validation EMA Dice (sliding window)')
        ax.set_title('trained models (seed 1026): finished runs show their final value, running arms their curve so far\n'
                     'dashed = the two natural runs (same-seed rerun reference); dotted = arms restored by the research lead',
                     fontsize=9)
        ax.legend(fontsize=7.5, loc='lower right')
        if len(curves):
            csv = pd.concat([csv, pd.concat(curves, ignore_index=True).assign(pool='trained model')], ignore_index=True)
    else:
        _empty(ax, 'no trained pool arm has validated yet')
    for ax in fig.axes:
        ax.grid(alpha=0.3)
    fig.suptitle('Figure 7. Data diversity to gradient diversity at the seed-1026 reference state '
                 '(32 batches of 4 crops per pool) and the trained pool arms', fontsize=11)
    fig.tight_layout()
    return _save(fig, 'fig7_data_diversity_to_gradient_diversity', csv)


def fig8_function():
    f = T._many(r'F_function_ep\d+\.csv')
    c = T._many(r'C_adamw_ep\d+\.csv')
    b = T.b_dist()
    fig, axs = plt.subplots(2, 2, figsize=(11, 8))
    csv = pd.DataFrame()
    if len(f):
        fs = f[f['variant'] == 'function_space']
        d = _agg(fs, ['ckpt', 'epoch'], ['functional_pairwise_cos_mean', 'functional_effective_rank',
                                         'cos_supervised_vs_natural_u_function', 'functional_novelty_vs_supervised_steps'])
        csv = d
        pu = b[b['set'] == 'U'][['ckpt', 'pairwise_cos_mean']].rename(columns={'pairwise_cos_mean': 'param_pair_cos'}) if len(b) else pd.DataFrame()
        d = d.merge(pu, on='ckpt', how='left')
        fc = 'functional_pairwise_cos_mean_mean'                       # _agg adds the _mean / _std suffixes
        axs[0, 0].plot(d['param_pair_cos'], d[fc], marker='o', color='#1f77b4')
        for r in d.itertuples():
            axs[0, 0].annotate(getattr(r, 'ckpt'), (r.param_pair_cos, getattr(r, fc)), fontsize=7, xytext=(4, 3), textcoords='offset points')
        lo = min(d['param_pair_cos'].min() if d['param_pair_cos'].notna().any() else 0, d[fc].min())
        hi = max(d['param_pair_cos'].max() if d['param_pair_cos'].notna().any() else 1, d[fc].max())
        axs[0, 0].plot([lo, hi], [lo, hi], 'k--', lw=0.7)
        axs[0, 0].set_xlabel('parameter-space pairwise cosine of the U components')
        axs[0, 0].set_ylabel('function-space pairwise cosine of their functional changes')
        axs[0, 0].set_title('parameter diversity versus functional diversity', fontsize=10)
        axs[0, 1].plot(d['epoch'], d['functional_effective_rank_mean'], marker='o', label='functional effective rank (U effects of 9 candidates)')
        axs[0, 1].plot(d['epoch'], d['cos_supervised_vs_natural_u_function_mean'], marker='s', label='cos(function of g_s step, function of U effect)')
        axs[0, 1].plot(d['epoch'], d['functional_novelty_vs_supervised_steps_mean'], marker='^', label='functional novelty of the U effect')
        axs[0, 1].text(0.02, 0.95, 'epoch 74: the step is 10^4 smaller (LR 8e-6)', transform=axs[0, 1].transAxes,
                        fontsize=7, color='#555555', va='top')
        axs[0, 1].set_xlabel('training epoch of the fixed state')
        axs[0, 1].set_title('functional effective rank and relation to the supervised step', fontsize=10)
        axs[0, 1].legend(fontsize=7)
    else:
        _empty(axs[0, 0], 'Experiment F has not produced results')
        _empty(axs[0, 1], 'Experiment F has not produced results')
    if len(c):
        x = c[c['variant'].isin(('adamw', 'counterfactual')) & (c['ckpt'] != 'ep74')]   # the final state carries no sign
        order = ['C1', 'C2', 'C3', 'C4', 'S2', 'X_full', 'X_masked_gt', 'X_masked_pl']
        d = _agg(x[x['candidate'].isin(order)], ['candidate'], ['correction_rate', 'regression_rate', 'd_margin_initially_wrong',
                                                               'd_margin_initially_correct'])
        xx = np.arange(len(order))
        axs[1, 0].bar(xx - 0.2, d.set_index('candidate').reindex(order)['correction_rate_mean'], 0.4, label='correction rate')
        axs[1, 0].bar(xx + 0.2, d.set_index('candidate').reindex(order)['regression_rate_mean'], 0.4, label='regression rate')
        axs[1, 0].set_xticks(xx)
        axs[1, 0].set_xticklabels([LBL.get(k, k) for k in order], rotation=30, ha='right', fontsize=7)
        axs[1, 0].set_title('initially wrong voxels: corrected versus regressed (one step; epochs 10 / 34 / 52)', fontsize=10)
        axs[1, 0].legend(fontsize=8)
        axs[1, 1].bar(xx - 0.2, d.set_index('candidate').reindex(order)['d_margin_initially_wrong_mean'], 0.4, label='initially wrong')
        axs[1, 1].bar(xx + 0.2, d.set_index('candidate').reindex(order)['d_margin_initially_correct_mean'], 0.4, label='initially correct')
        axs[1, 1].set_xticks(xx)
        axs[1, 1].set_xticklabels([LBL.get(k, k) for k in order], rotation=30, ha='right', fontsize=7)
        axs[1, 1].set_title('true-class margin change by initial correctness', fontsize=10)
        axs[1, 1].legend(fontsize=8)
        csv = pd.concat([csv, d], ignore_index=True)
    else:
        _empty(axs[1, 0], 'Experiment C has not produced results')
        _empty(axs[1, 1], 'Experiment C has not produced results')
    for ax in axs.ravel():
        ax.grid(alpha=0.3)
        ax.axhline(0, color='k', lw=0.5)
    fig.suptitle('Figure 8. Function-space expansion: does gradient diversity change the prediction function?', fontsize=11)
    fig.tight_layout()
    return _save(fig, 'fig8_function_space_expansion', csv)


# ---------------------------------------------------------------------------
def fig9_g5():
    from semi.experiments.sgdyna import g5_conflict as G5M
    grad, upd = G5M.g5_conflict()
    if not len(grad):
        fig, ax = plt.subplots(figsize=(6, 3))
        _empty(ax, 'no gradient log')
        return _save(fig, 'fig9_aux_g5_conflict', pd.DataFrame())
    fig, axs = plt.subplots(2, 2, figsize=(12, 7.5))
    gl = grad[grad['scope'] == 'global']
    csv = gl.copy()
    phases = ['early_0_9', '10_33', '34_53', 'late_54_74']
    labels = ['0-9', '10-33', '34-53', '54-74']
    col = {'REF': '#1f77b4', 'G5': '#ff7f0e'}
    x = np.arange(len(phases))
    for i, (c, title) in enumerate((('conflict_frequency', 'conflict frequency: cos(g_s, g_u) < 0'),
                                    ('removed_energy_ratio', 'removed energy ratio  sum norm(g_u)^2 C^2 / sum norm(g_u)^2'))):
        ax = axs.ravel()[i]
        for j, arm in enumerate(('REF', 'G5')):
            d = gl[(gl['arm'] == arm)].set_index('phase').reindex(phases)[c]
            ax.bar(x + (j - 0.5) * 0.38, d.values.astype(float), 0.36, color=col[arm],
                   label=f'{arm} (logged every {int(gl[gl["arm"] == arm]["log_step_iters"].iloc[0])} iters)')
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.legend(fontsize=8)
    bl = grad[(grad['scope'] == 'block') & (grad['arm'] == 'REF') & (grad['phase'] == 'all')]
    ax = axs.ravel()[2]
    ax.bar(range(len(bl)), bl['removed_energy_ratio'].astype(float), color='#d62728')
    ax.set_xticks(range(len(bl)))
    ax.set_xticklabels(bl['block'], rotation=45, ha='right', fontsize=7)
    ax.set_title('removed energy ratio by parameter block (REF, all epochs)', fontsize=10)
    ax = axs.ravel()[3]
    ax.axhline(0.0, color='k', lw=0.8)
    for j, (arm, c, mk, lab) in enumerate((('REF', 'joint_norm_change_formula_mean', 'o', 'REF: formula, all rows'),
                                           ('G5', 'joint_norm_change_formula_mean', 's', 'G5 arm: formula, all rows'),
                                           ('G5', 'joint_norm_change_formula_on_conflict_rows', '^', 'G5 arm: formula, conflict rows only'),
                                           ('G5', 'joint_norm_applied_over_natural', 'D', 'G5 arm: MEASURED applied / natural'))):
        if c not in gl:
            continue
        d = gl[gl['arm'] == arm].set_index('phase').reindex(phases)[c]
        ax.plot(x, d.values.astype(float), mk, color=col[arm] if arm == 'REF' else ('#2ca02c' if 'applied' in c else col[arm]),
                ls='-' if 'applied' in c else 'none', ms=7 if 'applied' in c else 5, label=lab)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel('relative change of the joint gradient norm')
    ax.set_title('joint norm ||g_s + g_u||: removal raises it slightly (formula = measurement)', fontsize=10)
    ax.legend(fontsize=7)
    for ax in axs.ravel():
        ax.grid(alpha=0.3, axis='y')
    fig.suptitle('Auxiliary figure. G5 conflict origin (sampled logs: REF every 100 iterations, G5 every 25)', fontsize=11)
    fig.tight_layout()
    return _save(fig, 'fig9_aux_g5_conflict', csv)


def fig10_curvature():
    g = T._off('G_curvature_ep34.csv')
    fig, axs = plt.subplots(1, 3, figsize=(14, 4))
    if len(g):
        cols = [c for c in ('curvature_s', 'curvature_step_scale', 'first_order_supervised', 'adamw_marginal_utility_ce',
                            'validation_risk_change_plus', 'linear_regime_residual') if c in g]
        d = _agg(g, ['direction'], cols)
        x = np.arange(len(d))
        order = ['g_s', 'g_u', 'u_parallel', 'u_perp', 'random']
        d = d.set_index('direction').reindex([o for o in order if o in set(d['direction'])]).reset_index()
        x = np.arange(len(d))
        axs[0].bar(x, d['curvature_s_mean'], 0.55, yerr=d['curvature_s_std'], capsize=3, color='#4292c6')
        axs[0].set_xticks(x)
        axs[0].set_xticklabels(d['direction'], fontsize=8)
        axs[0].set_yscale('log')
        axs[0].set_ylabel('v^T H_s v (unit v)')
        axs[0].set_title('local curvature of the supervised loss\n(float64 difference, step = eps/100)', fontsize=10)
        if 'curvature_step_scale_mean' in d:
            axs[1].bar(x, d['curvature_step_scale_mean'], 0.55, yerr=d['curvature_step_scale_std'], capsize=3, color='#1f77b4')
            axs[1].set_xticks(x)
            axs[1].set_xticklabels(d['direction'], fontsize=8)
            axs[1].set_yscale('log')
            axs[1].set_ylabel('second difference / eps^2')
            axs[1].set_title('same over one real AdamW step (eps = norm of the natural update;\nnot linear for every direction)', fontsize=10)
        axs[2].axhline(0, color='k', lw=0.6)
        axs[2].axvline(float(d.loc[d['direction'] == 'random', 'curvature_s_mean'].iloc[0]) if (d['direction'] == 'random').any() else np.nan,
                       color='gray', ls=':', lw=0.9, label='random direction')
        axs[2].errorbar(d['curvature_s_mean'], d['adamw_marginal_utility_ce_mean'], yerr=d['adamw_marginal_utility_ce_std'], fmt='o', capsize=3)
        for r in d.itertuples():
            axs[2].annotate(r.direction, (r.curvature_s_mean, r.adamw_marginal_utility_ce_mean), fontsize=7, xytext=(4, 3), textcoords='offset points')
        axs[2].set_xscale('log')
        axs[2].set_xlabel('local supervised curvature (low = weakly constrained)')
        axs[2].set_ylabel('AdamW marginal utility of g_s + v (validation CE)')
        axs[2].set_title('weak constraint versus one-step task utility\n(not evidence of escaping a minimum)', fontsize=10)
        axs[2].legend(fontsize=7)
        csv = d
    else:
        for ax in axs:
            _empty(ax, 'Experiment G has not produced results')
    for ax in axs:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    return _save(fig, 'fig10_aux_local_curvature', csv if len(g) else None)


def fig11_temporal():
    t = T._off('T_temporal.csv')
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    csv = None
    if len(t):
        d = t[t['level'] == 'displacement']
        ga = t[t['level'] == 'gradient_autocorrelation_unlabeled']

        def panel(ax, rows, xc, yc, xl, yl):
            """One point per (arm, interval); a cosine ranges over -1 .. 1, so the axes always cover that range."""
            pts = [(r[xc], r[yc], f"{r['arm']} {int(r['epoch_from'])}>{int(r['epoch_to'])}") for r in rows
                   if r[xc] == r[xc] and r[yc] == r[yc]]
            ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=34, color=[COL[p[2].split()[0]] for p in pts], zorder=3)
            _spread_labels(ax, pts)
            ax.axhline(0, color='k', lw=0.6)
            ax.axvline(0, color='k', lw=0.6)
            ax.set_xlim(-1.05, 1.05)
            ax.set_ylim(-1.05, 1.05)
            ax.set_xlabel(xl)
            ax.set_ylabel(yl)
        panel(axs[0], d.to_dict('records'), 'lagged_update_cosine', 'function_displacement_cosine_with_previous',
              'lagged update cosine (parameter space)', 'lagged function cosine')
        panel(axs[1], ga.to_dict('records'), 'mean_gradient_cosine', 'mean_batch_cosine',
              'cosine of the batch-mean U gradient across states', 'mean fixed-batch cosine of the U gradient')
        axs[1].set_title('gradient autocorrelation on fixed unlabelled batches', fontsize=10)
        axs[0].set_title('temporal coherence: two consecutive saved displacements', fontsize=10)
        arms = [a for a in ('REF', 'D0', 'D1', 'D2', 'D3') if a in set(t['arm'])]
        from matplotlib.lines import Line2D
        axs[0].legend([Line2D([], [], marker='o', ls='', color=COL[a]) for a in arms], arms, loc='upper left', fontsize=8)
        csv = pd.concat([d, ga], ignore_index=True)
    else:
        _empty(axs[0], 'Experiment (13.5) waits for the epoch-44 checkpoints')
        _empty(axs[1], 'Experiment (13.5) waits for the epoch-44 checkpoints')
    for ax in axs:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    return _save(fig, 'fig11_aux_temporal_coherence', csv)


def _spread_labels(ax, pts, fontsize=7):
    """A text next to every point, placed so that the labels avoid each other, the points and the
    axes border (greedy, in display coordinates, after the axes have their final position)."""
    fig = ax.figure
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    x0, y0, x1, y1 = ax.bbox.extents
    taken = [matplotlib.transforms.Bbox([[ax.transData.transform((x, y))[0] - 5, ax.transData.transform((x, y))[1] - 5],
                                         [ax.transData.transform((x, y))[0] + 5, ax.transData.transform((x, y))[1] + 5]])
             for x, y, _ in pts]                                      # the markers themselves
    cands = [(7, 5), (7, -8), (-7, 5), (-7, -8), (7, 16), (7, -19), (-7, 16), (-7, -19), (0, 15), (0, -18),
             (20, 5), (20, -8), (-20, 5), (-20, -8)]
    for x, y, text in pts:
        keep = None
        for dx, dy in cands:
            t = ax.annotate(text, (x, y), xytext=(dx, dy), textcoords='offset points', fontsize=fontsize,
                            ha='left' if dx > 2 else ('right' if dx < -2 else 'center'), va='bottom' if dy >= 0 else 'top')
            bb = t.get_window_extent(renderer=rend)
            inside = bb.x0 >= x0 + 2 and bb.x1 <= x1 - 2 and bb.y0 >= y0 + 2 and bb.y1 <= y1 - 2
            if inside and not any(bb.overlaps(o) for o in taken):
                keep = t
                taken.append(bb)
                break
            t.remove()
        if keep is None:                                              # crowded: the first candidate, with a leader line
            ax.annotate(text, (x, y), xytext=cands[0], textcoords='offset points', fontsize=fontsize, ha='left', va='bottom',
                        arrowprops=dict(arrowstyle='-', lw=0.5, color='#888888'))


def fig12_T_series():
    """T1-T6, the LR-interaction arms of the existing study: short branches (20 / 44 epochs), each
    shown as its difference to REF at the SAME epoch, never against the final REF value."""
    from semi.experiments.sgdyna.hypotheses import FLUCT_MAX, FLUCT_MEDIAN
    tr, _ = T.t06()
    fig, ax = plt.subplots(figsize=(10, 4.6))
    csv = pd.DataFrame()
    x = tr[tr['experiment_id'].astype(str).str.match(r'V2:T[1-6]$')] if len(tr) else pd.DataFrame()
    if len(x):
        x = x.assign(n=[int(str(e)[-1]) for e in x['experiment_id']]).sort_values('n')
        kind = {'T1': 'early, natural', 'T2': 'early, aligned', 'T3': 'middle, natural', 'T4': 'middle, aligned',
                'T5': 'middle low-LR, natural', 'T6': 'middle low-LR, aligned'}
        for r in x.to_dict('records'):
            k = str(r['experiment_id']).split(':')[1]
            d = 100 * float(r['delta_dice']) if r['delta_dice'] == r['delta_dice'] else np.nan
            if d == d:
                ax.bar(r['n'], d, color=('#1f77b4' if k in ('T1', 'T3', 'T5') else '#ff7f0e'))
            ax.text(r['n'], (d if d == d else 0), f'{kind[k]}\n{int(r["end_epoch"])} epochs\n' + (f'{d:+.2f}' if d == d else 'NA'),
                    ha='center', va='top' if d != d or d < 0 else 'bottom', fontsize=7.5)
        for y, lab in ((-100 * FLUCT_MEDIAN, f'-{100 * FLUCT_MEDIAN:.2f}: median same-seed rerun difference'),
                       (-100 * FLUCT_MAX, f'-{100 * FLUCT_MAX:.2f}: largest same-seed rerun difference')):
            ax.axhline(y, color='gray', ls='--' if 'median' in lab else ':', lw=0.9, label=lab)
        ax.axhline(0, color='k', lw=0.9)
        ax.set_xticks(x['n'])
        ax.set_xticklabels([str(e).split(':')[1] for e in x['experiment_id']])
        lo = min(100 * float(x['delta_dice'].min()), -100 * FLUCT_MAX) * 1.32      # leaves room for the labels
        ax.set_ylim(lo, max(100 * FLUCT_MAX * 0.6, 0.5))
        ax.set_ylabel('EMA Dice minus REF at the same epoch (points)')
        ax.set_title('T1-T6: LR-interaction arms (20 or 44 epochs; each against REF at its own last epoch; '
                     'natural blue, supervised-aligned orange)', fontsize=9.5)
        ax.legend(fontsize=7, loc='upper right')
        csv = x[['experiment_id', 'run_status', 'end_epoch', 'final_ema_dice', 'ref_ema_same_epoch', 'delta_dice',
                 'delta_dice_vs_ref_final']]
    else:
        _empty(ax, 'no T arm in the existing results')
    ax.grid(alpha=0.3, axis='y')
    fig.tight_layout()
    return _save(fig, 'fig12_aux_T_series_lr_interaction', csv)


def build_all():
    out = {}
    for name, fn in (('fig1', fig1_recovery), ('fig2', fig2_missing_error), ('fig3', fig3_spectrum), ('fig4', fig4_novelty_utility),
                     ('fig5', fig5_adamw), ('fig6', fig6_drift), ('fig7', fig7_pools), ('fig8', fig8_function),
                     ('fig9', fig9_g5), ('fig10', fig10_curvature), ('fig11', fig11_temporal), ('fig12', fig12_T_series)):
        try:
            out[name] = fn()
        except Exception as exc:                              # noqa: BLE001
            out[name] = f'FAILED: {type(exc).__name__}: {exc}'
            try:                                              # replace any old figure by an explicit notice
                fig, ax = plt.subplots(figsize=(8, 3))
                ax.axis('off')
                ax.text(0.5, 0.5, f'{name} FAILED\n{type(exc).__name__}: {exc}', ha='center', va='center', fontsize=11, color='red')
                _save(fig, NAMES[name], pd.DataFrame({'error': [out[name]]}))
            except Exception:                                 # noqa: BLE001
                pass
    return out


NAMES = {'fig1': 'fig1_counterfactual_gradient_recovery', 'fig2': 'fig2_missing_vs_erroneous_supervision',
         'fig3': 'fig3_gradient_diversity_spectrum', 'fig4': 'fig4_novel_coverage_and_task_utility',
         'fig5': 'fig5_real_adamw_counterfactual_updates', 'fig6': 'fig6_drift_and_diffusion_intervention',
         'fig7': 'fig7_data_diversity_to_gradient_diversity', 'fig8': 'fig8_function_space_expansion',
         'fig9': 'fig9_aux_g5_conflict', 'fig10': 'fig10_aux_local_curvature', 'fig11': 'fig11_aux_temporal_coherence',
         'fig12': 'fig12_aux_T_series_lr_interaction'}
