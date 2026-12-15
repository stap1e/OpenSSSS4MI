# Research Task SGDyna: the 26 result tables (CSV under
# results/structured_gradient_dynamics/tables/, then sheets of the Excel file).
#
# Every number comes from a run directory, an offline CSV or a log; nothing is
# typed in by hand. Missing results stay NA (never 0) with the reason in the
# `na_reason` column or in 26_Failures_Limitations.
import os
import re
import time

import numpy as np
import pandas as pd

from semi.experiments.sgdyna import collect as CL
from semi.experiments.sgdyna import config as C
from semi.experiments.sgdyna import drift as DR
from semi.experiments.sgdyna import g5_conflict as G5

OFFLINE = os.path.join(C.OUT_DIR, 'offline')
EPS = [c[0] for c in C.CHECKPOINTS]
SHEETS = ['01_Overview', '02_Queue_Status', '03_Experiment_Registry', '04_Historical_Reference', '05_Existing_U4_G_T',
          '06_Training_Results', '07_Per_Organ', '08_GT_Gradient_Recovery', '09_Missing_Error_Decomposition', '10_Region_ABCD',
          '11_Gradient_Distribution', '12_Covariance_Spectrum', '13_Gradient_Subspace', '14_Functional_Diversity',
          '15_Task_Utility', '16_AdamW_Virtual_Update', '17_G5_Conflict_Analysis', '18_Drift_Diffusion', '19_Noise_Matching',
          '20_Data_Pool_Diversity', '21_Temporal_Coherence', '22_Local_Curvature', '23_Capability_Expansion',
          '24_Hypothesis_Status', '25_Compute_Cost', '26_Failures_Limitations']


def _off(name):
    """An offline CSV as a DataFrame (empty when the diagnostic has not produced it yet)."""
    p = os.path.join(OFFLINE, name)
    if not os.path.exists(p):
        return pd.DataFrame()
    try:
        return pd.read_csv(p)
    except ValueError:
        return pd.DataFrame()


def _many(pattern):
    """All offline CSVs whose file name matches the pattern, concatenated."""
    if not os.path.isdir(OFFLINE):
        return pd.DataFrame()
    frames = []
    for f in sorted(os.listdir(OFFLINE)):
        p = os.path.join(OFFLINE, f)
        if re.fullmatch(pattern, f) and os.path.getsize(p) > 0:
            try:
                d = pd.read_csv(p)
            except ValueError:
                continue
            if len(d):
                frames.append(d)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _agg(df, keys, cols=None):
    """Mean, standard deviation and count over the groups of `keys` (numeric columns)."""
    if df is None or not len(df):
        return pd.DataFrame()
    cols = [c for c in (cols or df.columns) if c in df and c not in keys and pd.api.types.is_numeric_dtype(df[c])]
    g = df.groupby(keys, dropna=False)[cols]
    out = g.mean().add_suffix('_mean').reset_index()
    out = out.join(g.std().add_suffix('_std').reset_index(drop=True))
    out['n'] = g.size().values
    return out


# ---------------------------------------------------------------------------
# Experiment A
# ---------------------------------------------------------------------------

REC_KEYS = ['ckpt', 'epoch', 'source']
REC = ['voxel_coverage', 'residual_coverage', 'norm_ratio', 'direction_recovery', 'projection_recovery',
       'relative_gradient_error', 'teacher_acc_vox', 'teacher_acc_selected', 'norm_full', 'norm_pseudo', 'cos_full_v',
       'cos_pseudo_v', 'cos_selected_v', 'cos_error_v', 'cos_rand_v', 'cos_pseudo_ce_dice', 'err_full_regions',
       'err_full_split', 'err_full_minus_pseudo', 'err_fixmatch_vs_pseudo', 'err_ce_dice']


A_SETS = ('full', 'masked_gt', 'masked_pl')
# the first run of Experiment A split the pair key "overlap_<a>_<b>" at the last underscore, which
# cuts the set names themselves ("full_masked|gt"); the tables are corrected here where they are read
_A_FIX = {'full_masked|gt': 'full|masked_gt', 'full_masked|pl': 'full|masked_pl',
          'masked_gt_masked|pl': 'masked_gt|masked_pl',
          'gt|full_masked': 'masked_gt|full', 'pl|full_masked': 'masked_pl|full',
          'pl|masked_gt_masked': 'masked_pl|masked_gt'}


def a_full():
    """All rows of the Experiment A tables (batches, sets, overlaps) with readable set labels."""
    a = _many(r'A_counterfactual_ep\d+\.csv')
    if not len(a):
        return pd.DataFrame()
    a = a.copy()
    if 'set' in a:
        a['set'] = a['set'].astype(str).replace(_A_FIX)
    return a


def a_batch():
    a = a_full()
    if not len(a):
        return a
    return a[a['batch'] >= 0].copy()


def t08():
    a = a_batch()
    if not len(a):
        return pd.DataFrame([dict(na_reason='Experiment A has not produced results yet')])
    rec_cols = [c for c in ['voxel_coverage', 'residual_coverage', 'norm_ratio', 'direction_recovery', 'projection_recovery',
                            'relative_gradient_error', 'n_selected', 'n_vox', 'n_valid', 'teacher_acc_vox',
                            'teacher_acc_selected', 'norm_full', 'norm_pseudo', 'cos_full_v', 'cos_pseudo_v', 'cos_rand_v',
                            'cos_pseudo_ce_dice', 'err_full_regions', 'err_full_split', 'err_full_minus_pseudo',
                            'err_fixmatch_vs_pseudo', 'err_ce_dice'] if c in a]
    per = a[['ckpt', 'epoch', 'source', 'batch'] + rec_cols].copy()
    per.insert(0, 'level', 'batch')
    agg = _agg(a, REC_KEYS, rec_cols)
    agg.insert(0, 'level', 'summary (mean / std over batches)')
    out = pd.concat([per, agg], ignore_index=True)
    out['evidence_class'] = 'Causal intervention result (same-forward counterfactual); first-order alignment with g_V: local, plain-SGD diagnostic'
    return out


def t09():
    a = a_batch()
    if not len(a):
        return pd.DataFrame([dict(na_reason='Experiment A has not produced results yet')])
    a = a.copy()
    nf = a['norm_full'].where(a['norm_full'] > 0)
    a['missing_over_full'] = a['norm_missing'] / nf
    a['error_over_full'] = a['norm_error'] / nf
    a['error_over_pseudo'] = a['norm_error'] / a['norm_pseudo'].where(a['norm_pseudo'] > 0)
    a['selected_over_full'] = a['norm_selected'] / nf
    a['removed_by_filter_energy_frac'] = a['norm_missing'] ** 2 / nf ** 2
    a['error_energy_frac'] = a['norm_error'] ** 2 / nf ** 2
    a['conflict_origin_filtering_share'] = a['stage_filtering'] / (a['stage_filtering'] + a['stage_class_target']).replace(0, np.nan)
    cols = ['norm_missing', 'norm_error', 'norm_selected', 'missing_over_full', 'error_over_full', 'error_over_pseudo',
            'selected_over_full', 'removed_by_filter_energy_frac', 'error_energy_frac', 'dot_missing_error',
            'cos_missing_error', 'cosine_missing_full', 'cosine_error_full', 'cosine_selected_full', 'cos_full_v',
            'cos_pseudo_v', 'cos_selected_v', 'cos_missing_v', 'cos_error_v', 'dot_full_v', 'dot_pseudo_v',
            'dot_missing_v', 'dot_error_v', 'dot_ref_full', 'dot_ref_masked_gt', 'dot_ref_masked_pl', 'stage_filtering',
            'stage_class_target', 'sign_full', 'sign_masked_gt', 'sign_masked_pl', 'conflict_origin_filtering_share']
    cols = [c for c in cols if c in a]
    per = a[['ckpt', 'epoch', 'source', 'batch'] + cols].copy()
    per.insert(0, 'level', 'batch')
    agg = _agg(a, REC_KEYS, cols)
    agg.insert(0, 'level', 'summary (mean / std over batches)')
    out = pd.concat([per, agg], ignore_index=True)
    out['note'] = ('g_missing: GT gradient of the voxels the confidence gate rejects; g_error: what the selected '
                   'voxels add because the pseudo-label differs from GT; stage_filtering = full -> masked GT, '
                   'stage_class_target = masked GT -> masked pseudo, both dotted with another labelled batch')
    return out


def t10():
    r = _many(r'A_regions_ep\d+\.csv')
    if not len(r):
        return pd.DataFrame([dict(na_reason='Experiment A has not produced results yet')])
    cols = ['n_voxels', 'fraction', 'fg_fraction', 'sum_residual_gt', 'sum_residual_pl', 'norm_gt', 'cos_to_full',
            'projection_to_full', 'norm_pl', 'dot_v_gt', 'cos_v_gt']
    cols = [c for c in cols if c in r]
    per = r[['ckpt', 'epoch', 'source', 'batch', 'region'] + cols].copy()
    per.insert(0, 'level', 'batch')
    agg = _agg(r, ['ckpt', 'epoch', 'source', 'region'], cols)
    agg.insert(0, 'level', 'summary (mean / std over batches)')
    agg['region_definition'] = agg['region'].map(dict(A='selected & teacher correct', B='selected & teacher wrong',
                                                       C='rejected & teacher correct', D='rejected & teacher wrong'))
    return pd.concat([per, agg], ignore_index=True)


def a_sets():
    a = _many(r'A_counterfactual_ep\d+\.csv')
    if not len(a):
        return pd.DataFrame()
    s = a[a['level'] == 'set'].copy()
    s = s.rename(columns={'set': 'set_name', 'eff_rank': 'effective_rank', 'norm_eff_rank': 'normalized_effective_rank',
                          'cov_trace': 'covariance_trace', 'mean_norm': 'mean_gradient_norm', 'n': 'k'})
    s['source_table'] = 'Experiment A (16 batches of 2 crops, labelled-case patches through the U pipeline)'
    s['set'] = s['source'] + ':' + s['set_name'].map(dict(full='Full GT', masked_gt='Masked GT', masked_pl='Masked pseudo'))
    return s


# ---------------------------------------------------------------------------
# Experiments B and P
# ---------------------------------------------------------------------------

DIST_COLS = ['k', 'mean_gradient_norm', 'mean_of_norms', 'std_of_norms', 'min_norm', 'max_norm', 'pairwise_cos_mean',
             'pairwise_cos_std', 'pairwise_cos_min', 'pairwise_cos_max', 'covariance_trace', 'effective_rank',
             'normalized_effective_rank', 'uncentered_trace', 'uncentered_effective_rank', 'coherence', 'top1_share',
             'top3_share', 'top5_share', 'top10_share', 'mean_sq_over_second_moment'] + [f'spectrum_{i}' for i in range(10)] \
            + [f'unc_spectrum_{i}' for i in range(5)]


def b_dist():
    b = _many(r'B_distribution_ep\d+\.csv')
    if len(b):
        b = b.copy()
        b['source_table'] = 'Experiment B (32 batches of 4 crops)'
    return b


def p_sets():
    p = _many(r'P_sets_ep\d+\.csv')
    if not len(p):
        return pd.DataFrame()
    p = p.copy()
    p['source_table'] = 'Experiment P (32 batches of 2 crops, one state)'
    p['set'] = p['set'].map(lambda s: s.replace('FullGT', 'Full GT').replace('MaskedGT', 'Masked GT')
                            .replace('MaskedPL', 'Masked pseudo').replace('_L', ' (L)').replace('_H', ' (H)')
                            if isinstance(s, str) else s)
    return p


def t11():
    frames = []
    for df in (b_dist(), p_sets(), a_sets()):
        if len(df):
            keep = [c for c in ['ckpt', 'epoch', 'source_table', 'set', 'k', 'mean_gradient_norm', 'mean_of_norms',
                                'pairwise_cos_mean', 'pairwise_cos_min', 'covariance_trace', 'effective_rank',
                                'normalized_effective_rank', 'coherence', 'top1_share', 'top5_share', 'mean_norm',
                                'mean_sq_over_second_moment', 'heldout_recovery', 'd_new', 'd_mean', 'd_noise',
                                'mean_utility_cos', 'member_mean_cos', 'member_frac_aligned'] if c in df]
            frames.append(df[keep].rename(columns={'mean_norm': 'mean_gradient_norm'}))
    if not frames:
        return pd.DataFrame([dict(na_reason='Experiments A / B / P have not produced results yet')])
    out = pd.concat(frames, ignore_index=True)
    out.loc[out['source_table'].str.startswith('Experiment A'), 'k'] = 16
    return out


def t12():
    frames = []
    for df in (b_dist(), p_sets(), a_sets()):
        if len(df):
            cols = ['ckpt', 'epoch', 'source_table' if 'source_table' in df else None, 'set', 'k', 'effective_rank',
                    'normalized_effective_rank', 'covariance_trace', 'top1_share', 'top3_share', 'top5_share', 'top10_share'] \
                   + [f'spectrum_{i}' for i in range(10)] + [f'unc_spectrum_{i}' for i in range(5)]
            cols = [c for c in cols if c and c in df]
            x = df[cols].copy()
            if 'normalized_effective_rank' not in x and 'effective_rank' in x and 'k' in x:
                x['normalized_effective_rank'] = x['effective_rank'] / (x['k'] - 1)
            frames.append(x)
    if not frames:
        return pd.DataFrame([dict(na_reason='no covariance spectra yet')])
    return pd.concat(frames, ignore_index=True)


def t13():
    b = _many(r'B_subspace_ep\d+\.csv')
    p = p_sets()
    o = _many(r'P_overlap_ep\d+\.csv')
    frames = []
    if len(b):
        x = b.copy()
        x['source_table'] = 'Experiment B (4-crop batches)'
        x = x.rename(columns={'set': 'set_name'})
        x['set'] = x['set_name']
        frames.append(x)
    if len(p):
        x = p.copy()
        x['source_table'] = 'Experiment P (2-crop batches)'
        x['projection_recovery_mean'] = x.get('projection_recovery_mean', np.nan)
        frames.append(x[[c for c in ['ckpt', 'epoch', 'source_table', 'set', 'numerical_rank', 'reference_samples', 'd_new',
                                     'd_mean', 'd_noise', 'novelty_per_gradient_min', 'novelty_per_gradient_max',
                                     'projection_recovery_mean', 'projection_residual_rms'] if c in x]])
    if len(o):
        o = o.copy()
        o['source_table'] = 'Experiment P: principal-subspace overlap (top 5) with Real U'
        frames.append(o)
    if not frames:
        return pd.DataFrame([dict(na_reason='no subspace analysis yet')])
    out = pd.concat([f.reindex(columns=sorted(set(sum([list(f.columns) for f in frames], [])),
                                      key=lambda c: (c not in frames[0].columns, c))) for f in frames], ignore_index=True)
    out['definition'] = ('D_new = energy of the gradient outside the empirical supervised subspace (32 reference '
                         'batches, numerical rank) / its energy; D_mean: the same for the batch-mean gradient; D_noise: '
                         'for the batch-centred gradients')
    return out


def t14():
    f = _many(r'F_function_ep\d+\.csv')
    if not len(f):
        return pd.DataFrame([dict(na_reason='Experiment C / F has not produced results yet')])
    return f


def t15():
    c = _many(r'C_adamw_ep\d+\.csv')
    e = _off('E_pool_summary.csv')
    a = a_batch()
    frames = []
    if len(c):
        x = c[c['variant'] == 'adamw'].copy()
        first = [k for k in x.columns if k.startswith('dot_v_') or k.startswith('cos_v_')]
        agg = _agg(x, ['ckpt', 'epoch', 'candidate'], first + ['norm_v', 'novelty', 'marginal_utility_ce',
                                                                'utility_case_mean', 'utility_hard_cases',
                                                                'utility_other_cases', 'utility_case_frac_positive'])
        agg.insert(0, 'experiment', 'C (first-order alignment with g_V; real AdamW marginal utility per group)')
        frames.append(agg)
    if len(a):
        agg = _agg(a, REC_KEYS, ['cos_full_v', 'cos_pseudo_v', 'cos_selected_v', 'cos_missing_v', 'cos_error_v', 'cos_rand_v'])
        agg.insert(0, 'experiment', 'A (first-order alignment with g_V)')
        agg = agg.rename(columns={'source': 'candidate'})
        frames.append(agg)
    if len(e):
        x = e[[c for c in ['pool', 'k', 'first_order_utility_mean_dot', 'first_order_utility_mean_cos',
                           'first_order_utility_frac_aligned', 'mean_gradient_utility_dot', 'adamw_marginal_utility_ce_mean',
                           'adamw_marginal_utility_ce_std', 'adamw_marginal_utility_ce_frac_positive'] if c in e]].copy()
        x.insert(0, 'experiment', 'E (data pools at the seed-1026 reference state)')
        x = x.rename(columns={'pool': 'candidate'})
        frames.append(x)
    if not frames:
        return pd.DataFrame([dict(na_reason='no task-utility results yet')])
    return pd.concat([f.reindex(columns=sorted(set(sum([list(f.columns) for f in frames], [])),
                                      key=lambda c: (c not in frames[0].columns, c))) for f in frames], ignore_index=True)


C_KEYS = ['ckpt', 'epoch', 'candidate', 'variant']
C_COLS = ['norm_u_component', 'norm_raw_total', 'norm_s', 'norm_u', 'cos_su', 'conflict', 'u_in_subspace', 'novelty',
          'update_norm', 'update_rel_norm', 'update_norm_ratio_vs_natural', 'update_cos_natural', 'update_cos_supervised',
          'marginal_displacement', 'marginal_displacement_ratio', 'marginal_utility_ce', 'marginal_utility_margin',
          'ce', 'dice_loss', 'dice_hard', 'margin_fg', 'margin_all', 'acc', 'd_ce', 'd_margin_all', 'd_acc', 'd_dice_hard',
          'd_margin_fg', 'd_dice_loss', 'corrected', 'regressed', 'net_correction', 'n_initially_wrong',
          'n_initially_correct', 'correction_rate', 'regression_rate', 'd_margin_initially_wrong',
          'd_margin_initially_correct', 'functional_update_norm', 'functional_rms', 'utility_case_mean',
          'utility_case_std', 'utility_case_frac_positive', 'utility_hard_cases', 'utility_other_cases']


def t16():
    c = _many(r'C_adamw_ep\d+\.csv')
    if not len(c):
        return pd.DataFrame([dict(na_reason='Experiment C has not produced results yet')])
    cols = [k for k in C_COLS if k in c]
    per = c[C_KEYS + cols].copy()
    per.insert(4, 'group', c['group'])
    per.insert(0, 'level', 'group')
    agg = _agg(c, C_KEYS, cols)
    agg.insert(0, 'level', 'summary (mean / std over groups)')
    out = pd.concat([per, agg], ignore_index=True)
    out['is_real_adamw_update'] = out['variant'].isin(['adamw', 'counterfactual', 'none'])
    return out


def t23():
    o = _many(r'C_organ_ep\d+\.csv')
    c = _many(r'C_case_ep\d+\.csv')
    f = _many(r'F_function_ep\d+\.csv')
    frames = []
    if len(o):
        cols = ['corrected', 'regressed', 'net_correction', 'correction_rate', 'regression_rate', 'n_initially_wrong',
                'n_initially_correct', 'margin_change_initially_wrong', 'margin_change', 'dice_change']
        agg = _agg(o, ['ckpt', 'epoch', 'candidate', 'variant', 'organ', 'organ_class'], cols)
        agg.insert(0, 'level', 'organ (mean / std over groups)')
        frames.append(agg)
    if len(c):
        hard = c.groupby(['ckpt', 'epoch', 'candidate', 'variant', 'initially_hard'])['utility_ce'].mean().unstack('initially_hard')
        hard = hard.rename(columns={0: 'utility_ce_other_cases', 1: 'utility_ce_hard_cases'}).reset_index()
        hard.insert(0, 'level', 'case (mean over cases and groups); initially_hard = top 25 % cases by baseline CE')
        frames.append(hard)
    if len(f):
        x = f.copy()
        x.insert(0, 'level', 'function-space set (per group)')
        frames.append(x[[k for k in ['level', 'ckpt', 'epoch', 'group', 'functional_effective_rank', 'n_candidates',
                                     'functional_pairwise_cos_mean', 'functional_pairwise_cos_min', 'functional_pairwise_cos_max',
                                     'functional_update_norm_supervised', 'functional_update_norm_natural_u',
                                     'cos_supervised_vs_natural_u_function', 'functional_novelty_vs_supervised_steps',
                                     'supervised_functional_rank'] if k in x]])
    if not frames:
        return pd.DataFrame([dict(na_reason='Experiment C / F has not produced results yet')])
    return pd.concat([f.reindex(columns=sorted(set(sum([list(f.columns) for f in frames], [])),
                                      key=lambda c: (c not in frames[0].columns, c))) for f in frames], ignore_index=True)


# ---------------------------------------------------------------------------
# E, G, T
# ---------------------------------------------------------------------------

def t20():
    e = _off('E_pool_summary.csv')
    u = _off('E_pool_utility.csv')
    frames = []
    if len(e):
        x = e.copy()
        x.insert(0, 'level', 'fixed model (seed-1026 reference state)')
        frames.append(x)
    if len(u):
        ucols = ['marginal_utility_ce', 'marginal_utility_margin_fg', 'net_correction', 'correction_rate', 'regression_rate',
                 'update_norm_natural', 'displacement_vs_supervised_step']
        ucols += [c for c in ('marginal_utility_ce_scaled', 'net_correction_scaled', 'scaled_step_norm') if c in u]
        agg = _agg(u, ['pool'], ucols)
        agg.insert(0, 'level', 'fixed model: AdamW marginal utility at the native final-state step and at an equal step size '
                              '(mean / std over groups)')
        frames.append(agg)
    # the trained models (11.3): one row per run, built by the pass module from the run directories and
    # from the validation loss it measured on saved states (a snapshot; the loop itself logged Dice only)
    from semi.experiments.sgdyna import pool_val_loss as PW
    tr = PW.trained_rows(os.path.join(C.OUT_DIR, 'offline', PW.SUMMARY_CSV))
    frames.append(tr)
    if not frames:
        return pd.DataFrame([dict(na_reason='Experiment E has not produced results yet')])
    return pd.concat([f.reindex(columns=sorted(set(sum([list(f.columns) for f in frames], [])),
                                      key=lambda c: (c not in frames[0].columns, c))) for f in frames], ignore_index=True)


def t22():
    g = _off('G_curvature_ep34.csv')
    if not len(g):
        return pd.DataFrame([dict(na_reason='Experiment G has not produced results yet')])
    g = g.copy()
    g['definition'] = ('Curvature_s(v) = v^T H_s v along unit v, H_s = Hessian of the batch supervised loss, from a '
                       'float64 central difference at step eps/100 (local; curvature_step_scale = the same at eps, the norm '
                       'of the natural AdamW update, where the response is not linear for every direction); '
                       'first_order_* are exact; R_V uses validation ground truth as a diagnostic only; '
                       'a low curvature is NOT evidence of escaping a local minimum')
    return g


def t21():
    t = _off('T_temporal.csv')
    x = _off('T_cross_arm.csv')
    frames = []
    if len(t):
        t = t.copy()
        t.insert(0, 'table', 'trajectory (checkpoints 2500 optimizer steps apart)')
        frames.append(t)
    if len(x):
        x = x.copy()
        x.insert(0, 'table', 'cross-arm displacement cosine')
        frames.append(x)
    v2 = os.path.join(CL.V2_TABLES, 'Parameter_Update.csv')
    if os.path.exists(v2):
        p = pd.read_csv(v2)
        p = p.groupby('arm')[['upd_rel_norm', 'upd_cos_s', 'upd_cos_u', 'upd_cos_u_app', 'upd_cos_total']].mean().reset_index()
        p.insert(0, 'table', 'existing REF / G arms: actual AdamW update statistics (every 100 iterations; mean over epochs)')
        frames.append(p)
    if not frames:
        return pd.DataFrame([dict(na_reason='temporal coherence not available yet')])
    return pd.concat([f.reindex(columns=sorted(set(sum([list(f.columns) for f in frames], [])),
                                      key=lambda c: (c not in frames[0].columns, c))) for f in frames], ignore_index=True)


# ---------------------------------------------------------------------------
# existing results, training, queue
# ---------------------------------------------------------------------------

def _v2(name):
    p = os.path.join(CL.V2_TABLES, name + '.csv')
    return pd.read_csv(p) if os.path.exists(p) else pd.DataFrame()


def t04():
    h = _v2('Historical_Reference')
    c = _v2('Comparisons')
    frames = []
    if len(h):
        x = h.copy()
        x.insert(0, 'table', 'U-gain study: plain FixMatch by lambda_u (multi-seed aggregate)')
        frames.append(x)
    if len(c):
        x = c.copy()
        x.insert(0, 'table', 'V2 comparisons (final EMA Dice, seed 2026)')
        frames.append(x)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame([dict(na_reason='V2 tables missing')])


def t05():
    o = _v2('Overview')
    if not len(o):
        return pd.DataFrame([dict(na_reason='V2 Overview missing')])
    keep = ['ID', 'group', 'question', 'seed', 'lambda_u', 'intervention', 'epochs_run', 'final_ema', 'final_student',
            'best_ema', 'best_ema_epoch', 'train_ema', 'gap', 'delta_vs_ref', 'status', 'grad_norm_u', 'grad_ratio_u_l',
            'grad_cos_lu', 'e_perp', 'parallel_pos_energy', 'parallel_neg_energy', 'conflict_freq', 'update_norm',
            'upd_rel_norm', 'scientific_interpretation', 'limitations', 'summary_status']
    x = o[[k for k in keep if k in o]].copy()
    x['note'] = ('values as written by the V2 report; arms that finished later are refreshed in 06_Training_Results')
    frames = [x]
    for name, label in (('Adam_Scale', 'Adam scale probe at the REF checkpoints'), ('Adam_Epsilon', 'Adam epsilon at the REF checkpoints'),
                        ('Gradient_Oracle', 'gradient oracle: virtual-step utility of candidates at REF checkpoints'),
                        ('Gradient_Spikes', 'supervised gradient spikes'), ('Hypothesis_Status', 'V2 hypothesis status (earlier task)')):
        d = _v2(name)
        if len(d):
            d = d.copy()
            d.insert(0, 'table', label)
            frames.append(d)
    return pd.concat([f.reindex(columns=sorted(set(sum([list(f.columns) for f in frames], [])),
                                      key=lambda c: (c not in frames[0].columns, c))) for f in frames], ignore_index=True)


def t06():
    tr, ref = CL.training_results()
    out = tr.copy()
    out['delta_dice_points'] = out['delta_dice'] * 100
    out['na_reason'] = np.where(out['final_ema_dice'].isna(), 'no validation yet (' + out['run_status'].astype(str) + ')', '')
    ug = CL.ug_table()
    if len(ug):
        u = ug[ug['dataset'].astype(str).str.contains('flare', case=False)].copy()
        u = pd.DataFrame(dict(
            experiment_id='U-gain:' + u['variant'].astype(str), family='u_gain', dataset=u['dataset'], seed=u['seed'],
            backbone='unet_3D_wtcls', lambda_u=u['lambda_u'], run_status=u['status'].astype(str).str.upper(),
            intervention=u['variant'], checkpoint_origin='from scratch', start_epoch=0, end_epoch=u['final_epoch'],
            optimizer_steps=np.nan, initial_dice=np.nan, final_ema_dice=u['final_mdice_ema'],
            final_student_dice=np.nan, best_ema_dice=u['best_mdice_ema'], best_ema_epoch=np.nan,
            delta_dice=np.nan, reference='U-gain table', gpu_hours=u['wall_hours'], peak_gpu_memory_gb=np.nan,
            failure_reason='', run_dir=u['dir'], delta_dice_points=np.nan,
            na_reason=np.where(u['final_mdice_ema'].isna(), 'not completed (paused / failed / running)', '')))
        out = pd.concat([out, u], ignore_index=True)
    # the arms of the reorganized queue are read off their run directories: the study's own results table can lag
    # behind a finished arm and does not carry the arms restored on 2026-12-10; a study-table row of the same arm
    # is replaced, so that no arm is listed twice
    live = CL.ugain_queue_rows()
    if live:
        nat = next((m for m in live.values() if m['arm'] == 'lu1.0'), None)
        curve_nat = {int(ep): v for ep, v, _ in nat['curve']} if nat and nat.get('curve') else {}
        rows = []
        for exp, m in live.items():
            ep, fin = m.get('final_epoch'), m.get('final_ema')
            if not isinstance(ep, (int, float, np.integer, np.floating)) or ep != ep:
                continue
            # against the first natural run at the SAME epoch only (never against its final value from another epoch)
            ref = (curve_nat.get(int(ep), np.nan) if m['arm'] != 'lu1.0' and nat and float(nat['final_epoch']) == float(ep)
                   else np.nan)
            same = bool(ref == ref and fin == fin)
            rows.append(dict(
                experiment_id=m['id'], family='u_gain', dataset='FLARE10', seed=1026, backbone='unet_3D_wtcls',
                lambda_u=np.nan, run_status=m['status'], intervention=exp.replace('ug_FLARE10_s1026_', ''),
                checkpoint_origin='from scratch', start_epoch=m.get('initial_epoch', 0), end_epoch=int(ep),
                optimizer_steps=m.get('total_iters'), initial_dice=m.get('initial_ema'), final_ema_dice=fin,
                final_student_dice=m.get('final_student'), best_ema_dice=m.get('best_ema'),
                best_ema_epoch=m.get('best_ema_epoch'), gpu_hours=m.get('gpu_hours'),
                peak_gpu_memory_gb=m.get('peak_gpu_mem_gb'), failure_reason=m.get('failure_reason') or '', run_dir=m.get('run_dir'),
                reference=('itself (the first natural run of the queue)' if m['arm'] == 'lu1.0' else
                           'the first natural run of the queue (thresh0.95_ug_FLARE10_s1026_lu1.0) at the same epoch'),
                ref_ema_same_epoch=ref if same else np.nan, delta_dice=(fin - ref) if same else np.nan,
                delta_dice_points=100 * (fin - ref) if same else np.nan,
                na_reason='' if m['arm'] == 'lu1.0' or same else 'no common validated epoch with the first natural run',
                **{k: m.get(k) for k in ('ema_ep10', 'ema_ep20', 'ema_ep34', 'ema_ep39', 'ema_ep44', 'ema_ep54', 'ema_ep64',
                                         'ema_ep74', *(f'dice_c{i}' for i in range(1, 14)))}))
        ids = [m['id'] for m in live.values()]
        out = pd.concat([out[~out['experiment_id'].astype(str).isin(ids)], pd.DataFrame(rows)], ignore_index=True)
    return out, tr


def t07(tr):
    p = CL.per_organ(tr)
    o = _many(r'C_organ_ep\d+\.csv')
    frames = [p]
    if len(o):
        agg = _agg(o, ['ckpt', 'epoch', 'candidate', 'variant', 'organ', 'organ_class'],
                   ['margin_change', 'dice_change', 'correction_rate', 'regression_rate', 'net_correction'])
        agg.insert(0, 'source', 'Experiment C (offline crops; hard-Dice change after one AdamW step)')
        agg = agg.rename(columns={'candidate': 'experiment_id'})
        frames.append(agg)
    ug = os.path.join(C.UGAIN_RESULTS, 'u_gain_per_class.csv')
    if os.path.exists(ug):
        g = pd.read_csv(ug)
        g.insert(0, 'source', 'U-gain study (per-class validation)')
        frames.append(g)
    return pd.concat([f.reindex(columns=sorted(set(sum([list(f.columns) for f in frames], [])),
                                      key=lambda c: (c not in frames[0].columns, c))) for f in frames], ignore_index=True)


def queue_tables():
    from semi.experiments.sgdyna import registry as R
    reg = R.load()
    if reg:
        R.refresh(reg)                 # live status of every entry: the YAML keeps the status of its last write
    else:
        reg = {'experiments': []}
    exps = pd.DataFrame(reg.get('experiments', []))
    rows = []
    for fam, g in exps.groupby('family'):
        for st, n in g['status'].value_counts().items():
            rows.append(dict(family=fam, status=st, n=int(n)))
    q = pd.DataFrame(rows)
    return q, exps, reg


def _queue_events():
    """The scheduler's event log as a list of dicts (oldest first)."""
    ev = os.path.join(C.OUT_DIR, 'queue_state', 'events.jsonl')
    out = []
    if os.path.exists(ev):
        import json
        with open(ev) as fh:
            for line in fh:
                try:
                    out.append(json.loads(line))
                except ValueError:
                    continue
    return out


def _launch_hours(job, evs):
    """Wall time on the GPU of one offline job as the scheduler saw it: the sum over its
    launches of (observed end - start). A launch whose end no scheduler observed (the
    scheduler was restarted in between, or the job was stopped from the operator side) is
    counted as unobserved and adds nothing, so the hours are a lower bound."""
    open_at, hours, n, probes, failed, unobserved = None, 0.0, 0, 0, 0, 0
    for r in evs:
        if r.get('job') != job:
            continue
        if r.get('event') == 'start':
            n += 1
            if open_at is not None:
                unobserved += 1
            open_at = pd.Timestamp(r['time'])
        elif r.get('event') == 'end':
            if open_at is not None and r.get('rc') not in (3, 4):       # a probe (rc 3 / 4) touched no GPU
                hours += max((pd.Timestamp(r['time']) - open_at).total_seconds(), 0.0) / 3600.0
            open_at = None
            if r.get('rc') in (3, 4):
                probes += 1
            elif r.get('rc') != 0:
                failed += 1
    closed = [r for r in evs if r.get('event') == 'end_unobserved' and r.get('job') == job]
    if open_at is not None and closed:
        unobserved += 1                 # closed by the stale-claim rule of a later scheduler
    return hours, n, probes, failed, unobserved, open_at


def _log_hours(job):
    """Wall time of the driver segments in the offline logs of one job: from the driver's own
    "=== experiment X on ..." line to its "done / FAILED" line; a segment without an end line
    (killed, or still running) lasts until the next start line or the last write to the log.
    Launches of driver versions that printed no such lines are not seen here."""
    logdir = os.path.join(C.OUT_DIR, 'logs')
    hours = 0.0
    if os.path.isdir(logdir):
        for f in os.listdir(logdir):
            m = re.fullmatch(r'offline_(.+)_gpu\d+\.log', f)
            if not m or m.group(1).replace('-', ':', 1) != job:
                continue
            path = os.path.join(logdir, f)
            t0 = None
            try:
                with open(path) as fh:
                    lines = fh.readlines()
            except OSError:
                continue
            for line in lines:
                m1 = re.match(r'\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)\] === experiment \w+ on ', line)
                if m1:
                    if t0 is not None:
                        hours += max((pd.Timestamp(m1.group(1)) - t0).total_seconds(), 0.0) / 3600.0
                    t0 = pd.Timestamp(m1.group(1))
                elif t0 is not None and '=== experiment' in line and ('done ===' in line or 'FAILED ===' in line):
                    m2 = re.match(r'\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)\]', line)
                    if m2:
                        hours += max((pd.Timestamp(m2.group(1)) - t0).total_seconds(), 0.0) / 3600.0
                        t0 = None
            if t0 is not None:
                hours += max((pd.Timestamp(os.path.getmtime(path), unit='s') - t0).total_seconds(), 0.0) / 3600.0
    return hours


def _log_measuring_launches(job, marker=' measured on '):
    """Number of driver segments of one job that measured something: a segment is counted when it
    contains the marker (the pass V measures the states on disk and then reports that it waits for
    the missing one, which the scheduler books as a probe)."""
    logdir = os.path.join(C.OUT_DIR, 'logs')
    n = 0
    if os.path.isdir(logdir):
        for f in os.listdir(logdir):
            m = re.fullmatch(r'offline_(.+)_gpu\d+\.log', f)
            if not m or m.group(1).replace('-', ':', 1) != job:
                continue
            try:
                with open(os.path.join(logdir, f)) as fh:
                    text = fh.read()
            except OSError:
                continue
            n += sum(1 for seg in re.split(r'\[\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\] === experiment ', text)[1:]
                     if marker in seg)
    return n


def _peak_gb(job):
    logdir = os.path.join(C.OUT_DIR, 'logs')
    best = np.nan
    if os.path.isdir(logdir):
        for f in os.listdir(logdir):
            m = re.fullmatch(r'offline_(.+)_gpu\d+\.log', f)
            if not m or m.group(1).replace('-', ':', 1) != job:
                continue
            try:
                with open(os.path.join(logdir, f)) as fh:
                    pk = re.findall(r'peak ([0-9.]+) GB', fh.read())
            except OSError:
                continue
            if pk:
                v = max(float(x) for x in pk)
                best = v if best != best else max(best, v)
    return best


def t25(tr=None):
    cc = _v2('Compute_Cost')
    frames = []
    if len(cc):
        x = cc.copy()
        x.insert(0, 'source', 'Research Task V2 (existing arms)')
        x = x.rename(columns={'arm': 'experiment_id'})
        frames.append(x[['source', 'experiment_id', 'status', 'optimizer_steps', 'epochs', 'gpu_hours', 'sec_per_iter_incl_validation',
                         'peak_gpu_mem_gb', 'budget_epochs', 'note']])
    d = DR.compute_cost()
    if len(d):
        d.insert(0, 'source', 'SGDyna D0-D3 branches')
        frames.append(d)
    evs = _queue_events()
    jobs = sorted({r['job'] for r in evs if r.get('event') == 'start' and str(r.get('job', '')).startswith(
        ('A:', 'B:', 'C:', 'P:', 'E:', 'G:', 'T:', 'V:', 'F:', 'X:', 'W:'))})
    from semi.experiments.sgdyna import registry as R
    reg = R.load()
    if reg:
        R.refresh(reg)                 # live status of every entry: the YAML keeps the status of its last write
    by = R.by_id(reg) if reg else {}
    name = {R.DONE: 'COMPLETED', R.RUNNING: 'RUNNING'}
    now = pd.Timestamp(time.strftime('%Y-%m-%d %H:%M:%S'))
    for job in jobs:
        hours, n, probes, failed, unobs, open_at = _launch_hours(job, evs)
        # a launch can measure the states on disk and still report "waiting" (pass V until every arm ended):
        # the launches whose log segment measured something are not probes
        probes = max(probes - _log_measuring_launches(job), 0)
        state = R.live_state(by.get(job, {}))[0] if job in by else None
        status = name.get(state, 'PENDING')
        if state == R.RUNNING and open_at is not None:
            hours += max((now - open_at).total_seconds(), 0.0) / 3600.0      # the time so far of the running launch
        frames.append(pd.DataFrame([dict(
            source='SGDyna offline diagnostics', experiment_id=job, status=status,
            gpu_hours=round(max(hours, _log_hours(job)), 3), hours_scheduler_events=round(hours, 3),
            hours_driver_log=round(_log_hours(job), 3),
            launches=n, probe_launches=probes, failed_launches=failed,
            launches_without_observed_end=unobs, peak_gpu_mem_gb=_peak_gb(job),
            note=('wall time on the GPU = the larger of two lower bounds: (1) the sum over the launches of (end observed '
                  'by the scheduler - start), the end being seen at the next poll (at most about 70 s late); (2) the sum '
                  'of the driver segments in the job logs (start line to done / FAILED line). Probe launches (module not '
                  'ready / waiting for checkpoints) do no measurement: the current driver answers in well under a second, '
                  'earlier versions took up to about a minute each. Launches that neither source saw to their end are not '
                  'counted'))]))
    if tr is not None and len(tr):
        # read off the live registry (so the list follows every restoration): the retained arms, the arms the research
        # lead restored on 2026-12-10 (queued last) and a training that keeps running inside the paused scope
        # ... and an arm restored by the research lead (or route_small) that has finished since
        done_here = tuple(RESTORED_UGAIN) + ('s1026_route_small',)
        entries = [e for e in (reg.get('experiments', []) if reg else [])
                   if e.get('family') == 'u_gain' and str(e.get('exp')) and (
                       e.get('status') in (R.RUNNING, 'PENDING_ACTIVE', 'PENDING_CONDITIONAL')
                       or (e.get('status') == R.DONE and any(str(e.get('exp')).endswith(k) for k in done_here)))]
        tr_u = {str(x.get('experiment_id')): x for x in tr.to_dict('records') if x.get('family') == 'u_gain'}

        def _hours_so_far(e):
            """Wall time of a running training since its launch: the start the scheduler logged, else the creation of
            the run directory (a training that was already alive at the reorganization)."""
            t0 = next((pd.Timestamp(r['time']) for r in evs
                       if r.get('event') == 'start' and r.get('job') == e.get('id')), None)
            f = os.path.join(str(e.get('run_dir') or ''), 'case_split_hash.json')
            if t0 is None and os.path.exists(f):
                t0 = pd.Timestamp(os.path.getctime(f), unit='s')
            return max((now - t0).total_seconds(), 0.0) / 3600.0 if t0 is not None else np.nan

        rows_u = []
        for e in sorted(entries, key=lambda e: (str(e.get('research_priority')), e.get('order', 50), str(e.get('id')))):
            eid = 'U-gain:' + str(e.get('exp'))
            r = tr_u.get(eid) or {}
            live = e.get('status') == R.RUNNING
            hours = r.get('gpu_hours', np.nan)
            if hours != hours and live:
                hours = _hours_so_far(e)
            ep = r.get('end_epoch')
            if live and not (isinstance(ep, (int, float)) and ep == ep) and e.get('run_dir'):
                # a training that is alive but has no row in the training table (route_small, inside the paused scope)
                try:
                    ep = CL.run_metrics(e['run_dir']).get('final_epoch')
                except Exception:                                  # noqa: BLE001: the table must not fail on one run
                    ep = None
            status = str(e.get('status'))
            if live:
                status += f' (last validated epoch {int(ep)})' if isinstance(ep, (int, float)) and ep == ep else ' (no validation yet)'
            note = ('wall time so far since the launch; the run is still in progress' if live and hours == hours else
                    'queued, not started: no GPU time yet' if not live and not str(status).startswith('COMPLETED') else
                    'wall time of the finished run' if not live and hours == hours else
                    'wall time so far (the run is still in progress unless COMPLETED)')
            rows_u.append(dict(
                source='U-gain trainings alive, queued or finished under the reorganized queue', experiment_id=eid, status=status,
                optimizer_steps=r.get('optimizer_steps', np.nan), epochs=ep, gpu_hours=hours,
                peak_gpu_mem_gb=r.get('peak_gpu_memory_gb', np.nan), note=note))
        if rows_u:
            frames.append(pd.DataFrame(rows_u))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame([dict(na_reason='no compute cost records')])


RETAINED_UGAIN = ('s1026_pool200', 's1026_uonL_teacher', 's1026_gt_teacher', 's1026_gt_oracle')
# the eight paused arms the research lead restored on 2026-12-10 (routing 5 + data pool 3), queued
# after the four retained arms; they run through the queue too, so their compute cost is recorded
RESTORED_UGAIN = ('s1026_route_nobig', 's1026_balance', 's1026_balance_fg', 's1026_core_erode1',
                  's1026_band_only1', 's1026_pool10', 's1026_pool50', 's1026_uonL_gt')


def _after_failure(job, evs):
    reset = any(x.get('event') == 'attempts_reset' and x.get('job') == job for x in evs)
    done = any(x.get('event') == 'end' and x.get('job') == job and x.get('rc') == 0 for x in evs)
    if reset and done:
        return 'the attempt count was reset afterwards (reason recorded in events.jsonl); the job completed later'
    if reset:
        return 'the attempt count was reset afterwards (reason recorded in events.jsonl); the job has not completed yet'
    return 'no reset recorded; the job has not completed'


def t26():
    f = _v2('Failures')
    frames = []
    if len(f):
        x = f.copy()
        x.insert(0, 'source', 'Research Task V2')
        frames.append(x)
    vl = DR.val_loss_summary()                  # validation loss of the epoch-44 states (pass V)
    here = [
        dict(source='SGDyna (2026-12-10)', when='2026-12-10 15:35', what='Eight paused U-gain arms restored and queued last',
             why='request of the research lead: run the five remaining routing arms and the three small-pool arms '
                 'after the retained arms',
             effect=('route_nobig, balance, balance_fg, core_erode1, band_only1, pool10, pool50 and uonL_gt are '
                     'PENDING_ACTIVE, P1, after the four retained arms; the paused scope is now 53 entries (+ route_small, '
                     'left running) of the 62 of the task sheet; pool10 / pool50 use the pool200 sampling rule (a '
                     'case-level random sample, seed 1026) instead of the sorted prefix, so the three pool sizes share '
                     'one protocol (independent draws, not nested)'),
             lost='none (neither pool arm had started under the sorted-prefix definition); those sorted-prefix '
                  'pool10 / pool50 definitions are not run', kind='scope change'),
        dict(source='SGDyna (2026-12-10)', when='2026-12-10 11:50', what='Stale chain launchers had no registry gate',
             why='the U-gain chain scripts started arms regardless of the new priority order',
             effect='only the launcher shells were stopped; every running training kept running (verified by their logs)',
             lost='none', kind='incident'),
        dict(source='SGDyna (2026-12-10)', when='2026-12-10 12:20-13:10', what='Offline diagnostics A / B failed at start several times',
             why='code defects of the new diagnostics (missing import, element-wise copy of flat vectors, zero-norm '
                 'division, dtype of virtual gradients, skip-connection caches blocking deepcopy)',
             effect='no result was produced from a defective run; each defect was fixed and the experiment restarted from scratch',
             lost='about 50 minutes of GPU time; no training affected', kind='incident'),
        dict(source='SGDyna (2026-12-10)', when='2026-12-10 12:03', what='A memory probe of the offline code ran on GPU 0 next to U4-D without a pinned device',
             why='the probe inherited the default device', effect='the probe hit its own memory limit; U4-D kept '
             'running without an out-of-memory error (checked in its log)',
             lost='none', kind='incident'),
        dict(source='SGDyna (2026-12-10)', when='2026-12-10 12:20-12:30', what='Scheduler counted a not-ready module as a failed attempt and stored its own pid in the claim',
             why='accounting defect of the new scheduler', effect='the first launches of A were refused by the driver '
             '(module not ready) and re-run after the fix; no job was launched twice',
             lost='none', kind='incident'),
        dict(source='SGDyna (2026-12-10)', when='2026-12-10 12:54 and 13:07', what='Offline diagnostics B and A were terminated by SIGTERM (exit code -15)',
             why='operator-side process termination during the debugging of the new diagnostics (a process-matching '
                 'kill command of the operator reached these two jobs)',
             effect='both experiments were re-run from scratch; the final A and B tables come from the complete later '
                    'runs (13:07-13:31); every training that ran at that time reached its last epoch',
             lost='the partial work of two offline launches; no training affected', kind='incident'),
        dict(source='SGDyna (2026-12-10)', when='2026-12-10 13:33-13:40', what='C:g5_conflict and X:existing_results exited with code 2 three times each',
             why='the scheduler appended --device / --mem-gb to report-style commands that take no GPU argument; '
                 'X then failed on a pandas-3 subtraction in overview()',
             effect='no analysis ran, no table was written; commands corrected, both jobs then completed; the attempt '
                    'counts were reset with the reason recorded in the event log',
             lost='about 10 minutes; no result affected', kind='incident'),
        dict(source='SGDyna (2026-12-10)', when='2026-12-10 13:44-13:57', what='Experiment C (AdamW counterfactual) ran out of memory under the 4 GB per-process cap',
             why='fragmentation of the CUDA allocator (1.46 GB reserved but unallocated at epoch-10 group 4/8)',
             effect='attempt 1 failed, attempt 2 was stopped by the operator before reaching the same point; the pass '
                    'now runs with a 5 GB cap and expandable segments and completed',
             lost='about 12 minutes of GPU time; no training affected', kind='incident'),
        dict(source='SGDyna (2026-12-10)', when='2026-12-10 13:51-14:10', what='First pass of Experiment E (data pools) superseded',
             why='its AdamW utility is about 0 for every pool: at the final state the poly learning rate is 8e-6, '
                 'so one saved-state step is 10^4 times smaller than mid-training',
             effect='archived under offline/_superseded/E_v1_native_step_only with a README; the second pass adds the '
                    'equal-step diagnostic; the gradient-distribution columns are recomputed identically',
             lost='about 10 minutes of GPU time', kind='superseded result'),
        dict(source='SGDyna (2026-12-10)', when='2026-12-10 13:47-14:27', what='Experiment G (curvature): first design replaced',
             why='a float32 double-backward Hessian-vector product was numerically useless (10^-3 of a float64 finite '
                 'difference) and ran out of memory at 4 GB; deepcopy failed on cached skip connections',
             effect='replaced by float64 central differences at two step lengths (eps/100 local, eps = natural AdamW '
                    'update norm); the completed table is from the replaced design',
             lost='about 15 minutes of GPU time', kind='incident'),
        dict(source='SGDyna (2026-12-10)', when='2026-12-10 13:35-13:59', what='G5 joint-norm formula applied to every logged row in a first analysis',
             why='analysis error: non-conflict rows were compared with sqrt(norm(g_s)^2 + norm(g_u)^2) instead of their own joint norm',
             effect='a spurious mean joint-norm change of -7.7 % was replaced by the correct +1.3 % (conflict rows only); '
                    'the G5 arm measures +1.31 %, which confirms the corrected formula; no training result is affected',
             lost='none', kind='corrected analysis'),
        dict(source='SGDyna (2026-12-10)', when='2026-12-10 12:00-14:20', what='The scheduler was restarted 13 times while it was hardened',
             why='fixes applied while jobs ran (not-ready probes counted as attempts, claims holding the scheduler pid, '
                 'double launch of the C / F pass, probes blocking the offline slot)',
             effect='no running job was stopped by a restart (trainings run in their own session); attempt counters '
                    'left by probes were reset with the reason recorded in events.jsonl; an earlier version logged '
                    '"UNOBSERVED END ... launched by an earlier scheduler" for its own just-ended probes (log noise only)',
             lost='none', kind='incident'),
        dict(source='SGDyna (2026-12-10)', when='2026-12-10 14:45-15:10', what='Two comparisons of this report were corrected before delivery',
             why='(1) the short T arms (20 / 44 epochs) had been compared with the FINAL REF (epoch 74) in the first drafts '
                 'of the final report and the overview (e.g. T1 -2.03 points); (2) a running pool arm had been compared '
                 'with the final natural runs in the scenario table',
             effect='(1) the T arms are now compared with REF at their own last epoch (T1 -0.10, T2 -2.81, T3 -0.17, '
                    'T4 -2.06, T5 -0.60, T6 -1.09 points), as in the V2 report; the 75-epoch arms are unchanged; '
                    '(2) a trained comparison is made only by a finished run; the workbook formulas follow the same rule',
             lost='none (no measurement is affected; earlier intermediate versions of two documents carried the wrong reference)',
             kind='corrected analysis'),
        dict(source='SGDyna (2026-12-10)', when='2026-12-10 14:30-15:00', what='Figure 8 failed silently in three report runs',
             why='a column-name mismatch after the aggregation helper of the figures changed; the failed figure left its '
                 'older file on disk and the run still exited with 0',
             effect='fixed; a failed figure or report now writes an explicit failure notice, is listed by the report '
                    'driver and makes the run exit with 1',
             lost='none (no measurement is affected)', kind='corrected analysis'),
        dict(source='SGDyna (2026-12-10)', when='2026-12-10 15:00', what='Two assertions of test 5 (test_sgdyna_queue.py) failed after the retained arms had started',
             why='the test counted every running U-gain entry as part of the paused scope and expected every retained arm '
                 'to be runnable; pool200 and others were running by then',
             effect='the expectations were corrected (paused scope = paused entries + its one running member; a running '
                    'retained arm is refused because it is never launched twice); all four test files pass again',
             lost='none', kind='test correction'),
        dict(source='SGDyna (2026-12-10)', when='2026-12-10 14:27', what='gt_oracle was launched before pool200 and uonL_teacher',
             why='entries of equal priority and equal order were sorted by id; the sheet lists pool200 and uonL_teacher first',
             effect='the running training was not stopped (a running training is never stopped); the launch order of the '
                    'remaining arms was corrected in the registry at 14:33 (active arms before conditional arms); all four '
                    'arms are retained and eligible, so no result is affected, only the start time',
             lost='about 1.4 hours of start delay for one of the later arms', kind='incident'),
        dict(source='SGDyna (2026-12-10)', when='2026-12-10 15:45',
             what='The compute cost of the offline passes counted every scheduler launch as time on the GPU, also the '
                  'launches that only reported "waiting for checkpoints" (exit code 4) and touched no GPU',
             why='the end of a launch is seen at the next poll, about a minute later, so each probe looked like a minute of work',
             effect='corrected in 25_Compute_Cost: probe launches are counted as launches and add no time; the earlier passes '
                    'lose only their own few probes, the temporal pass about one hour of waiting',
             lost='none (no measurement affected)', kind='corrected analysis'),
        dict(source='SGDyna (2026-12-10)', when='2026-12-10 15:35',
             what='The verdict rule of H5 was aligned to the interpretation table of the task sheet (10.13) after the '
                  'endpoints of D1-D3 were known and before D0 reached its endpoint',
             why='the first rule took the absolute value of D3 - D2 (a clearly negative result would have read as supported) '
                 'and read every spread above the median fluctuation as partial support, whatever the pattern',
             effect='both verdicts are reported in 24_Hypothesis_Status (verdict, verdict_first_rule, note_verdict); '
                    'no measurement, arm or epoch was changed or selected',
             lost='the H5 rule is not pre-specified in the strict sense', kind='corrected analysis'),
        dict(source='SGDyna (2026-12-10)', when='2026-12-10 16:10-16:20',
             what='The pass W measured the states after epoch 0 as the "common epoch" of the trained pool runs',
             why='the common epoch was defined as the latest epoch every started run had saved; gt_teacher had started '
                 'at 16:04 with only its first state on disk, which moved the common epoch from 18 to 0',
             effect='the 240 case rows of the initial states are kept in the case file under the stage "initial state" '
                    'and are not compared; the rule was corrected before the next snapshot (the common epoch never moves '
                    'backwards; a run that started later joins when it has reached it; a run without a saved state there '
                    'is measured at its next saved epoch) and the snapshot was taken again',
             lost='about 3.5 minutes of GPU time; no training affected', kind='corrected analysis'),
        dict(source='SGDyna (2026-12-10)', when='-', what='Single seed per family (2026 for REF / D0-D3, 1026 for U-gain); no seed repetition',
             why='fixed by the task', effect='differences of a few tenths of a Dice point are within the empirical '
             'fluctuation of same-seed reruns (up to 0.91 points in the U-gain study)', lost='statistical power', kind='limitation'),
        dict(source='SGDyna (2026-12-10)', when='-', what='D branches are 10 epochs (5000 steps) long, from one fork state',
             why='fixed by the task', effect='late-training effects are not observed', lost='long-horizon evidence', kind='limitation'),
        dict(source='SGDyna (2026-12-10)', when='-', what='REF / G5 gradient logs are sampled (REF every 100 iterations, G5 every 25)',
             why='logging interval of the earlier runs', effect='conflict statistics are estimates on a sample; per-step '
             'values are not recoverable', lost='exact per-step history', kind='limitation'),
        dict(source='SGDyna (2026-12-10)', when='-', what='The loop validates Dice only: no validation loss was logged for the D branches',
             why='validation protocol of the reference loop',
             effect=('validation loss was measured afterwards by the pass V on the saved epoch-44 states (' +
                     ', '.join(sorted(set(vl['arm']))) + ' of the 5 states); ' +
                     ('re-measured EMA Dice differs from the logged value by at most '
                      f'{float(vl["dice_minus_logged"].abs().max()):.1e}' if vl['dice_minus_logged'].notna().any() else 'no state measured yet')
                     + '; no validation-loss curve along a branch exists'),
             lost='validation loss during training (only the endpoint state is measured)', kind='limitation'),
        dict(source='SGDyna (2026-12-10)', when='-', what='Offline diagnostics evaluate one optimizer step at fixed states',
             why='design of Experiments C / E / G', effect='they measure local utility, not the effect of many steps', lost='long-horizon evidence',
             kind='limitation'),
        dict(source='SGDyna (2026-12-10)', when='-', what='Offline crops: soft / hard Dice on validation crops are not the sliding-window validation Dice',
             why='offline evaluator protocol', effect='never compared with the training Dice; only changes between candidates are compared',
             lost='none', kind='limitation'),
        dict(source='SGDyna (2026-12-10)', when='-', what='Experiment E measures the final state of the seed-1026 run (epoch 74)',
             why='the state the task fixes for the pool comparison', effect='the native-step AdamW utility is about 0 '
             'there; the equal-step diagnostic rescales the same displacements and is a geometric test, not an optimizer step of that state',
             lost='the utility at the native final-state step', kind='limitation'),
        dict(source='SGDyna (2026-12-10)', when='-', what='Experiment T reads saved checkpoints only (2500 steps apart)',
             why='per-step gradient histories were not saved and are not reconstructed', effect='trajectory quantities are coarse',
             lost='per-step resolution', kind='limitation'),
    ]
    frames.append(pd.DataFrame(here))
    # every launch that ended with an error, from the scheduler's own event log (nothing is filtered)
    evs = _queue_events()
    rows = []
    # the temporal pass was not launched for a while after the last branch ended: the registry YAML had
    # been rewritten in the minute in which one of its probes was still claimed, which stored the pass as
    # RUNNING, and the live-state refresh did not fall back from a stale RUNNING (corrected since in
    # registry.refresh and registry._alive; regression test tests/test_sgdyna_registry_live.py)
    d0_end = max((r['time'] for r in evs if r.get('event') == 'end' and r.get('job') == 'D:D0'), default=None)
    if d0_end is None:                                 # D0 was started by an earlier scheduler instance: its end was not logged
        d0_file = os.path.join(CL.d_run_dir('D0'), 'fork_ep44.pth')
        d0_end = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(os.path.getmtime(d0_file))) if os.path.exists(d0_file) else None
    t_start = (min((r['time'] for r in evs if r.get('event') == 'start' and r.get('job') == 'T:temporal_coherence'
                    and r['time'] > d0_end), default=None) if d0_end else None)
    if d0_end:
        gap = ((pd.Timestamp(t_start) - pd.Timestamp(d0_end)).total_seconds() / 60.0) if t_start else None
        rows.append(dict(source='SGDyna queue event log', when=d0_end,
                         what=('The temporal pass (13.5) was ' + (f'launched {gap:.1f} minutes after D0 saved its epoch-44 '
                                                                 'state (the earliest moment the pass could run)' if gap is not None else
                                                                 'not launched yet after D0 saved its epoch-44 state')),
                         why=('the registry YAML was rewritten at 15:49 while a "waiting" probe of the pass was still '
                              'claimed (an unreaped process passed the alive test), which stored the pass as RUNNING; '
                              'the live-state refresh did not fall back from a stale RUNNING'),
                         effect=('no measurement and no running training affected; the refresh rule and the alive test '
                                 'were corrected and the registry rewritten'),
                         lost=(f'about {gap:.1f} minutes of start delay of the pass' if gap is not None else 'start delay'),
                         kind='incident'))
    for r in evs:
        if r.get('event') == 'end' and r.get('rc') not in (0, 3, 4):
            rows.append(dict(source='SGDyna queue event log', when=r.get('time'),
                             what=f"{r.get('job')}: launch ended with exit code {r.get('rc')}",
                             why=('terminated by SIGTERM from the operator side' if r.get('rc') == -15
                                  else 'cause: one of the incident rows above'),
                             effect='no result of this launch entered any table', lost='the GPU time of this launch', kind='failed launch'))
        if r.get('event') == 'failed':
            rows.append(dict(source='SGDyna queue event log', when=r.get('time'),
                             what=f"{r.get('job')}: marked FAILED after {r.get('attempts')} attempts",
                             why='attempt limit reached before the cause was fixed',
                             effect=_after_failure(r.get('job'), evs),
                             lost='the GPU time of these launches', kind='failed launch'))
    if rows:
        frames.append(pd.DataFrame(rows))
    return pd.concat([fr.reindex(columns=sorted(set(sum([list(fr.columns) for fr in frames], [])),
                                      key=lambda c: (c not in frames[0].columns, c))) for fr in frames], ignore_index=True)


def build():
    """All tables that do not need the narrative logic: {sheet: DataFrame}."""
    out = {}
    tr, _ = t06()
    out['06_Training_Results'] = tr
    out['07_Per_Organ'] = t07(tr)
    out['04_Historical_Reference'] = t04()
    out['05_Existing_U4_G_T'] = t05()
    for name, fn in (('08_GT_Gradient_Recovery', t08), ('09_Missing_Error_Decomposition', t09), ('10_Region_ABCD', t10),
                     ('11_Gradient_Distribution', t11), ('12_Covariance_Spectrum', t12), ('13_Gradient_Subspace', t13),
                     ('14_Functional_Diversity', t14), ('15_Task_Utility', t15), ('16_AdamW_Virtual_Update', t16),
                     ('20_Data_Pool_Diversity', t20), ('21_Temporal_Coherence', t21), ('22_Local_Curvature', t22),
                     ('23_Capability_Expansion', t23), ('26_Failures_Limitations', t26)):
        out[name] = fn()
    out['25_Compute_Cost'] = t25(tr)
    g, u = G5.g5_conflict()
    out['17_G5_Conflict_Analysis'] = pd.concat([g, u], ignore_index=True)
    curves = CL.d_curves()
    ep = DR.endpoint()
    curves.insert(0, 'level', 'validation curve')
    ep.insert(0, 'level', 'endpoint')
    pairs = DR.val_pairs()                    # paired differences between the epoch-44 states (pass V)
    if len(pairs):
        pairs.insert(0, 'level', 'paired difference on the validation cases (first arm minus second)')
    out['18_Drift_Diffusion'] = pd.concat([ep, curves, pairs], ignore_index=True)
    out['19_Noise_Matching'] = DR.noise_rows()
    q, exps, reg = queue_tables()
    q.insert(0, 'table', 'registry counts by family and status')
    e = exps.copy()
    e.insert(0, 'table', 'registry')
    keep = ['table', 'id', 'family', 'kind', 'status', 'research_priority', 'order', 'hypothesis_id', 'group', 'seed',
            'exp', 'run_dir', 'scientific_question', 'comparison_group', 'reference_run', 'checkpoint_origin', 'pause_reason',
            'resume_condition', 'budget', 'notes']
    out['02_Queue_Status'] = pd.concat([q, e[[k for k in keep if k in e]]], ignore_index=True)
    out['03_Experiment_Registry'] = e
    return out
