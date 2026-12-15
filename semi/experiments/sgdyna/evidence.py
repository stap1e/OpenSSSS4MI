# Research Task SGDyna: the evidence used by the overview sheet, the hypothesis
# assessment, the figures and the reports. Every entry is read from the result
# tables; nothing is typed in. The evidence class of each family is fixed here:
#
#   observed        measured on runs / logs (final Dice, curves, logged gradients)
#   identity        mathematical identity, checked numerically (A1-A9, D0-D3 moments)
#   local           offline diagnostic at a fixed state (one step, fixed batches)
#   intervention    causal intervention on real training (G2-G6, U4, T, D0-D3, pools)
#   explanation     a reading of the evidence (never a measurement)
import numpy as np
import pandas as pd

from semi.experiments.sgdyna import collect as CL
from semi.experiments.sgdyna import drift as DR
from semi.experiments.sgdyna import g5_conflict as G5M
from semi.experiments.sgdyna import tables as T

EPS = ['ep10', 'ep34', 'ep52', 'ep74']
SRC = ['L', 'H', 'V']


def _mean(df, mask, col):
    if df is None or not len(df) or col not in df:
        return np.nan
    x = df.loc[mask, col]
    x = x[np.isfinite(x)]
    return float(x.mean()) if len(x) else np.nan


def _std(df, mask, col):
    if df is None or not len(df) or col not in df:
        return np.nan
    x = df.loc[mask, col]
    x = x[np.isfinite(x)]
    return float(x.std()) if len(x) > 1 else np.nan


def _n_pos(df, mask, col):
    if df is None or not len(df) or col not in df:
        return (0, 0)
    x = df.loc[mask, col]
    x = x[np.isfinite(x)]
    return (int((x > 0).sum()), int(len(x)))


def collect():
    E = {}
    # ---- Experiment A -------------------------------------------------------
    a = T.a_batch()
    E['A'] = a
    for ck in EPS:
        for s in SRC:
            m = (a['ckpt'] == ck) & (a['source'] == s) if len(a) else None
            for col, key in (('norm_ratio', 'norm_ratio'), ('direction_recovery', 'direction_recovery'),
                             ('projection_recovery', 'projection_recovery'), ('relative_gradient_error', 'relative_gradient_error'),
                             ('voxel_coverage', 'voxel_coverage'), ('residual_coverage', 'residual_coverage'),
                             ('teacher_acc_vox', 'teacher_accuracy')):
                E[f'A.{key}.{ck}.{s}'] = _mean(a, m, col)
            if len(a):
                nf = a['norm_full'].where(a['norm_full'] > 0)
                for col, num in (('missing_over_full', 'norm_missing'), ('error_over_full', 'norm_error')):
                    E[f'A.{col}.{ck}.{s}'] = _mean(a.assign(_r=a[num] / nf), m, '_r')
            for name in ('full', 'pseudo', 'selected', 'missing', 'error', 'rand'):
                E[f'A.cos_{name}_v.{ck}.{s}'] = _mean(a, m, f'cos_{name}_v')
            E[f'A.conflict_masked_pl.{ck}.{s}'] = _mean(a, m, 'sign_masked_pl')
            E[f'A.conflict_full.{ck}.{s}'] = _mean(a, m, 'sign_full')
            E[f'A.err_identity.{ck}.{s}'] = max(abs(_mean(a, m, 'err_full_regions')),
                                                 abs(_mean(a, m, 'err_fixmatch_vs_pseudo')), abs(_mean(a, m, 'err_ce_dice')))
    # voxel regions: what share of the pseudo gradient (squared norm) comes from region A
    reg = T._many(r'A_regions_ep\d+\.csv')
    E['A_regions'] = reg
    if len(reg) and 'norm_pl' in reg:
        for ck in EPS:
            for s_ in SRC:
                x = reg[(reg['ckpt'] == ck) & (reg['source'] == s_)]
                if not len(x):
                    continue
                a_ = x[x['region'] == 'A'][['batch', 'norm_pl', 'norm_gt']].rename(
                    columns={'norm_pl': 'norm_pl_A', 'norm_gt': 'norm_gt_A'})
                b_ = x[x['region'] == 'B'][['batch', 'norm_pl', 'norm_gt']].rename(
                    columns={'norm_pl': 'norm_pl_B', 'norm_gt': 'norm_gt_B'})
                y = b_.merge(a_, on='batch', how='inner')
                den = y['norm_pl_A'] ** 2 + y['norm_pl_B'] ** 2
                sh = (y['norm_pl_A'] ** 2 / den.where(den > 0)).replace([np.inf, -np.inf], np.nan)
                E[f'A.pseudo_share_regionA.{ck}.{s_}'] = float(sh.mean()) if sh.notna().any() else np.nan
                E[f'A.regionB_gt_over_regionA.{ck}.{s_}'] = (float((y['norm_gt_B'] ** 2).sum() / (y['norm_gt_A'] ** 2).sum())
                                                             if (y['norm_gt_A'] ** 2).sum() > 0 else np.nan)
    # ---- Experiment B -------------------------------------------------------
    b = T.b_dist()
    sub = T._many(r'B_subspace_ep\d+\.csv')
    E['B'], E['B_sub'] = b, sub
    if len(sub):
        sub = sub[sub['threshold'].isna()] if 'threshold' in sub else sub
    for ck in EPS:
        for s in ('S_ref', 'S_held', 'U', 'Joint', 'R_iso', 'R_block'):
            m = (b['ckpt'] == ck) & (b['set'] == s) if len(b) else None
            for col, key in (('effective_rank', 'eff_rank'), ('coherence', 'coherence'), ('pairwise_cos_mean', 'pairwise_cos'),
                             ('mean_of_norms', 'norm'), ('covariance_trace', 'cov_trace')):
                E[f'B.{key}.{s}.{ck}'] = _mean(b, m, col)
        for s in ('U', 'S_held', 'Joint', 'R_block'):
            m = (sub['ckpt'] == ck) & (sub['set'] == s) if len(sub) else None
            for col in ('d_new', 'd_mean', 'd_noise'):
                E[f'B.{col}.{s}.{ck}'] = _mean(sub, m, col)
    # ---- Experiment P -------------------------------------------------------
    p = T.p_sets()
    po = T._many(r'P_overlap_ep\d+\.csv')
    var = T._off('P_variation_ep34.csv')
    E['P'], E['P_overlap'], E['P_variation'] = p, po, var
    for ck in EPS:
        for s in p['set'].unique() if len(p) else []:
            m = (p['ckpt'] == ck) & (p['set'] == s)
            E[f'P.eff_rank.{s}.{ck}'] = _mean(p, m, 'effective_rank')
            E[f'P.coherence.{s}.{ck}'] = _mean(p, m, 'coherence')
            E[f'P.d_new.{s}.{ck}'] = _mean(p, m, 'd_new')
            E[f'P.mean_cos_v.{s}.{ck}'] = _mean(p, m, 'mean_utility_cos')
            E[f'P.member_cos_v.{s}.{ck}'] = _mean(p, m, 'member_mean_cos')
        for s in po['set'].unique() if len(po) else []:
            E[f'P.overlap_with_U.{s}.{ck}'] = _mean(po, (po['ckpt'] == ck) & (po['set'] == s), 'principal_overlap_top5_with_U')
    for lvl in var['level'].unique() if len(var) else []:
        E[f'P.variation.{lvl}'] = _mean(var, var['level'] == lvl, 'variance_trace')
        E[f'P.variation_frac.{lvl}'] = _mean(var, var['level'] == lvl, 'fraction_of_total')
    # ---- Experiment C / F ---------------------------------------------------
    c = T._many(r'C_adamw_ep\d+\.csv')
    f = T._many(r'F_function_ep\d+\.csv')
    E['C'], E['F'] = c, f
    if len(c):
        for (ck, cand), g in c.groupby(['ckpt', 'candidate']):
            # the counterfactual candidates X_* are real AdamW steps too and carry the variant name "counterfactual"
            ga = g[g['variant'].isin(('adamw', 'counterfactual'))]
            real = ga['variant'].isin(('adamw', 'counterfactual'))      # every row of ga: a real AdamW step
            for col, key in (('marginal_utility_ce', 'util'), ('marginal_utility_margin', 'util_margin'),
                             ('update_norm_ratio_vs_natural', 'upd_ratio'), ('update_cos_natural', 'upd_cos'),
                             ('net_correction', 'netcorr'), ('correction_rate', 'corr_rate'), ('regression_rate', 'regr_rate'),
                             ('d_margin_initially_wrong', 'dmargin_wrong'), ('functional_update_norm', 'fnorm'),
                             ('utility_hard_cases', 'util_hard'), ('utility_other_cases', 'util_other')):
                E[f'C.{key}.{cand}.{ck}'] = _mean(ga, real, col)
            npos, n = _n_pos(ga, real, 'marginal_utility_ce')
            E[f'C.util_npos.{cand}.{ck}'] = (npos, n)
            E[f'C.util_std.{cand}.{ck}'] = _std(ga, real, 'marginal_utility_ce')
            E[f'C.eq_util.{cand}.{ck}'] = _mean(g, g['variant'] == 'equal_displacement', 'marginal_utility_ce')
            E[f'C.novelty.{cand}.{ck}'] = _mean(ga, real, 'novelty')
            for col in [k for k in g.columns if k.startswith('cos_v_')]:
                E[f'C.{col}.{cand}.{ck}'] = _mean(ga, real, col)
        for ck in c['ckpt'].unique():
            E[f'C.lr.{ck}'] = _mean(c, c['ckpt'] == ck, 'lr')          # the LR of the saved step of that state
    if len(f):
        for ck, g in f.groupby('ckpt'):
            gf = g[g['variant'] == 'function_space']
            gr = g[g['variant'] == 'raw_gradient']
            E[f'F.fe_rank.{ck}'] = _mean(gf, gf['variant'] == 'function_space', 'functional_effective_rank')
            E[f'F.cos_supp_u.{ck}'] = _mean(gf, gf['variant'] == 'function_space', 'cos_supervised_vs_natural_u_function')
            E[f'F.pair_cos.{ck}'] = _mean(gf, gf['variant'] == 'function_space', 'functional_pairwise_cos_mean')
            E[f'F.novelty_steps.{ck}'] = _mean(gf, gf['variant'] == 'function_space', 'functional_novelty_vs_supervised_steps')
            E[f'F.raw_vs_adam_cos.{ck}'] = _mean(gr, gr['variant'] == 'raw_gradient', 'cos_raw_vs_adamw_function')
    # ---- Experiment E -------------------------------------------------------
    e = T._off('E_pool_summary.csv')
    E['E'] = e
    for pool in e['pool'].unique() if len(e) else []:
        m = e['pool'] == pool
        for col in ('effective_rank', 'd_new', 'd_mean', 'adamw_marginal_utility_ce_mean', 'first_order_utility_mean_cos',
                    'cos_mean_u_mean_s', 'mean_of_norms', 'coherence', 'adamw_scaled_utility_ce_mean',
                    'adamw_scaled_utility_ce_std', 'adamw_scaled_utility_ce_frac_positive', 'scaled_step_norm',
                    'first_order_utility_frac_aligned'):
            E[f'E.{col}.{pool}'] = _mean(e, m, col)
    # ---- Experiment G -------------------------------------------------------
    g = T._off('G_curvature_ep34.csv')
    E['G'] = g
    for d in g['direction'].unique() if len(g) else []:
        m = g['direction'] == d
        for col in ('curvature_s', 'curvature_step_scale', 'linear_regime_residual', 'fd_curvature_s', 'fd_curvature_s_validation',
                    'first_order_supervised', 'first_order_validation', 'adamw_marginal_utility_ce', 'adamw_supervised_loss_change',
                    'validation_risk_change_plus', 'validation_risk_change_plus_local', 'supervised_loss_change_plus',
                    'curvature_ratio_vs_random', 'cos_with_g_s'):
            E[f'G.{col}.{d}'] = _mean(g, m, col)
    # ---- Experiment T -------------------------------------------------------
    E['T'] = T._off('T_temporal.csv')
    E['T_cross'] = T._off('T_cross_arm.csv')
    # ---- existing and new training ------------------------------------------
    grad, upd = G5M.g5_conflict()
    E['G5'], E['G5_update'] = grad, upd
    for arm in ('REF', 'G5'):
        m = (grad['scope'] == 'global') & (grad['arm'] == arm) & (grad['phase'] == 'all')
        for col in ('conflict_frequency', 'conflict_severity_mean_C', 'removed_energy_ratio', 'joint_norm_change_ratio',
                    'joint_norm_change_formula_mean', 'joint_norm_change_formula_on_conflict_rows',
                    'joint_norm_applied_over_natural', 'intervened_fraction', 'u_norm_applied_over_natural',
                    'u_to_s_norm_ratio', 'u_s_norm_ratio_p99', 'conflict_severity_max_C',
                    'removed_norm_rel_to_u'):
            E[f'G5.{col}.{arm}'] = _mean(grad, m, col)
        mu = (upd['arm'] == arm) & (upd['phase'] == 'all')
        E[f'G5.update_norm.{arm}'] = _mean(upd, mu, 'update_norm_mean')
        E[f'G5.upd_cos_s.{arm}'] = _mean(upd, mu, 'upd_cos_s_mean')
    tr, ref_final = T.t06()
    E['training'], E['ref_final'] = tr, ref_final
    for r in tr.itertuples():
        E[f'Train.final.{r.experiment_id}'] = r.final_ema_dice
        E[f'Train.best.{r.experiment_id}'] = r.best_ema_dice
        E[f'Train.status.{r.experiment_id}'] = r.run_status
        E[f'Train.ema44.{r.experiment_id}'] = getattr(r, 'ema_ep44')
    curves = CL.d_curves()
    ep = DR.endpoint()
    E['d_curves'], E['d_endpoint'] = curves, ep
    E['D_val_pairs'] = DR.val_pairs()                 # paired differences between the epoch-44 states (pass V)
    E['T_temporal'], E['T_cross_arm'] = T._off('T_temporal.csv'), T._off('T_cross_arm.csv')
    for r in ep.itertuples():
        for col in ('final_ema_dice', 'ref_ema_dice_same_epoch', 'delta_vs_ref_same_epoch', 'delta_vs_D0', 'endpoint_reached',
                    'last_validated_epoch', 'validation_loss', 'validation_loss_delta_vs_ref', 'validation_loss_paired_sd',
                    'validation_loss_cases_lower_than_ref', 'validation_loss_cases_higher_than_ref', 'n_validation_cases',
                    'validation_loss_fg_ema', 'validation_dice_minus_logged', 'validation_loss_delta_vs_ref_median',
                    'validation_error_rate_ema', 'validation_loss_student', 'validation_loss_sign_test_p',
                    'validation_loss_delta_vs_d0', 'validation_loss_delta_vs_d0_median', 'validation_loss_sign_test_p_vs_d0',
                    'validation_loss_cases_lower_than_d0', 'validation_loss_cases_higher_than_d0',
                    'dice_delta_vs_d0_paired_mean', 'dice_sign_test_p_vs_d0', 'validation_loss_delta_d3_minus_d2',
                    'validation_loss_sign_test_p_d3_minus_d2', 'dice_delta_d3_minus_d2_paired_mean', 'dice_sign_test_p_d3_minus_d2'):
            E[f'D.{col}.{r.arm}'] = getattr(r, col)
        if getattr(r, 'ref_validation_loss_ep44', np.nan) == getattr(r, 'ref_validation_loss_ep44', np.nan):
            E['D.ref_validation_loss'] = getattr(r, 'ref_validation_loss_ep44')      # REF's own loss at epoch 44
    v2 = T._v2('Overview')
    E['v2_overview'] = v2
    return E


CLASS = dict(A='local (counterfactual decomposition at a fixed state; identities are mathematical)',
             B='local (gradient statistics at a fixed state)', P='local', C='local (one real AdamW step at a fixed state)',
             F='local', E='local', G='local', T='observed (saved checkpoints, coarse)', G5='observed (sampled logs)',
             Train='observed (final EMA Dice of real training)', D='intervention (real training branches)')
