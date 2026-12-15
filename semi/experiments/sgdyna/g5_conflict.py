# Research Task SGDyna, section 9.5: G5 detailed conflict analysis from the
# existing per-step logs (mech_grad.csv, v2_update.csv) of the natural
# reference REF and of the G5 arm (remove the supervised-conflicting component
# of the U gradient, norm NOT restored). No new training.
#
# With c_t = cosine(g_s_t, g_u_t) and C_t = max(0, -c_t):
#   removed vector norm      ||g_u_t|| C_t
#   RemovedEnergyRatio       sum_t ||g_u_t||^2 C_t^2 / sum_t ||g_u_t||^2
#   joint norm after G5      sqrt(||g_s||^2 + ||g_u||^2 (1 - C_t^2))   (c_t < 0; else unchanged)
# The G5 arm also logs what it actually applied (grad_norm_u_after,
# grad_norm_total_after, intervened): the measured change is reported next to
# the formula on the same rows.
# Correction 2026-12-10: the first version applied the formula to every row,
# which gave a spurious mean of -7.7 % (non-conflict rows were compared with
# sqrt(||g_s||^2 + ||g_u||^2) instead of their own joint norm). With the rule
# as stated, the joint norm rises slightly on conflict rows (+1.3 % on
# average), which is what the G5 arm measured.
# Sampling is reported with every number: REF logged every 100 iterations
# (375 rows), G5 every 25 (1500 rows); neither is every step.
import os

import numpy as np
import pandas as pd

from semi.experiments.sgdyna import config as C

PHASES = (('all', 0, 74), ('early_0_9', 0, 9), ('10_33', 10, 33), ('34_53', 34, 53), ('late_54_74', 54, 74))
BLOCKS = ('enc1', 'enc2', 'enc3', 'enc4', 'bottleneck', 'dec4', 'dec3', 'dec2', 'dec1', 'head', 'other')


def _load(run_dir, name):
    p = os.path.join(run_dir, name)
    if not os.path.exists(p):
        return pd.DataFrame()
    try:
        return pd.read_csv(p)
    except ValueError:
        return pd.DataFrame()


def phase_rows(arm, run_dir):
    m = _load(run_dir, 'mech_grad.csv')
    if not len(m):
        return []
    m = m.drop_duplicates('iters').sort_values('iters')
    step = float(np.median(np.diff(m['iters'].values))) if len(m) > 1 else float('nan')
    m['C'] = (-m['grad_cos_lu']).clip(lower=0)
    m['w'] = m['grad_norm_u'] ** 2
    # the formula (orthogonality after removal) holds on conflict rows only; elsewhere nothing changes
    m['total_formula'] = np.where(
        m['C'] > 0, np.sqrt(m['grad_norm_l'] ** 2 + m['grad_norm_u'] ** 2 * (1 - m['C'] ** 2)),
        m['grad_norm_total'])
    after = 'grad_norm_u_after' in m and m['grad_norm_u_after'].notna().any()
    rows = []
    for ph, e0, e1 in PHASES:
        d = m[(m['epoch'] >= e0) & (m['epoch'] <= e1)]
        if not len(d):
            continue
        conf = d['C'] > 0
        w = d['w'].sum()
        rel = (d['total_formula'] - d['grad_norm_total']) / d['grad_norm_total']
        base = dict(
            arm=arm, phase=ph, epoch_from=e0, epoch_to=e1, n_rows=len(d), log_step_iters=step,
            conflict_frequency=float(conf.mean()),
            conflict_severity_mean_C=float(d.loc[conf, 'C'].mean()) if conf.any() else 0.0,
            conflict_severity_max_C=float(d['C'].max()),
            mean_cos_lu=float(d['grad_cos_lu'].mean()),
            removed_energy_ratio=float((d['w'] * d['C'] ** 2).sum() / w) if w > 0 else float('nan'),
            removed_norm_mean_conflict_steps=float((d.loc[conf, 'grad_norm_u'] * d.loc[conf, 'C']).mean())
            if conf.any() else 0.0,
            removed_norm_rel_to_u=float(d.loc[conf, 'C'].mean()) if conf.any() else 0.0,
            u_to_s_norm_ratio=float((d['grad_norm_u'] / d['grad_norm_l']).mean()),
            u_s_norm_ratio_p99=float((d['grad_norm_u'] / d['grad_norm_l']).quantile(0.99)),
            u_s_norm_ratio_max=float((d['grad_norm_u'] / d['grad_norm_l']).max()),
            share_u_times_C_above_2=float(((d['grad_norm_u'] / d['grad_norm_l']) * d['C'] > 2).mean()),
            u_norm_natural=float(d['grad_norm_u'].mean()),
            joint_norm_natural=float(d['grad_norm_total'].mean()),
            joint_norm_after_g5_formula=float(d['total_formula'].mean()),
            joint_norm_change_ratio=float(rel.mean()),          # formula, all rows of the phase
            joint_norm_change_formula_mean=float(rel.mean()),
            joint_norm_change_formula_median=float(rel.median()),
            joint_norm_change_formula_on_conflict_rows=float(rel[conf].mean()) if conf.any() else 0.0)
        if after:
            g5 = m  # the G5 arm's own applied quantities (measured, not a formula)
            dd = g5[(g5['epoch'] >= e0) & (g5['epoch'] <= e1)]
            meas = (dd['grad_norm_total_after'] - dd['grad_norm_total']) / dd['grad_norm_total']
            base.update(
                intervened_fraction=float(dd['intervened'].mean()) if dd['intervened'].notna().any() else np.nan,
                u_norm_applied=float(dd['grad_norm_u_after'].mean()),
                u_norm_applied_over_natural=float((dd['grad_norm_u_after'] / dd['grad_norm_u']).mean()),
                joint_norm_applied=float(dd['grad_norm_total_after'].mean()),
                joint_norm_applied_over_natural=float(meas.mean()),
                joint_norm_applied_over_natural_median=float(meas.median()),
                cos_after=float(dd['grad_cos_after'].mean()))
        rows.append(base)
        for b in BLOCKS:
            cb, nb, sb = f'gl_cos_{b}', f'gl_norm_u_{b}', f'gl_norm_s_{b}'
            if cb not in m:
                continue
            wb = d[nb] ** 2
            rows.append(dict(
                arm=arm, phase=ph, epoch_from=e0, epoch_to=e1, n_rows=len(d), log_step_iters=step, block=b,
                conflict_frequency=float((d[cb] < 0).mean()),
                conflict_severity_mean_C=float((-d.loc[d[cb] < 0, cb]).mean()) if (d[cb] < 0).any() else 0.0,
                mean_cos_lu=float(d[cb].mean()),
                removed_energy_ratio=float((wb * (-d[cb]).clip(lower=0) ** 2).sum() / wb.sum()) if wb.sum() > 0 else np.nan,
                u_to_s_norm_ratio=float((d[nb] / d[sb]).mean()),
                u_energy_share=float((d[nb] ** 2).sum() / (d['grad_norm_u'] ** 2).sum())))
    return rows


def update_rows(arm, run_dir):
    """The actual AdamW update: norm and its cosines with g_s and with the
    applied U gradient (v2_update.csv, every 100 iterations)."""
    u = _load(run_dir, 'v2_update.csv')
    if not len(u):
        return []
    u = u.drop_duplicates('iters').sort_values('iters')
    step = float(np.median(np.diff(u['iters'].values))) if len(u) > 1 else float('nan')
    out = []
    for ph, e0, e1 in PHASES:
        d = u[(u['epoch'] >= e0) & (u['epoch'] <= e1)]
        if not len(d):
            continue
        row = dict(arm=arm, phase=ph, epoch_from=e0, epoch_to=e1, n_rows=len(d), log_step_iters=step)
        for c in ('update_norm', 'upd_rel_norm', 'upd_cos_s', 'upd_cos_u', 'upd_cos_u_app', 'upd_cos_total',
                  'upd_norm_encoder', 'upd_norm_bottleneck', 'upd_norm_decoder', 'upd_norm_head'):
            if c in d:
                row[c + '_mean'] = float(d[c].mean()) if d[c].notna().any() else np.nan
                row[c + '_std'] = float(d[c].std()) if d[c].notna().sum() > 1 else np.nan
        out.append(row)
    return out


def g5_conflict():
    rows = []
    for arm, run_dir in (('REF', C.REF_DIR), ('G5', C.ref_dir('v2_FLARE10_s2026_G5_remove_conflict'))):
        rows += [dict(scope='global', **r) for r in phase_rows(arm, run_dir) if 'block' not in r]
        rows += [dict(scope='block', **r) for r in phase_rows(arm, run_dir) if 'block' in r]
    upd = []
    for arm, run_dir in (('REF', C.REF_DIR), ('G5', C.ref_dir('v2_FLARE10_s2026_G5_remove_conflict'))):
        upd += update_rows(arm, run_dir)
    return pd.DataFrame(rows), pd.DataFrame(upd)


def main(table_dir=None):
    table_dir = table_dir or C.TABLE_DIR
    os.makedirs(table_dir, exist_ok=True)
    grad, upd = g5_conflict()
    p1 = os.path.join(table_dir, '17_G5_Conflict_Analysis.csv')
    p2 = os.path.join(table_dir, '17_G5_Actual_Update.csv')
    tmp = p2 + '.tmp'
    upd.to_csv(tmp, index=False)
    os.replace(tmp, p2)
    tmp = p1 + '.tmp'
    grad.to_csv(tmp, index=False)
    os.replace(tmp, p1)                    # last: with p2 it marks the analysis as finished
    return grad, upd
