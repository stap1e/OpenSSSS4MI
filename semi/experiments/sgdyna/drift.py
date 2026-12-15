# Research Task SGDyna, Experiment D tables from the branch logs: validation
# curve, endpoint, drift / noise matching of D0-D3 (sections 10 and 18.5).
#
#   D0  natural anchor (one uniformly drawn member of the K = 4 group)
#   D1  g_bar                         (no noise: variance reduced by K)
#   D2  g_bar + block-isotropic noise (same per-block energy on average)
#   D3  g_bar + structured noise      (same first two conditional moments as D0)
# Conditional mean matching of D1 / D2 / D3 with the group mean is a
# mathematical identity (all three apply E[g | group] + zero-mean noise), not
# an empirical finding; what is measured here is the realized noise energy
# against its target and the variability of what the optimizer actually
# received.
import glob
import json
import os

import numpy as np
import pandas as pd

from semi.experiments.sgdyna import collect as CL
from semi.experiments.sgdyna import config as C

BLOCKS = ('encoder', 'bottleneck', 'decoder', 'head')
MODES = ('D0', 'D1', 'D2', 'D3')
FIRST_ITER = (C.BRANCH_FORK_EPOCH + 1) * C.ITERS_PER_EPOCH


def _read(run_dir, name):
    p = os.path.join(run_dir, name)
    if not os.path.exists(p):
        return pd.DataFrame()
    try:
        return pd.read_csv(p)
    except ValueError:
        return pd.DataFrame()


def _cv(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    return float(x.std() / x.mean()) if len(x) > 1 and x.mean() != 0 else float('nan')


def _mean(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    return float(x.mean()) if len(x) else float('nan')


def noise_rows():
    rows = []
    for mode in MODES:
        d = CL.d_run_dir(mode)
        g = _read(d, 'sgdyna_grad.csv')
        if not len(g):
            continue
        g = g.drop_duplicates('iter_num').sort_values('iter_num')
        e = _read(d, 'sgdyna_grad_epoch.csv')
        for epoch in ['all'] + sorted(g['epoch'].unique().tolist()):
            x = g if epoch == 'all' else g[g['epoch'] == epoch]
            row = dict(
                arm=mode, epoch=epoch, n_steps=len(x), first_iter=int(x['iter_num'].min()),
                last_iter=int(x['iter_num'].max()),
                coherence_u=_mean(x['coherence_u']), cos_pair_mean=_mean(x['cos_pair_mean']),
                cos_pair_min=_mean(x['cos_pair_min']), cos_pair_max=_mean(x['cos_pair_max']),
                centered_energy=_mean(x['centered_energy']), noise_energy_target=_mean(x['noise_energy_target']),
                energy_d2_ratio=_mean(x['energy_d2_ratio']), energy_d3_ratio=_mean(x['energy_d3_ratio']),
                energy_d3_ratio_median=float(x['energy_d3_ratio'].median()),
                realized_over_target=(float(x['energy_d3'].sum() / x['noise_energy_target'].sum()) if mode == 'D3'
                                      else float(x['energy_d2'].sum() / x['noise_energy_target'].sum()) if mode == 'D2'
                                      else float(x['dev_energy'].sum() / x['noise_energy_target'].sum())),
                dev_energy_ratio=_mean(x['dev_energy_ratio']),
                cos_anchor_gbar=_mean(x['cos_anchor_gbar']), anchor_dev_ratio=_mean(x['anchor_dev_ratio']),
                norm_ratio_gbar_anchor=_mean(x['norm_ratio_gbar_anchor']),
                norm_gbar=_mean(x['grad_norm_gbar']), norm_anchor=_mean(x['grad_norm_u']),
                applied_u_norm_mean=_mean(x['grad_norm_u_after']), applied_u_norm_std=float(np.nanstd(x['grad_norm_u_after'])),
                applied_u_norm_cv=_cv(x['grad_norm_u_after']), anchor_norm_cv=_cv(x['grad_norm_u']),
                gbar_norm_cv=_cv(x['grad_norm_gbar']),
                joint_conflict_after=_mean(x['joint_conflict_after']), cos_after=_mean(x['grad_cos_after']),
                lambda_eff=_mean(x['lambda_eff']), grad_norm_l=_mean(x['grad_norm_l']),
                loss_u_candidates_mean=_mean(x['loss_u_candidates_mean']),
                n_candidates_mean=_mean(x['n_candidates']))
            # the per-step energy ratio of what the arm applied: the ratio of sums is
            # close to 1 in every arm, the single-step ratio is not (heavy-tailed)
            r = x[{'D3': 'energy_d3_ratio', 'D2': 'energy_d2_ratio'}.get(mode, 'dev_energy_ratio')].astype(float)
            it = np.diff(x['iter_num'].values)
            row.update(
                log_step_iters=(float(np.median(it)) if len(it) else float('nan')),
                per_step_ratio_p10=float(r.quantile(0.10)), per_step_ratio_median=float(r.median()),
                per_step_ratio_p90=float(r.quantile(0.90)), per_step_ratio_mean=float(r.mean()))
            tr_all = sum(x[f'noise_target_{b}'].sum() for b in BLOCKS if f'noise_target_{b}' in x)
            real_all = sum(x[f'noise_real_{b}'].sum() for b in BLOCKS if f'noise_real_{b}' in x)
            row['natural_dev_over_target'] = float(real_all / tr_all) if tr_all > 0 else float('nan')
            # the same quantity of the natural anchor (not applied in D1-D3, logged every step):
            # per-step mean, which is not dominated by the few groups with the largest energy
            tb = sum(x[f'noise_target_{b}'].astype(float) for b in BLOCKS if f'noise_target_{b}' in x)
            rb = sum(x[f'noise_real_{b}'].astype(float) for b in BLOCKS if f'noise_real_{b}' in x)
            ok = (tb > 0) & rb.notna() & tb.notna()
            row['natural_dev_over_target_step_mean'] = float((rb[ok] / tb[ok]).mean()) if int(ok.sum()) else float('nan')
            for b in BLOCKS:
                t, r = x[f'noise_target_{b}'].sum(), x[f'noise_real_{b}'].sum()
                row[f'target_energy_{b}'] = float(t)
                row[f'real_anchor_over_target_{b}'] = float(r / t) if t > 0 else float('nan')
                for k in ('d2', 'd3'):
                    v = x[f'noise_{k}_{b}'].sum()
                    row[f'{k}_over_target_{b}'] = float(v / t) if t > 0 else float('nan')
            if len(e):
                ee = e if epoch == 'all' else e[e['epoch'] == epoch]
                for c in ('fb_nonfinite', 'fb_no_group', 'n_bwd', 'n_fwd_teacher', 'n_fwd_student',
                          'u_samples_forwarded', 'u_grads_used'):
                    if c in ee:
                        row[c] = float(ee[c].sum())
            rows.append(row)
    return pd.DataFrame(rows)


def teacher_student():
    """Teacher-student agreement and selection statistics per epoch (u_epoch_diagnostics.csv)."""
    rows = []
    for mode in MODES:
        e = _read(CL.d_run_dir(mode), 'u_epoch_diagnostics.csv')
        for r in e.to_dict('records'):
            rows.append(dict(arm=mode, **{k: v for k, v in r.items() if k in (
                'epoch', 'n_steps', 'sel_rate', 'conf_mean', 'entropy_mean', 'agree_all', 'agree_selected',
                'grad_norm_l', 'grad_norm_u', 'grad_ratio_u_l', 'grad_share_u', 'grad_cos_lu', 'pseudo_fg_frac')}))
    ref = _read(C.REF_DIR, 'u_epoch_diagnostics.csv')
    for r in ref.to_dict('records'):
        rows.append(dict(arm='REF', **{k: v for k, v in r.items() if k in (
            'epoch', 'n_steps', 'sel_rate', 'conf_mean', 'entropy_mean', 'agree_all', 'agree_selected',
            'grad_norm_l', 'grad_norm_u', 'grad_ratio_u_l', 'grad_share_u', 'grad_cos_lu', 'pseudo_fg_frac')}))
    return pd.DataFrame(rows)


def val_loss_summary():
    """Validation loss of the epoch-44 states measured by the pass V
    (offline/V_val_loss_cases.csv), by arm and model: one row per (arm, model)
    measured on every validation case; empty until the pass has measured
    something. The training loop logged no validation loss."""
    from semi.experiments.sgdyna import endpoint_val_loss as VL
    path = os.path.join(C.OUT_DIR, 'offline', VL.CASES_CSV)
    have, old = VL.done_pairs(path)
    if not have or not len(old):
        return pd.DataFrame()
    old = old[[(a, m) in have for a, m in zip(old['arm'], old['model'])]]
    return VL.summarize(old)


def val_cases():
    """The per-case rows of the pass V for the (arm, model) pairs measured on
    every validation case (see val_loss_summary); empty when there are none."""
    from semi.experiments.sgdyna import endpoint_val_loss as VL
    path = os.path.join(C.OUT_DIR, 'offline', VL.CASES_CSV)
    have, old = VL.done_pairs(path)
    if not have or not len(old):
        return pd.DataFrame()
    return old[[(a, m) in have for a, m in zip(old['arm'], old['model'])]].reset_index(drop=True)


def val_pairs():
    """Paired differences between the epoch-44 states on the same validation cases (pass V), one row
    per (arm a, arm b, model), a minus b: the branches against the natural anchor D0, against each
    other and against REF (see endpoint_val_loss.paired). Empty until two states are measured."""
    from semi.experiments.sgdyna import endpoint_val_loss as VL
    path = os.path.join(C.OUT_DIR, 'offline', VL.CASES_CSV)
    have, old = VL.done_pairs(path)
    if not have or not len(old):
        return pd.DataFrame()
    return VL.paired(old[[(a, m) in have for a, m in zip(old['arm'], old['model'])]])


def endpoint(ref_metrics=None):
    """Branch endpoint (epoch 44) of every arm against REF's own continuation
    and against D0; running arms carry their last validated epoch. The
    validation loss is the one the pass V measured on the saved epoch-44
    state (EMA model, mean over the validation cases); NA with its reason
    where that state was not measured. The paired columns are differences on
    the same validation cases: each arm against the natural anchor D0 and REF
    (EMA model), D3 also against D2."""
    ref = ref_metrics or CL.run_metrics(C.REF_DIR)
    vl = val_loss_summary()
    pairs = val_pairs()

    def _vl(arm, model, col):
        if not len(vl):
            return np.nan
        x = vl[(vl['arm'] == arm) & (vl['model'] == model)]
        if not len(x) or x.iloc[0][col] != x.iloc[0][col]:
            return np.nan
        return float(x.iloc[0][col])

    def _pair(a, b, col):
        if not len(pairs):
            return np.nan
        x = pairs[(pairs['arm_a'] == a) & (pairs['arm_b'] == b) & (pairs['model'] == 'ema')]
        if not len(x) or x.iloc[0][col] != x.iloc[0][col]:
            return np.nan
        return float(x.iloc[0][col])

    def _vl_source(arm, reached):
        if _vl(arm, 'ema', 'ce_all_mean') == _vl(arm, 'ema', 'ce_all_mean'):
            return ('re-measured by the pass V on the saved epoch-44 state with the validation protocol of the '
                    'training loop (the loop logged no validation loss)')
        if not len(vl):
            return 'NA: the loop validates Dice only and the pass V (validation loss of the saved states) has measured nothing yet'
        return 'NA: the epoch-44 state is not measured by the pass V yet' + ('' if reached else ' (the arm has not reached its endpoint)')

    ref_vl = _vl('REF', 'ema', 'ce_all_mean')
    rows = []
    for mode in MODES:
        m = CL.run_metrics(CL.d_run_dir(mode))
        d = CL.d_run_dir(mode)
        per = pd.read_csv(os.path.join(d, 'per_iteration_metrics.csv')) if os.path.exists(os.path.join(d, 'per_iteration_metrics.csv')) else pd.DataFrame()
        row = dict(
            arm=mode, run_status=m['status'], last_validated_epoch=m['final_epoch'],
            initial_ema_dice_ref_ep34=ref.get('ema_ep34', np.nan),
            initial_ema_dice_first_branch_validation=m['initial_ema'],
            initial_epoch=m['initial_epoch'],
            final_ema_dice=(m['ema_ep44'] if m['ema_ep44'] == m['ema_ep44'] else m['final_ema']),
            endpoint_reached=int(m['ema_ep44'] == m['ema_ep44']), final_student_dice=m['final_student'],
            best_ema_dice=m['best_ema'], best_ema_epoch=m['best_ema_epoch'],
            ref_ema_dice_same_epoch=float(np.interp(m['final_epoch'], [e for e, _, _ in ref['curve']],
                                                    [v for _, v, _ in ref['curve']]))
            if ref['curve'] else np.nan,
            ref_ema_dice_ep44=ref.get('ema_ep44', np.nan),
            training_loss_mean_last_epoch=(_mean(per[per['epoch'] == per['epoch'].max()]['loss']) if len(per) else np.nan),
            training_loss_u_mean_last_epoch=(_mean(per[per['epoch'] == per['epoch'].max()]['loss_u']) if len(per) else np.nan),
            # cross-entropy of the averaged probabilities, EMA model, all voxels; see _vl_source
            validation_loss=_vl(mode, 'ema', 'ce_all_mean'),
            validation_loss_fg_ema=_vl(mode, 'ema', 'ce_fg_mean'),
            validation_loss_student=_vl(mode, 'student', 'ce_all_mean'),
            validation_error_rate_ema=_vl(mode, 'ema', 'err_all_mean'),
            validation_dice_remeasured_ema=_vl(mode, 'ema', 'dice_mean'),
            validation_dice_minus_logged=_vl(mode, 'ema', 'dice_minus_logged'),
            ref_validation_loss_ep44=ref_vl,
            validation_loss_delta_vs_ref=_vl(mode, 'ema', 'd_ce_all_mean'),
            validation_loss_paired_sd=_vl(mode, 'ema', 'd_ce_all_sd'),
            validation_loss_delta_vs_ref_median=_vl(mode, 'ema', 'd_ce_all_median'),
            validation_loss_sign_test_p=_vl(mode, 'ema', 'sign_test_p_ce'),
            validation_loss_cases_lower_than_ref=_vl(mode, 'ema', 'n_cases_ce_lower'),
            validation_loss_cases_higher_than_ref=_vl(mode, 'ema', 'n_cases_ce_higher'),
            n_validation_cases=_vl(mode, 'ema', 'n_cases'),
            validation_loss_source=_vl_source(mode, int(m['ema_ep44'] == m['ema_ep44'])),
            # paired on the same validation cases, EMA model: against the natural anchor D0 and against REF
            validation_loss_delta_vs_d0=_pair(mode, 'D0', 'd_ce_all_mean'),
            validation_loss_delta_vs_d0_median=_pair(mode, 'D0', 'd_ce_all_median'),
            validation_loss_sign_test_p_vs_d0=_pair(mode, 'D0', 'sign_test_p_ce'),
            validation_loss_cases_lower_than_d0=_pair(mode, 'D0', 'n_cases_ce_lower'),
            validation_loss_cases_higher_than_d0=_pair(mode, 'D0', 'n_cases_ce_higher'),
            dice_delta_vs_d0_paired_mean=_pair(mode, 'D0', 'd_dice_mean'),
            dice_delta_vs_d0_paired_median=_pair(mode, 'D0', 'd_dice_median'),
            dice_sign_test_p_vs_d0=_pair(mode, 'D0', 'sign_test_p_dice'),
            dice_cases_higher_than_d0=_pair(mode, 'D0', 'n_cases_dice_higher'),
            dice_cases_lower_than_d0=_pair(mode, 'D0', 'n_cases_dice_lower'),
            dice_delta_vs_ref_paired_mean=_pair(mode, 'REF', 'd_dice_mean'),
            dice_sign_test_p_vs_ref=_pair(mode, 'REF', 'sign_test_p_dice'),
            # D3 against D2 (10.13 of the task sheet: an improvement of D3 over D2 would support an
            # independent role of the covariance structure); on the D3 row only
            validation_loss_delta_d3_minus_d2=(_pair('D3', 'D2', 'd_ce_all_mean') if mode == 'D3' else np.nan),
            validation_loss_delta_d3_minus_d2_median=(_pair('D3', 'D2', 'd_ce_all_median') if mode == 'D3' else np.nan),
            validation_loss_sign_test_p_d3_minus_d2=(_pair('D3', 'D2', 'sign_test_p_ce') if mode == 'D3' else np.nan),
            dice_delta_d3_minus_d2_paired_mean=(_pair('D3', 'D2', 'd_dice_mean') if mode == 'D3' else np.nan),
            dice_sign_test_p_d3_minus_d2=(_pair('D3', 'D2', 'sign_test_p_dice') if mode == 'D3' else np.nan),
            gpu_hours=m['gpu_hours'], peak_gpu_memory_gb=m['peak_gpu_mem_gb'], optimizer_steps=m['total_iters'],
            **{f'dice_c{i + 1}': m[f'dice_c{i + 1}'] for i in range(len(C.ORGAN_NAMES))})
        row['delta_vs_ref_same_epoch'] = row['final_ema_dice'] - row['ref_ema_dice_same_epoch']
        rows.append(row)
    df = pd.DataFrame(rows)
    # against D0 at the SAME epoch only: an arm at its endpoint is never compared with D0's interim value
    d0 = df.loc[df['arm'] == 'D0']
    d0_val = float(d0['final_ema_dice'].iloc[0]) if len(d0) and d0['final_ema_dice'].iloc[0] == d0['final_ema_dice'].iloc[0] else np.nan
    d0_ep = d0['last_validated_epoch'].iloc[0] if len(d0) else None
    same = df['last_validated_epoch'] == d0_ep
    df['delta_vs_D0'] = np.where(same, df['final_ema_dice'] - d0_val, np.nan)
    df['delta_vs_D0'] = pd.to_numeric(df['delta_vs_D0'], errors='coerce')
    df['na_reason_delta_vs_D0'] = np.where(
        df['delta_vs_D0'] == df['delta_vs_D0'], '',
        np.where(d0_val != d0_val, 'D0 has not validated yet',
                 f'D0 is at epoch {int(d0_ep) if d0_ep is not None else "NA"} and this arm at another epoch: arms are '
                 'never compared at different epochs (D0 has not reached its endpoint)'))
    return df


def compute_cost():
    """Wall time, seconds per optimizer step and memory of the D branches."""
    rows = []
    ev = os.path.join(C.OUT_DIR, 'queue_state', 'events.jsonl')
    starts = {}
    if os.path.exists(ev):
        with open(ev) as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if r.get('event') == 'start' and str(r.get('job', '')).startswith('D:'):
                    starts.setdefault(r['job'], r['time'])
    for mode in MODES:
        d = CL.d_run_dir(mode)
        m = CL.run_metrics(d)
        g = _read(d, 'sgdyna_grad.csv')
        row = dict(experiment_id=f'SGDyna:D:{mode}', status=m['status'], optimizer_steps=np.nan, sec_per_step=np.nan,
                   gpu_hours=m['gpu_hours'], peak_gpu_memory_gb=m['peak_gpu_mem_gb'], note='')
        if len(g):
            steps = int(g['iter_num'].max()) - C.BRANCH_FORK_EPOCH * C.ITERS_PER_EPOCH
            row['optimizer_steps'] = steps
            first = os.path.join(d, 'case_split_hash.json')
            key = f'D:{mode}'
            t0 = pd.Timestamp(starts[key]) if key in starts else None
            if t0 is None and os.path.exists(first):
                t0 = pd.Timestamp(os.path.getctime(first), unit='s')
            t1 = pd.Timestamp(os.path.getmtime(os.path.join(d, 'sgdyna_grad.csv')), unit='s')
            if t0 is not None and steps > 0:
                row['sec_per_step'] = (t1 - t0).total_seconds() / steps      # includes validation time
                if m['gpu_hours'] != m['gpu_hours']:
                    row['gpu_hours'] = (t1 - t0).total_seconds() / 3600.0
                    row['note'] = 'elapsed so far (run in progress)'
        rows.append(row)
    return pd.DataFrame(rows)
