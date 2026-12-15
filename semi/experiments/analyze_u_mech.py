#!/usr/bin/env python
# analyze_u_mech.py — tables of the U-mech mechanism study, from the run files.
#
# Reads every arm of the registry (u_mech_arms.py): the new namespace
# (<NEW_ROOT>/train_u_mech/...), the shared U-gain arms and the existing
# U-gain runs (<PROD_ROOT>/train_u_gain/...). Writes, under
# results/u_gain_mechanisms/:
#   tables/*.csv, *.jsonl     one row per run / seed / epoch / contrast
#   MECHANISM_EXPERIMENT_REGISTRY.yaml   (u_mech_registry.py, live status)
#   U_GAIN_MECHANISM_RESULTS.xlsx        (--xlsx, needs openpyxl)
#   figures/*.png, *.pdf                 (--plots)
#
# Nothing here estimates a missing value: a run that is not completed has
# empty outcome fields and its status in the table. torch is not imported.
import argparse
import glob
import json
import math
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from semi.experiments import u_mech_arms as A  # noqa: E402
from semi.experiments import u_mech_registry as REG  # noqa: E402

NOISE = 0.0091        # largest within-seed replicate range of the U-gain reference arms
ORGANS = None         # class names, lazily from utils.classes


def organs(nclass=14):
    global ORGANS
    if ORGANS is None:
        try:
            from utils.classes import CLASSES
            ORGANS = list(CLASSES['flare22'])
        except Exception:
            ORGANS = ['Background'] + [f'organ{c}' for c in range(1, nclass)]
    return ORGANS


# ---------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------

def _json(path):
    if not os.path.exists(path):
        return {}
    try:
        with open(path) as fh:
            return json.load(fh)
    except Exception:
        return {}


def _csv(path, keys):
    """CSV de-duplicated on `keys` (LAST row wins: a --resume may re-run epochs)."""
    if not os.path.exists(path):
        return None
    try:
        df = pd.read_csv(path)
    except Exception:
        return None
    if df is None or len(df) == 0:
        return None
    return df.drop_duplicates(subset=keys, keep='last').sort_values(keys[0])


def _f(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else np.nan
    except (TypeError, ValueError):
        return np.nan


def _curve(df, model, col='mdice'):
    out = {}
    if df is None:
        return out
    for _, r in df[df['model'] == model].iterrows():
        out[int(r['epoch'])] = _f(r[col])
    return out


def _per_class(df, model):
    out = {}
    if df is None:
        return out
    for _, r in df[df['model'] == model].iterrows():
        out[int(r['epoch'])] = {int(c[len('dice_c'):]): _f(r[c]) for c in df.columns
                                if c.startswith('dice_c')}
    return out


def run_status(run_dir):
    if not run_dir or not os.path.isdir(run_dir):
        return 'not_started'
    s = _json(os.path.join(run_dir, 'experiment_summary.json'))
    alive = False
    lock = os.path.join(run_dir, '.chain_running')
    if os.path.exists(lock):
        try:
            os.kill(int(open(lock).read().strip()), 0)
            alive = True
        except (OSError, ValueError):
            alive = False
    if s:
        return 'completed' if s.get('status') == 'completed' else ('running' if alive else 'interrupted')
    return 'running' if alive else 'interrupted'


def _holder_alive(run_dir):
    lock = os.path.join(run_dir, '.chain_running')
    if not os.path.exists(lock):
        return False
    try:
        os.kill(int(open(lock).read().strip()), 0)
        return True
    except (OSError, ValueError):
        return False


def fork_epoch_of(init_checkpoint):
    """Epoch of the checkpoint a branch starts from: fork_ep{E}.pth -> E, the
    completed U-gain latest.pth -> 74."""
    if not init_checkpoint:
        return None
    base = os.path.basename(init_checkpoint)
    if base.startswith('fork_ep') and base.endswith('.pth'):
        return int(base[len('fork_ep'):-len('.pth')])
    if base == 'latest.pth':
        return 74
    return None


def load_run(run_dir, arm, seed, replica=''):
    """Outcome row of one run (public fields) + its curves (private, '_')."""
    r = dict(experiment_id=arm.id, arm=arm.name, group=arm.group, kind=arm.kind,
             seed=seed, replica=replica, run_dir=run_dir or '', priority=arm.priority,
             core=arm.core, oracle=arm.oracle, exploratory=arm.exploratory,
             dataset='FLARE10', labeled=10, backbone='unet_3D_wtcls',
             intervention=arm.intervention, independent_variable=arm.independent,
             shared_baseline=arm.reference, initial_checkpoint=arm.init,
             training_budget=arm.budget, configuration='', lambda_u=np.nan,
             lambda_hi=np.nan, schedule='', tau=np.nan, norm='', teacher='',
             targets='', student_view='', names_from='train_u', pool_size=0,
             grad_mode='natural', mech_target='teacher', feature=False, lr_mode='native',
             fork_continue=False, fork_epoch=np.nan, epochs_trained=np.nan,
             final_epoch=np.nan, optimization_steps=np.nan, final_ema=np.nan,
             best_ema=np.nan, final_student=np.nan, best_student=np.nan, auc_ema=np.nan,
             fork_ema=np.nan, train_ema_end=np.nan, train_student_end=np.nan, gap_end=np.nan,
             pl_sel_acc_end=np.nan, pl_acc_end=np.nan, grad_ratio_mid=np.nan,
             grad_ratio_end=np.nan, grad_cos_mid=np.nan, grad_cos_end=np.nan,
             grad_conflict_end=np.nan, update_norm_mean=np.nan, lambda_eff_mean=np.nan,
             degenerate_frac=np.nan, intervened_frac_mean=np.nan, gpu_hours=np.nan,
             peak_gpu_mem_gb=np.nan,
             stop_reason='', notes=arm.notes, variant=arm.variant or '')
    if not run_dir or not os.path.isdir(run_dir):
        r['status'] = 'not_started'
        r['_ema'], r['_student'], r['_train_ema'], r['_train_student'], r['_per_class'] = {}, {}, {}, {}, {}
        r['_dia'] = r['_grd'] = None
        return r
    r['status'] = run_status(run_dir)
    cfg = _json(os.path.join(run_dir, 'config_effective.json'))
    spec = cfg.get('u_term_spec') or {}
    mech = spec.get('mech') or {}
    eff = cfg.get('args_effective') or {}
    summ = _json(os.path.join(run_dir, 'experiment_summary.json'))
    args = cfg.get('args_effective') or {}
    r.update(
        configuration=' '.join(
            f'{k}={v}' for k, v in sorted((mech or {}).items())
            if k in ('target', 'feature', 'grad_mode', 'r_target', 'lr_mode',
                     'schedule_epochs', 'max_epochs', 'corrupt_factor')),
        lambda_u=_f(spec.get('lambda_u', np.nan)), lambda_hi=_f(spec.get('schedule_hi', np.nan)),
        schedule=spec.get('schedule', ''), tau=_f(spec.get('tau', np.nan)),
        norm=spec.get('norm', ''), teacher=spec.get('teacher', ''),
        targets=spec.get('targets', ''), student_view=spec.get('student_view', ''),
        names_from=eff.get('u_names_from', 'train_u'), pool_size=eff.get('u_pool_size', 0) or 0,
        grad_mode=mech.get('grad_mode', 'natural'), mech_target=mech.get('target', 'teacher'),
        feature=bool(mech.get('feature', False)), lr_mode=mech.get('lr_mode', 'native'),
        fork_continue=bool(mech.get('fork_continue', False)),
        stop_reason=summ.get('status') or '')
    fe = fork_epoch_of(mech.get('init_checkpoint'))
    r['fork_epoch'] = np.nan if fe is None else fe
    val = _csv(os.path.join(run_dir, 'validation_curve.csv'), ['epoch', 'model'])
    ema, stu = _curve(val, 'ema'), _curve(val, 'student')
    tra = _csv(os.path.join(run_dir, 'train_eval_metrics.csv'), ['epoch', 'model'])
    r['_ema'], r['_student'] = ema, stu
    r['_train_ema'], r['_train_student'] = _curve(tra, 'ema'), _curve(tra, 'student')
    r['_per_class'] = _per_class(val, 'ema')
    if ema:
        last = max(ema)
        r['final_epoch'] = last
        r['final_ema'] = ema[last]
        r['best_ema'] = max(v for v in ema.values() if np.isfinite(v))
        after = [ema[e] for e in ema if np.isfinite(ema[e]) and (fe is None or e > fe)]
        r['auc_ema'] = float(np.mean(after)) if after else np.nan
        r['epochs_trained'] = (last - fe) if fe is not None else (last + 1)
        if stu:
            r['final_student'] = stu[max(stu)]
            r['best_student'] = max(v for v in stu.values() if np.isfinite(v))
        if last in r['_train_ema']:
            r['train_ema_end'] = r['_train_ema'][last]
            r['gap_end'] = r['_train_ema'][last] - ema[last]
        if last in r['_train_student']:
            r['train_student_end'] = r['_train_student'][last]
    if summ:
        r['optimization_steps'] = summ.get('final_iter')
        if summ.get('wall_time_sec'):
            r['gpu_hours'] = summ['wall_time_sec'] / 3600.0
        r['peak_gpu_mem_gb'] = _f(summ.get('peak_gpu_mem_gb', np.nan))
    dia = _csv(os.path.join(run_dir, 'u_epoch_diagnostics.csv'), ['epoch'])
    grd = _csv(os.path.join(run_dir, 'mech_grad_epoch.csv'), ['epoch'])
    r['_dia'], r['_grd'] = dia, grd
    src = grd if grd is not None and len(grd) else dia
    if src is not None and len(src):
        eps = src['epoch'].to_numpy()
        win = eps[eps > fe] if fe is not None else eps
        if len(win) == 0:
            win = eps
        mid = int(win[len(win) // 2])
        end = int(win[-1])
        for tag, e in (('mid', mid), ('end', end)):
            row = src[src['epoch'] == e].iloc[0]
            r[f'grad_ratio_{tag}'] = _f(row.get('grad_ratio_u_l'))
            r[f'grad_cos_{tag}'] = _f(row.get('grad_cos_lu'))
        sel = src[src['epoch'].isin(win)]
        for col, name in (('grad_conflict', 'grad_conflict_end'),      # mean over the window's steps
                          ('degenerate_frac', 'degenerate_frac'), ('lambda_eff', 'lambda_eff_mean'),
                          ('intervened_frac', 'intervened_frac_mean'), ('update_norm', 'update_norm_mean')):
            if col in sel.columns and sel[col].notna().any():
                r[name] = float(sel[col].mean())
    if dia is not None and len(dia) and 'pl_acc_selected' in dia.columns:
        win = dia[dia['epoch'] > fe] if fe is not None else dia
        if len(win):
            r['pl_sel_acc_end'] = _f(win['pl_acc_selected'].iloc[-1])
            r['pl_acc_end'] = _f(win['pl_acc_all'].iloc[-1])
    return r


def load_all(new_root=A.NEW_ROOT, prod_root=A.PROD_ROOT):
    runs, curves, perclass, grads, pls, targets = [], [], [], [], [], []
    for arm in A.build_arms():
        reps = ['', '_r2'] if arm.kind == 'reuse' else ['']
        for seed in A.SEEDS:
            for rep in reps:
                d = arm.run_dir(seed, new_root, prod_root, rep)
                if rep and not os.path.isdir(d):
                    continue
                run = load_run(d, arm, seed, rep)
                runs.append({k: v for k, v in run.items() if not k.startswith('_')})
                for e in sorted(run['_ema']):
                    te = run['_train_ema'].get(e, np.nan)
                    curves.append(dict(experiment_id=arm.id, seed=seed, replica=rep, epoch=e,
                                       ema=run['_ema'][e], student=run['_student'].get(e, np.nan),
                                       train_ema=te, train_student=run['_train_student'].get(e, np.nan),
                                       gap=te - run['_ema'][e] if np.isfinite(te) else np.nan))
                if run['_ema']:
                    last = max(run['_ema'])
                    for c, v in (run['_per_class'].get(last) or {}).items():
                        perclass.append(dict(experiment_id=arm.id, seed=seed, replica=rep,
                                             class_id=c, organ=organs()[c - 1] if 1 <= c <= len(organs()) else str(c),  # ids are 1-based
                                             dice=v))
                for src, sink in ((run['_dia'], pls), (run['_grd'], grads)):
                    if src is None:
                        continue
                    for _, row in src.iterrows():
                        rec = dict(experiment_id=arm.id, seed=seed, replica=rep, epoch=int(row['epoch']))
                        rec.update({c: _f(row[c]) for c in src.columns if c != 'epoch'})
                        sink.append(rec)
                tgt = _csv(os.path.join(d, 'mech_targets_epoch.csv'), ['epoch'])
                if tgt is not None:
                    for _, row in tgt.iterrows():
                        rec = dict(experiment_id=arm.id, seed=seed, replica=rep, epoch=int(row['epoch']))
                        rec.update({c: _f(row[c]) for c in tgt.columns if c != 'epoch'})
                        targets.append(rec)
    return dict(runs=pd.DataFrame(runs), curves=pd.DataFrame(curves),
                per_class=pd.DataFrame(perclass), gradient=pd.DataFrame(grads),
                pseudo_label=pd.DataFrame(pls), targets=pd.DataFrame(targets))


def existing_baselines(prod_root=A.PROD_ROOT):
    """Every U-gain run on disk, as it is (read only)."""
    rows = []
    pat = os.path.join(prod_root, 'train_u_gain', 'Ep*bs*_flare22_seed*_label10', 'thresh*_ug_FLARE10_*')
    in_study = {}
    for a in A.build_arms():
        if a.variant:
            in_study.setdefault(a.variant, []).append(a.id)
    for d in sorted(glob.glob(pat)):
        tail = os.path.basename(d)[len('thresh0.95_ug_'):]      # FLARE10_s{seed}_{variant}
        _, seed, variant = tail.split('_', 2)
        seed = int(seed[1:])
        row = dict(run=tail, variant=variant, seed=seed, status=run_status(d), run_dir=d,
                   final_ema=np.nan, best_ema=np.nan, best_epoch=np.nan, final_epoch=np.nan,
                   lambda_u=np.nan, wall_hours=np.nan, wall_note='',
                   in_study_id=';'.join(in_study.get(variant, [])))
        ema = _curve(_csv(os.path.join(d, 'validation_curve.csv'), ['epoch', 'model']), 'ema')
        if ema:
            row['final_epoch'] = max(ema)
            row['final_ema'] = ema[row['final_epoch']]
            row['best_ema'] = max(ema.values())
            row['best_epoch'] = max(e for e in ema if ema[e] == row['best_ema'])
        summ = _json(os.path.join(d, 'experiment_summary.json'))
        if summ.get('wall_time_sec'):
            row['wall_hours'] = round(summ['wall_time_sec'] / 3600, 2)
            if summ.get('status') == 'completed' and summ['wall_time_sec'] < 9000:
                row['wall_note'] = 'resumed: wall time covers only the remaining epochs'
        row['lambda_u'] = _f(((_json(os.path.join(d, 'config_effective.json')).get('u_term_spec') or {})
                              .get('lambda_u', np.nan)))
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# contrasts (paired within a seed)
# ---------------------------------------------------------------------------

# (contrast id, hypothesis, arm, reference, what a POSITIVE delta means)
CONTRASTS = [
    ('U4A-R2', 'H1', 'U4-A', 'U4-R2', 'permuted targets keep the gain (positive) or lose it (negative)'),
    ('U4A-R0', 'H1', 'U4-A', 'U4-R0', 'permuted targets gain over no U at all; below zero = active harm'),
    ('U4A2-R0', 'H1', 'U4-A2', 'U4-R0', 'intact displaced organs gain over no U at all'),
    ('U4A2-R2', 'H1', 'U4-A2', 'U4-R2', 'intact displaced organs keep the gain'),
    ('U4B-R2', 'H1', 'U4-B', 'U4-R2', 'voxel-permuted targets keep the gain'),
    ('U4B-R0', 'H1', 'U4-B', 'U4-R0', 'voxel-permuted targets gain over no U at all; below zero = active harm'),
    ('U4B-U4A', 'H1', 'U4-B', 'U4-A', 'spatial noise vs coherent displaced organs'),
    ('U4C-R2', 'H1', 'U4-C', 'U4-R2', 'soft targets vs hard targets'),
    ('U4DNM-R2', 'H1', 'U4-D-NM', 'U4-R2', 'norm-matched feature consistency vs hard pseudo-labels'),
    ('U4DNM-R0', 'H1', 'U4-D-NM', 'U4-R0', 'norm-matched feature consistency vs no U at all'),
    ('U4D-R0', 'H1', 'U4-D', 'U4-R0', 'feature consistency at natural scale vs no U at all'),
    ('U4DNM-U4D', 'H2', 'U4-D-NM', 'U4-D', 'gradient-scale matching changes the feature arm'),
    ('U4E-R0', 'H1', 'U4-E', 'U4-R0', 'consistency on the labelled cases only vs no U at all'),
    ('U4E-R2', 'H1', 'U4-E', 'U4-R2', 'consistency on the labelled cases only vs the full unlabeled pool'),
    ('G2-R2', 'H2', 'G2', 'U4-R2', 'supervised-aligned U gradient vs the natural direction'),
    ('G2-R0', 'H2', 'G2', 'U4-R0', 'supervised-aligned U gradient vs no U at all'),
    ('G3-R2', 'H2', 'G3', 'U4-R2', 'orthogonal U gradient vs natural (uninformative by construction)'),
    ('G4-R2', 'H2', 'G4', 'U4-R2', 'random orthogonal U gradient vs natural'),
    ('G4-R0', 'H2', 'G4', 'U4-R0', 'random orthogonal U gradient vs no U at all'),
    ('G4-G3', 'H2', 'G4', 'G3', 'random vs real orthogonal direction at matched norm'),
    ('G5-R2', 'H2', 'G5', 'U4-R2', 'conflict-removed U gradient vs natural'),
    ('G6-R2', 'H2', 'G6', 'U4-R2', 'held gradient ratio vs fixed lambda_u'),
    ('G2B-G2', 'H2', 'G2b', 'G2', 'combined-norm-matched alignment vs plain alignment'),
    ('G2B-R2', 'H2', 'G2b', 'U4-R2', 'combined-norm-matched alignment vs natural'),
    ('DONHI-R2', 'code', 'DONOR-HI', 'U4-R2', 'donor lambda_u=1.0 vs the production arm (code-path / replicate check)'),
    ('DONLO-R1', 'code', 'DONOR-LO', 'U4-R1', 'donor lambda_u=0.1 vs the production arm (code-path / replicate check)'),
    ('T1B-A', 'H3', 'T1-B', 'T1-A', 'late, native low LR: lambda_u 1.0 vs 0.1 (is the U term still needed once the gain exists)'),
    ('T1D-C', 'H3', 'T1-D', 'T1-C', 'late, restarted mid LR: lambda_u 1.0 vs 0.1'),
    ('T1C-A', 'H3', 'T1-C', 'T1-A', 'lambda_u 0.1: restarted LR vs native low LR'),
    ('T1D-B', 'H3', 'T1-D', 'T1-B', 'lambda_u 1.0: restarted LR vs native low LR'),

    ('T1AR2-A', 'noise', 'T1-A-R2', 'T1-A', 'fork noise floor (22-epoch branch)'),
    ('T2B-A', 'H3', 'T2-B', 'T2-A', 'early state: lambda_u 1.0 vs 0.1 (Delta_early)'),
    ('T2D-C', 'H3', 'T2-D', 'T2-C', 'middle state: lambda_u 1.0 vs 0.1 (Delta_middle)'),

    ('T2AR2-A', 'noise', 'T2-A-R2', 'T2-A', 'fork noise floor (12-epoch branch)'),
    ('T3B-A', 'H3', 'T3-B', 'T3-A', 'early student: frozen middle teacher vs frozen early teacher'),
    ('T3A-T2B', 'H3', 'T3-A', 'T2-B', 'early state: frozen vs live early teacher'),
    ('Q1-Q0', 'H4', 'U7-Q1', 'U7-Q0', 'half of the errors corrected'),
    ('Q2-Q0', 'H4', 'U7-Q2', 'U7-Q0', 'oracle targets vs natural pseudo-labels (hidden pool)'),
    ('Q3-Q0', 'H4', 'U7-Q3', 'U7-Q0', 'degraded targets (error rate x3)'),
    ('Q4A-Q0', 'H4', 'U7-Q4A', 'U7-Q0', 'boundary corruption'),
    ('Q4B-Q0', 'H4', 'U7-Q4B', 'U7-Q0', 'interior corruption'),
    ('Q4A-Q4B', 'H4', 'U7-Q4A', 'U7-Q4B', 'boundary vs interior corruption at matched counts'),
    ('Q0-R2', 'pool', 'U7-Q0', 'U4-R2', '10-volume hidden pool vs the 2000-volume unlabeled pool'),
    ('L2B-A', 'H5', 'L2-B', 'L2-A', 'lambda_u 8.0 vs 1.0 at the end of a 150-epoch schedule from scratch (negative = still behind)'),
    ('L1B-A', 'H5', 'L1-A', 'L1-B', 'CANCELLED arm: lambda_u 1.0 vs 8.0 after a warm restart (never run)'),
    ('L1A-75', 'H5', 'L1-A', 'U8-REF1', 'lambda_u 1.0: epoch 149 vs its own epoch 74'),
    ('L1B-75', 'H5', 'L1-B', 'U8-REF8', 'lambda_u 8.0: epoch 149 vs its own epoch 74'),
]
# interactions: (id, hypothesis, +arm, +ref, -arm, -ref, meaning of a POSITIVE value)
# A branch against its PARENT at the same epoch: the parent runs on to epoch 74,
# so its final value is not the reference (needs the parent's validation curve).
SAME_EPOCH = {
    'T1B-DON': ('H3', 'T1-B', 'DONOR-HI',
                'unchanged continuation (lambda_u=1.0, native LR) vs the uninterrupted parent at epoch 74: fork fidelity'),
    'T2A-EARLYDON': ('H3', 'T2-A', 'DONOR-LO',
                     'lambda_u=0.1 for 12 epochs at a CONSTANT LR_mid vs the parent at epoch 22 (native, higher LR): '
                     'the LR change itself, not a replicate'),
}
INTERACTIONS = [
    ('I_LR', 'H3', 'T1-D', 'T1-C', 'T1-B', 'T1-A',
     'the U effect at the late fork is larger with a restarted mid LR than with the native low LR'),
    ('I_state', 'H3', 'T2-D', 'T2-C', 'T2-B', 'T2-A',
     'the middle state responds more to the same dose than the early state (matched LR / horizon / data)'),
]
REPLICATE_NOISE = [('U4R2-r2', 'noise', 'U4-R2', 'U4-R2', '_r2 vs _r1 of lu1.0'),
                   ('U4R1-r2', 'noise', 'U4-R1', 'U4-R1', '_r2 vs _r1 of lu0.1'),
                   ('U4R0-r2', 'noise', 'U4-R0', 'U4-R0', '_r2 vs _r1 of lu0_nofwd')]


def _value(runs, arm_id, seed, replica='', col='final_ema', donor=None):
    row = runs[(runs.experiment_id == arm_id) & (runs.seed == seed) & (runs.replica == replica)]
    if len(row) == 0:
        return np.nan
    row = row.iloc[0]
    if row['status'] != 'completed':
        return np.nan
    v = _f(row[col])
    if np.isfinite(v):
        return v
    return np.nan


def _baseline(runs, arm_id, seed):
    """Value of a REFERENCE arm for a seed: its completed replicates averaged."""
    row = runs[(runs.experiment_id == arm_id) & (runs.seed == seed)]
    vals = [_f(v) for v, s in zip(row['final_ema'], row['status'])
            if s == 'completed' and np.isfinite(_f(v))]
    return float(np.mean(vals)) if vals else np.nan


def _curve_value(curves, arm_id, seed, epoch):
    """EMA Dice of an arm at one epoch (mean over its replicates)."""
    if curves is None or not len(curves):
        return np.nan
    v = curves[(curves.experiment_id == arm_id) & (curves.seed == seed) & (curves.epoch == epoch)]['ema']
    return float(v.mean()) if len(v) else np.nan


def paired_table(runs, curves=None):
    out = []
    for cid, hyp, arm, ref, meaning in CONTRASTS:
        if cid.endswith('-75') or cid in SAME_EPOCH:    # computed from curves below
            continue
        per = []
        for seed in A.SEEDS:
            a, b = _value(runs, arm, seed), _baseline(runs, ref, seed)
            per.append(a - b if np.isfinite(a) and np.isfinite(b) else np.nan)
        out.append(dict(contrast=cid, hypothesis=hyp, arm=arm, reference=ref, meaning=meaning,
                        **{f's{seed}': per[i] for i, seed in enumerate(A.SEEDS)},
                        n=sum(np.isfinite(p) for p in per)))
    # continuation arms: epoch-149 value minus the epoch-74 value of the production run
    for cid, hyp, arm, ref in (('L1A-75', 'H5', 'L1-A', 'U8-REF1'), ('L1B-75', 'H5', 'L1-B', 'U8-REF8')):
        per = []
        for seed in A.SEEDS:
            row = runs[(runs.experiment_id == arm) & (runs.seed == seed)]
            v = _f(row['final_ema'].iloc[0]) if len(row) and row['status'].iloc[0] == 'completed' else np.nan
            b = _baseline(runs, ref, seed)
            per.append(v - b if np.isfinite(v) and np.isfinite(b) else np.nan)
        out.append(dict(contrast=cid, hypothesis=hyp, arm=arm, reference=ref,
                        meaning='after 75 more epochs vs the end of the 75-epoch schedule',
                        **{f's{seed}': per[i] for i, seed in enumerate(A.SEEDS)},
                        n=sum(np.isfinite(p) for p in per)))
    for cid, (hyp, arm, dep, meaning) in SAME_EPOCH.items():
        per = []
        for seed in A.SEEDS:
            row = runs[(runs.experiment_id == arm) & (runs.seed == seed)]
            a = _f(row['final_ema'].iloc[0]) if len(row) and row['status'].iloc[0] == 'completed' else np.nan
            b = (_curve_value(curves, dep, seed, int(row['final_epoch'].iloc[0]))
                 if len(row) and np.isfinite(a) and np.isfinite(_f(row['final_epoch'].iloc[0])) else np.nan)
            per.append(a - b if np.isfinite(a) and np.isfinite(b) else np.nan)
        out.append(dict(contrast=cid, hypothesis=hyp, arm=arm, reference=dep, meaning=meaning,
                        **{f's{seed}': per[i] for i, seed in enumerate(A.SEEDS)},
                        n=sum(np.isfinite(p) for p in per)))
    for cid, hyp, arm, ref, _meaning in REPLICATE_NOISE:
        per = []
        for seed in A.SEEDS:
            a, b = _value(runs, arm, seed, '_r2'), _value(runs, arm, seed, '')
            per.append(a - b if np.isfinite(a) and np.isfinite(b) else np.nan)
        out.append(dict(contrast=cid, hypothesis=hyp, arm=arm + ' (_r2)', reference=ref + ' (_r1)',
                        meaning='same-seed replicate difference of a reference arm (the noise floor)',
                        **{f's{seed}': per[i] for i, seed in enumerate(A.SEEDS)}, n=sum(np.isfinite(p) for p in per)))
    for cid, hyp, p_arm, p_ref, m_arm, m_ref, meaning in INTERACTIONS:
        per = []
        for seed in A.SEEDS:
            hi = _value(runs, p_arm, seed) - _value(runs, p_ref, seed)
            lo = _value(runs, m_arm, seed) - _value(runs, m_ref, seed)
            per.append(hi - lo if np.isfinite(hi) and np.isfinite(lo) else np.nan)
        out.append(dict(contrast=cid, hypothesis=hyp, arm=f'({p_arm}-{p_ref})-({m_arm}-{m_ref})',
                        reference='0', meaning=meaning,
                        **{f's{seed}': per[i] for i, seed in enumerate(A.SEEDS)},
                        n=sum(np.isfinite(p) for p in per)))
    df = pd.DataFrame(out)
    cols = [f's{s}' for s in A.SEEDS]
    df['mean'] = df[cols].mean(axis=1)
    df['min'] = df[cols].min(axis=1)
    df['max'] = df[cols].max(axis=1)
    df['n_pos'] = [(df.loc[i, cols] > 0).sum() for i in df.index]
    df['n_neg'] = [(df.loc[i, cols] < 0).sum() for i in df.index]
    df['level'] = [level(df.loc[i, cols].to_numpy(dtype=float), hypothesis=df.loc[i, 'hypothesis'])
                   for i in df.index]
    return df


def level(per, noise=NOISE, hypothesis=''):
    """Effect level of a per-seed paired difference vector."""
    per = np.asarray([p for p in per if np.isfinite(p)], dtype=float)
    if len(per) == 0:
        return 'pending'
    if hypothesis == 'noise':                 # a replicate has no direction by definition
        return 'noise floor: |mean| %.4f, range %.4f' % (abs(per.mean()), per.max() - per.min())
    if len(per) < len(A.SEEDS):
        return 'incomplete'
    m = per.mean()
    same = max((per > 0).sum(), (per < 0).sum())
    if same == len(per) and abs(m) >= noise:
        return 'clear'
    if same >= len(per) - 1 and abs(m) >= noise:
        return 'suggestive'
    if abs(m) < noise and same < len(per):
        return 'within_noise'
    return 'inconsistent'


LEVEL_OF = {}


def contrast_map(paired):
    return {r['contrast']: dict(mean=_f(r['mean']), level=r['level'], n=int(r['n']),
                                per={s: _f(r[f's{s}']) for s in A.SEEDS})
            for _, r in paired.iterrows()}


def _ev(cm, cid):
    return cm.get(cid, dict(mean=np.nan, level='pending', n=0, per={}))


def hypothesis_table(cm, runs):
    """One row per scientific question: evidence contrasts and the verdict the
    pre-registered rules give on the data available so far."""
    rows = []

    def add(qid, hyp, question, ev, rule, follow):
        e = {c: _ev(cm, c) for c in ev}
        try:
            verdict, why = rule(e)
        except Exception as ex:                     # never let a rule sink the report
            verdict, why = 'Inconclusive', f'rule error: {ex!r}'
        rows.append(dict(question_id=qid, hypothesis=hyp, question=question,
                         evidence='; '.join(f'{c}: mean {e[c]["mean"]:+.4f} [{e[c]["level"]}, n={e[c]["n"]}]'
                                            if np.isfinite(e[c]['mean']) else f'{c}: pending'
                                            for c in ev),
                         verdict=verdict, reasoning=why, follow_up=follow))

    def ready(*cs):
        return all(np.isfinite(_ev(cm, c)['mean']) for c in cs)

    def three(*cs):
        return all(_ev(cm, c)['n'] >= 3 for c in cs)

    # ---- H1 -------------------------------------------------------------
    a2, a0 = _ev(cm, 'U4A-R2'), _ev(cm, 'U4A-R0')
    def h1_1(e):
        if not ready('U4A-R2', 'U4A-R0'):
            return 'Inconclusive', 'pending'
        if a2['mean'] <= -NOISE:
            extra = ('and falls below the supervised-only floor (active wrong supervision)'
                     if a0['mean'] < -NOISE else
                     'and matches the supervised-only floor (the U term is neutralised)'
                     if abs(a0['mean']) < NOISE else
                     'but keeps part of the gain without any correct correspondence')
            return 'Supported', f'breaking the image - pseudo-label correspondence removes the gain ({a2["mean"]:+.4f}), {extra}'
        return 'Not supported', f'permuted targets cost {a2["mean"]:+.4f}: within the noise floor'
    add('H1.1', 'H1', 'Is the correct image - pseudo-label correspondence necessary for the gain?',
        ['U4A-R2', 'U4A-R0'], h1_1, 'none if the drop is clear; a norm check of the permuted arm if it is not')
    b2, b0 = _ev(cm, 'U4B-R2'), _ev(cm, 'U4B-R0')
    def h1_2(e):
        if not ready('U4B-R2', 'U4B-R0', 'U4A2-R0'):
            return 'Inconclusive', 'pending'
        intact = _ev(cm, 'U4A2-R0')['mean']
        if b2['mean'] <= -NOISE and abs(intact) < NOISE and b0['mean'] < -NOISE:
            return 'Supported', (f'spatially random targets are harmful ({b0["mean"]:+.4f} vs no U) while intact '
                                 f'displaced organs are neutral ({intact:+.4f}): structure matters, '
                                 'but neither carries the gain')
        if b2['mean'] <= -NOISE:
            return 'Partially supported', (f'spatially random targets lose the gain ({b2["mean"]:+.4f}); '
                                           f'intact displaced organs sit at {intact:+.4f} vs no U')
        return 'Not supported', f'voxel permutation costs {b2["mean"]:+.4f}: within the noise floor'
    add('H1.2', 'H1', 'Does spatial semantic organisation matter (intact shapes vs spatial noise)?',
        ['U4B-R2', 'U4B-R0', 'U4A2-R0'], h1_2, 'none')
    def h1_3(e):
        c = _ev(cm, 'U4C-R2')
        if not ready('U4C-R2'):
            return 'Inconclusive', 'pending'
        if abs(c['mean']) < NOISE:
            return 'Not supported', (f'soft and hard targets are indistinguishable ({c["mean"]:+.4f}): the argmax '
                                     'is not necessary on the selected set (already almost one-hot)')
        return 'Supported', f'soft targets differ from hard ones by {c["mean"]:+.4f}'
    add('H1.3', 'H1', 'Is a discrete (argmax) class target necessary?', ['U4C-R2'], h1_3, 'none')
    def h1_4(e):
        if not ready('U4DNM-R0', 'U4DNM-R2', 'U4D-R0'):
            return 'Inconclusive', 'pending'
        d0, d2, raw = _ev(cm, 'U4DNM-R0')['mean'], _ev(cm, 'U4DNM-R2')['mean'], _ev(cm, 'U4D-R0')['mean']
        part = (f'norm-matched feature consistency gains {d0:+.4f} over no U and sits {d2:+.4f} relative to '
                f'hard pseudo-labels; at its natural scale it gains {raw:+.4f}')
        if d0 >= NOISE:
            return ('Supported' if abs(d2) < NOISE else 'Partially supported'), \
                part + ': consistency without class targets carries part of the effect' \
                + (' and matches pseudo-labels' if abs(d2) < NOISE else ' but not all of it')
        return 'Not supported', part + ': no gain without class targets'
    add('H1.4', 'H1', 'How much does class-free feature consistency give?', ['U4DNM-R0', 'U4DNM-R2', 'U4D-R0'],
        h1_4, 'none')
    def h1_5(e):
        if not ready('U4E-R0', 'U4E-R2'):
            return 'Inconclusive', 'pending'
        e0, e2 = _ev(cm, 'U4E-R0')['mean'], _ev(cm, 'U4E-R2')['mean']
        if e0 >= NOISE and abs(e2) < NOISE:
            return 'Not supported', (f'consistency on the 10 labelled cases alone gives the whole gain '
                                     f'({e0:+.4f} vs no U, {e2:+.4f} vs full pool): extra unlabeled coverage is not needed')
        if e0 >= NOISE:
            return 'Partially supported', (f'consistency on the labelled cases gives part of the gain ({e0:+.4f}); '
                                           f'the full pool adds {e2:+.4f} more')
        return 'Supported', f'consistency on the labelled cases alone gives no gain ({e0:+.4f}): extra images are needed'
    add('H1.5', 'H1', 'Is the extra unlabeled image coverage necessary?', ['U4E-R0', 'U4E-R2'], h1_5, 'none')

    # ---- H2 -------------------------------------------------------------
    def direction_rule(cid, cid0, yes, no, partially):
        c, c0 = _ev(cm, cid), _ev(cm, cid0)
        if not ready(cid, cid0):
            return 'Inconclusive', 'pending'
        if c['mean'] <= -NOISE:
            return 'Supported', yes(c, c0)
        if abs(c['mean']) < NOISE:
            return 'Not supported', no(c, c0)
        return 'Contradicted', partially(c, c0)
    add('H2.1', 'H2', 'Is the real U direction better than an equal-norm step along the supervised gradient?',
        ['G2-R2', 'G2-R0'], lambda e: direction_rule('G2-R2', 'G2-R0',
            lambda c, c0: f'alignment costs {c["mean"]:+.4f} vs natural (and sits {c0["mean"]:+.4f} vs no U): the direction carries information',
            lambda c, c0: f'alignment changes nothing ({c["mean"]:+.4f}): amplifying the supervised step reproduces the effect (G2b decides the total-norm part)',
            lambda c, c0: f'alignment GAINS {c["mean"]:+.4f}: the natural direction is not what helps'),
        'G2b if G2 differs from G1 (total update scale)')
    add('H2.2', 'H2', 'Is the component parallel to the supervised gradient needed?',
        ['G3-R2'], lambda e: (('Inconclusive', 'pending') if not ready('G3-R2') else
            (('Not supported', f'removing the parallel part changes nothing ({_ev(cm, "G3-R2")["mean"]:+.4f}), as expected: only ~7% of the U energy is parallel')
             if abs(_ev(cm, 'G3-R2')['mean']) < NOISE else
             ('Supported', f'removing the parallel part costs {_ev(cm, "G3-R2")["mean"]:+.4f}'))), 'none')
    add('H2.3', 'H2', 'Does the real orthogonal direction carry useful structure (vs a random one)?',
        ['G4-R2', 'G4-R0', 'G4-G3'], lambda e: direction_rule('G4-R2', 'G4-R0',
            lambda c, c0: f'a random direction of the same per-block norm loses {c["mean"]:+.4f} (and {c0["mean"]:+.4f} vs no U): the real direction is informative',
            lambda c, c0: f'a random direction matches the natural one ({c["mean"]:+.4f}): any perturbation of this size and layout suffices',
            lambda c, c0: f'a random direction BEATS the natural one ({c["mean"]:+.4f})'),
        'none')
    add('H2.4', 'H2', 'Is conflict with the supervised gradient what limits performance?',
        ['G5-R2'], lambda e: (('Inconclusive', 'pending') if not ready('G5-R2') else
            (('Supported', f'removing conflicts gains {_ev(cm, "G5-R2")["mean"]:+.4f}') if _ev(cm, 'G5-R2')['mean'] >= NOISE else
             ('Not supported', f'removing conflicts changes nothing ({_ev(cm, "G5-R2")["mean"]:+.4f})') if abs(_ev(cm, 'G5-R2')['mean']) < NOISE else
             ('Contradicted', f'removing conflicts HURTS ({_ev(cm, "G5-R2")["mean"]:+.4f}): the conflicting component is useful'))),
        'norm-restored G5 only if G5 helps')
    add('H2.5', 'H2', 'Is regulating the actual gradient ratio better than a fixed lambda_u?',
        ['G6-R2'], lambda e: (('Inconclusive', 'pending') if not ready('G6-R2') else
            (('Supported', f'holding the ratio gains {_ev(cm, "G6-R2")["mean"]:+.4f} over lambda_u=1.0') if _ev(cm, 'G6-R2')['mean'] >= NOISE else
             ('Not supported', f'holding the ratio changes nothing ({_ev(cm, "G6-R2")["mean"]:+.4f})') if abs(_ev(cm, 'G6-R2')['mean']) < NOISE else
             ('Contradicted', f'holding the ratio costs {_ev(cm, "G6-R2")["mean"]:+.4f}'))), 'none')

    # ---- H3 -------------------------------------------------------------
    def h3_1(e):
        i = _ev(cm, 'I_state')
        if i['n'] < 3:
            return 'Inconclusive', 'pending'
        de, dm = _ev(cm, 'T2B-A'), _ev(cm, 'T2D-C')
        if i['mean'] >= NOISE:
            return 'Supported', (f'the same dose helps more at the middle state (Delta_middle {dm["mean"]:+.4f} vs '
                                 f'Delta_early {de["mean"]:+.4f}) with LR, horizon and data order matched')
        if abs(i['mean']) < NOISE:
            return 'Not supported', (f'early and middle states respond alike (Delta_early {de["mean"]:+.4f}, '
                                     f'Delta_middle {dm["mean"]:+.4f}): the window effect is explained by LR / history, not by state')
        return 'Contradicted', f'the early state responds MORE (I_state {i["mean"]:+.4f})'
    add('H3.1', 'H3', 'Is the middle state more responsive to the same dose at matched LR / horizon / data?',
        ['I_state', 'T2B-A', 'T2D-C'], h3_1, 'none')
    def h3_2(e):
        if _ev(cm, 'I_LR')['n'] < 3:
            return 'Inconclusive', 'pending'
        i, lo, hi = _ev(cm, 'I_LR'), _ev(cm, 'T1B-A'), _ev(cm, 'T1D-C')
        if i['mean'] >= NOISE:
            return 'Supported', (f'lambda 1.0 vs 0.1 matters more after the LR restart ({hi["mean"]:+.4f}) than under the '
                                 f'native late LR ({lo["mean"]:+.4f}): the late ineffectiveness of the U term is mostly '
                                 'the small late learning rate, not the state itself')
        if abs(i['mean']) < NOISE and abs(lo['mean']) < NOISE and abs(hi['mean']) < NOISE:
            return 'Not supported', (f'the U term adds nothing late whichever the LR (native {lo["mean"]:+.4f}, '
                                     f'restarted {hi["mean"]:+.4f}): the late state itself cannot use it')
        return 'Partially supported', (f'interaction {i["mean"]:+.4f}: native LR {lo["mean"]:+.4f}, '
                                       f'restarted LR {hi["mean"]:+.4f}')
    add('H3.2', 'H3', 'In the late state (epoch 52), does the U term still help once the learning rate is restored?',
        ['I_LR', 'T1B-A', 'T1D-C'], h3_2, 'none')
    def h3_3(e):
        t = _ev(cm, 'T3B-A')
        if not ready('T3B-A'):
            return 'Inconclusive', 'pending'
        if t['mean'] >= NOISE:
            return 'Supported', f'a frozen middle teacher improves the early student by {t["mean"]:+.4f} over its own teacher'
        if abs(t['mean']) < NOISE:
            return 'Not supported', f'teacher maturity changes nothing for the early student ({t["mean"]:+.4f}): the student state matters more'
        return 'Contradicted', f'the more mature teacher HURTS the early student ({t["mean"]:+.4f}) (teacher - student mismatch)'
    add('H3.3', 'H3', 'Does an early student benefit from a more mature teacher?', ['T3B-A', 'T3A-T2B'], h3_3, 'none')

    # ---- H4 -------------------------------------------------------------
    def h4_1(e):
        if not ready('Q2-Q0', 'Q1-Q0', 'Q3-Q0'):
            return 'Inconclusive', 'pending'
        q2, q1, q3 = _ev(cm, 'Q2-Q0'), _ev(cm, 'Q1-Q0'), _ev(cm, 'Q3-Q0')
        mono = q3['mean'] < q1['mean'] < q2['mean']
        sat = abs(q1['mean']) < NOISE and q2['mean'] >= NOISE
        txt = (f'oracle {q2["mean"]:+.4f}, half-corrected {q1["mean"]:+.4f}, degraded {q3["mean"]:+.4f} vs natural')
        if q2['mean'] >= NOISE and q3['mean'] <= -NOISE:
            return ('Supported' if mono else 'Partially supported'), txt + (
                ': monotone in measured quality' if mono else ': not monotone') + \
                ('; correcting half of the residual errors is already saturated' if sat else '')
        if q2['mean'] >= NOISE:
            return 'Partially supported', txt + ': more correct targets help, degraded ones do not hurt'
        return 'Not supported', txt + ': pseudo-label correctness on this pool does not move the result'
    add('H4.1', 'H4', 'Does final performance follow pseudo-label correctness (hidden-label pool)?',
        ['Q3-Q0', 'Q1-Q0', 'Q2-Q0'], h4_1, 'real-pool oracle: Blocked (no ground truth)')
    def h4_2(e):
        q = _ev(cm, 'Q4A-Q4B')
        if not ready('Q4A-Q4B'):
            return 'Inconclusive', 'pending'
        if abs(q['mean']) >= NOISE:
            return 'Supported', f'boundary and interior corruptions of matched size differ by {q["mean"]:+.4f}'
        return 'Inconclusive', f'boundary vs interior differ by {q["mean"]:+.4f}: within the noise floor'
    add('H4.2', 'H4', 'Do boundary and interior errors of equal count affect the result differently?',
        ['Q4A-Q4B', 'Q4A-Q0', 'Q4B-Q0'], h4_2, 'none')
    add('H4.3', 'H4', 'Does confidence reflect pseudo-label quality?', [],
        lambda e: ('See offline analysis', 'voxel-level confidence analysis: results/u_gain_mechanisms/confidence_analysis.md'),
        'none')

    # ---- H5 -------------------------------------------------------------
    def h5(e):
        d = _ev(cm, 'L2B-A')                 # L1 was cancelled before running: a warm restart is not a longer budget
        if not ready('L2B-A'):
            return 'Inconclusive', ('not tested: L1 (continuation from epoch 74) was cancelled before running, and L2 '
                                    '(150 epochs from scratch) has not been run')
        if abs(d['mean']) < NOISE:
            return 'Supported', (f'at the end of a 150-epoch schedule lambda_u=8 has caught up (difference {d["mean"]:+.4f})')
        if d['mean'] > NOISE:
            return 'Contradicted', f'lambda_u=8 ends AHEAD of 1.0 after 150 epochs ({-d["mean"]:+.4f})'
        return 'Not supported', (f'lambda_u=8 still trails by {-d["mean"]:.4f} after a 150-epoch schedule '
                                 f'(75 epochs: 0.033): a lasting cost')
    add('H5.1', 'H5', 'Is the lambda_u=8 deficit mainly delayed convergence?', ['L2B-A'], h5,
        'L2 (lambda_u 1.0 and 8.0, 150 epochs from scratch, 78 GPU-hours) if the question is worth a GPU-day')
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# outputs
# ---------------------------------------------------------------------------

def _fmt(x, nd=4):
    return '' if x is None or (isinstance(x, float) and not math.isfinite(x)) else f'{x:.{nd}f}'


def write_tables(out, data):
    tab = os.path.join(out, 'tables')
    os.makedirs(tab, exist_ok=True)
    runs = data['runs']
    paired = paired_table(runs, data['curves'])
    hyp = hypothesis_table(contrast_map(paired), runs)
    base = existing_baselines()
    runs.to_csv(os.path.join(tab, 'per_seed.csv'), index=False)
    runs.to_json(os.path.join(tab, 'per_seed.jsonl'), orient='records', lines=True)
    paired.to_csv(os.path.join(tab, 'paired_comparisons.csv'), index=False)
    paired.to_json(os.path.join(tab, 'paired_comparisons.jsonl'), orient='records', lines=True)
    hyp.to_csv(os.path.join(tab, 'hypothesis_status.csv'), index=False)
    base.to_csv(os.path.join(tab, 'existing_baselines.csv'), index=False)
    data['curves'].to_csv(os.path.join(tab, 'training_curves.csv'), index=False)
    data['per_class'].to_csv(os.path.join(tab, 'per_class.csv'), index=False)
    data['gradient'].to_csv(os.path.join(tab, 'gradient_stats.csv'), index=False)
    data['pseudo_label'].to_csv(os.path.join(tab, 'pseudo_label_stats.csv'), index=False)
    data['targets'].to_csv(os.path.join(tab, 'target_stats.csv'), index=False)
    cost = runs.groupby(['group', 'experiment_id']).agg(
        runs=('experiment_id', 'size'), completed=('status', lambda s: int((s == 'completed').sum())),
        gpu_hours=('gpu_hours', 'sum'), peak_gb=('peak_gpu_mem_gb', 'max')).reset_index()
    cost.to_csv(os.path.join(tab, 'compute_cost.csv'), index=False)
    fails = runs[runs.status.isin(['failed', 'interrupted']) | (runs.stop_reason.notna() & (runs.stop_reason != 'completed') & (runs.stop_reason != ''))]
    fails.to_csv(os.path.join(tab, 'failures.csv'), index=False)
    REG.emit(out)
    return paired, hyp, base, cost, fails


def write_xlsx(out, tables):
    """One sheet per table (needs openpyxl)."""
    try:
        import openpyxl
        from openpyxl.utils.dataframe import dataframe_to_rows
        from openpyxl.styles import Font, Alignment, PatternFill
    except ImportError:
        print('[analyze_u_mech] openpyxl missing: xlsx not written')
        return False
    wb = openpyxl.Workbook()
    wb.remove(wb.active)

    def sheet(name, df, note=None):
        ws = wb.create_sheet(title=name[:31])
        r0 = 1
        if note:
            ws.cell(row=1, column=1, value=note).font = Font(italic=True, color='555555')
            ws.alignment = Alignment(wrap_text=True, vertical='top')
            r0 = 3
        if df is None or len(df) == 0:
            ws.cell(row=r0, column=1, value='(no rows yet)')
            return
        df = df.copy()
        df.columns = [str(c) for c in df.columns]
        for row in dataframe_to_rows(df, index=False, header=True):
            ws.append([(_f(v) if isinstance(v, (float, np.floating)) and math.isnan(float(v)) else
                        (None if v is None or (isinstance(v, float) and math.isnan(v)) else
                         (bool(v) if isinstance(v, (np.bool_,)) else v))) for v in row])
        for c in ws[r0]:
            c.font = Font(bold=True)
            c.fill = PatternFill('solid', fgColor='DDEEFF')
        ws.freeze_panes = ws.cell(row=r0 + 1, column=1)

    sheet('Overview', tables['overview'], 'One row per experiment arm; outcome fields are empty until the run completes.')
    sheet('Existing_Baselines', tables['baselines'], 'Every U-gain run on disk (read only).')
    sheet('Experiment_Registry', tables['registry'])
    for name, key in (('U4_Information', 'U4'), ('U5_Gradient', 'U5'), ('U6_Dynamics', 'U6'),
                      ('U7_Quality', 'U7'), ('U8_Extended', 'U8')):
        sheet(name, tables['runs'][tables['runs'].group == key])
    sheet('Per_Seed', tables['runs'])
    sheet('Per_Class', tables['per_class'])
    sheet('Gradient_Stats', tables['gradient'])
    sheet('Pseudo_Label_Stats', tables['pseudo_label'])
    sheet('Target_Stats', tables['targets'])
    sheet('Training_Curves', tables['curves'])
    sheet('Paired_Comparisons', tables['paired'],
          'Paired within a seed: arm minus reference, final EMA Dice. level: clear / suggestive / within_noise / '
          'inconsistent / incomplete / pending (noise floor = 0.0091, the same-seed replicate range of the reference arms).')
    sheet('Hypothesis_Status', tables['hyp'])
    sheet('Compute_Cost', tables['cost'])
    sheet('Failures', tables['fails'])
    path = os.path.join(out, 'U_GAIN_MECHANISM_RESULTS.xlsx')
    wb.save(path)
    return path


def tables_from_csv(tab):
    def rd(name):
        try:
            return pd.read_csv(os.path.join(tab, name + '.csv'))
        except pd.errors.EmptyDataError:
            return pd.DataFrame()
    return dict(overview=rd('overview'), baselines=rd('existing_baselines'), registry=rd('experiment_registry'),
                runs=rd('per_seed'), per_class=rd('per_class'), gradient=rd('gradient_stats'),
                pseudo_label=rd('pseudo_label_stats'), targets=rd('target_stats'),
                curves=rd('training_curves'), paired=rd('paired_comparisons'), hyp=rd('hypothesis_status'),
                cost=rd('compute_cost'), fails=rd('failures'))


def write_overview(out, data, reg):
    overview_table(data['runs'], reg).to_csv(os.path.join(out, 'tables', 'overview.csv'), index=False)
    pd.DataFrame([{k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in e.items()}
                  for e in reg['experiments']]).to_csv(
        os.path.join(out, 'tables', 'experiment_registry.csv'), index=False)


def overview_table(runs, registry):
    rows = []
    for e in registry['experiments']:
        sub = runs[runs.experiment_id == e['id']]
        done = sub[sub.status == 'completed']
        per = {int(s): v for s, v in zip(done['seed'], done['final_ema']) if np.isfinite(_f(v))}
        row = dict(experiment_id=e['id'], group=e['group'], kind=e['kind'], title=e['title'],
                   hypothesis=e['hypothesis'], priority=e['priority'], core=e['core'], oracle=e['oracle'],
                   status=e['status'], n_seeds=int(len(done)),
                   final_ema_mean=_f(per.values() and np.mean(list(per.values()))) if per else np.nan,
                   final_ema_min=min(per.values()) if per else np.nan,
                   final_ema_max=max(per.values()) if per else np.nan,
                   **{f's{seed}_ema': per.get(seed, np.nan) for seed in A.SEEDS},
                   grad_ratio_end=_f(done['grad_ratio_end'].mean()) if len(done) else np.nan,
                   grad_cos_end=_f(done['grad_cos_end'].mean()) if len(done) else np.nan,
                   gap_end=_f(done['gap_end'].mean()) if len(done) else np.nan,
                   gpu_hours=_f(sub['gpu_hours'].sum()) if len(sub) else np.nan)
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default=A.OUT_DIR)
    ap.add_argument('--new-root', default=A.NEW_ROOT)
    ap.add_argument('--prod-root', default=A.PROD_ROOT)
    ap.add_argument('--quick', action='store_true', help='tables and registry only')
    ap.add_argument('--xlsx', action='store_true', help='also write the workbook')
    ap.add_argument('--plots', action='store_true', help='also write the figures')
    ap.add_argument('--reports', action='store_true', help='also write the markdown records and reports')
    ap.add_argument('--xlsx-only', action='store_true',
                    help='only rebuild the workbook from tables/*.csv (fast; for an '
                         'interpreter that has openpyxl)')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if args.xlsx_only:
        tables = tables_from_csv(os.path.join(args.out, 'tables'))
        print('[analyze_u_mech] xlsx:', write_xlsx(args.out, tables))
        if args.reports or args.plots:
            from semi.experiments import report_u_mech as RP
            data = {k: tables[k] for k in ('runs', 'curves', 'per_class', 'gradient', 'pseudo_label', 'targets')}
            if args.plots:
                made, pending = RP.make_figures(args.out, data, tables['paired'], tables)
                print(f'[analyze_u_mech] figures: {len(made)} drawn, {len(pending)} pending')
            if args.reports:
                RP.write_reports(args.out, data, tables['paired'], tables,
                                 REG.build(args.new_root, args.prod_root))
                print('[analyze_u_mech] records and reports written')
        return
    data = load_all(args.new_root, args.prod_root)
    paired, hyp, base, cost, fails = write_tables(args.out, data)
    reg = REG.build(args.new_root, args.prod_root)
    write_overview(args.out, data, reg)
    tables = tables_from_csv(os.path.join(args.out, 'tables'))
    tables.update(runs=data['runs'], per_class=data['per_class'], gradient=data['gradient'],
                  pseudo_label=data['pseudo_label'], targets=data['targets'],
                  curves=data['curves'], paired=paired, hyp=hyp, cost=cost, fails=fails)
    if args.xlsx:
        write_xlsx(args.out, tables)
    if args.plots or args.reports:
        from semi.experiments import report_u_mech as RP
        if args.plots:
            RP.make_figures(args.out, data, paired, tables)
        if args.reports:
            RP.write_reports(args.out, data, paired, tables, reg)
    done = int((data['runs'].status == 'completed').sum())
    print(f'[analyze_u_mech] {len(data["runs"])} runs, {done} completed; tables in {args.out}/tables')


if __name__ == '__main__':
    main()
