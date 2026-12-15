# Research Task SGDyna, section 11.3 (trained-model comparison of the data pools):
# validation loss, training-set Dice and Dice gap of the TRAINED models of
# the pool arms, on their saved states.
#
# The trained pool arms (Pool200, U-on-labelled, hidden-GT) are still training
# when this pass runs, so there is no common final state. What can be measured
# honestly is a snapshot:
#   common epoch    the latest epoch that the started runs which have reached
#                   the previous common epoch have all saved (ep<E>_*.pth):
#                   every run at the SAME training stage. The common epoch
#                   never moves backwards, so a run that starts later (it has
#                   only its first states) neither lowers it nor blocks it;
#                   that run joins when it has reached the common epoch.
#   later snapshot  a run that has passed the common epoch but saved no state
#                   there (the hidden-GT arms keep a subset of the epochs):
#                   its next saved epoch that the first natural run has saved
#                   too, compared with natural1 at THAT epoch only
#   final           the final state (latest.pth) of a run that has completed
#   initial state   the states after epoch 0 (kept, not used in a comparison)
# Runs are compared only at the same epoch and with the same model (student /
# EMA). The first natural run is the reference; the second one, a same-seed
# rerun, shows the fluctuation of every quantity.
#   validation cross-entropy  the validation protocol of the training loop on
#                             the saved state (the loop logged Dice only), as
#                             in the pass V: per-case ce over all voxels and
#                             over the foreground, voxel error rate, Dice
#                             (checked against the value the loop logged)
#   training-set Dice         train_eval_metrics.csv of the run, same epoch
#   Dice gap                  training-set EMA Dice minus validation EMA Dice
#   training loss             mean of the logged per-iteration loss, same epoch
# Nothing is trained, selected or tuned here; the validation ground truth is
# read by this evaluator only. Each run of the pass adds what is missing to
# its case file and rewrites the summary.
import glob
import os

import numpy as np
import pandas as pd

from semi.experiments.sgdyna import config as C
from semi.experiments.sgdyna.endpoint_val_loss import MODELS, sign_test_p

RUNS = (('natural1', 'ug:FLARE10:s1026:lu1.0'), ('natural2', 'ug:FLARE10:s1026:lu1.0_r2'),
        ('pool200', 'ug:FLARE10:s1026:pool200'), ('uonL_teacher', 'ug:FLARE10:s1026:uonL_teacher'),
        ('gt_teacher', 'ug:FLARE10:s1026:gt_teacher'), ('gt_oracle', 'ug:FLARE10:s1026:gt_oracle'),
        ('pool50', 'ug:FLARE10:s1026:pool50'), ('pool10', 'ug:FLARE10:s1026:pool10'),
        ('uonL_gt', 'ug:FLARE10:s1026:uonL_gt'))
EXPOSURE = {'natural1': 2000, 'natural2': 2000, 'pool200': 200, 'pool50': 50, 'pool10': 10, 'uonL_teacher': 10,
            'uonL_gt': 10, 'gt_teacher': 10, 'gt_oracle': 10}
# (pool of the fixed-model comparison, how the run gets its unlabelled cases and targets, why it was run)
ARM = {
    'natural1': ('Full2000', 'natural FixMatch: the 2000-volume unlabelled pool, teacher pseudo-labels',
                 'SGDyna design (the reference state of the fixed-model comparison)'),
    'natural2': ('Full2000', 'the same run repeated with the same seed', 'SGDyna design (fluctuation reference)'),
    'pool200': ('Pool200', 'random sample of 200 unlabelled volumes (seed 1026), teacher pseudo-labels', 'SGDyna design'),
    'uonL_teacher': ('LPool10', 'the 10 labelled cases as the unlabelled pool, teacher pseudo-labels', 'SGDyna design'),
    'gt_teacher': ('hidden-GT pool', 'an independent extra pool of 10 cases with ground truth, teacher pseudo-labels',
                   'retained on condition (category B)'),
    'gt_oracle': ('hidden-GT pool', 'the same extra pool, masked oracle: teacher-confidence mask kept, ground-truth target',
                  'retained on condition (category B)'),
    'pool50': ('Pool50', 'random sample of 50 unlabelled volumes, teacher pseudo-labels',
               'restored by the research lead (not a pre-specified arm of this task)'),
    'pool10': ('Pool10', 'random sample of 10 unlabelled volumes, teacher pseudo-labels',
               'restored by the research lead (not a pre-specified arm of this task)'),
    'uonL_gt': ('LPool10', 'the 10 labelled cases as the unlabelled pool, ground-truth targets',
                'restored by the research lead (not a pre-specified arm of this task)')}
FIXED = {'Full2000': 'full2000', 'Pool200': 'pool200', 'LPool10': 'lpool10'}     # rows of E_pool_summary.csv
CASES_CSV = 'W_pool_val_loss_cases.csv'
SUMMARY_CSV = 'W_pool_val_loss_summary.csv'      # rewritten by every run of the pass (a snapshot)
MAX_SNAPSHOT_EPOCH = 66                           # the periodic snapshots end before the last epochs


def registry_runs():
    """{name: entry} of the pool runs as the registry on disk lists them, with their live status."""
    from semi.experiments.sgdyna import registry as R
    reg = R.load()
    if not reg:
        return {}
    R.refresh(reg)
    by = R.by_id(reg)
    return {n: by[i] for n, i in RUNS if i in by}


def snapshot_epochs(run_dir):
    """The epochs (up to MAX_SNAPSHOT_EPOCH) of which the run saved a periodic state. Not every run
    saves every even epoch (the hidden-GT arms keep a different subset), so the common epoch has to
    be one that every started run really has."""
    try:
        eps = {int(f[2:f.index('_')]) for f in os.listdir(run_dir)
               if f.startswith('ep') and f.endswith('.pth') and '_' in f and f[2:f.index('_')].isdigit()}
    except (OSError, ValueError):
        return set()
    return {e for e in eps if e <= MAX_SNAPSHOT_EPOCH}


def snapshot_epoch(run_dir):
    """The latest epoch of which the run saved a periodic state (None when there is none)."""
    eps = snapshot_epochs(run_dir)
    return max(eps) if eps else None


def last_epoch(run_dir):
    """The last epoch the run validated (validation_curve.csv)."""
    p = os.path.join(run_dir, 'validation_curve.csv')
    try:
        return int(pd.read_csv(p)['epoch'].max())
    except (OSError, ValueError, KeyError):
        return None


def state_file(run_dir, epoch):
    if epoch is None:
        p = os.path.join(run_dir, 'latest.pth')
        return p if os.path.exists(p) else None
    found = sorted(glob.glob(os.path.join(run_dir, f'ep{epoch}_*.pth')))
    return found[0] if found else None


STAGES = ('common epoch', 'later snapshot', 'final')


def previous_common_epoch(cases_path):
    """The common epoch of the earlier runs of the pass, from its case file. The common epoch never
    moves backwards: a run that started later and has only its first states must not lower it."""
    try:
        old = pd.read_csv(cases_path, usecols=['epoch', 'stage'])
        x = old[old['stage'] == 'common epoch']['epoch']
        return int(x.max()) if len(x) else None
    except (OSError, ValueError, KeyError):
        return None


def plan(cases_path=None):
    """(todo, entries, common epoch): todo = [(name, epoch, stage, file)] of the states that exist now.

    A run counts for the common epoch when it has saved a state and has reached the previous common
    epoch (its last validated epoch): a run that started later joins there. A run that has passed the
    common epoch without a saved state there is measured at its next saved epoch that the first
    natural run has saved too ('later snapshot', natural1 at that epoch as its reference); one that
    has not reached the common epoch is not measured yet. The states after epoch 0 are no training
    stage and are never proposed."""
    entries = registry_runs()
    live = {n: e for n, e in entries.items() if e.get('run_dir') and os.path.isdir(e['run_dir'])}
    snaps = {n: snapshot_epochs(e['run_dir']) for n, e in live.items()}
    last = {n: last_epoch(e['run_dir']) or 0 for n, e in live.items()}
    done = {n for n, e in live.items() if str(e.get('status')) == 'COMPLETED'}
    prev = previous_common_epoch(cases_path) if cases_path else None
    mature = [snaps[n] for n in live if n not in done and snaps[n] and (prev is None or last[n] >= prev)]
    inter = {e for e in (set.intersection(*mature) if mature else set()) if e > 0}
    cands = [e for e in (max(inter) if inter else None, prev) if e is not None]
    e_common = max(cands) if cands else None
    ref_snaps = snaps.get('natural1', set())
    todo = []
    for n, e in live.items():
        if n in done:                                  # a finished run is compared at its final state only
            f = state_file(e['run_dir'], None)
            if f:
                todo.append((n, last_epoch(e['run_dir']), 'final', f))
            continue
        if e_common is not None:
            if e_common in snaps[n]:
                f = state_file(e['run_dir'], e_common)
                if f:
                    todo.append((n, e_common, 'common epoch', f))
            elif last[n] > e_common and 'natural1' in live:
                later = min((x for x in snaps[n] if x > e_common and x in ref_snaps), default=None)
                if later is not None:
                    todo.append((n, later, 'later snapshot', state_file(e['run_dir'], later)))
                    todo.append(('natural1', later, 'later snapshot', state_file(live['natural1']['run_dir'], later)))
    return sorted({(n, e, st, f) for (n, e, st, f) in todo if e is not None}, key=str), entries, e_common


def logged(run_dir, epoch):
    """Training-set EMA Dice, validation EMA Dice and the mean training loss of one epoch, from the logs."""
    out = dict(train_dice_ema=np.nan, val_dice_ema=np.nan, training_loss=np.nan)
    for key, name, col in (('train_dice_ema', 'train_eval_metrics.csv', 'mdice'),
                           ('val_dice_ema', 'validation_curve.csv', 'mdice')):
        p = os.path.join(run_dir, name)
        if os.path.exists(p):
            try:
                t = pd.read_csv(p)
                x = t[(t['epoch'] == epoch) & (t['model'] == 'ema')]
                if len(x) and x[col].iloc[0] == x[col].iloc[0]:
                    out[key] = float(x[col].iloc[0])
            except (OSError, ValueError, KeyError):
                pass
    p = os.path.join(run_dir, 'per_iteration_metrics.csv')
    if os.path.exists(p):
        try:
            it = pd.read_csv(p, usecols=lambda c: c in ('epoch', 'loss'))
            x = it[it['epoch'] == epoch]['loss'].dropna()
            if len(x):
                out['training_loss'] = float(x.mean())
        except (OSError, ValueError, KeyError):
            pass
    return out


def summarize(cases, entries):
    """One row per (run, model, epoch, stage): means over the cases, paired against natural1 at
    the same epoch and model, and the quantities the run itself logged."""
    rows = []
    if len(cases):                                             # the states after epoch 0 are kept, not compared
        cases = cases[cases['stage'].isin(STAGES)]
    for (run, model, epoch, stage), x in (cases.groupby(['run', 'model', 'epoch', 'stage']) if len(cases) else []):
        e = entries.get(run, {})
        lg = logged(e.get('run_dir') or '', int(epoch))
        dice = float(x['dice'].mean())
        row = dict(run=run, model=model, epoch=int(epoch), stage=stage, n_cases=int(len(x)),
                   run_status=str(e.get('status')), patient_exposure=EXPOSURE.get(run, np.nan),
                   dice_mean=dice, ce_all_mean=float(x['ce_all'].mean()), ce_fg_mean=float(x['ce_fg'].mean()),
                   err_all_mean=float(x['err_all'].mean()), val_dice_logged=lg['val_dice_ema'],
                   dice_minus_logged=dice - lg['val_dice_ema'] if lg['val_dice_ema'] == lg['val_dice_ema'] else np.nan,
                   train_dice_ema_logged=lg['train_dice_ema'], training_loss_epoch=lg['training_loss'])
        row['dice_gap_train_minus_val'] = (lg['train_dice_ema'] - dice if lg['train_dice_ema'] == lg['train_dice_ema'] else np.nan)
        ref = cases[(cases['run'] == 'natural1') & (cases['model'] == model) & (cases['epoch'] == epoch)]
        if run != 'natural1' and len(ref):
            j = x.set_index('case').join(ref.set_index('case')[['dice', 'ce_all']], rsuffix='_ref', how='inner').dropna()
            if len(j):
                dd, dc = j['dice'] - j['dice_ref'], j['ce_all'] - j['ce_all_ref']
                row.update(n_paired=int(len(j)), d_dice_mean=float(dd.mean()),
                           n_cases_dice_higher=int((dd > 0).sum()), n_cases_dice_lower=int((dd < 0).sum()),
                           d_ce_all_mean=float(dc.mean()), d_ce_all_median=float(dc.median()),
                           n_cases_ce_lower_than_natural1=int((dc < 0).sum()),
                           n_cases_ce_higher_than_natural1=int((dc > 0).sum()),
                           sign_test_p_ce=sign_test_p(int((dc > 0).sum()), int((dc != 0).sum())))
        rows.append(row)
    return pd.DataFrame(rows)


LEVEL = 'trained models (natural runs = Full2000, seed 1026; pool and hidden-GT arms)'


def trained_rows(summary_path=None):
    """The trained-model rows of table 20 (section 11.3), one per run, read from the run directories and
    from the summary of this pass. A finished run shows its final values; a running one its last
    validated value and no final value. A difference is taken to each natural run at the SAME epoch only."""
    from semi.experiments.sgdyna import collect as CL
    entries = registry_runs()
    wsum = pd.read_csv(summary_path) if summary_path and os.path.exists(summary_path) else pd.DataFrame()
    wsum = wsum[wsum['model'] == 'ema'].copy() if len(wsum) else wsum
    metrics = {n: CL.run_metrics(e.get('run_dir') or '') for n, e in entries.items()}
    curves = {n: {int(ep): v for ep, v, _ in metrics[n].get('curve', [])} for n in metrics}
    rows = []
    for name, _ in RUNS:
        e = entries.get(name)
        if e is None:
            continue
        m = metrics[name]
        done = str(e.get('status')) == 'COMPLETED'
        ep = m['final_epoch']
        none = dict(train_dice_ema=np.nan, val_dice_ema=np.nan, training_loss=np.nan)
        lg = logged(e.get('run_dir') or '', int(ep)) if ep == ep else none
        ema = m['final_ema']
        ref1 = curves.get('natural1', {}).get(int(ep), np.nan) if ep == ep else np.nan
        ref2 = curves.get('natural2', {}).get(int(ep), np.nan) if ep == ep else np.nan
        gap_ok = lg['train_dice_ema'] == lg['train_dice_ema'] and ema == ema
        pool, what, design = ARM[name]
        row = dict(level=LEVEL, run=name, pool=pool, unlabelled_cases_and_targets=what, design=design,
                   experiment_id='U-gain:' + str(e.get('exp')), run_status=str(e.get('status')),
                   patient_exposure=EXPOSURE.get(name, np.nan), last_validated_epoch=ep, initial_dice=m['initial_ema'],
                   ema_last_validated=ema, final_ema_dice=ema if done else np.nan,
                   final_student_dice=m['final_student'] if done else np.nan, best_ema_dice=m['best_ema'],
                   delta_dice_vs_natural1_same_epoch=(ema - ref1) if ema == ema and ref1 == ref1 else np.nan,
                   delta_dice_vs_natural2_same_epoch=(ema - ref2) if ema == ema and ref2 == ref2 else np.nan,
                   training_loss_epoch=lg['training_loss'], train_dice_ema_logged=lg['train_dice_ema'],
                   val_dice_ema_logged=ema,
                   generalization_gap=(lg['train_dice_ema'] - ema) if gap_ok else np.nan,
                   validation_loss=np.nan, validation_loss_epoch=np.nan, validation_loss_stage='NA',
                   na_reason_validation_loss='', na_reason_final='',
                   note=('model states differ between these runs: differences are NOT attributed to the number of '
                         'unlabelled cases alone'))
        if not done:
            row['na_reason_final'] = 'running / not started: no final value (the EMA Dice shown is the last validated one)'
        if len(wsum):
            x = wsum[wsum['run'] == name]
            if done:                                           # a finished run: its final state
                x = x[x['stage'] == 'final']
            elif (x['stage'] == 'common epoch').any():         # a running one: the common epoch, else its later snapshot
                x = x[x['stage'] == 'common epoch']
            else:
                x = x[x['stage'] == 'later snapshot']
            if len(x):
                w = x.sort_values('epoch').iloc[-1]
                stage_txt = {'common epoch': ' (snapshot at the common epoch; the run is still training)',
                             'later snapshot': ' (no state was saved at the common epoch: the next saved epoch, '
                                               'compared with natural1 at that epoch; the run is still training)',
                             'final': ' (finished run, epoch ' + str(int(w['epoch'])) + ')'}[str(w['stage'])]
                row.update(validation_loss=w['ce_all_mean'], validation_loss_epoch=w['epoch'],
                           validation_loss_stage=str(w['stage']) + stage_txt,
                           validation_loss_fg=w['ce_fg_mean'], validation_error_rate=w['err_all_mean'],
                           d_ce_all_vs_natural1_same_epoch=w.get('d_ce_all_mean', np.nan),
                           d_ce_all_median_vs_natural1_same_epoch=w.get('d_ce_all_median', np.nan),
                           cases_ce_lower_than_natural1=w.get('n_cases_ce_lower_than_natural1', np.nan),
                           cases_ce_higher_than_natural1=w.get('n_cases_ce_higher_than_natural1', np.nan),
                           sign_test_p_ce=w.get('sign_test_p_ce', np.nan),
                           note=('validation loss measured afterwards on the saved state by the pass W (the validation '
                                 'protocol of the training loop; Dice re-measured within '
                                 f'{abs(float(w["dice_minus_logged"])):.1e} of the logged value); paired difference to '
                                 'the first natural run on the same validation cases'))
        if row['validation_loss'] != row['validation_loss']:
            common = wsum[wsum['stage'] == 'common epoch']['epoch'].max() if len(wsum) else np.nan
            if not done and ep == ep and common == common and int(ep) < int(common):
                row['na_reason_validation_loss'] = (f'started later than the other runs: last validated epoch {int(ep)}, '
                                                    f'the common epoch {int(common)} is not reached yet (measured there '
                                                    'when that state exists)')
            elif done:
                row['na_reason_validation_loss'] = 'the run has finished; the pass W has not measured its final state yet'
            else:
                row['na_reason_validation_loss'] = ('the pass W (validation loss of the saved states) has not measured '
                                                    'this run at a state that exists now')
        rows.append(row)
    return pd.DataFrame(rows)


def run():
    """Measures the plan; returns True when a state was on disk to measure."""
    import torch
    from semi.experiments import umech_v2_probe as P
    from semi.experiments.sgdyna import offline_common as O
    from semi.experiments.sgdyna import endpoint_val_loss as VL

    cfg, args = O.ref_config()
    cfgc = cfg['cfg']
    nclass, patch = int(cfgc['nclass']), list(cfgc['val_patch_size'])
    cases_path = os.path.join(O.OFFLINE_DIR, CASES_CSV)
    todo, entries, e_common = plan(cases_path)
    if not todo:
        return False
    have, rows = set(), []
    if os.path.exists(cases_path):
        old = pd.read_csv(cases_path)
        if len(old):
            rows = list(old.to_dict('records'))
            have = set(zip(old['run'], old['model'], old['epoch'].astype(int)))
    todo = [t for t in todo if any((t[0], m, t[1]) not in have for m, _ in MODELS)]
    if not todo:                                   # a snapshot that was taken already: the summary is refreshed, nothing more
        O = __import__('semi.experiments.sgdyna.offline_common', fromlist=['O'])
        O.write_csv(summarize(pd.DataFrame(rows), entries), os.path.join(O.OFFLINE_DIR, SUMMARY_CSV))
        return True
    volumes = VL.validation_volumes(cfg, args)
    O.log(f'W: {len(volumes)} validation volumes; common epoch {e_common}; to measure '
          f'{[(n, m, e, st) for (n, e, st, f) in todo for m, _ in MODELS if (n, m, e) not in have]}')
    for name, epoch, stage, path in todo:
        ck = torch.load(path, map_location='cpu', weights_only=False)
        for model_name, key in MODELS:
            if (name, model_name, epoch) in have:
                continue
            model = P.load_model(ck[key], nclass)
            model.eval()
            for img, mask, case in volumes:
                met = VL.volume_metrics(model, img.cuda(), mask.cuda(), nclass, patch)
                met.pop('dice_c1_c13', None)
                rows.append(dict(run=name, model=model_name, epoch=epoch, stage=stage, case=case, checkpoint=path, **met))
            del model
            torch.cuda.empty_cache()
            have.add((name, model_name, epoch))
            O.write_csv(pd.DataFrame(rows), cases_path)             # saved after every state and model
            O.log(f'W: {name} {model_name} at epoch {epoch} ({stage}) measured on {len(volumes)} cases')
        del ck
    summary = summarize(pd.DataFrame(rows), entries)
    O.write_csv(summary, os.path.join(O.OFFLINE_DIR, SUMMARY_CSV))
    O.log(f'W: wrote {SUMMARY_CSV} ({len(summary)} rows; common epoch {e_common})')
    return True


def main():
    return 0 if run() else 4
