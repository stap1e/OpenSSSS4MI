# Research Task SGDyna: collection of the EXISTING results (before SGDyna) and
# of the new training runs, from the run directories and the summary tables of
# the earlier research tasks. Nothing is recomputed or re-weighted here: the
# final-epoch EMA Dice is the primary metric, best-epoch values are auxiliary.
import glob
import json
import os

import numpy as np
import pandas as pd

from semi.experiments.sgdyna import config as C
from semi.experiments.sgdyna.registry import D_TAG

V2_TABLES = os.path.join(C.V2_RESULTS, 'tables')
ORGANS = C.ORGAN_NAMES
# the V2 arms (Research Task V2) and the run directory of each one
V2_ARMS = {
    'REF': C.REF_DIR, 'G2': 'v2_FLARE10_s2026_G2_supervised_aligned',
    'G3': 'v2_FLARE10_s2026_G3_natural_orthogonal', 'G4': 'v2_FLARE10_s2026_G4_random_orthogonal',
    'G5': 'v2_FLARE10_s2026_G5_remove_conflict', 'G6': 'v2_FLARE10_s2026_G6_magnitude_regulated',
    'U4-A': 'v2_FLARE10_s2026_U4A_shift', 'U4-B': 'v2_FLARE10_s2026_U4B_permute',
    'U4-C': 'v2_FLARE10_s2026_U4C_soft', 'U4-D': 'v2_FLARE10_s2026_U4D_feat',
    'T1': 'v2_FLARE10_s2026_T1_early_lrm_natural', 'T2': 'v2_FLARE10_s2026_T2_early_lrm_aligned',
    'T3': 'v2_FLARE10_s2026_T3_middle_lrm_natural', 'T4': 'v2_FLARE10_s2026_T4_middle_lrm_aligned',
    'T5': 'v2_FLARE10_s2026_T5_middle_lrl_natural', 'T6': 'v2_FLARE10_s2026_T6_middle_lrl_aligned'}
UGAIN_RETAINED = {
    'ug:pool200': 'ug_FLARE10_s1026_pool200', 'ug:uonL_teacher': 'ug_FLARE10_s1026_uonL_teacher',
    'ug:gt_teacher': 'ug_FLARE10_s1026_gt_teacher', 'ug:gt_oracle': 'ug_FLARE10_s1026_gt_oracle'}


def _i(x, default=0):
    """int(x) with NaN / None -> default."""
    try:
        return int(x) if x is not None and x == x else default
    except (TypeError, ValueError):
        return default


def _f(x, default=np.nan):
    try:
        return float(x) if x is not None and x == x else default
    except (TypeError, ValueError):
        return default


def d_run_dir(mode):
    return C.ref_dir(f'sg_{C.DATASET}_s{C.SEED}_{mode}_{D_TAG[mode]}')


def ug_run_dir(exp):
    return os.path.join(C.UGAIN_ROOT, C.UGAIN_FAMILY, 'thresh0.95_' + exp)


def run_metrics(run_dir, watch_epochs=(10, 20, 34, 39, 44, 54, 64, 74)):
    """What a run directory holds: final / best EMA and student Dice, the
    validation curve, per-organ Dice at the last validation, wall time, peak
    memory. Works for completed, running and (with NA) missing runs."""
    out = dict(run_dir=run_dir, status='MISSING', final_epoch=np.nan, initial_epoch=np.nan, initial_ema=np.nan,
               final_ema=np.nan, final_student=np.nan, best_ema=np.nan, best_ema_epoch=np.nan,
               best_student=np.nan, wall_time_sec=np.nan, gpu_hours=np.nan, peak_gpu_mem_gb=np.nan,
               total_iters=np.nan, n_val_epochs=0, curve=[], failure_reason='')
    for e in watch_epochs:
        out[f'ema_ep{e}'] = np.nan
    for i, _ in enumerate(ORGANS):
        out[f'dice_c{i + 1}'] = np.nan
    vc = os.path.join(run_dir, 'validation_curve.csv')
    if not os.path.isdir(run_dir):
        out['failure_reason'] = 'run directory does not exist'
        return out
    if os.path.exists(vc):
        try:
            v = pd.read_csv(vc)
        except ValueError:
            v = pd.DataFrame()
        for model, pre in (('ema', 'ema'), ('student', 'student')):
            m = v[v['model'] == model] if len(v) else v
            if not len(m):
                continue
            m = m.drop_duplicates('epoch', keep='last').sort_values('epoch')
            out[f'initial_{pre if pre == "ema" else "student"}'] = float(m['mdice'].iloc[0])
            out[f'final_{pre}'] = float(m['mdice'].iloc[-1])
            out[f'best_{pre}'] = float(m['mdice'].max())
            if pre == 'ema':
                out['initial_epoch'] = int(m['epoch'].iloc[0])
                out['final_epoch'] = int(m['epoch'].iloc[-1])
                out['best_ema_epoch'] = int(m.loc[m['mdice'].idxmax(), 'epoch'])
                out['n_val_epochs'] = len(m)
                last = m.iloc[-1]
                for i in range(len(ORGANS)):
                    out[f'dice_c{i + 1}'] = float(last[f'dice_c{i + 1}']) if f'dice_c{i + 1}' in m else np.nan
                for e in watch_epochs:
                    hit = m[m['epoch'] == e]
                    out[f'ema_ep{e}'] = float(hit['mdice'].iloc[0]) if len(hit) else np.nan
                stu = v[v['model'] == 'student'].drop_duplicates('epoch', keep='last')
                out['curve'] = [(int(r.epoch), float(r.mdice),
                                 float(stu[stu['epoch'] == r.epoch]['mdice'].iloc[0])
                                 if len(stu[stu['epoch'] == r.epoch]) else np.nan)
                                for r in m.itertuples()]
    sj = os.path.join(run_dir, 'experiment_summary.json')
    if os.path.exists(sj):
        try:
            with open(sj) as fh:
                s = json.load(fh)
            out.update(wall_time_sec=s.get('wall_time_sec', np.nan), peak_gpu_mem_gb=s.get('peak_gpu_mem_gb', np.nan),
                       total_iters=s.get('total_iters', np.nan), run_status=s.get('status'))
            if out['wall_time_sec'] == out['wall_time_sec']:
                out['gpu_hours'] = out['wall_time_sec'] / 3600.0
            if s.get('status') == 'completed':
                out['status'] = 'COMPLETED'
        except (OSError, ValueError):
            pass
    if out['status'] == 'MISSING' and out['n_val_epochs']:
        out['status'] = 'RUNNING'
    # still alive? a log written to in the last 30 minutes
    logs = sorted(glob.glob(os.path.join(run_dir, 'log', '*')), key=os.path.getmtime)
    if logs and out['status'] != 'COMPLETED':
        age = (pd.Timestamp.now().timestamp() - os.path.getmtime(logs[-1])) / 60.0
        out['log_age_min'] = round(age, 1)
        if age > 30:
            out['status'] = 'STALE' if out['n_val_epochs'] else 'MISSING'
        elif out['status'] == 'MISSING':
            out['status'] = 'RUNNING'          # alive, its first validation has not happened yet
    return out


def v2_overview():
    """The Overview table of Research Task V2 (18 arms), as written by its report."""
    return pd.read_csv(os.path.join(V2_TABLES, 'Overview.csv'))


def training_results():
    """Every formal training that enters the report, one row each, with the
    fields the task sheet requires. Existing V2 arms: static fields from the V2
    Overview, live values from their run directories (so arms that finished
    after that report was written are current)."""
    ov = v2_overview().set_index('ID')
    organs = {f'dice_c{i + 1}': np.nan for i in range(len(ORGANS))}
    watch = {f'ema_ep{e}': np.nan for e in (10, 20, 34, 39, 44, 54, 64, 74)}
    rows = []

    def base(eid, family, seed, lam, status, interv, origin, start, end, steps, m):
        return dict(experiment_id=eid, family=family, dataset=C.DATASET, seed=seed, backbone='unet_3D_wtcls',
                    lambda_u=lam, run_status=status, intervention=interv, checkpoint_origin=origin,
                    start_epoch=start, end_epoch=end, optimizer_steps=steps, initial_dice=m['initial_ema'],
                    final_ema_dice=m['final_ema'], final_student_dice=m['final_student'],
                    best_ema_dice=m['best_ema'], best_ema_epoch=m['best_ema_epoch'], gpu_hours=m['gpu_hours'],
                    peak_gpu_memory_gb=m['peak_gpu_mem_gb'], failure_reason=m['failure_reason'],
                    run_dir=m['run_dir'],
                    **{f'dice_c{i + 1}': m[f'dice_c{i + 1}'] for i in range(len(ORGANS))},
                    **{e: m[e] for e in watch})

    for aid, exp in V2_ARMS.items():
        m = run_metrics(C.REF_DIR if aid == 'REF' else C.ref_dir(exp))
        static = ov.loc[aid].to_dict() if aid in ov.index else {}
        interv = static.get('intervention') or ('plain FixMatch, lambda_u = 1.0' if aid == 'REF' else aid)
        origin = 'from scratch' if str(static.get('init_checkpoint', 'none')).startswith('none') \
            else str(static.get('init_checkpoint', ''))[:80]
        row = base(f'V2:{aid}', 'umech_v2', _i(static.get('seed', C.SEED), C.SEED), _f(static.get('lambda_u', 1.0), 1.0),
                   m['status'], str(interv), origin, 0, m['final_epoch'], _i(static.get('optimizer_steps', 0)), m)
        row['end_epoch'] = _f(static.get('end_epoch'), m['final_epoch']) if m['final_epoch'] != m['final_epoch'] \
            else m['final_epoch']
        rows.append(row)
    for aid in ('HIST-r1', 'HIST-r2'):                 # earlier natural runs of the same seed
        if aid in ov.index:
            s = ov.loc[aid].to_dict()
            m = dict(initial_ema=np.nan, final_ema=_f(s['final_ema']), final_student=_f(s['final_student']),
                     best_ema=_f(s['best_ema']), best_ema_epoch=_f(s['best_ema_epoch']),
                     gpu_hours=_f(s['wall_time_sec']) / 3600.0, peak_gpu_mem_gb=_f(s['peak_gpu_mem_gb']),
                     failure_reason='', run_dir='', **organs, **watch)
            rows.append(base(f'V2:{aid}', 'umech_v2', _i(s['seed']), _f(s['lambda_u'], 1.0),
                             str(s['status']).upper(), str(s['intervention'])[:160], 'from scratch', 0,
                             _f(s['end_epoch']), _i(s['optimizer_steps']), m))
    d_interv = {'D0': 'natural FixMatch (uniform member of the K = 4 group)', 'D1': 'group mean g_bar',
                'D2': 'g_bar + block-isotropic noise', 'D3': 'g_bar + structured covariance noise'}
    for mode in ('D0', 'D1', 'D2', 'D3'):
        m = run_metrics(d_run_dir(mode))
        end = m['final_epoch']
        rows.append(base(f'SGDyna:D:{mode}', 'sgdyna', C.SEED, C.LAMBDA_U, m['status'], d_interv[mode],
                         f'REF fork_ep{C.BRANCH_FORK_EPOCH}.pth (full state)', C.BRANCH_FIRST_EPOCH, end,
                         max(end - C.BRANCH_FORK_EPOCH, 0) * C.ITERS_PER_EPOCH if end == end else np.nan, m))
    for aid, exp in UGAIN_RETAINED.items():
        m = run_metrics(ug_run_dir(exp))
        end = m['final_epoch']
        rows.append(base(f'U-gain:{exp}', 'u_gain', 1026, 1.0, m['status'], exp.replace('ug_FLARE10_s1026_', ''),
                         'from scratch (U-gain loop, seed 1026)', 0, end,
                         (end + 1) * C.ITERS_PER_EPOCH if end == end else np.nan, m))
    df = pd.DataFrame(rows)
    ref = df.loc[df['experiment_id'] == 'V2:REF', 'final_ema_dice']
    ref = _f(ref.iloc[0]) if len(ref) else np.nan
    df['reference'] = np.where(df['family'] == 'u_gain', 'U-gain seed-1026 natural FixMatch lambda_u = 1.0',
                               'REF (V2, seed 2026)')
    df['delta_dice_vs_ref_final'] = np.where(df['family'] == 'umech_v2', df['final_ema_dice'] - ref, np.nan)
    # the delta against REF AT THE SAME EPOCH: the short T arms end at epoch 20 or 44 and must not be
    # compared with the final REF (epoch 74). For 75-epoch arms this equals delta_dice_vs_ref_final.
    ref_row = df[df['experiment_id'] == 'V2:REF']
    same, d_same = [], []
    for r in df.to_dict('records'):
        e, v = r['end_epoch'], np.nan
        if len(ref_row) and r['family'] == 'umech_v2' and e == e and r['experiment_id'] != 'V2:REF':
            col = 'final_ema_dice' if int(e) == 74 else f'ema_ep{int(e)}'
            if col in ref_row.columns:
                v = _f(ref_row.iloc[0][col])
        same.append(v)
        d_same.append(r['final_ema_dice'] - v if (v == v and r['final_ema_dice'] == r['final_ema_dice']) else np.nan)
    df['ref_ema_same_epoch'] = same
    # the T arms (20 / 44 epochs) are compared with REF at their own last epoch
    df['delta_dice'] = [d if (r['family'] == 'umech_v2' and r['end_epoch'] == r['end_epoch'] and int(r['end_epoch']) in (20, 44, 39, 10, 54, 64))
                        else (r['delta_dice_vs_ref_final'] if r['family'] == 'umech_v2' else np.nan)
                        for d, r in zip(d_same, df.to_dict('records'))]
    return df, ref


def per_organ(df):
    out = []
    for r in df.itertuples():
        for i, name in enumerate(ORGANS):
            out.append(dict(experiment_id=r.experiment_id, family=r.family, seed=r.seed, epoch=r.end_epoch,
                            organ_class=i + 1, organ=name, dice=getattr(r, f'dice_c{i + 1}'),
                            final_ema_dice=r.final_ema_dice, run_status=r.run_status))
    return pd.DataFrame(out)


def ug_table():
    """The U-gain study's own results table (108 rows, all families)."""
    p = os.path.join(C.UGAIN_RESULTS, 'results_table.csv')
    return pd.read_csv(p) if os.path.exists(p) else pd.DataFrame()


# the arms of the seed-1026 FLARE10 U-gain queue whose rows are read off their run directories: the two natural
# runs, the retained and the restored arms, and the routing arm that was already running at the reorganization
UGAIN_QUEUE_ARMS = ('lu1.0', 'lu1.0_r2', 'pool200', 'uonL_teacher', 'gt_teacher', 'gt_oracle', 'pool50', 'pool10', 'uonL_gt',
                    'route_nobig', 'balance', 'balance_fg', 'core_erode1', 'band_only1', 'route_small')


def ugain_queue_rows():
    """{exp: run metrics + status, arm, id} of the U-gain trainings of the reorganized queue (UGAIN_QUEUE_ARMS),
    read off the live registry and their run directories. The study's own results table (ug_table) can lag
    behind a finished or a running arm; these rows never do. id = the experiment id the tables use for the arm."""
    from semi.experiments.sgdyna import registry as R
    reg = R.load()
    out = {}
    if not reg:
        return out
    R.refresh(reg)
    for e in reg.get('experiments', []):
        exp = str(e.get('exp') or '')
        arm = next((a for a in UGAIN_QUEUE_ARMS if exp.endswith('_' + a)), None)
        if (e.get('family') != 'u_gain' or e.get('kind') != 'train' or arm is None or not e.get('run_dir')
                or str(e.get('seed')) != '1026' or not exp.startswith('ug_FLARE10_s1026_')):
            continue
        try:
            m = run_metrics(e['run_dir'])
        except Exception:                                      # noqa: BLE001: the table must not fail on one run
            continue
        m['status'] = str(e.get('status'))
        m['arm'] = arm
        m['id'] = 'U-gain:' + ('thresh0.95_' if arm in ('lu1.0', 'lu1.0_r2') else '') + exp
        out[exp] = m
    return out


def d_curves():
    """Validation EMA / student Dice per epoch of REF and D0-D3 (the branch window 35-44 and before)."""
    rows = []
    for mode in ('REF', 'D0', 'D1', 'D2', 'D3'):
        m = run_metrics(C.REF_DIR if mode == 'REF' else d_run_dir(mode))
        for epoch, ema, stu in m['curve']:
            rows.append(dict(arm=mode, epoch=epoch, ema_dice=ema, student_dice=stu, run_status=m['status']))
    return pd.DataFrame(rows)
