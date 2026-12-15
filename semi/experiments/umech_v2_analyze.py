#!/usr/bin/env python
# umech_v2_analyze.py — tables, workbook, per-experiment records, group
# reports and figures of Research Task V2, rebuilt from the run directories
# and the offline outputs. Every number comes from a file; an experiment that
# is not finished is reported as running / pending, never as a result.
#
#   python semi/experiments/umech_v2_analyze.py [--no-figs] [--xlsx-only]
#     -> results/u_gain_mechanisms_v2/{tables/*.csv, U_GAIN_MECHANISM_V2_RESULTS.xlsx,
#        figures/*.png, *.md reports}
#        reports/experiments/v2/<ID>.md
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from semi.experiments import umech_v2_arms as A  # noqa: E402
from semi.experiments import umech_v2_dispatch as D  # noqa: E402
from utils.classes import CLASSES  # noqa: E402

OUT = A.OUT_DIR
TAB = os.path.join(OUT, 'tables')
FIG = os.path.join(OUT, 'figures')
OFF = os.path.join(OUT, 'offline')
REP = os.path.join(A.PROJECT_ROOT, 'reports', 'experiments', 'v2')
XLSX = os.path.join(OUT, 'U_GAIN_MECHANISM_V2_RESULTS.xlsx')
CFG = json.load(open(os.path.join(A.REF_DIR, 'epochs0-47_v1_harness', 'config_effective.json')))
ORGANS = [CLASSES[CFG['cfg']['dataset']][c - 1] for c in range(1, int(CFG['cfg']['nclass']))]
TRAIN_IDS = [a.id for a in A.training_arms()]
PHASES = (('early', 0, 24), ('middle', 25, 49), ('late', 50, 74))
# Empirical fluctuation of this training loop: largest final-Dice difference
# between same-seed reruns in the U-gain study (about 0.9 Dice points) and, for
# seed 2026, the difference between its own lambda_u = 1.0 runs (computed).
EPS = 0.009
KEY_FIGS = ('05', '06', '09', '11', '13', '13b', '14', '18', '19', '20', '21', '25')


# ---------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------

def _csv(run, name):
    p = os.path.join(run, name)
    try:
        return pd.read_csv(p)
    except (OSError, ValueError, pd.errors.EmptyDataError):
        return None


def okval(x):
    return x is not None and not (isinstance(x, float) and not math.isfinite(x)) and not (pd.api.types.is_scalar(x) and pd.isna(x))


def _json(path):
    try:
        return json.load(open(path))
    except (OSError, ValueError):
        return {}


def epoch_hours(run_dir):
    """Training time of a run as the sum of its per-epoch durations in the run
    log ('Epoch summary: time=...'), so that a resumed run is not cut at the
    resume and a running run is counted up to its last finished epoch."""
    import re
    log = os.path.join(run_dir, 'log', os.path.basename(run_dir)[len('thresh0.95_'):])
    if not os.path.isfile(log):
        return None
    t, n = 0.0, 0
    with open(log, errors='replace') as fh:
        for line in fh:
            if 'Epoch summary: time=' in line:
                m = re.search(r'time=([0-9.]+)s', line)
                if m:
                    t += float(m.group(1))
                    n += 1
    return dict(hours=t / 3600.0, epochs=n) if n else None


def load_run(run_dir):
    r = dict(dir=run_dir, summary=_json(os.path.join(run_dir, 'experiment_summary.json')),
             config=_json(os.path.join(run_dir, 'config_effective.json')))
    r['epoch_time'] = epoch_hours(run_dir)
    for name, key in (('validation_curve', 'curve'), ('train_eval_metrics', 'train'),
                      ('mech_grad', 'grad'), ('mech_grad_epoch', 'grad_epoch'),
                      ('v2_update', 'upd'), ('v2_update_epoch', 'upd_epoch'),
                      ('v2_pseudo_label', 'pl'), ('v2_corruption_epoch', 'corr'),
                      ('mech_targets_epoch', 'targets'), ('u_epoch_diagnostics', 'u_epoch'),
                      ('u_diagnostics', 'u_diag')):
        r[key] = _csv(run_dir, name + '.csv')
    r['ema'] = curve_map(r['curve'], 'ema')
    r['student'] = curve_map(r['curve'], 'student')
    r['per_class_final'] = per_class(r['curve'], 'ema')
    r['train_ema'] = curve_map(r['train'], 'ema')
    return r


def curve_map(df, model):
    if df is None:
        return {}
    d = df[df['model'] == model].drop_duplicates('epoch', keep='last')
    return {int(e): float(v) for e, v in zip(d['epoch'], d['mdice'])}


def per_class(df, model):
    if df is None:
        return {}
    d = df[df['model'] == model].drop_duplicates('epoch', keep='last')
    cols = [c for c in d.columns if c.startswith('dice_c')]
    return {int(e): [float(x) for x in row] for e, row in zip(d['epoch'], d[cols].values)}


def last_epoch(curve):
    return max(curve) if curve else None


def end_epoch(arm):
    return D.expected_end_epoch(arm)


def state_of(arm):
    return D.job_state(arm, D.State())


def final_values(arm, r):
    """Final EMA / student Dice at the arm's end epoch, best over the run, and
    the training-fit Dice; None when the run has not reached that epoch."""
    end = end_epoch(arm)
    out = dict(end_epoch=end)
    out['final_ema'] = r['ema'].get(end)
    out['final_student'] = r['student'].get(end)
    if r['ema']:
        e = max(r['ema'])
        out['last_epoch'] = e
        out['best_ema'] = max(r['ema'].values())
        out['best_ema_epoch'] = max(r['ema'], key=r['ema'].get)
    else:
        out['last_epoch'] = out['best_ema'] = out['best_ema_epoch'] = None
    te = r['train_ema']
    out['train_ema'] = te.get(end) if te else None
    out['gap'] = (out['train_ema'] - out['final_ema']
                  if out.get('train_ema') is not None and out.get('final_ema') is not None else None)
    return out


def phase_mean(df, col, lo, hi, epoch_col='epoch'):
    if df is None or col not in df.columns:
        return float('nan')
    d = df[(df[epoch_col] >= lo) & (df[epoch_col] <= hi)]
    v = pd.to_numeric(d[col], errors='coerce').dropna()
    return float(v.mean()) if len(v) else float('nan')


def phase_cols(df, cols, lo, hi):
    return {c: phase_mean(df, c, lo, hi) for c in cols}


def per_epoch(df, col, epoch_col='epoch'):
    """Per-epoch mean of a sampled column."""
    if df is None or col not in df.columns:
        return {}
    d = df.copy()
    d[col] = pd.to_numeric(d[col], errors='coerce')
    g = d.dropna(subset=[col]).groupby(epoch_col)[col].mean()
    return {int(k): float(v) for k, v in g.items()}


# .../TM_Mechanism_V2/train_u_gain/<family>/thresh0.95_<exp>  ->  .../TM_Mechanism_V2/results_summary
_H = A.HIST_DIR.rstrip('/')
HIST_ARMS_CSV = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(_H))),
                             'results_summary', 'u_gain_arms.csv')   # U-gain study, unchanged


# ---------------------------------------------------------------------------
# collection
# ---------------------------------------------------------------------------

def collect():
    data = dict(runs={}, arms={a.id: a for a in A.build_arms()}, hist={}, offline={})
    for a in A.training_arms():
        run = A.run_dir(a)
        data['runs'][a.id] = dict(load_run(run), state=state_of(a)) if os.path.isdir(run) else \
            dict(dir=run, summary={}, config={}, curve=None, grad=None, grad_epoch=None, upd=None,
                 upd_epoch=None, pl=None, corr=None, targets=None, u_epoch=None, u_diag=None,
                 train=None, ema={}, student={}, per_class_final={}, train_ema={}, state=state_of(a))
    for i, exp in enumerate(A.HIST_EXP):
        run = A.HIST_DIR % exp
        data['hist'][f'HIST-r{i + 1}'] = dict(load_run(run), exp=exp)
    for name in ('probe_summary', 'probe_steps', 'probe_layerwise_summary', 'probe_layerwise', 'probe_meta',
                 'quality_checkpoints', 'quality_per_class', 'quality_reliability',
                 'quality_confusion', 'quality_grad_ladder', 'quality_grad_parts',
                 'quality_grad_crops', 'quality_grad_class_mass', 'quality_meta',
                 'final_quality', 'final_per_class', 'final_confusion', 'final_cases', 'final_quality_meta',
                 'representation', 'representation_meta',
                 'adam_scale', 'adam_scale_summary', 'adam_scale_groups', 'adam_scale_meta'):
        p = os.path.join(OFF, name + '.csv')
        if os.path.exists(p):
            data['offline'][name] = pd.read_csv(p)
        elif os.path.exists(os.path.join(OFF, name + '.json')):
            data['offline'][name] = _json(os.path.join(OFF, name + '.json'))
    data['offline']['probe_paired'] = paired_probe(data['offline'].get('probe_steps'))
    data['offline']['probe_layer_cos'] = probe_layer_cos(data['offline'].get('probe_layerwise'))
    data['offline']['probe_signs'] = probe_signs(data['offline'].get('probe_steps'))
    data['offline']['quality_shares'] = quality_shares(data['offline'].get('quality_grad_parts'),
                                                       data['offline'].get('quality_grad_ladder'))
    try:
        data['hist_arms'] = pd.read_csv(HIST_ARMS_CSV)
    except (OSError, ValueError):
        data['hist_arms'] = None
    data['rerun_spread'] = rerun_spread()
    data['spikes'] = spike_scan(data)
    data['events'] = read_events()
    try:
        data['adam_eps'] = adam_epsilon()
    except Exception as e:                                       # noqa: BLE001 (reported in the sheet)
        print('adam epsilon table not computed:', e)
        data['adam_eps'] = pd.DataFrame([dict(note=f'not computed: {e}')])
    return data


ADAM_EPS = 1e-8


def adam_epsilon():
    """The saved AdamW state of a checkpoint, read on the CPU: how large the second moment is
    against epsilon and how much epsilon shrinks the step (per checkpoint and per network part).
    Reference: the four full checkpoints; every other training arm: its latest.pth (the last saved
    epoch, not final while the arm runs). Rows are cached in offline/adam_epsilon.csv and read
    again only when the checkpoint file has changed."""
    import torch
    from semi.experiments.common import u_mech as M
    cache = os.path.join(OFF, 'adam_epsilon.csv')
    old = pd.read_csv(cache) if os.path.exists(cache) else pd.DataFrame()
    todo = [('REF', lbl, os.path.join(A.REF_DIR, f)) for lbl, f in
            (('early10', 'fork_ep10.pth'), ('middle34', 'fork_ep34.pth'), ('late52', 'fork_ep52.pth'),
             ('final74', 'latest.pth'))]
    todo += [(a.id, 'latest', os.path.join(A.run_dir(a), 'latest.pth')) for a in A.training_arms()
             if a.id != 'REF' and os.path.exists(os.path.join(A.run_dir(a), 'latest.pth'))]
    rows = []
    for arm, label, path in todo:
        try:
            mtime = int(os.path.getmtime(path))
        except OSError:
            continue
        hit = (old[(old['arm'] == arm) & (old['label'] == label)
                   & (pd.to_numeric(old['mtime'], errors='coerce') == mtime)] if len(old) else old)
        if len(hit):
            rows.append(hit.iloc[0].to_dict())
            continue
        try:
            ck = torch.load(path, map_location='cpu', weights_only=False)
        except Exception as e:                                   # noqa: BLE001 (reported, never guessed)
            rows.append(dict(arm=arm, label=label, path=path, mtime=mtime, note=f'not read: {e}'))
            continue
        st = ck.get('optimizer', {}).get('state', {})
        mod = ck.get('model', {})
        keys = [k for k in mod.keys() if mod[k].dtype.is_floating_point and 'running_' not in k
                and not k.endswith('num_batches_tracked')]
        if not st or len(keys) != len(st):
            rows.append(dict(arm=arm, label=label, path=path, mtime=mtime,
                             note='no optimiser state in this checkpoint'))
            continue
        row = dict(arm=arm, label=label, path=path, mtime=mtime,
                   epoch=int(ck.get('epoch', (ck.get('research_meta') or {}).get('epoch', -1))))
        allv, acc = [], {}
        for idx, s_ in st.items():
            if 'exp_avg_sq' not in s_:
                continue
            v = s_['exp_avg_sq'].double()
            m = s_['exp_avg'].double()
            step = float(s_['step'])
            mh, vh = m / (1 - 0.9 ** step), v / (1 - 0.999 ** step)
            sv = vh.sqrt()
            g = acc.setdefault(M.layer_group(keys[idx]), dict(n=0, lt=0, u2=0.0, uno2=0.0, m2=0.0, v2=0.0))
            g['n'] += v.numel()
            g['lt'] += int((sv < 100 * ADAM_EPS).sum())
            g['u2'] += float(((mh / (sv + ADAM_EPS)) ** 2).sum())
            g['uno2'] += float(((mh / sv.clamp_min(1e-30)) ** 2).sum())
            g['m2'] += float((mh ** 2).sum())
            g['v2'] += float((vh ** 2).sum())
            allv.append(sv.numpy().ravel())
        allv = np.concatenate(allv)
        n = sum(g['n'] for g in acc.values())
        U2, UN2, M2 = (sum(g[k] for g in acc.values()) for k in ('u2', 'uno2', 'm2'))
        row.update(step=int(step), lr=float(ck['optimizer']['param_groups'][0]['lr']), n_params=int(n),
                   median_sqrt_v=float(np.median(allv)), p90_sqrt_v=float(np.percentile(allv, 90)),
                   p99_sqrt_v=float(np.percentile(allv, 99)),
                   share_sqrt_v_below_eps=float((allv < ADAM_EPS).mean()),
                   share_sqrt_v_below_100eps=float((allv < 100 * ADAM_EPS).mean()),
                   step_shrink_by_eps=float(np.sqrt(U2 / UN2)) if UN2 > 0 else float('nan'))
        for grp in M.GROUPS + ('other',):
            g = acc.get(grp)
            row[f'{grp}_params_pct'] = 100 * g['n'] / n if g else 0.0
            row[f'{grp}_below_100eps_pct'] = 100 * g['lt'] / g['n'] if g else float('nan')
            row[f'{grp}_step_shrink_by_eps'] = float(np.sqrt(g['u2'] / g['uno2'])) if g and g['uno2'] > 0 else float('nan')
            row[f'{grp}_share_m_hat2_pct'] = 100 * g['m2'] / M2 if g and M2 > 0 else (0.0 if M2 > 0 else float('nan'))
        rows.append(row)
        print(f'   adam epsilon: read {arm} {label} (epoch {row["epoch"]})', flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(cache, index=False)
    return df


SPIKE_FACTOR = 50     # a step whose supervised gradient exceeds this multiple of the arm's median


def spike_scan(data):
    """Steps whose supervised gradient is more than SPIKE_FACTOR times the median of the arm (the first
    step of a run excluded): the natural U gradient at that step, what the arm handed to the optimizer
    and the norm of the update. The natural ratio collapses at such a step; a rule that ties the U
    magnitude to the instantaneous supervised magnitude (G6) amplifies the U gradient there."""
    cols = ('iter_num', 'epoch', 'grad_norm_l', 'grad_norm_u', 'grad_ratio_u_l', 'grad_norm_u_after',
            'lambda_eff', 'grad_cos_lu', 'update_norm')
    rows = []
    for aid in TRAIN_IDS:
        g = (data['runs'].get(aid) or {}).get('grad')
        if g is None or not len(g) or 'grad_norm_l' not in g:
            continue
        d = pd.DataFrame({k: pd.to_numeric(g[k], errors='coerce') for k in cols if k in g.columns})
        med = float(d['grad_norm_l'].median())
        big = d[(d['grad_norm_l'] > SPIKE_FACTOR * med) & (d['iter_num'] > 1)]
        for _, x in big.iterrows():
            rows.append(dict(
                arm=aid, epoch=int(x['epoch']), iteration=int(x['iter_num']), norm_s=x['grad_norm_l'],
                arm_median_norm_s=med, factor=float(x['grad_norm_l'] / med),
                norm_u_natural=x.get('grad_norm_u'), natural_ratio=x.get('grad_ratio_u_l'),
                norm_applied=x.get('grad_norm_u_after'), lambda_eff=x.get('lambda_eff'),
                cos_s_u=x.get('grad_cos_lu'), update_norm=x.get('update_norm')))
    return pd.DataFrame(rows)


def g6_spike_text(data):
    """The largest spike of the supervised gradient in G6 and what the fixed ratio did with it."""
    sp = data.get('spikes')
    r = data['runs'].get('G6') or {}
    if sp is None or not len(sp) or not (sp['arm'] == 'G6').any():
        return None
    x = sp[sp['arm'] == 'G6'].sort_values('factor').iloc[-1]
    u = r.get('upd')
    upd = (pd.to_numeric(u['update_norm'], errors='coerce').dropna()
           if u is not None and len(u) and 'update_norm' in u else pd.Series(dtype=float))
    ema = r.get('ema') or {}
    e = int(x['epoch'])
    after = {k: v for k, v in ema.items() if e < k <= e + 12}
    low_e = min(after, key=after.get) if after else None
    parts = [f'G6: at iteration {int(x["iteration"])} (epoch {e}) the supervised gradient spiked to '
             f'{x["factor"]:.0f} times its median in this arm; the natural ratio collapsed to '
             f'{x["natural_ratio"]:.4f} and the fixed ratio amplified the U gradient {x["lambda_eff"]:.0f} times '
             f'(applied norm {x["norm_applied"]:.2f} against a natural {x["norm_u_natural"]:.4f}); the update '
             f'norm was {x["update_norm"]:.0f}' + (f' against a median {upd.median():.0f}' if len(upd) else '')]
    before = {k: v for k, v in ema.items() if k <= e}
    if low_e is not None and before:
        eb = max(before)
        parts.append(f'the EMA validation Dice fell from {100 * before[eb]:.2f} at epoch {eb} to '
                     f'{100 * after[low_e]:.2f} at epoch {low_e} and recovered to '
                     f'{100 * after[max(after)]:.2f} at epoch {max(after)}')
    elif low_e is not None:
        parts.append(f'the EMA validation Dice fell to {100 * after[low_e]:.2f} at epoch {low_e} and recovered '
                     f'to {100 * after[max(after)]:.2f} at epoch {max(after)}')
    return '; '.join(parts) + '.'


def g6_lag_text(data, last_epoch=18):
    """G6 against REF at the validated epochs before its spike, next to an earlier natural run of the seed, and
    the per-step coupling of the natural ratio that a fixed ratio removes."""
    ok_ = lambda v: v is not None and v == v       # noqa: E731
    r6 = data['runs'].get('G6') or {}
    e6, er = r6.get('ema') or {}, (data['runs'].get('REF') or {}).get('ema') or {}
    ks = [k for k in sorted(e6) if k <= last_epoch and k in er and ok_(e6[k]) and ok_(er[k])]
    if not ks:
        return None
    g6 = [100 * (e6[k] - er[k]) for k in ks]
    hist = [100 * (h['ema'][k] - er[k]) for h in data['hist'].values()
            for k in ks if (h.get('ema') or {}).get(k) == (h.get('ema') or {}).get(k) and ok_(h['ema'][k])]
    out = [f'before the collapse the difference G6 - REF is {min(g6):.1f} to {max(g6):.1f} EMA Dice points at the '
           f'validated epochs {ks[0]}-{ks[-1]}' + (f' (the earlier natural run(s) of the same seed: {min(hist):+.1f} to '
                                         f'{max(hist):+.1f} against REF there)' if hist else '')]
    g = r6.get('grad')
    g = g if g is not None else pd.DataFrame()
    if len(g) and 'lambda_eff' in g.columns:
        le = pd.to_numeric(g['lambda_eff'], errors='coerce').dropna()
        if len(le):
            out.append(f'over the whole run the fixed ratio gives the U gradient a norm between {le.quantile(0.1):.2f} '
                       f'and {le.quantile(0.9):.2f} times its natural one (10th to 90th percentile; median '
                       f'{le.median():.2f})')
    gr = (data['runs'].get('REF') or {}).get('grad')
    gr = gr if gr is not None else pd.DataFrame()
    if len(gr) and 'grad_ratio_u_l' in gr.columns:
        a = pd.to_numeric(gr['grad_norm_l'], errors='coerce')
        b = pd.to_numeric(gr['grad_ratio_u_l'], errors='coerce')
        m = (a > 0) & (b > 0) & a.notna() & b.notna()
        if int(m.sum()) > 10:
            rho = float(pd.Series(np.log(a[m]).values).corr(pd.Series(np.log(b[m]).values), method='spearman'))
            out.append(f'the natural ratio is anti-coupled to the size of the supervised gradient (Spearman {rho:.3f} '
                       f'between log ||g_s|| and log r over the sampled steps of REF), a coupling the fixed ratio '
                       'removes')
    return '; '.join(out) + '.'


VOID_LR = 1e-4   # below this native learning rate one virtual step is numerically void


def rerun_spread():
    """Final-EMA spread between same-seed, same-lambda_u reruns in the U-gain
    study (completed plain lambda_u arms), computed from its results table."""
    try:
        d = pd.read_csv(HIST_ARMS_CSV)
    except (OSError, ValueError):
        return None
    c = d[(d['status'] == 'COMPLETED') & d['block'].isin(['ref', 'dose']) & d['lambda_u'].notna()]
    out = []
    for (sd, l), x in c.groupby(['seed', 'lambda_u']):
        if len(x) > 1:
            out.append(dict(seed=int(sd), lambda_u=float(l), n=int(len(x)), hi=float(x['final_ema'].max()),
                            lo=float(x['final_ema'].min()),
                            spread=float(x['final_ema'].max() - x['final_ema'].min())))
    return out or None


def void_checkpoints(steps):
    """Checkpoints whose native learning rate makes one virtual step numerically
    void: {ckpt: dict(lr=..., rel=...)} with the relative parameter change."""
    out = {}
    if steps is None or not len(steps) or 'lr' not in steps:
        return out
    for ck, d in steps.groupby('ckpt'):
        lr = pd.to_numeric(d['lr'], errors='coerce').mean()
        if okval(lr) and lr < VOID_LR:
            dv = pd.to_numeric(d['d_loss_v'], errors='coerce').dropna().abs()
            out[ck] = dict(lr=float(lr), rel=float(pd.to_numeric(d['upd_rel_norm'], errors='coerce').mean())
                           if 'upd_rel_norm' in d else None,
                           abs_dloss=float(dv.mean()) if len(dv) else None)
    return out


def probe_layer_cos(lay):
    """Per network part (natural gradient, G1 rows): cosine of the part's
    supervised / U / orthogonal gradient with the part's validation gradient,
    averaged over the fixed batches, and the part's share of ||g_u||^2 and of
    ||g_v||^2. Shares of a signed inner product are not used: parts cancel."""
    if lay is None or not len(lay):
        return None
    d = lay[lay['candidate'] == 'G1']
    if not len(d):
        return None
    rows = []
    for ck, g in d.groupby('ckpt'):
        tot_u2 = (g['norm_u'] ** 2).sum()
        tot_v2 = (g['norm_v'] ** 2).sum()
        for part, x in g.groupby('group'):
            rows.append(dict(
                ckpt=ck, epoch=int(x['epoch'].iloc[0]), part=part, n_batches=int(len(x)),
                cos_s_v=float((x['dot_s_v'] / (x['norm_s'] * x['norm_v'])).mean()),
                cos_u_v=float((x['dot_u_v'] / (x['norm_u'] * x['norm_v'])).mean()),
                cos_perp_v=float((x['dot_perp_v'] / (x['norm_perp_k'] * x['norm_v'])).mean()),
                share_u2=float((x['norm_u'] ** 2).sum() / tot_u2) if tot_u2 > 0 else float('nan'),
                share_v2=float((x['norm_v'] ** 2).sum() / tot_v2) if tot_v2 > 0 else float('nan'),
                norm_v=float(x['norm_v'].mean())))
    return pd.DataFrame(rows)


SIGN_COLS = (('g_s (supervised)', 'G1', 'cos_s_v'), ('g_u (natural)', 'G1', 'cos_u_v'),
             ('g_perp (orthogonal part)', 'G1', 'cos_perp_v'), ('random orthogonal (G4)', 'G4', 'cos_h_v'),
             ('total, natural (G1)', 'G1', 'cos_total_v'), ('total, supervised only (G0)', 'G0', 'cos_total_v'),
             ('total, natural orthogonal (G3)', 'G3', 'cos_total_v'), ('total, random orthogonal (G4)', 'G4', 'cos_total_v'))


def probe_signs(steps):
    """Per checkpoint: in how many of the fixed batches each gradient is aligned
    with the validation gradient (cos > 0), and the mean cosine. A count is more
    robust than a mean when the between-batch spread is large."""
    if steps is None or not len(steps):
        return None
    rows = []
    for ck, d in steps.groupby('ckpt'):
        row = dict(ckpt=ck, epoch=int(d['epoch'].iloc[0]))
        for name, cand, col in SIGN_COLS:
            x = pd.to_numeric(d[d['candidate'] == cand][col], errors='coerce').dropna()
            row[name] = f'{int((x > 0).sum())} of {len(x)}'
            row[name + ', mean cosine'] = float(x.mean()) if len(x) else float('nan')
        rows.append(row)
    out = pd.DataFrame(rows)
    return out.sort_values('epoch').reset_index(drop=True)


U7_REGIONS = ('boundary', 'interior', 'background')


def quality_shares(pr, lad=None):
    """U7-Q decomposition of the natural U gradient on the fixed validation patches, in
    shares that are defined per patch (one row per checkpoint). Splits: region =
    boundary / interior / background selected voxels (exclusive, they cover the selected
    voxels); part = correct / incorrect selected voxels. For a part k of a split:
      vox_k    share of the selected voxels (regions only; sums to 1 over the split)
      loss_k   share of the natural loss carried by k (mean over patches; sums to 1)
      e_k      mean over patches of ||g_k||^2 / sum_j ||g_j||^2 (sums to 1)
      em_k     the same, median over patches (does not sum to 1)
      cos_k    cos(g_k, g_oracle), mean over patches
      wrong_k  share of incorrect selected voxels inside k
      over_nat_<split>  summed over patches and parts ||g_k||^2 divided by the summed
               ||g_natural||^2; differs from 1 by the cross terms between the parts."""
    if pr is None or not len(pr):
        return None
    pr = pr.assign(ep=pr['epoch'].astype(int))
    nat2 = None
    if lad is not None and len(lad):
        n = lad[lad['target'] == 'natural']
        nat2 = n.assign(n2=n['norm'] ** 2).groupby('ckpt')['n2'].sum()
    rows = []
    for ck, d in pr.groupby('ckpt', sort=False):
        row = dict(ckpt=ck, epoch=int(d['ep'].iloc[0]))
        for split, parts in (('region', U7_REGIONS), ('part', ('correct', 'incorrect'))):
            x = d[d['part'].isin(parts)]
            if not len(x):
                continue
            n2 = x['norm'] ** 2
            share_e = n2 / n2.groupby(x['crop']).transform('sum')
            loss = x['loss']
            share_l = loss / loss.groupby(x['crop']).transform('sum')
            row[f'{split}_patches'] = int(x['crop'].nunique())
            for k in parts:
                m = x['part'] == k
                if not m.any():
                    continue
                row[f'e_{k}'] = float(share_e[m].mean())
                row[f'em_{k}'] = float(share_e[m].median())
                row[f'loss_{k}'] = float(share_l[m].mean())
                row[f'cos_{k}'] = float(x.loc[m, 'cos_oracle'].mean())
                row[f'wrong_{k}'] = float(1 - x.loc[m, 'frac_correct'].mean())
                if split == 'region':
                    row[f'vox_{k}'] = float(x.loc[m, 'frac_of_selected'].mean())
            if nat2 is not None and ck in nat2.index and float(nat2[ck]) > 0:
                row[f'over_nat_{split}'] = float(n2.sum() / float(nat2[ck]))
        rows.append(row)
    return pd.DataFrame(rows)


def paired_probe(steps):
    """Same-state, same-batch paired differences of every candidate against the
    natural gradient (G1) of the offline probe: the between-batch spread is
    large, so the paired difference is the stable quantity. The one-step loss
    difference is left empty where the virtual step is numerically void."""
    if steps is None or not len(steps):
        return None
    void = void_checkpoints(steps)
    rows = []
    for ck, d in steps.groupby('ckpt'):
        base = d[d['candidate'] == 'G1'].set_index('batch')
        for cand, x in d.groupby('candidate'):
            if cand == 'G1':
                continue
            x = x.set_index('batch')
            common = base.index.intersection(x.index)
            if not len(common):
                continue
            dc = x.loc[common, 'cos_total_v'] - base.loc[common, 'cos_total_v']
            row = dict(ckpt=ck, epoch=int(base['epoch'].iloc[0]), candidate=cand, n_batches=int(len(common)),
                       cos_mean=float(x.loc[common, 'cos_total_v'].mean()),
                       cos_nat_mean=float(base.loc[common, 'cos_total_v'].mean()),
                       d_cos_mean=float(dc.mean()), d_cos_min=float(dc.min()), d_cos_max=float(dc.max()),
                       n_lower=int((dc < 0).sum()), n_identical=int((dc.abs() < 1e-9).sum()),
                       n_intervened=(int(pd.to_numeric(x.loc[common, 'intervened'], errors='coerce')
                                         .fillna(0).sum()) if 'intervened' in x else 0),
                       step_void=bool(ck in void))
            if ck not in void and x['d_loss_v'].notna().any():
                dl = x.loc[common, 'd_loss_v'] - base.loc[common, 'd_loss_v']
                row.update(d_dloss_v_mean=float(dl.mean()), n_lower_val_loss=int((dl < 0).sum()),
                           n_identical_val_loss=int((dl.abs() < 1e-9).sum()))
            rows.append(row)
    return pd.DataFrame(rows)


def paired_text(pp, ck, cand):
    """One evidence item: 'middle (epoch 34): G4 against the natural gradient on the same 10 batches: alignment of
    the total gradient with g_v 0.202 lower on average (range ...; lower in 10 of 10); validation-crop loss after
    one virtual step 0.0005 higher than natural on average (lower in 2 of 10)'."""
    if pp is None or not len(pp):
        return None
    x = pp[(pp['ckpt'] == ck) & (pp['candidate'] == cand)]
    if not len(x):
        return None
    x = x.iloc[0]
    n, lo = int(x['n_batches']), int(x['n_lower'])
    head = f'{ck} (epoch {int(x["epoch"])}): {cand}'
    big = max(abs(x['d_cos_min']), abs(x['d_cos_max']))
    if big < 1e-3:
        t = (f'{head} is practically identical to the natural gradient on these {n} fixed batches (mean paired '
             f'difference {x["d_cos_mean"]:+.1e}, largest per-batch difference {big:.1e} in the alignment with g_v)')
        if cand in ('G5', 'G5nr') and int(x.get('n_intervened') or 0):
            t += f'; it intervened in {int(x["n_intervened"])} of them'
        return t + '.'
    mean = (f'{abs(x["d_cos_mean"]):.3f}' if abs(x['d_cos_mean']) >= 5e-4 else f'{abs(x["d_cos_mean"]):.1e}')
    t = (f'{head} against the natural gradient on the same {n} batches: alignment of the total gradient with g_v '
         f'{mean} {"lower" if x["d_cos_mean"] < 0 else "higher"} on average '
         f'(range {x["d_cos_min"]:+.3f} to {x["d_cos_max"]:+.3f}; lower in {lo} of {n})')
    if okval(x.get('d_dloss_v_mean')):
        dl = x['d_dloss_v_mean']
        t += ((f'; validation-crop loss after one virtual step {abs(dl):.4f} ' if abs(dl) >= 1e-4 else
               f'; validation-crop loss after one virtual step {abs(dl):.1e} ')
              + f'{"higher" if dl > 0 else "lower"} than natural on average (lower in '
              f'{int(x["n_lower_val_loss"])} of {n})')
    return t


def read_events():
    p = os.path.join(A.OUT_DIR, 'v2_state', 'events.jsonl')
    out = []
    try:
        for line in open(p):
            try:
                out.append(json.loads(line))
            except ValueError:
                pass
    except OSError:
        pass
    return out


def fmt(x, pct=True, nd=2):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return 'n/a'
    return f'{100 * x:.{nd}f}' if pct else f'{x:.{nd}f}'


def dlt(x):
    """Signed difference in Dice points with its sign."""
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return 'n/a'
    return f'{100 * x:+.2f}'


# ---------------------------------------------------------------------------
# tables (one per sheet)
# ---------------------------------------------------------------------------

G_COLS = ('grad_norm_l', 'grad_norm_u', 'grad_ratio_u_l', 'grad_share_u', 'grad_cos_lu',
          'grad_conflict', 'grad_norm_parallel', 'grad_norm_orth', 'grad_norm_u_after',
          'grad_cos_after', 'lambda_eff', 'removed_norm', 'intervened', 'adam_cos_lu',
          'hard_grad_norm', 'cos_u_hard', 'norm_ratio_u_hard', 'soft_max_prob', 'feat_sim')
U_COLS = ('upd_rel_norm', 'upd_cos_s', 'upd_cos_u', 'upd_cos_u_app', 'upd_cos_total',
          'upd_norm_encoder', 'upd_norm_bottleneck', 'upd_norm_decoder', 'upd_norm_head')
C_COLS = ('coverage_actual', 'region_frac_of_valid', 'changed_rate', 'fg_changed_rate',
          'bg_changed_rate')
P_COLS = ('conf_mean', 'conf_fg', 'conf_bg', 'conf_sel', 'ent_mean', 'sel_rate', 'sel_rate_fg',
          'sel_rate_bg')


def gradient_summary(r, lo, hi):
    """Whole-training (sampled rows, every 100 iterations) and per-epoch means."""
    out = {f'{c}_steps': phase_mean(r['grad'], c, lo, hi) for c in G_COLS}
    out.update(phase_cols(r['grad_epoch'], list(G_COLS), lo, hi))
    if r['grad'] is not None and 'grad_cos_lu' in r['grad']:
        out['n_grad_rows'] = int(len(r['grad'].dropna(subset=['grad_cos_lu'])))
    return out


def update_summary(r, lo, hi):
    out = phase_cols(r['upd_epoch'], U_COLS, lo, hi)
    if r['upd_epoch'] is not None:
        d = r['upd_epoch'][(r['upd_epoch']['epoch'] >= lo) & (r['upd_epoch']['epoch'] <= hi)]
        out['n_upd_steps'] = int(pd.to_numeric(d.get('n_upd_steps'), errors='coerce').sum()) if len(d) else 0
        for fb in ('fb_no_u', 'fb_no_s', 'fb_no_perp', 'fb_nonfinite', 'fb_zero_noise'):
            if fb in r['upd_epoch']:
                out[fb] = float(pd.to_numeric(d[fb], errors='coerce').sum()) if len(d) else 0.0
    return out


def base_row(arm, r, data):
    fv = final_values(arm, r)
    spec = (r['config'].get('u_term_spec') or {})
    ref = data['runs'].get('REF', {}).get('ema', {})
    row = dict(ID=arm.id, group=arm.group, intervention=arm.intervention, hypothesis=arm.hypothesis,
               question=arm.question, seed=A.SEED, lambda_u=1.0, dataset='FLARE10',
               backbone='unet_3D_wtcls', init_checkpoint=arm.init, status=r['state'],
               summary_status=r['summary'].get('status'),
               end_epoch=fv['end_epoch'], last_epoch=fv['last_epoch'],
               final_ema=fv['final_ema'], final_student=fv['final_student'],
               best_ema=fv.get('best_ema'), best_ema_epoch=fv.get('best_ema_epoch'),
               train_ema=fv.get('train_ema'), gap=fv.get('gap'),
               optimizer_steps=r['summary'].get('final_iter'),
               epochs_run=r['summary'].get('final_epoch'),
               wall_time_sec=r['summary'].get('wall_time_sec'),
               gpu_hours=((r['summary'].get('wall_time_sec') or 0) / 3600.0) or None,
               peak_gpu_mem_gb=r['summary'].get('peak_gpu_mem_gb'),
               grad_mode=(spec.get('v2') or {}).get('grad_mode'),
               corrupt=(spec.get('v2') or {}).get('corrupt'),
               lr_const=(spec.get('v2') or {}).get('lr_const'))
    same = ref.get(fv['end_epoch']) if ref else None
    row['delta_vs_ref_same_epoch'] = (fv['final_ema'] - same
                                      if fv['final_ema'] is not None and same is not None else None)
    row['delta_vs_ref'] = row['delta_vs_ref_same_epoch']       # U6-T: at the end of the window, same epoch
    row.update(gradient_summary(r, 0, 74))
    row.update(update_summary(r, 0, 74))
    return row


def table_overview(data):
    rows = []
    for aid in TRAIN_IDS:
        rows.append(base_row(data['arms'][aid], data['runs'][aid], data))
    ref = data['runs']['REF']['ema']
    for hid, h in data['hist'].items():
        fv = final_values(data['arms']['REF'], h)       # same 75-epoch horizon
        rows.append(dict(ID=hid, group='HIST', intervention=f'historical FixMatch lambda_u = 1.0 ({h["exp"]})',
                         hypothesis='fluctuation reference', question='same seed, same setting',
                         seed=A.SEED, lambda_u=1.0, dataset='FLARE10', backbone='unet_3D_wtcls',
                         init_checkpoint='none', status=h['summary'].get('status'),
                         summary_status=h['summary'].get('status'), end_epoch=74,
                         last_epoch=fv['last_epoch'], final_ema=fv['final_ema'],
                         final_student=fv['final_student'], best_ema=fv.get('best_ema'),
                         best_ema_epoch=fv.get('best_ema_epoch'), train_ema=fv.get('train_ema'),
                         gap=fv.get('gap'), optimizer_steps=h['summary'].get('final_iter'),
                         epochs_run=h['summary'].get('final_epoch'),
                         wall_time_sec=h['summary'].get('wall_time_sec'),
                         gpu_hours=((h['summary'].get('wall_time_sec') or 0) / 3600.0) or None,
                         delta_vs_ref=(fv['final_ema'] - ref.get(74)) if ref.get(74) is not None else None,
                         delta_vs_ref_same_epoch=(fv['final_ema'] - ref.get(74)) if ref.get(74) is not None else None))
    df = pd.DataFrame(rows)
    return df


TASK_SHEET_DOSE = ((0.0, 78.6), (0.03, 80.6), (0.1, 81.8), (0.3, 83.7), (0.5, 84.2), (1.0, 84.9),
                   (2.0, 84.3), (4.0, 83.0), (8.0, 81.3))   # table of the task document, section 2.1


def table_historical(data):
    """U-gain study as background only (its plain FixMatch arms: block 'ref',
    including the same-seed replicates). Nothing here was re-run in V2."""
    rows = []
    ha = data.get('hist_arms')
    if ha is not None:
        plain = ha[(ha['status'].astype(str).str.upper() == 'COMPLETED') & (ha['block'] == 'ref')
                   & (~ha['diagnostic_only'].astype(bool))]
        for lam, d in plain.groupby('lambda_u'):
            s = d[d['seed'] == A.SEED]
            runs = ', '.join(f'{v["variant"]} {100 * v["final_ema"]:.2f}' for _, v in s.iterrows())
            rows.append(dict(lambda_u=float(lam), n_runs=int(len(d)), n_seeds=int(d['seed'].nunique()),
                             final_ema_mean=float(d['final_ema'].mean()),
                             final_ema_min=float(d['final_ema'].min()),
                             final_ema_max=float(d['final_ema'].max()),
                             final_ema_seed2026=float(s['final_ema'].mean()) if len(s) else float('nan'),
                             runs_seed2026=runs,
                             source='U-gain study (TM_Mechanism_V2/results_summary/u_gain_arms.csv), '
                                    'plain FixMatch arms, multi-seed aggregate: background only'))
    for lam, v in TASK_SHEET_DOSE:
        rows.append(dict(lambda_u=lam, n_runs='task sheet', n_seeds='multi', final_ema_mean=v / 100.0,
                         final_ema_min=float('nan'), final_ema_max=float('nan'),
                         final_ema_seed2026=float('nan'), runs_seed2026='',
                         source='historical table of the task document (section 2.1); not re-run in V2'))
    ref_runs = {f'HIST-{i + 1}': h for i, h in enumerate(data['hist'].values())}
    vals = [final_values(data['arms']['REF'], h)['final_ema'] for h in ref_runs.values()]
    vals.append(data['runs']['REF']['ema'].get(74))
    vals = [v for v in vals if v is not None]
    for k, h in ref_runs.items():
        f = final_values(data['arms']['REF'], h)
        rows.append(dict(lambda_u=1.0, n_runs=1, n_seeds=1, final_ema_mean=f['final_ema'],
                         final_ema_min=float('nan'), final_ema_max=float('nan'),
                         final_ema_seed2026=f['final_ema'], runs_seed2026=h['exp'],
                         source=f'{k}: {h["exp"]} (seed 2026), final EMA at epoch 74, curve of this run '
                                'is the fluctuation reference of V2'))
    if vals:
        rows.append(dict(lambda_u=1.0, n_runs=len(vals), n_seeds=1, final_ema_mean=float(np.mean(vals)),
                         final_ema_min=float(np.min(vals)), final_ema_max=float(np.max(vals)),
                         final_ema_seed2026=float('nan'), runs_seed2026='',
                         source=f'spread of the {len(vals)} lambda_u = 1.0 runs of seed 2026 that are finished '
                                f'({len(vals) - (1 if okval(data["runs"]["REF"]["ema"].get(74)) else 0)} historical'
                                f'{", REF" if okval(data["runs"]["REF"]["ema"].get(74)) else ""}): max difference '
                                f'{100 * (max(vals) - min(vals)):.2f} Dice points'))
    return pd.DataFrame(rows)


def table_registry(data):
    import yaml
    p = A.REGISTRY
    doc = yaml.safe_load(open(p)) if os.path.exists(p) else {'experiments': []}
    rows = []
    for e in doc.get('experiments', []):
        row = {k: e.get(k) for k in ('ID', 'group', 'kind', 'priority', 'research_question', 'hypothesis',
                                     'intervention', 'independent_variables', 'dependent_variables',
                                     'shared_reference', 'seed', 'initial_checkpoint', 'budget',
                                     'primary_comparison', 'confounders', 'notes')}
        row['controlled_variables'] = '; '.join(f'{k}={v}' for k, v in (doc.get('fixed_setting') or {}).items())
        st = data['runs'].get(e['ID'], {}).get('state') if e['ID'] in data['runs'] else None
        row['status'] = st or ('available' if e['ID'] in data['offline'] or
                               (e['ID'] == 'PROBE' and 'probe_summary' in data['offline']) or
                               (e['ID'] == 'Q' and 'quality_checkpoints' in data['offline']) or
                               (e['ID'] == 'REP' and 'representation' in data['offline']) or
                               (e['ID'] == 'SCALE' and 'adam_scale' in data['offline']) or
                               (e['ID'] == 'EPS' and data.get('adam_eps') is not None and len(data['adam_eps']))
                               else 'pending')
        row['command'] = e.get('command')
        rows.append(row)
    return pd.DataFrame(rows)


def table_u4(data):
    rows = []
    for aid in ('REF', 'U4-A', 'U4-B', 'U4-C', 'U4-D'):
        r = data['runs'][aid]
        row = base_row(data['arms'][aid], r, data)
        keep = ('ID', 'status', 'final_ema', 'final_student', 'best_ema', 'train_ema', 'gap',
                'delta_vs_ref', 'grad_norm_u', 'cos_u_hard', 'norm_ratio_u_hard', 'hard_grad_norm',
                'soft_max_prob', 'soft_kl_hard', 'feat_sim', 'feat_var')
        row = {k: row.get(k) for k in keep}
        if r['corr'] is not None:
            for lo, hi, name in ((0, 24, 'early'), (25, 49, 'middle'), (50, 74, 'late')):
                row.update({f'{c}_{name}': phase_mean(r['corr'], c, lo, hi) for c in C_COLS})
        if r['targets'] is not None:
            t = r['targets']
            row['n_changed_total'] = float(pd.to_numeric(t.get('n_changed'), errors='coerce').sum())
            row['n_selected_total'] = float(pd.to_numeric(t.get('n_selected'), errors='coerce').sum())
            row['changed_frac_training'] = (row['n_changed_total'] / row['n_selected_total']
                                            if row.get('n_selected_total') else float('nan'))
            for k in ('n_comp_before', 'n_comp_after', 'n_fg_boundary_before', 'n_fg_boundary_after'):
                if k in t:
                    row[k] = float(pd.to_numeric(t[k], errors='coerce').mean())
        for k in ('soft_max_prob', 'soft_kl_hard'):          # written per epoch by the soft-target path
            row[k] = phase_mean(r['targets'], k, 0, 74)
        for k in ('feat_sim', 'feat_var'):                  # written at the probe steps of the feature path
            row[k] = phase_mean(r['grad'], k, 0, 74)
        for ph, lo, hi in PHASES:
            for c in ('cos_u_hard', 'norm_ratio_u_hard', 'hard_grad_norm', 'grad_norm_u'):
                row[f'{c}_{ph}'] = phase_mean(r['grad'], c, lo, hi)
        rows.append(row)
    return pd.DataFrame(rows)


def table_u5(data):
    rows = []
    for aid in ('REF', 'G2', 'G3', 'G4', 'G5', 'G6'):
        r = data['runs'][aid]
        row = base_row(data['arms'][aid], r, data)
        for ph, lo, hi in PHASES:
            row.update({f'{k}_{ph}': v for k, v in gradient_summary(r, lo, hi).items()})
        if r['upd'] is not None:
            for c in ('g4_tensor_err_mean', 'g4_tensor_err_max', 'g4_block_err_encoder',
                      'g4_block_err_bottleneck', 'g4_block_err_decoder', 'g4_block_err_head'):
                if c in r['upd']:
                    row[c] = float(pd.to_numeric(r['upd'][c], errors='coerce').mean())
        rows.append(row)
    return pd.DataFrame(rows)


def table_u6(data):
    rows = []
    ref = data['runs']['REF']['ema']
    D_ = {}
    for tid in ('T1', 'T2', 'T3', 'T4', 'T5', 'T6'):
        arm, r = data['arms'][tid], data['runs'][tid]
        row = base_row(arm, r, data)
        ep = int(os.path.basename(arm.argv[arm.argv.index('--init_checkpoint') + 1])
                 .replace('fork_ep', '').replace('.pth', ''))
        frac = float(arm.argv[arm.argv.index('--lr_restart_frac') + 1])
        d = row['final_ema']
        D_[tid] = d
        row.update(fork_epoch=ep, window=f'{ep + 1}-{ep + 10}',
                   lr=('LR-M' if abs(frac - A.LR_M_FRAC) < 1e-3 else 'LR-L'),
                   lr_value=(A.LR_M if abs(frac - A.LR_M_FRAC) < 1e-3 else A.LR_L),
                   u_gradient=('G2 supervised-aligned' if '--grad_mode' in arm.argv else 'G1 natural'),
                   ref_ema_at_end=ref.get(ep + 10),
                   fork_ema=ref.get(ep), delta_vs_fork=(d - ref[ep]) if (d is not None and ep in ref) else None)
        rows.append(row)
    df = pd.DataFrame(rows)
    inter = []
    def pair(a, b, name):
        if D_.get(a) is None or D_.get(b) is None:
            inter.append(dict(quantity=name, value=None, arms=f'{a} - {b}')); return None
        v = D_[a] - D_[b]
        inter.append(dict(quantity=name, value=v, arms=f'{a} - {b}'))
        return v
    e = pair('T1', 'T2', 'delta_early (LR-M)')
    m = pair('T3', 'T4', 'delta_middle (LR-M)')
    l = pair('T5', 'T6', 'delta_LR-L (middle)')
    if e is not None and m is not None:
        inter.append(dict(quantity='I_state = delta_middle - delta_early', value=m - e, arms=''))
    if m is not None and l is not None:
        inter.append(dict(quantity='I_LR = delta_LR-M - delta_LR-L', value=m - l, arms=''))
    data['u6_interactions'] = pd.DataFrame(inter)
    return df


def table_u7(data):
    o = data['offline']
    if 'quality_checkpoints' not in o:
        return pd.DataFrame([dict(note='U7-Q not run yet')])
    q = o['quality_checkpoints'].rename(columns={'dice_teacher': 'dice_organs_present'})
    sh = o.get('quality_shares')
    if sh is not None and len(sh):
        q = q.merge(sh.drop(columns=['epoch']), on='ckpt', how='left')
    return q


def table_grad_global(data):
    rows = []
    for aid in TRAIN_IDS:
        ge = data['runs'][aid]['grad_epoch']
        if ge is None:
            continue
        for _, e in ge.iterrows():
            row = dict(arm=aid)
            for c in ('epoch', 'n_steps', 'degenerate_frac', 'intervened_frac') + G_COLS + tuple(
                    f'gl_{q}_{g}' for g in ('enc1', 'enc2', 'enc3', 'enc4', 'bottleneck', 'dec4', 'dec3',
                                            'dec2', 'dec1', 'head') for q in ('norm_s', 'norm_u', 'cos', 'ushare')):
                if c in ge.columns:
                    row[c] = pd.to_numeric(pd.Series([e[c]]), errors='coerce').iloc[0]
            rows.append(row)
    return pd.DataFrame(rows)


def table_grad_layerwise(data):
    rows = []
    o = data['offline']
    for aid in TRAIN_IDS:
        ge = data['runs'][aid]['grad_epoch']
        if ge is None:
            continue
        groups = ('enc1', 'enc2', 'enc3', 'enc4', 'bottleneck', 'dec4', 'dec3', 'dec2', 'dec1', 'head')
        for _, e in ge.iterrows():
            for g in groups:
                if f'gl_norm_s_{g}' not in ge.columns:
                    continue
                ns, nu = pd.to_numeric(e.get(f'gl_norm_s_{g}'), errors='coerce'), pd.to_numeric(e.get(f'gl_norm_u_{g}'), errors='coerce')
                cos = pd.to_numeric(e.get(f'gl_cos_{g}'), errors='coerce')
                rows.append(dict(arm=aid, epoch=e['epoch'], part=g, norm_s=ns, norm_u=nu,
                                 ratio_k=(nu / ns if ns and pd.notna(ns) and pd.notna(nu) else float('nan')),
                                 cos_k=cos, conflict_k=pd.to_numeric(e.get(f'gl_conflict_{g}'), errors='coerce'),
                                 u_energy_share=pd.to_numeric(e.get(f'gl_ushare_{g}'), errors='coerce'),
                                 norm_parallel_k=(abs(nu * cos) if pd.notna(cos) and pd.notna(nu) else float('nan')),
                                 norm_orth_k=(math.sqrt(max(nu ** 2 - (nu * cos) ** 2, 0.0)) if pd.notna(cos) and pd.notna(nu) else float('nan'))))
    df = pd.DataFrame(rows)
    if 'probe_layerwise_summary' in o:
        df.attrs['probe'] = o['probe_layerwise_summary']
    return df


def table_updates(data):
    rows = []
    for aid in TRAIN_IDS:
        ue = data['runs'][aid]['upd_epoch']
        if ue is None:
            continue
        for _, e in ue.iterrows():
            row = dict(arm=aid, epoch=e['epoch'])
            for c in ('n_steps', 'n_upd_steps') + U_COLS + tuple(
                    f'upd_{q}_{g}' for g in ('enc1', 'enc2', 'enc3', 'enc4', 'bottleneck', 'dec4', 'dec3',
                                             'dec2', 'dec1', 'head') for q in ('norm', 'rel')) + tuple(
                    f'fb_{f}' for f in ('no_u', 'no_s', 'no_perp', 'nonfinite', 'zero_noise')):
                if c in ue.columns:
                    row[c] = pd.to_numeric(e[c], errors='coerce')
            rows.append(row)
    return pd.DataFrame(rows)


def table_per_class_full(data):
    """Per-organ Dice at the end of each arm (EMA, validation protocol), one
    row per arm and organ (long form, so that the offline final quality joins)."""
    rows = []
    for aid in TRAIN_IDS:
        r = data['runs'][aid]
        end = end_epoch(data['arms'][aid])
        pc = r['per_class_final'].get(end)
        if pc is None:
            continue
        for c, organ in enumerate(ORGANS, 1):
            rows.append(dict(arm=aid, epoch=end, class_id=c, organ=organ, mean_dice=r['ema'].get(end),
                             dice_ema=pc[c - 1]))
    return pd.DataFrame(rows, columns=['arm', 'epoch', 'class_id', 'organ', 'mean_dice', 'dice_ema'])


def table_curves(data):
    rows = []
    for aid in TRAIN_IDS:
        r = data['runs'][aid]
        for ep in sorted(set(r['ema']) | set(r['student'])):
            rows.append(dict(arm=aid, epoch=ep, ema_dice=r['ema'].get(ep),
                             student_dice=r['student'].get(ep), train_ema_dice=r['train_ema'].get(ep)))
    for hid, h in data['hist'].items():
        for ep in sorted(h['ema']):
            rows.append(dict(arm=hid, epoch=ep, ema_dice=h['ema'].get(ep),
                             student_dice=h['student'].get(ep), train_ema_dice=h['train_ema'].get(ep)))
    return pd.DataFrame(rows)


def table_comparisons(data):
    ref = data['runs']['REF']['ema'].get(74)
    rows = []
    rs = data.get('rerun_spread') or []
    sp = [100 * x['spread'] for x in rs]
    ref_txt = (f'same-seed, same-lambda_u reruns of the U-gain study differ by up to {max(sp):.2f} Dice points '
               f'({len(rs)} pairs, median {float(np.median(sp)):.2f}): empirical reference, not a threshold'
               if sp else f'same-seed rerun reference {100 * EPS:.1f} Dice points: empirical, not a threshold')
    def add(name, a, b, note, value=None):
        if value is None:
            va = data['runs'][a]['ema'].get(74) if a in data['runs'] else data['hist'][a]['ema'].get(74)
            vb = data['runs'][b]['ema'].get(74) if b in data['runs'] else data['hist'][b]['ema'].get(74)
            value = va - vb if (va is not None and vb is not None) else None
        band = ('within' if value is not None and abs(value) <= EPS else
                'beyond') if value is not None else 'n/a'
        rows.append(dict(comparison=name, arms=f'{a} - {b}' if not note else note, delta_dice=value,
                         delta_dice_points=100 * value if value is not None else None,
                         noise_reference=ref_txt + '; seed-2026 lambda_u=1.0 runs: Historical_Reference',
                         within_rerun_reference=band))
    for aid in ('G2', 'G3', 'G4', 'G5', 'G6', 'U4-A', 'U4-B', 'U4-C', 'U4-D'):
        add(f'{aid} vs REF', aid, 'REF', '')
    add('G4 vs G3 (random vs natural orthogonal)', 'G4', 'G3', '')
    add('G3 vs G2 (orthogonal vs aligned)', 'G3', 'G2', '')
    for hid in data['hist']:
        add(f'{hid} vs REF (same seed, same setting)', hid, 'REF', '')
    add('HIST-r1 vs HIST-r2 (noise reference)', 'HIST-r1', 'HIST-r2', '')
    add('U4-B vs U4-A (same region and histogram)', 'U4-B', 'U4-A', '')
    for tid in ('T1', 'T2', 'T3', 'T4', 'T5', 'T6'):
        arm = data['arms'][tid]
        ep = int(os.path.basename(arm.argv[arm.argv.index('--init_checkpoint') + 1])
                 .replace('fork_ep', '').replace('.pth', '')) + 10
        d = data['runs'][tid]['ema'].get(ep)
        same = data['runs']['REF']['ema'].get(ep)
        rows.append(dict(comparison=f'{tid} vs REF at epoch {ep} (window end)', arms=f'{tid} - REF@{ep}',
                         delta_dice=(d - same) if (d is not None and same is not None) else None,
                         delta_dice_points=100 * (d - same) if (d is not None and same is not None) else None,
                         noise_reference='short window at a constant LR; no replicate; read with the '
                                         'paired arm', within_rerun_reference='n/a'))
    if 'u6_interactions' in data:
        for _, x in data['u6_interactions'].iterrows():
            rows.append(dict(comparison=x['quantity'], arms=x['arms'], delta_dice=x['value'],
                             delta_dice_points=100 * x['value'] if x['value'] is not None else None,
                             noise_reference='paired branches of one checkpoint', within_rerun_reference='n/a'))
    return pd.DataFrame(rows)


def table_compute(data):
    rows = []
    for aid in TRAIN_IDS:
        r_ = data['runs'][aid]
        s = r_['summary'] or {}
        wall = s.get('wall_time_sec')
        et = r_.get('epoch_time')
        it = s.get('final_iter')
        resumed = (aid == 'REF')          # the one run of the matrix that was interrupted and resumed
        hours = (et['hours'] if et else (wall / 3600.0 if wall else None))
        rows.append(dict(arm=aid, status=r_['state'], optimizer_steps=it, epochs=s.get('final_epoch'),
                         epochs_in_log=(et or {}).get('epochs'), wall_time_sec=wall, gpu_hours=hours,
                         time_source=('sum of epoch durations in the run log' if et else
                                      ('summary wall time' if wall else 'none')),
                         sec_per_iter_incl_validation=((hours * 3600.0 / (500 * et['epochs'])) if et else
                                       ((wall / it) if (wall and it) else None)),
                         peak_gpu_mem_gb=s.get('peak_gpu_mem_gb'),
                         budget_epochs=(10 if aid.startswith('T') else 75),
                         note=('resumed at epoch 48 from its own latest.pth; the summary wall time covers '
                               'epochs 48-74 only, the log sum covers all 75 epochs' if resumed else
                               ('running; compute up to its last finished epoch' if r_['state'] != 'done'
                                and et else ''))))
    for name, meta in (('probe', data['offline'].get('probe_meta')),
                       ('U7-Q', data['offline'].get('quality_meta')),
                       ('final-arm quality', data['offline'].get('final_quality_meta')),
                       ('representation', data['offline'].get('representation_meta')),
                       ('Adam scale check', data['offline'].get('adam_scale_meta'))):
        if meta:
            rows.append(dict(arm=f'offline: {name}', status='done', wall_time_sec=meta.get('seconds'),
                             gpu_hours=(meta.get('seconds') or 0) / 3600.0, peak_gpu_mem_gb=meta.get('peak_gb'),
                             time_source='timer of the script', budget_epochs=0))
    if data.get('adam_eps') is not None and len(data['adam_eps']):
        rows.append(dict(arm='offline: epsilon table (CPU only)', status='done', time_source='not timed (CPU)',
                         budget_epochs=0, note='CPU read of the saved optimiser states; no GPU time'))
    # real compute without a result: the throwaway smoke runs and the stopped offline pass
    import glob as _glob
    import re as _re
    secs = []
    for q in _glob.glob(os.path.join(D.SMOKE_ROOT, '**', 'experiment_summary.json'), recursive=True):
        try:
            secs.append(float((_json(q) or {}).get('wall_time_sec') or 0.0))
        except (TypeError, ValueError):
            pass
    if secs:
        rows.append(dict(arm='no result: smoke runs (12 iterations each, throwaway root)', status='done',
                         wall_time_sec=sum(secs), gpu_hours=sum(secs) / 3600.0,
                         time_source='sum of the wall times in the smoke summaries', budget_epochs=0,
                         note=f'{len(secs)} smoke runs, superseded ones included'))
    q1 = os.path.join(OUT, 'logs', 'quality_pass1.log')
    if os.path.isfile(q1):
        m_ = _re.findall(r'\((\d+) s\)', open(q1, errors='replace').read())
        if m_:
            sec = float(m_[-1])
            rows.append(dict(arm='no result: U7-Q pass 1 (outdated script, stopped on purpose)',
                             status='stopped', wall_time_sec=sec, gpu_hours=sec / 3600.0,
                             time_source='timer of its log at the last finished checkpoint', budget_epochs=0,
                             note='ran next to G2 on GPU 1; wrote no output; superseded by the full pass on GPU 0'))
    olog = os.path.join(OUT, 'logs', 'offline_gpu0.log')
    if os.path.isfile(olog):
        txt = open(olog, errors='replace').read()
        m1 = _re.search(r'\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)\] 3/4 final quality of REF', txt)
        m2 = _re.search(r'\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)\] final quality rc=', txt)
        if m1 and m2:
            import datetime as _dt
            sec = (_dt.datetime.strptime(m2.group(1), '%Y-%m-%d %H:%M:%S')
                   - _dt.datetime.strptime(m1.group(1), '%Y-%m-%d %H:%M:%S')).total_seconds()
            rows.append(dict(arm='no result: final-quality pass of REF that crashed (HD95 pooling bug)',
                             status='crashed', wall_time_sec=sec, gpu_hours=sec / 3600.0,
                             time_source='timestamps of the orchestrator log', budget_epochs=0,
                             note='whole-volume pass finished, the script stopped before writing; the run was '
                                  'repeated twice (both passes are counted in the offline timers)'))

    def _waste(r):
        return str(r.get('arm', '')).startswith('no result:')
    total = sum(r['gpu_hours'] for r in rows if r.get('gpu_hours') and not _waste(r))
    waste = sum(r['gpu_hours'] for r in rows if r.get('gpu_hours') and _waste(r))
    rows.append(dict(arm='TOTAL (training runs by the sum of their epoch durations; offline passes by their '
                         'timers)', gpu_hours=total))
    rows.append(dict(arm='of which no result (smoke runs, stopped pass)', gpu_hours=waste))
    return pd.DataFrame(rows)


FAILURES = [  # facts of this session; nothing here is a result
    dict(when='2026-12-09 17:49', what='U7-Q pass 1 (outdated script) stopped on purpose after 2 of 4 checkpoints',
         why='It ran on GPU 1 next to the training arm G2 and could have competed with it for GPU memory; the '
             'script had since been extended (region decomposition of the gradient).',
         effect='No output was written. Superseded by the full pass on GPU 0, whose whole-volume numbers at '
                'epochs 10 and 34 are identical to those of pass 1 to four decimals.',
         lost='about 16 GPU-minutes'),
    dict(when='2026-12-09 19:12', what='Smoke runs of U4-C, U4-D and T1-T6 predate the last training-code fix '
         '(16:49 UTC)',
         why='Their smoke directories carry an older entry hash (found by comparing hashes while auditing; none of '
             'these arms had started). G2 and G3 were launched with the final code, as their snapshots record.',
         effect='None on any real run. A new smoke with the final code runs on GPU 0 before its worker restarts.',
         lost='nothing'),
    dict(when='2026-12-09 16:20', what='Reference run interrupted in epoch 48 (251 iterations after the '
         'epoch-47 checkpoint)',
         why='The V1 dispatchers were stopped with SIGTERM; closing their tmux sessions sent SIGHUP '
             'to the process group and the training (GPU 1) stopped with them. latest.pth of epoch 47 '
             '(optimizer + RNG states) was intact.',
         effect='Resumed at 16:56 UTC from epoch 48 (end-of-epoch checkpoint: student, EMA teacher, '
                'AdamW moments and RNG states). Update diagnostics cover epochs 48-74 only; earlier epochs '
                'are rebuilt offline at the full checkpoints 10 / 34 / 52.',
         lost='251 iterations of epoch 48 of the reference, 16:17:26 to 16:19:38 UTC (about 2 GPU-minutes)'),
    dict(when='2026-12-09 16:20', what='V1 donors of seeds 1026 and 1024 stopped in epoch 48 '
         '(iterations 24301 and 24351; their latest.pth holds epoch 47)',
         why='Same SIGHUP; not resumed because Research Task V2 is single-seed (2026).',
         effect='None for V2. Their directories are kept and resumable.', lost='none'),
    dict(when='2026-12-09 16:39', what='Smoke of every arm failed at start (rc=1) for 16 arms',
         why='A parser bug introduced minutes earlier (M.V2_CORRUPTIONS instead of the local constant) '
             'in train_u_mech.py; found by the smoke, fixed at 16:40. No training run was affected.',
         effect='none', lost='about one minute'),
    dict(when='2026-12-09 16:41', what='Smoke of G6 failed (rc=1)',
         why='The V2 harness did not pass r_ref to the composition (missing r_target override); '
             'fixed at 16:49 and covered by a unit test.', effect='none', lost='nothing'),
    dict(when='2026-12-09 16:53', what='Re-smoke of U4-B failed with CUDA out of memory',
         why='My own mistake: an equivalence-check run was started with --device cuda:0 next to the '
             'smoke on the same GPU. Redone on separate GPUs; U4-B smoke passed (rc=0).',
         effect='none', lost='nothing'),
    dict(when='2026-12-09 16:41', what='Three diagnostic bugs found by the smoke and fixed before training',
         why='(1) V1 bug: the norm of the natural hard-CE reference gradient used the wrong reduction '
             'component, so its cosine with the arm gradient could exceed 1; (2) the encoder / decoder '
             'block sums of the update diagnostics used part names that do not exist (0 was written); '
             '(3) the V2 mode name random_orthogonal shadowed a V1 composition of the same name '
             '(V2 modes now carry the v2_ prefix). None affects the training path.',
         effect='none on training; all three are covered by unit tests', lost='nothing'),
    dict(when='2026-12-09 19:54-20:07', what='Final-quality step of the offline orchestrator (REF) crashed after '
         'its whole-volume pass',
         why='A pooling bug in the arms mode of the new offline script (HD95 surfaces are collected per class as '
             'lists and were read with a tensor attribute); the script stopped with an exception and wrote no '
             'output. Fixed and checked on two validation cases.',
         effect='No number was produced, so none was used. Re-run for REF on GPU 0 next to the G4 training run '
                'under a memory cap.', lost='about 13 GPU-minutes'),
    dict(when='2026-12-09 20:07', what='The orchestrator logged "final quality rc=0" although the step had crashed',
         why='The return code was printed inside the same echo as a $(date) substitution, which resets $? to 0. '
             'The outputs were checked by reading them, not by the log line. The script now reads the return code '
             'into a variable before logging and exits non-zero when a step fails.',
         effect='none on results', lost='nothing'),
    dict(when='2026-12-09 20:07', what='First representation pass of REF wrote NaN for every pooled quantity',
         why='Per-crop averages with a crop that contained a single organ (an undefined between-class distance), '
             'computed with the student weights and full upsampled feature maps.',
         effect='Rewritten (EMA weights, statistics pooled over the crops, features sampled by grid_sample) and '
                're-run at 20:33 UTC (4 seconds of GPU time).', lost='about one GPU-minute'),
    dict(when='2026-12-09 20:07-20:30', what='GPU 0 stayed idle for 23 minutes after the offline passes',
         why='The dispatcher refused to restart its worker because my own verification job (both inference paths '
             'on the REF weights) was still on GPU 0; I started the worker by hand when it had finished.',
         effect='G4 started at 20:30:20 UTC instead of about 20:08; the queue is delayed by about 23 minutes.',
         lost='about 23 GPU-minutes of queue time'),
    dict(when='2026-12-09 20:12', what='The smoke checker printed "SMOKE FAILED" for all eight re-smoked arms '
         '(U4-C, U4-D, T1-T6)',
         why='The checker compared the final status with "completed"; a 12-iteration smoke ends with '
             '"max_iterations=12". Every arm had rc=0 and that status; the outputs were read one by one.',
         effect='none; checker fixed', lost='nothing'),
    dict(when='2026-12-09 20:15-20:30', what='Offline Dice of the final reference 0.8474 against the logged protocol '
         'value 0.8444: checked, not an error',
         why='Two definitions: the offline script averaged only over organs present in the ground truth or the '
             'prediction; the protocol counts an organ absent from both as 0 (three validation cases have an '
             'absent organ). Same weights in one process: protocol 0.844392, mean over organs present 0.847360.',
         effect='REF stays 84.44. The offline Dice is labelled as "organs present" and shown next to the protocol '
                'value.', lost='about 5 GPU-minutes of verification'),
    dict(when='2026-12-09 20:40', what='Final quality of REF stopped with CUDA out of memory on the first volume',
         why='Memory cap of 3 GB: the full-volume score map of the protocol geometry alone needs 2.14 GiB.',
         effect='Re-launched with a 4.5 GB cap next to the G4 training run.', lost='about 3 GPU-minutes'),
    dict(when='2026-12-09 20:35-20:50', what='Four errors in the analysis code, found while auditing the real U7-Q '
         'outputs before any report was delivered',
         why='(1) figure 23 normalised its regional shares over five gradient parts instead of the three regions; '
             '(2) a per-organ loss table printed a share where the raw mass of the correct voxels belonged; '
             '(3) the per-organ quality table took the last row of the file (hist60) instead of the reference '
             'checkpoint with the largest epoch; (4) the offline Dice was labelled like the protocol metric.',
         effect='No training result and no offline number changed; all four are fixed and the figures, tables, the '
                'U7 report, the Q record and the final report are regenerated.', lost='nothing'),
    dict(when='2026-12-10 04:00', what='Latent bug in the dispatcher: its process finder never matched a live '
         'training (it compared the bare script name with the path element of the command line)',
         why='Found while writing the after-arm watcher. It had no effect: no worker was restarted over a live '
             'training, and the status used the process id saved at launch. Fixed (match on the path element).',
         effect='none on any run', lost='nothing'),
    dict(when='2026-12-10 04:01-04:05', what='The after-arm watcher found no usable GPU during its first dry run',
         why='The DataLoader workers carry the same command line as the training and hid its elapsed time '
             '(the newest process was taken for the training). Fixed to keep the oldest process of a GPU; '
             'no offline pass had started.',
         effect='none', lost='nothing'),
    dict(when='2026-12-10 04:09-04:16', what='Three failed starts of the new offline Adam-scale check',
         why='(1) the training batch size did not fit under the 4.5 GB cap next to a training run: batches are '
             'now computed in two groups and averaged; (2) a deep copy of the weight-normalised model after a '
             'grad-mode forward is not possible (non-leaf tensors): the copy is now made after a no-grad forward; '
             '(3) a wrong accumulation returned empty gradients. All were test runs writing to /tmp.',
         effect='none on any result; the final run wrote its output once (90 s)', lost='about 3 GPU-minutes'),
    dict(when='2026-12-09, epoch 19 of G6',
         what='Training collapse of G6: the EMA validation Dice fell from 77.93 (epoch 18) to 24.66 (epoch 20)',
         why='The pre-registered rule ties the U magnitude to the INSTANTANEOUS supervised magnitude. At iteration '
             '9901 the supervised gradient of this arm spiked to 32.0 (7121 times its median); the natural ratio '
             'collapsed to 0.0003, the fixed ratio 0.5057 did not, and the U gradient was applied 1596 times its '
             'natural size (update norm 570 against a median of 13).',
         effect='The run recovered on its own (76.37 at epoch 30) and is complete. It was not restarted and '
                'nothing was tuned: the collapse is a result of the rule and is read as such (arm-level verdict '
                'lowered to "Partially supported"; registry change log and section 12 of the spec).',
         lost='nothing was re-run; the final Dice of G6 (83.61) carries the consequence of the collapse'),
    dict(when='2026-12-10 03:30-05:00',
         what='Errors in the analysis and report code, found while auditing the G-group outputs on real data',
         why='(1) the deltas of G3 / G5 / G6 against the earlier natural runs had the wrong sign in the hypothesis '
             'table; (2) a sentence of the paired evidence was cut by a conditional expression; (3) percentage '
             'columns of the epsilon table were multiplied by 100 twice; (4) a G4 - G3 difference was labelled '
             '"G3 - G4", and the spike sentence failed on a one-row table; (5) the record template stated that '
             'the intervention arms log every step (they log every 25 iterations) and the share of intervened '
             'steps of G5 was labelled "sampled" (21.0 % is the count of every step, 19.9 % the sampled rows); '
             '(6) one manual rebuild crashed (rc=1) for a few minutes because two newly registered offline '
             'checks had no record template yet.',
         effect='No training result and no offline number changed; every item is fixed and the workbook, records, '
                'figures and reports are regenerated. The arm-level verdict of G6 was changed from the label the '
                'band rule alone gives ("Supported in current setting") to "Partially supported"; this is a '
                'post-hoc change of a reading and is flagged in the registry change log, the record, the U5 '
                'report and the final report.',
         lost='nothing'),
    dict(when='2026-12-10 05:05-05:30',
         what='Incomplete statement about absent organs in the U7 report, the Q record and the spec',
         why='The texts listed one absent organ for each of three validation cases. Reading the label volumes '
             '(labeled_h5/<case>.h5) directly shows five (case, organ) cells without a voxel: FLARE22_Tr_0070_0000 '
             'gallbladder; FLARE22_Tr_0081_0000 left adrenal gland and left kidney; FLARE22_Tr_0094_0000 right '
             'kidney and right adrenal gland.',
         effect='Wording only: no number changed (the protocol counts all five cells as 0 either way). The note, '
                'the trace of the protocol mean to the cases and section 12 of the spec now carry the five cells.',
         lost='nothing'),
]


def table_failures(data):
    rows = [dict(x) for x in FAILURES]
    for e in data['events']:
        if e.get('event') in ('failed', 'build_error'):
            rows.append(dict(when=e.get('time'), what=f'{e.get("event")} {e.get("job")}',
                             why=str(e.get('error', ''))[:300], effect='', lost=''))
    for aid in TRAIN_IDS:
        st = data['runs'][aid]['state']
        if st in ('failed',):
            rows.append(dict(when='', what=f'{aid} failed (3 attempts)', why='see worker logs',
                             effect='no result for this arm', lost=''))
    rows.sort(key=lambda x: str(x.get('when') or ''))        # chronological; failures of arms last
    return pd.DataFrame(rows)


def build_tables(data):
    t = {}
    t['Overview'] = table_overview(data)
    t['Historical_Reference'] = table_historical(data)
    t['Experiment_Registry'] = table_registry(data)
    t['U4_Information'] = table_u4(data)
    t['U5_Gradient'] = table_u5(data)
    t['U6_Dynamics'] = table_u6(data)
    t['U7_Quality'] = table_u7(data)
    t['Gradient_Global'] = table_grad_global(data)
    t['Gradient_Layerwise'] = table_grad_layerwise(data)
    t['Gradient_Oracle'] = data['offline'].get('probe_summary', pd.DataFrame([dict(note='probe not run yet')]))
    if data['offline'].get('probe_signs') is not None:
        t['Probe_Signs'] = data['offline']['probe_signs']
    if data['offline'].get('adam_scale_summary') is not None and len(data['offline']['adam_scale_summary']):
        t['Adam_Scale'] = data['offline']['adam_scale_summary']
    if data.get('adam_eps') is not None and len(data['adam_eps']):
        t['Adam_Epsilon'] = data['adam_eps'].drop(columns=['path', 'mtime'], errors='ignore')
    if data.get('spikes') is not None and len(data['spikes']):
        t['Gradient_Spikes'] = data['spikes']
    t['Gradient_Region'] = data['offline'].get('quality_grad_parts', pd.DataFrame([dict(note='U7-Q not run yet')]))
    t['Parameter_Update'] = table_updates(data)
    pc = table_per_class_full(data)
    extra = data['offline'].get('final_per_class')
    if extra is not None and len(extra):
        cols = [c for c in ('arm', 'class_id', 'organ', 'dice_protocol', 'dice_present_cases', 'n_cases_present',
                            'dice_pooled', 'precision', 'recall', 'hd95_mm') if c in extra]
        keep = extra[cols].rename(columns={c: c + '_offline' for c in cols if c not in ('arm', 'class_id', 'organ')})
        keep['class_id'] = pd.to_numeric(keep['class_id'], errors='coerce')
        pc = pc.merge(keep, on=['arm', 'class_id', 'organ'], how='outer')
    t['Per_Class'] = pc
    t['Training_Curves'] = table_curves(data)
    t['Comparisons'] = table_comparisons(data)
    t['Hypothesis_Status'] = hypothesis_table(data, t)
    t['Compute_Cost'] = table_compute(data)
    t['Failures'] = table_failures(data)
    return t


# ---------------------------------------------------------------------------
# hypothesis evaluation (rules fixed in the design document BEFORE training)
# ---------------------------------------------------------------------------

def _dice(data, aid, ep=74):
    return data['runs'][aid]['ema'].get(ep)


def _band(d):
    if d is None:
        return 'n/a'
    return 'within' if abs(d) <= EPS else ('above' if d > 0 else 'below')


def r_stats(run, lo, hi):
    """Median and mean of the sampled natural ratio r = ||g_u|| / ||g_s|| in an epoch range."""
    g = run['grad']
    if g is None or 'grad_ratio_u_l' not in g or not len(g):
        return None
    d = g[(g['epoch'] >= lo) & (g['epoch'] <= hi)]
    v = pd.to_numeric(d['grad_ratio_u_l'], errors='coerce').replace([float('inf')], float('nan')).dropna()
    return (float(v.median()), float(v.mean())) if len(v) else None


def hypothesis_table(data, t):
    ref = _dice(data, 'REF')
    rows = []

    def delta(aid, ep=74):
        v = _dice(data, aid, ep)
        return v - ref if (v is not None and ref is not None) else None

    def blocked(*aids):
        return [a for a in aids if delta(a) is None and a not in ('REF',)]

    dG = {g: delta(g) for g in ('G2', 'G3', 'G4', 'G5', 'G6')}
    dU = {u: delta(u) for u in ('U4-A', 'U4-B', 'U4-C', 'U4-D')}

    def dH_(hid):
        """Final EMA Dice of an earlier natural run of the same seed minus REF (fraction)."""
        h = data['hist'].get(hid)
        v = h['ema'].get(74) if h and h.get('ema') else None
        return v - ref if (v is not None and ref is not None) else None
    probe = data['offline'].get('probe_summary')

    def cosv(ckpt_sub, cand, col='cos_total_v'):
        if probe is None or not len(probe):
            return None
        d = probe[probe['candidate'] == cand]
        d = d[d['ckpt'].astype(str).str.contains(ckpt_sub)]
        return float(d[col].mean()) if len(d) else None

    items = {}

    def row(h, statement, supporting, opposing, conf, verdict, impl):
        items[h] = dict(supporting=list(supporting), opposing=list(opposing), confounders=list(conf))
        rows.append(dict(Hypothesis=h, Statement=statement,
                         Supporting_evidence='; '.join(supporting), Opposing_evidence='; '.join(opposing),
                         Confounders='; '.join(conf), Verdict=verdict, Research_implication=impl))

    miss = blocked('G2', 'G3', 'G4', 'G5', 'G6')
    # ---- H2 supervised amplification
    g2 = dG['G2']
    ev = [f'G2 - REF = {dlt(g2)} Dice points']
    pp = data['offline'].get('probe_paired')
    for ck in ('early', 'middle', 'late', 'final', 'hist20', 'hist60'):
        t_ = paired_text(pp, ck, 'G0')
        if t_:
            extra = []
            for cand in ('G2', 'G2tn'):
                x_ = pp[(pp['ckpt'] == ck) & (pp['candidate'] == cand)]
                if len(x_) and okval(x_.iloc[0].get('d_dloss_v_mean')):
                    dl = x_.iloc[0]['d_dloss_v_mean']
                    extra.append(f'{cand} {abs(dl):.1e} {"higher" if dl > 0 else "lower"} than natural (lower in '
                                 f'{int(x_.iloc[0]["n_lower_val_loss"])} of {int(x_.iloc[0]["n_batches"])})')
            if extra:
                t_ = t_.rstrip('.') + '.'
                t_ += (f' G2 and G2tn have the same direction as G0, hence the same alignment; their one-step '
                       f'validation-crop loss difference against natural: ' + '; '.join(extra) + '.')
            ev.append(t_)
    if g2 is None:
        v = 'Blocked: G2 not completed'
    elif abs(g2) <= EPS:
        v = 'Supported in current setting'
    elif g2 < 0:
        v = (f'Not supported (G2 ends {-100 * g2:.2f} Dice points below REF, beyond the {100 * EPS:.1f}-point '
             'same-seed rerun reference)')
    else:
        v = 'Partially supported (G2 above REF)'
    conf2 = ['G2 replaces the U gradient entirely', 'single seed']
    g2e = data['runs']['G2']['grad_epoch']
    if g2e is not None and len(g2e) and 'grad_ratio_u_l' in g2e:
        hi_ = int(pd.to_numeric(g2e['epoch'], errors='coerce').max())
        s2, s1 = r_stats(data['runs']['G2'], 0, hi_), r_stats(data['runs']['REF'], 0, hi_)
        if s2 and s1:
            conf2.insert(0, f'in the G2 arm the natural ratio r is no longer held down: median {s2[0]:.2f}, '
                            f'mean {s2[1]:.2f} over epochs 0-{hi_} of its sampled steps (REF over the same '
                            f'epochs: median {s1[0]:.2f}, mean {s1[1]:.2f}). AdamW is not scale-invariant in this '
                            'network (most second moments lie below 100 epsilon), so the several-fold scale '
                            '(1 + r) enlarges and turns the step in the later part of the run: an effective-step '
                            'effect is mixed into G2 - REF (one-step measurement in the U5 report, section 7)')
    for cid in ('G2', 'G3', 'G5'):
        for hid in ('HIST-r1', 'HIST-r2'):
            x_ = dlt(dG[cid] - dH_(hid)) if (dG.get(cid) is not None and dH_(hid) is not None) else None
            if cid == 'G2' and x_ is not None:
                ev.append(f'G2 - {hid} (earlier natural run of the same seed) = {x_}')
    row('H2 supervised amplification',
        'The benefit of the U term is reproduced by a gradient of the same magnitude along the '
        'supervised direction', ev,
        [f'G3 - REF = {dlt(dG["G3"])}', 'G2 also removes every other role of the U term'],
        conf2,
        v, 'If supported: optimisation strength, not semantic direction, is what the U term adds '
           '(Scenario A); otherwise a direction-specific mechanism is needed')

    # ---- H3 complementary gradient
    g3, g4 = dG['G3'], dG['G4']
    g34 = (g3 - g4) if (g3 is not None and g4 is not None) else None
    ev = [f'G3 - REF = {dlt(g3)}', f'G4 - REF = {dlt(g4)}', f'G3 - G4 = {dlt(g34)}']
    ev += [f'G3 - {hid} (earlier natural run of the same seed) = {dlt(g3 - dH_(hid))}'
           for hid in ('HIST-r1', 'HIST-r2') if dH_(hid) is not None]
    pp = data['offline'].get('probe_paired')
    for ck in ('early', 'middle', 'late', 'final', 'hist20', 'hist60'):
        for cand in ('G3', 'G4'):
            t_ = paired_text(pp, ck, cand)
            if t_:
                ev.append(t_)
    if g3 is None or g4 is None:
        v = 'Blocked: G3 / G4 not completed'
    elif g3 < -EPS:
        v = 'Not supported (orthogonal component alone loses the benefit)'
    elif g34 is not None and g34 > EPS:
        v = ('Supported in current setting (the natural orthogonal component keeps the benefit within the '
             f'{100 * EPS:.1f}-point same-seed rerun reference of REF; a random orthogonal gradient of the same scale '
             f'loses {-100 * g4:.2f} points)')
    elif g34 is not None and abs(g34) <= EPS:
        v = 'Inconclusive (any orthogonal gradient of this size behaves like the natural one)'
    else:
        v = 'Partially supported (random orthogonal above natural)'
    row('H3 complementary gradient',
        'Unlabeled data supplies a specific useful direction orthogonal to the supervised gradient',
        ev, [f'G2 - REF = {dlt(g2)}'], ['isotropic noise inside each tensor', 'single seed'],
        v, 'If supported: complementary-direction methods (Scenario B); if G4 = G3: an implicit '
           'regulariser of this size is enough')

    # ---- H4 gradient conflict
    g5 = dG['G5']
    ge = data['runs']['REF']['grad_epoch']
    cf = phase_mean(ge, 'grad_conflict', 0, 74) if ge is not None else float('nan')
    ge5 = data['runs']['G5']['grad_epoch']
    iv = phase_mean(ge5, 'intervened_frac', 0, 74) if ge5 is not None else float('nan')
    ev = [f'G5 - REF = {dlt(g5)}', f'natural conflict frequency (REF, sampled steps) = {fmt(cf, pct=True, nd=1)} %']
    if iv == iv:
        ev.append(f'G5 intervened on {100 * iv:.1f} % of its steps (counter of the training loop, every step)')
    for ck in ('early', 'middle', 'late', 'final', 'hist20', 'hist60'):
        x_ = paired_text(pp, ck, 'G5')
        if x_:
            ev.append(x_)
        y_ = paired_text(pp, ck, 'G5nr')
        if y_:
            ev.append(y_.replace(f'{ck} (epoch', f'{ck} (epoch', 1).replace(': G5nr ', ': the same with the U norm restored (G5nr) ', 1))
    if g5 is None:
        v = 'Blocked: G5 not completed'
    elif g5 > EPS:
        v = 'Contradicted as a useful component: removing conflict helps'
    elif g5 < -EPS:
        v = 'Supported as implicit regularisation: removing conflict hurts'
    else:
        v = (f'Inconclusive (neutral: within the {100 * EPS:.1f}-point same-seed rerun reference)')
    ev += [f'G5 - {hid} (earlier natural run of the same seed) = {dlt(g5 - dH_(hid))}'
           for hid in ('HIST-r1', 'HIST-r2') if dH_(hid) is not None]
    row('H4 gradient conflict / implicit regularisation',
        'The part of the U gradient that opposes the supervised gradient is either harmful or a '
        'useful regulariser', ev, ['G5 changes the U magnitude on conflicting steps (norm not restored)'],
        [f'G5 removes the whole negative-parallel component, not only its direction', 'single seed'], v,
        'If removal hurts: do not remove conflict blindly (Scenario C); if it helps: simple '
        'conflict removal is a cheap gain')

    # ---- H5 training-state dependence
    it = data.get('u6_interactions')
    I_s = I_l = None
    if it is not None and len(it):
        g = it.set_index('quantity')['value']
        I_s = g.get('I_state = delta_middle - delta_early')
        I_l = g.get('I_LR = delta_LR-M - delta_LR-L')
    if it is None or not len(it) or I_s is None:
        v = 'Blocked: U6-T branches not completed'
        ev = ['; '.join(f'{q} = {dlt(float(x["value"]))}' for q, x in it.set_index('quantity').iterrows())
              if it is not None and len(it) else 'U6-T branches not started']
    else:
        ev = [f'{q} = {dlt(float(x["value"]))}' for q, x in it.set_index('quantity').iterrows()]
        if abs(I_s) <= EPS:
            v = 'Inconclusive (state effect within the 0.9-point same-seed rerun reference)'
        else:
            v = 'Supported in current setting' if abs(I_l) <= EPS else \
                'Partially supported (state and learning-rate effects are entangled)'
    row('H5 training-state dependence',
        'The value of the natural U direction depends on the training state and on the learning rate',
        ev, [], ['constant LR windows are not the native schedule', 'GPU nondeterminism separates pairs',
                 'single seed'], v, 'If supported: state-conditioned use of the U term (Scenario F)')

    # ---- magnitude regulation (G6)
    g6 = dG['G6']
    ev = [f'G6 - REF = {dlt(g6)}']
    g = data['runs']['REF']['grad']
    if g is not None and 'grad_ratio_u_l' in g:
        r = pd.to_numeric(g['grad_ratio_u_l'], errors='coerce').dropna()
        if len(r):
            ev.append(f'natural r: median {r.median():.3f}, 10 %-90 % {r.quantile(0.1):.3f}-{r.quantile(0.9):.3f} '
                      f'over {len(r)} sampled steps; G6 holds it at r_ref = {A.R_REF}')
    for ck in ('early', 'middle', 'late', 'hist20', 'hist60'):
        t_ = paired_text(pp, ck, 'G6')
        if t_:
            ev.append(t_)
    ev += [f'G6 - {hid} (earlier natural run of the same seed) = {dlt(g6 - dH_(hid))}'
           for hid in ('HIST-r1', 'HIST-r2') if dH_(hid) is not None]
    sp_ = g6_spike_text(data)
    if sp_:
        ev.append(sp_)
    lag_ = g6_lag_text(data)
    if lag_:
        ev.append('G6: ' + lag_)
    hist6 = [dlt(dH_(hid) - g6) for hid in ('HIST-r1', 'HIST-r2') if dH_(hid) is not None]
    if g6 is None:
        v = 'Blocked: G6 not completed'
    elif abs(g6) <= EPS and min([g6] + [g6 - dH_(hid) for hid in ('HIST-r1', 'HIST-r2') if dH_(hid) is not None]) < -0.01:
        v = (f'Partially supported (a fixed ratio ends within the {100 * EPS:.1f}-point same-seed rerun reference of REF, '
             f'{dlt(g6)} Dice points, but more than one point below every natural run of the seed, with one '
             'training collapse caused by the rule)')
    elif abs(g6) <= EPS:
        v = 'Supported in current setting (a fixed ratio suffices; the natural magnitude dynamics are not needed)'
    elif g6 < 0:
        v = 'Not supported (a fixed ratio loses; the natural magnitude dynamics matter)'
    else:
        v = 'Partially supported (a fixed ratio ends above REF: regulation is beneficial)'
    row('Magnitude regulation (G6)',
        'A fixed U / S magnitude ratio reproduces the benefit; the natural magnitude dynamics are not needed',
        ev, ['G6 changes the effective size of the U step at every step (lambda_eff differs from 1)',
         'Label: read against REF alone (-0.83) the band rule gives "Supported in current setting"; the verdict '
         'departs from that label because the arm lies more than one point below both earlier natural runs of '
         'the seed and the rule caused one training collapse (post-hoc change, registry change log 2026-12-10 '
         '05:00)'],
        ['r_ref is the median of the natural ratio over epochs 30-70 of the historical run, fixed once',
         'single seed'],
        v, 'If a fixed ratio suffices: no magnitude controller is indicated; if it loses: the magnitude dynamics '
           'carry information; if it wins: Scenario D (scale stabilisation), without another lambda_u search')

    # ---- H1 semantic constraint
    if any(u is None for u in dU.values()):
        v = 'Blocked: U4 not completed'
    else:
        a, b = dU['U4-A'], dU['U4-B']
        if a < -EPS and b < -EPS:
            v = 'Supported in current setting (targets with a wrong image-label correspondence cost part of the benefit)'
        elif a >= -EPS and b >= -EPS:
            v = 'Not supported (wrong spatial targets cost nothing)'
        else:
            v = 'Partially supported'
    lad = data['offline'].get('quality_grad_ladder')
    ev = [f'{k} - REF = {dlt(x)}' for k, x in dU.items()]
    for k in ('U4-A', 'U4-B'):
        c_ = (data['runs'].get(k) or {}).get('corr')
        if c_ is not None and len(c_) and 'changed_rate' in c_.columns:
            ch = pd.to_numeric(c_['changed_rate'], errors='coerce').dropna()
            if len(ch):
                ev.append(f'{k} changed {100 * ch.mean():.1f} % of the selected voxels (mean over {len(ch)} epochs)')
    ev += [f'{k} - {hid} (earlier natural run of the same seed) = {dlt(dU[k] - dH_(hid))}'
           for k in ('U4-A', 'U4-B', 'U4-C', 'U4-D') for hid in ('HIST-r1', 'HIST-r2')
           if dU.get(k) is not None and dH_(hid) is not None]
    if lad is not None and len(lad):
        ep_ = lad.groupby('ckpt')['epoch'].max()
        n = lad[lad['target'] == 'natural'].groupby('ckpt')['cos_oracle'].mean()
        n = n.reindex(sorted(n.index, key=lambda k: (float(ep_.get(k, 1e9)), k)))
        ev.append('natural pseudo-label gradient vs oracle gradient, cos = ' +
                  ', '.join(f'{k}: {v_:.3f}' for k, v_ in n.items()))
    opp = []
    if dU.get('U4-C') is not None and abs(dU['U4-C']) <= EPS:
        opp.append(f'U4-C - REF = {dlt(dU["U4-C"])}: soft targets (the full teacher distribution) keep the '
                   'benefit; the one-hot form of the pseudo-label is not needed')
    if dU.get('U4-D') is not None and abs(dU['U4-D']) <= EPS:
        opp.append(f'U4-D - REF = {dlt(dU["U4-D"])}: a one-layer feature consistency without a class target '
                   'keeps the benefit')
    row('H1 semantic constraint',
        'The U term works because its targets carry correct semantic / spatial information',
        ev, opp, ['shift and permutation are stronger at boundaries', 'U4-B changes more voxels '
                'than U4-A', 'U4-D is not magnitude-matched', 'single seed'], v,
        'If supported: target quality matters; design should protect semantic correspondence')
    data['hyp_items'] = items
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------

COLOR = {'REF': 'black', 'G2': '#1f77b4', 'G3': '#2ca02c', 'G4': '#9467bd', 'G5': '#d62728',
         'G6': '#ff7f0e', 'U4-A': '#17becf', 'U4-B': '#e377c2', 'U4-C': '#8c564b', 'U4-D': '#7f7f7f',
         'T1': '#1f77b4', 'T2': '#d62728', 'T3': '#1f77b4', 'T4': '#d62728', 'T5': '#2ca02c',
         'T6': '#9467bd', 'HIST-r1': 'gray', 'HIST-r2': 'lightgray'}
LABEL = {'REF': 'REF (G1: natural FixMatch, lambda_u=1.0)', 'G2': 'G2 supervised-aligned',
         'G3': 'G3 natural orthogonal', 'G4': 'G4 random orthogonal', 'G5': 'G5 conflict removed',
         'G6': 'G6 magnitude regulated (r_ref=0.5057)', 'U4-A': 'U4-A structured shift',
         'U4-B': 'U4-B random permutation', 'U4-C': 'U4-C soft targets', 'U4-D': 'U4-D feature consistency',
         'T1': 'T1 early, LR-M, natural', 'T2': 'T2 early, LR-M, aligned', 'T3': 'T3 middle, LR-M, natural',
         'T4': 'T4 middle, LR-M, aligned', 'T5': 'T5 middle, LR-L, natural', 'T6': 'T6 middle, LR-L, aligned'}
FORMULA = {
    'REF': 'loss = L_s + 1.0 * L_u; L_u = sum(CE * [conf >= 0.95 and valid]) / sum(valid)',
    'G2': 'g~ = ||g_u|| * g_s / ||g_s||;  p.grad <- g_s + g~',
    'G3': 'g~ = ||g_u|| * g_perp / ||g_perp||,  g_perp = g_u - (<g_u, g_s> / ||g_s||^2) g_s',
    'G4': 'z_b ~ N(0,1) * (||g_u|| ||g_perp,b|| / ||g_perp||) / sqrt(n_b);  z <- z - (<z, g_s>/||g_s||^2) g_s;  g~ = ||g_u|| z / ||z||',
    'G5': 'g~ = g_perp if <g_s, g_u> < 0 else g_u   (norm not restored)',
    'G6': 'g~ = r_ref * ||g_s|| * g_u / ||g_u||,  r_ref = 0.5057',
    'U4-A': 'Y~ = y(p - s) inside M_c, y(p) elsewhere;  s = sign * (6, 13, 13) voxels;  L_u = sum(CE(logits, Y~) * selected) / sum(valid)',
    'U4-B': 'Y~_B = random permutation of Y~_A over M_c & selected',
    'U4-C': 'L_u = sum(-sum_c p_c^T log q_c * selected) / sum(valid),  p^T = teacher softmax (T = 1, detached)',
    'U4-D': 'L_u = mean_cells || norm(F_S) - stopgrad(norm(F_T)) ||^2 at the encoder bottleneck',
}
MOTIVATION = {
    'U5': 'The U-gain study showed a non-monotonic dose response (lambda_u = 1.0 best) and a U/S '
          'gradient-norm ratio of about 0.3-0.8 with cosine around +0.3, but a norm ratio cannot say '
          'WHICH part of the U gradient is useful. Only an intervention on the gradient itself can.',
    'U4': 'The U-gain study changed the selection mask and the weight, never what the pseudo-labels '
          'assert about the image. Whether the U term needs a correct image-label correspondence is '
          'untested.',
    'U6': 'The dose study is one whole-training curve; it cannot say whether the value of the U '
          'direction depends on the state of the learner or on the learning rate.',
    'ref': 'Every arm is read against one trajectory with the same seed and the same loop.',
}
IMPLEMENTATION = {
    'REF': '`semi/experiments/common/train_core.py` (unchanged loop) + `semi/experiments/umech_v2_harness.py` '
           '(diagnostics only: `probe_extra`, `note_grad_step`, `u_select`) + `semi/experiments/common/umech_v2.py` '
           '(`update_stats`, `pseudo_label_stats`).',
    'G': '`semi/experiments/common/umech_v2.py::GradientIntervention.transform` through '
         '`semi/experiments/common/u_mech.py::backward_intervene` (split backward, compose, write '
         '`g_s + g~`, one optimizer step); diagnostics in `umech_v2_harness.py`.',
    'U4A': '`semi/experiments/common/umech_v2.py::coarse_region_mask / shift_labels / structured_corruption / '
           'corruption_stats`, called from `umech_v2_harness.py::_make_targets`; the loss form is the loop\'s own.',
    'U4C': '`semi/experiments/train_u_mech.py::UMechHarness.u_loss_override` (target = detached teacher probabilities).',
    'U4D': '`semi/experiments/common/u_mech.py::feature_consistency_loss` through `u_loss_override`.',
    'T': '`train_core.py` fork path (`--init_checkpoint --fork_continue`: student, EMA, AdamW, RNG, step) + '
         '`umech_v2_harness.py::lr_override` (constant LR) [+ GradientIntervention for the aligned branches].',
}


def run_done(data, aid):
    return data['runs'][aid]['state'] == 'done'


class Plots:
    def __init__(self):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        self.plt = plt
        os.makedirs(FIG, exist_ok=True)
        self.index, self.pending = [], []

    def save(self, fig, num, name, caption, key=False):
        p = os.path.join(FIG, f'{num}_{name}.png')
        fig.savefig(p, dpi=130, bbox_inches='tight')
        if key:
            fig.savefig(p[:-4] + '.pdf', bbox_inches='tight')
        self.plt.close(fig)
        self.index.append((num, name, caption, key))

    def miss(self, num, name, what):
        self.pending.append((num, name, what))


def make_fig1(plots):
    """Figure 1: original / U4-A / U4-B targets on one real unlabelled training
    patch (arrays written by umech_v2_fig1.py with the training code itself)."""
    plt = plots.plt
    p, m = os.path.join(OFF, 'fig1_data.npz'), os.path.join(OFF, 'fig1_meta.json')
    if not os.path.exists(p) or 'selected' not in np.load(p).files:
        plots.miss('01', 'corruption_slices', 'umech_v2_fig1.py has not been run')
        return
    d, meta = np.load(p), _json(m)
    img, valid, sel = d['img'].squeeze(), d['valid'].astype(bool), d['selected'].astype(bool)
    cmap = plt.get_cmap('tab20')

    def overlay(lab, opaque, faint):
        out = np.zeros(lab.shape + (4,))
        for mask, alpha in ((opaque, 1.0), (faint, 0.25)):
            m_ = mask & (lab > 0)
            out[m_, :3] = cmap((lab[m_] % 20) / 20.0)[:, :3]
            out[m_, 3] = alpha
        return out

    def view(a, kind):
        return a[c[0]] if kind == 0 else (a[:, c[1]].T if kind == 1 else a[:, :, c[2]].T)

    zz, yy, xx = np.nonzero(d['region'])
    c = (int(np.median(zz)), int(np.median(yy)), int(np.median(xx)))
    lo, hi = np.percentile(img, [1, 99])
    rows = [('CT, weak view', None),
            ('natural pseudo-label\n(opaque: conf $\\geq$ 0.95 and selected; faint: not selected)', ('pseudo', 'sel')),
            ('U4-A target (shift)\nregion M_c outlined in yellow', ('new_a', 'sel')),
            ('U4-B target (permutation)\nsame region, same class histogram', ('new_b', 'sel')),
            ('voxels changed by U4-A\n(coloured by their new label)', ('new_a', 'changed_a')),
            ('voxels changed by U4-B\n(coloured by their new label)', ('new_b', 'changed_b'))]
    names = ['axial (z = %d)' % c[0], 'coronal (y = %d)' % c[1], 'sagittal (x = %d)' % c[2]]
    fig, axes = plt.subplots(len(rows), 3, figsize=(12, 2.7 * len(rows)))
    for kind in range(3):
        im = view(img, kind)
        axes[0, kind].imshow(im, cmap='gray', vmin=lo, vmax=hi, origin='lower', interpolation='nearest')
        axes[0, kind].set_title(names[kind], fontsize=10)
        for i, (rname, spec) in enumerate(rows[1:], start=1):
            ax = axes[i, kind]
            ax.imshow(im, cmap='gray', vmin=lo, vmax=hi, origin='lower', interpolation='nearest')
            key, mode = spec
            lab = view(d[key], kind)
            if mode == 'sel':
                ax.imshow(overlay(lab, view(sel, kind), view(valid & ~sel, kind)), origin='lower',
                          interpolation='nearest')
                ax.contour(view(d['region'], kind).astype(float), levels=[0.5], colors='yellow', linewidths=0.9)
            else:
                ax.imshow(overlay(lab, view(d[mode], kind), np.zeros_like(lab, dtype=bool)), origin='lower',
                          interpolation='nearest')
    for i, (rname, _) in enumerate(rows):
        axes[i, 0].set_ylabel(rname, fontsize=8.5)
    for ax in axes.flat:
        ax.set_xticks([]); ax.set_yticks([])
    a, b = meta['u4a'], meta['u4b']
    fig.suptitle('U4 targets on one real unlabelled training patch (%s, EMA teacher at %s)\n'
                 'region M_c covers %.1f %% of the selected voxels; U4-A changes %.1f %% of them '
                 '(foreground %.1f %%, background %.1f %%), U4-B %.1f %% (foreground %.1f %%, background %.1f %%)'
                 % (meta['case'], meta['checkpoint'].split('/')[-1], 100 * a['n_region_sel'] / a['n_selected'],
                    100 * a['n_changed'] / a['n_selected'], 100 * a['n_fg_changed'] / a['n_fg_sel'],
                    100 * a['n_bg_changed'] / a['n_bg_sel'], 100 * b['n_changed'] / b['n_selected'],
                    100 * b['n_fg_changed'] / b['n_fg_sel'], 100 * b['n_bg_changed'] / b['n_bg_sel']), fontsize=10)
    fig.tight_layout()
    plots.save(fig, '01', 'corruption_slices', 'original / structured corruption / random corruption, 3D slices', key=True)


def protocol_dice(data, q):
    """Validation-protocol EMA Dice (the metric of the training runs) at the epochs of the
    U7-Q checkpoints, from the logs of the run each checkpoint was saved by: (epochs, values).
    The U7-Q 'dice' averages only over organs present in the ground truth or the prediction;
    the protocol counts an organ absent from both as 0."""
    xs, ys = [], []
    for _, x in q.iterrows():
        run = data['runs'].get('REF') if x['run'] == 'REF' else (data['hist'].get('HIST-r1') if x['run'] == 'HIST' else None)
        v = run['ema'].get(int(x['epoch'])) if run and run.get('ema') else None
        if okval(v):
            xs.append(float(x['epoch']))
            ys.append(float(v))
    return (xs, ys) if xs else None


def make_figures(data, t, plots):
    plt = plots.plt
    runs = data['runs']
    off = data['offline']

    make_fig1(plots)

    def ep_series(df, col):
        return per_epoch(df, col)

    def done(*aids):
        return all(run_done(data, a) for a in aids)

    # ---- 2. U4 final performance
    ids = ['REF', 'U4-A', 'U4-B', 'U4-C', 'U4-D']
    if done(*ids):
        fig, ax = plt.subplots(figsize=(7, 4))
        vals = [runs[a]['ema'].get(74) for a in ids]
        ax.bar(range(len(ids)), [100 * v for v in vals], color=[COLOR[a] for a in ids])
        ax.axhline(100 * vals[0], color='black', lw=0.8, ls='--')
        for i, v in enumerate(vals):
            ax.text(i, 100 * v + 0.1, f'{100 * v:.2f}\n({100 * (v - vals[0]):+.2f})', ha='center', fontsize=8)
        ax.set_xticks(range(len(ids)), [LABEL[a] for a in ids], rotation=15, fontsize=8)
        ax.set_ylabel('final EMA validation Dice (%) at epoch 74')
        ax.set_ylim(70, 90)
        ax.set_title('U4: pseudo-label interventions vs the reference (seed 2026, lambda_u = 1.0)')
        plots.save(fig, '02', 'u4_final_dice', 'U4-A..D final EMA Dice against REF')
    else:
        plots.miss('02', 'u4_final_dice', 'U4 arms not completed')

    # ---- 3. U4 gradient direction / magnitude against the natural hard-CE gradient
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    any_ = False
    for aid in ('U4-A', 'U4-B', 'U4-C', 'U4-D'):
        g = runs[aid]['grad']
        if g is None or not len(g):
            continue
        any_ = True
        for ax, col in zip(axes, ('cos_u_hard', 'norm_ratio_u_hard')):
            s = ep_series(g, col)
            if s:
                x, y = zip(*sorted(s.items()))
                ax.plot(x, y, color=COLOR[aid], label=LABEL[aid], lw=1.4)
    if any_:
        axes[0].set_ylabel('cos(U gradient of the arm, natural hard-CE U gradient)')
        axes[1].set_ylabel('||U gradient of the arm|| / ||natural||')
        for ax in axes:
            ax.set_xlabel('epoch'); ax.legend(fontsize=7); ax.grid(alpha=0.3)
        axes[0].set_ylim(-1, 1)
        fig.suptitle('U4: direction and magnitude of the U gradient against the natural gradient of the same step (sampled)')
        plots.save(fig, '03', 'u4_gradient_vs_natural', 'U4 gradient direction and magnitude vs natural')
    else:
        plt.close(fig); plots.miss('03', 'u4_gradient_vs_natural', 'no U4 gradient rows yet')

    # ---- 4. corruption coverage and changed ratio
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    any_ = False
    for aid in ('U4-A', 'U4-B'):
        c = runs[aid]['corr']
        if c is None or not len(c):
            continue
        any_ = True
        for col, ls in (('coverage_actual', '-'), ('changed_rate', '--'), ('fg_changed_rate', ':')):
            if col in c:
                axes[0].plot(c['epoch'], c[col], ls=ls, color=COLOR[aid], label=f'{LABEL[aid]}: {col}')
        for col, ls in (('corrupt_rate_c1', '-'), ('target_dice_c1', '--')):
            if col in c:
                axes[1].plot(c['epoch'], c[col], ls=ls, color=COLOR[aid], label=f'{LABEL[aid]}: {col}')
    if any_:
        axes[0].set_ylabel('fraction of supervised voxels'); axes[1].set_ylabel('liver (class 1)')
        for ax in axes:
            ax.set_xlabel('epoch'); ax.legend(fontsize=6.5); ax.grid(alpha=0.3)
        axes[0].axhline(0.2, color='gray', lw=0.6)
        fig.suptitle('U4-A / U4-B: actual region coverage and how many supervised voxels really changed')
        plots.save(fig, '04', 'corruption_coverage', 'actual corruption coverage and changed-voxel ratios')
    else:
        plt.close(fig); plots.miss('04', 'corruption_coverage', 'U4-A / U4-B not started')

    # ---- 5. G final Dice
    ids = ['REF', 'G2', 'G3', 'G4', 'G5', 'G6']
    if done(*ids):
        fig, ax = plt.subplots(figsize=(7.5, 4))
        vals = [runs[a]['ema'].get(74) for a in ids]
        ax.bar(range(len(ids)), [100 * v for v in vals], color=[COLOR[a] for a in ids])
        ax.axhline(100 * vals[0], color='black', lw=0.8, ls='--')
        for i, v in enumerate(vals):
            ax.text(i, 100 * v + 0.1, f'{100 * v:.2f}\n({100 * (v - vals[0]):+.2f})', ha='center', fontsize=8)
        ax.set_xticks(range(len(ids)), ['G1 REF', 'G2 aligned', 'G3 natural orth.', 'G4 random orth.',
                                        'G5 no conflict', 'G6 magnitude'], fontsize=8)
        ax.set_ylabel('final EMA validation Dice (%) at epoch 74'); ax.set_ylim(70, 90)
        ax.set_title('U5-G: gradient interventions (seed 2026, lambda_u = 1.0)')
        plots.save(fig, '05', 'g_final_dice', 'G1-G6 final EMA Dice', key=True)
    else:
        plots.miss('05', 'g_final_dice', 'G arms not completed')

    # ---- 6. curves
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for aid in ids:
        c = runs[aid]['ema']
        tr = runs[aid]['train_ema']
        if c:
            x, y = zip(*sorted(c.items()))
            axes[0].plot(x, [100 * v for v in y], color=COLOR[aid], label=LABEL[aid], lw=1.3)
        if tr:
            x, y = zip(*sorted(tr.items()))
            axes[1].plot(x, [100 * v for v in y], color=COLOR[aid], label=LABEL[aid], lw=1.1, ls='--')
    for h in data['hist'].values():
        if h['ema']:
            x, y = zip(*sorted(h['ema'].items()))
            axes[0].plot(x, [100 * v for v in y], color='lightgray', lw=0.8, label='_nolegend_')
    axes[0].set_ylabel('EMA validation Dice (%)'); axes[1].set_ylabel('EMA Dice on 3 labelled training cases (%)')
    for ax in axes:
        ax.set_xlabel('epoch'); ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7)
    axes[0].set_title('validation (grey: the two historical lambda_u=1.0 runs of seed 2026)')
    axes[1].set_title('training fit')
    fig.suptitle('G1-G6 training curves (unfinished arms shown up to their last validation)')
    plots.save(fig, '06', 'g_curves', 'G1-G6 validation and training-fit curves', key=True)

    # ---- 7. gradient norms
    SHORT = dict(REF='REF (G1, natural)', G2='G2 supervised-aligned', G3='G3 natural orthogonal',
                 G4='G4 random orthogonal', G5='G5 conflict removed', G6='G6 magnitude regulated')
    fig, ax = plt.subplots(figsize=(9, 4.6))
    names = {'grad_norm_l': '||g_s||', 'grad_norm_u': '||g_u|| natural', 'grad_norm_u_after': '||g~|| applied'}
    ls = {'grad_norm_l': (0, (1, 1)), 'grad_norm_u': (0, (4, 2)), 'grad_norm_u_after': 'solid'}
    for aid in ids:
        ge = runs[aid]['grad_epoch']
        if ge is None:
            continue
        for col in names:
            x_y = sorted(per_epoch(ge, col).items())
            if x_y:
                x, y = zip(*x_y)
                ax.plot(x, y, ls=ls[col], lw=1.5 if col == 'grad_norm_u_after' else 0.9, color=COLOR[aid],
                        label=f'{SHORT[aid]}: {names[col]}')
    ax.set_yscale('log'); ax.set_xlabel('epoch')
    ax.set_ylabel('gradient L2 norm (per-epoch mean, log scale)')
    ax.grid(alpha=0.3, which='both')
    ax.legend(fontsize=6.5, ncol=3, loc='upper center', bbox_to_anchor=(0.5, -0.16))
    ax.set_title('Supervised and U gradient norms along training\n'
                 '(thin dashed: supervised gradient; thin dotted: natural U gradient; solid: U gradient handed '
                 'to the optimizer; natural arms: sampled steps, intervention arms: all steps)', fontsize=9)
    plots.save(fig, '07', 'gradient_norms', 'supervised / U gradient norm trajectories')

    # ---- 8. cosine
    fig, ax = plt.subplots(figsize=(9, 4.4))
    for aid in ids:
        ge = runs[aid]['grad_epoch']
        if ge is None:
            continue
        for col, ls, lw in (('grad_cos_lu', (0, (4, 2)), 0.9), ('grad_cos_after', 'solid', 1.5)):
            x_y = sorted(per_epoch(ge, col).items())
            if x_y:
                x, y = zip(*x_y)
                ax.plot(x, y, ls=ls, lw=lw, color=COLOR[aid],
                        label=f'{SHORT[aid]}: ' + ('natural cos(g_s, g_u)' if col == 'grad_cos_lu'
                                                 else 'applied cos(g_s, g~)'))
    ax.set_xlabel('epoch'); ax.set_ylabel('cosine'); ax.set_ylim(-1, 1.05)
    ax.axhline(0, color='gray', lw=0.6)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=6.5, ncol=3, loc='upper center', bbox_to_anchor=(0.5, -0.16))
    ax.set_title('Direction of the natural U gradient against the supervised gradient (dotted) and of the applied '
                 'one (solid)', fontsize=9)
    plots.save(fig, '08', 'gradient_cosine', 'gradient cosine trajectories')

    # ---- 9. positive / negative / orthogonal energy (natural, sampled steps)
    g = runs['REF']['grad']
    if g is not None and 'grad_cos_lu' in g:
        d = g.dropna(subset=['grad_cos_lu']).copy()
        d['pos'] = d['grad_cos_lu'].clip(lower=0) ** 2
        d['neg'] = (-d['grad_cos_lu']).clip(lower=0) ** 2
        d['perp'] = 1 - d['grad_cos_lu'] ** 2
        m = d.groupby('epoch')[['pos', 'neg', 'perp']].mean()
        fig, ax = plt.subplots(figsize=(8, 4.2))
        ax.stackplot(m.index, 100 * m['pos'], 100 * m['neg'], 100 * m['perp'],
                     labels=['positive parallel', 'negative parallel', 'orthogonal'],
                     colors=['#2ca02c', '#d62728', '#9467bd'], alpha=0.85)
        ax.set_ylim(0, 100); ax.set_xlabel('epoch')
        ax.set_ylabel('share of ||g_u||^2 (%)')
        ax.legend(loc='center right', fontsize=8)
        ax.set_xlim(m.index.min(), m.index.max())
        ax.set_title('Natural U gradient energy: parallel-positive / parallel-negative / orthogonal (REF, sampled steps)')
        plots.save(fig, '09', 'gradient_energy', 'positive / negative / orthogonal gradient energy', key=True)
    else:
        plots.miss('09', 'gradient_energy', 'no gradient rows')

    # ---- 10. conflict frequency
    fig, ax = plt.subplots(figsize=(9, 4.4))
    for aid, col, label in (('REF', 'grad_conflict', 'REF (G1): sampled steps with cos(g_s, g_u) < 0'),
                            ('G5', 'intervened_frac', 'G5: steps on which the conflicting part was removed')):
        ge = runs[aid]['grad_epoch']
        if ge is None or col not in ge.columns:
            continue
        d = ge[['epoch', col]].assign(v=lambda x: pd.to_numeric(x[col], errors='coerce')).dropna()
        if not len(d):
            continue
        ax.plot(d['epoch'], 100 * d['v'], color=COLOR[aid], lw=0.8, alpha=0.3,
                label=label + ', per epoch' if aid == 'REF' else None)
        n = 10 if aid == 'REF' else 5
        roll = d.set_index('epoch')['v'].rolling(n, min_periods=max(2, n // 2)).mean() * 100
        ax.plot(roll.index, roll.values, color=COLOR[aid], lw=2.0,
                label=label + f', moving average over {n} epochs')
    ge = runs['REF']['grad_epoch']
    if ge is not None and 'grad_conflict' in ge:
        ax.set_xlim(int(ge['epoch'].min()), int(ge['epoch'].max()))
    ax.set_xlabel('epoch'); ax.set_ylabel('% of steps')
    ax.set_ylim(0, 100)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.5, loc='upper center', bbox_to_anchor=(0.5, -0.17))
    ax.set_title('Gradient conflict frequency (natural U gradient against the supervised gradient);\n'
                 'REF: 5 sampled steps per epoch (thin line), so the per-epoch fraction takes values 0 / 20 / 40 %',
                 fontsize=9)
    plots.save(fig, '10', 'conflict_frequency', 'gradient conflict frequency')

    # ---- 11. layer-wise heatmap (REF)
    ge = runs['REF']['grad_epoch']
    parts = ('enc1', 'enc2', 'enc3', 'enc4', 'bottleneck', 'dec4', 'dec3', 'dec2', 'dec1', 'head')
    if ge is not None and f'gl_ushare_enc1' in ge.columns:
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), layout='constrained')
        for ax, q, title in ((axes[0], 'ushare', 'share of ||g_u||^2 per part (%)'),
                             (axes[1], 'cos', 'cos(g_s,k, g_u,k) per part')):
            cols = [f'gl_{q}_{p}' for p in parts]
            m = ge.set_index('epoch')[cols].astype(float)
            if q == 'ushare':
                m = 100 * m
            im = ax.imshow(m.T.values, aspect='auto', origin='lower', cmap='viridis' if q == 'ushare' else 'coolwarm',
                           vmin=None if q == 'ushare' else -1, vmax=None if q == 'ushare' else 1,
                           extent=[m.index.min() - 0.5, m.index.max() + 0.5, -0.5, len(parts) - 0.5])
            ax.set_yticks(range(len(parts)), parts, fontsize=8)
            ax.set_xlabel('epoch'); ax.set_title(title)
            fig.colorbar(im, ax=ax, fraction=0.04)
        fig.suptitle('Layer-wise structure of the natural U gradient (REF, sampled steps)')
        plots.save(fig, '11', 'layerwise_heatmap', 'layer-wise gradient heatmap of REF', key=True)
    else:
        plots.miss('11', 'layerwise_heatmap', 'no layer-wise rows')

    # ---- 12. actual update
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    any_ = False
    for aid in ids:
        u = runs[aid]['upd']
        if u is None or not len(u):
            continue
        any_ = True
        for ax, cols in ((axes[0], ('update_norm',)), (axes[1], ('upd_rel_norm',)),
                         (axes[2], ('upd_cos_s', 'upd_cos_u', 'upd_cos_total'))):
            for col, ls in zip(cols, ('-', '--', ':')):
                x_y = sorted(per_epoch(u, col).items())
                if x_y:
                    x, y = zip(*x_y)
                    ax.plot(x, y, ls=ls, color=COLOR[aid], lw=1.3,
                            label={'update_norm': f'{SHORT[aid]}', 'upd_rel_norm': f'{SHORT[aid]}',
                                   'upd_cos_s': f'{SHORT[aid]}: cos(-dtheta, g_s)',
                                   'upd_cos_u': f'{SHORT[aid]}: cos(-dtheta, g_u natural)',
                                   'upd_cos_total': f'{SHORT[aid]}: cos(-dtheta, g_s + g~)'}[col])
    if any_:
        axes[0].set_yscale('log'); axes[1].set_yscale('log')
        axes[0].set_ylabel('||dtheta|| (per-step mean, log)'); axes[1].set_ylabel('||dtheta|| / ||theta|| (log)')
        axes[2].set_ylabel('cosine'); axes[2].set_ylim(-0.1, 1)
        for ax in axes:
            ax.set_xlabel('epoch'); ax.grid(alpha=0.3, which='both')
        axes[0].legend(fontsize=7); axes[2].legend(fontsize=6, loc='upper center', bbox_to_anchor=(0.5, -0.17), ncol=2)
        fig.suptitle('Actual optimizer update at the sampled steps: norm (left), relative norm (middle) and '
                     'cos(-dtheta, gradient) (right). REF: epochs 48-74, its V2 diagnostics start after the resume',
                     fontsize=9)
        plots.save(fig, '12', 'update_norm', 'actual parameter update norm and update cosines')
    else:
        plt.close(fig); plots.miss('12', 'update_norm', 'no update rows yet')

    # ---- 13 / 14. offline probe
    ps = off.get('probe_summary')
    if ps is not None and len(ps):
        nck = len(list(dict.fromkeys(ps['ckpt'])))
        fig, ax = plt.subplots(figsize=(max(9.0, 1.6 * nck + 5.5), 4.6))
        cands = ['G0', 'G1', 'G2', 'G2tn', 'G3', 'G4', 'G5', 'G5nr', 'G6']
        cands = [c for c in cands if (ps['candidate'] == c).any()]
        ck = list(dict.fromkeys(ps.sort_values('epoch')['ckpt']))
        w = 0.8 / len(ck)
        for i, c in enumerate(ck):
            d = ps[ps['ckpt'] == c].set_index('candidate')
            ax.bar(np.arange(len(cands)) + i * w, [d['cos_total_v'].get(k, np.nan) for k in cands], width=w,
                   color=plt.cm.viridis(i / max(len(ck) - 1, 1)), label=f'{c} (epoch {int(d["epoch"].iloc[0])})')
        pretty = {'G0': 'G0 no U gradient\n(offline control)', 'G1': 'G1 natural', 'G2': 'G2 aligned',
                  'G2tn': 'G2 total-norm\n(offline control)', 'G3': 'G3 natural orth.', 'G4': 'G4 random orth.',
                  'G5': 'G5 no conflict', 'G5nr': 'G5 norm-restored\n(offline control)', 'G6': 'G6 magnitude'}
        ax.set_xticks(np.arange(len(cands)) + w * (len(ck) - 1) / 2, [pretty[c] for c in cands], fontsize=7.5)
        ax.set_ylim(min(-0.1, float(ps['cos_total_v'].min()) - 0.05), 1.0)
        ax.axhline(0, color='gray', lw=0.6)
        ax.set_ylabel('cos(g_s + g~, g_v)'); ax.legend(fontsize=8); ax.grid(alpha=0.3, axis='y')
        ax.set_title('Offline counterfactual probe: alignment of the total gradient with the validation gradient\n'
                     '(fixed batches from the training pools; mean over batches)')
        plots.save(fig, '13', 'probe_validation_alignment', 'offline G1-G6 validation gradient alignment', key=True)

        # 13b: the paired per-batch differences with their range (figure 13 shows means only)
        ppd = off.get('probe_paired')
        if ppd is not None and len(ppd):
            cks = [c for c in ('early', 'hist20', 'middle', 'late', 'hist60', 'final')
                   if (ppd['ckpt'] == c).any()]
            cb = [c for c in ('G0', 'G3', 'G4', 'G5nr', 'G6') if (ppd['candidate'] == c).any()]
            col = {'G0': 'black', 'G3': COLOR['G3'], 'G4': COLOR['G4'], 'G5nr': COLOR['G5'], 'G6': COLOR['G6']}
            fig, axes = plt.subplots(1, len(cks), figsize=(2.7 * len(cks), 4.4), sharey=True)
            axes = np.atleast_1d(axes)
            for ax, c in zip(axes, cks):
                d = ppd[ppd['ckpt'] == c].set_index('candidate')
                y = np.arange(len(cb))[::-1]
                for yi, cd in zip(y, cb):
                    if cd not in d.index:
                        continue
                    x = d.loc[cd]
                    ax.plot([x['d_cos_min'], x['d_cos_max']], [yi, yi], color=col[cd], lw=2.0, alpha=0.45,
                            solid_capstyle='round')
                    ax.plot(x['d_cos_mean'], yi, 'o', color=col[cd], ms=5.5)
                ax.axvline(0, color='gray', lw=0.7)
                ax.set_yticks(y, cb, fontsize=8.5)
                ax.set_title(f'{c} (epoch {int(d["epoch"].iloc[0])})', fontsize=9)
                ax.grid(alpha=0.3, axis='x')
            lo = float(ppd['d_cos_min'].min()) - 0.03
            hi = float(ppd['d_cos_max'].max()) + 0.03
            for ax in axes:
                ax.set_xlim(lo, hi); ax.set_ylim(-0.6, len(cb) - 0.4)
            axes[0].set_ylabel('cos(g_s + g~, g_v) - cos(g_s + g_u, g_v)\n'
                               'dot: mean over the 10 batches; bar: min to max')
            fig.suptitle('Offline probe: every candidate against the natural U gradient on the same batches\n'
                         '(left of 0: less aligned with the validation gradient than the natural gradient; '
                         'G2 and G2tn have the alignment of G0)', fontsize=10)
            fig.tight_layout()
            plots.save(fig, '13b', 'probe_paired_difference',
                       'paired per-batch differences of the candidates against the natural U gradient', key=True)

        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
        main_ck = 'middle' if (ps['ckpt'] == 'middle').any() else [c for c in ck if not c.startswith('hist')][-1]
        sub = ps[ps['ckpt'] == main_ck].set_index('candidate')
        k = ['G1', 'G3', 'G4']
        axes[0].bar(range(3), [sub.loc[c, 'cos_h_v'] for c in k], color=[COLOR['REF'], COLOR['G3'], COLOR['G4']])
        axes[0].set_xticks(range(3), ['natural g_u\n(G1)', 'natural orthogonal\n(G3)', 'random orthogonal\n(G4)'], fontsize=8)
        axes[0].set_ylabel(f'cos(g~, g_v) at the {main_ck} checkpoint (epoch {int(sub["epoch"].iloc[0])})')
        axes[0].set_ylim(-0.5, 1)
        if done('G3', 'G4', 'REF'):
            axes[1].bar(range(3), [100 * runs[a]['ema'].get(74) for a in ('REF', 'G3', 'G4')],
                        color=[COLOR['REF'], COLOR['G3'], COLOR['G4']])
            axes[1].set_xticks(range(3), ['G1\nREF', 'G3', 'G4']); axes[1].set_ylabel('final EMA Dice (%) at epoch 74')
            axes[1].set_ylim(70, 90)
        else:
            axes[1].text(0.5, 0.5, 'final Dice: G3 / G4 not completed', ha='center', transform=axes[1].transAxes)
        fig.suptitle('Natural / natural-orthogonal / random-orthogonal U gradient: same norm per step, same batches')
        plots.save(fig, '14', 'orthogonal_comparison', 'natural / orthogonal / random gradient comparison', key=True)
    else:
        plots.miss('13', 'probe_validation_alignment', 'offline probe not run')
        plots.miss('14', 'orthogonal_comparison', 'offline probe not run')

    # ---- 15-18. U6-T
    T = ('T1', 'T2', 'T3', 'T4', 'T5', 'T6')
    if all(run_done(data, a) for a in T):
        refc = runs['REF']['ema']
        for num, pair, lo, hi, title in (
                ('15', ('T1', 'T2'), 10, 20, 'Early state (fork at epoch 10), constant LR-M = 0.0568'),
                ('16', ('T3', 'T4'), 34, 44, 'Middle state (fork at epoch 34), constant LR-M = 0.0568'),
                ('17', ('T5', 'T6', 'T3', 'T4'), 34, 44,
                 'Middle state (fork at epoch 34): LR-L = 0.0235 (solid) against LR-M = 0.0568 (dashed)')):

            def curve(aid):
                c = {e: v for e, v in runs[aid]['ema'].items() if lo <= e <= hi}
                return (list(c.keys()), [100 * v for v in c.values()]) if c else None

            if not all(curve(a) for a in pair):
                plots.miss(num, 'u6t', f'{title}: no validated epoch inside the window')
                continue
            fig, ax = plt.subplots(figsize=(7, 4))
            for aid in pair:
                x, y = curve(aid)
                main_pair = aid in pair[:2]
                ax.plot(x, y, color=COLOR[aid], marker='o', ms=4, lw=2.0 if main_pair else 1.1,
                        ls='-' if main_pair else '--', label=LABEL[aid])
            x = [e for e in sorted(refc) if lo <= e <= hi]
            if x:
                ax.plot(x, [100 * refc[e] for e in x], color='black', ls=':', label='REF (native schedule)')
            ax.set_xticks(sorted(set(x).union(*[set(curve(a)[0]) for a in pair])))
            ax.tick_params(axis='x', labelsize=7)
            ax.set_xlabel('epoch'); ax.set_ylabel('EMA validation Dice (%)')
            ax.legend(fontsize=7); ax.grid(alpha=0.3); ax.set_title(title, fontsize=9)
            plots.save(fig, num, {'15': 'u6t_t1_t2', '16': 'u6t_t3_t4', '17': 'u6t_t5_t6'}[num], f'U6-T {title}',
                       key=(num == '16'))
        it = data.get('u6_interactions')
        fig, ax = plt.subplots(figsize=(6, 4))
        g = it.set_index('quantity')['value'] if it is not None and len(it) else pd.Series(dtype=float)
        names = ['delta_early (LR-M)', 'delta_middle (LR-M)', 'delta_LR-L (middle)']
        vals = [100 * g[n] if okval(g.get(n)) else np.nan for n in names]
        ax.bar(range(3), [0 if not okval(v) else v for v in vals], color=['#1f77b4', '#2ca02c', '#9467bd'])
        if not any(okval(v) for v in vals):
            plt.close(fig)
            plots.miss('18', 'u6t_interaction', 'no paired difference of U6-T is available')
            return
        ax.axhline(0, color='gray', lw=0.6)
        ax.set_xticks(range(3), ['early, LR-M\n(T1 - T2)', 'middle, LR-M\n(T3 - T4)', 'middle, LR-L\n(T5 - T6)'])
        ax.set_ylabel('natural minus aligned U gradient\nEMA Dice (points), window end')
        for i, n in enumerate(names):
            if okval(g.get(n)):
                ax.text(i, 100 * g[n], f'{100 * g[n]:+.2f}', ha='center', va='bottom', fontsize=8)
        i_s, i_l = g.get('I_state = delta_middle - delta_early'), g.get('I_LR = delta_LR-M - delta_LR-L')
        ax.set_title('State and learning-rate interaction' + (
            f'\n(I_state {100 * i_s:+.2f}, I_LR {100 * i_l:+.2f} Dice points)' if okval(i_s) and okval(i_l) else ''))
        plots.save(fig, '18', 'u6t_interaction', 'state and LR interaction plot', key=True)
    else:
        for num, name in (('15', 'u6t_t1_t2'), ('16', 'u6t_t3_t4'), ('17', 'u6t_t5_t6'), ('18', 'u6t_interaction')):
            plots.miss(num, name, 'U6-T branches not completed')

    # ---- 19-25 U7-Q (offline; columns of umech_v2_quality.py)
    qc = off.get('quality_checkpoints')
    QF = {
        '19': 'quality_over_training', '20': 'calibration', '21': 'natural_vs_oracle', '22': 'correct_vs_incorrect',
        '23': 'boundary_vs_interior', '24': 'per_organ', '25': 'quality_vs_alignment'}
    lad, pr, cr, cm, pcl, rb, sh = (off.get(k) for k in (
        'quality_grad_ladder', 'quality_grad_parts', 'quality_grad_crops', 'quality_grad_class_mass',
        'quality_per_class', 'quality_reliability', 'quality_shares'))
    if qc is None or not len(qc):
        for num, name in QF.items():
            plots.miss(num, name, 'U7-Q has not been run')
        return
    q = qc.copy()
    q['ep'] = q['epoch'].astype(int)
    q = q.sort_values(['run', 'ep'])
    ck_order = list(dict.fromkeys(q.sort_values('ep')['ckpt']))
    ccol = dict(zip(ck_order, [plt.cm.viridis(i / max(len(ck_order) - 1, 1)) for i in range(len(ck_order))]))

    def by_ck(df, key=None):
        """Mean per checkpoint (rows are per patch), optionally per target / part."""
        keys = ['ckpt', 'ep'] + ([key] if key else [])
        return df.assign(ep=df['epoch'].astype(int)).groupby(keys).mean(numeric_only=True).reset_index()

    def traj(ax, d, y, color, marker, label, ls='-', lw=1.4):
        """Line through the checkpoints of the reference trajectory; the two checkpoints
        of the other same-seed run (hist) are open markers, not on the line."""
        d = d.sort_values('ep')
        h = d['ckpt'].astype(str).str.startswith('hist')
        ax.plot(d.loc[~h, 'ep'], d.loc[~h, y], marker=marker, color=color, ls=ls, lw=lw, label=label)
        if h.any():
            ax.plot(d.loc[h, 'ep'], d.loc[h, y], marker=marker, color=color, ls='none', mfc='white', mec=color,
                    lw=1.0, label='_nolegend_')

    OPEN = dict(marker='o', color='0.35', mfc='white', ls='none')
    OPEN_LAB = 'open marker: checkpoint of the earlier lambda_u = 1.0 run of the same seed'

    # ---- 19. quality over training
    fig, axes = plt.subplots(1, 4, figsize=(15.5, 4.0))
    is_hist = q['ckpt'].astype(str).str.startswith('hist')
    for ax, col, title in ((axes[0], 'dice_teacher', 'pseudo-label Dice of the EMA teacher\n(mean over organs present in '
                            'ground truth or prediction)'), (axes[1], 'sel_precision', 'precision of the conf >= 0.95 mask'),
                           (axes[2], 'bnd_error', 'teacher error at organ boundaries'),
                           (axes[3], 'int_error', 'teacher error in organ interiors')):
        refq = q[~is_hist].sort_values('ep')
        ax.plot(refq['ep'], refq[col], color='0.5', lw=0.9, zorder=1)
        for ck in ck_order:
            d = q[q['ckpt'] == ck]
            hist = str(ck).startswith('hist')
            ax.plot(d['ep'], d[col], marker='o', ms=6, ls='none', color=ccol[ck], mfc='white' if hist else ccol[ck],
                    mec=ccol[ck], label=f'{ck} (epoch {int(d["ep"].iloc[0])})', zorder=3)
        ax.set_xlabel('epoch of the reference trajectory'); ax.set_title(title, fontsize=9); ax.grid(alpha=0.3)
    proto = protocol_dice(data, q)
    if proto:
        axes[0].plot(proto[0], proto[1], marker='x', ms=6, ls='none', color='black',
                     label='validation protocol of the training runs (organ absent from ground truth and '
                           'prediction counts as 0)', zorder=4)
    axes[0].plot([], [], **OPEN, label=OPEN_LAB)
    h_, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h_, l_, fontsize=7, loc='lower center', ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle('U7-Q: pseudo-label quality on the validation set used as a simulated unlabelled set (20 volumes)')
    fig.tight_layout(rect=(0, 0.2, 1, 1))
    plots.save(fig, '19', 'quality_over_training', 'pseudo-label quality over training', key=True)

    # ---- 20. calibration
    if rb is not None and len(rb):
        fig, ax = plt.subplots(figsize=(6.5, 5))
        xs = np.linspace(0, 1, 20)
        ax.plot(xs, xs, color='gray', lw=0.8, label='perfect calibration')
        for ck in ck_order:
            d = rb[(rb['ckpt'] == ck) & (rb['n'] > 0)]
            ax.plot(d['conf'], d['acc'], marker='o', ms=4, color=ccol[ck], label=f'{ck}')
        ax.set_xlabel('confidence (bin mean)'); ax.set_ylabel('accuracy (bin)')
        ax.set_xlim(0.0, 1.0); ax.set_ylim(0, 1.02); ax.legend(fontsize=7); ax.grid(alpha=0.3)
        ax.set_title('Teacher confidence versus correctness (all voxels, 10 equal-width bins)')
        plots.save(fig, '20', 'calibration', 'confidence versus correctness calibration', key=True)
    else:
        plots.miss('20', 'calibration', 'no reliability table')

    # ---- 21. natural vs oracle
    if lad is not None and len(lad):
        m = by_ck(lad, 'target')
        fig, ax = plt.subplots(figsize=(7.5, 4.2))
        for target, col, mk in (('natural', 'black', 'o'), ('half_fixed', '#1f77b4', 's'),
                                ('corrupt_shift', '#d62728', '^'), ('corrupt_permute', '#ff7f0e', 'v')):
            d = m[m['target'] == target]
            if len(d):
                traj(ax, d, 'cos_oracle', col, mk, f'U gradient of target: {target}')
        ax.plot([], [], **OPEN, label=OPEN_LAB)
        ax.axhline(1.0, color='gray', lw=0.6, ls='--')
        ax.set_xlabel('epoch of the reference trajectory')
        ax.set_ylabel('cos(U gradient, true-label gradient)')
        ax.set_ylim(-1, 1.05); ax.legend(fontsize=7); ax.grid(alpha=0.3)
        ax.set_title('U gradient of each target against the true-label (oracle) gradient\n'
                     '(fixed validation patches, mean over 12 patches; no strong augmentation)')
        plots.save(fig, '21', 'natural_vs_oracle', 'natural pseudo-label versus oracle gradient alignment', key=True)
    else:
        plots.miss('21', 'natural_vs_oracle', 'no gradient ladder')

    # ---- 22. correct vs incorrect
    if pr is not None and len(pr) and cr is not None and len(cr):
        m = by_ck(pr, 'part')
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for part, col, mk in (('correct', '#2ca02c', 'o'), ('incorrect', '#d62728', '^')):
            d = m[m['part'] == part]
            traj(axes[0], d, 'norm', col, mk, f'gradient of the {part} selected voxels')
        d = by_ck(lad, 'target')
        d = d[d['target'] == 'natural']
        traj(axes[0], d, 'norm', 'black', 'o', 'natural U gradient (all selected voxels)')
        axes[0].plot([], [], **OPEN, label=OPEN_LAB)
        axes[0].set_yscale('log'); axes[0].set_ylabel('gradient L2 norm (mean over patches, log)')
        axes[0].legend(fontsize=6.5)
        c = by_ck(cr.assign(frac=1 - cr['sel_precision']))
        traj(axes[1], c, 'incorrect_energy_share', '#d62728', 's',
             'squared-norm share carried by the incorrect voxels')
        traj(axes[1], c, 'frac', 'black', 'o', 'incorrect voxels as a share of the selected voxels')
        axes[1].plot([], [], **OPEN, label=OPEN_LAB)
        axes[1].set_yscale('log'); axes[1].set_ylabel('share (mean over patches, log scale)')
        axes[1].legend(fontsize=6.5, loc='center right', framealpha=0.95)
        for ax in axes:
            ax.set_xlabel('epoch of the reference trajectory'); ax.grid(alpha=0.3, which='both')
        axes[0].set_title('correct versus incorrect pseudo-label gradient')
        axes[1].set_title('a few wrong voxels, a large share of the gradient norm?')
        fig.suptitle('Decomposition of the natural U gradient on fixed validation patches (no strong augmentation)')
        fig.tight_layout()
        plots.save(fig, '22', 'correct_vs_incorrect', 'correct versus incorrect pseudo-label gradient norm', key=True)
    else:
        plots.miss('22', 'correct_vs_incorrect', 'no gradient decomposition')

    # ---- 23. boundary vs interior (stacked shares over the three exclusive regions)
    if sh is not None and len(sh):
        s23 = sh.assign(ep=sh['epoch'].astype(int)).sort_values('ep')
        cks, eps_ = list(s23['ckpt']), list(s23['ep'])
        over = s23['over_nat_region'] if 'over_nat_region' in s23 else pd.Series(np.nan, index=s23.index)
        fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))
        bottom_n, bottom_v = np.zeros(len(cks)), np.zeros(len(cks))
        for part, col in (('boundary', '#9467bd'), ('interior', '#2ca02c'), ('background', '#7f7f7f')):
            e_ = np.nan_to_num(100 * s23[f'e_{part}'].values)
            v_ = np.nan_to_num(100 * s23[f'vox_{part}'].values)
            axes[0].bar(range(len(cks)), e_, bottom=bottom_n, color=col, label=f'{part} voxels')
            axes[1].bar(range(len(cks)), v_, bottom=bottom_v, color=col, label=f'{part} voxels')
            bottom_n, bottom_v = bottom_n + e_, bottom_v + v_
        for ax in axes[:2]:
            ax.set_xticks(range(len(cks)), [f'{c}\n(e{e})' for c, e in zip(cks, eps_)], fontsize=7.5)
            ax.set_ylim(0, 100); ax.grid(alpha=0.3, axis='y')
        axes[0].set_ylabel('% of the summed squared part norms')
        axes[0].set_title('gradient norm by region: ||g_k||^2 / sum_j ||g_j||^2', fontsize=9, pad=26)
        axes[0].legend(fontsize=7, loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False)
        axes[1].set_ylabel('% of the selected voxels')
        axes[1].set_title('selected voxels by region', fontsize=9)
        m23 = by_ck(pr, 'part')
        for part, col in (('boundary', '#9467bd'), ('interior', '#2ca02c'), ('background', '#7f7f7f')):
            d = m23[m23['part'] == part]
            traj(axes[2], d, 'cos_oracle', col, 'o', f'U gradient of the {part} voxels', ls='--', lw=1.0)
        nat = by_ck(lad, 'target')
        nat = nat[nat['target'] == 'natural']
        traj(axes[2], nat, 'cos_oracle', 'black', 'o', 'natural U gradient, all selected voxels')
        axes[2].plot([], [], **OPEN, label=OPEN_LAB)
        axes[2].axhline(0, color='gray', lw=0.6)
        axes[2].set_xlabel('epoch of the reference trajectory')
        axes[2].set_ylabel('cos(U gradient, oracle gradient)')
        axes[2].set_ylim(-1, 1.05); axes[2].legend(fontsize=6.5, loc='lower left'); axes[2].grid(alpha=0.3)
        axes[2].set_title('alignment with the oracle gradient by region (mean over 12 patches)', fontsize=9)
        rg = over.dropna()
        fig.suptitle('U7-Q: boundary / interior / background selected voxels and the natural U gradient on fixed '
                     'validation patches (mean over 12 patches)\n'
                     + (f'the summed squared norms of the three regional parts are {rg.min():.2f} to {rg.max():.2f} '
                        'times the squared norm of the natural gradient (cross terms between the parts)' if len(rg)
                        else ''), fontsize=9.5)
        fig.tight_layout()
        plots.save(fig, '23', 'boundary_vs_interior', 'boundary versus interior gradient contribution', key=True)
    else:
        plots.miss('23', 'boundary_vs_interior', 'no gradient decomposition')

    # ---- 24. per-organ
    if pcl is not None and len(pcl):
        last_ck = pcl.sort_values('epoch')['ckpt'].iloc[-1]
        last = pcl[(pcl['ckpt'] == last_ck) & (pcl['class_id'] > 0)].sort_values('class_id')
        fig, axes = plt.subplots(1, 2 if (cm is not None and len(cm)) else 1, figsize=(13 if (cm is not None and len(cm)) else 7, 4.4), squeeze=False)
        axes = axes[0]
        x = np.arange(len(last))
        axes[0].bar(x - 0.2, 100 * last['dice'], width=0.4, color='#1f77b4', label='pseudo-label Dice')
        axes[0].bar(x + 0.2, 100 * last['bnd_error'], width=0.4, color='#9467bd', label='error at organ boundaries')
        axes[0].plot(x, 100 * last['int_error'], 'k.', label='error in organ interiors')
        axes[0].set_xticks(x, last['organ'], rotation=60, fontsize=7, ha='right')
        axes[0].set_ylabel('%'); axes[0].legend(fontsize=7)
        nvol = int(q[q['ckpt'] == last_ck]['n_cases'].iloc[0]) if 'n_cases' in q else 20
        axes[0].set_title(f'per-organ pseudo-label quality, checkpoint {last_ck} (epoch {int(last["epoch"].iloc[0])}; '
                          f'Dice pooled over the {nvol} volumes)', fontsize=9)
        if cm is not None and len(cm):
            g = cm[(cm['class_id'] > 0) & (cm['ckpt'] == last_ck)].groupby('organ')[['ce_correct', 'ce_incorrect']].sum()
            share = 100 * g.sum(1) / g.values.sum()
            axes[1].bar(range(len(share)), share.values, color='#ff7f0e')
            axes[1].set_xticks(range(len(share)), share.index, rotation=60, fontsize=7, ha='right')
            axes[1].set_ylabel('% of the natural U loss mass')
            axes[1].set_title(f'where the natural U loss mass comes from ({last_ck}, summed over the 12 fixed patches)',
                              fontsize=9)
        fig.suptitle('Per-organ diagnostics (U7-Q)')
        fig.tight_layout()
        plots.save(fig, '24', 'per_organ', 'per-organ diagnostics', key=True)
    else:
        plots.miss('24', 'per_organ', 'no per-class table')

    # ---- 25. quality vs alignment
    if lad is not None and len(lad) and cr is not None and len(cr):
        fig, ax = plt.subplots(figsize=(7, 4.6))
        for target, col, mk in (('natural', 'black', 'o'), ('half_fixed', '#1f77b4', 's'),
                                ('corrupt_shift', '#d62728', '^'), ('corrupt_permute', '#ff7f0e', 'v')):
            d = lad[lad['target'] == target]
            ax.scatter(100 * d['target_acc'], d['cos_oracle'], s=14, color=col, marker=mk, alpha=0.6, label=target)
            ax.scatter(100 * d['target_acc'].mean(), d['cos_oracle'].mean(), s=110, color=col, marker='X',
                       edgecolors='black', linewidths=0.6, zorder=5, label=f'mean over patches and checkpoints')
        ax.set_xlabel('accuracy of the target on the selected voxels of the patch (%)')
        ax.set_ylabel('cos(U gradient of the target, true-label gradient)')
        ax.set_ylim(-1, 1.05); ax.grid(alpha=0.3)
        h_, l_ = ax.get_legend_handles_labels()
        ax.legend(h_[0::2] + [h_[1]], l_[0::2] + ['mean over patches and checkpoints (one cross per target)'],
                  fontsize=8)
        n_pts = int(sum((lad['target'] == t).sum() for t in
                        ('natural', 'half_fixed', 'corrupt_shift', 'corrupt_permute')))
        ax.set_title('Pseudo-label quality versus semantic gradient alignment\n'
                     f'({n_pts} points: 4 targets x 12 fixed validation patches x 6 checkpoints; crosses = means)')
        plots.save(fig, '25', 'quality_vs_alignment', 'pseudo-label quality versus semantic gradient alignment', key=True)
    else:
        plots.miss('25', 'quality_vs_alignment', 'no gradient ladder')

    # ---- 26. one AdamW step per candidate gradient at the same state
    sm, gr = data['offline'].get('adam_scale_summary'), data['offline'].get('adam_scale_groups')
    if sm is not None and len(sm) and gr is not None and len(gr):
        sm = sm.sort_values('epoch')
        ticks = [f'{c}\n(epoch {int(e)})' for c, e in zip(sm['ckpt'], sm['epoch'])]
        xs = np.arange(len(sm))
        fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4))
        ax = axes[0]
        for c, lab, col, mk in (('s', 'no U gradient (G0)', 'black', 'x'), ('G2', 'G2 aligned', COLOR['G2'], 's'),
                                ('G3', 'G3 natural orthogonal', COLOR['G3'], '^'),
                                ('G4', 'G4 random orthogonal', COLOR['G4'], 'v'),
                                ('G5', 'G5 conflict removed', COLOR['G5'], 'D'),
                                ('G6', 'G6 fixed ratio', COLOR['G6'], 'o')):
            if f'cos_{c}_vs_natural' in sm.columns:
                ax.plot(xs, sm[f'cos_{c}_vs_natural'], marker=mk, color=col, label=lab, lw=1.4, ms=5)
        ax.set_xticks(xs, ticks, fontsize=8)
        ax.set_ylim(0.8, 1.005)
        ax.set_ylabel('cosine of the step with the step of\nthe natural gradient g_s + g_u')
        ax.grid(alpha=0.3)
        ax.set_title('Same state, one AdamW step: how close each arm\nis to the step of the natural gradient', fontsize=9)
        ax.legend(fontsize=6.8)
        ax = axes[1]
        w = 0.25
        for k, (c, lab, col) in enumerate((('s_x0.1_vs_s', 'g_s x 0.1', '#1f77b4'),
                                           ('s_x10_vs_s', 'g_s x 10', '#d62728'),
                                           ('s_x(1+r)_vs_s', 'g_s x (1 + r)', '#2ca02c'))):
            if f'normratio_{c}' in sm.columns:
                ax.bar(xs + (k - 1) * w, sm[f'normratio_{c}'], width=w, color=col, label=lab)
        ax.axhline(1, color='gray', lw=0.8)
        ax.set_xticks(xs, ticks, fontsize=8)
        ax.set_ylabel('norm of the step / norm of the step of g_s')
        ax.grid(alpha=0.3, axis='y'); ax.legend(fontsize=7)
        ax.set_title('The optimiser does not absorb the scale\nof a gradient in this network', fontsize=9)
        ax = axes[2]
        sh = gr.groupby(['group', 'ckpt'])['share_change_u2'].mean().unstack()
        parts = [q for q in ('enc1', 'enc2', 'enc3', 'enc4', 'bottleneck', 'dec4', 'dec3', 'dec2', 'dec1', 'head')
                 if q in sh.index]
        cks = [c for c in sm['ckpt'] if c in sh.columns]
        mat = np.array([[100 * float(sh.loc[q, c]) for c in cks] for q in parts])
        im = ax.imshow(mat, aspect='auto', cmap='magma_r', vmin=0, vmax=max(1.0, float(mat.max())))
        ax.set_xticks(range(len(cks)), [f'{c}\n(epoch {int(sm[sm["ckpt"] == c]["epoch"].iloc[0])})' for c in cks],
                      fontsize=8)
        ax.set_yticks(range(len(parts)), parts, fontsize=8)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                ax.text(j, i, f'{mat[i, j]:.1f}', ha='center', va='center', fontsize=6.8,
                        color='white' if mat[i, j] > 0.6 * mat.max() else 'black')
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03).set_label('% (mean over the batches)', fontsize=8)
        ax.set_title('Where the U term moves the parameters\n(step of g_s + g_u against the step of g_s alone)', fontsize=9)
        fig.tight_layout()
        plots.save(fig, '26', 'adam_step_same_state',
                   'one AdamW step per candidate gradient at the same state: cosine with the natural step, scale '
                   'sensitivity of the optimiser, share of the step the U term adds per network part', key=True)
    else:
        plots.miss('26', 'adam_step_same_state', 'umech_v2_adam_scale.py has not been run')

    # ---- 27. epsilon regime of the saved optimiser states
    eps = data.get('adam_eps')
    if eps is not None and len(eps) and 'median_sqrt_v' in eps.columns:
        e = eps[(eps['arm'] == 'REF') & eps['median_sqrt_v'].notna()].sort_values('epoch')
        o = eps[(eps['arm'] != 'REF') & eps['median_sqrt_v'].notna()].copy()
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
        ax = axes[0]
        if len(e):
            ax.plot(e['epoch'], e['median_sqrt_v'], 'o-', color='black', label='median over the parameters')
            ax.plot(e['epoch'], e['p90_sqrt_v'], 's', ls='--', color='gray', label='90th percentile')
            ax.plot(e['epoch'], e['p99_sqrt_v'], '^', ls=':', color='silver', label='99th percentile')
        ax.axhline(ADAM_EPS, color='red', lw=1, label='epsilon = 1e-8')
        ax.axhline(100 * ADAM_EPS, color='orange', lw=1, ls='--', label='100 epsilon')
        ax.set_yscale('log')
        ax.set_xlabel('epoch of the reference run')
        ax.set_ylabel('sqrt(v_hat) of the saved AdamW state (log scale)')
        ax.grid(alpha=0.3, which='both'); ax.legend(fontsize=7)
        ax.set_title('Reference run: the second moment sinks\ntowards epsilon as training proceeds', fontsize=9)
        ax = axes[1]
        if len(o):
            o = o.sort_values(['arm', 'label'])
            xo = np.arange(len(o))
            ax.bar(xo, 100 * o['share_sqrt_v_below_100eps'], color=[COLOR.get(a, 'gray') for a in o['arm']], alpha=0.85)
            ax.set_ylim(0, 105)
            ax.set_ylabel('parameters with sqrt(v_hat) < 100 epsilon (%)')
            ok_ = o['step_shrink_by_eps'].notna()
            ax2 = ax.twinx()
            ax2.plot(xo[ok_.values], o.loc[ok_, 'step_shrink_by_eps'], 'k.', ms=7)
            ax2.set_ylim(0.5, 1.05)
            ax2.set_ylabel('step norm with epsilon / without (dots)', color='gray')
            ax.set_xticks(xo, [f'{a}\n(epoch {int(ep)})' if ep == ep and float(ep) >= 0 else str(a)
                               for a, ep in zip(o['arm'], o['epoch'])], fontsize=7)
            ax.grid(alpha=0.3, axis='y')
            ax2.set_xlim(ax.get_xlim())            # the dots sit on the bars
            ax.set_title('Last saved state of each arm (of a running arm: not final)', fontsize=9)
        fig.tight_layout()
        plots.save(fig, '27', 'adam_epsilon_regime',
                   'epsilon regime of the saved optimiser states: second moment of the reference run over training '
                   'and the last saved state of every arm', key=True)
    else:
        plots.miss('27', 'adam_epsilon_regime', 'no saved optimiser state read')

    # ---- 28. the collapse of G6
    r6 = data['runs'].get('G6') or {}
    g6 = r6.get('grad')
    if r6.get('state') == 'done' and g6 is not None and len(g6) and 'grad_norm_l' in g6.columns:
        d = pd.DataFrame({k: pd.to_numeric(g6[k], errors='coerce')
                          for k in ('iter_num', 'grad_norm_l', 'grad_norm_u', 'grad_norm_u_after')
                          if k in g6.columns}).dropna(subset=['iter_num', 'grad_norm_l'])
        x = d['iter_num'] / 500.0
        fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4))
        ax = axes[0]
        for aid, col, lab in (('REF', 'black', 'REF (natural magnitude)'), ('G6', COLOR['G6'], 'G6 (fixed ratio)')):
            ema = (data['runs'].get(aid) or {}).get('ema') or {}
            pts = sorted((k, 100 * v) for k, v in ema.items() if 8 <= k <= 40 and v == v)
            if pts:
                ax.plot([p[0] for p in pts], [p[1] for p in pts], marker='o', ms=3, color=col, label=lab)
        ax.set_xlabel('epoch'); ax.set_ylabel('EMA validation Dice (%)')
        ax.grid(alpha=0.3); ax.legend(fontsize=8)
        ax.set_title('The collapse of G6 and its recovery', fontsize=9)
        ax = axes[1]
        ax.plot(x, d['grad_norm_l'], color='black', lw=0.8, label='||g_s|| at the sampled steps')
        ax.set_yscale('log')
        ax.set_xlabel('epoch'); ax.set_ylabel('||g_s|| (log scale)')
        ax.grid(alpha=0.3, which='both')
        i = d['grad_norm_l'].idxmax()
        ax.annotate(f'iteration {int(d.loc[i, "iter_num"])}\n||g_s|| = {d.loc[i, "grad_norm_l"]:.1f}',
                    xy=(float(x.loc[i]), float(d.loc[i, 'grad_norm_l'])), xytext=(0.3, 0.82),
                    textcoords='axes fraction', arrowprops=dict(arrowstyle='->', color='red'), fontsize=8, color='red')
        ax.legend(fontsize=8)
        ax.set_title('Supervised gradient of G6 along its own run', fontsize=9)
        ax = axes[2]
        if 'grad_norm_u' in d.columns:
            ax.plot(x, d['grad_norm_u'], color=COLOR['G6'], lw=0.8, alpha=0.8, label='||g_u|| natural')
        if 'grad_norm_u_after' in d.columns:
            ax.plot(x, d['grad_norm_u_after'], color='red', lw=0.8, alpha=0.8, label='||g~|| applied (fixed ratio)')
        ax.set_yscale('log')
        ax.set_xlabel('epoch'); ax.set_ylabel('norm of the U gradient (log scale)')
        ax.grid(alpha=0.3, which='both'); ax.legend(fontsize=8)
        ax.set_title('The fixed ratio follows the spike;\nthe natural ratio collapses there', fontsize=9)
        fig.tight_layout()
        plots.save(fig, '28', 'g6_collapse',
                   'G6: the fixed U / S ratio amplifies the U gradient at a spike of the supervised gradient, the '
                   'EMA validation Dice collapses and recovers', key=True)
    else:
        plots.miss('28', 'g6_collapse', 'G6 not completed')


def main(argv=None):
    """Entry point of the pipeline; the writers live in umech_v2_report.py."""
    from semi.experiments import umech_v2_report as R
    return R.main(argv)


if __name__ == '__main__':
    sys.exit(main())
