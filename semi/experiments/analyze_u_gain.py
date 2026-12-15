#!/usr/bin/env python
# analyze_u_gain.py — tables, contrasts and curves for the U-gain study.
#
# Reads every train_u_gain run under <root> and writes to <out> (default
# <root>/results_summary):
#   u_gain_arms.csv        one row per run: the knob that differs + outcomes
#   u_gain_curves.csv      long: EMA / student Dice per validated epoch with the
#                          gaps to the reference arms of the SAME unit
#   u_gain_diag.csv        per run x epoch: U diagnostics joined with the latest
#                          earlier validation and train-fit Dice
#   u_gain_per_class.csv   final per-class Dice gap of each arm vs lu0.1
#   u_gain_report.md       per-setting block tables, the noise floor, the
#                          pre-defined contrasts
#   u_gain_*.png           with --plots
#
# Unit of comparison = (setting, seed, replica). The training loop is NOT
# bit-reproducible — two identical runs differ from iteration 1 on — so a
# variant run again with the same seed (chain: U_GAIN_REPLICA=r2 -> name
# suffix "_r2") is an independent replicate. Every gap is taken within a unit
# (the reference arms carrying the same replica suffix); means are over
# completed units only; the replicate spread of the reference arms is the
# noise floor every contrast has to beat.
import argparse
import glob
import json
import math
import os
import re
import statistics as st
import sys
from collections import defaultdict
from datetime import datetime

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from semi.experiments.common import file_lock as FL  # noqa: E402

EP_RE = re.compile(r'^Ep(\d+)bs\d+_[a-z0-9]+_seed\d+_label\d+$')
REPLICA_RE = re.compile(r'^(.+?)(_r\d+)$')
REF_LO, REF_HI, REF_FLOOR = 'lu0.1', 'lu1.0', 'lu0_nofwd'
REF_ARMS = (REF_FLOOR, REF_LO, 'lu0.5', REF_HI)
DISJOINT_WINDOWS = ['win_0_0.1', 'win_0.1_0.3', 'win_0.3_0.5', 'win_0.5_0.7', 'win_0.7_1.0']
CUMULATIVE_WINDOWS = ['win_0_0.3', 'win_0_0.7', 'win_0.3_1.0']
BLOCKS = [
    ('ref', 'reference arms'),
    ('dose', 'dose-response: lambda_u'),
    ('timing', 'timing: lambda_u = 1.0 inside the window, 0.1 outside'),
    ('quantity', 'quantity vs. quality of the selection'),
    ('source', 'teacher / target source'),
    ('routing', 'class / voxel routing'),
    ('pool', 'unlabeled pool'),
    ('gt', 'arms that need ground truth for the U pool'),
    ('other', 'other'),
]
CONTRASTS = [
    # the gain itself, then the two blocks every later contrast is read against
    ('gain', REF_HI, REF_LO, 'the gain of the study: lambda 1.0 vs 0.1 (TMV2 vs FixMatch weighting)'),
    ('gain', REF_LO, REF_FLOOR, 'lambda 0.1 vs no unsupervised term at all'),
    ('gain', REF_HI, REF_FLOOR, 'lambda 1.0 vs no unsupervised term at all'),
    ('dose', 'lu0.03', REF_LO, 'less than FixMatch: lambda 0.03 vs 0.1'),
    ('dose', 'lu0.3', REF_LO, 'lambda 0.3 vs 0.1'),
    ('dose', 'lu0.5', REF_HI, 'plateau: lambda 0.5 vs 1.0'),
    ('dose', 'lu2', REF_HI, 'plateau: lambda 2 vs 1.0'),
    ('dose', 'lu4', REF_HI, 'overdose: lambda 4 vs 1.0'),
    ('dose', 'lu8', REF_HI, 'overdose: lambda 8 vs 1.0'),
    ('timing', 'win_0_0.3', REF_LO, 'high dose only in the first 30% of training vs lambda 0.1 throughout'),
    ('timing', 'win_0.3_1.0', REF_HI, 'high dose only from 30% of training on vs throughout'),
    ('timing', 'win_0_0.7', REF_HI, 'high dose only until 70% of training vs throughout'),
    ('timing', 'win_0_0.1', REF_LO, 'high dose only in [0, 10%) of training vs lambda 0.1 throughout'),
    ('timing', 'win_0.1_0.3', REF_LO, 'high dose only in [10%, 30%) vs lambda 0.1 throughout'),
    ('timing', 'win_0.3_0.5', REF_LO, 'high dose only in [30%, 50%) vs lambda 0.1 throughout'),
    ('timing', 'win_0.5_0.7', REF_LO, 'high dose only in [50%, 70%) vs lambda 0.1 throughout'),
    ('timing', 'win_0.7_1.0', REF_LO, 'high dose only in [70%, 100%) vs lambda 0.1 throughout'),
    ('mass', 'keep_0.1', REF_LO, 'thin the selection to 10% at lambda=1 vs lambda=0.1'),
    ('mass', 'keep_0.5', 'lu0.5', 'thin the selection to 50% at lambda=1 vs lambda=0.5'),
    ('denominator', 'normsel_0.1', REF_HI, 'mean-over-selected at lambda=0.1 vs FixMatch denominator at lambda=1'),
    ('denominator', 'normsel_0.1', REF_LO, 'mean-over-selected vs FixMatch denominator, both lambda=0.1'),
    ('denominator', 'normsel_1.0', REF_HI, 'mean-over-selected vs FixMatch denominator, both lambda=1'),
    ('threshold', 'mass_2.0_tau0.99', REF_HI, 'twice the weight on a stricter selection'),
    ('threshold', 'mass_0.5_tau0.9', 'lu0.5', 'half the weight on a looser selection'),
    ('teacher', 'teacher_student', REF_HI, 'student (stop-grad) instead of the EMA teacher'),
    ('teacher', 'frozen_f10', REF_HI, 'EMA teacher frozen at 10% of training'),
    ('teacher', 'frozen_f25', REF_HI, 'EMA teacher frozen at 25% of training'),
    ('target', 'sham_perm', REF_FLOOR, 'batch-permuted targets vs no U at all'),
    ('target', 'sham_perm', REF_LO, 'batch-permuted targets vs lambda=0.1'),
    ('target', 'sham_roll', REF_FLOOR, 'half-field rolled targets vs no U at all'),
    ('target', 'sham_roll', REF_LO, 'half-field rolled targets vs lambda=0.1'),
    ('view', 'view_weak', REF_HI, 'no strong-augmentation consistency'),
    ('routing', 'route_nonmastered', REF_HI, 'U only on not-yet-mastered classes (+background)'),
    ('routing', 'route_mastered', REF_LO, 'U only on mastered classes (+background)'),
    ('routing', 'route_small', REF_HI, 'U only on small / hard organs'),
    ('routing', 'route_nobig', REF_HI, 'U off for large / easy organs'),
    ('routing', 'balance', REF_HI, 'class-balanced selection mass'),
    ('routing', 'balance_fg', REF_HI, 'class-balanced foreground, background weight 1'),
    ('routing', 'core_erode1', REF_HI, 'confident core only (pseudo-label boundary eroded)'),
    ('routing', 'band_only1', REF_LO, 'pseudo-label boundary band only'),
    ('pool', 'pool10', REF_HI, '10 unique unlabeled volumes'),
    ('pool', 'pool50', REF_HI, '50 unique unlabeled volumes'),
    ('pool', 'pool200', REF_HI, '200 unique unlabeled volumes'),
    ('pool', 'pool2', REF_HI, '2 unique unlabeled volumes'),
    ('pool', 'pool7', REF_HI, '7 unique unlabeled volumes'),
    ('pool', 'uonL_teacher', REF_FLOOR, 'U on the labelled cases only (teacher targets)'),
    ('pool', 'uonL_gt', REF_FLOOR, 'U on the labelled cases only (true-label targets)'),
    ('oracle', 'gt_oracle', 'gt_teacher', 'true labels instead of pseudo-labels, same GT-labelled pool'),
]


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------

def fnum(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def mean(xs):
    xs = [x for x in xs if x is not None]
    return st.mean(xs) if xs else None


def spread(xs):
    xs = [x for x in xs if x is not None]
    return (min(xs), max(xs)) if xs else (None, None)


def f4(x):
    return '' if x is None else f'{x:.4f}'


def fm(x):
    return '' if x is None else f'{x:+.4f}'


def split_variant(variant):
    """('lu1.0', '') or ('lu1.0', '_r2')."""
    m = REPLICA_RE.match(variant)
    return (m.group(1), m.group(2)) if m else (variant, '')


def block_of(variant):
    variant, _ = split_variant(variant)
    if variant in (REF_LO, REF_HI, REF_FLOOR):
        return 'ref'
    if re.fullmatch(r'lu[0-9.]+', variant):
        return 'dose'
    for pref, name in (('win_', 'timing'), ('tau', 'quantity'), ('mass_', 'quantity'),
                       ('soft_', 'quantity'), ('keep_', 'quantity'), ('normsel_', 'quantity'),
                       ('teacher_', 'source'), ('frozen_', 'source'), ('sham_', 'source'),
                       ('view_', 'source'), ('route_', 'routing'), ('balance', 'routing'),
                       ('core_', 'routing'), ('band_', 'routing'), ('pool', 'pool'),
                       ('uonL_', 'pool'), ('gt_', 'gt')):
        if variant.startswith(pref):
            return name
    return 'other'


def read_csv(path, keys):
    """CSV de-duplicated on `keys` (LAST row wins: a --resume may re-run
    epochs). None when the file is missing or has no data row."""
    import pandas as pd
    if not os.path.exists(path):
        return None
    try:
        df = pd.read_csv(path)
    except Exception:
        return None
    if df is None or len(df) == 0:
        return None
    return df.drop_duplicates(subset=keys, keep='last').sort_values(keys[0])


def gap_open(curve, ref, thr):
    """First validated epoch from which |curve - ref| >= thr on every later
    validated epoch (None when the gap never persists to the end)."""
    ks = sorted(set(curve) & set(ref))
    last_below = None
    for k in ks:
        if abs(curve[k] - ref[k]) < thr:
            last_below = k
    if not ks or last_below == ks[-1]:
        return None
    after = [k for k in ks if last_below is None or k > last_below]
    return after[0]


# ---------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------

def load_run(run_dir, seed, variant, thr):
    def js(name):
        p = os.path.join(run_dir, name)
        if not os.path.exists(p):
            return {}
        try:
            with open(p) as fh:
                return json.load(fh)
        except Exception:
            return {}
    cfg = js('config_effective.json')
    spec = cfg.get('u_term_spec') or {}
    eff = cfg.get('args_effective') or {}
    summary = js('experiment_summary.json')
    m = EP_RE.match(os.path.basename(os.path.dirname(run_dir)))
    base, rep = split_variant(variant)
    r = dict(
        dir=run_dir, setting=eff.get('dataset', 'unknown'), seed=seed,
        variant=variant, base=base, replica=rep, block=block_of(variant),
        status=('COMPLETED' if summary.get('status') == 'completed'
                else summary.get('status') or 'UNKNOWN'),
        total_epochs=int(m.group(1)) if m else None,
        lambda_u=spec.get('lambda_u'), lambda_hi=spec.get('schedule_hi'),
        schedule=spec.get('schedule'),
        bounds=':'.join(map(str, spec.get('schedule_bounds') or [])),
        tau=spec.get('tau'), select_mode=spec.get('select_mode'), balance=spec.get('balance'),
        keep_frac=spec.get('keep_frac'), norm=spec.get('norm'), teacher=spec.get('teacher'),
        freeze_epoch=spec.get('freeze_epoch'), targets=spec.get('targets'),
        student_view=spec.get('student_view'), class_mode=spec.get('class_mode'),
        class_ids=','.join(map(str, spec.get('class_ids') or [])),
        boundary_mode=spec.get('boundary_mode'),
        names_from=eff.get('u_names_from', 'train_u'), pool_size=eff.get('u_pool_size', 0),
        val_every=eff.get('val_every', 1),
        curve_ema={}, curve_student={}, per_class_ema={}, train_ema={}, train_student={},
    )
    val = read_csv(os.path.join(run_dir, 'validation_curve.csv'), ['epoch', 'model'])
    if val is not None:
        for _, row in val.iterrows():
            e = int(row['epoch'])
            if row['model'] == 'ema':
                r['curve_ema'][e] = fnum(row['mdice'])
                r['per_class_ema'][e] = {c[len('dice_c'):]: fnum(row[c]) for c in val.columns
                                         if c.startswith('dice_c')}
            elif row['model'] == 'student':
                r['curve_student'][e] = fnum(row['mdice'])
    tra = read_csv(os.path.join(run_dir, 'train_eval_metrics.csv'), ['epoch', 'model'])
    if tra is not None:
        for _, row in tra.iterrows():
            (r['train_ema'] if row['model'] == 'ema' else r['train_student'])[int(row['epoch'])] = fnum(row['mdice'])
    dia = read_csv(os.path.join(run_dir, 'u_epoch_diagnostics.csv'), ['epoch'])
    curve = {k: v for k, v in r['curve_ema'].items() if v is not None}
    r['val_epochs'] = sorted(curve)
    r['final_epoch'] = r['val_epochs'][-1] if curve else None
    r['final_ema'] = curve[r['final_epoch']] if curve else None
    r['best_ema'] = max(curve.values()) if curve else None
    sc = {k: v for k, v in r['curve_student'].items() if v is not None}
    r['final_student'] = sc[max(sc)] if sc else None
    r['best_student'] = max(sc.values()) if sc else None
    r['thr'] = thr
    return r, dia


def collect_runs(root, thr):
    runs = []
    for ep_dir in sorted(glob.glob(os.path.join(root, 'train_u_gain', 'Ep*'))):
        m = re.search(r'_seed(\d+)_label(\d+)$', os.path.basename(ep_dir))
        if not m:
            continue
        for run_dir in sorted(glob.glob(os.path.join(ep_dir, 'thresh*_ug_*'))):
            name = re.sub(r'^thresh[0-9.]+_', '', os.path.basename(run_dir))
            variant = re.sub(r'^ug_[A-Z0-9]+_s\d+_', '', name)
            if not variant or variant == name:
                continue
            try:
                r, dia = load_run(run_dir, int(m.group(1)), variant, thr)
                r['diag'] = dia
                runs.append(r)
            except Exception as e:      # a half-written run must not sink the report
                print(f'[analyze_u_gain] skip {run_dir}: {e!r}')
    return runs


def complete(r):
    return r['status'] == 'COMPLETED' and r['final_ema'] is not None


def diag_at(r, col, frac):
    d = r['diag']
    if d is None or col not in d.columns or not r['total_epochs']:
        return None
    row = d.iloc[(d['epoch'] - frac * (r['total_epochs'] - 1)).abs().idxmin()]
    return fnum(row[col])


# ---------------------------------------------------------------------------
# per-run outcomes
# ---------------------------------------------------------------------------

def outcomes(runs, thr):
    by_key = {(r['setting'], r['seed'], r['variant']): r for r in runs}
    arm_rows, curve_rows, diag_rows, class_rows = [], [], [], []
    for r in runs:
        rep = r['replica']
        refs = {tag: by_key.get((r['setting'], r['seed'], name + rep)) for tag, name in
                (('lu0.1', REF_LO), ('lu1.0', REF_HI), ('lu0_nofwd', REF_FLOOR))}
        row = {k: r[k] for k in ('setting', 'seed', 'variant', 'base', 'replica', 'block',
                                 'status', 'lambda_u', 'lambda_hi', 'schedule', 'bounds',
                                 'tau', 'select_mode', 'balance', 'keep_frac', 'norm',
                                 'teacher', 'freeze_epoch', 'targets', 'student_view',
                                 'class_mode', 'class_ids', 'boundary_mode', 'names_from',
                                 'pool_size', 'val_every', 'total_epochs', 'final_epoch',
                                 'final_ema', 'best_ema', 'final_student', 'best_student')}
        row['n_val_epochs'] = len(r['val_epochs'])
        row['diagnostic_only'] = r['names_from'] == 'val'
        row['gap_threshold'] = thr
        base, hi = refs['lu0.1'], refs['lu1.0']
        for tag, ref in refs.items():
            if ref is None or not ref['curve_ema'] or not r['curve_ema']:
                continue
            ks = sorted(set(r['curve_ema']) & set(ref['curve_ema']))
            if not ks:
                continue
            if ks[-1] == r['final_epoch']:
                row[f'd_final_vs_{tag}'] = r['curve_ema'][ks[-1]] - ref['curve_ema'][ks[-1]]
            row[f'd_auc_vs_{tag}'] = mean([r['curve_ema'][k] - ref['curve_ema'][k] for k in ks])
            row[f'gap_open_vs_{tag}'] = gap_open(r['curve_ema'], ref['curve_ema'], thr)
        if r['final_epoch'] is not None and base is not None and hi is not None \
                and r['final_epoch'] in base['curve_ema'] and r['final_epoch'] in hi['curve_ema']:
            span = hi['curve_ema'][r['final_epoch']] - base['curve_ema'][r['final_epoch']]
            if abs(span) > thr:
                row['share_of_gain'] = (r['final_ema'] - base['curve_ema'][r['final_epoch']]) / span
        for col, name in (('grad_share_u', 'grad_share_u'), ('sel_rate', 'sel_rate'),
                          ('entropy_mean', 'entropy'), ('conf_mean', 'conf'),
                          ('agree_all', 'agree_all'), ('pseudo_fg_frac', 'pseudo_fg_frac')):
            for frac, tag in ((0.1, 'p10'), (0.5, 'p50'), (0.9, 'p90')):
                row[f'{name}_{tag}'] = diag_at(r, col, frac)
        if r['diag'] is not None and 'grad_share_u' in r['diag'].columns:
            row['grad_share_u_mean'] = mean([fnum(x) for x in r['diag']['grad_share_u']])
        if r['train_ema'] and r['final_epoch'] is not None:
            te = max(r['train_ema'])
            if te in r['curve_ema']:
                row['train_ema_final'] = r['train_ema'][te]
                row['train_minus_val_ema'] = r['train_ema'][te] - r['curve_ema'][te]
        arm_rows.append(row)

        head = dict(setting=r['setting'], seed=r['seed'], variant=r['variant'],
                    base=r['base'], replica=r['replica'])
        for e in sorted(r['curve_ema']):
            cr = {**head, 'epoch': e, 'mdice_ema': r['curve_ema'][e],
                  'mdice_student': r['curve_student'].get(e), 'train_mdice_ema': r['train_ema'].get(e)}
            for tag, ref in refs.items():
                if ref is not None and e in ref['curve_ema']:
                    cr[f'd_vs_{tag}'] = r['curve_ema'][e] - ref['curve_ema'][e]
            curve_rows.append(cr)
        if base is not None and r['final_epoch'] in r['per_class_ema'] \
                and base['final_epoch'] in base['per_class_ema']:
            for cid, v in sorted(r['per_class_ema'][r['final_epoch']].items()):
                bv = base['per_class_ema'][base['final_epoch']].get(cid)
                class_rows.append({**head, 'class_id': cid, 'dice': v, 'dice_lu01': bv,
                                   'd_vs_lu01': (v - bv) if (v is not None and bv is not None) else None})
        if r['diag'] is not None:
            for _, d in r['diag'].iterrows():
                e = int(d['epoch'])
                ve = max([k for k in r['curve_ema'] if k <= e], default=None)
                te = max([k for k in r['train_ema'] if k <= e], default=None)
                rec = {**head, 'epoch': e, 'mdice_ema': r['curve_ema'].get(ve),
                       'train_mdice_ema': r['train_ema'].get(te)}
                for c in r['diag'].columns:
                    if c != 'epoch':
                        rec[c] = fnum(d[c])
                if rec['mdice_ema'] is not None and rec['train_mdice_ema'] is not None:
                    rec['train_minus_val_ema'] = rec['train_mdice_ema'] - rec['mdice_ema']
                diag_rows.append(rec)
    return arm_rows, curve_rows, diag_rows, class_rows


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------

def noise_floor(groups):
    """(per-(arm, seed) replicate finals, largest within-seed replicate range,
    largest between-seed range of the first runs)."""
    per_arm_seed = defaultdict(dict)
    worst = None
    for base in REF_ARMS:
        for r in groups.get(base, []):
            per_arm_seed[(base, r['seed'])][r['replica'] or '_r1'] = r['final_ema']
        for (b, _), vals in per_arm_seed.items():
            if b == base and len(vals) > 1:
                rng = max(vals.values()) - min(vals.values())
                worst = rng if worst is None else max(worst, rng)
    between = None
    for base in (REF_LO, REF_HI):
        _, hi_ = spread([r['final_ema'] for r in groups.get(base, []) if r['replica'] == ''])
        lo, _ = spread([r['final_ema'] for r in groups.get(base, []) if r['replica'] == ''])
        seeds = {r['seed'] for r in groups.get(base, []) if r['replica'] == ''}
        if lo is not None and len(seeds) > 1:
            between = (hi_ - lo) if between is None else max(between, hi_ - lo)
    return per_arm_seed, worst, between


def write_report(runs, arm_rows, class_rows, out, thr, root):
    done = [r for r in runs if complete(r)]
    by_key = {(r['setting'], r['seed'], r['variant']): r for r in runs}
    arm_by = {(x['setting'], x['seed'], x['variant']): x for x in arm_rows}
    lines = [f'# U-gain study — where the unsupervised gain comes from (generated {datetime.now():%F %T})', '',
             f'root: `{root}` · runs found: {len(runs)} (completed {len(done)}, '
             f'in progress / interrupted {len(runs) - len(done)}) · gap threshold {thr}', '',
             'Unit of comparison = (setting, seed, replica). Every gap is taken inside a unit: an arm '
             'named `x_r2` is compared with the reference arms `lu0.1_r2` etc. "gap-open" = first '
             'validated epoch from which the EMA Dice gap stays >= the threshold to the end of '
             'training (blank = it never does). Means are over completed units; [min..max] over units.', '']
    for setting in sorted({r['setting'] for r in runs}):
        all_here = [r for r in runs if r['setting'] == setting]
        rs = [r for r in done if r['setting'] == setting]
        lines += [f'## {setting} — {len(rs)} completed of {len(all_here)} runs', '']
        if not rs:
            lines += ['_(no completed run yet)_', '']
            continue
        units = sorted({(r['seed'], r['replica']) for r in rs})
        lines += ['units (seed, replica): ' + ', '.join(f'{s}{rp or "_r1"}' for s, rp in units), '']
        groups = defaultdict(list)
        for r in rs:
            groups[r['base']].append(r)

        def arm_stat(base, key):
            """(mean over units, n) of one arms-table field of variant `base`."""
            xs = [arm_by[(setting, sd, base + rp)].get(key) for sd, rp in units
                  if (setting, sd, base + rp) in arm_by]
            xs = [x for x in xs if x is not None]
            return (st.mean(xs) if xs else None), len(xs)

        # --- noise floor: the same seed run again -------------------------------
        per_arm_seed, worst, between = noise_floor(groups)
        lines += ['### Noise floor — the reference arms run again with the same seed', '',
                  '| arm | seed | final EMA per replicate (r1 = first run) | within-seed range |',
                  '|---|---|---|---|']
        for (base, sd), vals in sorted(per_arm_seed.items()):
            if len(vals) < 2:
                continue
            rng = max(vals.values()) - min(vals.values())
            lines.append(f"| {base} | {sd} | "
                         + ', '.join(f'{k}: {v:.4f}' for k, v in sorted(vals.items()))
                         + f" | {rng:.4f} |")
        lines += ['', 'largest within-seed replicate range of the reference arms: '
                  + ('_no replicate yet (profile `noise`)_' if worst is None else f'**{worst:.4f}**')
                  + ' · largest between-seed range (first runs): '
                  + ('_one seed only_' if between is None else f'{between:.4f}'), '',
                  'A contrast whose |paired delta| stays below the replicate range is not evidence.', '']

        # --- reference arms ------------------------------------------------------
        lines += ['### Reference arms (EMA Dice)', '',
                  '| arm | n | final | best | final [min..max] | gap-open vs lu0.1 | mean U grad share '
                  '| sel_rate @10/50/90% (first unit) | train−val @end |',
                  '|---|---|---|---|---|---|---|---|---|']
        for base in REF_ARMS:
            g = groups.get(base)
            if not g:
                continue
            lo, hi_ = spread([r['final_ema'] for r in g])
            gopen, _ = arm_stat(base, 'gap_open_vs_lu0.1')
            gs, _ = arm_stat(base, 'grad_share_u_mean')
            tv, ntv = arm_stat(base, 'train_minus_val_ema')
            a0 = arm_by[(setting, g[0]['seed'], g[0]['variant'])]
            sr = '/'.join('' if a0.get(f'sel_rate_{t}') is None
                          else f"{a0[f'sel_rate_{t}']:.2f}" for t in ('p10', 'p50', 'p90'))
            lines.append(f"| {base} | {len(g)} | {f4(mean([r['final_ema'] for r in g]))} "
                         f"| {f4(mean([r['best_ema'] for r in g]))} | {lo:.4f}..{hi_:.4f} "
                         f"| {'' if gopen is None else format(gopen, '.0f')} "
                         f"| {'' if gs is None else format(gs, '.3g')} | {sr} | {fm(tv)}"
                         f"{' (n=%d)' % ntv if ntv != len(g) else ''} |")
        lines.append('')

        # --- blocks ------------------------------------------------------------------
        gap_cells = ('d_final_vs_lu0.1', 'd_final_vs_lu1.0', 'd_final_vs_lu0_nofwd', 'd_auc_vs_lu0.1')
        for blk, title in BLOCKS:
            bases = sorted(b for b in groups if block_of(b) == blk)
            if not bases or blk == 'ref':
                continue
            lines += [f'### {title}', '',
                      '| arm | n | final EMA | [min..max] | Δfinal vs lu0.1 | Δ vs lu1.0 '
                      '| Δ vs lu0_nofwd | ΔAUC vs lu0.1 | gap-open vs lu0.1 '
                      '| share of (lu1.0−lu0.1) |',
                      '|---|---|---|---|---|---|---|---|---|---|']
            for base in bases:
                g = groups[base]
                lo, hi_ = spread([r['final_ema'] for r in g])
                gopen, _ = arm_stat(base, 'gap_open_vs_lu0.1')
                sh, _ = arm_stat(base, 'share_of_gain')
                lines.append(f"| {base} | {len(g)} | {f4(mean([r['final_ema'] for r in g]))} "
                             f"| {lo:.4f}..{hi_:.4f} | "
                             + ' | '.join(fm(arm_stat(base, k)[0]) for k in gap_cells)
                             + f" | {'' if gopen is None else format(gopen, '.0f')} | "
                             f"{'' if sh is None else format(sh, '+.2f')} |")
            lines.append('')

        # --- contrasts -------------------------------------------------------------------
        lines += ['### Pre-defined contrasts (final EMA Dice; paired within a unit)', '',
                  '| question | arm | reference | arm mean | ref mean | paired Δ | paired Δ [min..max] | n '
                  '| abs(Δ) ≥ noise floor | what it tests |',
                  '|---|---|---|---|---|---|---|---|---|---|']
        for q, a, b, what in CONTRASTS:
            pairs = []
            for sd, rp in units:
                ra, rb = by_key.get((setting, sd, a + rp)), by_key.get((setting, sd, b + rp))
                if ra is not None and rb is not None and complete(ra) and complete(rb):
                    pairs.append((ra['final_ema'], rb['final_ema']))
            if not pairs:
                continue
            ds = [x - y for x, y in pairs]
            lo, hi_ = spread(ds)
            verdict = '_no replicate yet_' if worst is None else (
                '**yes**' if abs(mean(ds)) >= worst else 'below')
            lines.append(f"| {q} | {a} | {b} | {mean([x for x, _ in pairs]):.4f} "
                         f"| {mean([y for _, y in pairs]):.4f} | {mean(ds):+.4f} | {lo:+.4f}..{hi_:+.4f} "
                         f"| {len(pairs)} | {verdict} | {what} |")
        lines.append('')

        # --- per-class final gap of lu1.0 ----------------------------------------------
        per = defaultdict(list)
        for c in class_rows:
            if c['setting'] == setting and c['base'] == REF_HI and c['d_vs_lu01'] is not None:
                per[int(c['class_id'])].append(c['d_vs_lu01'])
        if per:
            lines += [f'### Per-class final Dice gap, {REF_HI} − {REF_LO} (mean over units, Dice points)', '',
                      '| class | ' + ' | '.join(str(k) for k in sorted(per)) + ' |',
                      '|---|' + '---|' * len(per)]
            lines.append('| Δ | ' + ' | '.join(f'{mean(per[k]) * 100:+.1f}' for k in sorted(per)) + ' |')
            lines.append('')
    with open(os.path.join(out, 'u_gain_report.md'), 'w') as fh:
        fh.write('\n'.join(lines) + '\n')


def plot_all(curve_rows, diag_rows, out):
    import pandas as pd
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    cur = pd.DataFrame(curve_rows)
    if not len(cur):
        return
    for setting, g in cur.groupby('setting'):
        tag = re.sub(r'[^A-Za-z0-9]+', '_', setting)

        def panel(ax, bases, col, title):
            for v in bases:
                s = g[g['base'] == v]
                if len(s):
                    m = s.groupby('epoch')[col].mean()
                    ax.plot(m.index, m.values, label=v)
            ax.set_title(title, fontsize=10)
            ax.set_xlabel('epoch')
            ax.grid(alpha=0.3)
            if ax.get_legend_handles_labels()[0]:
                ax.legend(fontsize=7)

        fig, ax = plt.subplots(figsize=(8, 5))
        panel(ax, [REF_FLOOR, 'lu0.03', REF_LO, 'lu0.3', 'lu0.5', REF_HI, 'lu2', 'lu4', 'lu8'],
              'mdice_ema', f'{setting}: dose-response (EMA Dice)')
        fig.tight_layout()
        fig.savefig(os.path.join(out, f'u_gain_dose_{tag}.png'), dpi=130)
        plt.close(fig)

        disjoint = [v for v in DISJOINT_WINDOWS if (g['base'] == v).any()]
        cumulative = [v for v in CUMULATIVE_WINDOWS if (g['base'] == v).any()]
        if disjoint or cumulative:
            fig, axes = plt.subplots(1, 2, figsize=(14, 5))
            panel(axes[0], disjoint, 'd_vs_lu0.1', 'disjoint windows — EMA gap vs lu0.1')
            panel(axes[1], cumulative, 'd_vs_lu0.1', 'cumulative windows — EMA gap vs lu0.1')
            fig.suptitle(setting)
            fig.tight_layout()
            fig.savefig(os.path.join(out, f'u_gain_timing_{tag}.png'), dpi=130)
            plt.close(fig)

        dg = pd.DataFrame([d for d in diag_rows if d['setting'] == setting])
        if len(dg):
            fig, axes = plt.subplots(2, 3, figsize=(16, 8))
            for ax, (col, ttl) in zip(axes.ravel(), (('sel_rate', 'selection rate (conf >= tau)'),
                                                      ('grad_share_u', 'U share of squared gradient norm'),
                                                      ('entropy_mean', 'teacher entropy (nats)'),
                                                      ('agree_all', 'student-teacher agreement'),
                                                      ('train_mdice_ema', 'train-fit Dice (EMA)'),
                                                      ('mdice_ema', 'val Dice (EMA)'))):
                if col not in dg.columns:
                    continue
                for v in (REF_FLOOR, REF_LO, 'lu0.5', REF_HI, 'lu4'):
                    s = dg[dg['base'] == v]
                    if len(s):
                        m = s.groupby('epoch')[col].mean()
                        ax.plot(m.index, m.values, label=v)
                ax.set_title(ttl, fontsize=10)
                ax.set_xlabel('epoch')
                ax.grid(alpha=0.3)
                if ax.get_legend_handles_labels()[0]:
                    ax.legend(fontsize=7)
            fig.suptitle(f'{setting}: U diagnostics along training')
            fig.tight_layout()
            fig.savefig(os.path.join(out, f'u_gain_diag_{tag}.png'), dpi=130)
            plt.close(fig)


def _write_all(root, out, thr, plots):
    """Everything main() writes; called under the results_summary writer lock."""
    import pandas as pd
    runs = collect_runs(root, thr)
    arm_rows, curve_rows, diag_rows, class_rows = outcomes(runs, thr)
    pd.DataFrame(curve_rows).to_csv(os.path.join(out, 'u_gain_curves.csv'), index=False)
    pd.DataFrame(diag_rows).to_csv(os.path.join(out, 'u_gain_diag.csv'), index=False)
    pd.DataFrame(class_rows).to_csv(os.path.join(out, 'u_gain_per_class.csv'), index=False)
    if arm_rows:
        pd.DataFrame(arm_rows).to_csv(os.path.join(out, 'u_gain_arms.csv'), index=False)
    write_report(runs, arm_rows, class_rows, out, thr, root)
    if plots:
        try:
            plot_all(curve_rows, diag_rows, out)
        except Exception as e:        # plots are a convenience; never fatal
            print(f'[analyze_u_gain] plots skipped: {e!r}')
    return runs, arm_rows


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', default=os.path.join(os.environ.get("OPENSSSS_CKPT") or os.path.abspath("checkpoints"), 'TM_Mechanism_V2'))
    ap.add_argument('--out', default=None, help='default <root>/results_summary')
    ap.add_argument('--gap_threshold', type=float, default=0.005,
                    help='EMA Dice gap that counts as "opened" (default 0.005)')
    ap.add_argument('--plots', action='store_true', default=False)
    args = ap.parse_args()
    out = args.out or os.path.join(args.root, 'results_summary')
    os.makedirs(out, exist_ok=True)

    with FL.exclusive(FL.writer_lock(out)):    # the record and the collector write here too
        runs, arm_rows = _write_all(args.root, out, args.gap_threshold, args.plots)
    done = sum(complete(r) for r in runs)
    print(f'[analyze_u_gain] runs={len(runs)} completed={done} -> {out}')
    for p in ('u_gain_arms.csv', 'u_gain_curves.csv', 'u_gain_diag.csv', 'u_gain_per_class.csv', 'u_gain_report.md'):
        print('  -', os.path.join(out, p))


if __name__ == '__main__':
    main()
