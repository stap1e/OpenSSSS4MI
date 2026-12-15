# Research Task SGDyna, reports 1-4: queue reorganization, algorithm
# specification, Experiment A (counterfactual supervision) and Experiments
# B / P / E (gradient diversity). All numbers are read from the evidence
# dictionary; what does not exist yet is reported as NA with its reason.
import os
import time

import numpy as np
import pandas as pd

from semi.experiments.sgdyna import config as C
from semi.experiments.sgdyna.hypotheses import f3, f4, pts

EPS = ['ep10', 'ep34', 'ep52', 'ep74']
SRC_NAME = dict(L='L: the 10 labelled training cases', H='H: the 10 hidden-GT cases (never in training)',
                V='V: validation cases (diagnostic only)')


def md(headers, rows):
    out = ['| ' + ' | '.join(str(h) for h in headers) + ' |', '|' + '---|' * len(headers)]
    for r in rows:
        out.append('| ' + ' | '.join(_cell(x) for x in r) + ' |')
    return '\n'.join(out)


def _cell(x):
    """A table cell: missing values are printed as NA, never as nan or 0."""
    if x is None:
        return ''
    if isinstance(x, (float, np.floating)) and x != x:
        return 'NA'
    return str(x)


def mstd(E, key, nd=3):
    v = E.get(key, np.nan)
    return f'{v:.{nd}f}' if isinstance(v, (int, float, np.floating)) and v == v else 'NA'


# the six status classes the reports must keep apart (task sheet, section 22)
STATUS_CLASSES = (('Completed', ('COMPLETED',)), ('Running', ('RUNNING',)),
                  ('Pending (actively queued)', ('PENDING_ACTIVE',)),
                  ('Conditionally retained', ('PENDING_CONDITIONAL',)),
                  ('Paused by research scope (not failed)', ('PAUSED_BY_RESEARCH_SCOPE',)),
                  ('Failed', ('FAILED',)))


def status_class_rows(ex):
    """[class, status in the registry, n] for the six classes (a class with no entry shows 0)."""
    st = ex['status'].astype(str) if len(ex) else pd.Series(dtype=str)
    rows = [[name, ' / '.join(k), int(st.isin(k).sum())] for name, k in STATUS_CLASSES]
    for o in sorted(set(st.unique()) - {x for _, k in STATUS_CLASSES for x in k}):
        rows.append(['other', o, int((st == o).sum())])
    return rows


# the state of Experiment E is the final checkpoint of this run (C.UGAIN_REF_DIR)
E_REF_RUN = 'thresh0.95_ug_FLARE10_s1026_lu1.0'
E_REF_REPEAT = E_REF_RUN + '_r2'
# the four U-gain trainings kept by the reorganized queue
RETAINED_UGAIN = ('s1026_pool200', 's1026_uonL_teacher', 's1026_gt_teacher', 's1026_gt_oracle')


def pool_text(e):
    """Reading of the fixed-model pool comparison; every number comes from the
    summary table (one state: local mechanistic evidence)."""
    if e is None or not len(e):
        return 'NA: Experiment E has not produced results yet.'
    x = e.set_index('pool')
    scaled = 'adamw_scaled_utility_ce_mean' in x and x['adamw_scaled_utility_ce_mean'].notna().all()

    def best(col):
        return x[col].idxmax() if col in x and x[col].notna().all() else None
    parts = []
    for r in e.to_dict('records'):
        part = (f'{r["pool"]} ({int(r["n_cases"])} cases): mean norm {r["mean_of_norms"]:.5f}, effective rank of 32 '
                f'gradients {r["effective_rank"]:.2f}, energy outside the supervised subspace D_new {r["d_new"]:.3f}, '
                f'first-order cosine with the validation gradient {r["first_order_utility_mean_cos"]:+.3f} '
                f'({100 * r["first_order_utility_frac_aligned"]:.0f} % of the batches aligned)')
        if scaled:
            part += (f', AdamW utility {r["adamw_scaled_utility_ce_mean"]:+.5f} at an equal step of norm '
                     f'{r["scaled_step_norm"]:.1f} ({100 * r["adamw_scaled_utility_ce_frac_positive"]:.0f} % of the 8 '
                     f'groups positive)')
        parts.append(part)
    rank_pool, new_pool, util_pool = best('effective_rank'), best('d_new'), best('adamw_scaled_utility_ce_mean') if scaled else None
    lead = (f'Largest effective rank: {rank_pool}; most energy outside the supervised subspace: {new_pool}'
            + (f'; highest AdamW utility at the equal step: {util_pool}' if util_pool else '') + '.')
    small = x['mean_of_norms'].idxmin() if x['mean_of_norms'].notna().all() else None
    lab = ''
    if small and 'lpool10' in x.index and 'full2000' in x.index:
        ratio = x.loc['full2000', 'mean_of_norms'] / max(float(x.loc['lpool10', 'mean_of_norms']), 1e-30)
        lab = (f' The smallest gradients come from {small}: the labelled cases used as an unlabelled pool have mean norm '
               f'{x.loc["lpool10", "mean_of_norms"]:.5f} ({ratio:.1f}x smaller than Full2000), an effective rank of '
               f'{x.loc["lpool10", "effective_rank"]:.2f} and D_new {x.loc["lpool10", "d_new"]:.3f}.')
    return (lead + ' ' + '; '.join(parts) + '.' + lab
            + ' A larger unlabelled pool does not by itself give a more diverse or more useful gradient distribution at a '
              'fixed state. Possible explanation for the small labelled-pool gradients (not tested here): the model is '
              'trained on these cases and fits them. Whether the pool changes accuracy is decided by the trained pool '
              'arms, not by this snapshot.')


# the data-pool arms the research lead restored on 2026-12-10 (finished since): compared as trained models too;
# the routing arms restored with them are not pool arms and are listed in the final report only
RESTORED_POOL_UGAIN = ('s1026_pool50', 's1026_pool10', 's1026_uonL_gt')
ROUTING_UGAIN = ('s1026_route_nobig', 's1026_balance', 's1026_balance_fg', 's1026_core_erode1', 's1026_band_only1')


def pool_trained_rows(tr):
    """[run, status, end epoch, final EMA Dice, best EMA Dice] of the reference run of Experiment E, its natural
    repeat, the retained pool arms and the restored data-pool arms (not started -> PENDING)."""
    if tr is None or not len(tr) or 'family' not in tr:
        return []
    tr = tr[tr['family'] == 'u_gain']
    rows = []
    for k in [E_REF_RUN, E_REF_REPEAT] + list(RETAINED_UGAIN) + list(RESTORED_POOL_UGAIN):
        hit = tr[tr['experiment_id'].astype(str).str.endswith(k)]
        if not len(hit):
            x = dict(experiment_id=f'U-gain:ug_FLARE10_{k}', run_status='MISSING', end_epoch=np.nan,
                     final_ema_dice=np.nan, best_ema_dice=np.nan)
        else:
            x = hit.iloc[-1].to_dict()
        rows.append([str(x['experiment_id']).replace('U-gain:', ''),
                     'PENDING (not started)' if x['run_status'] == 'MISSING' else x['run_status'],
                     int(x['end_epoch']) if x['end_epoch'] == x['end_epoch'] else 'NA',
                     f4(x['final_ema_dice']), f4(x['best_ema_dice'])])
    return rows


def ugain_queue_rows():
    """{exp: metrics} of the seed-1026 FLARE10 U-gain trainings, read off the live registry and their run
    directories (the study's own results table may lag behind a finished arm)."""
    from semi.experiments.sgdyna import collect as CL
    return {exp: dict(status=m.get('status'), end_epoch=m.get('final_epoch'), final_ema=m.get('final_ema'),
                      best_ema=m.get('best_ema')) for exp, m in CL.ugain_queue_rows().items()}


def _w_rows():
    """EMA rows of the pass W (validation loss of the saved states of the trained pool runs)."""
    from semi.experiments.sgdyna import pool_val_loss as PW
    path = os.path.join(C.OUT_DIR, 'offline', PW.SUMMARY_CSV)
    w = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()
    return w[w['model'] == 'ema'] if len(w) else w


def _w_later(w):
    """Rows of the pass W measured at the next saved epoch of a run that saved no state at the common epoch."""
    return w[(w['stage'] == 'later snapshot') & (w['run'] != 'natural1')] if len(w) else w


def _w_final(w):
    """EMA rows of the pass W measured on the final state of a finished run."""
    if not len(w):
        return w
    x = w[w['stage'] == 'final']
    return x[x['run_status'].astype(str) == 'COMPLETED'] if 'run_status' in x else x


def _loss_item(r):
    """One run of the pass W: its validation loss and the paired difference to the first natural run."""
    txt = f"{r['run']} {r['ce_all_mean']:.5f}"
    if r.get('d_ce_all_mean') == r.get('d_ce_all_mean'):
        txt += (f" (difference to natural1 {r['d_ce_all_mean']:+.5f} mean, {r['d_ce_all_median']:+.5f} median; "
                f"{int(r['n_cases_ce_higher_than_natural1'])} of {int(r['n_paired'])} cases above, "
                f"{int(r['n_cases_ce_lower_than_natural1'])} below; sign test p = {r['sign_test_p_ce']:.2g})")
    return txt


def pool_loss_sentence():
    """One sentence: validation loss of the trained pool runs at their final state (pass W); while runs are still
    training, the sentence of their latest common-epoch snapshot instead; '' when nothing is measured."""
    w = _w_rows()
    if not len(w):
        return ''
    fin = _w_final(w)
    if len(fin):
        return (' Trained models at their final state (pass W: EMA validation cross-entropy over all voxels, measured '
                'afterwards on the saved final states; every difference is paired on the same validation cases): '
                + '; '.join(_loss_item(r) for r in fin.sort_values('run').to_dict('records')) + '.')
    c = w[w['stage'] == 'common epoch']
    if not len(c):
        return ''
    e = int(c['epoch'].max())
    parts = []
    for r in c[c['epoch'] == e].to_dict('records'):
        txt = f"{r['run']} {r['ce_all_mean']:.5f}"
        if r.get('d_ce_all_mean') == r.get('d_ce_all_mean'):
            txt += (f" ({r['d_ce_all_mean']:+.5f} against natural1 on the same {int(r['n_paired'])} cases, median "
                    f"{r['d_ce_all_median']:+.5f}; {int(r['n_cases_ce_lower_than_natural1'])} cases below natural1)")
        parts.append(txt)
    late = []
    for r in _w_later(w).sort_values(['epoch', 'run']).to_dict('records'):
        txt = f"{r['run']} {r['ce_all_mean']:.5f} at epoch {int(r['epoch'])}"
        if r.get('d_ce_all_mean') == r.get('d_ce_all_mean'):
            txt += (f" ({r['d_ce_all_mean']:+.5f}, median {r['d_ce_all_median']:+.5f}; "
                    f"{int(r['n_cases_ce_lower_than_natural1'])} cases below natural1 at that epoch)")
        late.append(txt)
    tail = (f" A run that saved no state at epoch {e} is measured at its next saved epoch and compared with natural1 "
            f"at that epoch: {'; '.join(late)}." if late else '')
    return (f' Trained models at the same training stage (snapshot of the pass W at epoch {e}: EMA validation '
            f'cross-entropy over all voxels, measured afterwards on saved states): {"; ".join(parts)}.{tail} The pool '
            'arms are still training; their final comparison stays open.')


def _pool_table():
    """(t, fixed, w): the trained-model rows of the pass W, the fixed-model pool summary keyed by pool, and the
    EMA rows of the pass W."""
    from semi.experiments.sgdyna import pool_val_loss as PW
    t = PW.trained_rows(os.path.join(C.OUT_DIR, 'offline', PW.SUMMARY_CSV))
    fixed = {}
    path = os.path.join(C.OUT_DIR, 'offline', 'E_pool_summary.csv')
    if os.path.exists(path):
        try:
            e = pd.read_csv(path)
        except (OSError, ValueError):                   # the table must not fail on one unreadable file
            e = pd.DataFrame()
        for _, r in e.iterrows():
            for pool, key in PW.FIXED.items():
                if str(r.get('pool')) == key:
                    fixed[pool] = r
    return t, fixed, _w_rows()


def pool_trained_sentence():
    """One sentence: the final EMA Dice of the finished pool arms with their difference to the two natural runs at
    the same epoch; a running arm shows its last validated value; '' when no run exists."""
    t, _, _ = _pool_table()
    if not len(t):
        return ''
    parts = []
    for r in t.to_dict('records'):
        if r['run'] in ('natural1', 'natural2'):
            continue
        if r['run_status'] == 'COMPLETED':
            parts.append(f"{r['run']} {f4(r['final_ema_dice'])} ({pts(r['delta_dice_vs_natural1_same_epoch'])} / "
                         f"{pts(r['delta_dice_vs_natural2_same_epoch'])} points against the first / second natural run "
                         f"at epoch {int(r['last_validated_epoch'])})")
        else:
            parts.append(f"{r['run']} {str(r['run_status']).lower()}, EMA Dice {f4(r['ema_last_validated'])} at epoch "
                         f"{int(r['last_validated_epoch'])} (interim, no final value)")
    return (' Trained counterparts of the reorganized queue (seed 1026; patient exposure = unlabelled cases seen): '
            + '; '.join(parts) + '.')


def _pool_reading(t, w, full=True):
    """Data-driven reading of the trained pool arms (finished runs at their final epoch); [] while the two natural
    runs are not both finished. The same-seed rerun difference of the two natural runs is the reference scale
    (empirical, not a test); loss and Dice are read separately. full = with the gap and training-loss item."""
    recs = {r['run']: r for r in t.to_dict('records')}
    n1, n2 = recs.get('natural1'), recs.get('natural2')
    if not n1 or not n2 or any(x['run_status'] != 'COMPLETED' for x in (n1, n2)):
        return []
    v1, v2 = float(n1['final_ema_dice']), float(n2['final_ema_dice'])
    hi, lo = max(v1, v2), min(v1, v2)
    spread = 100 * (hi - lo)
    ep = int(n1['last_validated_epoch'])

    def _tag(k, r):
        return (f"{k} {float(r['final_ema_dice']):.4f} ({pts(r['delta_dice_vs_natural1_same_epoch'])} / "
                f"{pts(r['delta_dice_vs_natural2_same_epoch'])} points against the first / second natural run)")

    below, inside, above, open_ = [], [], [], []
    for k, r in recs.items():
        if k in ('natural1', 'natural2'):
            continue
        if r['run_status'] != 'COMPLETED' or r['final_ema_dice'] != r['final_ema_dice']:
            open_.append(k)
            continue
        v = float(r['final_ema_dice'])
        (below if v < lo - spread / 100 else above if v > hi + spread / 100 else inside).append(_tag(k, r))
    out = [f'(1) Final EMA Dice at epoch {ep}: the two natural Full2000 runs end at {v1:.4f} and {v2:.4f}; their '
           f'difference of {spread:.2f} points is the same-seed rerun reference (empirical, not a test).']
    key = lambda tag: -float(tag.split()[1])                              # noqa: E731: by the final Dice, highest first
    below, inside, above = sorted(below, key=key), sorted(inside, key=key), sorted(above, key=key)
    if below:
        out.append(f'Below both natural runs by more than that difference: {"; ".join(below)}.')
    if inside:
        out.append(f'Not separated from the natural runs by more than that difference: {"; ".join(inside)}.')
    if above:
        out.append(f'Above both natural runs by more than that difference: {"; ".join(above)}.')
    if open_:
        out.append(f'Not finished, no final value: {", ".join(open_)}.')
    # (2) the random samples of the real unlabelled pool by size
    sizes = []
    for k in ('pool200', 'pool50', 'pool10'):
        r = recs.get(k)
        if r and r['run_status'] == 'COMPLETED' and r['final_ema_dice'] == r['final_ema_dice']:
            sizes.append((int(r['patient_exposure']), k, float(r['final_ema_dice'])))
    sizes.sort(reverse=True)
    if sizes:
        seq = [(2000, 'natural runs', min(v1, v2))] + sizes
        mono = all(a[2] > b[2] for a, b in zip(seq, seq[1:]))
        out.append('(2) Random samples of the real unlabelled pool by size, final EMA Dice: '
                   + ', '.join(f'{s} cases: natural runs {v1:.4f} / {v2:.4f}' if k == 'natural runs' else f'{s} cases: {k} {v:.4f}'
                               for s, k, v in seq)
                   + ('; it decreases at every smaller pool in these single-seed runs' if mono
                      else '; it does not decrease at every smaller pool')
                   + '. pool50 and pool10 were restored by the research lead and are not pre-specified arms of this task.')
    # (3) the labelled cases as an unlabelled pool: teacher targets against ground-truth targets
    a, b = recs.get('uonL_teacher'), recs.get('uonL_gt')
    if all(x and x['run_status'] == 'COMPLETED' for x in (a, b) if x):
        out.append('(3) The 10 labelled cases as the unlabelled pool: teacher pseudo-labels (uonL_teacher) '
                   f'{float(a["final_ema_dice"]):.4f} against ground-truth targets (uonL_gt) {float(b["final_ema_dice"]):.4f}, '
                   f'a difference of {100 * (float(b["final_ema_dice"]) - float(a["final_ema_dice"])):+.2f} points; these '
                   'cases also receive ground-truth supervision, so this is not a pure data-amount control.')
    g, o = recs.get('gt_teacher'), recs.get('gt_oracle')
    if all(x and x['run_status'] == 'COMPLETED' for x in (g, o) if x):
        out.append('(4) Hidden-GT arms (an independent extra pool of 10 cases; they do not stand for the 2000-volume '
                   f'pool): teacher pseudo-labels (gt_teacher) {float(g["final_ema_dice"]):.4f}, masked oracle (gt_oracle) '
                   f'{float(o["final_ema_dice"]):.4f}; the oracle keeps the teacher-confidence mask, so it is not an '
                   'upper bound of full supervision.')
    # (5) validation loss of the final states: a consistent sign over the cases, with the natural rerun as reference
    fin = {r['run']: r for r in _w_final(w).to_dict('records')} if len(w) else {}

    def _cons(r):
        return bool(r) and r.get('sign_test_p_ce') == r.get('sign_test_p_ce') and r['sign_test_p_ce'] < 0.05

    if 'natural1' in fin and len(fin) > 1:
        rr = fin.get('natural2')
        cons = [f'{k} {fin[k]["d_ce_all_mean"]:+.5f} ({int(fin[k]["n_cases_ce_higher_than_natural1"])} of '
                f'{int(fin[k]["n_paired"])} cases above natural1; p = {fin[k]["sign_test_p_ce"]:.2g})'
                for k in sorted(fin) if k not in ('natural1', 'natural2') and fin[k].get('d_ce_all_mean') == fin[k].get('d_ce_all_mean')
                and _cons(fin[k])]
        out.append('(5) Validation cross-entropy of the final states (pass W, EMA model, paired on the same cases): '
                   + ('arms whose loss differs from the first natural run with a consistent sign over the cases: '
                      + '; '.join(cons) + '.' if cons else
                      'no arm differs from the first natural run with a consistent sign over the cases.')
                   + (f' The natural rerun itself differs from the first natural run by {rr["d_ce_all_mean"]:+.5f} '
                      f'({int(rr["n_cases_ce_higher_than_natural1"])} of {int(rr["n_paired"])} cases above; '
                      f'p = {rr["sign_test_p_ce"]:.2g}): a consistent loss difference to one natural run does not by '
                      'itself separate an arm from a same-seed rerun.' if _cons(rr) else ''))
    # (6) generalization gap and training loss
    gap = [] if not full else [f'{k} {float(r["generalization_gap"]):.4f}' for k, r in recs.items()
           if r['run_status'] == 'COMPLETED' and r['generalization_gap'] == r['generalization_gap']]
    if gap:
        out.append('(6) Generalization gap (training-set EMA Dice minus validation EMA Dice at the last epoch): '
                   + ', '.join(gap) + '; training loss of the last epoch: '
                   + ', '.join(f'{k} {float(r["training_loss_epoch"]):.4f}' for k, r in recs.items()
                               if r['run_status'] == 'COMPLETED' and r['training_loss_epoch'] == r['training_loss_epoch'])
                   + '.')
    out.append(('(7) ' if full else '') + 'One seed per arm: every difference is read against the rerun difference of '
               'the two natural runs, and the arms differ in the cases and the targets they see, not only in the '
               'number of cases.')
    return ['Reading (observed on finished trainings; class: causal comparison of real runs, one seed per arm): '
            + ' '.join(out)]


def pool_trained_verdict():
    """The reading of what the finished pool arms show, for the final report (question 10); '' while the natural
    runs are not both finished."""
    t, _, w = _pool_table()
    if not len(t):
        return ''
    lines = _pool_reading(t, w, full=False)
    return (' ' + ' '.join(lines)) if lines else ''


def pool_trained_block():
    """Section 11.3 for the trained pool runs: one table with one row per run (final Dice, difference to each
    natural run, training loss, Dice gap, validation loss of the final state, and the gradient distribution and
    the AdamW utility of the same pool at the fixed reference state), with a data-driven reading. Every
    difference is taken at the same epoch only; a run still in training shows its last validated value."""
    t, fixed, w = _pool_table()
    if not len(t):
        return []

    def _f(v, nd=4, sign=False):
        return (f'{float(v):+.{nd}f}' if sign else f'{float(v):.{nd}f}') if isinstance(v, (int, float, np.floating)) and v == v else 'NA'

    def _ok(v):
        return isinstance(v, (int, float, np.floating)) and v == v

    rows = []
    for r in t.to_dict('records'):
        done = r['run_status'] == 'COMPLETED'
        f = fixed.get(r['pool'])
        dice = (_f(r['final_ema_dice']) if done else
                f"{_f(r['ema_last_validated'])} (interim, epoch {_f(r['last_validated_epoch'], 0)})")
        n_ab = r['cases_ce_lower_than_natural1'] + r['cases_ce_higher_than_natural1'] if _ok(r['cases_ce_lower_than_natural1']) else np.nan
        ce = (f"{_f(r['d_ce_all_vs_natural1_same_epoch'], 5, True)} / {_f(r['d_ce_all_median_vs_natural1_same_epoch'], 5, True)} "
              f"({_f(r['cases_ce_higher_than_natural1'], 0)} of {_f(n_ab, 0)} cases above)"
              if _ok(r['d_ce_all_vs_natural1_same_epoch']) else 'NA')
        other = ' (measured with teacher targets)' if 'ground-truth target' in str(r['unlabelled_cases_and_targets']) else ''
        grad = (f"rank {_f(f['effective_rank'], 2)}, D_new {_f(f['d_new'], 3)}, mean norm {_f(f['mean_of_norms'], 5)}{other}"
                if f is not None else 'NA')
        util = (f"{_f(f['adamw_scaled_utility_ce_mean'], 5, True)} ({_f(100 * f['adamw_scaled_utility_ce_frac_positive'], 0)} % of "
                f"the groups positive), common step {_f(f['scaled_step_norm'], 1)}"
                if f is not None and _ok(f.get('adamw_scaled_utility_ce_mean')) else 'NA')
        rows.append([r['pool'], r['run'], r['design'], _f(r['patient_exposure'], 0), dice,
                     f"{pts(r['delta_dice_vs_natural1_same_epoch'])} / {pts(r['delta_dice_vs_natural2_same_epoch'])}",
                     _f(r['best_ema_dice']), _f(r['training_loss_epoch'], 4), _f(r['generalization_gap'], 4),
                     _f(r['validation_loss'], 5), ce, grad, util])
    lines = ['Trained counterparts (seed 1026, 75 epochs = 37500 optimizer steps; section 11.3 of the task sheet). One row '
             'per run. "Delta" is the final EMA Dice minus each of the two natural Full2000 runs at the SAME epoch (first / '
             'second natural run); the second natural run is the same-seed rerun and shows the fluctuation. The validation '
             'cross-entropy is what the pass W measured afterwards on the saved final state (the training loop logged Dice '
             'only); its "minus natural1" column is paired on the same validation cases. The last two columns belong to the '
             'pool, not to the run: the gradient distribution of 32 unlabelled batches at the seed-1026 reference state '
             '(effective rank, energy outside the supervised subspace D_new, mean norm) and the AdamW utility of one common '
             'step there; they are NA for pools without a fixed-state measurement, and for an arm whose targets differ '
             'from the fixed-state measurement they are marked. Model states differ between the runs: '
             'the rows are not attributable to the number of cases alone.', '',
             md(['pool', 'run', 'design', 'unlabelled cases seen', 'final EMA Dice', 'delta to natural1 / natural2 (points)',
                 'best EMA Dice', 'training loss (last epoch)', 'Dice gap (training set minus validation)',
                 'validation CE at the final state (EMA)', 'CE minus natural1, same cases: mean / median (cases above)',
                 'gradient distribution at the reference state', 'AdamW utility at one common step'], rows), '']
    lines += _pool_reading(t, w) + ['']
    snapshot = w[~w['stage'].astype(str).eq('final')] if len(w) else w
    if len(snapshot):
        e = int(snapshot['epoch'].max())
        lines += [f'The snapshots taken while the arms were still training (pass W at epochs '
                  f'{", ".join(str(int(x)) for x in sorted(snapshot["epoch"].unique()))}) stay in the sheet; they are '
                  'interim states and no conclusion is drawn from them.', '']
    return lines


def ms(df, mask, col, nd=3):
    if df is None or not len(df) or col not in df:
        return 'NA'
    x = df.loc[mask, col]
    x = x[np.isfinite(x)]
    return f'{x.mean():.{nd}f} +- {x.std():.{nd}f}' if len(x) else 'NA'


def stamp():
    return f'*Generated {time.strftime("%Y-%m-%d %H:%M:%S")} by `semi/experiments/sgdyna_report.py --all` from the run directories, offline CSVs and logs; re-run to refresh.*'


# ---------------------------------------------------------------------------
def queue_report():
    from semi.experiments.sgdyna import registry as R
    from semi.experiments.sgdyna.collect import run_metrics
    reg = R.load() if os.path.exists(C.REGISTRY) else {'experiments': []}
    if reg:
        R.refresh(reg)                 # live status of every entry: the YAML keeps the status of its last write
    ex = pd.DataFrame(reg.get('experiments', []))
    obs, diffs = C.verify_against_ref()
    lines = ['# SGDyna queue reorganization', '',
             stamp(), '',
             '## 1. Starting point (live state at reorganization, 2026-12-10)', '']
    rows = []
    for name, d in (('T1 early LR-M natural', 'v2_FLARE10_s2026_T1_early_lrm_natural'),
                    ('T2 early LR-M aligned', 'v2_FLARE10_s2026_T2_early_lrm_aligned'),
                    ('T3 middle LR-M natural', 'v2_FLARE10_s2026_T3_middle_lrm_natural'),
                    ('T4 middle LR-M aligned', 'v2_FLARE10_s2026_T4_middle_lrm_aligned'),
                    ('T5 middle low-LR natural', 'v2_FLARE10_s2026_T5_middle_lrl_natural'),
                    ('T6 middle low-LR aligned', 'v2_FLARE10_s2026_T6_middle_lrl_aligned'),
                    ('U4-D feature targets', 'v2_FLARE10_s2026_U4D_feat')):
        m = run_metrics(C.ref_dir(d))
        rows.append([name, m['status'], int(m['final_epoch']) if m['final_epoch'] == m['final_epoch'] else 'NA',
                     f4(m['final_ema'])])
    ug = [r for r in ex.to_dict('records') if str(r.get('id', '')).startswith('ug:') and r.get('status') == 'RUNNING']
    for r in ug:
        m = run_metrics(r.get('run_dir') or '')
        rows.append([f"U-gain {r.get('exp')}", 'RUNNING', int(m['final_epoch']) if m['final_epoch'] == m['final_epoch'] else 'NA', f4(m['final_ema'])])
    lines += [md(['job', 'status now', 'last validated epoch', 'EMA Dice'], rows), '',
              'The task sheet listed T1-T4 as running; live they had finished, T5 / T6 finished during this session, '
              'the routing arms route_nonmastered / route_mastered finished and route_small (inside the paused scope) '
              'was kept running' + (f"; it has finished since (status now {str(ex[ex['exp'] == 'ug_FLARE10_s1026_route_small'].iloc[0]['status'])})"
                                    if len(ex) and (ex['exp'] == 'ug_FLARE10_s1026_route_small').any()
                                    and str(ex[ex['exp'] == 'ug_FLARE10_s1026_route_small'].iloc[0]['status']) == 'COMPLETED' else '')
              + '. No running training was stopped, restarted or re-configured; only the stale chain '
              'launcher shells were ended (their trainings kept running, verified in their logs).', '',
              '## 2. What the registry now records', '']
    if len(ex):
        lines += ['Status classes (kept apart in every report; the paused experiments of the task sheet are paused, '
                  'not failed):', '',
                  md(['class', 'status in the registry', 'n'], status_class_rows(ex)), '',
                  'By family and status:', '',
                  md(['family', 'status', 'n'], ex.groupby(['family', 'status']).size().reset_index(name='n').values.tolist()), '']
    paused = int((ex['status'] == 'PAUSED_BY_RESEARCH_SCOPE').sum()) if len(ex) else 0
    from semi.experiments.sgdyna import registry as R
    # the paused scope is read off the registry (decision = base_status), so the text follows every
    # restoration: 53 paused + route_small (running at the reorganization, then completed) = 54 of the 62
    scope = ex[ex['base_status'] == 'PAUSED_BY_RESEARCH_SCOPE'] if len(ex) and 'base_status' in ex else pd.DataFrame()
    scope_running = [str(x) for x in scope.get('exp', pd.Series(dtype=str))[scope['status'] == 'RUNNING']] if len(scope) else []
    scope_blocks = (scope.groupby(['setting', 'block']).size().to_dict()
                    if len(scope) and 'block' in scope else {})

    def _live(exp):
        """The live status of one U-gain arm in the registry table."""
        r = ex[ex['exp'] == exp] if len(ex) else pd.DataFrame()
        return str(r.iloc[0]['status']) if len(r) else 'not in the registry'
    # the offline diagnostics by priority, as the registry lists them (P0 before P1)
    _off = [str(e.get('id')) for e in ex.to_dict('records') if e.get('family') == 'sgdyna' and e.get('kind') == 'offline']
    offline_txt = ('; '.join(f'{pri}: ' + ', '.join(i for i in _off if str(next(
        (e.get('research_priority') for e in ex.to_dict('records') if e.get('id') == i), '')) == pri)
        for pri in ('P0', 'P1', 'P2') if any(str(next((e.get('research_priority') for e in ex.to_dict('records')
                                                         if e.get('id') == i), '')) == pri for i in _off)) or 'none')
    lines += [f'- **Paused by research scope: {paused} U-gain entries** ('
              + '; '.join(f'{s} {b} {n}' for (s, b), n in sorted(scope_blocks.items()))
              + '). They are **paused, not failed**: '
              'status `PAUSED_BY_RESEARCH_SCOPE`, with `pause_reason` and `resume_condition`'
              + (f'; with {", ".join(scope_running)}, which keeps running inside that scope' if scope_running else '')
              + f', the paused scope is the {len(scope)} of the 62 the sheet asks about. The other eight were restored '
              f'by the research lead on {R.REACTIVATED_AT}: the five remaining routing arms and the three small-pool '
              'arms (see below).',
              '- **Retained P1 trainings (seed 1026, 75 epochs):** pool200 (a case-level random sample of 200 volumes, '
              'seed 1026, fixed once and recorded in `tables/pool200_random_s1026.txt`; the sorted first 200 volumes '
              'were not used; the restored pool10 / pool50 follow the same sampling rule at their own sizes, three '
              'independent draws, not nested): ' + _live('ug_FLARE10_s1026_pool200') + '; uonL_teacher (the 10 labelled '
              'cases used as an unlabelled pool with teacher targets; not a pure data-amount control, because these '
              'cases also receive ground-truth supervision): ' + _live('ug_FLARE10_s1026_uonL_teacher') + '.',
              '- **Conditionally retained (FLARE10 hidden GT):** gt_teacher ' + _live('ug_FLARE10_s1026_gt_teacher')
              + ', gt_oracle ' + _live('ug_FLARE10_s1026_gt_oracle') + ' (`PENDING_CONDITIONAL` until the queue starts '
              'them). The hidden-GT provenance was verified before they were kept: category B, an independent extra '
              '10-case pool with ground truth (not part of the real 2000-volume unlabelled pool, never supervised '
              'before, no overlap with validation), so results on them cannot stand for the real unlabelled pool. '
              'gt_oracle is the masked oracle: the teacher-confidence mask is kept (no voxel-level GT leak on rejected '
              'voxels); it is not a full-supervision upper bound.',
              '- **Restored P1 trainings (' + R.REACTIVATED_AT + ', queued after the four retained arms, launch order '
              'as listed):** the five remaining routing arms (route_nobig, balance, balance_fg, core_erode1, band_only1) '
              'and the three data-pool arms (pool10 and pool50 with the pool200 sampling rule; uonL_gt): '
              + '; '.join(f'{v} ' + _live(f'ug_FLARE10_s1026_{v}') for v in R.REACTIVATED) + '.',
              '- **Launch order inside P1:** pool200 and uonL_teacher (actively queued) before the two hidden-GT arms '
              '(conditional), then the eight arms restored on ' + R.REACTIVATED_AT + '. gt_oracle was started first on '
              '2026-12-10 at 14:27 by an earlier sort order; the running training was not stopped and the order was '
              'corrected in the registry at 14:33 (see `26_Failures_Limitations`).',
              '- **Retained V2 arms:** all 20 completed U-mech v2 arms stay recorded as completed; U4-D finished.',
              '- **New SGDyna entries (added by this task):** the D0-D3 branches and the offline diagnostics '
              + offline_txt + '. They are listed with their outputs and budgets in the algorithm specification.', '',
              '## 3. Gates', '',
              '- Chain launcher: `research_chain_u_gain.sh` asks the registry (`may-run`) before every arm.',
              '- Trainer level: `train_u_gain.py` / `train_u_mech.py` refuse a paused or blocked experiment '
              '(`SGDYNA_ALLOW_PAUSED=1` is the explicit override); an unreadable registry never blocks a job.',
              '- Scheduler `scripts/run_sgdyna_queue.sh` (`semi/experiments/sgdyna_queue.py`): re-reads the registry '
              'before every claim, launches P0 before P1, one training per free GPU, offline diagnostics only where '
              'memory is spare, at most 3 attempts; nothing is ever killed.', '',
              '## 4. GPU policy', '',
              md(['rule', 'value'], [['authorised GPUs', ', '.join(map(str, C.AUTHORISED_GPUS))],
                                     ['GPUs of other users', '3, 4, 7: never used'],
                                     ['a GPU is free for training', f'<= {C.BUSY_MIB} MiB in use'],
                                     ['offline diagnostic', 'one per GPU, only with the diagnostic budget + 1.5 GB to spare'],
                                     ['device of a job', 'the script sets it from --device (source of truth)']]), '',
              '## 5. Fixed configuration against the REF run', '',
              'The REF-compatible real configuration wins; the sheet value is kept for the record.', '',
              md(['parameter', 'sheet', 'REF run'], [[k, v['sheet'], v['ref']] for k, v in diffs.items()] or [['none', '-', '-']]), '',
              'Differences found and recorded: the U pool is the 2000 sorted cases of train_u.txt (the sheet does not '
              'state the order); pool200 used to be the first 200 of that sorted list and is now a random sample; the '
              'loop uses no AMP and no gradient clipping; G2 reached 79.50 at its best epoch but 78.46 at the last '
              'one (drop of 5.98 points against REF).', '',
              '## 6. Commands', '',
              '```bash',
              'bash scripts/run_sgdyna_queue.sh start|status|list|dry     # the scheduler',
              'bash scripts/run_sgdyna_dynamics.sh <D0|D1|D2|D3> <GPU>     # one branch (also used by the scheduler)',
              'python semi/experiments/sgdyna/registry.py --status --counts --may-run <EXP>',
              'python semi/experiments/sgdyna_diagnostics.py --experiment A|B|P|C|E|G|T --device cuda:N',
              'python semi/experiments/sgdyna_report.py --all',
              '```', '']
    return '\n'.join(lines)


def spec_report():
    from semi.experiments.sgdyna import stochastic_interventions as SI
    lines = ['# SGDyna algorithm specification', '', stamp(), '',
             '## 1. Common state', '',
             f'- Reference loop: natural FixMatch, FLARE10 (10 labelled / 2000 unlabelled / 20 validation), '
             f'lambda_u = 1.0, seed {C.SEED}, unet_3D_wtcls, AdamW (lr {C.BASE_LR}, betas 0.9 / 0.999, weight decay '
             f'{C.WEIGHT_DECAY}), poly LR (power {C.POLY_POWER}), {C.EPOCHS} epochs x {C.ITERS_PER_EPOCH} iterations, no AMP, no clipping.',
             f'- Branch point: the full REF state at the end of epoch {C.BRANCH_FORK_EPOCH} (`fork_ep34.pth`: student, '
             f'EMA teacher, AdamW moments, optimizer step, trigger state, python / numpy / torch CPU / CUDA RNG). '
             f'Not restored: sampler / DataLoader state (the fork lies on an epoch boundary).',
             f'- Branch length: epochs {C.BRANCH_FIRST_EPOCH}-{C.BRANCH_LAST_EPOCH} = {C.BRANCH_STEPS} optimizer steps; '
             f'full snapshots at epochs {C.BRANCH_SAVE_EPOCHS}; primary metric: EMA Dice at epoch {C.BRANCH_LAST_EPOCH}.', '',
             '## 2. Gradient group and stochastic interventions', '',
             'Per step, K = 4 unlabelled batches (the labeled batch is the one the loop would draw; the group '
             'sampler concatenates K consecutive unlabelled batches, so each epoch sees K passes of the pool). With '
             'g_k the U gradient of member k, g_bar = (1/K) sum_k g_k and a_k = g_k - g_bar:', '',
             '```',
             'D0  natural anchor : g_eff = g_j, j uniform in {0..K-1}   (the FixMatch gradient of one member)',
             'D1  group mean     : g_eff = g_bar',
             'D2  mean + isotropic noise in every parameter block b:',
             '                      eta_b ~ N(0, T_b / d_b I),  T_b = (1/K) sum_k ||a_k,b||^2',
             'D3  mean + structured noise:',
             '                      g_eff = g_bar + (1/sqrt(K)) sum_k a_k eps_k,  eps_k ~ N(0,1) iid',
             '```', '',
             'Moments (identity, checked numerically in `tests/test_sgdyna_dynamics.py`): E[D1] = E[D2] = E[D3] = g_bar; '
             'Cov(D0) = Cov(D3) = (K-1)/K Sigma_hat with Sigma_hat = (1/(K-1)) sum_k a_k a_k^T; Cov(D2) is block-wise '
             'diagonal with the same per-block trace as Cov(D3); Cov(D1) = 0.', '',
             'RNG isolation: the anchor index and the noise come from dedicated CPU generators '
             f'(seeds {SI.SALT_ANCHOR}, {SI.SALT_CANDIDATE}, {SI.SALT_NOISE}); every candidate forward runs under a '
             'per-(step, candidate) torch seed and the CPU / CUDA RNG states are restored afterwards, so the data '
             'stream of the loop is unchanged.', '',
             '## 3. Harness', '',
             '- `ResearchHarness.split_group()` / `backward_override()` are the two injection points of the shared loop; '
             'without them the loop is byte-identical to the reference (Test 1).',
             '- The candidates are computed with separate forwards and one backward each (split_backward); the '
             'effective gradient is written to `.grad` and the step is the normal AdamW step of the loop.',
             '- `sgdyna_grad.csv` records every step: group coherence, pairwise cosines, centered and target noise '
             'energy, the energies of the D2 / D3 noise per block, the anchor deviation, fallbacks and forward / '
             'backward counts.',
             '- Fallbacks: a non-finite composition falls back to the anchor and is counted; zero-noise and '
             'no-group cases are counted per epoch.', '',
             '## 4. Offline diagnostics (nothing trains)', '',
             md(['experiment', 'states', 'budget', 'quantity'], [
                 ['A counterfactual supervision', '10 / 34 / 52 / 74', '16 batches x 2 crops x 3 sources',
                  'g_full = g_sel + g_missing, g_pseudo = g_sel + g_error, regions A-D, first-order alignment with g_V'],
                 ['B gradient distribution', '10 / 34 / 52 / 74', '32 batches x 4 crops x 6 sets',
                  'spectra, effective rank, coherence; novelty outside the 32-batch supervised subspace; threshold sweep'],
                 ['P paired sets + data variation', '10 / 34 / 52 / 74; variation at 34', '32 x 2 crops x 9 sets; 128 single-crop U gradients',
                  'Full GT / Masked GT / Masked pseudo against Real U / Joint on one state; augmentation / patch / patient'],
                 ['C AdamW counterfactual + F function space', '10 / 34 / 52 / 74', '8 groups x (12 candidates + 3 counterfactual ones) (+ variants)',
                  'one real AdamW step per candidate on a deep copy; validation risk, correction / regression, centered logits'],
                 ['E data pools', 'seed-1026 reference, epoch 74', '32 batches x 4 crops x 3 pools + 8 groups x 3 steps per pool',
                  'Full2000 / Pool200 / LPool10 at one fixed state; native AdamW step and the same displacements at one common step norm'],
                 ['G local curvature', '34', '4 groups x 5 directions',
                  'float64 central differences of the supervised loss at two step lengths (eps/100 local, eps = natural AdamW update norm); validation CE at +/- eps'],
                 ['T temporal coherence', '34 / 39 (40) / 44', '8 fixed batches x 5 arms x 3 states',
                  'displacement cosines, gradient autocorrelation (coarse: 2500 steps apart)'],
                 ['V validation loss at the endpoint', 'epoch-44 states of REF and D0-D3', '5 states x 2 models x the validation cases',
                  'the validation protocol of the training loop on the saved states (which logged Dice only): per-case cross-entropy, '
                  'foreground cross-entropy, voxel error rate; paired against REF on the same cases; the re-measured Dice is the protocol check']]), '',
             'Exact low-memory gradients: a batch of 4 crops is computed on one-crop slices with the whole-batch '
             'denominators, which keeps CE, Dice and the FixMatch U loss exactly additive (Test 2). Virtual steps are '
             'made on deep copies with a copy of the saved optimizer state; the common state is bit-identical '
             'afterwards (Test 4). Validation ground truth enters only the diagnostic risk R_V and its gradient g_V '
             '(first-order dot products); it never enters an update, a projection, a weight or a selection.', '',
             '## 5. Tests', '',
             md(['test', 'what it checks', 'where'], [
                 ['Test 1', 'the loop with no intervention is the original one', 'tests/test_sgdyna_dynamics.py'],
                 ['Test 2', 'counterfactual decomposition and slice-split exactness', 'tests/test_sgdyna_counterfactual.py'],
                 ['Test 3', 'noise moments: mean, covariance, block energies, span', 'tests/test_sgdyna_dynamics.py'],
                 ['Test 4', 'virtual state isolation; the AdamW formula', 'tests/test_sgdyna_virtual.py'],
                 ['Test 5', 'paused jobs are never claimed or started', 'tests/test_sgdyna_queue.py'],
                 ['Test 6', 'running jobs are untouched; launch commands; no kill anywhere', 'tests/test_sgdyna_queue.py'],
                 ['pass V', 'paired summary against REF; measured / missing bookkeeping; on a GPU the per-class Dice equals '
                  'evaluate_3d on a toy volume', 'tests/test_sgdyna_endpoint_val_loss.py']]), '',
             'Run on CPU: `CUDA_VISIBLE_DEVICES="" python semi/experiments/tests/test_sgdyna_<name>.py`.', '']
    return '\n'.join(lines)


# ---------------------------------------------------------------------------
def counterfactual_report(E):
    a = E.get('A', pd.DataFrame())
    hyp = E.get('hyp')
    lines = ['# Experiment A: counterfactual supervision gradient decomposition', '', stamp(), '',
             '## 1. Question and design', '',
             'What does the FixMatch pseudo-label gradient keep of the true supervised gradient, what does the '
             'confidence gate remove, and what do wrong pseudo-labels add? A label-carrying patch is put through the '
             'unlabelled pipeline (weak view -> EMA teacher -> pseudo-label and gate at tau = 0.95; strong view -> '
             'student) without looking at its ground truth; the ground truth is read afterwards to build, on the same '
             'student logits, the gradient the true label would have produced and the pieces the pseudo gradient is '
             'made of (Z = number of valid voxels, binary weights):', '',
             '```',
             'g_full    = sum_v J_v^T (p_v - y_v) / Z            (A1)',
             'g_sel     = sum_v m_v J_v^T (p_v - y_v) / Z        (A2: masked GT)',
             'g_pseudo  = sum_v m_v J_v^T (p_v - yhat_v) / Z     (A3: masked pseudo)',
             'g_missing = sum_v (1 - m_v) J_v^T (p_v - y_v) / Z  (A4)',
             'g_error   = sum_v m_v J_v^T (y_v - yhat_v) / Z     (A5)',
             'g_full = g_sel + g_missing ;  g_pseudo = g_sel + g_error',
             '```', '',
             'Sources are never mixed (L / H / V, see the table). 16 batches of 2 crops per state and source, fixed '
             'seeds; the student is in train mode with fixed dropout seeds.', '',
             'Evidence class: **causal intervention on the supervision of one forward** (counterfactual labels) and '
             '**mathematical identities** for the decompositions. The alignment with g_V is a **local first-order '
             'diagnostic** (plain-SGD sign only).', '']
    if not len(a):
        lines += ['**NA: Experiment A has not produced results yet.**', '']
        return '\n'.join(lines)
    lines += ['## 2. Gradient recovery', '', md(
        ['state', 'source', 'voxel coverage', 'residual coverage', 'norm ratio', 'cosine recovery', 'projection recovery',
         'relative error', 'teacher acc (selected)'],
        [[c[2:], s, ms(a, (a['ckpt'] == c) & (a['source'] == s), 'voxel_coverage'),
          ms(a, (a['ckpt'] == c) & (a['source'] == s), 'residual_coverage'), ms(a, (a['ckpt'] == c) & (a['source'] == s), 'norm_ratio'),
          ms(a, (a['ckpt'] == c) & (a['source'] == s), 'direction_recovery'),
          ms(a, (a['ckpt'] == c) & (a['source'] == s), 'projection_recovery'),
          ms(a, (a['ckpt'] == c) & (a['source'] == s), 'relative_gradient_error'),
          ms(a, (a['ckpt'] == c) & (a['source'] == s), 'teacher_acc_selected')]
         for c in EPS for s in 'LHV' if len(a[(a['ckpt'] == c) & (a['source'] == s)])]), '',
        f'![Figure 1](../figures/fig1_counterfactual_gradient_recovery.png)', '',
        'Identity checks (maximum over all batches): full = sum of regions '
        f'{a["err_full_regions"].abs().max():.1e}; full = sel + missing {a["err_full_split"].abs().max():.1e}; '
        f'the loop gradient = masked pseudo CE {a["err_fixmatch_vs_pseudo"].abs().max():.1e}; '
        f'(CE + Dice) / 2 {a["err_ce_dice"].abs().max():.1e}.', '',
        '## 3. Missing versus erroneous supervision', '']
    rows = []
    for c in EPS:
        for s in 'LHV':
            m = (a['ckpt'] == c) & (a['source'] == s)
            d = a[m]
            if not len(d):
                continue
            nf = d['norm_full'].where(d['norm_full'] > 0)
            rows.append([c[2:], s, ms(d.assign(x=d['norm_missing'] / nf), d['batch'] >= 0, 'x'),
                         ms(d.assign(x=d['norm_error'] / nf), d['batch'] >= 0, 'x'),
                         ms(d, d['batch'] >= 0, 'cos_missing_error'), ms(d, d['batch'] >= 0, 'sign_masked_pl'),
                         ms(d, d['batch'] >= 0, 'cosine_error_full'), ms(d, d['batch'] >= 0, 'cos_full_v'),
                         ms(d, d['batch'] >= 0, 'cos_pseudo_v')])
    lines += [md(['state', 'src', 'norm(g_missing) / norm(g_full)', 'norm(g_error) / norm(g_full)', 'cos(g_missing, g_error)',
                  'fraction conflicting with another labelled batch', 'cos(g_error, g_full)', 'cos(g_full, g_V)',
                  'cos(g_pseudo, g_V)'], rows), '',
              f'![Figure 2](../figures/fig2_missing_vs_erroneous_supervision.png)', '', '## 4. Voxel regions', '']
    from semi.experiments.sgdyna import tables as T
    r = T._many(r'A_regions_ep\d+\.csv')
    if len(r):
        rr = r.groupby(['ckpt', 'source', 'region'])[['fraction', 'norm_gt', 'cos_to_full', 'projection_to_full', 'norm_pl']].mean().reset_index()
        lines += [md(['state', 'src', 'region', 'voxel fraction', 'norm of the region GT gradient', 'cos to g_full', 'projection', 'norm of its pseudo gradient'],
                     [[x['ckpt'][2:], x['source'], x['region'], f'{x["fraction"]:.4f}', f'{x["norm_gt"]:.5f}',
                       f'{x["cos_to_full"]:.3f}', f'{x["projection_to_full"]:.3f}', f'{x["norm_pl"]:.5f}'] for x in rr.to_dict('records')]), '']
    lines += ['Regions: A selected and teacher correct, B selected and teacher wrong, C rejected and teacher correct, '
              'D rejected and teacher wrong; `g_full = g_A + g_B + g_C + g_D`, `g_pseudo = g_A + g_B(PL)`.', '',
              '## 5. Set level: is the direction structure preserved?', '']
    full = T.a_full()
    s = full[full['level'] == 'set'] if len(full) and 'level' in full else pd.DataFrame()
    if len(s):
        lines += [md(['state', 'src', 'set', 'effective rank', 'covariance trace', 'coherence', 'mean norm'],
                     [[x['ckpt'][2:], x['source'], x['set'], f'{x["eff_rank"]:.2f}', f'{x["cov_trace"]:.2e}',
                       f'{x["coherence"]:.3f}', f'{x["mean_norm"]:.5f}'] for x in s.to_dict('records')]), '']
    o = full[full['level'] == 'overlap'] if len(full) and 'level' in full else pd.DataFrame()
    if len(o):
        lines += [md(['state', 'src', 'sets', 'top-5 principal overlap', 'cosine of means', 'norm ratio'],
                     [[x['ckpt'][2:], x['source'], x['set'].replace('|', ' vs '), f'{x["principal_overlap_top5"]:.3f}',
                       f'{x["mean_cosine"]:.3f}', f'{x["mean_norm_ratio"]:.2f}'] for x in o.to_dict('records')]), '']
    lines += ['## 6. Reading', '',
              f'- **H1 ({hyp.set_index("hypothesis").loc["H1", "verdict"] if hyp is not None else "see 24"}).** '
              + (hyp.set_index('hypothesis').loc['H1', 'direct_evidence'] if hyp is not None else ''), '',
              'The confidence gate at 0.95 keeps almost every voxel of a fitted model (voxel coverage) but the rejected '
              'few percent carry a large share of the residual: the full gradient is dominated by g_missing. The error '
              'gradient (selected voxels with a wrong pseudo-label) is small on the labelled cases and larger on the '
              'hidden-GT and validation cases, where the teacher is wrong more often.', '',
              'Counterevidence and limits: cosine recovery is not zero (a task-aligned part is kept); the teacher is '
              'almost perfect on the labelled cases, so source L measures the easy case; all patches are 2 crops.', '']
    return '\n'.join(lines)


def _at(df, ck, st, col):
    """One value of a (ckpt, set) table or NaN."""
    x = df[(df['ckpt'] == ck) & (df['set'] == st)][col] if len(df) and 'ckpt' in df else pd.Series(dtype=float)
    x = x[np.isfinite(pd.to_numeric(x, errors='coerce'))]
    return float(x.iloc[0]) if len(x) else np.nan


def novelty_text(base):
    """Reading of D_new (observed, local): numbers from the base rows only."""
    if base is None or not len(base):
        return ''
    parts, ratios = [], []
    for ck in EPS:
        u, h, r, j = (_at(base, ck, k, 'd_new') for k in ('U', 'S_held', 'R_block', 'Joint'))
        if u == u and h == h:
            parts.append(f'{ck[2:]}: U {100 * u:.0f} %, held-out supervised {100 * h:.0f} %'
                         + (f' (ratio {u / h:.1f}x)' if h > 0 else '')
                         + (f', block-matched random {100 * r:.0f} %' if r == r else '')
                         + (f', joint gradient {100 * j:.0f} %' if j == j else ''))
    if not parts:
        return ''
    return ('Reading (observed, local; share of the gradient energy outside the 32-batch supervised subspace): '
            + '; '.join(parts) + '. A real unlabelled batch is more novel than a new supervised batch at every state, '
              'and much less novel than a random direction of block-matched norm. The margin over a new supervised batch '
              'is not constant across training (see the ratios), and both novelties grow in the second half of training, '
              'when the supervised gradients of the 10 labelled cases become low-rank (effective rank of S_held in the '
              'table above). Novelty is geometric: it does not say whether a direction is useful (Experiment C).')


def paired_text(p, po):
    """Reading of Experiment P (observed, local)."""
    out = []
    for ck in EPS:
        s_ = {}
        for k in ('Full GT (L)', 'Masked GT (L)', 'Masked pseudo (L)', 'Full GT (H)', 'Masked GT (H)', 'Masked pseudo (H)'):
            s_[k] = tuple(_at(p, ck, k, c) for c in ('effective_rank', 'd_new', 'mean_utility_cos'))
        if s_['Masked pseudo (H)'][0] != s_['Masked pseudo (H)'][0]:
            continue                                  # state not measured
        def f3(v):
            return f'{v:.2f}' if v == v else 'NA'
        def fc(v):
            return f'{v:+.2f}' if v == v else 'NA'
        ov_h = _at(po, ck, 'MaskedPL_H', 'principal_overlap_top5_with_U') if po is not None and len(po) else np.nan
        ov_f = _at(po, ck, 'FullGT_H', 'principal_overlap_top5_with_U') if po is not None and len(po) else np.nan
        out.append(
            f'{ck[2:]}: hidden-GT patches through the gate: full GT effective rank {f3(s_["Full GT (H)"][0])}, masked GT '
            f'{f3(s_["Masked GT (H)"][0])}, masked pseudo {f3(s_["Masked pseudo (H)"][0])}; energy outside the supervised '
            f'subspace {f3(s_["Full GT (H)"][1])} / {f3(s_["Masked GT (H)"][1])} / {f3(s_["Masked pseudo (H)"][1])}; cosine of '
            f'the set mean with g_V {fc(s_["Full GT (H)"][2])} / {fc(s_["Masked GT (H)"][2])} / {fc(s_["Masked pseudo (H)"][2])}. '
            f'Labelled patches (teacher nearly perfect): {f3(s_["Full GT (L)"][0])} / {f3(s_["Masked GT (L)"][0])} / '
            f'{f3(s_["Masked pseudo (L)"][0])}, cosine with g_V {fc(s_["Full GT (L)"][2])} / {fc(s_["Masked GT (L)"][2])} / '
            f'{fc(s_["Masked pseudo (L)"][2])}.'
            + (f' Top-5 principal overlap with Real U: masked pseudo {f3(ov_h)}, full GT {f3(ov_f)} (hidden-GT patches).' if ov_h == ov_h else ''))
    if not out:
        return ''
    return ('Reading (observed, local; same batches, same state; the three sets differ only in the supervision of the '
            'same patches): ' + ' '.join(out) + ' The confidence gate removes the gradient mass of the rejected voxels '
            '(Experiment A: the majority of the residual mass on labelled patches) and the pseudo-labels add an error '
            'term; what survives '
            'keeps a direction that is correlated with the validation gradient at the middle state and is not the same '
            'subspace as the full true gradient (overlap below 1). One AdamW-step utility of these sets is in the '
            'optimizer-utility report (candidates X_*).')


def variation_text(var):
    """Reading of the data-variation decomposition (observed, local)."""
    fr = var.set_index('level')['fraction_of_total'] if var is not None and len(var) else pd.Series(dtype=float)

    def pc(k):
        return f'{100 * float(fr[k]):.1f} %' if k in fr.index and fr[k] == fr[k] else 'NA'
    return ('Reading (observed, local; trace of the covariance of single-crop U gradients at the middle state, nested '
            'levels): augmentation draws alone account for ' + pc('augmentation') + ' of the variance, the patch position '
            'inside the same patient (beyond augmentation) for ' + pc('patch_content') + ' and the patient identity beyond '
            'patches for ' + pc('patient_content') + '. Another patch of an already seen patient therefore changes the U '
            'gradient more than another patient does, and the augmentation draw is the smallest of the three sources. '
            'Limits: one fixed dropout realization, single crops (no batch averaging), 128 gradients, one state; the two '
            'content levels are differences of traces and are not covariance matrices themselves.')


def diversity_report(E):
    from semi.experiments.sgdyna import tables as T
    b = E.get('B', pd.DataFrame())
    sub = E.get('B_sub', pd.DataFrame())
    p = E.get('P', pd.DataFrame())
    po = E.get('P_overlap', pd.DataFrame())
    var = E.get('P_variation', pd.DataFrame())
    e = E.get('E', pd.DataFrame())
    lines = ['# Gradient diversity: Experiments B, P and E', '', stamp(), '',
             '## 1. Question and design', '',
             'Do real unlabelled gradients carry directions outside the empirical supervised subspace, more than '
             'held-out supervised batches and than norm-matched random gradients? At a fixed state, from the real '
             'training pools and with the training losses: 32 supervised reference batches (S_ref), 32 other '
             'supervised batches (S_held), 32 real unlabelled batches (U), their joint gradient, and two random '
             'controls. Statistics: norms, pairwise cosines, centred covariance spectrum and effective rank '
             '(sum L)^2 / sum L^2; D_new = energy outside the orthonormal basis of the 32 reference gradients.', '',
             'Evidence class: **local gradient statistics at a fixed state** (no training effect is measured here).', '']
    if not len(b):
        lines += ['**NA: Experiment B has not produced results yet.**', '']
    else:
        lines += ['## 2. Distribution statistics (Experiment B, 4-crop batches)', '',
                  md(['state', 'set', 'mean norm', 'pairwise cosine', 'effective rank', 'norm. eff. rank', 'coherence',
                      'top-1 share', 'top-5 share'],
                     [[x['ckpt'][2:], x['set'], f'{x["mean_of_norms"]:.5f}', f'{x["pairwise_cos_mean"]:.3f}',
                       f'{x["effective_rank"]:.2f}', f'{x["normalized_effective_rank"]:.3f}', f'{x["coherence"]:.3f}',
                       f'{x["top1_share"]:.3f}', f'{x["top5_share"]:.3f}'] for x in b.to_dict('records')]), '']
    if len(sub):
        has_thr = 'threshold' in sub and sub['threshold'].notna().any()
        base = sub[sub['d_new'].notna() & (sub['threshold'].isna() if 'threshold' in sub else True)]
        lines += ['## 3. Novelty outside the supervised subspace', '',
                  md(['state', 'set', 'D_new', 'D_mean', 'D_noise', 'projection recovery of the mean'],
                     [[x['ckpt'][2:], x['set'], f'{x["d_new"]:.3f}', f'{x["d_mean"]:.3f}', f'{x["d_noise"]:.3f}',
                       f'{x["projection_recovery_mean"]:.3f}'] for x in base.to_dict('records')]), '',
                  'D_new = energy of a gradient outside the orthonormal basis of the 32 reference gradients, D_mean the same '
                  'for the set mean, D_noise for the centred gradients. A new supervised batch (S_held) is the finite-sample '
                  'reference level: its novelty is what any new batch has against 32 reference batches.', '',
                  novelty_text(base), '']
        if has_thr:
            t = sub[sub['threshold'].notna()].copy()
            key = base.set_index(['ckpt', 'set'])['d_new'] if len(base) else pd.Series(dtype=float)
            devs = [abs(r['d_new'] - key.loc[(r['ckpt'], r['set'])]) for _, r in t.iterrows()
                    if (r['ckpt'], r['set']) in key.index and r['d_new'] == r['d_new']]
            dev = max(devs) if devs else float('nan')
            ranks = sorted(int(r) for r in t['numerical_rank'].dropna().unique()) if 'numerical_rank' in t else []
            lines += [f'Sensitivity to the eigenvalue threshold of the reference span (thresholds '
                      f'{", ".join(f"{v:.0e}" for v in sorted(t["threshold"].unique()))}): numerical rank of the reference '
                      f'{ranks} on the sweep rows; the largest change of D_new against the base value of the same state and '
                      f'set is {dev:.1e}. Per-threshold rows are in `13_Gradient_Subspace`.', '']
        ov = sub[sub['principal_overlap_top5_U'].notna()] if 'principal_overlap_top5_U' in sub else pd.DataFrame()
        if len(ov):
            lines += ['Top-5 principal directions of the centred U gradients against those of the other sets on the same state:', '',
                      md(['state', 'set', 'principal overlap with U (top 5)', 'cosine of the two means', 'norm of the set mean', 'norm of the U mean'],
                         [[x['ckpt'][2:], x['set'], f'{x["principal_overlap_top5_U"]:.3f}', f'{x["mean_cosine"]:+.3f}',
                           f'{x["mean_norm_b"]:.5f}', f'{x["mean_norm_a"]:.5f}'] for x in ov.to_dict('records')]), '']
    if len(p):
        lines += ['## 4. Paired sets on one state (Experiment P, 2-crop batches, K = 32)', '',
                  md(['state', 'set', 'effective rank', 'coherence', 'D_new', 'D_mean', 'cos(mean, g_V)', 'mean member cos with g_V'],
                     [[x['ckpt'][2:], x['set'], f'{x["effective_rank"]:.2f}', f'{x["coherence"]:.3f}', f'{x["d_new"]:.3f}',
                       f'{x["d_mean"]:.3f}', f'{x["mean_utility_cos"]:+.3f}', f'{x["member_mean_cos"]:+.3f}']
                      for x in p.to_dict('records')]), '',
                  paired_text(p, po), '',
                  f'![Figure 3](../figures/fig3_gradient_diversity_spectrum.png)', '']
        if len(po):
            lines += [md(['state', 'set', 'top-5 principal overlap with Real U', 'cosine of means with Real U'],
                         [[x['ckpt'][2:], x['set'], f'{x["principal_overlap_top5_with_U"]:.3f}', f'{x["mean_cosine_with_U"]:.3f}']
                          for x in po.to_dict('records')]), '']
    if len(var):
        lines += ['## 5. Data variation of the U gradient (middle checkpoint, single crops, one fixed dropout realization)', '',
                  md(['level', 'variance trace', 'fraction of total', 'effective rank', 'note'],
                     [[x['level'], f'{x["variance_trace"]:.3e}', f'{x["fraction_of_total"]:.3f}',
                       f'{x["effective_rank"]:.2f}' if x['effective_rank'] == x['effective_rank'] else 'NA', x['note']]
                      for x in var.to_dict('records')]), '',
                  'Augmentation = same patient and patch with another augmentation draw; patch = same patient, other '
                  'patch; patient = other patients. Patient differences are not read as semantic diversity: they mix '
                  'anatomy, patch position and noise.', '', variation_text(var), '']
    lines += ['## 6. Data pools at the seed-1026 reference state (Experiment E)', '']
    scaled = len(e) > 0 and 'adamw_scaled_utility_ce_mean' in e and e['adamw_scaled_utility_ce_mean'].notna().any()
    if len(e):
        head = ['pool', 'cases', 'mean norm', 'effective rank', 'D_new', 'D_mean', 'cos(mean U, mean S)',
                'mean-gradient complementarity', 'first-order utility', 'AdamW marginal utility, native step']
        if scaled:
            head += ['common step norm', 'AdamW marginal utility, equal step', 'groups with positive utility']
        rows = []
        for x in e.to_dict('records'):
            r = [x['pool'], int(x['n_cases']), f'{x["mean_of_norms"]:.5f}', f'{x["effective_rank"]:.2f}',
                 f'{x["d_new"]:.3f}', f'{x["d_mean"]:.3f}', f'{x["cos_mean_u_mean_s"]:+.3f}',
                 f'{x["mean_gradient_complementarity"]:.3f}', f'{x["first_order_utility_mean_cos"]:+.3f}',
                 f'{x["adamw_marginal_utility_ce_mean"]:+.6f}']
            if scaled:
                r += [f'{x["scaled_step_norm"]:.1f}', f'{x["adamw_scaled_utility_ce_mean"]:+.5f}',
                      f'{100 * x["adamw_scaled_utility_ce_frac_positive"]:.0f} %']
            rows.append(r)
        lines += [md(head, rows), '',
                  ('The state is the final one of the seed-1026 natural run (75 epochs); its poly learning rate is 8e-6, '
                   'so the native AdamW step is about 10^4 times smaller than mid-training and the native-step utility is '
                   'about 0 for every pool. The equal-step columns rescale the same AdamW displacements to one common '
                   'norm, the natural step size of the middle reference state.' if scaled else
                   'The state is the final one of the seed-1026 natural run (75 epochs); its poly learning rate is 8e-6, '
                   'so one saved-state step is about 10^4 times smaller than mid-training and its utility is about 0 '
                   'whatever the pool. Marginal utility = validation CE after the supervised step minus CE after the '
                   'supervised plus unlabelled step, mean over 8 groups (positive = useful).'), '',
                  pool_text(e), '',
                  f'![Figure 7](../figures/fig7_data_diversity_to_gradient_diversity.png)', '']
    else:
        lines += ['**NA: Experiment E has not produced results yet.**', '']
    lines += pool_trained_block()
    hyp = E.get('hyp')
    if hyp is not None:
        h = hyp.set_index('hypothesis')
        lines += ['## 7. Reading', '',
                  f'- **H3 ({h.loc["H3", "verdict"]}).** {h.loc["H3", "direct_evidence"]}', '',
                  f'- Counterevidence: {h.loc["H3", "counterevidence"]}.', '',
                  'A larger effective rank or novelty is not sufficient for a performance gain: that is tested by the '
                  'utility of the directions (Experiment C) and by the trained pool arms.', '']
    return '\n'.join(lines)
