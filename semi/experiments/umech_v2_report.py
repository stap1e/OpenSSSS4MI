#!/usr/bin/env python
# umech_v2_report.py — per-experiment records, group reports, the integrated
# report, the workbook (CSV / JSONL) and the figure index of Research Task V2.
# Everything is rebuilt from the tables of umech_v2_analyze.py. An experiment
# that is not finished is reported as running / pending with the numbers it
# has produced so far, clearly marked as non-final; nothing is filled in.
#
#   python semi/experiments/umech_v2_report.py [--no-figs]
import argparse
import ast
import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

import semi.experiments.umech_v2_analyze as Z  # noqa: E402

A = Z.A
REP = Z.REP                                                   # reports/experiments/v2
GRP = os.path.join(Z.OUT, 'reports')                          # group + final reports
PARTS = ('enc1', 'enc2', 'enc3', 'enc4', 'bottleneck', 'dec4', 'dec3', 'dec2', 'dec1', 'head')
BLOCKS = (('encoder', ('enc1', 'enc2', 'enc3', 'enc4')), ('bottleneck', ('bottleneck',)),
          ('decoder', ('dec4', 'dec3', 'dec2', 'dec1')), ('head', ('head',)))
TITLES = {'REF': 'shared reference: natural FixMatch, lambda_u = 1.0', 'G2': 'supervised-aligned U gradient',
          'G3': 'natural orthogonal U gradient', 'G4': 'random orthogonal U gradient',
          'G5': 'conflict-removed U gradient', 'G6': 'magnitude-regulated U gradient',
          'U4-A': 'structured local pseudo-label corruption (shift)',
          'U4-B': 'random spatial pseudo-label corruption (permutation)',
          'U4-C': 'soft prediction consistency', 'U4-D': 'one-layer feature consistency',
          'SCALE': 'one AdamW step per candidate gradient at the same state',
          'EPS': 'epsilon regime of the saved optimiser states',
          'T1': 'early state, LR-M, natural U gradient', 'T2': 'early state, LR-M, aligned U gradient',
          'T3': 'middle state, LR-M, natural U gradient', 'T4': 'middle state, LR-M, aligned U gradient',
          'T5': 'middle state, LR-L, natural U gradient', 'T6': 'middle state, LR-L, aligned U gradient',
          'PROBE': 'offline counterfactual gradient probe', 'Q': 'offline pseudo-label quality and gradient utility',
          'REP': 'lightweight representation analysis of the final checkpoints'}
HYPS = {'H1': 'H1 semantic constraint: the U term works because its targets carry correct semantic / '
              'spatial information.',
        'H2': 'H2 supervised amplification: the benefit of the U term is carried by its magnitude along '
              'the supervised direction.',
        'H3': 'H3 complementary gradient: unlabeled data supplies a specific useful direction orthogonal '
              'to the supervised gradient.',
        'H4': 'H4 gradient conflict / implicit regularisation: the part of the U gradient that opposes '
              'the supervised gradient is either harmful or a useful regulariser.',
        'H5': 'H5 training-state dependence: the value of the natural U direction depends on the state of '
              'the learner and on the learning rate.',
        'MAG': 'Magnitude regulation (G6): a fixed U / S magnitude ratio reproduces the benefit; the '
               'natural magnitude dynamics are not needed.'}


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def ok(x):
    try:
        if x is None or pd.isna(x):
            return False
    except (TypeError, ValueError):
        return x is not None
    return not isinstance(x, float) or math.isfinite(x)


def pc(x, nd=2):
    return f'{100 * x:.{nd}f}' if ok(x) else 'n/a'


def pn(x, nd=3):
    return f'{x:.{nd}f}' if ok(x) else 'n/a'


def dpt(x, nd=2):
    return f'{100 * x:+.{nd}f}' if ok(x) else 'n/a'


def md_table(headers, rows):
    def c(v):
        return str(v).replace('|', '\\|').replace('\n', ' ')
    out = ['| ' + ' | '.join(c(h) for h in headers) + ' |', '|' + '---|' * len(headers)]
    out += ['| ' + ' | '.join(c(x) for x in row) + ' |' for row in rows]
    return '\n'.join(out)


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        f.write(text)
    os.replace(tmp, path)


def _flag(argv, name, default):
    """Value of `--name value` in a registered command, or `default`."""
    return argv[argv.index(name) + 1] if name in argv else default


def _snapshot_problems(run_dir):
    """Reads the CODE SNAPSHOT of a run (what actually ran). The harness that
    builds the labelled-loss weight must be the unmasked one, the U-mechanism
    harnesses must not override it, and the loop must apply the plain gate with
    a fixed weight. REF is checked in both of its snapshots (epochs 0-47, 48-74)."""
    out = []
    codes = [os.path.join(run_dir, 'code')]
    v1 = os.path.join(run_dir, 'epochs0-47_v1_harness', 'code')
    if os.path.isdir(v1):
        codes.append(v1)
    for code in codes:
        tag = os.path.relpath(code, run_dir)
        ex = os.path.join(code, 'semi__experiments')

        def classes(fname):
            path = os.path.join(ex, fname)
            if not os.path.isfile(path):
                return {}
            res = {}
            for node in ast.walk(ast.parse(open(path).read())):
                if isinstance(node, ast.ClassDef):
                    res[node.name] = (node, [ast.unparse(b).split('.')[-1] for b in node.bases])
            return res

        def build_mask(node):
            return [f for f in node.body if isinstance(f, ast.FunctionDef) and f.name == 'build_mask']

        gain = classes('train_u_gain.py').get('UGainHarness')
        bm = build_mask(gain[0]) if gain else []
        if not bm or 'mask_weight_nomask' not in ast.unparse(bm[0]):
            out.append(f'{tag}: labelled-loss weight is not mask_weight_nomask')
        for fname in ('train_u_mech.py', 'umech_v2_harness.py'):
            for name, (node, bases) in classes(fname).items():
                if any(b in ('UGainHarness', 'UMechHarness') for b in bases) and build_mask(node):
                    out.append(f'{tag}: {name} overrides build_mask')
        core = os.path.join(ex, 'common', 'train_core.py')
        if os.path.isfile(core):
            src = open(core).read()
            for needle in ('selected_u = (conf_u_w >= conf_thresh) & valid_u',
                           "elif args.loss_u_mode == 'fixed':", 'effective_w_u = args.loss_u_weight'):
                if needle not in src:
                    out.append(f'{tag}: train_core.py differs ({needle[:44]})')
        else:
            out.append(f'{tag}: no snapshot of common/train_core.py')
    return out


def _config_problems(aid, cfg, run_dir):
    """The closed setting, read from one run's saved configuration and code snapshot."""
    bad = []
    spec = cfg.get('u_term_spec') or {}
    ae = cfg.get('args_effective') or {}
    yc = cfg.get('cfg') or {}
    if ae.get('u_gt_diagnostic', False):
        bad.append(f'{aid}: u_gt_diagnostic')
    for k, want in (('select_mode', 'binary'), ('norm', 'valid'), ('class_mode', 'all'),
                    ('balance', 'none'), ('boundary_mode', 'all'), ('teacher', 'ema'),
                    ('targets', 'teacher'), ('student_view', 'strong'), ('schedule', 'constant')):
        if spec.get(k) != want:
            bad.append(f'{aid}: {k}={spec.get(k)}')
    if float(spec.get('keep_frac', 1.0)) != 1.0 or float(spec.get('lambda_u', 1.0)) != 1.0:
        bad.append(f'{aid}: keep_frac / lambda_u')
    if int(ae.get('seed', A.SEED)) != A.SEED:
        bad.append(f'{aid}: seed {ae.get("seed")}')
    if ae.get('loss_u_mode') != 'fixed':
        bad.append(f'{aid}: loss_u_mode {ae.get("loss_u_mode")}')
    if ae.get('loss_denominator_control', 'retained_mean') != 'retained_mean':
        bad.append(f'{aid}: loss_denominator_control {ae.get("loss_denominator_control")}')
    if int(yc.get('epochs') or 0) != A.EPOCHS or abs(float(yc.get('conf_thresh', -1.0)) - 0.95) > 1e-9:
        bad.append(f'{aid}: epochs / conf_thresh')
    if int(ae.get('max_iterations') or 0):
        bad.append(f'{aid}: max_iterations')
    bad.extend(f'{aid}: {x}' for x in _snapshot_problems(run_dir))
    return bad


def isolation_report(data):
    """Checks every training run that exists against what the registry
    registered and against the closed setting: no unlabelled ground truth, no
    lever beyond the plain binary confidence gate, one knob per arm, and - in
    the CODE SNAPSHOT of the run - an unmasked labelled loss. The historical
    same-seed runs that serve as reference (fluctuation reference, hist20 /
    hist60 checkpoints) get the same configuration and snapshot checks.
    Returns (ok, problems, number of runs checked, of which historical)."""
    bad, n, nh = [], 0, 0
    for aid in Z.TRAIN_IDS:
        r = data['runs'][aid]
        cfg = r['config']
        if not cfg:
            continue
        n += 1
        bad.extend(_config_problems(aid, cfg, r['dir']))
        spec, ae = cfg.get('u_term_spec') or {}, cfg.get('args_effective') or {}
        # the run must have executed what the registry registered
        argv = data['arms'][aid].argv
        for flag, key, default, cast in (('--grad_mode', 'grad_mode', 'natural', str),
                                         ('--v2_corrupt', 'v2_corrupt', 'none', str),
                                         ('--lr_mode', 'lr_mode', 'native', str),
                                         ('--loss_u_weight', 'loss_u_weight', '1.0', float),
                                         ('--max_epochs', 'max_epochs', '0', int)):
            want, got = cast(_flag(argv, flag, default)), cast(ae.get(key, default))
            if want != got:
                bad.append(f'{aid}: {key} registered {want}, run {got}')
        if ('--fork_continue' in argv) != bool(ae.get('fork_continue')):
            bad.append(f'{aid}: fork_continue')
        if '--init_checkpoint' in argv and os.path.basename(str(ae.get('init_checkpoint') or '')) != \
                os.path.basename(_flag(argv, '--init_checkpoint', '')):
            bad.append(f'{aid}: init_checkpoint')
    for hid, h in (data.get('hist') or {}).items():
        cfg = h.get('config')
        if not cfg:
            continue
        n, nh = n + 1, nh + 1
        bad.extend(_config_problems(f'{hid} ({h.get("exp", "historical run")})', cfg, h['dir']))
        if (ae := (cfg.get('args_effective') or {})).get('grad_mode', 'natural') not in (None, 'natural'):
            bad.append(f'{hid}: grad_mode {ae.get("grad_mode")}')
    return (not bad), bad, n, nh


def isolation_sentence(data):
    ok_, bad, n, nh = isolation_report(data)
    if ok_:
        return (f'No ground truth of the unlabelled training cases is loaded and no lever beyond the plain '
                f'confidence gate is active: checked in the saved configuration and the code snapshot of the '
                f'{n - nh} training run(s) of the matrix present and of the {nh} historical same-seed '
                f'reference run(s) (`u_gt_diagnostic` False, select_mode binary, norm valid, class_mode all, '
                f'keep_frac 1, lambda_u 1.0, loss_u_mode fixed, seed 2026, labelled-loss weight '
                f'`mask_weight_nomask`). The per-class trigger bookkeeping inherited from TriggerMatchV2 '
                f'(`mastered` / `LABELED_ACTIVE` and the `raw_gt` / `correct` / `wrong` counts of the run logs) '
                f'uses the EMA teacher\'s confident predictions on the LABELLED batch against labelled ground '
                f'truth; its state is logged only and changes no gradient.')
    return (f'Configuration / snapshot check of the {n} run(s) present ({nh} historical) found exceptions: '
            + '; '.join(bad))


def is_train(arm):
    return arm.kind in ('train', 'reuse')          # REF is the reused reference run


def fork_epoch(arm):
    return int(os.path.basename(arm.argv[arm.argv.index('--init_checkpoint') + 1])[len('fork_ep'):-4])


def phases_of(arm):
    if arm.group == 'U6':
        e = fork_epoch(arm)
        return ((f'epochs {e + 1}-{e + 10}', e + 1, e + 10),)
    return Z.PHASES


def end_text(arm):
    return f'epoch {fork_epoch(arm) + 10} (window end)' if arm.group == 'U6' else 'epoch 74'


def status_text(arm, r):
    st = r['state']
    if st == 'done':
        return 'completed'
    if st == 'failed':
        return 'failed (3 attempts used)'
    if st == 'running':
        e = max(r['ema']) if r['ema'] else None
        return f'running (last validated epoch {e})' if e is not None else 'running (no validation yet)'
    return 'pending (not started)'


# ---------------------------------------------------------------------------
# per-arm summaries (all numbers read from files)
# ---------------------------------------------------------------------------

def energy_split(r, lo, hi):
    """Share of ||g_u||^2 in the positive / negative parallel part and the
    orthogonal part, from the sampled natural steps."""
    g = r['grad']
    if g is None or 'grad_cos_lu' not in g or not len(g):
        return {}
    d = g[(g['epoch'] >= lo) & (g['epoch'] <= hi)].dropna(subset=['grad_cos_lu'])
    if not len(d):
        return {}
    c = d['grad_cos_lu']
    e = (d['grad_norm_orth'] ** 2) / (d['grad_norm_u'] ** 2).replace(0, np.nan)
    return dict(pos=float((c.clip(lower=0) ** 2).mean()), neg=float (((-c).clip(lower=0) ** 2).mean()),
                perp=float(((1 - c ** 2).clip(lower=0)).mean()), e_perp=float(e.mean()),
                cos_mean=float(c.mean()), r_median=float(d['grad_ratio_u_l'].median()),
                r_p10=float(d['grad_ratio_u_l'].quantile(0.1)), r_p90=float(d['grad_ratio_u_l'].quantile(0.9)),
                conflict=float(d['grad_conflict'].mean()) if 'grad_conflict' in d else float('nan'),
                n=int(len(d)))


def layer_phase(r, lo, hi):
    ge = r['grad_epoch']
    if ge is None or f'gl_ushare_head' not in ge.columns:
        return {}
    out = {p: dict(share=Z.phase_mean(ge, f'gl_ushare_{p}', lo, hi), cos=Z.phase_mean(ge, f'gl_cos_{p}', lo, hi),
                   conflict=Z.phase_mean(ge, f'gl_conflict_{p}', lo, hi),
                   ratio=Z.phase_mean(ge, f'gl_norm_u_{p}', lo, hi) / Z.phase_mean(ge, f'gl_norm_s_{p}', lo, hi))
           for p in PARTS}
    for b, ps in BLOCKS:
        v = [out[p]['share'] for p in ps if ok(out[p]['share'])]
        out['block_' + b] = dict(share=float(np.sum(v)) if len(v) == len(ps) else float('nan'))
    return out


BLOCK_KEYS = ('block_encoder', 'block_bottleneck', 'block_decoder', 'block_head')


def update_phase(r, lo, hi):
    ue, u = r['upd_epoch'], r['upd']
    out = {}
    if ue is not None and len(ue):
        for c in ('upd_rel_norm', 'upd_cos_s', 'upd_cos_u', 'upd_cos_u_app', 'upd_cos_total',
                  'upd_norm_encoder', 'upd_norm_bottleneck', 'upd_norm_decoder', 'upd_norm_head'):
            out[c] = Z.phase_mean(ue, c, lo, hi)
        d = ue[(ue['epoch'] >= lo) & (ue['epoch'] <= hi)]
        out['n_steps'] = int(pd.to_numeric(d['n_upd_steps'], errors='coerce').sum()) if len(d) else 0
        for fb in ('no_u', 'no_s', 'no_perp', 'nonfinite', 'zero_noise'):
            if f'fb_{fb}' in ue and len(d):
                out[f'fb_{fb}'] = int(pd.to_numeric(d[f'fb_{fb}'], errors='coerce').sum())
    if u is not None and len(u):
        out['update_norm'] = Z.phase_mean(u, 'update_norm', lo, hi)
        out['lr'] = Z.phase_mean(u, 'lr', lo, hi)
    return out


def semantic_phase(arm, r, lo, hi):
    out = {}
    ue = r['u_epoch']
    if ue is not None and len(ue):                     # V1 diagnostics: every arm, all epochs
        for c in ('sel_rate', 'conf_mean', 'conf_p10', 'entropy_mean', 'agree_all', 'agree_selected', 'pseudo_fg_frac'):
            out[c] = Z.phase_mean(ue, c, lo, hi)
    pl = r['pl']
    if pl is not None and len(pl):                     # V2 statistics (foreground / background), REF: from epoch 48
        for c in ('conf_mean', 'conf_fg', 'conf_bg', 'conf_sel', 'ent_mean', 'sel_rate', 'sel_rate_fg', 'sel_rate_bg'):
            v = Z.phase_mean(pl, c, lo, hi)
            if ok(v) or c not in out:
                out[c] = v
    corr = r['corr']
    if corr is not None and len(corr):
        for c in ('coverage_actual', 'region_frac_of_valid', 'changed_rate', 'fg_changed_rate', 'bg_changed_rate'):
            out[c] = Z.phase_mean(corr, c, lo, hi)
        t = corr[(corr['epoch'] >= lo) & (corr['epoch'] <= hi)]
        td = [c for c in t.columns if c.startswith('target_dice_c')]
        if td and len(t):
            m = t[td].astype(float).mean()
            out['target_dice_min'] = float(m.min())
            out['target_dice_min_class'] = td[int(m.values.argmin())].replace('target_dice_c', 'class ')
            out['target_dice_mean'] = float(m.mean())
        cr = [c for c in t.columns if c.startswith('corrupt_rate_c')]
        if cr and len(t):
            out['corrupt_rate_mean'] = float(t[cr].astype(float).mean().mean())
    g = r['grad']
    if g is not None and len(g):
        for c in ('feat_sim', 'feat_var', 'cos_u_hard', 'norm_ratio_u_hard', 'hard_grad_norm'):
            if c in g.columns:
                out[c] = Z.phase_mean(g, c, lo, hi)
    tg0 = r['targets']
    if tg0 is not None and len(tg0):
        for c in ('soft_max_prob', 'soft_kl_hard'):         # per-epoch statistics of the soft-target path
            if c in tg0.columns:
                out[c] = Z.phase_mean(tg0, c, lo, hi)
    tg = r['targets']
    if tg is not None and len(tg):
        t = tg[(tg['epoch'] >= lo) & (tg['epoch'] <= hi)]
        if len(t) and 'n_changed' in t:
            ns = pd.to_numeric(t['n_selected'], errors='coerce').sum()
            out['changed_frac_of_selected'] = (pd.to_numeric(t['n_changed'], errors='coerce').sum() / ns) if ns else float('nan')
        if len(t) and 'sel_acc_after' in t:
            out['sel_acc_before'] = Z.phase_mean(tg, 'sel_acc_before', lo, hi)
            out['sel_acc_after'] = Z.phase_mean(tg, 'sel_acc_after', lo, hi)
    return out


def probe_row(data, ckpt_sub, cand):
    ps = data['offline'].get('probe_summary')
    if ps is None or not len(ps) or cand is None:
        return None
    d = ps[(ps['candidate'] == cand) & ps['ckpt'].astype(str).str.contains(ckpt_sub)]
    return d.iloc[0] if len(d) else None


def arm_facts(arm, data, t):
    r = data['runs'].get(arm.id, {}) if is_train(arm) else {}
    f = dict(arm=arm, r=r, status=status_text(arm, r) if r else offline_status(arm, data))
    if not is_train(arm):
        return f
    f['fv'] = Z.final_values(arm, r)
    ref = data['runs']['REF']['ema']
    end = Z.end_epoch(arm)
    f['ref_end'] = ref.get(end)
    f['delta'] = (f['fv']['final_ema'] - f['ref_end']
                  if ok(f['fv'].get('final_ema')) and ok(f['ref_end']) else None)
    f['phases'] = []
    for name, lo, hi in phases_of(arm):
        f['phases'].append(dict(name=name, lo=lo, hi=hi, g=Z.phase_cols(r['grad_epoch'], [
            'grad_norm_l', 'grad_norm_u', 'grad_ratio_u_l', 'grad_share_u', 'grad_cos_lu',
            'grad_norm_parallel', 'grad_norm_orth', 'grad_conflict', 'grad_norm_u_after',
            'grad_cos_after', 'lambda_eff', 'intervened_frac', 'norm_match_err', 'removed_norm'], lo, hi),
            energy=energy_split(r, lo, hi), layer=layer_phase(r, lo, hi), upd=update_phase(r, lo, hi),
            sem=semantic_phase(arm, r, lo, hi)))
    return f


def offline_status(arm, data):
    if arm.id == 'EPS':
        ok_ = data.get('adam_eps') is not None and len(data['adam_eps']) > 0
    else:
        key = {'PROBE': 'probe_summary', 'Q': 'quality_checkpoints', 'REP': 'representation',
               'SCALE': 'adam_scale'}[arm.id]
        ok_ = key in data['offline']
    return 'available (offline output present)' if ok_ else 'pending (offline output not present)'


# ---------------------------------------------------------------------------
# rule-based reading (rules fixed in docs/U_GAIN_MECHANISM_V2_DESIGN.md before training)
# ---------------------------------------------------------------------------

def band(d, eps=Z.EPS):
    if not ok(d):
        return 'n/a'
    return 'within' if abs(d) <= eps else ('above' if d > 0 else 'below')


def read_arm(arm, data, t):
    """(verdict, reason, implication) of one training arm from its final difference."""
    if not is_train(arm):
        return ('Diagnostic only', 'No hypothesis is decided by this experiment alone; it supplies the '
                'validation-gradient and quality evidence of the other rows.', 'Used as evidence in the '
                'integrated hypothesis table.')
    r = data['runs'][arm.id]
    if r['state'] != 'done':
        return ('Blocked', f'{status_text(arm, r)}: an unfinished run is not a result.',
                'none until the run is completed')
    d = Z.final_values(arm, r)
    x, ref = d['final_ema'], data['runs']['REF']['ema'].get(Z.end_epoch(arm))
    e = (f'({dpt(x - ref)} Dice points against REF {pc(ref)}, empirical fluctuation reference '
         f'{100 * Z.EPS:.1f} points)' if ok(x) and ok(ref) else '(final value not available)')
    if arm.id == 'REF':
        return ('n/a (reference trajectory)',
                f'Final EMA Dice {pc(x)} at epoch 74. This run defines the comparison for every other arm; '
                'it is not itself evidence for a hypothesis.', 'Shared reference of U4, U5 and U6-T.')
    b = band(x - ref) if ok(x) and ok(ref) else 'n/a'
    aid = arm.id
    if aid == 'G2':
        if b == 'within':
            return ('Supported in current setting', 'G2 ends within the same-seed rerun reference of REF: a U gradient of the '
                    'same magnitude along the supervised direction reproduces the benefit ' + e,
                    'Optimisation strength, not the U direction, is what matters here (Scenario A).')
        if b == 'below':
            return ('Not supported', 'G2 ends below REF: a U gradient of the natural magnitude along the supervised '
                    'direction does not reproduce the benefit ' + e + hist_clause(aid, data),
                    'A direction-specific mechanism is required; go to G3 / G4 (Scenario B).')
        return ('Partially supported', 'G2 ends above REF, outside the band ' + e,
                'Supervised amplification is at least as good as the natural U term in this run; '
                'read with G3 / G4.')
    if aid in ('G3', 'G4'):
        other, o_name = ('G4', 'G4 random orthogonal') if aid == 'G3' else ('G3', 'G3 natural orthogonal')
        y = data['runs'][other]['ema'].get(74)
        d34 = (x - y) if (ok(x) and ok(y)) else None
        if aid == 'G3':
            if b in ('within', 'above'):
                return ('Supported in current setting', 'The natural orthogonal component alone keeps the benefit '
                        f'of REF {e}; difference to {o_name}: {dpt(d34)}.', 'Complementary directions matter (Scenario B).')
            return ('Not supported', 'The natural orthogonal component alone loses against REF ' + e,
                    'The component along the supervised gradient is needed; see G2.')
        b4 = band(d34)
        if b4 == 'within':
            return ('Inconclusive', 'Random and natural orthogonal gradients end within the band of each other '
                    f'({dpt(d34)}); any orthogonal gradient of this size behaves alike ' + e,
                    'An implicit regulariser of this size, not a specific direction.')
        if b4 == 'above':
            return ('Partially supported', 'The random orthogonal gradient ends above the natural one ' + e,
                    'The natural direction is not specifically useful in this run.')
        return ('Supported in current setting (the specific direction matters)',
                'The random orthogonal gradient ends below the natural orthogonal one ' + e,
                'The specific natural direction carries information (Scenario B).')
    if aid == 'G5':
        if b == 'above':
            return ('Contradicted as a useful component', 'Removing the conflicting part helps ' + e,
                    'Simple conflict removal is a cheap gain; the negative-parallel part is harmful here.')
        if b == 'below':
            return ('Supported as implicit regularisation', 'Removing the conflicting part hurts ' + e,
                    'Do not remove gradient conflict blindly (Scenario C).')
        return ('Inconclusive', 'Removing the conflicting part changes nothing beyond the band ' + e +
                hist_clause(aid, data), 'Conflict is neither harmful nor needed in this setting.')
    if aid == 'G6':
        if b == 'within':
            sp_ = Z.g6_spike_text(data)
            return ('Partially supported',
                    'A fixed magnitude ratio ends within the same-seed rerun reference of REF ' + e +
                    hist_clause(aid, data) + '. Collapse caused by the rule: ' +
                    (((sp_[4].upper() + sp_[5:]) if sp_.startswith('G6: ') else sp_) if sp_ else 'not available'),
                    'The final score alone does not call for a magnitude controller, but the fixed ratio is not '
                    'safe at the steps where the natural ratio collapses (Scenario D).')
        if b == 'below':
            return ('Not supported', 'A fixed magnitude ratio loses against the natural magnitude ' + e,
                    'The natural magnitude dynamics carry information.')
        return ('Partially supported', 'A fixed magnitude ratio ends above REF ' + e,
                    'Gradient scale stabilisation deserves a follow-up (Scenario D), without a lambda_u search.')
    if aid.startswith('U4'):
        u4_imp = {
            'U4-A': ('The correct image-label correspondence of the targets matters for the U term, at the strength '
                     'tested (about 2 % of the selected voxels changed).',
                     'At the strength tested (about 2 % of the selected voxels changed) a wrong correspondence costs '
                     'nothing measurable; read with U4-B.'),
            'U4-B': ('Labels without any spatial organisation in the region cost more than the shifted labels: the '
                     'correspondence of the targets matters for the U term.',
                     'Wrong spatial targets cost nothing measurable; read with U4-A.'),
            'U4-C': ('The hard one-hot form of the pseudo-label is not needed: the distribution of the teacher as a '
                     'soft target keeps the benefit.',
                     'The soft target loses part of the benefit: the hard one-hot form of the pseudo-label matters.'),
            'U4-D': ('A class-free feature consistency at one layer does not replace the class-target U loss.',
                     'A class-free feature consistency at one layer keeps the benefit: the class target is not '
                     'needed.')}[aid]
        if b == 'within':
            return ('Not supported', f'{aid} ends within the band of REF: the intervention costs nothing ' + e +
                    hist_clause(aid, data), u4_imp[1])
        if b == 'below':
            return ('Supported in current setting', f'{aid} ends below REF: the intervention removes part of the '
                    'benefit ' + e + hist_clause(aid, data), u4_imp[0])
        return ('Contradicted', f'{aid} ends above REF ' + e, 'The intervention helps in this run; inspect before '
                'drawing any conclusion.')
    if arm.group == 'U6':
        pair = {'T1': 'T2', 'T2': 'T1', 'T3': 'T4', 'T4': 'T3', 'T5': 'T6', 'T6': 'T5'}[aid]
        p = data['runs'][pair]['ema'].get(Z.end_epoch(arm))
        dd = (x - p) if (ok(x) and ok(p)) else None
        return ('See the U6 group (paired difference)',
                f'EMA Dice {pc(x)} at {end_text(arm)}; paired difference {aid} - {pair} = {dpt(dd)}; '
                f'REF at the same epoch {pc(ref)}. The verdict of this group is the state / learning-rate '
                'interaction, evaluated on the four pairs together.', 'Contributes to H5.')
    return ('Inconclusive', e, 'none')


def hypothesis_verdicts(data, t):
    return {row['Hypothesis']: row for _, row in t['Hypothesis_Status'].iterrows()}


def prog_note(data, aid):
    """For a G arm that is still running: its last validated epoch next to REF, marked as no result."""
    r = data['runs'].get(aid)
    if not r or r['state'] == 'done' or not r['ema']:
        return ''
    e = max(r['ema'])
    refv = data['runs']['REF']['ema'].get(e)
    return (f'- Progress only, no result: {aid} is at epoch {e} with EMA Dice {pc(r["ema"][e])} against REF '
            f'{pc(refv)} at the same epoch.')


def fig1_note():
    """The measured strength of the U4-A shift on the patch of figure 1 (numbers from fig1_meta.json)."""
    m = Z._json(os.path.join(Z.OFF, 'fig1_meta.json'))
    if not m or not m.get('u4a') or not m.get('u4b'):
        return ('- U4-A moves pseudo-labels only where the shifted label differs from the original one (boundaries '
                'and thin structures): a neutral U4-A cannot be read as "correspondence does not matter" without '
                'the changed-voxel rates of the run.')
    a, b = m['u4a'], m['u4b']

    def fmt(x):
        return (f'{100 * x["n_changed"] / x["n_selected"]:.1f} % of the selected voxels ({100 * x["n_fg_changed"] / x["n_fg_sel"]:.1f} % '
                f'of the selected foreground, {100 * x["n_bg_changed"] / x["n_bg_sel"]:.1f} % of the selected background)')
    return (f'- U4-A is a weak intervention by construction: on the patch of figure 1 (checkpoint of epoch 34) the '
            f'shift changes {fmt(a)} against {fmt(b)} for the permutation U4-B, although the corrupted region covers '
            f'{100 * a["n_region_sel"] / a["n_selected"]:.1f} % of the selected voxels (the shift leaves homogeneous '
            'regions unchanged). A neutral U4-A therefore cannot be read as "correspondence does not matter"; U4-A '
            'is read together with the changed-voxel rates of its own run.')


def sign_totals(data):
    """Computed totals of the sign table: batches with cos > 0 over all checkpoints and over those before
    the last one (where training is over and the learning rate is void)."""
    sg = data['offline'].get('probe_signs')
    if sg is None or not len(sg):
        return None
    out = []
    for label, d in (('all ' + str(len(sg)) + ' checkpoints', sg),
                     ('the ' + str(max(len(sg) - 1, 0)) + ' checkpoints before the last one', sg.iloc[:-1])):
        if not len(d):
            continue
        parts = []
        for name, _, _ in Z.SIGN_COLS[:4]:
            k = sum(int(str(x).split(' of ')[0]) for x in d[name])
            n = sum(int(str(x).split(' of ')[1]) for x in d[name])
            parts.append(f'{name.split(" (")[0]} {k} of {n}')
        out.append(f'- Totals over {label}: ' + '; '.join(parts) + '.')
    return out


def no_u_scale(data, x):
    """'For scale: the plain FixMatch arms without a U term of the earlier U-gain study ... end at 78.54 (seed
    2026; mean of 5 runs 78.73); against that line the arm keeps 47 % of the gain of REF (84.44)' or None."""
    ha = data.get('hist_arms')
    ref = (data['runs'].get('REF') or {}).get('ema', {}).get(74) if data['runs'].get('REF') else None
    if ha is None or not ok(x) or not ok(ref) or 'final_ema' not in ha.columns:
        return None
    try:
        plain = ha[(ha['status'].astype(str).str.upper() == 'COMPLETED') & (ha['block'] == 'ref')
                   & (~ha['diagnostic_only'].astype(bool)) & (pd.to_numeric(ha['lambda_u'], errors='coerce') == 0)]
    except KeyError:
        return None
    m = pd.to_numeric(plain['final_ema'], errors='coerce').dropna()
    s_ = pd.to_numeric(plain[plain['seed'] == Z.A.SEED]['final_ema'], errors='coerce').dropna()
    if not len(m):
        return None
    base = float(s_.mean()) if len(s_) else float(m.mean())
    gain = ref - base
    kept = (x - base) / gain if gain > 0 else float('nan')
    return (f'For scale: the plain FixMatch arms without a U term of the earlier U-gain study (historical '
            f'background, not re-run here) end at '
            + (' and '.join(pc(v) for v in s_) + f' (seed {Z.A.SEED}, {len(s_)} runs)' if len(s_) else '')
            + f'; mean of {len(m)} runs over 3 seeds {pc(float(m.mean()))}'
            + f'; against the seed-{Z.A.SEED} line the arm keeps {100 * kept:.0f} % of the gain of REF ({pc(ref)})')


def u4_strength(data, aid):
    """How strong the U4-A / U4-B corruption actually was (mean over the epochs of the run)."""
    if aid not in ('U4-A', 'U4-B'):
        return None
    c = (data['runs'].get(aid) or {}).get('corr')
    if c is None or not len(c) or 'changed_rate' not in c.columns:
        return None
    ch = pd.to_numeric(c['changed_rate'], errors='coerce').dropna()
    fg = pd.to_numeric(c['fg_changed_rate'], errors='coerce').dropna()
    if not len(ch) or not len(fg):
        return None
    return (f'the corruption changed {100 * ch.mean():.1f} % of the selected voxels, {100 * fg.mean():.1f} % of the '
            f'selected foreground voxels (mean over {len(ch)} epochs)')


def r_medians(data):
    """Median U / S norm ratio over the sampled steps of G2 and of REF."""
    out = []
    for aid in ('G2', 'REF'):
        v = pd.to_numeric(data['runs'][aid]['grad']['grad_ratio_u_l'], errors='coerce').dropna()
        out.append(f'{v.median():.2f}' if len(v) else 'n/a')
    return tuple(out)


def aligned_vs_natural(data, cand='G2'):
    """Mean paired difference of the alignment with g_v against the natural gradient, per checkpoint:
    'below the natural one at epochs 10, 20, 34 and 60 (by 0.068, ..., on average over the batches); the same
    as the natural one at epoch 52; above the natural one at epoch 74 (by 0.046)'."""
    pp = data['offline'].get('probe_paired')
    if pp is None or not len(pp):
        return None
    x = pp[pp['candidate'] == cand].dropna(subset=['d_cos_mean']).sort_values('epoch')
    if not len(x):
        return None
    groups = {'below': [], 'equal': [], 'above': []}
    for _, r in x.iterrows():
        m = float(r['d_cos_mean'])
        groups['below' if m < -5e-3 else 'above' if m > 5e-3 else 'equal'].append((int(r['epoch']), abs(m)))

    def when(k):
        es = [e for e, _ in groups[k]]
        return (f'epochs {", ".join(str(e) for e in es[:-1])} and {es[-1]}' if len(es) > 1
                else f'epoch {es[0]}') if es else None

    def by(k):
        return ', '.join(f'{m:.3f}' for _, m in groups[k])

    parts = []
    if groups['below']:
        parts.append(f'below the natural one at {when("below")} (by {by("below")} on average over the batches)')
    if groups['equal']:
        parts.append(f'the same as the natural one at {when("equal")}')
    if groups['above']:
        parts.append(f'above the natural one at {when("above")} (by {by("above")} on average over the batches)')
    return '; '.join(parts) if parts else None


def intervened_pct(data, aid):
    """Share of the sampled steps on which an arm changed the U gradient."""
    ge = data['runs'][aid]['grad_epoch']
    if ge is None or not len(ge) or 'intervened_frac' not in ge.columns:
        return 'n/a'
    f = pd.to_numeric(ge['intervened_frac'], errors='coerce').dropna()   # per-epoch share of all steps
    return f'{100 * f.mean():.1f}' if len(f) else 'n/a'


def hist_clause(aid, data):
    """'; against the earlier natural runs of the same seed: -1.06 and -0.72 Dice points' (empty when unknown)."""
    ref_end = data['runs']['REF']['ema'].get(74)
    v = data['runs'][aid]['ema'].get(74)
    ds = [100 * (v - h['ema'].get(74)) for h in data['hist'].values()
          if ok(v) and ok(ref_end) and ok(h.get('ema', {}).get(74))]
    return ('; against the earlier natural runs of the same seed: ' + ' and '.join(f'{x:+.2f}' for x in ds)
            + ' Dice points') if ds else ''


def paired_summary(data, cands, cks=('early', 'hist20', 'middle', 'late', 'hist60', 'final')):
    """Compact lines from the paired probe table: 'middle (epoch 34): G4 less aligned than the natural
    gradient in 10 of 10 batches (mean -0.202); G3 in 5 of 10 (mean -0.012)'."""
    pp = data['offline'].get('probe_paired')
    if pp is None or not len(pp):
        return None
    out = []
    for ck in cks:
        parts = [x_.split(': ', 1)[1].rstrip('.') for x_ in (Z.paired_text(pp, ck, c) for c in cands) if x_]
        if parts:
            out.append(f'{ck} (epoch {int(pp[pp["ckpt"] == ck]["epoch"].iloc[0])}): ' + '; '.join(parts))
    return out


def reading_rule_text(data):
    """How the arm-level labels were read; the numbers of the three natural runs come from the logs."""
    runs = [('HIST-r1', data['hist'].get('HIST-r1', {})), ('HIST-r2', data['hist'].get('HIST-r2', {})),
            ('REF', data['runs'].get('REF', {}))]
    vals = [(k, (r.get('ema') or {}).get(74)) for k, r in runs]
    vals = [(k, v) for k, v in vals if ok(v)]
    if len(vals) < 3:
        return None
    v = dict(vals)
    if 'REF' not in v:
        return None

    def d(aid):
        x = (data['runs'].get(aid) or {}).get('ema', {}).get(74)
        hs = [v[k] for k in ('HIST-r1', 'HIST-r2') if k in v]
        return (None if not ok(x) or len(hs) < 2 else
                (100 * (x - v['REF']), [100 * (x - h) for h in hs]))
    d6, d3 = d('G6'), d('G3')
    if d6 is None or d3 is None:
        return None
    return ('How the labels were read: an arm is compared with REF, with the same-seed rerun reference of 0.9 Dice '
            'points as an empirical guide, and next to it with the natural lambda_u = 1.0 runs of seed 2026 that the '
            'registry names as the reference (' + ', '.join(f'{pc(x)} ({k})' for k, x in vals) + '). Where the two '
            'readings differ, both are stated. G6 lies ' + f'{-d6[0]:.2f} points below REF but '
            + ' and '.join(f'{-x:.2f}' for x in d6[1]) + ' points below the two earlier natural runs and is not '
            'called supported; G3 lies ' + f'{-d3[0]:.2f} points below REF and '
            + ' and '.join(f'{-x:.2f}' for x in d3[1]) + ' points below them and is called supported in this '
            'setting, both numbers in its evidence.')


def confounder_line(data, label):
    """'- Confounders: ...' of one row of the hypothesis table (registered confounders and the ones found)."""
    it = (data.get('hyp_items') or {}).get(label) or {}
    c = it.get('confounders')
    return ('- Confounders: ' + '; '.join(c) + '.') if c else None


def same_state_lines(data, cands, what):
    q = paired_summary(data, cands)
    if not q:
        return []
    return [f'- Same state (offline probe, paired against the natural gradient on the same batches; alignment of '
            f'the total gradient with the diagnostic validation gradient g_v) — {what}:'] + [f'  - {x}' for x in q]


def hyp_for(arm):
    return arm.hypothesis if arm.hypothesis in HYPS else None


# ---------------------------------------------------------------------------
# individual experiment records (19 fixed sections, task section 11.4)
# ---------------------------------------------------------------------------

def formula_of(arm):
    if arm.group == 'U6':
        return Z.FORMULA['G2'] if '--grad_mode' in arm.argv else Z.FORMULA['REF']
    return Z.FORMULA.get(arm.id, Z.FORMULA['REF'])


DEFS = ('Definitions: g_s = grad L_s (labelled batch, L_s = (CE + Dice)/2); g_u = lambda_u * grad L_u with '
        'lambda_u = 1.0 and L_u = sum(CE * [conf >= 0.95 and valid]) / sum(valid); r = ||g_u|| / ||g_s||; '
        'rho = ||g_u||^2 / (||g_s||^2 + ||g_u||^2) (energy share, not a share of the update); '
        'c = cos(g_s, g_u); g_perp = g_u - (<g_u, g_s> / ||g_s||^2) g_s; E_perp = ||g_perp||^2 / ||g_u||^2; '
        'g~ = the U gradient handed to the optimizer; lambda_eff = ||g~|| / ||g_u||.')
def spread_text(data):
    """The single-seed limitation with the MEASURED spread of the same-seed reruns."""
    rs = data.get('rerun_spread')
    if not rs:
        return SINGLE
    sp = [100 * x['spread'] for x in rs]
    top = max(rs, key=lambda x: x['spread'])
    return (f'Single seed (2026): no cross-seed statistics. Same-seed, same-lambda_u reruns of the U-gain study '
            f'differ in final EMA Dice by {min(sp):.2f} to {max(sp):.2f} points ({len(rs)} pairs, median '
            f'{float(np.median(sp)):.2f}; largest: seed {top["seed"]}, lambda_u {top["lambda_u"]:g}, '
            f'{100 * top["lo"]:.2f} against {100 * top["hi"]:.2f}). That spread is an empirical reference for '
            f'reading an arm of this study, not a significance threshold: every arm shares one seed.')


SINGLE = ('Single seed (2026): no cross-seed statistics; the same-seed rerun spread of the U-gain study is an '
          'empirical reference, not a significance threshold.')   # fallback when the U-gain table is absent
CURVE_EPS = (0, 10, 20, 30, 34, 44, 52, 60, 66, 70, 74)


def final_extra(data, aid):
    fq, fpc = data['offline'].get('final_quality'), data['offline'].get('final_per_class')
    q = fq[fq['arm'] == aid].iloc[0] if (fq is not None and len(fq) and (fq['arm'] == aid).any()) else None
    p = fpc[fpc['arm'] == aid] if (fpc is not None and len(fpc)) else None
    return q, (p if p is not None and len(p) else None)


def first_cross(curve, level):
    for e in sorted(curve):
        if curve[e] >= level:
            return e, curve[e]
    return None, None


def organ_table(arm, r, data):
    end = Z.end_epoch(arm)
    ep = end if end in r['per_class_final'] else (max(r['per_class_final']) if r['per_class_final'] else None)
    if ep is None:
        return 'No per-organ validation yet.'
    ref = data['runs']['REF']['per_class_final'].get(ep)
    mine = r['per_class_final'][ep]
    _, p = final_extra(data, arm.id)
    rows = []
    is_ref = arm.id == 'REF'
    for i, organ in enumerate(Z.ORGANS):
        extra = ''
        if p is not None:
            x = p[p['class_id'] == i + 1]
            if len(x):
                extra = f"{x['precision'].iloc[0]:.3f} / {x['recall'].iloc[0]:.3f} / {x['hd95_mm'].iloc[0]:.1f}"
        row = [organ, pc(mine[i])] + ([] if is_ref else [pc(ref[i]) if ref else 'n/a',
                                                           dpt(mine[i] - ref[i]) if ref else 'n/a'])
        row.append(extra or 'n/a')
        rows.append(row)
    head = (f'Per-organ EMA Dice at the end epoch {ep}' if ep == end else
            f'Per-organ EMA Dice at the last validated epoch {ep} (**not final**)')
    cols = [head, arm.id] + ([] if is_ref else ['REF', 'delta (points)']) + ['final precision / recall / HD95 (mm)']
    return md_table(cols, rows)


def record_markdown(arm, data, t):
    if not is_train(arm):
        return offline_record(arm, data, t)
    f = arm_facts(arm, data, t)
    r, fv = f['r'], f['fv']
    aid = arm.id
    summ = r['summary']
    cfgv = (r['config'].get('u_term_spec') or {})
    hyp = hyp_for(arm)
    verdict, reason, impl = read_arm(arm, data, t)
    q, _ = final_extra(data, aid)
    L = [f'# {aid} — {TITLES[aid]}', '',
         f'> Research Task V2 · group {arm.group} · status: **{f["status"]}** · record generated '
         f'{time.strftime("%Y-%m-%d %H:%M %Z")} by `semi/experiments/umech_v2_report.py` from the run directory '
         'and the offline outputs. Numbers of an unfinished run are marked non-final.', '',
         '## Experiment ID', '',
         f'`{aid}` (registry: `results/u_gain_mechanisms_v2/MECHANISM_V2_EXPERIMENT_REGISTRY.yaml`, '
         f'group {arm.group}, priority {arm.priority}).', '',
         f'- Run name (`--exp`): `{arm.argv[arm.argv.index("--exp") + 1]}`',
         f'- Run directory: `{r["dir"]}`',
         f'- Code snapshot: `{r["dir"]}/code/`' + (
             ' and `epochs0-47_v1_harness/code/` (epochs 0-47)' if aid == 'REF' else '') +
         '; source hashes in `source_sha.txt`', '',
         '## Scientific question', '', arm.question, '',
         '## Hypothesis', '']
    if aid == 'REF':
        L += ['Reference trajectory (no hypothesis of its own). Every other arm is read against this run.']
    else:
        L += [HYPS.get(hyp, arm.hypothesis) if hyp else str(arm.hypothesis), '',
              f'- Independent variable: {arm.independent}', f'- Dependent variables: {arm.dependent}']
    L += ['', '## Motivation', '', Z.MOTIVATION.get(arm.group if arm.group != 'U6' else 'U6', Z.MOTIVATION['ref']),
          '', f'- Primary comparison: {arm.comparison}', '',
          '## Intervention', '', arm.intervention, '', f'Notes: {arm.notes}', '',
          '## Mathematical formulation', '',
          f'`{formula_of(arm)}`' + ('; fork: student, EMA teacher, AdamW state, RNG state and global step are '
          'restored from the reference checkpoint, the learning rate is then held constant' if arm.group == 'U6' else ''),
          '', DEFS, '',
          '## Controlled variables', '']
    L += [f'- {c}' for c in A.CONTROLLED]
    L += ['', '## Actual configuration', '']
    if r['state'] == 'done':
        L += [f'- Optimizer steps run: {summ.get("final_iter")}; epochs: {summ.get("final_epoch")} '
              f'(0-based); wall time {pn((summ.get("wall_time_sec") or 0) / 3600, 2)} GPU-hours'
              + (f'; training time as the sum of the {r["epoch_time"]["epochs"]} epoch durations of the run '
                 f'log: {pn(r["epoch_time"]["hours"], 2)} GPU-hours' if r.get('epoch_time') else '')
              + ('; this run resumed from its own epoch-47 checkpoint after an interruption, so the summary '
                 'wall time covers epochs 48-74 only' if aid == 'REF' else ''),
              f'- Peak GPU memory: {pn(summ.get("peak_gpu_mem_gb"), 2)} GB']
    else:
        last = fv['last_epoch']
        if r.get('epoch_time'):
            L += [f'- Training time so far, as the sum of {r["epoch_time"]["epochs"]} epoch durations of the '
                  f'run log: {pn(r["epoch_time"]["hours"], 2)} GPU-hours (grows until the run ends).']
        L += [f'- Not finished: {f["status"]}. Optimizer steps so far are in `per_iteration_metrics.csv`; '
              f'the numbers below are not a result.' + (f' Last validated epoch: {last}.' if last is not None else '')]
    L += [f'- Seed: {A.SEED}; lambda_u = 1.0; dataset FLARE10 (10 labelled / 40 unlabelled / 20 validation); '
          f'backbone unet_3D_wtcls; initial checkpoint: {arm.init}; budget: {arm.budget}',
          f'- Diagnostics: {arm.diagnostics}',
          f'- Command (as registered; the GPU is assigned by the dispatcher and is shown here for GPU 0): '
          f'`{" ".join(A.command(arm, 0))}`',
          '', '## Implementation', '', Z.IMPLEMENTATION[
              'REF' if aid == 'REF' else 'U4A' if aid in ('U4-A', 'U4-B') else 'U4C' if aid == 'U4-C' else
              'U4D' if aid == 'U4-D' else 'T' if arm.group == 'U6' else 'G'], '',
          'Unit tests: `semi/experiments/tests/test_umech_v2.py` (18 tests; full suite 109/109).', '',
          '## Quantitative results', '']
    te = r['train_ema'].get(Z.end_epoch(arm))
    rows = [['Final EMA validation Dice (' + end_text(arm) + ')', pc(fv['final_ema'])],
            ['Final student validation Dice', pc(fv['final_student'])],
            ['Best EMA Dice (epoch)', f'{pc(fv.get("best_ema"))} (epoch {fv.get("best_ema_epoch")})'
             + ('' if r['state'] == 'done' else ', so far')],
            ['REF final EMA Dice (same epoch)', pc(f['ref_end'])],
            ['Delta versus REF (Dice points)', dpt(f['delta'])],
            ['Train Dice (EMA model, 3 labelled cases)', pc(te)],
            ['Train - validation gap (Dice points)', dlt(fv.get('gap'))],
            ['Foreground precision / recall (offline, final EMA)',
             f'{q["fg_precision"]:.4f} / {q["fg_recall"]:.4f}' if q is not None and ok(q.get('fg_precision'))
             else 'not available (offline final evaluation not run for this arm)'],
            ['HD95 (mm, offline, final EMA; pooled 95th percentile, mean over classes)',
             f'{q["hd95_mean_mm"]:.2f} ({int(q["hd95_classes"])} classes)' if q is not None and ok(q.get('hd95_mean_mm'))
             else 'not available']]
    L += [md_table(['Metric', 'Value'], rows), '', organ_table(arm, r, data), '']
    if r['state'] != 'done':
        L += [f'> {f["status"]}: the values above are intermediate and must not be read as the outcome of '
              'the experiment.', '']
    # ---- dynamics
    L += ['## Training dynamics', '']
    refc = data['runs']['REF']['ema']
    if arm.group == 'U6':
        fe = fork_epoch(arm)
        eps = [e for e in range(fe, fe + 11) if e in refc or e in r['ema']]
    else:
        eps = [e for e in CURVE_EPS if (e in refc or e in r['ema'])
               and (e in r['ema'] or r['state'] == 'done')]        # a running arm: up to its last validated epoch
    rows = []
    for e in eps:
        rows.append([e, pc(r['ema'].get(e)), pc(r['student'].get(e)), pc(refc.get(e)),
                     dlt(r['ema'][e] - refc[e]) if (e in r['ema'] and e in refc) else 'n/a',
                     pc(r['train_ema'].get(e))])
    L += [md_table(['epoch', 'EMA Dice', 'student Dice', 'REF EMA Dice', 'EMA - REF (points)',
                    'train Dice (EMA)'], rows), '']
    cr = []
    for lev in (0.80, 0.83, 0.84):
        ea, va = first_cross(r['ema'], lev)
        er, vr = first_cross(refc, lev)
        cr.append(f'{lev:.2f}: {aid} at epoch {ea}' + (f' (REF: {er})' if er is not None else ' (REF: not reached)'))
    hit = [x for x in cr if 'at epoch None' not in x]
    if hit:
        L += ['First validated epoch at or above a Dice level: ' + '; '.join(hit), '']
    elif r['ema']:
        L += ['The EMA Dice has not reached 0.80 at a validated epoch yet.', '']
    if aid == 'REF':
        L += ['Interruption: the run stopped at 16:19:38 UTC, 251 iterations into epoch 48 (SIGHUP when the '
              'V1 tmux sessions were closed), and was resumed at 16:56 UTC from its own '
              '`latest.pth` of epoch 47, which the loop writes at the very end of an epoch with the student, the '
              'EMA teacher, the AdamW moments, the trigger state and the python / numpy / torch RNG states (log: `Restored RNG '
              'states from research checkpoint`). No generator is consumed by the natural loop outside those '
              'states, so the continuation is the same run; whether the batch order after epoch 47 coincides '
              'draw for draw with an uninterrupted run was not re-run to check. The update diagnostics therefore '
              'exist for epochs 48-74 only.', '']
    # ---- gradient
    L += ['## Gradient analysis', '',
          'The gradient diagnostics are sampled, not taken at every step: the split is logged every 100 '
          'iterations in the natural arms (5 per epoch) and every 25 iterations in the intervention arms '
          '(20 per epoch), although the intervention is applied at every step. A phase mean below rests on '
          '125 sampled steps (natural arm) or 500 (intervention arm); the actual update is measured every '
          '100 iterations in every arm (125 per phase).', '']
    for ph in f['phases']:
        g, en, up = ph['g'], ph['energy'], ph['upd']
        if not any(ok(v) for v in g.values()):
            continue
        rows = [['||g_s||', pn(g.get('grad_norm_l'))], ['||g_u||', pn(g.get('grad_norm_u'))],
                ['r = ||g_u|| / ||g_s|| (median, 10%-90% over sampled steps)',
                 f'{pn(en.get("r_median"))} ({pn(en.get("r_p10"))} - {pn(en.get("r_p90"))})' if en else 'n/a'],
                ['rho (energy share of the U gradient)', pn(g.get('grad_share_u'))],
                ['cos(g_s, g_u)', pn(g.get('grad_cos_lu'))],
                ['E_perp (orthogonal energy share)', pn(en.get('e_perp')) if en else 'n/a'],
                ['share of ||g_u||^2: parallel positive / negative / orthogonal',
                 f'{pc(en.get("pos"), 1)} / {pc(en.get("neg"), 1)} / {pc(en.get("perp"), 1)} %' if en else 'n/a'],
                ['conflict frequency (cos < 0)', pc(g.get('grad_conflict'), 1) + ' %'],
                ['||g~|| (applied)', pn(g.get('grad_norm_u_after'))],
                ['cos(g_s, g~)', pn(g.get('grad_cos_after'))],
                ['lambda_eff', pn(g.get('lambda_eff'))],
                ['steps with a conflicting component removed (G5 only; the other arms transform every step)',
                 pc(g.get('intervened_frac'), 1) + ' %'],
                ['norm matching error (G4)', pn(g.get('norm_match_err'))]]
        L += [f'**{ph["name"]} (epochs {ph["lo"]}-{ph["hi"]})**', '', md_table(['quantity', 'value'], rows), '']
        if up:
            rows = [['update steps measured', up.get('n_steps')],
                    ['update norm ||dtheta|| (the loop\'s own measure)', pn(up.get('update_norm'), 5)],
                    ['learning rate of these steps', pn(up.get('lr'), 5)],
                    ['relative update norm ||dtheta|| / ||theta||', pn(up.get('upd_rel_norm'), 5)],
                    ['cos(-dtheta, g_s)', pn(up.get('upd_cos_s'))],
                    ['cos(-dtheta, g_u)', pn(up.get('upd_cos_u'))],
                    ['cos(-dtheta, g~)', pn(up.get('upd_cos_u_app'))],
                    ['cos(-dtheta, g_s + g~)', pn(up.get('upd_cos_total'))],
                    ['update norm: encoder / bottleneck / decoder / head',
                     ' / '.join(pn(up.get(f'upd_norm_{b}'), 5) for b in ('encoder', 'bottleneck', 'decoder', 'head'))]]
            fbs = [f'{k[3:]} = {v}' for k, v in up.items() if k.startswith('fb_') and v]
            if fbs:
                rows.append(['fallbacks', ', '.join(fbs)])
            L += [md_table(['actual update', 'value'], rows), '']
    lay = [(ph['name'], ph['layer']) for ph in f['phases'] if ph['layer']]
    if lay:
        rows = []
        for p in PARTS + BLOCK_KEYS:
            rows.append([p.replace('block_', '') + (' (block sum)' if p.startswith('block_') else '')] +
                        [f'{pc(v[p]["share"], 1)} % / {pn(v[p].get("cos"))}' for _, v in lay])
        L += ['Share of ||g_u||^2 per part and cos(g_s,k, g_u,k) of the natural gradient (' +
              ', '.join(n for n, _ in lay) + '; the last four rows are block sums):', '',
              md_table(['part'] + [f'share / cos ({n})' for n, _ in lay], rows), '']
    ps = data['offline'].get('probe_summary')
    cand = {'G2': 'G2', 'G3': 'G3', 'G4': 'G4', 'G5': 'G5', 'G6': 'G6'}.get(aid) or (
        'G1' if (aid == 'REF' or arm.group in ('U4', 'U6')) else None)
    if ps is not None and len(ps) and cand:
        rows = []
        for ck in ('early', 'middle', 'late', 'final', 'hist20', 'hist60'):
            x = probe_row(data, ck, cand)
            if x is not None:
                rows.append([f'{x["ckpt"]} (epoch {int(x["epoch"])})', pn(x['cos_s_v']), pn(x['cos_u_v']),
                             pn(x['cos_h_v']), pn(x['cos_total_v']), pn(x['upd_cos_v'])])
        if rows:
            L += ['Offline counterfactual probe of the reference trajectory (same fixed batches; g_v is a '
                  'diagnostic gradient on validation crops and enters no update):', '',
                  md_table(['checkpoint', 'cos(g_s, g_v)', 'cos(g_u, g_v)', f'cos(g~ of {cand}, g_v)',
                           'cos(g_s + g~, g_v)', 'cos(-dtheta, g_v)'], rows), '']
    # ---- semantic
    if arm.id in ADAM_NAMES:
        L += adam_lines(data, (arm.id,)) + ['']
    L += ['## Semantic analysis', '']
    rows = []
    for ph in f['phases']:
        s = ph['sem']
        if not any(ok(v) for v in s.values()):
            continue
        def g3(k, fn=pc):
            return fn(s[k]) if ok(s.get(k)) else 'n/a'
        def g4(k):
            return f'{s[k]:.3f}' if ok(s.get(k)) else 'n/a'
        row = [ph['name'], g3('sel_rate'), g3('sel_rate_fg'), g3('sel_rate_bg'), g3('conf_fg'), g3('conf_bg'),
               g4('conf_mean'), g4('conf_p10'), g4('ent_mean') if ok(s.get('ent_mean')) else g4('entropy_mean'),
               g4('agree_all'), g4('agree_selected')]
        if any(k.startswith(('coverage', 'changed', 'target')) for k in s):
            row += [g3('coverage_actual'), g3('changed_rate'), g3('fg_changed_rate'), g3('bg_changed_rate'),
                    g3('target_dice_mean'), f'{pn(s["target_dice_min"], 3)} ({s.get("target_dice_min_class")})'
                    if ok(s.get('target_dice_min')) else 'n/a']
        if ok(s.get('soft_max_prob')):
            row += [g3('soft_max_prob', lambda x: f'{x:.3f}'), g3('soft_kl_hard', lambda x: f'{x:.4f}')]
        if ok(s.get('feat_sim')):
            row += [g3('feat_sim', lambda x: f'{x:.4f}'), g3('feat_var', lambda x: f'{x:.4f}')]
        if ok(s.get('cos_u_hard')) or ok(s.get('norm_ratio_u_hard')):
            row += [g3('cos_u_hard', lambda x: f'{x:.3f}'), g3('norm_ratio_u_hard', lambda x: f'{x:.3f}')]
        if ok(s.get('sel_acc_after')):
            row += [g3('sel_acc_before'), g3('sel_acc_after')]
        rows.append(row)
    if rows:
        head = ['phase', 'selected fraction (all valid voxels)', 'selected fraction of pseudo-foreground',
                'selected fraction of background', 'mean confidence of pseudo-foreground', 'of background',
                'mean confidence of the teacher on the unlabelled batch', '10th percentile of that confidence',
                'mean teacher entropy', 'student (strong view) agreeing with the teacher pseudo-label, all valid voxels',
                'the same on the selected voxels']
        s0 = f['phases'][0]['sem'] if f['phases'] else {}
        if any(k.startswith(('coverage', 'changed', 'target')) for k in s0):
            head += ['actual region coverage', 'changed fraction of selected voxels', 'of foreground',
                     'of background', 'Dice original vs corrupted target (mean over classes)',
                     'lowest (class)']
        if ok(s0.get('soft_max_prob')):
            head += ['mean top probability (soft target)', 'KL(soft || hard argmax)']
        if ok(s0.get('feat_sim')):
            head += ['feature cosine similarity', 'feature variance']
        if ok(s0.get('cos_u_hard')) or ok(s0.get('norm_ratio_u_hard')):
            head += ['cos(U gradient, natural hard-CE U gradient)', 'norm ratio to it']
        if ok(s0.get('sel_acc_after')):
            head += ['accuracy of selected voxels before', 'after']
        L += [md_table(head, rows), '']
        if aid == 'REF':
            L += ['The V2 pseudo-label statistics of the reference (foreground / background separately) exist from '
                  'epoch 48 on; earlier epochs have the earlier diagnostics of the same loop (selected fraction, mean '
                  'and 10th-percentile confidence, entropy).', '']
        L.append('The agreement columns are label-free: the student\'s prediction on the strong view against the '
                  'teacher\'s pseudo-label on the weak view (consistency of the current student). ' +
                  isolation_sentence(data))
        L.append('')
    # ---- observations ... implications
    L += ['## Observations', ''] + observations(arm, f, data) + ['']
    L += ['## Interpretation', '', interpretation(arm, f, data, t), '']
    L += ['## Alternative explanations', '', f'- Registered confounders: {arm.confounders}', ] + alt_explanations(arm) + ['']
    L += ['## Limitations', ''] + limitations(arm, r) + ['']
    L += ['## Verdict', '', f'**{verdict}**', '', reason.rstrip('.') + '.', '']
    if hyp:
        hv = hypothesis_verdicts(data, t)
        for name, row in hv.items():
            if name.startswith(hyp) or (hyp == 'H1' and name.startswith('H1')):
                L += [f'Hypothesis-level verdict ({name}): **{row["Verdict"]}**', '']
    L += ['## Research implications', '', impl, '']
    return '\n'.join(L)


def dlt(x):
    return f'{100 * x:+.2f}' if ok(x) else 'n/a'


def sgn(x, nd=3):
    return f'{x:+.{nd}f}' if ok(x) else 'n/a'


def sci(x):
    return f'{x:+.2e}' if ok(x) else 'n/a'


def trajectory_text(aid, data):
    """Where along training an arm leaves the reference: the gap at every validated epoch (arm - REF)."""
    if aid == 'REF':
        return None
    ra, rr = data['runs'].get(aid), data['runs'].get('REF')
    if not ra or not rr:
        return None
    ea, er = ra.get('ema') or {}, rr.get('ema') or {}
    ks = sorted(k for k in ea if k in er and ok(ea[k]) and ok(er[k]))
    if len(ks) < 4:
        return None
    g = {k: 100 * (ea[k] - er[k]) for k in ks}
    band_, end = 100 * Z.EPS, g[ks[-1]]
    trace = sorted(set(ks[::max(1, len(ks) // 4)][:4] + [ks[-1]]))
    parts = ['gap to REF at epochs ' + ' / '.join(str(k) for k in trace) + ': '
             + ' / '.join(f'{g[k]:+.2f}' for k in trace)]
    if abs(end) > band_:
        side = 1 if end > 0 else -1
        inside = [k for k in ks if side * g[k] <= band_]        # not beyond the band on the final side
        after = inside and [k for k in ks if k > max(inside)]
        since = after[0] if after else ks[0]
        parts.append(f'more than {band_:.1f} points {"above" if side > 0 else "below"} REF at every validated '
                     f'epoch since {since}')
    else:
        out = [k for k in ks if abs(g[k]) > band_]
        if out:
            worst = min(out, key=lambda k: -abs(g[k]))
            parts.append(f'ends within {band_:.1f} points of REF; outside that band at {len(out)} of {len(ks)} '
                         f'validated epochs (largest {g[worst]:+.2f} at epoch {worst})')
    b = max(ks, key=lambda k: ea[k])
    if b != ks[-1]:
        parts.append(f'best validated value {100 * ea[b]:.2f} at epoch {b}, {100 * (ea[ks[-1]] - ea[b]):+.2f} points '
                     f'from the last validated value (REF over the same epochs {100 * (er[ks[-1]] - er[b]):+.2f})')
    return 'Trajectory' + (' so far' if ra.get('state') != 'done' else '') + ': ' + '; '.join(parts) + '.'


def observations(arm, f, data):
    r, fv, aid = f['r'], f['fv'], arm.id
    out = []
    if r['state'] == 'done':
        out.append(f'- Final EMA validation Dice {pc(fv["final_ema"])} ({end_text(arm)}), student '
                   f'{pc(fv["final_student"])}; REF {pc(f["ref_end"])}; difference {dpt(f["delta"])} Dice points.')
    elif r['ema']:
        e = max(r['ema'])
        ref = data['runs']['REF']['ema'].get(e)
        out.append(f'- Running: EMA validation Dice {pc(r["ema"][e])} at epoch {e} (REF at the same epoch: '
                   f'{pc(ref)}; difference {dpt(r["ema"][e] - ref) if ok(ref) else "n/a"} points). Not a result.')
    else:
        out.append(f'- {f["status"]}: no observation yet.')
    t_ = trajectory_text(aid, data)
    if t_:
        out.append(f'- {t_}')
    for ph in f['phases']:
        g, en, up = ph['g'], ph['energy'], ph['upd']
        if ok(g.get('grad_cos_lu')):
            s = (f'- {ph["name"]}: mean r = {pn(g["grad_ratio_u_l"])}, mean cos(g_s, g_u) = {pn(g["grad_cos_lu"])}, '
                 f'conflict in {pc(g["grad_conflict"], 1)} % of the sampled steps')
            if en:
                s += (f'; the U gradient energy splits into {pc(en["pos"], 1)} % parallel-positive, '
                      f'{pc(en["neg"], 1)} % parallel-negative, {pc(en["perp"], 1)} % orthogonal '
                      f'(E_perp mean {pn(en["e_perp"])}, {en["n"]} sampled steps)')
            out.append(s + '.')
        if ok(g.get('grad_cos_after')) and ok(g.get('grad_cos_lu')) and aid != 'REF':
            out.append(f'- {ph["name"]}: the applied U gradient has cos(g_s, g~) = {pn(g["grad_cos_after"])} '
                       f'(natural {pn(g["grad_cos_lu"])}), lambda_eff = {pn(g["lambda_eff"])}, intervened on '
                       f'{pc(g["intervened_frac"], 1)} % of the steps.')
        if up and ok(up.get('upd_cos_s')):
            out.append(f'- {ph["name"]}: actual update ({up["n_steps"]} measured steps): relative norm '
                       f'{pn(up["upd_rel_norm"], 5)}, cos(-dtheta, g_s) = {pn(up["upd_cos_s"])}, '
                       f'cos(-dtheta, g~) = {pn(up["upd_cos_u_app"])}.')
    cov = [f'{ph["name"]} {pc(ph["sem"]["coverage_actual"], 1)} / {pc(ph["sem"]["changed_rate"], 1)} / '
           f'{pc(ph["sem"]["fg_changed_rate"], 1)} / {pc(ph["sem"]["bg_changed_rate"], 1)}'
           for ph in f['phases'] if ok(ph['sem'].get('coverage_actual'))]
    if cov:
        out.append('- The corruption, in % of the supervised voxels / of the selected voxels / of the selected '
                   'foreground voxels / of the selected background voxels: ' + '; '.join(cov) + '.')
    ch = [f'{ph["name"]} {pn(ph["sem"]["cos_u_hard"])} (norm ratio {pn(ph["sem"]["norm_ratio_u_hard"])})'
          for ph in f['phases'] if ok(ph['sem'].get('cos_u_hard'))]
    if ch:
        out.append('- Cosine of the U gradient of this arm against the natural hard-label CE gradient of the same '
                   'step (norm ratio in brackets): ' + '; '.join(ch) + '.')
    return out


def interpretation(arm, f, data, t):
    aid = arm.id
    if aid == 'REF':
        if f['r']['state'] != 'done':
            return (f'{f["status"]}. The reference is still running; its gradient geometry so far is in the table '
                    'above and is the object that U5-G decomposes.')
        return ('The reference sets the scale of everything else: final EMA Dice ' + pc(f['fv']['final_ema']) +
                ' at epoch 74. Its gradient geometry over training (table above) is the object that U5-G '
                'decomposes; it carries no hypothesis of its own.')
    if f['r']['state'] != 'done':
        return (f'{f["status"]}. No interpretation is offered before the run is complete; the intermediate '
                'gradient statistics are recorded above.')
    x = f['fv']['final_ema']
    if not ok(x):
        return 'No final value of this arm is available; no interpretation is offered.'
    b = band(f['delta'])
    if aid == 'G2':
        return ({'within': 'A U gradient of the same size as the natural one, but pointing along the supervised gradient, ends within the same-seed rerun reference of REF. In this run the benefit of the U term does not need its own direction: it is consistent with supervised amplification (more optimisation strength along the direction the labels already give).',
                 'below': 'Replacing the direction of the U gradient by the supervised direction while keeping its size loses part of the benefit. The own direction of the U gradient carries something that the supervised direction does not; G3 and G4 say which part. Part of the loss is a magnitude effect of the rule: applied along the supervised gradient at the natural U norm, the U / S norm ratio of this arm grows to a median of ' + r_medians(data)[0] + ' over the sampled steps of the run (REF ' + r_medians(data)[1] + ') and the AdamW moments of the run leave the epsilon-dominated regime of the reference (U5 report sections 5 and 7.3). The offline probe at the reference checkpoints, where the magnitude is equal by construction, finds a direction effect there too: the total gradient of this arm has the alignment of the supervised-only gradient with g_v, ' + (aligned_vs_natural(data) or 'see the table') + ' (U5 report section 8).',
                 'above': 'The supervised-aligned gradient ends above REF. In this run the natural U direction is not better than a pure amplification of the supervised gradient; read with G3 / G4.'}[b])
    if aid in ('G3', 'G4'):
        y = data['runs']['G4' if aid == 'G3' else 'G3']['ema'].get(74)
        d34 = f['delta'] - (y - f['ref_end']) if ok(y) else None
        return (f'G3 keeps the size of the natural U gradient but only its component orthogonal to the supervised '
                'gradient; G4 does the same with a random direction of equal per-tensor scale. '
                f'{aid} ends at {pc(x)} ({dpt(f["delta"])} against REF); '
                f'{"G3 - G4" if aid == "G3" else "G4 - G3"} = {dpt(d34)} Dice points. ' +
                ('The natural orthogonal component keeps the benefit within the same-seed rerun reference of REF; '
                 'the useful part is a complementary direction' + hist_clause(aid, data) + '.' if aid == 'G3' and b != 'below' else
                 'The natural orthogonal component alone does not keep the benefit: the component along the supervised gradient is needed.' if aid == 'G3' else
                 'Random and natural orthogonal gradients end alike: what the orthogonal part provides is not a specific direction but something any gradient of this size gives (implicit regularisation).' if band(d34) == 'within' else
                 'The natural orthogonal direction beats a random one of equal scale: the specific complementary direction matters.' if band(d34) == 'below' else
                 'The random orthogonal gradient ends above the natural one; the natural direction is not specifically useful in this run.'))
    if aid == 'G5':
        return {'above': 'Removing the component of the U gradient that opposes the supervised gradient improves the final Dice. In this run the conflicting part is harmful, not a useful regulariser.',
                'below': 'Removing the conflicting component hurts. In this run the part of the U gradient that opposes the supervised gradient is useful, consistent with an implicit regularisation role (it keeps the parameters from following the labelled batches alone). Note that G5 also lowers the U magnitude on the conflicting steps.',
                'within': 'Removing the conflicting component changes nothing beyond the same-seed rerun reference: the negative-parallel part is neither clearly harmful nor clearly needed (the component was removed on ' + intervened_pct(data, 'G5') + ' % of the steps of the run)' + hist_clause(aid, data) + '.'}[b]
    if aid == 'G6':
        lag_ = Z.g6_lag_text(data)
        return {'within': 'A fixed U / S magnitude ratio (r_ref = 0.5057) ends within the same-seed rerun reference of REF, so the time course of the U magnitude is not what carries the benefit on average' + hist_clause(aid, data) + '. It is not neutral, though. First, the run is slower: ' + (lag_ or 'n/a') + ' Second, the time course is protective at single steps: the natural ratio collapses when the supervised gradient spikes, and the fixed ratio removed that protection once, with a collapse of the run (Verdict; U5 report section 5).',
                'below': 'A fixed magnitude ratio loses against the natural magnitude: the way the U gradient grows and shrinks over training carries information (or the fixed value is simply too large / small late in training).',
                'above': 'A fixed magnitude ratio ends above REF: in this run regulating the U magnitude helps.'}[b]
    if aid.startswith('U4'):
        what = {'U4-A': 'shifted targets inside a coarse region', 'U4-B': 'permuted targets inside the same region',
                'U4-C': 'soft targets (the full teacher distribution)',
                'U4-D': 'feature consistency instead of class targets'}[aid]
        base = f'With {what}, the run ends at {pc(x)} ({dpt(f["delta"])} against REF). '
        scale_, strength = no_u_scale(data, x), u4_strength(data, aid)
        tail = (f' {scale_}.' if scale_ else '')
        if b == 'below':
            head = ('The benefit of the U term is reduced, not removed: the correct image-label correspondence of the '
                    'targets matters' if strength else
                    'The benefit of the U term is reduced: a class-free feature consistency at one layer does not '
                    'replace the class-target U loss' if aid == 'U4-D' else
                    'The benefit of the U term is reduced, not removed: this aspect of the targets matters')
            return (base + head + hist_clause(aid, data) + '.'
                    + (('The intervention is weak by construction: ' if aid == 'U4-A' else 'Strength of the corruption: ')
                       + f'{strength}.' if strength else '') + tail)
        if b == 'within':
            if strength:
                return (base + f'This intervention, at the strength it actually had ({strength}), costs nothing '
                        'measurable within the same-seed rerun reference. That is not evidence that the U term works '
                        'without a correct image-label correspondence in general: almost all selected voxels kept '
                        'their label' + hist_clause(aid, data) + '.' + tail)
            soft = ''
            if aid == 'U4-C':
                cs = [(ph['sem'].get('cos_u_hard'), ph['sem'].get('norm_ratio_u_hard')) for ph in f['phases']]
                cs = [(c_, n_) for c_, n_ in cs if ok(c_) and ok(n_)]
                if cs:
                    soft = (f' The U gradient of the soft target has, against the hard-label U gradient of the same '
                            f'step, a cosine of {pn(min(c for c, _ in cs))} to {pn(max(c for c, _ in cs))} and a norm '
                            f'ratio of {pn(min(n for _, n in cs))} to {pn(max(n for _, n in cs))}.')
            return (base + 'The benefit is preserved within the same-seed rerun reference: the U term does not need '
                    'this aspect of its targets' + hist_clause(aid, data) + '.' + soft + tail)
        return base + 'The run ends above REF; this needs replication before any use is made of it.'
    if arm.group == 'U6':
        return (f'Branch of the reference trajectory at epoch {fork_epoch(arm)} with a constant learning rate. '
                f'EMA Dice {pc(x)} at {end_text(arm)} against {pc(f["ref_end"])} of REF at the same epoch '
                f'({dpt(x - f["ref_end"])} points). The paired natural-versus-aligned difference and the '
                'state / learning-rate interactions are evaluated in the U6 group table.')
    return 'n/a'


def alt_explanations(arm):
    aid = arm.id
    out = []
    if aid.startswith('G'):
        out += ['- A difference in final Dice can also come from plain optimisation strength: every arm changes '
                'how large the total step is at the moment the U gradient is applied.',
                '- The trajectory diverges after the first steps, so the arms are compared at their own states, '
                'not at a common state; the offline probe gives the same-state comparison.']
    if aid in ('U4-C', 'U4-D'):
        out += ['- The per-voxel signal of these losses is weaker / differently scaled than the hard-label CE; '
                'a loss is not magnitude-matched (U4-D).']
    if aid in ('U4-A', 'U4-B'):
        out += ['- The shift mostly moves boundaries and thin structures; large homogeneous regions are barely '
                'affected, so the effective strength of the corruption differs between organs.',
                '- U4-B changes more voxels than U4-A: their comparison is "same region and class histogram", '
                'not "same number of changed voxels".']
    if arm.group == 'U6':
        out += ['- The 10-epoch windows at a constant LR are not the native schedule; two branches of the same '
                'checkpoint drift apart through GPU non-determinism alone.']
    return out


def limitations(arm, r):               # SINGLE is set in main from the measured rerun spread
    aid = arm.id
    out = [f'- {SINGLE}',
           '- Gradient statistics are sampled (the split every 100 iterations in the natural arms and every '
           '25 in the intervention arms, the pseudo-labels every 25); the between-step spread is large, so '
           'phase means describe tendencies.',
           '- The validation gradient g_v of the offline probe is a diagnostic on fixed crops; it is used to '
           'describe alignment, never to steer anything.']
    if aid == 'REF':
        out += ['- The update diagnostics of this run exist for epochs 48-74 only (the run was resumed after an '
                'interruption at epoch 47); earlier epochs are covered by the offline probe at the full '
                'checkpoints 10 / 34 / 52.']
    if arm.group == 'U6':
        out += ['- Short window (10 epochs), one window length, constant learning rate, no replicate branch.']
    if aid in ('U4-C', 'U4-D'):
        out += ['- Not magnitude-matched to the hard-label loss.']
    return out


def offline_config(arm, o):
    """What was actually run, from the metadata the offline scripts wrote."""
    key = {'PROBE': 'probe_meta', 'Q': 'quality_meta', 'REP': 'representation_meta',
           'SCALE': 'adam_scale_meta'}.get(arm.id)
    m = o.get(key) if key else None
    out = [f'- Budget: {arm.budget}']
    if arm.id == 'EPS':
        eps = data_eps(o)
        n = 0 if eps is None else int(eps['median_sqrt_v'].notna().sum())
        return out + ['- CPU only (no GPU); no timing was recorded for the read',
                      f'- States read: {n} saved optimiser states (reference checkpoints 10 / 34 / 52 / 74 and the '
                      'last saved state of every training arm; a running arm is re-read when its checkpoint changes)',
                      '- Cache: `offline/adam_epsilon.csv`; workbook sheet `Adam_Epsilon`']
    if not m:
        out.append('- Metadata of the run (batches, crops, GPU time) not present yet.')
        return out
    if arm.id == 'PROBE':
        cks = m.get('checkpoints') or {}
        out += [f'- Run: {m.get("when")}; {m.get("batches")} fixed batches of {m.get("bs")} labelled and '
                f'{m.get("bs")} unlabelled crops (drawn with replacement from the training pools, as the training '
                f'sampler reuses the 10 labelled cases); '
                f'{len((m.get("val_crops") or [[]])[0])} validation crops per batch '
                f'({len(m.get("val_crops") or [])} batches, {sum(len(v) for v in (m.get("val_crops") or []))} crops '
                f'covering the 20 validation cases)',
                f'- Checkpoints: ' + '; '.join(
                    f'{k} (epoch {v.get("epoch")}, ' + ('full state' if v.get('full_state') else 'weights only')
                    + ')' for k, v in cks.items()),
                f'- Candidates: G0 (supervised gradient alone, offline control), G1-G6, G2tn (G2 with the total '
                f'norm matched, offline control), G5nr (G5 with the U norm restored, offline control)',
                f'- GPU time {pn((m.get("seconds") or 0) / 60, 1)} minutes on {m.get("gpu")}; peak GPU memory '
                f'{pn(m.get("peak_gb"), 2)} GB',
                '- Pass 2 of the probe. Pass 1 (earlier batch construction: fewer effective batches because the '
                'labelled pool has only 10 cases) is superseded and kept under `offline/probe_pass1/`; no number '
                'of pass 1 is used in any report.',
                f'- Note written by the probe: {m.get("note")}']
    else:
        out += [f'- Run: {m.get("when")}',
                f'- GPU time {pn((m.get("seconds") or 0) / 60, 1)} minutes on {m.get("gpu")}; peak GPU memory '
                f'{pn(m.get("peak_gb"), 2)} GB']
        for k, v in m.items():
            if k in ('when', 'seconds', 'gpu', 'peak_gb') or isinstance(v, (list, dict)):
                continue
            out.append(f'- {k}: {v}')
    return out



OFF_MOT = {'PROBE': 'The training arms diverge from their first step, so their final Dice compares different states. The probe holds the state fixed: at one checkpoint, on fixed batches, every candidate gradient is built at the same model state and read against the same diagnostic gradient.', 'Q': 'The training logs cannot say how correct the selected pseudo-labels are or where the U gradient comes from: the ground truth of the unlabelled training cases is never loaded. The validation set is used offline as a simulated unlabelled set: the same model and the same pseudo-label rule, with ground truth available to the evaluator only.', 'REP': 'If the U term shapes the representation, the geometry of the final bottleneck features should differ between the natural run and the arms that replaced the U gradient; if it only sharpens the output, they should not.', 'SCALE': 'Whether the optimiser absorbs the scale of a gradient decides how the final Dice of the arms that change the scale of the U gradient (G2, G4, G6) can be read: if the AdamW step did not depend on the scale, their difference to REF would be a pure direction effect. The same step also shows, part by part, where the U term actually moves the parameters.', 'EPS': 'The scale check alone does not say where the step becomes proportional to the gradient. The saved second moments of the optimiser show it directly: a parameter whose second moment lies near epsilon receives a step proportional to its gradient.'}

OFF_CTRL = {
    'PROBE': ['one checkpoint per comparison: student, EMA teacher and, where the file has it, the AdamW state',
              'the same fixed labelled / unlabelled batches and the same fixed validation crops for every candidate',
              'the same dropout seeds per batch for every candidate',
              'g_v = gradient of the supervised loss form on the fixed validation crops; diagnostic only',
              'the native learning rate of the checkpoint for the virtual step'],
    'Q': ['the EMA teacher of each checkpoint, frozen (no update, running statistics untouched)',
          'the pseudo-label rule of training: argmax of the weak-view teacher probabilities, conf >= 0.95 & valid',
          'the 20 validation cases and their ground truth: read by the evaluator only',
          'fixed patch positions and fixed reduction for every target of the gradient ladder',
          'the gradient ladder uses the validation image for BOTH the teacher and the student (no strong '
          'augmentation of the student input); the student is in train mode with one fixed dropout mask per patch'],
    'REP': ['eval mode, fixed labelled crops', 'L2-normalised bottleneck features of one layer',
            'the same crops for every arm'],
    'SCALE': ['one AdamW state per checkpoint (the saved state of the reference run)',
             'the same 10 fixed training batches for every candidate and every rescaling',
             'the native learning rate of the checkpoint; one step on a deep copy of the student',
             'no validation data; nothing written into a run directory'],
    'EPS': ['the saved AdamW state (second moment, bias-corrected; step counter) of each checkpoint',
           'epsilon = 1e-8 and the other optimiser settings of the training loop',
           'the same parameter-to-part mapping as the gradient diagnostics'],
}


def data_eps(o):
    return o.get('adam_eps')


def scale_eps_tables(data, aid):
    """Quantitative results of the two offline checks: the tables of U5 report section 7.2 (SCALE) or 7.3 (EPS),
    without the section headings."""
    L = adam_scale_tables(data)
    try:
        i = next(k for k, x in enumerate(L) if x.startswith('### 7.2'))
        j = next(k for k, x in enumerate(L) if x.startswith('### 7.3'))
    except StopIteration:
        return ['Not available.']
    out = [x for x in (L[i + 1:j] if aid == 'SCALE' else L[j + 1:])]
    while out and out[0] == '':
        out.pop(0)
    if aid == 'SCALE':   # the section numbers of the U5 report are named where the record reuses its text
        out = [x.replace('Section 7.3 shows why.', 'Section 7.3 of the U5 report and the record EPS show why.')
                .replace('(section 5)', '(U5 report, section 5)') for x in out]
    return out


def offline_record(arm, data, t):
    o = data['offline']
    o['adam_eps'] = data.get('adam_eps')
    L = [f'# {arm.id} — {TITLES[arm.id]}', '',
         f'> Research Task V2 · group {arm.group} · status: **{offline_status(arm, data)}** · record generated '
         f'{time.strftime("%Y-%m-%d %H:%M %Z")}.', '',
         '## Experiment ID', '', f'`{arm.id}` — no training; output under `results/u_gain_mechanisms_v2/offline/`.', '',
         '## Scientific question', '', arm.question, '',
         '## Hypothesis', '',
         (f'Contributing evidence for {arm.hypothesis}: {HYPS[arm.hypothesis]}' if arm.hypothesis in HYPS
          else f'Contributing evidence for {arm.hypothesis}.'), '',
         '## Motivation', '', OFF_MOT[arm.id], '',
         '## Intervention', '', arm.intervention, '',
         '## Mathematical formulation', '', DEFS, '',
         '## Controlled variables', '']
    L += [f'- {c}' for c in OFF_CTRL[arm.id]]
    L += ['', '## Actual configuration', ''] + offline_config(arm, o) + [f'- Diagnostics: {arm.diagnostics}', '',
          '## Implementation', '',
          {'PROBE': '`semi/experiments/umech_v2_probe.py` (fixed labelled / unlabelled batches, diagnostic gradient '
                    'g_v on fixed validation crops, virtual AdamW step on a deep copy).',
           'Q': '`semi/experiments/umech_v2_quality.py` (whole-volume teacher probabilities on the validation set, '
                'reliability bins, boundary / interior bands, fixed validation patches with natural / oracle / '
                'corrupted targets).',
           'REP': '`semi/experiments/umech_v2_representation.py` (bottleneck features of the final checkpoints on '
                  'fixed labelled crops).',
           'SCALE': '`semi/experiments/umech_v2_adam_scale.py` (fixed training batches; one AdamW step with the '
                    'saved optimiser state on a deep copy of the reference model, per candidate gradient).',
           'EPS': '`adam_epsilon()` in `semi/experiments/umech_v2_analyze.py` (CPU read of the saved AdamW state).'}
          [arm.id], '',
          '## Quantitative results', '']
    if arm.id == 'PROBE':
        ps = o.get('probe_summary')
        if ps is None or not len(ps):
            L += ['The probe has not produced output yet.']
        else:
            cands = list(dict.fromkeys(ps['candidate']))
            rows = []
            for ck in dict.fromkeys(ps['ckpt']):
                for c in cands:
                    x = probe_row(data, str(ck), c)
                    if x is None:
                        continue
                    void = str(x['ckpt']) in Z.void_checkpoints(o.get('probe_steps'))
                    rows.append([f'{x["ckpt"]} (epoch {int(x["epoch"])})', c, int(x['n_batches']), pn(x['norm_s']),
                                 pn(x['norm_u']), pn(x['ratio']), pn(x['cos_su']), pn(x['e_perp']), pn(x['cos_s_v']),
                                 pn(x['cos_u_v']), pn(x['cos_h_v']), pn(x['cos_total_v']),
                                 'n/a (void step)' if void else pn(x['upd_cos_v'], 4),
                                 'n/a (void step)' if void else pn(x['d_loss_v'], 5)])
            L += [md_table(['checkpoint', 'candidate', 'batches', '||g_s||', '||g_u||', 'r', 'cos(g_s,g_u)', 'E_perp',
                            'cos(g_s,g_v)', 'cos(g_u,g_v)', 'cos(g~,g_v)', 'cos(g_s+g~,g_v)', 'cos(-dtheta,g_v)',
                            'd loss_v after one step'], rows), '',
                  'Candidates: G1 natural; G2 supervised-aligned; G2tn G2 with the total gradient norm matched '
                  '(offline control); G3 natural orthogonal; G4 random orthogonal; G5 conflict removed; G5nr G5 '
                  'with the U norm restored (offline control); G6 magnitude regulated. For checkpoints without '
                  'optimizer state (weights only) no virtual step is possible (n/a); at a checkpoint whose native '
                  'learning rate makes one step numerically void the step columns are also n/a.', '']
            pp = o.get('probe_paired')
            if pp is not None and len(pp):
                rows = [[x['ckpt'], int(x['epoch']), x['candidate'], int(x['n_batches']), pn(x['cos_nat_mean']),
                         pn(x['cos_mean']),
                         ('identical' if max(abs(x['d_cos_min']), abs(x['d_cos_max'])) < 1e-3 else sgn(x['d_cos_mean'], 3)),
                         ('-' if max(abs(x['d_cos_min']), abs(x['d_cos_max'])) < 1e-3
                          else f'{sgn(x["d_cos_min"], 3)} to {sgn(x["d_cos_max"], 3)}'),
                         f'{int(x["n_lower"])} of {int(x["n_batches"])}',
                         ('n/a' if not ok(x.get('d_dloss_v_mean')) else sgn(x['d_dloss_v_mean'], 5)),
                         (f'{int(x["n_lower_val_loss"])} of {int(x["n_batches"])}'
                          if ok(x.get('n_lower_val_loss')) else 'n/a')]
                        for _, x in pp.sort_values(['epoch', 'candidate']).iterrows()]
                L += ['Paired per-batch comparison against the natural gradient (the stable quantity: the raw '
                      'cosines spread widely between batches):', '',
                      md_table(['checkpoint', 'epoch', 'candidate', 'batches', 'cos(total), natural',
                                'cos(total), candidate', 'paired difference (mean)', 'range (min, max)',
                                'batches with a lower cosine than natural',
                                'one-step validation-crop loss change relative to natural (mean)',
                                'batches with a lower validation-crop loss than natural'], rows), '']
    elif arm.id == 'Q':
        if 'quality_checkpoints' not in o:
            L += ['U7-Q has not produced output yet.']
        else:
            q = o['quality_checkpoints'].sort_values(['run', 'epoch']).reset_index(drop=True)
            q['_protocol'] = protocol_col(data, q)
            q = q.rename(columns={'dice_teacher': 'dice_organs_present', '_protocol': 'protocol_dice_log'})
            names = {'run': 'run', 'epoch': 'epoch', 'dice_organs_present': 'Dice (organs present)',
                     'protocol_dice_log': 'validation protocol Dice of the training log (absent organ = 0)',
                     'sel_precision': 'precision of the selected mask', 'bnd_error': 'error at organ boundaries',
                     'int_error': 'error in organ interiors', 'ece_all': 'ECE all', 'ece_pfg': 'ECE pseudo-foreground',
                     'ece_bnd': 'ECE boundary'}
            cols = [c for c in ('run', 'epoch', 'dice_organs_present', 'protocol_dice_log', 'sel_precision', 'bnd_error',
                                'int_error', 'ece_all', 'ece_pfg', 'ece_bnd') if c in q.columns]
            L += ['Whole volumes, EMA teacher. "Dice (organs present)" = pseudo-label Dice over the organs present in '
                  'the ground truth or the prediction (offline definition); "validation protocol Dice" = the EMA '
                  'validation Dice the training run logged at the same epoch (absent organ = 0), listed to scale the '
                  'offline value.', '']
            L += [md_table([names[c] for c in cols], [[x[c] if isinstance(x[c], str) else (
                int(x[c]) if c in ('epoch',) else pn(x[c], 4)) for c in cols] for _, x in q.iterrows()]), '']
            lad = o.get('quality_grad_ladder')
            if lad is not None and len(lad):
                m = lad.groupby(['ckpt', 'epoch', 'target'])[['cos_oracle', 'norm', 'target_acc']].mean().reset_index()
                L += [md_table(['checkpoint', 'epoch', 'target', 'cos(U gradient, oracle gradient)', 'U gradient norm',
                                'target accuracy on selected voxels'],
                               [[x['ckpt'], int(x['epoch']), x['target'], pn(x['cos_oracle']), pn(x['norm'], 5),
                                 pn(x['target_acc'], 4)] for _, x in m.sort_values(['epoch', 'target']).iterrows()]), '']
    elif arm.id in ('SCALE', 'EPS'):
        L += scale_eps_tables(data, arm.id)
    else:
        rp = o.get('representation')
        if rp is None:
            L += ['The representation analysis has not produced output yet.']
        else:
            L += [md_table(list(rp.columns), [[x[c] for c in rp.columns] for _, x in rp.iterrows()]), '']
    L += ['## Training dynamics', '', 'Not applicable (no training).', '',
          '## Gradient analysis', '']
    if arm.id == 'Q':
        if o.get('quality_shares') is None:
            L += ['Not available yet.']
        else:
            L += share_tables(o, record=True)
    else:
        L += ['See the tables above.']
    L += ['', '## Semantic analysis', '']
    if arm.id == 'Q' and o.get('quality_reliability') is not None and len(o['quality_reliability']):
        rb = o['quality_reliability']
        cols = [c for c in ('ckpt', 'region', 'conf', 'acc', 'n', 'ece') if c in rb.columns]
        L += [md_table(cols, [[x[c] if isinstance(x[c], str) else (int(x[c]) if c == 'n' else pn(x[c], 4))
                               for c in cols] for _, x in rb.iterrows()]), '']
    else:
        L += ['See the tables above.' if arm.id != 'REP' else 'Cosine geometry of the bottleneck features per arm.']
    L += ['', '## Observations', '', 'See the tables; every value is read from the offline output files.', '',
          '## Interpretation', '', 'Diagnostic evidence for the integrated hypothesis table (section '
          '`Hypothesis_Status` of the workbook and the final report); it is not a training result.', '',
          '## Alternative explanations', '']
    L += [f'- {x}' for x in {
        'PROBE': ['Fixed batches and crops are a small sample; the between-batch spread of the raw cosines is '
                  'large, so only the paired differences are read.',
                  'The diagnostic validation gradient measures agreement with one small set of validation crops, '
                  'not true generalisation; where it opposes the supervised gradient a higher cosine is a smaller '
                  'misalignment, not a benefit.',
                  'The one-step loss difference has little sensitivity: the virtual AdamW step is dominated by the '
                  'moment history of the real run.',
                  'Alignment with g_v at one state does not say what a candidate does over thousands of steps.'],
        'Q': ['The validation cases are not the unlabelled training cases: they stand in for them offline.',
              'The gradient ladder has no strong augmentation: the student sees the same clean image as the '
              'teacher, so its absolute cosines are not those of the training-time strong-view gradients; the '
              'ladder isolates how the TARGET changes the direction when the input is fixed.',
              'Boundary and interior bands are defined by a distance transform at the resampled spacing; a '
              'different band width moves the split.',
              'A wrong selected voxel far from any correct voxel produces a larger gradient than one next to a '
              'boundary; the correct / incorrect split is not a split by difficulty.',
              'The oracle gradient uses the ground truth of the validation cases: it is a reference direction for '
              'this analysis, not a training signal that would be available in practice.'],
        'SCALE': ['One state per checkpoint and 10 batches drawn with replacement; a single step says nothing '
                  'about what a candidate does over thousands of steps.',
                  'The deep copy starts from the reference state, so the step of G2 is measured at the natural '
                  'scale of the batch, not at the runaway scale of the G2 run.',
                  'The share of the step per network part is a share of a squared difference; cross terms between '
                  'the parts are not attributed.'],
        'EPS': ['A second moment below 100 epsilon makes the step only partly proportional to the gradient; the '
                'table gives the norm ratio of the step with and without epsilon, not the sensitivity of a '
                'particular layer to a particular gradient.',
                'The last saved state of a running arm is not its final state.',
                'The first-moment energy is dominated by the 238 parameters of the output head; a share of that '
                'energy is not a share of the Dice.'],
        'REP': ['Feature geometry of one layer and one crop set; a different layer can look different.',
                'Differences between arms may follow from their different Dice rather than from the U gradient '
                'itself.'],
    }[arm.id]]
    L += ['', '## Limitations', '', f'- {spread_text(data)}',
          '- Validation ground truth is read by the offline evaluator only and never enters training, selection '
          'or hyper-parameters; the isolation of every training run is checked in its saved configuration and '
          'code snapshot (see the training records).', '',
          '## Verdict', '', 'Diagnostic only (no hypothesis is decided by this experiment alone).', '',
          '## Research implications', '',
          'Used as supporting / opposing evidence of Questions B, C, D, F and G in the final report.', '']
    return '\n'.join(L)


# ---------------------------------------------------------------------------
# shared pieces of the group reports
# ---------------------------------------------------------------------------

def results_table(data, ids, with_band=True):
    ref = data['runs']['REF']['ema']
    rows = []
    for aid in ids:
        arm, r = data['arms'][aid], data['runs'][aid]
        fv = Z.final_values(arm, r)
        end = Z.end_epoch(arm)
        d = (fv['final_ema'] - ref.get(end)) if (ok(fv.get('final_ema')) and ok(ref.get(end))) else None
        row = [aid, status_text(arm, r), pc(fv['final_ema']), pc(fv['final_student']),
               (f'{pc(fv.get("best_ema"))} (epoch {fv.get("best_ema_epoch")})' + ('' if r['state'] == 'done' else ', so far'))
               if ok(fv.get('best_ema')) else 'n/a',
               dpt(d), pc(fv.get('train_ema')), dlt(fv.get('gap')), pc(ref.get(end))]
        if with_band:
            row.append(band(d) + f' (reference {100 * Z.EPS:.1f} points)' if ok(d) else 'n/a')
        rows.append(row)
    head = ['arm', 'status', f'final EMA Dice (%)', 'final student Dice (%)', 'best EMA Dice (%) (epoch)',
            'delta vs REF (Dice points)', 'train Dice, EMA on 3 labelled cases (%)', 'train - validation gap (points)',
            'REF EMA Dice at the same epoch (%)']
    if with_band:
        head.append('against the fluctuation reference')
    return md_table(head, rows)


def band_note(data):
    """The same-seed rerun reference, computed from the U-gain results table."""
    rs = data.get('rerun_spread')
    if not rs:
        return SINGLE
    sp = [100 * x['spread'] for x in rs]
    top = max(rs, key=lambda x: x['spread'])
    return (f'Fluctuation reference: the largest final-Dice difference between same-seed, same-lambda_u reruns in '
            f'the U-gain study is {max(sp):.2f} Dice points (seed {top["seed"]}, lambda_u '
            f'{top["lambda_u"]:g}: {100 * top["hi"]:.2f} against {100 * top["lo"]:.2f}); over the {len(rs)} rerun '
            f'pairs the differences run from {min(sp):.2f} to {max(sp):.2f} (median '
            f'{float(np.median(sp)):.2f}). It is an empirical reference for this training loop, not a '
            'significance threshold: all arms share one seed.')


def grad_rows(data, ids, lo, hi):
    """Phase summary of the natural and the applied U gradient for several arms."""
    rows = []
    for aid in ids:
        r = data['runs'][aid]
        g = Z.phase_cols(r['grad_epoch'], ['grad_norm_l', 'grad_norm_u', 'grad_ratio_u_l', 'grad_share_u',
                                           'grad_cos_lu', 'grad_conflict', 'grad_norm_u_after', 'grad_cos_after',
                                           'lambda_eff', 'intervened_frac'], lo, hi)
        en = energy_split(r, lo, hi)
        if not any(ok(v) for v in g.values()):
            continue
        rows.append([aid, pn(g['grad_norm_l']), pn(g['grad_norm_u']), pn(g['grad_ratio_u_l']), pn(g['grad_share_u']),
                     pn(g['grad_cos_lu']), pc(g['grad_conflict'], 1),
                     f'{pc(en.get("pos"), 1)} / {pc(en.get("neg"), 1)} / {pc(en.get("perp"), 1)}' if en else 'n/a',
                     pn(en.get('e_perp')) if en else 'n/a', pn(g['grad_norm_u_after']), pn(g['grad_cos_after']),
                     pn(g['lambda_eff']), pc(g['intervened_frac'], 1) if aid == 'G5' else '-'])
    return md_table(['arm', '||g_s||', '||g_u||', 'r', 'rho', 'cos(g_s, g_u)', 'conflict (%)',
                     'U energy: parallel+ / parallel- / orthogonal (%)', 'E_perp', '||g~||', 'cos(g_s, g~)',
                     'lambda_eff', 'steps with the conflict removed (G5 only, %)'], rows)


def upd_rows(data, ids, lo, hi):
    rows = []
    for aid in ids:
        u = update_phase(data['runs'][aid], lo, hi)
        if not u or not ok(u.get('upd_rel_norm')):
            continue
        fb = ', '.join(f'{k[3:]} = {v}' for k, v in u.items() if k.startswith('fb_') and v)
        rows.append([aid, u.get('n_steps'), pn(u.get('update_norm'), 4), pn(u.get('lr'), 5), pn(u['upd_rel_norm'], 5),
                     pn(u['upd_cos_s']), pn(u['upd_cos_u']), pn(u['upd_cos_u_app']), pn(u['upd_cos_total']),
                     ' / '.join(pn(u.get(f'upd_norm_{b}'), 4) for b in ('encoder', 'bottleneck', 'decoder', 'head')),
                     fb or 'none'])
    if not rows:
        return 'No update diagnostics in this epoch range.'
    return md_table(['arm', 'steps', '||dtheta||', 'learning rate', '||dtheta|| / ||theta||', 'cos(-dtheta, g_s)',
                     'cos(-dtheta, g_u)', 'cos(-dtheta, g~)', 'cos(-dtheta, g_s + g~)',
                     'update norm: encoder / bottleneck / decoder / head', 'fallbacks'], rows)


NO_FIGS = False          # set by main: figures were not rebuilt in this run


def fig_lines(plots, nums):
    out = []
    for num in nums:
        hit = [x for x in plots.index if x[0] == num]
        if hit:
            _, name, cap, key = hit[0]
            out.append(f'- Figure {num}: `{os.path.join(Z.FIG, num + "_" + name + ".png")}` — {cap}'
                       + (' (PDF alongside)' if key else ''))
        elif NO_FIGS:
            out.append(f'- Figure {num}: not rebuilt in this run (--no-figs); the last generated state is listed '
                       f'in `{os.path.join(Z.FIG, "INDEX.md")}`.')
        else:
            miss = [x for x in plots.pending if x[0] == num]
            out.append(f'- Figure {num}: not generated — {miss[0][2] if miss else "no data"}')
    return out


def natural_geometry_text(data):
    """One sentence on the natural gradient geometry, computed, with no fixed wording."""
    ens = [energy_split(data['runs']['REF'], lo, hi) for _, lo, hi in Z.PHASES]
    ens = [e for e in ens if e and ok(e.get('e_perp'))]
    if not ens:
        return 'No gradient rows yet.'
    e = float(np.mean([x['e_perp'] for x in ens]))
    c = float(np.mean([x['conflict'] for x in ens]))
    r = float(np.mean([x['r_median'] for x in ens]))
    return (f'Averaged over the phases, {100 * e:.0f} % of the squared norm of the U gradient is orthogonal to the '
            f'supervised gradient (E_perp mean {e:.2f}); the two gradients oppose each other on {100 * c:.0f} % of the '
            f'sampled steps; the median norm ratio r is {r:.2f}. The per-phase values are in the table.')


def report_header(title, data, ids):
    done = sum(data['runs'][a]['state'] == 'done' for a in ids)
    return [f'# {title}', '',
            f'> Research Task V2 · FLARE10 (10 labelled cases) · unet_3D_wtcls · FixMatch + EMA teacher · '
            f'lambda_u = 1.0 in every arm · seed 2026 (single seed) · 75 epochs · primary metric: final EMA '
            f'validation Dice at epoch 74.', f'> Status when this report was generated '
            f'({time.strftime("%Y-%m-%d %H:%M %Z")}): **{done} of {len(ids)} training runs completed**. '
            'Unfinished runs are listed with their status and no result. '
            'Generated by `semi/experiments/umech_v2_report.py`; every number comes from a run directory or an '
            'offline output file.', '']


# ---------------------------------------------------------------------------
# U4 group report
# ---------------------------------------------------------------------------

def report_u4(data, t, plots):
    ids = ['REF', 'U4-A', 'U4-B', 'U4-C', 'U4-D']
    L = report_header('U4 — Semantic information and spatial structure in the pseudo-label targets', data, ids)
    L += ['## 1. Question and design', '',
          'Every arm keeps the loss form, the confidence mask, lambda_u and the optimiser of the reference and '
          'changes only what the pseudo-labels assert about the image:', '',
          md_table(['arm', 'target of the U loss', 'what is kept'], [
              ['REF', 'teacher argmax on the weak view (natural FixMatch)', 'everything'],
              ['U4-A', 'inside a coarse 3D region M_c (~20 % of the selected foreground voxels and ~20 % of the '
                        'selected background voxels): the pseudo-label of a position shifted by 10 % of the patch',
               'image, teacher, confidence mask, valid-voxel denominator, class content of the region (mostly)'],
              ['U4-B', 'the labels of U4-A randomly permuted over M_c & selected', 'the region, the coverage and the '
                        'class histogram of U4-A'],
              ['U4-C', 'the full teacher distribution (temperature 1)', 'the voxels, the mask, the image'],
              ['U4-D', 'no class target: cosine feature consistency at the encoder bottleneck (one layer)', 'the '
                        'image pair; not magnitude-matched']]), '',
          'Pre-registered reading: delta of each arm against REF; U4-B against U4-A; U4-A below REF means the '
          'correct image-label correspondence is needed for the U term.', '',
          '## 2. Results', '', results_table(data, ids), '', band_note(data), '']
    hv = hypothesis_verdicts(data, t)
    h1 = next((v for k, v in hv.items() if k.startswith('H1')), None)
    L += ['Hypothesis H1 (semantic constraint): **' + (h1['Verdict'] if h1 is not None else 'n/a') + '**', '',
          '## 3. What the corruption actually did (U4-A, U4-B)', '']
    rows = []
    for aid in ('U4-A', 'U4-B'):
        r = data['runs'][aid]
        if r['corr'] is None or not len(r['corr']):
            rows.append([aid, 'not started'])
            continue
        c = r['corr']
        for ph, lo, hi in Z.PHASES:
            d = c[(c['epoch'] >= lo) & (c['epoch'] <= hi)]
            if not len(d):
                continue
            td = [x for x in d.columns if x.startswith('target_dice_c')]
            cr = [x for x in d.columns if x.startswith('corrupt_rate_c')]
            rows.append([aid, ph, len(d), pc(d['coverage_actual'].astype(float).mean(), 1),
                         pc(d['region_frac_of_valid'].astype(float).mean(), 1),
                         pc(d['changed_rate'].astype(float).mean(), 1),
                         pc(d['fg_changed_rate'].astype(float).mean(), 1),
                         pc(d['bg_changed_rate'].astype(float).mean(), 1),
                         pn(d[cr].astype(float).mean().mean(), 3) if cr else 'n/a',
                         pn(d[td].astype(float).mean().mean(), 3) if td else 'n/a'])
    L += [md_table(['arm', 'phase', 'epochs', 'actual coverage of supervised voxels (%)', 'region as fraction of '
                   'valid voxels (%)', 'changed fraction of selected voxels (%)', 'of foreground (%)',
                   'of background (%)', 'mean per-class corruption rate', 'Dice of original vs corrupted target, '
                   'mean over classes'], [r for r in rows if len(r) > 2])
          if any(len(r) > 2 for r in rows) else 'Not started.', '']
    L += [f'- {r[0]}: {r[1]}.' for r in rows if len(r) == 2] + ['']
    L += ['## 4. Gradient direction and magnitude against the natural hard-label gradient of the same step', '',
          'At every probe step the U gradient of the arm (its actual target) is compared with the U gradient that '
          'the natural hard-label CE would give on the same forward pass.', '']
    for ph, lo, hi in Z.PHASES:
        rows = []
        for aid in ('U4-A', 'U4-B', 'U4-C', 'U4-D'):
            g = data['runs'][aid]['grad']
            if g is None or 'cos_u_hard' not in g:
                continue
            v = Z.phase_cols(g, ['grad_norm_u', 'hard_grad_norm', 'cos_u_hard', 'norm_ratio_u_hard'], lo, hi)
            if any(ok(x) for x in v.values()):
                rows.append([aid, pn(v['grad_norm_u'], 5), pn(v['hard_grad_norm'], 5), pn(v['cos_u_hard']),
                             pn(v['norm_ratio_u_hard'])])
        if rows:
            L += [f'**{ph} (epochs {lo}-{hi})**', '',
                  md_table(['arm', '||U gradient of the arm||', '||natural hard-CE U gradient||',
                            'cosine between them', 'norm ratio'], rows), '']
    rows = []
    for aid, cols in (('U4-C', [('soft_max_prob', 'mean top probability of the soft target', 3),
                                ('soft_kl_hard', 'KL(soft target || hard argmax)', 4)]),
                      ('U4-D', [('feat_sim', 'cosine similarity of normalised features', 4),
                                ('feat_var', 'feature variance', 4)])):
        src = data['runs'][aid]['targets'] if aid == 'U4-C' else data['runs'][aid]['grad']
        for ph, lo, hi in Z.PHASES:
            v = {c: Z.phase_mean(src, c, lo, hi) for c, _, _ in cols} if src is not None else {}
            if any(ok(x) for x in v.values()):
                vals = [pn(v[c], nd) for c, _, nd in cols]
                rows.append([aid, ph] + (vals + ['-', '-'] if aid == 'U4-C' else ['-', '-'] + vals))
    L += ['## 5. Consistency statistics of U4-C / U4-D', '']
    if rows:
        L += [md_table(['arm', 'phase', 'mean top probability (U4-C)', 'KL(soft || hard) (U4-C)',
                        'feature similarity (U4-D)', 'feature variance (U4-D)'], rows), '']
    else:
        L += ['Not started.', '']
    L += ['## 6. Reading', '']
    for aid in ids:
        v, reason, impl = read_arm(data['arms'][aid], data, t)
        L.append(f'- **{aid} — {v}.** {reason}')
    L += ['', 'Per-experiment records: `reports/experiments/v2/U4-A.md`, `U4-B.md`, `U4-C.md`, `U4-D.md`.', '',
          '## 7. Figures', ''] + fig_lines(plots, ['01', '02', '03', '04']) + ['',
          '## 8. Limitations', '',
          '- ' + spread_text(data),
          '- The shift mostly changes boundaries and thin structures; large homogeneous regions are barely '
          'affected (the changed-voxel rates above quantify the effective strength per phase).',
          '- U4-B changes more voxels than U4-A: their comparison is "same region and class histogram", not '
          '"same number of changed voxels".',
          '- U4-C has a weaker per-voxel signal and U4-D is not magnitude-matched; both differences are part of '
          'the intervention, not controlled away.',
          '- The corrupted targets change what the teacher sees next (the student trains on them), so the '
          'arms drift apart; the gradient comparison is made against the natural gradient of the same step, '
          'which is the same-state control.', '']
    return '\n'.join(L)


# ---------------------------------------------------------------------------
# U5 group report (the most detailed one)
# ---------------------------------------------------------------------------

ADAM_NAMES = {'s': 'the supervised gradient alone (no U gradient)', 'G2': "G2's gradient ((1 + r) g_s)",
              'G3': "G3's gradient (natural orthogonal component)", 'G4': "G4's gradient (random orthogonal)",
              'G5': "G5's gradient (conflicting component removed)", 'G6': "G6's gradient (fixed ratio)",
              'G2tn': 'G2tn (supervised direction at the natural total norm)'}


def eps_summary(e):
    """One paragraph on the reference optimiser state: where the parameters are, where the first moment is,
    how close the second moment lies to epsilon."""
    if e is None or not len(e):
        return 'n/a'
    x0 = e.iloc[0]
    num = lambda c: pd.to_numeric(e.get(c), errors='coerce').dropna()   # noqa: E731
    parts = []
    n = x0.get('n_params')
    if ok(n):
        parts.append(f'The network has about {n / 1e6:.1f} million parameters')
    for name, key in (('bottleneck', 'bottleneck'), ('fourth decoder stage', 'dec4')):
        pp, bb, m2 = num(f'{key}_params_pct'), num(f'{key}_below_100eps_pct'), num(f'{key}_share_m_hat2_pct')
        if len(pp) and len(bb) and len(m2):
            parts.append(f'{pp.iloc[0]:.0f} % of them lie in the {name}, where the square root of the second '
                         f'moment is below 100 epsilon for {bb.min():.0f} to {bb.max():.0f} % of the parameters '
                         f'and which holds at most {m2.max():.1f} % of the first-moment energy')
    hd, hp = num('head_share_m_hat2_pct'), num('head_params_pct')
    if len(hd) and len(hp):
        head = (f'{hp.iloc[0]:.1f} % of the parameters' if hp.iloc[0] >= 0.1 or not ok(n) else
                f'{n * hp.iloc[0] / 100:.0f} parameters')
        parts.append(f'the output head ({head}) holds {hd.min():.0f} to {hd.max():.0f} % of the first-moment energy')
    return '; '.join(parts) + '.'


def adam_lines(data, cands):
    """One line per candidate: cosine of its AdamW step with the step of the natural gradient and the
    relative change of the step, at every full reference checkpoint (offline Adam-scale check)."""
    sm = data['offline'].get('adam_scale_summary')
    if sm is None or not len(sm):
        return []
    out = []
    for c in cands:
        if f'cos_{c}_vs_natural' not in sm.columns:
            continue
        parts = '; '.join(f'{x["ckpt"]} (epoch {int(x["epoch"])}): {x[f"cos_{c}_vs_natural"]:.3f} / '
                          f'{100 * x[f"rel_change_{c}_vs_natural"]:.0f} %' for _, x in sm.sort_values('epoch').iterrows())
        out.append(f'  - {ADAM_NAMES.get(c, c)}: cosine of its step with the step of the natural gradient / relative '
                   f'change of the step, mean over the fixed batches - {parts}.')
    if out:
        out.insert(0, '- Same state, one AdamW step (offline check `umech_v2_adam_scale.py`, saved optimiser state '
                      'of the reference checkpoints; U5 report section 7.2):')
    return out


def adam_scale_tables(data):
    """U5 report section 7.2 (one AdamW step per candidate gradient at the reference state) and 7.3
    (why the scale of a gradient matters in this network)."""
    o = data['offline']
    sm, meta, gr = o.get('adam_scale_summary'), o.get('adam_scale_meta'), o.get('adam_scale_groups')
    if sm is None or not len(sm):
        return ['### 7.2 One AdamW step per candidate gradient, at the same state', '',
                'Not run yet (`umech_v2_adam_scale.py`).']
    d = sm.sort_values('epoch')
    L = ['### 7.2 One AdamW step per candidate gradient, at the same state', '',
         f'Offline check `umech_v2_adam_scale.py` ({meta.get("when") if meta else "date not recorded"}): '
         f'{meta.get("batches") if meta else "?"} fixed training batches of {meta.get("bs") if meta else "?"} labelled '
         f'and {meta.get("bs") if meta else "?"} unlabelled crops' + (
             f' (each batch computed in groups of {meta.get("split")} crops and averaged, so that the check fits '
             f'next to a training run)' if meta and meta.get('split') else '') +
         ', at the full reference checkpoints with their saved AdamW state. For every candidate gradient one '
         'optimiser step is taken on a deep copy of the model and the parameter changes are compared. No '
         'validation data is used and nothing is written into a run directory. ' + (
             f'GPU time {pn((meta.get("seconds") or 0) / 60, 1)} minutes, peak memory {pn(meta.get("peak_gb"), 2)} GB. '
             if meta else '') + 'Values are means over the batches.', '',
         '**Does the scale of a gradient change the step?** The supervised gradient rescaled, read against its '
         'own step:', '']
    rows = [[x['ckpt'], int(x['epoch']), pn(x['ratio'], 3), pn(x['cos_s_x0.1_vs_s'], 3), pn(x['normratio_s_x0.1_vs_s'], 3),
             pn(x['cos_s_x10_vs_s'], 3), pn(x['normratio_s_x10_vs_s'], 2), pn(x['cos_s_x(1+r)_vs_s'], 4),
             pn(x['normratio_s_x(1+r)_vs_s'], 3)] for _, x in d.iterrows()]
    L += [md_table(['checkpoint', 'epoch', 'mean natural r', 'cos(step(0.1 g_s), step(g_s))', 'norm ratio',
                    'cos(step(10 g_s), step(g_s))', 'norm ratio', 'cos(step((1+r) g_s), step(g_s))', 'norm ratio'], rows), '',
          '**Do the arms take the same step as the natural gradient?** Every candidate against the step of the '
          'natural gradient g_s + g_u (relative change = ||step(candidate) - step(natural)|| / ||step(natural)||):', '']
    rows = []
    for _, x in d.iterrows():
        for c in ('s', 'G2', 'G2tn', 'G3', 'G4', 'G5', 'G6'):
            if f'cos_{c}_vs_natural' in d.columns:
                rows.append([x['ckpt'], int(x['epoch']), ADAM_NAMES.get(c, c), pn(x[f'cos_{c}_vs_natural'], 3),
                             pc(x[f'rel_change_{c}_vs_natural'], 0), pn(x.get(f'normratio_{c}_vs_natural'), 3),
                             pn(x.get(f'lambda_eff_{c}'), 3) if f'lambda_eff_{c}' in d.columns else 'n/a',
                             pc(x.get(f'intervened_{c}'), 0) if f'intervened_{c}' in d.columns else 'n/a'])
    L += [md_table(['checkpoint', 'epoch', 'gradient handed to the optimizer', 'cos with the natural step',
                    'relative change of the step (%)', 'norm ratio to the natural step', 'lambda_eff',
                    'steps in which the arm intervened (%)'], rows), '']
    if gr is not None and len(gr) and 'share_change_u2' in gr.columns:
        sh = gr.groupby(['group', 'ckpt'])['share_change_u2'].mean().unstack()
        order = [g for g in PARTS if g in sh.index]
        L += ['Where the natural U term moves the step (share of the squared difference between the step of '
              'g_s + g_u and the step of g_s alone, per network part):', '',
              md_table(['part'] + [f'{c} (epoch {int(d[d["ckpt"] == c]["epoch"].iloc[0])})' for c in d['ckpt']],
                       [[g] + [pc(sh.loc[g, c], 1) for c in d['ckpt']] for g in order]), '']
    # ---- reading
    c10, n10 = d['cos_s_x10_vs_s'], d['normratio_s_x10_vs_s']
    c01, n01 = d['cos_s_x0.1_vs_s'], d['normratio_s_x0.1_vs_s']
    L += ['Reading:', '',
          f'- The optimiser is not scale-invariant in this network. Ten times the supervised gradient gives a step '
          f'{n10.min():.1f} to {n10.max():.1f} times larger (cosine {c10.min():.2f} to {c10.max():.2f} with the '
          f'original step); one tenth gives a step of {n01.min():.2f} to {n01.max():.2f} of the norm. Section 7.3 '
          'shows why.', '']
    g2c, g2r = d['cos_G2_vs_natural'], d['rel_change_G2_vs_natural']
    sc, sr = d['cos_s_vs_natural'], d['rel_change_s_vs_natural']
    L += [f'- G2 at the reference state (its scale is the natural (1 + r) of the batch, mean r '
          f'{d["ratio"].min():.2f} to {d["ratio"].max():.2f}): its step is as far from the natural step as the step '
          f'of the supervised gradient alone (cosine {g2c.min():.3f} to {g2c.max():.3f} against {sc.min():.3f} to '
          f'{sc.max():.3f}; relative change {100 * g2r.min():.0f} to {100 * g2r.max():.0f} % against '
          f'{100 * sr.min():.0f} to {100 * sr.max():.0f} %). At this state G2 is "no U gradient". In the G2 run '
          'itself the natural ratio was not held down (section 5), so the later part of that run also carried a '
          'several-fold effective step.', '']
    for c in ('G3', 'G5', 'G6', 'G4'):
        if f'cos_{c}_vs_natural' not in d.columns:
            continue
        cc, rr = d[f'cos_{c}_vs_natural'], d[f'rel_change_{c}_vs_natural']
        L.append(f'- {ADAM_NAMES.get(c, c)}: cosine {cc.min():.3f} to {cc.max():.3f} with the natural step, '
                 f'relative change {100 * rr.min():.0f} to {100 * rr.max():.0f} %.')
    if len(L) and L[-1] != '':
        L.append('')
    # ---- 7.3 epsilon
    eps = data.get('adam_eps')
    L += ['### 7.3 Why the scale of a gradient matters here (epsilon)', '',
          'AdamW divides the first moment by sqrt(v_hat) + epsilon with epsilon = 1e-8. Where sqrt(v_hat) is '
          'far above epsilon the step does not depend on the scale of the gradient; where it is below, the step '
          'is proportional to it. The saved optimiser state of the reference run, read on the CPU (workbook sheet '
          '`Adam_Epsilon`; the same table for the last saved state of every arm):', '']
    if eps is None or not len(eps) or 'median_sqrt_v' not in eps.columns:
        return L + ['Not available.']
    e = eps[(eps['arm'] == 'REF') & eps['median_sqrt_v'].notna()].sort_values('epoch')
    rows = [[x['label'], int(x['epoch']), f'{x["median_sqrt_v"]:.2e}', f'{x["p90_sqrt_v"]:.2e}',
             pc(x['share_sqrt_v_below_100eps'], 1), pn(x['step_shrink_by_eps'], 3),
             pn(x.get('bottleneck_step_shrink_by_eps'), 3), pn(x.get('dec4_step_shrink_by_eps'), 3),
             pn(x.get('head_share_m_hat2_pct'), 1), pn(x.get('bottleneck_share_m_hat2_pct'), 2)]
            for _, x in e.iterrows() if ok(x.get('median_sqrt_v'))]
    L += [md_table(['checkpoint', 'epoch', 'median sqrt(v_hat) over the parameters', '90th percentile',
                    'parameters with sqrt(v_hat) < 100 epsilon (%)', 'step norm with epsilon / without (all)',
                    'bottleneck', 'decoder stage 4', 'output head share of ||m_hat||^2 (%)',
                    'bottleneck share of ||m_hat||^2 (%)'], rows), '',
          eps_summary(e) + ' Consequences: (i) the magnitude of a gradient '
          'is not absorbed by the optimiser, so the U term acts through its magnitude as well as through its '
          'direction, and an arm that changes the scale of the U gradient (G2, G6) changes the effective step; '
          '(ii) the raw gradient norms of sections 4-6 are dominated by the output head, whereas the step the U '
          'term adds lies in the decoder and the bottleneck (table above).', '']
    others = eps[eps['arm'] != 'REF'].sort_values(['arm', 'label']) if 'arm' in eps.columns else None
    if others is not None and len(others) and others['median_sqrt_v'].notna().any():
        rows = [[x['arm'], x['label'], int(x['epoch']) if ok(x.get('epoch')) else 'n/a', f'{x["median_sqrt_v"]:.2e}',
                 pc(x['share_sqrt_v_below_100eps'], 1), pn(x['step_shrink_by_eps'], 3)]
                for _, x in others.iterrows() if ok(x.get('median_sqrt_v'))]
        L += ['Last saved optimiser state of every other arm (`latest.pth`; of a running arm this is not final):', '',
              md_table(['arm', 'checkpoint', 'epoch', 'median sqrt(v_hat)', 'parameters with sqrt(v_hat) < 100 epsilon (%)',
                        'step norm with epsilon / without'], rows), '']
    return L


def report_u5(data, t, plots):
    ids = ['REF', 'G2', 'G3', 'G4', 'G5', 'G6']
    L = report_header('U5 — Gradient magnitude and direction disentanglement (U5-G)', data, ids)
    L += ['## 1. Theoretical framework', '',
          'With g_s the gradient of the labelled loss and g_u the (weighted) gradient of the unlabelled loss, the '
          'update of the loop is one AdamW step on g_s + g_u. To first order, the change of a loss L_v on new data '
          'after a small step along the total gradient is', '',
          '    dL_v ~ -eta * <g_v, g_s + g_u> = -eta * ( <g_v, g_s> + <g_v, g_u> ),', '',
          'and g_u splits into a component parallel to g_s and one orthogonal to it:', '',
          '    g_u = g_par+ + g_par- + g_perp,   g_par+ = max(<g_u, g_s>, 0) / ||g_s||^2 * g_s,', '',
          '- the **parallel-positive** part only rescales the supervised direction (supervised amplification, H2);',
          '- the **parallel-negative** part opposes the supervised direction (gradient conflict, H4: harmful or a '
          'useful regulariser);',
          '- the **orthogonal** part moves along directions the 10 labelled cases do not provide (complementary '
          'gradient, H3) — or is noise that acts as an implicit regulariser.',
          '',
          'The arms replace g_u by a constructed gradient g~ and keep everything else, so that each arm keeps one '
          'property of g_u and removes the others. An arm that keeps the benefit shows that the kept property is '
          'sufficient; an arm that loses it shows that the removed property is necessary.', '',
          '## 2. Design', '',
          md_table(['arm', 'U gradient handed to the optimizer', 'kept', 'removed', 'hypothesis'], [
              ['G1 (REF)', 'g_u', 'everything', '—', 'reference'],
              ['G2', '||g_u|| g_s / ||g_s||', 'magnitude of g_u', 'the own direction of g_u', 'H2 supervised amplification'],
              ['G3', '||g_u|| g_perp / ||g_perp||', 'magnitude, the natural orthogonal direction', 'the component along g_s', 'H3 complementary direction'],
              ['G4', 'random direction, orthogonal to g_s, same per-tensor scale as G3, global norm ||g_u||', 'magnitude, "an orthogonal direction"', 'the specific natural direction', 'control of G3'],
              ['G5', 'g_perp when <g_s, g_u> < 0, else g_u (norm not restored)', 'everything except the conflicting part', 'the negative-parallel component', 'H4 gradient conflict'],
              ['G6', 'r_ref ||g_s|| g_u / ||g_u||, r_ref = 0.5057', 'the direction of g_u', 'the natural magnitude dynamics', 'magnitude regulation']]), '',
          'Fixed degenerate rules (counted per epoch): no U gradient, no supervised gradient, degenerate '
          'orthogonal component (< 1e-2 of ||g_u||), non-finite statistics, zero noise after projection — each '
          'falls back to the natural gradient and is counted.', '',
          '## 3. Final results', '', results_table(data, ids), '', band_note(data), '']
    hv = hypothesis_verdicts(data, t)
    for key in ('H2', 'H3', 'H4', 'Magnitude'):
        v = next((v for k, v in hv.items() if k.startswith(key)), None)
        if v is not None:
            it = (data.get('hyp_items') or {}).get(v['Hypothesis']) or {}
            L += [f'- **{v["Hypothesis"]}**: {v["Verdict"]}.', '']
            L += [f'  - {e}' for e in it.get('supporting') or v['Supporting_evidence'].split('; ')]
            if it.get('opposing'):
                L += ['  - Opposing evidence: ' + '; '.join(it['opposing'])]
            if it.get('confounders'):
                L += ['  - Confounders: ' + '; '.join(it['confounders'])]
            L.append('')
    L += ['## 4. Gradient geometry of the natural run (REF)', '',
          'Sampled steps (every 100 iterations). ' + natural_geometry_text(data), '']
    rows = []
    for ph, lo, hi in Z.PHASES:
        en = energy_split(data['runs']['REF'], lo, hi)
        g = Z.phase_cols(data['runs']['REF']['grad_epoch'], ['grad_norm_l', 'grad_norm_u', 'grad_ratio_u_l',
                                                             'grad_share_u', 'grad_cos_lu', 'grad_conflict'], lo, hi)
        if en:
            rows.append([ph, f'epochs {lo}-{hi}', en['n'], pn(g['grad_norm_l'], 4), pn(g['grad_norm_u'], 4),
                         f'{pn(en["r_median"])} ({pn(en["r_p10"])} - {pn(en["r_p90"])})', pn(g['grad_share_u']),
                         pn(en['cos_mean']), pc(en['pos'], 1), pc(en['neg'], 1), pc(en['perp'], 1), pn(en['e_perp']),
                         pc(en['conflict'], 1)])
    L += [md_table(['phase', 'epochs', 'sampled steps', '||g_s||', '||g_u||', 'r median (10 %-90 %)', 'rho',
                    'mean cos(g_s, g_u)', 'parallel+ (%)', 'parallel- (%)', 'orthogonal (%)', 'E_perp',
                    'conflict (%)'], rows) if rows else 'No data yet.', '',
          'rho is an energy share of the gradients, not a share of the parameter update. Whether the natural U '
          'gradient points towards better generalisation is a separate question, answered offline (section 8).', '',
          '## 5. Gradient geometry per arm', '',
          'The "natural" columns describe the gradient the arm would have used; the "applied" columns describe '
          'what the optimizer received. They verify the intervention: cos(g_s, g~) = 1 for G2, 0 for G3 / G4, '
          'lambda_eff = 1 wherever the norm is kept.', '']
    for ph, lo, hi in Z.PHASES:
        L += [f'**{ph} (epochs {lo}-{hi})**', '', grad_rows(data, ids, lo, hi), '']
    g4 = data['runs']['G4']['upd']
    if g4 is not None and len(g4) and 'g4_tensor_err_mean' in g4:
        L += ['G4 block-scale control (relative error of the per-tensor norm of the random gradient against the '
              'natural orthogonal gradient, after the global projection and norm match): tensor mean '
              f'{pn(g4["g4_tensor_err_mean"].mean())}, tensor max {pn(g4["g4_tensor_err_max"].mean())} (mean over '
              'probe steps of the per-step maximum), block errors: ' + ', '.join(
                  f'{b} {pn(g4[f"g4_block_err_{b}"].mean())}' for b in ('encoder', 'bottleneck', 'decoder', 'head')
                  if f'g4_block_err_{b}' in g4) + '.', '']
    g2r = data['runs']['G2']['grad']
    if g2r is not None and len(g2r) and 'grad_ratio_u_l' in g2r:
        hi_ = int(pd.to_numeric(g2r['epoch'], errors='coerce').max())
        s2, s1 = Z.r_stats(data['runs']['G2'], 0, hi_), Z.r_stats(data['runs']['REF'], 0, hi_)
        if s2 and s1:
            L += [f'Effective scale of G2: the arm applies (1 + r) g_s with r measured on its own state. Over '
                  f'its sampled steps of epochs 0-{hi_} r has median {s2[0]:.2f} and mean {s2[1]:.2f} (REF over '
                  f'the same epochs: median {s1[0]:.2f}, mean {s1[1]:.2f}), so the gradient that reaches the '
                  f'optimizer is about {1 + s2[1]:.1f} times the plain supervised gradient on average (median '
                  f'{1 + s2[0]:.1f} times). Because the optimiser is not scale-invariant in this network (section '
                  '7.3), G2 - REF mixes the loss of the U direction with a larger effective step; section 7.2 '
                  'shows what the step of G2 looks like at the reference state, where its scale is still the '
                  'natural one.', '']
    sp = data.get('spikes')
    if sp is not None and len(sp):
        L += ['Spikes of the supervised gradient (steps above 50 times the median of the arm; the first step '
              'of a run excluded; workbook sheet `Gradient_Spikes`). At such a step the natural ratio collapses '
              'and the natural U gradient stays small; a rule that ties the U magnitude to the instantaneous '
              'supervised magnitude does not:', '',
              md_table(['arm', 'epoch', 'iteration', '||g_s||', 'multiple of the median', 'natural r',
                        '||g_u|| natural', '||g~|| applied', 'lambda_eff', 'update norm'],
                       [[x['arm'], int(x['epoch']), int(x['iteration']), pn(x['norm_s'], 3), pn(x['factor'], 0),
                         pn(x['natural_ratio'], 4), pn(x['norm_u_natural'], 4), pn(x['norm_applied'], 4),
                         pn(x['lambda_eff'], 1), pn(x['update_norm'], 1)] for _, x in sp.iterrows()]), '']
        sp_ = Z.g6_spike_text(data)
        if sp_:
            L += [sp_, '']
    rows = []
    for aid in ids:
        ue = data['runs'][aid]['upd_epoch']
        if ue is None or not len(ue):
            continue
        rows.append([aid] + [int(pd.to_numeric(ue[f'fb_{fb}'], errors='coerce').sum()) if f'fb_{fb}' in ue else 0
                             for fb in ('no_u', 'no_s', 'no_perp', 'nonfinite', 'zero_noise')])
    if rows:
        L += ['Fallbacks (whole run so far):', '',
              md_table(['arm', 'no U gradient', 'no supervised gradient', 'degenerate orthogonal', 'non-finite',
                        'zero noise'], rows), '']
    L += ['## 6. Layer-wise structure', '',
          'Share of ||g_u||^2 per network part and the cosine between the supervised and the U gradient inside '
          'the part (natural gradient, REF).', '']
    for ph, lo, hi in Z.PHASES:
        lay = layer_phase(data['runs']['REF'], lo, hi)
        if not lay:
            continue
        L += [f'**{ph} (epochs {lo}-{hi})**', '',
              md_table(['part', 'share of ||g_u||^2 (%)', 'cos(g_s,k, g_u,k)', 'conflict frequency in the part (%)', 'r_k'],
                       [[p.replace('block_', '') + (' (block sum)' if p.startswith('block_') else ''), pc(lay[p]['share'], 1),
                         pn(lay[p].get('cos')), pc(lay[p].get('conflict'), 1), pn(lay[p].get('ratio'))]
                        for p in PARTS + BLOCK_KEYS]), '']
    L += ['Per-arm layer-wise detail: workbook sheets `Gradient_Layerwise` and `Parameter_Update`; figure 11.', '',
          '## 7. Actual optimizer update', '',
          'At the probe steps the parameters are snapshotted before `optimizer.step()` and the update is measured '
          'after it: its norm, its size relative to the parameters and its cosine with the gradients of the same '
          'step. This code base has no AMP and no gradient clipping (not applicable, not fabricated).', '']
    for ph, lo, hi in Z.PHASES:
        x = upd_rows(data, ids, lo, hi)
        if 'No update' not in x:
            L += [f'**{ph} (epochs {lo}-{hi})**', '', x, '']
    L += ['REF: the update diagnostics of the reference exist for epochs 48-74 only (the run was resumed after '
          'an interruption at epoch 47).', '']
    L += adam_scale_tables(data) + [
          '## 8. Offline counterfactual probe (same state)', '',
          'For a fixed checkpoint, on fixed labelled and unlabelled batches from the training pools, every '
          'candidate gradient is built at the same model state and compared with a diagnostic gradient g_v on '
          'fixed validation crops. g_v is only observed: it enters no update, projection, weight or selection. '
          'A virtual AdamW step on a deep copy (with the optimiser state when the checkpoint has one) gives the '
          'update cosines and the loss change on fixed diagnostic samples.', '']
    ps = data['offline'].get('probe_summary')
    CANDS = ('G0', 'G1', 'G2', 'G2tn', 'G3', 'G4', 'G5', 'G5nr', 'G6')
    if ps is None or not len(ps):
        L += ['The probe has not produced output yet.']
    else:
        rows, vrows = [], []
        for ck in ('early', 'middle', 'late', 'final', 'hist20', 'hist60'):
            d = ps[ps['ckpt'] == ck]
            if not len(d):
                continue
            base = d[d['candidate'] == 'G1'].iloc[0]
            row = [f'{ck} (epoch {int(base["epoch"])})', int(base['n_batches']), pn(base['norm_s'], 4),
                   pn(base['norm_u'], 4), pn(base['ratio']), pn(base['cos_su']), pn(base['e_perp']),
                   pn(base['cos_s_v']), pn(base['cos_u_v']), pn(base['cos_perp_v']),
                   pc(base['cos_perp_v'] ** 2 if ok(base['cos_perp_v']) else float('nan'), 1),
                   pc(base['cos_u_v'] ** 2 if ok(base['cos_u_v']) else float('nan'), 1)]
            for c in CANDS:
                x = d[d['candidate'] == c]
                row.append(pn(x['cos_h_v'].iloc[0]) if len(x) and ok(x['cos_h_v'].iloc[0]) else '-')
            rows.append(row)
            if ok(base['lr']) and float(base['lr']) < Z.VOID_LR:
                continue            # one step at this learning rate is numerically void
            n_virtual = 0
            for c in CANDS:
                x = d[d['candidate'] == c]
                if not len(x) or not ok(x['upd_cos_v'].iloc[0]):
                    continue
                n_virtual += 1
                x = x.iloc[0]
                vrows.append([f'{ck}', c, pn(x['upd_norm'], 3), pn(x['upd_rel_norm'], 5), pn(x['upd_cos_s'], 4),
                              pn(x['upd_cos_h'], 4), pn(x['upd_cos_v'], 4), pn(x['d_loss_s'], 5),
                              pn(x['d_loss_u'], 5), pn(x['d_loss_v'], 5)])
        L += [md_table(['checkpoint', 'batches', '||g_s||', '||g_u||', 'r', 'cos(g_s, g_u)', 'E_perp',
                        'cos(g_s, g_v)', 'cos(g_u, g_v)', 'cos(g_perp, g_v)', 'cos^2(g_perp, g_v) (%)',
                        'cos^2(g_u, g_v) (%)'] + [f'cos({c}, g_v)' for c in CANDS], rows), '',
              'Mean over the fixed batches. G0 = supervised gradient alone (offline control: no U gradient); G2tn '
              '= G2 with the total gradient norm matched to the natural one; G5nr = G5 with the U norm restored. '
              'cos^2 columns give the share of the squared alignment with g_v (they do not add up across the two '
              'because the parallel part can point against g_v).', '',
              'Virtual AdamW step (deep copy of the model and the optimiser state, native learning rate of the '
              'checkpoint); losses are evaluated in eval mode on the fixed labelled / unlabelled batches and the '
              'validation crops:', '',
              md_table(['checkpoint', 'candidate', '||dtheta||', '||dtheta|| / ||theta||', 'cos(-dtheta, g_s)',
                        'cos(-dtheta, g~)', 'cos(-dtheta, g_v)', 'change of labelled loss', 'change of U loss',
                        'change of validation-crop loss'], vrows) if vrows else
              'No checkpoint with optimiser state in this output: no virtual step.', '']
        if any(not ok(x) for x in ps.groupby('ckpt')['upd_cos_v'].first()) and vrows:
            L += ['Checkpoints whose file holds weights only (no optimiser state) have no virtual step: ' +
                  ', '.join(f'{k}' for k, x in ps.groupby('ckpt')['upd_cos_v'].first().items() if not ok(x)) + '.', '']
        void = Z.void_checkpoints(data['offline'].get('probe_steps'))
        if void:
            L += ['Not reported, because one step is numerically void there: ' + '; '.join(
                f'{k} (native learning rate {x["lr"]:.1e}, relative parameter change of one step '
                f'{x["rel"]:.1e})' for k, x in void.items()) + '; the mean absolute change of the '
                'validation-crop loss over the steps there is ' + ', '.join(
                f'{x["abs_dloss"]:.1e}' for x in void.values() if x.get('abs_dloss') is not None) +
                ', numerical noise against the 1e-3 of the earlier checkpoints.', '']
        L += ['Sensitivity of the one-step test: the virtual step is ONE AdamW step whose first and second '
              'moments come from the real run, so the update is dominated by that history: cos(-dtheta, g_v) is of '
              'the order of 1e-3 to 1e-2 and the candidates differ by about 1e-4 to 1e-3. The test says little '
              'about a candidate applied at every step; that is what the training arms measure.', '']
        neg = []
        for ck in ('early', 'hist20', 'middle', 'late', 'hist60', 'final'):
            b = ps[(ps['ckpt'] == ck) & (ps['candidate'] == 'G1')]
            if len(b) and ok(b['cos_s_v'].iloc[0]) and float(b['cos_s_v'].iloc[0]) < 0:
                neg.append(f'{ck} ({float(b["cos_s_v"].iloc[0]):.3f})')
        if neg:
            L += ['Sign caution: at ' + ', '.join(neg) + ' the SUPERVISED gradient itself has a negative mean '
                  'cosine with g_v (in brackets), i.e. it points away from a first-order decrease of the '
                  'validation-crop loss on these batches. There a higher cosine of a candidate means a smaller '
                  'misalignment, not a benefit; the candidates are therefore read from the checkpoints with a '
                  'positive supervised alignment.', '']
        sg = data['offline'].get('probe_signs')
        if sg is not None and len(sg):
            L += ['In how many of the 10 fixed batches each gradient points towards a lower validation-crop loss '
                  '(cos with g_v > 0; the mean cosine is in the workbook sheet `Probe_Signs`):', '',
                  md_table(['checkpoint', 'epoch'] + [c[0] for c in Z.SIGN_COLS],
                           [[x['ckpt'], int(x['epoch'])] + [x[c[0]] for c in Z.SIGN_COLS] for _, x in sg.iterrows()]),
                  '', 'Reading: a gradient that is aligned with g_v in most batches carries a first-order '
                  'tendency towards a lower validation loss on those crops at this state. The natural U gradient '
                  'and its orthogonal part are compared with the supervised gradient and with a random orthogonal '
                  'direction of equal scale.'] + (sign_totals(data) or []) + ['']
        pp = data['offline'].get('probe_paired')
        if pp is not None and len(pp):
            def same(x):
                return (max(abs(x['d_cos_min']), abs(x['d_cos_max'])) < 1e-3) or \
                    int(x.get('n_identical') or 0) == int(x['n_batches'])

            def dl_mean(x):
                if x.get('step_void') == True:              # noqa: E712 (NaN is not True)
                    return 'not reported (void step)'
                if not ok(x.get('d_dloss_v_mean')):
                    return 'n/a (no optimiser state)'
                if int(x.get('n_identical_val_loss') or 0) == int(x['n_batches']):
                    return 'identical to natural'
                return sgn(x['d_dloss_v_mean'], 5)

            def dl_n(x):
                if not ok(x.get('d_dloss_v_mean')) or int(x.get('n_identical_val_loss') or 0) == int(x['n_batches']):
                    return 'n/a'
                return f'{int(x["n_lower_val_loss"])} of {int(x["n_batches"])}'

            rows = [[x['ckpt'], int(x['epoch']), x['candidate'], int(x['n_batches']), pn(x['cos_nat_mean']),
                     pn(x['cos_mean']),
                     ('identical' if same(x) else sgn(x['d_cos_mean'], 3)),
                     ('-' if same(x) else f'{sgn(x["d_cos_min"], 3)} to {sgn(x["d_cos_max"], 3)}'),
                     f'{int(x["n_lower"])} of {int(x["n_batches"])}',
                     dl_mean(x), dl_n(x)]
                    for _, x in pp.sort_values(['epoch', 'candidate']).iterrows()]
            L += ['Paired per-batch comparison against the natural gradient (the between-batch spread of the raw '
                  'cosines is large, so every candidate is compared with G1 on the same batches):', '',
                  md_table(['checkpoint', 'epoch', 'candidate', 'batches', 'cos(g_s + g_u, g_v), natural',
                            'cos(g_s + g~, g_v), candidate', 'paired difference (mean)', 'range (min, max)',
                            'batches with a lower cosine than natural', 'change of the validation-crop loss after one '
                            'virtual step relative to natural (mean)', 'batches with a lower validation-crop loss '
                            'than natural'], rows),
                  '', 'G0 = supervised gradient alone: a negative paired difference of G0 means the natural U '
                  'gradient improves the same-state alignment with the validation gradient.', '']
        lc = data['offline'].get('probe_layer_cos')
        if lc is not None and len(lc):
            rows = []
            for ck in ('early', 'hist20', 'middle', 'late', 'hist60', 'final'):
                d = lc[lc['ckpt'] == ck]
                if not len(d):
                    continue
                for g in PARTS:
                    x = d[d['part'] == g]
                    if len(x):
                        x = x.iloc[0]
                        rows.append([ck, g, int(x['n_batches']), pn(x['cos_s_v']), pn(x['cos_u_v']),
                                     pn(x['cos_perp_v']), pc(x['share_u2'], 1), pc(x['share_v2'], 1)])
            L += ['Layer-wise agreement with the validation gradient, natural gradient (G1 rows of the probe). '
                  'Each cosine is taken per batch between the part of the gradient and the part of g_v, then '
                  'averaged over the 10 fixed batches; the last two columns are the part\'s share of ||g_u||^2 and '
                  'of ||g_v||^2. Shares of a signed inner product are deliberately not shown: the parts cancel '
                  '(the head\'s <g_u, g_v> has another sign than the first encoder stage\'s at some checkpoints).',
                  '',
                  md_table(['checkpoint', 'part', 'batches', 'cos(g_s,k, g_v,k)', 'cos(g_u,k, g_v,k)',
                            'cos(g_perp,k, g_v,k)', 'share of ||g_u||^2 (%)', 'share of ||g_v||^2 (%)'], rows), '']
            mid = lc[(lc['ckpt'] == 'middle') & (lc['part'] == 'head')]
            if len(mid):
                m_ = mid.iloc[0]
                L += [f'Reading aid (middle checkpoint): the output head holds {pc(m_["share_u2"], 1)} % of '
                      f'||g_u||^2 and {pc(m_["share_v2"], 1)} % of ||g_v||^2; inside the head cos(g_u, g_v) = '
                      f'{pn(m_["cos_u_v"])} against cos(g_s, g_v) = {pn(m_["cos_s_v"])} and '
                      f'cos(g_perp, g_v) = {pn(m_["cos_perp_v"])}.', '']
    rp = data['offline'].get('representation')
    L += ['## 9. Representation analysis of the final checkpoints', '',
          'Bottleneck features in eval mode on fixed labelled crops, L2-normalised per voxel: intra-class cosine '
          'distance, inter-centroid cosine distance and their ratio (larger = more separable).', '']
    if rp is not None and len(rp):
        d = rp.sort_values('epoch').drop_duplicates('arm', keep='last')
        L += [md_table(['arm', 'epoch', 'status', 'intra-class distance', 'inter-centroid distance', 'ratio',
                        'ratio at boundaries', 'ratio in interiors', 'crops'],
                       [[x['arm'], x['epoch'], x['status'], pn(x['intra'], 4), pn(x['inter'], 4), pn(x['ratio'], 4),
                         pn(x.get('ratio_bnd'), 4), pn(x.get('ratio_int'), 4), int(x['n_crops'])]
                        for _, x in d.iterrows()]), '']
        ref = d[(d['arm'] == 'REF') & d['ratio'].notna()]
        if len(ref) and ref['status'].iloc[0] == 'completed':
            r0 = float(ref.iloc[0]['ratio'])
            o = d[(d['arm'] != 'REF') & d['ratio'].notna() & (d['status'] == 'completed')]
            if len(o):
                far = o.assign(dist=(o['ratio'] - r0).abs()).sort_values('dist')
                L += ['Reading: the ratio is ' + '; '.join(
                    f'{pn(x["ratio"], 3)} for {x["arm"]} ({100 * (x["ratio"] / r0 - 1):+.1f} % against REF)'
                    for _, x in o.iterrows()) + f' against {r0:.3f} for REF; closest to REF {far.iloc[0]["arm"]}, '
                    f'farthest {far.iloc[-1]["arm"]}. The differences are small and rest on {int(ref.iloc[0]["n_crops"])} '
                    'labelled crops of one seed: they describe the final features, they do not test a hypothesis.', '']
    else:
        L += ['Not run yet (needs the final checkpoints of every G arm).', '']
    L += ['## 10. Pre-registered reading', '']
    for aid in ids:
        v, reason, impl = read_arm(data['arms'][aid], data, t)
        L.append(f'- **{aid} — {v}.** {reason.rstrip(".") + "."} Research implication: {impl}')
    L += ['', '## 11. Direct evidence and speculation', '',
          'Direct evidence (measured): the final Dice of each arm against REF; the gradient geometry during '
          'training; the applied-gradient checks; the update statistics; the same-state alignment of each '
          'candidate with the diagnostic validation gradient; the loss change after one virtual step; the step '
          'each candidate gradient produces at the saved reference state with the saved optimiser state '
          '(section 7.2); the epsilon regime of the saved optimiser states (section 7.3).', '',
          'Inference (not measured): what a candidate gradient would give over many steps — only the training '
          'arms answer that; "better generalisation" is proxied by the validation Dice under one protocol and by '
          'the alignment with g_v on fixed crops. The layer-wise attribution says where the gradient mass is, not '
          'which layer\'s change is causal.', '',
          '## 12. Limitations', '', '- ' + spread_text(data),
          '- The arms are compared at their own states (the trajectories diverge from the first step); the '
          'offline probe is the same-state complement.',
          '- Gradient statistics are sampled; G2 removes the own direction of g_u entirely, so it also removes '
          'every other role of the U term.',
          '- G5 lowers the U magnitude on the conflicting steps (by design, norm not restored); the norm-restored '
          'control exists offline only.',
          '- G4 draws isotropic noise inside each parameter tensor: "random" means this specific family of '
          'directions, not every possible direction.',
          '- The update diagnostics of REF cover epochs 48-74; earlier epochs come from the offline probe.',
          '- The offline probe compares candidates in ONE state on 10 batches; g_v is the gradient of the '
          'supervised loss on 20 fixed validation crops computed in train mode (dropout active), so its direction '
          'is noisy between batches and only the paired per-batch differences are read.',
          '- A random orthogonal gradient means isotropic noise in each parameter tensor, projected and rescaled '
          '(G4); other random families were not tested.',
          '- AdamW is not scale-invariant in this network (section 7.3), so every arm that changes the scale of '
          'the U gradient mixes a step-size effect into its difference to REF: G2 and G4 by their runaway natural '
          'ratio (section 5), G6 at every step.',
          '- G6 collapsed once (section 5) and recovered; its final value carries that consequence and the run was '
          'not repeated, because a completed arm is not re-run for its result.',
          '- The one-step check and the epsilon table (sections 7.2 and 7.3) were added after the five arms had '
          'finished (registry change log, 2026-12-10 04:24); they measure and select nothing.',
          '- The arm-level label of G6 is a post-hoc departure from the label the band rule alone gives '
          '(registry change log, 2026-12-10 05:00).', '',
          '## 13. Figures', ''] + fig_lines(
              plots, ['05', '06', '07', '08', '09', '10', '11', '12', '13', '13b', '14', '26', '27', '28']) + ['']
    return '\n'.join(L)


# ---------------------------------------------------------------------------
# U6 group report
# ---------------------------------------------------------------------------

def report_u6(data, t, plots):
    ids = ['T1', 'T2', 'T3', 'T4', 'T5', 'T6']
    L = report_header('U6 — Learning rate and training-state disentanglement (U6-T)', data, ids)
    rows = []
    for aid in ids:
        arm = data['arms'][aid]
        fe = fork_epoch(arm)
        lrm = '--lr_restart_frac' in arm.argv and abs(float(arm.argv[arm.argv.index('--lr_restart_frac') + 1]) - A.LR_M_FRAC) < 1e-3
        rows.append([aid, f'epoch {fe}', 'LR-M' if lrm else 'LR-L', f'{A.LR_M if lrm else A.LR_L:.5f}',
                     'supervised-aligned (G2)' if '--grad_mode' in arm.argv else 'natural (G1)',
                     f'{fe + 1}-{fe + 10}', f'epoch {fe + 10}'])
    L += ['## 1. Question and design', '',
          'Does the value of the natural U direction depend on the state of the learner, and is that a learning-rate '
          'effect? Two states of the reference trajectory are branched; each branch restores student, EMA teacher, '
          'AdamW moments, RNG state and global step, and then trains for 10 epochs at a constant learning rate with '
          'either the natural U gradient or the same-size supervised-aligned gradient (G2):', '',
          md_table(['arm', 'fork checkpoint', 'learning rate', 'value', 'U gradient', 'epochs', 'end of window'], rows), '',
          'Delta = EMA validation Dice at the end of the window, natural minus aligned: delta_early = D(T1) - D(T2), '
          'delta_middle = D(T3) - D(T4), I_state = delta_middle - delta_early, delta_LR-L = D(T5) - D(T6), '
          'I_LR = delta_middle - delta_LR-L. A positive delta means the own direction of the U gradient was worth '
          'more than the same magnitude along the supervised direction in that state. This group has no '
          'lambda_u = 0.1 arm and no teacher experiment.', '',
          '## 2. Results', '']
    ref = data['runs']['REF']['ema']
    rows = []
    for aid in ids:
        arm, r = data['arms'][aid], data['runs'][aid]
        fe = fork_epoch(arm)
        x = r['ema'].get(fe + 10)
        fork_v = r['ema'][fe] if fe in r['ema'] and ok(r['ema'][fe]) else ref.get(fe)
        rows.append([aid, status_text(arm, r), (pc(fork_v) if ok(fork_v) else 'n/a') + (
            '' if fe in r['ema'] and ok(r['ema'][fe]) else ' (of REF: the branch starts from that checkpoint)'
            if ok(fork_v) else ''), pc(x),
                     pc(ref.get(fe + 10)), dpt(x - ref[fe + 10]) if (ok(x) and ok(ref.get(fe + 10))) else 'n/a',
                     dpt(x - ref[fe]) if (ok(x) and ok(ref.get(fe))) else 'n/a', pc(r['train_ema'].get(fe + 10)),
                     dlt(r['train_ema'].get(fe + 10) - x) if (ok(x) and ok(r['train_ema'].get(fe + 10))) else 'n/a'])
    L += [md_table(['arm', 'status', 'EMA Dice at the fork', 'EMA Dice at the end of the window (%)',
                    'REF at the same epoch (%)', 'arm - REF at window end (points)',
                    'gain from the fork point (points)', 'train Dice at window end (%)', 'gap (points)'], rows), '']
    it = data.get('u6_interactions')
    if it is not None and len(it):
        L += ['## 3. Paired differences and interactions', '',
              md_table(['quantity', 'arms', 'Dice points'], [[x['quantity'], x['arms'], dpt(x['value'])]
                                                             for _, x in it.iterrows()]), '',
              'No independent replicate exists inside a 10-epoch window and no epsilon_t was estimated: '
              'delta_early, delta_middle and delta_LR-L are reported as measured. The only scales for run-to-run '
              'variation are the same-seed rerun reference of complete runs and the column "arm - REF at window '
              'end" (constant learning rate against the native decaying one), which is a sanity reference, not a '
              'noise estimate. An interaction is read from the pre-registered rule with the 0.9-point reference '
              'and is labelled accordingly.', '',
              band_note(data), '']
    # was this table printed? if not, the paragraph still belongs to section 3
    if it is None or not len(it):
        L += ['## 3. Paired differences and interactions', '',
              'The paired differences are computed when both branches of a pair have reached the end of their '
              'window.', '']
    pairs = (('T1', 'T2', 'early, LR-M'), ('T3', 'T4', 'middle, LR-M'), ('T5', 'T6', 'middle, LR-L'))
    rows = []
    for a_, b_, name in pairs:
        ra, rb = data['runs'][a_]['ema'], data['runs'][b_]['ema']
        fe = fork_epoch(data['arms'][a_])
        eps = [e for e in range(fe, fe + 11) if e in ra and e in rb]
        if eps:
            rows.append([name] + [f'{pc(ra[e])} / {pc(rb[e])} ({dpt(ra[e] - rb[e])})' for e in eps])
    if rows:
        fe0, fe1 = fork_epoch(data['arms']['T1']), fork_epoch(data['arms']['T3'])
        eps = sorted(set(range(fe0, fe0 + 11)) | set(range(fe1, fe1 + 11)))
        table = []
        for (a_, b_, name), row in zip(pairs, rows):
            ra, rb = data['runs'][a_]['ema'], data['runs'][b_]['ema']
            table.append([name] + [f'{pc(ra[e])} / {pc(rb[e])} ({dpt(ra[e] - rb[e])})' if (e in ra and e in rb) else '-'
                                   for e in eps])
        L += ['EMA Dice of the two branches at every validated epoch, natural / aligned (difference in Dice points):', '',
              md_table(['pair'] + [f'epoch {e}' for e in eps], table), '']
    L += ['## 4. Gradient diagnostics inside the windows', '']
    for a_, _, name in pairs:
        fe = fork_epoch(data['arms'][a_])
        x = grad_rows(data, [a_, dict((p[0], p[1]) for p in pairs)[a_]], fe + 1, fe + 10)
        L += [f'**{name} (epochs {fe + 1}-{fe + 10})**', '', x if x.count('\n|') > 2 else 'Not started.', '']
    for b_, name in (('T2', 'early, LR-M'), ('T4', 'middle, LR-M'), ('T6', 'middle, LR-L')):
        fe = fork_epoch(data['arms'][b_])
        s2, s1 = Z.r_stats(data['runs'][b_], fe + 1, fe + 10), Z.r_stats(data['runs']['REF'], fe + 1, fe + 10)
        if s2 and s1:
            L += [f'{name}: inside the aligned branch {b_} the natural ratio r has median {s2[0]:.2f} and mean '
                  f'{s2[1]:.2f} over its sampled steps (REF over the same epochs: median {s1[0]:.2f}, mean '
                  f'{s1[1]:.2f}); its optimizer received about {1 + s2[1]:.1f} times the plain supervised gradient '
                  f'on average. The aligned branches are G2 arms: delta mixes the loss of the U direction with this '
                  f'effective step size, exactly as G2 - REF does.', '']
    L += ['## 5. Reading', '']
    hv = hypothesis_verdicts(data, t)
    v = next((x for k, x in hv.items() if k.startswith('H5')), None)
    if v is not None:
        L += [f'**H5 training-state dependence: {v["Verdict"]}**. Evidence: {v["Supporting_evidence"]}. '
              f'Confounders: {v["Confounders"]}.', '']
    for aid in ids:
        vd, reason, impl = read_arm(data['arms'][aid], data, t)
        L.append(f'- **{aid} — {vd}.** {reason}')
    L += ['', 'Per-experiment records: `reports/experiments/v2/T1.md` … `T6.md`.', '',
          '## 6. Limitations', '', '- ' + spread_text(data),
          '- The 10-epoch windows at a constant learning rate are not the native schedule; a state effect and a '
          'window-length effect cannot be separated.',
          '- Two branches of one checkpoint drift apart through GPU non-determinism alone; there is no second '
          'natural branch to measure that drift in this group.',
          '- The aligned branches are G2 arms: in them the natural ratio r is no longer held down and the '
          'supervised gradient reaches the optimizer (1 + r) times larger (section 4), so "natural minus aligned" '
          'mixes the value of the U direction with that effective step size.',
          '- One seed, one early and one middle state; no late state (excluded by the task).', '',
          '## 7. Figures', ''] + fig_lines(plots, ['15', '16', '17', '18']) + ['']
    return '\n'.join(L)


# ---------------------------------------------------------------------------
# U7 group report (offline, validation set as a simulated unlabelled set)
# ---------------------------------------------------------------------------

ABSENT_CELLS = (('FLARE22_Tr_0070_0000', 'gallbladder'),
                ('FLARE22_Tr_0081_0000', 'left adrenal gland'), ('FLARE22_Tr_0081_0000', 'left kidney'),
                ('FLARE22_Tr_0094_0000', 'right kidney'), ('FLARE22_Tr_0094_0000', 'right adrenal gland'))
# (case, organ) cells of the validation ground truth without a single voxel, read from the label volumes
# (labeled_h5/<case>.h5) on 2026-12-10; five cells in three cases.
ABSENT_NOTE = ('pseudo-label Dice of this offline analysis = per volume the mean over the organs present in the '
               'ground truth or the prediction, averaged over the 20 volumes. The validation protocol of the '
               'training runs counts an organ absent from both as Dice 0 and is therefore lower. The validation '
               'ground truth has ' + str(len(ABSENT_CELLS)) + ' (case, organ) cells without a voxel, in three cases: '
               + '; '.join(f'{c} {o}' for c, o in ABSENT_CELLS) + '. An organ that is absent from the ground truth '
               'but predicted somewhere also scores 0.')


def protocol_col(data, q):
    """Validation-protocol EMA Dice at the epoch of each U7-Q checkpoint, read from the log
    of the run that saved the checkpoint (NaN when the epoch is not in that log)."""
    out = []
    for _, x in q.iterrows():
        run = data['runs'].get('REF') if x['run'] == 'REF' else data['hist'].get('HIST-r1')
        v = run['ema'].get(int(x['epoch'])) if run and run.get('ema') else None
        out.append(float(v) if ok(v) else float('nan'))
    return out


def share_tables(o, record=False):
    """U7-Q decomposition in per-patch shares: boundary / interior / background selected voxels
    and correct / incorrect selected voxels (tables of the U7 report and of the Q record)."""
    sh = o.get('quality_shares')
    if sh is None or not len(sh):
        return []
    L = []
    for parts, title, head in (
            (('boundary', 'interior', 'background'),
             'g_u = g_boundary + g_interior + g_background (exclusive regions; together they cover the selected voxels)',
             ['share of the selected voxels (%)', 'incorrect voxels inside the part (%)', 'share of the natural loss (%)',
              'share of the summed squared part norms, mean over patches (%)', 'median over patches (%)',
              'cos(part gradient, oracle gradient)']),
            (('correct', 'incorrect'), 'g_u = g_correct + g_incorrect',
             ['share of the natural loss (%)', 'share of the summed squared part norms, mean over patches (%)',
              'median over patches (%)', 'cos(part gradient, oracle gradient)'])):
        d = sh.sort_values('epoch')
        split = 'region' if parts[0] == 'boundary' else 'part'
        rows = []
        for _, x in d.iterrows():
            for k in parts:
                if f'e_{k}' not in d.columns:
                    continue
                base = [x['ckpt'], int(x['epoch']), k]
                if split == 'region':
                    base += [pc(x[f'vox_{k}'], 1), pc(x[f'wrong_{k}'], 2)]
                base += [pc(x[f'loss_{k}'], 1), pc(x[f'e_{k}'], 1), pc(x[f'em_{k}'], 1), pn(x[f'cos_{k}'])]
                rows.append(base)
        over = d[f'over_nat_{split}'] if f'over_nat_{split}' in d.columns else None
        L += [f'**{title}**', '',
              'Each share is formed inside one patch and then averaged over the 12 fixed validation patches '
              '(medians next to the means because the per-patch shares are skewed; the means of a split add up to '
              '100 %, the medians need not):', '',
              md_table(['checkpoint', 'epoch', 'part'] + head, rows), '']
        if over is not None and over.notna().any():
            L += ['Summed over the patches, the squared norms of the parts add up to ' + ', '.join(
                f'{x["ckpt"]} {x[f"over_nat_{split}"]:.2f}' for _, x in d.iterrows() if ok(x.get(f'over_nat_{split}')))
                  + ' times the squared norm of the natural gradient: the difference from 1 is the cross terms '
                    'between the parts, so a part\'s share is a share of the summed part norms, not of ||g_u||^2.', '']
    return L


def report_u7(data, t, plots):
    o = data['offline']
    L = ['# U7 — Offline pseudo-label quality and gradient utility (U7-Q)', '',
         '> Research Task V2 · zero training · the validation set (20 cases) is used as a simulated unlabelled set. '
         '**Isolation**: the validation ground truth is read by this offline evaluator only; it never enters a '
         'training data loader, a target, an optimizer, a controller, a projection, a weight, a checkpoint selection '
         'or a hyper-parameter. The models are frozen copies.', '']
    if 'quality_checkpoints' not in o:
        return '\n'.join(L + ['Status: **pending** — the offline quality analysis has not produced output yet.'])
    q = o['quality_checkpoints'].sort_values(['run', 'epoch']).reset_index(drop=True)
    q['_protocol'] = protocol_col(data, q)
    L += [f'Status: **available** ({len(q)} checkpoints, generated {time.strftime("%Y-%m-%d %H:%M %Z")} from '
          '`results/u_gain_mechanisms_v2/offline/`).', '',
          'Checkpoints: ' + ', '.join(f'{x["ckpt"]} (epoch {int(x["epoch"])}, run {x["run"]})' for _, x in q.iterrows()) + '. '
          'The four REF checkpoints were saved by the reference run of this study; the two HIST checkpoints by the '
          'earlier lambda_u = 1.0 run of the same seed and are a second trajectory, not points of the reference.', '',
          '## 1. Pseudo-label quality over training (whole volumes, EMA teacher, the validation forward)', '',
          'Metric note: ' + ABSENT_NOTE[0].upper() + ABSENT_NOTE[1:], '']
    cols = [('ckpt', 'checkpoint'), ('epoch', 'epoch'), ('dice_teacher', 'Dice (organs present)'),
            ('_protocol', 'validation protocol Dice of the training log (absent organ = 0)'),
            ('accuracy', 'voxel accuracy'), ('fg_error', 'foreground error'), ('sel_rate', 'selected fraction'),
            ('sel_rate_fg', 'selected fraction of pseudo-foreground'), ('sel_precision', 'precision of the selected mask'),
            ('conf_mean', 'mean confidence'), ('conf_wrong', 'mean confidence on wrong voxels'),
            ('conf_right', 'mean confidence on right voxels'), ('bnd_error', 'error at organ boundaries'),
            ('int_error', 'error in organ interiors'), ('fp_near_boundary', 'fraction of false positives near a boundary'),
            ('fn_to_background', 'false negatives to background (voxels)'), ('fn_wrong_organ', 'false negatives to another organ (voxels)'),
            ('ece_all', 'ECE all'), ('ece_pfg', 'ECE pseudo-foreground'), ('ece_bnd', 'ECE boundary'), ('ece_int', 'ECE interior'),
            ('flip_rate', 'pseudo-label flips since the previous checkpoint'), ('flip_rate_sel', 'flips inside the selected mask')]
    L += [md_table([n for _, n in cols],
                   [[x[c] if c == 'ckpt' else (int(x[c]) if c in ('epoch', 'fn_to_background', 'fn_wrong_organ')
                                            else pn(x[c], 4)) for c, _ in cols]
                    for _, x in q.iterrows()]), '',
          'The protocol column is the EMA validation Dice the training run logged at that epoch; it is listed to '
          'scale the offline Dice, not as a new result (the primary metric of every training arm is the logged '
          'protocol value at epoch 74).', '',
          '## 2. Confidence versus correctness (10 equal-width bins, all voxels)', '']
    rb = o.get('quality_reliability')
    if rb is not None and len(rb):
        L += [md_table(['checkpoint', 'bin', 'voxels', 'mean confidence', 'accuracy', 'fraction of pseudo-foreground'],
                       [[x['ckpt'], int(x['bin']), f'{int(x["n"])}', pn(x['conf'], 3), pn(x['acc'], 4), pn(x['pfg_frac_of_bin'], 3)]
                        for _, x in rb.iterrows()]), '']
    lad, pr, cr, cm, pcl = (o.get(k) for k in ('quality_grad_ladder', 'quality_grad_parts', 'quality_grad_crops',
                                               'quality_grad_class_mass', 'quality_per_class'))
    L += ['## 3. Natural pseudo-label gradient versus the true-label (oracle) gradient', '',
          'On fixed validation patches (same image, model, confidence mask and reduction; only the target changes): '
          'the U gradient of each target against the gradient of the true labels.', '']
    if lad is not None and len(lad):
        m = lad.groupby(['ckpt', 'epoch', 'target']).agg(
            n=('cos_oracle', 'size'), target_acc=('target_acc', 'mean'), target_dice=('target_dice', 'mean'),
            norm=('norm', 'mean'), cos=('cos_oracle', 'mean'), cos_min=('cos_oracle', 'min'),
            cos_max=('cos_oracle', 'max'), ratio=('norm_ratio_oracle', 'mean')).reset_index()
        L += [md_table(['checkpoint', 'epoch', 'target', 'patches', 'target accuracy on selected voxels',
                        'target Dice', 'U gradient norm', 'cos(U gradient, oracle gradient) mean', 'min', 'max',
                        'norm ratio to oracle'],
                       [[x['ckpt'], int(x['epoch']), x['target'], int(x['n']), pn(x['target_acc'], 4),
                         pn(x['target_dice'], 4), pn(x['norm'], 5), pn(x['cos']), pn(x['cos_min']), pn(x['cos_max']),
                         pn(x['ratio'], 3)] for _, x in m.sort_values(['epoch', 'target']).iterrows()]), '']
    if cr is not None and len(cr):
        m = cr.groupby(['ckpt', 'epoch']).agg(
            precision=('sel_precision', 'mean'), dice=('dice_pseudo', 'mean'),
            err_energy=('incorrect_energy_share', 'median'), r_err=('r_error', 'median'),
            cos_c=('cos_correct_oracle', 'mean'), cos_i=('cos_incorrect_oracle', 'mean'),
            share_i=('incorrect_share_of_oracle_dot', 'median'), nat_or=('nat_vs_oracle_cos', 'mean')).reset_index()
        L += ['Correct versus incorrect selected voxels (mean over patches; medians where the quantity is heavy-tailed): '
              'r_error = ||gradient of the incorrect voxels|| / ||gradient of the correct voxels||; energy share = '
              '||g_incorrect||^2 / (||g_correct||^2 + ||g_incorrect||^2); share of alignment = <g_incorrect, g_oracle> '
              '/ <g_natural, g_oracle>.', '',
              md_table(['checkpoint', 'epoch', 'precision of the selected mask', 'pseudo-label Dice',
                        'median share of squared gradient norm from incorrect voxels', 'median r_error',
                        'cos(g_correct, g_oracle)', 'cos(g_incorrect, g_oracle)',
                        'median share of the oracle alignment from incorrect voxels', 'cos(g_natural, g_oracle)'],
                       [[x['ckpt'], int(x['epoch']), pn(x['precision'], 4), pn(x['dice'], 4), pn(x['err_energy'], 3),
                         pn(x['r_err'], 2), pn(x['cos_c']), pn(x['cos_i']), pn(x['share_i'], 3), pn(x['nat_or'])]
                        for _, x in m.iterrows()]), '']
    L += ['## 4. Boundary versus interior gradient contribution', ''] + share_tables(o) + ['']
    if pr is not None and len(pr):
        if o.get('quality_shares') is None:
            L += ['Per-patch shares not available; raw means per patch:', '']
            agg = pr.groupby(['ckpt', 'epoch', 'part']).agg(
                n_selected=('n_selected', 'mean'), frac_of_selected=('frac_of_selected', 'mean'),
                frac_correct=('frac_correct', 'mean'), loss=('loss', 'mean'), norm=('norm', 'mean'),
                sqnorm_ratio_nat=('sqnorm_ratio_nat', 'mean'), cos_oracle=('cos_oracle', 'mean')).reset_index()
            for parts, title in ((('boundary', 'interior', 'background'),
                                  'g_u = g_boundary + g_interior + g_background (exclusive regions, common denominator)'),
                                 (('correct', 'incorrect'),
                                  'g_u = g_correct + g_incorrect (common denominator)')):
                rows_ = agg[agg['part'].isin(parts)]

                if len(rows_):
                    L += [f'**{title}**', '',
                          md_table(['checkpoint', 'epoch', 'part', 'share of the selected voxels', 'correct voxels in the part',
                                    'loss of the part (common denominator)', 'gradient norm (mean over patches)',
                                    'squared-norm ratio to the natural gradient', 'cos(part gradient, oracle gradient)'],
                                   [[x['ckpt'], int(x['epoch']), x['part'], pc(x['frac_of_selected'], 1), pc(x['frac_correct'], 2),
                                     pn(x['loss'], 5), pn(x['norm'], 5), pn(x['sqnorm_ratio_nat'], 3), pn(x['cos_oracle'])]
                                    for _, x in rows_.sort_values(['epoch', 'part']).iterrows()]), '']
        if cr is not None and len(cr):
            m = cr.assign(**{'cos(c,i)': cr.get('cos_correct_incorrect'), 'cos(b,i)': cr.get('cos_boundary_interior'),
                             'cos(b,bg)': cr.get('cos_boundary_background'), 'cos(i,bg)': cr.get('cos_interior_background')}
                          ).groupby(['ckpt', 'epoch'])[['cos(c,i)', 'cos(b,i)', 'cos(b,bg)', 'cos(i,bg)']].mean().reset_index()
            if m.notna().any().any():
                L += ['Cosines between the part gradients (mean over patches):', '',
                      md_table(['checkpoint', 'epoch', 'cos(g_correct, g_incorrect)', 'cos(g_boundary, g_interior)',
                                'cos(g_boundary, g_background)', 'cos(g_interior, g_background)'],
                               [[x['ckpt'], int(x['epoch'])] + [pn(x[c]) for c in ('cos(c,i)', 'cos(b,i)', 'cos(b,bg)', 'cos(i,bg)')]
                                for _, x in m.iterrows()]), '']
    L += ['## 5. Reading', ''] + u7_reading(o, data) + ['']
    if cm is not None and len(cm):
        L += ['## 6. Per-organ diagnostics', '',
              'Where the natural U loss mass comes from (selected cross-entropy by true organ, correct / incorrect '
              f'selected voxels; summed over the 12 fixed patches of all {cm["ckpt"].nunique()} checkpoints, so it '
              'is a description of the patch set, not of one state):', '']
        g = cm[cm['class_id'] > 0].groupby('organ')[['ce_correct', 'ce_incorrect']].sum()
        tot = g.sum(1)
        share = tot / tot.sum()
        L += ['Summed cross-entropy of the selected voxels by true organ (raw sums over patches of equal size; '
              'the split into correct / incorrect selected voxels):', '',
              md_table(['organ', 'from correct selected voxels', 'from incorrect selected voxels',
                        'share of the total loss mass (%)', 'incorrect share of the organ\'s loss mass (%)'],
                       [[i, f'{g.loc[i, "ce_correct"]:.1f}', f'{g.loc[i, "ce_incorrect"]:.1f}', f'{100 * share[i]:.1f}',
                         f'{100 * g.loc[i, "ce_incorrect"] / tot[i]:.1f}'] for i in g.index]), '']
    if pcl is not None and len(pcl):
        last_ck = pcl.sort_values('epoch')['ckpt'].iloc[-1]
        last = pcl[pcl['ckpt'] == last_ck]
        last = last[last['class_id'] > 0]
        qc_ = o['quality_checkpoints']
        nvol = int(qc_['n_cases'].iloc[0]) if 'n_cases' in qc_ else None
        L += ['Per-organ pseudo-label quality (' + str(last_ck) + '; counts summed over the '
              + (f'{nvol} volumes' if nvol else 'validation volumes') + ', so Dice, precision and recall are pooled):', '',
              md_table(['organ', 'Dice (pooled)', 'precision (pooled)', 'recall (pooled)', 'mean confidence',
                        'boundary error', 'interior error'],
                       [[x['organ'], pn(x['dice'], 4), pn(x['precision'], 4), pn(x['recall'], 4), pn(x['conf'], 4),
                         pn(x['bnd_error'], 4), pn(x['int_error'], 4)] for _, x in last.iterrows()]), '']
    fq = o.get('final_quality')
    if fq is not None and len(fq):
        L += ['## 7. Final-checkpoint quality of every training arm (whole validation set, EMA model)', '',
              md_table(['arm', 'epoch', 'status', 'protocol Dice', 'foreground precision', 'foreground recall',
                        'HD95 (mm, pooled 95th percentile, mean over classes)', 'classes'],
                       [[x['arm'], int(x['epoch']), x['status'], pn(x['mdice_protocol'], 4), pn(x['fg_precision'], 4),
                         pn(x['fg_recall'], 4), pn(x['hd95_mean_mm'], 2), int(x['hd95_classes'])] for _, x in fq.iterrows()]),
              '', 'mdice_protocol is recomputed by the offline inference path with the protocol\'s rule (organ absent '
              'from ground truth and prediction = 0); for a completed arm it must agree with the logged validation '
              'value of its run. Precision and recall are pooled over the foreground voxels of the 20 volumes.', '']
        fc = o.get('final_cases')
        if fc is not None and len(fc):
            L += ['Trace of the protocol mean to the cases (per-case mean over the 13 organs of the per-organ Dice; '
                  'a cell without a voxel in the ground truth scores 0 by the protocol):', '']
            for aid, d in fc.groupby('arm', sort=False):
                dd = d.assign(d0=pd.to_numeric(d['dice'], errors='coerce').fillna(0.0))
                per_case = dd.groupby('case')['d0'].mean()
                nogt = d[pd.to_numeric(d['ground_truth_voxels'], errors='coerce') == 0]
                both = nogt[nogt['counted_as_zero_by_protocol'] == True]        # noqa: E712
                r_ = fq[fq['arm'] == aid]
                logged = data['runs'].get(aid)
                lg = logged['ema'].get(74) if logged and logged.get('ema') else None
                cells = '; '.join(f'{x["case"]} {x["organ"]}' for _, x in nogt.iterrows())
                L.append(f'- {aid}: mean over the 20 cases of the per-case mean {per_case.mean():.6f} '
                         f'(protocol column {pn(r_["mdice_protocol"].iloc[0], 6) if len(r_) else "n/a"}; logged '
                         f'validation value of the run at epoch 74 {pn(lg, 6) if ok(lg) else "not available"}); '
                         f'{int(nogt.shape[0])} of {int(d.shape[0])} (case, organ) cells have no voxel in the ground '
                         f'truth: ' + cells + f'. Of these, {int(both.shape[0])} ' + ('is' if int(both.shape[0]) == 1 else 'are') + ' also absent from the '
                         'prediction' + (' (' + '; '.join(f'{x["case"]} {x["organ"]}' for _, x in both.iterrows()) + ')'
                                         if len(both) else '') + '; every one of them scores 0 by the protocol.')
            L.append('')
    else:
        L += ['## 7. Final-checkpoint quality of every training arm (whole validation set, EMA model)', '',
              'Status: **pending** - the offline final-quality evaluation has not written its output yet.', '']
    L += ['Per-experiment record: `reports/experiments/v2/Q.md`; per-class detail in the workbook '
          '(`U7_Quality`, `Per_Class`).', '',
          '## 8. Limitations', '', '- ' + spread_text(data),
          '- 12 fixed validation patches for the gradient ladder: the between-patch spread is large; medians are '
          'reported next to means. The shares of a decomposition are shares of the summed squared part norms: the '
          'parts have cross terms, so they are not shares of ||g_u||^2.',
          '- The gradient ladder has no strong augmentation: the student sees the same clean image as the teacher, '
          'so its absolute cosines are not those of the training-time strong-view gradients; the ladder isolates '
          'how the TARGET changes the direction when the input is fixed.',
          '- ' + ABSENT_NOTE,
          '- The oracle gradient is a diagnostic: no algorithm in this study may use it.',
          '- HD95 = pooled 95th percentile of the surface distances per class (as `utils.val.compute_hd95` gives it); '
          'surface Dice is not available in this repository and is therefore not reported.', '',
          '## 9. Figures', ''] + fig_lines(plots, ['19', '20', '21', '22', '23', '24', '25']) + ['']
    return '\n'.join(L)


def u7_reading(o, data=None):
    out = []
    q, lad, cr, pr = o['quality_checkpoints'], o.get('quality_grad_ladder'), o.get('quality_grad_crops'), o.get('quality_grad_parts')
    for _, x in q.sort_values('epoch').iterrows():
        run = data['runs'].get('REF') if x['run'] == 'REF' else data['hist'].get('HIST-r1')
        pv = run['ema'].get(int(x['epoch'])) if run and run.get('ema') else None
        s = (f'- **{x["ckpt"]} (epoch {int(x["epoch"])}, run {x["run"]})**: pseudo-label Dice {pn(x["dice_teacher"], 4)} '
             f'over the organs present'
             + (f' (validation protocol value of the training log at this epoch: {pn(pv, 4)})' if ok(pv) else '')
             + f'; precision of the selected mask {pn(x["sel_precision"], 4)}; error at organ boundaries '
               f'{pn(x["bnd_error"], 4)} versus {pn(x["int_error"], 4)} in organ interiors')
        if ok(x.get('ece_bnd')):
            s += f'; ECE {pn(x["ece_all"], 4)} overall, {pn(x["ece_pfg"], 4)} on pseudo-foreground, {pn(x["ece_bnd"], 4)} at boundaries'
        if ok(x.get('conf_wrong')):
            s += f'; mean confidence {pn(x["conf_right"], 4)} on correct and {pn(x["conf_wrong"], 4)} on wrong voxels'
        out.append(s + '.')
    if lad is not None and len(lad):
        ep = lad.groupby('ckpt')['epoch'].max()            # checkpoint -> epoch, for a chronological order

        def by_time(series):
            return series.reindex(sorted(series.index, key=lambda k: (float(ep.get(k, 1e9)), k)))
        n = by_time(lad[lad['target'] == 'natural'].groupby('ckpt')['cos_oracle'].mean())
        out.append('- Alignment of the natural pseudo-label gradient with the true-label gradient on the fixed '
                   'patches: ' + ', '.join(f'{k} {v:.3f}' for k, v in n.items()) + '.')
        for tgt in ('half_fixed', 'corrupt_shift', 'corrupt_permute'):
            m = by_time(lad[lad['target'] == tgt].groupby('ckpt')['cos_oracle'].mean())
            if len(m):
                out.append(f'- Target `{tgt}`: cos with the oracle gradient ' + ', '.join(f'{k} {v:.3f}' for k, v in m.items()) + '.')
    if cr is not None and len(cr):
        m = cr.assign(ep=cr['epoch'].astype(int)).groupby(['ckpt', 'ep']).agg(
            p=('sel_precision', 'mean'), e=('incorrect_energy_share', 'median'),
                                   r=('r_error', 'median'), share=('incorrect_share_of_oracle_dot', 'median'),
                                   ci=('cos_correct_incorrect', 'mean'), io=('cos_incorrect_oracle', 'mean'),
                                   co=('cos_correct_oracle', 'mean')).reset_index().sort_values('ep')
        out.append('- Incorrect selected voxels: ' + '; '.join(
            f'{x["ckpt"]}: {100 * (1 - x["p"]):.2f} % of the selected voxels carry a median {100 * x["e"]:.1f} % of the '
            f'squared gradient norm (r_error median {x["r"]:.2f}); cos with the oracle gradient {x["co"]:.3f} for the '
            f'correct part and {x["io"]:.3f} for the incorrect part, which shifts the natural alignment by a median '
            f'{100 * x["share"]:+.0f} %; cos(g_correct, g_incorrect) {x["ci"]:.3f}' for _, x in m.iterrows()) + '.')
    sh = o.get('quality_shares')
    if sh is not None and len(sh):
        for _, x in sh.sort_values('epoch').iterrows():
            if 'e_boundary' not in sh.columns:
                continue
            out.append(
                f'- {x["ckpt"]} (epoch {int(x["epoch"])}): boundary, interior and background selected voxels are '
                f'{100 * x["vox_boundary"]:.1f} %, {100 * x["vox_interior"]:.1f} % and {100 * x["vox_background"]:.1f} % of '
                f'the selected voxels and carry {100 * x["loss_boundary"]:.1f} %, {100 * x["loss_interior"]:.1f} % and '
                f'{100 * x["loss_background"]:.1f} % of the natural loss; their share of the summed squared part norms '
                f'(mean over the 12 patches) is {100 * x["e_boundary"]:.1f} %, {100 * x["e_interior"]:.1f} % and '
                f'{100 * x["e_background"]:.1f} % (median {100 * x["em_boundary"]:.1f} %, {100 * x["em_interior"]:.1f} %, '
                f'{100 * x["em_background"]:.1f} %); cos with the oracle gradient {x["cos_boundary"]:.3f}, '
                f'{x["cos_interior"]:.3f} and {x["cos_background"]:.3f}; incorrect pseudo-labels inside each part '
                f'{100 * x["wrong_boundary"]:.1f} %, {100 * x["wrong_interior"]:.1f} % and {100 * x["wrong_background"]:.1f} %.')
        if 'e_correct' in sh.columns:
            out.append('- Correct versus incorrect selected voxels (share of the summed squared part norms, mean over '
                       'the 12 patches): ' + '; '.join(
                           f'{x["ckpt"]}: incorrect {100 * x["e_incorrect"]:.1f} % (median {100 * x["em_incorrect"]:.1f} %), '
                           f'cos with the oracle gradient {x["cos_correct"]:.3f} for the correct and '
                           f'{x["cos_incorrect"]:.3f} for the incorrect part' for _, x in sh.sort_values('epoch').iterrows())
                       + '.')
    return out


# ---------------------------------------------------------------------------
# integrated final report
# ---------------------------------------------------------------------------

def hv(data, t, prefix):
    row = next((x for k, x in hypothesis_verdicts(data, t).items() if k.startswith(prefix)), None)
    return row


def vs(data, t, prefix, default='Blocked'):
    row = hv(data, t, prefix)
    return row['Verdict'] if row is not None else default


def cmp_row(t, name):
    c = t['Comparisons']
    d = c[c['comparison'] == name]
    return d.iloc[0] if len(d) else None


def cmp_text(t, name):
    x = cmp_row(t, name)
    return dpt(x['delta_dice']) + ' Dice points' if x is not None and ok(x['delta_dice']) else 'not available (arm not completed)'


def arms_status(data):
    return md_table(['arm', 'status', f'final EMA Dice (%)', 'delta vs REF (points)'],
                    [[aid, status_text(data['arms'][aid], data['runs'][aid]),
                      pc(Z.final_values(data['arms'][aid], data['runs'][aid])['final_ema']),
                      dpt(Z.final_values(data['arms'][aid], data['runs'][aid])['final_ema']
                          - data['runs']['REF']['ema'][Z.end_epoch(data['arms'][aid])])
                      if (ok(Z.final_values(data['arms'][aid], data['runs'][aid])['final_ema'])
                          and ok(data['runs']['REF']['ema'].get(Z.end_epoch(data['arms'][aid])))) else 'n/a']
                     for aid in Z.TRAIN_IDS])


def final_report(data, t, plots):
    ref = data['runs']['REF']
    refv = Z.final_values(data['arms']['REF'], ref)
    done = [a for a in Z.TRAIN_IDS if data['runs'][a]['state'] == 'done']
    L = ['# Research Task V2 — final report: how unlabeled data improves learning (gradient dynamics)', '',
         '> Setting (fixed by the task): FLARE10 with 10 labelled / 40 unlabelled / 20 validation cases, '
         'unet_3D_wtcls, FixMatch + EMA teacher, **lambda_u = 1.0 in every training arm**, **single seed 2026**, '
         '75 epochs, primary metric = final EMA validation Dice at epoch 74 (validation every 2 epochs).', '>',
         '> Status at generation (' + time.strftime('%Y-%m-%d %H:%M %Z') + '): **' + str(len(done)) + ' of ' +
         str(len(Z.TRAIN_IDS)) + ' training runs completed.** An experiment that is not finished is reported as '
         'running / pending and contributes no result.', '>',
         '> Scope statement: all verdicts below are mechanism results for this FLARE10 setting, backbone, seed and '
         'lambda_u = 1.0. They are not universal claims about semi-supervised learning.', '',
         '## Experiment status', '', arms_status(data), '',
         'Offline diagnostics: probe ' + ('available' if 'probe_summary' in data['offline'] else 'pending') +
         ', U7-Q ' + ('available' if 'quality_checkpoints' in data['offline'] else 'pending') +
         ', final-arm quality ' + ('available' if 'final_quality' in data['offline'] else 'pending') +
         ', representation ' + ('available' if 'representation' in data['offline'] else 'pending') + '.', '']

    # ---- 1
    L += ['## 1. What has already been established?', '']
    h = t['Historical_Reference']
    if len(h):
        rows = [[str(x['lambda_u']), str(x['n_runs']), str(x['n_seeds']), pc(x['final_ema_mean']),
                 pc(x['final_ema_seed2026']), str(x['source'])[:150]] for _, x in h.iterrows()]
        L += ['Historical background (U-gain study, multi-seed, not re-run here; table of the task document '
              'quoted for reference):', '', md_table(['lambda_u', 'runs', 'seeds', 'final EMA Dice, mean (%)',
                                                      'seed 2026 (%)', 'source'], rows), '']
    L += ['The reference of this study (REF): final EMA Dice ' + pc(refv['final_ema']) +
          ' (epoch 74), best ' + pc(refv.get('best_ema')) + ' at epoch ' + str(refv.get('best_ema_epoch')) +
          ', train Dice ' + pc(refv.get('train_ema')) + ', gap ' + dlt(refv.get('gap')) + ' points.', '',
          band_note(data), '']
    # ---- 2
    L += ['## 2. What does unlabeled data contribute?', '',
          'Measured geometry of the natural U gradient along the reference trajectory (sampled steps):', '']
    rows = []
    for ph, lo, hi in Z.PHASES:
        en = energy_split(ref, lo, hi)
        g = Z.phase_cols(ref['grad_epoch'], ['grad_norm_l', 'grad_norm_u', 'grad_share_u', 'grad_cos_lu'], lo, hi)
        lay = layer_phase(ref, lo, hi)
        if en:
            rows.append([ph, f'{pn(en["r_median"])} ({pn(en["r_p10"])} - {pn(en["r_p90"])})', pn(en['cos_mean']),
                         f'{pc(en["pos"], 1)} / {pc(en["neg"], 1)} / {pc(en["perp"], 1)}', pn(en['e_perp']),
                         pc(en['conflict'], 1),
                         ' / '.join(pc(lay['block_' + b]['share'], 1) for b in ('encoder', 'bottleneck', 'decoder', 'head'))])
    L += [md_table(['phase', 'r = ||g_u|| / ||g_s||, median (10 %-90 %)', 'mean cos(g_s, g_u)',
                    'U energy: parallel+ / parallel- / orthogonal (%)', 'E_perp', 'conflict frequency (%)',
                    'U energy by block: encoder / bottleneck / decoder / head (%)'], rows) if rows else 'No data.', '']
    ps = data['offline'].get('probe_summary')
    if ps is not None and len(ps):
        d = ps[ps['candidate'] == 'G1']
        L += ['Same-state alignment with the diagnostic validation gradient (offline probe, fixed batches):', '',
              md_table(['checkpoint', 'cos(g_s, g_v)', 'cos(g_u, g_v)', 'cos(g_perp, g_v)',
                        'cos(g_par, g_v), the signed component along g_s'],
                       [[f'{x["ckpt"]} (epoch {int(x["epoch"])})' + ('' if not str(x['ckpt']).startswith('hist')
                                                               else ', historical run of the same seed'),
                         pn(x['cos_s_v']), pn(x['cos_u_v']), pn(x['cos_perp_v']),
                         pn(x['cos_par_pos_v'] if x['cos_su'] >= 0 else x['cos_par_neg_v'])]
                        for _, x in d.sort_values('epoch').iterrows()]), '']
    sg = data['offline'].get('probe_signs')
    if sg is not None and len(sg):
        L += ['Batches (of 10) in which each gradient is aligned with g_v (cos > 0):', '',
              md_table(['checkpoint', 'epoch'] + [c[0] for c in Z.SIGN_COLS],
                       [[x['ckpt'], int(x['epoch'])] + [x[c[0]] for c in Z.SIGN_COLS] for _, x in sg.iterrows()])]
        L += sign_totals(data) or []
        L += ['']
    else:
        L += ['']
    # ---- 3
    g2 = cmp_text(t, 'G2 vs REF')
    L += ['## 3. Is supervised amplification sufficient?', '',
          f'- Training: G2 (same magnitude as the natural U gradient, direction of the supervised gradient) minus '
          f'REF = {g2}. Verdict: **{vs(data, t, "H2")}**.',
          '- Reading rule (fixed before training): a G2 within the same-seed rerun reference of REF would mean the '
          'own direction of the U gradient is not needed for the final Dice in this run; a G2 below REF means it '
          'is. G2 is below REF. Part of the loss is a magnitude effect of the rule: its natural U / S ratio grows '
          'to a median of ' + r_medians(data)[0] + ' over the sampled steps of the run (REF ' + r_medians(data)[1] +
          '), so the optimiser receives a several-fold supervised gradient and AdamW does not absorb the scale '
          '(U5 report sections 5 and 7).', (confounder_line(data, 'H2 supervised amplification') or '')]
    L += [x for x in same_state_lines(data, ('G0', 'G2tn'), 'G0 = no U gradient, G2tn = supervised direction at '
                                               'the natural total norm (both share the alignment of the supervised '
                                               'gradient alone)')] + adam_lines(data, ('s', 'G2')) + ['', prog_note(data, 'G2'), '']
    # ---- 4
    L += ['## 4. Are complementary directions useful?', '',
          f'- Training: G3 (natural orthogonal component, norm kept) minus REF = {cmp_text(t, "G3 vs REF")}; '
          f'G4 (random orthogonal, same per-tensor scale) minus REF = {cmp_text(t, "G4 vs REF")}; '
          f'G4 minus G3 = {cmp_text(t, "G4 vs G3 (random vs natural orthogonal)")}. Verdict: **{vs(data, t, "H3")}**.',
          '- Same state: per-part agreement in section 9; representation geometry of the final checkpoints in the '
          'U5 report (section 9).', (confounder_line(data, 'H3 complementary gradient') or '')]
    L += [x for x in same_state_lines(data, ('G3', 'G4'), 'G3 = natural orthogonal component, G4 = random '
                                               'orthogonal direction of the same scale')] + adam_lines(data, ('G3', 'G4')) \
        + ['', prog_note(data, 'G3'), prog_note(data, 'G4'), '']
    # ---- 5
    ge = ref['grad_epoch']
    L += ['## 5. Is gradient conflict necessarily harmful?', '',
          f'- Training: G5 (negative-parallel component removed on conflicting steps, norm not restored) minus REF = '
          f'{cmp_text(t, "G5 vs REF")}. Verdict: **{vs(data, t, "H4")}**.',
          f'- Conflict frequency of the natural run: {pc(Z.phase_mean(ge, "grad_conflict", 0, 74), 1)} % of the sampled '
          'steps over training.',
          '- Same state: G5 against the natural gradient; train-validation gap of G5 against REF in the U5 '
          'report (workbook `Training_Curves`).', (confounder_line(data, 'H4 gradient conflict / implicit regularisation') or '')]
    L += [x for x in same_state_lines(data, ('G5', 'G5nr'), 'G5 = conflicting component removed, G5nr = the same '
                                               'with the U norm restored')] + adam_lines(data, ('G5',)) + ['', prog_note(data, 'G5'), '']
    # ---- 6
    sp6 = Z.g6_spike_text(data)
    sp6 = ('- Collapse caused by the rule: ' + (sp6[4].upper() + sp6[5:] if sp6.startswith('G6: ') else sp6)) if sp6 else None
    L += [x for x in [
          '## 6. Is gradient magnitude regulation necessary?', '',
          f'- Training: G6 (fixed ratio r_ref = 0.5057, direction kept) minus REF = {cmp_text(t, "G6 vs REF")}. '
          f'Verdict: **{vs(data, t, "Magnitude")}**.',
          '- The natural r varies strongly between steps (10 %-90 % range in the table of section 2); G6 removes '
          'this variation. Its effective scaling lambda_eff and update norms are in the U5 report.',
          sp6,
          ('- Before the collapse: ' + Z.g6_lag_text(data)) if Z.g6_lag_text(data) else None,
          '- Label: read against REF alone the band rule gives "Supported in current setting"; the verdict departs '
          'from it because the arm lies more than one point below both earlier natural runs of the seed and the '
          'rule caused the collapse (post-hoc, registry change log 2026-12-10 05:00).',
          confounder_line(data, 'Magnitude regulation (G6)')] if x is not None]
    L += [x for x in same_state_lines(data, ('G6',), 'G6 = natural direction at the fixed ratio r_ref')] \
        + adam_lines(data, ('G6',)) + ['', prog_note(data, 'G6'), '']
    # ---- 7
    it = data.get('u6_interactions')
    L += ['## 7. How does the learning state matter?', '',
          f'Verdict H5: **{vs(data, t, "H5")}**.', '']
    if it is not None and len(it):
        L += [md_table(['quantity', 'arms', 'Dice points'], [[x['quantity'], x['arms'], dpt(x['value'])]
                                                             for _, x in it.iterrows()]), '']
    qc = data['offline'].get('quality_checkpoints')
    if qc is not None and len(qc):
        d = qc[qc['run'] == 'REF'].sort_values('epoch')
        if len(d):
            L += ['Pseudo-label quality along the reference trajectory (U7-Q; offline Dice = mean over the organs '
                  'present, protocol Dice = the training log at the same epoch): ' + '; '.join(
                      f'epoch {int(x["epoch"])}: Dice {pn(x["dice_teacher"], 3)} (protocol {pn(protocol_col(data, x.to_frame().T)[0], 3)}), '
                      f'mask precision {pn(x["sel_precision"], 3)}' for _, x in d.iterrows()) + '.', '']
    # ---- 8
    L += ['## 8. Is confidence a good proxy for semantic gradient utility?', '']
    L += u7_reading(data['offline'], data) if 'quality_checkpoints' in data['offline'] else ['U7-Q pending.']
    L += ['']
    # ---- 9
    L += ['## 9. Where does unlabeled learning take place?', '']
    lay = layer_phase(ref, 0, 74)
    if lay:
        L += [md_table(['part', 'share of ||g_u||^2 (%)', 'cos(g_s,k, g_u,k)', 'r_k'],
                       [[p, pc(lay[p]['share'], 1), pn(lay[p].get('cos')), pn(lay[p].get('ratio'))] for p in PARTS]), '']
    lc = data['offline'].get('probe_layer_cos')
    void = Z.void_checkpoints(data['offline'].get('probe_steps'))
    if lc is not None and len(lc):
        pl = data['offline'].get('probe_layerwise_summary')
        rows = []
        for ck in ('early', 'hist20', 'middle', 'late', 'hist60'):
            d = lc[lc['ckpt'] == ck].set_index('part')
            if not len(d):
                continue
            upd = pl[(pl['ckpt'] == ck) & (pl['candidate'] == 'G1')].set_index('group') \
                if pl is not None and len(pl) else None
            for g in PARTS:
                if g in d.index:
                    rows.append([ck, g, pn(d.loc[g, 'cos_s_v']), pn(d.loc[g, 'cos_u_v']), pn(d.loc[g, 'cos_perp_v']),
                                 pc(d.loc[g, 'share_u2'], 1), pc(d.loc[g, 'share_v2'], 1),
                                 pn(upd.loc[g, 'upd_norm_k'], 4) if (upd is not None and g in upd.index
                                                                     and ck not in void) else 'n/a'])
    gr = data['offline'].get('adam_scale_groups')
    sm = data['offline'].get('adam_scale_summary')
    if gr is not None and len(gr) and sm is not None and len(sm):
        sh = gr.groupby(['group', 'ckpt'])['share_change_u2'].mean().unstack()
        order = [g for g in PARTS if g in sh.index]
        ck_order9 = [c for c in sm.sort_values('epoch')['ckpt'] if c in sh.columns]
        L += ['The raw gradient norms say where the U gradient is large, not where it moves the parameters. After '
              'the per-parameter normalisation of AdamW (one step at the reference state, same fixed batches):',
              '',
              md_table(['part', 'share of ||g_u||^2, mean over training (%)'] + [
                  f'share of the step the U term adds, {c} (%)' for c in ck_order9],
                  [[g, pc(lay[g]['share'], 1) if lay and g in lay else 'n/a'] + [pc(sh.loc[g, c], 1) for c in ck_order9]
                   for g in order]),
              '', 'The output head holds most of the raw gradient energy but almost none of the step the U term adds; '
              'that step lies in the fourth decoder stage and the bottleneck (U5 report section 7.3).', '']
        if rows:
            L += ['Per-part agreement with the diagnostic validation gradient (natural gradient; cosine per batch '
                  'between the part of the gradient and the part of g_v, averaged over the 10 fixed batches), the '
                      'part\'s share of ||g_u||^2 and of ||g_v||^2, and the norm of the part after one virtual step '
                      '(U5 report section 8):', '',
                      md_table(['checkpoint', 'part', 'cos(g_s,k, g_v,k)', 'cos(g_u,k, g_v,k)', 'cos(g_perp,k, g_v,k)',
                                'share of ||g_u||^2 (%)', 'share of ||g_v||^2 (%)', '||dtheta,k||'], rows), '']
    u = update_phase(ref, 0, 74)
    if u:
        L += ['Actual update by block in the reference (epochs with update diagnostics): ' + ', '.join(
            f'{b} {pn(u.get(f"upd_norm_{b}"), 4)}' for b in ('encoder', 'bottleneck', 'decoder', 'head')) + '.', '']
    # ---- 10
    L += ['## 10. A unified mechanistic explanation', ''] + unified_explanation(data, t) + [''] \
        + synthesis_block(data, '10')
    # ---- 11
    hist = [Z.final_values(data['arms']['REF'], x)['final_ema'] for x in data['hist'].values()]
    hist = [x for x in hist + [refv['final_ema']] if ok(x)]
    spread = (f' The lambda_u = 1.0 runs of seed 2026 that are finished ({len(hist)}: ' + ', '.join(pc(x) for x in hist)
              + f') span {100 * (max(hist) - min(hist)):.2f} Dice points.') if len(hist) >= 2 else ''
    L += ['## 11. Remaining uncertainty', '',
          '- ' + spread_text(data) + spread,
          '- The arms are compared at their own states after the trajectories have diverged; the same-state evidence '
          'is the offline probe with a few fixed batches.',
          '- Gradient statistics are sampled and strongly step-to-step variable; phase means are tendencies.',
          '- The validation gradient g_v is a diagnostic on fixed crops, not a measure of true generalisation.',
          fig1_note(),
          '- U6-T windows are short, at constant learning rates, and have no replicate branch.',
          '- The reference run was interrupted at epoch 47 and resumed from its own end-of-epoch checkpoint '
          '(student, EMA teacher, AdamW moments and RNG states restored); its update diagnostics cover '
          'epochs 48-74 only.', '']
    # ---- 12
    L += ['## 12. Implications for the next algorithm', ''] + implications(data, t) + [''] \
        + synthesis_block(data, '12')
    ht = t['Hypothesis_Status']
    L += ['## Hypothesis table', '']
    rr_ = reading_rule_text(data)
    L += ([rr_, ''] if rr_ else [])
    rows = []
    for _, x in ht.iterrows():
        rows.append([x['Hypothesis'], x['Supporting_evidence'], x['Opposing_evidence'], x['Confounders'],
                     x['Verdict'], x['Research_implication']])
    items = data.get('hyp_items') or {}
    compact = []
    for _, x in ht.iterrows():
        it = items.get(x['Hypothesis']) or {}
        key = [e for e in it.get('supporting', []) if 'against the natural gradient' not in e
               and 'coincides with the natural gradient' not in e and 'norm restored' not in e]
        compact.append([x['Hypothesis'], '; '.join(key) if key else x['Supporting_evidence'][:200],
                        x['Opposing_evidence'], x['Confounders'], x['Verdict'], x['Research_implication']])
    L += [md_table(['Hypothesis', 'Key evidence', 'Opposing evidence', 'Confounders', 'Verdict',
                    'Research implication'], compact), '',
          'Same-state evidence of the offline probe, itemised (paired against the natural gradient on the same '
          'batches):', '']
    for _, x in ht.iterrows():
        it = items.get(x['Hypothesis']) or {}
        probe = [e for e in it.get('supporting', []) if 'against the natural gradient' in e
                 or 'coincides with the natural gradient' in e or 'norm restored' in e]
        if probe:
            L += [f'- **{x["Hypothesis"]}**'] + [f'  - {e}' for e in probe] + ['']
    L += ['## Questions A-G', ''] + questions(data, t) + [''] + synthesis_block(data, 'end') + [
          '## Where everything is', '',
          '- Workbook: `results/u_gain_mechanisms_v2/U_GAIN_MECHANISM_V2_RESULTS.xlsx`; sheets as CSV / JSONL under '
          '`results/u_gain_mechanisms_v2/tables/`.',
          '- Figures: `results/u_gain_mechanisms_v2/figures/` (index: `INDEX.md`).',
          '- Per-experiment records: `reports/experiments/v2/<ID>.md`.',
          '- Group reports: `results/u_gain_mechanisms_v2/reports/`.',
          '- Design and algorithm specification: `docs/U_GAIN_MECHANISM_V2_DESIGN.md`, '
          '`docs/U_GAIN_MECHANISM_V2_ALGORITHM_SPEC.md`; registry: '
          '`results/u_gain_mechanisms_v2/MECHANISM_V2_EXPERIMENT_REGISTRY.yaml`.', '']
    return '\n'.join(L)


SYNTHESIS_MD = os.path.join(GRP, 'SYNTHESIS_handwritten.md')


def synthesis_block(data, key):
    """Hand-written part of the final synthesis. The file `SYNTHESIS_handwritten.md` next to the reports is
    split by lines `<!-- @key -->`; a block is used only when every training arm is complete, so that no
    sentence of the synthesis is printed next to a number that can still change."""
    if not os.path.isfile(SYNTHESIS_MD) or any(r.get('state') != 'done' for r in data['runs'].values()) \
            or not data['runs']:
        return []
    blocks, cur = {}, None
    for line in open(SYNTHESIS_MD, encoding='utf-8').read().splitlines():
        if line.startswith('<!-- @') and line.endswith('-->'):
            cur = line[5:-3].strip()
            blocks[cur] = []
        elif cur is not None:
            blocks[cur].append(line)
    out = [x.rstrip() for x in blocks.get(key, [])]
    while out and out[0] == '':
        out.pop(0)
    while out and out[-1] == '':
        out.pop()
    return out + ([''] if out else [])


def unified_explanation(data, t):
    v = {k: vs(data, t, k) for k in ('H1', 'H2', 'H3', 'H4', 'H5', 'Magnitude')}
    supported = []
    if v['H2'].startswith('Supported'):
        supported.append('supervised amplification (optimisation strength along the labelled direction)')
    if v['H3'].startswith('Supported'):
        supported.append('complementary directions that only the unlabelled data provide')
    if v['H4'].startswith('Supported'):
        supported.append('gradient conflict as an implicit regulariser')
    if v['H1'].startswith('Supported'):
        supported.append('the semantic / spatial content of the targets')
    out = ['- Verdicts on which this section rests: ' + '; '.join(f'{k}: {x}' for k, x in v.items()) + '.']
    if any(x.startswith('Blocked') for x in v.values()):
        out.append('- At least one group is not completed; no unified explanation is asserted before every training '
                   'arm has finished. The evidence collected so far is in sections 1-9.')
    if v['H2'].startswith('Supported'):
        out.append('- **Minimal explanation (Scenario A)**: the own direction of the U gradient is not needed. The U '
                   'term raises the optimisation strength along the direction the 10 labelled cases already give; a '
                   'gain would not show that this is the mechanism of FixMatch, only that it is sufficient here.')
    if v['H3'].startswith('Supported'):
        out.append('- **Complementary direction (Scenario B)**: the orthogonal part of the U gradient carries the '
                   'benefit and a random direction of equal scale does not — the unlabelled data supply a specific '
                   'useful direction.')
    if v['H4'].startswith('Supported'):
        out.append('- **Conflict as regulariser (Scenario C)**: the component that opposes the supervised gradient '
                   'helps; simple gradient-conflict removal should not be applied blindly.')
    if v['H1'].startswith('Supported'):
        out.append('- **Semantic constraint**: targets with a wrong image-label correspondence lose the benefit.')
    if len(supported) >= 2:
        out.append('- More than one mechanism is supported (Scenario G): ' + ', '.join(supported) + '. The smallest '
                   'explanation that covers them is stated in the hand-written synthesis appended at the end of this '
                   'report once all arms are complete.')
    if not supported and not any(x.startswith('Blocked') for x in v.values()):
        out.append('- No single mechanism is supported in this setting: the arms are read individually in sections 3-7.')
    return out


def implications(data, t):
    v = {k: vs(data, t, k) for k in ('H1', 'H2', 'H3', 'H4', 'H5', 'Magnitude')}
    out = []
    if v['H2'].startswith('Supported'):
        out.append('- **Scenario A** is indicated: study learning strength, effective update scale and optimisation '
                   'efficiency; do not build a complex semantic-direction module on this evidence.')
    if v['H3'].startswith('Supported'):
        out.append('- **Scenario B** is indicated: complementary gradient learning, semantic-aware gradient '
                   'projection, gradient subspace selection, representation-oriented unsupervised optimisation.')
    if v['H4'].startswith('Supported'):
        out.append('- **Scenario C** is indicated: do not remove gradient conflict blindly; generalisation-aware '
                   'gradient interaction and context-dependent projection are the directions to study.')
    if v['Magnitude'].startswith('Partially'):
        out.append('- **Scenario D** is indicated: gradient scale stabilisation and layer-aware allocation deserve a '
                   'follow-up — without another lambda_u search.')
    if v['H1'].startswith('Supported'):
        out.append('- Target quality and semantic correspondence matter: the design should protect them.')
    if v['H5'].startswith('Supported'):
        out.append('- **Scenario F** is indicated: the value of the natural U direction depends on the training '
                   'state; training-state-conditioned use of the U term is worth studying.')
    elif v['H5'].startswith('Partially'):
        out.append('- The state effect and the learning-rate effect are entangled (H5 partially supported): do not '
                   'interpret stage dependence as a learning-rate effect without disentangling them.')
    o = data['offline']
    if 'quality_grad_crops' in o and len(o['quality_grad_crops']):
        cr = o['quality_grad_crops']
        share = cr.groupby('ckpt')['incorrect_energy_share'].median()
        if (share > 0.1).any():
            out.append('- **Scenario E** is indicated: a small fraction of incorrect selected voxels carries a '
                       'disproportionate share of the gradient energy (' + ', '.join(
                           f'{k}: median {100 * x:.0f} %' for k, x in share.items()) + '). Moving from confidence '
                       'screening towards an estimate of pseudo-label gradient utility is worth studying; any deployed '
                       'proxy must not use validation ground truth — the oracle gradient here is a diagnostic only.')
    if not out:
        out.append('- No algorithm direction is selected before the mechanism experiments are complete (task '
                   'section 13).')
    return out


def questions(data, t):
    out = []
    g = {k: cmp_text(t, k) for k in ('G2 vs REF', 'G3 vs REF', 'G4 vs REF', 'G4 vs G3 (random vs natural orthogonal)',
                                     'G5 vs REF', 'G6 vs REF', 'U4-A vs REF', 'U4-B vs REF', 'U4-C vs REF', 'U4-D vs REF',
                                     'U4-B vs U4-A (same region and histogram)')}
    out.append('**Question A — Is semantic correspondence important?** '
               f'U4-A - REF = {g["U4-A vs REF"]}, U4-B - REF = {g["U4-B vs REF"]}, U4-B - U4-A = '
               f'{g["U4-B vs U4-A (same region and histogram)"]}, U4-C - REF = {g["U4-C vs REF"]}, U4-D - REF = '
               f'{g["U4-D vs REF"]}. Oracle alignment: see section 8. Verdict H1: {vs(data, t, "H1")}.')
    out.append('**Question B — Does unlabeled data merely amplify supervised learning?** '
               f'G2 - REF = {g["G2 vs REF"]}; total-norm-matched offline control and update analysis in the U5 report. '
               f'Verdict H2: {vs(data, t, "H2")}.')
    out.append('**Question C — Does unlabeled data provide complementary optimization directions?** '
               f'G3 - REF = {g["G3 vs REF"]}, G4 - REF = {g["G4 vs REF"]}, G4 - G3 = '
               f'{g["G4 vs G3 (random vs natural orthogonal)"]}. Verdict H3: {vs(data, t, "H3")}.')
    out.append('**Question D — Is gradient conflict harmful?** '
               f'G5 - REF = {g["G5 vs REF"]}; conflict frequency and norm-restored control in the U5 report. '
               f'Verdict H4: {vs(data, t, "H4")}.')
    out.append('**Question E — Is fixed gradient magnitude preferable?** '
               f'G6 - REF = {g["G6 vs REF"]}. Verdict: {vs(data, t, "Magnitude")}.')
    it = data.get('u6_interactions')
    s = 'U6-T pending'
    if it is not None and len(it) and it['value'].notna().all():
        s = '; '.join(f'{x["quantity"]} = {dpt(x["value"])}' for _, x in it.iterrows())
    out.append('**Question F — Why is mid-training more effective?** ' + s + f'. Verdict H5: {vs(data, t, "H5")}.')
    out.append('**Question G — Is pseudo-label accuracy sufficient?** see section 8 (precision of the mask, ECE at '
               'boundaries against interiors, share of the gradient energy from incorrect voxels).')
    return out


# ---------------------------------------------------------------------------
# overview sheet: the fields the task requires for every training experiment
# ---------------------------------------------------------------------------

OVERVIEW_ORDER = ['ID', 'group', 'question', 'seed', 'lambda_u', 'dataset', 'backbone', 'init_checkpoint',
                  'intervention', 'controlled_variables', 'optimizer_steps', 'epochs_run', 'final_ema',
                  'final_student', 'best_ema', 'best_ema_epoch', 'train_ema', 'gap', 'delta_vs_ref', 'status',
                  'grad_norm_u', 'grad_ratio_u_l', 'grad_cos_lu', 'e_perp', 'parallel_pos_energy', 'parallel_neg_energy',
                  'conflict_freq', 'update_norm', 'upd_rel_norm', 'gpu_hours', 'scientific_interpretation',
                  'limitations']


def augment_overview(data, t):
    df = t['Overview'].copy()
    keys = ('controlled_variables', 'e_perp', 'parallel_pos_energy', 'parallel_neg_energy', 'conflict_freq',
            'update_norm', 'unlabelled_gt_loaded', 'scientific_interpretation', 'limitations')
    extra = {k: [] for k in keys}
    for _, row in df.iterrows():
        aid = row['ID']
        if aid in data['arms']:
            arm = data['arms'][aid]
            v, reason, impl = read_arm(arm, data, t)
            extra['scientific_interpretation'].append(f'{v}: {reason.rstrip(".") + "."} Research implication: {impl}')
            extra['limitations'].append(' '.join(x[2:] for x in limitations(arm, data['runs'][aid])
                                                if x.startswith('- ')))
            extra['controlled_variables'].append('; '.join(A.CONTROLLED))
            en = energy_split(data['runs'][aid], 0, 74)
            u = update_phase(data['runs'][aid], 0, 74)
            extra['e_perp'].append(en.get('e_perp'))
            extra['parallel_pos_energy'].append(en.get('pos'))
            extra['parallel_neg_energy'].append(en.get('neg'))
            extra['conflict_freq'].append(en.get('conflict'))
            extra['update_norm'].append(u.get('update_norm'))
            cfg = data['runs'][aid]['config'] or {}
            extra['unlabelled_gt_loaded'].append(bool((cfg.get('args_effective') or {}).get('u_gt_diagnostic', False)))
        else:
            for k in keys:
                extra[k].append('fluctuation reference (historical run of the same seed and setting)'
                                if k == 'scientific_interpretation' else None)
    for k, v in extra.items():
        df[k] = v
    head = [c for c in OVERVIEW_ORDER if c in df.columns]
    return df[head + [c for c in df.columns if c not in head]]


# ---------------------------------------------------------------------------
# workbook, CSV, JSONL, figure index
# ---------------------------------------------------------------------------

FIGURES = (('01', 'corruption_slices', 'Original / structured corruption / random corruption: representative 3D slices'),
           ('02', 'u4_final_dice', 'U4-A..D final performance against REF'),
           ('03', 'u4_gradient_vs_natural', 'U4: gradient direction and magnitude against the natural U gradient'),
           ('04', 'corruption_coverage', 'Actual corruption coverage and changed-label ratio'),
           ('05', 'g_final_dice', 'G1-G6 final Dice'),
           ('06', 'g_curves', 'G1-G6 validation and training-fit curves'),
           ('07', 'gradient_norms', 'Supervised / U gradient norm trajectories'),
           ('08', 'gradient_cosine', 'Gradient cosine trajectory'),
           ('09', 'gradient_energy', 'Positive / negative / orthogonal gradient energy'),
           ('10', 'conflict_frequency', 'Gradient conflict frequency'),
           ('11', 'layerwise_heatmap', 'Layer-wise gradient heatmap'),
           ('12', 'update_norm', 'Actual parameter update norm trajectory'),
           ('13', 'probe_validation_alignment', 'Offline G1-G6 validation gradient alignment'),
           ('13b', 'probe_paired_difference',
            'Offline probe: paired per-batch differences of the candidates against the natural gradient'),
           ('14', 'orthogonal_comparison', 'Natural / orthogonal / random gradient comparison'),
           ('15', 'u6t_t1_t2', 'Early state: natural versus aligned gradient'),
           ('16', 'u6t_t3_t4', 'Middle state: natural versus aligned gradient'),
           ('17', 'u6t_t5_t6', 'Middle state: LR-M versus LR-L'),
           ('18', 'u6t_interaction', 'State and learning-rate interaction'),
           ('19', 'quality_over_training', 'Pseudo-label quality over training'),
           ('20', 'calibration', 'Confidence versus correctness'),
           ('21', 'natural_vs_oracle', 'Natural pseudo-label versus oracle gradient'),
           ('22', 'correct_vs_incorrect', 'Correct versus incorrect pseudo-label gradient'),
           ('23', 'boundary_vs_interior', 'Boundary versus interior gradient contribution'),
           ('24', 'per_organ', 'Per-organ diagnostics'),
           ('25', 'quality_vs_alignment', 'Pseudo-label quality versus gradient alignment'))


def cell(v):
    if v is None:
        return None
    if isinstance(v, (np.floating, float)):
        return float(v) if math.isfinite(float(v)) else None
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, (np.bool_, bool)):
        return bool(v)
    if isinstance(v, (list, tuple, dict, np.ndarray)):
        return json.dumps(v, default=str)
    try:
        if pd.isna(v):
            return None
    except (TypeError, ValueError):
        pass
    return v


def write_workbook(t, data, plots):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter
    os.makedirs(Z.TAB, exist_ok=True)
    sheets = dict(t)
    o = data['offline']
    sheets['Gradient_Oracle_Layerwise'] = o.get('probe_layerwise_summary', pd.DataFrame([dict(note='probe not run')]))
    sheets['Probe_Steps'] = o.get('probe_steps', pd.DataFrame([dict(note='probe not run')]))
    sheets['U7_Reliability'] = o.get('quality_reliability', pd.DataFrame([dict(note='U7-Q not run')]))
    sheets['U7_Gradient_Ladder'] = o.get('quality_grad_ladder', pd.DataFrame([dict(note='U7-Q not run')]))
    sheets['U7_Final_Arm_Quality'] = o.get('final_quality', pd.DataFrame([dict(note='not run')]))
    if o.get('final_cases') is not None and len(o['final_cases']):
        sheets['Final_Case_Organ'] = o['final_cases']
    if o.get('adam_scale') is not None and len(o['adam_scale']):
        sheets['Adam_Scale_Steps'] = o['adam_scale']
        sheets['Adam_Scale_Groups'] = o.get('adam_scale_groups', pd.DataFrame())
    sheets['Representation'] = o.get('representation', pd.DataFrame([dict(note='not run')]))
    got = {x[0]: x for x in plots.index}

    def fig_file(n):
        return os.path.join(Z.FIG, f'{n}_{got[n][1]}.png') if n in got else ''

    def fig_status(n):
        if n in got:
            return 'generated' + (' (+ PDF)' if got[n][3] else '')
        return next((f'pending: {x[2]}' for x in plots.pending if x[0] == n), 'not generated')

    sheets['Figures'] = pd.DataFrame([dict(figure=n, name=nm, title=title, file=fig_file(n), status=fig_status(n))
                                      for n, nm, title in FIGURES])
    wb = Workbook()
    wb.remove(wb.active)
    for name, df in sheets.items():
        df = df.copy() if isinstance(df, pd.DataFrame) else pd.DataFrame(df)
        df.columns = [str(c) for c in df.columns]
        ws = wb.create_sheet(name[:31])
        ws.append(list(df.columns))
        for c in ws[1]:
            c.font = Font(bold=True)
            c.fill = PatternFill('solid', fgColor='DDDDDD')
            c.alignment = Alignment(wrap_text=True, vertical='top')
        for row in df.itertuples(index=False):
            ws.append([cell(v) for v in row])
        ws.freeze_panes = 'B2'
        for j, col in enumerate(df.columns, start=1):
            width = max([len(str(col))] + [len(str(v)) for v in df[col].head(200).tolist()] or [8])
            ws.column_dimensions[get_column_letter(j)].width = min(max(8, width + 2), 60)
        df.to_csv(os.path.join(Z.TAB, f'{name}.csv'), index=False)
        with open(os.path.join(Z.TAB, f'{name}.jsonl'), 'w') as fh:
            for rec in json.loads(df.to_json(orient='records')):
                fh.write(json.dumps(rec) + '\n')
    tmp = Z.XLSX + '.tmp'
    wb.save(tmp)
    os.replace(tmp, Z.XLSX)
    lines = ['# Figures of Research Task V2', '',
             f'Generated {time.strftime("%Y-%m-%d %H:%M %Z")}. Only figures with real data are produced; the others '
             'are listed with the reason. PNG always; PDF for the key figures. There are no multi-seed error bars '
             '(single seed) and no curve is smoothed beyond the per-epoch means of the logged values.', '',
             md_table(['figure', 'title', 'file', 'status'], [
                 [n, title, f'figures/{n}_{got[n][1]}.png' + (' (+ .pdf)' if got[n][3] else '') if n in got else '',
                  fig_status(n)] for n, nm, title in FIGURES]), '']
    write(os.path.join(Z.FIG, 'INDEX.md'), '\n'.join(lines))
    return sheets


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description='Tables, workbook, records, reports and figures of Research Task V2.')
    ap.add_argument('--no-figs', action='store_true', help='skip the figures')
    ap.add_argument('--xlsx-only', action='store_true', help='tables, workbook, CSV / JSONL only')
    ap.add_argument('--no-xlsx', action='store_true', help='skip the workbook and CSV / JSONL')
    a = ap.parse_args(argv)
    t0 = time.time()
    global SINGLE
    data = Z.collect()
    SINGLE = spread_text(data)              # the single-seed limitation with the measured rerun spread
    t = Z.build_tables(data)
    t['Overview'] = augment_overview(data, t)
    for d in (Z.TAB, Z.FIG, REP, GRP):
        os.makedirs(d, exist_ok=True)
    plots = Z.Plots()
    global NO_FIGS
    NO_FIGS = bool(a.no_figs)
    if not a.no_figs:
        Z.make_figures(data, t, plots)
    if not a.no_xlsx:
        sheets = write_workbook(t, data, plots)
        print(f'workbook: {Z.XLSX} ({len(sheets)} sheets)')
    if not a.xlsx_only:
        for arm in data['arms'].values():
            write(os.path.join(REP, f'{arm.id}.md'), record_markdown(arm, data, t))
        for name, fn in (('U4_SEMANTIC_INFORMATION_REPORT.md', report_u4),
                         ('U5_GRADIENT_MECHANISM_REPORT.md', report_u5),
                         ('U6_TRAINING_DYNAMICS_REPORT.md', report_u6),
                         ('U7_PSEUDO_LABEL_GRADIENT_QUALITY_REPORT.md', report_u7)):
            write(os.path.join(GRP, name), fn(data, t, plots))
        write(os.path.join(GRP, 'U_GAIN_MECHANISM_V2_FINAL_REPORT.md'), final_report(data, t, plots))
        print(f'records: {REP}; reports: {GRP}')
    print(f'figures: {len(plots.index)} generated, {len(plots.pending)} pending ({time.time() - t0:.0f} s)')
    for x in plots.pending:
        print('  pending', x)
    return 0


if __name__ == '__main__':
    sys.exit(main())
