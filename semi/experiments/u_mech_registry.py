#!/usr/bin/env python
# u_mech_registry.py — writes MECHANISM_EXPERIMENT_REGISTRY.yaml from the arm
# catalogue (u_mech_arms.py) with the LIVE status of every arm.
#
# The design fields are the pre-registration: they come from the code that
# also builds the commands, so the document cannot drift from what runs. Only
# `status` and `results` change between two emissions; `changes` is the log of
# every modification of the matrix (appended by hand, never by this script).
#
# Usage: python semi/experiments/u_mech_registry.py [--out <dir>]
#                              [--new-root ...] [--prod-root ...]
import argparse
import json
import os
import sys

import yaml

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from semi.experiments import u_mech_arms as A  # noqa: E402

GROUPS = {
    'U4': 'U4 — semantic information: is the image - pseudo-label correspondence needed?',
    'U5': 'U5 — gradient regulation: magnitude, direction, or their interaction?',
    'U6': 'U6 — training dynamics: why is the U term more effective mid-training?',
    'U7': 'U7 — pseudo-label quality: correctness, confidence and error structure',
    'U8': 'U8 — optimization budget: is the lambda_u=8 deficit delayed convergence?',
}
HYPOTHESES = {
    'H1': 'Semantic information: unlabelled images supply image - semantics pairs that '
          'few labelled volumes cannot; the gain needs the correct correspondence.',
    'H2': 'Gradient regulation: what the U loss does depends on the size and direction of '
          'its gradient and on its interaction with the supervised gradient, not only on '
          'pseudo-label quality.',
    'H3': 'Training-state dependence: the same U signal is used differently at different '
          'training states (student, teacher, learning rate, optimizer).',
    'H4': 'Pseudo-label quality: the gain follows the semantic correctness of the '
          'pseudo-labels, but not necessarily linearly; error structure matters.',
    'H5': 'Optimization budget: the lambda_u=8 deficit is slower convergence under a fixed '
          'budget, not a lasting loss of generalisation.',
}


def _status(run_dir):
    p = os.path.join(run_dir, 'experiment_summary.json') if run_dir else ''
    lock = os.path.join(run_dir, '.chain_running') if run_dir else ''
    alive = False
    if lock and os.path.exists(lock):
        try:
            os.kill(int(open(lock).read().strip()), 0)
            alive = True
        except (OSError, ValueError):
            alive = False
    if p and os.path.exists(p):
        try:
            with open(p) as fh:
                s = json.load(fh)
            if s.get('status') == 'completed':
                return 'completed', s
            return ('interrupted' if not alive else 'running'), s
        except Exception:
            return 'unknown', {}
    if run_dir and os.path.isdir(run_dir):
        return 'running' if alive else 'interrupted', {}
    return 'not_started', {}


def arm_status(arm, new_root, prod_root):
    if arm.kind == 'new' and arm.stage is None and 'CANCELLED' in (arm.notes or ''):
        return 'cancelled (never run)', {}, {'runs_with_summary': 0, 'wall_hours_sum': 0.0,
                                             'peak_gpu_mem_gb_max': None}
    per, summaries = {}, []
    for seed in A.SEEDS:
        reps = ('', '_r2') if arm.kind == 'reuse' else ('',)
        for rep in reps:
            d = arm.run_dir(seed, new_root, prod_root, rep)
            if arm.kind == 'reuse' and not os.path.isdir(d):
                continue                     # a replicate that was never run
            st, s = _status(d)
            per[f's{seed}{rep}'] = st
            if s:
                summaries.append(s)
    vals = list(per.values())
    if all(v == 'completed' for v in vals):
        text = 'completed'
    elif any(v == 'completed' for v in vals):
        text = f'partial ({sum(v == "completed" for v in vals)}/{len(vals)} completed)'
    elif all(v == 'not_started' for v in vals):
        text = 'not_started'
    elif any(v == 'running' for v in vals):
        text = 'running'
    else:
        text = 'interrupted'           # a run directory without a live process and without a summary
    wall = [s.get('wall_time_sec') for s in summaries if s.get('wall_time_sec')]
    peak = [s.get('peak_gpu_mem_gb') for s in summaries if s.get('peak_gpu_mem_gb')]
    return text, per, {
        'runs_with_summary': len(summaries),
        'wall_hours_sum': round(sum(wall) / 3600, 2) if wall else None,
        'peak_gpu_mem_gb_max': round(max(peak), 2) if peak else None,
    }


def build(new_root=A.NEW_ROOT, prod_root=A.PROD_ROOT, changes=None):
    arms = A.build_arms()
    exps = []
    for a in arms:
        status, per, res = arm_status(a, new_root, prod_root)
        if a.kind == 'new':
            forks = {d: os.path.dirname(A.donor_fork_path(d, 0, 1026, new_root))
                     for d, _ in a.deps}
            command = ' '.join(a.command(1026, new_root, prod_root,
                                         forks=forks or None, gpu=0)[2:])
        else:
            command = (f'U-gain chain: variant {a.variant} (completed run, read only)'
                       if a.kind == 'reuse' else f'U-gain chain: variant {a.variant} (the chain\'s own command)')
        rule = a.run_dir(1026, new_root, prod_root).replace('1026', '{seed}')
        row = {
            'id': a.id, 'group': a.group, 'kind': a.kind, 'title': a.title,
            'hypothesis': a.hypothesis, 'hypothesis_text': _hyp_text(a.hypothesis),
            'research_question': a.question,
            'intervention': a.intervention,
            'independent_variable': a.independent,
            'dependent_variables': a.dependent,
            'controlled_variables': a.controlled,
            'shared_baseline': a.reference,
            'initial_checkpoint': a.init,
            'seeds': list(A.SEEDS),
            'training_budget': a.budget,
            'expected_diagnostics': a.diagnostics,
            'primary_comparison': a.comparison,
            'possible_alternative_explanations': a.alternatives,
            'priority': a.priority, 'core': a.core, 'oracle': a.oracle,
            'exploratory': a.exploratory,
            'dependencies': [f'{d} @ epoch {e}' for d, e in a.deps],
            'command': command,
            'run_dir_rule': rule,
            'notes': a.notes,
            'status': status, 'status_per_run': per, 'results': res,
        }
        exps.append(row)
    ref = json.load(open(os.path.join(A.REF_DIR, 'gradient_reference.json')))
    doc = {
        'meta': {
            'title': 'U-gain mechanism study — experiment registry (pre-registered)',
            'registered': '2026-12-09',
            'rule': ('The matrix is fixed before training. Design fields are emitted from '
                     'semi/experiments/u_mech_arms.py; only status / results change. Any '
                     'change is appended to `changes` with the original configuration, the '
                     'reason and the conclusions it touches.'),
            'dataset': 'FLARE10 (10 labelled / 2000 unlabelled / 20 validation volumes)',
            'backbone': 'unet_3D_wtcls (5.884 M parameters)',
            'framework': ('U-gain reference loop: FixMatch U term with TMV2 weighting, EMA '
                          'teacher min(1-1/(t+1), 0.996), labelled CE+Dice never masked'),
            'primary_metric': ('final EMA validation Dice at the end of the schedule (mean '
                               'Dice over 13 organs, sliding window), as in the U-gain study'),
            'seeds': list(A.SEEDS),
            'namespaces': {'new': A.NEW_ROOT, 'shared_and_reuse': A.PROD_ROOT,
                           'outputs': A.OUT_DIR},
            'shared_base_args': list(A.TRIGGER) + list(A.DIAG),
            'lr_mid': 0.0535887,
            'r_target': A.R_TARGET,
            'gradient_reference': {k: ref[k] for k in ('r_target', 'r_target_definition',
                                                      'r_ref', 'alternatives')},
            'fork_epochs': {'early': A.FORK_EARLY, 'middle': A.FORK_MID, 'late': A.FORK_LATE},
            'hypotheses': HYPOTHESES,
            'naming_map': ('This study reuses the U-gain ids with another meaning: U-gain '
                           'EXP-U4 (source) ~ U4-A here, EXP-U6 (pool) ~ U4-E, EXP-U7 (gt) ~ '
                           'U7-Q0 / Q2; U5 / U6 / U8 here are new'),
        },
        'shared_jobs': [
            {'id': a.id, 'variant': a.variant, 'seeds': list(A.SEEDS), 'stage': A.stage_of(a),
             'how': ('the U-gain chain\'s own command (its list mode) run into its own run '
                     'directory under its .chain_running lock; the production chains skip '
                     'what is complete or locked'),
             'run_dir_rule': A.prod_run_dir('{prod_root}', '{seed}', a.variant)}
            for a in arms if a.kind == 'shared'],
        'changes': changes or [],
        'experiments': exps,
    }
    return doc


def _hyp_text(tag):
    import re
    tags = sorted(set(re.findall(r'H[1-5]', tag or '')))
    return ' / '.join(f'{t}: {HYPOTHESES[t]}' for t in tags)


def load_changes(path):
    if not os.path.exists(path):
        return []
    with open(path) as fh:
        return (yaml.safe_load(fh) or {}).get('changes') or []


def emit(out_dir, new_root=A.NEW_ROOT, prod_root=A.PROD_ROOT):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, 'MECHANISM_EXPERIMENT_REGISTRY.yaml')
    doc = build(new_root, prod_root, changes=load_changes(path))
    with open(path, 'w') as fh:
        yaml.safe_dump(doc, fh, allow_unicode=True, sort_keys=False, width=100)
    return path, doc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=A.OUT_DIR)
    ap.add_argument('--new-root', default=A.NEW_ROOT)
    ap.add_argument('--prod-root', default=A.PROD_ROOT)
    args = ap.parse_args()
    path, doc = emit(args.out, args.new_root, args.prod_root)
    n = len(doc['experiments'])
    done = sum(e['status'] == 'completed' for e in doc['experiments'])
    print(f'{path}: {n} arms, {done} completed')


if __name__ == '__main__':
    main()
