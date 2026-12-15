# Result checker for ALL research experiments (the "结果检查文件").
#
# Walks the research output root (default ./checkpoints/
# TM_Mechanism_V2) in the canonical semi/TMV2 layout
#   <entry>/Ep{E}bs{b}_{dataset}_seed{s}_label{l}/thresh{conf}_{exp}/
# consolidates every run (training / paired probes / gradient probes), and
# writes into <root>/results_summary/:
#   results_table.csv     one row per run (machine-readable table)
#   results_table.md      grouped markdown tables (human-readable)
#   results_record.json   full record incl. per-class dice and estimands
#   experiment_ledger.md  实验记录台账: status/timing/notes per run + totals
#
# Run it any time; it is read-only w.r.t. the run dirs:
#   python semi/experiments/collect_research_results.py
import argparse
import csv
import glob
import json
import os
import re
import sys
import time
from datetime import datetime

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from semi.experiments.common import file_lock as FL  # noqa: E402

RUN_GLOB_PATTERN = ('Ep[0-9]*bs[0-9]*_*_seed*_label*', 'thresh*_*')
FRESH_MIN = 30  # latest.pth newer than this => RUNNING


def find_run_dirs(root):
    """All thresh{conf}_{exp} run dirs under root, any family depth
    (mask_mechanisms/, adaptive_controller/, probes/<entry>/ ...)."""
    hits = glob.glob(os.path.join(root, '**', *RUN_GLOB_PATTERN),
                     recursive=True)
    return sorted(h for h in hits if os.path.isdir(h))


def _read_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return None


def _mtime(path):
    try:
        return os.path.getmtime(path)
    except Exception:
        return None


def _fmt_dt(ts):
    return datetime.fromtimestamp(ts).strftime('%F %T') if ts else ''


def _load_validation(path):
    """Last/best per model from validation_metrics.csv."""
    out = {}
    try:
        with open(path) as f:
            rows = list(csv.DictReader(f))
    except Exception:
        return out
    for model in ('student', 'ema'):
        mrows = [r for r in rows if r.get('model') == model]
        if not mrows:
            continue
        last = mrows[-1]
        dices = {}
        for k, v in last.items():
            if k.startswith('dice_c') and v not in ('', None):
                try:
                    dices[int(k[7:])] = float(v)
                except ValueError:
                    pass
        best = max((float(r['mdice']) for r in mrows if r.get('mdice')), default=None)
        try:
            md = float(last['mdice'])
        except (KeyError, ValueError):
            md = None
        out[model] = {'final_epoch': last.get('epoch'), 'final_mdice': md,
                      'best_mdice': best, 'final_per_class': dices}
    return out


def _load_transitions(path):
    if not os.path.exists(path):
        return {'enters': 0, 'restores': 0, 'suppressed': 0, 'max_flap_rate': None}
    events = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    events.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    n_enter = sum(e.get('action') == 'ENTER_MASTERED' for e in events)
    n_restore = sum(e.get('action') == 'RESTORE_LABELED' for e in events)
    n_supp = sum(e.get('action') == 'RESTORE_SUPPRESSED' for e in events)
    flap = None
    if events:
        try:
            from semi.experiments.analyze_controller_dynamics import dynamics
            per_class = dynamics(events, flap_window=200)
            rates = [s['flap_rate'] for s in per_class.values() if s['enters']]
            flap = max(rates) if rates else 0.0
        except Exception:
            pass
    return {'enters': n_enter, 'restores': n_restore, 'suppressed': n_supp,
            'max_flap_rate': flap}


def classify_run(run_dir, root):
    """Collect one run directory into a record dict."""
    exp = os.path.basename(run_dir)
    ep_dir = os.path.basename(os.path.dirname(run_dir))
    summary = _read_json(os.path.join(run_dir, 'experiment_summary.json')) or {}
    config = _read_json(os.path.join(run_dir, 'config_effective.json')) or {}
    eff = config.get('args_effective', {})
    # entry = path components between the root and the Ep{}bs{} dir (handles
    # both <entry>/Ep... and nested probes/<entry>/Ep...)
    entry = 'unknown'
    parts = os.path.relpath(run_dir, root).split(os.sep)
    for i, p in enumerate(parts):
        if p == ep_dir and i > 0:
            entry = os.sep.join(parts[:i])
            break
    is_probe = 'run_paired_supervision_probe' in entry
    is_grad = 'run_gradient_utility_probe' in entry
    is_ugain = entry == 'train_u_gain'

    rec = {
        'family': ('probe' if is_probe else 'gradprobe' if is_grad else
                   'mask_mechanisms' if entry == 'train_mask_mechanisms' else
                   'adaptive_controller' if entry == 'train_adaptive_controller' else
                   'u_gain' if is_ugain else entry),
        'entry': entry, 'epoch_dir': ep_dir, 'exp': exp, 'dir': run_dir,
        'dataset': eff.get('dataset', ep_dir.split('_seed')[0].split('bs')[-1]),
        'seed': eff.get('seed', ''),
        'variant': exp,
        'mask_mode': eff.get('mask_mode', ''),
        'controller_policy': eff.get('controller_policy', ''),
        'loss_u_weight': eff.get('loss_u_weight', ''),
        'lambda_u': eff.get('loss_u_weight', ''),
        'max_iterations': eff.get('max_iterations', 0),
        'is_smoke': bool(eff.get('max_iterations', 0)) or 'smoke' in exp or 'dryrun' in exp,
    }
    if is_ugain:
        # U-gain study arm: the ONE knob that differs + the setting (FLARE5/10/20
        # share the flare22 config and differ only by the label count).
        u = config.get('u_term_spec') or {}
        # args_effective['dataset'] is the CLI alias (FLARE10, SYP2, ...): it
        # already encodes the label count, which is what separates the settings.
        rec.update({
            'setting': eff.get('dataset', ''),
            'arm': re.sub(r'^ug_[A-Z0-9]+_s\d+_', '',
                            re.sub(r'^thresh[0-9.]+_', '', exp)),
            'u_schedule': u.get('schedule', ''),
            'u_schedule_hi': u.get('schedule_hi', ''),
            'u_schedule_bounds': ':'.join(str(b) for b in (u.get('schedule_bounds') or [])),
            'u_tau': u.get('tau', ''),
            'u_select_mode': u.get('select_mode', ''),
            'u_balance': u.get('balance', ''),
            'u_keep_frac': u.get('keep_frac', ''),
            'u_norm': u.get('norm', ''),
            'u_teacher': u.get('teacher', ''),
            'u_targets': u.get('targets', ''),
            'u_class_mode': u.get('class_mode', ''),
            'u_boundary_mode': u.get('boundary_mode', ''),
            'u_names_from': eff.get('u_names_from', ''),
            'u_pool_size': eff.get('u_pool_size', ''),
        })
    # status
    latest = _mtime(os.path.join(run_dir, 'latest.pth'))
    grad_summary = _read_json(os.path.join(run_dir, 'grad_probe_summary.json'))
    if grad_summary is not None:
        status = 'COMPLETED'
    elif summary.get('status') in ('completed', 'probe_complete', 'dry_run'):
        status = 'COMPLETED' if summary['status'] != 'dry_run' else 'DRY_RUN'
    elif latest is not None and time.time() - latest < FRESH_MIN * 60:
        status = 'RUNNING'
    elif latest is not None:
        status = 'INTERRUPTED'
    elif summary:
        status = f"OTHER({summary.get('status')})"
    else:
        status = 'EMPTY'

    rec.update({
        'status': status,
        'run_status': summary.get('status', ''),
        'controller_status': summary.get('controller_status', ''),
        'final_epoch': summary.get('final_epoch', ''),
        'enter_events': summary.get('enter_events', ''),
        'restore_events': summary.get('restore_events', ''),
        'wall_hours': round(summary.get('wall_time_sec', 0) / 3600.0, 2)
        if summary.get('wall_time_sec') else '',
        'best_mdice_student': round(summary['best_mdice'], 4)
        if summary.get('best_mdice') is not None else '',
        'best_mdice_ema': round(summary['best_mdice_ema'], 4)
        if summary.get('best_mdice_ema') is not None else '',
        'started': _fmt_dt(_mtime(os.path.join(run_dir, 'config_effective.json'))),
        'last_write': _fmt_dt(latest or _mtime(os.path.join(run_dir, 'experiment_summary.json'))),
        'pairing_label': summary.get('pairing_label', ''),
    })
    if grad_summary is not None:
        rec['best_mdice_student'] = ''
        rec['note'] = 'grad probe: scope=%s batches=%s' % (
            grad_summary.get('grad_scope'), grad_summary.get('batches'))
        mastered = grad_summary.get('mastered', {})
        rec['grad_mastered_cos_gLc_grefc'] = mastered.get('mean_cos_gLc_grefc', '')
    # validation + transitions for training runs
    val = _load_validation(os.path.join(run_dir, 'validation_metrics.csv'))
    if val:
        for m in ('student', 'ema'):
            if m in val:
                rec[f'final_mdice_{m}'] = round(val[m]['final_mdice'], 4) \
                    if val[m]['final_mdice'] is not None else ''
                rec[f'valbest_mdice_{m}'] = round(val[m]['best_mdice'], 4) \
                    if val[m]['best_mdice'] is not None else ''
        rec['final_per_class_ema'] = val.get('ema', {}).get('final_per_class', {})
    tr = _load_transitions(os.path.join(run_dir, 'transition_events.jsonl'))
    rec['enters'] = tr['enters'] if tr['enters'] else rec['enter_events']
    rec['restores'] = tr['restores'] if tr['restores'] else rec['restore_events']
    rec['restores_suppressed'] = tr['suppressed']
    rec['max_flap_rate'] = round(tr['max_flap_rate'], 2) \
        if tr['max_flap_rate'] is not None else ''
    # probe estimands
    est = summary.get('estimands')
    if est:
        adv = {c: e.get('mask_advantage') for c, e in est.items()
               if isinstance(e, dict) and e.get('mask_advantage') is not None}
        rec['mask_advantage_per_class'] = adv
        rec['mask_advantage_mean'] = round(sum(adv.values()) / len(adv), 4) if adv else ''
        rec['estimands'] = est
    if summary.get('branches'):
        rec['branches'] = {k: {kk: vv for kk, vv in v.items()
                               if kk in ('mdice_t0', 'mdice_tH', 'probe_steps')}
                           for k, v in summary['branches'].items()}
    return rec


TABLE_COLUMNS = [
    'family', 'dataset', 'seed', 'variant', 'status', 'controller_status',
    'mask_mode', 'controller_policy', 'lambda_u',
    'final_epoch', 'best_mdice_student', 'best_mdice_ema',
    'final_mdice_ema', 'enters', 'restores', 'restores_suppressed',
    'max_flap_rate', 'mask_advantage_mean', 'pairing_label',
    'wall_hours', 'started', 'last_write', 'dir',
    # U-gain study (empty for the other families)
    'setting', 'arm', 'u_schedule', 'u_schedule_hi', 'u_schedule_bounds', 'u_tau',
    'u_select_mode', 'u_balance', 'u_keep_frac', 'u_norm', 'u_teacher', 'u_targets',
    'u_class_mode', 'u_boundary_mode', 'u_names_from', 'u_pool_size',
]


def collect(root, out_dir):
    root = os.path.abspath(root)
    runs = find_run_dirs(root)
    records = []
    for run_dir in runs:
        try:
            records.append(classify_run(run_dir, root))
        except Exception as e:
            records.append({'family': 'PARSE_ERROR', 'dir': run_dir,
                            'status': 'PARSE_ERROR', 'note': repr(e),
                            'variant': os.path.basename(run_dir), 'dataset': '',
                            'seed': '', 'entry': '', 'epoch_dir': '', 'exp': ''})
    os.makedirs(out_dir, exist_ok=True)

    # ---- results_table.csv ----
    csv_path = os.path.join(out_dir, 'results_table.csv')
    with open(csv_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=TABLE_COLUMNS, extrasaction='ignore')
        w.writeheader()
        for r in records:
            w.writerow(r)

    # ---- results_table.md (grouped) ----
    md_path = os.path.join(out_dir, 'results_table.md')
    with open(md_path, 'w') as f:
        f.write(f'# Research experiment results (generated {datetime.now():%F %T})\n\n')
        real = [r for r in records if not r.get('is_smoke')]
        smoke = [r for r in records if r.get('is_smoke')]
        n_done = sum(r['status'] == 'COMPLETED' for r in real)
        n_run = sum(r['status'] == 'RUNNING' for r in real)
        f.write(f'Total real runs: {len(real)} (completed {n_done}, running {n_run}); '
                f'smoke/dry runs excluded from tables: {len(smoke)}\n\n')
        for family in ('mask_mechanisms', 'adaptive_controller', 'probe', 'gradprobe',
                       'u_gain'):
            rows = [r for r in real if r['family'] == family]
            if not rows:
                continue
            cols = {
                'mask_mechanisms': ['variant', 'dataset', 'status', 'controller_status',
                                    'best_mdice_ema', 'final_mdice_ema', 'enters',
                                    'restores', 'max_flap_rate', 'wall_hours'],
                'adaptive_controller': ['variant', 'dataset', 'status', 'controller_status',
                                        'best_mdice_ema', 'enters', 'restores',
                                        'max_flap_rate', 'wall_hours'],
                'probe': ['variant', 'dataset', 'status', 'pairing_label',
                          'mask_advantage_mean', 'wall_hours'],
                'gradprobe': ['variant', 'dataset', 'status', 'grad_mastered_cos_gLc_grefc',
                              'note'],
                'u_gain': ['setting', 'seed', 'arm', 'status', 'lambda_u', 'u_schedule',
                           'u_schedule_bounds', 'u_tau', 'u_select_mode', 'u_balance',
                           'u_keep_frac', 'u_norm', 'u_teacher', 'u_targets',
                           'u_class_mode', 'u_boundary_mode', 'u_names_from',
                           'u_pool_size', 'best_mdice_ema', 'final_mdice_ema',
                           'wall_hours'],
            }[family]
            f.write(f'\n## {family} ({len(rows)} runs)\n\n')
            f.write('| ' + ' | '.join(cols) + ' |\n')
            f.write('|' + '---|' * len(cols) + '\n')
            for r in sorted(rows, key=lambda x: (x['dataset'], x['variant'])):
                f.write('| ' + ' | '.join(str(r.get(c, '')) for c in cols) + ' |\n')
        f.write('\n> `INACTIVE_CONTROLLER` = 全程 0 次触发，不得据此宣称优于 random/weighting；'
                '`mask_advantage_mean` 仅来自 Phase-2 配对探针。\n')

    # ---- results_record.json ----
    rec_path = os.path.join(out_dir, 'results_record.json')
    with open(rec_path, 'w') as f:
        json.dump({'generated': datetime.now().isoformat(),
                   'root': root, 'n_runs': len(records),
                   'runs': records}, f, indent=1, default=str)

    # ---- experiment_ledger.md (实验记录台账) ----
    ledger = os.path.join(out_dir, 'experiment_ledger.md')
    with open(ledger, 'w') as f:
        f.write(f'# 实验记录台账 (research experiment ledger)\n\n')
        f.write(f'生成时间: {datetime.now():%F %T} · root: `{root}`\n\n')
        f.write('| # | 状态 | 家族 | 数据集 | seed | 实验 (variant) | 开始 | 最近写入 | wall(h) | 备注 |\n')
        f.write('|---|---|---|---|---|---|---|---|---|---|\n')
        for i, r in enumerate(sorted(records, key=lambda x: (x.get('started') or '', x['dir'])), 1):
            note = ''
            if r.get('is_smoke'):
                note = 'SMOKE/DRY'
            if r['status'] == 'INTERRUPTED':
                note += ' 中断(可 --resume 续跑)'
            if r.get('controller_status') == 'INACTIVE_CONTROLLER':
                note += ' 0触发'
            if r.get('family') == 'u_gain':
                if r.get('u_names_from') == 'val':
                    note += ' 诊断划分(val 在 U 池内, Dice 非结果)'
                if r.get('u_targets') == 'gt':
                    note += ' oracle 目标(真标签)'
                if r.get('u_names_from') not in ('', 'train_u'):
                    note += f" U池={r.get('u_names_from')}"
            f.write(f"| {i} | {r['status']} | {r.get('family','')} | {r.get('dataset','')} "
                    f"| {r.get('seed','')} | {r.get('variant','')} | {r.get('started','')} "
                    f"| {r.get('last_write','')} | {r.get('wall_hours','')} | {note} |\n")
    return {'n_runs': len(records), 'out_dir': out_dir, 'records': records}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', default=os.path.join(os.environ.get("OPENSSSS_CKPT") or os.path.abspath("checkpoints"), 'TM_Mechanism_V2'))
    ap.add_argument('--out', default=None,
                    help='default <root>/results_summary')
    args = ap.parse_args()
    out = args.out or os.path.join(args.root, 'results_summary')
    with FL.exclusive(FL.writer_lock(out)):    # shared with the U-gain record and analyzer
        res = collect(args.root, out)
    done = sum(r['status'] == 'COMPLETED' for r in res['records'])
    run = sum(r['status'] == 'RUNNING' for r in res['records'])
    inter = sum(r['status'] == 'INTERRUPTED' for r in res['records'])
    print(f"collected {res['n_runs']} runs: completed={done} running={run} "
          f"interrupted={inter} -> {out}")
    for p in ('results_table.csv', 'results_table.md', 'results_record.json',
              'experiment_ledger.md'):
        print('  -', os.path.join(out, p))


if __name__ == '__main__':
    main()
