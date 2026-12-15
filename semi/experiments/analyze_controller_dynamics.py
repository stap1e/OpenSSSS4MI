# Controller dynamics analysis: residence time, flapping rate, restore counts,
# no-trigger rate, tau traces, per-class timelines. Accepts EITHER
#   --run_dir   a research run dir (transition_events.jsonl + per_class_epoch.csv)
#   --log_file  a legacy TMV2 training log ([TriggerTransition]/[TriggerEpoch] lines)
# and writes CSV summaries + (if matplotlib is importable) PNG plots.
#
# Usage:
#   python semi/experiments/analyze_controller_dynamics.py --run_dir <dir> --out_dir <dir>
#   python semi/experiments/analyze_controller_dynamics.py --log_file <file> --out_dir <dir>
import argparse
import json
import os
import re
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

LEGACY_TRANS_RE = re.compile(
    r'\[TriggerTransition\] iter=(\d+) epoch=(\d+) class=(\d+) (\S+) '
    r'action=(\S+) reason=(\S+)')

TRANSITION_ACTIONS = ('ENTER_MASTERED', 'RESTORE_LABELED', 'RESTORE_SUPPRESSED')


def load_events(run_dir=None, log_file=None):
    events = []
    if run_dir:
        p = os.path.join(run_dir, 'transition_events.jsonl')
        with open(p) as f:
            for line in f:
                line = line.strip()
                if line:
                    events.append(json.loads(line))
        return events
    with open(log_file, errors='ignore') as f:
        for line in f:
            m = LEGACY_TRANS_RE.search(line)
            if m:
                events.append({
                    'iter_num': int(m.group(1)), 'epoch': int(m.group(2)),
                    'class_id': int(m.group(3)), 'class_name': m.group(4),
                    'action': m.group(5), 'reason': m.group(6)})
    return events


def dynamics(events, flap_window=200):
    """Per-class dynamics: #enters, #restores, MASTERED residence spans,
    flapping (re-enter within flap_window iters of a restore), no-trigger."""
    by_class = defaultdict(list)
    for e in events:
        by_class[e['class_id']].append(e)
    summary = {}
    for cid, evs in by_class.items():
        evs.sort(key=lambda e: e['iter_num'])
        enters = [e for e in evs if e['action'] == 'ENTER_MASTERED']
        restores = [e for e in evs if e['action'] == 'RESTORE_LABELED']
        spans, flap = [], 0
        restore_iters = {r['iter_num'] for r in restores}
        open_enter = None
        for e in evs:
            if e['action'] == 'ENTER_MASTERED':
                open_enter = e['iter_num']
                if any(0 <= e['iter_num'] - ri <= flap_window for ri in restore_iters):
                    flap += 1
            elif e['action'] == 'RESTORE_LABELED' and open_enter is not None:
                spans.append(e['iter_num'] - open_enter)
                open_enter = None
        last_iter = max((e['iter_num'] for e in evs), default=0)
        if open_enter is not None:
            spans.append(last_iter - open_enter)  # still mastered at run end
        summary[cid] = {
            'class_name': evs[0].get('class_name', f'class{cid}'),
            'enters': len(enters), 'restores': len(restores),
            'first_enter_iter': enters[0]['iter_num'] if enters else None,
            'mean_residence_iters': float(np.mean(spans)) if spans else None,
            'median_residence_iters': float(np.median(spans)) if spans else None,
            'flapping_enters_within_%d' % flap_window: flap,
            'flap_rate': (flap / len(enters) if enters else 0.0),
        }
    return summary


def per_class_tau_and_recall(run_dir):
    """tau_c / EMA recall traces from per_class_epoch.csv (research runs)."""
    import csv
    p = os.path.join(run_dir, 'per_class_epoch.csv')
    if not os.path.exists(p):
        return None
    out = defaultdict(list)
    with open(p) as f:
        for row in csv.DictReader(f):
            out[int(row['class_id'])].append(row)
    return out


def plot_timelines(events, traces, out_dir):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except Exception:
        return False
    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=False)
    by_class = defaultdict(list)
    for e in events:
        by_class[e['class_id']].append((e['iter_num'], e['action']))
    name_of = {e['class_id']: e.get('class_name', f'c{e["class_id"]}')
               for e in events}
    for cid, evs in sorted(by_class.items()):
        ys = [1 if a == 'ENTER_MASTERED' else 0 for _, a in evs]
        xs = [i for i, _ in evs]
        axes[0].step(xs, [y + cid * 0.01 for y in ys], where='post',
                     label=name_of.get(cid, f'c{cid}'), alpha=0.8)
    axes[0].set_title('Controller transitions (1=ENTER_MASTERED, 0=RESTORE)')
    axes[0].set_xlabel('iteration')
    if traces:
        for cid, rows in sorted(traces.items()):
            xs = [int(r['epoch']) for r in rows]
            ys = [float(r['ema_recall']) if r['ema_recall'] else np.nan
                  for r in rows]
            axes[1].plot(xs, ys, label=f'c{cid}', alpha=0.7)
        axes[1].set_title('EMA recall per class (epoch)')
        axes[1].set_xlabel('epoch')
    axes[1].legend(fontsize=6, ncol=4)
    axes[0].legend(fontsize=6, ncol=4)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'controller_dynamics.png'), dpi=140)
    plt.close(fig)
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run_dir', default=None)
    ap.add_argument('--log_file', default=None)
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--flap_window', type=int, default=200)
    args = ap.parse_args()
    if not args.run_dir and not args.log_file:
        raise SystemExit('need --run_dir or --log_file')
    events = load_events(args.run_dir, args.log_file)
    if not events:
        raise SystemExit('no transition events found')
    os.makedirs(args.out_dir, exist_ok=True)
    summary = dynamics(events, args.flap_window)
    no_trigger = [cid for cid, s in summary.items() if s['enters'] == 0]
    total_enters = sum(s['enters'] for s in summary.values())
    report = {
        'source': args.run_dir or args.log_file,
        'classes_with_events': len(summary),
        'total_enters': total_enters,
        'total_restores': sum(s['restores'] for s in summary.values()),
        'no_trigger_classes': no_trigger,
        'no_trigger_rate': len(no_trigger) / max(len(summary), 1),
        'inactive_controller': total_enters == 0,
        'per_class': summary,
    }
    with open(os.path.join(args.out_dir, 'controller_dynamics.json'), 'w') as f:
        json.dump(report, f, indent=2)
    import csv
    with open(os.path.join(args.out_dir, 'controller_dynamics.csv'), 'w',
              newline='') as f:
        if summary:
            w = csv.DictWriter(f, fieldnames=['class_id'] +
                               list(next(iter(summary.values())).keys()))
            w.writeheader()
            for cid, s in summary.items():
                w.writerow({'class_id': cid, **s})
    traces = per_class_tau_and_recall(args.run_dir) if args.run_dir else None
    plotted = plot_timelines(events, traces, args.out_dir)
    report['plot_saved'] = plotted
    print(json.dumps({k: v for k, v in report.items() if k != 'per_class'},
                     indent=2))
    for cid, s in sorted(summary.items()):
        print(f'  class {cid} ({s["class_name"]}): enters={s["enters"]} '
              f'restores={s["restores"]} flap_rate={s["flap_rate"]:.2f}')


if __name__ == '__main__':
    main()
