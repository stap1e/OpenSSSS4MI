# Offline analysis with the STRICT two-name separation (task book §5/§8):
#
#   observed_future_change      Purely observational: from EXISTING training
#                               logs, correlate per-class EMA audit score at
#                               epoch t with the OBSERVED per-class Dice change
#                               t -> t+H. This is NOT "Mask Advantage" and the
#                               outputs are named accordingly.
#   counterfactual_mask_advantage   Only from Phase-2 paired probe outputs
#                               (run_paired_supervision_probe experiment dirs):
#                               D-branches, estimand aggregation, AUROC of
#                               scores predicting positive advantage,
#                               stratification + bootstrap CIs.
#
# Both modes also compute descriptive utility-cost ratios from mask-control
# runs (gain_per_1k_removed_GT_vox, gain_per_GPU_hour, gain_per_class_transition)
# with the explicit caveat that loss non-linearity/class coupling breaks
# additivity — ratios are reported as descriptive only.
#
# Usage:
#   python semi/experiments/analyze_mask_utility.py --mode observed_future_change \
#       --log_file <run>/log/<exp> --horizons 10 50 --out_dir <dir>
#   python semi/experiments/analyze_mask_utility.py --mode counterfactual_mask_advantage \
#       --probe_dirs <dir1> <dir2> ... --out_dir <dir>
import argparse
import glob
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from semi.experiments.common import statistics as st

TRIGGER_EPOCH_RE = re.compile(
    r'\[TriggerEpoch\] class=(\d+) (\S+) state=(\S+) \|.*'
    r'EMA_recall=([0-9.]+) EMA_error=([0-9.]+).*no_pred_iters=(\d+)')
EVAL_RE = re.compile(
    r'Evaluation: Class \[(\d+) ([^\]]+)\] Dice model: ([0-9.]+), ema: ([0-9.]+)')
EPOCH_RE = re.compile(r'=== .* epoch (\d+) audit summary')


def parse_legacy_log(path):
    """Parse a TMV2 training log into per-epoch per-class EMA scores and Dice."""
    cur_epoch = -1
    ema = {}   # (epoch, cid) -> recall
    dice = {}  # (epoch, cid) -> dice_model
    eval_epoch = -1
    saw_eval_header = False
    with open(path, errors='ignore') as f:
        for line in f:
            m = EPOCH_RE.search(line)
            if m:
                cur_epoch = int(m.group(1))
            m = TRIGGER_EPOCH_RE.search(line)
            if m and cur_epoch >= 0:
                cid = int(m.group(1))
                ema[(cur_epoch, cid)] = float(m.group(4))
                continue
            m = EVAL_RE.search(line)
            if m:
                cid = int(m.group(1))
                dice[(cur_epoch, cid)] = float(m.group(3))
    return ema, dice


def observed_future_change(log_file, horizons, out_dir):
    ema, dice = parse_legacy_log(log_file)
    if not ema or not dice:
        raise SystemExit(f'could not parse TriggerEpoch/Evaluation lines from {log_file}')
    classes = sorted({c for _, c in ema})
    epochs = sorted({e for e, _ in dice})
    rows, cols = [], {'class_id': [], 'epoch': [], 'ema_recall': [],
                      'horizon': [], 'future_dice_change': []}
    for cid in classes:
        for t in epochs:
            if (t, cid) not in ema or (t, cid) not in dice:
                continue
            for H in horizons:
                if (t + H, cid) in dice:
                    cols['class_id'].append(cid)
                    cols['epoch'].append(t)
                    cols['ema_recall'].append(ema[(t, cid)])
                    cols['horizon'].append(H)
                    cols['future_dice_change'].append(
                        dice[(t + H, cid)] - dice[(t, cid)])
                    rows.append((cid, t, H, ema[(t, cid)],
                                 dice[(t + H, cid)] - dice[(t, cid)]))
    os.makedirs(out_dir, exist_ok=True)
    import csv as _csv
    with open(os.path.join(out_dir, 'observed_future_change.csv'), 'w', newline='') as f:
        w = _csv.writer(f)
        w.writerow(['class_id', 'epoch', 'horizon', 'ema_recall', 'future_dice_change'])
        w.writerows(rows)
    summary = {'mode': 'observed_future_change', 'log_file': log_file,
               'n_points': len(rows), 'classes': classes,
               'NOTE': ('observational association only; NOT counterfactual '
                        'Mask Advantage (no intervention was applied)')}
    for H in horizons:
        xs = [r[3] for r in rows if r[2] == H]
        ys = [r[4] for r in rows if r[2] == H]
        rho = st.spearman(xs, ys)
        summary[f'spearman_h{H}'] = rho
        for cid in classes:
            xs_c = [r[3] for r in rows if r[2] == H and r[0] == cid]
            ys_c = [r[4] for r in rows if r[2] == H and r[0] == cid]
            if len(xs_c) >= 5:
                summary[f'spearman_h{H}_class{cid}'] = st.spearman(xs_c, ys_c)
    with open(os.path.join(out_dir, 'observed_future_change.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    return summary


def _load_probe_dir(d):
    p = os.path.join(d, 'experiment_summary.json')
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)


def counterfactual(probe_dirs, out_dir, boot=2000):
    records = []  # per (probe class, probe run) estimand rows
    for d in probe_dirs:
        s = _load_probe_dir(d)
        if not s or 'estimands' not in s:
            continue
        for cid, est in s['estimands'].items():
            if est.get('status') != 'OK':
                continue
            records.append({'probe_dir': d, 'class_id': int(cid), **{
                k: est[k] for k in ('mask_advantage', 'G_L', 'G_U',
                                    'interaction', 'maintenance_gain')}})
    if not records:
        raise SystemExit('no complete estimands found in probe dirs')
    os.makedirs(out_dir, exist_ok=True)
    import csv as _csv
    with open(os.path.join(out_dir, 'counterfactual_mask_advantage.csv'), 'w',
              newline='') as f:
        w = _csv.DictWriter(f, fieldnames=list(records[0].keys()))
        w.writeheader()
        w.writerows(records)

    adv = np.array([r['mask_advantage'] for r in records])
    mean, lo, hi = st.paired_bootstrap_ci(adv, n_boot=boot)
    # AUROC: does the OBSERVED t0 state predict positive counterfactual advantage?
    # t0 dice under L-on/U-on (branch L1_U1) as the score proxy where available
    scores, labels = [], []
    for d in probe_dirs:
        s = _load_probe_dir(d)
        if not s:
            continue
        for cid, est in s['estimands'].items():
            if est.get('status') != 'OK':
                continue
            t0 = s.get('branches', {}).get('L1_U1', {})
            score = t0.get('probe_dice_t0', {}).get(cid)
            if score is None:
                continue
            scores.append(float(score))
            labels.append(1.0 if est['mask_advantage'] > 0 else 0.0)
    summary = {
        'mode': 'counterfactual_mask_advantage',
        'n_records': len(records), 'n_probe_dirs': len(probe_dirs),
        'mask_advantage_mean': mean,
        'mask_advantage_ci95_bootstrap': [lo, hi],
        'mask_advantage_positive_rate': float((adv > 0).mean()),
        'NOTE': ('finite-step paired-fork estimates; pairing label recorded in '
                 'each probe dir branch_manifest.json; single-fork estimates '
                 'carry seed/case noise — replicate forks before strong claims'),
    }
    if len(scores) >= 5 and len(set(labels)) == 2:
        summary['auroc_t0dice_predicts_positive_advantage'] = st.auroc(scores, labels)
        summary['auroc_note'] = ('descriptive ranking quality; NOT a calibrated '
                                 'guarantee (voxel correlation caveat applies)')
    for cid in sorted({r['class_id'] for r in records}):
        sub = np.array([r['mask_advantage'] for r in records if r['class_id'] == cid])
        m, l, h = st.paired_bootstrap_ci(sub, n_boot=min(boot, 1000))
        summary[f'class{cid}_advantage_mean_ci'] = [m, l, h]
    with open(os.path.join(out_dir, 'counterfactual_mask_advantage.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    return summary


def utility_cost(mask_run_dirs, out_dir):
    """Descriptive utility-cost table from Phase-1 mask-control run dirs."""
    rows = []
    for d in mask_run_dirs:
        s = _load_probe_dir(d)
        if not s:
            continue
        import csv as _csv
        it = os.path.join(d, 'per_iteration_metrics.csv')
        removed = wall = None
        if os.path.exists(it):
            with open(it) as f:
                r = list(_csv.DictReader(f))
            if r:
                removed = sum(int(float(x['removed_gt_vox_total'])) for x in r)
        removed = removed or 0
        md = s.get('best_mdice_ema', s.get('best_mdice'))
        rows.append({'run': d, 'mask_mode': s.get('mask_mode', ''),
                     'controller_status': s.get('controller_status'),
                     'best_mdice': md,
                     'enter_events': s.get('enter_events'),
                     'removed_gt_voxels': removed,
                     'wall_time_sec': s.get('wall_time_sec')})
    base = next((r for r in rows if r['mask_mode'] in ('nomask', 'trigger_fixed')),
                None)
    if base and base['best_mdice'] is not None:
        for r in rows:
            if r['best_mdice'] is None:
                continue
            gain = r['best_mdice'] - base['best_mdice']
            r['gain_vs_control'] = gain
            r['gain_per_1k_removed_GT_vox'] = (
                gain / (r['removed_gt_voxels'] / 1000.0)
                if r['removed_gt_voxels'] else None)
            r['gain_per_GPU_hour'] = (
                gain / (r['wall_time_sec'] / 3600.0) if r['wall_time_sec'] else None)
            r['gain_per_class_transition'] = (
                gain / r['enter_events'] if r['enter_events'] else None)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, 'utility_cost.csv'), 'w') as f:
        if rows:
            import csv as _csv
            w = _csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    return {'n_runs': len(rows),
            'CAVEAT': ('loss non-linearity and inter-class coupling make these '
                       'ratios NON-additive descriptive statistics, not '
                       'optimization-value prices')}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--mode', required=True,
                    choices=['observed_future_change',
                             'counterfactual_mask_advantage', 'utility_cost'])
    ap.add_argument('--log_file', default=None,
                    help='legacy TMV2 training log (observed mode). Glob OK.')
    ap.add_argument('--probe_dirs', nargs='*', default=[])
    ap.add_argument('--mask_run_dirs', nargs='*', default=[])
    ap.add_argument('--horizons', type=int, nargs='+', default=[10, 50])
    ap.add_argument('--out_dir', required=True)
    args = ap.parse_args()
    if args.mode == 'observed_future_change':
        logs = sorted(glob.glob(args.log_file)) if args.log_file else []
        results = []
        for lg in logs:
            results.append(observed_future_change(lg, args.horizons, args.out_dir))
        for r in results:
            print(json.dumps({k: v for k, v in r.items() if k != 'classes'},
                             indent=2))
    elif args.mode == 'counterfactual_mask_advantage':
        print(json.dumps(counterfactual(args.probe_dirs, args.out_dir), indent=2))
    else:
        print(json.dumps(utility_cost(args.mask_run_dirs, args.out_dir), indent=2))


if __name__ == '__main__':
    main()
