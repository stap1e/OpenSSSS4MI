#!/usr/bin/env python
"""Compare classification-head arms at an equal pseudo-label acceptance rate.

Stage 2 of docs/SCD_HEAD_STAGE1_EXPERIMENTS.md. After the threshold sweep of
scripts/run_scd_head_ablation.sh (--thresholds), an arm has one run per threshold. This
script reads the launcher's summaries (<ckpt-root>/summaries/*.json) and each run's
epoch_metrics.csv, takes the acceptance rate of a run as the mean of the per-epoch
teacher `select_rate`, and compares every arm with a reference run of the same seed
(default: A0 at the dataset YAML's threshold):

  fixed threshold  the arm's run at the reference threshold, when it exists
  nearest          the arm's swept run whose acceptance rate is closest to the reference's
  interpolated     the point on the line between the two swept runs that bracket the
                   reference rate (reported only when two runs bracket it)

A difference to the reference that persists under `nearest` / `interpolated` is not
explained by the number of accepted pseudo-labels; one that shrinks there is.

Pure Python: no torch, no GPU.
"""
import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.scd_arms import exp_name, normalize_head  # noqa: E402

DICE = {'ema': 'best_mdice_ema', 'model': 'best_mdice_model'}


def find_epoch_metrics(ckpt_root, summary, exp):
    """epoch_metrics.csv of a run: where the summary says it was written, else by run-directory name."""
    recorded = Path(summary.get('cp_path', '')) / 'epoch_metrics.csv'
    if recorded.is_file():
        return recorded
    hits = sorted((Path(ckpt_root) / 'FixMatchSCD').glob(f'*/thresh*_{exp}/epoch_metrics.csv'))
    return hits[0] if len(hits) == 1 else None


def load_run(ckpt_root, head, dataset, seed, scale, thresh):
    """Rates and Dice of one run, or None when its summary or epoch_metrics.csv is missing."""
    exp = exp_name(head, dataset, seed, scale, thresh)
    try:
        summary = json.loads((Path(ckpt_root) / 'summaries' / f'{exp}.json').read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None
    csv_path = find_epoch_metrics(ckpt_root, summary, exp)
    if csv_path is None:
        return None
    with csv_path.open(newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    # A resumed epoch can be written twice: keep its last line.
    by_epoch = {int(r['epoch']): r for r in rows if r.get('select_rate') not in (None, '')}
    if not by_epoch:
        return None
    epochs = sorted(by_epoch)
    rates = [float(by_epoch[e]['select_rate']) for e in epochs]
    foreground = [float(by_epoch[e].get('select_fg_share') or 0.0) for e in epochs]
    accepted = sum(rates)
    return {
        'thresh': thresh,
        'rate_mean': statistics.fmean(rates),
        'rate_last': rates[-1],
        'fg_mean': sum(r * f for r, f in zip(rates, foreground)) / accepted if accepted else 0.0,
        'dice': {k: summary.get(v) for k, v in DICE.items()},
        'epochs': f"{summary.get('epochs_completed', 0)}/{summary.get('total_epochs', 0)}",
    }


def match(runs, reference_rate):
    """(nearest run, interpolated point or None). No extrapolation beyond the swept rates."""
    runs = sorted(runs, key=lambda r: r['rate_mean'])
    nearest = min(runs, key=lambda r: abs(r['rate_mean'] - reference_rate))
    if nearest['rate_mean'] == reference_rate:
        return nearest, nearest
    below = [r for r in runs if r['rate_mean'] < reference_rate]
    above = [r for r in runs if r['rate_mean'] > reference_rate]
    if not below or not above:
        return nearest, None
    lo, hi = below[-1], above[0]
    t = (reference_rate - lo['rate_mean']) / (hi['rate_mean'] - lo['rate_mean'])
    dice = {k: None if lo['dice'][k] is None or hi['dice'][k] is None
            else lo['dice'][k] + t * (hi['dice'][k] - lo['dice'][k]) for k in DICE}
    return nearest, {'thresh': f'{lo["thresh"]}..{hi["thresh"]}', 'rate_mean': reference_rate, 'dice': dice}


def delta(value, reference):
    return None if value is None or reference is None else value - reference


def fmt(value, digits=4):
    return '-' if value is None else f'{value:.{digits}f}'


def mean_std(values, digits=4):
    values = [v for v in values if v is not None]
    if not values:
        return '-'
    if len(values) == 1:
        return f'{values[0]:.{digits}f}'
    return f'{statistics.mean(values):.{digits}f} ± {statistics.stdev(values):.{digits}f}'


def parse_thresholds(text):
    thresholds = []
    for token in (t.strip() for t in text.split(',')):
        if not token or token.lower() == 'yaml':
            thresholds.append(None)
        else:
            value = float(token)
            if not 0.0 < value <= 1.0:
                raise argparse.ArgumentTypeError(f'threshold {token} must lie in (0, 1] or be "yaml"')
            thresholds.append(value)
    return thresholds


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--ckpt-root', default='./checkpoints/SCD_Head',
                        help='Launcher root; summaries are read from <ckpt-root>/summaries (default: %(default)s).')
    parser.add_argument('--dataset', default='FLARE10', help='Dataset alias the launcher ran on (default: %(default)s).')
    parser.add_argument('--seeds', default='2026', help='Comma-separated seeds; matching is done per seed (default: %(default)s).')
    parser.add_argument('--arms', default='A1,A2,A3', help='Arms compared with the reference.')
    parser.add_argument('--thresholds', default='yaml,0.8,0.9,0.98,0.99',
                        help='Swept thresholds; "yaml" is the dataset YAML\'s (default: %(default)s).')
    parser.add_argument('--scale', type=float, default=8.0, help='Starting scale passed to the launcher.')
    parser.add_argument('--reference', type=normalize_head, default='A0',
                        help='Arm every other arm is compared with (ID or name, default: %(default)s).')
    parser.add_argument('--reference-thresh', default='yaml',
                        help='Threshold of the reference runs: "yaml" or a number (default: %(default)s).')
    parser.add_argument('--out', default=None, help='Markdown report (default: <ckpt-root>/scd_acceptance_match_<dataset>.md).')
    args = parser.parse_args(argv)

    seeds = [s.strip() for s in args.seeds.split(',') if s.strip()]
    arms = [normalize_head(a) for a in args.arms.split(',') if a.strip()]
    thresholds = parse_thresholds(args.thresholds)
    reference_thresh = parse_thresholds(args.reference_thresh)[0]
    # The reference threshold is always loaded, also when the sweep does not include it.
    loaded = thresholds if reference_thresh in thresholds else [reference_thresh, *thresholds]
    runs = {}  # (head, seed, thresh) -> run or None
    for seed in seeds:
        for head in [args.reference, *arms]:
            for thresh in loaded:
                runs[(head, seed, thresh)] = load_run(args.ckpt_root, head, args.dataset, seed, args.scale, thresh)

    def deltas(run, reference):
        return {k: delta(run['dice'][k], reference['dice'][k]) for k in DICE} if run and reference else {k: None for k in DICE}

    lines = [
        f'# Acceptance-rate match: {args.dataset} (reference {args.reference}'
        f'{" @ yaml" if reference_thresh is None else f" @ {reference_thresh:g}"}, scale init {args.scale:g})', '',
        'Acceptance rate = mean over epochs of the teacher\'s per-epoch `select_rate` (epoch_metrics.csv). '
        'ΔDice is against the reference run of the same seed.', '',
        '## Runs', '',
        '| Arm | Seed | Thresh | Accept. rate (mean) | Accept. rate (last) | FG share | Best mDice (EMA) | Best mDice (Model) | Epochs |',
        '| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |',
    ]
    for seed in seeds:
        for head in [args.reference, *arms]:
            for thresh in loaded:
                run = runs[(head, seed, thresh)]
                if run is None:
                    lines.append(f'| {head} | {seed} | {thresh if thresh is not None else "yaml"} | - | - | - | - | - | MISSING |')
                    continue
                lines.append('| {} | {} | {} | {} | {} | {} | {} | {} | {} |'.format(
                    head, seed, thresh if thresh is not None else 'yaml', fmt(run['rate_mean'], 3), fmt(run['rate_last'], 3),
                    fmt(run['fg_mean'], 3), fmt(run['dice']['ema']), fmt(run['dice']['model']), run['epochs']))

    comparisons = {head: [] for head in arms}  # per seed: dict of the three comparisons
    for head in arms:
        for seed in seeds:
            reference = runs[(args.reference, seed, reference_thresh)]
            swept = [r for r in (runs[(head, seed, t)] for t in thresholds) if r is not None]
            row = {'seed': seed, 'reference': reference, 'fixed': runs[(head, seed, reference_thresh)],
                   'nearest': None, 'interpolated': None}
            if reference and swept:
                row['nearest'], row['interpolated'] = match(swept, reference['rate_mean'])
            comparisons[head].append(row)

    for title, key, note in (
            ('Fixed reference threshold', 'fixed',
             'The arm at the reference threshold: what a plain comparison would show.'),
            ('Matched acceptance rate', 'nearest',
             'Nearest swept run of the arm, and the interpolation between the two runs that bracket the '
             'reference rate (blank: the sweep does not bracket it).')):
        lines += ['', f'## {title}', '', note, '',
                  '| Arm | Seed | Thresh | Accept. rate | Ref. rate | ΔDice (EMA) | ΔDice (Model) |' +
                  (' Interp. ΔDice (EMA) | Interp. ΔDice (Model) |' if key == 'nearest' else ''),
                  '| :--- | :---: | :---: | :---: | :---: | :---: | :---: |' +
                  (' :---: | :---: |' if key == 'nearest' else '')]
        for head in arms:
            for row in comparisons[head]:
                run, reference = row[key], row['reference']
                if not reference:
                    lines.append('| ' + ' | '.join([head, row['seed'], 'reference missing'] + ['-'] * (6 if key == 'nearest' else 4)) + ' |')
                    continue
                d = deltas(run, reference)
                cells = [head, row['seed'], 'yaml' if run and run['thresh'] is None else str(run['thresh']) if run else '-',
                         fmt(run['rate_mean'], 3) if run else '-', fmt(reference['rate_mean'], 3), fmt(d['ema']), fmt(d['model'])]
                if key == 'nearest':
                    di = deltas(row['interpolated'], reference)
                    cells += [fmt(di['ema']), fmt(di['model'])]
                lines.append('| ' + ' | '.join(cells) + ' |')

    lines += ['', '## Across seeds: mean ± std of ΔDice to the reference', '',
              '| Arm | Seeds | Fixed: ΔDice (EMA) | Fixed: ΔDice (Model) | Nearest: ΔDice (EMA) | Nearest: ΔDice (Model) '
              '| Interp.: ΔDice (EMA) | Interp.: ΔDice (Model) |',
              '| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |']
    for head in arms:
        rows = comparisons[head]
        picked = {key: [deltas(row[key], row['reference']) for row in rows if row[key] and row['reference']]
                  for key in ('fixed', 'nearest', 'interpolated')}
        lines.append('| {} | {} | {} | {} | {} | {} | {} | {} |'.format(
            head, sum(1 for row in rows if row['nearest'] and row['reference']),
            *[mean_std([d[k] for d in picked[key]]) for key in ('fixed', 'nearest', 'interpolated') for k in ('ema', 'model')]))

    text = '\n'.join(lines) + '\n'
    out = Path(args.out) if args.out else Path(args.ckpt_root) / f'scd_acceptance_match_{args.dataset}.md'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding='utf-8')
    print(text)
    print(f'Report saved to: {out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
