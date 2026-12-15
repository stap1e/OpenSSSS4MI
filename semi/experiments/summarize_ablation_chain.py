# Summarize the TriggerMatchV2 parameter-ablation chain (legacy TMV2 logs).
# Walks <root>/TriggerMatchV2/Ep*/thresh*/log/*, parses per run:
#   status (Training-time line / latest.pth epoch), best & final mDice
#   (model/ema), enter/restore counts, per-class enter counts, wall time,
#   first-trigger epoch. Emits CSV + markdown to ablation/.
# Usage:
#   python semi/experiments/summarize_ablation_chain.py \
#       --root ./checkpoints/TMV2_ablation \
#       --baseline-glob './checkpoints/V2_2/TriggerMatchV2/Ep75bs4_flare22_seed*_label10/thresh0.95_*/log/*' \
#       --out ablation
import argparse
import csv
import glob
import os
import re
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

EVAL_RE = re.compile(r'MeanDice model: ([0-9.]+), ema: ([0-9.]+)')
ENTER_RE = re.compile(r'\[TriggerTransition\].*?class=(\d+) (\S+) action=ENTER_MASTERED')
RESTORE_RE = re.compile(r'action=RESTORE_LABELED')
TRAIN_TIME_RE = re.compile(r'Training time: ([0-9.]+)s')
EPOCH_HDR_RE = re.compile(r'===> Epoch: (\d+)/')


def parse_log(path):
    best_m = best_e = 0.0
    last_m = last_e = None
    last_epoch_hdr = -1
    enters, restores = 0, 0
    per_class = {}
    first_enter_epoch = None
    train_time = None
    try:
        with open(path, errors='ignore') as f:
            for line in f:
                m = EPOCH_HDR_RE.search(line)
                if m:
                    last_epoch_hdr = int(m.group(1))
                m = EVAL_RE.search(line)
                if m:
                    last_m, last_e = float(m.group(1)), float(m.group(2))
                    best_m, best_e = max(best_m, last_m), max(best_e, last_e)
                if 'action=ENTER_MASTERED' in line:
                    enters += 1
                    mm = ENTER_RE.search(line)
                    if mm:
                        per_class[mm.group(2)] = per_class.get(mm.group(2), 0) + 1
                    if first_enter_epoch is None:
                        first_enter_epoch = last_epoch_hdr
                elif RESTORE_RE.search(line):
                    restores += 1
                m = TRAIN_TIME_RE.search(line)
                if m:
                    train_time = float(m.group(1))
    except OSError:
        pass
    return dict(best_mdice=best_m, best_mdice_ema=best_e,
                final_mdice=last_m, final_mdice_ema=last_e,
                enters=enters, restores=restores, per_class=per_class,
                first_enter_epoch=first_enter_epoch,
                train_hours=round(train_time / 3600, 2) if train_time else None,
                finished=train_time is not None)


def epoch_of(latest):
    import torch
    try:
        c = torch.load(latest, map_location='cpu', weights_only=False)
        return int(c.get('epoch', -1))
    except Exception:
        return None


def collect(root):
    rows = []
    for log in sorted(glob.glob(os.path.join(root, 'TriggerMatchV2', 'Ep*',
                                              'thresh*', 'log', '*'))):
        if 'events.out' in log:
            continue
        run_dir = os.path.dirname(os.path.dirname(log))   # thresh* run dir
        ep_dir = os.path.basename(os.path.dirname(run_dir))  # Ep{E}bs{b}_... dir
        m = re.findall(r'Ep\d+bs\d+_(\w+?)_seed(\d+)_label\d+', ep_dir)
        if not m:
            continue  # run_stamp logs / unrelated dirs
        r = parse_log(log)
        variant_dir = os.path.basename(run_dir)
        latest = os.path.join(run_dir, 'latest.pth')
        r.update(
            variant=variant_dir.split('thresh0.95_')[-1],
            epoch_dir=ep_dir,
            ds_seed=m[0],
            ckpt_epoch=epoch_of(latest) if os.path.exists(latest) else None,
            log=log)
        rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', default=os.path.join(os.environ.get("OPENSSSS_CKPT") or os.path.abspath("checkpoints"), 'TMV2_ablation'))
    ap.add_argument('--baseline-glob', default=None,
                    help='optional legacy-log glob for baseline comparison rows '
                         '(e.g. the V2_2 FLARE10 enter0.95 runs)')
    ap.add_argument('--out', default='ablation')
    args = ap.parse_args()

    rows = collect(args.root)
    tag = ''
    if args.baseline_glob:
        for log in sorted(glob.glob(args.baseline_glob)):
            if 'events.out' in log or not os.path.isfile(log):
                continue
            r = parse_log(log)
            r.update(variant='BASELINE_' + os.path.basename(log),
                     epoch_dir=os.path.basename(os.path.dirname(
                         os.path.dirname(os.path.dirname(os.path.dirname(log))))),
                     ds_seed=('?', '?'), ckpt_epoch=None, log=log)
            rows.append(r)

    rows.sort(key=lambda r: (r['ds_seed'][0], r['ds_seed'][1], r['variant']))
    os.makedirs(args.out, exist_ok=True)
    csv_path = os.path.join(args.out, 'TriggerAblation_chain_summary.csv')
    md_path = os.path.join(args.out, 'TriggerAblation_chain_summary.md')

    cols = ['variant', 'ds_seed', 'finished', 'ckpt_epoch', 'best_mdice',
            'best_mdice_ema', 'final_mdice', 'final_mdice_ema', 'enters',
            'restores', 'first_enter_epoch', 'train_hours', 'top_churn_classes', 'log']
    with open(csv_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore')
        w.writeheader()
        for r in rows:
            churn = sorted(r['per_class'].items(), key=lambda kv: -kv[1])[:5]
            r2 = dict(r)
            r2['ds_seed'] = f'{r["ds_seed"][0]}_s{r["ds_seed"][1]}'
            r2['finished'] = 'YES' if r['finished'] else (
                'PARTIAL' if r['ckpt_epoch'] is not None else 'CRASHED/EMPTY')
            r2['top_churn_classes'] = ';'.join(f'{c}:{n}' for c, n in churn)
            w.writerow(r2)

    with open(md_path, 'w') as f:
        f.write('# TriggerAblation 链结果汇总（自动生成）\n\n')
        f.write(f'root: `{args.root}` · runs found: {len(rows)}\n\n')
        f.write('| variant | dataset_seed | status | best mDice (model/ema) | '
                'enters/restores | top churn | h |\n')
        f.write('|---|---|---|---|---|---|---|\n')
        for r in rows:
            status = 'DONE' if r['finished'] else (
                f'PARTIAL(ep{r["ckpt_epoch"]})' if r['ckpt_epoch'] is not None
                else 'CRASHED')
            churn = sorted(r['per_class'].items(), key=lambda kv: -kv[1])[:4]
            f.write(f"| {r['variant']} | {r['ds_seed'][0]}_s{r['ds_seed'][1]} "
                    f"| {status} | {r['best_mdice']:.3f} / {r['best_mdice_ema']:.3f} "
                    f"| {r['enters']}/{r['restores']} "
                    f"| {', '.join(f'{c}·{n}' for c, n in churn)} "
                    f"| {r['train_hours'] or ''} |\n")
        f.write('\n> 单 seed 结果，无 ±；enters/restores 为整 run 累计。'
                'CRASHED = 目录存在但无 checkpoint。\n')
    print(f'wrote {csv_path} and {md_path} ({len(rows)} runs)')
    for r in rows:
        print(f"  {r['variant']:<55} {r['ds_seed'][0]:<8} "
              f"{'DONE' if r['finished'] else 'PARTIAL':<7} "
              f"mdice={r['best_mdice']:.3f}/{r['best_mdice_ema']:.3f} "
              f"enters={r['enters']} restores={r['restores']}")


if __name__ == '__main__':
    main()
