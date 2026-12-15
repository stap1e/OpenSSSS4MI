#!/usr/bin/env python
# umech_v2_smoke_arms.py — the 12-iteration smoke of SELECTED arms with the
# current code, into the throwaway root (/tmp/umech_v2_smoke; the
# real checkpoint root is never touched). The complete smoke of every arm is
# `bash semi/scripts/run_umech_v2.sh --smoke [GPU]`; this one is for arms whose
# smoke predates a code fix and whose real launch is still ahead.
#
#   python semi/experiments/umech_v2_smoke_arms.py \
#       --gpu 0 --arms U4-C,U4-D,T1,T2,T3,T4,T5,T6
import argparse
import json
import os
import shutil
import subprocess
import sys
import time

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from semi.experiments import umech_v2_arms as A  # noqa: E402
from semi.experiments import umech_v2_dispatch as D  # noqa: E402


def gpu_used(gpu):
    out = subprocess.run(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits',
                          '-i', str(gpu)], capture_output=True, text=True, timeout=20).stdout
    return int(out.strip().splitlines()[0])


def checks(arm, run):
    """What the smoke must show for this arm type."""
    out = {}
    try:
        g = pd.read_csv(os.path.join(run, 'mech_grad.csv'))
    except (OSError, ValueError, pd.errors.EmptyDataError):
        g = None
    if g is not None and len(g):
        for c in ('cos_u_hard', 'norm_ratio_u_hard'):
            if c in g:
                v = pd.to_numeric(g[c], errors='coerce').dropna()
                out[c] = dict(n=int(len(v)), vmin=float(v.min()) if len(v) else None,
                              vmax=float(v.max()) if len(v) else None)
        for c in ('soft_max_prob', 'soft_kl_hard', 'feat_sim', 'feat_var', 'grad_cos_after', 'lambda_eff'):
            if c in g:
                out[c + '_mean'] = float(pd.to_numeric(g[c], errors='coerce').mean())
    for name in ('mech_targets_epoch.csv', 'v2_corruption_epoch.csv'):
        p = os.path.join(run, name)
        if os.path.exists(p):
            try:
                t = pd.read_csv(p)
                out[name] = {c: float(pd.to_numeric(t[c], errors='coerce').mean())
                             for c in t.columns if c in ('soft_max_prob', 'soft_kl_hard', 'coverage_actual',
                                                         'changed_rate', 'fg_changed_rate', 'bg_changed_rate')}
            except (OSError, ValueError, pd.errors.EmptyDataError):
                pass
    try:
        it = pd.read_csv(os.path.join(run, 'per_iteration_metrics.csv'))
        lr = pd.to_numeric(it['lr'], errors='coerce').dropna()
        out['lr'] = dict(first=float(lr.iloc[0]), last=float(lr.iloc[-1]), min=float(lr.min()), max=float(lr.max()))
        out['epochs'] = sorted(set(pd.to_numeric(it['epoch'], errors='coerce').dropna().astype(int)))
        out['iters'] = int(len(it))
    except (OSError, ValueError, KeyError, pd.errors.EmptyDataError):
        pass
    try:
        s = json.load(open(os.path.join(run, 'experiment_summary.json')))
        out['status'] = s.get('status'); out['final_epoch'] = s.get('final_epoch')
    except (OSError, ValueError):
        out['status'] = None
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--gpu', type=int, required=True)
    ap.add_argument('--arms', required=True, help='comma-separated arm IDs')
    ap.add_argument('--busy-mib', type=int, default=2000)
    a = ap.parse_args()
    if a.gpu in A.REFUSED_GPUS:
        sys.exit(f'REFUSED: GPU {a.gpu} carries a production chain.')
    used = gpu_used(a.gpu)
    if used > a.busy_mib:
        sys.exit(f'REFUSED: GPU {a.gpu} already uses {used} MiB (a smoke needs the whole card).')
    arms = {x.id: x for x in A.training_arms()}
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(a.gpu), SEMIORGAN_CACHE_GB='20',
               TMPDIR=os.getenv("TMPDIR", "/tmp"), OMP_NUM_THREADS='4', MKL_NUM_THREADS='4')
    log_dir = os.path.join(D.SMOKE_ROOT, 'logs')
    os.makedirs(log_dir, exist_ok=True)
    results = {}
    for aid in filter(None, a.arms.split(',')):
        arm = arms[aid]
        cmd, run = D.smoke_command(arm, a.gpu)
        if os.path.isdir(run):                       # keep the earlier smoke for the record
            shutil.move(run, run + f'_old_{time.strftime("%H%M%S")}')
        exp = cmd[cmd.index('--exp') + 1]
        log = os.path.join(log_dir, f'resmoke_{aid}.log')
        t0 = time.time()
        with open(log, 'w') as fh:
            rc = subprocess.run(cmd, cwd=A.PROJECT_ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT).returncode
        res = checks(arm, run)
        res.update(rc=rc, seconds=round(time.time() - t0, 1), log=log)
        results[aid] = res
        print(f'== {aid} ({exp}): rc={rc} status={res.get("status")} {res["seconds"]} s', flush=True)
        print('   ' + json.dumps(res, default=str), flush=True)
    # a 12-iteration smoke ends through the safety stop (status 'max_iterations=12'); a
    # complete run ends with 'completed'. A cosine outside [-1, 1] is a failure whatever else.
    bad = [k for k, v in results.items()
           if v['rc'] != 0 or not str(v.get('status', '')).startswith(('completed', 'max_iterations'))
           or (v.get('cos_u_hard', {}).get('vmin') is not None
               and (v['cos_u_hard']['vmin'] < -1.000001 or v['cos_u_hard']['vmax'] > 1.000001))]
    print('SMOKE OK' if not bad else 'SMOKE FAILED: ' + ', '.join(bad))
    json.dump(dict(when=time.strftime('%F %T'), gpu=a.gpu, results=results),
              open(os.path.join(log_dir, f'resmoke_{time.strftime("%Y%m%d_%H%M%S")}.json'), 'w'), indent=1, default=str)
    return 0 if not bad else 1


if __name__ == '__main__':
    sys.exit(main())
