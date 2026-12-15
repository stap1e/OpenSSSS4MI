#!/usr/bin/env python
"""umech_v2_after_arm.py — offline passes of Research Task V2 as soon as a training arm completes.

For every training arm whose run has completed (experiment_summary.json: status completed, final
epoch) and that is not yet in results/u_gain_mechanisms_v2/offline/final_quality.csv:
  1. final-checkpoint quality + HD95 of the EMA model (whole validation set, 20 cases; about 13 min)
  2. representation geometry of the EMA model at the final checkpoint (a few seconds)
  3. rebuild of the tables, figures, records and reports (umech_v2_analyze.py)

The passes read checkpoints only: nothing is written into a run directory, no optimizer, no
training. They run on GPUs 0 1 2 only (never 5 / 6, which carry the production chains), under a
4.5 GB memory cap next to one training run, and only on a GPU whose training run has more than
SAFE_MIN minutes left: the dispatcher launches its next arm only on a GPU with little memory in
use, so a pass must not sit on a GPU whose run is about to end. One pass at a time; at most three
attempts per arm; nothing is killed.

  python semi/scripts/umech_v2_after_arm.py [--once] [--dry-run]
"""
import argparse
import csv
import json
import os
import re
import subprocess
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
sys.path.insert(0, ROOT)

from semi.experiments import umech_v2_arms as A          # noqa: E402
from semi.experiments import umech_v2_dispatch as D     # noqa: E402

PY_GPU = sys.executable   # torch + CUDA
PY_ANA = sys.executable            # analysis pipeline (pandas, openpyxl)
OFF = os.path.join(A.OUT_DIR, 'offline')
LOGS = os.path.join(A.OUT_DIR, 'logs')
LOG = os.path.join(LOGS, 'after_arm.log')
FAILS = os.path.join(LOGS, 'after_arm_failures.json')
GPUS = (0, 1, 2)                 # 5 / 6 carry the production chains
MEM_GB = 4.5                     # the whole-volume score map alone needs 2.14 GiB
MIN_PER_EPOCH = 4.7              # measured 4.45-4.5 min per epoch, with margin
SAFE_MIN = 30                    # the quality pass takes about 13.5 min
BUSY_CAP_MIB = 18500             # a training run peaks at about 17-18 GB; above this no pass is added
MAX_ATTEMPTS = 3


def say(msg):
    line = f'[{time.strftime("%F %T")}] {msg}'
    print(line, flush=True)
    with open(LOG, 'a') as fh:
        fh.write(line + '\n')


def trainings():
    """{gpu: dict(pid, exp, elapsed_seconds)} of the live train_u_mech.py processes."""
    me, out = os.getpid(), {}
    try:
        with open('/proc/uptime') as fh:
            uptime = float(fh.read().split()[0])
    except (OSError, ValueError):
        return out
    hz = os.sysconf('SC_CLK_TCK')
    for d in os.listdir('/proc'):
        if not d.isdigit() or int(d) == me:
            continue
        try:
            with open(f'/proc/{d}/cmdline', 'rb') as fh:
                cmd = fh.read().split(b'\0')
            if not any(b'train_u_mech.py' in x for x in cmd):     # the element is the script PATH
                continue
            if b'--exp' not in cmd or b'--device' not in cmd:
                continue
            with open(f'/proc/{d}/stat') as fh:
                start_ticks = int(fh.read().rsplit(')', 1)[1].split()[19])
            exp = cmd[cmd.index(b'--exp') + 1].decode(errors='ignore')
            dev = cmd[cmd.index(b'--device') + 1].decode(errors='ignore')
        except (OSError, ValueError, IndexError):
            continue
        if not dev.startswith('cuda:'):
            continue
        g = int(dev.split(':')[-1])
        # the DataLoader workers carry the same command line: keep the oldest process of a GPU
        elapsed = uptime - start_ticks / hz
        if g not in out or elapsed > out[g]['elapsed']:
            out[g] = dict(pid=int(d), exp=exp, elapsed=elapsed)
    return out


def start_epoch(arm):
    """First epoch the arm trains (U6-T branches continue from a fork checkpoint)."""
    if '--init_checkpoint' in arm.argv:
        m = re.search(r'fork_ep(\d+)\.pth$', arm.argv[arm.argv.index('--init_checkpoint') + 1])
        if m:
            return int(m.group(1))
    return 0


def remaining_min(arm, elapsed_sec):
    """Rough time left for a run of this arm that has been running for elapsed_sec."""
    minutes = (D.expected_end_epoch(arm) + 1 - start_epoch(arm)) * MIN_PER_EPOCH
    return minutes - elapsed_sec / 60.0


def safe_gpu():
    """GPU whose training run has the most time left (at least SAFE_MIN); None if there is none."""
    by_exp = {D.exp_of(a): a for a in A.training_arms()}
    live = trainings()
    best, best_rem = None, -1.0
    for g in GPUS:
        t = live.get(g)
        if not t:
            continue                              # idle or between two arms: a launch may be due here
        _, used = D.gpu_free(g, 0)
        if used is None or used > BUSY_CAP_MIB:
            continue
        arm = by_exp.get(t['exp'])
        if arm is None or t['elapsed'] < 600:
            continue
        rem = remaining_min(arm, t['elapsed'])
        if rem < SAFE_MIN:
            continue
        if rem > best_rem:
            best, best_rem = g, rem
    return best


def evaluated(aid):
    p = os.path.join(OFF, 'final_quality.csv')
    if not os.path.exists(p):
        return False
    try:
        with open(p) as fh:
            rows = [r for r in csv.DictReader(fh) if r.get('arm') == aid]
    except (OSError, ValueError):
        return False
    return any(r.get('status') == 'completed' and r.get('n_cases') in ('20', '20.0') for r in rows)


def run(cmd, log_name):
    path = os.path.join(LOGS, log_name)
    with open(path, 'a') as fh:
        fh.write(f'\n[{time.strftime("%F %T")}] {" ".join(cmd)}\n')
        fh.flush()
        rc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=ROOT).returncode
    return rc


def fails():
    try:
        with open(FAILS) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return {}


def note_fail(aid, what):
    f = fails()
    f.setdefault(aid, []).append(dict(when=time.strftime('%F %T'), what=what))
    with open(FAILS, 'w') as fh:
        json.dump(f, fh, indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--once', action='store_true', help='handle at most one arm, then exit')
    ap.add_argument('--dry-run', action='store_true', help='print what would be done')
    ap.add_argument('--no-rebuild', action='store_true', help='do not rebuild the reports after a pass')
    a = ap.parse_args()
    os.makedirs(LOGS, exist_ok=True)
    os.makedirs(OFF, exist_ok=True)
    say(f'watcher started (pid {os.getpid()})')
    while True:
        arms = A.training_arms()
        todo = [x for x in arms if D.is_done(x) and not evaluated(x.id)
                and len(fails().get(x.id, [])) < MAX_ATTEMPTS]
        if not todo:
            if all(D.is_done(x) for x in arms):
                left = [x.id for x in arms if not evaluated(x.id)]
                say('all training arms are completed; ' + ('everything is evaluated' if not left
                                                           else f'not evaluated after {MAX_ATTEMPTS} attempts: {left}'))
                return 0
            time.sleep(60)
            continue
        g = safe_gpu()
        if g is None:
            say(f'{len(todo)} arm(s) wait for the offline passes; no GPU with a training run that has '
                f'more than {SAFE_MIN} minutes left')
            time.sleep(120)
            continue
        arm = todo[0]
        say(f'offline passes of {arm.id} on cuda:{g} ({len(todo)} arm(s) waiting)')
        if a.dry_run:
            return 0
        env = dict(os.environ, TMPDIR=os.getenv("TMPDIR", "/tmp"), OMP_NUM_THREADS='8', SEMIORGAN_CACHE_GB='2')
        t0 = time.time()
        cmd1 = [PY_GPU, 'semi/experiments/umech_v2_quality.py', '--device', f'cuda:{g}', '--mem-gb', str(MEM_GB),
                '--arms', arm.id]
        with open(os.path.join(LOGS, f'after_{arm.id}.log'), 'a') as fh:
            rc1 = subprocess.run(cmd1, stdout=fh, stderr=subprocess.STDOUT, cwd=ROOT, env=env).returncode
        if rc1 != 0:
            say(f'{arm.id}: final quality FAILED (rc={rc1}, {time.time() - t0:.0f} s); see logs/after_{arm.id}.log')
            note_fail(arm.id, f'final quality rc={rc1} on cuda:{g}, {time.time() - t0:.0f} s')
            time.sleep(60)
            if a.once:
                return 1
            continue
        cmd2 = [PY_GPU, 'semi/experiments/umech_v2_representation.py', '--device', f'cuda:{g}', '--crops', '8',
                '--arms', arm.id]
        with open(os.path.join(LOGS, f'after_{arm.id}.log'), 'a') as fh:
            rc2 = subprocess.run(cmd2, stdout=fh, stderr=subprocess.STDOUT, cwd=ROOT, env=env).returncode
        if rc2 != 0:
            say(f'{arm.id}: representation FAILED (rc={rc2})')
            note_fail(arm.id, f'representation rc={rc2} on cuda:{g}')
        say(f'{arm.id}: final quality rc=0 ({time.time() - t0:.0f} s), representation rc={rc2}')
        if not a.no_rebuild:
            rc3 = run([PY_ANA, 'semi/experiments/umech_v2_analyze.py'], 'after_rebuild.log')
            say(f'{arm.id}: rebuild rc={rc3}')
        if a.once:
            return 0
        time.sleep(5)


if __name__ == '__main__':
    sys.exit(main())
