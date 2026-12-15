#!/usr/bin/env python
# u_mech_dispatch.py — runs the U-mech study on free GPUs.
#
# The job list comes from u_mech_arms.py (the registry): one job per (arm,
# seed) in the new namespace, and one job per (arm, seed) for the U-gain
# study's own planned arms that this study shares. A shared job is the chain's
# own command (read from the chain script's list mode) run into the chain's
# own run directory under the chain's `.chain_running` lock, so the running
# production chains skip what is complete or locked: nothing is run twice.
# One worker per GPU; a worker takes the first job that is runnable, unclaimed
# and whose dependencies exist.
#
# Contract (mirrors the U-gain chain):
#   * idempotent: a run whose experiment_summary.json says "completed" is
#     skipped; an interrupted one is continued with --resume;
#   * one writer per run dir: a claim in <state>/claims.json (file-locked,
#     atomic) plus the chain's own .chain_running lock, so another chain (the
#     running production chains included) never starts the same run;
#   * a failed job is recorded and retried once, then listed as failed;
#   * never kills anything: a GPU with more than --busy-mib used is left alone;
#   * nothing starts without UMECH_ALLOW_TRAIN=1 (dead-man's switch: --list and
#     --smoke need no grant).
#
# Usage:
#   python semi/experiments/u_mech_dispatch.py --list
#   UMECH_ALLOW_TRAIN=1 python semi/experiments/u_mech_dispatch.py --worker 0
#   python semi/experiments/u_mech_dispatch.py --smoke --worker 0   (throwaway root)
import argparse
import json
import os
import random
import shlex
import shutil
import subprocess
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from semi.experiments import u_mech_arms as A  # noqa: E402
from semi.experiments.common import file_lock as FL  # noqa: E402

MAX_ATTEMPTS = 2
POLL_SEC = 60
IDLE_ROUNDS = 5                  # nothing runnable and nothing running for 5 min -> stop
SMOKE_EXTRA = ('--max_iterations', '3', '--val_max_cases', '1', '--val_every', '1',
               '--log_u_diag_every', '1', '--log_grad_split_every', '2',
               '--log_grad_layer_every', '2', '--log_update_norm_every', '2',
               '--log_grad_interv_every', '1')
CHAIN_SCRIPT = os.path.join('semi', 'scripts', 'research_chain_u_gain.sh')


def _extra():
    """Optional arms switched on through the environment, e.g.
    UMECH_EXTRA_ARMS=G2b,L2-A,L2-B."""
    return [x.strip() for x in os.environ.get('UMECH_EXTRA_ARMS', '').split(',') if x.strip()]


build_plan = A.build_jobs


def _numa_prefix(gpu):
    """The chain's CPU pinning (research_common.sh): the GPU-local node."""
    if not shutil.which('numactl'):
        return []
    return ['numactl', '--cpunodebind=%d' % (0 if gpu <= 3 else 1)]


_CHAIN_CMDS = {}


def chain_commands(seed, prod_root):
    """{variant: argv} exactly as the U-gain chain would run it for this seed,
    read from the chain script's list mode (never starts anything)."""
    key = (seed, prod_root)
    if key in _CHAIN_CMDS:
        return _CHAIN_CMDS[key]
    env = {k: v for k, v in os.environ.items() if not k.startswith('U_GAIN_')}
    env['U_GAIN_PRINT'] = '1'
    env['RESEARCH_CKPT_ROOT'] = prod_root
    out = subprocess.run(['bash', CHAIN_SCRIPT, '0', 'FLARE10', str(seed), 'source', 'pool', 'gt'],
                         cwd=A.PROJECT_ROOT, env=env, capture_output=True, text=True,
                         timeout=120).stdout
    cmds = {}
    for line in out.splitlines():
        if len(line) > 22 and line[:22].strip() and ' --exp ' in line:
            toks = shlex.split(line)
            if toks[1].endswith('train_u_gain.py') and toks.index('--exp') > 0:
                cmds[line[:22].strip()] = toks
    _CHAIN_CMDS[key] = cmds
    return cmds


def _replace_arg(args, flag, value):
    out, it = [], 0
    while it < len(args):
        if args[it] == flag and it + 1 < len(args):
            out += [flag, value]
            it += 2
        else:
            out.append(args[it])
            it += 1
    return out


def resolve_args(args, seed, forks, prod_root):
    """@r_ref, @prod_lu<..> (completed U-gain run) and @donor:epoch (forkable
    checkpoint) -> paths."""
    out = []
    for a in args:
        if a == '@r_ref':
            out.append(A.R_REF_TABLE)
        elif a.startswith('@prod_'):
            out.append(os.path.join(A.prod_run_dir(prod_root, seed, a[len('@prod_'):]),
                                    'latest.pth'))
        elif a.startswith('@'):
            d, e = a[1:].split(':')
            out.append(os.path.join(forks[d], f'fork_ep{int(e)}.pth'))
        else:
            out.append(a)
    return out


def job_command(job, gpu, new_root, prod_root, smoke):
    """(command, cwd, env) of a job; None for a job the mode does not run."""
    env = dict(os.environ)
    if job.kind == 'shared':
        if smoke:
            return None
        toks = chain_commands(job.seed, prod_root).get(job.arm.variant)
        root = os.path.join(prod_root, 'train_u_gain') + os.sep
        if not toks or toks[toks.index('--checkpoint_path') + 1] != prod_root:
            raise RuntimeError(f'the U-gain chain did not list variant {job.arm.variant!r} '
                               f'for seed {job.seed} under {prod_root}')
        env.update(TMPDIR=os.getenv("TMPDIR", "/tmp"), OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
                   SEMIORGAN_CACHE_GB=env.get('SEMIORGAN_CACHE_GB', '16'))
        env.pop('U_GAIN_SMOKE_ARGS', None)
        env.pop('U_GAIN_DRY_RUN', None)
        # exactly what chain_run executes: PY <args> --device cuda:N --resume
        return (_numa_prefix(gpu) + [A.PY, *toks[1:], '--device', f'cuda:{gpu}', '--resume'],
                A.PROJECT_ROOT, env)
    arm, seed = job.arm, job.seed
    forks = {d: os.path.dirname(A.donor_fork_path(d, 0, seed, new_root))
             for d, _ in arm.deps}
    args = list(arm.args)
    if smoke:                       # a few real iterations of every arm type
        if arm.name.startswith('donor'):
            args = _replace_arg(args, '--save_full_epochs', '0')
        elif arm.group == 'U6':
            args = [a if not a.startswith('@') else '@%s:0' % a[1:].split(':')[0]
                    for a in args]
            args = _replace_arg(args, '--max_epochs', '2')
        elif arm.group == 'U8':
            args = args + ['--max_epochs', '2']
    cmd = [A.PY, 'semi/experiments/train_u_mech.py', '--cli_dataset', 'FLARE10',
           '--seed', str(seed), '--checkpoint_path', new_root, *A.TRIGGER, *A.DIAG,
           *resolve_args(args, seed, forks, prod_root), '--exp', arm.exp(seed),
           '--device', f'cuda:{gpu}']
    if smoke:
        cmd += list(SMOKE_EXTRA) + ['--train_eval_max_cases', '1']
    env.update(CUDA_VISIBLE_DEVICES=str(gpu), SEMIORGAN_CACHE_GB='20',
               TMPDIR=os.getenv("TMPDIR", "/tmp"), OMP_NUM_THREADS='4', MKL_NUM_THREADS='4')
    return _numa_prefix(gpu) + cmd + ['--resume'], A.PROJECT_ROOT, env


def run_dir_of(job, new_root, prod_root):
    if job.kind == 'shared':
        return A.prod_run_dir(prod_root, job.seed, job.arm.variant)
    return job.arm.run_dir(job.seed, new_root)


# ---------------------------------------------------------------------------
# state
# ---------------------------------------------------------------------------

class State:
    def __init__(self, root):
        self.dir = os.path.join(root, 'umech_state')
        os.makedirs(self.dir, exist_ok=True)
        self.lock = os.path.join(self.dir, '.claims.lock')

    def _path(self, name):
        return os.path.join(self.dir, name)

    def _read(self, name, default):
        p = self._path(name)
        if not os.path.exists(p):
            return default
        try:
            with open(p) as fh:
                return json.load(fh)
        except Exception:
            return default

    def claims(self):
        return self._read('claims.json', {})

    def attempts(self):
        return self._read('attempts.json', {})

    def update(self, key, value, name):
        with FL.exclusive(self.lock, wait_sec=60):
            d = self._read(name, {})
            if value is None:
                d.pop(key, None)
            else:
                d[key] = value
            tmp = self._path(name + '.tmp')
            with open(tmp, 'w') as fh:
                json.dump(d, fh, indent=1)
            os.replace(tmp, self._path(name))

    def claim(self, key, info):
        """Atomic check-and-claim: True only for the one worker that got it."""
        with FL.exclusive(self.lock, wait_sec=60):
            d = self._read('claims.json', {})
            c = d.get(key)
            if c and _alive(c.get('pid')):
                return False
            d[key] = info
            tmp = self._path('claims.tmp')
            with open(tmp, 'w') as fh:
                json.dump(d, fh, indent=1)
            os.replace(tmp, self._path('claims.json'))
            return True

    def event(self, **kw):
        kw['time'] = time.strftime('%Y-%m-%dT%H:%M:%S')
        with FL.exclusive(self.lock, wait_sec=60):
            with open(self._path('events.jsonl'), 'a') as fh:
                fh.write(json.dumps(kw) + '\n')


def _alive(pid):
    try:
        os.kill(int(pid), 0)
        return True
    except (OSError, ValueError, TypeError):
        return False


def summary_status(run_dir):
    p = os.path.join(run_dir, 'experiment_summary.json')
    if not os.path.exists(p):
        return None
    try:
        with open(p) as fh:
            return json.load(fh).get('status')
    except Exception:
        return None


def _lock_pid(run_dir):
    try:
        with open(os.path.join(run_dir, '.chain_running')) as fh:
            return fh.read().strip()
    except OSError:
        return ''


def exp_running(exp):
    """Is a live training process already running this --exp? (second guard
    against a double writer on a shared run dir: the chain's lock check and
    its write are not atomic)."""
    me = os.getpid()
    for d in os.listdir('/proc'):
        if not d.isdigit() or int(d) == me:
            continue
        try:
            with open(f'/proc/{d}/cmdline', 'rb') as fh:
                cmd = fh.read().split(b'\0')
        except OSError:
            continue
        if b'train_u_gain.py' in cmd and ('--exp').encode() in cmd:
            i = cmd.index(b'--exp')
            if i + 1 < len(cmd) and cmd[i + 1].decode(errors='ignore') == exp:
                return True
    return False


def lock_holder_alive(run_dir):
    """Is a live process training in this run dir? (the chain's own lock)"""
    p = os.path.join(run_dir, '.chain_running') if run_dir else ''
    if not p or not os.path.exists(p):
        return False
    try:
        return _alive(open(p).read().strip())
    except OSError:
        return False


def job_state(job, state, new_root, prod_root, smoke=False):
    """done | claimed | failed | pending"""
    d = run_dir_of(job, new_root, prod_root)
    st = summary_status(d)
    if st == 'completed' or (smoke and st is not None):   # a smoke run stops on purpose
        return 'done'
    if lock_holder_alive(d):
        c = state.claims().get(job.key)
        return 'claimed' if c and str(c.get('pid')) == _lock_pid(d) else 'foreign'
    c = state.claims().get(job.key)
    if c and _alive(c.get('pid')):
        return 'claimed'
    if state.attempts().get(job.key, 0) >= MAX_ATTEMPTS:
        return 'failed'
    return 'pending'


def deps_ok(job, new_root):
    return job.kind != 'new' or all(
        os.path.exists(A.donor_fork_path(d, e, job.seed, new_root))
        for d, e in job.arm.deps)


def gpu_free(gpu, busy_mib):
    try:
        out = subprocess.run(['nvidia-smi', '--query-gpu=memory.used',
                              '--format=csv,noheader,nounits', '-i', str(gpu)],
                             capture_output=True, text=True, timeout=20).stdout.strip()
        used = int(out.splitlines()[0].strip())
    except Exception:
        return False, None
    return used <= busy_mib, used


def refresh(project_root, out_root, after):
    """Best-effort refresh of the study's tables, workbook, records and figures
    after a job: quick tables (training env), workbook + reports (the
    interpreter that has openpyxl). One refresh at a time under a lock; a
    worker whose run ended before the last refresh started skips its own (that
    refresh already read the run). A failure here never touches the next job."""
    script = os.path.join(project_root, 'semi', 'experiments', 'analyze_u_mech.py')
    if not os.path.exists(script):
        return
    os.makedirs(out_root, exist_ok=True)
    stamp = os.path.join(out_root, 'umech_state', 'refresh_start')
    try:
        with FL.exclusive(os.path.join(out_root, 'umech_state', '.refresh.lock'), wait_sec=3600):
            try:
                with open(stamp) as fh:
                    if float(fh.read()) >= after:
                        return
            except (OSError, ValueError):
                pass
            os.makedirs(os.path.dirname(stamp), exist_ok=True)
            with open(stamp, 'w') as fh:
                fh.write(str(time.time()))
            env = dict(os.environ, CUDA_VISIBLE_DEVICES='')
            for cmd, timeout in (([A.PY, script, '--quick'], 1800),
                                 ([sys.executable, script, '--xlsx-only',
                                   '--reports', '--plots'], 1800)):
                try:
                    subprocess.run(cmd, cwd=project_root, env=env, timeout=timeout,
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                except Exception:
                    pass
    except Exception:
        pass


# ---------------------------------------------------------------------------
# worker
# ---------------------------------------------------------------------------

def worker(gpu, out_root, new_root, prod_root, busy_mib, smoke):
    state = State(out_root)
    log_dir = os.path.join(out_root, 'logs')
    os.makedirs(log_dir, exist_ok=True)
    state.event(event='worker_start', gpu=gpu, pid=os.getpid(), smoke=smoke)

    def say(msg):
        line = f'[{time.strftime("%F %T")}] gpu{gpu} {msg}'
        with open(os.path.join(log_dir, f'worker_gpu{gpu}.log'), 'a') as fh:
            fh.write(line + '\n')
        print(line, flush=True)

    idle = 0
    busy_notes = 0
    while True:
        jobs = build_plan(_extra())
        states = {j.key: job_state(j, state, new_root, prod_root, smoke) for j in jobs}
        if all(s in ('done', 'failed') for s in states.values()):
            break
        candidates = [j for j in jobs
                      if states[j.key] == 'pending' and deps_ok(j, new_root)]
        if not candidates:
            if not any(s == 'claimed' for s in states.values()):
                idle += 1          # nothing runnable; nothing of ours is running
            else:
                idle = 0
            if idle >= IDLE_ROUNDS:
                say('stop: nothing runnable and nothing running; pending: '
                    + ', '.join(k for k, s in states.items() if s == 'pending')[:400])
                break
            time.sleep(POLL_SEC + random.uniform(0, 10))   # desynchronise the workers
            continue
        idle = 0
        free, used = gpu_free(gpu, busy_mib)
        if not free:
            busy_notes += 1              # often the previous job releasing its memory
            if busy_notes % 12 == 1:
                say(f'GPU busy ({used} MiB): waiting')
            time.sleep(10)
            continue
        busy_notes = 0
        built, job, att = None, None, 0
        for cand in candidates:            # first job THIS worker manages to claim
            try:
                built = job_command(cand, gpu, new_root, prod_root, smoke)
            except Exception as e:         # e.g. the chain script did not list the arm
                state.event(event='build_error', job=cand.key, gpu=gpu, error=str(e)[:300])
                built = None
            if built is None:              # not runnable in this mode
                state.update(cand.key, MAX_ATTEMPTS, 'attempts.json')
                built = None
                continue
            att = state.attempts().get(cand.key, 0) + 1
            if state.claim(cand.key, {'pid': os.getpid(), 'gpu': gpu, 'attempt': att,
                                      'since': time.strftime('%F %T')}):
                job = cand
                break
            built = None
        if built is None:
            time.sleep(5)
            continue
        cmd, cwd, env = built
        run_dir = run_dir_of(job, new_root, prod_root)
        lock = os.path.join(run_dir, '.chain_running')
        os.makedirs(run_dir, exist_ok=True)
        with open(lock, 'w') as fh:        # the chain's own convention
            fh.write(str(os.getpid()))
        exp = cmd[cmd.index('--exp') + 1]
        if job.kind == 'shared':
            # The production chains check this lock and write it in two steps:
            # give them a moment, then make sure nobody else is in this run.
            time.sleep(3)
            if _lock_pid(run_dir) != str(os.getpid()) or exp_running(exp):
                say(f'SKIP {job.key}: another chain is training it')
                state.update(job.key, None, 'claims.json')
                time.sleep(5)
                continue
        state.update(job.key, att, 'attempts.json')
        say(f'START {job.key} (attempt {att})')
        state.event(event='start', job=job.key, gpu=gpu, attempt=att, cmd=cmd)
        t0 = time.time()
        with open(os.path.join(log_dir, f'train_gpu{gpu}.log'), 'a') as log:
            rc = subprocess.run(cmd, cwd=cwd, env=env, stdout=log,
                                stderr=subprocess.STDOUT).returncode
        hours = (time.time() - t0) / 3600
        say(f'END rc={rc} {job.key} ({hours:.2f} h)')
        state.event(event='end', job=job.key, gpu=gpu, rc=rc, hours=round(hours, 3))
        if _lock_pid(run_dir) == str(os.getpid()):
            try:
                os.remove(lock)
            except OSError:
                pass
        state.update(job.key, None, 'claims.json')
        if not smoke:
            refresh(A.PROJECT_ROOT, out_root, time.time())
    done = sum(1 for s in states.values() if s == 'done')
    failed = [k for k, s in states.items() if s == 'failed']
    say(f'worker finished: {done} done, {len(failed)} failed'
        + (f' ({", ".join(failed[:6])})' if failed else ''))
    state.event(event='worker_exit', gpu=gpu, pid=os.getpid(), failed=failed)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--worker', type=int, default=None, help='GPU index this worker uses')
    ap.add_argument('--list', action='store_true', help='print the job plan and exit')
    ap.add_argument('--smoke', action='store_true',
                    help='every NEW arm for 3 real iterations into a throwaway root')
    ap.add_argument('--new-root', default=A.NEW_ROOT)
    ap.add_argument('--prod-root', default=A.PROD_ROOT)
    ap.add_argument('--out', default=A.OUT_DIR)
    ap.add_argument('--busy-mib', type=int, default=2000,
                    help='a GPU using more than this is left alone')
    args = ap.parse_args()

    smoke = args.smoke
    new_root, out_root = args.new_root, args.out
    if smoke:                          # ONE shared throwaway root for all smoke workers
        new_root = '/tmp/umech_smoke/disp_shared'
        os.makedirs(new_root, exist_ok=True)
        out_root = new_root
    if args.list:
        for j in build_plan(_extra()):
            built = job_command(j, 0, new_root, args.prod_root, smoke)
            text = ' '.join(shlex.quote(c) for c in built[0]) if built else '(not in this mode)'
            print(f'{j.stage:>2}  {j.key:28s} {text}')
        print(f'{len(build_plan(_extra()))} jobs; new root {new_root}')
        return
    if args.worker is None:
        ap.error('--worker <gpu> is required (one worker per GPU)')
    if not smoke and os.environ.get('UMECH_ALLOW_TRAIN') != '1':
        sys.exit('REFUSED: set UMECH_ALLOW_TRAIN=1 to start training '
                 '(--list / --smoke need no grant).')
    worker(args.worker, out_root, new_root, args.prod_root, args.busy_mib, smoke)


if __name__ == '__main__':
    main()
