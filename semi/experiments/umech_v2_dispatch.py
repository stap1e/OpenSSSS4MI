# umech_v2_dispatch.py — dispatcher of Research Task V2 (one worker per GPU).
#
#   python semi/experiments/umech_v2_dispatch.py --list
#   python semi/experiments/umech_v2_dispatch.py --status
#   UMECH_V2_ALLOW_TRAIN=1 python semi/experiments/umech_v2_dispatch.py --worker <gpu>
#   python semi/experiments/umech_v2_dispatch.py --smoke --worker <gpu>
#
# Contract:
#   * the plan is the registry (umech_v2_arms.py), taken in priority order:
#     REF (resumed reference) -> G2..G6 -> U4-A..D -> T1..T6;
#   * a job is claimed atomically under a file lock and launched ONCE per
#     attempt; an interrupted job is resumed (--resume, its own latest.pth),
#     at most MAX_ATTEMPTS times;
#   * a training runs in its OWN session: stopping this dispatcher never stops
#     a training, and a restarted dispatcher finds the live process by its
#     --exp and waits for it instead of launching a second one;
#   * a GPU is used only when it is free (<= --busy-mib used); GPUs 5 / 6
#     carry the production chains and are refused; at most three GPUs;
#   * nothing is killed, ever;
#   * dead-man's switch: training needs UMECH_V2_ALLOW_TRAIN=1 (--list,
#     --status and --smoke do not).
import argparse
import json
import os
import random
import subprocess
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from semi.experiments import umech_v2_arms as A  # noqa: E402
from semi.experiments.common.file_lock import exclusive  # noqa: E402

STATE_DIR = os.path.join(A.OUT_DIR, 'v2_state')
LOG_DIR = os.path.join(A.OUT_DIR, 'logs')
MAX_ATTEMPTS = 3
POLL_SEC = 60
IDLE_ROUNDS = 10                  # nothing runnable and nothing running
SMOKE_ROOT = '/tmp/umech_v2_smoke'
SMOKE_EXTRA = ('--max_iterations', '12', '--max_epochs', '1', '--val_max_cases', '1',
               '--train_eval_max_cases', '1', '--save_full_epochs', '',
               '--log_u_diag_every', '2', '--log_grad_split_every', '4',
               '--log_grad_layer_every', '4', '--log_update_norm_every', '4',
               '--log_grad_interv_every', '2')


# ---------------------------------------------------------------------------
# state
# ---------------------------------------------------------------------------

class State:
    def __init__(self, root=STATE_DIR):
        self.root = root
        os.makedirs(self.root, exist_ok=True)

    def _path(self, name):
        return os.path.join(self.root, name)

    def _read(self, name, default):
        try:
            with open(self._path(name)) as fh:
                return json.load(fh)
        except (OSError, ValueError):
            return default

    def update(self, name, key, value):
        """Set / clear ONE key of a json state file under the state lock."""
        path = self._path(name)
        with exclusive(path + '.lock', wait_sec=60):
            data = self._read(name, {})
            if value is None:
                data.pop(key, None)
            else:
                data[key] = value
            tmp = path + '.tmp'
            with open(tmp, 'w') as fh:
                json.dump(data, fh, indent=1)
            os.replace(tmp, path)

    def claims(self):
        return self._read('claims.json', {})

    def attempts(self):
        return self._read('attempts.json', {})

    def claim(self, key, info):
        """Atomic claim: True when this worker got it."""
        path = self._path('claims.json')
        with exclusive(path + '.lock', wait_sec=60):
            data = self._read('claims.json', {})
            old = data.get(key)
            if old and _alive(old.get('train_pid') or old.get('pid')):
                return False
            data[key] = info
            tmp = path + '.tmp'
            with open(tmp, 'w') as fh:
                json.dump(data, fh, indent=1)
            os.replace(tmp, path)
            return True

    def event(self, **kw):
        kw['time'] = time.strftime('%F %T')
        with exclusive(self._path('events.jsonl.lock'), wait_sec=30):
            with open(self._path('events.jsonl'), 'a') as fh:
                fh.write(json.dumps(kw, default=str) + '\n')


def _alive(pid):
    try:
        os.kill(int(pid), 0)
        return True
    except (OSError, ValueError, TypeError):
        return False


def _train_pid(exp):
    """Pid of a live process training this --exp with train_u_mech.py, or None."""
    me = os.getpid()
    for d in os.listdir('/proc'):
        if not d.isdigit() or int(d) == me:
            continue
        try:
            with open(f'/proc/{d}/cmdline', 'rb') as fh:
                cmd = fh.read().split(b'\0')
        except OSError:
            continue
        # the element is the script PATH (b'semi/experiments/train_u_mech.py'), not the bare name
        if any(b'train_u_mech.py' in x for x in cmd) and b'--exp' in cmd:
            i = cmd.index(b'--exp')
            if i + 1 < len(cmd) and cmd[i + 1].decode(errors='ignore') == exp:
                return int(d)
    return None


def summary(run_dir):
    p = os.path.join(run_dir, 'experiment_summary.json')
    try:
        with open(p) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def expected_end_epoch(arm):
    if arm.group == 'U6':
        return int(arm.argv[arm.argv.index('--max_epochs') + 1]) - 1
    return A.EPOCHS - 1


def is_done(arm):
    s = summary(A.run_dir(arm))
    return bool(s and s.get('status') == 'completed'
                and int(s.get('final_epoch', -1)) == expected_end_epoch(arm))


def job_state(arm, state):
    """done | running | failed | pending"""
    if is_done(arm):
        return 'done'
    c = state.claims().get(arm.id) or {}
    pid = _train_pid(arm.argv[arm.argv.index('--exp') + 1])
    if pid is not None or _alive(c.get('train_pid')):
        return 'running'
    if state.attempts().get(arm.id, 0) >= MAX_ATTEMPTS:
        return 'failed'
    return 'pending'


def gpu_free(gpu, busy_mib):
    try:
        out = subprocess.run(['nvidia-smi', '--query-gpu=memory.used',
                              '--format=csv,noheader,nounits', '-i', str(gpu)],
                             capture_output=True, text=True, timeout=20).stdout.strip()
        return int(out.splitlines()[0].strip()) <= busy_mib, int(out.splitlines()[0].strip())
    except Exception:
        return False, None


def exp_of(arm):
    return arm.argv[arm.argv.index('--exp') + 1]


def smoke_command(arm, gpu):
    """The arm for a few real iterations into a throwaway root. REF (a resume of
    the real reference directory) becomes a plain natural run there."""
    cmd = list(arm.argv)
    i = cmd.index('--checkpoint_path')
    cmd[i + 1] = SMOKE_ROOT
    if arm.id == 'REF':
        cmd[cmd.index('--exp') + 1] = 'smoke_v2_natural'
    extra = list(SMOKE_EXTRA)
    if arm.group == 'U6':                    # the fork starts at epoch ep + 1:
        ep = int(os.path.basename(arm.argv[arm.argv.index('--init_checkpoint') + 1])
                 .replace('fork_ep', '').replace('.pth', ''))
        extra[extra.index('--max_epochs') + 1] = str(ep + 2)   # ... one epoch there
    return (['numactl', f'--cpunodebind={0 if gpu <= 3 else 1}', *cmd, *extra,
             '--device', f'cuda:{gpu}'], smoke_dir(arm))


def smoke_dir(arm):
    family = os.path.basename(os.path.dirname(A.run_dir(arm)))
    exp = 'smoke_v2_natural' if arm.id == 'REF' else exp_of(arm)
    return os.path.join(SMOKE_ROOT, A.METHOD, family, f'thresh0.95_{exp}')


# ---------------------------------------------------------------------------
# worker
# ---------------------------------------------------------------------------

def worker(gpu, busy_mib, smoke):
    if gpu in A.REFUSED_GPUS:
        sys.exit(f'REFUSED: GPU {gpu} carries a production chain.')
    state = State(os.path.join(SMOKE_ROOT, 'v2_state') if smoke else STATE_DIR)
    os.makedirs(LOG_DIR if not smoke else os.path.join(SMOKE_ROOT, 'logs'), exist_ok=True)
    log_dir = LOG_DIR if not smoke else os.path.join(SMOKE_ROOT, 'logs')
    # one worker per GPU: the lock is held for the worker's whole life
    lock = open(os.path.join(state.root, f'worker_gpu{gpu}.lock'), 'a+')
    try:
        import fcntl
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        sys.exit(f'REFUSED: a worker for GPU {gpu} is already alive.')
    state.event(event='worker_start', gpu=gpu, pid=os.getpid(), smoke=smoke)

    def say(msg):
        line = f'[{time.strftime("%F %T")}] gpu{gpu} {msg}'
        with open(os.path.join(log_dir, f'worker_gpu{gpu}.log'), 'a') as fh:
            fh.write(line + '\n')
        print(line, flush=True)

    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), SEMIORGAN_CACHE_GB='20',
               TMPDIR=os.getenv("TMPDIR", "/tmp"), OMP_NUM_THREADS='4', MKL_NUM_THREADS='4')
    idle = 0
    busy_notes = 0
    while True:
        arms = sorted(A.training_arms(), key=lambda a: a.priority)
        states = {a.id: job_state(a, state) for a in arms}
        if all(s in ('done', 'failed') for s in states.values()):
            break
        running = any(s == 'running' for s in states.values())
        pending = [a for a in arms if states[a.id] == 'pending']
        if not pending:
            idle = 0 if running else idle + 1
            if idle >= IDLE_ROUNDS:
                say('stop: nothing runnable and nothing running')
                break
            time.sleep(POLL_SEC + random.uniform(0, 10))
            continue
        idle = 0
        free, used = gpu_free(gpu, busy_mib)
        if not free:
            busy_notes += 1
            if busy_notes % 12 == 1:
                say(f'GPU busy ({used} MiB): waiting')
            time.sleep(15)
            continue
        busy_notes = 0
        arm = None
        att = 0
        for cand in pending:
            att = state.attempts().get(cand.id, 0) + 1
            if state.claim(cand.id, dict(pid=os.getpid(), gpu=gpu, attempt=att,
                                         since=time.strftime('%F %T'), train_pid=None)):
                arm = cand
                break
        if arm is None:
            time.sleep(5)
            continue
        if smoke:
            cmd, run_dir = smoke_command(arm, gpu)
        else:
            cmd, run_dir = A.command(arm, gpu), A.run_dir(arm)
        stale = os.path.join(run_dir, '.chain_running')
        if not smoke and os.path.exists(stale):
            # the V1 dispatcher's lock in the reference dir, its holder is gone
            try:
                holder = open(stale).read().strip()
            except OSError:
                holder = ''
            if not _alive(holder) and _train_pid(exp_of(arm)) is None:
                os.remove(stale)
        exp = cmd[cmd.index('--exp') + 1]
        say(f'START {arm.id} (attempt {att}) -> {os.path.basename(run_dir)}')
        state.event(event='start', job=arm.id, gpu=gpu, attempt=att, cmd=cmd)
        state.update('attempts.json', arm.id, att)
        t0 = time.time()
        with open(os.path.join(log_dir, f'train_gpu{gpu}.log'), 'a') as log:
            proc = subprocess.Popen(cmd, cwd=A.PROJECT_ROOT, env=env, stdout=log,
                                    stderr=subprocess.STDOUT, start_new_session=True)
            state.update('claims.json', arm.id, dict(
                pid=os.getpid(), gpu=gpu, attempt=att, train_pid=proc.pid,
                since=time.strftime('%F %T'), exp=exp))
            rc = proc.wait()
        hours = (time.time() - t0) / 3600
        done = is_done(arm)
        s = summary(smoke_dir(arm) if smoke else A.run_dir(arm)) or {}
        say(f'END rc={rc} {arm.id} ({hours:.2f} h) status={s.get("status")} '
            f'final_epoch={s.get("final_epoch")}')
        state.event(event='end', job=arm.id, gpu=gpu, rc=rc, hours=round(hours, 3),
                    status=s.get('status'), final_epoch=s.get('final_epoch'),
                    final_iter=s.get('final_iter'),
                    wall_time_sec=s.get('wall_time_sec'))
        if not done and not smoke:
            state.update('attempts.json', arm.id, att)
            if att >= MAX_ATTEMPTS:
                say(f'FAILED {arm.id}: {att} attempts')
                state.event(event='failed', job=arm.id, attempts=att)
        state.update('claims.json', arm.id, None)
        if smoke:
            state.update('attempts.json', arm.id, MAX_ATTEMPTS)      # once is enough
    done = sum(1 for a in arms if states[a.id] == 'done')
    failed = [a.id for a in arms if states[a.id] == 'failed']
    say(f'worker finished: {done} done, {len(failed)} failed'
        + (f' ({", ".join(failed[:8])})' if failed else ''))
    state.event(event='worker_exit', gpu=gpu, pid=os.getpid(), failed=failed)


def status():
    state = State()
    rows = []
    for a in sorted(A.training_arms(), key=lambda x: x.priority):
        st = job_state(a, state)
        s = summary(A.run_dir(a)) or {}
        c = state.claims().get(a.id) or {}
        rows.append(f'{a.id:5s} {st:8s} gpu={c.get("gpu", "-")} attempt={state.attempts().get(a.id, 0)} '
                    f'status={s.get("status", "-")} final_epoch={s.get("final_epoch", "-")} '
                    f'best_ema={s.get("best_mdice_ema", "-")}')
    print('\n'.join(rows))
    out = subprocess.run(['nvidia-smi', '--query-gpu=index,memory.used,utilization.gpu',
                          '--format=csv,noheader'], capture_output=True, text=True).stdout
    print(out.strip())


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--worker', type=int, default=None)
    ap.add_argument('--list', action='store_true')
    ap.add_argument('--status', action='store_true')
    ap.add_argument('--smoke', action='store_true',
                    help='every arm for a few real iterations into a throwaway root')
    ap.add_argument('--busy-mib', type=int, default=2000)
    args = ap.parse_args()
    if args.list:
        for a in sorted(A.training_arms(), key=lambda x: x.priority):
            print(f'{a.priority:>2} {a.id:5s} {" ".join(A.command(a, 0)[1:])}')
        print(f'{len(A.training_arms())} training arms; root {A.NEW_ROOT}')
        return
    if args.status:
        status()
        return
    if args.worker is None:
        ap.error('--worker <gpu> (or --list / --status / --smoke --worker <gpu>)')
    if not args.smoke and os.environ.get('UMECH_V2_ALLOW_TRAIN') != '1':
        sys.exit('REFUSED: set UMECH_V2_ALLOW_TRAIN=1 to start training.')
    if args.worker not in A.GPUS:
        sys.exit(f'REFUSED: the study runs on GPUs {A.GPUS} only (never '
                 f'{A.REFUSED_GPUS}, the production chains); got {args.worker}.')
    worker(args.worker, args.busy_mib, args.smoke)


if __name__ == '__main__':
    main()
