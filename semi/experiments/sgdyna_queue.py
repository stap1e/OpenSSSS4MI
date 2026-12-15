# sgdyna_queue.py — the scheduler of Research Task SGDyna.
#
#   python semi/experiments/sgdyna_queue.py --status
#   python semi/experiments/sgdyna_queue.py --list
#   SGDYNA_ALLOW_TRAIN=1 python semi/experiments/sgdyna_queue.py          (inside tmux / setsid)
#
# Contract (task sheet §4.2-4.4):
#   * BEFORE EVERY CLAIM the effective task list is re-read from disk
#     (registry.load + a refresh of the live state); nothing is cached across
#     claims, so a second launcher with an older plan cannot take a paused arm;
#   * is_runnable is the rule of the sheet: status PENDING_ACTIVE (or
#     PENDING_CONDITIONAL with its condition met), no completed result, no
#     active lock and no live training, dependencies complete;
#   * priority P0 before P1 before P2; a GPU that becomes free is given to the
#     best runnable training arm; offline diagnostics may share a GPU that has
#     memory to spare, so they never wait for a free one and never block one;
#   * a claim is atomic under a file lock; a training that is already alive
#     (found by its --exp) is never launched twice, whatever started it;
#   * nothing is killed, ever: trainings run in their own session; stopping
#     this scheduler does not stop them;
#   * only the authorised GPUs are used (config.AUTHORISED_GPUS), only when free;
#   * the trainers themselves refuse paused arms (registry.guard): the last
#     gate before any run directory is created.
import argparse
import collections
import json
import os
import random
import subprocess
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from semi.experiments.common.file_lock import exclusive  # noqa: E402
from semi.experiments.sgdyna import config as C  # noqa: E402
from semi.experiments.sgdyna import registry as R  # noqa: E402

STATE_DIR = os.path.join(C.OUT_DIR, 'queue_state')
LOG_DIR = os.path.join(C.OUT_DIR, 'logs')
MAX_ATTEMPTS = 3
PROBE_RC = (3, 4)                    # driver: module not ready / waiting for checkpoints
POLL_SEC = 60
IDLE_ROUNDS = 10
OFFLINE_MEM_GB = float(os.environ.get('SGDYNA_OFFLINE_MEM_GB', 4.0))
OFFLINE_HEADROOM_GB = 1.5
MAX_OFFLINE_JOBS = int(os.environ.get('SGDYNA_MAX_OFFLINE_JOBS', 3))
TOTAL_MEM_MIB = 24564


# ---------------------------------------------------------------------------
# state under locks
# ---------------------------------------------------------------------------

class State:
    def __init__(self, root=STATE_DIR):
        self.root = root
        os.makedirs(self.root, exist_ok=True)

    def _read(self, name, default):
        try:
            with open(os.path.join(self.root, name)) as fh:
                return json.load(fh)
        except (OSError, ValueError):
            return default

    def _write(self, name, data):
        tmp = os.path.join(self.root, name + '.tmp')
        with open(tmp, 'w') as fh:
            json.dump(data, fh, indent=1)
        os.replace(tmp, os.path.join(self.root, name))

    def update(self, name, key, value):
        with exclusive(os.path.join(self.root, name + '.lock'), wait_sec=60):
            data = self._read(name, {})
            if value is None:
                data.pop(key, None)
            else:
                data[key] = value
            self._write(name, data)

    def claims(self):
        return self._read('claims.json', {})

    def attempts(self):
        return self._read('attempts.json', {})

    def claim(self, key, info):
        """Atomic claim: True when this scheduler got it."""
        with exclusive(os.path.join(self.root, 'claims.json.lock'), wait_sec=60):
            data = self._read('claims.json', {})
            old = data.get(key)
            if old and R._alive(old.get('pid')):
                return False
            data[key] = info
            self._write('claims.json', data)
            return True

    def event(self, **kw):
        kw['time'] = time.strftime('%F %T')
        with exclusive(os.path.join(self.root, 'events.jsonl.lock'), wait_sec=30):
            with open(os.path.join(self.root, 'events.jsonl'), 'a') as fh:
                fh.write(json.dumps(kw, default=str) + '\n')


# ---------------------------------------------------------------------------
# GPUs
# ---------------------------------------------------------------------------

def gpu_memory():
    """{gpu: used MiB} of the authorised GPUs."""
    out = {}
    try:
        rows = subprocess.run(['nvidia-smi', '--query-gpu=index,memory.used',
                               '--format=csv,noheader,nounits'], capture_output=True,
                              text=True, timeout=20).stdout.strip().splitlines()
        for row in rows:
            i, used = row.split(',')
            out[int(i)] = int(used.strip())
    except Exception:
        return {}
    return out


def free_for_training(used):
    return used is not None and used <= C.BUSY_MIB


def free_for_offline(used, offline_running, need_gb=None):
    """Memory to spare next to what already runs on the GPU, at most one
    offline job per GPU; need_gb = the job's own cap (default: the scheduler's)."""
    if used is None or offline_running:
        return False
    return (TOTAL_MEM_MIB - used) >= ((OFFLINE_MEM_GB if need_gb is None else need_gb) + OFFLINE_HEADROOM_GB) * 1024


# ---------------------------------------------------------------------------
# the effective task list
# ---------------------------------------------------------------------------

def effective():
    """The registry as it is on disk right now, with the live state refreshed.
    Called before EVERY claim."""
    reg = R.load()
    return R.refresh(reg)


def runnable_jobs(reg):
    return R.runnable(reg)


# ---------------------------------------------------------------------------
# launching
# ---------------------------------------------------------------------------

def env_for(gpu):
    return dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), SEMIORGAN_CACHE_GB='20',
                TMPDIR=os.getenv("TMPDIR", "/tmp"), OMP_NUM_THREADS='4', MKL_NUM_THREADS='4')


def numa(gpu):
    node = os.environ.get('SGDYNA_CPU_NODE') or (0 if gpu <= 3 else 1)
    return ['numactl', f'--cpunodebind={node}']


def train_command(entry, gpu):
    cmd = list(entry['command'])
    if not os.path.basename(cmd[0]).startswith('python'):
        cmd.insert(0, C.PY)                # the chain's list mode prints the entry without python
    if '--resume' not in cmd:
        cmd.append('--resume')
    if '--device' in cmd:
        cmd[cmd.index('--device') + 1] = f'cuda:{gpu}'
    else:
        cmd += ['--device', f'cuda:{gpu}']
    return [*numa(gpu), *cmd]


def offline_command(entry, gpu, need_gb=None):
    cmd = [*numa(gpu), *entry['command']]
    if entry.get('needs_gpu'):                # report-style offline jobs take no GPU arguments
        cmd += ['--device', f'cuda:{gpu}', '--mem-gb', str(OFFLINE_MEM_GB if need_gb is None else need_gb)]
    return cmd


def offline_running_by_gpu(claims):
    out = collections.Counter()
    for c in claims.values():
        if c.get('kind') == 'offline' and R._alive(c.get('pid')):
            out[c.get('gpu')] += 1
    return out


def scheduler(gpus, dry=False):
    if os.environ.get('SGDYNA_ALLOW_TRAIN') != '1' and not dry:
        sys.exit('REFUSED: set SGDYNA_ALLOW_TRAIN=1 to let the queue launch jobs.')
    os.makedirs(LOG_DIR, exist_ok=True)
    state = State()
    lock = open(os.path.join(STATE_DIR, 'queue.lock'), 'a+')
    import fcntl
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        sys.exit('REFUSED: a scheduler is already alive (queue.lock held).')
    state.event(event='scheduler_start', pid=os.getpid(), gpus=gpus)

    def say(msg):
        line = f'[{time.strftime("%F %T")}] {msg}'
        with open(os.path.join(LOG_DIR, 'queue.log'), 'a') as fh:
            fh.write(line + '\n')
        print(line, flush=True)

    procs = {}                     # entry id -> Popen this scheduler launched
    idle = 0
    while True:
        reg = effective()                                   # re-read before anything
        entries = R.by_id(reg)
        claims = state.claims()
        attempts = state.attempts()
        att_reset = False
        # ---- what ended since the last round -----------------------------
        for eid, proc in list(procs.items()):
            if proc.poll() is None:
                continue
            del procs[eid]
            state.update('claims.json', eid, None)           # free to be re-read below
            e = entries.get(eid, {})
            state_r, info = R.live_state(e)
            state.event(event='end', job=eid, rc=proc.returncode, status=state_r,
                        final_epoch=info.get('final_epoch'), final_ema=info.get('final_ema'))
            state.update('last_rc.json', eid, proc.returncode)
            say(f'END rc={proc.returncode} {eid} status={state_r} '
                f'final_ema={info.get("final_ema")}')
            if e.get('family') == 'u_gain':
                after_u_gain(eid)                           # keep the U-gain record current
            if state_r != R.DONE and proc.returncode == 0:
                state_r = R.DONE                    # an offline job that exited cleanly is done
            if proc.returncode == 0 and e.get('kind') == 'offline':
                # remembered, so that it stays done even if its outputs cannot be identified
                state.update('done.json', eid, time.strftime('%F %T'))
            if state_r != R.DONE:
                att = int(state.attempts().get(eid, 0))       # the number of the attempt that ended
                if proc.returncode in (3, 4):
                    # the driver reports "module not ready" (3) or "waiting for checkpoints" (4):
                    # nothing was run, no attempt used
                    state.update('attempts.json', eid, max(att - 1, 0))
                    say(f'WAIT {eid}: not ready yet (rc={proc.returncode}; no attempt counted)')
                elif att >= MAX_ATTEMPTS:
                    state.event(event='failed', job=eid, attempts=att)
                    say(f'FAILED {eid} after {att} attempts')
                att_reset = True
        # ---- stale claims of this scheduler's dead jobs -------------------
        claims = state.claims()                 # after the END block: its jobs are already released above
        for eid, c in list(claims.items()):
            if eid in procs or not c.get('launched_by_scheduler'):
                continue
            if not R._alive(c.get('pid')) and eid not in procs:
                state.update('claims.json', eid, None)
                e = entries.get(eid, {})
                if e.get('kind') == 'offline' and R.live_state(e)[0] != R.DONE:
                    # a job of an earlier scheduler instance ended while nobody watched: its exit code is unknown,
                    # so the attempt its launch counted is returned; it is launched again by the rules below
                    att = int(state.attempts().get(eid, 0))
                    if att:
                        state.update('attempts.json', eid, att - 1)
                    state.event(event='end_unobserved', job=eid, pid=c.get('pid'), attempt_returned=bool(att))
                    say(f'UNOBSERVED END {eid} (pid {c.get("pid")}, launched by an earlier scheduler): outputs incomplete')
        claims = state.claims()
        if att_reset:
            attempts = state.attempts()                # never act on a stale attempt count
        # ---- the live picture ---------------------------------------------
        active = {eid for eid, c in claims.items() if R._alive(c.get('pid')) or eid in procs}
        for e in reg['experiments']:
            if e.get('state', {}).get('live'):
                active.add(e['id'])
        todo = [e for e in runnable_jobs(reg) if e['id'] not in active]
        # an entry whose last launch only reported "not ready" / "waiting" (rc 3 / 4) is a probe: it
        # occupies a slot for a moment, so real passes are launched before it
        last_rc = state._read('last_rc.json', {})
        todo.sort(key=lambda e: (last_rc.get(e['id']) in PROBE_RC, R.priority_rank(e.get('research_priority')),
                                 e.get('order', 50), e['id']))
        # a job launched by an earlier scheduler instance is work in flight whose end this one has to see
        foreign_alive = any(c.get('launched_by_scheduler') and R._alive(c.get('pid'))
                            for k, c in claims.items() if k not in procs)
        if not todo and not procs and not foreign_alive:
            idle += 1
            if idle >= IDLE_ROUNDS:
                say('stop: nothing runnable and nothing launched by a scheduler is alive')
                break
        else:
            idle = 0
        mem = gpu_memory()
        busy_train_gpus = {int(c['gpu']) for c in claims.values()
                           if c.get('kind') == 'train' and R._alive(c.get('pid'))}
        # a GPU is free for training only when nothing runs on it
        off_running = offline_running_by_gpu(claims)
        n_offline = sum(off_running.values())
        launched = []
        for e in todo:
            kind = 'offline' if e['kind'] == 'offline' else 'train'
            cand = [g for g in gpus if g in mem]
            need = None                              # the job's own memory cap, if it asks for one
            if kind == 'train':
                free = [g for g in cand if free_for_training(mem[g]) and g not in busy_train_gpus]
            else:
                for proc in procs.values():
                    proc.poll()                                # reap what has already exited
                n_offline = sum(1 for c in state.claims().values()
                                if c.get('kind') == 'offline' and R._alive(c.get('pid')))
                if n_offline >= MAX_OFFLINE_JOBS:
                    continue
                need = e.get('mem_gb') or None
                free = [g for g in cand if free_for_offline(mem[g], off_running[g] > 0, need)]
                free.sort(key=lambda g: -mem[g])             # share the busiest GPU that fits
            if not free:
                continue
            if attempts.get(e['id'], 0) >= MAX_ATTEMPTS:
                continue
            script = next((x for x in e.get('command') or [] if x.endswith('.py')), None)
            if script and not os.path.exists(os.path.join(C.PROJECT_ROOT, script)):
                continue                    # not implemented yet: stays pending, no attempt used
            if dry:
                say(f'DRY would start {e["id"]} ({kind}) on gpu{free[0]}')
                continue
            att = attempts.get(e['id'], 0) + 1
            gpu = free[0]
            cmd = offline_command(e, gpu, need) if kind == 'offline' else train_command(e, gpu)
            if not state.claim(e['id'], dict(pid=os.getpid(), gpu=gpu, kind=kind, attempt=att,
                                             since=time.strftime('%F %T'),
                                             launched_by_scheduler=True)):
                continue
            log = os.path.join(LOG_DIR, f'{kind}_{R.safe(e["id"])}_gpu{gpu}.log')
            with open(log, 'a') as fh:
                proc = subprocess.Popen(cmd, cwd=C.PROJECT_ROOT, env=env_for(gpu), stdout=fh,
                                        stderr=subprocess.STDOUT, start_new_session=True)
            procs[e['id']] = proc
            # the claim must carry the pid of the JOB (it was taken with this scheduler's pid
            # because the job did not exist yet); alive checks and a restarting scheduler rely on it
            state.update('claims.json', e['id'], dict(pid=proc.pid, gpu=gpu, kind=kind, attempt=att,
                                                      since=time.strftime('%F %T'),
                                                      launched_by_scheduler=True))
            state.update('attempts.json', e['id'], att)
            state.event(event='start', job=e['id'], gpu=gpu, kind=kind, attempt=att, pid=proc.pid,
                        cmd=cmd)
            say(f'START {e["id"]} ({kind}, attempt {att}) on gpu{gpu} pid {proc.pid}')
            launched.append(e['id'])
            if kind == 'train':
                busy_train_gpus.add(gpu)
            else:
                off_running[gpu] += 1
                n_offline += 1
            # the launch changes the picture: re-read before the next claim
            reg = effective()
            entries = R.by_id(reg)
            active.add(e['id'])
            todo = [x for x in runnable_jobs(reg) if x['id'] not in active]
        if dry:
            say('dry round finished: nothing was launched')
            break
        time.sleep(POLL_SEC + random.uniform(0, 10))
    state.event(event='scheduler_exit', pid=os.getpid())
    say('scheduler finished')


def after_u_gain(eid):
    """The record refresh the U-gain chain ran after every arm (non-fatal)."""
    try:
        subprocess.run([C.PY, 'semi/experiments/record_u_gain.py', '--root', C.UGAIN_ROOT],
                       cwd=C.PROJECT_ROOT, capture_output=True, text=True, timeout=900)
    except Exception as exc:                                  # noqa: BLE001
        print(f'[sgdyna] record refresh failed for {eid}: {exc}', flush=True)


# ---------------------------------------------------------------------------
# reporting
# ---------------------------------------------------------------------------

def status():
    reg = effective()
    claims = State().claims()
    att = State().attempts()
    rows = collections.Counter()
    print(f'{"id":44s} {"status":28s} {"prio":4s} attempt gpu   final_ema')
    for e in sorted(reg['experiments'], key=lambda x: (R.priority_rank(x.get('research_priority')),
                                                       x['id'])):
        if e['status'] == R.DONE and e.get('research_priority') == 'P2':
            continue                                        # completed history is in the YAML
        c = claims.get(e['id']) or {}
        rows[(e['family'], e['status'])] += 1
        info = e.get('state') or {}
        print(f'{e["id"]:44s} {str(e["status"]):28s} {str(e.get("research_priority")):4s} '
              f'{att.get(e["id"], 0):>7} {str(c.get("gpu", "-")):4s} {info.get("final_ema")}')
    print('\n'.join(f'{k[0]:10s} {k[1]:28s} {v}' for k, v in sorted(rows.items())))
    print(run_gpus())


def run_gpus():
    mem = gpu_memory()
    out = []
    for g in C.AUTHORISED_GPUS:
        used = mem.get(g)
        tag = ('FREE' if free_for_training(used) else
               'spare' if free_for_offline(used, False) else 'busy')
        out.append(f'gpu{g}: {used} MiB ({tag})')
    return ' | '.join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--gpus', default=','.join(str(g) for g in C.AUTHORISED_GPUS))
    ap.add_argument('--status', action='store_true')
    ap.add_argument('--list', action='store_true', help='the runnable jobs in launch order')
    ap.add_argument('--dry', action='store_true', help='one round, nothing launched')
    a = ap.parse_args()
    gpus = [int(x) for x in a.gpus.split(',') if x.strip()]
    bad = [g for g in gpus if g not in C.AUTHORISED_GPUS]
    if bad:
        sys.exit(f'REFUSED: GPUs {bad} are not authorised for this research {C.AUTHORISED_GPUS}.')
    if a.status:
        status()
        return
    if a.list:
        reg = effective()
        for e in runnable_jobs(reg):
            print(f'{e.get("research_priority")} {e["kind"]:7s} {e["id"]:44s} {e.get("exp")}')
        print(run_gpus())
        return
    scheduler(gpus, dry=a.dry)


if __name__ == '__main__':
    main()
