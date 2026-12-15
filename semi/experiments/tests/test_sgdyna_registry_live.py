# Regression tests of the live state of the registry (sgdyna/registry.py), written after an
# incident on 2026-12-10: a registry YAML that was rewritten in the minute in which a
# short-lived "waiting" probe of a pass was still claimed stored that pass as RUNNING, and the
# live-state refresh never fell back from a stale RUNNING, so the pass was never launched again
# (the temporal pass lost 20 minutes after the last branch ended).
#
#   CUDA_VISIBLE_DEVICES="" python semi/experiments/tests/test_sgdyna_registry_live.py
import copy
import os
import sys

sys.path.insert(0, __file__.rsplit('/semi/', 1)[0])

from semi.experiments.sgdyna import registry as R  # noqa: E402


def test_stale_running_falls_back():
    entry = dict(id='T:test_pass', family='sgdyna', kind='offline', status=R.RUNNING, base_status=R.ACTIVE,
                 offline_outputs=[os.path.join(R.C.OUT_DIR, 'offline', 'no_such_file.csv')])
    reg = dict(experiments=[copy.deepcopy(entry)])
    R.refresh(reg)
    assert reg['experiments'][0]['status'] == R.ACTIVE, reg['experiments'][0]['status']       # runnable again
    # a finished pass stays COMPLETED whatever its recorded status
    reg['experiments'][0]['offline_outputs'] = [os.path.abspath(__file__)]                                  # a file that exists
    R.refresh(reg)
    assert reg['experiments'][0]['status'] == R.DONE
    # a paused entry is never revived
    reg['experiments'][0].update(status=R.RUNNING, base_status=R.PAUSED, offline_outputs=[])
    R.refresh(reg)
    assert reg['experiments'][0]['status'] == R.PAUSED
    return 'a stale RUNNING of an offline entry falls back to its decision; finished stays finished; paused stays paused'


def test_zombie_is_not_alive():
    if not hasattr(os, 'fork'):
        return 'zombie check: SKIPPED (no fork on this platform)'
    pid = os.fork()
    if pid == 0:
        os._exit(0)
    try:
        for _ in range(200):                            # wait until the child has ended (it is then a zombie)
            try:
                with open(f'/proc/{pid}/stat') as fh:
                    state = fh.read().rsplit(')', 1)[-1].split()[0]
            except (OSError, IndexError):
                break
            if state == 'Z':
                break
            import time
            time.sleep(0.05)
        assert R._alive(pid) is False, 'a process that ended is not alive, even before it is reaped'
    finally:
        os.waitpid(pid, 0)
    assert R._alive(os.getpid()) is True
    assert R._alive(None) is False and R._alive('x') is False
    return 'a process that ended is not alive (also as a zombie); the own process is; junk is not'


if __name__ == '__main__':
    for msg in (test_stale_running_falls_back(), test_zombie_is_not_alive()):
        print('PASS:', msg)
    print('test_sgdyna_registry_live: ALL PASS')
