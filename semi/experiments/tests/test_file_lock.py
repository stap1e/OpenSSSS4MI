# test_file_lock.py — the lock that serialises the results_summary writers
# when two GPUs refresh the same tables. CPU only, no dataset.
#
#   python semi/experiments/tests/test_file_lock.py
import os
import subprocess
import sys
import tempfile
import textwrap
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..')))

from semi.experiments.common import file_lock as FL  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))

_HOLDER = textwrap.dedent('''
    import sys, time
    sys.path.insert(0, {root!r})
    from semi.experiments.common.file_lock import exclusive
    with exclusive({lock!r}):
        print('held', flush=True)
        time.sleep({sleep!r})
''')


def _holder(lock, sleep):
    """A separate process that takes the lock, says so, keeps it `sleep` s."""
    p = subprocess.Popen([sys.executable, '-c', _HOLDER.format(root=ROOT, lock=lock, sleep=sleep)],
                         stdout=subprocess.PIPE)
    line = p.stdout.readline()
    if line.strip() != b'held':
        raise AssertionError(f'holder did not report the lock: {line!r} rc={p.poll()}')
    return p


def test_second_writer_gives_up_then_waits_then_gets_it():
    with tempfile.TemporaryDirectory() as d:
        lock = FL.writer_lock(os.path.join(d, 'out'))      # out/ does not exist yet
        p = _holder(lock, 3.0)
        try:
            t0 = time.time()
            with FL.exclusive(lock, wait_sec=0.5) as held:
                assert held is False, 'a held lock must not be reported as acquired'
            gave_up = time.time() - t0
            assert 0.4 <= gave_up < 2.5, f'give-up should take ~wait_sec, took {gave_up:.2f}s'
            t0 = time.time()
            with FL.exclusive(lock, wait_sec=60) as held:  # holder exits after its 3 s
                assert held is True
            waited = time.time() - t0
            assert 0.5 <= waited < 20, f'should have waited for the holder, waited {waited:.2f}s'
            assert p.wait(timeout=30) == 0
        finally:
            if p.poll() is None:
                p.kill()
        # the dead holder's lock is gone: zero wait must succeed at once
        t0 = time.time()
        with FL.exclusive(lock, wait_sec=0) as held:
            assert held is True
        assert time.time() - t0 < 1.0
        assert os.path.basename(lock) == FL.WRITER_LOCK and os.path.exists(lock)
    return 'file lock: second writer gives up after wait_sec, then waits for the holder, ' \
           'then gets a released lock at once'


def test_two_live_writers_never_overlap():
    """Two processes each take the lock 5 times for 0.2 s and append a line
    inside and outside the critical section; the log must show no overlap."""
    with tempfile.TemporaryDirectory() as d:
        lock, log = FL.writer_lock(d), os.path.join(d, 'log.txt')
        body = textwrap.dedent('''
            import os, sys, time
            sys.path.insert(0, {root!r})
            from semi.experiments.common.file_lock import exclusive
            for i in range(5):
                with exclusive({lock!r}, wait_sec=60) as held:
                    assert held
                    open({log!r}, 'a').write(f'{{sys.argv[1]}} in\\n')
                    time.sleep(0.2)
                    open({log!r}, 'a').write(f'{{sys.argv[1]}} out\\n')
        ''').format(root=ROOT, lock=lock, log=log)
        ps = [subprocess.Popen([sys.executable, '-c', body, name]) for name in ('A', 'B')]
        rc = [p.wait(timeout=120) for p in ps]
        assert rc == [0, 0], rc
        lines = [ln.strip() for ln in open(log)]
        assert len(lines) == 20, lines
        inside = None
        for ln in lines:
            who, what = ln.split()
            if what == 'in':
                assert inside is None, f'overlap: {lines}'
                inside = who
            else:
                assert inside == who, f'overlap: {lines}'
                inside = None
        assert inside is None
    return 'file lock: two live writers never overlap their critical sections'


def run_tests():
    return [
        test_second_writer_gives_up_then_waits_then_gets_it(),
        test_two_live_writers_never_overlap(),
    ]


if __name__ == '__main__':
    for msg in run_tests():
        print('PASS:', msg)
    print('test_file_lock: ALL PASS')
