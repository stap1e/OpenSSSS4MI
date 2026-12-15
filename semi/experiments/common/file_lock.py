# file_lock.py — advisory lock shared by everything that writes into
# results_summary/ (the U-gain record, the U-gain analyzer, the result
# collector).
#
# Since 2026-12-01 two GPUs run the U-gain chains side by side: both reach the
# after-run hook and the chain-end collector, sometimes within the same
# second, and all of them rewrite the same tables and plots. The writers
# serialise on ONE lock file per output directory, so a reader never sees a
# half-written table and two writers never interleave. flock is released by
# the kernel when the holder dies, so a crashed writer leaves nothing stale.
# A writer that still cannot get the lock after `wait_sec` writes WITHOUT it
# and says so: derived tables must never hold up the next training arm.
#
# Not re-entrant: do not nest two exclusive() blocks on the same path.
import contextlib
import errno
import fcntl
import os
import sys
import time

WRITER_LOCK = '.results_writers.lock'   # one lock for every writer of <out>
WAIT_SEC = 900                           # a refresh takes about a minute


def writer_lock(out_dir):
    """Path of the lock guarding every file written into `out_dir`."""
    return os.path.join(out_dir, WRITER_LOCK)


@contextlib.contextmanager
def exclusive(path, wait_sec=WAIT_SEC):
    """Hold the exclusive lock on `path` for the with-block.

    Yields True when the lock is held, False when it was given up (the body
    still runs, unprotected, after the warning).
    """
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fh = open(path, 'a+')
    held = False
    try:
        deadline = time.time() + wait_sec
        while True:
            try:
                fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
                held = True
                break
            except OSError as e:
                if e.errno not in (errno.EACCES, errno.EAGAIN):
                    raise
                if time.time() >= deadline:
                    print(f'[file_lock] {path} still held after {wait_sec:.0f}s; '
                          f'writing WITHOUT the lock', file=sys.stderr)
                    break
                time.sleep(0.5)
        yield held
    finally:
        if held:
            fcntl.flock(fh, fcntl.LOCK_UN)
        fh.close()
