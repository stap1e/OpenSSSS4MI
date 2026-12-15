#!/usr/bin/env python
# Driver of the OFFLINE diagnostics of Research Task SGDyna (the registry and
# the queue call it). Nothing here trains a model: every experiment loads a
# full checkpoint, works at a FIXED state on FIXED batches and writes CSV
# tables under results/structured_gradient_dynamics/offline/.
#
#   A  counterfactual supervision gradient decomposition (4 REF checkpoints)
#   B  real unlabeled gradient diversity + empirical supervised subspace
#   C  real AdamW counterfactual updates (task utility) + F function space
#   P  paired sets on one state: Full GT / Masked GT / Masked pseudo against
#      Real U and Joint (Figure 3), with subspace novelty and g_V alignment
#   E  data pools Full2000 / Pool200 / LPool10 at the seed-1026 REF state
#   G  local curvature of the supervised loss (middle checkpoint)
#   T  temporal coherence of the D0-D3 branches (needs epoch-44 checkpoints)
#   V  validation loss (cross-entropy) of the epoch-44 states of REF and D0-D3
#   W  validation loss of the trained pool arms at their common epoch (a snapshot)
#
# Exit codes: 0 done | 1 failed | 3 module not ready | 4 nothing run: the
# pass runs elsewhere / its outputs exist / it waits for checkpoints.
#
#   python semi/experiments/sgdyna_diagnostics.py --experiment A --device cuda:1
import argparse
import os
import sys
import time
import traceback

sys.path.insert(0, __file__.rsplit('/semi/', 1)[0])

from semi.experiments.sgdyna import config as C  # noqa: E402

OFFLINE_DIR = os.path.join(C.OUT_DIR, 'offline')


def _log(msg):
    print(f'[{time.strftime("%F %T")}] {msg}', flush=True)

# an experiment is switched on here only once its module is complete and has
# passed a smoke test on real data
READY = {'A': True, 'B': True, 'C': True, 'E': True, 'G': True, 'P': True, 'T': True, 'V': True, 'W': True}

# registry entries that share one pass (C:adamw_counterfactual and
# F:function_space both run the Experiment C pass) -> the files that prove it
PASS_FILES = {'C': ('C_adamw', 'F_function')}


def _claim_pass(exp):
    """0 = the pass is complete, 4 = it runs in another process, None = this
    process holds the lock (released in main's finally). No torch import: an
    entry that only probes costs well under a second."""
    done = all(os.path.exists(os.path.join(OFFLINE_DIR, f'{pre}_{ck[0]}.csv'))
               for ck in C.CHECKPOINTS for pre in PASS_FILES[exp])
    if done:
        _log(f'{exp}: outputs of this pass already exist')
        return 0
    os.makedirs(OFFLINE_DIR, exist_ok=True)
    path = os.path.join(OFFLINE_DIR, f'{exp}.pass.lock')
    for _ in range(2):
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                with open(path) as fh:
                    other = int(fh.read().strip() or 0)
            except (OSError, ValueError):
                other = 0
            alive = False
            if other and other != os.getpid():
                try:
                    os.kill(other, 0)
                    alive = True
                except OSError:
                    alive = False
            if alive:
                _log(f'{exp}: this pass already runs as pid {other}; nothing done here')
                return 4
            os.remove(path)                            # lock of a process that no longer exists
        else:
            with os.fdopen(fd, 'w') as fh:
                fh.write(str(os.getpid()))
            return None
    return 4


def _release_pass(exp):
    try:
        os.remove(os.path.join(OFFLINE_DIR, f'{exp}.pass.lock'))
    except OSError:
        pass


def _t_waiting():
    """Branches whose full states fork_ep39 and fork_ep44 are not both on disk
    (the same rule as temporal_coherence.waiting_for, without importing torch)."""
    from semi.experiments.sgdyna.registry import D_TAG
    out = []
    for mode in ('D0', 'D1', 'D2', 'D3'):
        d = C.ref_dir(f'sg_{C.DATASET}_s{C.SEED}_{mode}_{D_TAG[mode]}')
        if not all(os.path.exists(os.path.join(d, f'fork_ep{e}.pth')) for e in (39, 44)):
            out.append(mode)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--experiment', required=True, choices=sorted(READY))
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--mem-gb', type=float, default=4.0)
    ap.add_argument('--checkpoints', default='', help='comma list of checkpoint labels (default: all)')
    a = ap.parse_args(argv)
    exp = a.experiment
    if not READY.get(exp, False):
        _log(f'{exp}: module not ready yet')
        return 3
    if exp == 'T':
        waiting = _t_waiting()                        # file check only: no GPU while the branches run
        if waiting:
            _log(f'T: fork_ep39 / fork_ep44 missing for branches {waiting}; nothing run')
            return 4
    if exp == 'V':
        from semi.experiments.sgdyna import endpoint_val_loss as _VL   # no torch at import: a file check only
        if not _VL.todo_pairs() and _VL.waiting_for():
            _log(f'V: nothing new to measure; epoch-44 state missing for {_VL.waiting_for()}')
            return 4
    held = exp in PASS_FILES
    if held:
        rc = _claim_pass(exp)
        if rc is not None:
            return rc
    # only now torch and the training code are imported (about 4 s of CPU)
    from semi.experiments.sgdyna import offline_common as O
    O.setup(a.device, a.mem_gb)
    os.makedirs(O.OFFLINE_DIR, exist_ok=True)
    O.log(f'=== experiment {exp} on {a.device} (cap {a.mem_gb} GB), pid {os.getpid()} ===')
    try:
        if exp == 'A':
            from semi.experiments.sgdyna import counterfactual_supervision as M
            M.main(_select(a.checkpoints), out_dir=O.OFFLINE_DIR)
        elif exp == 'B':
            from semi.experiments.sgdyna import gradient_distribution as M
            M.main(_select(a.checkpoints))
        elif exp == 'P':
            from semi.experiments.sgdyna import paired_sets as M
            M.main(_select(a.checkpoints))
        elif exp == 'C':
            from semi.experiments.sgdyna import optimizer_counterfactual as M
            M.main(_select(a.checkpoints))
        elif exp == 'E':
            from semi.experiments.sgdyna import data_pools as M
            M.main()
        elif exp == 'G':
            from semi.experiments.sgdyna import local_curvature as M
            M.main()
        elif exp == 'T':
            from semi.experiments.sgdyna import temporal_coherence as M
            M.main()
        elif exp == 'V':
            from semi.experiments.sgdyna import endpoint_val_loss as M
            rc = M.main()
            if rc:
                return rc
        elif exp == 'W':
            from semi.experiments.sgdyna import pool_val_loss as M
            if not M.plan()[0]:                         # file check only (no state yet): wait
                return 4
            M.run()
    except Exception:
        traceback.print_exc()
        O.log(f'=== experiment {exp} FAILED ===')
        return 1
    finally:
        if held:
            _release_pass(exp)
    O.log(f'=== experiment {exp} done ===')
    return 0


def _select(labels):
    if not labels:
        return None
    want = labels.split(',')
    return [c for c in C.CHECKPOINTS if c[0] in want]


if __name__ == '__main__':
    sys.exit(main())
