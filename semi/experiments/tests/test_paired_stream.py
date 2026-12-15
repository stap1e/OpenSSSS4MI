# Test (vi): paired stream — RNG capture/restore, batch record/replay, branch
# loss reproducibility. CPU only.
import os
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..')))

from semi.experiments.common import paired_stream as ps  # noqa: E402
from semi.experiments.common.supervised_loss_adapter import build_u_selection  # noqa: E402


def _consume():
    import random
    for _ in range(3):
        random.random()
        np.random.rand()
        torch.rand(1)


def test_rng_capture_restore():
    import random
    random.seed(1)
    np.random.seed(1)
    torch.manual_seed(1)
    _consume()
    snap = ps.capture_rng_states()
    a = (random.random(), float(np.random.rand()), float(torch.rand(1)))
    ps.restore_rng_states(snap)
    b = (random.random(), float(np.random.rand()), float(torch.rand(1)))
    assert a == b, (a, b)
    return 'RNG capture/restore roundtrip (python+numpy+torch)'


def test_record_replay_roundtrip():
    labeled = [f'caseL{i}' for i in range(4)]
    unlabeled = [f'caseU{i}' for i in range(16)]
    len_l = len(labeled)
    # plausible concat-space stream: unlabeled block first, labeled second
    batches = [[len_l + u for u in (3, 1, 2, 0)] + [l for l in (2, 0, 1, 3)]
               for _ in range(5)]
    import json
    with tempfile.NamedTemporaryFile('w', suffix='.json', delete=False) as f:
        json.dump({'batches': batches}, f)
        path = f.name
    loaded = ps.load_recorded_batches(path)
    sampler = ps.ReplayBatchSampler(loaded)
    out = [b for b in sampler]
    assert out == batches and len(sampler) == len(batches)
    unl, lab = ps.indices_to_case_names(batches[0], labeled, unlabeled)
    assert unl == ['caseU3', 'caseU1', 'caseU2', 'caseU0']
    assert lab == ['caseL2', 'caseL0', 'caseL1', 'caseL3']
    os.unlink(path)
    return 'batch stream record/replay roundtrip (TwoStream order preserved)'


def test_branch_loss_reproducible():
    """(vi) identical fork state + restored RNG + replayed selection stream ->
    identical loss sequence across branches; the intervention branch differs."""
    torch.manual_seed(7)
    logits = torch.randn(2, 5, 4, 4, 4)
    pseudo = torch.randint(0, 5, (2, 4, 4, 4))
    valid = torch.ones_like(pseudo, dtype=torch.bool)

    def branch_run(exclude_class=None):
        torch.manual_seed(123)
        snap = ps.capture_rng_states()
        ps.restore_rng_states(snap)  # every branch starts from the same fork
        sel_conf = torch.rand(2, 4, 4, 4)  # identical stream across branches
        sel, _ = build_u_selection(
            sel_conf, pseudo, valid, 0.5,
            exclude_classes=() if exclude_class is None else (exclude_class,))
        ce = torch.nn.functional.cross_entropy(logits, pseudo, reduction='none')
        return float(((ce * sel).sum() / valid.sum().clamp_min(1)).item())

    l1, l2, l3 = branch_run(), branch_run(), branch_run(exclude_class=2)
    assert l1 == l2, (l1, l2)
    assert l3 != l1
    return 'branch losses reproducible from identical fork state (vi)'


def run_tests():
    return [
        test_rng_capture_restore(),
        test_record_replay_roundtrip(),
        test_branch_loss_reproducible(),
    ]


if __name__ == '__main__':
    for msg in run_tests():
        print('PASS:', msg)
    print('test_paired_stream: ALL PASS')
