# Paired-stream machinery for Phase-2 counterfactual probes.
#
# Old checkpoints carry no RNG/sampler state (repo_audit R6), so a fork from an
# old run can never be an exact trajectory continuation. What we CAN make exact
# is the pairing BETWEEN the new branches:
#   * capture_rng_states()/restore_rng_states() — python / numpy / torch CPU /
#     torch CUDA states snapshotted once at the fork and restored at the start
#     of every branch, so all branches see an identical RNG trajectory;
#   * RecordingTwoStreamSampler — wraps the canonical TwoStreamBatchSampler and
#     records, per yielded batch, the exact dataset indices (unlabeled block
#     first, then labeled block, mirroring TwoStreamBatchSampler.__iter__);
#   * ReplayBatchSampler — re-yields a recorded index stream verbatim, so every
#     branch consumes the same case IDs in the same order.
#
# Exactness labelling rules (enforced by the probe entry):
#   loader_workers == 0  +  RNG restored  +  replay stream  -> 'exact_replay'
#   anything else                                          -> 'approximate_matched_finetuning'
import itertools

import numpy as np
import torch

from . import tmv2  # noqa: F401  (keeps project root on sys.path)

TwoStreamBatchSampler = None  # imported lazily from utils.efficient to avoid
# importing h5py/torchvision when tests only need the RNG helpers.


def _efficient():
    global TwoStreamBatchSampler
    if TwoStreamBatchSampler is None:
        from utils.efficient import TwoStreamBatchSampler as _T
        TwoStreamBatchSampler = _T
    return TwoStreamBatchSampler


# ---------------------------------------------------------------------------
# RNG capture / restore
# ---------------------------------------------------------------------------

def capture_rng_states():
    """Snapshot python / numpy / torch CPU / torch CUDA RNG states."""
    import random
    states = {
        'python': random.getstate(),
        'numpy': np.random.get_state(),
        'torch_cpu': torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        states['torch_cuda'] = [torch.cuda.get_rng_state(d)
                                for d in range(torch.cuda.device_count())]
    return states


def restore_rng_states(states):
    import random
    random.setstate(states['python'])
    np.random.set_state(states['numpy'])
    torch.set_rng_state(states['torch_cpu'].to(dtype=torch.uint8) if hasattr(states['torch_cpu'], 'to') else states['torch_cpu'])
    if 'torch_cuda' in states and torch.cuda.is_available():
        for d, s in enumerate(states['torch_cuda']):
            try:
                torch.cuda.set_rng_state(s, device=d)
            except Exception:
                pass  # device count shrank (e.g., CPU-only test): skip quietly


def rng_states_equal(a, b):
    """Structural equality check used by the unit tests."""
    if a['python'] != b['python']:
        return False
    if a['numpy'][0] != b['numpy'][0] or not np.array_equal(a['numpy'][1], b['numpy'][1]):
        return False
    return bool(torch.equal(a['torch_cpu'], b['torch_cpu']))


# ---------------------------------------------------------------------------
# Recording / replay of the two-stream batch order
# ---------------------------------------------------------------------------

class RecordingTwoStreamSampler:
    """Wraps the canonical TwoStreamBatchSampler; records every yielded batch's
    dataset indices (concat-space: labeled = 0..L-1, unlabeled = L..L+U-1).
    The recording is the replayable batch stream for sibling branches."""

    def __init__(self, primary_indices, secondary_indices, batch_size,
                 secondary_batch_size):
        _cls = _efficient()
        self._inner = _cls(primary_indices, secondary_indices,
                           batch_size, secondary_batch_size)
        self.records = []  # list[list[int]]

    def __iter__(self):
        for batch in self._inner:
            self.records.append(list(batch))
            yield batch

    def __len__(self):
        return len(self._inner)

    def save(self, path):
        import json
        with open(path, 'w') as f:
            json.dump({'batches': self.records}, f)


class ReplayBatchSampler:
    """Yields exactly the recorded batches, in order, then raises StopIteration
    (len == number of recorded batches). No RNG consumption at all."""

    def __init__(self, batches):
        self.batches = [list(b) for b in batches]

    def __iter__(self):
        yield from self.batches

    def __len__(self):
        return len(self.batches)


def load_recorded_batches(path):
    import json
    with open(path) as f:
        return json.load(f)['batches']


def indices_to_case_names(batch_indices, labeled_names, unlabeled_names):
    """Map concat-space dataset indices to (unlabeled_names, labeled_names)
    preserving the TwoStream order (primary/unlabeled block first)."""
    len_l = len(labeled_names)
    unl, lab = [], []
    for idx in batch_indices:
        idx = int(idx)
        if idx < len_l:
            lab.append(labeled_names[idx])
        else:
            unl.append(unlabeled_names[idx - len_l])
    return unl, lab


def branch_manifest(init_ckpt_path, init_ckpt_sha256, rng_protocol,
                    stream_protocol, pairing_label, branches):
    """branch_manifest.json content: initial ckpt hash + RNG/replay protocol +
    honest exactness label (task book §7)."""
    return {
        'init_checkpoint': init_ckpt_path,
        'init_checkpoint_sha256': init_ckpt_sha256,
        'rng_protocol': rng_protocol,
        'batch_stream_protocol': stream_protocol,
        'pairing_label': pairing_label,  # 'exact_replay' | 'approximate_matched_finetuning'
        'branches': branches,
        'note': ('Old checkpoints contain no RNG/sampler state; the INITIAL '
                 'state is never an exact trajectory continuation. The pairing '
                 'label describes only the fairness BETWEEN branches.'),
    }
