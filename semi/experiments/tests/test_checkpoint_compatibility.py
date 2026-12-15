# Test (viii): checkpoint compatibility — research format roundtrip; old TMV2
# format loads but is NEVER reported as exact resume (no RNG state).
import os
import sys
import tempfile

import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..')))

from semi.experiments.common import tmv2  # noqa: E402
from semi.experiments.common import checkpoints as rck  # noqa: E402


class _TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(4, 3)


def test_research_roundtrip(tmpdir=None):
    model = _TinyModel()
    ema = _TinyModel()
    state = tmv2.create_trigger_state(5)
    opt = torch.optim.AdamW(model.parameters())
    ckpt = rck.make_research_checkpoint(
        model, ema, opt, epoch=3, iter_num=42, trigger_state=state,
        extra={'experiment': 'unit-test'})
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, 'latest.pth')
        rck.save_research_checkpoint(ckpt, path)
        m2, e2 = _TinyModel(), _TinyModel()
        o2 = torch.optim.AdamW(m2.parameters())
        info = rck.load_tmv2_run(path, model=m2, model_ema=e2, optimizer=o2,
                                 nclass=5)
        assert info['epoch'] == 3 and info['iter_num'] == 42
        assert info['has_rng_states'] and info['exact_resume'] is True
        assert torch.equal(info['trigger_state']['mastered'],
                           state['mastered'])
        for p1, p2 in zip(model.parameters(), m2.parameters()):
            assert torch.equal(p1, p2)
    return 'research checkpoint roundtrip incl. rng_states + trigger_state'


def test_old_format_not_exact(tmpdir=None):
    model = _TinyModel()
    state = tmv2.create_trigger_state(5)
    # canonical TMV2 schema (semi/TriggerMatchV2.py:977-1009): NO rng_states
    old = {'model': model.state_dict(), 'model_ema': model.state_dict(),
           'optimizer': None, 'epoch': 7, 'iter_num': 100,
           'previous_best': 0.5, 'previous_best_ema': 0.5,
           'best_epoch': 6, 'best_epoch_ema': 6, 'start_time': 0.0,
           'trigger_state': tmv2.trigger_state_to_checkpoint(state),
           'trigger_args': {'trigger_enter_recall_thresh': 0.95}}
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, 'old.pth')
        torch.save(old, path)
        info = rck.load_tmv2_run(path, nclass=5)
        assert not info['has_rng_states']
        assert info['exact_resume'] is False  # must NEVER claim exact resume
        assert info['trigger_state'] is not None
    return 'old TMV2 format: loads, exact_resume=False enforced (viii)'


def test_missing_keys_rejected():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, 'bad.pth')
        torch.save({'epoch': 1}, path)
        try:
            rck.load_tmv2_run(path)
            raise AssertionError('missing model keys must raise')
        except KeyError:
            pass
    return 'checkpoint without model/model_ema rejected'


def test_isolation_guard():
    try:
        rck.assert_output_checkpoint_isolated(
            './checkpoints/TMV2_ablation/TriggerMatchV2/x')
        raise AssertionError('protected family must be refused')
    except ValueError:
        pass
    ok = rck.assert_output_checkpoint_isolated(
        './checkpoints/TM_Mechanism_V2/train_mask_mechanisms/x')
    assert 'TM_Mechanism_V2' in ok
    return 'output isolation guard refuses protected checkpoint families'


def run_tests():
    return [
        test_research_roundtrip(),
        test_old_format_not_exact(),
        test_missing_keys_rejected(),
        test_isolation_guard(),
    ]


if __name__ == '__main__':
    for msg in run_tests():
        print('PASS:', msg)
    print('test_checkpoint_compatibility: ALL PASS')
