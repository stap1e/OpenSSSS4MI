# Test (ii): budget matching — exact per-step voxel counts including
# background/ignore/absent classes, degenerate-reference guard, determinism.
import os
import sys

import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..')))

from semi.experiments.common import masks  # noqa: E402


def _target(seed=0, C=5, D=6, H=6, W=6):
    g = torch.Generator().manual_seed(seed)
    t = torch.randint(0, C, (D, H, W), generator=g)
    t[torch.rand(D, H, W, generator=g) < 0.05] = 255
    t[t == 3] = 4  # class 3 absent
    return t


def test_random_global_exact_budget():
    t = _target(0)
    gen = torch.Generator().manual_seed(7)
    w, info = masks.mask_weight_random_global(t, budget_voxels=50, nclass=5,
                                              generator=gen)
    removed = int((w == 0).sum().item())
    assert removed == 50, removed
    # only GT foreground voxels removed: no background, no ignore
    assert int(((w == 0) & (t == 0)).sum().item()) == 0
    assert int(((w == 0) & (t == 255)).sum().item()) == 0
    assert int(((w == 0) & (t == 3)).sum().item()) == 0  # absent class
    assert sum(info['removed_per_class'].values()) == 50
    assert info['budget_mismatch_per_class'] == {}
    return 'random_global_budget removes exactly the requested GT-fg voxels'


def test_random_global_overflow_records_mismatch():
    t = _target(1)
    total_fg = int(((t > 0) & (t != 255)).sum().item())
    w, info = masks.mask_weight_random_global(t, budget_voxels=total_fg + 10,
                                              nclass=5,
                                              generator=torch.Generator().manual_seed(1))
    assert int((w == 0).sum().item()) == total_fg
    assert info['budget_mismatch_per_class'].get('global') == 10
    assert not _strict(info)
    return 'budget overflow: capping + mismatch recorded (not strict-matched)'


def _strict(info):
    return not info.get('budget_mismatch_per_class')


def test_random_per_class_exact():
    t = _target(2)
    per_class_available = {c: int(((t == c) & (t != 255)).sum().item())
                           for c in range(1, 5)}
    budgets = {1: 10, 2: 5, 3: 4, 4: 0}
    w, info = masks.mask_weight_random_per_class(
        t, budgets, nclass=5, generator=torch.Generator().manual_seed(3))
    for c, b in budgets.items():
        if c == 3:
            continue  # absent class: 0 available
        got = int(((w == 0) & (t == c)).sum().item())
        assert got == min(b, per_class_available[c]), (c, got, b)
        if b > per_class_available[c]:
            assert info['budget_mismatch_per_class'][str(c)] == b - per_class_available[c]
    assert int(((w == 0) & (t == 0)).sum().item()) == 0  # background kept
    assert int(((w == 0) & (t == 255)).sum().item()) == 0  # ignore kept
    try:
        masks.mask_weight_random_per_class(
            t, {0: 3}, nclass=5, generator=torch.Generator().manual_seed(1))
        raise AssertionError('background weaning must raise')
    except ValueError:
        pass
    return 'random_class_budget: per-class counts exact; background/ignore kept'


def test_degenerate_reference_guard():
    try:
        masks.assert_non_degenerate_reference('all_mastered')
        raise AssertionError('all_mastered reference must be rejected')
    except ValueError:
        pass
    masks.assert_non_degenerate_reference('all_mastered', allow_degenerate=True)
    masks.assert_non_degenerate_reference('high_conf_mastered')
    return 'degenerate guard: all_mastered+class-budget refused unless allowed'


def test_temporal_shuffle_total():
    t = _target(4)
    w, info = masks.mask_weight_temporal_shuffle(
        t, total_budget=40, nclass=5, generator=torch.Generator().manual_seed(5))
    assert int((w == 0).sum().item()) == 40
    assert int(((w == 0) & (t == 0)).sum().item()) == 0
    return 'random_temporal_budget: step total matched, random class allocation'


def test_determinism_with_generator():
    t = _target(6)
    w1, _ = masks.mask_weight_random_global(t, 30, 5,
                                            generator=torch.Generator().manual_seed(11))
    w2, _ = masks.mask_weight_random_global(t, 30, 5,
                                            generator=torch.Generator().manual_seed(11))
    assert torch.equal(w1, w2)
    # and the global RNG is untouched by the mask draw
    torch.manual_seed(99)
    _ = masks.mask_weight_random_global(t, 30, 5,
                                        generator=torch.Generator().manual_seed(11))
    a = torch.rand(4)
    torch.manual_seed(99)
    b = torch.rand(4)
    assert torch.equal(a, b)
    return 'mask draws deterministic + isolated from the global RNG stream'


def test_schedule_roundtrip():
    entries = [
        masks.reference_schedule_entry(0, 0, 'all_mastered', {1: 10, 2: 0},
                                       {1: 20, 2: 5}),
        masks.reference_schedule_entry(1, 0, 'all_mastered', {1: 3},
                                       {1: 20, 2: 5}),
        masks.reference_schedule_entry(2, 0, 'all_mastered', {2: 7},
                                       {1: 20, 2: 5}),
    ]
    import json, tempfile
    with tempfile.NamedTemporaryFile('w', suffix='.jsonl', delete=False) as f:
        for e in entries:
            f.write(json.dumps(e) + '\n')
        path = f.name
    player = masks.ReferenceSchedulePlayer.load(path)
    assert player.at(0)['total_removed'] == 10
    assert player.at(1)['removed_per_class'].get('1') == 3
    assert player.at(2)['removed_per_class'].get('2') == 7
    assert player.at(5)['removed_per_class'].get('2') == 7  # held
    assert player.at(-1) is None  # before first record
    os.unlink(path)
    return 'ReferenceSchedulePlayer: jsonl roundtrip + hold-between-records'


def run_tests():
    return [
        test_random_global_exact_budget(),
        test_random_global_overflow_records_mismatch(),
        test_random_per_class_exact(),
        test_degenerate_reference_guard(),
        test_temporal_shuffle_total(),
        test_determinism_with_generator(),
        test_schedule_roundtrip(),
    ]


if __name__ == '__main__':
    for msg in run_tests():
        print('PASS:', msg)
    print('test_mask_budget: ALL PASS')
