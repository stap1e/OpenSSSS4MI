# Test (i)/(vi): loss equivalence — plain-python runner, CPU synthetic tensors.
#   1. weighted_supervised_loss(w=ones) == TMV2 masked_supervised_loss(mask=all-valid)
#      in value AND gradient;
#   2. weighted_supervised_loss(w=binary mask, retained_mean) == TMV2 with the
#      same mask (value + gradient);
#   3. continuous wean w_c=1 on foreground classes == TMV2 all_mastered mask;
#   4. TMV2 Dice != utils.util.DiceLoss (documents the Q1/R2 non-equivalence);
#   5. GT-absent classes / fully-masked batch -> no NaN, differentiable zero;
#   6. original_mean denominator changes scale (documented normalization control).
import os
import sys

import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..')))

from semi.experiments.common import tmv2  # noqa: E402
from semi.experiments.common.supervised_loss_adapter import weighted_supervised_loss  # noqa: E402
from semi.experiments.common.masks import (  # noqa: E402
    class_wean_fraction_from_recall, mask_weight_from_class_wean)
from utils.util import DiceLoss  # noqa: E402


def _synthetic(B=2, C=5, D=6, H=6, W=6, seed=0, ignore_frac=0.05):
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn(B, C, D, H, W, generator=g, requires_grad=True)
    target = torch.randint(0, C, (B, D, H, W), generator=g)
    ignore = torch.rand(B, D, H, W, generator=g) < ignore_frac
    target[ignore] = 255
    # make one foreground class absent (class 3)
    target[target == 3] = 4
    return logits, target


def _clone_pair(logits):
    return (logits.detach().clone().requires_grad_(True),
            logits.detach().clone().requires_grad_(True))


def test_ones_equals_tmv2_no_mask():
    logits, target = _synthetic()
    l1, l2 = _clone_pair(logits)
    ce_a, dice_a, info_a = tmv2.masked_supervised_loss(
        l1, target, torch.ones_like(target, dtype=torch.bool))
    w = torch.ones_like(target, dtype=torch.float32)
    ce_b, dice_b, info_b = weighted_supervised_loss(l2, target, w)
    assert torch.allclose(ce_a, ce_b, rtol=1e-6), (ce_a, ce_b)
    assert torch.allclose(dice_a, dice_b, rtol=1e-6), (dice_a, dice_b)
    (ce_a + dice_a).backward()
    (ce_b + dice_b).backward()
    assert torch.allclose(l1.grad, l2.grad, atol=1e-7), \
        (l1.grad.flatten()[:5], l2.grad.flatten()[:5])
    assert info_a['active_foreground_classes'] == info_b['active_foreground_classes']
    return 'w=ones == TMV2 unmasked (value+grad)'


def test_binary_mask_equals_tmv2():
    logits, target = _synthetic(seed=1)
    mastered = torch.zeros(5, dtype=torch.bool)
    mastered[1] = True
    mastered[4] = True
    teacher_conf = torch.rand_like(target, dtype=torch.float32)
    teacher_pred = torch.randint(0, 5, target.shape)
    for mode in ('all_mastered', 'high_conf_mastered', 'none'):
        l1, l2 = _clone_pair(logits)
        mask, _ = tmv2.build_labeled_valid_mask(
            target, mastered, teacher_conf, teacher_pred, mode, 0.5)
        ce_a, dice_a, _ = tmv2.masked_supervised_loss(l1, target, mask)
        ce_b, dice_b, _ = weighted_supervised_loss(l2, target, mask.float())
        assert torch.allclose(ce_a, ce_b, rtol=1e-6), (mode, ce_a, ce_b)
        assert torch.allclose(dice_a, dice_b, rtol=1e-6), (mode, dice_a, dice_b)
        (ce_a + dice_a).backward()
        (ce_b + dice_b).backward()
        assert torch.allclose(l1.grad, l2.grad, atol=1e-7), f'grad mismatch mode={mode}'
    return 'binary mask == TMV2 masked loss (3 modes, value+grad)'


def test_continuous_full_wean_equals_all_mastered():
    logits, target = _synthetic(seed=2)
    nclass = 5
    mastered = torch.zeros(nclass, dtype=torch.bool)
    mastered[1] = True
    mastered[4] = True
    teacher_conf = torch.ones_like(target, dtype=torch.float32)
    teacher_pred = target.clone().clamp(min=0)  # always right
    l1, l2 = _clone_pair(logits)
    mask, _ = tmv2.build_labeled_valid_mask(
        target, mastered, teacher_conf, teacher_pred, 'all_mastered', 0.5)
    ce_a, dice_a, _ = tmv2.masked_supervised_loss(l1, target, mask)
    wean = torch.zeros(nclass)
    wean[1] = 1.0
    wean[4] = 1.0
    w, _ = mask_weight_from_class_wean(target, wean, nclass)
    ce_b, dice_b, _ = weighted_supervised_loss(l2, target, w)
    assert torch.allclose(ce_a, ce_b, rtol=1e-6), (ce_a, ce_b)
    assert torch.allclose(dice_a, dice_b, rtol=1e-6), (dice_a, dice_b)
    (ce_a + dice_a).backward()
    (ce_b + dice_b).backward()
    assert torch.allclose(l1.grad, l2.grad, atol=1e-7)
    # and w=0 wean everywhere == nomask
    wean0 = torch.zeros(nclass)
    w0, _ = mask_weight_from_class_wean(target, wean0, nclass)
    l3 = logits.detach().clone().requires_grad_(True)
    l4 = logits.detach().clone().requires_grad_(True)
    ce_c, dice_c, _ = tmv2.masked_supervised_loss(l3, target, torch.ones_like(target, dtype=torch.bool))
    ce_d, dice_d, _ = weighted_supervised_loss(l4, target, w0)
    assert torch.allclose(ce_c, ce_d, rtol=1e-6) and torch.allclose(dice_c, dice_d, rtol=1e-6)
    return 'continuous w_c in {0,1} == TMV2 hard routing; w_c=0 == nomask'


def test_tmv2_dice_differs_from_fixmatch_diceloss():
    logits, target = _synthetic(seed=3)
    dl = DiceLoss(5)
    fm_dice = dl(logits.detach(), target)
    ce, dice_tmv2, _ = tmv2.masked_supervised_loss(
        logits.detach().clone(), target, torch.ones_like(target, dtype=torch.bool))
    assert not torch.allclose(fm_dice, dice_tmv2, rtol=1e-3), \
        f'expected TMV2 Dice != FixMatch DiceLoss, got {fm_dice} vs {dice_tmv2}'
    return (f'TMV2 Dice != utils DiceLoss (documented; '
            f'fm={float(fm_dice):.4f} vs tmv2={float(dice_tmv2):.4f})')


def test_no_nan_edges():
    logits, target = _synthetic(seed=4)
    # fully masked batch
    w = torch.zeros_like(target, dtype=torch.float32)
    ce, dice, info = weighted_supervised_loss(logits.detach().clone(), target, w)
    assert torch.isfinite(ce) and torch.isfinite(dice) and float(ce) == 0.0
    # ignore-only target
    t255 = torch.full_like(target, 255)
    ce2, dice2, _ = weighted_supervised_loss(logits.detach().clone(), t255, torch.ones_like(t255))
    assert torch.isfinite(ce2) and float(ce2) == 0.0
    # absent-class-only target (background only)
    tbg = torch.zeros_like(target)
    ce3, dice3, info3 = weighted_supervised_loss(logits.detach().clone(), tbg, torch.ones_like(tbg))
    assert torch.isfinite(dice3) and info3['dice_classes_in_batch'] == 0
    return 'empty/absent-class batches: differentiable zero, no NaN'


def test_original_mean_changes_scale():
    logits, target = _synthetic(seed=5)
    l1, l2 = _clone_pair(logits)
    keep = (torch.rand_like(target, dtype=torch.float32) > 0.3)
    ce_ret, _, _ = weighted_supervised_loss(l1, target, keep.float(),
                                            ce_denominator='retained_mean')
    ce_org, _, _ = weighted_supervised_loss(l2, target, keep.float(),
                                            ce_denominator='original_mean')
    assert float(ce_ret) > float(ce_org) > 0.0, (float(ce_ret), float(ce_org))
    return (f'original_mean normalization control changes CE scale: '
            f'retained={float(ce_ret):.4f} > original={float(ce_org):.4f}')


def test_wean_fraction_bounds():
    r = torch.tensor([0.0, 0.80, 0.85, 0.90, 0.95, 1.0], dtype=torch.float64)
    w = class_wean_fraction_from_recall(r, fn='linear', lo=0.85, hi=0.95, nclass=6)
    assert float(w[0]) == 0.0 and abs(float(w[2])) < 1e-12 \
        and abs(float(w[4]) - 1.0) < 1e-12
    assert float(w.min()) >= 0.0 and float(w.max()) <= 1.0
    # monotone non-decreasing in R
    assert bool(torch.all(w[1:] >= w[:-1]))
    try:
        class_wean_fraction_from_recall(r, fn='linear', lo=0.95, hi=0.85)
        raise AssertionError('lo>hi must raise')
    except ValueError:
        pass
    # float32 inputs (live EMA tensors) still bounded
    w32 = class_wean_fraction_from_recall(torch.tensor([0.0, 0.5, 0.9, 0.99, 1.0, 0.1]),
                                          fn='linear', lo=0.85, hi=0.95, nclass=6)
    assert float(w32.min()) >= 0.0 and float(w32.max()) <= 1.0
    return 'wean fraction g(R): bounded, monotone, background pinned'


def run_tests():
    return [
        test_ones_equals_tmv2_no_mask(),
        test_binary_mask_equals_tmv2(),
        test_continuous_full_wean_equals_all_mastered(),
        test_tmv2_dice_differs_from_fixmatch_diceloss(),
        test_no_nan_edges(),
        test_original_mean_changes_scale(),
        test_wean_fraction_bounds(),
    ]


if __name__ == '__main__':
    for msg in run_tests():
        print('PASS:', msg)
    print('test_loss_equivalence: ALL PASS')
