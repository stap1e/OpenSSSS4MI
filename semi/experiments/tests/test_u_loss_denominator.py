# Test (v): U-loss denominator contract.
# semi/TriggerMatchV2.py:733 normalizes the unlabeled CE by valid_u.sum() (ALL
# valid voxels), NOT by the selected count. Every U-on/off intervention must
# remove entries from the NUMERATOR only; unselected pseudo-label entries must
# produce exactly zero gradient.
import os
import sys

import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..')))

from semi.experiments.common.supervised_loss_adapter import build_u_selection  # noqa: E402


def test_denominator_constant_under_u_off():
    torch.manual_seed(0)
    B, C, D, H, W = 1, 5, 4, 4, 4
    conf = torch.rand(B, D, H, W)
    pseudo = torch.randint(0, C, (B, D, H, W))
    valid = torch.ones_like(pseudo, dtype=torch.bool)
    sel_on, info_on = build_u_selection(conf, pseudo, valid, 0.5)
    sel_off, info_off = build_u_selection(conf, pseudo, valid, 0.5,
                                          exclude_classes=(2,))
    assert info_off['denominator'] == info_on['denominator']
    assert int(sel_on.sum()) - int(sel_off.sum()) == info_off['excluded_voxels']
    assert not bool((sel_off & (pseudo == 2)).any())
    assert torch.equal(sel_off & (pseudo != 2), sel_on & (pseudo != 2))
    return 'U off: numerator-only exclusion, denominator untouched'


def test_denominator_is_valid_sum_not_selected():
    torch.manual_seed(1)
    conf = torch.tensor([[[[0.99, 0.01], [0.99, 0.01]]]])  # 1x1x2x2
    pseudo = torch.zeros(1, 1, 2, 2, dtype=torch.long)
    valid = torch.ones(1, 1, 2, 2, dtype=torch.bool)
    sel, info = build_u_selection(conf, pseudo, valid, 0.5)
    assert int(sel.sum()) == 2 and info['valid_voxels'] == 4
    logits = torch.zeros(1, 5, 1, 2, 2, requires_grad=True)
    ce_map = torch.nn.functional.cross_entropy(logits, pseudo, reduction='none')
    loss = (ce_map * sel).sum() / valid.sum().clamp_min(1)
    loss.backward()
    # unselected voxels contribute nothing even though their pseudo label is 0
    assert float(loss) < float(ce_map.sum() / sel.sum().clamp_min(1))
    return 'selected normalization differs from valid_u.sum() (contract documented)'


def test_unselected_no_gradient():
    torch.manual_seed(2)
    B, C, D, H, W = 1, 5, 4, 4, 4
    logits = torch.randn(B, C, D, H, W, requires_grad=True)
    pseudo = torch.randint(0, C, (B, D, H, W))
    conf = torch.rand(B, D, H, W)
    valid = torch.ones_like(pseudo, dtype=torch.bool)
    sel, _ = build_u_selection(conf, pseudo, valid, 0.5)
    ce_map = torch.nn.functional.cross_entropy(logits, pseudo, reduction='none')
    ((ce_map * sel).sum() / valid.sum().clamp_min(1)).backward()
    unselected_slice = logits.grad[0][:, ~sel[0]]
    assert torch.equal(unselected_slice, torch.zeros_like(unselected_slice))
    return 'unselected pseudo-label entries: exactly zero gradient'


def test_denominator_deviation_refused():
    try:
        build_u_selection(torch.rand(1, 2, 2), torch.zeros(1, 2, 2, dtype=torch.long),
                          torch.ones(1, 2, 2, dtype=torch.bool), 0.5,
                          denominator='selected_mean')
        raise AssertionError('silent denominator deviation must raise')
    except ValueError:
        pass
    return 'any denominator other than valid_u.sum() fails fast'


def run_tests():
    return [
        test_denominator_constant_under_u_off(),
        test_denominator_is_valid_sum_not_selected(),
        test_unselected_no_gradient(),
        test_denominator_deviation_refused(),
    ]


if __name__ == '__main__':
    for msg in run_tests():
        print('PASS:', msg)
    print('test_u_loss_denominator: ALL PASS')
