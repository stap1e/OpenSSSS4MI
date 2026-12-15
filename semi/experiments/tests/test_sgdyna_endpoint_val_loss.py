# Tests of the validation-loss pass (sgdyna/endpoint_val_loss.py): the
# summary statistics (paired against REF on the same cases), the bookkeeping
# of measured / missing arms, and on a GPU the protocol itself (per-class Dice
# of the pass against utils/val.py evaluate_3d on a padded toy volume).
#
#   CUDA_VISIBLE_DEVICES="" python semi/experiments/tests/test_sgdyna_endpoint_val_loss.py
import os
import sys
import tempfile

import numpy as np
import pandas as pd
import torch
from torch import nn

sys.path.insert(0, __file__.rsplit('/semi/', 1)[0])

from semi.experiments.sgdyna import endpoint_val_loss as VL  # noqa: E402


def _cases():
    """Three arms, two models, four cases; the branch values are REF plus a known shift."""
    rows = []
    for arm, shift in (('REF', 0.0), ('D1', 0.01), ('D2', -0.02)):
        for model in ('student', 'ema'):
            for i, case in enumerate(('a', 'b', 'c', 'd')):
                # one case moves against the shift, so the paired counts are not trivially 4 / 0
                s = -shift if (case == 'd' and arm == 'D1') else shift
                rows.append(dict(arm=arm, model=model, case=case, dice=0.80 + s + 0.01 * i,
                                 ce_all=0.040 - s, ce_fg=0.40 - s, err_all=0.006, n_vox=100, n_fg=10))
    return pd.DataFrame(rows)


def test_summary_pairs():
    saved = VL.logged_dice
    VL.logged_dice = lambda arm: {'student': 0.80, 'ema': 0.83}
    try:
        s = VL.summarize(_cases()).set_index(['arm', 'model'])
    finally:
        VL.logged_dice = saved
    assert len(s) == 6 and int(s.loc[('D1', 'ema'), 'n_cases']) == 4
    # the Dice mean of REF: 0.80, 0.81, 0.82, 0.83 -> 0.815; the logged value is 0.83
    assert abs(s.loc[('REF', 'ema'), 'dice_mean'] - 0.815) < 1e-12
    assert abs(s.loc[('REF', 'ema'), 'dice_minus_logged'] - (0.815 - 0.83)) < 1e-12
    # D1 against REF: a lower loss (-0.01) and a higher Dice (+0.01) on three cases, the reverse on one
    # (ce is 0.040 - shift with shift +0.01), so the mean paired loss difference is (-0.03 + 0.01) / 4
    d1 = s.loc[('D1', 'ema')]
    assert int(d1['n_paired']) == 4 and abs(d1['d_ce_all_mean'] - (0.01 - 0.03) / 4) < 1e-12
    assert int(d1['n_cases_ce_lower']) == 3 and int(d1['n_cases_ce_higher']) == 1
    assert int(d1['n_cases_dice_higher']) == 3 and int(d1['n_cases_dice_lower']) == 1
    assert abs(d1['d_dice_mean'] - (0.03 - 0.01) / 4) < 1e-12
    # D2 (shift -0.02): a higher loss and a lower Dice on every case
    d2 = s.loc[('D2', 'student')]
    assert int(d2['n_cases_ce_higher']) == 4 and int(d2['n_cases_dice_lower']) == 4
    assert abs(d2['d_ce_all_mean'] - 0.02) < 1e-12 and abs(d2['d_dice_mean'] + 0.02) < 1e-12
    # REF has no paired columns against itself
    assert np.isnan(s.loc[('REF', 'student'), 'd_ce_all_mean'])
    return 'summary: paired differences against REF on the same cases, counts and protocol column'


def test_done_pairs():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, VL.CASES_CSV)
        have, old = VL.done_pairs(path)
        assert have == set() and len(old) == 0                    # nothing stored yet
        rows = [dict(arm='REF', model=m, case=c, dice=0.8, ce_all=0.04, ce_fg=0.4, err_all=0.0)
                for m in ('student', 'ema') for c in ('a', 'b', 'c')]
        rows += [dict(arm='D1', model='student', case=c, dice=0.8, ce_all=0.04, ce_fg=0.4, err_all=0.0)
                 for c in ('a', 'b')]                          # an interrupted pass: one model, two cases
        pd.DataFrame(rows).to_csv(path, index=False)
        have, old = VL.done_pairs(path)
        assert have == {('REF', 'student'), ('REF', 'ema')} and len(old) == 8
    return 'bookkeeping: only a (arm, model) pair measured on every stored case counts as done'


def test_protocol_on_gpu():
    if not torch.cuda.is_available():
        return 'protocol on GPU: SKIPPED (no CUDA device visible)'
    from torch.utils.data import DataLoader
    from utils.val import evaluate_3d

    torch.manual_seed(0)
    nclass, patch = 4, [8, 12, 12]
    model = nn.Conv3d(1, nclass, kernel_size=3, padding=1).cuda().eval()   # any fixed function of the image
    # no dimension smaller than the patch (as every validation volume of the data set): the
    # padding branch of evaluate_3d crops the map with the padded sizes and is not usable
    img = torch.rand(1, 1, 10, 20, 17)                                    # not a multiple of the patch
    mask = torch.randint(0, nclass, (10, 20, 17))
    loader = [(img, mask[None])]
    cfg = {'nclass': nclass, 'val_patch_size': patch}
    m_dice, m_class = evaluate_3d(loader, model, cfg, val_mode='test')
    got = VL.volume_metrics(model, img.cuda(), mask.cuda(), nclass, patch)
    per_class = got.pop('dice_c1_c13')
    assert np.allclose(per_class, [float(x) for x in m_class], atol=1e-6)
    assert abs(got['dice'] - float(m_dice)) < 1e-6
    assert got['n_vox'] == mask.numel() and got['ce_all'] > 0 and 0 <= got['err_all'] <= 1
    return f'protocol on GPU: per-class Dice equals evaluate_3d on a toy volume (ce_all {got["ce_all"]:.4f})'


def run_tests():
    return [test_summary_pairs(), test_done_pairs(), test_protocol_on_gpu()]


if __name__ == '__main__':
    for msg in run_tests():
        print('PASS:', msg)
    print('test_sgdyna_endpoint_val_loss: ALL PASS')
