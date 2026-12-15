# -*- coding: utf-8 -*-
"""Deterministic CPU unit tests for invest/probe_foreground_erosion.py."""
from __future__ import annotations

import numpy as np
import torch

from invest.probe_foreground_erosion import (
    ST_HC_CORRECT,
    ST_HC_WRONG_BG,
    ST_HC_WRONG_FG,
    ST_LC_CORRECT,
    ST_LC_WRONG_BG,
    compute_3d_boundary_mask,
    compute_trajectory_lockin_stats,
    fit_balanced_linear_probe,
)


def test_compute_3d_boundary_mask_cube():
    vol = torch.zeros((5, 5, 5), dtype=torch.long)
    vol[1:4, 1:4, 1:4] = 1  # 3x3x3 cube -> 1 center voxel (2,2,2) is interior
    bnd = compute_3d_boundary_mask(vol)
    fg = vol == 1
    assert int((fg & (~bnd)).sum().item()) == 1
    assert bool(bnd[2, 2, 2].item()) is False
    assert int((fg & bnd).sum().item()) == 26


def test_trajectory_lockin_and_erosion_exact_math():
    # 4 foreground voxels (all class 1, small), 3 epochs [10, 34, 74]
    # v0: HC_CORRECT -> HC_CORRECT -> HC_WRONG_BG  (active erosion to BG)
    # v1: HC_WRONG_BG -> HC_WRONG_BG -> HC_WRONG_BG (locked in BG, never recovered)
    # v2: HC_WRONG_BG -> LC_CORRECT -> HC_CORRECT  (entered HC_BG early, then rescued!)
    # v3: LC_WRONG_BG -> HC_WRONG_FG -> HC_WRONG_FG (locked in FG, never recovered)
    stack = np.array(
        [
            [ST_HC_CORRECT, ST_HC_WRONG_BG, ST_HC_WRONG_BG, ST_LC_WRONG_BG],
            [ST_HC_CORRECT, ST_HC_WRONG_BG, ST_LC_CORRECT, ST_HC_WRONG_FG],
            [ST_HC_WRONG_BG, ST_HC_WRONG_BG, ST_HC_CORRECT, ST_HC_WRONG_FG],
        ],
        dtype=np.uint8,
    )
    gt_fg = np.array([1, 1, 1, 1], dtype=np.uint8)
    is_bnd = np.array([True, False, True, False], dtype=bool)

    res = compute_trajectory_lockin_stats(
        epochs=[10, 34, 74],
        state_stack=stack,
        gt_fg_labels=gt_fg,
        gt_fg_is_boundary=is_bnd,
        nclass=3,
        class_names=['SmallA', 'BigB'],
        small_class_ids=[1],
    )
    sm = res['small_organs']
    # Only v0 was correct at t0, and it eroded to HC_WRONG_BG at t_end
    assert abs(sm['correct_t0_rate'] - 0.25) < 1e-9
    assert abs(sm['active_erosion_to_hc_bg_rate'] - 1.0) < 1e-9
    assert abs(sm['active_erosion_bg_boundary_share'] - 1.0) < 1e-9
    # Wrong at t0: v1, v2, v3; rescued at t_end: v2 only -> 1/3
    assert abs(sm['blindspot_rescue_rate'] - (1.0 / 3.0)) < 1e-9
    # Early HC_WRONG_BG entries (t < T-1): v1, v2 -> v1 never recovers, v2 recovers -> lockin=0.5
    assert sm['hc_bg_entries_early'] == 2
    assert abs(sm['lockin_hc_bg_never_recover'] - 0.5) < 1e-9
    assert abs(sm['lockin_hc_bg_still_hc_bg_end'] - 0.5) < 1e-9
    # Early HC_WRONG_FG entries: v3 -> never recovers -> lockin=1.0
    assert sm['hc_fg_entries_early'] == 1
    assert abs(sm['lockin_hc_fg_never_recover'] - 1.0) < 1e-9


def test_balanced_linear_probe_separates_clusters():
    torch.manual_seed(0)
    # 3 linearly separable 16-d clusters with imbalanced counts (class 0 has 10x samples)
    c0 = torch.randn(300, 16) + torch.tensor([3.0] + [0.0] * 15)
    c1 = torch.randn(30, 16) + torch.tensor([0.0, 3.0] + [0.0] * 14)
    c2 = torch.randn(30, 16) + torch.tensor([0.0, 0.0, 3.0] + [0.0] * 13)
    x = torch.cat([c0, c1, c2], dim=0)
    y = torch.cat([torch.zeros(300), torch.ones(30), torch.full((30,), 2)]).long()

    probe = fit_balanced_linear_probe(x, y, nclass=3, device=torch.device('cpu'), steps=150)
    with torch.inference_mode():
        preds = probe(x).argmax(dim=1)
    acc_c1 = (preds[y == 1] == 1).float().mean().item()
    acc_c2 = (preds[y == 2] == 2).float().mean().item()
    assert acc_c1 > 0.90
    assert acc_c2 > 0.90
