# -*- coding: utf-8 -*-
"""Deterministic CPU unit tests for Anti-Foreground-Erosion interventions."""
import os
import sys

import torch
import torch.nn.functional as F

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
INVEST_DIR = os.path.join(PROJECT_ROOT, 'invest')
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
if INVEST_DIR not in sys.path:
    sys.path.append(INVEST_DIR)

from models.model import unet_3D_wtcls
from stress_test_anti_erosion import (
    LabeledPrototypeBank,
    compute_anti_erosion_unlabeled_loss,
    forward_student_unlabeled,
    select_pool_names,
)


def test_detach_head_blocks_classifier_grad_but_trains_backbone():
    torch.manual_seed(0)
    model = unet_3D_wtcls(in_chns=1, class_num=4)
    x = torch.randn(1, 1, 32, 32, 32)
    logits_w = torch.randn(1, 4, 32, 32, 32) * 5.0
    valid_u = torch.ones(1, 32, 32, 32, dtype=torch.bool)

    # 1. detach_head=True: classifier gets ZERO grad, encoder/decoder get non-zero grad
    model.zero_grad()
    logits_s, _ = forward_student_unlabeled(model, x, detach_head=True)
    loss_u, _ = compute_anti_erosion_unlabeled_loss(
        logits_s, logits_w, valid_u, intervention='detach_head', conf_thresh=0.5
    )
    loss_u.backward()

    assert model.classifier.weight.grad is None or model.classifier.weight.grad.abs().sum().item() == 0.0
    assert model.classifier.bias.grad is None or model.classifier.bias.grad.abs().sum().item() == 0.0
    dec_grad = model.decoder.up_concat1.conv.conv2[0].weight.grad
    enc_grad = model.encoder.conv1.conv1[0].weight.grad
    assert dec_grad is not None and dec_grad.abs().sum().item() > 0.0
    assert enc_grad is not None and enc_grad.abs().sum().item() > 0.0

    # 2. detach_head=False (ctrl): classifier DOES receive non-zero grad
    model.zero_grad()
    logits_s2, _ = forward_student_unlabeled(model, x, detach_head=False)
    loss_u2, _ = compute_anti_erosion_unlabeled_loss(
        logits_s2, logits_w, valid_u, intervention='ctrl', conf_thresh=0.5
    )
    loss_u2.backward()
    assert model.classifier.weight.grad is not None and model.classifier.weight.grad.abs().sum().item() > 0.0


def test_asym_soft_bg_behavior_and_fixed_valid_denominator():
    torch.manual_seed(0)
    # 4 voxels in [1, 3, 1, 2, 2]:
    # (0,0): BG with p_0=0.96 -> excluded under bg_conf_thresh=0.99
    # (0,1): BG with p_0=0.995, p_1=0.005 -> included with soft CE * bg_alpha
    # (1,0): FG cls 1 with p_1=0.97 -> included with hard CE * 1.0
    # (1,1): invalid (ignore)
    logits_w = torch.zeros(1, 3, 1, 2, 2)
    # Construct exact target probabilities via log
    p00 = torch.tensor([0.96, 0.03, 0.01])
    p01 = torch.tensor([0.995, 0.004, 0.001])
    p10 = torch.tensor([0.02, 0.97, 0.01])
    p11 = torch.tensor([0.999, 0.0005, 0.0005])
    logits_w[0, :, 0, 0, 0] = p00.log()
    logits_w[0, :, 0, 0, 1] = p01.log()
    logits_w[0, :, 0, 1, 0] = p10.log()
    logits_w[0, :, 0, 1, 1] = p11.log()

    logits_s = torch.randn(1, 3, 1, 2, 2, requires_grad=True)
    valid_u = torch.tensor([[[[True, True], [True, False]]]])

    loss_u, diag = compute_anti_erosion_unlabeled_loss(
        logits_s=logits_s,
        logits_w=logits_w,
        valid_u=valid_u,
        intervention='asym_soft_bg',
        conf_thresh=0.95,
        bg_conf_thresh=0.99,
        bg_alpha=0.25,
    )

    # Check exact analytical value (fixed denominator = 3 valid voxels)
    log_ps = F.log_softmax(logits_s.detach(), dim=1)
    ce_fg_10 = -log_ps[0, 1, 0, 1, 0]
    ce_soft_01 = -(p01 * log_ps[0, :, 0, 0, 1]).sum()
    expected = (ce_fg_10 + 0.25 * ce_soft_01) / 3.0
    assert torch.allclose(loss_u.detach(), expected, atol=1e-5)
    assert abs(diag['sel_fg_ratio'].item() - (1.0 / 3.0)) < 1e-6
    assert abs(diag['sel_bg_ratio'].item() - (1.0 / 3.0)) < 1e-6

    # Check gradient on excluded BG voxel (0,0) and ignored voxel (1,1) is strictly zero
    loss_u.backward()
    assert logits_s.grad[0, :, 0, 0, 0].abs().sum().item() == 0.0
    assert logits_s.grad[0, :, 0, 1, 1].abs().sum().item() == 0.0
    # Soft BG gradient on FG logit at (0,1) should equal (bg_alpha / 3) * (p_s_1 - p_w_1),
    # which is strictly less aggressive than hard CE when p_s_1 < p_w_1 (pulls FG UP instead of down!).
    ps_01 = F.softmax(logits_s.detach()[0, :, 0, 0, 1], dim=0)
    expected_grad_01_c1 = (0.25 / 3.0) * (ps_01[1] - p01[1])
    assert torch.allclose(logits_s.grad[0, 1, 0, 0, 1], expected_grad_01_c1, atol=1e-5)


def test_labeled_prototype_bank_suppresses_fp_and_preserves_tp():
    torch.manual_seed(0)
    bank = LabeledPrototypeBank(nclass=3, feat_dim=4, device=torch.device('cpu'), ema_decay=0.9)
    # Orthogonal class prototypes on labeled batch:
    # cls 0 -> [1, 0, 0, 0], cls 1 -> [0, 1, 0, 0], cls 2 -> [0, 0, 1, 0]
    feat_l = torch.zeros(1, 4, 1, 1, 3)
    feat_l[0, 0, 0, 0, 0] = 2.0
    feat_l[0, 1, 0, 0, 1] = 2.0
    feat_l[0, 2, 0, 0, 2] = 2.0
    mask_l = torch.tensor([[[[0, 1, 2]]]], dtype=torch.long)
    bank.update(feat_l, mask_l)
    assert bank.initialized.all().item()

    # Unlabeled EMA features:
    # voxel 0: predicted cls 1, feature matches cls 1 (TP) -> weight = 1.0
    # voxel 1: predicted cls 1, feature matches BG cls 0 (FP hallucination!) -> weight << 1.0
    feat_u = torch.zeros(1, 4, 1, 1, 2)
    feat_u[0, :, 0, 0, 0] = torch.tensor([0.1, 0.95, 0.05, 0.0])
    feat_u[0, :, 0, 0, 1] = torch.tensor([0.95, 0.1, 0.05, 0.0])
    pred_u = torch.tensor([[[[1, 1]]]], dtype=torch.long)
    fg_mask = torch.tensor([[[[True, True]]]])

    w, stats = bank.foreground_alignment_weights(feat_u, pred_u, fg_mask, gamma=8.0, min_weight=0.05)
    assert abs(w[0, 0, 0, 0].item() - 1.0) < 1e-6
    assert w[0, 0, 0, 1].item() < 0.1
    assert abs(stats['proto_fg_agree'] - 0.5) < 1e-6


def test_select_pool_names_matches_u_data_determinism():
    names = [f'Case_{i:04d}' for i in range(50)]
    out1 = select_pool_names(names, pool_size=10, pool_sample='random', pool_seed=1026)
    out2 = select_pool_names(names, pool_size=10, pool_sample='random', pool_seed=1026)
    assert out1 == out2
    assert len(out1) == 50
    assert len(set(out1)) == 10


def test_combo_js_guard_suppresses_high_divergence_fg_fp():
    torch.manual_seed(0)
    # Two FG voxels predicted as cls 1 by teacher (p=0.98):
    # voxel 0: student agrees (p_s ~ 0.98) -> D_JS ~ 0 -> weight ~ 1.0
    # voxel 1: student strongly disagrees (predicts BG p_s ~ 0.95) -> high D_JS -> weight << 0.2
    p_w = torch.tensor([0.01, 0.98, 0.01])
    logits_w = torch.zeros(1, 3, 1, 1, 2)
    logits_w[0, :, 0, 0, 0] = p_w.log()
    logits_w[0, :, 0, 0, 1] = p_w.log()

    logits_s = torch.zeros(1, 3, 1, 1, 2)
    logits_s[0, :, 0, 0, 0] = torch.tensor([0.01, 0.98, 0.01]).log()
    logits_s[0, :, 0, 0, 1] = torch.tensor([0.95, 0.03, 0.02]).log()
    logits_s.requires_grad_(True)
    valid_u = torch.ones(1, 1, 1, 2, dtype=torch.bool)

    loss_js, diag_js = compute_anti_erosion_unlabeled_loss(
        logits_s=logits_s,
        logits_w=logits_w,
        valid_u=valid_u,
        intervention='combo_js_guard',
        conf_thresh=0.95,
        bg_conf_thresh=0.99,
        bg_alpha=0.25,
        fg_js_beta=10.0,
    )
    loss_combo, _ = compute_anti_erosion_unlabeled_loss(
        logits_s=logits_s.detach().clone().requires_grad_(True),
        logits_w=logits_w,
        valid_u=valid_u,
        intervention='combo',
        conf_thresh=0.95,
        bg_conf_thresh=0.99,
        bg_alpha=0.25,
    )
    # Disagreement voxel should be dramatically downweighted compared to plain combo
    assert loss_js.item() < 0.25 * loss_combo.item()
    assert 0.45 < diag_js['fg_js_mean_w'].item() < 0.65
    loss_js.backward()
    assert torch.isfinite(logits_s.grad).all().item()


def test_sym_soft_js_zero_drift_at_equilibrium_and_symmetric_damping():
    torch.manual_seed(0)
    # Two boundary-like voxels (one BG-dominant p0=0.96, one FG-dominant p1=0.96)
    logits_w = torch.zeros(1, 3, 1, 1, 2)
    logits_w[0, :, 0, 0, 0] = torch.tensor([0.96, 0.03, 0.01]).log()
    logits_w[0, :, 0, 0, 1] = torch.tensor([0.03, 0.96, 0.01]).log()
    valid_u = torch.ones(1, 1, 1, 2, dtype=torch.bool)

    # At equilibrium (logits_s == logits_w):
    # 1. sym_soft_all and sym_soft_js must have ZERO gradient (no sharpening drift!)
    for iv in ('sym_soft_all', 'sym_soft_js'):
        ls = logits_w.clone().requires_grad_(True)
        loss, _ = compute_anti_erosion_unlabeled_loss(ls, logits_w, valid_u, intervention=iv, conf_thresh=0.95)
        loss.backward()
        assert ls.grad.abs().max().item() < 1e-6, f'{iv} should have zero equilibrium drift'

    # 2. Vanilla ctrl (hard one-hot) has strictly NON-ZERO drift gradient even at equilibrium!
    ls_ctrl = logits_w.clone().requires_grad_(True)
    loss_ctrl, _ = compute_anti_erosion_unlabeled_loss(ls_ctrl, logits_w, valid_u, intervention='ctrl', conf_thresh=0.95)
    loss_ctrl.backward()
    assert ls_ctrl.grad.abs().max().item() > 0.01

    # 3. Under equal disagreement, sym_soft_js damps BG and FG identically (exact symmetry)
    ls_dis = torch.zeros(1, 3, 1, 1, 2)
    ls_dis[0, :, 0, 0, 0] = torch.tensor([0.20, 0.75, 0.05]).log()
    ls_dis[0, :, 0, 0, 1] = torch.tensor([0.75, 0.20, 0.05]).log()
    ls_dis.requires_grad_(True)
    loss_sjs, _ = compute_anti_erosion_unlabeled_loss(
        ls_dis, logits_w, valid_u, intervention='sym_soft_js', conf_thresh=0.95, fg_js_beta=10.0
    )
    loss_sall, _ = compute_anti_erosion_unlabeled_loss(
        ls_dis.detach().clone().requires_grad_(True), logits_w, valid_u, intervention='sym_soft_all', conf_thresh=0.95
    )
    assert loss_sjs.item() < 0.2 * loss_sall.item()
    loss_sjs.backward()
    assert torch.allclose(ls_dis.grad[0, 0, 0, 0, 0], ls_dis.grad[0, 1, 0, 0, 1], atol=1e-5)


