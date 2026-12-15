#!/usr/bin/env python
"""Unit tests for pure-PyTorch standalone voxel_detox.py (fixed & patch-adaptive)."""
import math
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..')))

from semi.experiments.common import voxel_detox as VD  # noqa: E402


class _Tiny3DModel(nn.Module):
    def __init__(self, nclass=4):
        super().__init__()
        self.conv1 = nn.Conv3d(1, 8, kernel_size=3, padding=1)
        self.conv2 = nn.Conv3d(8, nclass, kernel_size=3, padding=1)

    def forward(self, x):
        inp = x.unsqueeze(1) if x.dim() == 4 else x
        return self.conv2(F.relu(self.conv1(inp)))


def test_identity_matches_pure_fixmatch_exactly():
    torch.manual_seed(42)
    B, C, D, H, W = 2, 5, 12, 16, 16
    s_logits = torch.randn(B, C, D, H, W, requires_grad=True)
    t_logits = torch.randn(B, C, D, H, W) * 3.0
    valid = torch.ones(B, D, H, W, dtype=torch.bool)
    valid[:, 0, :, :] = False

    conf = t_logits.softmax(dim=1).max(dim=1)[0]
    mask = t_logits.argmax(dim=1)
    ref_loss = (F.cross_entropy(s_logits, mask, reduction='none') * ((conf >= 0.95) & valid)).sum() / valid.sum().clamp_min(1)
    ref_grad = torch.autograd.grad(ref_loss, s_logits, retain_graph=True)[0]

    spec = VD.VoxelDetoxSpec()
    assert spec.is_identity
    detox_loss, _ = VD.compute_detox_u_loss(s_logits, t_logits, valid, spec)
    detox_grad = torch.autograd.grad(detox_loss, s_logits)[0]

    assert torch.allclose(ref_loss, detox_loss, atol=1e-7, rtol=1e-6)
    assert torch.allclose(ref_grad, detox_grad, atol=1e-7, rtol=1e-6)


def test_m3_patch_adaptive_distribution_fitting_across_heterogeneous_patches():
    """Verify Patch 0 (sparse tiny organ + huge background flux) automatically fits
    a much smaller attenuation alpha_bg than Patch 1 (organ-dense patch), while
    Patch 2 (empty pure-background patch) shrinks smoothly to the prior 0.375."""
    B, C, D, H, W = 3, 3, 16, 20, 20
    t_logits = torch.full((B, C, D, H, W), -6.0)
    t_logits[:, 0] = 6.0

    # Patch 0: tiny 2x2x2 organ -> background dominates flux
    t_logits[0, 0, 2:4, 2:4, 2:4] = -6.0
    t_logits[0, 1, 2:4, 2:4, 2:4] = 6.0

    # Patch 1: dense organ occupying ~55% of the patch -> active foreground dominates flux
    t_logits[1, 0, 2:14, 2:16, 2:16] = -6.0
    t_logits[1, 1, 2:14, 2:16, 2:16] = 6.0

    # Patch 2: 100% pure background (zero foreground voxels)

    s_logits = torch.zeros((B, C, D, H, W), requires_grad=True)
    valid = torch.ones((B, D, H, W), dtype=torch.bool)

    spec = VD.VoxelDetoxSpec(
        far_bg_mode='adaptive', far_bg_radius=2,
        far_bg_target_flux=0.20, far_bg_prior=0.375,
        far_bg_min=0.25, far_bg_max=0.50,
    )
    t_probs = t_logits.softmax(dim=1)
    conf, pseudo = t_probs.max(dim=1)
    act_halo = VD.active_foreground_halo(pseudo, valid, radius=2)
    far_bg = VD.far_background_mask(pseudo, conf, valid, radius=2, tau_hi=0.95)
    onehot = F.one_hot(pseudo, C).permute(0, 4, 1, 2, 3).float()
    g_norm = (s_logits.detach().softmax(dim=1) - onehot).norm(p=2, dim=1)
    alpha_b, stats = VD.fit_patch_far_bg_weights(g_norm, far_bg, act_halo, valid, spec)
    a0, a1, a2 = [float(alpha_b[i].item()) for i in range(3)]

    assert a0 < a2 < a1, f'expected sparse({a0:.3f}) < empty_prior({a2:.3f}) < dense({a1:.3f})'
    assert abs(a2 - 0.375) < 1e-4, f'empty patch should shrink to prior 0.375, got {a2}'
    # Uniform residuals give a known mass ratio equal to the volume ratio.
    for b in (0, 1):
        p = float(act_halo[b].float().mean())
        score = .25 + .25 * (.2*p) / (.2*p + .8*(1-p))
        assert abs(alpha_b[b].item() - (.375 + p/(p+.05)*(score-.375))) < 1e-5
    assert stats['alpha_bg_std'] > 0


def test_m1_patchwise_js_and_exact_gate():
    torch.manual_seed(11)
    d = torch.rand(1, 8, 12, 16) * .01
    d = torch.cat([d, d * 20])
    mask = torch.ones_like(d, dtype=torch.bool)
    spec = VD.VoxelDetoxSpec(wide_gate=True, disagree_mode='ts')
    beta = VD.fit_patch_js_beta(d, mask, mask, spec)
    assert 0 < beta[1].item() < beta[0].item() < spec.js_beta_max
    assert torch.equal(beta[:1], VD.fit_patch_js_beta(d[:1], mask[:1], mask[:1], spec))
    x = torch.tensor([0., .75, .85, .95, 1.])
    assert torch.allclose(VD.wide_linear_gate(x), torch.tensor([0., 0., .5, 1., 1.]))


def test_m2_adaptive_and_fixed_per_voxel_grad_clip():
    torch.manual_seed(7)
    B, C, D, H, W = 2, 4, 10, 12, 12
    t_logits = torch.full((B, C, D, H, W), -5.0)
    t_logits[:, 1, :, :, :6] = 8.0
    t_logits[:, 2, :, :, 6:] = 8.0
    s_logits = torch.randn(B, C, D, H, W, requires_grad=True)
    valid = torch.ones(B, D, H, W, dtype=torch.bool)

    spec_fix = VD.VoxelDetoxSpec(bnd_mode='grad_clip', bnd_radius=1,
                                 adaptive_clip=False, grad_clip_gamma=0.25,
                                 clip_all_voxels=True)
    loss_fix, _ = VD.compute_detox_u_loss(s_logits, t_logits, valid, spec_fix)
    den = float(valid.sum().item())
    g_fix = torch.autograd.grad(loss_fix * den, s_logits, retain_graph=True)[0]
    assert g_fix.norm(p=2, dim=1).max().item() <= 0.25 + 1e-5

    spec_ad = VD.VoxelDetoxSpec(bnd_mode='soft_clip', bnd_radius=1, bnd_temp=1.5,
                                adaptive_clip=True, clip_z=0.8)
    loss_ad, diag_ad = VD.compute_detox_u_loss(s_logits, t_logits, valid, spec_ad)
    g_ad = torch.autograd.grad(loss_ad, s_logits)[0]
    assert torch.isfinite(g_ad).all()
    assert 0.05 - 1e-5 <= diag_ad['detox_gamma_mean'] <= 0.80 + 1e-5
    # Also verify crop borders of homogeneous half-volumes are NOT marked as boundary
    bnd = VD.morphological_boundary_band(t_logits.argmax(dim=1), valid, radius=1)
    assert not bool(bnd[:, :, :, 0].any()) and not bool(bnd[:, :, :, -1].any())
    assert bool(bnd[:, :, :, 5].all()) and bool(bnd[:, :, :, 6].all())


def test_full_adaptive_combo_end_to_end():
    torch.manual_seed(99)
    teacher = _Tiny3DModel(nclass=4).eval()
    student = _Tiny3DModel(nclass=4).train()
    img_w = torch.randn(2, 10, 12, 12)
    img_s = img_w + 0.1 * torch.randn_like(img_w)
    valid = torch.ones(2, 10, 12, 12, dtype=torch.bool)
    with torch.no_grad():
        t_logits = teacher(img_w)
    alt_probs, interior = VD.teacher_shifted_probs(teacher, img_w, (1, -1, 1))
    s_logits = student(img_s)
    spec = VD.VoxelDetoxSpec(
        wide_gate=True, tau_lo=0.75, tau_hi=0.95,
        disagree_mode='tt_shift', adaptive_js=True, js_kappa=0.85,
        bnd_mode='soft_clip', bnd_radius=1, bnd_temp=1.5, adaptive_clip=True,
        far_bg_mode='adaptive', far_bg_radius=3,
    )
    loss_u, diag = VD.compute_detox_u_loss(
        s_logits, t_logits, valid, spec,
        teacher_probs_alt=alt_probs, alt_interior_mask=interior)
    loss_u.backward()
    assert math.isfinite(loss_u.item())
    assert all(p.grad is not None and torch.isfinite(p.grad).all()
               for p in student.parameters())


def test_isolation_invalid_and_gradient_map():
    torch.manual_seed(42)
    t = (torch.randn(3, 4, 10, 12, 14)*6).requires_grad_()
    s = torch.randn_like(t, requires_grad=True)
    valid = torch.ones_like(s[:, 0], dtype=torch.bool)
    valid[2] = False
    spec = VD.VoxelDetoxSpec(wide_gate=True, disagree_mode='ts', bnd_mode='soft_clip', far_bg_mode='adaptive')
    rows = []
    loss, _, term = VD.compute_detox_u_loss(s,t,valid,spec,patch_rows=rows,return_map=True)
    assert len(rows)==3 and all(.25 <= x[2] <= .5 for x in rows)
    assert torch.allclose(loss,term.sum()/valid.sum())
    for i in range(3):
        sub = []
        one = slice(i,i+1)
        li,_,ti=VD.compute_detox_u_loss(s[one],t[one],valid[one],spec,patch_rows=sub,return_map=True)
        assert torch.allclose(ti,term[one]) and torch.allclose(torch.tensor(rows[i]),torch.tensor(sub[0]))
        if i == 2:
            assert li.item()==0
    loss.backward()
    assert t.grad is None and s.grad[2].count_nonzero()==0 and torch.isfinite(s.grad).all()


def test_smooth_mass_and_shift():
    m = torch.ones(2,4,6,8)
    far = torch.zeros_like(m,dtype=torch.bool)
    far[:,:,:,:4] = True
    m[0][far[0]] = .01
    m[1][far[1]] = .05
    alpha,_=VD.fit_patch_far_bg_weights(m,far,~far,far|~far,VD.VoxelDetoxSpec())
    assert .25 < alpha[1].item() < alpha[0].item() < .5
    grid=torch.arange(4*6*8).float().view(1,4,6,8)
    moved,_=VD.shift_volume_3d(grid,(1,-1,1))
    back,ok=VD.shift_volume_3d(moved,(-1,1,-1))
    assert torch.equal(back[ok],grid[ok]) and int(ok.sum())==3*5*7


if __name__ == '__main__':
    test_isolation_invalid_and_gradient_map()
    test_smooth_mass_and_shift()
    test_identity_matches_pure_fixmatch_exactly()
    test_m3_patch_adaptive_distribution_fitting_across_heterogeneous_patches()
    test_m1_patchwise_js_and_exact_gate()
    test_m2_adaptive_and_fixed_per_voxel_grad_clip()
    test_full_adaptive_combo_end_to_end()
    print('ALL 7 PURE-FIXMATCH ADAPTIVE VOXEL DETOX UNIT TESTS PASSED.')
