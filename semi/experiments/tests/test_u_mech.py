# Tests for the U-mech study layer (common/u_mech.py, train_u_mech.py,
# u_mech_arms.py) and for the mechanism hooks train_core.py added.
#
# CPU only, no dataset mounted. Central claims checked here:
#   * every gradient composition is the tensor it claims to be (norms and
#     cosines recomputed on the result), and the natural one is a no-op;
#   * the split backward leaves the optimizer gradient equal to the joint one;
#   * the target interventions change exactly what they name (histogram kept,
#     half of the errors fixed, matched counts, flips inside the region);
#   * the feature loss is scale-free and reaches the student only;
#   * with default arguments the mechanism harness answers exactly like the
#     U-gain harness, i.e. the loop takes its own reference path;
#   * the registry's commands differ from the base in the knobs they name.
import math
import os
import sys
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, __file__.rsplit('/semi/', 1)[0])

from semi.experiments.common import u_mech as M  # noqa: E402
from semi.experiments.common import u_term as U  # noqa: E402
from semi.experiments.common.u_mech import split_backward  # noqa: E402
from semi.experiments import u_mech_arms as A  # noqa: E402

CFG = {'nclass': 5, 'conf_thresh': 0.95, 'dataset': 'flare22', 'epochs': 75, 'lr': 0.1}


def _args(**over):
    ns = SimpleNamespace(
        loss_u_weight=1.0, loss_u_mode='fixed', mask_rng_seed=2026,
        trigger_warmup_epochs=10, u_conf_thresh=None, u_select_mode='binary',
        u_select_sigma=0.1, u_boundary_mode='all', u_boundary_radius=1,
        u_class_mode='all', u_class_names='', u_balance='none', u_keep_frac=1.0,
        u_norm='valid', loss_u_schedule='constant', u_schedule_hi=None,
        u_schedule_bounds='', u_teacher='ema', u_freeze_epoch=0,
        u_targets='teacher', u_student_view='strong',
        u_forward_min_weight=-1.0, u_gt_diagnostic=False,
        # U-mech knobs
        mech_target='teacher', mech_feature=False, grad_mode='natural',
        r_target=None, r_ref_table=None, lr_mode='native', lr_restart_frac=0.5,
        lr_power=0.9, fork_continue=False, fork_rng_from=None,
        fork_teacher_from=None, schedule_epochs=0, save_full_epochs='',
        log_grad_layer_every=0, log_update_norm_every=0, log_grad_interv_every=25,
        corrupt_factor=2.0, corrupt_max_frac=0.5)
    for k, v in over.items():
        setattr(ns, k, v)
    return ns


def _harness(**over):
    from semi.experiments.train_u_mech import UMechHarness
    return UMechHarness(_args(**over), dict(CFG))


def _grads(seed=0, shapes=((40, 30), (50,), (20, 3)), scale=0.5):
    g = torch.Generator().manual_seed(seed)
    g_s = [torch.randn(s, generator=g, dtype=torch.float64) for s in shapes]
    h_u = [torch.randn(s, generator=g, dtype=torch.float64) * scale for s in shapes]
    return g_s, h_u


def _flat(ls):
    return torch.cat([t.reshape(-1) for t in ls])


class _Res:
    def __init__(self, g_s, h_u, h, info):
        self.h, self.info = h, info
        self.G, self.H, self.N = _flat(g_s), _flat(h_u), _flat(h)
        self.ns, self.nu, self.nh = self.G.norm().item(), self.H.norm().item(), self.N.norm().item()
        self.cos = (self.G.dot(self.N) / (self.ns * self.nh)).item()
        self.total = (self.G + self.N).norm().item()
        assert abs(self.nh - info['grad_norm_u_after']) < 1e-8 * max(1, self.nh), (info, self.nh)
        assert abs(self.total - info['grad_norm_total_after']) < 1e-8 * max(1, self.total), (info, self.total)


def _check(mode, g_s, h_u, **kw):
    h, info = M.compose_grads(mode, g_s, h_u, **kw)
    return _Res(g_s, h_u, h, info)


# ---------------------------------------------------------------------------
# A. Gradient composition
# ---------------------------------------------------------------------------

def test_composition_is_what_it_claims():
    g_s, h_u = _grads()
    r = _check('aligned', g_s, h_u)
    assert abs(r.nh - r.nu) < 1e-9 and abs(r.cos - 1) < 1e-12 and abs(r.total - (r.ns + r.nu)) < 1e-9
    nat = (r.G + r.H).norm().item()
    r = _check('aligned_normmatch', g_s, h_u)
    assert abs(r.total - nat) < 1e-9 and abs(abs(r.cos) - 1) < 1e-12
    r = _check('orthogonal', g_s, h_u)
    assert abs(r.nh - r.nu) < 1e-9 and abs(r.cos) < 1e-12
    perp = r.H - (r.G.dot(r.H) / r.G.dot(r.G)) * r.G
    assert (r.N - perp * (r.nu / perp.norm().item())).abs().max() < 1e-10
    assert r.N.dot(r.H).item() / (r.nh * r.nu) > 0.9            # direction almost kept
    r = _check('random_orthogonal', g_s, h_u, generator=torch.Generator().manual_seed(3))
    assert abs(r.nh - r.nu) < 1e-8 and abs(r.cos) < 1e-12 and r.info['norm_match_err'] < 1e-10
    assert abs(r.N.dot(r.H).item() / (r.nh * r.nu)) < 0.1        # unrelated to the real U gradient
    for a, b, x in zip(g_s, h_u, r.h):                           # per-block contract
        assert abs(b.norm().item() - x.norm().item()) < 1e-10 * max(b.norm().item(), 1e-12)
        assert abs((a * x).sum().item()) < 1e-10 * max(a.norm().item() * x.norm().item(), 1e-12)
    again = M.compose_grads('random_orthogonal', g_s, h_u,
                            generator=torch.Generator().manual_seed(3))[0]
    assert all(torch.equal(p, q) for p, q in zip(again, r.h))
    rt = 0.75
    r = _check('ratio_hold', g_s, h_u, r_target=rt)
    assert abs(r.nh - rt * r.ns) < 1e-9
    assert abs(r.cos - (r.G.dot(r.H) / (r.ns * r.nu)).item()) < 1e-12
    assert abs(r.info['lambda_eff'] - rt * r.ns / r.nu) < 1e-12
    return 'every composition has the norm / cosine / block structure it claims'


def test_conflict_remove_only_touches_conflicting_steps():
    g_s, h_u = _grads()
    d = sum((a * b).sum().item() for a, b in zip(g_s, h_u))
    conflict = d < 0
    h, info = M.compose_grads('conflict_remove', g_s, h_u)
    same = all(torch.equal(x, y) for x, y in zip(h, h_u))
    if conflict:
        assert info['intervened'] == 1.0 and not same and info['removed_norm'] > 0
        assert abs(((_flat(g_s) * _flat(h)).sum() / (_flat(g_s).norm() * _flat(h).norm())).item()) < 1e-12
    else:
        assert info['intervened'] == 0.0 and same and info['removed_norm'] == 0.0
    # a constructed conflict and a constructed agreement
    g_s, _ = _grads()
    anti = [-0.3 * g for g in g_s]
    h, info = M.compose_grads('conflict_remove', g_s, anti)
    assert info['intervened'] == 1.0 and all(x.abs().max() < 1e-12 for x in h)
    pro = [0.3 * g for g in g_s]
    h, info = M.compose_grads('conflict_remove', g_s, pro)
    assert info['intervened'] == 0.0 and all(torch.equal(x, y) for x, y in zip(h, pro))
    return 'conflict_remove projects exactly the steps with <g_s, h_u> < 0'


def test_degenerate_steps_are_never_amplified():
    g_s, h_u = _grads()
    h, info = M.compose_grads('orthogonal', g_s, [0.3 * g for g in g_s])
    assert info['degenerate'] == M.DEGENERATE
    assert abs(info['grad_norm_u_after'] - info['grad_norm_u'] * 0) < 1e-12   # pure parallel part -> 0
    h, info = M.compose_grads('aligned', g_s, [None] * 3)
    assert info['degenerate'] == 'no_u' and all(x is None for x in h)
    h, info = M.compose_grads('orthogonal', [None] * 3, h_u)
    assert info['degenerate'] == 'no_s' and all(torch.equal(x, y) for x, y in zip(h, h_u))
    h, info = M.compose_grads('ratio_hold', g_s, h_u, r_target=0.5)
    assert h[1].abs().max() > 0
    return 'no direction -> the natural gradient is left in place and flagged'


def test_split_backward_is_additive_and_write_restores_joint():
    torch.manual_seed(0)
    model = nn.Sequential(nn.Conv3d(1, 4, 3, padding=1), nn.Conv3d(4, 5, 1))
    x1, x2 = torch.randn(2, 1, 6, 6, 6), torch.randn(2, 1, 6, 6, 6)
    named = list(model.named_parameters())
    params = [p for _, p in named]
    losses = lambda: (model(x1).square().mean(), model(x2).square().sum() * 0.3)
    loss_l, loss_u = losses()
    (loss_l + loss_u).backward()
    joint = [p.grad.detach().clone() for p in params]
    for p in params:
        p.grad = None
    loss_l, loss_u = losses()
    _, g_s, h_u = split_backward(loss_l, loss_u, named)
    for p, j, a, b in zip(params, joint, g_s, h_u):
        assert torch.allclose(p.grad, j, atol=1e-6, rtol=1e-5), 'split != joint'
        assert torch.allclose(a + b, j, atol=1e-6, rtol=1e-5), 'g_s + h_u != joint'
    for p in params:
        p.grad = None
    loss_l, loss_u = losses()
    _, g_s2, h_u2 = split_backward(loss_l, loss_u, named)
    h, info = M.compose_grads('natural', g_s2, h_u2)
    M.write_grads(params, g_s2, h)
    for p, j in zip(params, joint):
        assert torch.allclose(p.grad, j, atol=1e-6, rtol=1e-5)
    # orthogonal composition: the part of the written gradient beyond g_s is orthogonal to g_s
    for p in params:
        p.grad = None
    loss_l, loss_u = losses()
    _, g_s2, h_u2 = split_backward(loss_l, loss_u, named)
    h, info = M.compose_grads('orthogonal', g_s2, h_u2)
    M.write_grads(params, g_s2, h)
    num = sum((a * x).sum().item() for a, x in zip(g_s2, h))
    den = math.sqrt(sum(a.pow(2).sum().item() for a in g_s2)
                    * sum(x.pow(2).sum().item() for x in h))
    assert abs(num / den) < 1e-6 and info['degenerate'] == ''
    return 'split backward == joint backward; write_grads composes g_s + h~'


def test_grad_stats_definitions():
    g_s, h_u = _grads()
    st = M.grad_stats(g_s, h_u)
    G, H = _flat(g_s), _flat(h_u)
    ns, nu, d = G.norm().item(), H.norm().item(), G.dot(H).item()
    assert abs(st['grad_norm_l'] - ns) < 1e-9 and abs(st['grad_norm_u'] - nu) < 1e-9
    assert abs(st['grad_ratio_u_l'] - nu / ns) < 1e-9
    assert abs(st['grad_share_u'] - nu ** 2 / (ns ** 2 + nu ** 2)) < 1e-9
    assert abs(st['grad_cos_lu'] - d / (ns * nu)) < 1e-9 and abs(st['grad_cross'] - 2 * d) < 1e-6
    assert abs(st['grad_norm_total'] - (G + H).norm().item()) < 1e-9
    assert abs(st['grad_norm_parallel'] - abs(d) / ns) < 1e-9
    assert abs(st['grad_norm_orth'] ** 2 - (nu ** 2 - d ** 2 / ns ** 2)) < 1e-6
    assert st['grad_conflict'] == float(d < 0)
    # rho is NOT a share of the update: ||g_s + h_u||^2 = ||g_s||^2 + ||h_u||^2 + cross
    assert abs(st['grad_norm_total'] ** 2 - (ns ** 2 + nu ** 2 + st['grad_cross'])) < 1e-6
    gs = M.group_stats([('encoder.conv1.conv1.0.weight', g_s[0]),
                        ('classifier.bias', g_s[1]), ('decoder.up_concat2.conv.conv2.0.weight', h_u[2])],
                       g_s, h_u)
    assert abs(sum(v for k, v in gs.items() if k.startswith('gl_ushare_')) - 1.0) < 1e-9
    return 'gradient statistics follow their stated definitions'


# ---------------------------------------------------------------------------
# B. Targets
# ---------------------------------------------------------------------------

def _volume(b=2, c=4, d=20, block=4, stride=5):
    """Coherent labels: background plus one separate block per foreground class;
    class k occupies [k*stride, k*stride + block) on every axis."""
    lab = torch.zeros(b, d, d, d, dtype=torch.long)
    for k in range(1, c):
        o = k * stride
        lab[:, o:o + block, o:o + block, o:o + block] = k
    return lab


def test_voxel_permute_keeps_histogram_and_invalid():
    lab = _volume()
    valid = torch.rand(lab.shape, generator=torch.Generator().manual_seed(1)) > 0.2
    out = M.voxel_permute(lab, valid, torch.Generator().manual_seed(2))
    for b in range(lab.shape[0]):
        assert torch.equal(torch.bincount(lab[b][valid[b]], minlength=4),
                           torch.bincount(out[b][valid[b]], minlength=4))
    assert torch.equal(out[~valid], lab[~valid])
    assert not torch.equal(out[valid], lab[valid]), 'nothing was permuted'
    st = M.target_change_stats(lab, out, valid, valid, 4, components=True)
    assert st['n_changed'] > 0 and st['n_valid'] == int(valid.sum())
    assert st['n_comp_before'] == 6 and st['n_comp_after'] > 6    # blocks shattered
    assert st['n_fg_before'] == int((valid & (lab > 0)).sum())
    return 'voxel_permute: exact class counts, invalid untouched, structure destroyed'


def test_q1_fixes_half_of_the_wrong_selected():
    lab = _volume()
    wrong = torch.rand(lab.shape, generator=torch.Generator().manual_seed(3)) < 0.2
    pseudo = lab.clone()
    pseudo[wrong] = (lab[wrong] + 1) % 4
    valid = torch.ones_like(lab, dtype=torch.bool)
    sel = torch.rand(lab.shape, generator=torch.Generator().manual_seed(4)) > 0.3
    out, fix = M.q1_fix50(pseudo, lab, sel, torch.Generator().manual_seed(5))
    n_wrong = int(((pseudo != lab) & sel).sum())
    assert int(fix.sum()) == int(((out == lab) & (pseudo != lab) & sel).sum())
    assert abs(int(fix.sum()) / n_wrong - 0.5) < 0.02, (int(fix.sum()), n_wrong)
    assert torch.equal(out[~fix], pseudo[~fix]), 'something other than a wrong voxel moved'
    assert not (fix & ~sel).any(), 'a voxel outside the mask was fixed'
    return 'q1_fix50: exactly a random half of the wrong selected voxels is corrected'


def test_degradation_counts_and_regions():
    lab = _volume(block=6, d=30, stride=9)
    wrong = torch.rand(lab.shape, generator=torch.Generator().manual_seed(3)) < 0.05
    pseudo = lab.clone()
    pseudo[wrong] = 0                                   # misses: the natural error type
    gt = lab
    sel = torch.ones_like(lab, dtype=torch.bool)
    top2 = (lab + 1) % 4
    n_wrong = int((pseudo != gt).sum())
    out, flipped = M.q3_degrade(pseudo, gt, sel, top2, torch.Generator().manual_seed(6))
    assert int(flipped.sum()) == 2 * n_wrong, (int(flipped.sum()), n_wrong)
    assert ((out[flipped] == top2[flipped]).all()) and (lab[flipped] > 0).all()
    assert torch.equal(out[~flipped], pseudo[~flipped])
    band = M.foreground_boundary(pseudo, torch.ones_like(sel))
    a, fa = M.q4_boundary_interior(pseudo, gt, sel, top2, torch.Generator().manual_seed(7), 'boundary')
    b, fb = M.q4_boundary_interior(pseudo, gt, sel, top2, torch.Generator().manual_seed(7), 'interior')
    assert int(fa.sum()) == int(fb.sum()) and int(fa.sum()) > 0, 'pair not count-matched'
    assert not (fa & ~band).any(), 'boundary arm flipped an interior voxel'
    assert not (fb & band).any(), 'interior arm flipped a boundary voxel'
    # a perfect teacher is not degraded
    out, fl = M.q3_degrade(lab, lab, sel, top2, torch.Generator().manual_seed(1))
    assert int(fl.sum()) == 0
    # the cap holds when the pool is small
    small = torch.zeros_like(sel)
    small[:, 3:4, 3:4, 3:4] = True
    out, fl = M.q3_degrade(pseudo, gt, small, top2, torch.Generator().manual_seed(1))
    pool = int((lab[small] > 0).sum())
    assert int(fl.sum()) <= pool // 2
    return 'q3 adds factor x the natural errors; q4 pair is count-matched and region-pure'


def test_boundary_band_and_target_stats():
    lab = _volume(block=6, d=30, stride=9)
    band = M.foreground_boundary(lab, torch.ones_like(lab, dtype=torch.bool))
    assert (band & (lab == 0)).sum() == 0 and 0 < int(band.sum()) < int((lab > 0).sum())
    o = 9                                                # class-1 block: [9, 15) on every axis
    assert not band[0, o + 2:o + 4, o + 2:o + 4, o + 2:o + 4].any(), 'deep interior is a boundary'
    assert band[0, o, o + 3, o + 3], 'block face is not a boundary'
    # anisotropy: 1 slice in z, 2 pixels in-plane
    big = torch.zeros(1, 20, 20, 20, dtype=torch.long)
    big[0, 4:16, 4:16, 4:16] = 1
    bb = M.foreground_boundary(big, torch.ones_like(big, dtype=torch.bool))[0]
    assert bb[4, 10, 10] and not bb[5, 10, 10] and bb[15, 10, 10] and not bb[14, 10, 10]
    assert bb[10, 4, 10] and bb[10, 5, 10] and not bb[10, 6, 10]
    assert bb[10, 15, 10] and bb[10, 14, 10] and not bb[10, 13, 10]
    sel = lab > 0
    st = M.target_change_stats(lab, lab, torch.ones_like(sel), sel, 4, gt=lab)
    assert st['n_changed'] == 0 and st['n_selected'] == int(sel.sum())
    assert st['n_sel_correct_before'] == int(sel.sum()) and st['sel_before_c1'] == int((lab == 1).sum())
    return 'boundary band is anisotropic as specified; target counts are exact'


def test_soft_targets_are_the_teacher_distribution():
    torch.manual_seed(0)
    logits = torch.randn(2, 4, 6, 6, 6) * 3
    probs = logits.softmax(1)
    conf, pseudo = probs.max(1)
    s = M.soft_target_stats(probs, torch.ones(conf.shape, dtype=torch.bool), pseudo)
    assert abs(s['soft_max_prob'] - conf.mean().item()) < 1e-6 and s['soft_kl_hard'] >= 0
    x = torch.randn(2, 4, 6, 6, 6, requires_grad=True)
    soft = F.cross_entropy(x, probs, reduction='none')
    hard = F.cross_entropy(x, pseudo, reduction='none')
    assert soft.shape == hard.shape and (soft >= -1e-6).all()
    # soft CE is the q-weighted mean of the per-class CEs: exactly the hard CE for one-hot q
    onehot = F.one_hot(pseudo, 4).permute(0, 4, 1, 2, 3).float()
    assert torch.allclose(F.cross_entropy(x, onehot, reduction='none'), hard, atol=1e-6)
    per_class = torch.stack([-x.log_softmax(1)[:, c] for c in range(4)], 1)
    assert torch.allclose((probs * per_class).sum(1), soft, atol=1e-5)
    return 'probability targets enter CrossEntropyLoss as the q-weighted per-class CE'


# ---------------------------------------------------------------------------
# C. Feature consistency
# ---------------------------------------------------------------------------

def test_feature_loss_is_scale_free_and_reaches_the_student_only():
    torch.manual_seed(0)
    fs = torch.randn(2, 8, 3, 4, 4, requires_grad=True)
    ft = torch.randn(2, 8, 3, 4, 4, requires_grad=True)
    valid = torch.ones(2, 48, 64, 64, dtype=torch.bool)      # structured validity
    valid[:, :16, :, :32] = False                              # as padding / a cut-out box
    loss, st = M.feature_consistency_loss(fs, ft, valid)
    cell = F.avg_pool3d(valid.float().unsqueeze(1), 16, stride=16).squeeze(1)
    assert int(cell.sum().item()) == 80 and loss.item() > 0   # 40 fully valid cells per sample
    assert 0 <= loss.item() <= 4 and -1 <= st['feat_sim'] <= 1 and st['feat_var'] >= 0
    loss2, _ = M.feature_consistency_loss(fs * 7.0, ft * 0.3, valid)     # normalised per voxel
    assert abs(loss.item() - loss2.item()) < 1e-5
    loss.backward()
    assert fs.grad is not None and fs.grad.abs().sum() > 0 and ft.grad is None
    # identical features -> zero loss; a fully invalid volume -> differentiable zero
    same, _ = M.feature_consistency_loss(fs, fs.detach(), valid)
    assert same.item() < 1e-6
    zero, _ = M.feature_consistency_loss(fs, ft, torch.zeros_like(valid))
    assert zero.item() == 0 and zero.requires_grad
    # cells touching an invalid voxel are excluded
    v = torch.ones(1, 16, 16, 16, dtype=torch.bool)
    v[0, :16, :8, :8] = False                                    # the whole first cell
    l_all, _ = M.feature_consistency_loss(torch.randn(1, 4, 16, 16, 16), torch.randn(1, 4, 16, 16, 16), v)
    assert math.isfinite(l_all.item())
    return 'feature consistency: L2-normalised, valid cells only, student side only'


# ---------------------------------------------------------------------------
# D. Learning-rate schedules
# ---------------------------------------------------------------------------

def test_lr_schedules():
    lr_mid = M.lr_mid_of_poly(0.1)
    assert abs(lr_mid - 0.0535887) < 1e-6
    assert M.lr_restart_poly(0.0, lr_mid) == lr_mid and M.lr_restart_poly(1.0, lr_mid) == 0.0
    assert abs(M.lr_restart_poly(0.5, lr_mid) - 0.1 * 0.25 ** 0.9) < 1e-12
    for bad in (-0.1, 1.1):
        try:
            M.lr_restart_poly(bad, lr_mid)
            raise AssertionError('accepted out-of-range progress')
        except ValueError:
            pass
    return 'LR_mid = native poly LR at 50%; restart decays to 0 over the segment'


# ---------------------------------------------------------------------------
# E. Harness
# ---------------------------------------------------------------------------

def test_mech_harness_defaults_take_the_reference_path():
    h = _harness()
    from semi.experiments.train_u_gain import UGainHarness
    base = UGainHarness(_args(), dict(CFG))
    assert h.u_loss_override(None, None, None, None, None, {}) is None
    assert h.grad_mode({}) is None and h.lr_override(1000, 0.05, {}) is None
    assert h.probe_extra([], [], {}) == {} and h.r_target({'epoch': 3}) is None
    logits = torch.randn(2, 5, 4, 4, 4)
    with torch.no_grad():
        assert torch.equal(h.u_teacher_forward(nn.Identity(), logits, {}), base.u_teacher_forward(nn.Identity(), logits, {}))
    a, b = h.u_pseudo_labels(logits, {}), base.u_pseudo_labels(logits, {})
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
    sel = torch.ones(2, 4, 4, 4, dtype=torch.bool)
    assert h.u_targets(torch.zeros(2, 4, 4, 4, dtype=torch.long), {}).dtype == torch.long
    ce = torch.rand(2, 4, 4, 4)
    assert torch.equal(h.u_normalize(ce, sel, sel, {}), base.u_normalize(ce, sel, sel, {}))
    spec = h.u_term_spec()
    assert spec['lambda_u'] == 1.0 and spec['mech']['grad_mode'] == 'natural'
    return 'default U-mech harness == U-gain harness (the loop keeps its own U loss)'


def test_mech_harness_validation_and_one_knob():
    for over in (dict(mech_target='q1_fix50'), dict(mech_feature=True, mech_target='soft'),
                 dict(grad_mode='ratio_hold'), dict(grad_mode='ratio_hold_ref'),
                 dict(lr_mode='const')):
        try:
            _harness(**over)
            raise AssertionError(f'accepted {over}')
        except ValueError:
            pass
    assert _harness(mech_target='q1_fix50', u_gt_diagnostic=True).target == 'q1_fix50'
    assert _harness(lr_mode='const', fork_continue=True).lr_mid == M.lr_mid_of_poly(0.1)
    assert _harness(grad_mode='orthogonal').grad_mode({}) == 'orthogonal'
    assert _harness(grad_mode='natural').grad_mode({}) is None
    # ratio_hold_ref reads the per-epoch reference
    import tempfile, os
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, 'r.csv')
        with open(p, 'w') as fh:
            fh.write('epoch,r_ref\n0,0.5\n1,0.8\n2,0.8\n')
        h = _harness(grad_mode='ratio_hold_ref', r_ref_table=p)
        assert h.r_target({'epoch': 0}) == 0.5 and h.r_target({'epoch': 1}) == 0.8
        assert h.r_target({'epoch': 9}) == 0.8           # held after the last epoch
    h = _harness(grad_mode='ratio_hold', r_target=0.79)
    assert h.r_target({}) == 0.79
    # the randomised interventions never use the global RNG
    torch.manual_seed(1)
    state = torch.get_rng_state().clone()
    p = torch.nn.Parameter(torch.zeros(3))
    h = _harness(grad_mode='random_orthogonal')
    gen = h.intervention_generator({'named_params': [('p', p)], 'iters': 12})
    torch.randn(10, generator=gen)
    assert torch.equal(torch.get_rng_state(), state)
    # fork bookkeeping: segment = [fork iteration, end of the schedule)
    h = _harness(lr_mode='restart_poly', fork_continue=True, max_epochs=75)
    h.fork_extra(h.args, None, None, None, {'epoch': 52, 'iter_num': 26500, 'iters_per_epoch': 500})
    assert h.fork_start == 26500 and h.fork_end == 75 * 500
    assert abs(h.lr_override(26500, 0.0, {}) - M.lr_mid_of_poly(0.1)) < 1e-12
    assert h.lr_override(37500, 0.0, {}) == 0.0
    return 'ambiguous combinations are refused; each knob moves only its own term'


def test_intervention_generator_is_reproducible_per_iteration():
    p = torch.nn.Parameter(torch.zeros(3))
    h = _harness()
    def draw(it):
        return torch.randn(4, generator=h.intervention_generator({'named_params': [('p', p)], 'iters': it})).tolist()
    assert draw(7) == draw(7) and draw(7) != draw(8)
    return 'intervention RNG: same draw for the same iteration, none for the global stream'


# ---------------------------------------------------------------------------
# F. Registry
# ---------------------------------------------------------------------------

def test_registry_arms_and_commands():
    arms = A.build_arms()
    ids = {a.id for a in arms}
    for need in ('U4-B', 'U4-C', 'U4-D', 'U4-D-NM', 'G2', 'G3', 'G4', 'G5', 'G6',
                 'T1-A', 'T1-B', 'T1-C', 'T1-D', 'T2-A', 'T2-B', 'T2-C', 'T2-D',
                 'T3-A', 'T3-B', 'U7-Q1', 'U7-Q3', 'U7-Q4A', 'U7-Q4B', 'L1-A', 'L1-B',
                 'DONOR-HI', 'DONOR-LO', 'U4-A', 'U4-E', 'U7-Q0', 'U7-Q2'):
        assert need in ids, need
    assert len(ids) == len(arms), 'duplicate arm id'
    by = {a.id: a for a in arms}
    for a in arms:
        if a.kind == 'new':
            assert a.question and a.hypothesis and a.comparison and a.alternatives
            assert a.intervention != '' and a.budget != ''
        for d, _ in a.deps:
            assert d in {x.name for x in arms}, (a.id, d)
        # positional fields land where they belong (a shifted argument is caught here)
        assert any(k in a.init for k in ('scratch', 'fork_ep', 'latest.pth', 'production', 'completed')), (a.id, a.init)
        assert 'epoch' in a.budget and a.reference != 'from scratch', (a.id, a.budget, a.reference)
        assert ('vs' in a.comparison or 'minus' in a.comparison or 'figure' in a.comparison
                or a.comparison.startswith(('L1', 'L2', 'Q', 'T1', 'context', 'donor', 'reference',
                                           'dose reference', 'interaction', 'Delta_'))), (a.id, a.comparison)
        assert len(a.alternatives) > 10 and len(a.diagnostics) > 10, (a.id, a.alternatives, a.diagnostics)
        assert a.independent and a.dependent and a.controlled.startswith('FLARE10'), (a.id, a.independent, a.dependent)
    forks = {'donor_hi': '/x/donor_hi', 'donor_lo': '/x/donor_lo'}
    cmd = by['T2-C'].command(2026, forks=forks)
    assert '--init_checkpoint' in cmd and cmd[cmd.index('--init_checkpoint') + 1] == '/x/donor_lo/fork_ep34.pth'
    assert cmd[cmd.index('--fork_rng_from') + 1] == '/x/donor_lo/fork_ep10.pth'   # same stream as the early pair
    assert cmd[cmd.index('--max_epochs') + 1] == '47' and cmd[cmd.index('--lr_mode') + 1] == 'const'
    assert cmd[cmd.index('--loss_u_weight') + 1] == '0.1'
    cmd = by['T1-D'].command(1026, forks=forks)
    assert cmd[cmd.index('--max_epochs') + 1] == '75' and cmd[cmd.index('--lr_mode') + 1] == 'restart_poly'
    assert '--lr_mode' not in by['T1-A'].command(1026, forks=forks)          # native late LR
    assert by['T3-B'].command(1026, forks=forks)[by['T3-B'].command(1026, forks=forks).index('--fork_teacher_from') + 1] == '/x/donor_lo/fork_ep34.pth'
    for gid in ('G2', 'G3', 'G4', 'G5', 'G6'):
        c = by[gid].command(1024)
        assert c[c.index('--loss_u_weight') + 1] == '1.0' and '--mech_target' not in c
    assert by['G6'].command(1024)[by['G6'].command(1024).index('--r_target') + 1] == str(A.R_TARGET)
    assert abs(A.R_TARGET - 0.7929) < 1e-9
    c = by['U4-D-NM'].command(1024)
    assert c[c.index('--r_ref_table') + 1] == A.R_REF_TABLE and os.path.exists(A.R_REF_TABLE)
    for q in ('U7-Q1', 'U7-Q3', 'U7-Q4A', 'U7-Q4B'):
        assert by[q].oracle and by[q].priority == 'P1'
        c = by[q].command(1024)
        assert c[c.index('--u_names_from') + 1] == 'train_l_hidden' and '--u_gt_diagnostic' in c
    assert not by['U4-B'].oracle and '--u_gt_diagnostic' not in by['U4-B'].command(1024)
    # run-directory rules
    d = by['U4-B'].run_dir(1026)
    assert d.endswith('/train_u_mech/Ep75bs4_flare22_seed1026_label10/thresh0.95_um_FLARE10_s1026_u4b_voxperm')
    assert by['U4-A'].run_dir(1026).endswith('/train_u_gain/Ep75bs4_flare22_seed1026_label10/thresh0.95_ug_FLARE10_s1026_sham_perm')
    assert by['U4-R2'].variant == 'lu1.0' and by['L1-B'].kind == 'new'
    assert '@prod_lu8' in by['L1-B'].args
    # every new command carries the shared base and names its own directory
    for a in arms:
        if a.kind == 'new':
            c = a.command(1026, forks=forks)
            for flag in ('--val_every', '--log_grad_layer_every', '--log_update_norm_every',
                         '--trigger_warmup_epochs', '--loss_u_mode'):
                assert flag in c, (a.id, flag)
            assert c[c.index('--exp') + 1] == os.path.basename(a.run_dir(1026)).split('thresh0.95_')[1]
    return 'registry: ids unique, dependencies resolvable, commands carry their knobs'


def test_cancelled_arms_are_never_launched():
    """A cancelled arm (no stage, CANCELLED in its notes) is out of the job plan,
    and the trainer refuses to start it even for a worker launched with an
    older plan (the worker only re-reads the registry when it is restarted)."""
    from semi.experiments import train_u_mech as T
    arms = A.build_arms()
    l1 = [a for a in arms if a.id.startswith('L1-')]
    assert l1 and all(a.stage is None and 'CANCELLED' in a.notes for a in l1)
    keys = [j.key for j in A.build_jobs(['L2-A', 'L2-B', 'G2b'])]
    assert not any(k.startswith('new:L1') for k in keys), keys
    assert all(f'new:{i}:1026' in keys for i in ('L2-A', 'L2-B', 'G2b'))
    os.environ.pop('UMECH_ALLOW_CANCELLED', None)
    for a in l1:
        try:
            T.refuse_cancelled(['x', '--exp', a.exp(1026)])
            raise AssertionError(f'{a.id} was not refused')
        except SystemExit:
            pass
    for aid in ('L2-A', 'DONOR-HI', 'T1-A'):
        T.refuse_cancelled(['x', '--exp', A.arms_by_id()[aid].exp(1026)])
    return 'cancelled arms: out of the plan and refused by the trainer'


def run_tests():
    return [
        test_composition_is_what_it_claims(),
        test_conflict_remove_only_touches_conflicting_steps(),
        test_degenerate_steps_are_never_amplified(),
        test_split_backward_is_additive_and_write_restores_joint(),
        test_grad_stats_definitions(),
        test_voxel_permute_keeps_histogram_and_invalid(),
        test_q1_fixes_half_of_the_wrong_selected(),
        test_degradation_counts_and_regions(),
        test_boundary_band_and_target_stats(),
        test_soft_targets_are_the_teacher_distribution(),
        test_feature_loss_is_scale_free_and_reaches_the_student_only(),
        test_lr_schedules(),
        test_mech_harness_defaults_take_the_reference_path(),
        test_mech_harness_validation_and_one_knob(),
        test_intervention_generator_is_reproducible_per_iteration(),
        test_registry_arms_and_commands(),
        test_cancelled_arms_are_never_launched(),
    ]


if __name__ == '__main__':
    for msg in run_tests():
        print('PASS:', msg)
    print('test_u_mech: ALL PASS')
