# Tests for the U-gain study layer (common/u_term.py, common/u_data.py,
# train_u_gain.py) and for the U-term hooks train_core.py added.
#
# CPU only, no dataset mounted: the data-layer tests build tiny synthetic h5
# volumes in a temp dir. Central claims checked here:
#   * the default spec / default hooks ARE the TMV2 U term (bitwise);
#   * every intervention changes exactly the knob it names;
#   * diagnostics are exact on hand-computed examples;
#   * the L/U gradient split leaves the optimizer gradient unchanged;
#   * GT riding along with the U pool does not alter the training data stream.
import csv
import json
import math
import os
import shutil
import sys
import tempfile
import time
from copy import deepcopy
from types import SimpleNamespace

import h5py
import numpy as np
import torch
from torch import nn

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..')))

from semi.experiments.common import tmv2  # noqa: E402
from semi.experiments.common import u_term as U  # noqa: E402
from semi.experiments.common.train_core import (ResearchHarness,  # noqa: E402
                                                add_research_args,
                                                _u_data_knobs)

CFG = {'nclass': 14, 'conf_thresh': 0.95, 'dataset': 'flare22', 'epochs': 75}
TAU = 0.95


def _args(**over):
    ns = SimpleNamespace(
        loss_u_weight=1.0, loss_u_mode='fixed', mask_rng_seed=2026,
        trigger_warmup_epochs=10, u_conf_thresh=None, u_select_mode='binary',
        u_select_sigma=0.1, u_boundary_mode='all', u_boundary_radius=1,
        u_class_mode='all', u_class_names='', u_balance='none', u_keep_frac=1.0,
        u_norm='valid', loss_u_schedule='constant', u_schedule_hi=None,
        u_schedule_bounds='', u_teacher='ema', u_freeze_epoch=0,
        u_targets='teacher', u_student_view='strong',
        u_forward_min_weight=-1.0, u_gt_diagnostic=False)
    for k, v in over.items():
        setattr(ns, k, v)
    return ns


def _harness(**over):
    from semi.experiments.train_u_gain import UGainHarness
    return UGainHarness(_args(**over), dict(CFG))


def _spec(**over):
    return U.UTermSpec(tau=TAU, **over).validate()


def _batch(seed=0, b=2, c=5, d=6, fg_frac=0.9):
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn(b, c, d, d, d, generator=g) * 4
    probs = logits.softmax(dim=1)
    conf, pseudo = probs.max(dim=1)
    valid = torch.rand(b, d, d, d, generator=g) < fg_frac
    return logits, conf, pseudo, valid


# ---------------------------------------------------------------------------
# A. Equivalence with the reference loop
# ---------------------------------------------------------------------------

def test_default_spec_is_tmv2_selection_and_loss():
    logits, conf, pseudo, valid = _batch()
    ce = torch.rand(conf.shape, generator=torch.Generator().manual_seed(1))
    sel = (conf >= TAU) & valid
    w = U.select_weights(conf, pseudo, valid, 5, _spec())
    assert torch.equal(w, sel.float()), 'default spec must be the TMV2 gate'
    assert torch.equal(U.normalize_u(ce, w, valid, 'valid'),
                       (ce * sel).sum() / valid.sum().clamp_min(1))
    return 'default spec == TMV2 selection and U loss (bitwise)'


def test_base_hooks_reproduce_inline_expressions():
    h = ResearchHarness()
    logits, conf, pseudo, valid = _batch()
    ctx = {}
    assert torch.equal(h.u_pseudo_labels(logits, ctx)[0], conf)
    sel = (conf >= TAU) & valid
    ce = torch.rand(conf.shape)
    assert torch.equal(h.u_select(sel, conf, pseudo, valid, ctx), sel)
    assert torch.equal(h.u_normalize(ce, sel, valid, ctx),
                       (ce * sel).sum() / valid.sum().clamp_min(1))
    assert h.u_weight(0.4, ctx) is None and h.u_forward_active(0.0, ctx) is True
    assert h.u_term_spec() is None and h.checkpoint_extra() == {}
    return 'ResearchHarness U hooks == inline TMV2 expressions'


def test_ugain_harness_defaults_equal_base_hooks():
    h = _harness()
    base = ResearchHarness()
    logits, conf, pseudo, valid = _batch()
    img_w, s_img = torch.randn(2, 1, 6, 6, 6), torch.randn(2, 1, 6, 6, 6)
    ema = nn.Sequential(nn.Conv3d(1, 5, 1))
    ctx = {'model': ema}
    with torch.no_grad():
        assert torch.equal(h.u_teacher_forward(ema, img_w, ctx),
                           base.u_teacher_forward(ema, img_w, ctx))
    assert h.u_targets(pseudo, ctx) is pseudo
    assert h.u_student_view(img_w, s_img, ctx) is s_img
    sel = (conf >= TAU) & valid
    assert torch.equal(h.u_select(sel, conf, pseudo, valid, ctx).bool(), sel)
    ce = torch.rand(conf.shape)
    assert torch.equal(h.u_normalize(ce, sel, valid, ctx),
                       base.u_normalize(ce, sel, valid, ctx))
    assert h.u_weight(0.5, ctx) is None and h.u_forward_active(0.0, ctx)
    x = torch.randint(0, 14, (1, 3, 3, 3))            # labelled loss: never masked
    weight, info = h.build_mask({'mask_x': x})
    assert torch.equal(weight, torch.ones_like(x, dtype=torch.float32))
    assert info['disabled_voxels'] == 0 and h.audit_enabled
    return 'UGainHarness with default args == base harness (U term and labelled loss)'


def test_cli_wires_every_study_flag():
    from semi.experiments.train_u_gain import UGainHarness, add_u_gain_args
    p = add_u_gain_args(add_research_args(tmv2.get_parser('FLARE10')))
    a = p.parse_args([
        '--loss_u_weight', '0.1', '--loss_u_schedule', 'window',
        '--u_schedule_hi', '1.0', '--u_schedule_bounds', '0.1:0.3',
        '--u_conf_thresh', '0.9', '--u_select_mode', 'gaussian',
        '--u_boundary_mode', 'erode', '--u_class_mode', 'only',
        '--u_class_names', 'Pancreas, Duodenum', '--u_balance',
        'inverse_frequency', '--u_keep_frac', '0.5', '--u_norm', 'selected',
        '--u_teacher', 'frozen', '--u_freeze_epoch', '10', '--u_targets',
        'permute_batch', '--u_student_view', 'weak',
        '--u_forward_min_weight', '0.5', '--u_gt_diagnostic',
        '--u_names_from', 'train_l_hidden', '--u_pool_size', '50',
        '--log_u_diag_every', '25', '--log_grad_split_every', '100',
        '--train_eval_max_cases', '3', '--val_start_frac', '0', '--val_every', '2'])
    h = UGainHarness(a, dict(CFG))
    s = h.spec
    assert (s.schedule, s.schedule_hi, s.schedule_bounds) == ('window', 1.0, (0.1, 0.3))
    assert (s.tau, s.select_mode, s.boundary_mode) == (0.9, 'gaussian', 'erode')
    assert (s.class_mode, s.class_ids, s.balance) == ('only', (4, 12), 'inverse_frequency')
    assert (s.keep_frac, s.norm) == (0.5, 'selected')
    assert (s.teacher, s.freeze_epoch, s.targets, s.student_view) == \
        ('frozen', 10, 'permute_batch', 'weak')
    assert s.forward_min_weight == 0.5
    assert a.u_names_from == 'train_l_hidden' and a.u_pool_size == 50
    assert (a.log_u_diag_every, a.log_grad_split_every, a.train_eval_max_cases) \
        == (25, 100, 3)
    assert (a.val_start_frac, a.val_every) == (0.0, 2)
    assert h.u_term_spec()['lambda_u'] == 0.1
    return 'every study flag parses and lands in the validated spec'


def test_backward_split_is_additive():
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 3))
    params = list(model.parameters())
    x1, x2 = torch.randn(5, 4), torch.randn(6, 4)
    y1, t2 = torch.randn(5, 3), torch.randint(0, 3, (6,))

    def losses():
        return (nn.functional.mse_loss(model(x1), y1),
                nn.functional.cross_entropy(model(x2), t2))

    for w in (None, 0.0, 0.7):
        model.zero_grad(set_to_none=True)
        loss_l, loss_u = losses()
        (loss_l + (0.0 if w is None else w * loss_u)).backward()
        joint = [p.grad.clone() for p in params]
        model.zero_grad(set_to_none=True)
        loss_l, loss_u = losses()
        stats = U.backward_split(loss_l, None if w is None else w * loss_u, params)
        for p, g in zip(params, joint):
            assert p.grad is not None and torch.allclose(p.grad, g, atol=1e-6)
        if not w:
            assert stats['grad_norm_u'] == 0.0 and stats['grad_share_u'] == 0.0
        else:
            assert stats['grad_norm_l'] > 0 and stats['grad_norm_u'] > 0
            assert 0.0 < stats['grad_share_u'] < 1.0
    return 'grad(L) + grad(w*U) == grad(L + w*U) for w in {None, 0, 0.7}'


# ---------------------------------------------------------------------------
# B. lambda_u schedule
# ---------------------------------------------------------------------------

def test_lambda_schedule_values_and_boundaries():
    f = U.lambda_u_at
    assert all(f(p, 'constant', lo=0.1) == 0.1 for p in (0.0, 0.3, 0.999, 1.0))
    assert f(0.2999, 'switch_down', 0.1, 1.0, (0.3,)) == 1.0
    assert f(0.3, 'switch_down', 0.1, 1.0, (0.3,)) == 0.1
    assert f(0.2999, 'switch_up', 0.1, 1.0, (0.3,)) == 0.1
    assert f(0.3, 'switch_up', 0.1, 1.0, (0.3,)) == 1.0
    window = lambda p: f(p, 'window', 0.1, 1.0, (0.1, 0.3))
    assert window(0.0999) == 0.1 and window(0.1) == 1.0
    assert window(0.2999) == 1.0 and window(0.3) == 0.1
    ramp = lambda p: f(p, 'linear_ramp', 0.1, 1.0, (0.2, 0.6))
    assert ramp(0.0) == 0.1 and ramp(0.2) == 0.1 and ramp(0.6) == 1.0
    assert ramp(1.0) == 1.0 and abs(ramp(0.4) - 0.55) < 1e-12
    grid = np.linspace(0, 1, 20001)                 # the window is exactly [a, b)
    mean = float(np.mean([window(p) for p in grid]))
    assert abs(mean - (0.1 + 0.9 * 0.2)) < 5e-4, mean
    for p in (-0.1, 1.5):
        try:
            f(p, 'constant', 0.1)
            raise AssertionError('progress outside [0, 1] must be refused')
        except ValueError:
            pass
    return 'lambda_u(t): constants, switches, half-open window, linear ramp'


def test_schedule_validation_fails_fast():
    for text in ('0.5:0.2', 'a:b', '-0.1', '1.2', '0.1:0.2:0.3'):
        try:
            U.parse_bounds(text)
            raise AssertionError(f'bounds {text!r} must be refused')
        except ValueError:
            pass
    assert U.parse_bounds('') == () and U.parse_bounds('0.3') == (0.3,)
    bad = [dict(schedule='window', schedule_hi=1.0),
           dict(schedule='window', schedule_hi=1.0, schedule_bounds=(0.3, 0.2)),
           dict(schedule='constant', schedule_hi=1.0),
           dict(schedule='switch_up', schedule_hi=-1.0, schedule_bounds=(0.3,))]
    for kw in bad:
        try:
            U.UTermSpec(tau=TAU, **kw).validate()
            raise AssertionError(f'{kw} must be refused')
        except ValueError:
            pass
    try:
        _harness(loss_u_schedule='window', u_schedule_hi=1.0,
                 u_schedule_bounds='0.1:0.3', loss_u_mode='sigmoid')
        raise AssertionError('schedule over loss_u_mode=sigmoid must be refused')
    except ValueError:
        pass
    h = _harness(loss_u_weight=0.1, loss_u_schedule='window', u_schedule_hi=1.0,
                 u_schedule_bounds='0.1:0.3')
    assert h.u_weight(0.05, {}) == 0.1 and h.u_weight(0.2, {}) == 1.0
    assert h.u_weight(0.3, {}) == 0.1 and h.u_weight(0.2, {}) == 1.0
    floor = _harness(loss_u_weight=0.0, u_forward_min_weight=0.5)
    assert not floor.u_forward_active(0.0, {}) and floor.u_forward_active(1.0, {})
    return 'schedule / bounds validation fails fast; u_weight and forward-skip follow'


# ---------------------------------------------------------------------------
# C. Selection and routing
# ---------------------------------------------------------------------------

def test_conf_gate_modes():
    conf = torch.tensor([0.50, 0.80, 0.90, 0.949, 0.95, 0.99, 1.00])
    assert torch.equal(U.conf_gate(conf, 'binary', TAU),
                       torch.tensor([0., 0., 0., 0., 1., 1., 1.]))
    g = U.conf_gate(conf, 'gaussian', TAU, sigma=0.1)
    exp = torch.exp(-((TAU - conf).clamp_min(0) ** 2) / (2 * 0.1 ** 2))
    assert torch.allclose(g, exp) and bool((g[4:] == 1).all())
    assert bool(((0 < g[:4]) & (g[:4] < 1)).all())
    lin = U.conf_gate(conf, 'linear', TAU, sigma=0.1)
    assert torch.allclose(lin, ((conf - 0.85) / 0.1).clamp(0, 1))
    try:
        U.conf_gate(conf, 'soft')
        raise AssertionError('unknown select mode must be refused')
    except ValueError:
        pass
    return 'confidence gate: binary == FixMatch gate; gaussian / linear tails'


def test_boundary_band_and_routing():
    pseudo = torch.zeros(1, 8, 8, 8, dtype=torch.long)     # class-1 block in background
    pseudo[:, 2:6, 2:6, 2:6] = 1
    valid = torch.ones_like(pseudo, dtype=torch.bool)
    band = U.boundary_band(pseudo, valid, 1)
    assert band.shape == pseudo.shape and not band[0, 0, 0, 0]
    assert not band[0, 3, 3, 3] and band[0, 2, 3, 3] and band[0, 5, 3, 3]
    assert band[0, 1, 3, 3], 'background next to the block is a boundary too'
    assert int(band.sum()) == (4 ** 3 - 2 ** 3) + (6 ** 3 - 4 ** 3)
    v2 = valid.clone()
    v2[:, 7] = False                       # padding counts as another class
    b2 = U.boundary_band(pseudo, v2, 1)
    assert b2[0, 6, 3, 3].item() and not b2[0, 7, 3, 3].item()
    conf = torch.full(pseudo.shape, 0.99, dtype=torch.float32)
    erode = U.select_weights(conf, pseudo, valid, 2, _spec(boundary_mode='erode'))
    only = U.select_weights(conf, pseudo, valid, 2, _spec(boundary_mode='boundary_only'))
    assert torch.equal(erode.bool(), valid & ~band) and torch.equal(only.bool(), band)
    return 'boundary band: interior / boundary / padding; erode == complement of boundary_only'


def test_class_routing_only_exclude_names():
    _, conf, pseudo, valid = _batch(seed=3)
    conf = torch.full_like(conf, 0.99)
    st = {'trigger_state': {'mastered': torch.zeros(14, dtype=torch.bool)}}
    h = _harness(u_class_mode='only', u_class_names='pancreas, Duodenum,3')
    assert h.spec.class_ids == (3, 4, 12), 'names and ids resolve to foreground ids'
    on = h.u_select(None, conf, pseudo, valid, st) > 0
    assert torch.equal(on, valid & torch.isin(pseudo, torch.tensor([3, 4, 12])))
    h = _harness(u_class_mode='exclude', u_class_names='Liver')
    on = h.u_select(None, conf, pseudo, valid, st) > 0
    assert torch.equal(on, valid & (pseudo != 1)), 'exclude is literal (background kept)'
    for names in ('Liver,NotAnOrgan', '0', '99'):
        try:
            _harness(u_class_mode='only', u_class_names=names)
            raise AssertionError(f'{names!r} must be refused')
        except ValueError:
            pass
    try:
        _harness(u_class_mode='only')
        raise AssertionError('only-mode without names must be refused')
    except ValueError:
        pass
    return 'class routing only/exclude: literal, case-insensitive names, ids, unknown refused'


def test_class_routing_by_mastery_keeps_background():
    _, conf, pseudo, valid = _batch(seed=4, c=4)
    st = {'mastered': torch.tensor([False, True, False, True])}
    assert _harness(u_class_mode='non_mastered')._class_mask(
        {'trigger_state': st}, conf).tolist() == [True, False, True, False]
    assert _harness(u_class_mode='mastered')._class_mask(
        {'trigger_state': st}, conf).tolist() == [True, True, False, True]
    assert _harness()._class_mask({}, conf) is None
    return 'state-dependent routing follows trigger_state["mastered"]; background always kept'


def test_balance_weights_equalise_mass():
    pseudo = torch.tensor([0] * 1000 + [1] * 100 + [2] * 10).reshape(1, 1, 1, -1)
    valid = torch.ones_like(pseudo, dtype=torch.bool)
    gate = torch.ones_like(pseudo, dtype=torch.bool)
    w = U.balance_weights(pseudo, gate, valid, 3, 'inverse_frequency')
    for c in (0, 1, 2):
        assert abs(float(w[pseudo == c].sum()) - float(w[pseudo == 1].sum())) < 1e-3
    wfg = U.balance_weights(pseudo, gate, valid, 3, 'inverse_frequency_fg')
    assert bool((wfg[pseudo == 0] == 1).all())
    assert abs(float(wfg[pseudo == 1].sum()) - float(wfg[pseudo == 2].sum())) < 1e-3
    off = torch.zeros_like(gate)
    off[0, 0, 0, 5] = True                      # a single selected voxel: weight 1
    w1 = U.balance_weights(pseudo, off, valid, 3, 'inverse_frequency')
    assert float(w1.sum()) == 1.0 and bool((w1[~off] == 0).all())
    x = U.select_weights(torch.ones(pseudo.shape[1:]), pseudo, valid, 3,
                         _spec(balance='inverse_frequency'))
    assert int((x > 0).sum()) == 1110, 'balancing reweights, it never selects more'
    return 'class balancing: equal selected mass per class; fg variant keeps background at 1'


def test_keep_frac_scales_mass_and_validity():
    _, conf, pseudo, valid = _batch(seed=5)
    sel = (conf >= TAU) & valid
    w = U.select_weights(conf, pseudo, valid, 5, _spec(keep_frac=0.5),
                         generator=torch.Generator().manual_seed(0))
    assert set(w.unique().tolist()) <= {0.0, 1.0}
    assert not bool(w[~sel].any()), 'kept voxels are a subset of the selected ones'
    ratio = float(w.sum() / sel.sum())
    assert 0.43 < ratio < 0.57, ratio
    w2 = U.select_weights(conf, pseudo, valid, 5, _spec(keep_frac=0.5),
                          generator=torch.Generator().manual_seed(0))
    assert torch.equal(w, w2), 'dedicated generator -> reproducible thinning'
    assert torch.equal(U.select_weights(conf, pseudo, valid, 5, _spec()), sel.float())
    return 'keep_frac thins the selection reproducibly and never selects invalid voxels'


# ---------------------------------------------------------------------------
# D. Normalization / E. target transforms
# ---------------------------------------------------------------------------

def test_normalize_u_modes():
    _, conf, pseudo, valid = _batch(seed=6)
    ce = torch.rand(conf.shape, generator=torch.Generator().manual_seed(2))
    sel = (conf >= TAU) & valid
    assert torch.equal(U.normalize_u(ce, sel.float(), valid, 'valid'),
                       (ce * sel).sum() / valid.sum().clamp_min(1))
    assert torch.equal(U.normalize_u(ce, sel.float(), valid, 'selected'),
                       (ce * sel).sum() / sel.sum())
    zero = torch.zeros_like(sel, dtype=torch.float32)
    for mode in ('valid', 'selected'):
        v = U.normalize_u(ce, zero, valid, mode)
        assert v.item() == 0.0 and torch.isfinite(v)
    soft = torch.rand(conf.shape, generator=torch.Generator().manual_seed(3)) * valid
    wm = U.normalize_u(ce, soft, valid, 'selected').item()
    assert ce[valid].min() - 1e-6 <= wm <= ce[valid].max() + 1e-6
    try:
        U.normalize_u(ce, sel.float(), valid, 'batch')
        raise AssertionError('unknown norm mode must be refused')
    except ValueError:
        pass
    return 'normalization: valid == FixMatch; selected is a weighted mean; empty -> 0'


def test_target_transforms_are_shams():
    pseudo = torch.tensor([[[[0, 1]], [[2, 3]]], [[[4, 5]], [[6, 7]]]])
    assert U.transform_targets(pseudo, 'teacher') is pseudo
    perm = U.transform_targets(pseudo, 'permute_batch')
    assert perm.shape == pseudo.shape and not torch.equal(perm, pseudo)
    assert torch.equal(perm[0], pseudo[1]) and torch.equal(perm[1], pseudo[0])
    hist = sorted(pseudo.flatten().tolist())
    roll = U.transform_targets(pseudo, 'spatial_roll')
    assert sorted(roll.flatten().tolist()) == hist and not torch.equal(roll, pseudo)
    assert not torch.equal(U.transform_targets(pseudo[:1], 'spatial_roll'), pseudo[:1])
    try:
        U.transform_targets(pseudo[:1], 'permute_batch')
        raise AssertionError('permute_batch with batch 1 must be refused')
    except ValueError:
        pass
    h_gt = _harness(u_targets='gt', u_gt_diagnostic=True)
    gt = torch.tensor([[[[255, 2]], [[0, 1]]]])
    out = h_gt.u_targets(None, {'gt_u': gt})
    assert out.tolist() == [[[[0, 2]], [[0, 1]]]] and out.dtype == torch.int64
    try:
        _harness(u_targets='gt')
        raise AssertionError('gt targets without --u_gt_diagnostic must be refused')
    except ValueError:
        pass
    try:
        h_gt.u_targets(None, {})
        raise AssertionError('gt targets without GT in the batch must fail loudly')
    except RuntimeError:
        pass
    return 'target shams preserve the class histogram; gt targets are ignore-safe'


# ---------------------------------------------------------------------------
# F. Diagnostics on hand-computed examples
# ---------------------------------------------------------------------------

def _logits_from(conf_list, pseudo_list, nclass):
    """Teacher logits whose softmax max is conf_list at argmax pseudo_list."""
    probs = torch.zeros(len(conf_list), nclass)
    for i, (c, p) in enumerate(zip(conf_list, pseudo_list)):
        probs[i, p] = c
        probs[i, (p + 1) % nclass] = 1 - c
    return probs.clamp_min(1e-12).log().T.contiguous().reshape(1, nclass, 1, 1, -1)


P1 = ([0, 1, 1, 1, 2, 2, 2, 0], [0, 1, 0, 1, 2, 0, 2, 0],
      [0.99, 0.99, 0.6, 0.99, 0.99, 0.99, 0.7, 0.99])   # no probability ties
P2 = ([1, 1], [1, 1], [0.99, 0.99])


def test_pseudo_label_quality_hand_example():
    pseudo, gt, conf = (torch.tensor(x).reshape(1, 1, 1, -1) for x in P1)
    selected = conf >= TAU                       # voxels 0,1,3,4,5,7
    q = U.pseudo_label_quality(pseudo, gt, torch.ones_like(selected), selected, 3)
    assert q['gt_n'].tolist() == [0, 2, 2]       # gt==1: {1,3}; gt==2: {4,6}
    assert q['pl_n'].tolist() == [0, 3, 3]       # pseudo==2: {4,5,6}
    assert q['correct'].tolist() == [0, 2, 2]    # pseudo==gt: {1,3} and {4,6}
    assert q['sel_n'].tolist() == [0, 2, 2]      # selected fg: {1,3} and {4,5}
    assert q['sel_correct'].tolist() == [0, 2, 1]
    assert (q['n_valid'], q['n_correct_all'], q['n_selected'],
            q['n_selected_correct']) == (8, 6, 6, 5)
    ign = torch.tensor([0, 0, 0, 0, 0, 0, 0, 255]).reshape(1, 1, 1, -1)
    q2 = U.pseudo_label_quality(pseudo, ign, torch.ones_like(selected), selected, 3)
    assert q2['n_valid'] == 7 and q2['n_selected'] == 5, 'ignore voxels drop out'
    return 'pseudo_label_quality counts match a hand-computed example'


def test_epoch_aggregates_are_exact():
    col = U.UDiagCollector(3, TAU, has_gt=True)
    for pl, gl, cl in (P1, P2):
        n = len(cl)
        pseudo, gt = torch.tensor(pl).reshape(1, 1, 1, -1), torch.tensor(gl).reshape(1, 1, 1, -1)
        conf = torch.tensor(cl, dtype=torch.float32).reshape(1, 1, 1, -1)
        logits = _logits_from(cl, pl, 3)
        row = col.step(iter_num=n, epoch=0, teacher_logits=logits,
                       student_logits=logits, pseudo=pseudo, conf=conf,
                       valid=torch.ones_like(pseudo, dtype=torch.bool),
                       selected=conf >= TAU, gt=gt)
        assert row['agree_all'] == 1.0 and row['agree_selected'] == 1.0
    assert col._epoch_steps == 2
    e = col.epoch_row(0)
    assert e['n_steps'] == 2
    assert abs(e['sel_rate'] - 0.875) < 1e-9            # mean(6/8, 2/2): per-step mean
    assert abs(e['selrate_c1'] - 0.5) < 1e-9            # pooled: 4 selected of 8
    assert abs(e['selrate_c2'] - 0.25) < 1e-9           # 2 of 8
    assert abs(e['plhist_c0'] - 0.2) < 1e-9 and abs(e['plhist_c1'] - 0.5) < 1e-9
    assert abs(e['plprec_c1'] - 1.0) < 1e-9 and abs(e['plprec_c2'] - 0.5) < 1e-9
    assert abs(e['plrecall_sel_c1'] - 1.0) < 1e-9 and abs(e['plrecall_sel_c2'] - 0.5) < 1e-9
    assert abs(e['plrecall_argmax_c2'] - 1.0) < 1e-9 and abs(e['plrecall_argmax_c1'] - 1.0) < 1e-9
    assert abs(e['pl_acc_all'] - 0.875) < 1e-9          # mean(6/8, 2/2)
    e2 = col.epoch_row(1)
    assert e2['n_steps'] == 0 and math.isnan(e2['sel_rate']), 'aggregates reset'
    assert 'plprec_c1' in col.epoch_columns and 'plprec_c1' not in U.UDiagCollector(3, TAU).epoch_columns
    return 'epoch aggregates: pooled per-class counts, per-step means, reset per epoch'


def test_confidence_and_consistency_stats():
    onehot = torch.full((1, 3, 2, 2, 2), -50.0)
    onehot[:, 1] = 50.0
    s = U.teacher_confidence_stats(onehot, torch.ones(1, 2, 2, 2, dtype=torch.bool), TAU)
    assert s['entropy_mean'] < 1e-6 and abs(s['conf_mean'] - 1) < 1e-6 and s['sel_rate'] == 1.0
    uni = U.teacher_confidence_stats(torch.zeros(1, 3, 2, 2, 2), torch.ones(1, 2, 2, 2, dtype=torch.bool), TAU)
    assert abs(uni['entropy_mean'] - math.log(3)) < 1e-5
    assert abs(uni['conf_mean'] - 1 / 3) < 1e-6 and uni['sel_rate'] == 0.0
    pseudo = torch.ones(1, 2, 2, 2, dtype=torch.long)
    same = U.consistency_stats(onehot, pseudo, torch.ones_like(pseudo, dtype=torch.bool), torch.ones_like(pseudo, dtype=torch.bool))
    assert same == {'agree_all': 1.0, 'agree_selected': 1.0}
    other = onehot.roll(1, dims=1)
    assert U.consistency_stats(other, pseudo, torch.ones_like(pseudo, dtype=torch.bool),
                               torch.ones_like(pseudo, dtype=torch.bool))['agree_all'] == 0.0
    nan = U.consistency_stats(None, pseudo, torch.ones_like(pseudo, dtype=torch.bool), torch.ones_like(pseudo, dtype=torch.bool))
    assert math.isnan(nan['agree_all'])
    return 'confidence / entropy / consistency statistics on known distributions'


def test_grad_split_stats():
    g = torch.tensor([3.0, 4.0])
    z = torch.zeros(2)
    s = U.grad_split_stats([g], [g])
    assert abs(s['grad_cos_lu'] - 1) < 1e-9 and s['grad_norm_l'] == 5.0
    assert abs(s['grad_share_u'] - 0.5) < 1e-9 and abs(s['grad_ratio_u_l'] - 1) < 1e-9
    s = U.grad_split_stats([g], [-g])
    assert abs(s['grad_cos_lu'] + 1) < 1e-9
    s = U.grad_split_stats([g], [torch.tensor([4.0, -3.0])])      # orthogonal
    assert abs(s['grad_cos_lu']) < 1e-9 and abs(s['grad_share_u'] - 0.5) < 1e-9
    s = U.grad_split_stats([g], [None])                           # U touched nothing
    assert s['grad_norm_u'] == 0.0 and s['grad_share_u'] == 0.0 and math.isnan(s['grad_cos_lu'])
    s = U.grad_split_stats([None], [None])
    assert s['grad_norm_l'] == 0.0 and math.isnan(s['grad_cos_lu'])
    assert U.grad_split_stats([g, None], [None, g])['grad_norm_l'] == 5.0
    return 'gradient split statistics: cos / share, orthogonal, untouched parameters'


def test_running_mean_skips_nan():
    m = U.RunningMean()
    m.update(a=1.0, b=float('nan'))
    m.update(a=3.0, b=2.0)
    assert m.mean('a') == 2.0 and m.mean('b') == 2.0 and math.isnan(m.mean('missing'))
    return 'RunningMean skips NaN samples'


# ---------------------------------------------------------------------------
# G. Data layer (hermetic: tiny synthetic h5 volumes)
# ---------------------------------------------------------------------------

def _make_base(tmp, unl_labels=True, shape=(14, 20, 20)):
    rng = np.random.RandomState(0)

    def _write(sub, names, with_label):
        os.makedirs(os.path.join(tmp, sub), exist_ok=True)
        for i, n in enumerate(names):
            sh = (6, 20, 20) if i == len(names) - 1 else shape    # last one needs padding
            with h5py.File(os.path.join(tmp, sub, n + '.h5'), 'w') as f:
                # same dtypes as the real volumes (image float32, label int32)
                f.create_dataset('image', data=(rng.randn(*sh) * 40 + 120).astype(np.float32))
                if with_label:
                    f.create_dataset('label', data=rng.randint(0, 5, sh).astype(np.int32))

    unl, lab, val = [f'u{i}' for i in range(3)], [f'l{i}' for i in range(4)], ['v0', 'v1']
    _write('unlabeled_h5', unl, unl_labels)
    _write('labeled_h5', lab + val, True)
    for name, names in (('train_u', unl), ('train_l', lab), ('val', val)):
        with open(os.path.join(tmp, name + '.txt'), 'w') as f:
            f.write('\n'.join(names) + '\n')
    return SimpleNamespace(base_dir=tmp, num=None, labelnum=2)


def test_train_u_dataset_matches_parent_stream():
    from utils.efficient import SemiOrgan
    from utils.transform_3d import crop_3d
    from semi.experiments.common.u_data import TrainUDataset
    tmp = tempfile.mkdtemp()
    try:
        args = _make_base(tmp)
        size = (8, 12, 12)
        parent = SemiOrgan('train_u', args, size)
        child = TrainUDataset(args, size, names=list(parent.name_list),
                              image_subdir='unlabeled_h5', with_gt=True)
        assert child.name_list == parent.name_list and len(child) == len(parent)
        for idx in range(len(parent)):
            for seed in (0, 1, 2):
                np.random.seed(seed)
                a = parent[idx]
                np.random.seed(seed)
                b = child[idx]
                assert len(a) == 4 and len(b) == 5
                assert torch.equal(a[0], b[0]), 'weak view changed by the GT rider'
                assert torch.equal(a[1], b[1]), 'strong view changed by the GT rider'
                assert torch.equal(a[2], b[2]), 'ignore mask changed by the GT rider'
                # independent replay of the crop the parent drew
                img = parent._cache[idx][0]
                with h5py.File(os.path.join(tmp, 'unlabeled_h5', f'u{idx}.h5'), 'r') as f:
                    gt_full = f['label'][:]
                np.random.seed(seed)
                _, lab, _ = crop_3d(img, gt_full, size, 254, crop_m=True)
                exp = np.ascontiguousarray(lab).astype(np.int16)
                exp[exp == 254] = 255
                assert np.array_equal(b[4].numpy(), exp), 'GT crop is not the training crop'
                assert np.array_equal(b[4].numpy() == 255, b[2].numpy() == 255), \
                    'padding must be ignore in both GT and ignore mask'
        return 'GT rider: weak/strong/ignore streams identical to SemiOrgan; GT crop aligned'
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_with_gt_requires_labels():
    from semi.experiments.common.u_data import TrainUDataset
    tmp = tempfile.mkdtemp()
    try:
        args = _make_base(tmp, unl_labels=False)
        try:
            TrainUDataset(args, (8, 12, 12), names=['u0', 'u1', 'u2'],
                          image_subdir='unlabeled_h5', with_gt=True)
            raise AssertionError('label-free h5 + with_gt must be refused')
        except ValueError as e:
            assert 'u_gt_diagnostic' in str(e)
        ds = TrainUDataset(args, (8, 12, 12), names=['u0', 'u1', 'u2'],
                           image_subdir='unlabeled_h5', with_gt=False)
        assert len(ds[0]) == 4, 'without with_gt the sample layout is the parent one'
        return '--u_gt_diagnostic fails fast on label-free h5 (FLARE/AMOS unlabeled)'
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_resolve_u_pool_cycling():
    from semi.experiments.common.u_data import resolve_u_pool
    tmp = tempfile.mkdtemp()
    try:
        args = _make_base(tmp)
        names, sub = resolve_u_pool(args, 'train_u')
        assert names == ['u0', 'u1', 'u2'] and sub == 'unlabeled_h5'
        names, _ = resolve_u_pool(args, 'train_u', pool_size=2)
        assert len(names) == 3 and sorted(set(names)) == ['u0', 'u1']
        assert names == ['u0', 'u1', 'u0'], 'cycled in order to the default length'
        assert resolve_u_pool(args, 'train_l') == (['l0', 'l1', 'l0'], 'labeled_h5')
        assert resolve_u_pool(args, 'train_l_hidden') == (['l2', 'l3', 'l2'], 'labeled_h5')
        assert resolve_u_pool(args, 'val') == (['v0', 'v1', 'v0'], 'labeled_h5')
        assert resolve_u_pool(args, 'train_u', image_subdir='x')[1] == 'x'
        assert len(resolve_u_pool(SimpleNamespace(base_dir=tmp, num=2, labelnum=2),
                                  'val')[0]) == 2, '--num caps the pool length'
        assert len(resolve_u_pool(SimpleNamespace(base_dir=tmp, num=99, labelnum=2),
                                  'train_l')[0]) == 3, 'num never exceeds the split'
        listing = os.path.join(tmp, 'pool.txt')
        with open(listing, 'w') as f:
            f.write('v1\n\nl3\n')
        assert resolve_u_pool(args, listing) == (['v1', 'l3', 'v1'], 'labeled_h5')
        for bad_args, src in ((SimpleNamespace(base_dir=tmp, num=None, labelnum=4), 'train_l_hidden'),
                              (args, 'no_such_split')):
            try:
                resolve_u_pool(bad_args, src)
                raise AssertionError(f'{src} must be refused')
            except ValueError:
                pass
        return 'U pool: names sources, cycling keeps iterations/epoch, --num cap, errors'
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_u_diag_collate_and_knobs():
    from utils.efficient import mix_collate_fn
    from semi.experiments.common.u_data import u_diag_collate_fn
    lab = [(torch.ones(1, 2, 2, 2), torch.zeros(2, 2, 2, dtype=torch.long)),
           (torch.ones(1, 2, 2, 2) * 2, torch.zeros(2, 2, 2, dtype=torch.long))]
    unl = [(torch.ones(1, 2, 2, 2) * k, torch.ones(1, 2, 2, 2) * (k + 10),
            torch.zeros(2, 2, 2, dtype=torch.uint8), np.zeros((1, 3), dtype=np.int64),
            torch.full((2, 2, 2), k, dtype=torch.long)) for k in (1, 2)]
    lab_b, unl_b = u_diag_collate_fn([lab[0], unl[0], lab[1], unl[1]])
    assert lab_b[0].shape == (2, 1, 2, 2, 2) and len(unl_b) == 5
    assert unl_b[0].shape == (2, 1, 2, 2, 2) and unl_b[4].shape == (2, 2, 2, 2)
    assert unl_b[4][:, 0, 0, 0].tolist() == [1, 2]
    plain = mix_collate_fn([(l[0], l[1]) for l in lab] + [u[:4] for u in unl])
    assert len(plain[1]) == 4, 'the plain collate is untouched (4-tuples)'
    try:
        u_diag_collate_fn([unl[0][:4]])
        raise AssertionError('a 4-tuple under the GT collate must be refused')
    except ValueError:
        pass
    assert _u_data_knobs(SimpleNamespace()) is None
    k = _u_data_knobs(SimpleNamespace(u_gt_diagnostic=True))
    assert k == dict(names_from='train_u', image_subdir=None, pool_size=0, with_gt=True)
    assert _u_data_knobs(SimpleNamespace(u_pool_size='50'))['pool_size'] == 50
    return 'GT collate stacks (img_w, img_s, ignore, box, gt); knobs OFF -> plain path'


def test_train_eval_loader_uses_labeled_train_names():
    from semi.experiments.common.u_data import build_train_eval_loader
    tmp = tempfile.mkdtemp()
    try:
        args = _make_base(tmp)
        loader, names = build_train_eval_loader(args, (8, 12, 12), 2)
        assert names == ['l0', 'l1'] == loader.dataset.name_list
        img, mask = loader.dataset[0]                 # eval-style: full volume
        assert tuple(img.shape[1:]) == (14, 20, 20) and mask.shape == img.shape[1:]
        return 'train-fit loader evaluates the first labelled training cases'
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------------------
# H. Harness behaviours (teacher modes, frozen-teacher resume, spec provenance)
# ---------------------------------------------------------------------------

def _models():
    torch.manual_seed(0)
    student = nn.Sequential(nn.Conv3d(1, 5, 1), nn.Dropout3d(0.5))
    student.train()
    return student, deepcopy(student).eval()


def test_harness_teacher_modes():
    student, ema = _models()
    img = torch.randn(2, 1, 4, 4, 4)
    h = _harness(u_teacher='student')
    with torch.no_grad():
        for p in ema.parameters():          # the EMA starts as a copy of the student
            p.add_(0.5)
        state = torch.random.get_rng_state().clone()
        out = h.u_teacher_forward(ema, img, {'model': student})
        assert torch.equal(state, torch.random.get_rng_state()), 'student teacher drew RNG'
        assert student.training, 'train mode must be restored'
        student.eval()
        ref = student(img)
        student.train()
        assert torch.equal(out, ref) and not torch.equal(out, ema(img))
    h = _harness(u_teacher='frozen', u_freeze_epoch=2)
    with torch.no_grad():
        assert torch.equal(h.u_teacher_forward(ema, img, {'epoch': 1}), ema(img))
        before = h.checkpoint_extra()
        assert before == {}, 'nothing frozen before the freeze epoch'
        out = h.u_teacher_forward(ema, img, {'epoch': 2})
        for p in ema.parameters():                    # EMA keeps moving afterwards
            p.add_(1.0)
        assert not torch.equal(ema(img), out)
        assert torch.equal(h.u_teacher_forward(ema, img, {'epoch': 3}), out), \
            'frozen teacher must not follow the EMA'
        extra = h.checkpoint_extra()
        assert 'u_frozen_teacher' in extra and extra['u_frozen_since_epoch'] == 2
    return 'teacher modes: student (eval, no RNG draw), frozen at epoch (independent of EMA)'


def test_frozen_teacher_survives_resume():
    student, ema = _models()
    img = torch.randn(2, 1, 4, 4, 4)
    h = _harness(u_teacher='frozen', u_freeze_epoch=0)
    with torch.no_grad():
        h.u_teacher_forward(ema, img, {'epoch': 0})
        ref = h._frozen(img)
        extra = deepcopy(h.checkpoint_extra())
        moved = deepcopy(ema)
        for p in moved.parameters():
            p.add_(1.0)
        h2 = _harness(u_teacher='frozen', u_freeze_epoch=0)
        h2.load_checkpoint_extra(extra, moved)
        assert h2._frozen is not moved and torch.equal(h2._frozen(img), ref)
        h3 = _harness(u_teacher='frozen', u_freeze_epoch=0)
        h3.load_checkpoint_extra({}, moved)
        assert h3._frozen is None, 'a checkpoint without a frozen teacher stays unfrozen'
    return 'frozen teacher round-trips through research_meta (exact --resume)'


def test_harness_one_knob_isolation():
    _, conf, pseudo, valid = _batch(seed=7, c=4)
    ce = torch.rand(conf.shape, generator=torch.Generator().manual_seed(8))
    ctx = {'trigger_state': {'mastered': torch.zeros(14, dtype=torch.bool)}}
    ref = _harness()
    sel = (conf >= TAU) & valid
    base_loss = float(ref.u_normalize(ce, ref.u_select(sel, conf, pseudo, valid, ctx),
                                      valid, ctx))
    # tau: only the threshold moves
    lo = _harness(u_conf_thresh=0.5)
    w = lo.u_select(sel, conf, pseudo, valid, ctx)
    assert torch.equal(w.bool(), (conf >= 0.5) & valid)
    # norm: same weights, different denominator
    h = _harness(u_norm='selected')
    assert torch.equal(h.u_select(sel, conf, pseudo, valid, ctx).bool(), sel)
    assert torch.equal(h.u_normalize(ce, sel.float(), valid, ctx), (ce * sel).sum() / sel.sum())
    # weak view / targets never touch the selection
    assert _harness(u_student_view='weak').u_student_view(1, 2, ctx) == 1
    assert _harness().u_student_view(1, 2, ctx) == 2
    assert base_loss == float(ref.u_normalize(ce, sel.float(), valid, ctx))
    assert _harness(u_teacher='student').spec.teacher == 'student'
    return 'each knob moves only its own term (tau / norm / view / teacher)'


# ---------------------------------------------------------------------------
# I. Artifacts
# ---------------------------------------------------------------------------

def test_extra_csv_is_append_safe():
    from semi.experiments.common.logging_io import RunArtifacts
    tmp = tempfile.mkdtemp()
    try:
        cols = ['epoch', 'model', 'mdice']
        a = RunArtifacts(os.path.join(tmp, 'run'), 'id')
        a.extra_csv('validation_curve', cols).row(epoch=0, model='ema', mdice=0.1)
        a.extra_csv('validation_curve', cols).row(epoch=2, model='ema', mdice=0.2)
        a.validation.row(epoch=0, model='ema', mdice=0.1, mhd95='')
        a.close()
        b = RunArtifacts(os.path.join(tmp, 'run'), 'id')          # simulated --resume
        b.extra_csv('validation_curve', cols).row(epoch=4, model='ema', mdice=0.3)
        b.close()
        with open(os.path.join(tmp, 'run', 'validation_curve.csv')) as f:
            lines = f.read().strip().split('\n')
        assert lines[0] == 'epoch,model,mdice' and len(lines) == 4, lines
        assert [l.split(',')[0] for l in lines[1:]] == ['0', '2', '4']
        with open(os.path.join(tmp, 'run', 'validation_metrics.csv')) as f:
            legacy = f.read().strip().split('\n')
        assert len(legacy) == 1, 'the legacy writer truncates on resume (why the copy exists)'
        return 'extra_csv keeps pre-resume rows with a single header'
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_forward_skip_decision():
    from semi.experiments.common.train_core import _u_forward_active
    floor = _harness(loss_u_weight=0.0, u_forward_min_weight=0.5)
    assert not _u_forward_active(_args(loss_u_weight=0.0, u_forward_min_weight=0.5),
                                 floor, None, {}), 'a lambda=0 floor must skip the U forward'
    assert _u_forward_active(_args(loss_u_weight=1.0, u_forward_min_weight=0.5),
                             floor, None, {})
    # the plain harness never skips, whatever lambda_u is
    assert _u_forward_active(_args(loss_u_weight=0.0), ResearchHarness(), None, {})
    # lambda_u unknown up front (sigmoid / ratio modes) -> forward always runs
    assert _u_forward_active(_args(loss_u_weight=0.0, loss_u_mode='sigmoid'),
                             floor, None, {})
    # a schedule decides through its own value
    win = _harness(loss_u_weight=0.0, loss_u_schedule='window', u_schedule_hi=1.0,
                   u_schedule_bounds='0:0.5', u_forward_min_weight=0.5)
    sig = _args(loss_u_weight=0.0, loss_u_mode='sigmoid')
    assert _u_forward_active(sig, win, win.u_weight(0.1, {}), {})
    assert not _u_forward_active(sig, win, win.u_weight(0.9, {}), {})
    return 'the U forward is skipped exactly when the effective lambda_u is below the floor'


def test_analyzer_on_a_hand_built_study():
    """Noiseless fake study with known answers: gaps, gap-open epoch, share of
    gain, train-val gap, stale duplicate rows, incomplete runs excluded."""
    import csv
    import json
    from semi.experiments import analyze_u_gain as A
    tmp = tempfile.mkdtemp()
    old_argv = sys.argv
    try:
        root, out = os.path.join(tmp, 'root'), os.path.join(tmp, 'out')

        def mk(variant, seed, curve, lam, status='completed', dup=False):
            d = (f"{root}/train_u_gain/Ep75bs4_flare22_seed{seed}_label10/"
                 f"thresh0.95_ug_FLARE10_s{seed}_{variant}")
            os.makedirs(d, exist_ok=True)
            with open(f'{d}/validation_curve.csv', 'w', newline='') as f:
                w = csv.writer(f)
                w.writerow(['epoch', 'model', 'mdice', 'mhd95', 'dice_c1', 'dice_c2'])
                for e, v in sorted(curve.items()):
                    if dup and e == 10:           # stale row of an interrupted attempt
                        w.writerow([e, 'ema', 0.1, '', 0.1, 0.1])
                    w.writerow([e, 'ema', v, '', v + 0.05, v - 0.2])
                    w.writerow([e, 'student', v - 0.01, '', '', ''])
            with open(f'{d}/train_eval_metrics.csv', 'w', newline='') as f:
                w = csv.writer(f)
                w.writerow(['epoch', 'model', 'mdice'])
                for e, v in sorted(curve.items()):
                    w.writerow([e, 'ema', v + 0.05])
            with open(f'{d}/u_epoch_diagnostics.csv', 'w', newline='') as f:
                w = csv.writer(f)
                w.writerow(['epoch', 'n_steps', 'sel_rate', 'grad_share_u'])
                for e in (0, 1):
                    w.writerow([e, 5, 0.25, 0.01 * lam])
            spec = dict(schedule='constant', tau=0.95, select_mode='binary', balance='none',
                        keep_frac=1.0, norm='valid', teacher='ema', freeze_epoch=0,
                        targets='teacher', student_view='strong', class_mode='all',
                        class_ids=[], boundary_mode='all', schedule_bounds=[], schedule_hi=None,
                        lambda_u=lam, lambda_u_mode='fixed')
            json.dump({'args_effective': {'dataset': 'FLARE10', 'val_every': 2,
                                          'u_names_from': 'train_u', 'u_pool_size': 0},
                       'u_term_spec': spec}, open(f'{d}/config_effective.json', 'w'))
            json.dump({'status': status}, open(f'{d}/experiment_summary.json', 'w'))

        base = {e: 0.60 + 0.20 * e / 74 for e in range(0, 75, 2)}
        lifted = lambda dz: {e: v + (dz if e >= 10 else 0.0) for e, v in base.items()}
        for seed in (1, 2):
            mk('lu0.1', seed, base, 0.1)
            mk('lu1.0', seed, lifted(0.02), 1.0)
            mk('lu4', seed, lifted(0.015), 4.0, dup=True)
            mk('keep_0.1', seed, base, 1.0)
        mk('sham_perm', 1, lifted(0.5), 1.0, status='max_iterations=2')   # NOT completed
        # replicate r2 of seed 1's reference arms: both shifted by +0.004 (noise)
        mk('lu0.1_r2', 1, {e: v + 0.004 for e, v in base.items()}, 0.1)
        mk('lu1.0_r2', 1, {e: v + 0.004 for e, v in lifted(0.02).items()}, 1.0)
        sys.argv = ['analyze_u_gain.py', '--root', root, '--out', out]
        A.main()
        arms = {(r['setting'], r['seed'], r['variant']): r
                for r in csv.DictReader(open(f'{out}/u_gain_arms.csv'))}
        get = lambda seed, v: arms[('FLARE10', str(seed), v)]
        assert abs(float(get(1, 'lu1.0')['d_final_vs_lu0.1']) - 0.02) < 1e-9
        assert float(get(1, 'lu1.0')['gap_open_vs_lu0.1']) == 10, 'gap opens at epoch 10'
        assert float(get(2, 'lu1.0')['gap_open_vs_lu0.1']) == 10
        assert get(1, 'keep_0.1')['gap_open_vs_lu0.1'] == '', 'no gap -> no gap-open epoch'
        assert abs(float(get(1, 'keep_0.1')['d_auc_vs_lu0.1'])) < 1e-12
        assert abs(float(get(1, 'lu4')['share_of_gain']) - 0.75) < 1e-6, '0.015 / 0.02'
        assert abs(float(get(1, 'lu1.0')['train_minus_val_ema']) - 0.05) < 1e-9
        assert float(get(1, 'lu4')['final_ema']) > 0.8, 'stale duplicate row must lose'
        assert float(get(1, 'lu1.0')['d_auc_vs_lu0.1']) > 0.016, 'AUC gap < final gap (opens late)'
        # a replicate is compared inside its own unit and pooled under the base name
        assert abs(float(get(1, 'lu1.0_r2')['d_final_vs_lu0.1']) - 0.02) < 1e-9, \
            'an _r2 arm must be compared with the _r2 reference, not with the first run'
        report = open(f'{out}/u_gain_report.md').read()
        assert 'runs found: 11 (completed 10' in report
        assert '| lu1.0 | 3 |' in report and 'sham_perm' not in report, \
            'an incomplete run never enters the tables; replicates pool under the base name'
        assert 'lu1.0_r2' not in report.split('Pre-defined')[0]
        assert '| lu0.1 | 1 | _r1: 0.8000, _r2: 0.8040 | 0.0040 |' in report, 'noise floor row'
        assert '**0.0040**' in report, 'largest within-seed replicate range'
        # pre-defined contrasts: paired inside a unit, replicates pooled under
        # the base name, judged against the replicate noise floor
        assert '| gain | lu1.0 | lu0.1 | 0.8213 | 0.8013 | +0.0200 | +0.0200..+0.0200 | 3 | **yes** |' in report
        assert '| dose | lu4 | lu1.0 | 0.8150 | 0.8200 | -0.0050 | -0.0050..-0.0050 | 2 | **yes** |' in report
        assert '| mass | keep_0.1 | lu0.1 | 0.8000 | 0.8000 | +0.0000 | +0.0000..+0.0000 | 2 | below |' in report
        per = [r for r in csv.DictReader(open(f'{out}/u_gain_per_class.csv'))]
        row = next(r for r in per if r['variant'] == 'lu1.0' and r['seed'] == '1' and r['class_id'] == '2')
        assert abs(float(row['d_vs_lu01']) - 0.02) < 1e-9
        return 'analyzer: gaps, gap-open epoch, share of gain, duplicates, incomplete runs, replicates + noise floor'
    finally:
        sys.argv = old_argv
        shutil.rmtree(tmp, ignore_errors=True)


def _fake_study(root):
    """A few FLARE10 run dirs in the real layout: completed reference arms for
    two seeds plus one replicate, a running arm and an interrupted arm."""
    def run(seed, variant, curve, lam, kind='completed'):
        d = (f"{root}/train_u_gain/Ep75bs4_flare22_seed{seed}_label10/"
             f"thresh0.95_ug_FLARE10_s{seed}_{variant}")
        os.makedirs(f'{d}/log', exist_ok=True)
        with open(f'{d}/validation_curve.csv', 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['epoch', 'model', 'mdice', 'mhd95', 'dice_c1', 'dice_c2'])
            for e, v in sorted(curve.items()):
                w.writerow([e, 'ema', v, '', v + 0.05, v - 0.2])
        with open(f'{d}/u_epoch_diagnostics.csv', 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['epoch', 'n_steps', 'sel_rate', 'grad_share_u'])
            for e in (0, 74):
                w.writerow([e, 5, 0.25, 0.01 * lam])
        spec = dict(lambda_u=lam, lambda_u_mode='fixed', schedule='constant',
                    schedule_bounds=[], schedule_hi=None, tau=0.95, select_mode='binary',
                    balance='none', keep_frac=1.0, norm='valid', teacher='ema',
                    freeze_epoch=0, targets='teacher', student_view='strong',
                    class_mode='all', class_ids=[], boundary_mode='all')
        json.dump({'args_effective': {'dataset': 'FLARE10', 'val_every': 2,
                                      'u_names_from': 'train_u', 'u_pool_size': 0,
                                      'train_eval_max_cases': 0}, 'u_term_spec': spec},
                  open(f'{d}/config_effective.json', 'w'))
        with open(f'{d}/log/ug_FLARE10_s{seed}_{variant}', 'w') as f:
            f.write('[2026-12-01 00:00:00,000][    INFO] ===> Epoch: 12/75, '
                    'mDice model: 0.8000 @epoch: 10, ema: 0.8000 @epoch: 10\n')
        open(f'{d}/latest.pth', 'w').close()
        if kind == 'completed':
            json.dump({'status': 'completed', 'wall_time_sec': 21600.0},
                      open(f'{d}/experiment_summary.json', 'w'))
            os.utime(f'{d}/latest.pth', (time.time() - 7 * 3600,) * 2)
        elif kind == 'running':
            os.utime(f'{d}/latest.pth', None)
        else:
            os.utime(f'{d}/latest.pth', (time.time() - 5 * 3600,) * 2)
            os.utime(f'{d}/config_effective.json', (time.time() - 6 * 3600,) * 2)
    base = {e: 0.60 + 0.20 * e / 74 for e in range(0, 75, 2)}
    lift = {e: v + 0.02 for e, v in base.items()}
    run(1026, 'lu0.1', base, 0.1)
    run(2026, 'lu0.1', base, 0.1)
    run(1026, 'lu1.0', lift, 1.0)
    run(2026, 'lu1.0', lift, 1.0)
    run(1026, 'lu0.1_r2', {e: v + 0.004 for e, v in base.items()}, 0.1)
    run(1026, 'normsel_0.1', base, 1.0, kind='running')
    run(1026, 'lu4', lift, 4.0, kind='interrupted')
    return run


def test_record_survives_a_unit_without_its_reference():
    """2026-12-03/05/06: the after-run refresh crashed (None formatted as a
    float) each time the first arm of a new seed finished while the other GPU
    was still training that seed's lu0.1. A unit without its reference must be
    left out of the reading and said so, never crash the record."""
    from semi.experiments import record_u_gain as R
    tmp = tempfile.mkdtemp()
    try:
        root, out = os.path.join(tmp, 'root'), os.path.join(tmp, 'out')
        run = _fake_study(root)
        base = {e: 0.60 + 0.20 * e / 74 for e in range(0, 75, 2)}
        floor = {e: v - 0.03 for e, v in base.items()}
        run(1026, 'lu0_nofwd', floor, 0)              # its lu0.1 reference exists
        run(1024, 'lu0_nofwd', floor, 0)              # seed 1024 has no lu0.1 at all
        project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
        res = R.build(root, out, project_root)
        assert res['done'] == 7, res
        card = open(f'{out}/u_gain_experiment_record.md').read() \
            .split('### U0.1 `lu0_nofwd`（FLARE10）')[1].split('\n### ')[0]
        assert '相对 lu0.1 平均 -0.0300（1/2 个单元有参照臂：-0.0300）' in card, card[-700:]
        assert '其余 1 个单元的 lu0.1 参照臂尚未完成，未计入' in card, card[-700:]
        return 'experiment record: a unit whose reference is still training is left out of the reading, no crash'
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_live_chain_gpus_counts_only_training_chains():
    """The record's time estimate divides by the number of GPUs whose chain is
    alive. List / dry-run / smoke modes and other chains must not count."""
    import subprocess
    from semi.experiments import record_u_gain as R
    before = set(R.live_chain_gpus())
    free = [g for g in range(2, 40) if g not in before]
    gpu, ghost = free[0], free[1]
    env0 = {k: v for k, v in os.environ.items() if not k.startswith('U_GAIN_')}
    # argv[0] is the script name and the next element the GPU id: exactly what
    # a real `bash semi/scripts/research_chain_u_gain.sh 5 FLARE10 ...` shows
    procs = [
        subprocess.Popen(['bash', '-c', f'exec -a research_chain_u_gain.sh sleep {gpu}'], env=env0),
        subprocess.Popen(['bash', '-c', f'exec -a research_chain_u_gain.sh sleep {ghost}'],
                         env={**env0, 'U_GAIN_PRINT': '1'}),          # list mode trains nothing
        subprocess.Popen(['bash', '-c', 'exec -a research_chain_phase1.sh sleep 2'], env=env0),
    ]
    try:
        deadline = time.time() + 5
        after = set(before)
        while time.time() < deadline:
            after = set(R.live_chain_gpus())
            if gpu in after:
                break
            time.sleep(0.1)
    finally:
        for p in procs:
            p.kill()
        for p in procs:
            p.wait()
    assert after - before == {gpu}, f'expected only the fake GPU-{gpu} chain to be added, got {sorted(after)}'
    return 'experiment record: live-chain count sees training chains only (list mode and other chains ignored)'


def test_record_lists_every_planned_run_with_description_and_results():
    """The experiment record: every run of profile `all` is listed with a real
    description (catalog read from the chain in list mode), statuses and
    numbers are right, and nothing is launched."""
    from semi.experiments import record_u_gain as R
    tmp = tempfile.mkdtemp()
    try:
        root, out = os.path.join(tmp, 'root'), os.path.join(tmp, 'out')
        _fake_study(root)
        project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
        before = sorted(os.listdir(os.path.join(root, 'train_u_gain', 'Ep75bs4_flare22_seed1026_label10')))
        planned = R.plan(project_root)
        res = R.build(root, out, project_root)
        assert res['planned'] == len(planned) == 138
        by_setting = {}
        for s, _, _, _ in planned:
            by_setting[s] = by_setting.get(s, 0) + 1
        assert by_setting == {'FLARE10': 93, 'SYP2': 27, 'FLARE5': 9, 'FLARE20': 9}
        # execution order mirrors the launcher: per seed the whole core block
        # (17 arms), then the three reference replicates, then the next seed
        seq = [v for _, _, v, _ in planned]
        assert seq[:3] == ['lu0_nofwd', 'lu0.1', 'lu1.0'] and seq[17:20] == \
            ['lu0_nofwd_r2', 'lu0.1_r2', 'lu1.0_r2'] and seq[20:23] == ['lu0_nofwd', 'lu0.1', 'lu1.0']
        assert 'gt_oracle' in seq[87:93] and seq[93] == 'lu0_nofwd' and 'win_0_0.1' in seq[93:120]
        # source / routing / pool are single-seed: the first seed only
        assert all(sd == 1026 for s, sd, v, _ in planned if R.A.block_of(v) in ('source', 'routing', 'pool'))
        md = open(f'{out}/u_gain_experiment_record.md').read()
        for s, _, v, _ in planned:
            assert f'`{v}`（{s}）' in md, f'no card for {s} {v}'
            assert R.describe(s, v)['question'] not in ('—', ''), f'no description for {s} {v}'
        rows = list(csv.DictReader(open(f'{out}/u_gain_experiment_record.csv')))
        assert len(rows) == 138
        st = {(r['setting'], r['seed'], r['variant']): r for r in rows}
        done = st[('FLARE10', '1026', 'lu1.0')]
        assert done['status'] == '已完成' and abs(float(done['final_ema']) - 0.82) < 1e-9
        assert abs(float(done['d_final_vs_lu0.1']) - 0.02) < 1e-9 and float(done['gap_open_vs_lu0.1']) == 0.0
        assert st[('FLARE10', '2026', 'lu1.0')]['status'] == '已完成'
        assert st[('FLARE10', '1024', 'lu1.0')]['status'] == '未开始'
        assert st[('FLARE10', '1026', 'normsel_0.1')]['status'] == '运行中 ep 13/75'
        assert st[('FLARE10', '1026', 'lu4')]['status'].startswith('中断')
        # partial numbers of an unfinished arm never show up as results
        assert st[('FLARE10', '1026', 'normsel_0.1')]['final_ema'] == ''
        assert '| FLARE10 | 0.0040 | 0.0000 |' in md, 'noise floor row'
        assert '平均用时 6.0 小时' in md and '约需 **' in md
        card = md.split('### U0.3 `lu1.0`（FLARE10）')[1].split('\n### ')[0]
        assert '相对 lu0.1 平均 +0.0200' in card and '噪声底线 0.0040：与 lu0.1 的差异不小于噪声底线' in card
        assert 'ep 0 打开并保持到结束' in card
        # nothing was launched or written into the run tree
        after = sorted(os.listdir(os.path.join(root, 'train_u_gain', 'Ep75bs4_flare22_seed1026_label10')))
        assert after == before
        return 'experiment record: 138 planned runs, every arm described, statuses, numbers, noise floor'
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_mechanism_blocks_are_single_seed():
    """2026-12-10: source / routing / pool run on the first seed only. The
    per-seed mechanism chain (quantity source routing pool) drops them on any
    other seed, so a launcher started before the change - which still asks for
    every seed - runs them once and needs no restart. Any other request is
    honoured as written (other tools read single blocks in list mode)."""
    import shlex
    import subprocess
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
    script = os.path.join(project_root, 'semi', 'scripts', 'research_chain_u_gain.sh')

    def listed(seed, blocks):
        env = {**os.environ, 'U_GAIN_PRINT': '1'}
        env.pop('U_GAIN_MECH_SEED', None)
        out = subprocess.run(['bash', script, '0', 'FLARE10', str(seed), *blocks],
                             env=env, capture_output=True, text=True, timeout=120)
        assert out.returncode == 0 and 'REFUSED' not in out.stderr, out.stderr[-300:]
        return [shlex.split(l)[0] for l in out.stdout.splitlines() if '--exp' in shlex.split(l)]

    mech = ['quantity', 'source', 'routing', 'pool']
    first, other = listed(1026, mech), listed(2026, mech)
    assert len(first) == 23 and len(other) == 4, (len(first), len(other))
    assert set(other) == {'soft_gauss', 'soft_lin', 'normsel_0.1', 'normsel_1.0'}
    assert len(listed(1024, mech)) == 4
    # a different request on another seed is honoured as written
    assert len(listed(2026, ['source', 'pool', 'gt'])) == 13
    return 'mechanism blocks are single-seed: source / routing / pool on seed 1026 only'


def run_tests():
    return [
        test_default_spec_is_tmv2_selection_and_loss(),
        test_base_hooks_reproduce_inline_expressions(),
        test_ugain_harness_defaults_equal_base_hooks(),
        test_cli_wires_every_study_flag(),
        test_backward_split_is_additive(),
        test_lambda_schedule_values_and_boundaries(),
        test_schedule_validation_fails_fast(),
        test_conf_gate_modes(),
        test_boundary_band_and_routing(),
        test_class_routing_only_exclude_names(),
        test_class_routing_by_mastery_keeps_background(),
        test_balance_weights_equalise_mass(),
        test_keep_frac_scales_mass_and_validity(),
        test_normalize_u_modes(),
        test_target_transforms_are_shams(),
        test_pseudo_label_quality_hand_example(),
        test_epoch_aggregates_are_exact(),
        test_confidence_and_consistency_stats(),
        test_grad_split_stats(),
        test_running_mean_skips_nan(),
        test_train_u_dataset_matches_parent_stream(),
        test_with_gt_requires_labels(),
        test_resolve_u_pool_cycling(),
        test_u_diag_collate_and_knobs(),
        test_train_eval_loader_uses_labeled_train_names(),
        test_harness_teacher_modes(),
        test_frozen_teacher_survives_resume(),
        test_harness_one_knob_isolation(),
        test_extra_csv_is_append_safe(),
        test_forward_skip_decision(),
        test_analyzer_on_a_hand_built_study(),
        test_record_lists_every_planned_run_with_description_and_results(),
        test_record_survives_a_unit_without_its_reference(),
        test_live_chain_gpus_counts_only_training_chains(),
        test_mechanism_blocks_are_single_seed(),
    ]


if __name__ == '__main__':
    for msg in run_tests():
        print('PASS:', msg)
    print('test_u_gain: ALL PASS')
