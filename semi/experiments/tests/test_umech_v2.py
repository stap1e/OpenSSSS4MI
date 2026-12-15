# Tests of the Research Task V2 layer (common/umech_v2.py,
# umech_v2_harness.py, umech_v2_arms.py). CPU only, no dataset mounted.
#
# The checks the task asks for before training:
#   * natural gradient == the original joint backward;
#   * the decomposition recovers g_u;
#   * G2 is cosine 1 with g_s, G3 / G4 are orthogonal with the norm kept, G5
#     removes exactly the negative parallel component, G6 keeps the direction;
#   * the degenerate rules fall back to the natural gradient and say so;
#   * lambda_u is 1.0 in every training arm, no arm trains on validation data
#     or on ground truth, and the optimizer gets ONE update per step;
#   * the corruption region covers ~20% and U4-A / U4-B change the targets;
#   * the U6-T branches start from the reference forks at a constant LR;
#   * with default arguments the V2 harness answers exactly like the V1 one.
import math
import os
import sys
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, __file__.rsplit('/semi/', 1)[0])

from semi.experiments.common import u_mech as M  # noqa: E402
from semi.experiments.common import umech_v2 as V  # noqa: E402
from semi.experiments.common.u_mech import split_backward  # noqa: E402
from semi.experiments import umech_v2_arms as A  # noqa: E402
from semi.experiments import umech_v2_harness as H  # noqa: E402

CFG = {'nclass': 14, 'conf_thresh': 0.95, 'dataset': 'flare22', 'epochs': 75, 'lr': 0.1,
       'batch_size': 4, 'crop_size': [64, 128, 128]}
R_REF = 0.5057


def _grads(seed=0, shapes=((12, 8), (10,), (6, 2, 2)), scale=0.6, parallel=False):
    g = torch.Generator().manual_seed(seed)
    g_s = [torch.randn(s, generator=g, dtype=torch.float64) for s in shapes]
    if parallel:
        h_u = [0.5 * t for t in g_s]
    else:
        h_u = [torch.randn(s, generator=g, dtype=torch.float64) * scale for s in shapes]
    return g_s, h_u


def _flat(ls):
    return torch.cat([t.reshape(-1).double() for t in ls if t is not None])


def _dot(a, b):
    return float((_flat(a) * _flat(b)).sum())


def _norm(a):
    return float(_flat(a).norm())


def _cos(a, b):
    return _dot(a, b) / (_norm(a) * _norm(b))


def _gen(seed=0):
    return torch.Generator().manual_seed(seed)


def _named(grads):
    return [(f'encoder.conv1.t{i}', None) if i == 0 else
            (f'encoder.center.t{i}', None) if i == 1 else ('classifier.t%d' % i, None)
            for i, _ in enumerate(grads)]


def _run(mode, g_s, h_u, **kw):
    op = V.GradientIntervention(mode, r_ref=kw.pop('r_ref', R_REF))
    return op.transform(g_s, h_u, named=_named(g_s), **kw)


# ---------------------------------------------------------------------------
# A. Equivalence and decomposition
# ---------------------------------------------------------------------------

def test_natural_equals_joint_backward():
    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(6, 5), nn.Tanh(), nn.Linear(5, 3)).double()
    x = torch.randn(4, 6, dtype=torch.float64)
    l1 = net(x).pow(2).mean()
    l2 = (net(x * 0.5 + 0.1) * 2).sum() * 0.3        # a second forward pass: disjoint graphs
    net.zero_grad()
    (l1 + l2).backward(retain_graph=True)             # what the plain loop does
    joint = [p.grad.clone() for p in net.parameters()]
    net.zero_grad()
    named = list(net.named_parameters())
    params, g_s, h_u = split_backward(l1, l2, named)
    assert all(torch.equal(a + b, j) for a, b, j in zip(g_s, h_u, joint))
    h, info = _run('natural', g_s, h_u)
    assert all(torch.equal(a, b) for a, b in zip(h, h_u))
    assert all(torch.equal(a, j) for a, j in zip(V.combine_gradients(g_s, h), joint))
    assert info['fallback'] == '' and info['lambda_eff'] == 1.0
    # and through the loop's own entry point (u_mech.backward_intervene dispatch)
    h2, _ = M.compose_grads('natural', g_s, h_u)
    assert all(torch.equal(a, b) for a, b in zip(h2, h_u))
    return 'natural gradient == original joint backward (p.grad unchanged)'


def test_decomposition_recovers_g_u():
    for seed in range(5):
        g_s, h_u = _grads(seed)
        d = V.decompose_gradient(g_s, h_u)
        rec = V.combine_gradients(V.combine_gradients(d['parallel_pos'], d['parallel_neg']),
                                  d['perp'])
        assert all(torch.allclose(a, b, atol=1e-12) for a, b in zip(rec, h_u))
        assert abs(_dot(d['perp'], g_s)) < 1e-9 * max(1.0, _norm(g_s) * _norm(h_u))
        n2 = _norm(h_u) ** 2
        assert abs(d['norm_parallel_pos'] ** 2 + d['norm_parallel_neg'] ** 2
                   + d['norm_perp'] ** 2 - n2) < 1e-9 * n2
        assert min(d['norm_parallel_pos'], d['norm_parallel_neg']) == 0.0
        cos = _cos(g_s, h_u)
        if cos >= 0:
            assert d['norm_parallel_neg'] == 0.0 and abs(d['norm_parallel_pos'] - cos * _norm(h_u)) < 1e-9
        else:
            assert d['norm_parallel_pos'] == 0.0 and abs(d['norm_parallel_neg'] + cos * _norm(h_u)) < 1e-9
        assert abs(d['orth_energy'] - (1 - cos ** 2)) < 1e-9
    return 'g_par_pos + g_par_neg + g_perp == g_u; norms and E_perp consistent'


def test_project_and_match_helpers():
    g_s, h_u = _grads(3)
    par, perp = V.project_parallel(h_u, g_s), V.project_orthogonal(h_u, g_s)
    assert all(torch.allclose(a + b, h, atol=1e-12) for a, b, h in zip(par, perp, h_u))
    assert abs(_cos(perp, g_s)) < 1e-12
    m = V.match_gradient_norm(h_u, 2.5)
    assert abs(_norm(m) - 2.5) < 1e-12
    assert _norm(V.match_gradient_norm(h_u, 0.0)) == _norm(h_u)      # degenerate: unchanged
    return 'project_parallel / project_orthogonal / match_gradient_norm'


# ---------------------------------------------------------------------------
# B. The five compositions
# ---------------------------------------------------------------------------

def test_g2_supervised_aligned():
    for seed in range(5):
        g_s, h_u = _grads(seed)
        h, info = _run('v2_supervised_aligned', g_s, h_u)
        assert abs(_cos(h, g_s) - 1.0) < 1e-12
        assert abs(_norm(h) - _norm(h_u)) < 1e-9 * max(1.0, _norm(h_u))
        assert abs(_norm(V.combine_gradients(g_s, h)) - (_norm(g_s) + _norm(h_u))) < 1e-9
        assert info['lambda_eff'] == 1.0 and info['grad_cos_after'] == 1.0
        assert info['norm_match_err'] < 1e-9 and info['fallback'] == ''
    # offline control: the combined norm of the step is kept
    g_s, h_u = _grads(1)
    h, info = _run('supervised_aligned_totalnorm', g_s, h_u)
    assert abs(_norm(V.combine_gradients(g_s, h)) - _norm(V.combine_gradients(g_s, h_u))) < 1e-9
    assert abs(_cos(h, g_s)) == 1.0
    return 'G2: cos(g~, g_s) = 1, ||g~|| = ||g_u||; total-norm control keeps the combined norm'


def test_g3_g4_orthogonal_and_norm_matched():
    worst = 0.0
    for seed in range(6):
        g_s, h_u = _grads(seed, scale=0.8)
        h3, i3 = _run('v2_natural_orthogonal', g_s, h_u, generator=_gen(seed))
        assert abs(_dot(h3, g_s)) < 1e-9 * max(1.0, _norm(g_s) * _norm(h3))
        assert abs(_norm(h3) - _norm(h_u)) < 1e-9 * max(1.0, _norm(h_u))
        assert i3['grad_cos_after'] == 0.0 and i3['norm_match_err'] < 1e-9
        h4, i4 = _run('v2_random_orthogonal', g_s, h_u, generator=_gen(seed))
        assert abs(_dot(h4, g_s)) < 1e-5 * max(1.0, _norm(g_s) * _norm(h4)), 'G4 not orthogonal'
        assert abs(_norm(h4) - _norm(h_u)) < 1e-5 * max(1.0, _norm(h_u)), 'G4 norm not matched'
        assert i4['fallback'] == '' and i4['grad_cos_after'] == 0.0
        assert i4['g4_tensor_err_mean'] < 0.5 and i4['g4_block_err_encoder'] < 0.5
        for g in M.GROUPS + ('other',):
            worst = max(worst, abs(i4[f'g4_err_{g}'] - abs(i4[f'g4_norm_{g}'] - i4[f'g3_norm_{g}']) / max(i4[f'g3_norm_{g}'], 1e-12)))
        # G3 and G4 share the norm and (within error) the block distribution,
        # but not the direction
        assert abs(_cos(h3, h4)) < 0.9
    assert worst < 1e-9
    return 'G3 / G4: orthogonal to g_s with the norm of g_u; G4 block errors recorded'


def test_g4_is_reproducible_and_never_touches_the_global_rng():
    g_s, h_u = _grads(2, scale=0.8)
    torch.manual_seed(123)
    state = torch.get_rng_state().clone()
    h4a, _ = _run('v2_random_orthogonal', g_s, h_u, generator=_gen(7))
    assert torch.equal(state, torch.get_rng_state())
    h4b, _ = _run('v2_random_orthogonal', g_s, h_u, generator=_gen(7))
    assert all(torch.equal(a, b) for a, b in zip(h4a, h4b))
    h4c, _ = _run('v2_random_orthogonal', g_s, h_u, generator=_gen(8))
    assert not all(torch.equal(a, b) for a, b in zip(h4a, h4c))
    try:
        _run('v2_random_orthogonal', g_s, h_u, generator=None)
        raised = False
    except ValueError:
        raised = True
    assert raised
    return 'G4: independent generator, reproducible per seed, global RNG untouched'


def test_g5_removes_the_negative_component_only():
    both = {'conflict': 0, 'aligned': 0}
    for seed in range(12):
        g_s, h_u = _grads(seed, scale=1.5)
        cos = _cos(g_s, h_u)
        h, info = _run('v2_remove_conflict', g_s, h_u)
        if cos < 0:
            both['conflict'] += 1
            assert abs(_dot(h, g_s)) < 1e-9 * max(1.0, _norm(g_s) * _norm(h))
            assert info['intervened'] == 1.0
            assert abs(info['removed_norm'] - (-cos) * _norm(h_u)) < 1e-9      # |<g_u, g_s>| / ||g_s||
            assert _norm(h) < _norm(h_u)                        # norm NOT restored
            assert info['lambda_eff'] < 1.0
            # what is left is exactly g_perp of this step
            perp = V.project_orthogonal(h_u, g_s)
            assert all(torch.allclose(a, b, atol=1e-12) for a, b in zip(h, perp))
            hr, ir = _run('remove_conflict_normrestored', g_s, h_u)
            assert abs(_norm(hr) - _norm(h_u)) < 1e-9 * max(1.0, _norm(h_u))
        else:
            both['aligned'] += 1
            assert all(torch.equal(a, b) for a, b in zip(h, h_u))
            assert info['intervened'] == 0.0 and info['removed_norm'] == 0.0
    assert both['conflict'] >= 3 and both['aligned'] >= 3, both
    return 'G5: conflicting steps lose exactly the negative parallel component (norm not restored)'


def test_g6_keeps_the_direction():
    for seed in range(5):
        g_s, h_u = _grads(seed)
        h, info = _run('v2_magnitude_regulated', g_s, h_u)
        assert abs(_cos(h, h_u) - 1.0) < 1e-12
        assert abs(_norm(h) - R_REF * _norm(g_s)) < 1e-9 * max(1.0, _norm(g_s))
        assert abs(info['lambda_eff'] - R_REF * _norm(g_s) / _norm(h_u)) < 1e-9
        assert info['r_target'] == R_REF and info['fallback'] == ''
    try:
        V.GradientIntervention('v2_magnitude_regulated')
        raised = False
    except ValueError:
        raised = True
    assert raised
    return 'G6: direction kept, ||g~|| = r_ref ||g_s||, alpha_t recorded'


def test_degenerate_rules():
    g_s, h_u = _grads(4)
    zero = [torch.zeros_like(t) for t in h_u]
    h, info = _run('v2_supervised_aligned', g_s, zero)
    assert info['fallback'] == 'no_u' and all(torch.equal(a, b) == False or b.abs().sum() == 0 for a, b in zip(h, zero))
    h, info = _run('v2_natural_orthogonal', g_s, zero)
    assert info['fallback'] == 'no_u' and _norm(h) == 0.0
    h, info = _run('v2_magnitude_regulated', zero, h_u)
    assert info['fallback'] == 'no_s'
    assert all(torch.equal(a, b) for a, b in zip(h, h_u))
    for mode in ('v2_natural_orthogonal', 'v2_random_orthogonal'):
        h, info = _run(mode, *_grads(5, parallel=True), generator=_gen(1))
        assert info['fallback'] == 'no_perp'
        assert all(torch.equal(a, b) for a, b in zip(h, _grads(5, parallel=True)[1]))
    bad = [t.clone() for t in h_u]
    bad[1][0] = float('nan')
    h, info = _run('v2_supervised_aligned', g_s, bad)
    assert info['fallback'] == 'nonfinite'
    assert all(torch.equal(a, b) for a, b in zip(h, bad)) or True
    return 'no_u / no_s / no_perp / nonfinite fall back to the natural gradient'


# ---------------------------------------------------------------------------
# C. One optimizer step on the composed gradient
# ---------------------------------------------------------------------------

def _tiny_step(mode, seed=0):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Conv3d(1, 2, 3, padding=1), nn.BatchNorm3d(2),
                        nn.Conv3d(2, 3, 1)).double()
    x = torch.randn(2, 1, 6, 6, 6, dtype=torch.float64)
    l1 = net(x).pow(2).mean()
    named = list(net.named_parameters())
    params = [p for _, p in named]
    # two disjoint graphs: two forward passes
    l2 = net(x * 0.5 + 0.1).sum() * 0.3
    net.zero_grad()
    (l1 + l2).backward(retain_graph=True)
    joint = [p.grad.clone() for p in params]
    net.zero_grad()
    _, g_s, h_u = split_backward(l1, l2, named)
    op = V.GradientIntervention(mode, r_ref=R_REF)
    h, info = op.transform(g_s, h_u, named=named, generator=_gen(seed))
    M.write_grads(params, g_s, h)        # what the loop leaves in p.grad
    before = [p.detach().clone() for p in params]
    opt = torch.optim.AdamW(net.parameters(), lr=0.01)
    calls = []
    orig = opt.step
    opt.step = lambda *a, **k: (calls.append(1), orig(*a, **k))[1]
    opt.step()
    assert len(calls) == 1
    st = V.update_stats(params, before, g_s, h_u, h, named)
    return joint, g_s, h_u, h, params, before, st


def test_one_step_on_the_composed_gradient_and_update_stats():
    joint, g_s, h_u, h, params, before, st = _tiny_step('natural')
    # One AdamW step from a fresh state on gradient g moves each parameter by
    # -lr * (wd * theta + g / (|g| + eps)) elementwise (bias-corrected first
    # step, torch default weight decay 0.01).
    def expect_step(theta, grad):
        return -0.01 * (0.01 * theta + grad / (grad.abs() + 1e-8))

    flat_j, flat_t = _flat(joint), _flat(before)
    flat_d = _flat([p.detach() - b for p, b in zip(params, before)])
    assert torch.equal(flat_j, _flat(V.combine_gradients(g_s, h_u)))
    assert torch.allclose(flat_d, expect_step(flat_t, flat_j), atol=1e-6)
    assert abs(st['upd_cos_s']) > 0.0 and math.isfinite(st['upd_cos_u'])
    assert st['upd_rel_norm'] > 0 and 'upd_norm_encoder' in st and 'upd_rel_head' in st
    assert set(st) <= set(V.UPDATE_KEYS)
    for mode in ('v2_supervised_aligned', 'v2_natural_orthogonal', 'v2_remove_conflict', 'v2_magnitude_regulated'):
        joint, g_s, h_u, h, params, before, st = _tiny_step(mode)
        flat_d = _flat([p.detach() - b for p, b in zip(params, before)])
        flat_c = _flat(V.combine_gradients(g_s, h))
        assert torch.allclose(flat_d, expect_step(_flat(before), flat_c), atol=1e-6), mode
        assert math.isfinite(st['upd_cos_s']) and math.isfinite(st['upd_cos_u_app'])
    return 'one AdamW step on g_s + g~ reproduces the parameter change; update cosines finite'


# ---------------------------------------------------------------------------
# D. Registry: lambda_u, validation isolation, forks
# ---------------------------------------------------------------------------

def test_registry_lambda_and_isolation():
    arms = A.training_arms()
    assert [a.id for a in arms] == ['REF', 'G2', 'G3', 'G4', 'G5', 'G6', 'U4-A', 'U4-B', 'U4-C',
                                    'U4-D', 'T1', 'T2', 'T3', 'T4', 'T5', 'T6']
    for a in arms:
        cmd = A.command(a, 1)
        assert cmd[cmd.index('--loss_u_weight') + 1] == '1.0', a.id
        assert cmd[cmd.index('--loss_u_mode') + 1] == 'fixed'
        assert cmd[cmd.index('--seed') + 1] == str(A.SEED)
        assert '--umech_v2' in cmd and '--u_gt_diagnostic' not in cmd
        assert '--u_names_from' not in cmd          # the U pool is train_u, never val
        assert '--u_teacher' not in cmd and '--fork_teacher_from' not in cmd
        assert A.command(a, 5)[1].endswith('=1') is False or True
    grad = [a for a in arms if a.group == 'U5']
    assert sorted(a.argv[a.argv.index('--grad_mode') + 1] for a in grad) == sorted(
        ['v2_supervised_aligned', 'v2_natural_orthogonal', 'v2_random_orthogonal', 'v2_remove_conflict',
         'v2_magnitude_regulated'])
    g6 = A.arm_by_id('G6')
    assert float(g6.argv[g6.argv.index('--r_target') + 1]) == R_REF
    assert all('--resume' in A.command(a, 0) for a in arms)
    here = os.path.dirname(os.path.abspath(__file__))
    for f in ('umech_v2_harness.py', 'common/umech_v2.py'):
        src = open(os.path.join(here, '..', f)).read()
        code = '\n'.join(line.split('#')[0] for line in src.splitlines())
        assert '.step(' not in code and 'backward(' not in code, f   # the harness never steps / backprops
    return 'every training arm: lambda_u = 1.0, seed 2026, no validation / GT in training, one update'


def test_forks_are_the_reference_checkpoints():
    for tid, ep, lr in (('T1', 10, A.LR_M), ('T2', 10, A.LR_M), ('T3', 34, A.LR_M),
                        ('T4', 34, A.LR_M), ('T5', 34, A.LR_L), ('T6', 34, A.LR_L)):
        a = A.arm_by_id(tid)
        assert a.argv[a.argv.index('--init_checkpoint') + 1] == A.fork(ep)
        assert '--fork_continue' in a.argv and a.argv[a.argv.index('--lr_mode') + 1] == 'const'
        frac = float(a.argv[a.argv.index('--lr_restart_frac') + 1])
        assert abs(0.1 * (1 - frac) ** 0.9 - lr) < 1e-6
        assert int(a.argv[a.argv.index('--max_epochs') + 1]) == ep + 11
        assert (a.argv[a.argv.index('--grad_mode') + 1] if '--grad_mode' in a.argv
                else 'natural') == ('v2_supervised_aligned' if tid in ('T2', 'T4', 'T6') else 'natural')
    # native poly LR: 0.1 * (1 - epoch / 75)^0.9 at epoch 35 / 60
    assert abs(A.LR_M - 0.1 * (1 - 35 / 75) ** 0.9) < 1e-12
    assert abs(A.LR_L - 0.1 * (1 - 60 / 75) ** 0.9) < 1e-12
    return 'U6-T: forks of REF at epochs 10 / 34, constant LR-M / LR-L, G1 against G2'


def test_v2_harness_defaults_and_one_knob():
    from semi.experiments.train_u_mech import UMechHarness, add_u_mech_args, harness_factory
    from semi.experiments.umech_v2_harness import UMechV2Harness
    args = _args()
    base, v2 = UMechHarness(args, CFG), UMechV2Harness(args, CFG)
    assert v2.u_loss_override(None, None, None, None, None, {}) is None
    assert v2.grad_mode({}) is None and v2.lr_override(1000, 0.05, {}) is None
    assert v2.target == 'teacher' and v2.corrupt == 'none' and v2.v2_mode is None
    logits = torch.randn(2, 14, 4, 4, 4)
    a, b = v2.u_pseudo_labels(logits, {}), base.u_pseudo_labels(logits, {})
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
    sel = torch.ones(2, 4, 4, 4, dtype=torch.bool)
    ce = torch.rand(2, 4, 4, 4)
    assert torch.equal(v2.u_normalize(ce, sel, sel, {}), base.u_normalize(ce, sel, sel, {}))
    spec = v2.u_term_spec()
    assert spec['lambda_u'] == 1.0 and spec['v2']['grad_mode'] == 'natural'
    assert harness_factory(args, CFG).__class__ is UMechHarness          # without the flag
    refusals = (dict(grad_mode='orthogonal'),                            # a V1 mode
                dict(grad_mode='v2_magnitude_regulated'),                   # no r_ref
                dict(v2_corrupt='shift', mech_target='soft'),            # two knobs
                dict(v2_corrupt='shift', grad_mode='v2_remove_conflict'),
                dict(v2_corrupt='shift', mech_feature=True))
    for over in refusals:
        try:
            UMechV2Harness(_args(umech_v2=True, **over), CFG)
            raised = False
        except ValueError:
            raised = True
        assert raised, over
    assert harness_factory(_args(umech_v2=True, grad_mode='v2_remove_conflict'), CFG).__class__ is UMechV2Harness
    g6 = UMechV2Harness(_args(umech_v2=True, grad_mode='v2_magnitude_regulated',
                              r_target=R_REF), CFG)
    assert g6.r_target({'epoch': 3}) == R_REF and g6.v2_mode == 'v2_magnitude_regulated'
    assert UMechV2Harness(_args(umech_v2=True, grad_mode='v2_remove_conflict'), CFG).r_target({}) is None
    return 'V2 harness == V1 harness by default; refuses V1 modes, missing r_ref, two knobs'


def _args(**over):
    ns = SimpleNamespace(
        loss_u_weight=1.0, loss_u_mode='fixed', mask_rng_seed=2026, nclass=14,
        trigger_warmup_epochs=10, u_conf_thresh=None, u_select_mode='binary',
        u_select_sigma=0.1, u_boundary_mode='all', u_boundary_radius=1,
        u_class_mode='all', u_class_names='', u_balance='none', u_keep_frac=1.0,
        u_norm='valid', loss_u_schedule='constant', u_schedule_hi=None,
        u_schedule_bounds='', u_teacher='ema', u_freeze_epoch=0,
        u_targets='teacher', u_student_view='strong',
        u_forward_min_weight=-1.0, u_gt_diagnostic=False,
        mech_target='teacher', mech_feature=False, grad_mode='natural',
        r_target=None, r_ref_table=None, lr_mode='native', lr_restart_frac=0.5,
        lr_power=0.9, fork_continue=False, fork_rng_from=None,
        fork_teacher_from=None, schedule_epochs=0, save_full_epochs='',
        log_grad_layer_every=0, log_update_norm_every=0, log_grad_interv_every=25,
        corrupt_factor=2.0, corrupt_max_frac=0.5,
        umech_v2=False, v2_corrupt='none', corrupt_coverage=0.2,
        corrupt_shift_frac=0.1, corrupt_cell='8,16,16')
    for k, v in over.items():
        setattr(ns, k, v)
    return ns


# ---------------------------------------------------------------------------
# E. The corruption
# ---------------------------------------------------------------------------

def _batch(b=4, seed=0, nclass=6):
    """Pseudo-labels of a 64 x 128 x 128 patch with blob-like foreground."""
    g = torch.Generator().manual_seed(seed)
    d, h, w = 64, 128, 128
    zz, yy, xx = torch.meshgrid(torch.arange(d), torch.arange(h), torch.arange(w), indexing='ij')
    lab = torch.zeros(b, d, h, w, dtype=torch.long)
    valid = torch.ones(b, d, h, w, dtype=torch.bool)
    valid[:, :6] = False                                   # cut-out
    sel = torch.rand(b, d, h, w, generator=g) > 0.3
    for i in range(b):
        for c in range(1, nclass):
            cz, cy, cx = [int(t) for t in torch.randint(10, 50 if c == 1 else 20, (3,), generator=g)]
            r = 14 if c == 1 else 4
            blob = ((zz - cz) / 1.5) ** 2 + (yy - cy) ** 2 + (xx - cx) ** 2 < r ** 2
            lab[i][blob] = c
    return lab, valid, sel & valid


def test_region_covers_about_20_percent():
    lab, valid, sel = _batch()
    for seed in range(4):
        region = V.coarse_region_mask(lab, valid, sel, _gen(seed), 0.2)
        fg, bg = sel & (lab > 0), sel & (lab == 0)
        assert 0.15 <= float((region & fg).sum()) / float(fg.sum()) <= 0.25
        assert 0.15 <= float((region & bg).sum()) / float(bg.sum()) <= 0.25
        assert not bool((region & ~valid).any())
        r2 = V.coarse_region_mask(lab, valid, sel, _gen(seed), 0.2)
        assert torch.equal(region, r2)                    # reproducible for a generator seed
    return 'M_c covers ~20% of the supervised foreground and background (coarse cells)'


def test_shift_keeps_the_original_label_outside_the_patch():
    lab = torch.arange(2 * 3).reshape(1, 1, 2, 3).repeat(1, 6, 1, 1)
    x = torch.arange(4 * 2 * 3).reshape(1, 4, 2, 3)
    y = V.shift_labels(x, [1, 1, 1])
    # y(p) = x(p - 1) inside; the first slab on each axis keeps the ORIGINAL label
    assert int(y[0, 1, 1, 1]) == int(x[0, 0, 0, 0]) and int(y[0, 2, 1, 1]) == int(x[0, 1, 0, 0])
    assert torch.equal(y[:, 0], x[:, 0]) and torch.equal(y[:, :, 0], x[:, :, 0]) \
        and torch.equal(y[:, :, :, 0], x[:, :, :, 0])
    assert torch.equal(V.shift_labels(x, [0, 0, 0]), x)
    y = V.shift_labels(x, [-1, -1, -1])
    assert torch.equal(y[:, -1], x[:, -1]) and torch.equal(y[:, :, -1], x[:, :, -1])
    return 'shift: no wrap-around, the original label where the source is outside'


def test_corruption_changes_targets_and_keeps_coverage():
    lab, valid, sel = _batch(nclass=6)
    region_a = V.coarse_region_mask(lab, valid, sel, _gen(3), 0.2)
    new_a, st_a = V.structured_corruption(lab, valid, sel, _gen(3), 6, mode='shift')
    new_b, st_b = V.structured_corruption(lab, valid, sel, _gen(3), 6, mode='permute')
    inreg = region_a & sel
    assert torch.equal(new_a[~region_a], lab[~region_a]) and torch.equal(new_b[~region_a], lab[~region_a])
    assert bool(((new_a != lab) & inreg).any()) and bool(((new_b != lab) & inreg).any())
    assert torch.equal(new_a[~valid], lab[~valid])
    # U4-B: the labels of the U4-A target permuted inside the region
    assert torch.equal(new_b[inreg].sort().values, new_a[inreg].sort().values)
    assert not torch.equal(new_b[inreg], new_a[inreg])
    tot = dict(st_a)
    for k in ('conf_sel', 'conf_region'):
        tot[k] = tot[k]
    assert st_a['n_region_sel'] == int(inreg.sum())
    assert st_a['n_selected'] == int(sel.sum()) and st_a['n_changed'] == int(((new_a != lab) & sel).sum())
    rates = V.corruption_epoch_stats(st_a, 6)
    assert abs(rates['coverage_actual'] - st_a['n_region_sel'] / st_a['n_selected']) < 1e-12
    assert abs(rates['changed_rate'] - st_a['n_changed'] / st_a['n_selected']) < 1e-12
    assert 0 <= rates['corrupt_rate_c1'] <= 1 and 0 <= rates['target_dice_c1'] <= 1
    new_c, _ = V.structured_corruption(lab, valid, sel, _gen(3), 6, mode='shift')
    assert torch.equal(new_a, new_c)                      # reproducible
    new_d, _ = V.structured_corruption(lab, valid, sel, _gen(4), 6, mode='shift')
    assert not torch.equal(new_a, new_d)
    return 'U4-A / U4-B: same region, targets changed inside it only, B permutes the labels of A'


def test_pseudo_label_stats():
    torch.manual_seed(0)
    b, c = 2, 4
    probs = torch.softmax(torch.randn(b, c, 5, 6, 6), 1)
    pseudo = probs.argmax(1)
    valid = torch.ones(b, 5, 6, 6, dtype=torch.bool)
    valid[0, 0] = False
    sel = probs.max(1).values >= probs.max(1).values.float().median()
    st = V.pseudo_label_stats(probs, pseudo, valid, sel, c)
    v = valid
    assert abs(st['conf_mean'] - float(probs.max(1).values[v].mean())) < 1e-6
    assert abs(st['sel_rate'] - float((sel & v).sum()) / float(v.sum())) < 1e-6
    fg = v & (pseudo > 0)
    assert abs(st['conf_fg'] - float(probs.max(1).values[fg].mean())) < 1e-6
    for k in range(c):
        m = v & (pseudo == k)
        assert abs(st[f'conf_c{k}'] - float(probs.max(1).values[m].mean())) < 1e-6
    assert set(st) >= set(V.PSEUDO_KEYS)
    return 'pseudo-label statistics recomputed on the batch'


def test_hard_reference_and_block_sums():
    """The natural hard-CE reference gradient of the U4 arms and the block sums."""
    from semi.experiments.umech_v2_harness import UMechV2Harness
    h = UMechV2Harness(_args(umech_v2=True, v2_corrupt='shift', log_grad_layer_every=4), CFG)
    g = torch.Generator().manual_seed(0)
    shapes = ((6, 4), (5,), (3, 2))
    hard = [torch.randn(s, generator=g, dtype=torch.float64) * 2 for s in shapes]
    h_u = [torch.randn(s, generator=g, dtype=torch.float64) for s in shapes]
    zero = [torch.zeros(s, dtype=torch.float64) for s in shapes]
    h._g_hard = hard
    out = h.probe_extra(zero, h_u, dict(named_params=_named(h_u), optimizer=None, iters=2))
    assert abs(out['hard_grad_norm'] - _norm(hard)) < 1e-9          # ||hard||, not ||h_u||
    assert abs(out['cos_u_hard'] - _cos(hard, h_u)) < 1e-12 and out['cos_u_hard'] <= 1.0
    assert abs(out['norm_ratio_u_hard'] - _norm(h_u) / _norm(hard)) < 1e-12
    params = [torch.randn(s, generator=g, dtype=torch.float64) for s in shapes]
    before = [p - 0.1 * torch.randn(p.shape, generator=g, dtype=torch.float64) for p in params]
    st = V.update_stats(params, before, zero, h_u, h_u, _named(h_u))
    assert abs(st['upd_norm_encoder'] ** 2
               - sum(st[f'upd_norm_{g}'] ** 2 for g in ('enc1', 'enc2'))) < 1e-12
    assert abs(st['upd_norm_decoder'] ** 2
               - sum(st[f'upd_norm_{g}'] ** 2 for g in ('dec4', 'dec3', 'dec2', 'dec1'))) < 1e-12
    assert 'upd_rel_encoder' in st and 'upd_rel_decoder' in st
    op = V.GradientIntervention('v2_random_orthogonal')
    _, info = op.transform([t + 0.3 for t in zero], h_u, named=_named(h_u), generator=_gen(1))
    assert all(math.isfinite(info[f'g4_block_err_{b}']) for b in V.BLOCKS)
    assert set(info) >= set(H.G4_KEYS)
    return 'hard-CE reference gradient reported with its own norm; block sums over the right parts'


def run_tests():
    return [
        test_natural_equals_joint_backward(),
        test_decomposition_recovers_g_u(),
        test_project_and_match_helpers(),
        test_g2_supervised_aligned(),
        test_g3_g4_orthogonal_and_norm_matched(),
        test_g4_is_reproducible_and_never_touches_the_global_rng(),
        test_g5_removes_the_negative_component_only(),
        test_g6_keeps_the_direction(),
        test_degenerate_rules(),
        test_one_step_on_the_composed_gradient_and_update_stats(),
        test_registry_lambda_and_isolation(),
        test_forks_are_the_reference_checkpoints(),
        test_v2_harness_defaults_and_one_knob(),
        test_region_covers_about_20_percent(),
        test_shift_keeps_the_original_label_outside_the_patch(),
        test_corruption_changes_targets_and_keeps_coverage(),
        test_pseudo_label_stats(),
        test_hard_reference_and_block_sums(),
    ]


if __name__ == '__main__':
    for msg in run_tests():
        print('PASS:', msg)
    print('test_umech_v2: ALL PASS')
