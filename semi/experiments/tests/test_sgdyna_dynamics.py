# Tests of Research Task SGDyna, Experiment D (sgdyna/stochastic_interventions.py,
# sgdyna/group_stream.py, sgdyna_harness.py and the two train_core hooks).
# CPU only, no dataset mounted.
#
#   Test 1  original behaviour: with the intervention off, and for D0, the
#           gradient in p.grad is the original FixMatch gradient (the joint
#           backward); the candidate path reproduces the loop's own U loss;
#           D1-D3 leave g_s + the composed U gradient; auxiliary forwards
#           change no parameter, buffer, optimizer state or RNG state
#   Test 3  noise moments: E[noise] = 0 for D2 / D3, per-module energy T_b,
#           D3's empirical covariance = (K-1)/K Sigma_hat = D0's, D2 is isotropic
import math
import os
import sys
import tempfile
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, __file__.rsplit('/semi/', 1)[0])

from semi.experiments.common import u_mech as M  # noqa: E402
from semi.experiments.common.logging_io import RunArtifacts  # noqa: E402
from semi.experiments.common.train_core import ResearchHarness  # noqa: E402
from semi.experiments.sgdyna import stochastic_interventions as SI  # noqa: E402
from semi.experiments.sgdyna.group_stream import GroupBatchSampler  # noqa: E402
from semi.experiments.sgdyna_harness import SGDynaHarness  # noqa: E402

SHAPES = ((8, 3), (5,), (6,), (4, 2), (7,))
NAMES = ('encoder.conv1.weight', 'encoder.center.weight', 'decoder.up_concat1.weight',
         'classifier.weight', 'other.weight')
CFG = {'nclass': 4, 'conf_thresh': 0.15, 'dataset': 'flare22', 'epochs': 75, 'lr': 0.1,
       'batch_size': 2, 'crop_size': [8, 8, 8]}
ITERS = 17500                                  # first step of the epoch-35 branch


def _flat(ls):
    return torch.cat([t.reshape(-1).double() for t in ls if t is not None])


def _named():
    return [(n, torch.empty(s)) for n, s in zip(NAMES, SHAPES)]


def _group(seed=0, k=4):
    g = torch.Generator().manual_seed(seed)
    return [[torch.randn(s, generator=g, dtype=torch.float64) for s in SHAPES] for _ in range(k)]


# ---------------------------------------------------------------------------
# Test 3: noise moments
# ---------------------------------------------------------------------------

def test_noise_moments():
    named, grads = _named(), _group()
    k = len(grads)
    g_bar = SI.mean_gradient(grads)
    centered = SI.centered_gradients(grads, g_bar)
    idx, cnt = SI.block_index(named)
    assert [b for b in idx if idx[b]] == ['encoder', 'bottleneck', 'decoder', 'head', 'other']
    assert cnt['encoder'] == 24 and cnt['head'] == 8
    a = torch.stack([_flat(c) for c in centered]).T            # D x K
    sigma = a @ a.T / (k - 1)                                  # Sigma_hat
    target = SI.noise_targets(named, centered)
    cols = []                                     # module of every coordinate
    for nm, t in named:
        cols += [SI.block_of(nm)] * t.numel()
    for b in SI.ALL_BLOCKS:
        sl = [i for i, c in enumerate(cols) if c == b]
        assert abs(target[b] - float(sigma[sl][:, sl].diagonal().sum()) * (k - 1) / k) < 1e-9, b
    assert abs(sum(target.values()) - float(sigma.diagonal().sum()) * (k - 1) / k) < 1e-9

    n = 20000
    gen = torch.Generator().manual_seed(5)

    def moments(sampler):
        s, m = torch.zeros_like(sigma), torch.zeros_like(_flat(g_bar))
        for _ in range(n):
            x = _flat(sampler())
            s += torch.outer(x, x)
            m += x
        return s / n, m / n

    var = torch.tensor([target[SI.block_of(nm)] / cnt[SI.block_of(nm)]
                        for nm, t in named for _ in range(t.numel())]).double()
    # D2: block-isotropic
    s2, m2 = moments(lambda: SI.sample_blockwise_isotropic_noise(named, centered, gen))
    assert torch.allclose(s2.diagonal(), var, rtol=0.04, atol=1e-14)
    off = s2 - torch.diag(s2.diagonal())
    assert float(off.abs().max()) < 0.6 * float(var.mean()), 'D2 must be isotropic inside a block'
    assert float((m2.abs() / (var.sqrt() / math.sqrt(n))).max()) < 6, 'E[noise D2] = 0'
    # D3: structured low-rank
    s3, m3 = moments(lambda: SI.sample_structured_covariance_noise(centered, gen))
    want = sigma * (k - 1) / k
    err3 = float((s3 - want).norm() / want.norm())
    assert err3 < 0.06, err3
    assert float((m3.abs() / (var.sqrt() / math.sqrt(n))).max()) < 6, 'E[noise D3] = 0'
    # D0: a uniformly drawn member of the group has the same first two moments
    g0 = torch.Generator().manual_seed(7)
    fb = _flat(g_bar)
    # the COVARIANCE of a uniformly drawn member: its deviation from the group mean
    s0, m0 = moments(lambda: _flat(grads[int(torch.randint(k, (1,), generator=g0))]) - fb)
    err0 = float((s0 - want).norm() / want.norm())
    assert err0 < 0.06, err0
    assert float(m0.norm()) < 5 * math.sqrt(float((want.diagonal().sum()) / n))
    # the structured noise lies in the span of the group's centered gradients
    x = _flat(SI.sample_structured_covariance_noise(centered, gen))
    proj = a @ torch.linalg.lstsq(a, x.unsqueeze(1)).solution
    assert float((x - proj.squeeze(1)).norm()) < 1e-5 * float(x.norm())   # float32 noise
    # mean per-module energy of D2 and D3 samples is T_b
    e2 = {b: 0.0 for b in SI.ALL_BLOCKS}
    e3 = {b: 0.0 for b in SI.ALL_BLOCKS}
    for _ in range(2000):
        for b, v in SI.block_sq(named, SI.sample_blockwise_isotropic_noise(named, centered, gen)).items():
            e2[b] += v / 2000
        for b, v in SI.block_sq(named, SI.sample_structured_covariance_noise(centered, gen)).items():
            e3[b] += v / 2000
    for b in SI.ALL_BLOCKS:
        assert abs(e2[b] - target[b]) < 0.08 * target[b], (b, 'D2')
        assert abs(e3[b] - target[b]) < 0.08 * target[b], (b, 'D3')
    st, gbar, cent = SI.group_stats(grads, named)
    assert 0.0 <= st['coherence_u'] <= 1.0 and len(SI.pairwise_cosines(grads)) == 6
    assert torch.equal(_flat(gbar), _flat(g_bar))
    # degenerate rule: a non-finite member sends every mode back to the anchor
    bad = [[t.clone() for t in g] for g in grads]
    bad[1][0][0, 0] = float('nan')
    for mode in SI.MODES:
        g, info = SI.compose_group(mode, bad, named, anchor=2)
        assert info['fallback'] == 'nonfinite' and torch.equal(_flat(g), _flat(grads[2]))
    return ('D2 / D3 noise: zero mean, per-module energy T_b; D3 covariance = (K-1)/K Sigma_hat '
            '= the covariance of a uniformly drawn group member (D0)')


# ---------------------------------------------------------------------------
# Test 1: original behaviour
# ---------------------------------------------------------------------------

class TinyNet(nn.Module):
    """The four modules of the task sheet and one dropout layer, like unet_3D_wtcls."""

    def __init__(self, nclass=4):
        super().__init__()
        self.encoder = nn.Module()
        self.encoder.conv1 = nn.Conv3d(1, 4, 3, padding=1)
        self.encoder.dropout = nn.Dropout3d(0.3)
        self.encoder.center = nn.Conv3d(4, 4, 1)
        self.decoder = nn.Module()
        self.decoder.up_concat1 = nn.Conv3d(4, 4, 3, padding=1)
        self.classifier = nn.Conv3d(4, nclass, 1)

    def forward(self, x):
        return self.classifier(self.decoder.up_concat1(self.encoder.center(self.encoder.dropout(
            self.encoder.conv1(x)))))


def _args(mode, group=4, **over):
    ns = SimpleNamespace(
        loss_u_weight=1.0, loss_u_mode='fixed', mask_rng_seed=2026,
        trigger_warmup_epochs=10, u_conf_thresh=None, u_select_mode='binary',
        u_select_sigma=0.1, u_boundary_mode='all', u_boundary_radius=1,
        u_class_mode='all', u_class_names='', u_balance='none', u_keep_frac=1.0,
        u_norm='valid', loss_u_schedule='constant', u_schedule_hi=None,
        u_schedule_bounds='', u_teacher='ema', u_freeze_epoch=0,
        u_targets='teacher', u_student_view='strong',
        u_forward_min_weight=-1.0, u_gt_diagnostic=False,
        mech_target='teacher', mech_feature=False, grad_mode='natural',
        r_target=None, r_ref_table=None, lr_mode='native', lr_restart_frac=0.5,
        lr_power=0.9, fork_continue=True, init_checkpoint='fork_ep34.pth', fork_rng_from=None,
        fork_teacher_from=None, schedule_epochs=0, save_full_epochs='',
        log_grad_layer_every=0, log_update_norm_every=0, log_grad_interv_every=25,
        corrupt_factor=2.0, corrupt_max_frac=0.5,
        umech_v2=True, v2_corrupt='none', corrupt_coverage=0.2,
        corrupt_shift_frac=0.1, corrupt_cell='8,16,16',
        sgdyna_mode=mode, sgdyna_group=group, sgdyna_log_every=5)
    for k, v in over.items():
        setattr(ns, k, v)
    return ns


def _batches(k=4, bs=2, seed=0, nclass=4):
    g = torch.Generator().manual_seed(seed)
    lab = (torch.randn(k * bs, 1, 8, 8, 8, generator=g).double(),
           torch.randint(0, nclass, (k * bs, 8, 8, 8), generator=g))
    ign = torch.zeros(k * bs, 8, 8, 8, dtype=torch.long)
    ign[:, :2] = 255
    unl = (torch.randn(k * bs, 1, 8, 8, 8, generator=g).double(),
           torch.randn(k * bs, 1, 8, 8, 8, generator=g).double(), ign)
    return lab, unl


def _l_loss(h, model, lab):
    return F.cross_entropy(model(lab[0]), lab[1])


def _u_loss_loop(h, model, ema, unl, ctx):
    """The U loss exactly as train_core.run_training forms it for one batch."""
    img_w, img_s, ignore = unl[:3]
    with torch.no_grad():
        conf_u_w, mask_u_w = h.u_pseudo_labels(h.u_teacher_forward(ema, img_w, ctx), ctx)
    valid_u = ignore != 255
    selected_u = (conf_u_w >= CFG['conf_thresh']) & valid_u
    selected_u = h.u_select(selected_u, conf_u_w, mask_u_w, valid_u, ctx)
    pred = model(h.u_student_view(img_w, img_s, ctx))
    loss_u_map = F.cross_entropy(pred, h.u_targets(mask_u_w, ctx), reduction='none')
    return h.u_normalize(loss_u_map, selected_u, valid_u, ctx)


def _setup(mode, iters, seed=0, log_every=5, **over):
    """Everything one loop step needs, before any forward pass."""
    torch.manual_seed(100 + seed)
    model = TinyNet().double()
    ema = TinyNet().double().eval()
    with torch.no_grad():
        for p in ema.parameters():
            p.add_(0.05)
    args = _args(mode, log_u_diag_every=0, **over)
    args.sgdyna_log_every = log_every
    h = SGDynaHarness(args, CFG)
    h._ema = ema
    named = list(model.named_parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=0.001)
    lab, unl = _batches(h.K, seed=seed)
    ctx = dict(epoch=35, iter_num=iters, iters=iters, named_params=named, model=model,
               optimizer=opt, artifacts=None, args=args, cfg=CFG, nclass=4)
    lab, unl = h.split_group(lab, unl, iters)
    return h, model, ema, named, opt, lab, unl, ctx


FORWARD_SEED = 9000


def _hook_step(mode, iters, **kw):
    h, model, ema, named, opt, lab, unl, ctx = _setup(mode, iters, **kw)
    torch.manual_seed(FORWARD_SEED)                 # the anchor's dropout realizations
    loss_l, loss_u = _l_loss(h, model, lab), _u_loss_loop(h, model, ema, unl, ctx)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    ema_before = {k: v.clone() for k, v in ema.state_dict().items()}
    rng_before = torch.get_rng_state().clone()
    split, info = h.backward_override(loss_l, loss_u, ctx, probe=True)
    grad = [None if p.grad is None else p.grad.detach().clone() for p in model.parameters()]
    return dict(h=h, model=model, ema=ema, named=named, opt=opt, lab=lab, ctx=ctx, group=h._group,
                anchor=h._anchor, split=split, info=info, grad=grad, before=before,
                ema_before=ema_before, rng_before=rng_before)


def test_original_behaviour_and_isolation():
    assert ResearchHarness().split_group(None, None, 0) is None
    assert ResearchHarness().backward_override(None, None, {}, probe=True) is None
    # refusals
    for over in (dict(lr_mode='const'), dict(loss_u_weight=0.5), dict(sgdyna_group=1),
                 dict(fork_continue=False), dict(init_checkpoint=None),
                 dict(grad_mode='v2_remove_conflict'),
                 dict(v2_corrupt='shift'), dict(mech_feature=True), dict(mech_target='soft')):
        try:
            SGDynaHarness(_args('D1', **over), CFG)
            raised = False
        except ValueError:
            raised = True
        assert raised, over

    # -- the original gradient: the loop's joint backward on the same anchor --
    h, model, ema, named, opt, lab, unl, ctx = _setup('D0', ITERS + 1)      # not a diag step
    torch.manual_seed(FORWARD_SEED)
    (loss_l, loss_u) = _l_loss(h, model, lab), _u_loss_loop(h, model, ema, unl, ctx)
    opt.zero_grad(set_to_none=True)
    (loss_l + loss_u).backward()
    joint = [p.grad.detach().clone() for p in model.parameters()]
    d0 = _hook_step('D0', ITERS + 1)
    assert torch.allclose(_flat(d0['grad']), _flat(joint), atol=1e-12)
    assert d0['h']._cnt['n_candidates'] == 0 and d0['info']['fallback'] == ''
    # D0 at a diagnostics step collects the group and still takes the same gradient
    d0d = _hook_step('D0', ITERS + 5)                                      # diag step (log_every 5)
    assert d0d['h']._cnt['n_candidates'] == 3 and torch.allclose(_flat(d0d['grad']), _flat(joint))
    from semi.experiments.train_u_mech import GLOBAL_KEYS
    assert set(d0d['info']) >= set(GLOBAL_KEYS) and d0d['split'] is not None

    # -- independent pieces on the same anchor --
    h, model, ema, named, opt, lab, unl, ctx = _setup('D1', ITERS + 5)
    torch.manual_seed(FORWARD_SEED)
    loss_l = _l_loss(h, model, lab)
    g_s = torch.autograd.grad(loss_l, [p for _, p in named], retain_graph=True)
    loss_u = _u_loss_loop(h, model, ema, unl, ctx)
    g_a = torch.autograd.grad(loss_u, [p for _, p in named])
    group = h._group
    cand, anchor = [], h._anchor
    for k in range(h.K):
        if k == anchor:
            cand.append(None)
            continue
        torch.manual_seed(h._seed(ITERS + 5, SI.SALT_CANDIDATE, k))
        # the loop's own U expression against candidate_loss, same dropout mask
        l_loop = _u_loss_loop(h, model, ema, (group[k]['img_w'], group[k]['img_s'],
                                              group[k]['ignore']), ctx)
        torch.manual_seed(h._seed(ITERS + 5, SI.SALT_CANDIDATE, k))
        l_cand, _ = h.candidate_loss(model, ema, group[k])
        assert torch.allclose(l_loop, l_cand, atol=1e-12)
        torch.manual_seed(h._seed(ITERS + 5, SI.SALT_CANDIDATE, k))
        cand.append(torch.autograd.grad(_u_loss_loop(
            h, model, ema, (group[k]['img_w'], group[k]['img_s'], group[k]['ignore']), ctx),
            [p for _, p in named]))
    grads = cand
    grads[anchor] = g_a
    g_bar, centered = SI.mean_gradient(grads), None
    centered = SI.centered_gradients(grads, g_bar)
    for mode in SI.MODES:
        r = _hook_step(mode, ITERS + 5)
        assert r['anchor'] == anchor
        assert r['h']._cnt['n_candidates'] == 3 and r['h']._cnt['n_bwd'] == 3
        total_grad = r['grad']
        gen = torch.Generator().manual_seed(h._seed(ITERS + 5, SI.SALT_NOISE))
        want, info = SI.compose_group(mode, grads, named, gen, anchor)
        total = [None if (a is None and b is None) else a + b for a, b in zip(g_s, want)]
        assert torch.allclose(_flat(total_grad), _flat(total), atol=1e-10), mode
        if mode == 'D0':
            assert torch.allclose(_flat(total_grad), _flat(joint), atol=1e-12)
        # isolation: parameters, buffers, EMA, optimizer state and RNG untouched
        for k, v in r['model'].state_dict().items():
            assert torch.equal(v, r['before'][k]), (mode, k)
        for k, v in r['ema'].state_dict().items():
            assert torch.equal(v, r['ema_before'][k]), (mode, k)
        assert len(r['opt'].state) == 0 and torch.equal(torch.get_rng_state(), r['rng_before'])
        # what a natural run draws next is what this run draws next
        nxt = model(torch.ones(1, 1, 8, 8, 8, dtype=torch.float64))
        opt.zero_grad(set_to_none=True)
        torch.manual_seed(FORWARD_SEED)
        _l_loss(h, model, lab), _u_loss_loop(h, model, ema, unl, ctx)
        ref_next = model(torch.ones(1, 1, 8, 8, 8, dtype=torch.float64))
        assert torch.equal(nxt, ref_next), mode
    # the hook never steps: the loop's optimizer.step() is the only update
    r = _hook_step('D3', ITERS + 5)
    assert all(float(v) == 0.0 for s in r['opt'].state.values() for v in [s['step']])
    assert r['info']['intervened'] == 1.0 and math.isfinite(r['info']['lambda_eff'])

    # -- the run artifacts carry the group statistics ----------------------
    with tempfile.TemporaryDirectory() as tmp:
        h, model, ema, named, opt, lab, unl, ctx = _setup('D2', ITERS + 5)
        art = RunArtifacts(tmp, 't')
        ctx['artifacts'] = art
        torch.manual_seed(FORWARD_SEED)
        h.backward_override(_l_loss(h, model, lab), _u_loss_loop(h, model, ema, unl, ctx), ctx)
        h._steps = 1
        h.on_epoch_end(35, None, art)
        for name in ('sgdyna_grad.csv', 'sgdyna_grad_epoch.csv'):
            with open(os.path.join(tmp, name)) as fh:
                lines = fh.read().strip().split('\n')
            assert len(lines) == 2 and all(x != '' for x in lines[1].split(',')), name
        with open(os.path.join(tmp, 'sgdyna_grad_epoch.csv')) as fh:
            head = fh.readline().strip().split(',')
            row = dict(zip(head, fh.readline().strip().split(',')))
        assert int(row['n_steps']) == 1 and int(row['n_candidates']) == 3
        assert int(row['u_samples_forwarded']) == 8 and int(row['u_samples_loaded']) == 8
        assert int(row['u_grads_used']) == 4 and int(row['n_optimizer_steps']) == 1
    return ('D0 (with and without the collected group) = the original joint gradient; the candidate '
            'path is the loop\'s U loss; D1-D3 leave g_s + the composed U gradient; auxiliary '
            'forwards change no parameter, buffer, optimizer state or RNG state')


def test_group_stream():
    class Inner:
        def __init__(self, n=20):
            self.n = n

        def __len__(self):
            return self.n

        def __iter__(self):
            for i in range(self.n):
                yield [i * 2, i * 2 + 1]

    gs = GroupBatchSampler(Inner(20), 4)
    assert len(gs) == 20                               # as many steps as inner batches
    out = list(gs)
    assert len(out) == 20 and all(len(x) == 8 for x in out)
    assert out[0] == [0, 1, 2, 3, 4, 5, 6, 7]
    assert out[4] == list(range(32, 40))
    assert out[5] == list(range(8))                  # a new pass over the inner stream
    assert out[19] == list(range(32, 40))             # 19 x 4 = 76 batches in: 16th of the 4th pass
    assert sum(len(x) for x in out) == 4 * 20 * 2      # K passes over the pool per epoch
    small = list(GroupBatchSampler(Inner(3), 4))      # fewer inner batches than K x steps
    assert [len(x) for x in small] == [8, 8, 8]
    assert small[0] == [0, 1, 2, 3, 4, 5, 0, 1]        # batches 0,1,2 then a new pass
    assert gs.n == 20                                  # recorder API of the inner sampler
    return 'group stream: K consecutive reference batches per step, len(inner) steps per epoch'


def run_tests():
    return [test_noise_moments(), test_original_behaviour_and_isolation(), test_group_stream()]


if __name__ == '__main__':
    for msg in run_tests():
        print('PASS:', msg)
    print('test_sgdyna_dynamics: ALL PASS')
