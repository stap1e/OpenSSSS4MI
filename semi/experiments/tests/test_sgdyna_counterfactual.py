# Tests of the offline diagnostics of Research Task SGDyna: the exact split
# gradients of 4-crop batches (sgdyna/offline_common.py) and the counterfactual
# supervision decomposition (sgdyna/counterfactual_supervision.py).
# CPU only, double precision, no dataset mounted.
#
#   Test 2  g_full = g_selected + g_missing, g_pseudo = g_selected + g_error,
#           g_full = g_A + g_B + g_C + g_D, g_pseudo = g_A + g_B(PL); the loop's
#           own U gradient equals the masked pseudo CE; the training loss is
#           (CE + Dice) / 2
import math
import sys

import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, __file__.rsplit('/semi/', 1)[0])

from semi.experiments import umech_v2_probe as P  # noqa: E402
from semi.experiments.sgdyna import counterfactual_supervision as A  # noqa: E402
from semi.experiments.sgdyna import offline_common as O  # noqa: E402

NCLASS = 4


class Net(nn.Module):
    def __init__(self, dropout):
        super().__init__()
        self.enc = nn.Sequential(nn.Conv3d(1, 4, 3, padding=1), nn.InstanceNorm3d(4), nn.LeakyReLU(0.1))
        self.drop = nn.Dropout3d(0.4) if dropout else nn.Identity()
        self.out = nn.Conv3d(4, NCLASS, 1)

    def forward(self, x):
        return self.out(self.drop(self.enc(x)))


def _flat(g):
    return torch.cat([t.reshape(-1) for t in g if t is not None])


def _close(a, b):
    # the reference Dice casts the softmax to float32 (as in training): exact
    # up to that rounding (measured: 4e-8 of the norm on a double network)
    return torch.allclose(a, b, rtol=1e-4, atol=1e-9)


def _net(seed, dropout):
    torch.manual_seed(seed)
    return Net(dropout).double()


def _batches(bs, seed, with_ignore=True):
    g = torch.Generator().manual_seed(seed)
    img_s = torch.randn(bs, 1, 8, 8, 8, generator=g, dtype=torch.float64)
    img_w = img_s * 0.9 + 0.1
    gt = torch.randint(0, NCLASS, (bs, 8, 8, 8), generator=g)
    ign = torch.zeros(bs, 8, 8, 8, dtype=torch.long)
    if with_ignore:
        ign[:, :, :2] = 255                      # padding: ignored by every loss
        gt[:, :, :2] = 255
    return img_w, img_s, ign, gt


def test_split_gradients_are_exact():
    den = 'retained_mean'
    for seed in range(3):
        model = _net(seed, dropout=False)
        params = list(model.parameters())
        img_w, img_s, ign, gt = _batches(4, seed)
        lb = dict(img=img_s, mask=gt)
        want = torch.autograd.grad(P.sup_loss(model(img_s), gt, den), params)
        have = O.split_sup_grad(model, lb, params, NCLASS, seed=11)
        assert _close(_flat(want), _flat(have)), 'supervised 4-crop gradient'
        ema = _net(seed + 50, dropout=False).eval()
        tau = 0.3
        ub = dict(img_w=img_w, img_s=img_s, ignore=ign)
        want_u = torch.autograd.grad(P.u_loss(model, ema, ub, tau)[0], params)
        have_u, st = O.split_u_grad(model, ema, ub, params, tau, seed=12)
        assert _close(_flat(want_u), _flat(have_u)), 'U 4-crop gradient'
        assert st['n_selected'] > 0
    # with dropout: each half keeps its own mask, and the split is the gradient of
    # the virtual joint forward made of the two half forwards
    model = _net(7, dropout=True)
    params = list(model.parameters())
    img_w, img_s, ign, gt = _batches(4, 3)
    lb = dict(img=img_s, mask=gt)
    model.train()
    for nparts in (2, 4):                      # two halves, and one crop per slice (the default)
        h = 4 // nparts
        preds = []
        for j in range(nparts):
            torch.manual_seed(21 * 100 + j)
            preds.append(model(img_s[h * j:h * (j + 1)]))
        pred = torch.cat(preds)
        want = torch.autograd.grad(P.sup_loss(pred, gt, 'retained_mean'), params)
        have = O.split_sup_grad(model, lb, params, NCLASS, seed=21, parts=nparts)
        assert _close(_flat(want), _flat(have)), f'supervised split with dropout masks ({nparts} parts)'
    return ('a 4-crop batch computed on two 2-crop halves has EXACTLY the gradient of the whole '
            'batch (CE, Dice, FixMatch U loss), with and without dropout')


def test_counterfactual_decomposition():
    tau = 0.3
    for seed in range(3):
        model, ema = _net(seed, dropout=True), _net(seed + 30, dropout=False).eval()
        params = list(model.parameters())
        img_w, img_s, ign, gt = _batches(2, seed)
        gen = torch.Generator().manual_seed(seed)
        ub = dict(img_w=img_w, img_s=img_s, ignore=ign, gt=gt)
        g, vs, _ = A.batch_counterfactual(model, ema, ub, params, NCLASS, tau, 2000 + seed, gen,
                                          'retained_mean')
        m = A.gradient_metrics(g)
        for key in ('err_full_regions', 'err_full_split', 'err_pseudo_split', 'err_full_minus_pseudo',
                    'err_fixmatch_vs_pseudo', 'err_ce_dice'):
            assert m[key] < 1e-9, (key, m[key])
        # independent: the full GT CE gradient from a fresh forward with the same mask
        model.train()
        preds = []                               # the same per-slice dropout seeds as the decomposition
        for j in range(2):
            torch.manual_seed((2000 + seed) * 100 + j)
            preds.append(model(img_s[j:j + 1]))
        pred = torch.cat(preds)
        vox = (ign != 255) & (gt != 255)
        loss = (F.cross_entropy(pred, gt.clamp(0, NCLASS - 1), reduction='none') * vox).sum() / vox.sum()
        want = torch.autograd.grad(loss, params)
        assert torch.allclose(_flat(want), _flat(g['full']), atol=1e-10)
        # the regions partition the voxels and g_pseudo = g_A + g_B(PL)
        assert vs['n_A'] + vs['n_B'] + vs['n_C'] + vs['n_D'] == vs['n_vox']
        assert torch.allclose(_flat(O.gadd(g['A'], g['B_pl'])), _flat(g['pseudo']), atol=1e-10)
        assert vs['n_A'] + vs['n_B'] == vs['n_selected']
        # A6 keeps the per-class counts of the confidence gate
        with torch.no_grad():
            probs = ema(img_w).float().softmax(1)        # as inside: float probabilities
        conf, pseudo = probs.max(1)
        sel = (conf >= tau) & (ign != 255)
        rand = A.random_class_matched_mask(gt, vox, sel, NCLASS, torch.Generator().manual_seed(1))
        for c in range(NCLASS):
            assert int((rand & (gt == c)).sum()) == int((sel & vox & (gt == c)).sum())
        assert not (rand & ~vox).any()
        assert 0.0 <= vs['voxel_coverage'] <= 1.0 and 0.0 <= vs['residual_coverage'] <= 1.0
        # the conflict-origin decomposition adds up
        g_ref = [torch.randn_like(p) for p in params]
        co = A.conflict_origin(g, g_ref)
        assert co['identity'] < 1e-9
        # slices (one crop each, whole-batch denominators) = the whole batch, without dropout
        plain, ema2 = _net(seed, dropout=False), _net(seed + 30, dropout=False).eval()
        whole, vs1, _ = A.batch_counterfactual(plain, ema2, ub, list(plain.parameters()), NCLASS, tau, 3000 + seed,
                                              torch.Generator().manual_seed(5), 'retained_mean', parts=1)
        split, vs2, _ = A.batch_counterfactual(plain, ema2, ub, list(plain.parameters()), NCLASS, tau, 3000 + seed,
                                               torch.Generator().manual_seed(5), 'retained_mean', parts=2)
        for key in whole:
            assert _close(_flat(whole[key]), _flat(split[key])), key
        assert vs2['n_selected'] > 0
        for key in vs1:                          # voxel statistics agree (float rounding only)
            a, b = vs1[key], vs2[key]
            nan = (isinstance(a, float) and a != a and b != b)
            assert (a == b) or nan or abs(a - b) <= 1e-6 * max(abs(a), 1e-12), (key, a, b)
    return ('counterfactual decomposition: g_full = g_sel + g_missing = sum of regions, g_pseudo = '
            'g_sel + g_error = g_A + g_B(PL); the loop gradient equals the masked pseudo CE')


def test_gradient_set_and_subspace():
    g = torch.Generator().manual_seed(0)
    base = [[torch.randn(16, 8, generator=g, dtype=torch.float64), torch.randn(8, generator=g, dtype=torch.float64)]
            for _ in range(32)]
    gs = O.GradientSet(base)
    x = gs.X.double()
    assert torch.allclose(gs.gram(), x @ x.T, atol=1e-4)
    ev, tr = gs.spectrum(centered=True)
    xc = x - x.mean(0)
    want = torch.linalg.eigvalsh(xc @ xc.T / 31).flip(0).clamp_min(0)
    assert torch.allclose(torch.tensor(ev, dtype=torch.float64), want, atol=1e-4) \
        and abs(tr - float(want.sum())) < 1e-3        # float32 storage, float64 algebra
    assert 15 < O.eff_rank(ev) < 31.5 and abs(O.eff_rank(ev) - O.eff_rank(want.tolist())) < 1e-3
    b, _, rank = O.subspace_basis(gs, 1e-8)
    assert rank == 32 and torch.allclose(b.double() @ b.double().T, torch.eye(32).double(), atol=1e-4)
    res = O.novelty(b, gs)
    assert max(res) < 1e-6 * float(gs.norms().pow(2).min())   # members lie in their own span
    # a vector with a known component outside the span
    other = [[torch.randn(16, 8, generator=g, dtype=torch.float64), torch.randn(8, generator=g, dtype=torch.float64)]
             for _ in range(4)]
    res_o = O.novelty(b, O.GradientSet(other))
    assert all(r > 0 for r in res_o)
    # a low-rank set: effective rank and coherence
    low = [[2.0 * base[0][0], base[0][1]] for _ in range(8)]            # all identical
    ev_l, _ = O.GradientSet(low).spectrum(centered=True)
    assert O.eff_rank(ev_l) < 1e-6 and O.coherence([_flat(v) for v in low]) == 1.0
    mixed = [[torch.randn(6, 4, generator=g, dtype=torch.float64), base[0][1]] for _ in range(8)]
    assert 0.0 < O.coherence([_flat(v) for v in mixed]) < 1.0
    return ('GradientSet: Gram matrix, spectrum, orthonormal basis, explicit novelty residuals, '
            'effective rank and coherence behave as defined')


def run_tests():
    return [test_split_gradients_are_exact(), test_counterfactual_decomposition(),
            test_gradient_set_and_subspace()]


if __name__ == '__main__':
    for msg in run_tests():
        print('PASS:', msg)
    print('test_sgdyna_counterfactual: ALL PASS')
