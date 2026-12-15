# Research Task SGDyna, Experiment B: real unlabeled gradient diversity at a
# FIXED training state, and Experiment E (fixed model): the same statistics for
# three input pools.
#
# Per checkpoint, from the real training pools and with the training losses
# (lambda_u = 1.0), 32 + 32 + 32 batches of 4 crops:
#   S_ref   supervised reference gradients (labelled cases)
#   S_held  supervised held-out gradients (other draws of the same cases)
#   U       real unlabelled gradients
#   Joint   g_s + g_u of the paired batches (what the optimizer receives)
#   Random  norm-matched random gradients (isotropic, and per-tensor RMS of U)
# Statistics per set: mean gradient, norms, pairwise cosines, centered
# covariance spectrum and uncentered second-moment spectrum (K x K Gram
# matrices in float64 on parameter chunks; never P x P), covariance trace,
# effective rank (sum L)^2 / sum L^2 and its normalization by K - 1.
# Empirical supervised subspace Q_s from the 32 reference gradients: the
# novelty of U outside it (D_new, D_mean, D_noise), next to the novelty of
# HELD-OUT supervised batches and of random gradients, with the numerical rank
# and its sensitivity to the eigenvalue threshold.
import os

import numpy as np
import pandas as pd
import torch

from semi.experiments.sgdyna import config as C
from semi.experiments.sgdyna import offline_common as O
from semi.experiments.sgdyna.counterfactual_supervision import _top_basis

N_BATCHES = C.DISTRIBUTION_GRADIENT_BATCHES
REL_TOL = 1e-8                       # fixed reference threshold of the supervised span
TOLS = (1e-4, 1e-6, 1e-8, 1e-10, 1e-12)


# ---------------------------------------------------------------------------
# statistics of one set
# ---------------------------------------------------------------------------

def distribution_stats(flat, name):
    gs = O.GradientSet(flat)
    n = gs.k
    norms = gs.norms()
    g = gs.gram()
    dg = g.diagonal().clamp_min(1e-300).sqrt()
    cos = (g / dg.unsqueeze(0) / dg.unsqueeze(1))
    iu = torch.triu_indices(n, n, 1)
    pc = cos[iu[0], iu[1]]
    ev, tr = gs.spectrum(centered=True)
    evu, tru = gs.spectrum(centered=False)
    mean = gs.mean()
    row = dict(
        set=name, k=n, mean_gradient_norm=float(mean.norm()), mean_of_norms=float(norms.mean()),
        std_of_norms=float(norms.std()), min_norm=float(norms.min()), max_norm=float(norms.max()),
        pairwise_cos_mean=float(pc.mean()), pairwise_cos_std=float(pc.std()),
        pairwise_cos_min=float(pc.min()), pairwise_cos_max=float(pc.max()),
        covariance_trace=tr, effective_rank=O.eff_rank(ev), normalized_effective_rank=O.eff_rank(ev) / (n - 1),
        uncentered_trace=tru, uncentered_effective_rank=O.eff_rank(evu),
        coherence=O.coherence(flat),
        top1_share=ev[0] / tr if tr > 0 else float('nan'),
        top3_share=sum(ev[:3]) / tr if tr > 0 else float('nan'),
        top5_share=sum(ev[:5]) / tr if tr > 0 else float('nan'),
        top10_share=sum(ev[:10]) / tr if tr > 0 else float('nan'),
        mean_sq_over_second_moment=float(mean.pow(2).sum()) / tru if tru > 0 else float('nan'))
    for i, e in enumerate(ev[:10]):
        row[f'spectrum_{i}'] = e / tr if tr > 0 else float('nan')
    for i, e in enumerate(evu[:5]):
        row[f'unc_spectrum_{i}'] = e / tru if tru > 0 else float('nan')
    return row, gs


def _residuals(basis, X, chunk=1 << 20):
    """Squared residual norm of every row of X [K, P] outside the orthonormal basis."""
    if basis.shape[0] == 0:
        return X.double().pow(2).sum(1)
    c = torch.zeros(X.shape[0], basis.shape[0], dtype=torch.float64)
    for i in range(0, X.shape[1], chunk):
        c += X[:, i:i + chunk].double() @ basis[:, i:i + chunk].double().T
    res = torch.zeros(X.shape[0], dtype=torch.float64)
    bt = basis.double()
    for i in range(0, X.shape[1], chunk):
        r = X[:, i:i + chunk].double() - c @ bt[:, i:i + chunk]
        res += r.pow(2).sum(1)
    return res


def novelty_stats(basis, gs, name, context=None):
    """D_new / D_mean / D_noise of a set against the supervised subspace, from
    explicit residuals."""
    X = gs.X
    mean = gs.mean()
    Xc = (gs.X.double() - mean).float()
    n2 = gs.norms().pow(2)
    res = _residuals(basis, X)
    res_c = _residuals(basis, Xc)
    res_m = _residuals(basis, mean.unsqueeze(0).float())
    nc2 = Xc.double().pow(2).sum(1)
    row = dict(set=name, **(context or {}),
               d_new=float(res.sum() / n2.sum()),
               d_mean=float(res_m.sum() / mean.pow(2).sum()),
               d_noise=float(res_c.sum() / nc2.sum()),
               novelty_per_gradient_min=float((res / n2).min()),
               novelty_per_gradient_max=float((res / n2).max()),
               novelty_per_gradient_mean=float((res / n2).mean()),
               projection_recovery_mean=1 - float(res_m.sum() / mean.pow(2).sum()),
               projection_residual_rms=float((res / n2).sqrt().mean()))
    return row


def random_matched(ref_flat_list, seed):
    """Two random controls with the mean norm of a reference set: isotropic
    (one global norm) and per-parameter-tensor scale of the reference set."""
    ref = torch.stack(ref_flat_list).double()
    k, p = ref.shape
    mean_norm = float(ref.norm(dim=1).mean())
    g = torch.Generator().manual_seed(seed)
    iso = []
    for _ in range(k):
        z = torch.randn(p, generator=g)
        iso.append(z / z.norm() * mean_norm)
    # per-tensor RMS of the reference set: needs the parameter layout
    return iso


def block_random(ref_flat_list, sizes, seed):
    """Gaussian noise carrying, per parameter block, the mean squared norm of
    the reference gradients over that block (direction structure destroyed,
    block energy kept)."""
    ref = torch.stack(ref_flat_list).double()
    starts = np.cumsum([0] + list(sizes))
    sq = torch.zeros(len(sizes), dtype=torch.float64)
    for b in range(len(sizes)):
        sq[b] = ref[:, starts[b]:starts[b + 1]].pow(2).sum(1).mean()
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(ref.shape[0]):
        z = torch.randn(ref.shape[1], generator=g, dtype=torch.float64)
        scale = torch.empty(ref.shape[1], dtype=torch.float64)
        for b in range(len(sizes)):
            if sizes[b]:
                scale[starts[b]:starts[b + 1]] = (sq[b] / sizes[b]).sqrt()
        out.append((z * scale).float())
    return out


def sup_subspace(flat_ref):
    gs = O.GradientSet(flat_ref)
    ranks = {}
    for tol in TOLS:
        _, ev, r = O.subspace_basis(gs, tol)
        ranks[tol] = r
    basis, ev, r = O.subspace_basis(gs, REL_TOL)
    return basis, ranks, ev[:8]


def mean_alignment(flat_a, flat_b):
    a, b = O.GradientSet(flat_a).mean(), O.GradientSet(flat_b).mean()
    return dict(mean_cosine=O.cos(a, b), mean_norm_a=float(a.norm()), mean_norm_b=float(b.norm()),
                mean_dot=float((a * b).sum()))


# ---------------------------------------------------------------------------
# the gradient sets of one state
# ---------------------------------------------------------------------------

def collect_state(model, model_ema, params, cfg, args, n=N_BATCHES, seed=0, pools=None):
    """S_ref, S_held, U (or the U gradients of every pool), Joint; every
    gradient exactly as the training loop forms it on a 4-crop batch."""
    nclass, tau = int(cfg['cfg']['nclass']), float(cfg['cfg']['conf_thresh'])
    den = getattr(args, 'loss_denominator_control', None) or 'retained_mean'
    out = {}
    lab_ref = O.labeled_batches(cfg, args, n, 4, seed=1000 + seed)
    lab_held = O.labeled_batches(cfg, args, n, 4, seed=2000 + seed)
    s_ref, s_held = [], []
    for k, lb in enumerate(lab_ref):
        s_ref.append(O._flat(O.split_sup_grad(model, O.to_l(lb), params, nclass, 3000 + k, den)))
    for k, lb in enumerate(lab_held):
        s_held.append(O._flat(O.split_sup_grad(model, O.to_l(lb), params, nclass, 4000 + k, den)))
    out['S_ref'], out['S_held'] = s_ref, s_held
    if pools is None:
        pools = {'U': O.unlabeled_batches(cfg, args, n, 4, seed=5000 + seed)}
    u_sets, joint = {}, {}
    for name, ubs in pools.items():
        us = []
        for k, ub in enumerate(ubs):
            g, st = O.split_u_grad(model, model_ema, O.to_u(ub), params, tau, 6000 + k)
            us.append(O._flat(g))
        u_sets[name] = us
    out.update(u_sets)
    if 'U' in u_sets:
        out['Joint'] = [a + b for a, b in zip(s_ref, u_sets['U'])]
    return out


def analyse(sets, label, epoch, sizes, seed=7):
    dist_rows, sub_rows = [], []
    for name, flat in sets.items():
        row, _ = distribution_stats(flat, name)
        dist_rows.append(dict(ckpt=label, epoch=epoch, **row))
    basis, ranks, ev = sup_subspace(sets['S_ref'])
    for name in ('U', 'S_held', 'Joint', 'R_iso', 'R_block'):
        if name not in sets:
            continue
        gs = O.GradientSet(sets[name])
        sub_rows.append(dict(ckpt=label, epoch=epoch, **novelty_stats(basis, gs, name),
                             numerical_rank=ranks[REL_TOL], reference_samples=len(sets['S_ref'])))
    # sensitivity of the U novelty to the eigenvalue threshold of the span
    for tol in TOLS:
        b, _, r = O.subspace_basis(O.GradientSet(sets['S_ref']), tol)
        for name in ('U', 'S_held'):
            if name in sets:
                sub_rows.append(dict(ckpt=label, epoch=epoch, threshold=tol,
                                     **novelty_stats(b, O.GradientSet(sets[name]), name),
                                     numerical_rank=r, reference_samples=len(sets['S_ref']),
                                     sensitivity=1))
    # the principal subspaces of the U and supervised deviations (top 5)
    for other in ('S_held', 'Joint', 'R_block'):
        if other in sets:
            bu = _top_basis(O.GradientSet(sets['U']).X, 5)
            bo = _top_basis(O.GradientSet(sets[other]).X, 5)
            sub_rows.append(dict(ckpt=label, epoch=epoch, set=other, principal_overlap_top5_U=float((bu @ bo.T).pow(2).sum()) / 5,
                                 **mean_alignment(sets['U'], sets[other])))
    return dist_rows, sub_rows


def run(checkpoint, cfg, args, n_batches=None):
    label, epoch, fname = checkpoint
    n = n_batches or N_BATCHES
    nclass = int(cfg['cfg']['nclass'])
    ck, model, model_ema = O.load_state(os.path.join(C.REF_DIR, fname), nclass)
    params = list(model.parameters())
    t0 = O.time.time()
    sets = collect_state(model, model_ema, params, cfg, args, n=n, seed=epoch)
    sets['R_iso'] = random_matched(sets['U'], seed=11)
    sizes = [p.numel() for p in params]
    sets['R_block'] = block_random(sets['U'], sizes, seed=12)
    dist_rows, sub_rows = analyse(sets, label, epoch, sizes)
    O.log(f'B {label}: {O.time.time() - t0:.0f} s, peak {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GB')
    del ck, model, model_ema
    torch.cuda.empty_cache()
    return dist_rows, sub_rows


def main(checkpoints=None, n_batches=None):
    cfg, args = O.ref_config()
    dist, sub = [], []
    for ck in checkpoints or C.CHECKPOINTS:
        p1, p2 = (os.path.join(O.OFFLINE_DIR, f'B_distribution_{ck[0]}.csv'),
                  os.path.join(O.OFFLINE_DIR, f'B_subspace_{ck[0]}.csv'))
        if os.path.exists(p1) and os.path.exists(p2):
            O.log(f'B {ck[0]}: exists, skipped')
            continue
        d, s = run(ck, cfg, args, n_batches)
        pd.DataFrame(d).to_csv(p1, index=False)
        pd.DataFrame(s).to_csv(p2, index=False)
        O.log(f'wrote {p1}')
        dist += d
        sub += s
    return dist, sub
