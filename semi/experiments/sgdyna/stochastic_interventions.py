# Research Task SGDyna, Experiment D (drift and structured diffusion): the
# gradient-group statistics and the four U-gradient compositions D0-D3 as PURE
# functions on lists of parameter tensors.
#
# At one optimizer step the same student / teacher state sees K real unlabelled
# batches; their (weighted, lambda_u = 1.0) U gradients are g_1..g_K:
#
#   g_bar = mean_k g_k          a_k = g_k - g_bar
#   Sigma_hat = sum_k a_k a_k^T / (K - 1)  = A A^T,  A = [a_1..a_K] / sqrt(K - 1)
#
#   D0  natural anchor     g_I, I uniform in the group (the natural FixMatch update)
#   D1  group mean         g_bar
#   D2  mean + blockwise   g_bar + xi_random,  xi_random_b ~ N(0, T_b / d_b I)
#       isotropic noise                         T_b = (K-1)/K trace(Sigma_hat_b)
#   D3  mean + structured  g_bar + sqrt((K-1)/K) A eps,  eps ~ N(0, I_K)
#
# Conditional on the group:
#   E[g_D0] = E[g_D1] = E[g_D2] = E[g_D3] = g_bar
#   Cov(g_D0) = Cov(g_D3) = (K-1)/K Sigma_hat        (rank <= K - 1)
#   trace Cov(xi_random)_b = trace Cov(xi_structured)_b = T_b per block
# D2 keeps the per-block noise energy but not the direction of the
# fluctuations; D3 keeps the low-rank direction structure of THIS group (it
# does not rebuild the full covariance, and higher moments of D0 and D3
# differ).
#
# The blocks are the four modules of the task sheet (encoder, bottleneck,
# decoder, segmentation head) in the naming of umech_v2.BLOCK_GROUPS. No
# P x P covariance is ever formed: everything is per-tensor accumulation.
import math

import torch

from semi.experiments.common import u_mech as M
from semi.experiments.common.umech_v2 import (BLOCKS, BLOCK_GROUPS, _foreach_sq,
                                              _live, gradient_cosine,
                                              gradient_dot, gradient_norm)

MODES = ('D0', 'D1', 'D2', 'D3')
ALL_BLOCKS = BLOCKS + ('other',)
SALT_ANCHOR, SALT_CANDIDATE, SALT_NOISE = 71, 73, 79


def block_of(name):
    """Parameter tensor -> module of the task sheet ('other' outside the four)."""
    g = M.layer_group(name.replace('module.', ''))
    for b in BLOCKS:
        if g in BLOCK_GROUPS[b]:
            return b
    return 'other'


def block_index(named):
    """({block: [tensor indices]}, {block: n_parameter_elements})."""
    idx = {b: [] for b in ALL_BLOCKS}
    for i, (name, _) in enumerate(named):
        idx[block_of(name)].append(i)
    cnt = {b: sum(named[i][1].numel() for i in idx[b]) for b in ALL_BLOCKS}
    return idx, cnt


def block_sq(named, grads):
    """Squared norm of one gradient per module (float64 accumulation)."""
    idx, _ = block_index(named)
    live = _live(grads)
    if not live:                       # a gradient that is zero everywhere
        return {b: 0.0 for b in ALL_BLOCKS}
    sq = {i: float(n.item()) ** 2 for i, n in zip(
        live, torch._foreach_norm([grads[i].detach().double() for i in live]))}
    return {b: sum(sq[i] for i in idx[b]) for b in ALL_BLOCKS}


def mean_gradient(grads):
    """g_bar, tensor by tensor (a parameter without any gradient gives None)."""
    k = len(grads)
    out = []
    for j in range(len(grads[0])):
        xs = [g[j] for g in grads if g[j] is not None]
        out.append(None if not xs else torch.stack(xs).sum(0) / k)
    return out


def centered_gradients(grads, g_bar):
    return [[None if g[j] is None else g[j] - g_bar[j]
             for j in range(len(g_bar))] for g in grads]


def add(a, b):
    return [x if y is None else y if x is None else x + y for x, y in zip(a, b)]


def all_finite(grads_list):
    for grads in grads_list:
        for g in grads:
            if g is not None and not bool(torch.isfinite(g).all().item()):
                return False
    return True


def coherence(grads):
    """||sum_k g_k||^2 / (K sum_k ||g_k||^2) in [0, 1] (NaN when all are 0)."""
    k = len(grads)
    num = gradient_norm(mean_gradient(grads)) ** 2 * k
    den = k * sum(gradient_norm(g) ** 2 for g in grads)
    return num / den if den > 0 else float('nan')


def pairwise_cosines(grads):
    """Upper-triangle cosines of a gradient group."""
    out = []
    for i in range(len(grads)):
        for j in range(i + 1, len(grads)):
            out.append(gradient_cosine(grads[i], grads[j]))
    return out


def group_stats(grads, named=None):
    """Norms, pairwise cosines and coherence of a fixed gradient group, and
    the per-module energy of the natural fluctuation of D0 / D3 and of the
    block-isotropic noise of D2 (both equal to T_b = sum_k ||a_k,b||^2 / K)."""
    g_bar = mean_gradient(grads)
    centered = centered_gradients(grads, g_bar)
    out = {'k_group': len(grads), 'norm_gbar': gradient_norm(g_bar),
           'coherence_u': coherence(grads)}
    cos = pairwise_cosines(grads)
    cos = [c for c in cos if math.isfinite(c)]
    out.update(cos_pair_mean=sum(cos) / len(cos) if cos else float('nan'),
               cos_pair_min=min(cos) if cos else float('nan'),
               cos_pair_max=max(cos) if cos else float('nan'))
    sq = [gradient_norm(a) ** 2 for a in centered]
    out['centered_energy'] = sum(sq)
    out['noise_energy_target'] = sum(sq) / len(grads)
    out['norm_anchor_dev_mean'] = sum(math.sqrt(s) for s in sq) / len(sq)
    if named is not None:
        energy = {b: 0.0 for b in ALL_BLOCKS}
        for a in centered:
            for b, v in block_sq(named, a).items():
                energy[b] += v
        for b in ALL_BLOCKS:
            out[f'noise_target_{b}'] = energy[b] / len(grads)
    return out, g_bar, centered


def noise_targets(named, centered):
    """T_b = (K-1)/K trace(Sigma_hat_b) = sum_k ||a_k,b||^2 / K per module."""
    k = len(centered)
    energy = {b: 0.0 for b in ALL_BLOCKS}
    for a in centered:
        for b, v in block_sq(named, a).items():
            energy[b] += v
    return {b: v / k for b, v in energy.items()}


def sample_blockwise_isotropic_noise(named, centered, generator=None):
    """xi_random: inside every module b an isotropic Gaussian with variance
    T_b / d_b per parameter element, so E ||xi_b||^2 = T_b. The direction
    structure of the group and the cross-module covariance are destroyed; the
    per-module noise energy is kept."""
    idx, cnt = block_index(named)
    target = noise_targets(named, centered)
    ref = next(t for a in centered for t in a if t is not None)
    out = [None] * len(named)
    for b in ALL_BLOCKS:
        if not idx[b] or target[b] <= 0 or cnt[b] <= 0:
            continue
        std = math.sqrt(target[b] / cnt[b])
        for i in idx[b]:
            z = torch.randn(named[i][1].shape, generator=generator,
                            device=ref.device, dtype=torch.float32)
            out[i] = z * std
    return out


def sample_structured_covariance_noise(centered, generator=None):
    """xi_structured = sqrt((K-1)/K) A eps = sum_k a_k eps_k / sqrt(K):
    E[xi | group] = 0, Cov(xi | group) = (K-1)/K Sigma_hat."""
    k = len(centered)
    ref = next(t for a in centered for t in a if t is not None)
    eps = torch.randn(k, generator=generator, device=ref.device, dtype=torch.float32)
    out = []
    for j in range(len(centered[0])):
        xs =[(c[j].float() * eps[i]) for i, c in enumerate(centered) if c[j] is not None]
        out.append(None if not xs else torch.stack(xs).sum(0) / math.sqrt(k))
    return out


def noise_energy(named, noise):
    """(||xi||^2, {b: ||xi_b||^2})."""
    per = block_sq(named, noise) if named is not None else {}
    return sum(per.values()) if per else gradient_norm(noise) ** 2, per


def compose_group(mode, grads, named=None, generator=None, anchor=0):
    """The U gradient handed to the optimizer for one step. Returns
    (g_effective, info); the caller forms g_s + g_effective. Fixed degenerate
    rule: a non-finite member sends every mode back to the natural anchor
    gradient of the step (counted in info['fallback'])."""
    if mode not in MODES:
        raise ValueError(f'unknown SGDyna mode {mode!r} (one of {MODES})')
    if not all_finite(grads):
        return list(grads[anchor]), dict(fallback='nonfinite', noise_energy=0.0)
    fallback = ''
    if mode == 'D0':
        g, noise = list(grads[anchor]), None
    else:
        g_bar, centered = mean_gradient(grads), None
        centered = centered_gradients(grads, g_bar)
        if mode == 'D1':
            g, noise = g_bar, None
        elif mode == 'D2':
            noise = sample_blockwise_isotropic_noise(named, centered, generator)
            g = add(g_bar, noise)
        else:
            noise = sample_structured_covariance_noise(centered, generator)
            g = add(g_bar, noise)
        if not all_finite([g]):
            return list(grads[anchor]), dict(fallback='nonfinite', noise_energy=0.0)
    if mode == 'D0':
        return g, dict(fallback='', noise_energy=0.0)
    ne = gradient_norm(noise) ** 2 if noise is not None else 0.0
    per = block_sq(named, noise) if (noise is not None and named is not None) else {}
    info = dict(fallback=fallback, noise_energy=ne,
                noise_energy_block={b: per.get(b, 0.0) for b in ALL_BLOCKS})
    if noise is not None:
        info['norm_noise'] = math.sqrt(ne)
    return g, info
