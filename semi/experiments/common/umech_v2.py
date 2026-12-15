# Research Task V2: the unified gradient intervention module, the actual
# parameter-update diagnostics, the pseudo-label statistics and the two V2
# pseudo-label corruptions. PURE functions on tensors / python scalars, in the
# spirit of u_mech.py; the training loop reaches them only through harness
# hooks (umech_v2_harness.py), so an arm and its reference differ in exactly
# the knobs named in its registry entry.
#
#   GradientIntervention   g_u = g_par_pos + g_par_neg + g_perp against the
#                          supervised gradient, and the replacement U gradient
#                          of each arm:
#                            natural                 g_u                      (G1)
#                            v2_supervised_aligned      ||g_u|| g_s / ||g_s||    (G2)
#                            v2_natural_orthogonal      ||g_u|| g_perp/||g_perp|| (G3)
#                            v2_random_orthogonal       ||g_u|| z_perp / ||z_perp||
#                                                     with the per-tensor scales of
#                                                     G3                   (G4)
#                            v2_remove_conflict         g_perp iff <g_s, g_u> < 0
#                                                     (norm NOT restored)  (G5)
#                            v2_magnitude_regulated     r_ref ||g_s|| g_u/||g_u|| (G6)
#                          offline controls: supervised_aligned_totalnorm,
#                          remove_conflict_normrestored
#   update_stats           the step the optimizer actually made, against the
#                          gradients that produced it
#   pseudo_label_stats     confidence / coverage statistics of one batch
#   structured_corruption  U4-A (shift) / U4-B (permute) targets
#
# Every reduction is accumulated per parameter tensor in float64 on the tensors'
# device (no flat copy of the model). The "U gradient" is the WEIGHTED one,
# lambda_u * grad(L_u); with lambda_u = 1.0 (all of V2) the two coincide.
import math

import torch

from .u_mech import GROUP_OF, GROUPS, _derive, _reductions, layer_group

V2_MODES = ('natural', 'v2_supervised_aligned', 'v2_natural_orthogonal',
            'v2_random_orthogonal', 'v2_remove_conflict', 'v2_magnitude_regulated')
OFFLINE_MODES = ('supervised_aligned_totalnorm', 'remove_conflict_normrestored')
ALL_MODES = V2_MODES + OFFLINE_MODES
BLOCKS = ('encoder', 'bottleneck', 'decoder', 'head')
FALLBACKS = ('', 'no_u', 'no_s', 'no_perp', 'nonfinite', 'zero_noise')
CORRUPTIONS = ('shift', 'permute')
# Coarse cells of the intervention region M_c, in voxels of the 64 x 128 x 128
# patch: 20 x 20 x 20 mm at the resampled spacing (2.5 / 1.25 / 1.25 mm).
DEFAULT_CELL = (8, 16, 16)


def _in(value, allowed, name):
    if value not in allowed:
        raise ValueError(f'{name}={value!r} not in {allowed}')
    return value


def _live(grads):
    return [i for i, g in enumerate(grads) if g is not None]


# ---------------------------------------------------------------------------
# Reductions and vector operations over lists of parameter tensors
# ---------------------------------------------------------------------------

def gradient_dot(a_list, b_list):
    """sum_b <a_b, b_b> in float64 (a tensor that is None on either side is
    skipped)."""
    acc = None
    for a, b in zip(a_list, b_list):
        if a is None or b is None:
            continue
        v = (a.detach().double() * b.detach().double()).sum()
        acc = v if acc is None else acc + v
    return float(acc.item()) if acc is not None else 0.0


def gradient_norm(a_list):
    """||a||_2 over all tensors."""
    return math.sqrt(max(gradient_dot(a_list, a_list), 0.0))


def gradient_cosine(a_list, b_list):
    na, nb = gradient_norm(a_list), gradient_norm(b_list)
    return gradient_dot(a_list, b_list) / (na * nb) if na > 0 and nb > 0 else float('nan')


def _scale(k, grads):
    return [None if g is None else k * g for g in grads]


def _add(a_list, b_list):
    return [x if y is None else y if x is None else x + y
            for x, y in zip(a_list, b_list)]


def project_parallel(h, g_s, s2=None, dot=None):
    """(<h, g_s> / ||g_s||^2) g_s, tensor by tensor. A tensor without a
    supervised gradient has nothing to project on and gives 0 (None)."""
    s2 = gradient_dot(g_s, g_s) if s2 is None else s2
    dot = gradient_dot(h, g_s) if dot is None else dot
    k = dot / s2 if s2 > 0 else 0.0
    return [None if g is None else k * g for g in g_s]


def project_orthogonal(h, g_s, s2=None, dot=None):
    """h - proj_parallel(h, g_s): the component of h orthogonal to g_s. A tensor
    without a supervised gradient is passed through unchanged."""
    s2 = gradient_dot(g_s, g_s) if s2 is None else s2
    dot = gradient_dot(h, g_s) if dot is None else dot
    k = dot / s2 if s2 > 0 else 0.0
    return [x if g is None else None if x is None else x - k * g
            for x, g in zip(h, g_s)]


def match_gradient_norm(h, target):
    """h scaled to ||h|| = target (unchanged when either is degenerate)."""
    n = gradient_norm(h)
    return list(h) if n <= 0 or target <= 0 else _scale(target / n, h)


def combine_gradients(g_s, h):
    """g_s + h, tensor by tensor (a gradient that is None on one side is taken
    from the other)."""
    return _add(g_s, h)


# 分解以当前有标签批次的梯度为参照。正交只表示局部内积为零，
# 是否改善泛化还要看配对的验证损失和完整训练终点。
def decompose_gradient(g_s, h_u):
    """g_u = g_par_pos + g_par_neg + g_perp with g_par_pos / g_par_neg the part
    of g_u that points along / against g_s (one of them is 0 at every step).
    Returns the three tensor lists and their norms plus the orthogonal energy
    share."""
    s2, u2, d = _reductions(g_s, h_u)
    perp = project_orthogonal(h_u, g_s, s2, d)
    aligned = project_parallel(h_u, g_s, s2, max(d, 0.0))
    opposed = project_parallel(h_u, g_s, s2, min(d, 0.0))
    ns = math.sqrt(max(s2, 0.0))
    n_pos = max(d, 0.0) / ns if ns > 0 else 0.0
    n_neg = max(-d, 0.0) / ns if ns > 0 else 0.0
    n_perp = gradient_norm(perp)
    return {'parallel_pos': aligned, 'parallel_neg': opposed, 'perp': perp,
            'norm_parallel_pos': n_pos, 'norm_parallel_neg': n_neg,
            'norm_perp': n_perp,
            'orth_energy': n_perp ** 2 / u2 if u2 > 0 else float('nan')}


# ---------------------------------------------------------------------------
# The intervention
# ---------------------------------------------------------------------------

def _group_sq(named, norms_sq):
    """Squared norm per network part from {tensor index: squared norm}."""
    out = {g: 0.0 for g in GROUPS + ('other',)}
    for i, v in norms_sq.items():
        out[layer_group(named[i][0])] += v
    return out


# The four blocks of the task sheet in terms of the network parts.
BLOCK_GROUPS = {'encoder': ('enc1', 'enc2', 'enc3', 'enc4'), 'bottleneck': ('bottleneck',),
                'decoder': ('dec4', 'dec3', 'dec2', 'dec1'), 'head': ('head',)}


def _block_sq(group_sq):
    return {b: sum(group_sq.get(g, 0.0) for g in BLOCK_GROUPS[b]) for b in BLOCKS}


def _foreach_sq(tensors, live):
    if not live:
        return {}
    return {i: float(n.item()) ** 2
            for i, n in zip(live, torch._foreach_norm([tensors[i].detach().double()
                                                       for i in live]))}


# 输入的无标签梯度已经带有损失权重。比较方向时同时记录范数，
# 特别留意正交残差接近零时的保护分支，避免放大浮点误差。
class GradientIntervention:
    """One gradient composition. transform() takes the natural supervised and
    (weighted) unsupervised gradients of a step and returns the U gradient to
    hand to the optimizer instead, with the diagnostics of the step.

    The caller writes combine_gradients(g_s, h_tilde) into p.grad and takes
    exactly ONE optimizer step; nothing here touches the parameters. The fixed
    degenerate rules (counted in info['fallback']): without a U gradient no
    extra direction is constructed; without a supervised gradient the natural U
    gradient is kept; when the orthogonal part of g_u is degenerate G3 / G4
    fall back to the natural gradient; non-finite statistics likewise."""

    def __init__(self, mode, r_ref=None, orth_rel_eps=1e-2):
        _in(mode, ALL_MODES, 'grad mode')
        if mode == 'v2_magnitude_regulated' and not (r_ref or 0) > 0:
            raise ValueError('v2_magnitude_regulated needs r_ref > 0')
        self.mode = mode
        self.r_ref = float(r_ref) if r_ref else None
        self.orth_rel_eps = float(orth_rel_eps)

    def transform(self, supervised_grads, unsupervised_grads, training_state=None,
                  named=None, generator=None):
        g_s, h_u = list(supervised_grads), list(unsupervised_grads)
        if self.mode == 'v2_random_orthogonal' and generator is None:
            raise ValueError('v2_random_orthogonal needs its own torch.Generator '
                             '(never the global training RNG)')
        s2, u2, d = _reductions(g_s, h_u)
        if not all(math.isfinite(x) for x in (s2, u2, d)):
            info = dict(_derive(0.0, 0.0, 0.0), fallback='nonfinite',
                        grad_norm_u_after=float('nan'), grad_cos_after=float('nan'),
                        grad_norm_total_after=float('nan'), lambda_eff=1.0,
                        norm_match_err=0.0, removed_norm=0.0, intervened=0.0,
                        r_target=self.r_ref, proj_cos=float('nan'))
            return list(h_u), info
        ns, nu = math.sqrt(max(s2, 0.0)), math.sqrt(max(u2, 0.0))
        n_perp = math.sqrt(max(u2 - d * d / s2, 0.0)) if s2 > 0 else nu
        info = _derive(s2, u2, d)
        info.update(
            grad_norm_parallel_pos=max(d, 0.0) / ns if ns > 0 else 0.0,
            grad_norm_parallel_neg=max(-d, 0.0) / ns if ns > 0 else 0.0,
            orth_energy=n_perp ** 2 / u2 if u2 > 0 else float('nan'),
            removed_norm=0.0, intervened=0.0, r_target=self.r_ref, proj_cos=float('nan'))
        fallback = ''
        if u2 == 0.0:
            fallback = 'no_u'            # nothing to re-direct: no extra direction
        elif s2 == 0.0:
            fallback = 'no_s'            # no supervised direction: keep g_u
        elif self.mode in ('v2_natural_orthogonal', 'v2_random_orthogonal') \
                and n_perp < self.orth_rel_eps * nu:
            fallback = 'no_perp'         # orthogonal part degenerate: natural gradient
        mode = self.mode if not fallback else 'natural'
        norm_after, cos_after = nu, info['grad_cos_lu']
        total_after = info['grad_norm_total']
        h = list(h_u)

        if mode == 'natural':
            pass
        elif mode in ('v2_supervised_aligned', 'supervised_aligned_totalnorm'):
            if mode == 'v2_supervised_aligned':
                k = nu / ns
                h = [b if g is None else k * g for g, b in zip(g_s, h_u)]
                norm_after, cos_after, total_after = nu, 1.0, ns + nu
            else:
                # Offline control: the COMBINED norm of this step is kept.
                alpha = info['grad_norm_total'] - ns
                h = [b if g is None else (alpha / ns) * g for g, b in zip(g_s, h_u)]
                norm_after, cos_after = abs(alpha), 1.0 if alpha >= 0 else -1.0
                total_after = info['grad_norm_total']
        elif mode == 'v2_natural_orthogonal':
            h = match_gradient_norm(project_orthogonal(h_u, g_s, s2, d), nu)
            norm_after, cos_after, total_after = nu, 0.0, math.sqrt(s2 + u2)
        elif mode == 'v2_random_orthogonal':
            # z_b ~ N(0, 1) carrying, per parameter tensor, the RMS of G3's
            # tensor (||g_u|| * ||g_perp,b|| / ||g_perp||); then ONE global
            # Gram-Schmidt off g_s and ONE global norm match to ||g_u||.
            perp = project_orthogonal(h_u, g_s, s2, d)
            live = _live(perp)
            target = {i: nu * math.sqrt(v) / n_perp
                      for i, v in _foreach_sq(perp, live).items()}
            z = []
            for i, b in enumerate(h_u):
                if b is None:
                    z.append(None)
                    continue
                zt = torch.randn(b.shape, generator=generator, device=b.device,
                                 dtype=torch.float32)
                z.append(zt * (target[i] / math.sqrt(b.numel())))
            z = project_orthogonal(z, g_s, s2, gradient_dot(z, g_s))
            nz = gradient_norm(z)
            if nz <= 0:
                fallback, h = 'zero_noise', list(h_u)
                cos_after, total_after = info['grad_cos_lu'], info['grad_norm_total']
            else:
                h = _scale(nu / nz, z)
                norm_after, cos_after, total_after = nu, 0.0, math.sqrt(s2 + u2)
                info.update(self._g4_match(named, perp, h, nu, n_perp))
        elif mode in ('v2_remove_conflict', 'remove_conflict_normrestored'):
            if d < 0:
                h = project_orthogonal(h_u, g_s, s2, d)
                info['intervened'] = 1.0
                info['removed_norm'] = max(-d, 0.0) / ns
                norm_after, cos_after = n_perp, 0.0
                total_after = math.sqrt(s2 + n_perp ** 2)
                if mode == 'remove_conflict_normrestored' and n_perp > 0:
                    h, norm_after, total_after = _scale(nu / n_perp, h), nu, math.sqrt(s2 + u2)
            else:
                h = list(h_u)
        elif mode == 'v2_magnitude_regulated':
            lam = self.r_ref * ns / nu
            h = _scale(lam, h_u)
            norm_after = lam * nu
            total_after = math.sqrt(max(s2 + 2.0 * lam * d + (lam * nu) ** 2, 0.0))
        else:                           # pragma: no cover
            raise ValueError(f'unknown grad mode {mode!r}')

        if any(g is None and b is not None for g, b in zip(g_s, h_u)):
            # a block with a U gradient but no supervised one keeps its natural
            # gradient: read the closed forms off the actual tensors
            _, h2, dh = _reductions(g_s, h)
            norm_after = math.sqrt(h2)
            cos_after = dh / (ns * norm_after) if ns > 0 and norm_after > 0 else float('nan')
            total_after = math.sqrt(max(s2 + h2 + 2.0 * dh, 0.0))
        info['fallback'] = fallback
        # effective scaling of the U gradient: ||h~|| / ||g_u||
        info['lambda_eff'] = norm_after / nu if nu > 0 else 1.0
        info.update(grad_norm_u_after=norm_after, grad_cos_after=cos_after,
                    grad_norm_total_after=total_after,
                    norm_match_err=abs(norm_after - nu) / nu if nu > 0 else 0.0)
        return h, info

    @staticmethod
    def _g4_match(named, perp, h, nu, n_perp):
        """How closely the random orthogonal gradient reproduces G3's per-tensor,
        per-part and per-block norms (the scale control G3 -> G4)."""
        if named is None:
            return {}
        live = _live(h)
        have = _foreach_sq(h, live)
        ref = {i: (nu * math.sqrt(v) / n_perp) ** 2
               for i, v in _foreach_sq(perp, live).items()}
        rel = [abs(math.sqrt(have[i]) - math.sqrt(ref[i])) / math.sqrt(ref[i])
               for i in live if ref[i] > 0]
        out = {'g4_tensor_err_max': max(rel) if rel else 0.0,
               'g4_tensor_err_mean': sum(rel) / len(rel) if rel else 0.0}
        g3, g4 = _group_sq(named, ref), _group_sq(named, have)
        for g in GROUPS + ('other',):
            a, b = math.sqrt(g3[g]), math.sqrt(g4[g])
            out[f'g3_norm_{g}'], out[f'g4_norm_{g}'] = a, b
            out[f'g4_err_{g}'] = abs(b - a) / a if a > 0 else (0.0 if b == 0 else float('nan'))
        b3, b4 = _block_sq(g3), _block_sq(g4)
        for blk in BLOCKS:
            a, c = math.sqrt(b3[blk]), math.sqrt(b4[blk])
            out[f'g4_block_err_{blk}'] = (abs(c - a) / a if a > 0
                                         else (0.0 if c == 0 else float('nan')))
        return out


def v2_compose(mode, g_s, h_u, *, r_target=None, generator=None, named=None,
               orth_rel_eps=1e-2):
    """Functional form used by u_mech.compose_grads for the V2 mode names."""
    op = GradientIntervention(mode, r_ref=r_target, orth_rel_eps=orth_rel_eps)
    return op.transform(g_s, h_u, named=named, generator=generator)


# ---------------------------------------------------------------------------
# The update the optimizer actually made
# ---------------------------------------------------------------------------

UPDATE_SCALARS = ('upd_rel_norm', 'upd_cos_s', 'upd_cos_u', 'upd_cos_u_app',
                  'upd_cos_total')
# The bottleneck and the head ARE single parts, so their block keys are the
# part keys; only the two composed blocks (encoder, decoder) are added.
COMPOSED_BLOCKS = ('encoder', 'decoder')
UPDATE_KEYS = UPDATE_SCALARS + tuple(
    f'{q}_{g}' for g in GROUPS + ('other',) for q in ('upd_norm', 'upd_rel')) + tuple(
    f'{q}_{b}' for b in COMPOSED_BLOCKS for q in ('upd_norm', 'upd_rel'))


def update_stats(params, before, g_s, h_nat=None, h_app=None, named=None):
    """delta = theta_after - theta_before of ONE optimizer step, read against
    the gradients that produced it. A gradient is a descent direction, so the
    update is compared as -delta. h_nat: the natural U gradient of the step,
    h_app: the U gradient actually handed to the optimizer (same when no
    intervention). Norms of the update per network part and per block of the
    spec (encoder, bottleneck, decoder, head), each also relative to the norm
    of the parameters it acts on, when `named` is given."""
    delta = [p.detach() - b for p, b in zip(params, before)]
    live = _live(delta)
    nd = math.sqrt(sum(_foreach_sq(delta, live).values()))
    nth = math.sqrt(sum(_foreach_sq(params, live).values()))
    out = {'upd_rel_norm': nd / nth if nth > 0 else float('nan')}
    if nd > 0:
        ns = gradient_norm(g_s)
        out['upd_cos_s'] = -gradient_dot(delta, g_s) / (nd * ns) if ns > 0 else float('nan')
        if h_nat is not None:
            nn = gradient_norm(h_nat)
            out['upd_cos_u'] = (-gradient_dot(delta, h_nat) / (nd * nn)
                                if nn > 0 else float('nan'))
        if h_app is not None:
            na = gradient_norm(h_app)
            out['upd_cos_u_app'] = (-gradient_dot(delta, h_app) / (nd * na)
                                    if na > 0 else float('nan'))
            total = _add(g_s, h_app)
            nt = gradient_norm(total)
            out['upd_cos_total'] = (-gradient_dot(delta, total) / (nd * nt)
                                    if nt > 0 else float('nan'))
    if named is not None:
        du, dt = _foreach_sq(delta, live), _foreach_sq([p.detach() for p in params], live)
        su, st = _group_sq(named, du), _group_sq(named, dt)
        for g in GROUPS + ('other',):
            out[f'upd_norm_{g}'] = math.sqrt(su[g])
            out[f'upd_rel_{g}'] = math.sqrt(su[g] / st[g]) if st[g] > 0 else float('nan')
        bu, bt = _block_sq(su), _block_sq(st)
        for b in COMPOSED_BLOCKS:
            out[f'upd_norm_{b}'] = math.sqrt(bu[b])
            out[f'upd_rel_{b}'] = math.sqrt(bu[b] / bt[b]) if bt[b] > 0 else float('nan')
    return out


# ---------------------------------------------------------------------------
# Pseudo-label statistics of one batch
# ---------------------------------------------------------------------------

PSEUDO_KEYS = ('conf_mean', 'conf_fg', 'conf_bg', 'conf_sel', 'ent_mean', 'sel_rate',
               'fg_rate', 'sel_rate_fg', 'sel_rate_bg')


def pseudo_label_stats(probs, pseudo, valid, selected, nclass):
    """Teacher confidence and coverage of one U batch: overall / foreground /
    background / selected confidence, entropy, the selected fraction of the
    valid, of the pseudo-foreground and of the pseudo-background voxels, and
    the mean teacher confidence and the share of each pseudo-label class (NaN
    when the class is absent). One device sync."""
    p = probs.detach().float()
    v = valid.bool()
    s = v & selected.bool()
    fg = v & (pseudo > 0)
    bg = v & (pseudo == 0)
    conf = p.max(dim=1).values
    ent = -(p * p.clamp_min(1e-12).log()).sum(dim=1)
    parts = [v.sum(), s.sum(), fg.sum(), bg.sum(), (s & fg).sum(), (s & bg).sum(),
             conf[v].sum(), conf[fg].sum(), conf[bg].sum(), conf[s].sum(), ent[v].sum()]
    for c in range(int(nclass)):
        m = v & (pseudo == c)
        parts += [m.sum(), (conf * m).sum()]
    flat = torch.stack([x.reshape(()).double() for x in parts]).cpu().tolist()
    (nv, ns, nfg, nbg, nsf, nsb, cv, cf, cb, cs, ev) = flat[:11]
    out = {'n_valid': int(nv), 'n_selected': int(ns), 'n_fg': int(nfg),
           'conf_mean': cv / nv if nv else float('nan'),
           'conf_fg': cf / nfg if nfg else float('nan'),
           'conf_bg': cb / nbg if nbg else float('nan'),
           'conf_sel': cs / ns if ns else float('nan'),
           'ent_mean': ev / nv if nv else float('nan'),
           'sel_rate': ns / nv if nv else float('nan'),
           'fg_rate': nfg / nv if nv else float('nan'),
           'sel_rate_fg': nsf / nfg if nfg else float('nan'),
           'sel_rate_bg': nsb / nbg if nbg else float('nan')}
    k = 11
    for c in range(int(nclass)):
        n, tot = flat[k], flat[k + 1]
        k += 2
        out[f'conf_c{c}'] = tot / n if n else float('nan')
        out[f'plfrac_c{c}'] = n / nv if nv else float('nan')
    return out


# ---------------------------------------------------------------------------
# U4-A / U4-B: structured local corruption of the pseudo-labels
# ---------------------------------------------------------------------------

def coarse_region_mask(pseudo, valid, selected, generator, coverage=0.2,
                       cell=DEFAULT_CELL):
    """M_c of one batch (bool, pseudo's shape). The patch is cut into coarse
    cells; a random field gives the cells a rank. FIXED foreground-aware rule:
    among the SELECTED pseudo-foreground voxels, the top-ranked cells that come
    closest to `coverage` of them are taken; the same, independently, among the
    selected pseudo-background voxels. So both the foreground and the
    background of the supervision lose ~20% each, instead of a region that
    would sit almost entirely in background (84% of the voxels)."""
    B, D, H, W = pseudo.shape
    device = pseudo.device
    cd, ch, cw = (min(cell[0], D), min(cell[1], H), min(cell[2], W))
    sd, sh, sw = -(-D // cd), -(-H // ch), -(-W // cw)     # cells per axis
    ncell = sd * sh * sw
    z = torch.arange(D, device=device) // cd
    y = torch.arange(H, device=device) // ch
    x = torch.arange(W, device=device) // cw
    cid = ((z.view(D, 1, 1) * sh + y.view(1, H, 1)) * sw + x.view(1, 1, W)).reshape(1, D, H, W)
    vals = torch.rand((B, ncell), generator=generator, device=device)
    sel = valid.bool() & selected.bool()
    mask = torch.zeros_like(sel)
    for stratum in (sel & (pseudo > 0), sel & (pseudo == 0)):
        flat = (cid.expand(B, D, H, W)
                + torch.arange(B, device=device).view(B, 1, 1, 1) * ncell)
        cnt = torch.bincount(flat[stratum], minlength=B * ncell).view(B, ncell)
        for b in range(B):
            total = int(cnt[b].sum().item())
            if total == 0:
                continue
            order = torch.argsort(vals[b], descending=True)
            cum = torch.cat([torch.zeros(1, device=device, dtype=cnt.dtype),
                             cnt[b][order].cumsum(0)])
            n = int(torch.argmin((cum - coverage * total).abs()).item())
            if n > 0:
                mask[b] |= torch.isin(cid[0], order[:n]) & stratum[b]
    return mask


def shift_labels(pseudo, shift):
    """y~(p) = y(p - shift) wherever p - shift lies inside the patch; the
    ORIGINAL label elsewhere (what moves out of the patch brings nothing in).
    pseudo is [1, D, H, W]."""
    rolled = torch.roll(pseudo, shifts=tuple(int(s) for s in shift), dims=(1, 2, 3))
    inside = torch.ones_like(pseudo, dtype=torch.bool)
    for ax, (n, s) in enumerate(zip(pseudo.shape[1:], shift)):
        if s > 0:
            inside.narrow(1 + ax, 0, s).fill_(False)
        elif s < 0:
            inside.narrow(1 + ax, n + s, -s).fill_(False)
    return torch.where(inside, rolled, pseudo)


# 把受扰动区域的覆盖率与实际类别改变率分开记录。
# 平移落在同一器官内部时，体素虽被选中，目标类别却可能不变。
def structured_corruption(pseudo, valid, selected, generator, nclass, coverage=0.2,
                          shift_frac=0.1, cell=DEFAULT_CELL, mode='shift'):
    """U4-A (mode='shift'): inside M_c the pseudo-label is replaced by the
    pseudo-label of a position shifted by ~shift_frac of the patch, in a
    direction drawn from `generator` (per sample: the sign on each axis).
    U4-B (mode='permute'): the SAME region, and inside it the labels of the
    U4-A target are randomly permuted over the supervised voxels - same
    coverage, same region, same class histogram, no spatial organisation left.
    Returns (new targets, counts of the step)."""
    _in(mode, CORRUPTIONS, 'corruption')
    sel = valid.bool() & selected.bool()
    region = coarse_region_mask(pseudo, valid, selected, generator, coverage, cell)
    B = pseudo.shape[0]
    amp = [max(1, int(round(shift_frac * n))) for n in pseudo.shape[1:]]
    signs = ((torch.rand((B, 3), generator=generator, device=pseudo.device) < 0.5)
             .long() * -2 + 1).tolist()
    new = torch.empty_like(pseudo)
    for b in range(B):
        new[b] = shift_labels(pseudo[b:b + 1],
                              [s * a for s, a in zip(signs[b], amp)])[0]
    new = torch.where(region, new, pseudo)
    if mode == 'permute':
        inreg = region & sel
        for b in range(B):
            idx = torch.nonzero(inreg[b].reshape(-1), as_tuple=False).squeeze(1)
            n = idx.numel()
            if n < 2:
                continue
            perm = torch.randperm(n, generator=generator, device=pseudo.device)
            new[b].reshape(-1)[idx] = new[b].reshape(-1)[idx[perm]]
    return new, corruption_stats(pseudo, new, valid, selected, region, nclass)


CORRUPTION_COUNTS = ('n_valid', 'n_selected', 'n_region_valid', 'n_region_sel',
                     'n_changed', 'n_fg_sel', 'n_fg_changed', 'n_bg_sel',
                     'n_bg_changed')


def corruption_stats(pseudo, new, valid, selected, region, nclass):
    """Counts of one step (summed over the batch), two device syncs: sizes of
    the valid / selected / region sets, how many selected voxels (foreground
    and background) changed, and the C x C confusion of the original against
    the new target over the selected voxels (CPU int tensor 'conf_sel') and
    over the supervised voxels of M_c ('conf_region')."""
    v = valid.bool()
    s = v & selected.bool()
    inreg = s & region
    pb, nb = pseudo.long(), new.long()
    C = int(nclass)
    chg = s & (pb != nb)
    base = torch.stack([x.reshape(()) for x in (
        v.sum(), s.sum(), (region & v).sum(), inreg.sum(), chg.sum(),
        (s & (pb > 0)).sum(), (chg & (pb > 0)).sum(),
        (s & (pb == 0)).sum(), (chg & (pb == 0)).sum())]).long().cpu()
    conf = torch.stack([torch.bincount(pb[m] * C + nb[m], minlength=C * C)
                        for m in (s, inreg)]).cpu()
    out = dict(zip(CORRUPTION_COUNTS, base.tolist()))
    out['conf_sel'], out['conf_region'] = conf[0], conf[1]
    return out


def confusion_rates(conf, nclass):
    """Per-class row / column totals, the diagonal, the corruption rate and the
    Dice between the original and the new target from a C x C confusion."""
    C = int(nclass)
    conf = conf.reshape(C, C).double()
    rows, cols, diag = conf.sum(1), conf.sum(0), conf.diagonal()
    return rows, cols, diag


def corruption_epoch_stats(tot, nclass):
    """Per-epoch rates from summed corruption_stats: actual coverage, changed
    fraction (all / foreground / background), per-class corruption rate and
    per-class Dice between the original and the corrupted target, and the class
    distribution of the supervision before / after. `tot` carries the summed
    counts and the summed confusions (CPU tensors)."""
    C = int(nclass)
    rows, cols, diag = confusion_rates(tot['conf_sel'], C)
    ns = max(tot.get('n_selected', 0), 1)
    out = {'coverage_actual': tot.get('n_region_sel', 0) / ns,
           'region_frac_of_valid': tot.get('n_region_valid', 0) / max(tot.get('n_valid', 0), 1),
           'changed_rate': tot.get('n_changed', 0) / ns,
           'fg_changed_rate': tot.get('n_fg_changed', 0) / max(tot.get('n_fg_sel', 0), 1),
           'bg_changed_rate': tot.get('n_bg_changed', 0) / max(tot.get('n_bg_sel', 0), 1)}
    r, c, dg = rows.tolist(), cols.tolist(), diag.tolist()
    for k in range(C):
        out[f'corrupt_rate_c{k}'] = 1.0 - dg[k] / r[k] if r[k] else float('nan')
        out[f'target_dice_c{k}'] = (2.0 * dg[k] / (r[k] + c[k]) if (r[k] + c[k])
                                    else float('nan'))
        out[f'plfrac_before_c{k}'] = r[k] / ns
        out[f'plfrac_after_c{k}'] = c[k] / ns
    return out
