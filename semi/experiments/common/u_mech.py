# Mechanism interventions on the unsupervised term, as PURE functions.
#
# Complements u_term.py (the U-gain levers). Everything here operates on
# tensors / python scalars and has no access to the training loop; train_core.py
# reaches it only through ResearchHarness hooks whose defaults are no-ops, so a
# study arm and its reference differ in exactly the knobs named in its spec.
#
#   targets        pseudo-label interventions that keep the selection
#                    voxel_permute (label-free) and, where ground truth rides
#                    with the U pool, q1_fix50 / q3_degrade / q4a_boundary /
#                    q4b_interior (diagnostic arms only)
#   feature        bottleneck feature consistency without class targets
#   gradient       whole-network decomposition of the weighted U gradient h_u
#                  against the supervised gradient g_s, and the replacement
#                  gradient of each arm: aligned / aligned_normmatch /
#                  orthogonal / random_orthogonal / conflict_remove /
#                  ratio_hold
#   lr             post-fork learning-rate schedules
#
# Every decomposition is on the whole-network parameter vector, accumulated
# per parameter tensor (no flat copy of the model).
import math

import torch
import torch.nn.functional as F

# V2 names of the Research Task V2 gradient arms (umech_v2.py is their
# implementation; the two lists are checked against each other there).
V2_MODES = ('natural', 'v2_supervised_aligned', 'v2_natural_orthogonal',
            'v2_random_orthogonal', 'v2_remove_conflict', 'v2_magnitude_regulated')
GRAD_MODES = ('natural', 'aligned', 'aligned_normmatch', 'orthogonal',
              'random_orthogonal', 'conflict_remove', 'ratio_hold',
              'ratio_hold_ref') + tuple(m for m in V2_MODES if m != 'natural')
TARGET_MODES = ('teacher', 'voxel_permute', 'soft', 'gt', 'q1_fix50',
                'q3_degrade', 'q4a_boundary', 'q4b_interior')
LR_MODES = ('native', 'restart_poly', 'const')
# Anisotropic boundary half-width of the pseudo-label regions: 1 slice (z,
# 2.5 mm of the resampled spacing) x 2 pixels (y, x, 1.25 mm).
BAND_KERNEL = (3, 5, 5)
BAND_PADDING = (1, 2, 2)
GROUPS = ('enc1', 'enc2', 'enc3', 'enc4', 'bottleneck',
          'dec4', 'dec3', 'dec2', 'dec1', 'head')
GROUP_OF = {'shallow_encoder': ('enc1', 'enc2'), 'deep_encoder': ('enc3', 'enc4'),
            'bottleneck': ('bottleneck',), 'decoder': ('dec4', 'dec3', 'dec2', 'dec1'),
            'head': ('head',)}
DEGENERATE = 'degenerate'


def _in(value, allowed, name):
    if value not in allowed:
        raise ValueError(f'{name}={value!r} not in {allowed}')
    return value


def layer_group(name):
    """Parameter tensor -> network part (unet_3D_wtcls naming)."""
    n = name.replace('module.', '')
    for part in ('conv1', 'conv2', 'conv3', 'conv4', 'center'):
        if n.startswith(f'encoder.{part}.'):
            return 'bottleneck' if part == 'center' else 'enc' + part[-1]
    for k in (4, 3, 2, 1):
        if n.startswith(f'decoder.up_concat{k}.'):
            return f'dec{k}'
    if n.startswith('classifier.'):
        return 'head'
    return 'other'


# ---------------------------------------------------------------------------
# Targets: statistics of what an intervention did
# ---------------------------------------------------------------------------

def foreground_boundary(pseudo, valid):
    """True on valid voxels with a FOREGROUND pseudo-label whose anisotropic
    neighbourhood (BAND_KERNEL) contains a voxel of another class. Invalid
    voxels count as a distinct class, so a region touching padding or a cut-out
    is a boundary there."""
    out = []
    for lab, ok in zip(pseudo.long(), valid.bool()):
        nclass = int(lab.max().item()) + 2            # 0..C-1 plus "invalid"
        lab = torch.where(ok, lab, torch.full_like(lab, nclass - 1))
        onehot = F.one_hot(lab, nclass).permute(3, 0, 1, 2).unsqueeze(0).float()
        other = F.max_pool3d(1.0 - onehot, BAND_KERNEL, stride=1,
                             padding=BAND_PADDING)
        touches = other.squeeze(0).gather(0, lab.unsqueeze(0)).squeeze(0) > 0
        out.append(ok & (lab > 0) & (lab < nclass - 1) & touches)
    return torch.stack(out)


def connected_components(mask):
    """Foreground connected components per sample of a bool [B, D, H, W] mask
    (26-connectivity, scipy on the CPU). Only for sampled diagnostic steps."""
    from scipy import ndimage
    m = mask.detach().cpu().numpy() > 0
    return [int(ndimage.label(m[b], structure=ndimage.generate_binary_structure(3, 3))[1])
            for b in range(m.shape[0])]


def target_change_stats(pseudo, new, valid, selected, nclass, gt=None,
                        ignore=255, components=False):
    """Counts (summed over the batch) that say how far a target intervention
    moved the training targets; one device sync. Label-free part always; the
    GT-verified part only when `gt` is given; component counts when asked.

    sel_*_c{k}: selected-voxel mass carrying target class k, before / after."""
    c = int(nclass)
    v = valid.bool()
    s = selected.bool() & v
    pb = pseudo.long()
    nb = new.long()
    changed = (new != pseudo) & v
    fg_before = v & (pb > 0)
    names = ['n_valid', 'n_selected', 'n_changed', 'n_fg_before', 'n_fg_changed']
    vals = [v.sum(), s.sum(), changed.sum(), fg_before.sum(), (changed & fg_before).sum()]
    out = {}
    if gt is not None:
        usable = v & (gt != ignore)
        su = usable & selected.bool()
        names += ['n_usable', 'n_sel_usable', 'n_all_correct_before',
                  'n_all_correct_after', 'n_sel_correct_before', 'n_sel_correct_after']
        vals += [usable.sum(), su.sum(), (usable & (pb == gt)).sum(),
                 (usable & (nb == gt)).sum(), (su & (pb == gt)).sum(),
                 (su & (nb == gt)).sum()]
    device = pseudo.device
    n_basic = len(vals)
    vec = torch.stack([x.long() for x in vals] if vals else [torch.zeros((), device=device, dtype=torch.long)])
    parts = [vec]
    for tag, lab in (('before', pb), ('after', nb)):
        parts.append(torch.bincount(lab[s], minlength=c))
        parts.append(torch.bincount(lab[v], minlength=c))
    if components:
        parts.append(torch.tensor([sum(connected_components(fg_before)),
                                   sum(connected_components(v & (nb > 0))),
                                   (foreground_boundary(pb, v) & fg_before).sum(),
                                   (foreground_boundary(nb, v) & v & (nb > 0)).sum()],
                                  device=device, dtype=torch.long))
        names += ['n_comp_before', 'n_comp_after', 'n_fg_boundary_before',
                  'n_fg_boundary_after']
    flat = torch.cat([p.reshape(-1) for p in parts]).tolist()
    out = dict(zip(names[:n_basic], flat[:n_basic]))
    k = n_basic
    for tag in ('before', 'after'):
        for cid in range(c):
            out[f'sel_{tag}_c{cid}'] = flat[k]
            k += 1
        for cid in range(c):
            out[f'pl_{tag}_c{cid}'] = flat[k]
            k += 1
    if components:
        out.update(dict(zip(names[n_basic:], flat[k:k + 4])))
    return out


def soft_target_stats(probs, valid, pseudo):
    """Soft (probability) targets against their own argmax: mean max-probability
    and KL(one-hot || soft) per valid voxel, i.e. how far the soft target is
    from the hard one. probs is [B, C, ...], pseudo / valid are [B, ...]."""
    p = probs.detach().float()
    v = valid.bool()
    top = p.max(dim=1).values
    logp = p.clamp_min(1e-12).log()
    onehot = F.one_hot(pseudo.long(), p.shape[1]).permute(0, 4, 1, 2, 3).to(p.dtype)
    kl = (onehot * (onehot.clamp_min(1e-12).log() - logp)).sum(dim=1)
    return {'soft_max_prob': float(top[v].mean().item()),
            'soft_kl_hard': float(kl[v].mean().item())}


# ---------------------------------------------------------------------------
# Targets: the interventions
# ---------------------------------------------------------------------------

def voxel_permute(pseudo, valid, generator=None):
    """Per sample: shuffle the pseudo-labels over the VALID voxels.

    The class histogram of every volume is preserved exactly and the invalid
    voxels are untouched; what goes is the spatial organisation. Deterministic
    for a given generator state."""
    out = pseudo.clone()
    for b in range(pseudo.shape[0]):
        idx = torch.nonzero(valid[b].reshape(-1), as_tuple=False).squeeze(1)
        n = idx.numel()
        if n < 2:
            continue
        perm = torch.randperm(n, generator=generator, device=pseudo.device)
        flat = out[b].reshape(-1)
        flat[idx] = flat[idx[perm]]
    return out


def _wrong_mask(pseudo, gt, selected, ignore=255):
    """Selected voxels with usable ground truth on which the pseudo-label is wrong."""
    usable = selected.bool() & (gt != ignore)
    return usable & (pseudo != gt)


def q1_fix50(pseudo, gt, selected, generator, ignore=255):
    """Keep the selection; replace a random half of the WRONG selected voxels
    by the ground truth. Nothing else moves. Returns (new targets, fixed mask)."""
    wrong = _wrong_mask(pseudo, gt, selected, ignore)
    keep = torch.rand(pseudo.shape, generator=generator, device=pseudo.device) < 0.5
    fix = wrong & keep
    return torch.where(fix, gt, pseudo), fix


def _capped_count(pseudo, gt, selected, pool, factor, max_pool_frac, ignore=255):
    """Per sample: min(factor x natural wrong count, max_pool_frac x pool)."""
    correct_fg = selected.bool() & (gt != ignore) & (pseudo == gt) & (pseudo > 0)
    n_pool = (correct_fg & pool).flatten(1).sum(1).float()
    n_wrong = _wrong_mask(pseudo, gt, selected, ignore).flatten(1).sum(1).float()
    return torch.minimum(factor * n_wrong, max_pool_frac * n_pool).floor()


def _corrupt(pseudo, gt, selected, top2, pool, n_add, generator, ignore=255):
    """Flip, per sample, n_add voxels of the candidate pool (correct selected
    FOREGROUND voxels inside `pool`) to the teacher's second choice."""
    correct_fg = selected.bool() & (gt != ignore) & (pseudo == gt) & (pseudo > 0)
    cand = correct_fg & pool
    n_add = torch.as_tensor(n_add, device=pseudo.device).reshape(-1)
    out = pseudo.clone()
    flipped = torch.zeros_like(pseudo, dtype=torch.bool)
    for b in range(pseudo.shape[0]):
        idx = torch.nonzero(cand[b].reshape(-1), as_tuple=False).squeeze(1)
        k = min(int(n_add[b].item()), idx.numel())
        if k <= 0:
            continue
        pick = torch.randperm(idx.numel(), generator=generator,
                              device=pseudo.device)[:k]
        sel = idx[pick]
        out[b].reshape(-1)[sel] = top2[b].reshape(-1)[sel]
        flipped[b].reshape(-1)[sel] = True
    return out, flipped


def q3_degrade(pseudo, gt, selected, top2, generator, factor=2.0,
               max_pool_frac=0.5, ignore=255):
    """Controlled degradation: add `factor` x the natural number of wrong
    selected voxels (per sample), taken from the correct selected FOREGROUND
    voxels anywhere in the organ and sent to the teacher's second choice. Capped
    at `max_pool_frac` of the pool, so a teacher that is already right on a
    volume is not 'degraded' there."""
    pool = pseudo > 0
    n_add = _capped_count(pseudo, gt, selected, pool, factor, max_pool_frac, ignore)
    return _corrupt(pseudo, gt, selected, top2, pool, n_add, generator, ignore)


def q4_boundary_interior(pseudo, gt, selected, top2, generator, region,
                         factor=2.0, max_pool_frac=0.5, ignore=255):
    """Same rule for both members of a matched pair: the number of flipped
    voxels is the smaller of what the boundary pool and the interior pool can
    give up, so boundary and interior corruptions are count-matched by
    construction (same teacher state). region = 'boundary' | 'interior'."""
    _in(region, ('boundary', 'interior'), 'region')
    band = foreground_boundary(pseudo, gt != ignore)
    pools = {'boundary': band, 'interior': (pseudo > 0) & ~band}
    n = {k: _capped_count(pseudo, gt, selected, p, factor, max_pool_frac, ignore)
         for k, p in pools.items()}
    n_add = torch.minimum(n['boundary'], n['interior'])
    return _corrupt(pseudo, gt, selected, top2, pools[region], n_add, generator,
                    ignore)


# ---------------------------------------------------------------------------
# Feature consistency (no class targets)
# ---------------------------------------------------------------------------

def feature_consistency_loss(f_student, f_teacher, valid, downsample=16):
    """Mean squared distance between the per-voxel L2-normalised bottleneck
    features of the student (strong view) and of the detached teacher (weak
    view), over the feature cells whose voxels are all valid. Normalising per
    voxel keeps the feature norm from dominating the loss; the result is the
    mean over cells of 2 - 2 cos, i.e. in [0, 4] like a per-voxel loss."""
    fs = F.normalize(f_student.float(), dim=1)
    ft = F.normalize(f_teacher.detach().float(), dim=1)
    d2 = (fs - ft).pow(2).sum(dim=1)                     # B,d,h,w in [0, 4]
    cell = F.avg_pool3d(valid.bool().float().unsqueeze(1), downsample,
                        stride=downsample).squeeze(1) > 1.0 - 1e-6
    n = cell.sum()
    zero = f_student.sum() * 0.0
    if int(n.item()) == 0:
        return zero, {'feat_sim': float('nan'), 'feat_var': float('nan')}
    sim = (fs * ft).sum(dim=1)
    centred = fs.permute(0, 2, 3, 4, 1)[cell]           # N, C: spread of the student features
    stats = {'feat_sim': float(sim[cell].mean().item()),
             'feat_var': float(centred.var(dim=0).mean().item())}
    return (d2 * cell).sum() / n, stats


# ---------------------------------------------------------------------------
# Gradient: reductions, statistics, composition
# ---------------------------------------------------------------------------

def _tensor_of(grads):
    for t in grads:
        if t is not None:
            return t
    return None


def _reductions(a_list, b_list):
    """(||a||^2, ||b||^2, <a, b>) over all tensors, accumulated in double on
    the tensors' device. Entries may be None (parameter without a gradient)."""
    ref = _tensor_of(a_list) if _tensor_of(a_list) is not None else _tensor_of(b_list)
    if ref is None:
        return 0.0, 0.0, 0.0
    acc = torch.zeros(3, dtype=torch.float64, device=ref.device)
    for a, b in zip(a_list, b_list):
        if b is None:
            continue
        bd = b.detach().double()
        u2 = bd.pow(2).sum()
        if a is None:
            acc[1] += u2
            continue
        ad = a.detach().double()
        acc[0] += ad.pow(2).sum()
        acc[1] += u2
        acc[2] += (ad * bd).sum()
    return acc.tolist()


def _derive(s2, u2, d):
    ns, nu = math.sqrt(max(s2, 0.0)), math.sqrt(max(u2, 0.0))
    perp2 = max(u2 - d * d / s2, 0.0) if s2 > 0 else u2
    return {
        'grad_norm_l': ns, 'grad_norm_u': nu,
        'grad_ratio_u_l': nu / ns if ns > 0 else float('nan'),
        'grad_share_u': u2 / (s2 + u2) if (s2 + u2) > 0 else float('nan'),
        'grad_cos_lu': d / (ns * nu) if ns > 0 and nu > 0 else float('nan'),
        'grad_cross': 2.0 * d,                      # the cross term 2 g_s^T h_u
        'grad_norm_total': math.sqrt(max(s2 + u2 + 2.0 * d, 0.0)),
        'grad_norm_parallel': abs(d) / ns if ns > 0 else 0.0,
        'grad_norm_orth': math.sqrt(perp2),
        'grad_conflict': float(d < 0),
    }


def grad_stats(g_s, h_u):
    """Global magnitudes, ratio r = ||h_u|| / ||g_s||, squared-norm share rho
    (a share of gradient ENERGY, never a share of the update), cosine, cross
    term and the parallel / orthogonal norms."""
    return _derive(*_reductions(g_s, h_u))


def group_stats(named, g_s, h_u):
    """The same quantities per network part (GROUPS) plus the share of the U
    gradient energy that sits in each part."""
    acc = {g: [0.0, 0.0, 0.0] for g in GROUPS + ('other',)}
    for (name, _), a, b in zip(named, g_s, h_u):
        if b is None:
            continue
        tgt = acc[layer_group(name)]
        bd = b.detach().double()
        u2 = float(bd.pow(2).sum().item())
        tgt[1] += u2
        if a is not None:
            ad = a.detach().double()
            tgt[0] += float(ad.pow(2).sum().item())
            tgt[2] += float((ad * bd).sum().item())
    total_u = sum(v[1] for v in acc.values()) or 1.0
    out = {}
    for g, (s2, u2, d) in acc.items():
        ns, nu = math.sqrt(s2), math.sqrt(u2)
        out[f'gl_norm_s_{g}'] = ns
        out[f'gl_norm_u_{g}'] = nu
        out[f'gl_cos_{g}'] = d / (ns * nu) if ns > 0 and nu > 0 else float('nan')
        out[f'gl_conflict_{g}'] = float(d < 0 and nu > 0)
        out[f'gl_ushare_{g}'] = u2 / total_u
    return out


def adam_metric_cos(g_s, h_u, optimizer, named, eps=1e-8):
    """Cosine between g_s and h_u in Adam's own metric: after the
    per-parameter division by sqrt(v) + eps (current second-moment estimate,
    no momentum). Parameters without optimizer state are skipped."""
    state = optimizer.state
    num = den_s = den_u = 0.0
    for (name, p), a, b in zip(named, g_s, h_u):
        if a is None or b is None:
            continue
        v = state.get(p, {}).get('exp_avg_sq')
        if v is None:
            continue
        w = (v.detach().double() + eps).sqrt()
        ad, bd = a.detach().double() / w, b.detach().double() / w
        num += float((ad * bd).sum().item())
        den_s += float(ad.pow(2).sum().item())
        den_u += float(bd.pow(2).sum().item())
    ns, nu = math.sqrt(den_s), math.sqrt(den_u)
    return num / (ns * nu) if ns > 0 and nu > 0 else float('nan')


def u_dominant_fraction(g_s, h_u):
    """Fraction of the parameter elements where |h_u| > |g_s|."""
    n = dom = 0
    for a, b in zip(g_s, h_u):
        if b is None:
            continue
        n += b.numel()
        if a is None:
            dom += b.numel()
        else:
            dom += int((b.detach().abs() > a.detach().abs()).sum().item())
    return dom / n if n else float('nan')


def scaled_grads(k, grads):
    return [None if g is None else k * g for g in grads]


def _project_off(a_list, g_s, s2, dot):
    """a - (<a, g_s> / ||g_s||^2) g_s, tensor by tensor. A tensor without a
    supervised gradient has nothing to project off and is passed through."""
    return [x if g is None else None if x is None else x - (dot / s2) * g
            for x, g in zip(a_list, g_s)]


def compose_grads(mode, g_s, h_u, *, r_target=None, generator=None,
                  orth_rel_eps=1e-2):
    """Replace the weighted U gradient h_u by the gradient of the arm. Returns
    (h_tilde aligned with g_s, info); the caller forms g_s + h_tilde.

    aligned            ||h_u|| * g_s / ||g_s||            (direction -> supervised)
    aligned_normmatch  same direction, sized so that ||g_s + h~|| equals the
                       NATURAL combined norm of this step
    orthogonal         ||h_u|| * h_perp / ||h_perp||      (norm restored)
    random_orthogonal  ||h_u|| * z_perp / ||z_perp||, z ~ N(0, 1) carrying the
                       per-tensor norms of h_u, projected off g_s
    conflict_remove    h_perp when <g_s, h_u> < 0, else h_u (norm NOT restored)
    ratio_hold[_ref]   r_target * ||g_s|| / ||h_u|| * h_u (direction kept)

    A degenerate step is never amplified: without a usable direction the
    natural gradient is left in place and info['degenerate'] names the case."""
    _in(mode, GRAD_MODES, 'grad')
    if mode.startswith('v2_'):
        # Research Task V2: the unified GradientIntervention (imported here to
        # avoid a cycle: umech_v2 imports the reductions of this module). The V2
        # names carry the prefix so that no V1 composition is shadowed.
        from .umech_v2 import v2_compose
        return v2_compose(mode, g_s, h_u, r_target=r_target, generator=generator)
    s2, u2, d = _reductions(g_s, h_u)
    ns, nu = math.sqrt(max(s2, 0.0)), math.sqrt(max(u2, 0.0))
    info = _derive(s2, u2, d)
    info['degenerate'] = ''
    if mode == 'natural' or u2 == 0.0 or s2 == 0.0:
        info['degenerate'] = 'no_u' if u2 == 0.0 else ('no_s' if s2 == 0.0 else '')
        info.update(grad_norm_u_after=nu, grad_cos_after=info['grad_cos_lu'],
                    grad_norm_total_after=info['grad_norm_total'],
                    lambda_eff=1.0, norm_match_err=0.0, r_target=info['grad_ratio_u_l'])
        return list(h_u), info
    n_perp = math.sqrt(max(u2 - d * d / s2, 0.0))
    if mode == 'aligned':
        k = nu / ns
        h = [b if g is None else k * g for g, b in zip(g_s, h_u)]
        after = (nu, 1.0, ns + nu)
    elif mode == 'aligned_normmatch':
        alpha = info['grad_norm_total'] - ns
        k = alpha / ns
        h = [b if g is None else k * g for g, b in zip(g_s, h_u)]
        after = (abs(alpha), 1.0 if alpha >= 0 else -1.0, info['grad_norm_total'])
    elif mode == 'orthogonal':
        k = nu / n_perp if n_perp >= orth_rel_eps * nu else 1.0
        if k == 1.0:
            info['degenerate'] = DEGENERATE
        h = scaled_grads(k, _project_off(list(h_u), g_s, s2, d))
        after = (k * n_perp, 0.0, math.sqrt(max(s2 + (k * n_perp) ** 2, 0.0)))
    elif mode == 'random_orthogonal':
        # Per parameter tensor b: z_b ~ N(0, 1) carrying ||h_u,b||, projected off
        # that tensor's OWN g_s,b, then restored to ||h_u,b||. Every block ends
        # up orthogonal to its own g_s block, so the whole vector is orthogonal
        # to g_s and BOTH the block norms and the global norm are exactly those
        # of the natural U gradient (Gram-Schmidt never amplifies).
        h = []
        for a, b in zip(g_s, h_u):
            if b is None:
                h.append(None)
                continue
            zt = torch.randn(b.shape, generator=generator, device=b.device,
                             dtype=b.dtype)
            if a is None:
                h.append(zt)
                continue
            gs2 = a.detach().double().pow(2).sum()
            zd = (a.detach().double() * zt.double()).sum()
            coef = torch.where(gs2 > 0, zd / gs2, torch.zeros_like(gs2))
            h.append(zt - coef.to(zt.dtype) * a)
        live = [i for i, x in enumerate(h) if x is not None]
        ref = torch._foreach_norm([h_u[i].detach().double() for i in live])
        have = torch._foreach_norm([h[i].detach().double() for i in live])
        scale = [torch.where(r > 0, r / z, torch.zeros_like(r))
                 .to(h[i].dtype) for r, z, i in zip(ref, have, live)]
        for i, k_b in zip(live, scale):
            h[i] = h[i] * k_b
        final = torch._foreach_norm([h[i].detach().double() for i in live])
        rel = torch.stack([((f - r).abs() / r) if float(r) > 0 else torch.zeros((), device=f.device, dtype=f.dtype)
                           for f, r in zip(final, ref)])
        info['norm_match_err'] = float(rel.max().item()) if rel.numel() else 0.0
        _, _, zd_global = _reductions(g_s, h)
        info['proj_cos'] = zd_global / (ns * nu) if ns > 0 and nu > 0 else float('nan')
        k = 1.0
        after = (nu, info['proj_cos'], math.sqrt(max(s2 + u2 + 2.0 * zd_global, 0.0)))
    elif mode == 'conflict_remove':
        k = 1.0
        conflict = d < 0
        if conflict:
            h = _project_off(list(h_u), g_s, s2, d)
            info['removed_norm'] = abs(d) / ns
        else:
            h = list(h_u)
            info['removed_norm'] = 0.0
        info['intervened'] = float(conflict)
        after = (n_perp if conflict else nu,
                 0.0 if conflict else info['grad_cos_lu'],
                 math.sqrt(max(s2 + (n_perp ** 2 if conflict else u2), 0.0)))
    elif mode in ('ratio_hold', 'ratio_hold_ref'):
        if r_target is None:
            raise ValueError(f'{mode} needs r_target')
        k = float(r_target) * ns / nu
        h = scaled_grads(k, h_u)
        info['r_target'] = float(r_target)
        after = (k * nu, info['grad_cos_lu'],
                 math.sqrt(max(s2 + 2.0 * k * d + (k * nu) ** 2, 0.0)))
    else:                           # pragma: no cover
        raise ValueError(f'unknown grad mode {mode!r}')
    norm_after, cos_after, total_after = after
    if any(g is None and b is not None for g, b in zip(g_s, h_u)):
        # a block with a U gradient but no supervised one keeps its natural
        # gradient: take the closed forms off the actual tensors
        _, h2, dh = _reductions(g_s, h)
        norm_after = math.sqrt(h2)
        cos_after = dh / (ns * norm_after) if ns > 0 and norm_after > 0 else float('nan')
        total_after = math.sqrt(max(s2 + h2 + 2.0 * dh, 0.0))
    info['lambda_eff'] = k
    info.update(grad_norm_u_after=norm_after, grad_cos_after=cos_after,
                grad_norm_total_after=total_after)
    if 'norm_match_err' not in info:
        info['norm_match_err'] = abs(norm_after - nu) / nu if nu > 0 else 0.0
    return h, info


def write_grads(params, g_s, h):
    """p.grad <- g_s + h (in place where a gradient tensor already exists)."""
    for p, a, b in zip(params, g_s, h):
        if a is None and b is None:
            p.grad = None
            continue
        if a is None:
            new = b.detach().clone()
        elif b is None:
            new = a.detach().clone()
        else:
            new = a.detach() + b.detach()
        if p.grad is not None and p.grad.shape == new.shape:
            p.grad.detach().copy_(new)
        else:
            p.grad = new


def post_stats(g_s, h, h_u):
    """The same reductions on the tensors actually written (a check of the
    closed forms above): norms after, cos(g_s, h~), cos(h~, h_u)."""
    s2, h2, dh = _reductions(g_s, h)
    ns, nh = math.sqrt(s2), math.sqrt(h2)
    _, hu2, dold = _reductions(h, h_u)
    nu = math.sqrt(hu2)
    return {
        'post_norm_u': nh,
        'post_cos_s': dh / (ns * nh) if ns > 0 and nh > 0 else float('nan'),
        'post_cos_new_old': dold / (nh * nu) if nh > 0 and nu > 0 else float('nan'),
    }


def update_norm(params, before):
    """||theta_after - theta_before||_2 over all parameters."""
    total = 0.0
    for p, b in zip(params, before):
        total += float((p.detach().double() - b.double()).pow(2).sum().item())
    return math.sqrt(total)


# ---------------------------------------------------------------------------
# Learning-rate schedules after a fork
# ---------------------------------------------------------------------------

def lr_restart_poly(u, lr_peak, power=0.9):
    """lr_peak * (1 - u)^power over the post-fork segment, u in [0, 1]."""
    if not 0.0 <= float(u) <= 1.0:
        raise ValueError(f'progress must be in [0, 1], got {u}')
    return float(lr_peak) * (1.0 - float(u)) ** float(power)


def lr_mid_of_poly(lr, frac=0.5, power=0.9):
    """The native poly schedule's value at `frac` of training: the ONE
    representative mid-training learning rate every restart / hold uses."""
    return float(lr) * (1.0 - float(frac)) ** float(power)


# ---------------------------------------------------------------------------
# The two backward paths the loop can take (both leave g_s + h in p.grad)
# ---------------------------------------------------------------------------

def split_backward(loss_l, loss_u_weighted, named):
    """backward(L), snapshot, backward(w*U): returns (params, g_s, h_u) with
    p.grad == g_s + h_u == grad(L + w*U) (the losses have disjoint graphs)."""
    params = [p for _, p in named]
    loss_l.backward()
    g_s = [None if p.grad is None else p.grad.detach().clone() for p in params]
    if loss_u_weighted is not None and loss_u_weighted.requires_grad:
        loss_u_weighted.backward()              # autograd ACCUMULATES
    h_u = [None if p.grad is None
           else (p.grad.detach() - g if g is not None else p.grad.detach())
           for p, g in zip(params, g_s)]
    return params, g_s, h_u


def backward_intervene(harness, mode, loss_l, loss_u_weighted, ctx, probe=False):
    """Gradient intervention at THIS step: split the backward, compose the
    replacement U gradient, write g_s + h_tilde into p.grad. Returns
    (pre-intervention stats, intervention info [+ per-part stats when probe])."""
    named = ctx['named_params']
    params, g_s, h_u = split_backward(loss_l, loss_u_weighted, named)
    pre = grad_stats(g_s, h_u)
    r_target = harness.r_target(ctx) if mode in (
        'ratio_hold', 'ratio_hold_ref', 'v2_magnitude_regulated') else None
    h, info = compose_grads(mode, g_s, h_u, r_target=r_target,
                            generator=harness.intervention_generator(ctx))
    write_grads(params, g_s, h)
    if probe:
        info.update(group_stats(named, g_s, h_u))
        info.update(probe_stats(g_s, h_u, ctx, h))
        info.update(harness.probe_extra(g_s, h_u, ctx))
    return pre, info


def backward_split_probe(harness, loss_l, loss_u_weighted, ctx):
    """No intervention: the optimizer gradient stays g_s + h_u. Returns the
    global stats plus the per-part / Adam-metric diagnostics of this step."""
    named = ctx['named_params']
    _, g_s, h_u = split_backward(loss_l, loss_u_weighted, named)
    st = grad_stats(g_s, h_u)
    st.update(group_stats(named, g_s, h_u))
    st.update(probe_stats(g_s, h_u, ctx, h_u))
    st.update(harness.probe_extra(g_s, h_u, ctx))
    return st, st


def probe_stats(g_s, h_u, ctx, h):
    """Sampled-step extras: cosine in Adam's metric, the fraction of parameter
    elements where the U gradient dominates, and the composed-gradient check."""
    out = {'adam_cos_lu': adam_metric_cos(g_s, h_u, ctx['optimizer'],
                                          ctx['named_params']),
           'u_dominant_frac': u_dominant_fraction(g_s, h_u)}
    out.update(post_stats(g_s, h, h_u))
    return out
