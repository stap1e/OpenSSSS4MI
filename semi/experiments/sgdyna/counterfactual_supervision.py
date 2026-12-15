# Research Task SGDyna, Experiment A: counterfactual supervision gradient
# decomposition, at a FIXED training state.
#
# A label-carrying patch is put through the unlabelled pipeline of FixMatch
# (weak view -> EMA teacher -> hard pseudo-label and confidence gate; strong
# view -> student) WITHOUT looking at its ground truth; the ground truth is
# read only afterwards to build, on the SAME student logits, the gradient the
# true label would have produced and the pieces the pseudo-label gradient is
# made of. With one forward, binary cross-entropy weights and the common
# denominator Z = |valid voxels|:
#
#   g_full    = sum_v J_v^T (p_v - y_v) / Z                       (A1)
#   g_sel     = sum_v m_v J_v^T (p_v - y_v) / Z                   (A2, masked GT CE)
#   g_pseudo  = sum_v m_v J_v^T (p_v - yhat_v) / Z                (A3, masked pseudo CE)
#   g_missing = sum_v (1 - m_v) J_v^T (p_v - y_v) / Z             (A4)
#   g_error   = sum_v m_v J_v^T (y_v - yhat_v) / Z                (A5)
#     g_full = g_sel + g_missing ;  g_pseudo = g_sel + g_error
# and with the four disjoint voxel regions
#   A selected & teacher correct, B selected & teacher wrong,
#   C rejected & teacher correct, D rejected & teacher wrong
#     g_full = g_A + g_B + g_C + g_D ;  g_pseudo = g_A + g_B(PL)
# (A6: GT CE on a random class-matched mask; A7: full GT Dice; A8: the
# training CE+Dice loss; A9: the U gradient exactly as the loop forms it.)
#
# Sources are never mixed: L = the 10 labelled training cases (supervised
# before), H = the 10 hidden-GT cases (never in training), V = validation
# cases (pure diagnostic; never a training gradient).
import math
import itertools
import os

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from semi.experiments.common.supervised_loss_adapter import weighted_supervised_loss
from semi.experiments.sgdyna import config as C
from semi.experiments.sgdyna import offline_common as O
from semi.experiments.common.u_data import read_split

REGIONS = ('A', 'B', 'C', 'D')
CANDIDATES = ('full', 'selected', 'pseudo', 'missing', 'error', 'rand', 'dice', 'ce_dice', 'fixmatch')


def random_class_matched_mask(gt, vox, sel, nclass, gen):
    """A6: within every TRUE class, as many voxels as the confidence gate
    selected of that class, drawn uniformly at random (same class histogram,
    foreground / background ratio, voxel count and denominator as A2)."""
    score = torch.rand(gt.shape, generator=gen, device=gt.device)
    mask = torch.zeros_like(vox)
    for c in range(int(nclass)):
        cand = vox & (gt == c)
        n_c = int((sel & cand).sum().item())
        if n_c == 0 or int(cand.sum().item()) == 0:
            continue
        thr = torch.topk(score[cand], n_c).values.min()       # the n_c largest scores
        mask |= cand & (score >= thr)
    return mask


def batch_counterfactual(model, model_ema, ub, params, nclass, tau, seed, gen, den, parts=None):
    """The decomposition of one batch of 1-4 crops. With parts > 1 the batch is
    computed on consecutive slices (default: one crop per slice) with the
    WHOLE-batch denominators, which keeps every term EXACTLY additive; each
    slice keeps its own fixed dropout seed and ONE retained forward."""
    img_w, img_s, ignore, gt = ub['img_w'], ub['img_s'], ub['ignore'], ub['gt']
    model.train()
    with torch.no_grad():
        probs = model_ema(img_w).float().softmax(dim=1)   # the teacher, before any GT is read
    conf, pseudo = probs.max(dim=1)
    valid = ignore != 255
    gt_v = gt != 255
    vox = valid & gt_v
    sel = (conf >= tau) & valid                           # the FixMatch gate of the loop
    correct = pseudo == gt
    region = dict(A=sel & vox & correct, B=sel & vox & ~correct,
                  C=~sel & vox & correct, D=~sel & vox & ~correct)
    z_fix, z = int(valid.sum().item()), int(vox.sum().item())
    gt_c = gt.clamp(0, nclass - 1)
    rand = random_class_matched_mask(gt, vox, sel, nclass, gen)
    n = img_s.shape[0]
    parts = parts or n
    per = int(math.ceil(n / parts))
    cuts = [slice(a, min(a + per, n)) for a in range(0, n, per)]
    d_ce = max(float(gt_v.sum().item()), 1.0)             # w.sum() of the binary-weight training CE
    act = []
    if len(cuts) > 1:
        totals = []
        for j, sl in enumerate(cuts):                     # whole-batch Dice masses, same dropout seeds
            torch.manual_seed(seed * 100 + j)
            with torch.no_grad():
                totals.append(O._dice_totals(model(img_s[sl]).float().softmax(1), gt[sl], nclass))
        act = [c for c in range(nclass - 1) if sum(t[c][2] for t in totals) > 0]
    g, preds = {}, []

    def G(loss, last=False):
        return torch.autograd.grad(loss, params, retain_graph=not last, allow_unused=True)

    def put(name, grad):
        g[name] = grad if name not in g else O.gadd(g[name], grad)

    for j, sl in enumerate(cuts):
        torch.manual_seed(seed * 100 + j)                 # the student's dropout realization
        pred = model(img_s[sl])                           # the ONE forward of this slice
        ce_gt = F.cross_entropy(pred, gt_c[sl], reduction='none')
        ce_pl = F.cross_entropy(pred, pseudo[sl], reduction='none')

        def masked(ce, m):
            return (ce * (m[sl] & vox[sl]).float()).sum() / max(z, 1)

        put('A', G(masked(ce_gt, region['A'])))
        put('B', G(masked(ce_gt, region['B'])))
        put('C', G(masked(ce_gt, region['C'])))
        put('D', G(masked(ce_gt, region['D'])))
        put('full_direct', G(masked(ce_gt, vox)))
        put('pseudo_direct', G(masked(ce_pl, sel)))
        put('rand', G(masked(ce_gt, rand)))
        put('B_pl', G(masked(ce_pl, region['B'])))
        # the training supervised loss on this patch (binary weights, as the loop)
        if len(cuts) == 1:
            ce_all, dice, _ = weighted_supervised_loss(pred, gt[sl], torch.ones_like(gt[sl], dtype=pred.dtype),
                                                        ce_denominator=den, ignore_index=255)
        else:
            ce_all = (ce_gt * gt_v[sl].float()).sum() / d_ce
            p = pred.float().softmax(1)
            terms = []
            for c in act:                                 # this slice's share of the batch gradient
                i_c, p_c, g_c = (sum(t[c][k] for t in totals) for k in range(3))
                gt_c1 = (gt[sl] == c + 1) & gt_v[sl]
                i_j = (p[:, c + 1] * gt_c1).sum()
                p_j = (p[:, c + 1] * gt_v[sl]).sum()
                dv = p_c + g_c + O.EPS_DICE
                terms.append(-2.0 * i_j / dv + (2.0 * i_c + O.EPS_DICE) * p_j / dv ** 2)
            dice = torch.stack(terms).mean() if terms else pred.sum() * 0.0
        put('dice', G(dice))
        put('ce_dice', G((ce_all + dice) / 2.0))
        put('fixmatch', G((ce_pl * sel[sl].float()).sum() / max(z_fix, 1), last=True))   # A9 as the loop
        preds.append(pred.detach())
    del probs
    pred = torch.cat(preds)
    g['selected'] = O.gadd(g['A'], g['B'])
    g['missing'] = O.gadd(g['C'], g['D'])
    g['error'] = O.gadd(g['pseudo_direct'], g['selected'], 1.0, -1.0)
    g['full'] = g['full_direct']
    g['pseudo'] = g['pseudo_direct']
    O.release_graph_caches(model)
    vox_stats = voxel_stats(pred, conf, pseudo, valid, gt_v, vox, sel, correct, region, gt_c, nclass,
                            z_fix, z, gt)
    loss_fix = float((F.cross_entropy(pred, pseudo, reduction='none') * sel.float()).sum().item()
                     / max(z_fix, 1))
    return g, vox_stats, dict(loss_fix=loss_fix)


def voxel_stats(pred, conf, pseudo, valid, gt_v, vox, sel, correct, region, gt_c, nclass, z_fix, z, gt):
    p = pred.float().softmax(dim=1)
    eye = F.one_hot(gt_c, nclass).permute(0, 4, 1, 2, 3).float()
    eye_pl = F.one_hot(pseudo, nclass).permute(0, 4, 1, 2, 3).float()
    r_gt, r_pl = (p - eye).norm(dim=1), (p - eye_pl).norm(dim=1)       # per voxel
    n_vox = max(z, 1)
    has = int((sel & vox).sum())
    out = dict(
        n_valid=z_fix, n_vox=z, n_ignore_mismatch=int((valid ^ gt_v).sum().item()),
        n_selected=has,
        voxel_coverage=has / n_vox,
        residual_coverage=float(r_gt[sel & vox].sum().item()) / max(float(r_gt[vox].sum().item()), 1e-12),
        teacher_acc_vox=float(correct[vox].float().mean().item()),
        teacher_acc_selected=float(correct[sel & vox].float().mean().item()) if has else float('nan'),
        fg_fraction_vox=float((vox & (gt > 0)).sum().item()) / n_vox,
        mean_conf_vox=float(conf[vox].mean().item()),
        mean_conf_selected=float(conf[sel & vox].mean().item()) if has else float('nan'),
        sum_residual_gt_vox=float(r_gt[vox].sum().item()),
        sum_residual_pl_selected=float(r_pl[sel & vox].sum().item()) if has else 0.0,
        sum_residual_gt_selected=float(r_gt[sel & vox].sum().item()) if has else 0.0)
    for r in REGIONS:
        m = region[r]
        nn = int(m.sum().item())
        out[f'n_{r}'] = nn
        out[f'fgfrac_{r}'] = float((m & (gt > 0)).sum().item()) / nn if nn else float('nan')
        out[f'resgt_{r}'] = float(r_gt[m].sum().item())
        out[f'respl_{r}'] = float(r_pl[m].sum().item())
    return out


def gradient_metrics(g):
    """Recovery metrics and the identity checks (all on the same forward)."""
    nf = O.gnorm(g['full'])
    row = {}
    for name in CANDIDATES + ('B_pl',):
        row[f'norm_{name}'] = O.gnorm(g[name])
    row['norm_A'] = O.gnorm(g['A'])
    np_ = row['norm_pseudo']
    row.update(
        norm_ratio=np_ / nf if nf > 0 else float('nan'),
        direction_recovery=O.gcos(g['pseudo'], g['full']),
        projection_recovery=O.gdot(g['pseudo'], g['full']) / nf ** 2 if nf > 0 else float('nan'),
        relative_gradient_error=O.gnorm(O.gadd(g['pseudo'], g['full'], 1.0, -1.0)) / nf if nf > 0 else float('nan'),
        dot_missing_error=O.gdot(g['missing'], g['error']),
        cos_missing_error=O.gcos(g['missing'], g['error']),
        cosine_selected_full=O.gcos(g['selected'], g['full']),
        cosine_missing_full=O.gcos(g['missing'], g['full']),
        cosine_error_full=O.gcos(g['error'], g['full']),
        cosine_rand_full=O.gcos(g['rand'], g['full']),
        cosine_rand_selected=O.gcos(g['rand'], g['selected']),
        cosine_dice_full=O.gcos(g['dice'], g['full']),
        cosine_pseudo_dice=O.gcos(g['pseudo'], g['dice']),
        cosine_pseudo_ce_dice=O.gcos(g['pseudo'], g['ce_dice']),
        # identities of the decomposition (relative to ||g_full||)
        err_full_regions=O.gnorm(O.gadd(g['full'], O.gadd(O.gadd(g['A'], g['B']), O.gadd(g['C'], g['D'])), 1, -1)) / nf,
        err_full_split=O.gnorm(O.gadd(g['full'], O.gadd(g['selected'], g['missing']), 1, -1)) / nf,
        err_pseudo_split=O.gnorm(O.gadd(g['pseudo'], O.gadd(g['selected'], g['error']), 1, -1)) / max(np_, 1e-12),
        err_full_minus_pseudo=O.gnorm(O.gadd(O.gadd(g['full'], g['pseudo'], 1, -1),
                                              O.gadd(g['missing'], g['error'], 1, -1), 1, -1)) / nf,
        # A9: the loop's own U gradient against A3
        err_fixmatch_vs_pseudo=O.gnorm(O.gadd(g['fixmatch'], g['pseudo'], 1, -1)) / max(np_, 1e-12),
        # A8: the training loss against (CE + Dice) / 2
        err_ce_dice=O.gnorm(O.gadd(g['ce_dice'], O.gadd(O.gscale(0.5, g['full']), O.gscale(0.5, g['dice'])), 1, -1))
        / max(O.gnorm(g['ce_dice']), 1e-12))
    for r in REGIONS:
        row[f'norm_{r}'] = O.gnorm(g[r])
        row[f'cosine_{r}_full'] = O.gcos(g[r], g['full'])
        row[f'projection_{r}'] = O.gdot(g[r], g['full']) / nf ** 2 if nf > 0 else float('nan')
    row['projection_B_pl'] = O.gdot(g['B_pl'], g['full']) / nf ** 2 if nf > 0 else float('nan')
    row['cosine_B_pl_full'] = O.gcos(g['B_pl'], g['full'])
    row['cosine_B_pl_B'] = O.gcos(g['B_pl'], g['B'])
    return row


def utility_dots(g, g_v):
    """First-order diagnostic alignment with the validation gradient g_V
    (plain-SGD local risk change; never used for any update or selection)."""
    nv = O.gnorm(g_v)
    row = {}
    for name in ('full', 'selected', 'pseudo', 'missing', 'error', 'rand', 'dice', 'ce_dice',
                 'A', 'B', 'C', 'D', 'B_pl'):
        row[f'dot_{name}_v'] = O.gdot(g[name], g_v)
        n = O.gnorm(g[name])
        row[f'cos_{name}_v'] = row[f'dot_{name}_v'] / (n * nv) if nv > 0 and n > 0 else float('nan')
    return row


# ---------------------------------------------------------------------------
# set level: gradient diversity preservation (8.5) of the paired matrices
# ---------------------------------------------------------------------------

def _top_basis(x, r):
    """Top-r principal directions of the rows of x [K, P] as an ORTHONORMAL
    [r, P] matrix (right singular vectors), from the K x K Gram matrix of the
    centered rows: the P x P covariance is never formed."""
    xc = x - x.mean(0, keepdim=True)
    g = xc.double() @ xc.double().T
    ev, u = torch.linalg.eigh(g)
    ev, u = ev.flip(0), u.flip(1)
    return ((u[:, :r] / ev[:r].clamp_min(1e-300).sqrt()).T @ xc.double()).float()


def set_diversity(sets, r=5):
    """Paired matrices on the same batches: effective rank, spectrum, principal
    subspace overlap (top-r centered directions), mean-gradient alignment and
    held-out subspace recovery (first half of the batches defines the GT
    subspace, the second half is projected on it)."""
    out = {}
    for name, flat in sets.items():
        gs = O.GradientSet([f for f in flat])
        ev, tr = gs.spectrum(centered=True)
        evu, tru = gs.spectrum(centered=False)
        n = gs.k
        out[name] = dict(eff_rank=O.eff_rank(ev), norm_eff_rank=O.eff_rank(ev) / (n - 1),
                         cov_trace=tr, top1_share=ev[0] / tr if tr > 0 else float('nan'),
                         top5_share=sum(ev[:5]) / tr if tr > 0 else float('nan'),
                         uncentered_eff_rank=O.eff_rank(evu), second_moment_trace=tru,
                         mean_norm=float(gs.mean().norm()),
                         mean_sq_over_trace=float(gs.mean().pow(2).sum()) / tru if tru > 0 else float('nan'),
                         coherence=O.coherence([f for f in flat]),
                         spectrum=[e / tr if tr > 0 else float('nan') for e in ev[:8]],
                         n=n)
    names = list(sets)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            ba, bb = _top_basis(O.GradientSet(sets[a]).X, r), _top_basis(O.GradientSet(sets[b]).X, r)
            ov = float((ba @ bb.T).pow(2).sum()) / r
            ma = O.GradientSet(sets[a]).mean()
            mb = O.GradientSet(sets[b]).mean()
            out[f'overlap_{a}_{b}'] = dict(principal_overlap_top5=ov,
                                          mean_cosine=O.cos(ma, mb),
                                          mean_norm_ratio=float(ma.norm() / mb.norm()))
    # held-out recovery: basis from the first half of the GT gradients
    half = len(sets['full']) // 2
    ref = O.GradientSet(sets['full'][:half])
    basis, _, rank = O.subspace_basis(ref, 1e-6)
    for name, flat in sets.items():
        gs = O.GradientSet(flat[half:])
        res = O.novelty(basis, gs)
        res_c = O.novelty(basis, O.GradientSet([f - f.mean(0) for f in flat[half:]]))
        out[name].update(heldout_recovery=1 - O.d_share(res, flat[half:]),
                         heldout_centered_recovery=1 - O.d_share(res_c, flat[half:]),
                         reference_numerical_rank=rank, reference_samples=half)
    return out


# ---------------------------------------------------------------------------
# conflict origin (section 14): another labelled batch is the reference
# ---------------------------------------------------------------------------

def conflict_origin(g, g_ref):
    """Signs of <g_ref, .> for the full GT, the masked GT and the masked pseudo
    gradient, and the additive decomposition of the change into the filtering
    stage (full -> masked GT) and the class-target stage (masked GT -> masked PL)."""
    dot = {k: O.gdot(g[k], g_ref) for k in ('full', 'selected', 'pseudo')}
    a = O.gdot(O.gadd(g['selected'], g['full'], 1, -1), g_ref)      # - g_missing
    b = O.gdot(O.gadd(g['pseudo'], g['selected'], 1, -1), g_ref)    # + g_error
    return dict(ref_norm=O.gnorm(g_ref), dot_ref_full=dot['full'], dot_ref_masked_gt=dot['selected'],
                dot_ref_masked_pl=dot['pseudo'], stage_filtering=a, stage_class_target=b,
                sign_full=int(dot['full'] < 0), sign_masked_gt=int(dot['selected'] < 0),
                sign_masked_pl=int(dot['pseudo'] < 0),
                identity=abs(dot['pseudo'] - dot['full'] - a - b) / max(abs(dot['full']), 1e-12),
                ref_dot_missing=-a, ref_dot_error=b)


def run(checkpoint, cfg, args, n_batches=None, bs=2, out_dir=None):
    """Experiment A at one checkpoint. Returns (batch rows, region rows, set rows)."""
    label, epoch, fname = checkpoint
    n_batches = n_batches or C.PAIRED_GRADIENT_BATCHES
    out_dir = out_dir or O.OFFLINE_DIR
    nclass = int(cfg['cfg']['nclass'])
    tau = float(cfg['cfg']['conf_thresh'])
    den = getattr(args, 'loss_denominator_control', None) or 'retained_mean'
    ck, model, model_ema = O.load_state(os.path.join(C.REF_DIR, fname), nclass)
    params = list(model.named_parameters())
    names = [p for _, p in params]
    labelled = read_split(O.BASE_DIR, 'train_l')
    sources = dict(L=labelled[:int(args.labelnum)], H=labelled[int(args.labelnum):],
                   V=read_split(O.BASE_DIR, 'val'))
    # the diagnostic gradient of the validation risk (first-order dot products only)
    val = O.validation_crops(cfg, args, 4, bs, seed=11)
    g_v = None
    for vb in val:
        g = O.split_sup_grad(model, dict(img=vb['img'].cuda(), mask=vb['mask'].cuda()), names,
                             nclass, seed=3000)
        g_v = g if g_v is None else O.gadd(g_v, g)
    g_v = O.gscale(1.0 / len(val), g_v)
    # reference supervised gradients for the conflict-origin analysis: OTHER
    # labelled batches than any diagnostic source batch
    refs = O.labeled_batches(cfg, args, n_batches, 4, seed=4242)
    batch_rows, region_rows = [], []
    gen = torch.Generator(device='cuda')
    t0 = O.time.time()
    for src, names_src in sources.items():
        ubs = O.gt_unlabeled_batches(args, cfg, names_src, n_batches, bs, seed={'L': 101, 'H': 102, 'V': 103}[src])
        sets = {'full': [], 'masked_gt': [], 'masked_pl': []}
        for k, ub in enumerate(ubs):
            gen.manual_seed(7919 * k + 17 + {'L': 0, 'H': 1000, 'V': 2000}[src])
            ub = O.to_u(ub)
            g, vs, ls = batch_counterfactual(model, model_ema, ub, names, nclass, tau, 2000 + k, gen, den)
            row = dict(ckpt=label, epoch=epoch, source=src, batch=k, **vs, **gradient_metrics(g),
                       **utility_dots(g, g_v), loss_fixmatch=ls['loss_fix'])
            lb = refs[k]
            g_ref = O.split_sup_grad(model, O.to_l(lb), names, nclass, seed=5000 + k)
            row.update(conflict_origin(g, g_ref))
            batch_rows.append(row)
            for r in REGIONS:
                region_rows.append(dict(
                    ckpt=label, epoch=epoch, source=src, batch=k, region=r, n_voxels=vs[f'n_{r}'],
                    fraction=vs[f'n_{r}'] / max(vs['n_vox'], 1), fg_fraction=vs[f'fgfrac_{r}'],
                    sum_residual_gt=vs[f'resgt_{r}'], sum_residual_pl=vs[f'respl_{r}'],
                    norm_gt=row[f'norm_{r}'], cos_to_full=row[f'cosine_{r}_full'],
                    projection_to_full=row[f'projection_{r}'],
                    norm_pl=(row['norm_B_pl'] if r == 'B' else row['norm_A'] if r == 'A' else 0.0),
                    dot_v_gt=row[f'dot_{r}_v'], cos_v_gt=row[f'cos_{r}_v']))
            for name, key in (('full', 'full'), ('masked_gt', 'selected'), ('masked_pl', 'pseudo')):
                sets[name].append(O._flat(g[key]))
            del g, ub, g_ref
            torch.cuda.empty_cache()
        set_rows = set_diversity(sets)
        for key, val_ in set_rows.items():
            if key in sets:
                batch_rows.append(dict(ckpt=label, epoch=epoch, source=src, batch=-1, level='set',
                                       set=key, **val_, **{f'spectrum_{i}': e for i, e in enumerate(val_['spectrum'])}))
            else:
                a, b = next((x, y) for x, y in itertools.combinations(sets, 2)
                             if key == f'overlap_{x}_{y}')                      # the names contain underscores
                batch_rows.append(dict(ckpt=label, epoch=epoch, source=src, batch=-1, level='overlap',
                                       set=f'{a}|{b}', **val_))
        del ubs, sets
        O.log(f'A {label} {src}: {n_batches} batches, {O.time.time() - t0:.0f} s, peak '
              f'{torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GB')
    del ck, model, model_ema
    torch.cuda.empty_cache()
    return batch_rows, region_rows


def main(checkpoints=None, out_dir=None):
    cfg, args = O.ref_config()
    checkpoints = checkpoints or C.CHECKPOINTS
    out_dir = out_dir or O.OFFLINE_DIR
    for ck in checkpoints:
        path = os.path.join(out_dir, f'A_counterfactual_{ck[0]}.csv')
        if os.path.exists(path):
            O.log(f'A {ck[0]}: exists, skipped')
            continue
        rows, region_rows = run(ck, cfg, args, out_dir=out_dir)
        pd.DataFrame(rows).to_csv(path, index=False)
        pd.DataFrame(region_rows).to_csv(
            os.path.join(out_dir, f'A_regions_{ck[0]}.csv'), index=False)
        O.log(f'wrote {path}')


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--mem-gb', type=float, default=4.0)
    ap.add_argument('--checkpoints', default='')
    a = ap.parse_args()
    O.setup(a.device, a.mem_gb)
    cks = [c for c in C.CHECKPOINTS if not a.checkpoints or c[0] in a.checkpoints.split(',')]
    main(cks)
