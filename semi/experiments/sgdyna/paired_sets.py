# Research Task SGDyna, Experiment P: paired gradient sets on ONE state, for
# Figure 3 / Figure 4 and for the coherence summary (section 13.4), plus the
# light-weight data-variation decomposition of section 8.6 (middle checkpoint).
#
# All sets have the same number of members (32) and the same batch size (2
# crops), on the same model state:
#   FullGT / MaskedGT / MaskedPL   labelled-case patches through the unlabelled
#                                  pipeline (sources L and H of Experiment A)
#   S2   real supervised batches   U2   real unlabelled batches
#   Joint2 = S2 + U2 (what the optimizer receives)
# For every set: distribution statistics, covariance spectrum, novelty outside
# the empirical supervised subspace and the first-order alignment with the
# diagnostic validation gradient g_V (never used for any update or selection).
#
# Data variation (middle checkpoint only), U gradients of single crops with ONE
# fixed dropout realization so that only the data varies:
#   AUG      4 patients x 2 patches x 8 augmentation draws  (same patch, other aug)
#   PATCH    the same 4 patients x 8 other patches x 1 draw  (other patch)
#   PATIENT  32 other patients x 1 random patch x 1 draw    (original protocol)
import os
import random

import numpy as np
import pandas as pd
import torch

import utils.efficient as E
from semi.experiments.common.u_data import TrainUDataset, read_split
from semi.experiments.sgdyna import config as C
from semi.experiments.sgdyna import offline_common as O
from semi.experiments.sgdyna import counterfactual_supervision as A
from semi.experiments.sgdyna.gradient_distribution import REL_TOL, _top_basis, distribution_stats, novelty_stats

N = C.DISTRIBUTION_GRADIENT_BATCHES
SET_LABEL = dict(S_ref='Real S (4 crops, reference)', FullGT='Full GT', MaskedGT='Masked GT',
                 MaskedPL='Masked pseudo', S2='Real S (2 crops)', U2='Real U (2 crops)',
                 Joint2='Joint (2 crops)')


def paired_sets(model, model_ema, params, cfg, args, labelled, hidden, epoch):
    nclass, tau = int(cfg['cfg']['nclass']), float(cfg['cfg']['conf_thresh'])
    den = getattr(args, 'loss_denominator_control', None) or 'retained_mean'
    gen = torch.Generator(device='cuda')
    out = {}
    t0 = O.time.time()
    out['S2'] = [O._flat(O.split_sup_grad(model, O.to_l(lb), params, nclass, 9100 + k, den))
                 for k, lb in enumerate(O.labeled_batches(cfg, args, N, 2, seed=9100 + epoch))]
    out['U2'] = []
    for k, ub in enumerate(O.unlabeled_batches(cfg, args, N, 2, seed=9200 + epoch)):
        g, st = O.split_u_grad(model, model_ema, O.to_u(ub), params, tau, 9300 + k)
        out['U2'].append(O._flat(g))
    out['Joint2'] = [a + b for a, b in zip(out['S2'], out['U2'])]
    for src, names in (('L', labelled), ('H', hidden)):
        sets = {'FullGT': [], 'MaskedGT': [], 'MaskedPL': []}
        for k, ub in enumerate(O.gt_unlabeled_batches(args, cfg, names, N, 2, seed=9400 + epoch + len(src))):
            gen.manual_seed(7919 * k + 17 + (0 if src == 'L' else 1000))
            g, vs, _ = A.batch_counterfactual(model, model_ema, O.to_u(ub), params, nclass, tau, 9500 + k, gen, den,
                                              parts=2)
            sets['FullGT'].append(O._flat(g['full']))
            sets['MaskedGT'].append(O._flat(g['selected']))
            sets['MaskedPL'].append(O._flat(g['pseudo']))
        for key in sets:
            out[f'{key}_{src}'] = sets[key]
    O.log(f'P: {sum(len(v) for v in out.values())} gradients of 2 crops in {O.time.time() - t0:.0f} s')
    return out


def run(checkpoint, cfg, args, variation=True):
    label, epoch, fname = checkpoint
    nclass = int(cfg['cfg']['nclass'])
    den = getattr(args, 'loss_denominator_control', None) or 'retained_mean'
    ck, model, model_ema = O.load_state(os.path.join(C.REF_DIR, fname), nclass)
    params = list(model.parameters())
    labelled = read_split(O.BASE_DIR, 'train_l')
    lab, hidden = labelled[:int(args.labelnum)], labelled[int(args.labelnum):]
    t0 = O.time.time()
    ref = [O._flat(O.split_sup_grad(model, O.to_l(lb), params, nclass, 3300 + k, den))
           for k, lb in enumerate(O.labeled_batches(cfg, args, N, 4, seed=3100 + epoch))]
    basis, _, rank = O.subspace_basis(O.GradientSet(ref), REL_TOL)
    val = O.validation_crops(cfg, args, 10, 2, seed=21)
    g_v = O.validation_gradient(model, params, val, nclass, den)
    sets = {'S_ref': ref}
    sets.update(paired_sets(model, model_ema, params, cfg, args, lab, hidden, epoch))
    nv, flat_v = O.gnorm(g_v), O._flat(g_v)
    rows = []
    for name, flat in sets.items():
        gs = O.GradientSet(flat)
        row, _ = distribution_stats(flat, name)
        nov = novelty_stats(basis, gs, name)
        mean = gs.mean().float()
        dv = O.gdot(g_v, O.unflat(mean, g_v))
        dots = gs.dots(flat_v)                                   # <g_k, g_V> for every member
        nmean = float(mean.norm())
        rows.append(dict(
            ckpt=label, epoch=epoch, set=name,
            set_label=SET_LABEL.get(name, f'{SET_LABEL[name[:-2]]} ({name[-1]})') if name not in SET_LABEL
            else SET_LABEL[name],
            source=('H' if name.endswith('_H') else 'L' if name.endswith('_L') else 'pool'),
            **{k: v for k, v in row.items() if k != 'set'},
            **{k: v for k, v in nov.items() if k != 'set'},
            mean_utility_dot=dv, mean_utility_cos=dv / (nv * nmean) if nv > 0 and nmean > 0 else float('nan'),
            member_mean_dot=float(dots.mean()),
            member_mean_cos=float((dots / gs.norms() / nv).mean()) if nv > 0 else float('nan'),
            member_frac_aligned=float((dots > 0).double().mean()),
            numerical_rank=rank, reference_samples=N))
    # principal-subspace overlap of the U deviations with each other set (top 5)
    sub = []
    bu = _top_basis(O.GradientSet(sets['U2']).X, 5)
    u_mean = O.GradientSet(sets['U2']).mean()
    for name in sets:
        if name == 'U2':
            continue
        bo = _top_basis(O.GradientSet(sets[name]).X, 5)
        sub.append(dict(ckpt=label, epoch=epoch, set=name,
                        principal_overlap_top5_with_U=float((bu @ bo.T).pow(2).sum()) / 5,
                        mean_cosine_with_U=O.cos(O.GradientSet(sets[name]).mean(), u_mean)))
    O.write_csv(sub, os.path.join(O.OFFLINE_DIR, f'P_overlap_{label}.csv'))
    O.write_csv(rows, os.path.join(O.OFFLINE_DIR, f'P_sets_{label}.csv'))   # last: marks the state as finished
    O.log(f'P {label}: {O.time.time() - t0:.0f} s, peak {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GB')
    var = None
    if variation and epoch == C.BRANCH_FORK_EPOCH:
        var = data_variation(model, model_ema, params, cfg, args, label, epoch)
        O.write_csv(var, os.path.join(O.OFFLINE_DIR, 'P_variation_ep34.csv'))
    del ck, model, model_ema
    torch.cuda.empty_cache()
    return rows, var


# ---------------------------------------------------------------------------
# data variation (8.6)
# ---------------------------------------------------------------------------

_FIXED = {'crop': None}
_ORIG_CROP = E.crop_3d


def _fixed_crop(img, mask, size, ignore_value=255, crop_m=False, **kw):
    """crop_3d at a window fixed in advance (_FIXED['crop']): same padding rule,
    same return convention; everything else (augmentation, dropout) stays random."""
    if _FIXED['crop'] is None:
        return _ORIG_CROP(img, mask, size, ignore_value, crop_m=crop_m, **kw)
    h, l, w = img.shape
    while mask.shape[0] <= size[0] or mask.shape[1] <= size[1] or mask.shape[2] <= size[2]:
        ph = int(max((size[0] - h) // 2 + 1, 0))
        pl = int(max((size[1] - l) // 2 + 1, 0))
        pw = int(max((size[2] - w) // 2 + 1, 0))
        img = np.pad(img, [(ph, ph), (pl, pl), (pw, pw)], mode='constant', constant_values=0)
        mask = np.pad(mask, [(ph, ph), (pl, pl), (pw, pw)], mode='constant', constant_values=ignore_value)
        h, l, w = img.shape
    out = _ORIG_CROP(img, mask, size, ignore_value, mask_crop=_FIXED['crop'])
    return out if crop_m else out[:2]


def _padded_shape(img, size):
    """The volume shape after crop_3d's own padding loop (same rule)."""
    h, l, w = img.shape
    while h <= size[0] or l <= size[1] or w <= size[2]:
        ph = int(max((size[0] - h) // 2 + 1, 0))
        pl = int(max((size[1] - l) // 2 + 1, 0))
        pw = int(max((size[2] - w) // 2 + 1, 0))
        h, l, w = h + 2 * ph, l + 2 * pl, w + 2 * pw
    return h, l, w


def _window(shape, size, rng):
    start = [int(rng.randint(0, max(shape[a] - size[a], 1))) for a in range(3)]
    return np.s_[start[0]:start[0] + size[0], start[1]:start[1] + size[1], start[2]:start[2] + size[2]]


def u_sample(ds, idx, crop, aug_seed):
    """One unlabelled-pipeline sample of volume idx: fixed crop position, its
    own augmentation draw (numpy and python RNG), weak / strong view, ignore mask."""
    _FIXED['crop'] = crop
    np.random.seed(int(aug_seed))
    random.seed(int(aug_seed))
    try:
        return ds[idx]
    finally:
        _FIXED['crop'] = None


def data_variation(model, model_ema, params, cfg, args, label, epoch):
    E.crop_3d = _fixed_crop
    tau = float(cfg['cfg']['conf_thresh'])
    size = list(cfg['cfg']['crop_size'])
    names = read_split(O.BASE_DIR, 'train_u')[:int(args.num)]
    rng = np.random.RandomState(20261210)
    pick = rng.choice(len(names), 36, replace=False)
    p4, p32 = [names[int(i)] for i in pick[:4]], [names[int(i)] for i in pick[4:]]
    ds = TrainUDataset(args, tuple(size), names=p4 + p32, image_subdir='unlabeled_h5', with_gt=False)
    try:
        # fixed crop windows: 10 per of the first 4 patients (2 for AUG, 8 for PATCH), 1 per other patient
        crops = {}
        for i in range(36):
            img, _ = ds._raw(ds.name_list[i])
            shape = _padded_shape(img, size)
            for j in range(10 if i < 4 else 1):
                crops[(i, j)] = _window(shape, size, rng)
        t0 = O.time.time()

        def grad(idx, crop, aug_seed):
            s = u_sample(ds, idx, crop, aug_seed)
            ub = {k: v[None].cuda() for k, v in zip(('img_w', 'img_s', 'ignore'), s[:3])}
            g, st = O.split_u_grad(model, model_ema, ub, params, tau, 777, parts=1)   # ONE dropout realization
            return O._flat(g)

        aug, aug_patch = [], []                 # same patient, same patch, other augmentation
        for i in range(4):
            for j in range(2):
                for a in range(8):
                    aug.append(grad(i, crops[(i, j)], 50000 + 100 * i + 10 * j + a))
                    aug_patch.append(2 * i + j)
        patch, patch_pat = [], []               # same patient, other patch
        for i in range(4):
            for j in range(2, 10):
                patch.append(grad(i, crops[(i, j)], 60000 + 100 * i + j))
                patch_pat.append(i)
        pat = [grad(i, crops[(i, 0)], 70000 + i) for i in range(4, 36)]   # other patients
        O.log(f'P variation: 128 single-crop U gradients in {O.time.time() - t0:.0f} s')
        return variation_rows(aug, aug_patch, patch, patch_pat, pat, label, epoch)
    finally:
        E.crop_3d = _ORIG_CROP


def _within(vecs, groups):
    """Mean over groups of tr Cov(g | group); the pooled group-centered rows; group means."""
    by = {}
    for v, g in zip(vecs, groups):
        by.setdefault(g, []).append(v.double())
    tr, cent, means = [], [], {}
    for g, vs in by.items():
        m = torch.stack(vs).mean(0)
        tr.append(float(sum(float((v - m).pow(2).sum()) for v in vs)) / max(len(vs) - 1, 1))
        cent += [v - m for v in vs]
        means[g] = m
    return float(np.mean(tr)), cent, means


def _total(vecs):
    x = torch.stack(vecs).double()
    m = x.mean(0)
    return float((x - m).pow(2).sum(1).mean()), list(x - m)


def _spectrum(rows, k=5):
    ev, tr = O.GradientSet([r.float() for r in rows]).spectrum(centered=True)
    return [e / tr for e in ev[:k]] if tr > 0 else [float('nan')] * k, O.eff_rank(ev)


def variation_rows(aug, aug_patch, patch, patch_pat, pat, label, epoch):
    tr_aug, aug_cent, _ = _within(aug, aug_patch)
    tr_patch, patch_cent, patch_mean = _within(patch, patch_pat)
    v_pat, pat_cent = _total(pat)
    means4 = torch.stack([patch_mean[i] for i in range(4)])
    v_between4 = float((means4 - means4.mean(0)).pow(2).sum(1).mean())
    s_aug, r_aug = _spectrum(aug_cent)
    s_patch, r_patch = _spectrum(patch_cent)
    s_pat, r_pat = _spectrum(pat_cent)
    b_aug, b_patch, b_pat = (_top_basis(torch.stack(x).float(), 5) for x in (aug_cent, patch_cent, pat_cent))
    ov_pat = float((b_aug @ b_pat.T).pow(2).sum()) / 5
    ov_patch = float((b_aug @ b_patch.T).pow(2).sum()) / 5
    cos_aug_pat = O.cos(torch.stack(aug).double().mean(0), torch.stack(pat).double().mean(0))
    out = []
    for lvl, trv, n_g, n, note in (
            ('augmentation', tr_aug, 8, 64, 'same patient, same patch, other augmentation draw'),
            ('patch', tr_patch, 4, 32, 'same patient, other patch (includes the augmentation level)'),
            ('patient', v_pat, 32, 32, 'other patients, original protocol (includes patch + augmentation)'),
            ('patch_content', tr_patch - tr_aug, 4, 32, 'patch level minus augmentation level (a difference of traces)'),
            ('patient_content', v_pat - tr_patch, 32, 32, 'patient level minus patch level (a difference of traces)')):
        out.append(dict(ckpt=label, epoch=epoch, level=lvl, variance_trace=trv, n_groups=n_g, n_gradients=n,
                        fraction_of_total=trv / v_pat if v_pat > 0 else float('nan'), note=note))
    for r, spec, rank in ((out[0], s_aug, r_aug), (out[1], s_patch, r_patch), (out[2], s_pat, r_pat)):
        for i, e in enumerate(spec):
            r[f'spectrum_{i}'] = e
        r['effective_rank'] = rank
    for r in out[3:]:
        for i in range(5):
            r[f'spectrum_{i}'] = float('nan')
        r['effective_rank'] = float('nan')
    for r in out:
        r['variance_between_4_patient_means'] = v_between4
        r['principal_overlap_top5_aug_vs_patient'] = ov_pat
        r['principal_overlap_top5_aug_vs_patch'] = ov_patch
        r['cos_mean_aug_vs_patient_set'] = cos_aug_pat
    return out


def main(checkpoints=None):
    cfg, args = O.ref_config()
    out = []
    for ck in checkpoints or C.CHECKPOINTS:
        if os.path.exists(os.path.join(O.OFFLINE_DIR, f'P_sets_{ck[0]}.csv')):
            O.log(f'P {ck[0]}: exists, skipped')
            continue
        rows, var = run(ck, cfg, args)
        out += rows
    return out
