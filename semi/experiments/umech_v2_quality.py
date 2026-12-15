#!/usr/bin/env python
# umech_v2_quality.py — U7-Q: pseudo-label quality and its link to gradient
# utility, measured OFFLINE on the VALIDATION set used as a simulated
# unlabelled diagnostic set (Research Task V2 §7). Zero training.
#
# ISOLATION (strict): the validation ground truth is read by this script
# only. It is never a training target, never in an optimizer, a controller, a
# projection, a weight, a checkpoint selection or a hyper-parameter. Only
# in-memory copies of saved weights are used; no run directory is written.
#
#   A. quality of the EMA teacher's pseudo-labels over the whole validation
#      set, with the validation protocol's own sliding-window inference:
#      Dice / precision / recall / confusion / FP / FN per class, confidence
#      and entropy, reliability (10 equal-width bins) and ECE (all / pseudo-
#      foreground / boundary / interior), high-confidence error fraction,
#      foreground fraction per bin, boundary (repo definition: anisotropic
#      2.5 mm band) versus interior errors, where the false positives sit,
#      organ volume versus error, temporal stability between consecutive
#      checkpoints of the same run.
#   B. pseudo-label gradient versus the true semantic gradient on a small
#      fixed set of validation patches (positions fixed in advance): the
#      ladder natural -> corrupted (U4-A shift / U4-B permute) -> half of the
#      errors corrected -> oracle (GT inside the original mask); same image,
#      model, mask and reduction. Correct / incorrect decomposition with a
#      common denominator; boundary / interior / background decomposition.
#
#   python semi/experiments/umech_v2_quality.py --device cuda:2 --mem-gb 5 \
#       --epochs early10=fork_ep10.pth,middle34=fork_ep34.pth \
#       --hist hist20=ep20_m0.823_ema0.828.pth,hist60=ep60_m0.850_ema0.854.pth
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from semi.experiments import umech_v2_arms as A  # noqa: E402
from semi.experiments import umech_v2_probe as P  # noqa: E402
from semi.experiments.common import u_mech as M  # noqa: E402
from semi.experiments.common import umech_v2 as V  # noqa: E402
from utils.classes import CLASSES  # noqa: E402
from utils.efficient import SemiOrgan  # noqa: E402
from utils.val import _sliding_window_infer  # noqa: E402

OUT_DIR = os.path.join(A.OUT_DIR, 'offline')
TAU = 0.95
NBINS = 10
REGIONS = ('all', 'pfg', 'bnd', 'int')      # all valid / pseudo-foreground / GT boundary / GT interior


# ---------------------------------------------------------------------------
# A. whole-volume quality
# ---------------------------------------------------------------------------

def volume_probs(model, img_t, cfg):
    """Teacher probabilities of one volume with the geometry of
    utils.val.evaluate_3d (same padding and sliding windows)."""
    img = img_t[None].cuda()
    patch = cfg['val_patch_size']
    dx, dy, dz = img.shape[-3:]                    # the volume's own (D, H, W)
    d, h, w = img.shape[2:]
    pads = []
    for p, x in zip(patch, (d, h, w)):
        pad = max(0, p - x)
        pads.append((pad // 2, pad - pad // 2))
    if any(any(q) for q in pads):
        img = F.pad(img, (pads[2][0], pads[2][1], pads[1][0], pads[1][1], pads[0][0], pads[0][1]))
    d, h, w = img.shape[2:]
    starts = []
    for x, p in zip((d, h, w), patch):
        n = math.ceil(x / p)
        stride = p - ((p * n - x) // (n - 1) if n > 1 else 0)
        starts.append([min(i * stride, x - p) for i in range(n)])
    score, count, _ = _sliding_window_infer(lambda batch: model(batch), img, *starts,
                                            tuple(patch), int(cfg['nclass']), img.device,
                                            softmax=True, chunk_hint=2)
    score /= count                                       # in place: a full-volume map
    del count
    if any(any(q) for q in pads):                        # back to the volume's own extent
        score = score[:, pads[0][0]:pads[0][0] + dx, pads[1][0]:pads[1][0] + dy,
                        pads[2][0]:pads[2][0] + dz].contiguous()
    return score


def band_masks(gt, valid):
    """The repo's boundary definition (anisotropic 2.5 mm band): organ voxels
    whose neighbourhood touches another class, the organ interior, and the
    background within one band of an organ."""
    g = gt.unsqueeze(0)
    v = valid.unsqueeze(0)
    fg = v & (g > 0)
    bnd = M.foreground_boundary(g, v)
    near = F.max_pool3d(fg.float().unsqueeze(0), M.BAND_KERNEL, stride=1,
                        padding=M.BAND_PADDING)[0, 0] > 0
    return bnd, fg & ~bnd, near & ~fg & v


def _dice_per_class(g, p, valid, nclass):
    """Per-organ Dice of p against g over the valid voxels ([D,H,W] or a batch)."""
    d = g.dim()
    perm = (d,) + tuple(range(d))
    onehot = F.one_hot(g, nclass).permute(*perm)[1:].bool() & valid      # classes 1..C-1
    pred = F.one_hot(p.clamp_max(nclass - 1), nclass).permute(*perm)[1:].bool() & valid
    inter = (onehot & pred).reshape(nclass - 1, -1).sum(1).double()
    s = onehot.reshape(nclass - 1, -1).sum(1).double() + pred.reshape(nclass - 1, -1).sum(1).double()
    return torch.where(s > 0, 2 * inter / s.clamp_min(1), torch.full_like(inter, float('nan')))


def _bins(conf, correct, mask, nclass=None):
    b = (conf.clamp(0, 0.999999) * NBINS).long()[mask]
    return (torch.bincount(b, minlength=NBINS).double(),
            torch.bincount(b, weights=conf[mask].double(), minlength=NBINS),
            torch.bincount(b, weights=correct[mask].double(), minlength=NBINS))


def _ece(n, c, r):
    tot = n.sum()
    return float(((n / tot) * (c / n.clamp_min(1) - r / n.clamp_min(1)).abs()).sum()) \
        if float(tot) > 0 else float('nan')


def case_stats(probs, gt, nclass, prev=None):
    """Sufficient statistics of one volume. prev = (pseudo, selected) of the
    previous checkpoint of the same run (temporal stability)."""
    valid = gt != 255
    conf, pseudo = probs.max(0)
    ent = -(probs * probs.clamp_min(1e-12).log()).sum(0)
    g = torch.where(valid, gt, torch.zeros_like(gt))
    correct = valid & (pseudo == gt)
    fg = valid & (g > 0)
    bnd, interior, near_bg = (x[0] for x in band_masks(g, valid))
    selected = valid & (conf >= TAU)
    nv = int(valid.sum())
    nfg, ns, nfp = int(fg.sum()), int(selected.sum()), int(((~fg) & valid & (pseudo > 0)).sum())
    out = dict(n_valid=nv, n_fg=nfg, selected=ns,
               accuracy=int(correct.sum()) / max(nv, 1),
               fg_accuracy=float(correct[fg].double().mean()) if nfg else float('nan'),
               fg_error=float((fg & ~correct).sum()) / nfg if nfg else float('nan'),
               sel_rate=ns / max(nv, 1),
               sel_rate_fg=int((selected & fg).sum()) / nfg if nfg else float('nan'),
               sel_precision=float(correct[selected].sum()) / ns if ns else float('nan'),
               conf_mean=float(conf[valid].mean()),
               conf_wrong=float(conf[valid & ~correct].mean()) if int((valid & ~correct).sum()) else float('nan'),
               conf_right=float(conf[correct].mean()) if int(correct.sum()) else float('nan'),
               ent_mean=float(ent[valid].mean()),
               bnd_error=float((bnd & ~correct).sum()) / int(bnd.sum()) if int(bnd.sum()) else float('nan'),
               int_error=float((interior & ~correct).sum()) / int(interior.sum()) if int(interior.sum()) else float('nan'),
               fp=nfp,
               fp_near_boundary=float((((~fg) & valid & (pseudo > 0)) & near_bg).sum()) / nfp if nfp else float('nan'),
               fn_to_background=int((fg & (pseudo == 0)).sum()),
               fn_wrong_organ=int((fg & (pseudo > 0) & ~correct).sum()),
               dice_teacher=float(_dice_per_class(g, pseudo, valid, nclass).nanmean())
               if bool((fg).any()) else float('nan'))
    bins = {'all': _bins(conf, correct, valid),
            'pfg': _bins(conf, correct, valid & (pseudo > 0)),
            'bnd': _bins(conf, correct, bnd),
            'int': _bins(conf, correct, interior)}
    out['fg_bin'] = torch.bincount((conf.clamp(0, 0.999999) * NBINS).long()[valid & (pseudo > 0)],
                                   minlength=NBINS).double().tolist()
    onehot = F.one_hot(g, nclass).permute(3, 0, 1, 2).bool() & valid
    pred = F.one_hot(pseudo.clamp_max(nclass - 1), nclass).permute(3, 0, 1, 2).bool() & valid
    out['confusion'] = torch.bincount(g[valid] * nclass + pseudo[valid], minlength=nclass * nclass)
    out['per_class'] = dict(
        tp=(onehot & pred).flatten(1).sum(1), fp=(pred & ~onehot).flatten(1).sum(1),
        fn=(onehot & ~pred).flatten(1).sum(1), volume=onehot.flatten(1).sum(1),
        conf_sum=(onehot.float() * conf).flatten(1).sum(1),
        bnd_err=(onehot & bnd & ~correct).flatten(1).sum(1),
        bnd_n=(onehot & bnd).flatten(1).sum(1),
        int_err=(onehot & interior & ~correct).flatten(1).sum(1),
        int_n=(onehot & interior).flatten(1).sum(1))
    out['bins'] = bins
    if prev is not None:
        p_pseudo, p_sel = prev
        out['flip_rate'] = float((pseudo != p_pseudo)[valid].sum()) / max(nv, 1)
        both = p_sel & selected
        out['flip_rate_sel'] = float((pseudo != p_pseudo)[both].sum()) / int(both.sum()) \
            if int(both.sum()) else float('nan')
    return out, (pseudo.to(torch.uint8), selected)


# ---------------------------------------------------------------------------
# B. the gradient ladder on fixed validation patches
# ---------------------------------------------------------------------------

def _gen(device, seed):
    return torch.Generator(device=device).manual_seed(seed)


def _cos(d, a, b):
    return d / (a * b) if a > 0 and b > 0 else float('nan')


def crop_ladder(student, teacher, img, gt, nclass, seed):
    """The U gradient of one validation patch for every target of the ladder:
    same image, model, confidence mask and reduction; only the target changes.
    Returns (ladder rows, decomposition rows, crop-level quality)."""
    teacher.eval()
    with torch.no_grad():
        probs = teacher(img).softmax(1)
    conf, pseudo = probs.max(1)
    valid = gt != 255
    sel = valid & (conf >= TAU)
    g = torch.where(valid, gt, torch.zeros_like(gt))
    correct = valid & (pseudo == gt)
    bnd = torch.zeros_like(valid)
    interior = torch.zeros_like(valid)
    for b in range(gt.shape[0]):
        bnd[b], interior[b], _ = band_masks(g[b], valid[b])
    student.train()
    torch.manual_seed(seed)                               # one dropout mask per crop
    logits = student(img)
    den = valid.sum().clamp_min(1)
    params = list(student.parameters())

    def grad_of(target, mask):
        loss = (F.cross_entropy(logits, target.long(), reduction='none') * (mask & valid)).sum() / den
        return torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)

    corr, inc = sel & correct, sel & ~correct
    shift = V.structured_corruption(pseudo, valid, sel, _gen(img.device, seed * 3 + 1), nclass,
                                    mode='shift')[0]
    perm = V.structured_corruption(pseudo, valid, sel, _gen(img.device, seed * 3 + 2), nclass,
                                   mode='permute')[0]
    half = torch.where(inc & (torch.rand(inc.shape, generator=_gen(img.device, seed * 3 + 3),
                                        device=img.device) < 0.5), g, pseudo)
    g_nat = grad_of(pseudo, sel)
    g_or = grad_of(g, sel)
    n_or = V.gradient_norm(g_or)
    ladder = [('natural', pseudo, sel, g_nat), ('oracle', g, sel, g_or),
              ('half_fixed', half, sel, grad_of(half, sel)),
              ('corrupt_shift', shift, sel, grad_of(shift, sel)),
              ('corrupt_permute', perm, sel, grad_of(perm, sel))]
    rows = []
    for name, target, mask, grad in ladder:
        n_sel = int(mask.sum())
        ng = V.gradient_norm(grad)
        d = V.gradient_dot(grad, g_or)
        rows.append(dict(
            target=name, n_selected=n_sel,
            target_acc=float(((target == gt) & mask).sum()) / n_sel if n_sel else float('nan'),
            target_dice=float(_dice_per_class(g, target, valid, nclass).nanmean())
            if bool((valid & (g > 0)).any()) else float('nan'),
            norm=ng, dot_oracle=d, cos_oracle=_cos(d, ng, n_or),
            norm_ratio_oracle=ng / n_or if n_or > 0 else float('nan'),
            loss=float(((F.cross_entropy(logits, target.long(), reduction='none') * (mask & valid)).sum() / den)
                       .detach())))
    g_c, g_i = grad_of(pseudo, corr), grad_of(pseudo, inc)
    n_c, n_i = V.gradient_norm(g_c), V.gradient_norm(g_i)
    parts = [('correct', corr, g_c), ('incorrect', inc, g_i),
             ('boundary', sel & bnd, grad_of(pseudo, sel & bnd)),
             ('interior', sel & interior, grad_of(pseudo, sel & interior)),
             ('background', sel & (g == 0), grad_of(pseudo, sel & (g == 0)))]
    ce_nat = F.cross_entropy(logits, pseudo.long(), reduction='none').detach()
    n_nat2 = V.gradient_norm(g_nat) ** 2
    prows = []
    n_sel_all = max(int(sel.sum()), 1)
    for name, mask, grad in parts:
        ng = V.gradient_norm(grad)
        d = V.gradient_dot(grad, g_or)
        nsel = int(mask.sum())
        prows.append(dict(part=name, n_selected=nsel,
                          # share of the selected voxels, share of them that are correct,
                          # loss of the part with the COMMON denominator of the natural loss
                          frac_of_selected=nsel / n_sel_all,
                          frac_correct=float((mask & correct).sum()) / nsel if nsel else float('nan'),
                          loss=float((ce_nat * mask).sum() / den) if nsel else 0.0,
                          norm=ng, dot_oracle=d, cos_oracle=_cos(d, ng, n_or),
                          # squared-norm ratio to the natural gradient (parts may cancel)
                          sqnorm_ratio_nat=(ng ** 2 / max(n_nat2, 1e-30)) if n_nat2 > 0 else float('nan')))
    pg = {name: grad for name, _, grad in parts}

    def pc(a, b):
        return _cos(V.gradient_dot(pg[a], pg[b]), V.gradient_norm(pg[a]), V.gradient_norm(pg[b]))

    # per-organ share of the natural U loss mass (where the gradient comes
    # from): selected cross-entropy by ground-truth organ, correct / incorrect
    oh = F.one_hot(g, nclass).permute(0, 4, 1, 2, 3).float()
    mass_c = (ce_nat.unsqueeze(1) * oh * corr.unsqueeze(1)).sum((0, 2, 3, 4))
    mass_i = (ce_nat.unsqueeze(1) * oh * inc.unsqueeze(1)).sum((0, 2, 3, 4))
    n_cls = (oh * sel.unsqueeze(1)).sum((0, 2, 3, 4))
    class_rows = [dict(class_id=c, n_selected=int(n_cls[c]), ce_correct=float(mass_c[c]),
                       ce_incorrect=float(mass_i[c])) for c in range(nclass)]
    quality = dict(
        n_valid=int(valid.sum()), n_selected=int(sel.sum()), n_correct=int(corr.sum()),
        n_incorrect=int(inc.sum()),
        sel_precision=int(corr.sum()) / max(int(sel.sum()), 1) if int(sel.sum()) else float('nan'),
        dice_pseudo=float(_dice_per_class(g, pseudo, valid, nclass).nanmean())
        if bool((valid & (g > 0)).any()) else float('nan'),
        r_error=n_i / n_c if n_c > 0 else (float('inf') if n_i > 0 else float('nan')),
        incorrect_energy_share=n_i ** 2 / max(n_c ** 2 + n_i ** 2, 1e-30),
        cos_correct_oracle=_cos(V.gradient_dot(g_c, g_or), n_c, n_or),
        cos_incorrect_oracle=_cos(V.gradient_dot(g_i, g_or), n_i, n_or),
        incorrect_share_of_oracle_dot=(V.gradient_dot(g_i, g_or) / V.gradient_dot(g_nat, g_or)
                                       if abs(V.gradient_dot(g_nat, g_or)) > 0 else float('nan')),
        nat_vs_oracle_cos=_cos(V.gradient_dot(g_nat, g_or), V.gradient_norm(g_nat), n_or),
        # between the parts (common denominator): do correct and incorrect voxels,
        # or the regions, pull against each other?
        cos_correct_incorrect=pc('correct', 'incorrect'),
        cos_boundary_interior=pc('boundary', 'interior'),
        cos_boundary_background=pc('boundary', 'background'),
        cos_interior_background=pc('interior', 'background'),
        loss_nat=float((ce_nat * sel).sum() / den))
    return rows, prows, quality, class_rows


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------

def merge_write(df, path, key, fresh=False):
    """Write one table of the arms mode. The arms of THIS call replace their earlier rows;
    the rows of other arms stay, so that each finished arm can be evaluated in its own call
    without recomputing the others (fresh = drop everything else)."""
    kept = 0
    if not fresh and os.path.exists(path):
        try:
            old = pd.read_csv(path)
            if len(old) and key in old.columns:
                old = old[~old[key].isin(df[key].unique())]
                kept = int(len(old))
                df = pd.concat([old, df], ignore_index=True)
        except (OSError, ValueError, KeyError) as e:
            print(f'merge_write: {path} not merged ({e})', flush=True)
    df.to_csv(path, index=False)
    return kept


def final_arms(a, dcfg, args, nclass, organs, ds):
    """Whole-validation-set quality of the EMA model at the final checkpoint of
    each training arm: the protocol's Dice (per class), foreground precision /
    recall, confusion, and HD95 (pooled 95th percentile of the surface
    distances per class, in mm, as utils.val.compute_hd95 would give it)."""
    from utils.val import _hd95_surface_per_class
    spacing = tuple(dcfg.get('spacing') or (1.0, 1.0, 1.0))
    rows, rows_pc, rows_cf, rows_case = [], [], [], []
    t0 = time.time()
    cases = ds.name_list[:int(a.max_cases)] if int(getattr(a, 'max_cases', 0) or 0) else ds.name_list
    for aid in filter(None, a.arms.split(',')):
        run = A.run_dir(A.arm_by_id(aid))
        path = os.path.join(run, 'latest.pth')
        summ_p = os.path.join(run, 'experiment_summary.json')
        if not os.path.exists(path):
            print(f'{aid}: no checkpoint'); continue
        summ = json.load(open(summ_p)) if os.path.exists(summ_p) else {}
        ck = torch.load(path, map_location='cpu', weights_only=False)
        epoch = int(ck.get('epoch', -1))
        if summ.get('status', '') != 'completed' and not a.allow_partial:
            print(f'{aid}: not completed (status={summ.get("status")}, epoch={epoch}) - skipped')
            del ck; continue
        ema = P.load_model(ck['model_ema'], nclass)
        ema.eval()
        conf_acc, pc_acc = None, {}
        surf = [[] for _ in range(nclass - 1)]
        dices, gt_vol = [], []
        with torch.no_grad():
            for i in range(len(cases)):
                img, mask = ds[i]
                probs = volume_probs(ema, img, dcfg).cpu()
                gt = mask.long()
                stats, _ = case_stats(probs, gt, nclass)
                pseudo = probs.argmax(0)
                dices.append(_dice_per_class(gt, pseudo, gt != 255, nclass))
                gt_vol.append(stats['per_class']['volume'].clone())
                conf_acc = stats['confusion'].double() if conf_acc is None else conf_acc + stats['confusion'].double()
                for k, v in stats['per_class'].items():
                    pc_acc[k] = v.double() if k not in pc_acc else pc_acc[k] + v.double()
                per = _hd95_surface_per_class(gt.numpy().astype(np.int32),
                                              pseudo.numpy().astype(np.int32), nclass, spacing)
                for c in range(nclass - 1):
                    if per[c].size:
                        surf[c].append(per[c])
        del ema, ck
        torch.cuda.empty_cache()
        tp, fp_, fn_, vol = pc_acc['tp'], pc_acc['fp'], pc_acc['fn'], pc_acc['volume']
        fg_tp = float(tp[1:].sum()); fg_fp = float(fp_[1:].sum()); fg_fn = float(fn_[1:].sum())
        dices = torch.stack(dices)                        # [cases, C-1], NaN where a class is absent
        gt_vol = torch.stack(gt_vol)                      # [cases, C] ground-truth voxels of every class
        present = ~torch.isnan(dices)
        # the validation protocol's mean Dice: per-case Dice of an absent class
        # counts as 0, mean over cases, then mean over classes (utils.val.evaluate_3d)
        dice_protocol = dices.nan_to_num(0).mean(0)
        mdice = float(dice_protocol.mean())
        row = dict(arm=aid, epoch=epoch, status=summ.get('status'), n_cases=len(cases),
                   mdice_protocol=mdice,
                   fg_precision=fg_tp / (fg_tp + fg_fp) if (fg_tp + fg_fp) else float('nan'),
                   fg_recall=fg_tp / (fg_tp + fg_fn) if (fg_tp + fg_fn) else float('nan'),
                   hd95_mean_mm=float(np.mean([np.percentile(np.concatenate(s), 95) for s in surf if s])),
                   hd95_classes=int(sum(1 for s in surf if s)), spacing_mm=list(spacing))
        rows.append(row)
        for c in range(nclass):
            tp_c, fp_c, fn_c, v_c = float(tp[c]), float(fp_[c]), float(fn_[c]), float(vol[c])
            rows_pc.append(dict(
                arm=aid, epoch=epoch, class_id=c, organ=organs[c - 1] if c else 'background',
                dice_protocol=float(dice_protocol[c - 1]) if c else float('nan'),
                dice_present_cases=float(dices[:, c - 1].nanmean()) if c and bool(present[:, c - 1].any()) else float('nan'),
                n_cases_present=int(present[:, c - 1].sum()) if c else 0,
                dice_pooled=2 * tp_c / (2 * tp_c + fp_c + fn_c) if (2 * tp_c + fp_c + fn_c) else float('nan'),
                precision=tp_c / (tp_c + fp_c) if (tp_c + fp_c) else float('nan'),
                recall=tp_c / (tp_c + fn_c) if (tp_c + fn_c) else float('nan'),
                hd95_mm=float(np.percentile(np.concatenate(surf[c - 1]), 95)) if c and len(surf[c - 1]) else float('nan'),
                volume=v_c))
        for k in range(nclass * nclass):
            t, p = divmod(k, nclass)
            rows_cf.append(dict(arm=aid, gt=t, pred=p, n=float(conf_acc[k])))
        # per case and organ: Dice of the organ in that volume (NaN = absent from both the
        # ground truth and the prediction; the protocol counts such a cell as 0), so that a
        # pooled organ value can be traced to the cases it comes from
        for i, name in enumerate(cases):
            for c in range(1, nclass):
                rows_case.append(dict(
                    arm=aid, epoch=epoch, case=str(name), class_id=c, organ=organs[c - 1],
                    dice=float(dices[i, c - 1]) if bool(present[i, c - 1]) else float('nan'),
                    ground_truth_voxels=float(gt_vol[i, c]),
                    counted_as_zero_by_protocol=not bool(present[i, c - 1])))

        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()},
              f'({time.time() - t0:.0f} s)', flush=True)
    tables = {'final_quality.csv': rows, 'final_per_class.csv': rows_pc, 'final_confusion.csv': rows_cf,
              'final_cases.csv': rows_case}
    kept = {k: merge_write(pd.DataFrame(v), os.path.join(a.out, k), 'arm', fresh=bool(a.fresh))
            for k, v in tables.items()}
    fq_all = pd.read_csv(os.path.join(a.out, 'final_quality.csv'))
    # real compute: every call is kept in the metadata; `seconds` is the sum over the calls
    call = dict(when=time.strftime('%F %T'), arms=a.arms, seconds=time.time() - t0, gpu=a.device,
                peak_gb=torch.cuda.max_memory_allocated() / 2 ** 30)
    meta_p = os.path.join(a.out, 'final_quality_meta.json')
    old = {}
    if not a.fresh and os.path.exists(meta_p):
        try:
            old = json.load(open(meta_p))
        except (OSError, ValueError):
            old = {}
    calls = old.get('calls') or ([dict(when=old.get('when'), arms=old.get('arms'), seconds=old['seconds'])]
                                 if old.get('seconds') else [])
    calls = calls + [call]
    json.dump(dict(when=call['when'], arms_of_this_call=a.arms, arms_in_table=sorted(fq_all['arm'].tolist()),
                   rows_kept_from_earlier_calls=kept, spacing_mm=list(spacing),
                   seconds=float(sum(c['seconds'] for c in calls)), calls=calls,
                   note='EMA model at the final checkpoint; final_cases.csv = Dice of every organ in every '
                        'case (NaN = absent from both sides; the protocol counts that cell as 0); '
                        'mdice_protocol reproduces the validation '
                        'protocol (absent class = 0, mean over cases, mean over classes); HD95 = per case the '
                        'two-direction surface distances of every organ present on both sides (mm, dataset '
                        'spacing), pooled over the cases, 95th percentile per organ, mean over the organs, as '
                        'utils.val.evaluate_3d(compute_hd95=True) computes it; surface Dice is not available '
                        'in this repository; seconds = sum over all calls (calls)'),
              open(meta_p, 'w'), indent=1)
    print('wrote', os.path.join(a.out, 'final_quality.csv'))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--mem-gb', type=float, default=5.0)
    ap.add_argument('--allow-partial', action='store_true',
                    help='arms mode: also analyse a checkpoint of a run that is not completed')
    ap.add_argument('--epochs', default='early10=fork_ep10.pth,middle34=fork_ep34.pth',
                    help='label=path (relative to the REF directory)')
    ap.add_argument('--hist', default='',
                    help='label=path relative to the historical lambda_u = 1.0 run of seed 2026')
    ap.add_argument('--crops', type=int, default=12, help='fixed validation patches')
    ap.add_argument('--arms', default='',
                    help='comma list of training arms: whole-volume quality + HD95 of the EMA '
                         'model at the final checkpoint of each (no gradient ladder)')
    ap.add_argument('--bs', type=int, default=1)
    ap.add_argument('--max-cases', type=int, default=0,
                    help='arms mode: only the first N validation cases (code test; 0 = all 20)')
    ap.add_argument('--out', default=OUT_DIR)
    ap.add_argument('--fresh', action='store_true',
                    help='arms mode: drop the rows of earlier calls (default: keep the arms not recomputed)')
    a = ap.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = a.device.split(':')[-1]
    torch.backends.cudnn.benchmark = False
    cfg, args = P.ref_config()
    dcfg = cfg['cfg']                                   # the dataset YAML
    nclass = int(dcfg['nclass'])
    organs = [CLASSES[dcfg['dataset']][c - 1] for c in range(1, nclass)]
    os.makedirs(a.out, exist_ok=True)
    if a.mem_gb > 0:
        torch.cuda.set_per_process_memory_fraction(
            min(a.mem_gb * (1 << 30) / torch.cuda.get_device_properties(0).total_memory, 1.0))
    ds = SemiOrgan('val', args, dcfg['crop_size'])
    if a.arms:
        final_arms(a, dcfg, args, nclass, organs, ds)
        return
    ckpts = [(lbl, p if os.path.isabs(p) else os.path.join(A.REF_DIR, p), 'REF')
             for lbl, p in (x.split('=', 1) for x in filter(None, a.epochs.split(',')))]
    ckpts += [(lbl, p if os.path.isabs(p) else os.path.join(A.HIST_DIR % A.HIST_EXP[0], p), 'HIST')
              for lbl, p in (x.split('=', 1) for x in filter(None, a.hist.split(',')))]
    crops = P.validation_crops(cfg, args, a.crops, 1)       # fixed positions, one patch per batch
    rows_c, rows_pc, rows_b, rows_cf, rows_g, rows_p, rows_q, rows_cl = [], [], [], [], [], [], [], []
    prev_by_run, epochs_map = {}, {}
    t0 = time.time()
    for label, path, run in ckpts:
        ck = torch.load(path, map_location='cpu', weights_only=False)
        epoch = int(ck.get('epoch', (ck.get('research_meta') or {}).get('epoch', -1)))
        epochs_map[label] = epoch
        ema = P.load_model(ck['model_ema'], nclass)
        ema.eval()                                        # the teacher never drops out
        student = P.load_model(ck['model'], nclass)
        for p in ema.parameters():
            p.requires_grad = False
        # ---- A. whole-volume quality
        agg, bins_acc, conf_acc, pc_acc = {}, {r: [torch.zeros(NBINS, dtype=torch.float64) for _ in range(3)]
                                               for r in REGIONS}, None, {}
        fg_bin_acc = torch.zeros(NBINS, dtype=torch.float64)
        store, flips, flips_sel = {}, [], []
        with torch.no_grad():
            for i in range(len(ds)):
                img, mask = ds[i]
                # volume statistics on the CPU: the GPU only does the inference
                stats, cur = case_stats(volume_probs(ema, img, dcfg).cpu(), mask.long(), nclass,
                                        prev=prev_by_run[run].get(i) if run in prev_by_run else None)
                store[i] = cur
                for k, v in stats.items():
                    if isinstance(v, float):
                        agg[k] = agg.get(k, 0.0) + v
                    elif isinstance(v, int):
                        agg[k] = agg.get(k, 0) + v
                for r in REGIONS:
                    for j in range(3):
                        bins_acc[r][j] += stats['bins'][r][j]
                fg_bin_acc += torch.tensor(stats['fg_bin'])
                conf_acc = stats['confusion'].double() if conf_acc is None else conf_acc + stats['confusion'].double()
                for k, v in stats['per_class'].items():
                    pc_acc[k] = v.double() if k not in pc_acc else pc_acc[k] + v.double()
                if 'flip_rate' in stats:
                    flips.append(stats['flip_rate'])
                    flips_sel.append(stats['flip_rate_sel'])
        n = len(ds)
        mean_keys = ('accuracy', 'fg_accuracy', 'fg_error', 'sel_rate', 'sel_rate_fg', 'sel_precision',
                     'conf_mean', 'conf_wrong', 'conf_right', 'ent_mean', 'bnd_error', 'int_error',
                     'fp_near_boundary', 'dice_teacher')
        row = dict(ckpt=label, run=run, epoch=epoch, n_cases=n, path=path)
        for k, v in agg.items():
            row[k] = v / n if k in mean_keys else v
        for r in REGIONS:
            row[f'ece_{r}'] = _ece(*bins_acc[r])
        row['flip_rate'] = float(np.nanmean(flips)) if flips else float('nan')
        row['flip_rate_sel'] = float(np.nanmean(flips_sel)) if flips_sel else float('nan')
        rows_c.append(row)
        tot = bins_acc['all'][0]
        for b in range(NBINS):
            rows_b.append(dict(ckpt=label, epoch=epoch, bin=b, n=float(tot[b]),
                               conf=float(bins_acc['all'][1][b] / max(float(tot[b]), 1)),
                               acc=float(bins_acc['all'][2][b] / max(float(tot[b]), 1)),
                               fg_frac=float(bins_acc['pfg'][0][b] / max(float(tot[b]), 1)),
                               pfg_frac_of_bin=float(fg_bin_acc[b] / max(float(tot[b]), 1))))
        for k in range(nclass * nclass):
            t, p = divmod(k, nclass)
            rows_cf.append(dict(ckpt=label, epoch=epoch, gt=t, pred=p, n=float(conf_acc[k])))
        for c in range(nclass):
            tp, fp_, fn_, vol = (float(pc_acc['tp'][c]), float(pc_acc['fp'][c]), float(pc_acc['fn'][c]),
                                 float(pc_acc['volume'][c]))
            rows_pc.append(dict(ckpt=label, epoch=epoch, class_id=c, organ=organs[c - 1] if c else 'background',
                                tp=tp, fp=fp_, fn=fn_, volume=vol,
                                dice=2 * tp / (2 * tp + fp_ + fn_) if (2 * tp + fp_ + fn_) else float('nan'),
                                precision=tp / (tp + fp_) if (tp + fp_) else float('nan'),
                                recall=tp / (tp + fn_) if (tp + fn_) else float('nan'),
                                conf=float(pc_acc['conf_sum'][c]) / vol if vol else float('nan'),
                                bnd_error=float(pc_acc['bnd_err'][c]) / float(pc_acc['bnd_n'][c]) if float(pc_acc['bnd_n'][c]) else float('nan'),
                                int_error=float(pc_acc['int_err'][c]) / float(pc_acc['int_n'][c]) if float(pc_acc['int_n'][c]) else float('nan')))
        prev_by_run[run] = store          # stability pairs: consecutive checkpoints of a run
        print(f'== {label} (epoch {epoch}): Dice {row["dice_teacher"]:.4f} sel-precision {row["sel_precision"]:.4f} '
              f'ECE {row["ece_all"]:.4f} bnd-err {row["bnd_error"]:.4f} int-err {row["int_error"]:.4f} '
              f'({time.time() - t0:.0f} s)', flush=True)
        # ---- B. gradient ladder
        for k, vb in enumerate(crops):
            lrows, prows, q, crows = crop_ladder(student, ema, vb['img'].cuda(),
                                                 vb['mask'].cuda(), nclass, 5000 + k)
            for r in lrows:
                rows_g.append(dict(ckpt=label, epoch=epoch, crop=k, case=vb['names'][0], **r))
            for r in prows:
                rows_p.append(dict(ckpt=label, epoch=epoch, crop=k, case=vb['names'][0], **r))
            rows_q.append(dict(ckpt=label, epoch=epoch, crop=k, case=vb['names'][0], **q))
            for r in crows:
                rows_cl.append(dict(ckpt=label, epoch=epoch, crop=k, case=vb['names'][0],
                                    organ=organs[r['class_id'] - 1] if r['class_id'] else 'background',
                                    **r))
        del student, ema, ck
        torch.cuda.empty_cache()
    pd.DataFrame(rows_c).to_csv(os.path.join(a.out, 'quality_checkpoints.csv'), index=False)
    pd.DataFrame(rows_b).to_csv(os.path.join(a.out, 'quality_reliability.csv'), index=False)
    pd.DataFrame(rows_cf).to_csv(os.path.join(a.out, 'quality_confusion.csv'), index=False)
    pd.DataFrame(rows_pc).to_csv(os.path.join(a.out, 'quality_per_class.csv'), index=False)
    pd.DataFrame(rows_g).to_csv(os.path.join(a.out, 'quality_grad_ladder.csv'), index=False)
    pd.DataFrame(rows_p).to_csv(os.path.join(a.out, 'quality_grad_parts.csv'), index=False)
    pd.DataFrame(rows_q).to_csv(os.path.join(a.out, 'quality_grad_crops.csv'), index=False)
    pd.DataFrame(rows_cl).to_csv(os.path.join(a.out, 'quality_grad_class_mass.csv'), index=False)
    json.dump(dict(when=time.strftime('%F %T'),
                   checkpoints={lbl: dict(epoch=epochs_map[lbl], path=p, run=r) for lbl, p, r in ckpts},
                   val_cases=len(ds), crops=[v['names'][0] for v in crops], tau=TAU, bins=NBINS,
                   boundary='repo definition: anisotropic 2.5 mm band (u_mech.BAND_KERNEL)',
                   gpu=a.device, seconds=time.time() - t0,
                   isolation='validation ground truth read by this offline script only; nothing '
                             'written to any run directory; no optimizer, no training'),
              open(os.path.join(a.out, 'quality_meta.json'), 'w'), indent=1)
    print(pd.DataFrame(rows_c)[['ckpt', 'epoch', 'dice_teacher', 'sel_precision', 'sel_rate', 'ece_all',
                                'ece_pfg', 'ece_bnd', 'ece_int', 'bnd_error', 'int_error',
                                'flip_rate']].to_string(float_format=lambda x: f'{x:.4g}'))
    print('wrote', a.out)


if __name__ == '__main__':
    main()
