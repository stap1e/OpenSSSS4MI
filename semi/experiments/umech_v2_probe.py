#!/usr/bin/env python
# umech_v2_probe.py — offline counterfactual gradient probe (Research Task V2
# §5.12): at a FIXED training state, on FIXED batches, what would each
# gradient composition do?
#
#   checkpoints   REF full checkpoints (fork_ep{E}.pth / latest.pth: student,
#                 EMA teacher, AdamW moments) and weights-only snapshots of
#                 the historical lambda_u = 1.0 run of seed 2026 (no optimizer
#                 state there: gradient level only, the virtual step is
#                 recorded as not available)
#   batches       a few fixed labelled / unlabelled batches drawn with the
#                 training pipelines from the REAL training pools (train_l,
#                 train_u); dropout masks fixed per batch index
#   per batch     g_s, g_u computed ONCE; every candidate composed from them:
#                 natural, G2..G6 and the two offline controls
#   g_v           gradient of the supervised loss on fixed VALIDATION crops.
#                 DIAGNOSTIC ONLY: it is observed (cos / dot with every
#                 candidate), never used for an update direction, a
#                 projection, a weight, a selection or a hyper-parameter
#   virtual step  on a deep copy of the model with a copy of the AdamW state:
#                 one step with g_s + g~, then the losses on the fixed
#                 diagnostic samples (same labelled / unlabelled batch,
#                 validation probe batch; student in eval mode)
#
# Nothing here touches a training run: only copies are updated; no validation
# ground truth reaches any training process. No per-voxel full-parameter
# gradients, few batches, no Hessian.
#
#   python semi/experiments/umech_v2_probe.py --device cuda:1 --batches 8 --bs 2 --mem-gb 5 \
#       --epochs early=fork_ep10.pth,middle=fork_ep34.pth \
#       --hist hist20=ep20_m0.831_ema0.840.pth,hist60=ep60_m0.849_ema0.854.pth
#     -> results/u_gain_mechanisms_v2/offline/probe_{steps,layerwise,summary}.csv
import argparse
import copy
import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader, RandomSampler

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from semi.experiments import umech_v2_arms as A  # noqa: E402
from semi.experiments.common import u_mech as M  # noqa: E402
from semi.experiments.common import umech_v2 as V  # noqa: E402
from semi.experiments.common.supervised_loss_adapter import weighted_supervised_loss  # noqa: E402
from models.model import unet_3D_wtcls, kaiming_normal_init_weight  # noqa: E402
from utils.efficient import SemiOrgan  # noqa: E402

# G0 = the supervised gradient alone (offline control: what the update would be
# without any U gradient); added for pass 2 and recorded in the registry changes.
CANDIDATES = (('G0', 'none'), ('G1', 'natural'), ('G2', 'v2_supervised_aligned'), ('G3', 'v2_natural_orthogonal'),
              ('G4', 'v2_random_orthogonal'), ('G5', 'v2_remove_conflict'),
              ('G6', 'v2_magnitude_regulated'), ('G2tn', 'supervised_aligned_totalnorm'),
              ('G5nr', 'remove_conflict_normrestored'))
GROUPS = M.GROUPS + ('other',)
OUT_DIR = os.path.join(A.OUT_DIR, 'offline')


# ---------------------------------------------------------------------------
# fixed inputs
# ---------------------------------------------------------------------------

def ref_config():
    cfg = json.load(open(os.path.join(A.REF_DIR, 'config_effective.json')))
    return cfg, SimpleNamespaceArgs(cfg)


class SimpleNamespaceArgs:
    def __init__(self, cfg):
        self.__dict__.update(cfg['args_effective'])


def fixed_batches(cfg, args, n, bs, seed=0):
    """n labelled and n unlabelled batches from the training pipelines (the
    same datasets, crop and views as training; positions drawn with a fixed
    seed and never changed)."""
    size = cfg['cfg']['crop_size']
    np.random.seed(seed)
    torch.manual_seed(seed)
    # exactly n batches of bs: the labelled pool has only 10 cases, so the
    # cases are drawn WITH replacement (training cycles through them as well)
    ds_l, ds_u = SemiOrgan('train_l', args, size), SemiOrgan('train_u', args, size)
    lab = DataLoader(ds_l, batch_size=bs, drop_last=True, num_workers=0,
                     sampler=RandomSampler(ds_l, replacement=True, num_samples=n * bs,
                                           generator=torch.Generator().manual_seed(seed)))
    unl = DataLoader(ds_u, batch_size=bs, drop_last=True, num_workers=0,
                     sampler=RandomSampler(ds_u, replacement=True, num_samples=n * bs,
                                           generator=torch.Generator().manual_seed(seed + 1)))
    L = [b for b, _ in zip(lab, range(n))]
    U = [b for b, _ in zip(unl, range(n))]
    return L, U


def validation_crops(cfg, args, n, bs, seed=0):
    """Fixed validation crops for the diagnostic gradient g_v: one crop per
    volume, centred on a foreground voxel drawn with a fixed seed. Positions
    are fixed BEFORE anything is measured and never chosen by a result."""
    size = cfg['cfg']['crop_size']
    ds = SemiOrgan('val', args, size)
    rng = np.random.RandomState(seed)
    order = rng.permutation(len(ds))[:n * bs]
    crops = []
    for idx in order:
        img, mask = ds[int(idx)]
        img = img.numpy().squeeze()
        mask = mask.numpy().squeeze()
        pad = [((s - d) // 2 + 1 if d < s else 0) for d, s in zip(img.shape, size)]
        pad = [(p, p) for p in pad]
        img = np.pad(img, pad, mode='constant')
        mask = np.pad(mask, pad, mode='constant', constant_values=255)
        fg = np.argwhere((mask > 0) & (mask != 255))
        c = fg[rng.randint(len(fg))] if len(fg) else np.array([d // 2 for d in img.shape])
        start = [int(np.clip(c[a] - s // 2, 0, img.shape[a] - s)) for a, s in enumerate(size)]
        sl = tuple(slice(start[a], start[a] + size[a]) for a in range(3))
        crops.append((torch.from_numpy(np.ascontiguousarray(img[sl])[None]).float(),
                      torch.from_numpy(np.ascontiguousarray(mask[sl])).long(), ds.name_list[int(idx)]))
    out = []
    for i in range(0, len(crops), bs):
        chunk = crops[i:i + bs]
        out.append(dict(img=torch.stack([c[0] for c in chunk]),
                        mask=torch.stack([c[1] for c in chunk]),
                        names=[c[2] for c in chunk]))
    return out


def checkpoints(which):
    """[(label, epoch, path, full_state)]"""
    out = []
    for item in which:
        label, path = item.split('=', 1)
        ck = torch.load(path, map_location='cpu', weights_only=False)
        epoch = int(ck.get('epoch', (ck.get('research_meta') or {}).get('epoch', -1)))
        out.append((label, epoch, path, 'optimizer' in ck))
        del ck
    return out


def load_model(state, nclass):
    m = kaiming_normal_init_weight(unet_3D_wtcls(in_chns=1, class_num=nclass).cuda()).cuda()
    m.load_state_dict(state)
    return m


# ---------------------------------------------------------------------------
# losses exactly as the reference loop forms them (lambda_u = 1.0)
# ---------------------------------------------------------------------------

def sup_loss(pred, mask, den):
    ce, dice, _ = weighted_supervised_loss(
        pred, mask, torch.ones_like(mask, dtype=pred.dtype),
        ce_denominator=den, ignore_index=255)
    return (ce + dice) / 2.0


def u_loss(model, model_ema, ub, conf_thresh):
    """Teacher pseudo-labels on the weak view, the student's U loss on the
    strong view, and the tensors that define it."""
    with torch.no_grad():
        probs = model_ema(ub['img_w']).softmax(dim=1)
    conf, pseudo = probs.max(dim=1)
    valid = ub['ignore'] != 255
    sel = (conf >= conf_thresh) & valid
    pred = model(ub['img_s'])
    loss_u = (F.cross_entropy(pred, pseudo, reduction='none') * sel).sum() / valid.sum().clamp_min(1)
    return loss_u, dict(pseudo=pseudo, sel=sel, valid=valid)


def eval_losses(model, lb, ub, terms, vb, den):
    """Losses of a model in eval mode on the fixed diagnostic samples: the
    labelled batch, the unlabelled batch (same teacher targets) and the
    validation probe batch."""
    model.eval()
    with torch.no_grad():
        ls = float(sup_loss(model(lb['img']), lb['mask'], den).item())
        pred = model(ub['img_s'])
        lu = float(((F.cross_entropy(pred, terms['pseudo'], reduction='none') * terms['sel']).sum()
                    / terms['valid'].sum().clamp_min(1)).item())
        lv = float(sup_loss(model(vb['img']), vb['mask'], den).item())
    return ls, lu, lv


def _gsq(named, grads):
    """Squared norm per network part (float64, one sync per tensor list)."""
    out = {g: 0.0 for g in GROUPS}
    live = [i for i, x in enumerate(grads) if x is not None]
    if live:
        for i, n in zip(live, torch._foreach_norm([grads[i].detach().double() for i in live])):
            out[M.layer_group(named[i][0])] += float(n.item()) ** 2
    return out


def _gdot(named, a, b):
    """Per-part inner products."""
    out = {g: 0.0 for g in GROUPS}
    for (name, _), x, y in zip(named, a, b):
        if x is not None and y is not None:
            out[M.layer_group(name)] += float((x.detach().double() * y.detach().double()).sum().item())
    return out


def _cos(d, na, nb):
    return d / (na * nb) if na > 0 and nb > 0 else float('nan')


# ---------------------------------------------------------------------------
# one checkpoint
# ---------------------------------------------------------------------------

def probe_checkpoint(label, epoch, path, full_state, L, U, VAL, cfg, nclass, r_ref, den):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    model = load_model(ck['model'], nclass)
    model_ema = load_model(ck['model_ema'], nclass)
    model_ema.eval()
    named = list(model.named_parameters())
    params = [p for _, p in named]
    iters = int(ck.get('iter_num', (epoch + 1) * A.ITERS_PER_EPOCH))
    lr = (float(ck['optimizer']['param_groups'][0]['lr']) if full_state
          else 0.1 * (1 - iters / (A.EPOCHS * A.ITERS_PER_EPOCH)) ** 0.9)
    conf_thresh = float(cfg['cfg']['conf_thresh'])
    rows, lrows = [], []
    for k, (lb, ub, vb) in enumerate(zip(L, U, VAL)):
        lb = dict(img=lb[0].cuda(), mask=lb[1].cuda())
        ub = dict(img_w=ub[0].cuda(), img_s=ub[1].cuda(), ignore=ub[2].cuda())
        vb = dict(img=vb['img'].cuda(), mask=vb['mask'].cuda())
        model.train()
        torch.manual_seed(1000 + k)                    # one dropout mask per batch index
        g_s = torch.autograd.grad(sup_loss(model(lb['img']), lb['mask'], den), params,
                                  allow_unused=True)
        torch.manual_seed(2000 + k)
        loss_u, terms = u_loss(model, model_ema, ub, conf_thresh)
        g_u = torch.autograd.grad(loss_u, params, allow_unused=True)
        torch.manual_seed(3000 + k)                    # diagnostic gradient only
        g_v = torch.autograd.grad(sup_loss(model(vb['img']), vb['mask'], den), params,
                                  allow_unused=True)
        model.zero_grad(set_to_none=True)
        dec = V.decompose_gradient(g_s, g_u)
        base = M.grad_stats(g_s, g_u)
        vecs = {'s': g_s, 'u': g_u, 'par_pos': dec['parallel_pos'],
                'par_neg': dec['parallel_neg'], 'perp': dec['perp'], 'v': g_v}
        nrm = {a: V.gradient_norm(x) for a, x in vecs.items()}
        dot_v = {a: V.gradient_dot(x, g_v) for a, x in vecs.items()}
        gsq = {a: _gsq(named, x) for a, x in vecs.items()}
        gdu = _gdot(named, g_u, g_v)
        gdp = _gdot(named, dec['perp'], g_v)
        gds = _gdot(named, g_s, g_v)
        gdsu = _gdot(named, g_s, g_u)
        n_sel = int(terms['sel'].sum().item())
        pre = eval_losses(model, lb, ub, terms, vb, den)
        for cid, mode in CANDIDATES:
            if cid == 'G0':                      # offline control: no U gradient at all
                h = [torch.zeros_like(p) for p in params]
                info = dict(lambda_eff=0.0, grad_cos_after=float('nan'), removed_norm=nrm['u'],
                            intervened=1.0, fallback='', grad_norm_u_after=0.0)
            else:
                op = V.GradientIntervention(mode, r_ref=r_ref)
                gen = torch.Generator(device=params[0].device).manual_seed(7919 * k + 17)
                h, info = op.transform(g_s, g_u, named=named, generator=gen)
            total = V.combine_gradients(g_s, h)
            nh, nt = V.gradient_norm(h), V.gradient_norm(total)
            row = dict(ckpt=label, epoch=epoch, iter_num=iters, batch=k, candidate=cid, mode=mode,
                       n_selected=n_sel, n_valid=int(terms['valid'].sum().item()),
                       loss_s0=pre[0], loss_u0=pre[1], loss_v0=pre[2], lr=lr,
                       norm_s=nrm['s'], norm_u=nrm['u'], norm_v=nrm['v'],
                       ratio=base['grad_ratio_u_l'], share=base['grad_share_u'],
                       cos_su=base['grad_cos_lu'], conflict=int(base['grad_conflict']),
                       norm_par_pos=dec['norm_parallel_pos'], norm_par_neg=dec['norm_parallel_neg'],
                       norm_perp=dec['norm_perp'], e_perp=dec['orth_energy'],
                       norm_h=nh, norm_total=nt, lambda_eff=info['lambda_eff'],
                       cos_h_s=info['grad_cos_after'], removed=info['removed_norm'],
                       intervened=info['intervened'], fallback=info['fallback'],
                       norm_h_after=info['grad_norm_u_after'])
            for a in vecs:
                row[f'dot_{a}_v'] = dot_v[a]
                row[f'cos_{a}_v'] = _cos(dot_v[a], nrm[a], nrm['v'])
            row.update(dot_h_v=V.gradient_dot(h, g_v), cos_h_v=_cos(V.gradient_dot(h, g_v), nh, nrm['v']),
                       dot_total_v=V.gradient_dot(total, g_v),
                       cos_total_v=_cos(V.gradient_dot(total, g_v), nt, nrm['v']))
            usq = {}
            if full_state:
                with torch.no_grad():
                    replica = copy.deepcopy(model)
                opt = AdamW(replica.parameters(), lr=lr, betas=(0.9, 0.999), weight_decay=0.001)
                opt.load_state_dict(copy.deepcopy(ck['optimizer']))
                for p, g in zip(replica.parameters(), total):
                    p.grad = None if g is None else g.detach().clone()
                before = [p.detach().clone() for p in replica.parameters()]
                opt.step()
                delta = [p.detach() - b for p, b in zip(replica.parameters(), before)]
                nd, nth = V.gradient_norm(delta), V.gradient_norm(before)
                usq = _gsq(named, delta)
                row.update(upd_norm=nd, upd_rel_norm=nd / nth if nth > 0 else float('nan'),
                           upd_cos_s=_cos(-V.gradient_dot(delta, g_s), nd, nrm['s']),
                           upd_cos_u=_cos(-V.gradient_dot(delta, g_u), nd, nrm['u']),
                           upd_cos_h=_cos(-V.gradient_dot(delta, h), nd, nh),
                           upd_cos_v=_cos(-V.gradient_dot(delta, g_v), nd, nrm['v']))
                post = eval_losses(replica, lb, ub, terms, vb, den)
                del replica, opt, delta, before
            else:
                row.update(upd_norm=float('nan'), upd_rel_norm=float('nan'), upd_cos_s=float('nan'),
                           upd_cos_u=float('nan'), upd_cos_h=float('nan'), upd_cos_v=float('nan'))
                post = (float('nan'),) * 3
            row.update(loss_s1=post[0], loss_u1=post[1], loss_v1=post[2],
                       d_loss_s=post[0] - pre[0], d_loss_u=post[1] - pre[1],
                       d_loss_v=post[2] - pre[2])
            rows.append(row)
            hsq = _gsq(named, h)
            for g in GROUPS:
                ns_g, nu_g = math.sqrt(gsq['s'][g]), math.sqrt(gsq['u'][g])
                lrows.append(dict(
                    ckpt=label, epoch=epoch, batch=k, candidate=cid, group=g,
                    norm_s=ns_g, norm_u=nu_g,
                    ratio_k=nu_g / ns_g if ns_g > 0 else float('nan'),
                    cos_k=gdsu[g] / (ns_g * nu_g) if ns_g > 0 and nu_g > 0 else float('nan'),
                    norm_par_pos_k=math.sqrt(gsq['par_pos'][g]),
                    norm_par_neg_k=math.sqrt(gsq['par_neg'][g]),
                    norm_perp_k=math.sqrt(gsq['perp'][g]),
                    norm_v=math.sqrt(gsq['v'][g]), norm_h=math.sqrt(hsq[g]),
                    dot_s_v=gds[g], dot_u_v=gdu[g], dot_perp_v=gdp[g],
                    dot_h_v=_gdot(named, h, g_v)[g],
                    upd_norm_k=math.sqrt(usq[g]) if usq else float('nan')))
        del lb, ub, vb, terms, g_s, g_u, g_v, dec, vecs, total, h, gsq, gdu, gdp, gdsu
        torch.cuda.empty_cache()
        print(f'   batch {k}: r={base["grad_ratio_u_l"]:.3f} cos={base["grad_cos_lu"]:.3f} '
              f'selected={n_sel}', flush=True)
    return rows, lrows


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--batches', type=int, default=8)
    ap.add_argument('--bs', type=int, default=2,
                    help='smaller than the training batch: the probe shares a GPU')
    ap.add_argument('--mem-gb', type=float, default=5.0, help='hard cap on this process (GB)')
    ap.add_argument('--epochs', default='early=fork_ep10.pth,middle=fork_ep34.pth',
                    help='label=path (relative to the REF directory) of full checkpoints')
    ap.add_argument('--val-per-batch', type=int, default=2,
                    help='validation crops behind each diagnostic gradient g_v')
    ap.add_argument('--hist', default='',
                    help='label=path (relative to the historical lambda_u = 1.0 run of seed '
                         '2026) of weights-only snapshots')
    ap.add_argument('--out', default=OUT_DIR)
    a = ap.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = a.device.split(':')[-1]
    cfg, args = ref_config()
    nclass = int(cfg['cfg']['nclass'])
    den = getattr(args, 'loss_denominator_control', 'retained_mean')
    torch.backends.cudnn.benchmark = False
    os.makedirs(a.out, exist_ok=True)
    if a.mem_gb > 0:
        torch.cuda.set_per_process_memory_fraction(
            min(a.mem_gb * (1 << 30) / torch.cuda.get_device_properties(0).total_memory, 1.0))
    which = [
        f'{lbl}={p if os.path.isabs(p) else os.path.join(A.REF_DIR, p)}'
        for lbl, p in (x.split('=', 1) for x in filter(None, a.epochs.split(',')))]
    which += [f'{lbl}={p if os.path.isabs(p) else os.path.join(A.HIST_DIR % A.HIST_EXP[0], p)}'
              for lbl, p in (x.split('=', 1) for x in filter(None, a.hist.split(',')))]
    L, U = fixed_batches(cfg, args, a.batches, a.bs)
    VAL = validation_crops(cfg, args, a.batches, a.val_per_batch)
    k = min(len(L), len(U), len(VAL))           # 20 validation volumes bound the number of triples
    L, U = L[:k], U[:k]
    a.batches = k
    print(f'{k} fixed batches (labelled and unlabelled bs {a.bs}); {sum(len(v["names"]) for v in VAL)} validation '
          f'crops ({a.val_per_batch} per batch)')
    for v in VAL:
        print('   validation crop:', v['names'])
    all_rows, all_l, t0 = [], [], time.time()
    for label, epoch, path, full in checkpoints(which):
        print(f'== {label} (epoch {epoch}, full state: {full}) {path}', flush=True)
        rows, lrows = probe_checkpoint(label, epoch, path, full, L, U, VAL, cfg, nclass,
                                       A.R_REF, den)
        all_rows += rows
        all_l += lrows
        print(f'   {len(rows)} rows; peak memory {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GB; '
              f'{time.time() - t0:.0f} s', flush=True)
    df, dl = pd.DataFrame(all_rows), pd.DataFrame(all_l)
    df.to_csv(os.path.join(a.out, 'probe_steps.csv'), index=False)
    dl.to_csv(os.path.join(a.out, 'probe_layerwise.csv'), index=False)
    summ = (df.drop(columns=['batch', 'iter_num']).groupby(['ckpt', 'epoch', 'candidate'])
            .mean(numeric_only=True).reset_index())
    summ['n_batches'] = (df.groupby(['ckpt', 'epoch', 'candidate']).size().values)
    summ.to_csv(os.path.join(a.out, 'probe_summary.csv'), index=False)
    lsum = (dl.drop(columns=['batch']).groupby(['ckpt', 'epoch', 'candidate', 'group'])
            .mean(numeric_only=True).reset_index())
    lsum.to_csv(os.path.join(a.out, 'probe_layerwise_summary.csv'), index=False)
    json.dump(dict(when=time.strftime('%F %T'), batches=a.batches, bs=a.bs,
                   checkpoints={lbl: dict(epoch=e, path=p, full_state=f) for lbl, e, p, f in checkpoints(which)},
                   val_crops=[v['names'] for v in VAL], r_ref=A.R_REF,
                   peak_gb=torch.cuda.max_memory_allocated() / 2 ** 30,
                   seconds=time.time() - t0, gpu=a.device,
                   note=('g_v is a diagnostic gradient on fixed validation crops; it entered no '
                         'update, projection, weight or selection. Virtual steps use deep copies. '
                         'Losses after a virtual step are evaluated in eval mode (no dropout).')),
              open(os.path.join(a.out, 'probe_meta.json'), 'w'), indent=1)
    print(summ[['ckpt', 'candidate', 'ratio', 'cos_su', 'cos_u_v', 'cos_h_v', 'cos_total_v',
                'lambda_eff', 'upd_cos_v', 'd_loss_v']].to_string(float_format=lambda x: f'{x:.4g}'))
    print('wrote', a.out)


if __name__ == '__main__':
    main()
