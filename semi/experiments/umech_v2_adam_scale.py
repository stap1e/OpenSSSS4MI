"""umech_v2_adam_scale.py — does the SCALE of a gradient change the AdamW update, and how much does
the natural U term (or any constructed U gradient) change it? (offline; zero training; reference
checkpoints with their saved optimiser state)

With AdamW the update m_hat / sqrt(v_hat) + wd * theta does not depend on a constant rescaling of
the gradient when sqrt(v_hat) is large against epsilon; the decoupled weight decay never depends
on the gradient. In this network most parameters have a second moment far below 100 epsilon (see
the workbook sheet `Adam_Epsilon`), so the scale of a gradient does matter here. This script
measures it: with the saved AdamW state of the reference run and on fixed training batches (the
same draws as the probe; one fixed dropout mask per crop group), the parameter change of ONE step
is computed for

    s           the supervised gradient alone
    s x 0.1, s x 10, s x (1+r)      rescalings of s (r = natural ratio of the batch; G2's scale)
    natural     g_s + g_u
    G2, G3, G4, G5, G6, G2tn        g_s + the gradient each arm constructs (training-loop compositions)

The rescalings are read against the update of `s`, the arm gradients against the update of
`natural`. No validation data is used; every run directory is read only. A batch of `bs` crops can
be computed on groups of `split` crops and averaged, so that the check fits next to a training run.
Output: offline/adam_scale{,_summary,_groups}.csv, adam_scale_meta.json.
"""
import argparse
import copy
import json
import os
import sys
import time

import pandas as pd
import torch
from torch.optim import AdamW

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))

from semi.experiments import umech_v2_probe as P  # noqa: E402
from semi.experiments import umech_v2_arms as A  # noqa: E402
from semi.experiments.common import u_mech as M  # noqa: E402
from semi.experiments.common import umech_v2 as V  # noqa: E402

OUT_DIR = os.path.join(A.OUT_DIR, 'offline')
EPS = 1e-8
SCALE = ('s_x0.1', 's_x10', 's_x(1+r)')          # rescalings of the supervised gradient, read against `s`
# the constructed gradients of the arms (the compositions the training loop uses)
ARMS = {'G2': 'v2_supervised_aligned', 'G3': 'v2_natural_orthogonal', 'G4': 'v2_random_orthogonal',
        'G5': 'v2_remove_conflict', 'G6': 'v2_magnitude_regulated', 'G2tn': 'supervised_aligned_totalnorm'}
AGAINST_NATURAL = ('s',) + tuple(ARMS)


def adam_update(model, opt_state, lr, grad, template):
    """Parameter change of one AdamW step on a deep copy that carries the saved optimiser state."""
    with torch.no_grad():
        # the weight-normalised parameters are recomputed by the forward pre-hook: under no_grad
        # they are plain tensors, which a deepcopy needs (a grad-mode forward leaves non-leaf tensors)
        model(template)
        replica = copy.deepcopy(model)
    opt = AdamW(replica.parameters(), lr=lr, betas=(0.9, 0.999), weight_decay=0.001)
    opt.load_state_dict(copy.deepcopy(opt_state))
    for p, g in zip(replica.parameters(), grad):
        p.grad = None if g is None else g.detach().clone()
    before = [p.detach().clone() for p in replica.parameters()]
    opt.step()
    delta = [p.detach() - b for p, b in zip(replica.parameters(), before)]
    del replica, opt, before
    return delta


def accumulate(acc, g):
    return [None if (a is None and b is None) else (b if a is None else (a if b is None else a + b))
            for a, b in zip(acc, g)]


def scale(g, k):
    return [None if x is None else x * k for x in g]


def add(a, b):
    return accumulate(accumulate([None] * len(a), a), b)


def sub(a, b):
    return accumulate(a, scale(b, -1.0))


def grads_split(model, model_ema, lb, ub, params, conf_thresh, den, k, split):
    """Gradients of a batch of bs crops, computed on `split` consecutive groups of it and averaged
    (both losses are means over the batch, so this is the bs gradient up to the dropout masks)."""
    gs, gu, terms = [None] * len(params), [None] * len(params), None
    n = lb['img'].shape[0]
    for i in range(0, n, split):
        lh = dict(img=lb['img'][i:i + split], mask=lb['mask'][i:i + split])
        uh = dict(img_w=ub['img_w'][i:i + split], img_s=ub['img_s'][i:i + split],
                  ignore=ub['ignore'][i:i + split])
        model.train()
        torch.manual_seed(1000 + 10 * k + i)            # one dropout mask per batch and group
        g = torch.autograd.grad(P.sup_loss(model(lh['img']), lh['mask'], den), params, allow_unused=True)
        gs = accumulate(gs, g)
        torch.manual_seed(2000 + 10 * k + i)
        loss_u, terms = P.u_loss(model, model_ema, uh, conf_thresh)
        g = torch.autograd.grad(loss_u, params, allow_unused=True)
        gu = accumulate(gu, g)
    parts = n // split
    return scale(gs, 1.0 / parts), scale(gu, 1.0 / parts), terms


def run_checkpoint(label, epoch, path, L, U, cfg, nclass, den, split=0):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    model = P.load_model(ck['model'], nclass)
    model_ema = P.load_model(ck['model_ema'], nclass)
    model_ema.eval()
    named = list(model.named_parameters())
    params = [p for _, p in named]
    opt_state = ck['optimizer']
    lr = float(opt_state['param_groups'][0]['lr'])
    conf_thresh = float(cfg['cfg']['conf_thresh'])
    rows, lrows = [], []
    for k, (lb, ub) in enumerate(zip(L, U)):
        lb = dict(img=lb[0].cuda(), mask=lb[1].cuda())
        ub = dict(img_w=ub[0].cuda(), img_s=ub[1].cuda(), ignore=ub[2].cuda())
        if split:
            g_s, g_u, terms = grads_split(model, model_ema, lb, ub, params, conf_thresh, den, k, split)
        else:
            model.train()
            torch.manual_seed(1000 + k)                # the dropout masks of the probe
            g_s = torch.autograd.grad(P.sup_loss(model(lb['img']), lb['mask'], den), params,
                                      allow_unused=True)
            torch.manual_seed(2000 + k)
            loss_u, terms = P.u_loss(model, model_ema, ub, conf_thresh)
            g_u = torch.autograd.grad(loss_u, params, allow_unused=True)
        model.zero_grad(set_to_none=True)
        ns, nu = V.gradient_norm(g_s), V.gradient_norm(g_u)
        r = nu / ns if ns > 0 else float('nan')
        gen = torch.Generator(device=params[0].device).manual_seed(7919 * k + 17)
        applied, info = {}, {}
        for cid, mode in ARMS.items():
            op = V.GradientIntervention(mode, r_ref=A.R_REF)
            h, inf = op.transform(g_s, g_u, named=named, generator=gen)
            applied[cid], info[cid] = add(g_s, h), inf
        # one candidate gradient at a time: the GPU is shared with a training run
        todo = [('s', g_s), ('natural', add(g_s, g_u))] + [(c, applied[c]) for c in ARMS] + \
               [('s_x0.1', scale(g_s, 0.1)), ('s_x10', scale(g_s, 10.0)), ('s_x(1+r)', scale(g_s, 1.0 + r))]
        delta = {}
        for c, g in todo:
            delta[c] = adam_update(model, opt_state, lr, g, lb['img'][:1])
            del g
        nd = {c: V.gradient_norm(x) for c, x in delta.items()}
        row = dict(ckpt=label, epoch=epoch, batch=k, lr=lr, iter_num=int(ck.get('iter_num', -1)),
                   n_selected=int(terms['sel'].sum().item()), norm_s=ns, norm_u=nu, ratio=r)
        for c in SCALE:
            row[f'cos_{c}_vs_s'] = V.gradient_dot(delta[c], delta['s']) / (nd[c] * nd['s'])
            row[f'normratio_{c}_vs_s'] = nd[c] / nd['s']
        for c in AGAINST_NATURAL:
            d = sub(delta[c], delta['natural'])
            row[f'cos_{c}_vs_natural'] = V.gradient_dot(delta[c], delta['natural']) / (nd[c] * nd['natural'])
            row[f'normratio_{c}_vs_natural'] = nd[c] / nd['natural']
            row[f'rel_change_{c}_vs_natural'] = V.gradient_norm(d) / nd['natural']
            if c in info:
                row[f'lambda_eff_{c}'] = info[c]['lambda_eff']
                row[f'intervened_{c}'] = info[c]['intervened']
                row[f'fallback_{c}'] = info[c]['fallback']
        row.update(norm_update_natural=nd['natural'], norm_update_s=nd['s'])
        # where the natural U term moves the update (squared change per network part)
        d = sub(delta['natural'], delta['s'])
        sq = P._gsq(named, d)
        tot = sum(sq.values())
        for g in M.GROUPS + ('other',):
            lrows.append(dict(ckpt=label, epoch=epoch, batch=k, group=g,
                              share_change_u2=sq.get(g, float('nan')) / tot if tot > 0 else float('nan')))
        rows.append(row)
        del lb, ub, g_s, g_u, applied, d, delta
        torch.cuda.empty_cache()
    del ck, model, model_ema
    torch.cuda.empty_cache()
    return rows, lrows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--batches', type=int, default=10)
    ap.add_argument('--bs', type=int, default=4, help='the training batch size')
    ap.add_argument('--split', type=int, default=2,
                    help='compute each batch on consecutive groups of this many crops and averaged (0 = at once)')
    ap.add_argument('--mem-gb', type=float, default=5.0)
    ap.add_argument('--epochs', default='early=fork_ep10.pth,middle=fork_ep34.pth,late=fork_ep52.pth,final=latest.pth',
                    help='label=path (relative to the REF directory) of full checkpoints')
    ap.add_argument('--out', default=OUT_DIR)
    a = ap.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = a.device.split(':')[-1]
    cfg, args = P.ref_config()
    nclass = int(cfg['cfg']['nclass'])
    den = getattr(args, 'loss_denominator_control', 'retained_mean')
    torch.backends.cudnn.benchmark = False
    os.makedirs(a.out, exist_ok=True)
    if a.mem_gb > 0:
        torch.cuda.set_per_process_memory_fraction(
            min(a.mem_gb * (1 << 30) / torch.cuda.get_device_properties(0).total_memory, 1.0))
    which = [f'{lbl}={p if os.path.isabs(p) else os.path.join(A.REF_DIR, p)}'
             for lbl, p in (x.split('=', 1) for x in filter(None, a.epochs.split(',')))]
    L, U = P.fixed_batches(cfg, args, a.batches, a.bs)
    L, U = L[:a.batches], U[:a.batches]
    split = a.split if (a.split and a.split < a.bs and a.bs % a.split == 0) else 0
    rows, lrows, t0, used = [], [], time.time(), []
    for label, epoch, path, full in P.checkpoints(which):
        if not full:
            print(f'== {label}: weights only, skipped (no optimiser state)', flush=True)
            continue
        r, l = run_checkpoint(label, epoch, path, L, U, cfg, nclass, den, split)
        rows += r
        lrows += l
        used.append((label, epoch, path))
        print(f'== {label} (epoch {epoch}): lr {r[0]["lr"]:.4g}; {len(r)} batches; peak memory '
              f'{torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GB; {time.time() - t0:.0f} s', flush=True)
    df, dl = pd.DataFrame(rows), pd.DataFrame(lrows)
    df.to_csv(os.path.join(a.out, 'adam_scale.csv'), index=False)
    dl.to_csv(os.path.join(a.out, 'adam_scale_groups.csv'), index=False)
    summ = df.drop(columns=['batch', 'iter_num']).groupby(['ckpt', 'epoch']).mean(numeric_only=True).reset_index()
    summ['n_batches'] = df.groupby(['ckpt', 'epoch']).size().values
    summ.to_csv(os.path.join(a.out, 'adam_scale_summary.csv'), index=False)
    json.dump(dict(when=time.strftime('%F %T'), batches=a.batches, bs=a.bs, split=split, gpu=a.device,
                   seconds=time.time() - t0, peak_gb=torch.cuda.max_memory_allocated() / 2 ** 30,
                   checkpoints={lbl: dict(epoch=e, path=p) for lbl, e, p in used}, r_ref=A.R_REF, epsilon=EPS,
                   note='one AdamW step on a deep copy with the saved optimiser state of the reference run; '
                        'fixed training batches (drawn as in training), no validation data; '
                        'cos_*_vs_s / normratio_*_vs_s = rescaled supervised gradient against the supervised '
                        'gradient alone; cos_*_vs_natural etc. = an arm gradient against the natural gradient; '
                        'rel_change = ||update(candidate) - update(reference)|| / ||update(reference)||; '
                        f'each batch of {a.bs} crops was computed on groups of {split or a.bs} crops and averaged'),
              open(os.path.join(a.out, 'adam_scale_meta.json'), 'w'), indent=1)
    pd.set_option('display.width', 250)
    cols = ['ckpt', 'ratio'] + [f'{q}_{c}_vs_s' for c in SCALE for q in ('cos', 'normratio')] + \
           [f'{q}_{c}_vs_natural' for c in AGAINST_NATURAL for q in ('cos', 'rel_change')]
    print(summ[cols].round(4).to_string())
    print('wrote', os.path.join(a.out, 'adam_scale.csv'))


if __name__ == '__main__':
    main()
