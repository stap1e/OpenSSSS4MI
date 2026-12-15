# Research Task SGDyna: shared machinery of the OFFLINE diagnostics
# (Experiments A, B, C / F, E, G). Nothing here trains: models are loaded from
# the full REF checkpoints, every gradient is taken at a fixed state on fixed
# batches, and every virtual update is made on a deep copy.
#
#   memory     every batch of 4 crops is computed on two halves with EXACT
#              batch semantics: the supervised CE / Dice terms and the FixMatch
#              U loss are additive over halves once the full-batch
#              denominators and Dice masses are known (split_sup_grad /
#              split_u_grad), so a 4-crop gradient needs the memory of 2 crops
#              and fits next to a training run.
#   dropout    one fixed torch seed per batch and half: the student is in train
#              mode as in training; the teacher is in eval mode.
#   validation validation cases are read by the OFFLINE evaluator only: their
#              ground truth enters the diagnostic risk R_V and the diagnostic
#              gradient g_V (first-order dot products), never an update,
#              a projection, a weight, a selection or a hyper-parameter.
import copy
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader
from torch.utils.data import RandomSampler
from torch.utils.data.dataloader import default_collate

from semi.experiments import umech_v2_probe as P
from semi.experiments.common import u_mech as M
from semi.experiments.common import umech_v2 as V
from semi.experiments.common.u_data import TrainUDataset, read_split
from semi.experiments.sgdyna import config as C

BASE_DIR = './data/FLARE22-320'
OFFLINE_DIR = os.path.join(C.OUT_DIR, 'offline')
EPS_DICE = 1e-6
_DROPOUT = (torch.nn.Dropout, torch.nn.Dropout1d, torch.nn.Dropout2d, torch.nn.Dropout3d,
            torch.nn.AlphaDropout)


def setup(device, mem_gb):
    os.environ['CUDA_VISIBLE_DEVICES'] = device.split(':')[-1]
    # elastic segments: under a per-process cap the classic allocator failed with 1.4 GiB
    # "reserved but unallocated" (Experiment C, first run); set before CUDA is initialised
    os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
    torch.backends.cudnn.benchmark = True          # as the training loop (train_core)
    os.makedirs(OFFLINE_DIR, exist_ok=True)
    os.makedirs(C.TABLE_DIR, exist_ok=True)
    if mem_gb > 0:
        torch.cuda.set_per_process_memory_fraction(
            min(mem_gb * (1 << 30) / torch.cuda.get_device_properties(0).total_memory, 1.0))
    torch.set_num_threads(max(4, min(16, (os.cpu_count() or 8) // 16)))


def ref_config():
    cfg, args = P.ref_config()
    return cfg, args


# ---------------------------------------------------------------------------
# checkpoints
# ---------------------------------------------------------------------------

def load_state(path, nclass):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    model = P.load_model(ck['model'], nclass)
    model_ema = P.load_model(ck['model_ema'], nclass)
    model_ema.eval()
    return ck, model, model_ema


def ck_lr(ck, iters, total_iters):
    if ck.get('optimizer'):
        return float(ck['optimizer']['param_groups'][0]['lr'])
    return float(C.BASE_LR) * (1 - iters / max(total_iters, 1)) ** C.POLY_POWER


# ---------------------------------------------------------------------------
# fixed batches
# ---------------------------------------------------------------------------

def labeled_batches(cfg, args, n, bs, seed):
    """n labelled batches of the training pipeline (first labelnum cases)."""
    return P.fixed_batches(cfg, args, n, bs, seed=seed)[0]


def unlabeled_batches(cfg, args, n, bs, seed):
    """n real unlabelled batches (train_u, the 2000-volume pool)."""
    return P.fixed_batches(cfg, args, n, bs, seed=seed)[1]


def gt_unlabeled_batches(args, cfg, names, n, bs, seed):
    """n batches of the UNLABELLED pipeline (weak view, strong view, ignore
    mask, cut-mix box) on label-carrying volumes, with the aligned ground-truth
    crop as a 5th element. Used for the labelled cases (Source L), the
    hidden-GT cases (Source H) and, as a pure diagnostic, the validation cases.
    The ground truth is read only by the evaluator."""
    size = cfg['cfg']['crop_size']
    np.random.seed(seed)
    torch.manual_seed(seed)
    ds = TrainUDataset(args, size, names=list(names), image_subdir='labeled_h5', with_gt=True)
    loader = DataLoader(ds, batch_size=bs, drop_last=True, num_workers=0,
                        sampler=RandomSampler(ds, replacement=True, num_samples=n * bs,
                                              generator=torch.Generator().manual_seed(seed + 1)),
                        collate_fn=default_collate)
    return [b for b, _ in zip(loader, range(n))]


def pool_batches(cfg, args, names, n, bs, seed, image_subdir='unlabeled_h5'):
    """Unlabelled-pipeline batches of an explicit pool of volumes, read without
    any label (Experiment E: the full pool, a subset of it, the labelled cases
    used as an unlabelled pool)."""
    size = cfg['cfg']['crop_size']
    np.random.seed(seed)
    torch.manual_seed(seed)
    ds = TrainUDataset(args, size, names=list(names), image_subdir=image_subdir, with_gt=False)
    loader = DataLoader(ds, batch_size=bs, drop_last=True, num_workers=0,
                        sampler=RandomSampler(ds, replacement=True, num_samples=n * bs,
                                              generator=torch.Generator().manual_seed(seed + 1)),
                        collate_fn=default_collate)
    return [b for b, _ in zip(loader, range(n))]


def validation_crops(cfg, args, n, bs, seed=0):
    """Fixed validation crops for R_V and g_V (diagnostic only), as in the
    V2 probe: one crop per draw, centred on a foreground voxel drawn with a
    fixed seed."""
    return P.validation_crops(cfg, args, n, bs, seed=seed)


def to_u(batch):
    """CPU batch of the unlabelled pipeline -> dict of CUDA tensors."""
    keys = ['img_w', 'img_s', 'ignore', 'box', 'gt']
    return {k: v.cuda(non_blocking=True) for k, v in zip(keys, batch)}


def to_l(batch):
    return dict(img=batch[0].cuda(non_blocking=True), mask=batch[1].cuda(non_blocking=True))


# ---------------------------------------------------------------------------
# exact 4-crop gradients on 2-crop halves
# ---------------------------------------------------------------------------

def train_mode(model):
    """Training mode as in the loop, except that the dropout modules stay in
    eval mode when model.no_dropout is set (diagnostic passes only)."""
    model.train()
    if getattr(model, 'no_dropout', False):
        for m in model.modules():
            if isinstance(m, _DROPOUT):
                m.eval()


def release_graph_caches(model):
    """unet_3D_wtcls stores its skip connections as module attributes; after a
    gradient-enabled forward they keep the whole backward graph alive. Drop
    them once the gradients are taken (the next forward recreates them)."""
    for m in model.modules():
        for k, v in list(m.__dict__.items()):
            if torch.is_tensor(v) and v.grad_fn is not None:
                delattr(m, k)


def _dice_totals(probs, mask, nclass, ignore=255):
    """Per foreground class: I_c = sum p_c gt_c, P_c = sum p_c (valid), G_c = |gt_c|."""
    valid = mask != ignore
    out = []
    for c in range(1, nclass):
        gt_c = (mask == c) & valid
        g = float(gt_c.sum().item())
        if g <= 0:
            out.append((0.0, 0.0, 0.0))
            continue
        p = probs[:, c]
        out.append((float((p * gt_c).sum().item()), float(p[valid].sum().item()), g))
    return out


def split_sup_grad(model, lb, params, nclass, seed, den='retained_mean', parts=None):
    """EXACT gradient of the training supervised loss L_s = (CE + Dice) / 2 of
    the WHOLE labelled batch (binary weights, as in the reference loop),
    computed on `parts` consecutive halves of the batch. Each half is run
    twice with the same dropout seed: once without gradients for the batch
    totals, once with a surrogate whose gradient is the half's share of the
    batch gradient (the CE and Dice sums are additive over halves)."""
    img, mask = lb['img'], lb['mask']
    n = img.shape[0]
    parts = parts or n                          # one crop per slice: lowest peak memory
    h = n // parts
    valid_n = int((mask != 255).sum().item())
    if valid_n == 0:
        zero = sum(p.sum() for p in params) * 0.0
        return torch.autograd.grad(zero, params, allow_unused=True)
    d_ce = float(valid_n) if den == 'retained_mean' else float(valid_n)
    train_mode(model)
    totals, seeds = [], []
    for j in range(parts):
        s = seed * 100 + j
        seeds.append(s)
        torch.manual_seed(s)
        with torch.no_grad():
            pred = model(img[j * h:(j + 1) * h])
        totals.append(_dice_totals(pred.float().softmax(1), mask[j * h:(j + 1) * h], nclass))
    # full-batch Dice masses of the classes present in the batch
    act = [c for c in range(nclass - 1) if sum(t[c][2] for t in totals) > 0]
    grads, losses = [None] * len(params), []
    for j in range(parts):
        sl = slice(j * h, (j + 1) * h)
        torch.manual_seed(seeds[j])
        pred = model(img[sl])
        m = mask[sl]
        valid = m != 255
        ce_map = F.cross_entropy(pred, m.clamp(0, nclass - 1), reduction='none')
        ce = (ce_map * valid).sum() / d_ce
        probs = pred.float().softmax(1)
        terms = []
        for c in act:
            i_c, p_c, g_c = (sum(t[c][k] for t in totals) for k in range(3))
            gt_c = (m == c + 1) & valid
            i_j = (probs[:, c + 1] * gt_c).sum()
            p_j = (probs[:, c + 1] * valid).sum()
            denom = p_c + g_c + EPS_DICE
            terms.append(-2.0 * i_j / denom + (2.0 * i_c + EPS_DICE) * p_j / denom ** 2)
        dice = torch.stack(terms).mean() if terms else pred.sum() * 0.0
        g = torch.autograd.grad((ce + dice) / 2.0, params, allow_unused=True)
        grads = [None if a is None and b is None else (b if a is None else a if b is None else a + b)
                 for a, b in zip(grads, g)]
        losses.append(float(ce.item()))
    release_graph_caches(model)
    return grads


def full_sup_loss_eval(model, lb, nclass, den='retained_mean'):
    """The supervised loss value of the whole batch in one forward (no grad)."""
    with torch.no_grad():
        pred = model(lb['img'])
        return float(P.sup_loss(pred, lb['mask'], den).item())


def split_u_grad(model, model_ema, ub, params, tau, seed, parts=None, weight=1.0):
    """EXACT gradient of the reference U loss (lambda_u = weight) of the whole
    unlabelled batch: sum(CE * selected) / sum(valid), additive over halves
    once the full-batch denominator is fixed. Teacher targets come from the
    same EMA state for every half."""
    z = int((ub['ignore'] != 255).sum().item())
    n = ub['img_s'].shape[0]
    parts = parts or n
    h = n // parts
    train_mode(model)
    grads, stats = None, dict(loss=0.0, n_selected=0, n_valid=z)
    for j in range(parts):
        sl = slice(j * h, (j + 1) * h)
        torch.manual_seed(seed * 100 + j)
        with torch.no_grad():
            conf, pseudo = model_ema(ub['img_w'][sl]).softmax(1).max(1)
        valid = ub['ignore'][sl] != 255
        sel = ((conf >= tau) & valid).to(torch.float32)
        pred = model(ub['img_s'][sl])
        ce = F.cross_entropy(pred, pseudo, reduction='none')
        loss = (ce * sel).sum() / max(z, 1) * weight
        g = torch.autograd.grad(loss, params, allow_unused=True)
        grads = g if grads is None else [
            None if a is None and b is None else (b if a is None else a if b is None else a + b)
            for a, b in zip(grads, g)]
        stats['loss'] += float(loss.item())
        stats['n_selected'] += int(sel.sum().item())
    release_graph_caches(model)
    return grads, stats


# ---------------------------------------------------------------------------
# a set of gradients as one stacked matrix (CPU)
# ---------------------------------------------------------------------------

class GradientSet:
    """K gradient vectors of the model as a [K, P] float32 matrix on the CPU
    (P = 5.9 M): norms, means, Gram matrices and spectra in float64 on
    chunks of parameters; never a P x P covariance."""

    def __init__(self, grads_list, chunk=1 << 20):
        self.X = torch.stack([_flat(g) for g in grads_list]).float()
        self.chunk = chunk

    @property
    def k(self):
        return self.X.shape[0]

    def norms(self):
        return self.X.double().pow(2).sum(1).sqrt()

    def mean(self):
        return self.X.double().mean(0)

    def centered(self):
        return self.X.double() - self.mean()

    def gram(self, x=None):
        """x x^T in float64, chunked over parameters."""
        x = self.X if x is None else x
        out = torch.zeros(x.shape[0], x.shape[0], dtype=torch.float64)
        for i in range(0, x.shape[1], self.chunk):
            b = x[:, i:i + self.chunk].double()
            out += b @ b.T
        return out

    def spectrum(self, centered=True):
        """Eigenvalues (desc) of the empirical covariance (centered, / (K-1)) or
        of the uncentered second moment (/ K), and their sum."""
        x = self.centered() if centered else self.X.double()
        ev = torch.linalg.eigvalsh(self.gram(x)).flip(0).clamp_min(0)
        ev = ev / (x.shape[0] - 1 if centered else x.shape[0])
        return ev.tolist(), float(ev.sum())

    def dots(self, v):
        """<x_k, v> for every member (v: flat float vector)."""
        out = torch.zeros(self.k, dtype=torch.float64)
        for i in range(0, self.X.shape[1], self.chunk):
            out += self.X[:, i:i + self.chunk].double() @ v[i:i + self.chunk].double()
        return out

def _flat(grads):
    """list of parameter gradients (None allowed) -> one float32 CPU vector; a
    vector that is already flat is returned as is (never iterated element-wise)."""
    if torch.is_tensor(grads):
        return grads.detach().float().reshape(-1).cpu()
    return torch.cat([g.detach().float().reshape(-1).cpu() for g in grads if g is not None])


def unflat(vec, template):
    """flat CPU vector -> list of tensors shaped like `template` on its device."""
    out, i = [], 0
    for g in template:
        n = g.numel()
        out.append(vec[i:i + n].to(device=g.device, dtype=g.dtype).view_as(g).clone())
        i += n
    return out


def eff_rank(ev):
    ev = [e for e in ev if e > 0]
    s, s2 = sum(ev), sum(e * e for e in ev)
    return s * s / s2 if s2 > 0 else 0.0


def coherence(vecs):
    """||sum_k g_k||^2 / (K sum_k ||g_k||^2) in [0, 1]."""
    k = len(vecs)
    num = sum(vecs)
    den = k * float(sum(float(v.double().pow(2).sum()) for v in vecs))
    return float(num.double().pow(2).sum()) / den if den > 0 else float('nan')


def cos(a, b):
    na, nb = float(a.double().norm()), float(b.double().norm())
    return float((a.double() * b.double()).sum()) / (na * nb) if na > 0 and nb > 0 else float('nan')


def subspace_basis(gs, rel_tol=1e-8):
    """Orthonormal basis B [r, P] of the numerical span of the gradients of a
    GradientSet (rows), from the float64 eigen-decomposition of their K x K
    Gram matrix; r = number of eigenvalues above rel_tol x max."""
    g = gs.gram()
    ev, u = torch.linalg.eigh(g)
    ev, u = ev.flip(0), u.flip(1)
    keep = ev > rel_tol * float(ev[0])
    r = int(keep.sum())
    coef = u[:, keep] / ev[keep].sqrt()                 # K x r
    b = coef.T.double() @ gs.X.double()                # r x P
    return b.float(), ev.tolist(), r


def novelty(basis, gs):
    """Per member of gs: squared norm of the residual outside the orthonormal
    basis (explicit residual, float64)."""
    if basis.shape[0] == 0:
        return gs.norms().pow(2).tolist()
    c = torch.zeros(gs.k, basis.shape[0], dtype=torch.float64)
    for i in range(0, gs.X.shape[1], gs.chunk):
        c += gs.X[:, i:i + gs.chunk].double() @ basis[:, i:i + gs.chunk].double().T
    res = torch.zeros(gs.k, dtype=torch.float64)
    bt = basis.double()
    for i in range(0, gs.X.shape[1], gs.chunk):
        r = gs.X[:, i:i + gs.chunk].double() - c @ bt[:, i:i + gs.chunk]
        res += r.pow(2).sum(1)
    return res.tolist()


def d_share(res, vecs):
    """sum ||P_perp(g_i)||^2 / sum ||g_i||^2 from squared residuals."""
    den = sum(float(v.double().pow(2).sum()) for v in vecs)
    return sum(res) / den if den > 0 else float('nan')


# ---------------------------------------------------------------------------
# diagnostic risk on validation crops
# ---------------------------------------------------------------------------

def risk_eval(model, vb, nclass, model_ema=None):
    """R_V and its parts on one validation batch (eval mode): supervised CE +
    Dice (the training loss on ground truth), mean true-class margin over the
    foreground and over all valid voxels, accuracy, per-organ margin sums."""
    was = model.training
    model.eval()
    with torch.no_grad():
        pred = model(vb['img'])
        mask = vb['mask']
        valid = mask != 255
        ce_map = F.cross_entropy(pred, mask.clamp(0, nclass - 1), reduction='none')
        ce = float((ce_map * valid).sum().item()) / max(int(valid.sum().item()), 1)
        probs = pred.float().softmax(1)
        dice_terms = []
        for c in range(1, nclass):
            gt_c = (mask == c) & valid
            if float(gt_c.sum().item()) > 0:
                p = probs[:, c]
                dice_terms.append(1 - (2 * float((p * gt_c).sum().item()) + EPS_DICE)
                                  / (float(p[valid].sum().item()) + float(gt_c.sum().item()) + EPS_DICE))
        dice = float(np.mean(dice_terms)) if dice_terms else float('nan')
        z = pred.float()
        zt = z.gather(1, mask.clamp(0, nclass - 1).unsqueeze(1)).squeeze(1)
        z_other = z.clone()
        z_other.scatter_(1, mask.clamp(0, nclass - 1).unsqueeze(1), float('-inf'))
        margin = zt - z_other.max(1).values
        fg = valid & (mask > 0)
        m_fg = float(margin[fg].sum().item()) / max(int(fg.sum().item()), 1)
        m_all = float(margin[valid].sum().item()) / max(int(valid.sum().item()), 1)
        acc = float((pred.argmax(1) == mask)[valid].float().mean().item())
        per_organ = {c: (float(margin[(mask == c) & valid].sum().item()), int(((mask == c) & valid).sum().item()))
                     for c in range(1, nclass)}
    model.train(was)
    return dict(ce=ce, dice_loss=dice, sup=(ce + dice) / 2, margin_fg=m_fg, margin_all=m_all,
                acc=acc, n_valid=int(valid.sum().item()), n_fg=int(fg.sum().item()), per_organ=per_organ)


def risk_set(model, val, nclass):
    """R_V over a list of validation batches (losses pooled by valid voxels,
    margins by their voxels)."""
    rows = [risk_eval(model, vb, nclass) for vb in val]
    nv = sum(r['n_valid'] for r in rows) or 1
    nfg = sum(r['n_fg'] for r in rows) or 1
    out = dict(
        ce=sum(r['ce'] * r['n_valid'] for r in rows) / nv,
        dice_loss=float(np.mean([r['dice_loss'] for r in rows])),
        margin_fg=sum(r['margin_fg'] * r['n_fg'] for r in rows) / nfg,
        margin_all=sum(r['margin_all'] * r['n_valid'] for r in rows) / nfg,
        acc=sum(r['acc'] * r['n_valid'] for r in rows) / nv)
    out['sup'] = (out['ce'] + out['dice_loss']) / 2
    per = {}
    for c in rows[0]['per_organ']:
        num = sum(r['per_organ'][c][0] for r in rows)
        n = sum(r['per_organ'][c][1] for r in rows)
        per[c] = num / n if n else float('nan')
    out['per_organ_margin'] = per
    return out


def adam_update(model, opt_state, lr, grad, template):
    """Parameter change of ONE AdamW step with the saved optimiser state, on a
    deep copy (as umech_v2_adam_scale.adam_update)."""
    with torch.no_grad():
        model(template)
        replica = copy.deepcopy(model)
    opt = AdamW(replica.parameters(), lr=lr, betas=(0.9, 0.999), weight_decay=0.001)
    opt.load_state_dict(copy.deepcopy(opt_state))
    for p, g in zip(replica.parameters(), grad):
        p.grad = None if g is None else g.detach().clone()
    before = [p.detach().clone() for p in replica]
    opt.step()
    delta = [p.detach() - b for p, b in zip(replica.parameters(), before)]
    del replica, opt, before
    return delta


def gnorm(grads):
    return V.gradient_norm(grads)


def gdot(a, b):
    return V.gradient_dot(a, b)


def gcos(a, b):
    return V.gradient_cosine(a, b)


def gadd(a, b, ka=1.0, kb=1.0):
    return [None if (x is None and y is None) else
            (ka * x if y is None else kb * y if x is None else ka * x + kb * y)
            for x, y in zip(a, b)]


def gscale(k, a):
    return [None if x is None else k * x for x in a]


def validation_gradient(model, params, val, nclass, den='retained_mean'):
    """g_V = grad of the diagnostic validation risk: the supervised loss on
    validation crops with the dropout modules held in eval mode (the
    diagnostic direction should not itself be noisy). First-order dot
    products only: g_V never enters an update, a projection, a weight or a
    selection."""
    was = getattr(model, 'no_dropout', False)
    model.no_dropout = True
    try:
        g = None
        for k, vb in enumerate(val):
            gi = split_sup_grad(model, dict(img=vb['img'].cuda(), mask=vb['mask'].cuda()), params,
                                nclass, 3000 + k, den)
            g = gi if g is None else gadd(g, gi)
    finally:
        model.no_dropout = was
    return gscale(1.0 / len(val), g)


def now():
    return time.strftime('%F %T')


def log(msg):
    print(f'[{now()}] {msg}', flush=True)


def write_csv(df, path):
    """Atomic: a reader (the scheduler's done-check, the report step) never sees
    a half-written file, so an existing file means a finished checkpoint."""
    import pandas as pd
    tmp = path + '.tmp'
    pd.DataFrame(df).to_csv(tmp, index=False)
    os.replace(tmp, path)


def nan():
    return float('nan')
