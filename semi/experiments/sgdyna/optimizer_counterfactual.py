# Research Task SGDyna, Experiment C (task utility and real AdamW
# counterfactual updates) and Experiment F (function-space evolution).
#
# At a fixed REF state (weights + saved AdamW moments + the LR of that step),
# on fixed training batches, every candidate gradient gets ONE real AdamW step
# on a deep copy of the student; the copy is then evaluated on fixed validation
# crops and discarded. Validation ground truth enters only the diagnostic risk
# R_V (and the first-order dot products with its gradient g_V): it never takes
# part in an update, a projection, a weight or a selection.
#
#   C0  g_s                               (no U gradient)
#   C1  g_s + g_u                         (natural FixMatch)
#   C2  g_s + P_s(g_u)                    (component in the empirical supervised subspace)
#   C3  g_s + P_perp(g_u)                 (component outside it)
#   C4  g_s + block-matched random gradient
#   C5  G2  supervised-aligned             C6  G5  conflict removed (norm not restored)
#   C7  G5 norm-restored                   C8  G5 magnitude-only control
#   C2m / C3m  C2 / C3 with the raw U component rescaled to ||g_u||
#   S2  g_s + another supervised batch (held-out supervised data)
#   X_* counterfactual supervision: a labelled-case patch put through the
#       unlabelled pipeline; X_full / X_masked_gt / X_masked_pl against X0
#   every candidate also at EQUAL ACTUAL DISPLACEMENT (||dtheta|| matched to C1;
#   a geometric diagnostic, no longer an AdamW update)
#
# MarginalUnlabeledUtility = R_V(theta_s_next) - R_V(theta_su_next).
import copy
import math
import os

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.optim import AdamW

from semi.experiments.sgdyna import config as C
from semi.experiments.sgdyna import offline_common as O
from semi.experiments.sgdyna.counterfactual_supervision import batch_counterfactual
from semi.experiments.sgdyna.gradient_distribution import block_random, _residuals

CANDIDATES = ('C0', 'C1', 'C2', 'C2m', 'C3', 'C3m', 'C4', 'C5', 'C6', 'C7', 'C8', 'S2')
RAW_FUNCTIONAL = ('C1', 'C2', 'C3', 'C4', 'C5')        # ... also along the raw gradient direction
CF = ('X0', 'X_full', 'X_masked_gt', 'X_masked_pl')
N_SAMP = 2048                                         # sampled voxels per validation crop
EVAL_BS = 1                                           # validation crops per evaluation forward (decoder tensors are large)
M_KEYS = ('ce', 'dice_loss', 'dice_hard', 'margin_fg', 'margin_all', 'acc')


unflat = O.unflat


def flat_delta(delta):
    return torch.cat([d.reshape(-1) for d in delta])


def project(basis, vec, chunk=1 << 20):
    """(P_basis(v), v - P_basis(v)) for an orthonormal basis [r, P] and a flat vector."""
    c = torch.zeros(basis.shape[0], dtype=torch.float64)
    for i in range(0, vec.shape[0], chunk):
        c += basis[:, i:i + chunk].double() @ vec[i:i + chunk].double()
    proj = torch.zeros_like(vec)
    for i in range(0, vec.shape[0], chunk):
        proj[i:i + chunk] = c @ basis[:, i:i + chunk].double()
    return proj, vec - proj


# 让不同候选共享同一个模型状态和监督批次。分块随机对照用来区分
# 网络各层梯度幅度的作用与真实无标签方向的作用。
def build_candidates(g_s, g_u, basis, sizes, seed):
    """Total gradient of every candidate (float64 flat, CPU) and its U component."""
    fs, fu = O._flat(g_s).double(), O._flat(g_u).double()
    ns, nu = float(fs.norm()), float(fu.norm())
    d = float((fs * fu).sum())
    h = {'C0': torch.zeros_like(fu), 'C1': fu.clone()}
    ps, pp = project(basis, fu)
    h['C2'], h['C3'] = ps, pp
    h['C2m'] = ps * (nu / max(float(ps.norm()), 1e-30))
    h['C3m'] = pp * (nu / max(float(pp.norm()), 1e-30))
    h['C4'] = block_random([fu.float()], sizes, seed)[0].double()
    h['C5'] = fs * (nu / max(ns, 1e-30))
    perp_s = fu - fs * (d / max(ns * ns, 1e-30))
    h['C6'] = perp_s if d < 0 else fu.clone()
    h['C7'] = (perp_s * (nu / max(float(perp_s.norm()), 1e-30))) if d < 0 else fu.clone()
    h['C8'] = fu * (float(h['C6'].norm()) / max(nu, 1e-30))
    info = dict(norm_s=ns, norm_u=nu, cos_su=d / (ns * nu) if ns > 0 and nu > 0 else float('nan'),
                conflict=int(d < 0),
                u_in_subspace=float(ps.pow(2).sum()) / fu.pow(2).sum() if nu > 0 else float('nan'),
                numerical_rank=int(basis.shape[0]))
    return {c: fs + h[c] for c in h}, h, info


# 每个候选都从同一份 AdamW 历史开始。若共享动量缓冲区，后一个候选
# 会继承前一个候选的更新，结果将取决于遍历顺序。
def virtual_step(model, opt_state, lr, grad, weight_decay=C.WEIGHT_DECAY):
    """ONE AdamW step with the saved optimiser state on a deep copy. Returns
    (copy, dtheta); the original model and state are not touched."""
    with torch.no_grad():
        # under no_grad the skip connections the U-Net caches as attributes
        # (non-leaf tensors) can be copied; the original model is not touched
        replica = copy.deepcopy(model)
    opt = AdamW(replica.parameters(), lr=lr, betas=(0.9, 0.999), weight_decay=weight_decay)
    # 载入状态也会恢复参数组超参数，包括学习率。比较时以恢复后的组配置为准。
    opt.load_state_dict(copy.deepcopy(opt_state))
    for p, g in zip(replica.parameters(), grad):
        p.grad = None if g is None else g.detach().clone()
    before = [p.detach().clone() for p in replica.parameters()]
    opt.step()
    delta = [p.detach() - b for p, b in zip(replica.parameters(), before)]
    for p in replica.parameters():
        p.grad = None
    del before, opt
    return replica, delta


def displaced_copy(model, delta, k=1.0):
    """theta + k * delta on a deep copy (a geometric displacement, NOT an optimiser step)."""
    with torch.no_grad():
        replica = copy.deepcopy(model)
        for p, d in zip(replica.parameters(), delta):
            p.add_(d * k)
    return replica


def opt_checksum(opt_state):
    return float(sum(float(v.double().sum().item()) for s in opt_state['state'].values()
                     for v in s.values() if torch.is_tensor(v) and v.is_floating_point()))


class Evaluator:
    """R_V on fixed validation crops (eval mode) with the detail the function-space
    analysis needs: per-case / per-organ sums, voxel-wise correctness and
    true-class margin against the baseline, sampled centered logits."""

    def __init__(self, val, nclass, n_samp=N_SAMP, seed=0, bs=EVAL_BS, device='cuda'):
        self.nclass, self.n_samp, self.device = nclass, n_samp, device
        imgs = torch.cat([vb['img'] for vb in val])
        masks = torch.cat([vb['mask'] for vb in val]).to(torch.uint8)
        self.names = [n for vb in val for n in vb['names']]
        self.img = [imgs[i:i + bs].to(device) for i in range(0, imgs.shape[0], bs)]
        self.mask = [masks[i:i + bs].to(device) for i in range(0, masks.shape[0], bs)]
        self.n_crop = imgs.shape[0]
        g = torch.Generator().manual_seed(seed)
        self.idx = []
        for mk in self.mask:
            mkl = mk.long().cpu()
            for b in range(mkl.shape[0]):
                valid = (mkl[b] != 255).nonzero(as_tuple=False)
                fg = ((mkl[b] > 0) & (mkl[b] != 255)).nonzero(as_tuple=False)
                pick = []
                for cand, n in ((fg, n_samp // 2), (valid, n_samp - n_samp // 2)):
                    if cand.shape[0]:
                        sel = torch.randperm(cand.shape[0], generator=g)[:min(n, cand.shape[0])]
                        pick.append(cand[sel])
                self.idx.append((torch.cat(pick) if pick else torch.zeros(1, 3, dtype=torch.long)).to(device))
        self.base = None

    def evaluate(self, model):
        was = model.training
        model.eval()
        n_org = self.nclass - 1
        dev = self.device
        out = dict(case=torch.zeros(self.n_crop, 6, device=dev), organ=torch.zeros(n_org, 5, device=dev),
                   soft=torch.zeros(n_org, 3, device=dev), z=[], correct=[], margin=[],
                   total=torch.zeros(5, device=dev))
        with torch.no_grad():
            ci = 0
            for img, mk in zip(self.img, self.mask):
                pred = model(img).float()
                mkl = mk.long()
                valid = mkl != 255
                m1 = mkl.clamp(0, self.nclass - 1).unsqueeze(1)
                ce_map = F.cross_entropy(pred, m1.squeeze(1), reduction='none')
                zt = pred.gather(1, m1).squeeze(1)
                t2v, t2i = pred.topk(2, dim=1)
                margin = zt - torch.where(t2i[:, 0] == mkl, t2v[:, 1], t2v[:, 0])
                am = pred.argmax(1)
                correct = (am == mkl) & valid
                for b in range(img.shape[0]):
                    v, fg = valid[b], (mkl[b] > 0) & valid[b]
                    out['case'][ci] = torch.stack([
                        ce_map[b][v].sum(), v.sum().float(), margin[b][fg].sum(), fg.sum().float(),
                        correct[b].sum().float(), (~correct[b] & fg).sum().float()])
                    idx = self.idx[ci]
                    zc = pred[b] - pred[b].mean(0, keepdim=True)
                    out['z'].append(zc[:, idx[:, 0], idx[:, 1], idx[:, 2]].T.reshape(-1))
                    ci += 1
                probs = pred.softmax(1)
                for c in range(1, self.nclass):
                    gt_c, p_c, m = mkl == c, am == c, (mkl == c) & valid
                    out['organ'][c - 1] += torch.stack([
                        margin[m].sum(), m.sum().float(), (gt_c & p_c & valid).sum().float(),
                        (p_c & valid & ~gt_c).sum().float(), (m & ~p_c).sum().float()])
                    out['soft'][c - 1] += torch.stack([(probs[:, c] * m).sum(),
                                                       probs[:, c][valid].sum(), m.sum().float()])
                out['total'] += torch.stack([ce_map[valid].sum(), valid.sum().float(), margin[valid].sum(),
                                             correct.sum().float(), ((mkl > 0) & valid).sum().float()])
                out['correct'].append(correct.to(torch.int8))
                out['margin'].append(margin.half())
                del pred, probs, zt, t2v, t2i, margin, am
        model.train(was)
        return out

    def _aggregate(self, res):
        t, cs, org, soft = res['total'].cpu(), res['case'].cpu(), res['organ'].clone().cpu(), res['soft'].cpu()
        present = soft[:, 2] > 0
        soft_dice = 1 - (2 * soft[:, 0] + O.EPS_DICE) / (soft[:, 1] + soft[:, 2] + O.EPS_DICE)
        hard_dice = 2 * org[:, 2] / (2 * org[:, 2] + org[:, 3] + org[:, 4]).clamp_min(1e-12)
        return dict(
            ce=float(t[0] / t[1]), margin_all=float(t[2] / t[4]), acc=float(t[3] / t[1]),
            dice_hard=float(hard_dice.mean()),
            dice_loss=float(soft_dice[present].mean()) if bool(present.any()) else float('nan'),
            n_valid=int(t[1]), n_fg=int(t[4]), margin_fg=float(org[:, 0].sum() / org[:, 1].sum().clamp_min(1)),
            organ_margin=(org[:, 0] / org[:, 1].clamp_min(1)).tolist(), organ_n=org[:, 1].tolist(),
            organ_dice=hard_dice.tolist(),
            case_ce=(cs[:, 0] / cs[:, 1].clamp_min(1)).tolist())

    def risk(self, model):
        """R_V of a model as one dictionary (ce, dice_loss, dice_hard, margins, acc)."""
        return self._aggregate(self.evaluate(model))

    def set_baseline(self, model, hard_frac=0.25):
        res = self.evaluate(model)
        self.c0, self.m0 = res['correct'], res['margin']
        self.base_z = torch.cat(res.pop('z'))
        self.base = self._aggregate(res)
        # "initially severe case-level errors": fixed from the common start, before any update
        order = np.argsort(self.base['case_ce'])[::-1]
        self.hard = {int(i) for i in order[:max(1, int(math.ceil(hard_frac * self.n_crop)))]}
        self.base_case = torch.tensor(self.base['case_ce'])
        return self.base

    def compare(self, res):
        """Risk changes against the common start, correction / regression and
        the sampled functional change dz."""
        b = self.base
        n_org = self.nclass - 1
        dev = self.device
        org = torch.zeros(n_org, 8, device=dev)          # corr, reg, n_wrong, n_right, dm_wrong, dm_right, corr_fg, reg_fg
        case = torch.zeros(self.n_crop, 4, device=dev)   # corrected, regressed, n_wrong, n_right
        dm_wrong = torch.zeros((), device=dev)
        dm_right = torch.zeros((), device=dev)
        allv = torch.zeros(8, device=dev)         # corrected, regressed, wrong, right; the same for foreground
        ci = 0
        for c0, m0, mk, c1, m1 in zip(self.c0, self.m0, self.mask, res['correct'], res['margin']):
            right0 = c0.bool()
            corr, reg = (~right0) & c1.bool(), right0 & (~c1.bool())
            mkl = mk.long()
            dm = m1.float() - m0.float()
            dm_wrong += dm[~right0].sum()
            dm_right += dm[right0].sum()
            fg_all = (mkl > 0) & (mkl != 255)
            allv += torch.stack([corr.sum(), reg.sum(), ((~right0) & (mkl != 255)).sum(), right0.sum(),
                                 (corr & fg_all).sum(), (reg & fg_all).sum(), ((~right0) & fg_all).sum(),
                                 (right0 & fg_all).sum()])
            for c in range(1, self.nclass):
                mc = mkl == c
                org[c - 1, 0] += (corr & mc).sum()
                org[c - 1, 1] += (reg & mc).sum()
                org[c - 1, 2] += ((~right0) & mc).sum()
                org[c - 1, 3] += (right0 & mc).sum()
                org[c - 1, 4] += dm[(~right0) & mc].sum()
                org[c - 1, 5] += dm[right0 & mc].sum()
                org[c - 1, 6] += (corr & fg_all).sum()
                org[c - 1, 7] += (reg & fg_all).sum()
            for bb in range(mk.shape[0]):
                case[ci] = torch.stack([corr[bb].sum().float(), reg[bb].sum().float(),
                                        (~right0[bb]).sum().float(), right0[bb].sum().float()])
                ci += 1
        case = case.tolist()
        z1 = torch.cat(res['z'])
        dz = z1 - self.base_z
        agg = self._aggregate(res)
        org, allv = org.tolist(), [float(x) for x in allv.cpu()]
        nwo, nco = sum(r[2] for r in org), sum(r[3] for r in org)       # foreground only (true class > 0)
        nw, nc = allv[2], allv[3]                                        # every valid voxel
        row = dict(
            **{k: agg[k] for k in M_KEYS},
            d_ce=agg['ce'] - b['ce'], d_margin_all=agg['margin_all'] - b['margin_all'],
            d_acc=agg['acc'] - b['acc'], d_dice_hard=agg['dice_hard'] - b['dice_hard'],
            d_margin_fg=agg['margin_fg'] - b['margin_fg'],
            d_dice_loss=agg['dice_loss'] - b['dice_loss'],
            corrected=allv[0], regressed=allv[1], net_correction=allv[0] - allv[1],
            n_initially_wrong=nw, n_initially_correct=nc,
            correction_rate=allv[0] / max(nw, 1), regression_rate=allv[1] / max(nc, 1),
            corrected_foreground=allv[4], regressed_foreground=allv[5],
            correction_rate_foreground=allv[4] / max(allv[6], 1),
            regression_rate_foreground=allv[5] / max(allv[7], 1),
            corrected_foreground_organs=sum(r[0] for r in org),
            regressed_foreground_organs=sum(r[1] for r in org),
            net_correction_foreground_organs=sum(r[0] - r[1] for r in org),
            n_initially_wrong_foreground_organs=nwo, n_initially_correct_foreground_organs=nco,
            d_margin_initially_wrong=float(dm_wrong.item() / max(nw, 1)),
            d_margin_initially_correct=float(dm_right.item() / max(nc, 1)),
            functional_update_norm=float(dz.norm()), functional_rms=float(dz.pow(2).mean().sqrt()),
            util_case=(self.base_case - torch.tensor(agg['case_ce'])).tolist(),
            case_table=case, organ_table=org,
            organ_margin_change=[x - y for x, y in zip(agg['organ_margin'], b['organ_margin'])],
            organ_dice_change=[x - y for x, y in zip(agg['organ_dice'], b['organ_dice'])],
            _dz=dz.cpu())
        return row

    def case_summary(self, row):
        u = np.array(row['util_case'])
        hard = np.array([i in self.hard for i in range(self.n_crop)])
        return dict(utility_case_mean=float(u.mean()), utility_case_std=float(u.std()),
                    utility_case_frac_positive=float((u > 0).mean()),
                    utility_hard_cases=float(u[hard].mean()) if hard.any() else float('nan'),
                    utility_other_cases=float(u[~hard].mean()) if (~hard).any() else float('nan'),
                    n_hard_cases=int(hard.sum()))


def _dots(g_v, vectors, template):
    """First-order alignment of flat vectors with g_V."""
    nv = O.gnorm(g_v)
    out = {}
    for name, v in vectors.items():
        gl = unflat(v, template)
        n = O.gnorm(gl)
        out[f'dot_v_{name}'] = O.gdot(g_v, gl)
        out[f'cos_v_{name}'] = out[f'dot_v_{name}'] / (nv * n) if nv > 0 and n > 0 else float('nan')
    return out


def _novelty(basis, vecs):
    """Squared-norm fraction of each flat vector outside the supervised subspace."""
    x = torch.stack([v.float() for v in vecs.values()])
    res = _residuals(basis, x)
    n2 = x.double().pow(2).sum(1)
    return {k: float(r / n) if n > 0 else float('nan') for k, r, n in zip(vecs, res, n2)}


def _organ_rows(out, label, epoch, k, c, variant, m):
    for j, (corr, reg, nw, nr, dmw, dmr, corr_fg, reg_fg) in enumerate(m['organ_table']):
        out.append(dict(
            ckpt=label, epoch=epoch, group=k, candidate=c, variant=variant, organ_class=j + 1,
            organ=(C.ORGAN_NAMES[j] if j < len(C.ORGAN_NAMES) else str(j + 1)),
            corrected=corr, regressed=reg, net_correction=corr - reg,
            correction_rate=corr / nw if nw > 0 else float('nan'),
            regression_rate=reg / nr if nr > 0 else float('nan'), n_initially_wrong=nw,
            n_initially_correct=nr, margin_change_initially_wrong=dmw / nw if nw > 0 else float('nan'),
            margin_change=m['organ_margin_change'][j], dice_change=m['organ_dice_change'][j]))


def _case_rows(out, label, epoch, k, c, variant, m, ev):
    for i, (corr, reg, nw, nr) in enumerate(m['case_table']):
        out.append(dict(
            ckpt=label, epoch=epoch, group=k, candidate=c, variant=variant, case=ev.names[i], crop=i,
            initially_hard=int(i in ev.hard), corrected=corr, regressed=reg, net_correction=corr - reg,
            n_initially_wrong=nw, n_initially_correct=nr, utility_ce=m['util_case'][i]))


def run(checkpoint, cfg, args, n_groups=None, val_batches=20):
    from semi.experiments.common.u_data import read_split
    label, epoch, fname = checkpoint
    n_groups = n_groups or C.VIRTUAL_OPTIMIZER_PROBE_GROUPS
    nclass, tau = int(cfg['cfg']['nclass']), float(cfg['cfg']['conf_thresh'])
    den = getattr(args, 'loss_denominator_control', None) or 'retained_mean'
    ck, model, model_ema = O.load_state(os.path.join(C.REF_DIR, fname), nclass)
    params = list(model.parameters())
    sizes = [p.numel() for p in params]
    iters = int(ck.get('iter_num', (epoch + 1) * C.ITERS_PER_EPOCH))
    lr = O.ck_lr(ck, iters, C.EPOCHS * C.ITERS_PER_EPOCH)
    opt_state = ck['optimizer']
    opt_sig = opt_checksum(opt_state)
    theta_norm = float(torch.cat([p.detach().reshape(-1) for p in params]).norm())
    labelled = read_split(O.BASE_DIR, 'train_l')[:int(args.labelnum)]
    val = O.validation_crops(cfg, args, val_batches, 2, seed=21)
    ev = Evaluator(val, nclass)
    guard = {k: v.clone() for k, v in model.state_dict().items()}
    base = ev.set_baseline(model)
    t0 = O.time.time()
    ref = []
    for k, lb in enumerate(O.labeled_batches(cfg, args, C.DISTRIBUTION_GRADIENT_BATCHES, 4, seed=3100 + epoch)):
        ref.append(O._flat(O.split_sup_grad(model, O.to_l(lb), params, nclass, 3300 + k, den)))
    basis, _, rank = O.subspace_basis(O.GradientSet(ref), 1e-8)
    del ref
    g_v = O.validation_gradient(model, params, val, nclass, den)
    nv = O.gnorm(g_v)
    O.log(f'C {label}: state lr {lr:.5f}, rank {rank}, base CE {base["ce"]:.5f}, '
          f'{O.time.time() - t0:.0f} s')
    lab = O.labeled_batches(cfg, args, n_groups, 4, seed=7000 + epoch)
    lab_other = O.labeled_batches(cfg, args, n_groups, 4, seed=7500 + epoch)
    lab2 = O.labeled_batches(cfg, args, n_groups, 2, seed=7600 + epoch)
    unl = O.unlabeled_batches(cfg, args, n_groups, 4, seed=8000 + epoch)
    cfs = O.gt_unlabeled_batches(args, cfg, labelled, n_groups, 2, seed=8800 + epoch)
    gen = torch.Generator(device='cuda')
    rows, frows, orows, crows = [], [], [], []
    effects_all, fn = {}, {}
    for k, (lb, lb2, lb2c, ub, cb) in enumerate(zip(lab, lab_other, lab2, unl, cfs)):
        lb, ub = O.to_l(lb), O.to_u(ub)
        g_s = O.split_sup_grad(model, lb, params, nclass, 7100 + k, den)
        g_u, st = O.split_u_grad(model, model_ema, ub, params, tau, 8100 + k)
        g_s2 = O.split_sup_grad(model, O.to_l(lb2), params, nclass, 7200 + k, den)
        cands, h, info = build_candidates(g_s, g_u, basis, sizes, seed=9000 + k)
        cands['S2'] = (O._flat(g_s) + O._flat(g_s2)).double()
        h['S2'] = O._flat(g_s2).double()
        nov = _novelty(basis, {c: h[c] for c in CANDIDATES if c != 'C0'})
        first = _dots(g_v, {c: h[c] for c in CANDIDATES if c != 'C0'}, g_s)
        torch.cuda.empty_cache()            # gradient passes and evaluation passes have different block shapes
        first.update(dot_v_s=O.gdot(g_v, g_s), cos_v_s=O.gcos(g_v, g_s), norm_v=nv)
        steps, nd, z_of = {}, {}, {}
        for c in CANDIDATES:
            replica, delta = virtual_step(model, opt_state, lr, unflat(cands[c], g_s))
            nd[c] = float(flat_delta(delta).norm())
            res = ev.evaluate(replica)
            z_of[c] = torch.cat(res['z'])
            steps[c] = (delta, ev.compare(res))
            del replica, res
        d_c0, d_c1 = flat_delta(steps['C0'][0]), flat_delta(steps['C1'][0])
        marg_nat = float((d_c1 - d_c0).norm())
        d_ce0 = steps['C0'][1]['d_ce']
        for c in CANDIDATES:
            delta, m = steps[c]
            fd = flat_delta(delta)
            rows.append(dict(
                ckpt=label, epoch=epoch, group=k, candidate=c, variant='adamw', lr=lr,
                norm_u_component=float(h[c].norm()), norm_raw_total=float(cands[c].norm()),
                norm_s=info['norm_s'], norm_u=info['norm_u'], cos_su=info['cos_su'],
                conflict=info['conflict'], u_in_subspace=info['u_in_subspace'],
                novelty=nov.get(c, 0.0),
                update_norm=nd[c], update_rel_norm=nd[c] / theta_norm,
                update_norm_ratio_vs_natural=nd[c] / nd['C1'],
                update_cos_natural=float((fd * d_c1).sum() / (nd[c] * nd['C1'])) if nd[c] > 0 else float('nan'),
                update_cos_supervised=(float((fd * d_c0).sum() / (nd[c] * nd['C0']))
                                       if nd[c] > 0 and nd['C0'] > 0 else float('nan')),
                marginal_displacement=float((fd - d_c0).norm()),
                marginal_displacement_ratio=(float((fd - d_c0).norm()) / marg_nat) if marg_nat > 0 else float('nan'),
                marginal_utility_ce=d_ce0 - m['d_ce'], marginal_utility_margin=m['d_margin_fg'] - steps['C0'][1]['d_margin_fg'],
                **{key: m[key] for key in M_KEYS + ('d_ce', 'd_margin_all', 'd_acc', 'd_dice_hard', 'd_margin_fg',
                                                     'd_dice_loss', 'corrected', 'regressed', 'net_correction',
                                                     'correction_rate', 'regression_rate', 'n_initially_wrong',
                                                     'n_initially_correct', 'd_margin_initially_wrong',
                                                     'd_margin_initially_correct', 'functional_update_norm',
                                                     'functional_rms')},
                **ev.case_summary(m), **first,
                dot_v_total=O.gdot(g_v, unflat(cands[c], g_s))))
            _organ_rows(orows, label, epoch, k, c, 'adamw', m)
            _case_rows(crows, label, epoch, k, c, 'adamw', m, ev)
            effects_all.setdefault(k, {})[c] = m['_dz']
            # equal actual displacement (geometric diagnostic, no longer an AdamW update)
            if c != 'C1' and nd[c] > 0:
                kk = nd['C1'] / nd[c]
                m_eq = ev.compare(ev.evaluate(displaced_copy(model, delta, kk)))
                rows.append(dict(
                    ckpt=label, epoch=epoch, group=k, candidate=c, variant='equal_displacement', lr=lr,
                    scale_applied=kk, update_norm=nd['C1'], update_norm_ratio_vs_natural=1.0,
                    novelty=nov.get(c, 0.0),
                    marginal_utility_ce=d_ce0 - m_eq['d_ce'] if c != 'C0' else 0.0,
                    **{key: m_eq[key] for key in M_KEYS + ('d_ce', 'd_margin_all', 'd_acc', 'd_dice_hard',
                                                           'd_margin_fg', 'd_dice_loss', 'corrected',
                                                           'regressed', 'net_correction', 'correction_rate',
                                                           'regression_rate', 'functional_update_norm')}))
            # along the RAW gradient direction, same length as the AdamW step (function space only)
            if c in RAW_FUNCTIONAL:
                step_len = nd[c] / max(float(cands[c].norm()), 1e-30)
                res_raw = ev.evaluate(displaced_copy(model, O.gscale(-step_len, unflat(cands[c], g_s))))
                raw_vec = torch.cat(res_raw.pop('z')) - ev.base_z
                adam_vec = z_of[c] - ev.base_z
                rn, an = float(raw_vec.norm()), float(adam_vec.norm())
                frows.append(dict(
                    ckpt=label, epoch=epoch, group=k, candidate=c, variant='raw_gradient',
                    step_length=nd[c], raw_gradient_functional_norm=rn, adamw_functional_norm=an,
                    cos_raw_vs_adamw_function=float((raw_vec * adam_vec).sum() / (rn * an)) if rn > 0 and an > 0 else float('nan')))
        # ---- counterfactual supervision: a labelled-case patch through the U pipeline
        torch.cuda.empty_cache()
        gen.manual_seed(7919 * k + 17)
        g, vs, _ = batch_counterfactual(model, model_ema, O.to_u(cb), params, nclass, tau, 2000 + k, gen, den)
        g_s2c = O.split_sup_grad(model, O.to_l(lb2c), params, nclass, 7300 + k, den)
        fs2 = O._flat(g_s2c).double()
        xc = {'X0': fs2, 'X_full': fs2 + O._flat(g['full']).double(),
              'X_masked_gt': fs2 + O._flat(g['selected']).double(),
              'X_masked_pl': fs2 + O._flat(g['pseudo']).double()}
        xh = {c: xc[c] - fs2 for c in CF if c != 'X0'}
        xnov, xfirst = _novelty(basis, xh), _dots(g_v, xh, g_s)
        steps_x = {}
        for c in CF:
            replica, delta = virtual_step(model, opt_state, lr, unflat(xc[c], g_s))
            res = ev.evaluate(replica)
            steps_x[c] = (delta, ev.compare(res), torch.cat(res['z']))
            del replica, res
        for c in CF:
            delta, m, zc = steps_x[c]
            fd = flat_delta(delta)
            rows.append(dict(
                ckpt=label, epoch=epoch, group=k, candidate=c, variant='counterfactual', lr=lr,
                norm_u_component=float(xh[c].norm()) if c in xh else 0.0, norm_raw_total=float(xc[c].norm()),
                novelty=xnov.get(c, 0.0), voxel_coverage=vs['voxel_coverage'],
                residual_coverage=vs['residual_coverage'], teacher_acc_vox=vs['teacher_acc_vox'],
                n_selected=vs['n_selected'],
                update_norm=float(fd.norm()), update_rel_norm=float(fd.norm()) / theta_norm,
                update_cos_natural=(float((fd * d_c1).sum() / (float(fd.norm()) * nd['C1']))
                                    if float(fd.norm()) > 0 else float('nan')),
                marginal_displacement=float((fd - flat_delta(steps_x['X0'][0])).norm()),
                marginal_utility_ce=steps_x['X0'][1]['d_ce'] - m['d_ce'] if c != 'X0' else 0.0,
                **{key: m[key] for key in M_KEYS + ('d_ce', 'd_margin_all', 'd_acc', 'd_dice_hard', 'd_margin_fg',
                                                     'd_dice_loss', 'corrected', 'regressed', 'net_correction',
                                                     'correction_rate', 'regression_rate', 'n_initially_wrong',
                                                     'functional_update_norm')},
                **ev.case_summary(m), **xfirst.get(c, {})))
            _organ_rows(orows, label, epoch, k, c, 'counterfactual', m)
            _case_rows(crows, label, epoch, k, c, 'counterfactual', m, ev)
            effects_all[k][c] = m['_dz']
        # ---- baseline row of the group
        rows.append(dict(
            ckpt=label, epoch=epoch, group=k, candidate='base', variant='none', lr=lr,
            **{key: base[key] for key in M_KEYS},
            norm_s=info['norm_s'], norm_u=info['norm_u'], cos_su=info['cos_su'],
            conflict=info['conflict'], u_in_subspace=info['u_in_subspace'], numerical_rank=rank,
            update_norm_supervised=nd['C0'], update_norm_natural=nd['C1'],
            marginal_displacement_natural=marg_nat, marginal_utility_ce_natural=d_ce0 - steps['C1'][1]['d_ce'],
            **first, dot_v_total=O.gdot(g_v, unflat(cands['C1'], g_s))))
        frows.append(function_space_metrics(effects_all[k], label, epoch, k))
        f0k = (effects_all[k]['C0'].double(), (effects_all[k]['C1'] - effects_all[k]['C0']).double())
        fn[k] = f0k
        O.log(f'C {label} group {k + 1}/{n_groups}: {O.time.time() - t0:.0f} s, peak '
              f'{torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GB, natural utility '
              f'{d_ce0 - steps["C1"][1]["d_ce"]:+.5f}')
        del steps, steps_x
        del effects_all[k]
        torch.cuda.empty_cache()
    same = all(torch.equal(v, guard[k]) for k, v in model.state_dict().items())
    same_opt = abs(opt_checksum(opt_state) - opt_sig) <= 1e-9 * max(abs(opt_sig), 1.0)
    # functional novelty with respect to the span of the supervised functional steps
    # of all groups (the functional directions the supervised loss itself explores here)
    f0 = torch.stack([fn[k][0] for k in sorted(fn)])
    bfun, _, rank_f = O.subspace_basis(O.GradientSet([f0[i] for i in range(f0.shape[0])]), 1e-6)
    for fr in frows:
        u1 = fn[fr['group']][1].unsqueeze(0)
        res = _residuals(bfun, u1)
        fr['functional_novelty_vs_supervised_steps'] = (float(res[0] / u1.pow(2).sum())
                                                        if float(u1.pow(2).sum()) > 0 else float('nan'))
        fr['supervised_functional_rank'] = rank_f
    for r in rows + frows + orows + crows:
        r['state_unchanged_after_virtual_steps'] = same and same_opt
    del ck, model, model_ema
    torch.cuda.empty_cache()
    return rows, frows, orows, crows


def function_space_metrics(effects, label, epoch, k):
    """Diversity of the functional changes caused by the U components of the
    candidates (centered logits on fixed validation voxels)."""
    main = [c for c in effects if c.startswith('C') and c != 'C0']
    X = torch.stack([(effects[c] - effects['C0']).double() for c in main])     # U effects, C candidates
    g = X @ X.T
    dg = g.diagonal().clamp_min(1e-300).sqrt()
    cos = g / dg.unsqueeze(0) / dg.unsqueeze(1)
    iu = torch.triu_indices(len(main), len(main), 1)
    pc = cos[iu[0], iu[1]]
    f0 = effects['C0'].double()                     # functional change of the supervised step
    u1 = (effects['C1'] - effects['C0']).double()
    return dict(
        ckpt=label, epoch=epoch, group=k, candidate='set', variant='function_space',
        functional_effective_rank=_eff_rank_rows(X), n_candidates=len(main),
        functional_pairwise_cos_mean=float(pc.mean()), functional_pairwise_cos_min=float(pc.min()),
        functional_pairwise_cos_max=float(pc.max()),
        functional_update_norm_supervised=float(f0.norm()), functional_update_norm_natural_u=float(u1.norm()),
        cos_supervised_vs_natural_u_function=float((f0 * u1).sum() / max(float(f0.norm() * u1.norm()), 1e-30)),
        **{f'functional_norm_{c}': float((effects[c] - effects['C0']).norm()) for c in main + ['S2']
           if c in effects},
        **{f'functional_cos_with_natural_{c}': float(((effects[c] - effects['C0']).double() * u1).sum()
                                                     / max(float((effects[c] - effects['C0']).norm() * u1.norm()), 1e-30))
           for c in main + ['S2'] if c in effects})


def _eff_rank_rows(X):
    """(sum sigma)^2 / sum sigma^2 of the rows of X (functional effective rank)."""
    s = torch.linalg.svdvals(X)
    return float(s.sum() ** 2 / s.pow(2).sum()) if float(s.pow(2).sum()) > 0 else 0.0


def main(checkpoints=None, n_groups=None):
    cfg, args = O.ref_config()
    rows_all, f_all, o_all, c_all = [], [], [], []
    for ck in checkpoints or C.CHECKPOINTS:
        p = os.path.join(O.OFFLINE_DIR, f'C_adamw_{ck[0]}.csv')
        if os.path.exists(p) and os.path.exists(os.path.join(O.OFFLINE_DIR, f'F_function_{ck[0]}.csv')):
            O.log(f'C {ck[0]}: exists, skipped')
            continue
        rows, frows, orows, crows = run(ck, cfg, args, n_groups)
        out = lambda name: os.path.join(O.OFFLINE_DIR, f'{name}_{ck[0]}.csv')  # noqa: E731
        O.write_csv(orows, out('C_organ'))
        O.write_csv(crows, out('C_case'))
        O.write_csv(rows, out('C_adamw'))
        O.write_csv(frows, out('F_function'))          # last: with C_adamw it marks the checkpoint as finished
        O.log(f'wrote {p}')
        rows_all, f_all, o_all, c_all = rows_all + rows, f_all + frows, o_all + orows, c_all + crows
    return rows_all, f_all, o_all, c_all
