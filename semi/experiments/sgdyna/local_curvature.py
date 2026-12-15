# Research Task SGDyna, Experiment G (section 13.2): directional curvature of
# the SUPERVISED loss at the middle checkpoint, next to the first-order and
# real-AdamW utility of the same directions.
#
# "Orthogonal to g_s" is not "weakly constrained by the supervised loss": a
# direction can be orthogonal to the current supervised gradient and still have
# a large supervised curvature. Fixed directions, all from the SAME labelled /
# unlabelled batches as the first groups of Experiment C:
#   g_s (natural supervised), g_u (natural unlabelled), P_s(g_u) (in the
#   empirical supervised subspace), P_perp(g_u) (complementary), random
# (block-matched).
#   Curvature_s(v) = v^T H_s v / ||v||^2 along unit v, H_s = Hessian of the
#   batch supervised loss, from a central finite difference on a float64 copy
#   of the student (same dropout seeds), at two step lengths: eps / 100 (local)
#   and eps, eps = the actual AdamW update norm of the natural step at this
#   state (one real step; the response there is NOT linear for every direction,
#   so both are reported and never mixed);
#   first-order terms <g_s, v> and <g_V, v> (exact);
#   supervised loss and diagnostic validation risk at theta +/- h v for both h;
#   the real AdamW step g_s + v against the step g_s.
# Not used: a float32 Hessian-vector product by double backward. In the smoke
# test it returned about 10^-3 of the float64 finite difference for every
# direction (round-off of the second-order graph), and its graph needed 6.8 GB.
# Dropout realizations are fixed per slice and identical to those of g_s, so
# the gradient and the finite differences belong to the same deterministic function.
# Validation ground truth enters only the diagnostic R_V / g_V.
import copy
import os

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from semi.experiments.sgdyna import config as C
from semi.experiments.sgdyna import offline_common as O
from semi.experiments.sgdyna import optimizer_counterfactual as OC
from semi.experiments.sgdyna.gradient_distribution import REL_TOL, _residuals, block_random

DIRECTIONS = ('g_s', 'g_u', 'u_parallel', 'u_perp', 'random')
STEP_DIRS = ('g_u', 'u_parallel', 'u_perp', 'random')
LOCAL_FRACTION = 100.0                 # local step length = eps / LOCAL_FRACTION


def batch_loss_values(model, lb, nclass, seeds):
    """((CE + Dice) / 2, CE, Dice) of the WHOLE batch in the model's current
    mode, one crop per slice with the fixed dropout seeds."""
    img, mask = lb['img'], lb['mask']
    mask = mask.long()
    d_ce = max(float((mask != 255).sum().item()), 1.0)
    ce_sum, totals = 0.0, []
    with torch.no_grad():
        for j in range(img.shape[0]):
            torch.manual_seed(seeds[j])
            pred = model(img[j:j + 1])
            m = mask[j:j + 1]
            valid = m != 255
            ce_map = F.cross_entropy(pred, m.clamp(0, nclass - 1), reduction='none')
            ce_sum += float((ce_map * valid).sum().item())
            totals.append(O._dice_totals(pred.float().softmax(1), m, nclass))
    ce = ce_sum / d_ce
    terms = []
    for c in range(nclass - 1):
        i_c, p_c, g_c = (sum(t[c][k] for t in totals) for k in range(3))
        if g_c > 0:
            terms.append(1 - (2 * i_c + O.EPS_DICE) / (p_c + g_c + O.EPS_DICE))
    dice = float(np.mean(terms)) if terms else float('nan')
    return (ce + dice) / 2, ce, dice


def _move(rep, theta, delta_list, k):
    with torch.no_grad():
        for p, t, d in zip(rep.parameters(), theta, delta_list):
            p.copy_(t + k * d)


def run(checkpoint=None, n_groups=4):
    label, epoch, fname = checkpoint or C.CHECKPOINTS[1]
    cfg, args = O.ref_config()
    nclass, tau = int(cfg['cfg']['nclass']), float(cfg['cfg']['conf_thresh'])
    den = getattr(args, 'loss_denominator_control', None) or 'retained_mean'
    ck, model, model_ema = O.load_state(os.path.join(C.REF_DIR, fname), nclass)
    params = list(model.parameters())
    sizes = [p.numel() for p in params]
    iters = int(ck.get('iter_num', (epoch + 1) * C.ITERS_PER_EPOCH))
    lr = O.ck_lr(ck, iters, C.EPOCHS * C.ITERS_PER_EPOCH)
    opt_state = ck['optimizer']
    opt_sig = OC.opt_checksum(opt_state)
    guard = {k: v.clone() for k, v in model.state_dict().items()}
    val = O.validation_crops(cfg, args, 20, 2, seed=21)
    ev = OC.Evaluator(val, nclass)
    base = ev.set_baseline(model)
    g_v = O.validation_gradient(model, params, val, nclass, den)
    ref = [O._flat(O.split_sup_grad(model, O.to_l(lb), params, nclass, 3300 + k, den))
           for k, lb in enumerate(O.labeled_batches(cfg, args, C.DISTRIBUTION_GRADIENT_BATCHES, 4, seed=3100 + epoch))]
    basis, _, rank = O.subspace_basis(O.GradientSet(ref), REL_TOL)
    del ref
    lab = O.labeled_batches(cfg, args, n_groups, 4, seed=7000 + epoch)       # the first groups of Experiment C
    unl = O.unlabeled_batches(cfg, args, n_groups, 4, seed=8000 + epoch)
    O.release_graph_caches(model)
    with torch.no_grad():
        dmodel = copy.deepcopy(model).double()                                # finite differences
    t0 = O.time.time()
    rows = []
    for k, (lb4, ub4) in enumerate(zip(lab, unl)):
        lb, ub = O.to_l(lb4), O.to_u(ub4)
        seeds = [(7100 + k) * 100 + j for j in range(4)]                      # = the seeds of split_sup_grad
        g_s = O.split_sup_grad(model, lb, params, nclass, 7100 + k, den)
        g_u, st = O.split_u_grad(model, model_ema, ub, params, tau, 8100 + k)
        fs, fu = O._flat(g_s).double(), O._flat(g_u).double()
        ps, pp = OC.project(basis, fu)
        dirs = {'g_s': fs, 'g_u': fu, 'u_parallel': ps, 'u_perp': pp,
                'random': block_random([fu.float()], sizes, seed=9000 + k)[0].double()}
        nov = {name: float(r / max(float(v.pow(2).sum()), 1e-30))
               for name, r, v in zip(dirs, _residuals(basis, torch.stack([d.float() for d in dirs.values()])),
                                     dirs.values())}
        torch.cuda.empty_cache()
        # eps: the actual AdamW update norm of the natural step at this state
        _, delta_nat = OC.virtual_step(model, opt_state, lr, O.unflat(fs + fu, g_s))
        eps = float(OC.flat_delta(delta_nat).norm())
        # real AdamW steps: g_s alone, then g_s + v
        rep_s, delta_s = OC.virtual_step(model, opt_state, lr, O.unflat(fs, g_s))
        m_s = ev.compare(ev.evaluate(rep_s))
        rep_s.train()
        loss_s_after = batch_loss_values(rep_s, lb, nclass, seeds)
        del rep_s
        steps = {}
        for name in STEP_DIRS:
            rep, d = OC.virtual_step(model, opt_state, lr, O.unflat(fs + dirs[name], g_s))
            m = ev.compare(ev.evaluate(rep))
            rep.train()
            l_after = batch_loss_values(rep, lb, nclass, seeds)
            steps[name] = dict(utility=m_s['d_ce'] - m['d_ce'], d_margin=m['d_margin_fg'] - m_s['d_margin_fg'],
                               net_correction=m['net_correction'], update_norm=float(OC.flat_delta(d).norm()),
                               displacement=float((OC.flat_delta(d) - OC.flat_delta(delta_s)).norm()),
                               supervised_loss_change=l_after[0] - loss_s_after[0])
            del rep, d
        # curvature: float64 central differences on the copy (same dropout seeds), at two step
        # lengths: eps / LOCAL_FRACTION (local) and eps (one real AdamW step)
        torch.cuda.empty_cache()
        O.release_graph_caches(model)
        dlb = dict(img=lb['img'].double(), mask=lb['mask'])
        dmodel.train()
        theta_d = [p.detach().clone() for p in dmodel.parameters()]
        l0 = batch_loss_values(dmodel, dlb, nclass, seeds)
        h_loc = eps / LOCAL_FRACTION
        for name, v in dirs.items():
            vn = float(v.norm())
            vh = v / max(vn, 1e-30)
            first_s = float((fs * vh).sum())
            first_v = O.gdot(g_v, O.unflat(vh, g_s))
            unit = O.unflat(vh, theta_d)
            unit_f = O.unflat(vh, g_s)

            def _loss_pm(h):
                _move(dmodel, theta_d, unit, +h)
                lp = batch_loss_values(dmodel, dlb, nclass, seeds)
                _move(dmodel, theta_d, unit, -h)
                lm = batch_loss_values(dmodel, dlb, nclass, seeds)
                _move(dmodel, theta_d, unit, 0.0)
                return lp, lm

            def _risk_pm(h):
                torch.cuda.empty_cache()
                O.release_graph_caches(model)             # the model must be free of graph caches before any copy
                rp = ev.risk(OC.displaced_copy(model, unit_f, h))
                rm = ev.risk(OC.displaced_copy(model, unit_f, -h))
                O.release_graph_caches(model)
                return rp, rm

            lp1, lm1 = _loss_pm(h_loc)
            lp2, lm2 = _loss_pm(eps)
            rp1, rm1 = _risk_pm(h_loc)
            rp2, rm2 = _risk_pm(eps)
            curv_loc = (lp1[0] + lm1[0] - 2 * l0[0]) / h_loc ** 2
            curv_step = (lp2[0] + lm2[0] - 2 * l0[0]) / eps ** 2
            stp = steps.get(name, {})
            rows.append(dict(
                ckpt=label, epoch=epoch, group=k, direction=name, lr=lr,
                eps_adamw_update_norm=eps, local_step=h_loc, norm_v=vn,
                cos_with_g_s=float((fs * vh).sum() / max(float(fs.norm()), 1e-30)), novelty=nov[name],
                curvature_s=curv_loc,                              # local curvature, step eps / 100
                curvature_step_scale=curv_step,                    # second difference over one real step
                fd_curvature_s=curv_loc, fd_curvature_s_step=curv_step,
                local_central_slope=(lp1[0] - lm1[0]) / (2 * h_loc),
                linear_regime_residual=(lp1[0] - lm1[0]) / (2 * h_loc) - first_s,
                fd_curvature_s_validation=(rp1['ce'] + rm1['ce'] - 2 * base['ce']) / h_loc ** 2,
                fd_curvature_s_validation_step=(rp2['ce'] + rm2['ce'] - 2 * base['ce']) / eps ** 2,
                first_order_supervised=first_s, first_order_validation=first_v,
                supervised_loss_change_plus_local=lp1[0] - l0[0], supervised_loss_change_minus_local=lm1[0] - l0[0],
                supervised_loss_change_plus=lp2[0] - l0[0], supervised_loss_change_minus=lm2[0] - l0[0],
                validation_risk_change_plus_local=rp1['ce'] - base['ce'], validation_risk_change_minus_local=rm1['ce'] - base['ce'],
                validation_risk_change_plus=rp2['ce'] - base['ce'], validation_risk_change_minus=rm2['ce'] - base['ce'],
                validation_margin_change_plus=rp2['margin_fg'] - base['margin_fg'],
                validation_margin_change_minus=rm2['margin_fg'] - base['margin_fg'],
                adamw_marginal_utility_ce=stp.get('utility', float('nan')),
                adamw_margin_fg_change=stp.get('d_margin', float('nan')),
                adamw_net_correction=stp.get('net_correction', float('nan')),
                adamw_update_norm=stp.get('update_norm', float(OC.flat_delta(delta_s).norm())),
                adamw_displacement_vs_supervised_step=stp.get('displacement', 0.0),
                adamw_supervised_loss_change=stp.get('supervised_loss_change', 0.0),
                supervised_loss_at_state=l0[0], validation_risk_at_state=base['ce']))
        O.log(f'G {label} group {k + 1}/{n_groups}: {O.time.time() - t0:.0f} s, peak '
              f'{torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GB')
        torch.cuda.empty_cache()
    rnd = {r['group']: r['curvature_s'] for r in rows if r['direction'] == 'random'}
    for r in rows:
        crnd = rnd.get(r['group'], float('nan'))
        r['curvature_ratio_vs_random'] = r['curvature_s'] / crnd if crnd and crnd == crnd else float('nan')
    same = all(torch.equal(v, guard[k]) for k, v in model.state_dict().items())
    same_opt = abs(OC.opt_checksum(opt_state) - opt_sig) <= 1e-9 * max(abs(opt_sig), 1.0)
    for r in rows:
        r['state_unchanged'] = same and same_opt
    del ck, model, model_ema, dmodel
    torch.cuda.empty_cache()
    return rows


def main(checkpoint=None, n_groups=4):
    path = os.path.join(O.OFFLINE_DIR, 'G_curvature_ep34.csv')
    if os.path.exists(path):
        O.log('G: exists, skipped')
        return None
    rows = run(checkpoint, n_groups)
    O.write_csv(rows, path)
    O.log(f'wrote {path}')
    return rows
