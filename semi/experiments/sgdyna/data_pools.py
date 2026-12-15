# Research Task SGDyna, Experiment E (section 11.2): the gradient distribution
# of three REAL input pools at ONE fixed model state, the seed-1026 natural
# FixMatch reference (final state), with the unlabelled loss exactly as in
# training (lambda_u = 1.0):
#   Full2000  the whole unlabelled pool
#   Pool200   the 200-volume case-level random sample of the retained pool200 arm
#             (numpy RandomState(1026), fixed once; list written to tables/)
#   LPool10   the 10 labelled cases read as an unlabelled pool (no label used)
# Per pool: GradientNorm, GradientEffectiveRank, GradientCovarianceTrace,
# novelty outside the empirical supervised subspace, MeanGradientComplementarity
# and IndependentTaskUtility (first-order alignment with the diagnostic g_V,
# and the real AdamW marginal utility against the same labelled batches).
# The trained-model comparison of section 11.3 is made from the run records in
# the report (the model states differ there and are kept separate).
import os

import numpy as np
import pandas as pd
import torch

from semi.experiments.common.u_data import pool_subset, read_split
from semi.experiments.sgdyna import config as C
from semi.experiments.sgdyna import offline_common as O
from semi.experiments.sgdyna import optimizer_counterfactual as OC
from semi.experiments.sgdyna.gradient_distribution import REL_TOL, distribution_stats, novelty_stats

N = C.DISTRIBUTION_GRADIENT_BATCHES
G = C.VIRTUAL_OPTIMIZER_PROBE_GROUPS
POOL_200_SEED = 1026


def _mid_step_norm():
    """Norm to which the AdamW displacements of this state are rescaled. At the
    final state the poly LR is 8e-6 (against 0.1 at the start), so one
    saved-state step is about 10^4 times smaller than mid-training and its
    utility is ~0 whatever the pool. The reference size is the natural AdamW
    step of the middle REF state (mean update norm of candidate C1 at epoch
    34, read from the Experiment C table; C.E_SCALED_STEP_NORM until that table
    exists)."""
    p = os.path.join(O.OFFLINE_DIR, 'C_adamw_ep34.csv')
    if os.path.exists(p):
        try:
            c = pd.read_csv(p)
            x = c[(c['candidate'] == 'C1') & (c['variant'] == 'adamw')]['update_norm'] if 'variant' in c else pd.Series(dtype=float)
            if len(x) and x.mean() == x.mean():
                return float(x.mean())
        except (OSError, ValueError, KeyError):
            pass
    return float(C.E_SCALED_STEP_NORM)


def run():
    cfg, args = O.ref_config()
    nclass, tau = int(cfg['cfg']['nclass']), float(cfg['cfg']['conf_thresh'])
    den = getattr(args, 'loss_denominator_control', None) or 'retained_mean'
    names = read_split(O.BASE_DIR, 'train_u')[:int(args.num)]
    labelled = read_split(O.BASE_DIR, 'train_l')[:int(args.labelnum)]
    p200 = pool_subset(names, 200, 'random', POOL_200_SEED)
    pools = {'full2000': (names, 'unlabeled_h5'), 'pool200': (p200, 'unlabeled_h5'),
             'lpool10': (labelled, 'labeled_h5')}
    os.makedirs(C.TABLE_DIR, exist_ok=True)
    with open(os.path.join(C.TABLE_DIR, 'pool200_random_s1026.txt'), 'w') as fh:
        fh.write('\n'.join(p200) + '\n')
    ck, model, model_ema = O.load_state(os.path.join(C.UGAIN_REF_DIR, 'latest.pth'), nclass)
    params = list(model.parameters())
    iters = int(ck.get('iter_num', C.EPOCHS * C.ITERS_PER_EPOCH))
    lr = O.ck_lr(ck, iters, C.EPOCHS * C.ITERS_PER_EPOCH)
    opt_state = ck['optimizer']
    opt_sig = OC.opt_checksum(opt_state)
    guard = {k: v.clone() for k, v in model.state_dict().items()}
    val = O.validation_crops(cfg, args, 20, 2, seed=21)
    ev = OC.Evaluator(val, nclass)
    base = ev.set_baseline(model)
    g_v = O.validation_gradient(model, params, val, nclass, den)
    nv, flat_v = O.gnorm(g_v), O._flat(g_v)
    ref = [O._flat(O.split_sup_grad(model, O.to_l(lb), params, nclass, 3300 + k, den))
           for k, lb in enumerate(O.labeled_batches(cfg, args, N, 4, seed=3100))]
    basis, _, rank = O.subspace_basis(O.GradientSet(ref), REL_TOL)
    mean_s = O.GradientSet(ref).mean().float()
    del ref
    lab = O.labeled_batches(cfg, args, G, 4, seed=7000)             # the same labelled batches for every pool
    g_s = [O.split_sup_grad(model, O.to_l(lb), params, nclass, 7100 + k, den) for k, lb in enumerate(lab)]
    torch.cuda.empty_cache()
    steps_s = []
    step_norm = _mid_step_norm()                   # see _mid_step_norm: makes the pools comparable
    for k in range(G):                                              # the supervised step of every group
        rep, d = OC.virtual_step(model, opt_state, lr, O.unflat(O._flat(g_s[k]), g_s[k]))
        m = ev.compare(ev.evaluate(rep))
        del rep
        torch.cuda.empty_cache()
        O.release_graph_caches(model)
        ms = ev.compare(ev.evaluate(OC.displaced_copy(model, d, step_norm / max(float(OC.flat_delta(d).norm()), 1e-30))))
        steps_s.append((m, d, ms))
        del d
    summary, per_batch, per_group = [], [], []
    t0 = O.time.time()
    for pi, (pool, (pn, sub)) in enumerate(pools.items()):
        grads, grows = [], []
        ubs = O.pool_batches(cfg, args, pn, N, 4, seed=8800 + 100 * pi, image_subdir=sub)
        for k, ub in enumerate(ubs):
            g_u, st = O.split_u_grad(model, model_ema, O.to_u(ub), params, tau, 9300 + k)
            grads.append(g_u)
            grows.append(dict(pool=pool, batch=k, norm_u=O.gnorm(g_u), loss_u=st['loss'],
                              n_selected=st['n_selected'], n_valid=st['n_valid']))
        gs = O.GradientSet([O._flat(g) for g in grads])
        row, _ = distribution_stats([O._flat(g) for g in grads], pool)
        nov = novelty_stats(basis, gs, pool)
        mean_u = gs.mean().float()
        dots = gs.dots(flat_v)
        # real AdamW marginal utility against the supervised step of the same group
        torch.cuda.empty_cache()
        utils = []
        for k in range(G):
            rep, d = OC.virtual_step(model, opt_state, lr, O.unflat(O._flat(g_s[k]) + O._flat(grads[k]), g_s[k]))
            m = ev.compare(ev.evaluate(rep))
            del rep
            torch.cuda.empty_cache()
            O.release_graph_caches(model)
            ms = ev.compare(ev.evaluate(OC.displaced_copy(model, d, step_norm / max(float(OC.flat_delta(d).norm()), 1e-30))))
            m0, d0, ms0 = steps_s[k]
            u = dict(pool=pool, group=k, marginal_utility_ce=m0['d_ce'] - m['d_ce'],
                     marginal_utility_margin_fg=m['d_margin_fg'] - m0['d_margin_fg'],
                     net_correction=m['net_correction'], correction_rate=m['correction_rate'],
                     regression_rate=m['regression_rate'],
                     update_norm_natural=float(OC.flat_delta(d).norm()),
                     update_norm_supervised=float(OC.flat_delta(d0).norm()),
                     displacement_vs_supervised_step=float((OC.flat_delta(d) - OC.flat_delta(d0)).norm()),
                     scaled_step_norm=step_norm,
                     marginal_utility_ce_scaled=ms0['d_ce'] - ms['d_ce'],        # same AdamW displacements, one common norm
                     net_correction_scaled=ms['net_correction'] - ms0['net_correction'])
            utils.append(u)
            per_group.append(u)
            del d
        u = np.array([x['marginal_utility_ce'] for x in utils])
        us = np.array([x['marginal_utility_ce_scaled'] for x in utils])
        summary.append(dict(
            pool=pool, n_cases=len(pn), k=gs.k, lr=lr, numerical_rank=rank, reference_samples=N,
            gradient_norm_mean=row['mean_of_norms'], gradient_effective_rank=row['effective_rank'],
            gradient_novelty=nov['d_new'],
            cos_mean_u_mean_s=O.cos(mean_u, mean_s),
            mean_gradient_complementarity=1 - nov['projection_recovery_mean'],
            first_order_utility_mean_dot=float(dots.mean()),
            first_order_utility_mean_cos=float((dots / gs.norms() / nv).mean()) if nv > 0 else float('nan'),
            first_order_utility_frac_aligned=float((dots > 0).double().mean()),
            mean_gradient_utility_dot=O.gdot(g_v, O.unflat(mean_u, g_v)),
            adamw_marginal_utility_ce_mean=float(u.mean()), adamw_marginal_utility_ce_std=float(u.std()),
            adamw_marginal_utility_ce_frac_positive=float((u > 0).mean()),
            scaled_step_norm=step_norm,
            adamw_scaled_utility_ce_mean=float(us.mean()), adamw_scaled_utility_ce_std=float(us.std()),
            adamw_scaled_utility_ce_frac_positive=float((us > 0).mean()),
            overlap_with_full2000_cases=len(set(pn) & set(names)),
            **{c: v for c, v in row.items() if c not in ('set', 'k')},
            **{c: v for c, v in nov.items() if c != 'set'}))
        per_batch += grows
        O.write_csv(grows, os.path.join(O.OFFLINE_DIR, f'E_pool_{pool}.csv'))
        O.log(f'E {pool}: {len(pn)} cases, {N} batches, {O.time.time() - t0:.0f} s, peak '
              f'{torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GB')
    same = all(torch.equal(v, guard[k]) for k, v in model.state_dict().items())
    same_opt = abs(OC.opt_checksum(opt_state) - opt_sig) <= 1e-9 * max(abs(opt_sig), 1.0)
    for r in summary + per_batch + per_group:
        r['state_unchanged_after_virtual_steps'] = same and same_opt
    O.write_csv(per_group, os.path.join(O.OFFLINE_DIR, 'E_pool_utility.csv'))
    O.write_csv(summary, os.path.join(O.OFFLINE_DIR, 'E_pool_summary.csv'))   # last: marks E as finished
    del ck, model, model_ema
    torch.cuda.empty_cache()
    return summary


def main():
    if os.path.exists(os.path.join(O.OFFLINE_DIR, 'E_pool_summary.csv')):
        O.log('E: exists, skipped')
        return None
    rows = run()
    O.log(f"wrote {os.path.join(O.OFFLINE_DIR, 'E_pool_summary.csv')}")
    return rows
