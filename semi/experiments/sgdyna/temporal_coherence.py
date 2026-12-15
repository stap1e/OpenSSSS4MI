# Research Task SGDyna, section 13.5: actual trajectory coherence of the
# D0-D3 branches and of REF, from the saved checkpoints.
#
# What exists is used and nothing is reconstructed step by step: the branches
# saved full states at the end of epochs 34 (common fork), 39 and 44; REF has
# its own natural continuation at 34, 40 and 44. Complete per-step gradient
# histories were not saved and are NOT recoverable from these files, so the
# quantities below are coarse (5 epochs = 2500 optimizer steps between states):
#   parameter displacement ||theta_e2 - theta_e1||, lagged update cosine
#   (cosine of two consecutive displacements), function-space displacement on
#   fixed validation voxels (centered logits) and its lagged cosine,
#   gradient autocorrelation: the SAME fixed labelled / unlabelled batches at
#   every state (cosine across states of g_s and g_u, batch by batch and for
#   their batch means), and the cross-arm cosine of the 34 -> 44 displacement.
import glob
import os

import numpy as np
import pandas as pd
import torch

from semi.experiments import umech_v2_probe as P
from semi.experiments.sgdyna import config as C
from semi.experiments.sgdyna import offline_common as O
from semi.experiments.sgdyna import optimizer_counterfactual as OC
from semi.experiments.sgdyna.registry import D_TAG

N_BATCH = 8
ARMS = ('REF', 'D0', 'D1', 'D2', 'D3')
MID = {'REF': 40, 'D0': 39, 'D1': 39, 'D2': 39, 'D3': 39}


def arm_dir(arm):
    return C.REF_DIR if arm == 'REF' else C.ref_dir(f'sg_{C.DATASET}_s{C.SEED}_{arm}_{D_TAG[arm]}')


def arm_states(arm):
    """[(epoch, path)] of the available states of one arm. Branches: their full
    states fork_ep39 / fork_ep44 (the fork itself, fork_ep34, is REF's). REF:
    its weights-only snapshots of the even epochs (student and EMA weights);
    displacements, function changes and gradients need no optimiser state."""
    out = []
    for e in (34, MID[arm], 44):
        if e == 34:
            path = C.fork(34)
        elif arm == 'REF':
            found = sorted(glob.glob(os.path.join(C.REF_DIR, f'ep{e}_*.pth')))
            path = found[0] if found else None
        else:
            path = os.path.join(arm_dir(arm), f'fork_ep{e}.pth')
        if path and os.path.exists(path):
            out.append((e, path))
    return out


def _load(path, nclass):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    if 'model' not in ck:
        raise KeyError(f'{path}: no "model" key ({list(ck)[:6]})')
    model = P.load_model(ck['model'], nclass)
    model_ema = P.load_model(ck['model_ema'], nclass) if 'model_ema' in ck else None
    return ck, model, model_ema


def _cos(a, b):
    na, nb = float(a.norm()), float(b.norm())
    return float((a * b).sum()) / (na * nb) if na > 0 and nb > 0 else float('nan')


def arm_rows(arm, cfg, args):
    states = arm_states(arm)
    epochs = [e for e, _ in states]
    if len(states) < 3 or epochs[-1] != 44:
        return None, None, epochs
    nclass, tau = int(cfg['cfg']['nclass']), float(cfg['cfg']['conf_thresh'])
    den = getattr(args, 'loss_denominator_control', None) or 'retained_mean'
    val = O.validation_crops(cfg, args, 20, 2, seed=21)
    ev = OC.Evaluator(val, nclass)
    lab = O.labeled_batches(cfg, args, N_BATCH, 4, seed=7000)
    unl = O.unlabeled_batches(cfg, args, N_BATCH, 4, seed=8000)
    theta, zf, gs_at, gu_at, risk, iters = {}, {}, {}, {}, {}, {}
    for e, path in states:
        ck, model, model_ema = _load(path, nclass)
        params = list(model.parameters())
        theta[e] = torch.cat([p.detach().reshape(-1).cpu() for p in params]).double()
        res = ev.evaluate(model)
        zf[e] = torch.cat(res.pop('z')).double()
        risk[e] = ev._aggregate(res)
        iters[e] = int(ck.get('iter_num', (e + 1) * C.ITERS_PER_EPOCH))
        gs_at[e] = [O._flat(O.split_sup_grad(model, O.to_l(lb), params, nclass, 7100 + k, den))
                    for k, lb in enumerate(lab)]
        gu_at[e] = [O._flat(O.split_u_grad(model, model_ema, O.to_u(ub), params, tau, 8100 + k)[0])
                    for k, ub in enumerate(unl)]
        del ck, model, model_ema
        torch.cuda.empty_cache()
    theta_norm = float(theta[epochs[0]].norm())
    rows = []
    disp = {e2: theta[e2] - theta[e1] for e1, e2 in zip(epochs, epochs[1:])}
    dfun = {e2: zf[e2] - zf[e1] for e1, e2 in zip(epochs, epochs[1:])}
    prev = None
    for e1, e2 in zip(epochs, epochs[1:]):
        d, f = disp[e2], dfun[e2]
        rows.append(dict(
            arm=arm, level='displacement', epoch_from=e1, epoch_to=e2,
            optimizer_steps=iters[e2] - iters[e1], param_displacement_norm=float(d.norm()),
            param_displacement_rel_norm=float(d.norm()) / theta_norm,
            param_displacement_rms_per_step=float(d.norm()) / max(iters[e2] - iters[e1], 1),
            lagged_update_cosine=(_cos(prev, d) if prev is not None else float('nan')),
            function_displacement_norm=float(f.norm()),
            function_displacement_cosine_with_previous=float('nan'),
            risk_ce_from=risk[e1]['ce'], risk_ce_to=risk[e2]['ce'],
            dice_hard_from=risk[e1]['dice_hard'], dice_hard_to=risk[e2]['dice_hard'],
            margin_fg_from=risk[e1]['margin_fg'], margin_fg_to=risk[e2]['margin_fg']))
        prev = d
    fprev = None
    for r, (e1, e2) in zip(rows, zip(epochs, epochs[1:])):
        f = dfun[e2]
        r['function_displacement_cosine_with_previous'] = _cos(fprev, f) if fprev is not None else float('nan')
        fprev = f
    # gradient autocorrelation on fixed batches
    for i, e1 in enumerate(epochs):
        for e2 in epochs[i + 1:]:
            for name, at in (('supervised', gs_at), ('unlabeled', gu_at)):
                cos = np.mean([_cos(a.double(), b.double()) for a, b in zip(at[e1], at[e2])])
                m1, m2 = (torch.stack(at[e]).double().mean(0) for e in (e1, e2))
                cen = np.mean([_cos(a.double() - m1, b.double() - m2) for a, b in zip(at[e1], at[e2])])
                rows.append(dict(
                    arm=arm, level=f'gradient_autocorrelation_{name}', epoch_from=e1, epoch_to=e2,
                    optimizer_steps=iters[e2] - iters[e1], mean_batch_cosine=float(cos),
                    mean_gradient_cosine=_cos(m1, m2), centered_batch_cosine=float(cen),
                    norm_ratio_e2_over_e1=float(np.mean([float(b.norm()) / max(float(a.norm()), 1e-30)
                                                         for a, b in zip(at[e1], at[e2])]))))
    return rows, dict(theta=theta, zf=zf, disp=disp, dfun=dfun, epochs=epochs), epochs


def waiting_for():
    """Branches whose three full states (34, middle, 44) are not all on disk."""
    return [a for a in ARMS[1:] if len(arm_states(a)) < 3]


def run():
    cfg, args = O.ref_config()
    waiting = waiting_for()
    if waiting:
        O.log(f'T: waiting for the epoch-44 checkpoints of {waiting}; nothing written')
        return None, waiting
    all_rows, keep = [], {}
    for arm in ARMS:
        rows, aux, epochs = arm_rows(arm, cfg, args)
        if rows is None:
            O.log(f'T: {arm} has states {epochs}: skipped (incomplete)')
            continue
        all_rows += rows
        keep[arm] = aux
        O.log(f'T: {arm} states {epochs}')
    cross = []
    for a in keep:
        for b in keep:
            if a >= b:
                continue
            ea, eb = keep[a]['epochs'], keep[b]['epochs']
            common = [e for e in ea if e in eb]
            for e1, e2 in zip(common, common[1:]):
                cross.append(dict(
                    arm_a=a, arm_b=b, epoch_from=e1, epoch_to=e2,
                    param_displacement_cosine=_cos(keep[a]['disp'][e2], keep[b]['disp'][e2]),
                    function_displacement_cosine=_cos(keep[a]['dfun'][e2], keep[b]['dfun'][e2]),
                    param_distance_norm=float((keep[a]['theta'][e2] - keep[b]['theta'][e2]).norm()),
                    function_distance_norm=float((keep[a]['zf'][e2] - keep[b]['zf'][e2]).norm())))
    return all_rows, cross


def main():
    out = run()
    if out is None:
        return 4
    rows, cross = out
    O.write_csv(cross, os.path.join(O.OFFLINE_DIR, 'T_cross_arm.csv'))
    O.write_csv(rows, os.path.join(O.OFFLINE_DIR, 'T_temporal.csv'))    # last: marks T as finished
    O.log(f"wrote {os.path.join(O.OFFLINE_DIR, 'T_temporal.csv')} ({len(rows)} rows, {len(cross)} cross-arm rows)")
    return rows
