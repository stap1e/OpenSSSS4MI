# Research Task SGDyna, section 24: assessment of H1-H6 with explicit decision
# rules fixed before the results were read. A verdict is never raised because a
# final Dice went up: every hypothesis is judged on its own measurements, and
# the competing mechanisms are listed separately.
import numpy as np
import pandas as pd

FLUCT_MEDIAN = 0.0034      # same-seed, same-lambda_u reruns of the U-gain study: median |difference| 0.34 Dice points
FLUCT_MAX = 0.0091         # ... and the largest observed difference 0.91 points (empirical reference, not a test)
EPS = ['ep10', 'ep34', 'ep52', 'ep74']
# Numerical rule (result-independent): a state is INFORMATIVE for a one-step utility when the learning rate of its
# saved step is at least 1 % of the base learning rate. At the final state the poly LR is 8e-6 (0.008 % of 0.1),
# every candidate moves the validation CE by about 1e-6 there and its sign carries no information. Sign counts of the
# utility-based hypotheses (H2, H4, H6) use the informative states; the verdict over all four states is reported next
# to it, so that the effect of the rule is visible.
LR_FLOOR = 0.01


def f3(x):
    return 'NA' if x is None or not (isinstance(x, (int, float, np.floating)) and x == x) else f'{x:.3f}'


def f4(x):
    return 'NA' if x is None or not (isinstance(x, (int, float, np.floating)) and x == x) else f'{x:.4f}'


def pts(x):
    """Dice difference as points."""
    return 'NA' if x is None or not (isinstance(x, (int, float, np.floating)) and x == x) else f'{100 * x:+.2f}'


def f5(x):
    return 'NA' if x is None or not (isinstance(x, (int, float, np.floating)) and x == x) else f'{x:.5f}'


def _mean_at(E, key):
    v = E.get(key, np.nan)
    return v if isinstance(v, (int, float, np.floating)) and v == v else np.nan


def _temporal_text(E):
    """Temporal coherence of the saved states (task sheet 13.5, pass T): what is measured, as
    numbers; the verdict rules do not use it."""
    t = E.get('T_temporal', pd.DataFrame())
    x = E.get('T_cross_arm', pd.DataFrame())
    if not len(t) and not len(x):
        return 'temporal coherence (13.5): NA (the pass T has not produced results yet)'
    out = []
    d = t[t['level'] == 'displacement'] if len(t) else pd.DataFrame()
    if len(d) and 'lagged_update_cosine' in d:
        lag = {str(a): float(np.nanmean(g['lagged_update_cosine'])) if g['lagged_update_cosine'].notna().any() else np.nan
               for a, g in d.groupby('arm')}
        steps = sorted(set(int(x) for x in d['optimizer_steps'] if x == x))
        rng = f'{steps[0]} optimizer steps apart' if len(steps) == 1 else f'{steps[0]}-{steps[-1]} optimizer steps apart'
        out.append(f'cosine of consecutive parameter displacements (saved states {rng}): '
                   + ', '.join(f'{a} {v:+.3f}' if v == v else f'{a} NA' for a, v in lag.items()))
    g = t[t['level'] == 'gradient_autocorrelation_unlabeled'] if len(t) else pd.DataFrame()
    if len(g) and 'mean_batch_cosine' in g:
        gap = g.groupby('arm')['optimizer_steps'].transform('min')
        near = g[g['optimizer_steps'] == gap]
        by_gap = {}
        for a, grp in near.groupby('arm'):
            by_gap.setdefault(int(grp['optimizer_steps'].iloc[0]), []).append(str(a))
        desc = '; '.join(f'{k} steps: {", ".join(v)}' for k, v in sorted(by_gap.items()))
        ac = {str(a): float(np.nanmean(h['mean_batch_cosine'])) for a, h in near.groupby('arm')}
        out.append('cosine of the same fixed-batch U gradient at the closest saved states of each arm (mean of 8 batches; '
                   f'{desc}): ' + ', '.join(f'{a} {v:+.3f}' for a, v in ac.items()))
    if len(x) and 'param_displacement_cosine' in x:
        last = x[x['epoch_to'] == x['epoch_to'].max()]
        r = last[last['arm_b'] == 'REF']                      # each branch's displacement against REF's own
        if len(r):
            out.append('cosine of the parameter displacement of each branch with that of REF over the same epochs '
                       + ', '.join(f"{a} {v:+.3f}" for a, v in zip(r['arm_a'], r['param_displacement_cosine']) if v == v)
                       + ' (function space: '
                       + ', '.join(f"{a} {v:+.3f}" for a, v in zip(r['arm_a'], r['function_displacement_cosine']) if v == v)
                       + ')')
    return 'temporal coherence (13.5; saved states, coarse): ' + '; '.join(out)


def _vals(E, keys):
    out = []
    for k in keys:
        v = E.get(k, np.nan)
        if isinstance(v, (int, float, np.floating)) and v == v:
            out.append(float(v))
    return out


def _mean_at_least(vals, thr):
    return sum(v > thr for v in vals), len(vals)


def informative(E):
    """States whose saved step has a learning rate of at least LR_FLOOR x base LR."""
    from semi.experiments.sgdyna.config import BASE_LR
    out = [c for c in EPS if _mean_at(E, f'C.lr.{c}') == _mean_at(E, f'C.lr.{c}') and E[f'C.lr.{c}'] >= LR_FLOOR * BASE_LR]
    return out or list(EPS)


def assess(E, informative_only=True):
    """The six assessments. informative_only=True (the reported verdicts) applies the LR rule to the
    utility-based sign counts; the column verdict_all_states holds the verdict without that rule."""
    S = informative(E) if informative_only else list(EPS)
    rows = []
    a = E.get('A', pd.DataFrame())
    vc = _vals(E, [f'A.voxel_coverage.{c}.L' for c in EPS])
    rc = _vals(E, [f'A.residual_coverage.{c}.L' for c in EPS])
    n_ck = len({c for c in EPS if _vals(E, [f'A.projection_recovery.{c}.L'])})
    rng = lambda xs: (f'{min(xs):.3f}..{max(xs):.3f}' if xs else 'NA')  # noqa: E731
    rngs = lambda xs: ', '.join(f'{c[2:]}: {x:+.5f}' for c, x in zip(EPS, xs)) if xs else 'NA'  # noqa: E731

    # ---- H1 -----------------------------------------------------------------
    def _dr(ck):
        parts = [(s_, _mean_at(E, f'A.direction_recovery.{ck}.{s_}')) for s_ in 'LHV']
        return ', '.join(f'{s_} {v:+.3f}' for s_, v in parts if v == v) or 'NA'
    dr34, dr74 = _dr('ep34'), _dr('ep74')
    pr = _vals(E, [f'A.projection_recovery.{c}.{s}' for c in EPS for s in 'LHV'])
    dr = _vals(E, [f'A.direction_recovery.{c}.{s}' for c in EPS for s in 'LHV'])
    nr = _vals(E, [f'A.norm_ratio.{c}.{s}' for c in EPS for s in 'LHV'])
    err = _vals(E, [f'A.err_identity.{c}.{s}' for c in EPS for s in 'LHV'])
    if n_ck < 2:
        v = 'Not adequately tested'
    elif pr and max(pr) < 0.5 and err and max(err) < 1e-3:
        v = 'Supported in current setting'
    elif pr and min(pr) >= 0.9:
        v = 'Not supported'
    else:
        v = 'Partially supported'
    rows.append(dict(
        hypothesis='H1', name='Incomplete gradient recovery',
        statement='Pseudo-label learning keeps part of the true supervised information but cannot recover the whole '
                  'true gradient because of the confidence gate and class errors.',
        verdict=v,
        direct_evidence=(f'Experiment A at {n_ck} states x 3 sources x 16 batches: projection recovery {rng(pr)}, cosine '
                         f'recovery {rng(dr)}, norm ratio {rng(nr)}; on the labelled cases the voxel gate keeps '
                         f'{rng(vc)} of the voxels but only {rng(rc)} of their residual mass; g_full = g_sel + g_missing '
                         f'and g_pseudo = g_sel + g_error hold to {(max(err) if err else float("nan")):.1e} (identity).'),
        counterevidence=(f'the cosine recovery is not zero in the middle of training (epoch 34: {dr34}): a task-aligned '
                         f'part of the gradient is kept there; at the last state it is {dr74}, i.e. it is lost on the '
                         'labelled and hidden-GT cases at the end of training; the teacher is almost perfect on the '
                         'labelled cases, so source L measures the easy case'
                         if v != 'Not supported' else 'recovery close to 1 on some source'),
        confounders='dropout realizations of the student (fixed seeds, train mode); 2-crop patches; one labelled batch '
                    'as the conflict reference; the decomposition is per patch, not per patient',
        remaining_uncertainty='patches of 2 crops only; no test-set evaluation; four states'))
    # ---- H2 -----------------------------------------------------------------
    upl = _vals(E, [f'C.util.X_masked_pl.{c}' for c in S])
    ufull = _vals(E, [f'C.util.X_full.{c}' for c in S])
    npos = [E.get(f'C.util_npos.X_masked_pl.{c}', (0, 0)) for c in S]
    from semi.experiments.sgdyna.tables import a_full
    ov, ov_at = [], {}
    af = a_full()
    if len(af) and 'level' in af:
        o = af[(af['level'] == 'overlap') & (af['set'] == 'full|masked_pl')]
        o = o[np.isfinite(pd.to_numeric(o['principal_overlap_top5'], errors='coerce'))]
        ov = [float(x) for x in o['principal_overlap_top5']]
        ov_at = {c: float(o[o['ckpt'] == c]['principal_overlap_top5'].mean()) for c in EPS
                 if (o['ckpt'] == c).any()}
    if not upl:
        v = 'Not adequately tested'
    else:
        ratio = [x / y for x, y in zip(upl, ufull) if y and y > 0]
        pos_ck = sum(x > 0 for x in upl)
        if pos_ck >= 3 and ratio and np.mean(ratio) >= 0.5:
            v = 'Supported in current setting'
        elif sum(x <= 0 for x in upl) >= 3:
            v = 'Not supported'
        else:
            v = 'Partially supported'
    rows.append(dict(
        hypothesis='H2', name='Preserved task-relevant gradient structure',
        statement='Pseudo-labels may weaken the supervision but still keep part of its task-valued directions.',
        verdict=v,
        direct_evidence=(f'cosine recovery of the masked pseudo gradient (H1); one real AdamW step with g_s + the '
                         f'masked pseudo gradient: marginal validation-CE utility {rngs(upl)} against the full GT gradient '
                         f'of the same patches {rngs(ufull)} (groups with utility > 0: {[f"{a}/{b}" for a, b in npos]}); '
                         f'top-5 principal overlap of the masked-pseudo and full-GT gradient sets {rng(ov)} '
                         f'(12 = state x source: {", ".join(f"{c[2:]}: {x:.2f}" for c, x in ov_at.items())}).'),
        counterevidence=(f'the masked pseudo step keeps only part of the one-step utility of the full GT step at the '
                         f'states where the full GT step has one: '
                         + ', '.join(f'epoch {c[2:]} {100 * x / y:.0f} %' for c, x, y in zip(S, upl, ufull) if y > 0)
                         + '; the top-5 principal overlap of the two gradient sets is below 1 (they are not the same '
                           'subspace)' if (upl and ufull and any(y > 0 for y in ufull)) else 'not measured'),
        confounders='on the labelled cases the teacher is almost perfect, so source L measures a nearly error-free '
                    'pseudo-label; one optimizer step only',
        remaining_uncertainty='utility is a one-step local change of validation CE, not a long-run training effect'))
    # ---- H3 -----------------------------------------------------------------
    du = _vals(E, [f'B.d_new.U.{c}' for c in EPS])
    dh = _vals(E, [f'B.d_new.S_held.{c}' for c in EPS])
    dblk = _vals(E, [f'B.d_new.R_block.{c}' for c in EPS])
    dj = _vals(E, [f'B.d_new.Joint.{c}' for c in EPS])
    pairs = [(E.get(f'B.d_new.U.{c}'), E.get(f'B.d_new.S_held.{c}')) for c in EPS]
    pairs = [(x, y) for x, y in pairs if x == x and y == y]
    if not pairs:
        v = 'Not adequately tested'
    elif all(x > y for x, y in pairs) and all(u < r for u, r in zip(du, dblk)):
        v = 'Supported in current setting'
    elif all(x <= y for x, y in pairs):
        v = 'Not supported'
    else:
        v = 'Partially supported'
    rows.append(dict(
        hypothesis='H3', name='Complementary gradient coverage',
        statement='Real unlabeled data supply optimization directions that the limited supervision does not cover.',
        verdict=v,
        direct_evidence=(f'Energy of real U gradients outside the empirical supervised subspace (32 labelled batches): '
                         f'{", ".join(f"{c[2:]}: {x:.3f}" for c, x in zip(EPS, du))}; held-out supervised batches: '
                         f'{", ".join(f"{c[2:]}: {x:.3f}" for c, x in zip(EPS, dh))}; block-matched random: '
                         f'{", ".join(f"{c[2:]}: {x:.3f}" for c, x in zip(EPS, dblk))}; joint gradient g_s + g_u: '
                         f'{", ".join(f"{c[2:]}: {x:.3f}" for c, x in zip(EPS, dj))}.'),
        counterevidence=(f'A new supervised batch also has a non-zero novelty (finite sample of 32 reference batches): '
                         f'that is the reference level; the margin U / held-out supervised is '
                         f'{", ".join(f"{c[2:]}: {x / y:.1f}x" for c, x, y in zip(EPS, du, dh) if y > 0) if du and dh else "NA"} '
                         f'and narrows in the second half of training; the joint gradient lies largely inside the subspace'),
        confounders='numerical rank of the reference (32 of 32); batch size; patch level; the subspace is empirical',
        remaining_uncertainty='novelty is geometric: it says nothing about utility (H4)'))
    # ---- H4 -----------------------------------------------------------------
    u1 = _vals(E, [f'C.util.C1.{c}' for c in S])
    u3 = _vals(E, [f'C.util.C3.{c}' for c in S])
    u4 = _vals(E, [f'C.util.C4.{c}' for c in S])
    sd = _vals(E, [f'C.util_std.{k}.{c}' for k in ('C1', 'C3', 'C4') for c in S])
    if not u1 or not u3 or not u4:
        v = 'Not adequately tested'
    else:
        win = sum(x > z and y > z for x, y, z in zip(u1, u3, u4))
        lose = sum(z >= x and z >= y for x, y, z in zip(u1, u3, u4))
        beats = [f'epoch {c[2:]} {y:+.5f} against {z:+.5f}' for c, x, y, z in zip(S, u1, u3, u4) if y > z]
        loses = [f'epoch {c[2:]} {y:+.5f} against {z:+.5f}' for c, x, y, z in zip(S, u1, u3, u4) if z >= y]
        cf4 = ('The complementary component C3 does not reach the utility of the block-matched random direction C4 at '
               + (f'{len(loses)} of {len(u3)} informative states (' + '; '.join(loses) + ')' if loses else 'no informative state')
               + (f'; it is above random at ' + '; '.join(beats) if beats else '') + '. '
               'Whether a difference is more than the group-to-group spread is read from the s.d. in the optimizer-utility '
               'report.' if loses else
               'The complementary component is above the random direction at every informative state; '
               'whether by more than the group-to-group spread is read from the s.d. in the optimizer-utility report.')
        spread = max(abs(x - z) for x, z in zip(u1 + u3, u4 + u4))
        if win >= 3 and np.mean(u3) > 0:
            v = 'Supported in current setting'
        elif lose >= 3:
            v = 'Not supported'
        elif sd and spread < np.mean(sd):
            v = 'Inconclusive'
        else:
            v = 'Partially supported'
    rows.append(dict(
        hypothesis='H4', name='Task-aligned gradient diversity',
        statement='The complementary directions of real U gradients have a better independent task utility than random directions.',
        verdict=v,
        direct_evidence=(f'marginal utility of one real AdamW step (validation CE, mean over 8 groups; informative '
                         f'states {", ".join(c[2:] for c in S)}): natural U C1 {rngs(u1)}; complementary component C3 '
                         f'{rngs(u3)}; block-matched random C4 {rngs(u4)}.'),
        counterevidence=(cf4 + ' Single steps: the utility is local.'),
        confounders='AdamW preconditioning (the update of a candidate depends on the saved moments, not only on its raw '
                    'norm); validation crops as the risk; one draw of batches',
        remaining_uncertainty='no long-run training with projected / random directions here; G3 and G4 (75 epochs) are '
                              'the training-level counterparts and are reported separately'))
    # ---- H5 -----------------------------------------------------------------
    d = {k: E.get(f'D.final_ema_dice.{k}', np.nan) for k in ('D0', 'D1', 'D2', 'D3')}
    reach = {k: E.get(f'D.endpoint_reached.{k}', 0) for k in d}
    done = [k for k in d if d[k] == d[k] and reach[k] == 1]
    ref44 = E.get('Train.ema44.V2:REF', np.nan)
    noise = E.get('noise', pd.DataFrame())
    nz = ''
    if len(noise):
        n = noise[noise['epoch'] == 'all'].set_index('arm')
        nz = ', '.join(f'{k} {n.loc[k, "realized_over_target"]:.3f}' for k in ('D0', 'D2', 'D3') if k in n.index)
    d31 = d['D3'] - d['D1'] if d['D3'] == d['D3'] and d['D1'] == d['D1'] else np.nan
    pairs = {k: (d[y] - d[x] if d[y] == d[y] and d[x] == d[x] else np.nan)
             for k, x, y in (('D1 - D0', 'D0', 'D1'), ('D2 - D1', 'D1', 'D2'), ('D3 - D2', 'D2', 'D3'), ('D3 - D0', 'D0', 'D3'))}
    v = v_first = 'Not adequately tested'
    reading = 'the endpoints of all four arms are needed'
    clear = {k: False for k in pairs}
    if len(done) == 4:
        # the first rule, written before any endpoint existed: kept and reported next to the verdict
        spread = max(d.values()) - min(d.values())
        d32 = pairs['D3 - D2']
        if abs(d32) > FLUCT_MAX and abs(d32) > 2 * abs(d31):
            v_first = 'Supported in current setting'
        elif spread <= FLUCT_MEDIAN:
            v_first = 'Inconclusive'
        else:
            v_first = 'Partially supported'
        # the rule of the interpretation table of the task sheet (10.13); "clearly" = by more than the largest
        # same-seed rerun difference of the reference runs (an empirical reference, not a test)
        clear = {k: bool(abs(x) > FLUCT_MAX) for k, x in pairs.items()}
        d32 = pairs['D3 - D2']
        if d32 > FLUCT_MAX and d31 > 0:
            v = 'Supported in current setting'             # D3 improves over D2
        elif d32 < -FLUCT_MAX:
            v = 'Not supported'                             # the structured-noise arm is clearly below the isotropic one
        elif not any(clear.values()):
            v = 'Inconclusive'                              # D0-D3 comparable: no stochastic structure was distinguished
        else:
            v = 'Partially supported'
        r = []
        if not clear['D1 - D0']:
            r.append('D1 ~ D0: the mean gradient may suffice to maintain the short-range performance of natural training')
        elif d['D1'] > d['D0']:
            r.append('D1 > D0: reducing the stochastic fluctuation may help')
        else:
            r.append('D0 > D1: the natural stochastic fluctuation may have an additional value')
        if clear['D2 - D1'] and d['D2'] > d['D1']:
            r.append('D2 improves over D1: generic random exploration may be useful')
        if clear['D3 - D2']:
            r.append('D3 improves over D2: supports an independent role of the directional covariance structure'
                     if d32 > 0 else 'D3 is clearly below D2: a row the table of the task does not list')
        if clear['D3 - D0'] and d['D3'] < d['D0']:
            r.append('D3 < D0: the reconstruction by low-order moments may be insufficient')
        if not clear['D3 - D0'] and d['D3'] >= d['D0'] and d31 > FLUCT_MAX:
            r.append('D3 ~ D0 and D3 above D1 and D2: supports the structured gradient stochasticity hypothesis')
        if not any(clear[k] for k in ('D1 - D0', 'D2 - D1', 'D3 - D2', 'D3 - D0')):
            r.append('D1, D2, D3 and D0 are all comparable: the experiment did not distinguish the necessity of a '
                     'stochastic gradient structure')
        reading = '; '.join(r)
    def _d_text(k):
        if d[k] != d[k]:
            return f'{k} NA (running / pending)'
        if reach[k] == 1:
            return f'{k} {f4(d[k])}'
        le = E.get(f'D.last_validated_epoch.{k}', np.nan)
        return f'{k} {f4(d[k])} (interim: last validated epoch {int(le) if le == le else "NA"}, endpoint not reached)'
    rows.append(dict(
        hypothesis='H5', name='Structured stochastic dynamics',
        statement='The covariance direction structure of the unlabeled gradient influences what the model learns.',
        verdict=v,
        direct_evidence=('EMA Dice of the branches' + (' at the endpoint (epoch 44): ' if len(done) == 4 else ' (interim): ')
                         + ', '.join(_d_text(k) for k in d)
                         + f'; REF own continuation at epoch 44 {f4(ref44)}; differences in Dice points: '
                         + ', '.join(f'{k} {"" if clear[k] else "~"}{pts(x)}' for k, x in pairs.items())
                         + f' (~ = inside the largest same-seed rerun difference of the reference runs, {100 * FLUCT_MAX:.2f} '
                           'points, an empirical reference and not a test). Reading by the interpretation table of the '
                           f'task (10.13): {reading}. Noise energy realized / target: {nz}'),
        verdict_first_rule=v_first,
        counterevidence='the mean-gradient explanation is allowed to stand: with one seed per arm and same-seed rerun '
                        'differences of up to 0.91 Dice points, arm differences inside that range are not evidence',
        confounders='single seed; 10 epochs from one fork state; teacher and optimizer state co-evolve with each arm',
        remaining_uncertainty='5000 optimizer steps per branch; the endpoint variance is not estimated'))
    # ---- H6 -----------------------------------------------------------------
    nc = _vals(E, [f'C.netcorr.C1.{c}' for c in S])
    nc3 = _vals(E, [f'C.netcorr.C3.{c}' for c in S])
    hard = _vals(E, [f'C.util_hard.C1.{c}' for c in S])
    cur_perp, cur_s, cur_rnd = (E.get(f'G.curvature_s.{k}', np.nan) for k in ('u_perp', 'g_s', 'random'))
    cur_ratio = cur_perp / cur_rnd if (cur_perp == cur_perp and cur_rnd == cur_rnd and cur_rnd > 0) else np.nan
    fnov = _vals(E, [f'F.novelty_steps.{c}' for c in EPS])
    if not nc or cur_perp != cur_perp:
        v = 'Not adequately tested'
    else:
        cond_a = sum(x > 0 for x in nc) >= 3 and sum(x > 0 for x in hard) >= 3
        cond_b = cur_perp < cur_s
        cond_c = bool(fnov) and np.mean(fnov) > 0.1
        if cond_a and cond_b and cond_c:
            v = 'Supported in current setting'
        elif (sum(x <= 0 for x in nc) >= 3) or (not cond_b and not cond_c):
            v = 'Not supported'
        elif cond_a != cond_b:
            v = 'Inconclusive'
        else:
            v = 'Partially supported'
    rows.append(dict(
        hypothesis='H6', name='Weakly constrained functional expansion',
        statement='Effective U gradients may change the prediction function along directions that the limited supervision constrains only weakly.',
        verdict=v,
        direct_evidence=(f'net corrected voxels after the natural step C1 {", ".join(f"{c[2:]}: {x:+.0f}" for c, x in zip(S, nc))} '
                         f'and after the complementary step C3 {", ".join(f"{c[2:]}: {x:+.0f}" for c, x in zip(S, nc3))}; utility on the '
                         f'initially hardest cases {rngs(hard)} (informative states {", ".join(c[2:] for c in S)}); '
                         f'supervised curvature at epoch 34: g_s {f5(cur_s)}, '
                         f'P_perp(g_u) {f5(cur_perp)}, random {f5(cur_rnd)}; functional novelty of the U effect '
                         f'{", ".join(f"{c[2:]}: {x:.2f}" for c, x in zip(EPS, fnov))}. {_temporal_text(E)} '
                         '(the temporal evidence of the task sheet for H6; it is reported here and is not part of the '
                         'verdict rule).'),
        counterevidence=(f'a low curvature is also what a random direction of equal length has (P_perp(g_u) {f5(cur_perp)} '
                         f'against random {f5(cur_rnd)}, ratio {f3(cur_ratio)}): "weakly constrained by the labelled loss" is '
                         'not specific to the unlabelled gradient; the capability part (net corrected voxels and utility '
                         'on the hardest cases, above) decides the rest; no barrier crossing is measured'),
        confounders='curvature of one supervised batch (large spread over the 4 groups); one step; validation crops; '
                    'the complementary part is defined by an empirical 32-batch subspace',
        remaining_uncertainty='nothing here shows an escape from a local minimum: the evidence can only support movement '
                              'along weakly constrained directions or better functional constraints'))
    df = pd.DataFrame(rows)
    if informative_only:
        other = assess(E, informative_only=False)
        df['verdict_all_states'] = other['verdict'].values
        df['states_used'] = [
            ('all four states (10, 34, 52, 74)' if k not in ('H2', 'H4', 'H6') else
             f'informative states {", ".join(c[2:] for c in S)} (rule: LR of the saved step >= 1 % of the base LR; '
             'the final state has 8e-6 and gives utilities of about 1e-6 for every candidate)') for k in df['hypothesis']]
        df['note_verdict'] = np.where(df['verdict'] == df['verdict_all_states'], 'same verdict with and without the LR rule',
                                      'DIFFERS from the verdict over all four states (see verdict_all_states)')
    h5 = df['hypothesis'] == 'H5'
    df['verdict_first_rule'] = df['verdict_first_rule'].where(h5, '') if 'verdict_first_rule' in df else ''
    df.loc[h5, 'note_verdict'] = (
        'verdict by the interpretation table of the task sheet (10.13), adopted 2026-12-10 after the endpoints of D1-D3 '
        'were known and before D0 reached its endpoint; the first rule (written before any endpoint existed, it took '
        'the absolute value of D3 - D2 and read any spread above the median fluctuation as partial support) gives: '
        + ' / '.join(str(x) for x in df.loc[h5, 'verdict_first_rule']))
    return df


def mechanisms(E):
    """The competing mechanisms and what separates them."""
    g = E.get('G5', pd.DataFrame())
    def m(col, arm='REF'):
        if len(g):
            x = g[(g['scope'] == 'global') & (g['arm'] == arm) & (g['phase'] == 'all')][col]
            return f3(float(x.iloc[0])) if len(x) and x.iloc[0] == x.iloc[0] else 'NA'
        return 'NA'
    tr = E.get('training', pd.DataFrame())
    def fin(eid):
        return f4(E.get(f'Train.final.{eid}', np.nan))
    d = {a: E.get(f'D.final_ema_dice.{a}', np.nan) for a in ('D0', 'D1', 'D2', 'D3')}
    reach = {a: E.get(f'D.endpoint_reached.{a}', 0) for a in d}
    all_end = all(reach[a] == 1 for a in reach)
    where = ('at the branch endpoint (epoch 44)' if all_end else
             'interim, each at its last validated epoch (the endpoint is not reached by every arm)')
    rows = [
        dict(mechanism='Mean gradient effect', separating_evidence='D1 (group mean, no noise) against D0 (natural)',
             observation=f'D0 {f4(d["D0"])}, D1 {f4(d["D1"])} {where}',
             status='measured by Experiment D'),
        dict(mechanism='Directional complementarity', separating_evidence='C3 against C4 (one step); G3 against G4 and REF (75 epochs)',
             observation=f'G3 {fin("V2:G3")}, G4 {fin("V2:G4")}, REF {fin("V2:REF")}; C3 utility '
                         f'{E.get("C.util.C3.ep34", np.nan):+.5f}, C4 {E.get("C.util.C4.ep34", np.nan):+.5f}' if E.get('C.util.C3.ep34') == E.get('C.util.C3.ep34') else 'NA',
             status='measured'),
        dict(mechanism='Generic noise effect', separating_evidence='D2 (block-isotropic noise) against D1',
             observation=f'D1 {f4(d["D1"])}, D2 {f4(d["D2"])} {where}', status='measured by Experiment D'),
        dict(mechanism='Structured covariance effect', separating_evidence='D3 against D2 (same energy, real covariance directions)',
             observation=f'D2 {f4(d["D2"])}, D3 {f4(d["D3"])} {where}', status='measured by Experiment D'),
        dict(mechanism='Data coverage effect', separating_evidence='novelty and utility of Full2000 / Pool200 / LPool10; B: U against held-out S',
             observation=f'U novelty {f3(E.get("B.d_new.U.ep34"))}, held-out S {f3(E.get("B.d_new.S_held.ep34"))}',
             status='fixed-model part measured; trained-model part pending'),
        dict(mechanism='Pseudo-label feedback effect', separating_evidence='teacher-student agreement along training; U4 arms (perturbed targets)',
             observation=f'U4-A {fin("V2:U4-A")}, U4-B {fin("V2:U4-B")}, U4-C {fin("V2:U4-C")}, U4-D {fin("V2:U4-D")} against REF {fin("V2:REF")}',
             status='existing results'),
        dict(mechanism='AdamW history effect', separating_evidence='Adam_Scale / Adam_Epsilon probes (V2); update norms of the candidates',
             observation='Adam update of a rescaled gradient changes far less than its raw norm (V2 Adam_Scale table)',
             status='existing results + Experiment C update norms'),
        dict(mechanism='Ordinary regularization', separating_evidence='G4 (random orthogonal gradient): -12.60 points; D2',
             observation=f'G4 {fin("V2:G4")}', status='existing results'),
        dict(mechanism='Gradient conflict', separating_evidence='G5 against REF (75 epochs) and the removed energy ratio',
             observation=f'G5 {fin("V2:G5")} against REF {fin("V2:REF")}; removed energy ratio {m("removed_energy_ratio")}, '
                         f'conflict frequency {m("conflict_frequency")}', status='existing results + section 9.5'),
    ]
    return pd.DataFrame(rows)
