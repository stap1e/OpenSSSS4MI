# Research Task SGDyna, reports 5-10: optimizer utility (Experiment C + G5
# conflict), drift and diffusion (D0-D3), function space (F, G, T), the final
# research report (12 questions, H1-H6) and the next-algorithm proposal.
import numpy as np
import pandas as pd

from semi.experiments.sgdyna import config as C
from semi.experiments.sgdyna.hypotheses import f3, f4, f5, pts, FLUCT_MAX, FLUCT_MEDIAN
from semi.experiments.sgdyna.reports_a import EPS, md, ms, stamp

CANDS = ['C0', 'C1', 'C2', 'C2m', 'C3', 'C3m', 'C4', 'C5', 'C6', 'C7', 'C8', 'S2', 'X0', 'X_full', 'X_masked_gt', 'X_masked_pl']
NAME = dict(C0='C0 g_s (no U)', C1='C1 natural FixMatch', C2='C2 g_s + P_s(g_u)', C2m='C2m P_s rescaled', C3='C3 g_s + P_perp(g_u)',
            C3m='C3m P_perp rescaled', C4='C4 random (block-matched)', C5='C5 G2 supervised-aligned', C6='C6 G5 conflict removed',
            C7='C7 G5 norm restored', C8='C8 G5 magnitude only', S2='S2 held-out supervised batch', X0='X0 g_s (patch batches)',
            X_full='X full GT', X_masked_gt='X masked GT', X_masked_pl='X masked pseudo')


def _u(E, key, nd=5):
    v = E.get(key, np.nan)
    return 'NA' if v != v else f'{v:+.{nd}f}'


def _fz(v, nd=6, sign=True):
    """A utility without a negative zero: a value that rounds to zero is printed without sign."""
    if v is None or v != v:
        return 'NA'
    if abs(v) < 0.5 * 10 ** (-nd):
        return f'{0:.{nd}f}'
    return f'{v:+.{nd}f}' if sign else f'{v:.{nd}f}'


def utility_report(E):
    c = E.get('C', pd.DataFrame())
    g5 = E.get('G5', pd.DataFrame())
    upd = E.get('G5_update', pd.DataFrame())
    hyp = E.get('hyp')
    lines = ['# Task utility and real AdamW counterfactual updates (Experiment C) and the G5 conflict analysis', '', stamp(), '',
             '## 1. Question and design', '',
             'Does gradient diversity have task value? At a fixed REF state (weights, saved AdamW moments, the LR of '
             'that step), on 8 fixed groups of one labelled and one unlabelled batch (4 crops each), every candidate '
             'gradient gets ONE real AdamW step on a deep copy of the student; the copy is evaluated on fixed '
             'validation crops and discarded. P_s is the projection on the empirical supervised subspace (32 labelled '
             'batches of that state).', '',
             '```',
             'MarginalUnlabeledUtility = R_V(step g_s) - R_V(step g_s + candidate)      (R_V: validation CE)',
             'C0 g_s | C1 g_s + g_u | C2 g_s + P_s(g_u) | C3 g_s + P_perp(g_u) | C4 g_s + random',
             'C5 G2 supervised-aligned | C6 G5 remove-conflict | C7 G5 norm-restored | C8 G5 magnitude-only',
             'C2m / C3m: the projected component rescaled to ||g_u||;  S2: another supervised batch',
             'X_full / X_masked_gt / X_masked_pl: counterfactual supervision of Experiment A against X0 = g_s',
             '```', '',
             'Evidence class: **local** (one step, fixed batches, one seed). It is not a training result. Validation '
             'ground truth is used only to evaluate the copies and for the first-order dot products with g_V; it '
             'never enters an update, a projection, a weight or a selection (Test 4: the common state is bit-identical '
             'afterwards).', '']
    if not len(c):
        lines += ['**NA: Experiment C has not produced results yet.**', '']
    else:
        x = c[c['variant'].isin(('adamw', 'counterfactual'))]     # X_* steps are AdamW steps too
        rows = []
        for k in CANDS:
            if not len(x[x['candidate'] == k]):
                continue
            r = [NAME[k]]
            for ck in EPS:
                d = x[(x['candidate'] == k) & (x['ckpt'] == ck)]
                r.append(f'{_fz(d["marginal_utility_ce"].mean())} +- {d["marginal_utility_ce"].std():.6f} '
                         f'({int((d["marginal_utility_ce"] > 0).sum())}/{len(d)})' if len(d) else 'NA')
            rows.append(r)
        lines += ['## 2. Marginal utility of one real AdamW step (validation CE; mean +- s.d. over 8 groups; groups > 0)', '',
                  md(['candidate'] + [f'epoch {c[2:]}' for c in EPS], rows), '',
                  'Positive = adding the candidate to the supervised step lowers the validation CE. C0 and X0 have no '
                  'candidate (reference rows: exactly 0). X rows: counterfactual supervision on the labelled patches of '
                  'the group through the unlabelled pipeline (Experiment A), one real AdamW step each; the reference of '
                  'their utility is X0 = the supervised step of those patches. At the final state (epoch 74) the poly '
                  'learning rate is 8e-6: every utility is about 1e-6 there and carries no sign information; the '
                  'hypothesis rules of section 24 therefore count the informative states 10 / 34 / 52 (learning rate '
                  'at least 1 % of the base rate) and report the verdict over all four states next to it.', '']
        rows = []
        for k in CANDS:
            d = x[x['candidate'] == k]
            if not len(d):
                continue
            rows.append([NAME[k], ms(d, d['candidate'] == k, 'norm_u_component', 5), ms(d, d['candidate'] == k, 'update_norm', 3),
                         ms(d, d['candidate'] == k, 'update_norm_ratio_vs_natural'), ms(d, d['candidate'] == k, 'update_cos_natural'),
                         ms(d, d['candidate'] == k, 'marginal_displacement_ratio'), ms(d, d['candidate'] == k, 'novelty')])
        lines += ['## 3. Raw and actual update magnitudes (all states pooled)', '',
                  md(['candidate', '||candidate||', 'actual update norm', 'update / natural', 'cos(update, natural update)',
                      'marginal displacement / natural', 'novelty outside S'], rows), '',
                  'AdamW preconditioning: the actual update is not proportional to the raw gradient. The equal-displacement '
                  'rows below are a geometric diagnostic (same ||dtheta|| as the natural step), no longer an AdamW update.', '']
        eq = c[c['variant'] == 'equal_displacement']
        if len(eq):
            rows = []
            for k in CANDS:
                d = eq[eq['candidate'] == k]
                if len(d):
                    rows.append([NAME[k]] + [f'{d[d["ckpt"] == ck]["marginal_utility_ce"].mean():+.5f}' if len(d[d['ckpt'] == ck]) else 'NA'
                                             for ck in EPS])
            lines += ['## 4. Equal actual displacement', '', md(['candidate'] + [f'epoch {c[2:]}' for c in EPS], rows), '']
        rows = []
        for k in ('C1', 'C2', 'C3', 'C3m', 'C4', 'C5', 'S2', 'X_full', 'X_masked_gt', 'X_masked_pl'):
            d = x[x['candidate'] == k]
            if len(d) and f'cos_v_{k}' in d:
                rows.append([NAME[k]] + [f'{d[d["ckpt"] == ck][f"cos_v_{k}"].mean():+.3f}' if d[d['ckpt'] == ck][f'cos_v_{k}'].notna().any() else 'NA'
                                         for ck in EPS])
        lines += ['## 5. First-order alignment of the candidate components with g_V (plain-SGD sign; cosine)', '',
                  md(['candidate component'] + [f'epoch {c[2:]}' for c in EPS], rows), '',
                  f'![Figure 5](../figures/fig5_real_adamw_counterfactual_updates.png)', '']
    lines += ['## 6. G5 detailed conflict analysis (existing logs; no new training)', '']
    if len(g5):
        gl = g5[(g5['scope'] == 'global')]
        has_meas = 'joint_norm_applied_over_natural' in gl and gl['joint_norm_applied_over_natural'].notna().any()
        def _a(arm, col):
            x = gl[(gl['arm'] == arm) & (gl['phase'] == 'all')]
            return float(x.iloc[0][col]) if len(x) and col in gl and x.iloc[0][col] == x.iloc[0][col] else np.nan

        def _a_ph(ph, col):
            x = gl[(gl['arm'] == 'G5') & (gl['phase'] == ph)]
            return float(x.iloc[0][col]) if len(x) and col in gl and x.iloc[0][col] == x.iloc[0][col] else np.nan

        def _pc(v, nd=1):
            return f'{100 * v:.{nd}f} %' if v == v else 'NA'

        ref_r, g5_r = _a('REF', 'removed_energy_ratio'), _a('G5', 'removed_energy_ratio')
        ref_f, g5_f = _a('REF', 'conflict_frequency'), _a('G5', 'conflict_frequency')
        ref_j, g5_jf, g5_jm = (_a('REF', 'joint_norm_change_formula_mean'), _a('G5', 'joint_norm_change_formula_mean'),
                               _a('G5', 'joint_norm_applied_over_natural'))
        gap = max(abs(_a_ph(ph, 'joint_norm_change_formula_mean') - _a_ph(ph, 'joint_norm_applied_over_natural'))
                  for ph in gl[gl['arm'] == 'G5']['phase'].unique()) if len(gl) else np.nan
        lines += [
            'c_t = cosine(g_s_t, g_u_t), C_t = max(0, -c_t); RemovedEnergyRatio = sum norm(g_u)^2 C^2 / sum norm(g_u)^2. '
            'Sampling: REF logged every 100 iterations, G5 every 25; neither is every step, so these are estimates '
            'on a sample. The joint-norm formula holds on conflict rows only (orthogonality after removal, '
            'otherwise unchanged). The G5 arm also logs what it applied (grad_norm_u_after, grad_norm_total_after), '
            'so its measured change checks the formula.', '',
            f'Reading (observed, sampled): conflict removal takes {_pc(ref_r, 2)} of the U-gradient energy in REF and '
            f'{_pc(g5_r, 2)} in the G5 arm and intervenes on {_pc(ref_f)} resp. {_pc(g5_f)} of the logged steps; the applied '
            f'U norm is at {_pc(_a("G5", "u_norm_applied_over_natural"), 2)} of the natural one on average. The joint gradient '
            f'norm does not become smaller: {_pc(ref_j, 2)} on average in REF by the formula, {_pc(g5_jf, 2)} by the formula '
            f'and {_pc(g5_jm, 2)} measured in the G5 arm (largest gap between the formula and the measurement over the '
            f'phases of the G5 arm: {_pc(gap, 2)}). On the conflict rows alone the joint norm rises by {_pc(_a("REF", "joint_norm_change_formula_on_conflict_rows"))}. '
            'Removing the component of g_u that opposes g_s also removes an opposing term from the joint norm; the norm '
            'would shrink only where norm(g_u) C is larger than 2 norm(g_s), which does not occur in these logs '
            f'(99th percentile of norm(g_u) / norm(g_s): REF {_a("REF", "u_s_norm_ratio_p99"):.2f}, G5 {_a("G5", "u_s_norm_ratio_p99"):.2f}; '
            f'largest C: REF {_a("REF", "conflict_severity_max_C"):.3f}, G5 {_a("G5", "conflict_severity_max_C"):.3f}). '
            'The raw joint gradient norm is therefore not a mechanism by which G5 could differ from REF; what changes is the '
            'direction (about 1 % of the U energy), which the one-step candidates C6-C8 of Experiment C probe.', '',
            'Correction note: a first version of this table applied the formula to every row and reported a mean '
            'joint-norm change of -7.7 %; that was an error of the analysis (non-conflict rows were compared with '
            'sqrt(norm(g_s)^2 + norm(g_u)^2) instead of their own joint norm). The table below is the corrected one; '
            'no training result is affected.', '']
        bl = g5[(g5['scope'] == 'block') & (g5['phase'] == 'all')]
        if len(bl):
            rb = bl[(bl['arm'] == 'REF')].sort_values('removed_energy_ratio', ascending=False)
            top = ', '.join(f'{r["block"]} ({r["removed_energy_ratio"]:.4f})' for r in rb.head(2).to_dict('records'))
            head_share = bl[(bl['arm'] == 'REF') & (bl['block'] == 'head')]['u_energy_share']
            lines += [md(['arm', 'block', 'conflict frequency', 'removed energy ratio', 'share of U energy', 'norm(g_u) / norm(g_s)'],
                         [[r['arm'], r['block'], f3(r["conflict_frequency"]), f4(r["removed_energy_ratio"]),
                           f3(r["u_energy_share"]), f3(r["u_to_s_norm_ratio"])] for r in bl.to_dict('records')]), '',
                      'Per block, a conflict is counted when the block-wise cosine is negative. For the G5 arm the block rows '
                      f'describe its natural (pre-removal) gradients. Largest removed-energy ratios in REF: {top}; the output '
                      f'head holds {_pc(float(head_share.iloc[0]), 1) if len(head_share) else "NA"} of the U-gradient energy.', '']
        if len(upd):
            lines += [md(['arm', 'phase', 'rows', 'AdamW update norm', 'rel. update norm', 'cos(update, g_s)', 'cos(update, g_u applied)', 'cos(update, total)'],
                         [[r['arm'], r['phase'], int(r['n_rows']), f'{r["update_norm_mean"]:.2f} +- {r["update_norm_std"]:.2f}',
                           f'{r["upd_rel_norm_mean"]:.5f}', f'{r["upd_cos_s_mean"]:+.3f}', f'{r["upd_cos_u_mean"]:+.3f}',
                           f'{r["upd_cos_total_mean"]:+.3f}'] for r in upd.to_dict('records')]), '',
                      f'![Auxiliary: G5 conflict](../figures/fig9_aux_g5_conflict.png)', '']
    hyp = E.get('hyp')
    if hyp is not None:
        h = hyp.set_index('hypothesis')
        for k in ('H2', 'H4'):
            rule = ('; the same verdict results from all four states' if h.loc[k, 'verdict'] == h.loc[k, 'verdict_all_states']
                    else f'; over all four states the verdict would be "{h.loc[k, "verdict_all_states"]}"')
            lines += [f'## {7 if k == "H2" else 8}. Reading: {k} ({h.loc[k, "verdict"]}{rule})', '', h.loc[k, 'direct_evidence'], '',
                      f'Counterevidence: {str(h.loc[k, "counterevidence"]).rstrip(".")}. Confounders: {h.loc[k, "confounders"]}.', '',
                      f'Remaining uncertainty: {h.loc[k, "remaining_uncertainty"]}.', '']
    return '\n'.join(lines)


def _vl_arms(E):
    """{arm: endpoint row} of the arms whose saved epoch-44 state has a measured validation loss."""
    a = _arms(E)
    return {k: r for k, r in a.items() if r.get('validation_loss') == r.get('validation_loss')}


def _val_loss_sentence(E, names):
    """One sentence with the validation loss of the named arms, or '' when none is measured."""
    v = _vl_arms(E)
    use = [k for k in names if k in v]
    if not use:
        return ''
    ref = E.get('D.ref_validation_loss', np.nan)
    parts = [f'{k} {v[k]["validation_loss"]:.5f} ({v[k]["validation_loss_delta_vs_ref"]:+.5f} against REF on the same '
             f'{int(v[k]["n_validation_cases"])} cases, median {v[k]["validation_loss_delta_vs_ref_median"]:+.5f}; '
             f'{int(v[k]["validation_loss_cases_lower_than_ref"])} case{"s" if int(v[k]["validation_loss_cases_lower_than_ref"]) != 1 else ""} below REF)'
            for k in use]
    return (' Validation cross-entropy of the EMA model at the endpoint, all voxels (measured afterwards on the saved '
            'epoch-44 states by the pass V; the training loop logged no validation loss'
            + (f'; REF {ref:.5f}' if ref == ref else '') + '): ' + '; '.join(parts) + '.')


def _val_loss_section(E):
    """Validation loss of the endpoint states: table and a data-driven reading."""
    from semi.experiments.sgdyna import drift as DR
    v = _vl_arms(E)
    head = ['## 2b. Validation loss at the endpoint', '',
            'The training loop validates Dice only, so no validation loss was logged during the branches. The pass V '
            're-ran the validation protocol of the loop (same validation cases, patch size, stride rule and softmax '
            'averaging) on the saved epoch-44 states after the branches ended and kept the averaged probabilities to '
            'add a cross-entropy. The column "Dice minus logged" is the protocol check against the value the loop '
            'logged. Evidence class: **observed on saved states, after training**. The validation ground truth is read '
            'by this evaluator only: no run saw these values, they selected nothing and tuned nothing.', '']
    if not v:
        return head + ['NA for every arm: the pass V has not measured an epoch-44 state yet.', '']
    ref = E.get('D.ref_validation_loss', np.nan)
    rows = []
    for k in sorted(v):
        r = v[k]
        rows.append([k, f5(r['validation_loss']), f5(r['validation_loss_delta_vs_ref']), f5(r['validation_loss_delta_vs_ref_median']),
                     f'{int(r["validation_loss_cases_lower_than_ref"])} / {int(r["validation_loss_cases_higher_than_ref"])}',
                     f5(r['validation_loss_fg_ema']), f5(r['validation_loss_student']), f'{r["validation_error_rate_ema"]:.5f}',
                     f4(r['validation_dice_remeasured_ema']), f'{r["validation_dice_minus_logged"]:+.1e}',
                     f'{r["validation_loss_sign_test_p"]:.2g}' if r['validation_loss_sign_test_p'] == r['validation_loss_sign_test_p'] else 'NA'])
    by_loss = sorted(v, key=lambda k: v[k]['validation_loss'])
    by_dice = sorted(v, key=lambda k: -v[k]['final_ema_dice'])
    heavy = [k for k in v if abs(v[k]['validation_loss_delta_vs_ref']) > 2 * abs(v[k]['validation_loss_delta_vs_ref_median'])]
    cases = DR.val_cases()
    r_ema = cases[(cases['arm'] == 'REF') & (cases['model'] == 'ema')] if len(cases) else pd.DataFrame()
    spread = (f'REF itself ranges from {r_ema["ce_all"].min():.4f} to {r_ema["ce_all"].max():.4f} over the cases: '
              f'the loss differs far more between cases than between arms' if len(r_ema) else '')
    read = (f"Reading: every measured arm is compared with REF's own continuation at epoch 44 (validation loss "
            f'{f5(ref)}) on the same cases. By validation loss the order is {" < ".join(by_loss)}; by EMA Dice it is '
            f'{" > ".join(by_dice)}' + (' (the same ranking).' if by_loss == by_dice else ' (not the same ranking).')
            + (' For ' + ', '.join(heavy) + ' the mean difference is more than twice the median in magnitude: a few '
               'cases carry most of it.' if heavy else '')
            + (' Sign counts against REF (cases above / below; two-sided sign test, the validation case is the unit '
               'and the training seed is not): '
               + ', '.join(f'{k} {int(v[k]["validation_loss_cases_higher_than_ref"])} / '
                           f'{int(v[k]["validation_loss_cases_lower_than_ref"])} (p = {v[k]["validation_loss_sign_test_p"]:.2g})'
                           for k in sorted(v)) + '.')
            + (' ' + spread + '.' if spread else '')
            + (' D0, the natural anchor, is not measured yet: until it is, the difference of the other arms to REF '
               'cannot be separated from run-to-run variation.' if 'D0' not in v else '')
            + ' Single seed per arm; a few cases carry most of each difference.')
    out = head + [md(['arm', 'val. CE (EMA, all voxels)', 'paired diff to REF (mean)', 'paired diff (median)',
                      'cases below / above REF', 'CE foreground (EMA)', 'CE student', 'voxel error rate (EMA)',
                      'Dice re-measured (EMA)', 'Dice minus logged', 'sign test p'], rows), '', read, '']
    pr = _val_pair_rows(E)
    if len(pr):
        rows = []
        for r in pr.to_dict('records'):
            rows.append([f"{r['arm_a']} - {r['arm_b']}", f5(r['d_ce_all_mean']), f5(r['d_ce_all_median']),
                         f'{int(r["n_cases_ce_higher"])} / {int(r["n_cases_ce_lower"])}', f'{r["sign_test_p_ce"]:.2g}',
                         pts(r['d_dice_mean']), pts(r['d_dice_median']),
                         f'{int(r["n_cases_dice_higher"])} / {int(r["n_cases_dice_lower"])}', f'{r["sign_test_p_dice"]:.2g}'])
        out += ['Paired between the branch states themselves, on the same validation cases (EMA model). The '
                'interpretation table of the task sheet (10.13) compares the branches with the natural anchor D0 and '
                'with each other, not only with REF. "Above / below" counts the cases on which the first arm has the '
                'larger quantity; the sign test is two-sided with the validation case as its unit (the training seed is '
                'not repeated: with 20 cases 16 / 4 gives p = 0.012 and 19 / 1 gives p = 4e-5). No correction for the '
                'number of pairs is applied; read the counts, not the p-values alone.', '',
                md(['pair', 'val. CE: mean diff', 'val. CE: median diff', 'CE: cases above / below', 'sign test p',
                    'Dice: mean diff (points)', 'Dice: median diff (points)', 'Dice: cases above / below', 'sign test p'],
                   rows), '', _val_pair_reading(pr), '']
    return out


def _val_pair_rows(E):
    """EMA rows of the paired differences between the epoch-44 states on the validation cases (pass V)."""
    p = E.get('D_val_pairs', pd.DataFrame())
    return p[p['model'] == 'ema'] if p is not None and len(p) else pd.DataFrame()


def _pair_sentence(E, a, b):
    """One sentence: the paired difference a minus b of the epoch-44 states on the same validation cases (pass V)."""
    p = E.get('D_val_pairs', pd.DataFrame())
    if p is None or not len(p):
        return ''
    x = p[(p['arm_a'] == a) & (p['arm_b'] == b) & (p['model'] == 'ema')]
    if not len(x):
        return ''
    r = x.iloc[0]
    return (f' Paired on the same {int(r["n_paired"])} validation cases, {a} minus {b} (EMA model): validation '
            f'cross-entropy {r["d_ce_all_mean"]:+.5f} (median {r["d_ce_all_median"]:+.5f}; {int(r["n_cases_ce_higher"])} '
            f'cases above, {int(r["n_cases_ce_lower"])} below; sign test p = {r["sign_test_p_ce"]:.2g}); Dice '
            f'{100 * r["d_dice_mean"]:+.2f} points (median {100 * r["d_dice_median"]:+.2f}; '
            f'{int(r["n_cases_dice_higher"])} cases above, {int(r["n_cases_dice_lower"])} below; '
            f'p = {r["sign_test_p_dice"]:.2g}).')


def _val_pair_reading(pr):
    """Data-driven reading of the paired differences between the branch states (EMA rows): a difference is
    called consistent when the sign test over the validation cases gives p < 0.05; loss and Dice are read
    separately and are never substituted for each other."""
    def _get(a, b):
        x = pr[(pr['arm_a'] == a) & (pr['arm_b'] == b)]
        return x.iloc[0] if len(x) else None

    def _one(r, metric):
        if metric == 'ce':
            hi, lo, p = int(r['n_cases_ce_higher']), int(r['n_cases_ce_lower']), r['sign_test_p_ce']
        else:
            hi, lo, p = int(r['n_cases_dice_higher']), int(r['n_cases_dice_lower']), r['sign_test_p_dice']
        if p == p and p < 0.05:
            return f"{'above' if hi > lo else 'below'} on {max(hi, lo)} of {hi + lo} cases (p = {p:.2g})"
        return f'no consistent sign ({hi} / {lo}, p = {p:.2g})'

    parts, dice_split, loss_split = [], [], []
    for a in ('D1', 'D2', 'D3'):
        r = _get(a, 'D0')
        if r is not None:
            parts.append(f"{a} against the natural anchor D0: validation CE {_one(r, 'ce')} (mean {r['d_ce_all_mean']:+.5f}), "
                         f"Dice {_one(r, 'dice')} ({100 * r['d_dice_mean']:+.2f} points)")
            if r['sign_test_p_dice'] == r['sign_test_p_dice'] and r['sign_test_p_dice'] < 0.05:
                dice_split.append(a)
            if r['sign_test_p_ce'] == r['sign_test_p_ce'] and r['sign_test_p_ce'] < 0.05:
                loss_split.append(a)
    between = []
    for a, b in (('D2', 'D1'), ('D3', 'D2'), ('D3', 'D1')):
        r = _get(a, b)
        if r is not None:
            between.append(f'{a} - {b}: validation CE {_one(r, "ce")} (mean {r["d_ce_all_mean"]:+.5f}), Dice {_one(r, "dice")}')
    r = _get('D0', 'REF')
    if r is not None:
        parts.append(f"D0 against REF (same algorithm from the fork state, another random stream): validation CE "
                     f"{_one(r, 'ce')} (mean {r['d_ce_all_mean']:+.5f}), Dice {_one(r, 'dice')}")
    text = 'Reading (observed on saved states; paired, validation case as the unit): ' + '; '.join(parts) + '.'
    if between:
        text += ' Between the branches: ' + '; '.join(between) + '.'
    if parts and not dice_split:
        text += (' No branch differs from the natural anchor D0 in Dice with a consistent sign over the cases: the '
                 'primary metric separates neither the mean-gradient arm nor a noise arm from natural training.')
    elif dice_split:
        text += f' Branches with a consistent Dice difference to D0: {", ".join(dice_split)}.'
    if parts and not loss_split:
        text += ' No branch differs from D0 in validation loss with a consistent sign either.'
    d32, d30 = _get('D3', 'D2'), _get('D3', 'D0')
    if d32 is not None and d30 is not None:

        def _consistent(r, metric):
            p = r['sign_test_p_ce'] if metric == 'ce' else r['sign_test_p_dice']
            return bool(p == p and p < 0.05)

        def _versus(metric, name):
            a32, a30 = _consistent(d32, metric), _consistent(d30, metric)
            if not a32 and not a30:
                return f'in {name} D3 differs from neither D2 nor D0 with a consistent sign'
            if a32 and not a30:
                return f'in {name} D3 differs from D2 with a consistent sign ({_one(d32, metric)}) but not from D0'
            if a30 and not a32:
                return f'in {name} D3 differs from D0 with a consistent sign ({_one(d30, metric)}) but not from D2'
            return f'in {name} D3 differs from both D2 ({_one(d32, metric)}) and D0 ({_one(d30, metric)}) with a consistent sign'

        any_d3 = any(_consistent(r, m) for r in (d32, d30) for m in ('ce', 'dice'))
        any_d0 = any(_consistent(d30, m) for m in ('ce', 'dice'))
        if any_d3:
            text += (' By the interpretation table of the task sheet (10.13) an improvement of D3 over D2 would support an '
                     'independent role of the covariance structure: ' + _versus('ce', 'validation loss') + '; '
                     + _versus('dice', 'Dice') + '.')
            if not any_d0:
                text += (' A difference to the isotropic-noise arm that does not extend to natural training is not '
                         'evidence for an independent role of the covariance structure.')
    text += ' Single seed per arm; validation loss and Dice are different quantities and are not ranked alike here.'
    return text


def drift_report(E):
    ep = E.get('d_endpoint', pd.DataFrame())
    cu = E.get('d_curves', pd.DataFrame())
    nz = E.get('noise', pd.DataFrame())
    hyp = E.get('hyp')
    lines = ['# Experiment D: drift and structured diffusion (D0-D3)', '', stamp(), '',
             '## 1. Design', '',
             'Four branches of the same full REF state at the end of epoch 34, 10 epochs = 5000 optimizer steps, '
             'K = 4 unlabelled batches per step, lambda_u = 1.0, native poly LR, seed 2026. D0 applies one uniformly '
             'drawn member of the group (natural FixMatch), D1 the group mean, D2 the mean plus block-isotropic noise '
             'of the natural per-block energy, D3 the mean plus structured covariance noise with the same first two '
             'conditional moments as D0 (identities, Test 3). The primary metric is the EMA Dice at the common '
             'endpoint epoch 44; REF is the own continuation of the fork state.', '',
             'Evidence class: **causal intervention on real training**; single seed per arm.', '',
             '## 2. Endpoint', '']
    if len(ep):
        rows = []
        for r in ep.to_dict('records'):
            rows.append([r['arm'], r['run_status'] + ('' if r['endpoint_reached'] == 1 else ' (endpoint not reached)'),
                         int(r['last_validated_epoch']) if r['last_validated_epoch'] == r['last_validated_epoch'] else 'NA',
                         f4(r['initial_ema_dice_first_branch_validation']), f4(r['final_ema_dice']), f4(r['ref_ema_dice_same_epoch']),
                         pts(r['delta_vs_ref_same_epoch']), pts(r['delta_vs_D0']), f4(r['best_ema_dice']),
                         f'{r["training_loss_mean_last_epoch"]:.4f}' if r['training_loss_mean_last_epoch'] == r['training_loss_mean_last_epoch'] else 'NA',
                         f5(r['validation_loss']) if r.get('validation_loss') == r.get('validation_loss') else 'NA (see 2b)'])
        lines += [md(['arm', 'status', 'last epoch', 'first branch EMA', 'EMA at endpoint', 'REF same epoch', 'delta REF (points)',
                      'delta D0 (points)', 'best EMA', 'train loss (last epoch)', 'val. CE at the endpoint (EMA)'], rows), '']
    lines += _val_loss_section(E)
    if len(cu):
        arms = [a for a in ('REF', 'D0', 'D1', 'D2', 'D3') if len(cu[cu['arm'] == a])]
        w = cu[(cu['epoch'] >= 34) & (cu['epoch'] <= 46)].pivot_table(index='epoch', columns='arm', values='ema_dice').reset_index()
        lines += [md(['epoch'] + arms, [[int(r['epoch'])] + [f4(r[a]) if a in w.columns and r[a] == r[a] else 'NA' for a in arms]
                                        for r in w.to_dict('records')]), '', f'![Figure 6](../figures/fig6_drift_and_diffusion_intervention.png)', '']
    if len(nz):
        n = nz[nz['epoch'] == 'all']
        has = lambda c: c in n and n[c].notna().any()  # noqa: E731
        g = lambda r, c, f='{:.3f}': (f.format(r[c]) if c in n and r[c] == r[c] else 'NA')  # noqa: E731
        rows = []
        for r in n.to_dict('records'):
            rows.append([r['arm'], f"{int(r['n_steps'])} (every {g(r, 'log_step_iters', '{:.0f}')})", g(r, 'coherence_u'),
                         g(r, 'cos_pair_mean'), g(r, 'realized_over_target'), g(r, 'per_step_ratio_mean'),
                         g(r, 'per_step_ratio_p10'), g(r, 'per_step_ratio_median'), g(r, 'per_step_ratio_p90'),
                         g(r, 'natural_dev_over_target_step_mean'), g(r, 'cos_anchor_gbar'), g(r, 'norm_gbar', '{:.5f}'),
                         g(r, 'norm_anchor', '{:.5f}'), g(r, 'applied_u_norm_mean', '{:.5f}'), g(r, 'applied_u_norm_cv'),
                         g(r, 'grad_norm_l', '{:.5f}')])
        lines += ['## 3. Noise matching and what the optimizer received (all logged steps so far)', '',
                  md(['arm', 'logged steps', 'group coherence', 'mean pairwise cos', 'energy: ratio of sums', 'energy: per-step mean',
                      'per-step p10', 'per-step median', 'per-step p90', 'natural anchor: per-step mean', 'cos(anchor, g_bar)',
                      'norm(g_bar)', 'norm(anchor)', 'applied norm(U)', 'CV applied norm(U)', 'norm(g_s)'], rows), '']

        def _row(arm):
            x = n[n['arm'] == arm]
            return x.iloc[0] if len(x) else None

        def _rr(arm, col, nd=2):
            r = _row(arm)
            return f'{r[col]:.{nd}f}' if r is not None and r[col] == r[col] else 'NA'
        lines += [
            'How to read the energy columns: "ratio of sums" divides the summed energy of the applied noise by the '
            'summed target; "per-step" columns are the distribution of the single-step ratio. D1 applies the group mean '
            'without noise (ratio 0 by construction). The target is the natural within-group energy of the same K = 4 '
            'batches; the "natural anchor" column is the same ratio for one real member of the group (what D0 applies; '
            'in D1-D3 it is logged, not applied), so it is the reference the two noise arms are matched to.', '',
            f'Reading (observed on the logs): the per-step mean ratio of the applied noise energy to its target is close to 1 '
            f'in every noise arm (the arms are matched in expectation by construction) and also for the natural anchor: '
            f'natural anchor {_rr("D0", "per_step_ratio_mean")} ({int(_row("D0")["n_steps"]) if _row("D0") is not None else "NA"} logged steps, '
            f'a noisy estimate), D2 {_rr("D2", "per_step_ratio_mean")}, D3 {_rr("D3", "per_step_ratio_mean")}. The two noise arms differ in the per-step distribution: block-isotropic '
            f'noise has almost the target energy at every step (D2 p10-p90 {_rr("D2", "per_step_ratio_p10")}-{_rr("D2", "per_step_ratio_p90")}), '
            f'structured noise is heavy-tailed like the natural anchor (D3 p10-p90 {_rr("D3", "per_step_ratio_p10")}-{_rr("D3", "per_step_ratio_p90")}, '
            f'median {_rr("D3", "per_step_ratio_median")}; natural anchor {_rr("D0", "per_step_ratio_p10")}-{_rr("D0", "per_step_ratio_p90")}, '
            f'median {_rr("D0", "per_step_ratio_median")}), because it lives in the low-dimensional span of the four real '
            'gradients. The ratio of sums is dominated by the few groups with the largest energy and is therefore unstable '
            f'where few steps are logged (D0: {_rr("D0", "realized_over_target")} from {int(_row("D0")["n_steps"]) if _row("D0") is not None else "NA"} steps; '
            f'D2 {_rr("D2", "realized_over_target")}, D3 {_rr("D3", "realized_over_target")}).', '',
                  'Block level (ratio of sums) and per-epoch rows are in `19_Noise_Matching`. Clipping frequency: 0 for '
                  'every arm (the loop applies no gradient clipping). Teacher-student agreement per epoch is in the '
                  'same sheet (u_epoch_diagnostics). Conditional-mean matching of D1 / D2 / D3 is an identity: all '
                  'three apply E[g | group] plus zero-mean noise; the table shows the natural anchor deviating from '
                  'the group mean (cos(anchor, g_bar)).', '']
    hyp = E.get('hyp')
    if hyp is not None:
        h = hyp.set_index('hypothesis')
        lines += ['## 4. Reading', '',
                  f'**H5 ({h.loc["H5", "verdict"]}).** {h.loc["H5", "direct_evidence"]}', '',
                  f'Counterevidence: {h.loc["H5", "counterevidence"]}.', '',
                  f'Reference scale: same-seed reruns of the U-gain study differ by a median of {100 * FLUCT_MEDIAN:.2f} '
                  f'and at most {100 * FLUCT_MAX:.2f} Dice points (empirical fluctuation reference, not a test). Arm '
                  'differences inside that range do not separate a mean-gradient effect, a generic noise effect and a '
                  'structured-covariance effect.', '']
    return '\n'.join(lines)


def _endpoint_spread(E):
    """'; the endpoint EMA Dice of the branches lies within ... of each other' from the endpoint table, or ''."""
    v = {a: E.get(f'D.final_ema_dice.{a}', np.nan) for a in ('D0', 'D1', 'D2', 'D3')}
    v = {a: x for a, x in v.items() if x == x}
    if len(v) < 2:
        return ''
    spread = 100 * (max(v.values()) - min(v.values()))
    if spread <= 100 * FLUCT_MAX:
        return (f'; their endpoint EMA Dice lies within {spread:.2f} points of each other, inside the largest same-seed '
                'rerun difference of the reference runs (drift report)')
    return f'; their endpoint EMA Dice spans {spread:.2f} points (drift report)'


def _temporal_reading(E, t, x):
    """Data-driven reading of the temporal quantities of the saved states (pass T, task sheet 13.5):
    observed on saved states only; none of it enters a verdict rule."""
    d = t[t['level'] == 'displacement']
    g = t[t['level'] == 'gradient_autocorrelation_unlabeled']
    out = []
    if len(d) and d['lagged_update_cosine'].notna().any():
        lag = {str(a): float(h['lagged_update_cosine'].mean()) for a, h in d[d['lagged_update_cosine'].notna()].groupby('arm')}
        hi, lo = max(lag, key=lag.get), min(lag, key=lag.get)
        out.append('(1) Lagged update cosine, cosine of two consecutive saved displacements of the same arm (2000-3000 '
                   'optimizer steps apart): ' + ', '.join(f'{a} {v:+.3f}' for a, v in lag.items())
                   + (f'. It is at or below 0 for every arm (most aligned {hi} {lag[hi]:+.3f}, least {lo} {lag[lo]:+.3f}): '
                      if max(lag.values()) <= 0 else
                      f'. Range {lag[lo]:+.3f} ({lo}) to {lag[hi]:+.3f} ({hi}): ')
                   + 'at this resolution consecutive displacements do not point the same way.')
    if len(d) and d['param_displacement_norm'].notna().any():
        per = (d.assign(per_step=d['param_displacement_norm'] / d['optimizer_steps']).groupby('arm')['per_step'].mean())
        big = str(per.idxmax())
        ed = {str(a): E.get(f'D.final_ema_dice.{a}', np.nan) for a in per.index}
        out.append('(2) Parameter displacement per optimizer step (mean over the saved intervals): '
                   + ', '.join(f'{a} {v:.2f}' for a, v in per.items())
                   + f'. {big} moves farthest, {per[big] / per.median():.1f} times the median arm; the endpoint EMA Dice '
                   'of the arms is ' + ', '.join(f'{a} {v:.4f}' for a, v in ed.items() if v == v)
                   + ' (a longer path in parameter space does not go with a higher Dice).')
    if len(g):
        parts = []
        for gap in sorted(g['optimizer_steps'].unique()):
            h = g[g['optimizer_steps'] == gap].groupby('arm')['mean_batch_cosine'].mean()
            parts.append(f'{int(gap)} optimizer steps apart: ' + ', '.join(f'{a} {v:+.3f}' for a, v in h.items()))
        out.append('(3) Gradient autocorrelation of the unlabelled loss between saved states (the same 8 fixed unlabelled '
                   'batches at every state; mean cosine over the batches): ' + '; '.join(parts) + '. '
                   'The cosine is far below 1 at every distance: the gradient of the same fixed unlabelled batch is not '
                   'a persistent direction between saved states.')
    if len(x):
        last = x[x['epoch_to'] == x['epoch_to'].max()]
        r = last[last['arm_b'] == 'REF']
        if len(r):
            out.append(f'(4) Cross-arm, epochs {int(last["epoch_from"].iloc[0])} -> {int(last["epoch_to"].iloc[0])}: the '
                       'parameter displacement of each branch against the displacement of REF over the same epochs: '
                       + ', '.join(f"{a} {v:+.3f}" for a, v in zip(r['arm_a'], r['param_displacement_cosine']))
                       + '; in function space: '
                       + ', '.join(f"{a} {v:+.3f}" for a, v in zip(r['arm_a'], r['function_displacement_cosine']))
                       + '. From one fork state the arms move along almost orthogonal directions within ten epochs'
                       + _endpoint_spread(E) + '.')
        bb = x[x['arm_b'] != 'REF']
        if len(bb):
            first = bb[bb['epoch_from'] == bb['epoch_from'].min()]['param_displacement_cosine'].mean()
            second = bb[bb['epoch_from'] == bb['epoch_from'].max()]['param_displacement_cosine'].mean()
            out.append(f'Between the branches themselves the mean cross-arm cosine of the parameter displacement is '
                       f'{first:+.3f} over epochs {int(bb["epoch_from"].min())} -> {int(bb[bb["epoch_from"] == bb["epoch_from"].min()]["epoch_to"].iloc[0])} and '
                       f'{second:+.3f} over epochs {int(bb["epoch_from"].max())} -> {int(bb["epoch_to"].max())}.')
    if not out:
        return ''
    return ('Reading (observed on saved states; one seed; coarse): ' + ' '.join(out) + ' These numbers describe how the '
            'saved states differ. They do not show that an arm escaped a local minimum or reached a different function.')


def _curv_reading(g):
    """What the curvature table of Experiment G says, with its numbers (means over the groups)."""
    def _cv(dname, col='curvature_s'):
        x = g[g['direction'] == dname][col] if col in g else pd.Series(dtype=float)
        x = x[np.isfinite(x)]
        return float(x.mean()) if len(x) else np.nan
    cs, cp, cr = _cv('g_s'), _cv('u_perp'), _cv('random')
    cu, cpar = _cv('g_u'), _cv('u_parallel')
    if cp != cp or cs != cs:
        return ''
    ratio = cp / cr if cr and cr > 0 and cp == cp else np.nan
    if ratio != ratio:
        comp = 'no ratio to the random direction is given because the random curvature is not positive'
    elif ratio < 1.5:
        comp = (f'the same as along a block-matched random direction of equal length ({cr:.5f}; ratio {ratio:.2f}): the '
                'labelled training loss does not constrain this direction more than a random one')
    else:
        comp = (f'{ratio:.1f} times the curvature along a block-matched random direction of equal length ({cr:.5f}): '
                'constrained to some degree, far less than the supervised direction')
    rv_p, rv_m, rr_p, rr_m = (_cv('u_perp', 'validation_risk_change_plus'), _cv('u_perp', 'validation_risk_change_minus'),
                              _cv('random', 'validation_risk_change_plus'), _cv('random', 'validation_risk_change_minus'))
    func = ''
    den = max(abs(rr_p), abs(rr_m))
    vals = (rv_p, rv_m, rr_p, rr_m)
    if all(v == v for v in vals) and den > 0:
        func = (f' At the scale of a whole step (norm eps, the natural AdamW update), a displacement along '
                f'P_perp(g_u) changes the validation CE by {rv_p:+.2f} (plus) and {rv_m:+.2f} (minus), a random '
                f'displacement of the same length by {rr_p:+.2f} and {rr_m:+.2f} (means over the groups; the spread '
                f'over the groups is larger than these means for the complementary direction): at this scale the '
                f'complementary direction moves the prediction function {max(abs(rv_p), abs(rv_m)) / den:.0f} times as '
                'much as a random one (absolute change; the signs are those of the table).')
    util = ', '.join(f'{n} {_cv(d, "adamw_marginal_utility_ce"):+.5f}' for n, d in
                     (('natural U g_u', 'g_u'), ('P_s(g_u)', 'u_parallel'), ('P_perp(g_u)', 'u_perp'), ('random', 'random'))
                     if _cv(d, 'adamw_marginal_utility_ce') == _cv(d, 'adamw_marginal_utility_ce'))
    return (f'Reading (local mechanistic evidence): the local supervised curvature (central difference at step eps/100 on '
            f'a float64 copy, mean over the groups) is {cs:.5f} along the supervised gradient g_s, {cu:.5f} along the '
            f'natural unlabelled gradient g_u, {cpar:.5f} along its part inside the supervised subspace P_s(g_u) and '
            f'{cp:.5f} along the complementary part P_perp(g_u), against {cr:.5f} along a random direction; that is '
            f'{cs / cp:.0f} times less than along g_s and ' + comp + '.' + func +
            f' One real AdamW step g_s + v against the step g_s (validation CE): {util if util else "NA"}.'
            ' A low curvature says that the labelled training loss changes little along a direction; it does not show an '
            'escape from a local minimum, because nothing here measures a barrier or the loss landscape, and a random '
            'direction has a low curvature too. The spread over the four groups is large for g_u and its parts.')


def function_text(fs):
    """Reading of the functional-diversity table (observed, local)."""
    parts = []
    for ck in EPS:
        d = fs[fs['ckpt'] == ck]
        if not len(d) or 'functional_effective_rank' not in d:
            continue

        def m(col):
            x = d[col][np.isfinite(d[col])]
            return float(x.mean()) if len(x) else np.nan
        n_cand = d['n_candidates'].iloc[0] if 'n_candidates' in d else np.nan
        parts.append(f'{ck[2:]}: effective rank of the {int(n_cand) if n_cand == n_cand else "NA"} candidate effects '
                     f'{m("functional_effective_rank"):.2f}, mean pairwise cosine {m("functional_pairwise_cos_mean"):.2f}, '
                     f'cosine of the U effect with the supervised step effect {m("cos_supervised_vs_natural_u_function"):+.3f}, '
                     f'novelty of the U effect outside the 8 supervised steps {m("functional_novelty_vs_supervised_steps"):.2f}')
    if not parts:
        return ''
    last = (' At the final state every functional change is about 10^4 times smaller (the poly LR is 8e-6), so its '
            'cosines and ranks describe a numerically different regime and are not compared with the other states.'
            if any(c.startswith('74') for c in parts) else '')
    return ('Reading (observed, local): ' + '; '.join(parts) + '.' + last + ' The candidate effects on the function are strongly '
            'aligned with each other (all of them share the AdamW preconditioning of the same saved moments), the effect '
            'of the unlabelled batch is nearly orthogonal to the effect of the supervised step, and most of it lies '
            'outside what the supervised steps of the other groups do to the function. This is a geometric statement about '
            'one step, not a statement about accuracy (Experiment C) and not a statement about training.')


def _capability_table(E):
    """Experiment C rows (real AdamW steps) with the reference step of each candidate and its net
    corrected voxels minus those of the reference step."""
    c = E.get('C', pd.DataFrame())
    if not len(c):
        return pd.DataFrame()
    x = c[c['variant'].isin(('adamw', 'counterfactual'))].copy()
    ref = pd.concat([x[x['candidate'] == 'C0'][['ckpt', 'group', 'net_correction']].assign(ref='C0'),
                     x[x['candidate'] == 'X0'][['ckpt', 'group', 'net_correction']].assign(ref='X0')])
    rk = ref.set_index(['ckpt', 'ref', 'group'])['net_correction']
    x['ref_step'] = np.where(x['candidate'].astype(str).str.startswith('X'), 'X0', 'C0')
    x['net_vs_ref_step'] = [r['net_correction'] - rk.get((r['ckpt'], r['ref_step'], r['group']), np.nan)
                            for r in x.to_dict('records')]
    return x


def capability_text(x, show, E):
    """Reading of the per-state capability table (observed, local), informative states only."""
    from semi.experiments.sgdyna.hypotheses import informative
    out = []
    for ck in informative(E):
        d = x[(x['ckpt'] == ck) & x['candidate'].isin([k for k in show if k not in ('C0',)])]
        if not len(d):
            continue
        g = d.groupby('candidate')[['net_vs_ref_step', 'utility_hard_cases', 'marginal_utility_ce']].mean()
        best = g['net_vs_ref_step'].idxmax()
        worst = g['net_vs_ref_step'].idxmin()
        hard = d.groupby('candidate')['utility_hard_cases'].mean()
        out.append(
            f'{ck[2:]}: the largest net gain of corrected voxels against the reference step has {NAME.get(best, best)} '
            f'({g.loc[best, "net_vs_ref_step"]:+.0f} voxels per group on average), the smallest {NAME.get(worst, worst)} '
            f'({g.loc[worst, "net_vs_ref_step"]:+.0f}); the utility on the hardest quarter of the cases is negative for '
            f'{int((hard < 0).sum())} of {len(hard)} candidates (largest {hard.max():+.5f}).')
    if not out:
        return ''
    return ('Reading (observed, local; one step): ' + ' '.join(out) + ' One AdamW step moves many validation voxels in '
            'both directions; the net balance of a single step is small against those flows and varies strongly between '
            'the groups, so these counts are not a performance statement. The final state is not read: its step is about '
            '10^4 times smaller and moves a few voxels only.')


def function_report(E):
    f = E.get('F', pd.DataFrame())
    g = E.get('G', pd.DataFrame())
    t = E.get('T', pd.DataFrame())
    T_cross = E.get('T_cross', pd.DataFrame())
    from semi.experiments.sgdyna import tables as T
    org = T._many(r'C_organ_ep\d+\.csv')
    c = E.get('C', pd.DataFrame())
    hyp = E.get('hyp')
    lines = ['# Function-space evolution (Experiment F), local curvature (G) and temporal coherence', '', stamp(), '',
             '## 1. Question and design', '',
             'Does parameter-space gradient diversity change the prediction function? For every AdamW virtual step of '
             'Experiment C: centered logits (logits minus their class mean) on fixed sampled validation voxels '
             '(2048 per crop, half foreground), true-class margin z_GT - max(z_non-GT), correction and regression of '
             'initially wrong / correct voxels (fixed at the common start), per organ, per case and for the hardest '
             'quarter of the cases. The raw-gradient direction is evaluated separately (theta - s g / ||g|| with the '
             'length of the AdamW step) and never mixed with the AdamW-induced change.', '',
             'Evidence class: **local** (one step).', '']
    if len(f):
        fs = f[f['variant'] == 'function_space']
        rows = [[ck, ms(fs, fs['ckpt'] == ck, 'functional_effective_rank', 2), ms(fs, fs['ckpt'] == ck, 'functional_pairwise_cos_mean'),
                 ms(fs, fs['ckpt'] == ck, 'functional_update_norm_supervised', 4), ms(fs, fs['ckpt'] == ck, 'functional_update_norm_natural_u', 4),
                 ms(fs, fs['ckpt'] == ck, 'cos_supervised_vs_natural_u_function'), ms(fs, fs['ckpt'] == ck, 'functional_novelty_vs_supervised_steps')]
                for ck in EPS if len(fs[fs['ckpt'] == ck])]
        lines += ['## 2. Functional diversity of the candidates', '',
                  md(['state', 'functional effective rank', 'functional pairwise cos', '||dF(g_s step)||', '||dF(U effect)||',
                      'cos(dF g_s, dF U)', 'functional novelty vs supervised steps'], rows), '']
        gr = f[f['variant'] == 'raw_gradient']
        if len(gr):
            lines += [md(['state', 'candidate', 'raw-gradient ||dF||', 'AdamW ||dF||', 'cos(raw, AdamW)'],
                         [[ck[2:], k, ms(gr, (gr['ckpt'] == ck) & (gr['candidate'] == k), 'raw_gradient_functional_norm', 1),
                           ms(gr, (gr['ckpt'] == ck) & (gr['candidate'] == k), 'adamw_functional_norm', 1),
                           ms(gr, (gr['ckpt'] == ck) & (gr['candidate'] == k), 'cos_raw_vs_adamw_function')]
                          for ck in EPS for k in ('C1', 'C2', 'C3', 'C4', 'C5') if len(gr[(gr['ckpt'] == ck) & (gr['candidate'] == k)])]), '',
                      'Mean +- s.d. over the 8 groups. The raw-gradient direction (theta - s g / ||g||, s = length of the '
                      'AdamW step) and the AdamW-induced functional change are reported separately; their cosine says how '
                      'far the optimizer turns the gradient in function space.', '',
                      function_text(fs), '']
    if len(c):
        x = _capability_table(E)
        show = ('C0', 'C1', 'C2', 'C3', 'C4', 'C5', 'S2', 'X_full', 'X_masked_gt', 'X_masked_pl')
        rows = []
        for ck in EPS:
            for k in show:
                d = x[(x['ckpt'] == ck) & (x['candidate'] == k)] if len(x) else x.iloc[0:0]
                if len(d):
                    rows.append([ck[2:], NAME[k], ms(d, d['candidate'] == k, 'net_correction', 0),
                                 ms(d, d['candidate'] == k, 'net_vs_ref_step', 0), ms(d, d['candidate'] == k, 'correction_rate', 4),
                                 ms(d, d['candidate'] == k, 'regression_rate', 4), ms(d, d['candidate'] == k, 'utility_hard_cases', 5),
                                 ms(d, d['candidate'] == k, 'utility_other_cases', 5), ms(d, d['candidate'] == k, 'marginal_utility_ce', 5)])
        lines += ['## 3. Capability change after one real step (per state; mean +- s.d. over the 8 groups)', '',
                  md(['state', 'candidate', 'net corrected voxels', 'net minus its reference step', 'correction rate',
                      'regression rate', 'utility hardest cases', 'utility other cases', 'marginal utility (CE)'], rows), '',
                  '"Net corrected voxels" = initially wrong voxels that become correct minus initially correct voxels that '
                  'become wrong on the fixed validation crops (2048 sampled voxels per crop), counted against the common '
                  'start. The reference step is C0 (the supervised step of the group) for the C / S candidates and X0 for '
                  'the counterfactual candidates. "Hardest cases" = the quarter of the validation cases with the lowest '
                  'true-class margin at the start; their utility is the CE change on them (positive = better).', '',
                  capability_text(x, show, E), '',
                  f'![Figure 8](../figures/fig8_function_space_expansion.png)', '']
        if len(org):
            o = org[(org['candidate'] == 'C1') & (org['variant'] == 'adamw')].groupby('organ')[
                ['corrected', 'regressed', 'net_correction', 'margin_change', 'dice_change']].mean().reset_index()
            lines += ['Natural step C1 by organ (all states):', '',
                      md(['organ', 'corrected', 'regressed', 'net', 'margin change', 'hard-Dice change'],
                         [[r['organ'], f'{r["corrected"]:.0f}', f'{r["regressed"]:.0f}', f'{r["net_correction"]:.0f}',
                           f'{r["margin_change"]:+.5f}', f'{r["dice_change"]:+.5f}'] for r in o.to_dict('records')]), '']
    lines += ['## 4. Local curvature of the supervised loss (Experiment G, epoch 34)', '']
    if len(g):
        rows = []
        for r in g.drop_duplicates('direction').to_dict('records'):
            m = g['direction'] == r['direction']

            def f4m(col, m=m):
                return ms(g, m, col, 5)

            def f5m(col, m=m):
                return ms(g, m, col, 5)
            rows.append([r['direction'], f4m('curvature_s'), f4m('curvature_step_scale'),
                         ms(g, m, 'curvature_ratio_vs_random', 2), f5m('first_order_supervised'), f5m('linear_regime_residual'),
                         f5m('supervised_loss_change_plus_local'), f5m('supervised_loss_change_plus'),
                         f5m('validation_risk_change_plus_local'), f5m('validation_risk_change_plus'),
                         f5m('validation_risk_change_minus'), f5m('adamw_marginal_utility_ce')])
        lines += [md(['direction', 'local curvature (step eps/100)', 'curvature over one step (eps)', 'local curvature / random (per group)',
                      'first-order term <g_s, v>', 'central slope minus first order', 'dL_s(+local)', 'dL_s(+eps)',
                      'dR_V(+local)', 'dR_V(+eps)', 'dR_V(-eps)', 'AdamW marginal utility of g_s + v'], rows), '',
                  'Mean +- s.d. over the groups. Every direction is normalised to unit length before it is used, so the '
                  'curvature columns compare directions of equal length. "Local" is a central difference at step eps/100 on a '
                  'float64 copy of the student with the dropout realisations of the gradient; "one real step" uses eps, the '
                  'norm of the natural AdamW update at this state. R_V is the validation CE (diagnostic only). The last column '
                  'is the real AdamW step g_s + v against the step g_s.', '',
                  f'![Auxiliary: local curvature](../figures/fig10_aux_local_curvature.png)', '',
                  _curv_reading(g), '']
    else:
        lines += ['**NA: Experiment G has not produced results yet.**', '']
    lines += ['## 5. Temporal coherence', '']
    if len(t):
        d = t[t['level'] == 'displacement']
        lines += [md(['arm', 'epochs', 'steps', '||dtheta||', '||dtheta|| / ||theta||', 'lagged update cosine', '||dF||', 'lagged function cosine', 'CE from -> to'],
                     [[r['arm'], f'{int(r["epoch_from"])}->{int(r["epoch_to"])}', int(r['optimizer_steps']), f'{r["param_displacement_norm"]:.4f}',
                       f'{r["param_displacement_rel_norm"]:.5f}', f'{r["lagged_update_cosine"]:+.3f}' if r['lagged_update_cosine'] == r['lagged_update_cosine'] else 'NA',
                       f'{r["function_displacement_norm"]:.3f}', f'{r["function_displacement_cosine_with_previous"]:+.3f}'
                       if r['function_displacement_cosine_with_previous'] == r['function_displacement_cosine_with_previous'] else 'NA',
                       f'{r["risk_ce_from"]:.4f}->{r["risk_ce_to"]:.4f}'] for r in d.to_dict('records')]), '']
        ga = t[t['level'].str.startswith('gradient_autocorrelation')]
        if len(ga):
            lines += [md(['quantity', 'arm', 'epochs', 'mean batch cosine', 'cosine of batch means', 'centred batch cosine'],
                         [[r['level'].replace('gradient_autocorrelation_', ''), r['arm'], f'{int(r["epoch_from"])}->{int(r["epoch_to"])}',
                           f'{r["mean_batch_cosine"]:+.3f}', f'{r["mean_gradient_cosine"]:+.3f}', f'{r["centered_batch_cosine"]:+.3f}']
                          for r in ga.to_dict('records')]), '']
        if len(T_cross):
            lines += [md(['arm a', 'arm b', 'epochs', 'cos(dtheta_a, dtheta_b)', 'cos(dF_a, dF_b)', '||theta_a - theta_b||'],
                         [[r['arm_a'], r['arm_b'], f'{int(r["epoch_from"])}->{int(r["epoch_to"])}', f'{r["param_displacement_cosine"]:+.3f}',
                           f'{r["function_displacement_cosine"]:+.3f}', f'{r["param_distance_norm"]:.4f}'] for r in T_cross.to_dict('records')]), '']
        lines += [_temporal_reading(E, t, T_cross), '',
                  'Complete per-step gradient histories were not saved and are not reconstructed: these quantities are '
                  'coarse (consecutive saved states are 2500 optimizer steps apart; REF has its own 34 / 40 / 44 states).', '']
    else:
        lines += ['**NA: waits for the epoch-44 checkpoints of D0-D3 (Experiment 13.5).**', '']
    hyp = E.get('hyp')
    if hyp is not None:
        h = hyp.set_index('hypothesis')
        lines += ['## 6. Reading', '', f'**H6 ({h.loc["H6", "verdict"]}).** {h.loc["H6", "direct_evidence"]}', '',
                  f'Counterevidence: {h.loc["H6", "counterevidence"]}.', '',
                  'Capability part of H6 (one real step, informative states): ' + capability_text(
                      _capability_table(E), ('C1', 'C3', 'C4', 'S2', 'X_full', 'X_masked_gt', 'X_masked_pl'), E)
                  + f' Remaining uncertainty: {h.loc["H6", "remaining_uncertainty"]}.', '']
    return '\n'.join(lines)


def _running_entries(E, recs):
    """'name (last validated epoch n)' of every training that is running now, or a plain statement that none is."""
    out = [f'{r["arm"]} (last validated epoch {int(r["last_validated_epoch"])})' for r in E.get('d_endpoint', pd.DataFrame()).to_dict('records')
           if r['run_status'] == 'RUNNING' and r['last_validated_epoch'] == r['last_validated_epoch']]
    tr = E.get('training', pd.DataFrame()).to_dict('records')
    for e in recs:
        if e.get('family') == 'u_gain' and e.get('status') == 'RUNNING':
            ep = next((r['end_epoch'] for r in tr if r.get('experiment_id') == 'U-gain:' + str(e['exp'])), np.nan)
            out.append(f'U-gain:{e["exp"]} (' + (f'last validated epoch {int(ep)}' if ep == ep else 'no validation yet') + ')')
    return ', '.join(out) + '.' if out else 'none; every training of the reorganized queue has finished.'


def final_report(E, tables):
    hyp = E.get('hyp')
    h = hyp.set_index('hypothesis') if hyp is not None else None
    a = E.get('A', pd.DataFrame())
    tr = E.get('training', pd.DataFrame())
    reg = tables.get('03_Experiment_Registry', pd.DataFrame())
    lines = ['# SGDyna final research report', '', stamp(), '',
             'Primary metric everywhere: final-epoch EMA Dice of real training. Offline diagnostics are one-step, '
             'fixed-state measurements and are labelled as such. Every result carries one of the classes: observed '
             '(runs / logs), mathematical identity (checked numerically), local mechanistic evidence (offline), causal '
             'intervention result (training), possible explanation, unverified hypothesis.', '',
             '## 1. Status of the experiments', '']
    if len(reg):
        from semi.experiments.sgdyna.reports_a import status_class_rows
        cls = status_class_rows(reg)
        failed = next((r[2] for r in cls if r[0] == 'Failed'), 0)
        paused = next((r[2] for r in cls if r[0].startswith('Paused')), 0)
        cond = next((r[2] for r in cls if r[0] == 'Conditionally retained'), 0)
        _recs = reg.to_dict('records')
        running_in_scope = [str(e['exp']) for e in _recs if e.get('base_status') == 'PAUSED_BY_RESEARCH_SCOPE'
                            and e.get('status') == 'RUNNING']
        # a training of that scope that was already running at the reorganization and has finished since (never stopped)
        finished_in_scope = [str(e['exp']) for e in _recs if e.get('base_status') == 'PAUSED_BY_RESEARCH_SCOPE'
                             and e.get('status') == 'COMPLETED']
        in_scope = ([f'{", ".join(running_in_scope)}, which keeps running inside that scope'] if running_in_scope else []
                    + [f'{", ".join(finished_in_scope)}, which was already running at the reorganization and has finished '
                       'since (it was not stopped)'] if finished_in_scope else [])
        scope_n = sum(e.get('base_status') == 'PAUSED_BY_RESEARCH_SCOPE' for e in _recs)
        from semi.experiments.sgdyna import registry as _R
        lines += [md(['class', 'status in the registry', 'n'], cls), '',
                  f'Failed experiments: {failed}. Paused: {paused} entries with the status PAUSED_BY_RESEARCH_SCOPE; they are '
                  'paused by research scope and recorded with their pause reason and resume condition, not as failed '
                  f'({paused} paused entries' + (f' plus {" and ".join(in_scope)}' if in_scope else '') +
                  f' = the {scope_n} of the 62 the task sheet paused; the other eight, the five remaining routing arms and '
                  f'the three small-pool arms, were restored by the research lead on {_R.REACTIVATED_AT} and queued after '
                  f'the four retained arms). Conditionally retained: {cond} entr'
                  + ('y' if cond == 1 else 'ies')
                  + (' ' if cond else ' (none at this moment; '
                     + ', '.join(f"{e.get('exp')} is {e.get('status')}" for e in _recs if e.get('id') in (
                         'ug:FLARE10:s1026:gt_teacher', 'ug:FLARE10:s1026:gt_oracle')) + '). ')
                  + ('They were' if cond else 'The two hidden-GT arms were')
                  + ' kept after their provenance was verified as category B in the registry: an '
                  'independent extra pool of 10 cases, not part of the 2000-volume unlabelled pool and with no overlap with '
                  'validation; results on them cannot stand for the real unlabelled pool.', '',
                  'By family and status:', '',
                  md(['family', 'status', 'n'], reg.groupby(['family', 'status']).size().reset_index(name='n').values.tolist()), '',
                  'Paused entries are paused by research scope, not failed. Running entries: ' + _running_entries(E, _recs), '']
    tr = E.get('training', pd.DataFrame())
    ep = E.get('d_endpoint', pd.DataFrame())
    if len(tr):
        eid = tr['experiment_id'].astype(str)
        main = tr[eid.str.startswith('V2:')]
        rows = [[r['experiment_id'], r['run_status'], int(r['end_epoch']) if r['end_epoch'] == r['end_epoch'] else 'NA',
                 f4(r['final_ema_dice']), f4(r['best_ema_dice']), pts(r['delta_dice']) if r['delta_dice'] == r['delta_dice'] else 'NA']
                for r in main.to_dict('records')]
        lines += ['## 2. Formal trainings in this report', '',
                  'Reference arms of the U-gain mechanism study (75 epochs, seed 2026). Delta = final EMA Dice of the arm '
                  'minus REF at the SAME epoch: for the 75-epoch arms REF at epoch 74, for the short T arms (20 / 44 '
                  'epochs, forks of REF) REF at their last epoch. Arms are never compared at different epochs.', '',
                  md(['experiment', 'status', 'end epoch', 'final EMA Dice', 'best EMA Dice', 'delta vs REF, same epoch (points)'], rows), '']
    if len(ep):
        rows = []
        for r in ep.to_dict('records'):
            rows.append([r['arm'], r['run_status'], int(r['last_validated_epoch']) if r['last_validated_epoch'] == r['last_validated_epoch'] else 'NA',
                         'yes' if r['endpoint_reached'] == 1 else 'no', f4(r['final_ema_dice']), f4(r['ref_ema_dice_same_epoch']),
                         pts(r['delta_vs_ref_same_epoch']), f4(r['ref_ema_dice_ep44']), pts(r['delta_vs_D0']) if r['delta_vs_D0'] == r['delta_vs_D0'] else 'NA'])
        lines += ['Branches D0-D3 of this task (10 epochs from the REF state at epoch 34, seed 2026); the endpoint is epoch 44; '
                  'arms still running carry their last validated epoch and REF at that same epoch:', '',
                  md(['arm', 'status', 'last validated epoch', 'endpoint reached', 'EMA Dice', 'REF same epoch', 'delta REF (points)',
                      'REF epoch 44', 'delta D0 (points)'], rows), '']
    if len(tr):
        from semi.experiments.sgdyna.reports_a import (E_REF_REPEAT, E_REF_RUN, RESTORED_POOL_UGAIN, RETAINED_UGAIN,
                                                       ROUTING_UGAIN, ugain_queue_rows)
        from semi.experiments.sgdyna import registry as _R0
        ug = tr[tr['family'] == 'u_gain'] if 'family' in tr else tr.iloc[0:0]
        eid = ug['experiment_id'].astype(str)
        # the live registry and the run directories come first: the study's own results table can lag behind a finished arm
        live = ugain_queue_rows()
        n1 = live.get('ug_FLARE10_s1026_lu1.0') or {}
        nat_ep = n1.get('end_epoch')
        nat_fin = n1.get('final_ema')

        def _row(k):
            # the registry names a run without the checkpoint prefix the results table carries
            hit = next((x for x in live if x.endswith(k.replace('thresh0.95_', ''))), None)
            if hit is not None:
                v = live[hit]
                ep, fin, best, status = v['end_epoch'], v['final_ema'], v['best_ema'], v['status']
                name = 'U-gain:' + hit
            else:
                h = ug[eid.str.endswith(k)]
                if not len(h):
                    return [f'ug_FLARE10_{k.split("_", 1)[1]}', 'not in the registry table', 'NA', 'NA', 'NA', 'NA']
                r = h.iloc[-1]
                ep, fin, best, status, name = r['end_epoch'], r['final_ema_dice'], r['best_ema_dice'], r['run_status'], str(r['experiment_id'])
            # against the first natural run at the SAME epoch only (never against its final value from another epoch)
            ok = lambda x: isinstance(x, (int, float, np.floating)) and x == x  # noqa: E731
            same = ok(ep) and ok(nat_ep) and float(ep) == float(nat_ep)
            return [name.replace('U-gain:', ''), str(status), int(ep) if ok(ep) else 'NA',
                    f4(fin) if ok(fin) else 'NA', f4(best) if ok(best) else 'NA',
                    pts(fin - nat_fin) if same and ok(fin) and ok(nat_fin) else 'NA']

        lines += ['U-gain trainings of the reorganized queue (seed 1026, 75 epochs): the two natural Full2000 runs and '
                  'the data-pool arms (the trained counterparts of the fixed-model pool comparison; one table with '
                  'training loss, validation loss and the reference-state gradient columns is in the gradient-diversity '
                  'report, section 6). Delta = final EMA Dice minus the first natural run at the SAME epoch:', '',
                  md(['experiment', 'status', 'end epoch', 'final EMA Dice', 'best EMA Dice', 'delta vs the first natural run, same epoch (points)'],
                     [_row(k) for k in [E_REF_RUN, E_REF_REPEAT] + list(RETAINED_UGAIN) + list(RESTORED_POOL_UGAIN)]), '',
                  'Routing arms of the queue (seed 1026, 75 epochs). They change supervised coverage, gradient magnitude '
                  'and gradient direction at once and are not part of the SGDyna design; the five remaining routing arms '
                  f'were restored by the research lead on {_R0.REACTIVATED_AT}, and route_small was already running inside '
                  'the paused routing scope at the reorganization and was left to finish. Listed for completeness, against '
                  'the first natural run at the same epoch:', '',
                  md(['experiment', 'status', 'end epoch', 'final EMA Dice', 'best EMA Dice', 'delta vs the first natural run, same epoch (points)'],
                     [_row(k) for k in list(ROUTING_UGAIN) + ['s1026_route_small']]), '']
    lines += ['## 3. The twelve questions', '']
    q = []
    q.append(('Question 1. What does the FixMatch pseudo-label gradient keep compared with the full true gradient?',
              _q1(E, a, h)))
    q.append(('Question 2. Does confidence filtering remove redundant gradients or error-correcting gradients of task value?',
              _q2(E, a, h)))
    q.append(('Question 3. Can high-confidence pseudo-labels recover part of the real supervision in direction and strength?',
              _q3(E, a)))
    q.append(('Question 4. Do real unlabeled data have gradient directions beyond the empirical subspace of the limited supervision?',
              _q4(E, h)))
    q.append(('Question 5. Does this directional diversity have independent task utility?',
              _q5(E, h)))
    q.append(('Question 6. Why is G2 clearly weaker than natural FixMatch?',
              _q6(E)))
    q.append(('Question 7. Why does G5 differ little from REF?',
              _q7(E)))
    q.append(('Question 8. Is the mean gradient enough to explain the learning effect of natural FixMatch?',
              _q8(E, h)))
    q.append(('Question 9. Is the structured gradient covariance better than ordinary random noise?',
              _q9(E, h)))
    q.append(('Question 10. Does real data diversity turn into a richer and more effective gradient distribution?',
              _q10(E, h)))
    q.append(('Question 11. Does parameter-space gradient diversity really improve the prediction function?',
              _q11(E, h)))
    q.append(('Question 12. Which reading does the current evidence support: escape from suboptimal local minima, '
              'movement along weakly constrained directions, or better functional constraints and generalization?',
              _q12(E, h)))
    for title, text in q:
        lines += [f'### {title}', '', text, '']
    if h is not None:
        lines += ['## 4. Hypotheses H1-H6', '',
                  md(['hypothesis', 'verdict', 'direct evidence', 'counterevidence', 'confounders', 'remaining uncertainty'],
                     [[f'{r.hypothesis} {r.name}', r.verdict, r.direct_evidence, r.counterevidence, r.confounders,
                       r.remaining_uncertainty] for r in hyp.itertuples()]), '',
                  'A final Dice increase by itself never raises a hypothesis: each verdict follows the rule in '
                  '`semi/experiments/sgdyna/hypotheses.py`, written before the results were read, with one recorded '
                  'exception: the rule of H5 was aligned to the interpretation table of the task sheet (10.13) after '
                  'the endpoints of D1-D3 were known and before D0 reached its endpoint; 24_Hypothesis_Status carries '
                  'the verdict of the first rule next to it (verdict_first_rule) and the reason (see '
                  '`26_Failures_Limitations`).', '',
                  'Competing mechanisms:', '']
        from semi.experiments.sgdyna.hypotheses import mechanisms
        lines += [md(['mechanism', 'separating evidence', 'observation'], [[r['mechanism'], r['separating_evidence'], r['observation']]
                                                                        for r in mechanisms(E).to_dict('records')]), '']
    lines += ['## 5. Limits', '',
              '- Single seed per controlled comparison (2026 for REF and D0-D3, 1026 for U-gain); same-seed reruns differ '
              f'by a median of {100 * FLUCT_MEDIAN:.2f} and up to {100 * FLUCT_MAX:.2f} Dice points.',
              '- D branches: 10 epochs from one fork state; the endpoint variance is not estimated.',
              '- Offline diagnostics: one AdamW step at four states, validation crops as the risk; not a long-run effect.',
              '- REF / G5 gradient logs are sampled (every 100 / 25 iterations).',
              '- The complete list is in `26_Failures_Limitations`.', '']
    return '\n'.join(lines)


SRC_NAME = {'L': 'L (labelled cases)', 'H': 'H (hidden-GT cases)', 'V': 'V (validation cases)'}


def _states(E, fn, nd=5, sign=True):
    """'10: +0.00012, 34: ...' over the states for which the value exists (no sign for a ratio)."""
    out = []
    for c in EPS:
        v = fn(c)
        if isinstance(v, (int, float, np.floating)) and v == v:
            out.append(f'{c[2:]}: {v:+.{nd}f}' if sign else f'{c[2:]}: {v:.{nd}f}')
    return ', '.join(out) if out else 'NA'


def _paired_state(E, k1, k0, ck):
    """mean, s.d., n positive, n of the per-group difference of two candidates at one state
    (None when a candidate is missing at that state)."""
    c = E.get('C', pd.DataFrame())
    if not len(c):
        return None
    x = c[(c['ckpt'] == ck) & c['variant'].isin(('adamw', 'counterfactual'))]
    p = x.pivot_table(index='group', columns='candidate', values='marginal_utility_ce')
    if k1 not in p or k0 not in p:
        return None
    d = (p[k1] - p[k0]).dropna()
    if not len(d):
        return None
    return float(d.mean()), (float(d.std()) if len(d) > 1 else np.nan), int((d > 0).sum()), int(len(d))


def _paired_text(E, k1, k0):
    parts = []
    for c in EPS:
        r = _paired_state(E, k1, k0, c)
        if r:
            parts.append(f'{c[2:]}: {r[0]:+.5f} +- {r[1]:.5f} ({r[2]}/{r[3]} groups positive)')
    return ', '.join(parts) if parts else 'NA'


def _npos(E, cand, ck):
    n = E.get(f'C.util_npos.{cand}.{ck}')
    return f'{n[0]}/{n[1]}' if isinstance(n, (tuple, list)) and n[1] else 'NA'


def _q1(E, a, h):
    if not len(a):
        return 'NA: Experiment A pending.'
    s = h.loc['H1', 'direct_evidence'] if h is not None else ''
    mo = _states(E, lambda c: E.get(f'A.missing_over_full.{c}.L'), 2, sign=False)       # a ratio: no sign
    rc = []
    for k in 'LHV':
        pv, dv = E.get(f'A.projection_recovery.ep74.{k}', np.nan), E.get(f'A.direction_recovery.ep74.{k}', np.nan)
        if pv == pv and dv == dv:
            rc.append(f'{SRC_NAME[k]} {pv:+.3f} / {dv:+.3f}')
    sh, shb = [], []
    for k in 'LHV':
        v = E.get(f'A.pseudo_share_regionA.ep74.{k}', np.nan)
        if v == v:
            sh.append(f'{SRC_NAME[k]} {100 * v:.0f} %')
            shb.append(f'{SRC_NAME[k]} {100 * (1 - v):.0f} %')
    return (s + f' On the labelled cases norm(g_missing) / norm(g_full) is {mo} (epochs 10 / 34 / 52 / 74): the gate '
            'rejects few voxels, but they carry most of the residual. At the last state the pseudo gradient recovers of '
            'the full gradient of the same patch (projection / cosine) ' + ('; '.join(rc) if rc else 'NA') + '. Of the '
            'squared norm of the pseudo gradient at the last state, region A (selected voxels with a correct teacher) '
            'holds ' + ('; '.join(sh) if sh else 'NA') + '; the rest is region B (selected voxels with a wrong '
            'pseudo-label). Where the teacher is nearly perfect (labelled cases) the pseudo gradient is therefore almost '
            'entirely the gradient of already correct, confident voxels, and what it keeps of the residual supervision is '
            'small; on cases the teacher gets wrong, the wrong pseudo-labels (region B) make up '
            + ('; '.join(shb) if shb else 'NA') + ' of it. Class: causal intervention on the supervision of one forward; '
            'the percentages are observed per batch.')


def _q2(E, a, h):
    miss = [E.get(f'A.cos_missing_v.{c}.{s_}') for c in EPS for s_ in 'LHV']
    miss = [x for x in miss if isinstance(x, (int, float, np.floating)) and x == x]
    per = _states(E, lambda c: float(np.mean([E.get(f'A.cos_missing_v.{c}.{s_}') for s_ in 'LHV']))
                  if all(E.get(f'A.cos_missing_v.{c}.{s_}', np.nan) == E.get(f'A.cos_missing_v.{c}.{s_}', np.nan) for s_ in 'LHV')
                  else np.nan, 3)
    add = _paired_text(E, 'X_full', 'X_masked_gt')
    res = [(c, _paired_state(E, 'X_full', 'X_masked_gt', c)) for c in EPS]
    pos = [c[2:] for c, r in res if r and r[0] > 1e-5]
    neg = [c[2:] for c, r in res if r and r[0] < -1e-5]
    zero = [c[2:] for c, r in res if r and abs(r[0]) <= 1e-5]
    verdict = (('The difference is positive at epochs ' + ', '.join(pos)) if pos else 'The difference is positive at no state')
    verdict += (('; not positive at epochs ' + ', '.join(neg)) if neg else '') + (('; about zero at epochs ' + ', '.join(zero)) if zero else '')
    verdict += ('. A positive difference means that, at that state, the rejected voxels carry supervision of positive '
                'one-step utility that the gated gradient lacks; a negative one means the masked GT step was at least as '
                'useful as the full GT step there; at the final state the poly learning rate is 8e-6, so every step is '
                'about 10^4 times smaller than mid-training and its utility is about 0 for every candidate.')
    return (f'The voxels the gate rejects carry a true gradient g_missing (labelled cases, middle state: '
            f'{_u(E, "A.missing_over_full.ep34.L", 2)} of norm(g_full)). Its first-order alignment with the validation '
            f'gradient is {np.mean(miss):+.3f} on average over all states and sources'
            + (f' (by state, sources pooled: {per})' if per != 'NA' else '')
            + ' (plain-SGD sign only; noisy). What the rejected voxels add in one real AdamW step: the full GT step '
            f'against the masked GT step on the same patches, paired over the 8 groups ({add}). {verdict} '
            'The s.d. over the groups shows how much the effect differs between batches. '
            'Whether the gate removes "error-correcting" supervision is a different question: the error gradient g_error '
            '(selected voxels with a wrong pseudo-label) is measured in Experiment A. Class: local mechanistic evidence. '
            'An algorithm may not use ground truth of the unlabelled pool.')


def _q3(E, a):
    if not len(a):
        return 'NA: Experiment A pending.'
    rows = [[c[2:], ms(a, (a['ckpt'] == c) & (a['source'] == 'L'), 'norm_ratio'), ms(a, (a['ckpt'] == c) & (a['source'] == 'L'), 'direction_recovery'),
             ms(a, (a['ckpt'] == c) & (a['source'] == 'H'), 'norm_ratio'), ms(a, (a['ckpt'] == c) & (a['source'] == 'H'), 'direction_recovery')]
            for c in EPS if len(a[a['ckpt'] == c])]
    nr = [E.get(f'A.norm_ratio.{c}.{s_}', np.nan) for c in EPS for s_ in 'LHV']
    nr = [x for x in nr if x == x]
    dr = {s_: _states(E, lambda c, k=s_: E.get(f'A.direction_recovery.{c}.{k}'), 3) for s_ in 'LH'}
    return (f'In strength: the masked pseudo gradient keeps {100 * min(nr):.0f}-{100 * max(nr):.0f} % of the full '
            'gradient norm over the states and sources (table). In direction: the cosine with the full gradient varies '
            f'strongly between patches (spread in the table of the counterfactual report); its mean by state: '
            f'labelled cases {dr["L"]}, hidden-GT cases {dr["H"]} (epochs 10 / 34 / 52 / 74). Where the teacher is '
            'nearly perfect a task-aligned part of the direction is kept in the middle of training and is lost at the end; '
            'on cases the teacher gets wrong, the direction recovery is small at every state.\n\n'
            + md(['epoch', 'L norm ratio', 'L cosine recovery', 'H norm ratio', 'H cosine recovery'], rows)
            + '\n\nClass: local mechanistic evidence.')


def _q4(E, h):
    return (h.loc['H3', 'direct_evidence'] + f' Verdict H3: **{h.loc["H3", "verdict"]}**. ' + h.loc['H3', 'counterevidence'].rstrip('.') + '.'
            if h is not None else 'NA: Experiment B pending.') + ' Class: local mechanistic evidence.'


def _q5(E, h):
    if h is None:
        return 'NA: Experiment C pending.'
    from semi.experiments.sgdyna.hypotheses import informative
    S = informative(E)
    best = {}
    for c in S:
        vals = {k: E.get(f'C.util.{k}.{c}', np.nan) for k in ('C1', 'C2', 'C3', 'C3m', 'C4', 'C5', 'S2')}
        vals = {k: v for k, v in vals.items() if v == v}
        if vals:
            k = max(vals, key=vals.get)
            best[c[2:]] = f'{NAME[k].split(" ", 1)[0]} {vals[k]:+.5f} ({_npos(E, k, c)} groups positive)'

    def part(k):
        return ', '.join(f'{c[2:]}: {"+" if E.get(f"C.util.{k}.{c}", np.nan) > 1e-5 else ("-" if E.get(f"C.util.{k}.{c}", np.nan) < -1e-5 else "0")}'
                         for c in S)
    return (h.loc['H4', 'direct_evidence'] + f' Verdict H4: **{h.loc["H4", "verdict"]}**. '
            + h.loc['H4', 'counterevidence'].rstrip('.') + '. '
            + f'Sign of the mean one-step utility by state (+ positive / - negative / 0 about zero): natural U {part("C1")}; '
              f'its part inside the supervised subspace {part("C2")}; complementary component {part("C3")}; '
              f'block-matched random {part("C4")}. '
            + ('Candidate with the largest mean utility by state: ' + '; '.join(f'{k}: {v}' for k, v in best.items()) + '. ' if best else '')
            + 'Reading: which part of the unlabelled gradient carries the sign of the one-step utility depends on the '
              'state, and at the middle state it is the part inside the supervised subspace, not the complementary one; '
              'the comparison C3 against C4 (random of block-matched norm) is the test of "independent task utility", and '
              'it is not in favour of the complementary component at the middle and late states. Training-level '
              'counterparts: G3 (natural orthogonal component) and G4 (random orthogonal). Class: local mechanistic '
              'evidence (one step).')


def _q6(E):
    from semi.experiments.sgdyna.hypotheses import FLUCT_MAX
    g2, ref, g3 = E.get('Train.final.V2:G2'), E.get('Train.final.V2:REF'), E.get('Train.final.V2:G3')
    pairs = [('T1', 'T2', 'early, LR-M'), ('T3', 'T4', 'middle, LR-M'), ('T5', 'T6', 'middle, low LR')]
    pair_txt = '; '.join(
        f'{lbl}: natural {a} {f4(E.get(f"Train.final.V2:{a}"))} vs aligned {b} {f4(E.get(f"Train.final.V2:{b}"))} '
        f'({pts(E.get(f"Train.final.V2:{a}", np.nan) - E.get(f"Train.final.V2:{b}", np.nan))} points)'
        for a, b, lbl in pairs)
    scale = ''
    try:
        from semi.experiments.sgdyna import tables as T
        s = T._v2('Adam_Scale')
        if len(s) and 'normratio_s_x10_vs_s' in s:
            scale = f'{s["normratio_s_x10_vs_s"].min():.1f}-{s["normratio_s_x10_vs_s"].max():.1f}'
    except Exception:                                       # noqa: BLE001
        scale = ''
    spike = ''
    try:
        sp = T._v2('Gradient_Spikes')
        g = sp[sp['arm'] == 'G2']['factor'] if len(sp) else pd.Series(dtype=float)
        if len(g):
            spike = f'{g.min():.0f}-{g.max():.0f}'
    except Exception:                                       # noqa: BLE001
        spike = ''
    return (f'Observed (final-epoch EMA Dice of real trainings): G2 {f4(g2)} against REF {f4(ref)} '
            f'({pts(g2 - ref) if g2 == g2 and ref == ref else "NA"} points; best epoch: G2 {f4(E.get("Train.best.V2:G2"))}, '
            f'REF {f4(E.get("Train.best.V2:REF"))}). The short paired branches with a constant LR-M schedule point the same way: '
            f'{pair_txt}. Competing explanations, all still open: (1) direction coverage - the aligned gradient supplies no '
            f'complementary direction, while the natural orthogonal one keeps most of the performance (G3 {f4(g3)}); '
            '(2) joint magnitude and optimizer history - the existing scale probe (table Adam_Scale of the U-gain study) '
            + (f'shows that the AdamW update of a 10x supervised gradient is only {scale}x, so the amplification is damped; ' if scale else
               'is not available here; ')
            + f'here one AdamW step with the aligned gradient (C5) has, at the middle state, the update-norm ratio '
            f'{_u(E, "C.upd_ratio.C5.ep34", 3)} and the marginal utility {_u(E, "C.util.C5.ep34")}; (3) instability - '
            + (f'logged supervised-gradient spikes of x{spike} in G2 (table Gradient_Spikes); similar spikes are logged in G4, G5 and G6, '
               'so they are not specific to G2. ' if spike else 'not assessed here. ')
            + 'Class: the Dice values are observed; the explanations are possible explanations.')


def _q7(E):
    from semi.experiments.sgdyna.hypotheses import FLUCT_MAX
    g5, ref = E.get('Train.final.V2:G5'), E.get('Train.final.V2:REF')
    d = (g5 - ref) if g5 == g5 and ref == ref else np.nan
    jf, jm = E.get('G5.joint_norm_change_formula_mean.REF'), E.get('G5.joint_norm_applied_over_natural.G5')
    return (f'Observed: G5 {f4(g5)} against REF {f4(ref)} ({pts(d)} points, '
            + ('inside' if d == d and abs(d) <= FLUCT_MAX else 'outside') + ' the same-seed fluctuation of up to '
            f'{100 * FLUCT_MAX:.2f} points). From the sampled logs: conflict frequency {f3(E.get("G5.conflict_frequency.REF"))}, '
            f'removed energy ratio {f3(E.get("G5.removed_energy_ratio.REF"))} of the U-gradient energy. The joint gradient norm is '
            f'not reduced: {100 * jf:+.1f} % by the formula on the sampled REF rows and {100 * jm:+.1f} % measured in the G5 arm '
            f'(largest gap over the phases of the G5 arm {_pc(E.get("G5.joint_norm_change_formula_mean.G5"), E.get("G5.joint_norm_applied_over_natural.G5"))}; '
            'section 6 of the optimizer report). The intervention changes the U gradient only where it opposes the '
            f'supervised gradient ({100 * E.get("G5.conflict_frequency.G5", np.nan):.1f} % of the logged steps of the G5 arm) and '
            'leaves its complementary part untouched. '
            f'One AdamW step at the middle state: C6 (remove conflict) utility {_u(E, "C.util.C6.ep34")}, C7 (norm restored) '
            f'{_u(E, "C.util.C7.ep34")}, C8 (magnitude only) {_u(E, "C.util.C8.ep34")}. The small training difference is '
            'therefore consistent with an intervention that removes little and keeps the complementary part. '
            'Class: observed (training, sampled logs) + local (one step).')


def _pc(a, b):
    return f'{100 * abs(a - b):.2f} %' if (a == a and b == b) else 'NA'


def _arms(E):
    return {r['arm']: r for r in E.get('d_endpoint', pd.DataFrame()).to_dict('records')}


def _diff_common(E, x, y):
    """(x minus y, epoch, at_endpoint): at the endpoint when both arms reached it, otherwise at
    the last epoch both have validated. Arms are never compared at different epochs."""
    a = _arms(E)
    if x not in a or y not in a:
        return np.nan, None, False
    if a[x].get('endpoint_reached') == 1 and a[y].get('endpoint_reached') == 1:
        return a[x]['final_ema_dice'] - a[y]['final_ema_dice'], int(a[x]['last_validated_epoch']), True
    cu = E.get('d_curves', pd.DataFrame())
    if len(cu) and 'ema_dice' in cu:
        w = cu.pivot_table(index='epoch', columns='arm', values='ema_dice')
        if x in w.columns and y in w.columns:
            both = w[[x, y]].dropna()
            if len(both):
                return float(both[x].iloc[-1] - both[y].iloc[-1]), int(both.index[-1]), False
    return np.nan, None, False


def _diff_text(E, x, y):
    d, ep, end = _diff_common(E, x, y)
    if d != d:
        return f' {x} - {y}: NA (no common validated epoch yet).'
    return (f' {x} - {y} at the endpoint (epoch {ep}): {pts(d)} points.' if end else
            f' {x} - {y} at epoch {ep}, the last epoch both have validated (interim): {pts(d)} points.')


def _branch_text(E, names):
    """Values of the named branches: endpoint if every arm reached it, else the
    last validated epoch with REF at that epoch."""
    a = _arms(E)
    if not a:
        return 'NA: no branch has validated yet.'
    done = all(a[k].get('endpoint_reached') == 1 for k in a if k in ('D0', 'D1', 'D2', 'D3'))

    def one(k):
        r = a.get(k)
        if r is None or r['final_ema_dice'] != r['final_ema_dice']:
            return f'{k} NA'
        if done:
            return f'{k} {f4(r["final_ema_dice"])}'
        return (f'{k} {f4(r["final_ema_dice"])} at epoch {int(r["last_validated_epoch"])} '
                f'(REF there {f4(r["ref_ema_dice_same_epoch"])}, {pts(r["delta_vs_ref_same_epoch"])} points)')
    return ('At the endpoint (epoch 44): ' if done else 'Interim (endpoint not reached by every arm): ') + \
        '; '.join(one(k) for k in names if k in a) + '.'


def _q8(E, h):
    return (f'D1 (group mean of K = 4 batches: no sampling noise, variance divided by K) against D0 (one natural member '
            'per step). ' + _branch_text(E, ('D0', 'D1', 'D2', 'D3')) + _diff_text(E, 'D1', 'D0')
            + _val_loss_sentence(E, ('D0', 'D1')) + _pair_sentence(E, 'D1', 'D0')
            + ' The mean-gradient explanation of natural FixMatch is left standing unless an arm differs from the '
              f'others by more than the same-seed fluctuation of the reference runs ({100 * FLUCT_MEDIAN:.2f} points '
              f'median, {100 * FLUCT_MAX:.2f} points maximum; empirical reference, not a test). Verdict: see H5 in '
              'section 4. Class: causal intervention on real training; one seed per arm.')


def _q9(E, h):
    d = _diff_common(E, 'D3', 'D2')[0]
    nz = E.get('noise', pd.DataFrame())
    nz_txt = ''
    if len(nz):
        n = nz[nz['epoch'] == 'all'].set_index('arm')
        if 'D3' in n.index and 'D2' in n.index:
            nz_txt = (f' Noise energy per step: mean ratio to the target D2 {n.loc["D2", "per_step_ratio_mean"]:.3f}, '
                      f'D3 {n.loc["D3", "per_step_ratio_mean"]:.3f}; per-step p10-p90 D2 '
                      f'{n.loc["D2", "per_step_ratio_p10"]:.2f}-{n.loc["D2", "per_step_ratio_p90"]:.2f}, D3 '
                      f'{n.loc["D3", "per_step_ratio_p10"]:.2f}-{n.loc["D3", "per_step_ratio_p90"]:.2f}.')
    return ('D3 (mean plus structured covariance noise of the real group) against D2 (mean plus block-isotropic noise of '
            'the same energy). ' + _branch_text(E, ('D2', 'D3'))
            + _diff_text(E, 'D3', 'D2') + nz_txt + _val_loss_sentence(E, ('D2', 'D3'))
            + _pair_sentence(E, 'D3', 'D2') + _pair_sentence(E, 'D3', 'D0')
            + ' Class: causal intervention on real training; one seed per arm; the covariance structure of K = 4 '
              'gradients is itself a coarse estimate.')


def _q10(E, h):
    from semi.experiments.sgdyna.reports_a import pool_text, pool_trained_sentence, pool_trained_verdict
    e = E.get('E', pd.DataFrame())
    return ('At the fixed seed-1026 reference state (local mechanistic evidence, one state): ' + pool_text(e)
            + pool_trained_sentence() + pool_trained_verdict()
            + ' The table with training loss, validation loss and the reference-state gradient columns of every run is '
              'in the gradient-diversity report, section 6.')


def _q11(E, h):
    return (h.loc['H6', 'direct_evidence'] + f' Verdict H6: **{h.loc["H6", "verdict"]}**. ' + h.loc['H6', 'counterevidence'] + '.'
            if h is not None else 'NA: Experiment F pending.') + ' Class: local mechanistic evidence.'


def _q12(E, h):
    g = E.get('G', pd.DataFrame())
    if not len(g):
        return ('NA: Experiment G (curvature) is pending; until then neither an escape from a local minimum nor a '
                'weakly constrained direction is measured. The working reading is the third one: better functional '
                'constraints on validation cases (local evidence of Experiment C).')
    cur = {r['direction']: r['curvature_s'] for r in g.to_dict('records') if r['curvature_s'] == r['curvature_s']}
    ratio = E.get('G.curvature_ratio_vs_random.u_perp', np.nan)
    from semi.experiments.sgdyna.hypotheses import informative
    S = informative(E)

    def sg(k):
        return ', '.join(f'{c[2:]}: {"+" if E.get(f"C.util.{k}.{c}", np.nan) > 1e-5 else ("-" if E.get(f"C.util.{k}.{c}", np.nan) < -1e-5 else "0")}'
                         for c in S)
    same = ratio == ratio and ratio < 1.5
    return ('Nothing in this round measures a barrier or a loss landscape, so "escape from suboptimal local minima" is '
            '**not supported** by direct evidence and is not claimed. Directional supervised curvature at the middle '
            f'state (local, float64 central differences at step eps/100): g_s {f5(cur.get("g_s", np.nan))}, '
            f'P_perp(g_u) {f5(cur.get("u_perp", np.nan))}, random {f5(cur.get("random", np.nan))} (ratio of the '
            f'complementary direction to random: {f3(ratio)}). '
            + ('The complementary direction is as flat as a random direction under the labelled training loss: "weakly '
               'constrained" describes the labelled loss, which constrains only a few directions, and is not a '
               'distinctive property of the unlabelled gradient.' if same else
               'The complementary direction is less curved than the supervised direction (ratio to random ' + f3(ratio) + ').')
            + ' Whether a movement along such directions helps is a question of utility (sign of the mean one-step '
            f'validation-CE utility by informative state): natural step {sg("C1")}; complementary step {sg("C3")}; '
            f'its part inside the supervised subspace {sg("C2")}.'
            + ' Reading: of the three readings, none is supported as a mechanism of the unlabelled gradient. The only '
              'positive local statement is that the effect of the unlabelled step at the middle state is carried by its '
              'part inside the supervised subspace (a more supervision-like change), not by the complementary directions; '
              '"better functional constraints" is not shown either: the net corrected voxels and the utility on the '
              'hardest cases of the natural step are given under H6. Class: local mechanistic evidence; every statement '
              'about the loss landscape is an unverified hypothesis.')


def _u_at(E, cand, ck, col='util'):
    v = E.get(f'C.{col}.{cand}.{ck}', np.nan)
    return v if isinstance(v, (int, float, np.floating)) and v == v else np.nan


def proposal_report(E):
    from semi.experiments.sgdyna.reports_a import pool_trained_rows, RETAINED_UGAIN
    from semi.experiments.sgdyna.hypotheses import informative
    S = informative(E)                        # states whose saved step can carry a sign (LR rule of section 24)
    hyp = E.get('hyp')
    h = hyp.set_index('hypothesis') if hyp is not None else None
    arms = _arms(E)
    done = bool(arms) and all(arms.get(k, {}).get('endpoint_reached') == 1 for k in ('D0', 'D1', 'D2', 'D3'))
    d = {k: E.get(f'D.final_ema_dice.{k}', np.nan) for k in ('D0', 'D1', 'D2', 'D3')}

    def at_end(x, y):
        return (d[x] - d[y]) if done and d[x] == d[x] and d[y] == d[y] else np.nan

    def _arm(k):
        # a value of an arm that has not reached epoch 44 is its last validated EMA Dice, never an endpoint
        if d[k] != d[k]:
            return 'NA'
        return f4(d[k]) if E.get(f'D.endpoint_reached.{k}') == 1 else f'{f4(d[k])} (interim: endpoint not reached)'
    d10, d32, d31 = at_end('D1', 'D0'), at_end('D3', 'D2'), at_end('D3', 'D1')
    # A: D1 keeps or exceeds D0, and the mean complementary direction has a high task utility
    c3 = [v for v in (_u_at(E, 'C3', c) for c in S) if v == v]
    c3_gt_c4 = sum(1 for c in S if _u_at(E, 'C3', c) == _u_at(E, 'C3', c) and _u_at(E, 'C4', c) == _u_at(E, 'C4', c)
                   and _u_at(E, 'C3', c) > _u_at(E, 'C4', c))
    a_d1 = d10 == d10 and d10 >= -FLUCT_MEDIAN
    a_util = len(c3) >= 3 and float(np.mean(c3)) > 0 and c3_gt_c4 >= 3
    met_a = a_d1 and a_util
    # B: D3 clearly above D2 and D1
    met_b = d32 == d32 and d32 > FLUCT_MAX and d31 == d31 and d31 > 0
    # C: Full2000 above Pool200 and LPool10 in utility, in the fixed-model part and in the trained models
    e = E.get('E', pd.DataFrame())
    fixed_c = False
    if len(e) and 'adamw_scaled_utility_ce_mean' in e and e['adamw_scaled_utility_ce_mean'].notna().all():
        x = e.set_index('pool')
        if all(k in x.index for k in ('full2000', 'pool200', 'lpool10')):
            fixed_c = bool(x.loc['full2000', 'adamw_scaled_utility_ce_mean'] > max(
                x.loc['pool200', 'adamw_scaled_utility_ce_mean'], x.loc['lpool10', 'adamw_scaled_utility_ce_mean']))
    tr = pool_trained_rows(E.get('training', pd.DataFrame()))
    ref_rows = [r for r in tr if r[0].endswith(('lu1.0', 'lu1.0_r2'))]
    pool_row = next((r for r in tr if r[0].endswith('s1026_pool200')), None)
    # the trained part is decided only by a FINISHED pool200 run: a running arm is never compared at another epoch
    pool_done = bool(pool_row) and pool_row[1] == 'COMPLETED' and pool_row[3] != 'NA'
    trained_c = False
    if pool_done and ref_rows and all(r[3] != 'NA' for r in ref_rows):
        try:
            trained_c = bool(min(float(r[3]) for r in ref_rows) - float(pool_row[3]) > FLUCT_MAX)
        except ValueError:
            trained_c = False
    met_c = fixed_c and trained_c
    from semi.experiments.sgdyna.reports_a import ugain_queue_rows
    _lv = ugain_queue_rows()                      # unrounded final values (the table rows above carry four decimals)

    def _fin(exp):
        v = _lv.get(exp, {}).get('final_ema')
        return float(v) if isinstance(v, (int, float, np.floating)) and v == v else np.nan

    _margin = min(_fin('ug_FLARE10_s1026_lu1.0'), _fin('ug_FLARE10_s1026_lu1.0_r2')) - _fin('ug_FLARE10_s1026_pool200')
    trained_txt = (f'trained: {"yes" if trained_c else "no"} (pool200 {pool_row[3]} at epoch {pool_row[2]} against the '
                   f'natural runs {" / ".join(r[3] for r in ref_rows)}; '
                   + (f'{100 * _margin:.2f} points below the lower natural run, '
                      f'more than the largest same-seed rerun difference {100 * FLUCT_MAX:.2f} points' if trained_c and _margin == _margin else
                      'not below both natural runs by more than the largest same-seed rerun difference') + ')'
                   if pool_done else
                   'trained: pool200 not finished' + (f' (running, last validated epoch {pool_row[2]})' if pool_row and pool_row[1] == 'RUNNING' else ''))
    # D: the real complementary gradient has a low supervised constraint and a high independent task utility
    cur_p, cur_s, cur_r = (E.get(f'G.curvature_s.{k}', np.nan) for k in ('u_perp', 'g_s', 'random'))
    ratio = E.get('G.curvature_ratio_vs_random.u_perp', np.nan)
    low_cur = cur_p == cur_p and cur_s == cur_s and cur_p < cur_s and (ratio != ratio or ratio < 1.5)
    met_d = low_cur and a_util
    # E: the GT gradient of the rejected voxels has a high independent task utility that the pseudo direction lacks
    res = [(c, _paired_state(E, 'X_full', 'X_masked_gt', c)) for c in S]
    e_pos = [c[2:] for c, r in res if r and r[0] > 0 and r[2] * 2 > r[3]]
    e_neg = [c[2:] for c, r in res if r and not (r[0] > 0 and r[2] * 2 > r[3])]
    met_e = len(e_pos) >= 3
    # F: H3 and H4 not supported
    met_f = h is not None and h.loc['H3', 'verdict'] == 'Not supported' and h.loc['H4', 'verdict'] == 'Not supported'
    scen = [k for k, v in (('A', met_a), ('B', met_b), ('C', met_c), ('D', met_d), ('E', met_e), ('F', met_f)) if v]

    def yn(v, why):
        return ('yes' if v else ('no' if why else 'not decidable yet'))

    rows = [
        ['A mean gradient dominates', 'D1 keeps or exceeds D0, and the mean complementary direction has a high task utility',
         yn(met_a, d10 == d10 and bool(c3)),
         (f'D1 - D0 at the endpoint {pts(d10)}' if d10 == d10 else 'D1 - D0: endpoint not reached by every arm')
         + f'; complementary component C3 above the random C4 at {c3_gt_c4} of {len(c3)} informative states '
           f'({", ".join(c[2:] for c in S)}), mean utility '
         + (f'{float(np.mean(c3)):+.5f}' if c3 else 'NA')],
        ['B structured diffusion matters', 'D3 clearly above D2 and D1 (more than the largest same-seed fluctuation)',
         yn(met_b, d32 == d32), f'D3 - D2 at the endpoint {pts(d32) if d32 == d32 else "NA"}; D3 - D1 {pts(d31) if d31 == d31 else "NA"}'],
        ['C real data diversity matters', 'Full2000 above Pool200 and LPool10 in utility (fixed model) and in the trained models',
         yn(met_c, bool(len(e)) and pool_done),
         (f'fixed model: ' + ('yes' if fixed_c else 'no') if len(e) else 'fixed model: NA') + '; ' + trained_txt],
        ['D weakly constrained directions matter', 'complementary gradient: low supervised curvature and high independent task utility',
         yn(met_d, cur_p == cur_p and bool(c3)),
         f'curvature P_perp(g_u) {f5(cur_p)} against g_s {f5(cur_s)} and random {f5(cur_r)} (ratio to random {f3(ratio)}); '
         + (f'independent utility (C3 above C4 at {c3_gt_c4} of {len(c3)} informative states)' if c3 else 'utility NA')],
        ['E missing supervision dominates', 'GT of the rejected voxels: positive paired utility against the masked GT in a majority of groups',
         yn(met_e, bool(res and res[0][1])),
         f'positive with a majority of groups at informative epochs {", ".join(e_pos) if e_pos else "none"}'
         + (f'; not at epochs {", ".join(e_neg)}' if e_neg else '')],
        ['F gradient diversity fails', 'H3 and H4 not supported',
         yn(met_f, h is not None),
         (f'H3 {h.loc["H3", "verdict"]}; H4 {h.loc["H4", "verdict"]}' if h is not None else 'NA')],
    ]
    lines = ['# Next algorithm: evidence-driven proposal', '', stamp(), '',
             'No new network is introduced in this round. The direction follows the scenario rules of section 25 of the '
             'task; every condition is evaluated on the current tables and re-evaluated on every run of '
             '`sgdyna_report.py --all`:', '',
             md(['scenario', 'condition', 'met?', 'measured'], rows), '',
             f'Scenarios met by the current evidence: {", ".join(scen) if scen else "none in full"}.', '',
             f'- Branch endpoint (epoch 44): D0 {_arm("D0")}, D1 {_arm("D1")}, D2 {_arm("D2")}, D3 {_arm("D3")} '
             f'(REF continuation at epoch 44 {f4(E.get("Train.ema44.V2:REF"))}).',
             f'- One-step utility at the middle state: natural U {_u(E, "C.util.C1.ep34")}, part inside the supervised '
             f'subspace {_u(E, "C.util.C2.ep34")}, complementary component {_u(E, "C.util.C3.ep34")}, random '
             f'{_u(E, "C.util.C4.ep34")}, held-out supervised {_u(E, "C.util.S2.ep34")}, supervised-aligned (G2 rule) '
             f'{_u(E, "C.util.C5.ep34")}.',
             f'- Novelty at the middle state: real U {f3(E.get("B.d_new.U.ep34"))}, held-out supervised {f3(E.get("B.d_new.S_held.ep34"))}.',
             f'- Training results of 75 epochs: G2 (supervised-aligned) {f4(E.get("Train.final.V2:G2"))}, G3 (natural orthogonal '
             f'component) {f4(E.get("Train.final.V2:G3"))}, G4 (random orthogonal) {f4(E.get("Train.final.V2:G4"))}, G5 (conflict '
             f'removal) {f4(E.get("Train.final.V2:G5"))}, G6 (constant magnitude ratio) {f4(E.get("Train.final.V2:G6"))}, '
             f'REF {f4(E.get("Train.final.V2:REF"))}.', '',
             '## Proposal', '']
    c2m = ', '.join(f'{c[2:]}: {_u_at(E, "C2", c):+.5f}' for c in S if _u_at(E, 'C2', c) == _u_at(E, 'C2', c))
    c3m = ', '.join(f'{c[2:]}: {_u_at(E, "C3", c):+.5f}' for c in S if _u_at(E, 'C3', c) == _u_at(E, 'C3', c))
    if met_b:
        lines += ['**Scenario B: Structured Stochastic Exploration / Covariance-aware Unlabeled Learning.** The structured '
                  'covariance of the real group matters beyond its energy: keep K real unlabelled batches per step and '
                  'apply the group mean plus its measured covariance noise (the D3 rule), or weight the group members by '
                  'their agreement. Validate with a second seed and a longer branch before any claim.']
    if met_a:
        lines += ['**Scenario A: Complementary Mean Gradient Learning / Structured Gradient Aggregation / '
                  'Variance-reduced Unlabeled Learning.** The group mean of K real unlabelled batches carries the '
                  'learning effect with the variance divided by K, and the complementary direction has a measured '
                  'one-step utility; aggregate the K real gradients (mean plus the complementary part) instead of '
                  'drawing one member per step.']
    if met_d:
        lines += ['- **Scenario D: Complementary Gradient Learning / Weakly Constrained Functional Learning.** Apply '
                  'P_perp(g_u) where the supervised curvature is low and the step corrects initially wrong voxels; never '
                  'maximize all orthogonal gradients (G4 lost 12.60 points).']
    if met_e:
        lines += ['- **Scenario E: Missing Supervision Recovery / Task-oriented Partial Supervision.** The rejected '
                  'voxels carry supervision of positive utility that the gated pseudo-label direction lacks; recover it '
                  'from the data itself (class-wise confidence curriculum, teacher consistency across augmentations, '
                  'student-teacher agreement), never from ground truth of the unlabelled pool.']
    if met_c:
        lines += ['- **Scenario C: Gradient Diversity Sampling / Patient-level Gradient Coverage / Context-conditioned '
                  'Data Selection.** Draw unlabelled patches so that their gradients cover directions outside the '
                  'current supervised subspace (coverage by novelty, never by validation gradients).']
    if met_f:
        lines += ['**Scenario F: the gradient-diversity hypothesis is not supported in this setting.** Turn to teacher '
                  'target dynamics, cross-sample functional constraints, implicit regularization and optimizer '
                  'interaction. Do not stack modules over a negative result.']
    if not scen:
        lines += ['**No scenario is met in full.** The evidence does not justify a new direction-based method on the '
                  'unlabelled gradient yet. What it does support, as the next step and nothing more:']
    var = E.get('P_variation', pd.DataFrame())
    aug = next((float(r['fraction_of_total']) for r in var.to_dict('records') if r['level'] == 'augmentation'), np.nan)
    patch = next((float(r['fraction_of_total']) for r in var.to_dict('records') if r['level'] == 'patch_content'), np.nan)
    lines += [
        ('1. **Treat the unlabelled gradient as an extra supervised-like signal first.** In one AdamW step at the '
         'middle state its part inside the supervised subspace has the utility ' + _u(E, 'C.util.C2.ep34') + ' and '
         'behaves like another labelled batch (' + _u(E, 'C.util.S2.ep34') + '), while the complementary component has '
         + _u(E, 'C.util.C3.ep34') + '; by informative state, inside the subspace ' + c2m + ', complementary ' + c3m
         + '. A method is therefore justified only if it keeps that inside part unchanged. (local mechanistic evidence, '
           'one step)'),
        ('2. **Stability and optimizer interaction before direction.** The supervised-aligned step has the largest '
         'one-step utility at the middle state (' + _u(E, 'C.util.C5.ep34') + ') and still ends '
         + f'{100 * abs(E.get("Train.final.V2:G2", np.nan) - E.get("Train.final.V2:REF", np.nan)):.2f} points below REF '
         'after 75 epochs, with logged supervised-gradient spikes. A positive one-step utility is not a training result: any new rule is '
         'tested in a short branch with spike logging before a full run. (observed training result; the mechanism is a '
         'possible explanation)'),
        (('3. **Where the gradient diversity of the data comes from.** At the middle state augmentation draws account '
          'for ' + f'{100 * aug:.1f} %' + ' of the variance of the unlabelled gradient and the patch position inside a '
          'patient for ' + f'{100 * patch:.1f} %' + ': a sampling rule that wants other gradients needs other patches '
          'first and gains little from more augmentation draws of the same patch. (observed, local)') if aug == aug else ''),
        (('4. **Variance reduction (scenario A, first half).** ' + ('D1 keeps D0 at the endpoint ('
          + pts(d10) + ' points): a group-mean rule over K = 4 real batches is a candidate to cut the unlabelled '
          'forward / backward passes per step without a loss; it needs a second seed and a longer branch before it is '
          'a result.' if a_d1 else 'D1 does not keep D0 at the endpoint (' + pts(d10) + ' points): the group mean does '
          'not replace the natural sampling; variance reduction is not proposed.') if d10 == d10 else
          '4. **Variance reduction (scenario A, first half): not decidable before every branch reaches its endpoint.**')
         + ' (causal intervention on real training; one seed)'),
        '',
        'The trained pool arms (pool200, uonL_teacher) and the epoch-44 endpoints decide scenario C and the first half '
        'of scenario A; this section is re-evaluated when they are in.', '',
        '## What is deliberately not proposed', '',
        '- No new backbone, no new dataset, no lambda / threshold / noise sweep (fixed by the task).',
        '- No use of validation ground truth in any update or selection: g_V and R_V stay offline diagnostics.',
        '- No claim of escaping local minima: no barrier was measured.',
        '- No maximization of all orthogonal directions (G4 ends '
        + f'{100 * abs(E.get("Train.final.V2:G4", np.nan) - E.get("Train.final.V2:REF", np.nan)):.2f} points below REF)'
          ' and no stacking of modules to cover a negative result.', '']
    return '\n'.join(lines)
