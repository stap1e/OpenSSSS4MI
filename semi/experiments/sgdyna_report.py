#!/usr/bin/env python
# Research Task SGDyna: tables, Excel workbook, figures and reports.
#
# Incremental by design: every call re-reads the run directories, the offline
# CSVs and the logs and rewrites the outputs with what exists at that moment;
# results that do not exist yet stay NA with their reason. Re-run at any time
# (the queue does it after its jobs) to refresh: nothing is hand-edited.
#
#   python semi/experiments/sgdyna_report.py --g5          G5 conflict analysis only
#   python semi/experiments/sgdyna_report.py --integrate   all tables (CSV) + workbook
#   python semi/experiments/sgdyna_report.py --all         tables, workbook, figures, 10 reports
#
# The workbook needs openpyxl: it is written with the interpreter that has it.
import argparse
import os
import shutil
import sys
import traceback

import numpy as np
import pandas as pd

sys.path.insert(0, __file__.rsplit('/semi/', 1)[0])

from semi.experiments.sgdyna import config as C  # noqa: E402

REPORT_DIR = os.path.join(C.OUT_DIR, 'reports')
BASE_PY = sys.executable
MD_REPORTS = ['SGDYNA_QUEUE_REORGANIZATION.md', 'SGDYNA_ALGORITHM_SPECIFICATION.md',
              'SGDYNA_EXPERIMENT_REGISTRY.yaml', 'SGDYNA_COUNTERFACTUAL_SUPERVISION_REPORT.md',
              'SGDYNA_GRADIENT_DIVERSITY_REPORT.md', 'SGDYNA_OPTIMIZER_UTILITY_REPORT.md',
              'SGDYNA_DRIFT_DIFFUSION_REPORT.md', 'SGDYNA_FUNCTION_SPACE_REPORT.md',
              'SGDYNA_FINAL_RESEARCH_REPORT.md', 'SGDYNA_NEXT_ALGORITHM_PROPOSAL.md']


def _has_openpyxl():
    try:
        import openpyxl  # noqa: F401
        return True
    except ImportError:
        return False


def write_tables(tables):
    os.makedirs(C.TABLE_DIR, exist_ok=True)
    for name, df in tables.items():
        if name.startswith('_') or not hasattr(df, 'to_csv'):
            continue
        try:
            df.to_csv(os.path.join(C.TABLE_DIR, name + '.csv'), index=False)
        except (TypeError, ValueError) as exc:                      # noqa: BLE001
            print(f'[sgdyna_report] table {name} not written: {exc}')


def overview(E, hyp, tables):
    """01_Overview: the headline numbers with their evidence class and status."""
    from semi.experiments.sgdyna.hypotheses import f3, f4, pts
    rows = []
    add = rows.append
    fin = lambda k: f4(E.get(f'Train.final.{k}'))  # noqa: E731

    def _num(v):                                   # a real number (not None, not NaN)
        return isinstance(v, (int, float)) and not isinstance(v, bool) and v == v

    ref_final = E.get('Train.final.V2:REF', float('nan'))       # scalar (E['ref_final'] is the table)
    trdf = E.get('training')
    # delta against REF at the SAME epoch (the short T arms end at epoch 20 / 44): from the training table
    d_same = dict(zip(trdf['experiment_id'].astype(str), trdf['delta_dice'])) if trdf is not None and len(trdf) else {}
    add(dict(experiment='Reference (seed 2026, natural FixMatch)', metric='final EMA Dice (epoch 74)', value=fin('V2:REF'),
             evidence_class='observed', status=str(E.get('Train.status.V2:REF'))))
    for k, name in (('V2:G2', 'G2 supervised-aligned'), ('V2:G3', 'G3 natural orthogonal'), ('V2:G4', 'G4 random orthogonal'),
                    ('V2:G5', 'G5 remove conflict'), ('V2:G6', 'G6 magnitude-regulated'), ('V2:U4-A', 'U4-A target shift'),
                    ('V2:U4-B', 'U4-B target permutation'), ('V2:U4-C', 'U4-C soft targets'), ('V2:U4-D', 'U4-D feature targets'),
                    ('V2:T1', 'T1 early LR-M natural'), ('V2:T2', 'T2 early LR-M aligned'), ('V2:T3', 'T3 middle LR-M natural'),
                    ('V2:T4', 'T4 middle LR-M aligned'), ('V2:T5', 'T5 middle low-LR natural'), ('V2:T6', 'T6 middle low-LR aligned'),
                    ('V2:HIST-r1', 'HIST-r1 same-seed natural rerun'), ('V2:HIST-r2', 'HIST-r2 same-seed natural rerun')):
        add(dict(experiment=name, metric='final EMA Dice (last epoch)', value=fin(k),
                 delta_vs_ref_points=pts(d_same.get(k, float('nan'))),
                 evidence_class='intervention (75-epoch training; T arms are short branches, compared with REF at their own last epoch)',
                 status=str(E.get(f'Train.status.{k}'))))
    ref_vl = E.get('D.ref_validation_loss', float('nan'))
    for m in ('D0', 'D1', 'D2', 'D3'):
        add(dict(experiment=f'{m} branch (10 epochs from REF epoch 34)', metric='EMA Dice at epoch 44 (endpoint)',
                 value=f4(E.get(f'D.final_ema_dice.{m}')), delta_vs_ref_points=pts(E.get(f'D.delta_vs_ref_same_epoch.{m}')),
                 evidence_class='intervention (real training branch)',
                 status='endpoint reached' if E.get(f'D.endpoint_reached.{m}') == 1 else 'running / pending'))
    if _num(ref_vl):
        add(dict(experiment='REF (own continuation, epoch 44)', metric='validation cross-entropy at epoch 44 (EMA, all voxels)',
                 value=float(ref_vl), evidence_class='observed (measured afterwards on the saved state by the pass V)',
                 status='completed'))
        for m in ('D0', 'D1', 'D2', 'D3'):
            v = E.get(f'D.validation_loss.{m}')
            if _num(v):
                n_low, n_high = E.get(f'D.validation_loss_cases_lower_than_ref.{m}'), E.get(f'D.validation_loss_cases_higher_than_ref.{m}')
                add(dict(experiment=f'{m} branch (epoch-44 state)',
                         metric='validation cross-entropy at epoch 44 (EMA, all voxels); difference to REF on the same cases',
                         value=f'{float(v):.5f}', delta_vs_ref_points=(
                             f'{float(E.get(f"D.validation_loss_delta_vs_ref.{m}")):+.5f} (median '
                             f'{float(E.get(f"D.validation_loss_delta_vs_ref_median.{m}")):+.5f}; {int(n_low)} of '
                             f'{int(n_low) + int(n_high)} cases below REF)'),
                         evidence_class='observed (measured afterwards on the saved state by the pass V; the loop logged no loss)',
                         status='completed'))
    for c in ('ep10', 'ep34', 'ep52', 'ep74'):
        for s, nm in (('L', 'labelled cases'), ('H', 'hidden-GT cases'), ('V', 'validation cases')):
            if _num(E.get(f'A.projection_recovery.{c}.{s}')):
                add(dict(experiment=f'Experiment A ({nm})', metric=f'projection recovery / cosine recovery / norm ratio at {c}',
                         value=f'{f3(E.get(f"A.projection_recovery.{c}.{s}"))} / {f3(E.get(f"A.direction_recovery.{c}.{s}"))} / {f3(E.get(f"A.norm_ratio.{c}.{s}"))}',
                         evidence_class='local (counterfactual decomposition; identities are mathematical)', status='completed'))
        for k, nm in (('U', 'real U'), ('S_held', 'held-out supervised'), ('R_block', 'block-matched random')):
            if _num(E.get(f'B.d_new.{k}.{c}')):
                add(dict(experiment=f'Experiment B ({nm})', metric=f'novelty outside the supervised subspace at {c}',
                         value=f3(E.get(f'B.d_new.{k}.{c}')), evidence_class='local (gradient statistics at a fixed state)', status='completed'))
        for k, nm in (('C1', 'natural U'), ('C3', 'complementary component'), ('C4', 'random'), ('C2', 'in-subspace component'),
                      ('S2', 'held-out supervised batch'), ('X_masked_pl', 'counterfactual masked pseudo'), ('X_full', 'counterfactual full GT')):
            if _num(E.get(f'C.util.{k}.{c}')):
                npos, n = E.get(f'C.util_npos.{k}.{c}', (0, 0))
                v = E.get(f'C.util.{k}.{c}')
                add(dict(experiment=f'Experiment C ({nm})', metric=f'marginal AdamW utility (validation CE) at {c}',
                         value=f'{v:+.6f} ({npos}/{n} groups > 0)' if abs(v) >= 5e-7 else f'{0:.6f} ({npos}/{n} groups > 0)',
                         evidence_class='local (one real AdamW step at a fixed state)',
                         status=('completed' if c != 'ep74' else
                                 'completed; NOT informative: the poly LR is 8e-6 here, every candidate is about 0 and carries no sign')))
    for k in ('g_s', 'g_u', 'u_parallel', 'u_perp', 'random'):
            if _num(E.get(f'G.curvature_s.{k}')):
                add(dict(experiment=f'Experiment G ({k})', metric='local directional supervised curvature at epoch 34 (step eps/100)',
                         value=f3(E.get(f'G.curvature_s.{k}')), evidence_class='local (float64 central finite difference)', status='completed'))
    for pool in ('full2000', 'pool200', 'lpool10'):
        if _num(E.get(f'E.d_new.{pool}')):
            scaled = E.get(f'E.adamw_scaled_utility_ce_mean.{pool}', np.nan)
            if scaled == scaled:
                add(dict(experiment=f'Experiment E ({pool})',
                         metric='novelty D_new / AdamW marginal utility at one common step norm (seed-1026 final state)',
                         value=f'{f3(E.get(f"E.d_new.{pool}"))} / {scaled:+.5f}',
                         evidence_class='local (fixed model; equal-step diagnostic, not an optimizer step of that state)',
                         status='completed'))
            add(dict(experiment=f'Experiment E ({pool})',
                     metric='novelty D_new / AdamW marginal utility at the native final-state step (seed-1026 final state)',
                     value=f'{f3(E.get(f"E.d_new.{pool}"))} / {E.get(f"E.adamw_marginal_utility_ce_mean.{pool}"):+.6f}',
                     evidence_class='local (fixed model; LR 8e-6, every candidate about 0)', status='completed'))
    # trained pool runs (Experiment E, 11.3): validation loss of their saved states, measured by the pass W
    from semi.experiments.sgdyna.reports_a import _w_rows
    w = _w_rows()
    if len(w):
        common = int(w[w['stage'] == 'common epoch']['epoch'].max()) if (w['stage'] == 'common epoch').any() else None
        for stage, label in (('common epoch', f'the common epoch {common} (snapshot; the arms are still training)'),
                             ('later snapshot', 'the next saved epoch of a run that saved no state at the common epoch (snapshot; compared with the first natural run at that epoch)'),
                             ('final', 'the final state of a finished run')):
            x = w[w['stage'] == stage]
            if stage == 'common epoch' and len(x):                 # an earlier snapshot of the common epoch is superseded
                x = x[x['epoch'] == x['epoch'].max()]
            if stage != 'final' and len(x):                        # a finished run is reported at its final state only
                x = x[x['run_status'].astype(str) != 'COMPLETED']
            for r in x.sort_values(['epoch', 'run']).to_dict('records'):
                d = r.get('d_ce_all_mean')
                add(dict(experiment=f'Trained pool run {r["run"]} (seed 1026, epoch {int(r["epoch"])})',
                         metric=f'validation cross-entropy at {label} (EMA, all voxels; pass W)',
                         value=f'{float(r["ce_all_mean"]):.5f}' + ('' if not (d == d) else
                                                                  f' ({float(d):+.5f} against the first natural run on the same '
                                                                  f'{int(r["n_paired"])} cases; {int(r["n_cases_ce_lower_than_natural1"])} cases below it)'),
                         evidence_class='observed (measured afterwards on a saved state by the pass W; the loop logged no validation loss)',
                         status=('completed' if stage == 'final' else 'snapshot taken; the run is still training')))
    # paired differences between the epoch-44 states of the branches (pass V): against the natural anchor D0, D3 against D2
    pr = E.get('D_val_pairs', None)
    pr = pr[pr['model'] == 'ema'] if pr is not None and len(pr) else pd.DataFrame()
    for a, b in (('D1', 'D0'), ('D2', 'D0'), ('D3', 'D0'), ('D3', 'D2')):
        x = pr[(pr['arm_a'] == a) & (pr['arm_b'] == b)] if len(pr) else pr
        if len(x):
            r = x.iloc[0]
            for what, m, md, hi, lo, p in (('validation cross-entropy', r['d_ce_all_mean'], r['d_ce_all_median'], r['n_cases_ce_higher'],
                                            r['n_cases_ce_lower'], r['sign_test_p_ce']),
                                           ('EMA Dice', r['d_dice_mean'], r['d_dice_median'], r['n_cases_dice_higher'],
                                            r['n_cases_dice_lower'], r['sign_test_p_dice'])):
                add(dict(experiment=f'{a} branch against {b} (epoch-44 states)',
                         metric=f'paired difference of the {what} on the same validation cases (pass V)',
                         value=((f'{100 * float(m):+.2f} points (median {100 * float(md):+.2f})' if what == 'EMA Dice'
                                 else f'{float(m):+.5f} (median {float(md):+.5f})')
                                + f'; {int(hi)} case{"s" if int(hi) != 1 else ""} above, {int(lo)} below; sign test p = {float(p):.2g}'),
                         evidence_class='observed on saved states (validation case as the unit; one training seed)', status='completed'))
    # temporal coherence of the saved states (task sheet 13.5, pass T)
    tt = E.get('T_temporal', pd.DataFrame())
    if tt is not None and len(tt):
        dd = tt[tt['level'] == 'displacement']
        ga = tt[tt['level'] == 'gradient_autocorrelation_unlabeled']
        for arm in ('REF', 'D0', 'D1', 'D2', 'D3'):
            x1 = dd[(dd['arm'] == arm) & dd['lagged_update_cosine'].notna()]
            if len(x1):
                add(dict(experiment=f'{arm}: temporal coherence (13.5)',
                         metric='cosine of two consecutive saved parameter displacements (mean over the saved intervals)',
                         value=f'{float(x1["lagged_update_cosine"].mean()):+.3f}', evidence_class='observed (saved states, coarse)',
                         status='completed'))
        xx = E.get('T_cross_arm', pd.DataFrame())
        if xx is not None and len(xx):
            last = xx[xx['epoch_to'] == xx['epoch_to'].max()]
            for r in last[last['arm_b'] == 'REF'].to_dict('records'):
                add(dict(experiment=f'{r["arm_a"]}: temporal coherence (13.5)',
                         metric=(f'cosine of the parameter displacement (epochs {int(r["epoch_from"])}->{int(r["epoch_to"])}) '
                                 'with that of REF over the same epochs / in function space'),
                         value=f'{float(r["param_displacement_cosine"]):+.3f} / {float(r["function_displacement_cosine"]):+.3f}',
                         evidence_class='observed (saved states, coarse)', status='completed'))
    if E.get('G5.removed_energy_ratio.REF') == E.get('G5.removed_energy_ratio.REF'):
        add(dict(experiment='G5 conflict analysis (REF logs)', metric='removed energy ratio / conflict frequency',
                 value=f'{f3(E.get("G5.removed_energy_ratio.REF"))} / {f3(E.get("G5.conflict_frequency.REF"))}',
                 evidence_class='observed (sampled logs)', status='completed'))
    for r in hyp.itertuples():
        add(dict(experiment=f'{r.hypothesis} {r.name}', metric='verdict', value=r.verdict,
                 evidence_class='assessment by the pre-specified rules (section 24)', status='see 24_Hypothesis_Status'))
    return pd.DataFrame(rows)


def build_everything(with_reports=True, with_figures=True, with_excel=True):
    import pandas as pd
    from semi.experiments.sgdyna import drift as DR
    from semi.experiments.sgdyna import evidence as EV
    from semi.experiments.sgdyna import g5_conflict as G5M
    from semi.experiments.sgdyna import hypotheses as H
    from semi.experiments.sgdyna import tables as T
    out = {}
    G5M.main()
    tables = T.build()
    E = EV.collect()
    E['noise'] = DR.noise_rows()
    hyp = H.assess(E)
    hyp.to_csv(os.path.join(C.TABLE_DIR, '24_Hypothesis_Status.csv'), index=False)
    mech = H.mechanisms(E)
    tables['24_Hypothesis_Status'] = pd.concat([hyp, mech.assign(hypothesis='competing mechanism: ' + mech['mechanism'])],
                                               ignore_index=True)
    tables['01_Overview'] = overview(E, hyp, tables)
    write_tables(tables)
    out['tables'] = len(tables)
    if with_excel:
        from semi.experiments.sgdyna import excel as X
        t = dict(tables)
        t['formulas'] = X.formula_map()
        X.main(os.path.join(C.OUT_DIR, 'STRUCTURED_GRADIENT_DYNAMICS_RESULTS.xlsx'), t)
        out['excel'] = 'ok'
    if with_figures:
        from semi.experiments.sgdyna import figures as F
        out['figures'] = F.build_all()
    os.makedirs(REPORT_DIR, exist_ok=True)
    shutil.copy(C.REGISTRY, os.path.join(REPORT_DIR, 'SGDYNA_EXPERIMENT_REGISTRY.yaml'))
    if with_reports:
        from semi.experiments.sgdyna import reports as R
        out['reports'] = R.build_all(E, hyp, tables, REPORT_DIR)
    # a failed figure or report is never silent: it is listed here and makes the run exit with 1
    out['failed'] = [f'{k}: {v}' for group in ('figures', 'reports') for k, v in (out.get(group) or {}).items()
                     if isinstance(v, str) and v.startswith('FAILED')]
    for line in out['failed']:
        print(f'[sgdyna_report] FAILED {line}')
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--g5', action='store_true')
    ap.add_argument('--integrate', action='store_true')
    ap.add_argument('--all', action='store_true')
    ap.add_argument('--no-figures', action='store_true')
    # accepted and ignored: older schedulers appended them to every offline job
    ap.add_argument('--device', default='')
    ap.add_argument('--mem-gb', default='')
    a = ap.parse_args(argv)
    if _has_openpyxl() is False and os.path.exists(BASE_PY) and not a.g5:
        os.execv(BASE_PY, [BASE_PY, __file__] + (argv if argv is not None else sys.argv[1:]))
    try:
        if a.g5:
            from semi.experiments.sgdyna import g5_conflict as G5M
            G5M.main()
            print('[sgdyna_report] G5 conflict tables written')
            return 0
        if a.integrate or a.all:
            res = build_everything(with_reports=a.all, with_figures=a.all and not a.no_figures,
                                   with_excel=True)
            ok = lambda k: sum(1 for v in (res.get(k) or {}).values() if not str(v).startswith('FAILED'))  # noqa: E731
            print(f'[sgdyna_report] done: tables {res["tables"]}, figures {ok("figures")}, reports {ok("reports")}, '
                  f'failed {len(res["failed"])}')
            return 1 if res['failed'] else 0
    except Exception:                                              # noqa: BLE001
        traceback.print_exc()
        return 1
    ap.print_help()
    return 2


if __name__ == '__main__':
    sys.exit(main())
