# The ten report files of Research Task SGDyna. Nothing is hand-written at
# report time beyond the fixed wording of the designs: every number is read
# from the run directories, the offline CSVs and the logs by `sgdyna_report.py`.
import os

REPORTS = ('SGDYNA_QUEUE_REORGANIZATION.md', 'SGDYNA_ALGORITHM_SPECIFICATION.md', 'SGDYNA_EXPERIMENT_REGISTRY.yaml',
           'SGDYNA_COUNTERFACTUAL_SUPERVISION_REPORT.md', 'SGDYNA_GRADIENT_DIVERSITY_REPORT.md',
           'SGDYNA_OPTIMIZER_UTILITY_REPORT.md', 'SGDYNA_DRIFT_DIFFUSION_REPORT.md', 'SGDYNA_FUNCTION_SPACE_REPORT.md',
           'SGDYNA_FINAL_RESEARCH_REPORT.md', 'SGDYNA_NEXT_ALGORITHM_PROPOSAL.md')


def build_all(E, hyp, tables, report_dir):
    from semi.experiments.sgdyna import reports_a as A
    from semi.experiments.sgdyna import reports_b as B
    E = dict(E)
    E['hyp'] = hyp
    docs = {
        'SGDYNA_QUEUE_REORGANIZATION.md': lambda: A.queue_report(),
        'SGDYNA_ALGORITHM_SPECIFICATION.md': lambda: A.spec_report(),
        'SGDYNA_COUNTERFACTUAL_SUPERVISION_REPORT.md': lambda: A.counterfactual_report(E),
        'SGDYNA_GRADIENT_DIVERSITY_REPORT.md': lambda: A.diversity_report(E),
        'SGDYNA_OPTIMIZER_UTILITY_REPORT.md': lambda: B.utility_report(E),
        'SGDYNA_DRIFT_DIFFUSION_REPORT.md': lambda: B.drift_report(E),
        'SGDYNA_FUNCTION_SPACE_REPORT.md': lambda: B.function_report(E),
        'SGDYNA_FINAL_RESEARCH_REPORT.md': lambda: B.final_report(E, tables),
        'SGDYNA_NEXT_ALGORITHM_PROPOSAL.md': lambda: B.proposal_report(E),
    }
    out = {}
    os.makedirs(report_dir, exist_ok=True)
    for name, fn in docs.items():
        try:
            text = fn()
            with open(os.path.join(report_dir, name), 'w') as fh:
                fh.write(text)
            out[name] = f'{len(text)} chars'
        except Exception as exc:                              # noqa: BLE001  (one report must not block the others)
            import traceback
            traceback.print_exc()
            out[name] = f'FAILED: {type(exc).__name__}: {exc}'
    return out
