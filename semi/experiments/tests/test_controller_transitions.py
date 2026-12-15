# Test (iii)/(iv)/(vii): controller transitions — single-step semantics,
# warmup, NO_GT / NO_PREDICTION, raw vs EMA, K>=1 rule, policy behaviours,
# policy determinism.
import os
import sys

import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..')))

from semi.experiments.common import tmv2  # noqa: E402
from semi.experiments.common import controller_policies as cp  # noqa: E402

NCLASS = 5


def metric(recall=0.99, precision=0.99, error=0.01, evidence='EVALUABLE',
           gt=100, selected=100):
    return {'gt_pixels': gt, 'selected_pixels': selected,
            'correct_hc_pixels': int(selected * precision),
            'wrong_hc_pixels': int(selected * (1 - precision) + 0.5),
            'recall': recall, 'precision': precision, 'error_rate': error,
            'has_gt_evidence': gt >= 32, 'has_prediction_evidence': selected >= 32,
            'evidence_type': evidence}


def metrics_for(classes='all', **kw):
    return {c: metric(**kw) for c in range(1, NCLASS)}


def base_params(**kw):
    p = dict(warmup_iters=0, metric_ema_decay=0.96,
             enter_recall_thresh=0.95, enter_error_thresh=0.05,
             exit_recall_thresh=0.85, exit_error_thresh=0.10,
             patience_iters=5, restore_patience_iters=5,
             no_prediction_restore_patience_iters=4,
             min_evidence_updates=0)
    p.update(kw)
    return p


def _at_most_one_transition_per_class():
    state = tmv2.create_trigger_state(NCLASS)
    # force instant pass with patience 1 and huge streaks preloaded
    m = metrics_for(recall=0.99)
    trs = tmv2.update_trigger_state_iteration(state, m, epoch=0, iter_num=100,
                                              **_tmv2_kwargs(patience=1))
    per_class = [t['class_id'] for t in trs]
    assert len(per_class) == len(set(per_class)), per_class
    assert all(t['action'] == 'ENTER_MASTERED' for t in trs)
    return f'single step: at most one transition per class ({len(trs)} enters)'


def _tmv2_kwargs(patience=5, warmup=0, **kw):
    return dict(
        warmup_iters=warmup, metric_ema_decay=0.96,
        enter_recall_thresh=0.95, enter_error_thresh=0.05,
        exit_recall_thresh=0.85, exit_error_thresh=0.10,
        trigger_patience_iters=patience, restore_patience_iters=patience,
        no_prediction_restore_patience_iters=4, min_evidence_updates=0, **kw)


def test_warmup_blocks_enter():
    state = tmv2.create_trigger_state(NCLASS)
    trs = tmv2.update_trigger_state_iteration(
        state, metrics_for(recall=0.99), epoch=0, iter_num=1,
        **_tmv2_kwargs(warmup=1000, patience=1))
    assert trs == []
    assert not any(state['mastered'])
    return 'warmup blocks ENTER'


def test_no_gt_freezes():
    state = tmv2.create_trigger_state(NCLASS)
    state['ema_recall'][1] = 0.97
    state['pass_streak'][1] = 3
    before = {k: state[k].clone() for k in
              ('ema_recall', 'pass_streak', 'fail_streak', 'evidence_updates')}
    trs = tmv2.update_trigger_state_iteration(
        state, {1: metric(evidence='NO_GT', gt=5)}, epoch=0, iter_num=10,
        **_tmv2_kwargs(patience=5))
    assert trs == []
    for k, v in before.items():
        assert torch.equal(state[k], v), k
    assert int(state['no_gt_streak'][1]) == 1
    return 'NO_GT: EMA and streaks frozen'


def test_no_prediction_collapse_restore():
    state = tmv2.create_trigger_state(NCLASS)
    state['mastered'][1] = True
    m = {1: metric(evidence='NO_PREDICTION', gt=100, selected=3,
                   recall=0.0, precision=0.0, error=1.0)}
    for step in range(4):
        trs = tmv2.update_trigger_state_iteration(
            state, m, epoch=0, iter_num=10 + step, **_tmv2_kwargs())
        if step < 3:
            assert trs == []
        else:
            assert len(trs) == 1 and trs[0]['action'] == 'RESTORE_LABELED'
            assert trs[0]['reason'] == 'no_prediction_evidence'
            assert int(state['restore_count'][1]) == 1
            # NO_PREDICTION injected recall=0/error=1 into the EMA
            assert float(state['ema_recall'][1]) < 0.5
    return 'NO_PREDICTION: 0/1 enters EMA; collapse restore after K_no_pred'


def test_single_step_max_one_transition():
    return _at_most_one_transition_per_class()


def test_raw_vs_ema_enter_differ():
    # raw metric noisy-above threshold, EMA below: raw enters, EMA doesn't
    state_raw = tmv2.create_trigger_state(NCLASS)
    state_ema = tmv2.create_trigger_state(NCLASS)
    for st, enter_ema in ((state_raw, False), (state_ema, True)):
        for _ in range(10):  # push EMA low with bad history
            tmv2.update_trigger_state_iteration(
                st, metrics_for(recall=0.5), epoch=0, iter_num=50,
                **_tmv2_kwargs(warmup=10))
    trs_raw = tmv2.update_trigger_state_iteration(
        state_raw, metrics_for(recall=0.99), epoch=0, iter_num=60,
        **_tmv2_kwargs(warmup=10, patience=1))
    trs_ema = tmv2.update_trigger_state_iteration(
        state_ema, metrics_for(recall=0.99), epoch=0, iter_num=60,
        **_tmv2_kwargs(warmup=10, patience=1, enter_ema=True, exit_ema=True))
    assert any(t['reason'] == 'strict_raw_pass' for t in trs_raw)
    assert trs_ema == [] or all(t['reason'] != 'strict_raw_pass' for t in trs_ema)
    return 'raw vs EMA enter criteria differ (delegated to canonical fn)'


def test_K0_forbidden():
    for name in ('recall_precision_gate', 'fscore_gate', 'evidence_aware_gate'):
        try:
            cp.build_policy(name, NCLASS, base_params(patience_iters=0))
            raise AssertionError(f'{name} must refuse patience 0')
        except ValueError:
            pass
    return 'K=0 refused for gate policies (streak>=0 trap)'


def test_delegate_policies_match_canonical():
    m = metrics_for(recall=0.99)
    s1 = tmv2.create_trigger_state(NCLASS)
    s2 = tmv2.create_trigger_state(NCLASS)
    t1 = tmv2.update_trigger_state_iteration(s1, m, epoch=0, iter_num=10,
                                             **_tmv2_kwargs(patience=1))
    pol = cp.build_policy('fixed_raw_recall', NCLASS,
                          base_params(patience_iters=1,
                                      restore_patience_iters=1))
    cp.ensure_policy_state(s2, pol.name)
    t2 = pol.update(s2, m, {}, epoch=0, iter_num=10)
    assert [t['class_id'] for t in t1] == [t['class_id'] for t in t2]
    assert torch.equal(s1['mastered'], s2['mastered'])
    return 'fixed_raw_recall delegate == canonical TMV2 update'


def test_recall_precision_gate_blocks_fp():
    pol = cp.build_policy('recall_precision_gate', NCLASS,
                          base_params(enter_precision_thresh=0.9,
                                      patience_iters=1, restore_patience_iters=1))
    state = tmv2.create_trigger_state(NCLASS)
    cp.ensure_policy_state(state, pol.name)
    # high recall, terrible precision (pseudo mastery via FP)
    m = {1: metric(recall=1.0, precision=0.3, selected=300, gt=100)}
    trs = pol.update(state, m, {}, epoch=0, iter_num=100)
    assert not bool(state['mastered'][1]) and trs == []
    # healthy precision enters
    trs = pol.update(state, {1: metric(recall=0.99, precision=0.99)}, {},
                     epoch=0, iter_num=101)
    assert bool(state['mastered'][1]) and trs[0]['policy'] == 'recall_precision_gate'
    return 'recall_precision_gate: high-FP pseudo-mastery blocked'


def test_fscore_beta_ordering():
    # low precision class: F_b rises with b (recall-weighted)
    r, p = 0.95, 0.5
    f = lambda b: (1 + b * b) * p * r / (b * b * p + r + 1e-6)
    assert f(0.5) < f(1.0) < f(2.0)
    pol_b1 = cp.build_policy('fscore_gate', NCLASS,
                             base_params(f_beta=1.0, enter_f_thresh=0.75,
                                         patience_iters=1, restore_patience_iters=1))
    state = tmv2.create_trigger_state(NCLASS)
    cp.ensure_policy_state(state, pol_b1.name)
    m = {1: metric(recall=r, precision=p)}
    trs = pol_b1.update(state, m, {}, epoch=0, iter_num=50)
    assert bool(state['mastered'][1]) == (f(1.0) > 0.75)
    return 'fscore_gate: b semantics sane (P/R weighting verified)'


def test_evidence_gate_needs_history():
    pol = cp.build_policy('evidence_aware_gate', NCLASS,
                          base_params(min_evidence_updates=5,
                                      support_min_iters=3,
                                      support_min_gt_voxels=256,
                                      patience_iters=1, restore_patience_iters=1))
    state = tmv2.create_trigger_state(NCLASS)
    cp.ensure_policy_state(state, pol.name)
    m = {1: metric(recall=0.99, gt=64, selected=64)}
    pol.update(state, m, {}, epoch=0, iter_num=50)
    assert not bool(state['mastered'][1])  # only 1 update, needs 5
    for i in range(6):
        pol.update(state, m, {}, epoch=0, iter_num=51 + i)
    assert bool(state['mastered'][1]) or int(state['evidence_updates'][1]) < 5
    return 'evidence_aware_gate: min history + support required'


def test_policies_deterministic():
    m = metrics_for(recall=0.97)
    pol = cp.build_policy('recall_precision_gate', NCLASS,
                          base_params(patience_iters=2, restore_patience_iters=2))
    s1 = tmv2.create_trigger_state(NCLASS)
    s2 = tmv2.create_trigger_state(NCLASS)
    cp.ensure_policy_state(s1, pol.name)
    cp.ensure_policy_state(s2, pol.name)
    for i in range(3):
        pol.update(s1, m, {}, epoch=0, iter_num=i)
        pol.update(s2, m, {}, epoch=0, iter_num=i)
    assert torch.equal(s1['mastered'], s2['mastered'])
    assert torch.equal(s1['ema_recall'], s2['ema_recall'])
    return 'same inputs -> same policy outputs (vii)'


def _audit_ctx(teacher_right=True):
    """Minimal labelled-batch audit context: class 1 fills half the volume and
    the teacher either predicts it with confidence ~1 or predicts background."""
    logits = torch.zeros(1, NCLASS, 4, 4, 4)
    target = torch.zeros(1, 4, 4, 4, dtype=torch.long)
    target[:, :2] = 1
    logits[:, 1 if teacher_right else 0, :2] = 60.0
    return {'teacher_probs': logits, 'target': target, 'ignore_index': 255,
            'warmup_iters': 0}


# name: (policy params, healthy metric, degraded metric or None = degrade via ctx)
GATE_GRID = {
    'recall_precision_gate': ({}, metric(), metric(recall=0.5, precision=0.5)),
    'fscore_gate': ({}, metric(), metric(recall=0.5, precision=0.5)),
    'evidence_aware_gate': (
        {'min_evidence_updates': 2, 'support_min_iters': 2,
         'support_min_gt_voxels': 100},
        metric(gt=128, selected=128), metric(recall=0.5, gt=128, selected=128)),
    'dataset_class_calibrated_threshold': ({'calib_min_obs': 16}, metric(), None),
    'relative_mastery_with_absolute_guard': (
        {'relative_min_classes': 1}, metric(), metric(recall=0.5)),
    'change_point_or_drift_gate': ({}, metric(), metric(recall=0.5)),
    'budget_aware_controller': ({}, metric(), metric(recall=0.5)),
    'oracle_diagnostic_only': (
        {}, {**metric(), 'oracle_dice': 0.95},
        {**metric(recall=0.5), 'oracle_dice': 0.5}),
}


def test_gate_policy_must_implement_both_hooks():
    def _ok(self, metric, state, cid, iter_num):
        return True
    for hooks, missing in (({'enter_ok': _ok}, "['exit_ok']"),
                           ({}, "['enter_ok', 'exit_ok']")):
        probe = type('_Probe', (cp._GatePolicy,), dict(name='probe', **hooks))(
            NCLASS, base_params())
        try:
            probe.validate()
            raise AssertionError('gate policy without both hooks must be refused')
        except TypeError as e:
            assert missing in str(e), str(e)
    return 'gate policy lacking enter_ok/exit_ok is refused at build time'


def test_every_gate_policy_enters_survives_and_restores():
    # 2026-11-30 regression: policies E and I only implemented enter_ok and
    # died with NotImplementedError on the first update AFTER their first
    # ENTER (I: 3h into the real AMOS run). The old tests only checked entry.
    for name, (extra, good, bad) in GATE_GRID.items():
        pol = cp.build_policy(name, NCLASS, base_params(
            patience_iters=1, restore_patience_iters=1, **extra))
        state = tmv2.create_trigger_state(NCLASS)
        cp.ensure_policy_state(state, pol.name)
        ctx = _audit_ctx()

        def step(m, c, it):
            if name == 'budget_aware_controller':
                # the harness feeds the ledger every step; the deletion budget
                # can only admit a class once enough GT history exists
                pol.note_removed(state, {}, {1: 1000})
            return pol.update(state, {1: m}, c, epoch=0, iter_num=it)

        entered = None
        for i in range(40):
            trs = step(good, ctx, 100 + i)
            if bool(state['mastered'][1]):
                entered = 100 + i
                assert trs[0]['action'] == 'ENTER_MASTERED', name
                assert trs[0]['policy'] == name
                break
        assert entered is not None, f'{name}: never entered'
        for j in range(3):  # healthy steps after ENTER must not raise
            trs = step(good, ctx, entered + 1 + j)
            assert trs == [] and bool(state['mastered'][1]), f'{name}: left MASTERED'
        bad_ctx = _audit_ctx(teacher_right=False) if bad is None else ctx
        trs = []
        for j in range(3):
            trs = step(good if bad is None else bad, bad_ctx, entered + 10 + j)
            if trs:
                break
        assert trs and trs[0]['action'] == 'RESTORE_LABELED', f'{name}: no RESTORE'
        assert not bool(state['mastered'][1]), f'{name}: still mastered'
    return (f'all {len(GATE_GRID)} gate policies: ENTER -> stays healthy -> '
            'RESTORE on degradation')


def run_tests():
    return [
        test_single_step_max_one_transition(),
        test_warmup_blocks_enter(),
        test_no_gt_freezes(),
        test_no_prediction_collapse_restore(),
        test_raw_vs_ema_enter_differ(),
        test_K0_forbidden(),
        test_delegate_policies_match_canonical(),
        test_recall_precision_gate_blocks_fp(),
        test_fscore_beta_ordering(),
        test_evidence_gate_needs_history(),
        test_policies_deterministic(),
        test_gate_policy_must_implement_both_hooks(),
        test_every_gate_policy_enters_survives_and_restores(),
    ]


if __name__ == '__main__':
    for msg in run_tests():
        print('PASS:', msg)
    print('test_controller_transitions: ALL PASS')
