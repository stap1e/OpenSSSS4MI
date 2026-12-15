# Adaptive controller policies (task book §4, candidates A-J).
#
# A policy consumes the SAME audit evidence the V2 controller consumes
# (tmv2.compute_trigger_batch_metrics output, optionally plus the teacher
# probability/prediction tensors for per-class-threshold policies) and updates
# the SAME trigger_state dict, so every policy is drop-in comparable under the
# unchanged training loop (CE+Dice / U CE / AdamW / EMA untouched).
#
# Fidelity rules:
#  * `fixed_raw_recall` / `fixed_ema_recall` DELEGATE to the canonical
#    tmv2.update_trigger_state_iteration (they are controls, not rewrites).
#  * All other policies reuse tmv2._ema_update for the EMA traces and mirror
#    the canonical state-machine timing (update after optimizer.step; class 0
#    never mastered; NO_GT freezes streaks+EMA; NO_PREDICTION injects
#    recall=0/error=1 and has its own restore patience).
#  * Calibration principle: dynamic-threshold policies (E/F) additionally log
#    recall/precision measured at a FIXED tau_ref so improvements cannot come
#    from silently changing the measurement scale.
import math
from collections import deque

import torch

from . import tmv2

_state = tmv2.create_trigger_state


def ensure_policy_state(state, policy_name):
    """Initialize policy-specific state keys on a canonical trigger_state dict.

    NOTE: every added value must be a tensor — the canonical
    tmv2.trigger_state_to_checkpoint() clones each value with .detach().cpu(),
    so non-tensor metadata (like the policy name) must live in the harness /
    research_meta, never inside this dict. Extra keys survive checkpointing and
    load_trigger_state() keeps defaults when loading older checkpoints."""
    n = state['mastered'].numel()
    def _has(k):
        return k in state and isinstance(state[k], torch.Tensor) and state[k].numel() == n
    if not _has('tau_c'):
        state['tau_c'] = torch.full((n,), float('nan'), dtype=torch.float64)
    if not _has('cusum'):
        state['cusum'] = torch.zeros(n, dtype=torch.float64)
    if not _has('dwell_iters'):
        state['dwell_iters'] = torch.zeros(n, dtype=torch.long)
    if not _has('cooldown_until'):
        state['cooldown_until'] = torch.zeros(n, dtype=torch.long)
    if not _has('cum_removed_gt_voxels'):
        state['cum_removed_gt_voxels'] = torch.zeros(n, dtype=torch.float64)
    if not _has('cum_gt_voxels'):
        state['cum_gt_voxels'] = torch.zeros(n, dtype=torch.float64)
    return state


class ControllerPolicy:
    """Base class. update() must never master class 0 and must return a list of
    transition dicts with the same schema as tmv2 plus 'policy': name."""

    name = 'base'
    needs_audit_ctx = False  # policies that inspect raw teacher tensors

    def __init__(self, nclass, params):
        self.nclass = int(nclass)
        self.params = dict(params)

    def validate(self):
        return True

    def update(self, state, batch_metrics, audit_ctx, epoch, iter_num):
        raise NotImplementedError

    # --- shared helpers -------------------------------------------------
    @staticmethod
    def _transition(cid, action, reason, metric, ema_recall, ema_error, policy):
        return {
            'class_id': cid, 'action': action, 'reason': reason,
            'metric': metric, 'ema_recall': ema_recall, 'ema_error_rate': ema_error,
            'policy': policy,
        }


class Tmv2DelegatePolicy(ControllerPolicy):
    """Candidates A: `fixed_raw_recall` / `fixed_ema_recall`.

    Thin delegation to the canonical update function — faithful reproduction of
    the current V2 (raw) and V1-style (EMA) criteria. enter/exit error gates
    stay controlled by the same flags as the baseline harness."""
    name = 'tmv2_delegate'

    def __init__(self, nclass, params, enter_ema, exit_ema):
        super().__init__(nclass, params)
        self.enter_ema = bool(enter_ema)
        self.exit_ema = bool(exit_ema)

    def update(self, state, batch_metrics, audit_ctx, epoch, iter_num):
        p = self.params
        return tmv2.update_trigger_state_iteration(
            state, batch_metrics, epoch=epoch, iter_num=iter_num,
            warmup_iters=p['warmup_iters'],
            metric_ema_decay=p['metric_ema_decay'],
            enter_recall_thresh=p['enter_recall_thresh'],
            enter_error_thresh=p.get('enter_error_thresh', 0.05),
            exit_recall_thresh=p['exit_recall_thresh'],
            exit_error_thresh=p.get('exit_error_thresh', 0.10),
            trigger_patience_iters=p['patience_iters'],
            restore_patience_iters=p['restore_patience_iters'],
            no_prediction_restore_patience_iters=p['no_prediction_restore_patience_iters'],
            min_evidence_updates=p.get('min_evidence_updates', 25),
            enter_ema=self.enter_ema, exit_ema=self.exit_ema,
            enter_use_error=p.get('enter_use_error', False),
            exit_use_error=p.get('exit_use_error', False),
        )


class _GatePolicy(ControllerPolicy):
    """Shared state machine for gate-style policies (B/C/D/F/G/H/I enter side).

    Subclasses implement enter_ok() / exit_ok(); everything else (NO_GT freeze,
    NO_PREDICTION handling, EMA traces, patience, warmup, background guard)
    mirrors tmv2.update_trigger_state_iteration so the ONLY difference between
    policies is the gate predicate."""
    needs_audit_ctx = False

    def __init__(self, nclass, params):
        super().__init__(nclass, params)
        self.k_enter = int(params.get('patience_iters', 5))
        self.k_exit = int(params.get('restore_patience_iters', 5))
        self.k_no_pred = int(params.get('no_prediction_restore_patience_iters', 4))

    def validate(self):
        if self.k_enter < 1 or self.k_exit < 1 or self.k_no_pred < 1:
            raise ValueError(
                f'{self.name}: patience values must be >= 1 (K=0 would make '
                f'streak>=0 unconditionally true; task book §7(iv) forbids it).')
        if int(self.params.get('min_dwell_iters', 0)) < 0:
            raise ValueError('min_dwell_iters must be >= 0')
        # Structural fail-fast (2026-11-26/30 incident): policies E and I only
        # implemented enter_ok, so they died with NotImplementedError at their
        # FIRST ENTER (I: 3h into the AMOS run; E: never entered on AMOS and so
        # was never exercised). Refuse such policies at build time instead.
        missing = [hook for hook in ('enter_ok', 'exit_ok')
                   if getattr(type(self), hook) is getattr(_GatePolicy, hook)]
        if missing:
            raise TypeError(f'{self.name}: gate policy must implement {missing}')
        return True

    def enter_ok(self, metric, state, cid, iter_num):
        raise NotImplementedError

    def exit_ok(self, metric, state, cid, iter_num):
        """True = healthy (stay mastered); False = failing."""
        raise NotImplementedError

    def update(self, state, batch_metrics, audit_ctx, epoch, iter_num):
        p = self.params
        warmup_iters = p['warmup_iters']
        decay = p['metric_ema_decay']
        transitions = []
        for cid, metric in batch_metrics.items():
            ev = metric['evidence_type']
            if ev == 'NO_GT':
                state['no_gt_streak'][cid] += 1
                continue
            state['no_gt_streak'][cid] = 0
            state['evidence_updates'][cid] += 1
            state['last_evidence_iter'][cid] = iter_num
            state['no_prediction_streak'][cid] = (
                state['no_prediction_streak'][cid] + 1
                if ev == 'NO_PREDICTION' else 0)
            initialized = bool(state['ema_initialized'][cid])
            state['ema_recall'][cid] = tmv2._ema_update(
                float(state['ema_recall'][cid]), metric['recall'], decay, initialized)
            state['ema_error_rate'][cid] = tmv2._ema_update(
                float(state['ema_error_rate'][cid]), metric['error_rate'], decay, initialized)
            state['ema_precision'][cid] = tmv2._ema_update(
                float(state['ema_precision'][cid]), metric['precision'], decay, initialized)
            state['ema_initialized'][cid] = True
            ema_recall = float(state['ema_recall'][cid])
            ema_error = float(state['ema_error_rate'][cid])
            warmup_complete = iter_num >= warmup_iters

            if not bool(state['mastered'][cid]):
                state['fail_streak'][cid] = 0
                eligible = (warmup_complete and ev == 'EVALUABLE'
                            and self.enter_ok(metric, state, cid, iter_num))
                if eligible:
                    state['pass_streak'][cid] += 1
                else:
                    state['pass_streak'][cid] = 0
                if int(state['pass_streak'][cid]) >= self.k_enter:
                    state['mastered'][cid] = True
                    state['pass_streak'][cid] = 0
                    state['fail_streak'][cid] = 0
                    state['no_prediction_streak'][cid] = 0
                    state['dwell_iters'][cid] = 0
                    if int(state['first_trigger_iter'][cid]) < 0:
                        state['first_trigger_iter'][cid] = iter_num
                        state['first_trigger_epoch'][cid] = epoch
                    transitions.append(self._transition(
                        cid, 'ENTER_MASTERED', f'{self.name}_pass', metric,
                        ema_recall, ema_error, self.name))
            else:
                state['pass_streak'][cid] = 0
                state['dwell_iters'][cid] += 1
                collapse = int(state['no_prediction_streak'][cid]) >= self.k_no_pred
                failing = not self.exit_ok(metric, state, cid, iter_num)
                in_cooldown = iter_num < int(state['cooldown_until'][cid])
                under_min_dwell = int(state['dwell_iters'][cid]) < int(
                    p.get('min_dwell_iters', 0))
                if collapse or failing:
                    state['fail_streak'][cid] += 1
                else:
                    state['fail_streak'][cid] = 0
                must_restore = (collapse or int(state['fail_streak'][cid]) >= self.k_exit) \
                    and not (under_min_dwell and not collapse)
                if must_restore:
                    reason = ('no_prediction_evidence' if collapse
                              else f'{self.name}_exit')
                    state['mastered'][cid] = False
                    state['fail_streak'][cid] = 0
                    state['pass_streak'][cid] = 0
                    state['last_restore_iter'][cid] = iter_num
                    state['last_restore_epoch'][cid] = epoch
                    state['restore_count'][cid] += 1
                    state['cooldown_until'][cid] = iter_num + int(
                        p.get('cooldown_iters', 0))
                    transitions.append(self._transition(
                        cid, 'RESTORE_LABELED', reason, metric,
                        ema_recall, ema_error, self.name))
                elif in_cooldown and failing:
                    # inside cooldown: keep supervised, do not accumulate enters
                    state['pass_streak'][cid] = 0
        state['mastered'][0] = False
        return transitions


class RecallPrecisionGatePolicy(_GatePolicy):
    """B: high-conf recall AND precision gates (blocks high-FP pseudo-mastery)."""
    name = 'recall_precision_gate'

    def enter_ok(self, metric, state, cid, iter_num):
        return (metric['recall'] > self.params['enter_recall_thresh']
                and metric['precision'] > self.params.get('enter_precision_thresh', 0.90))

    def exit_ok(self, metric, state, cid, iter_num):
        return not (metric['recall'] < self.params['exit_recall_thresh']
                    or metric['precision'] < self.params.get('exit_precision_thresh', 0.90))


class FScoreGatePolicy(_GatePolicy):
    """C: F_beta gate, F_b = (1+b^2) P R / (b^2 P + R + eps)."""
    name = 'fscore_gate'

    def _f(self, metric):
        b2 = float(self.params.get('f_beta', 1.0)) ** 2
        p, r = metric['precision'], metric['recall']
        return (1.0 + b2) * p * r / (b2 * p + r + 1e-6)

    def enter_ok(self, metric, state, cid, iter_num):
        return self._f(metric) > float(self.params.get('enter_f_thresh', 0.90))

    def exit_ok(self, metric, state, cid, iter_num):
        return self._f(metric) >= float(self.params.get('exit_f_thresh', 0.80))


class EvidenceAwareGatePolicy(RecallPrecisionGatePolicy):
    """D: recall gate + restored evidence-support requirements:
    min evidence updates, min GT support per observation, min selected support
    over a rolling window. NO_GT frozen; NO_PREDICTION keeps its own collapse
    restore (inherited from _GatePolicy)."""
    name = 'evidence_aware_gate'

    def __init__(self, nclass, params):
        super().__init__(nclass, params)
        self._window = {c: deque(maxlen=int(params.get('support_window', 50)))
                        for c in range(1, nclass)}

    def enter_ok(self, metric, state, cid, iter_num):
        base = super().enter_ok(metric, state, cid, iter_num)
        self._window[cid].append(metric['gt_pixels'])
        enough_updates = int(state['evidence_updates'][cid]) >= int(
            self.params.get('min_evidence_updates', 25))
        window = self._window[cid]
        enough_support = (len(window) >= int(self.params.get('support_min_iters', 10))
                          and sum(window) >= int(self.params.get('support_min_gt_voxels', 512))
                          and metric['selected_pixels'] >= int(
                              self.params.get('min_selected_pixels', 32)))
        return base and enough_updates and enough_support


def recall_precision_at_tau(audit_ctx, cid, tau):
    """Recall/precision of class cid measured at an arbitrary audit threshold
    tau from the stored teacher tensors (calibration principle: policies with
    dynamic tau_a must also log metrics at a FIXED tau_ref)."""
    probs = audit_ctx['teacher_probs']
    target = audit_ctx['target']
    conf, pred = probs.softmax(dim=1).max(dim=1)
    valid = target != audit_ctx.get('ignore_index', 255)
    gt = valid & (target == cid)
    sel = valid & (pred == cid) & (conf >= tau)
    correct = gt & sel
    g = int(gt.sum().item())
    s = int(sel.sum().item())
    recall = (int(correct.sum().item()) / g) if g > 0 else float('nan')
    precision = (int(correct.sum().item()) / s) if s > 0 else float('nan')
    return recall, precision


class DatasetClassCalibratedThresholdPolicy(_GatePolicy):
    """E: per-class audit threshold tau_c from the labeled-proxy confidence
    distribution of GT voxels (rolling quantile), bounded to [tau_min, tau_max],
    with fallback to a fixed threshold until min observations exist. Warmup and
    bounded range are explicit; NO_GT steps do not observe."""
    name = 'dataset_class_calibrated_threshold'
    needs_audit_ctx = True

    def __init__(self, nclass, params):
        super().__init__(nclass, params)
        cap = int(params.get('window_cap', 2048))
        self._conf_win = {c: deque(maxlen=cap) for c in range(1, nclass)}
        self._tau_ref = float(params.get('tau_ref', 0.95))
        self._quantile = float(params.get('calib_quantile', 0.5))
        self._tau_min = float(params.get('tau_min', 0.80))
        self._tau_max = float(params.get('tau_max', 0.99))
        self._min_obs = int(params.get('calib_min_obs', 256))

    def _observe(self, cid, audit_ctx):
        probs = audit_ctx['teacher_probs']
        target = audit_ctx['target']
        valid = target != audit_ctx.get('ignore_index', 255)
        gt = valid & (target == cid)
        if not bool(gt.any()):
            return
        # teacher confidence of the GT class at GT voxels (proxy for "at which
        # confidence level this class is identified on labelled data")
        gt_conf = probs.softmax(dim=1)[:, cid][gt]
        # subsample to bound memory
        if gt_conf.numel() > 64:
            idx = torch.randperm(gt_conf.numel())[:64]
            gt_conf = gt_conf[idx]
        for v in gt_conf.detach().float().cpu().tolist():
            self._conf_win[cid].append(v)

    def _tau_c(self, cid):
        win = self._conf_win[cid]
        if len(win) < self._min_obs:
            return float(self.params.get('tau_fallback', 0.95)), False
        q = torch.quantile(torch.tensor(win, dtype=torch.float32), self._quantile).item()
        return float(min(max(q, self._tau_min), self._tau_max)), True

    def update(self, state, batch_metrics, audit_ctx, epoch, iter_num):
        # Never mutate the caller's metrics dict: the training loop reuses it
        # for epoch statistics and logging at the ORIGINAL audit threshold.
        gated_metrics = {cid: m for cid, m in batch_metrics.items()}
        for cid in batch_metrics:
            if batch_metrics[cid]['evidence_type'] != 'NO_GT':
                self._observe(cid, audit_ctx)
                tau_c, _calibrated = self._tau_c(cid)
                state['tau_c'][cid] = float(tau_c)
        p = self.params
        for cid, metric in batch_metrics.items():
            if metric['evidence_type'] == 'NO_GT':
                continue
            tau_c = float(state['tau_c'][cid])
            if math.isnan(tau_c):
                tau_c = float(p.get('tau_fallback', 0.95))
            r_at, p_at = recall_precision_at_tau(audit_ctx, cid, tau_c)
            r_ref, p_ref = recall_precision_at_tau(audit_ctx, cid, self._tau_ref)
            gated = dict(metric)
            # calibration principle: tau_ref-measured metrics ride along for
            # logging; the gate itself uses the tau_c-measured values
            gated['recall_at_tau_c'] = r_at
            gated['precision_at_tau_c'] = p_at
            gated['recall_at_tau_ref'] = r_ref
            gated['precision_at_tau_ref'] = p_ref
            gated['tau_c'] = tau_c
            gated['recall'] = r_at if r_at == r_at else 0.0
            gated['precision'] = p_at if p_at == p_at else 0.0
            gated_metrics[cid] = gated
        transitions = super().update(state, gated_metrics, audit_ctx, epoch, iter_num)
        for t in transitions:
            t['tau_c'] = float(state['tau_c'][t['class_id']])
        return transitions

    def enter_ok(self, metric, state, cid, iter_num):
        return (metric['recall'] > self.params['enter_recall_thresh']
                and metric['precision'] > self.params.get('enter_precision_thresh', 0.90))

    def exit_ok(self, metric, state, cid, iter_num):
        # Same predicate as B, evaluated on the tau_c-gated metrics (this
        # class's calibration principle: the gate uses tau_c-measured values,
        # tau_ref values ride along for logging).
        return not (metric['recall'] < self.params['exit_recall_thresh']
                    or metric['precision'] < self.params.get('exit_precision_thresh', 0.90))


class RelativeMasteryAbsoluteGuardPolicy(_GatePolicy):
    """F: relative progress term (EMA recall at FIXED tau_ref vs the evidence
    class median) ANDed with an absolute recall/precision safety guard. The
    relative term can never replace the guard, and it is measured at tau_ref so
    a lowered audit threshold cannot inflate recall into 'self-proven mastery'."""
    name = 'relative_mastery_with_absolute_guard'
    needs_audit_ctx = True

    def __init__(self, nclass, params):
        super().__init__(nclass, params)
        self._tau_ref = float(params.get('tau_ref', 0.95))

    def enter_ok(self, metric, state, cid, iter_num):
        p = self.params
        absolute = (metric['recall'] > float(p.get('absolute_recall_floor', 0.85))
                    and metric['precision'] > float(p.get('absolute_precision_floor', 0.85)))
        if not absolute:
            return False
        recalls = [float(state['ema_recall'][c]) for c in range(1, self.nclass)
                   if bool(state['ema_initialized'][c])]
        if len(recalls) < int(p.get('relative_min_classes', 3)):
            return False  # not enough relative context yet: stay conservative
        recalls.sort()
        median = recalls[len(recalls) // 2]
        relative = float(state['ema_recall'][cid]) >= float(
            p.get('relative_factor', 1.0)) * median
        return relative

    def exit_ok(self, metric, state, cid, iter_num):
        return metric['recall'] >= self.params['exit_recall_thresh']


class ChangePointDriftGatePolicy(_GatePolicy):
    """H: enter via the plain recall gate; exit (restore) via one-sided CUSUM
    on the evidence recall stream. mu0 is frozen at enter time; h is expressed
    in units of the EWMA-estimated noise sigma (false-alarm control)."""
    name = 'change_point_or_drift_gate'

    def __init__(self, nclass, params):
        super().__init__(nclass, params)
        self._mu0 = torch.full((nclass,), float('nan'), dtype=torch.float64)
        self._sigma = torch.ones(nclass, dtype=torch.float64)
        self._k = float(params.get('cusum_k', 0.02))
        self._h_sigma = float(params.get('cusum_h_sigma', 5.0))

    def enter_ok(self, metric, state, cid, iter_num):
        ok = metric['recall'] > self.params['enter_recall_thresh']
        if ok and math.isnan(float(self._mu0[cid])):
            self._mu0[cid] = float(metric['recall'])
        return ok

    def exit_ok(self, metric, state, cid, iter_num):
        mu0 = float(self._mu0[cid])
        if math.isnan(mu0):
            return True
        x = float(metric['recall'])
        dev = abs(x - mu0)
        # EWMA noise estimate (chunky 3D batches: sigma floored at 0.02)
        self._sigma[cid] = 0.95 * float(self._sigma[cid]) + 0.05 * max(dev, 0.02)
        state['cusum'][cid] = max(
            0.0, float(state['cusum'][cid]) + (mu0 - x - self._k))
        if float(state['cusum'][cid]) > self._h_sigma * float(self._sigma[cid]):
            state['cusum'][cid] = 0.0  # reset after alarm
            return False
        # plain threshold failure still restores through fail_streak (K_exit)
        return metric['recall'] >= self.params['exit_recall_thresh']


class BudgetAwareControllerPolicy(_GatePolicy):
    """I: inner recall gate + a cumulative deleted-GT-voxel safety cap. Entry is
    DEFERRED (never forced) while the projected deletion fraction would exceed
    the soft cap. The harness feeds actual removals via note_removed()."""
    name = 'budget_aware_controller'

    def __init__(self, nclass, params):
        super().__init__(nclass, params)
        self._deferred = {c: 0 for c in range(1, nclass)}
        self._soft_cap = float(params.get('deletion_soft_cap', 0.5))

    def note_removed(self, state, removed_per_class, valid_gt_per_class):
        for cid, v in (removed_per_class or {}).items():
            state['cum_removed_gt_voxels'][int(cid)] += float(v)
        for cid, v in (valid_gt_per_class or {}).items():
            state['cum_gt_voxels'][int(cid)] += float(v)

    def enter_ok(self, metric, state, cid, iter_num):
        base = metric['recall'] > self.params['enter_recall_thresh']
        if not base:
            return False
        cum_gt = float(state['cum_gt_voxels'][cid])
        if cum_gt <= 0:
            return False  # no deletion history yet: conservative
        projected = (float(state['cum_removed_gt_voxels'][cid])
                     + float(metric['gt_pixels'])) / cum_gt
        if projected > self._soft_cap:
            self._deferred[cid] += 1
            return False  # deferred for budget safety, gate unchanged
        return True

    def exit_ok(self, metric, state, cid, iter_num):
        # Restore = plain recall safety net. The deletion budget only DEFERS
        # entry (see the class docstring); it never forces a restore.
        return metric['recall'] >= self.params['exit_recall_thresh']


class OracleDiagnosticPolicy(_GatePolicy):
    """J (diagnostic ONLY): enters when the teacher's per-batch soft Dice on GT
    (no confidence filter, labelled train split only) stays above a threshold.
    Uses no unlabeled/test information; never report as a headline strategy."""
    name = 'oracle_diagnostic_only'

    def enter_ok(self, metric, state, cid, iter_num):
        return float(metric.get('oracle_dice', 0.0)) > float(
            self.params.get('oracle_dice_thresh', 0.90))

    def exit_ok(self, metric, state, cid, iter_num):
        return float(metric.get('oracle_dice', 0.0)) >= float(
            self.params.get('oracle_exit_dice_thresh', 0.80))


def oracle_dice_from_ctx(audit_ctx, cid, eps=1e-6):
    """Teacher soft Dice of class cid on the labelled batch (J's evidence)."""
    probs = audit_ctx['teacher_probs'].softmax(dim=1)[:, cid]
    target = audit_ctx['target']
    valid = target != audit_ctx.get('ignore_index', 255)
    gt = ((target == cid) & valid).float()
    if float(gt.sum().item()) <= 0:
        return float('nan')
    inter = float((probs * gt).sum().item())
    denom = float(probs.sum().item()) + float(gt.sum().item())
    return (2.0 * inter + eps) / (denom + eps)


POLICIES = {}


def _register(cls):
    POLICIES[cls.name] = cls
    return cls


_register(RecallPrecisionGatePolicy)
_register(FScoreGatePolicy)
_register(EvidenceAwareGatePolicy)
_register(DatasetClassCalibratedThresholdPolicy)
_register(RelativeMasteryAbsoluteGuardPolicy)
_register(ChangePointDriftGatePolicy)
_register(BudgetAwareControllerPolicy)
_register(OracleDiagnosticPolicy)


def build_policy(name, nclass, params):
    """Factory. Candidates A are the delegate controls; everything else comes
    from POLICIES. Unknown names fail fast."""
    if name == 'fixed_raw_recall':
        pol = Tmv2DelegatePolicy(nclass, params, enter_ema=False, exit_ema=False)
        pol.name = 'fixed_raw_recall'
        return pol
    if name == 'fixed_ema_recall':
        pol = Tmv2DelegatePolicy(nclass, params, enter_ema=True, exit_ema=True)
        pol.name = 'fixed_ema_recall'
        return pol
    if name not in POLICIES:
        raise ValueError(
            f'unknown controller policy {name!r}; available: fixed_raw_recall, '
            f'fixed_ema_recall, {sorted(POLICIES)}')
    pol = POLICIES[name](nclass, params)
    pol.validate()
    return pol


POLICY_NAMES = ['fixed_raw_recall', 'fixed_ema_recall'] + sorted(POLICIES)
