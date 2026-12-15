# Phase 4 — adaptive / falsifiable controller candidates (task book §6).
#
# Same loop, same CE+Dice, same U CE, same optimizer (train_core.run_training):
# ONLY the ENTER/EXIT policy changes, selected by --controller_policy:
#   fixed_raw_recall | fixed_ema_recall      canonical V2/V1 criteria (controls,
#                                          delegated to tmv2.update_trigger_state_iteration)
#   recall_precision_gate                   B: recall AND precision dual gates
#   fscore_gate                             C: F_b gate (--f_beta, --enter_f_thresh)
#   evidence_aware_gate                     D: restored evidence-support gates
#   dataset_class_calibrated_threshold      E: per-class tau_c from labelled-proxy
#                                          confidence quantiles (bounded, fallback,
#                                          tau_ref metrics always logged)
#   relative_mastery_with_absolute_guard    F: relative progress ANDed with an
#                                          absolute recall/precision floor
#   change_point_or_drift_gate              H: CUSUM restore with noise control
#   budget_aware_controller                 I: recall gate + deletion soft cap
#   oracle_diagnostic_only                  J: labelled-batch teacher Dice oracle
#                                          (DIAGNOSTIC ONLY, never headline)
#
# Calibration principles encoded:
#   * tau_a (audit) and tau_u (pseudo-label) are INDEPENDENT: this entry never
#     touches cfg.conf_thresh / pseudo-label selection;
#   * policies with dynamic tau_a additionally measure recall/precision at a
#     fixed --tau_ref for logging (metrics at tau_ref ride in transition events
#     and per_class_epoch.csv);
#   * no policy may lower its gate to force triggering; no-trigger outcomes are
#     reported as first-class results (INACTIVE_CONTROLLER in the summary).
#
# Usage:
#   python semi/experiments/train_adaptive_controller.py --cli_dataset AMOS240 \
#     --controller_policy recall_precision_gate --enter_precision_thresh 0.85 \
#     --trigger_enter_recall_thresh 0.90 --loss_u_weight 1.0 --seed 1024 \
#     --device cuda:0 --checkpoint_path .../TM_Mechanism_V2 --exp policy_B_amos
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from semi.experiments.common import controller_policies as CP
from semi.experiments.common import tmv2
from semi.experiments.common.train_core import (ResearchHarness, add_research_args,
                                                research_main)

from utils.classes import CLASSES  # noqa: E402


def add_policy_args(parser):
    g = parser.add_argument_group('adaptive controller')
    g.add_argument('--controller_policy', type=str, default='fixed_raw_recall',
                   choices=list(CP.POLICY_NAMES))
    g.add_argument('--tau_ref', type=float, default=0.95,
                   help='FIXED audit threshold at which recall/precision are '
                        'additionally measured for dynamic-tau policies.')
    # B
    g.add_argument('--enter_precision_thresh', type=float, default=0.90)
    g.add_argument('--exit_precision_thresh', type=float, default=0.90)
    # C
    g.add_argument('--f_beta', type=float, default=1.0,
                   help='F_b beta; b<1 precision-weighted, b>1 recall-weighted.')
    g.add_argument('--enter_f_thresh', type=float, default=0.90)
    g.add_argument('--exit_f_thresh', type=float, default=0.80)
    # D
    g.add_argument('--support_window', type=int, default=50)
    g.add_argument('--support_min_iters', type=int, default=10)
    g.add_argument('--support_min_gt_voxels', type=int, default=512)
    # E
    g.add_argument('--calib_quantile', type=float, default=0.5)
    g.add_argument('--tau_min', type=float, default=0.80)
    g.add_argument('--tau_max', type=float, default=0.99)
    g.add_argument('--calib_min_obs', type=int, default=256)
    g.add_argument('--tau_fallback', type=float, default=0.95)
    # F
    g.add_argument('--absolute_recall_floor', type=float, default=0.85)
    g.add_argument('--absolute_precision_floor', type=float, default=0.85)
    g.add_argument('--relative_factor', type=float, default=1.0)
    g.add_argument('--relative_min_classes', type=int, default=3)
    # G
    g.add_argument('--min_dwell_iters', type=int, default=0)
    g.add_argument('--cooldown_iters', type=int, default=0)
    # H
    g.add_argument('--cusum_k', type=float, default=0.02)
    g.add_argument('--cusum_h_sigma', type=float, default=5.0)
    # I
    g.add_argument('--deletion_soft_cap', type=float, default=0.5)
    # J (diagnostic only). 2026-11-26: these two were missing, so every J launch
    # died in argparse ("unrecognized arguments") before creating its run dir.
    g.add_argument('--oracle_dice_thresh', type=float, default=0.90)
    g.add_argument('--oracle_exit_dice_thresh', type=float, default=0.80)
    return parser


class AdaptiveHarness(ResearchHarness):
    """mask branch = plain TMV2 (args.mastered_mask_mode passthrough); the ONLY
    change is the controller policy."""

    def __init__(self, args, cfg):
        self.args = args
        self.cfg = cfg
        self.nclass = int(cfg['nclass'])
        self.policy_name = args.controller_policy
        self.params = dict(
            warmup_iters=0,  # filled per-call from audit_ctx
            metric_ema_decay=args.trigger_metric_ema_decay,
            enter_recall_thresh=args.trigger_enter_recall_thresh,
            enter_error_thresh=args.trigger_enter_error_thresh,
            exit_recall_thresh=args.trigger_exit_recall_thresh,
            exit_error_thresh=args.trigger_exit_error_thresh,
            patience_iters=args.trigger_patience_iters,
            restore_patience_iters=args.restore_patience_iters,
            no_prediction_restore_patience_iters=args.no_prediction_restore_patience_iters,
            min_evidence_updates=args.trigger_min_evidence_updates,
            enter_use_error=args.enter_use_error,
            exit_use_error=args.exit_use_error,
            # policy-specific knobs
            enter_precision_thresh=args.enter_precision_thresh,
            exit_precision_thresh=args.exit_precision_thresh,
            f_beta=args.f_beta, enter_f_thresh=args.enter_f_thresh,
            exit_f_thresh=args.exit_f_thresh,
            support_window=args.support_window,
            support_min_iters=args.support_min_iters,
            support_min_gt_voxels=args.support_min_gt_voxels,
            min_selected_pixels=args.trigger_min_selected_pixels_per_iter,
            calib_quantile=args.calib_quantile,
            tau_min=args.tau_min, tau_max=args.tau_max,
            calib_min_obs=args.calib_min_obs, tau_fallback=args.tau_fallback,
            tau_ref=args.tau_ref,
            absolute_recall_floor=args.absolute_recall_floor,
            absolute_precision_floor=args.absolute_precision_floor,
            relative_factor=args.relative_factor,
            relative_min_classes=args.relative_min_classes,
            min_dwell_iters=args.min_dwell_iters,
            cooldown_iters=args.cooldown_iters,
            cusum_k=args.cusum_k, cusum_h_sigma=args.cusum_h_sigma,
            deletion_soft_cap=args.deletion_soft_cap,
            oracle_dice_thresh=getattr(args, 'oracle_dice_thresh', 0.90),
            oracle_exit_dice_thresh=getattr(args, 'oracle_exit_dice_thresh', 0.80),
        )
        self.policy = CP.build_policy(self.policy_name, self.nclass, self.params)
        self._oracle = self.policy_name == 'oracle_diagnostic_only'

    def init_state(self, trigger_state, args, cfg):
        return CP.ensure_policy_state(trigger_state, self.policy_name)

    def build_mask(self, ctx):
        from semi.experiments.common.masks import mask_weight_tm2
        return mask_weight_tm2(
            ctx['mask_x'], ctx['mastered_for_loss'], ctx['teacher_conf'],
            ctx['teacher_pred'], self.args.mastered_mask_mode,
            self.args.mastered_mask_conf_thresh, self.nclass)

    def controller_update(self, trigger_state, batch_metrics, audit_ctx,
                          epoch, iter_num):
        self.params['warmup_iters'] = audit_ctx['warmup_iters']
        if self._oracle:
            # J's evidence: labelled-batch teacher soft Dice per class
            enriched = {}
            for cid, m in batch_metrics.items():
                d = CP.oracle_dice_from_ctx(audit_ctx, cid)
                enriched[cid] = {**m, 'oracle_dice': d}
            batch_metrics = enriched
        if isinstance(self.policy, CP.BudgetAwareControllerPolicy):
            # feed the deletion ledger: GT support seen, GT voxels actually
            # weaned by the all_mastered mask of currently-mastered classes
            target = audit_ctx['target'].long()
            valid = target != 255
            mastered = trigger_state['mastered']
            wean_all = self.args.mastered_mask_mode == 'all_mastered'
            for cid in range(1, self.nclass):
                gt = int((valid & (target == cid)).sum().item())
                if gt > 0:
                    trigger_state['cum_gt_voxels'][cid] += gt
                    if wean_all and bool(mastered[cid]):
                        trigger_state['cum_removed_gt_voxels'][cid] += gt
        return self.policy.update(trigger_state, batch_metrics, audit_ctx,
                                  epoch, iter_num)


def harness_factory(args, cfg):
    return AdaptiveHarness(args, cfg)


if __name__ == '__main__':
    research_main(os.path.abspath(__file__), harness_factory,
                  extra_arg_fn=add_policy_args)
