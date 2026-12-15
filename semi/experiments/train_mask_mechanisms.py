# Phase 1 — Mask causal-mechanism separation (task book §3).
#
# One training entry, one CLI mode switch, same TMV2 loop/optimizer/EMA/CE+Dice
# (train_core.run_training). Modes:
#   nomask                 audit on, no deletion (main control)
#   nomask_noaudit         audit machinery off (measures audit overhead only)
#   trigger_all            V2 MASTERED classes lose ALL GT-positive voxels, restore on
#   trigger_high_conf      partial-voxel mask (reference for class-budget random)
#   trigger_fixed          the exact current baseline (passthrough --mastered_mask_mode)
#   random_global_budget   same per-step GT deletion COUNT as trigger_all, chosen
#                          uniformly at random across ALL foreground classes (live,
#                          per-batch exact — no replay approximation)
#   random_class_budget    per-class counts matched to the high_conf reference of
#                          the SAME batch, deleted at random inside each class
#                          (degenerate vs all_mastered by construction: guarded)
#   random_temporal_budget per-step TOTAL matched; class allocation randomized
#                          (needs --reference_mask_schedule to also shuffle timing)
#   continuous_recall_weight  w_c = g(EMA recall) continuous weaning (w=1-eq. tested)
#   permanent_retire       trigger_all mask, RESTORE transitions suppressed
#
# B_c(t) bookkeeping: per-class removed/valid GT voxels land in
# per_iteration_metrics.csv + mask_schedule.jsonl every run (schedule can be
# replayed by later controls via --reference_mask_schedule).
#
# Usage (two-phase CLI, repo convention):
#   python semi/experiments/train_mask_mechanisms.py --cli_dataset FLARE10 \
#       --mask_mode nomask --loss_u_weight 1.0 --seed 1024 \
#       --device cuda:0 --checkpoint_path ./checkpoints/TM_Mechanism_V2 \
#       --exp mask_nomask
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from semi.experiments.common import masks as M
from semi.experiments.common import tmv2
from semi.experiments.common.train_core import (ResearchHarness, add_research_args,
                                                research_main)

MASK_MODES = [
    'nomask', 'nomask_noaudit', 'trigger_all', 'trigger_high_conf',
    'trigger_fixed', 'random_global_budget', 'random_class_budget',
    'random_temporal_budget', 'continuous_recall_weight', 'permanent_retire',
]


def add_mask_args(parser):
    g = parser.add_argument_group('mask mechanisms')
    g.add_argument('--mask_mode', type=str, default='trigger_fixed',
                   choices=MASK_MODES)
    g.add_argument('--loss_denominator_control', type=str, default='retained_mean',
                   choices=['retained_mean', 'original_mean'],
                   help='retained_mean: TMV2-identical CE normalization. '
                        'original_mean: explicit normalization ABLATION — the '
                        'run changes effective CE scale and must be reported '
                        'as such, never as a pure mask comparison.')
    g.add_argument('--random_budget_scope', type=str, default='gt_foreground',
                   choices=['gt_foreground', 'any_valid'])
    g.add_argument('--reference_mask_schedule', type=str, default=None,
                   help='mask_schedule.jsonl from a reference run '
                        '(required to time-shuffle in random_temporal_budget).')
    g.add_argument('--temporal_shuffle_window', type=int, default=0,
                   help='>0: permute the reference budget totals inside each '
                        'window of N steps (time reallocation).')
    g.add_argument('--random_class_budget_reference', type=str, default='high_conf',
                   choices=['high_conf', 'all'],
                   help='which mask mode the per-class budgets are matched to.')
    g.add_argument('--allow_degenerate_class_budget', action='store_true',
                   default=False)
    g.add_argument('--continuous_weight_fn', type=str, default='linear',
                   choices=['linear', 'sigmoid'])
    g.add_argument('--continuous_lo', type=float, default=None,
                   help='wean=0 recall (default: exit_recall_thresh).')
    g.add_argument('--continuous_hi', type=float, default=None,
                   help='wean=1 recall (default: enter_recall_thresh).')
    g.add_argument('--no_restore', action='store_true', default=False,
                   help='Suppress RESTORE transitions (permanent retirement). '
                        'Implied by mask_mode=permanent_retire.')
    return parser


class MaskMechanismHarness(ResearchHarness):
    """Mode table → mask builder + optional controller post-filter."""

    def __init__(self, args, cfg):
        self.args = args
        self.cfg = cfg
        self.nclass = int(cfg['nclass'])
        self.mode = args.mask_mode
        self._schedule_player = None
        if getattr(args, 'reference_mask_schedule', None):
            self._schedule_player = M.ReferenceSchedulePlayer.load(
                args.reference_mask_schedule)
        if self.mode == 'permanent_retire':
            args.mastered_mask_mode = 'all_mastered'
            args.no_restore = True
        if self.mode == 'trigger_all':
            args.mastered_mask_mode = 'all_mastered'
        if self.mode == 'trigger_high_conf':
            args.mastered_mask_mode = 'high_conf_mastered'
        if self.mode in ('random_global_budget', 'random_class_budget',
                         'random_temporal_budget'):
            M.assert_non_degenerate_reference(
                args.random_class_budget_reference
                if self.mode == 'random_class_budget' else 'high_conf',
                allow_degenerate=args.allow_degenerate_class_budget)

    @property
    def audit_enabled(self):
        return self.mode != 'nomask_noaudit'

    # -- mask construction --------------------------------------------------
    def build_mask(self, ctx):
        args, nclass = self.args, self.nclass
        t, gen = ctx['mask_x'], ctx['generator']
        if self.mode in ('nomask', 'nomask_noaudit'):
            return M.mask_weight_nomask(t, nclass)
        if self.mode in ('trigger_all', 'trigger_high_conf', 'trigger_fixed',
                         'permanent_retire'):
            return M.mask_weight_tm2(
                t, ctx['mastered_for_loss'], ctx['teacher_conf'],
                ctx['teacher_pred'], args.mastered_mask_mode,
                args.mastered_mask_conf_thresh, nclass)
        if self.mode == 'continuous_recall_weight':
            lo = args.continuous_lo if args.continuous_lo is not None \
                else args.trigger_exit_recall_thresh
            hi = args.continuous_hi if args.continuous_hi is not None \
                else args.trigger_enter_recall_thresh
            wean = M.class_wean_fraction_from_recall(
                ctx['state']['ema_recall'], fn=args.continuous_weight_fn,
                lo=lo, hi=hi, nclass=nclass)
            return M.mask_weight_from_class_wean(t, wean, nclass)
        if self.mode == 'random_global_budget':
            # live exact budget: what trigger_all would delete on THIS batch
            ref_w, ref_info = M.mask_weight_tm2(
                t, ctx['mastered_for_loss'], ctx['teacher_conf'],
                ctx['teacher_pred'], 'all_mastered',
                args.mastered_mask_conf_thresh, nclass)
            budget = int(sum(ref_info['removed_per_class'].values()))
            w, info = M.mask_weight_random_global(
                t, budget, nclass, scope=args.random_budget_scope, generator=gen)
            info['mode'] = 'random_global_budget(live_all_mastered_budget)'
            info['reference_budget'] = budget
            return w, info
        if self.mode == 'random_class_budget':
            ref_mode = args.random_class_budget_reference
            ref_w, ref_info = M.mask_weight_tm2(
                t, ctx['mastered_for_loss'], ctx['teacher_conf'],
                ctx['teacher_pred'],
                'high_conf_mastered' if ref_mode == 'high_conf' else 'all_mastered',
                args.mastered_mask_conf_thresh, nclass)
            budgets = {c: v for c, v in ref_info['removed_per_class'].items() if v > 0}
            w, info = M.mask_weight_random_per_class(t, budgets, nclass, generator=gen)
            info['mode'] = f'random_class_budget(live_{ref_mode}_budget)'
            return w, info
        if self.mode == 'random_temporal_budget':
            if self._schedule_player is not None:
                entry = self._schedule_player.at(ctx['iter_num'])
                budget = int(entry['total_removed']) if entry else 0
                strict = self._schedule_player.strict_matched
            else:
                ref_w, ref_info = M.mask_weight_tm2(
                    t, ctx['mastered_for_loss'], ctx['teacher_conf'],
                    ctx['teacher_pred'], 'all_mastered',
                    args.mastered_mask_conf_thresh, nclass)
                budget = int(sum(ref_info['removed_per_class'].values()))
                strict = True  # live totals: timing matched, only classes shuffled
            w, info = M.mask_weight_temporal_shuffle(t, budget, nclass, generator=gen)
            info['mode'] = ('random_temporal_budget(reference_totals)'
                            if self._schedule_player is not None
                            else 'random_temporal_budget(live_totals)')
            info['budget_strict_matched'] = strict
            return w, info
        raise ValueError(f'unknown mask mode {self.mode}')

    # -- controller ----------------------------------------------------------
    def init_state(self, trigger_state, args, cfg):
        from semi.experiments.common.controller_policies import ensure_policy_state
        return ensure_policy_state(trigger_state, f'mask:{self.mode}')

    def build_ctx(self, ctx, trigger_state):
        # continuous mode reads the live EMA recall: attach the state
        ctx['state'] = trigger_state
        return ctx

    def controller_update(self, trigger_state, batch_metrics, audit_ctx,
                          epoch, iter_num):
        if self.mode == 'nomask_noaudit':
            return []  # audit off: controller frozen by construction
        transitions = super().controller_update(
            trigger_state, batch_metrics, audit_ctx, epoch, iter_num)
        if getattr(self.args, 'no_restore', False):
            kept = []
            for tr in transitions:
                if tr['action'] == 'RESTORE_LABELED':
                    cid = tr['class_id']
                    trigger_state['mastered'][cid] = True  # suppress retirement
                    trigger_state['fail_streak'][cid] = 0
                    kept.append({**tr, 'action': 'RESTORE_SUPPRESSED',
                                 'reason': 'permanent_retire'})
                else:
                    kept.append(tr)
            return kept
        return transitions


class _CtxAwareHarness(MaskMechanismHarness):
    """Small adapter: train_core's build_mask ctx lacks the trigger state (the
    continuous mode needs the live EMA recall). We stash it from the first
    controller call site via audit_ctx ordering; simpler: keep a reference
    injected by a controller_update pre-step (state is mutated in place by the
    canonical updater, so storing the dict once is enough)."""

    def init_state(self, trigger_state, args, cfg):
        self._state = trigger_state
        return super().init_state(trigger_state, args, cfg)

    def build_mask(self, ctx):
        ctx['state'] = self._state
        return super().build_mask(ctx)


def harness_factory(args, cfg):
    return _CtxAwareHarness(args, cfg)


if __name__ == '__main__':
    research_main(os.path.abspath(__file__), harness_factory,
                  extra_arg_fn=add_mask_args)
