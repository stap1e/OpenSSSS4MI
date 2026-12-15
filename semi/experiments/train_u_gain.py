# train_u_gain.py — WHERE does the unsupervised-term (U) gain come from?
#
# One entry, one reference loop (plain TMV2 / FixMatch: the labelled loss is
# never masked; the audit stays on so the labelled-batch teacher recall is
# recorded as a train-fit proxy), and exactly ONE U-term knob per arm.
# AdamW, data loading, EMA and CE+Dice are the unchanged harness ones.
#
# Levers (semantics in common/u_term.py; all defaults = the reference loop):
#   dose       --loss_u_weight 0 .. 8
#   timing    --loss_u_schedule {switch_down,switch_up,window,linear_ramp}
#              --u_schedule_hi H --u_schedule_bounds "a:b"    (fractions of training)
#   quantity  --u_conf_thresh tau  --u_select_mode {binary,gaussian,linear}
#              --u_keep_frac p  --u_norm {valid,selected}
#   teacher   --u_teacher {ema,student,frozen}  --u_freeze_epoch E
#   targets   --u_targets {teacher,permute_batch,spatial_roll,gt}
#   view      --u_student_view {strong,weak}
#   routing   --u_class_mode {all,only,exclude,non_mastered,mastered}
#              --u_class_names "Pancreas,Duodenum"  --u_balance  --u_boundary_mode
#   pool      --u_names_from --u_pool_size --u_gt_diagnostic   (loop-level)
#
# Diagnostics (every arm, ON in the chain): validation from epoch 0
# (--val_start_frac 0), U diagnostics (--log_u_diag_every), exact L/U gradient
# split (--log_grad_split_every), train-fit evaluation
# (--train_eval_max_cases).
#
# Usage (one arm; the chain script builds the matrix):
#   python semi/experiments/train_u_gain.py --cli_dataset FLARE10 --seed 1026 \
#       --loss_u_weight 0.1 --loss_u_schedule window --u_schedule_hi 1.0 \
#       --u_schedule_bounds 0.1:0.3 --exp ug_FLARE10_s1026_win_10_30 \
#       --device cuda:5 --checkpoint_path ./checkpoints/TM_Mechanism_V2
import os
import sys
from copy import deepcopy

import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from semi.experiments.common import masks as M
from semi.experiments.common import tmv2
from semi.experiments.common import u_term as U
from semi.experiments.common.train_core import (ResearchHarness, add_research_args,
                                                research_main)


def add_u_gain_args(parser):
    g = parser.add_argument_group('U-gain study (one knob per arm)')
    g.add_argument('--u_conf_thresh', type=float, default=None,
                   help='Selection threshold tau of the U loss (default: cfg '
                        'conf_thresh). Quantity-vs-quality lever.')
    g.add_argument('--u_select_mode', type=str, default='binary',
                   choices=U.SELECT_MODES,
                   help='binary = FixMatch gate; gaussian / linear add a soft '
                        'tail below tau.')
    g.add_argument('--u_select_sigma', type=float, default=0.1,
                   help='Width of the soft tail (gaussian sigma / linear ramp).')
    g.add_argument('--u_boundary_mode', type=str, default='all',
                   choices=U.BOUNDARY_MODES,
                   help='erode = confident core only; boundary_only = the '
                        'complement (voxels near a pseudo-label boundary).')
    g.add_argument('--u_boundary_radius', type=int, default=1)
    g.add_argument('--u_class_mode', type=str, default='all', choices=U.CLASS_MODES,
                   help='Route by the PSEUDO-LABEL class: only / exclude use '
                        '--u_class_names; non_mastered / mastered follow the '
                        'TMV2 trigger state (background is always kept).')
    g.add_argument('--u_class_names', type=str, default='',
                   help='Comma-separated dataset class names or ids for '
                        'only/exclude. Unknown names are a hard error.')
    g.add_argument('--u_balance', type=str, default='none', choices=U.BALANCE_MODES,
                   help='Equalise the selected-voxel mass across classes.')
    g.add_argument('--u_keep_frac', type=float, default=1.0,
                   help='Randomly keep this fraction of the selected voxels: '
                        'scales the effective mass without touching lambda_u.')
    g.add_argument('--u_norm', type=str, default='valid', choices=U.NORM_MODES,
                   help='valid = sum(valid_u) denominator (FixMatch); selected '
                        '= mean over selected voxels.')
    g.add_argument('--loss_u_schedule', type=str, default='constant',
                   choices=U.SCHEDULES,
                   help='lambda_u(t). lo is --loss_u_weight, hi is '
                        '--u_schedule_hi; constant keeps the TMV2 logic.')
    g.add_argument('--u_schedule_hi', type=float, default=None)
    g.add_argument('--u_schedule_bounds', type=str, default='',
                   help='"a" or "a:b" as fractions of training, e.g. 0.1:0.3')
    g.add_argument('--u_teacher', type=str, default='ema', choices=U.TEACHER_MODES,
                   help='Who makes the pseudo-labels: EMA teacher, the student '
                        'itself (stop-grad, eval mode), or the EMA frozen at '
                        '--u_freeze_epoch.')
    g.add_argument('--u_freeze_epoch', type=int, default=0)
    g.add_argument('--u_targets', type=str, default='teacher',
                   choices=U.TARGET_MODES,
                   help='permute_batch / spatial_roll keep the selection but '
                        'point it at wrong targets (sham); gt needs '
                        '--u_gt_diagnostic (oracle upper bound).')
    g.add_argument('--u_student_view', type=str, default='strong',
                   choices=U.STUDENT_VIEWS,
                   help='weak removes the strong-augmentation consistency.')
    g.add_argument('--u_forward_min_weight', type=float, default=-1.0,
                   help='Skip the student U forward when lambda_u < this (use '
                        '0.5 for a lambda=0 supervised-only floor).')
    return parser


class UGainHarness(ResearchHarness):
    """Reference loop + ONE U-term knob. Nothing here touches the labelled loss,
    the optimizer, the EMA update or the data loading of the labelled stream."""

    audit_enabled = True

    def __init__(self, args, cfg):
        self.args = args
        self.cfg = cfg
        self.nclass = int(cfg['nclass'])
        spec = U.UTermSpec.from_args(args, cfg, class_id_of=self._class_id_of)
        if spec.tau is None:
            spec.tau = float(cfg['conf_thresh'])
        self.spec = spec.validate()
        # ambiguous combinations are refused before any run dir exists
        if spec.schedule != 'constant' and args.loss_u_mode != 'fixed':
            raise ValueError('--loss_u_schedule requires --loss_u_mode fixed '
                             '(the schedule replaces that weight logic)')
        if spec.targets == 'gt' and not getattr(args, 'u_gt_diagnostic', False):
            raise ValueError('--u_targets gt needs --u_gt_diagnostic (labels '
                             'must ride along with the U pool)')
        if spec.class_mode in ('non_mastered', 'mastered') and \
                getattr(args, 'trigger_warmup_epochs', 0) >= int(cfg['epochs']):
            raise ValueError('state-dependent class routing needs a warmup '
                             'shorter than the run')
        self._frozen = None
        self._frozen_since = None
        self._keep_gen = None

    # -- spec provenance ---------------------------------------------------
    def u_term_spec(self):
        d = self.spec.describe()
        d['lambda_u'] = float(self.args.loss_u_weight)
        d['lambda_u_mode'] = self.args.loss_u_mode
        return d

    # -- helpers -----------------------------------------------------------
    def _class_id_of(self, name):
        name = name.strip()
        if name.isdigit():
            cid = int(name)
            if not 1 <= cid < self.nclass:
                raise ValueError(f'--u_class_names: id {cid} is not a foreground '
                                 f'class of {self.cfg["dataset"]}')
            return cid
        known = {tmv2._class_name(self.cfg['dataset'], c).strip().lower(): c
                 for c in range(1, self.nclass)}
        if name.lower() not in known:
            raise ValueError(f'--u_class_names: {name!r} is not a class of '
                             f'{self.cfg["dataset"]}; known: {sorted(known)}')
        return known[name.lower()]

    def _keep_generator(self, device):
        if self._keep_gen is None:
            # dedicated generator: the global training RNG stream is untouched
            self._keep_gen = torch.Generator(device=device)
            self._keep_gen.manual_seed(int(self.args.mask_rng_seed) + 1)
        return self._keep_gen

    def _class_mask(self, ctx, ref):
        mode = self.spec.class_mode
        keep = torch.ones(self.nclass, dtype=torch.bool, device=ref.device)
        if mode in ('only', 'exclude'):
            # literal semantics, background included unless named
            keep = torch.zeros(self.nclass, dtype=torch.bool, device=ref.device)
            if mode == 'exclude':
                keep[:] = True
            keep[list(self.spec.class_ids)] = (mode == 'only')
            return keep
        if mode in ('non_mastered', 'mastered'):
            mastered = ctx['trigger_state']['mastered'].to(ref.device).bool()
            keep = mastered if mode == 'mastered' else ~mastered
            keep[0] = True          # background is never routed away
            return keep
        return None

    # -- labelled loss: never masked ----------------------------------------
    def build_mask(self, ctx):
        return M.mask_weight_nomask(ctx['mask_x'], self.nclass)

    # -- U-term hooks -------------------------------------------------------
    def u_teacher_forward(self, model_ema, img_w, ctx):
        teacher = self.spec.teacher
        if teacher == 'frozen':
            if self._frozen is None and ctx['epoch'] >= self.spec.freeze_epoch:
                self._frozen = deepcopy(model_ema).eval()
                self._frozen_since = int(ctx['epoch'])
            if self._frozen is not None:
                return self._frozen(img_w)
            return model_ema(img_w)
        if teacher == 'student':
            student = ctx['model']
            was_training = student.training
            student.eval()           # dropout off: consumes no RNG, no state change
            out = student(img_w)
            if was_training:
                student.train()
            return out
        return model_ema(img_w)

    def u_targets(self, mask_u_w, ctx):
        if self.spec.targets != 'gt':
            return U.transform_targets(mask_u_w, self.spec.targets)
        gt = ctx.get('gt_u')
        if gt is None:
            raise RuntimeError('--u_targets gt: the batch carries no ground truth')
        safe = gt.clamp(0, self.nclass - 1)
        return torch.where(gt == 255, torch.zeros_like(safe), safe)

    def u_student_view(self, img_w, img_s, ctx):
        return img_w if self.spec.student_view == 'weak' else img_s

    def u_select(self, selected_u, conf_u_w, mask_u_w, valid_u, ctx):
        gen = (self._keep_generator(conf_u_w.device)
               if self.spec.keep_frac < 1.0 else None)
        return U.select_weights(conf_u_w, mask_u_w, valid_u, self.nclass,
                                self.spec, class_mask=self._class_mask(ctx, conf_u_w),
                                generator=gen)

    def u_normalize(self, loss_u_map, selected_u, valid_u, ctx):
        return U.normalize_u(loss_u_map, selected_u, valid_u, self.spec.norm)

    def u_weight(self, progress, ctx):
        if self.spec.schedule == 'constant':
            return None              # keep TMV2's loss_u_mode logic verbatim
        return U.lambda_u_at(progress, self.spec.schedule,
                             lo=float(self.args.loss_u_weight),
                             hi=self.spec.schedule_hi,
                             bounds=self.spec.schedule_bounds)

    def u_forward_active(self, lambda_u, ctx):
        return float(lambda_u) >= self.spec.forward_min_weight

    # -- frozen teacher survives --resume ----------------------------------
    def checkpoint_extra(self):
        if self._frozen is None:
            return {}
        return {'u_frozen_teacher': {k: v.detach().cpu().clone()
                                     for k, v in self._frozen.state_dict().items()},
                'u_frozen_since_epoch': int(self._frozen_since)}

    def load_checkpoint_extra(self, research_meta, model_ema):
        state = (research_meta or {}).get('u_frozen_teacher')
        if state is not None and self.spec.teacher == 'frozen':
            self._frozen = deepcopy(model_ema).eval()
            self._frozen.load_state_dict(state)
            self._frozen_since = (research_meta or {}).get('u_frozen_since_epoch')


def harness_factory(args, cfg):
    return UGainHarness(args, cfg)


if __name__ == '__main__':
    # Research Task SGDyna (2026-12-10): an arm paused in the experiment registry
    # is never STARTED, whatever launcher asks for it (the registry is re-read
    # here; a running arm is not affected).
    from semi.experiments.sgdyna import registry as _sgdyna_registry
    _sgdyna_registry.guard(sys.argv)
    research_main(os.path.abspath(__file__), harness_factory,
                  extra_arg_fn=add_u_gain_args)
