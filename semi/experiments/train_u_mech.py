# train_u_mech.py — mechanism study of the unsupervised term (U-mech).
#
# The U-gain reference loop (train_u_gain.py: plain FixMatch / TMV2 weighting,
# labelled loss never masked, audit on) plus the mechanism interventions of the
# U-gain study's follow-up questions. An arm sets the knobs named in its
# registry entry; everything else (AdamW, data loading, EMA, CE+Dice, batch
# stream of a seed, diagnostics cadence) is the harness's.
#
# Knobs (semantics in common/u_mech.py; all defaults = the reference loop):
#   targets   --mech_target {voxel_permute, soft, q1_fix50, q3_degrade,
#               q4a_boundary, q4b_interior}   (the q* need --u_gt_diagnostic:
#               DIAGNOSTIC / ORACLE arms, never a method)
#   feature   --mech_feature                 (bottleneck consistency, no class target)
#   gradient  --grad_mode {aligned, aligned_normmatch, orthogonal,
#               random_orthogonal, conflict_remove, ratio_hold, ratio_hold_ref}
#               --r_target / --r_ref_table
#   lr        --lr_mode {native, restart_poly, const} after a fork
#   fork      --init_checkpoint <full ckpt> --fork_continue [--fork_rng_from]
#               [--fork_teacher_from] [--max_epochs E] [--schedule_epochs E]
#               --save_full_epochs "10,34,52"
#   logging   --log_grad_layer_every --log_update_norm_every --log_grad_interv_every
#
# Run artifacts of an arm, next to the U-gain ones:
#   mech_grad.csv           sampled gradient rows (global, after-intervention,
#                           per-part, Adam-metric, hard-CE reference, update norm)
#   mech_grad_epoch.csv     per-epoch means (intervening arms: over ALL steps)
#   mech_targets_epoch.csv  per-epoch counts of what the target intervention did
#
# Usage (one arm; the dispatcher builds the matrix from the registry):
#   python semi/experiments/train_u_mech.py --cli_dataset FLARE10 --seed 1026 \
#       --loss_u_weight 1.0 --grad_mode orthogonal --exp um_FLARE10_s1026_G3_orth \
#       --device cuda:0 --checkpoint_path <root>
import math
import os
import sys

import torch
import torch.nn.functional as F
import yaml

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from semi.experiments.common import u_mech as M
from semi.experiments.common import u_term as U
from semi.experiments.common.train_core import research_main
from semi.experiments.train_u_gain import UGainHarness, add_u_gain_args

MECH_ENTRY = 'train_u_mech'
V2_CORRUPTIONS = ('shift', 'permute')      # --v2_corrupt (Research Task V2)

GLOBAL_KEYS = ('grad_norm_l', 'grad_norm_u', 'grad_ratio_u_l', 'grad_share_u',
               'grad_cos_lu', 'grad_cross', 'grad_norm_total',
               'grad_norm_parallel', 'grad_norm_orth', 'grad_conflict')
AFTER_KEYS = ('grad_norm_u_after', 'grad_cos_after', 'grad_norm_total_after',
              'lambda_eff', 'norm_match_err', 'r_target', 'removed_norm',
              'intervened', 'proj_cos')
PROBE_KEYS = ('adam_cos_lu', 'u_dominant_frac', 'post_norm_u', 'post_cos_s',
              'post_cos_new_old', 'hard_loss_u', 'hard_grad_norm', 'cos_u_hard',
              'norm_ratio_u_hard', 'feat_sim', 'feat_var')
LAYER_KEYS = tuple(f'gl_{q}_{g}' for g in M.GROUPS + ('other',)
                   for q in ('norm_s', 'norm_u', 'cos', 'conflict', 'ushare'))
ROW_COLUMNS = (('iter_num', 'iters', 'epoch', 'update_norm') + GLOBAL_KEYS
               + AFTER_KEYS + PROBE_KEYS + LAYER_KEYS)
EPOCH_COLUMNS = (('epoch', 'n_steps', 'degenerate_frac', 'intervened_frac',
                  'update_norm') + GLOBAL_KEYS + AFTER_KEYS + PROBE_KEYS + LAYER_KEYS)
TARGET_COUNT_KEYS = ('n_valid', 'n_selected', 'n_changed', 'n_fg_before',
                     'n_fg_changed', 'n_usable', 'n_sel_usable',
                     'n_all_correct_before', 'n_all_correct_after',
                     'n_sel_correct_before', 'n_sel_correct_after',
                     'n_comp_before', 'n_comp_after', 'n_fg_boundary_before',
                     'n_fg_boundary_after')


def add_u_mech_args(parser):
    parser = add_u_gain_args(parser)
    g = parser.add_argument_group('U-mech study (mechanism interventions)')
    g.add_argument('--mech_target', type=str, default='teacher', choices=M.TARGET_MODES,
                   help='Training targets of the U loss. voxel_permute / soft '
                        'are label-free; q* need ground truth riding with the U '
                        'pool (diagnostic / oracle arms).')
    g.add_argument('--mech_feature', action='store_true', default=False,
                   help='Replace the U loss by bottleneck feature consistency '
                        '(teacher weak view vs student strong view, no class target).')
    g.add_argument('--grad_mode', type=str, default='natural', choices=M.GRAD_MODES,
                   help='Composition of the weighted U gradient with the '
                        'supervised gradient at every step.')
    g.add_argument('--r_target', type=float, default=None,
                   help='ratio_hold: the U / S gradient-norm ratio held at every step.')
    g.add_argument('--r_ref_table', type=str, default=None,
                   help='ratio_hold_ref: CSV (epoch, r_ref) with the per-epoch '
                        'reference ratio.')
    g.add_argument('--lr_mode', type=str, default='native', choices=M.LR_MODES,
                   help='Learning rate after a fork. restart_poly: LR_mid * '
                        '(1 - u)^power over the post-fork segment; const: LR_mid. '
                        'LR_mid = the native poly LR at --lr_restart_frac.')
    g.add_argument('--lr_restart_frac', type=float, default=0.5)
    g.add_argument('--lr_power', type=float, default=0.9)
    g.add_argument('--fork_continue', action='store_true', default=False,
                   help='With --init_checkpoint: continue the parent timeline '
                        '(epoch, iteration, LR position) instead of epoch 0.')
    g.add_argument('--fork_rng_from', type=str, default=None,
                   help='Checkpoint whose RNG state the branch starts from '
                        '(default with --fork_continue: the init checkpoint).')
    g.add_argument('--fork_teacher_from', type=str, default=None,
                   help='Checkpoint whose EMA weights replace the teacher.')
    g.add_argument('--schedule_epochs', type=int, default=0,
                   help='Epochs of the LR / progress time scale (0 = cfg).')
    g.add_argument('--save_full_epochs', type=str, default='',
                   help='Comma list of epochs at which a full forkable '
                        'checkpoint fork_ep{E}.pth is written next to latest.pth.')
    g.add_argument('--log_grad_layer_every', type=int, default=0,
                   help='Per-part gradient statistics every N iters (0 = off).')
    g.add_argument('--log_update_norm_every', type=int, default=0,
                   help='Optimizer update norm every N iters (0 = off).')
    g.add_argument('--log_grad_interv_every', type=int, default=25,
                   help='A gradient row every N iters for the arms that intervene '
                        'on every step (their epoch means use ALL steps).')
    g.add_argument('--corrupt_factor', type=float, default=2.0,
                   help='q3 / q4: added wrong voxels per volume = factor x the '
                        'natural number of wrong selected voxels.')
    g.add_argument('--corrupt_max_frac', type=float, default=0.5,
                   help='q3 / q4: cap on the fraction of the candidate pool.')
    # ---- Research Task V2 (umech_v2_harness.py). Every default keeps the V1
    # harness; --umech_v2 alone only ADDS diagnostics to the reference loop.
    g.add_argument('--umech_v2', action='store_true', default=False,
                   help='Research Task V2 harness: V2 gradient modes '
                        '(--grad_mode v2_supervised_aligned | v2_natural_orthogonal | '
                        'v2_random_orthogonal | v2_remove_conflict | v2_magnitude_regulated), '
                        'actual-update diagnostics, pseudo-label statistics and '
                        'the U4-A / U4-B corruptions.')
    g.add_argument('--v2_corrupt', type=str, default='none',
                   choices=('none',) + V2_CORRUPTIONS,
                   help='U4-A shift | U4-B permute: structured local corruption '
                        'of the pseudo-labels inside a coarse region M_c.')
    g.add_argument('--corrupt_coverage', type=float, default=0.2,
                   help='Fraction of the supervised foreground (and, separately, '
                        'background) voxels covered by M_c.')
    g.add_argument('--corrupt_shift_frac', type=float, default=0.1,
                   help='U4-A: shift of the replacement labels, as a fraction of '
                        'the patch size on each axis.')
    g.add_argument('--corrupt_cell', type=str, default='8,16,16',
                   help='Voxel size of the coarse cells of M_c (D,H,W).')
    # ---- Research Task SGDyna (sgdyna_harness.py): the D0-D3 gradient-group
    # arms. Default 'none' keeps the V1 / V2 harness; the arms are branches of
    # a full REF checkpoint (--init_checkpoint ... --fork_continue).
    from semi.experiments.sgdyna_harness import add_sgdyna_args
    parser = add_sgdyna_args(parser)
    return parser


def read_r_table(path):
    """(epoch, r_ref) rows of a CSV with those column names, sorted by epoch."""
    rows = []
    with open(path) as fh:
        head = fh.readline().strip().split(',')
        ie, ir = head.index('epoch'), head.index('r_ref')
        for line in fh:
            parts = line.strip().split(',')
            if len(parts) > max(ie, ir):
                rows.append((int(float(parts[ie])), float(parts[ir])))
    if not rows:
        raise ValueError(f'r_ref_table {path} has no rows')
    return sorted(rows)


def _finite(**kw):
    return {k: float(v) for k, v in kw.items()
            if isinstance(v, (int, float)) and not isinstance(v, bool)
            and math.isfinite(v)}


class _RunningSum:
    """Exact mean of a float stream keyed by name (NaN skipped)."""

    def __init__(self):
        self.sum, self.n = {}, {}

    def add(self, **kw):
        for k, v in _finite(**kw).items():
            self.sum[k] = self.sum.get(k, 0.0) + v
            self.n[k] = self.n.get(k, 0) + 1

    def means(self):
        return {k: self.sum[k] / self.n[k] for k in self.sum}


class UMechHarness(UGainHarness):
    """Reference loop + the mechanism knobs of one arm."""

    def __init__(self, args, cfg):
        super().__init__(args, cfg)
        a = args
        self.target = a.mech_target
        self.feature = bool(a.mech_feature)
        self.grad_mode_name = a.grad_mode if a.grad_mode != 'natural' else None
        self.lr_mode = a.lr_mode
        self.lr_mid = M.lr_mid_of_poly(cfg['lr'], a.lr_restart_frac, a.lr_power)
        self.interv_every = int(a.log_grad_interv_every or 0)
        self.layer_every = int(a.log_grad_layer_every or 0)
        self.upd_every = int(a.log_update_norm_every or 0)
        # ambiguous combinations are refused before any run dir exists
        if self.target.startswith('q') and not getattr(a, 'u_gt_diagnostic', False):
            raise ValueError(f'--mech_target {self.target} needs --u_gt_diagnostic '
                             '(ground truth must ride along with the U pool); it is a '
                             'diagnostic / oracle arm, never a method')
        if self.feature and self.target != 'teacher':
            raise ValueError('--mech_feature replaces the U loss: no --mech_target')
        if a.grad_mode == 'ratio_hold' and not (a.r_target or 0) > 0:
            raise ValueError('--grad_mode ratio_hold needs --r_target > 0')
        if a.grad_mode == 'ratio_hold_ref' and not a.r_ref_table:
            raise ValueError('--grad_mode ratio_hold_ref needs --r_ref_table')
        if self.lr_mode != 'native' and not getattr(a, 'fork_continue', False):
            raise ValueError(f'--lr_mode {self.lr_mode} needs --fork_continue')
        self.r_table = read_r_table(a.r_ref_table) if a.r_ref_table else None
        self.r_target_const = float(a.r_target) if a.r_target else None
        self.fork_start = self.fork_end = None        # global iterations of the branch
        # per-step state (filled by the hooks of the current iteration)
        self._t_probs = self._t_pseudo = self._t_top2 = self._t_feat = None
        self._valid_u = self._sel = None
        self._g_hard = None
        self._probe = {}
        # epoch accumulators
        self._t_counts, self._t_probes, self._soft = {}, 0, _RunningSum()
        self._g_all, self._g_rows, self._upd = _RunningSum(), _RunningSum(), _RunningSum()
        self._pend_upd = None
        self._degenerate = self._intervened = self._steps = 0

    # -- provenance ---------------------------------------------------------
    def u_term_spec(self):
        d = super().u_term_spec()
        d['mech'] = {
            'entry': MECH_ENTRY, 'target': self.target, 'feature': self.feature,
            'grad_mode': self.grad_mode_name or 'natural',
            'r_target': self.r_target_const,
            'r_ref_table': getattr(self.args, 'r_ref_table', None),
            'lr_mode': self.lr_mode, 'lr_mid': self.lr_mid,
            'fork_continue': bool(getattr(self.args, 'fork_continue', False)),
            'init_checkpoint': getattr(self.args, 'init_checkpoint', None),
            'fork_teacher_from': getattr(self.args, 'fork_teacher_from', None),
            'fork_rng_from': getattr(self.args, 'fork_rng_from', None),
            'schedule_epochs': int(getattr(self.args, 'schedule_epochs', 0) or 0),
            'max_epochs': int(getattr(self.args, 'max_epochs', 0) or 0),
            'corrupt_factor': float(self.args.corrupt_factor),
            'corrupt_max_frac': float(self.args.corrupt_max_frac),
        }
        return d

    # -- helpers ------------------------------------------------------------
    def _generator(self, ctx, salt):
        """Fresh generator per (run seed, iteration, use): the randomised
        interventions never touch the global training RNG and repeat identically
        after a --resume."""
        dev = ctx['named_params'][0][1].device
        gen = torch.Generator(device=dev)
        gen.manual_seed(int(self.args.mask_rng_seed) * 1000003
                        + int(ctx['iters']) * 17 + int(salt))
        return gen

    # how many layer probes pass between two hard-CE reference gradients (V2: 1)
    hard_probe_factor = 4

    def _probe_due(self, ctx):
        return bool(self.layer_every) and int(ctx['iter_num']) % self.layer_every == 0

    def _capture(self, model):
        """Forward hook that catches the encoder's bottleneck output (the
        `center` feature, after dropout)."""
        box = {}
        handle = model.encoder.register_forward_hook(
            lambda mod, inp, out: box.__setitem__('center', out[4]))
        return handle, box

    # -- teacher forward and pseudo-labels ------------------------------------
    def u_teacher_forward(self, model_ema, img_w, ctx):
        if not self.feature:
            return super().u_teacher_forward(model_ema, img_w, ctx)
        handle, box = self._capture(model_ema)
        try:
            out = super().u_teacher_forward(model_ema, img_w, ctx)
        finally:
            handle.remove()
        self._t_feat = box['center']
        return out

    def u_pseudo_labels(self, logits, ctx):
        probs = logits.detach().float().softmax(dim=1)
        conf, pseudo = probs.max(dim=1)
        self._t_probs, self._t_pseudo = probs, pseudo
        self._t_top2 = (probs.topk(2, dim=1).indices[:, 1]
                        if self.target in ('q3_degrade', 'q4a_boundary', 'q4b_interior')
                        else None)
        return conf, pseudo

    def u_select(self, selected_u, conf_u_w, mask_u_w, valid_u, ctx):
        self._valid_u = valid_u
        self._sel = selected_u            # the run-threshold gate, before any lever
        return super().u_select(selected_u, conf_u_w, mask_u_w, valid_u, ctx)

    # -- the U loss of an arm with non-natural targets or features -------------
    def _make_targets(self, ctx):
        pseudo, valid, sel = self._t_pseudo, self._valid_u, self._sel.bool()
        t = self.target
        if t == 'soft':
            return self._t_probs
        if t == 'voxel_permute':
            return M.voxel_permute(pseudo, valid, self._generator(ctx, 11))
        gt = ctx.get('gt_u')
        if gt is None:
            raise RuntimeError(f'--mech_target {t}: the batch carries no ground truth')
        gt = torch.where(gt == 255, torch.zeros_like(gt), gt.clamp(0, self.nclass - 1))
        gen = self._generator(ctx, {'q1_fix50': 21, 'q3_degrade': 31,
                                    'q4a_boundary': 41, 'q4b_interior': 42}[t])
        kw = dict(factor=float(self.args.corrupt_factor),
                  max_pool_frac=float(self.args.corrupt_max_frac))
        if t == 'q1_fix50':
            return M.q1_fix50(pseudo, gt, sel, gen)[0]
        if t == 'q3_degrade':
            return M.q3_degrade(pseudo, gt, sel, self._t_top2, gen, **kw)[0]
        return M.q4_boundary_interior(
            pseudo, gt, sel, self._t_top2, gen,
            'boundary' if t == 'q4a_boundary' else 'interior', **kw)[0]

    def u_loss_override(self, model, model_ema, img_w, img_s, valid_u, ctx):
        if self.target == 'teacher' and not self.feature:
            return None                     # the loop's own U loss
        handle, box = self._capture(model)
        try:
            logits = model(self.u_student_view(img_w, img_s, ctx))
        finally:
            handle.remove()
        if self.feature:
            loss_u, feat = M.feature_consistency_loss(box['center'], self._t_feat, valid_u)
        else:
            targets = self._make_targets(ctx)
            if self.target == 'soft':
                self._soft.add(**M.soft_target_stats(targets, valid_u, self._t_pseudo))
            else:
                probe = (bool(self.layer_every)
                         and int(ctx['iters']) % (self.hard_probe_factor * self.layer_every) == 0)
                stats = M.target_change_stats(
                    self._t_pseudo, targets, valid_u, self._sel, self.nclass,
                    gt=ctx.get('gt_u'), components=probe)
                for k, v in stats.items():
                    self._t_counts[k] = self._t_counts.get(k, 0) + v
                self._t_probes += int(probe)
            loss_u = self.u_normalize(
                F.cross_entropy(logits, targets, reduction='none'),
                self._sel, valid_u, ctx)
        self._g_hard, self._probe = None, {}
        if self._probe_due(ctx):
            # Gradient the loop's own hard CE would give at this step: the size
            # and direction of the arm's U loss are read against it.
            w = (float(ctx['args'].loss_u_weight)
                 if ctx['args'].loss_u_mode == 'fixed' else 1.0)
            hard = U.normalize_u(
                F.cross_entropy(logits, self._t_pseudo, reduction='none'),
                self._sel, valid_u, 'valid')
            params = [p for _, p in ctx['named_params']]
            self._g_hard = torch.autograd.grad(hard * w, params, retain_graph=True,
                                               allow_unused=True)
            self._probe = {'hard_loss_u': float(hard.item())}
            if self.feature:
                self._probe.update(feat)
        return logits, loss_u

    # -- gradient composition -------------------------------------------------
    def grad_mode(self, ctx):
        return self.grad_mode_name

    def r_target(self, ctx):
        if self.args.grad_mode == 'ratio_hold':
            return self.r_target_const
        if self.r_table is None:
            return None
        first = self.r_table[0][0]
        e = min(max(int(ctx['epoch']), first), self.r_table[-1][0])
        return float(self.r_table[e - first][1])

    def intervention_generator(self, ctx):
        return self._generator(ctx, 51)

    def probe_extra(self, g_s, h_u, ctx):
        out = dict(self._probe)
        if self._g_hard is not None:
            # _reductions(a, b) = (||a||^2, ||b||^2, <a, b>)
            h2 = M._reductions(h_u, h_u)[0]
            k2, _, dk = M._reductions(self._g_hard, h_u)
            nh, nk = math.sqrt(h2), math.sqrt(k2)
            out.update({'hard_grad_norm': nk,
                        'cos_u_hard': dk / (nh * nk) if nh > 0 and nk > 0 else float('nan'),
                        'norm_ratio_u_hard': nh / nk if nk > 0 else float('nan')})
        self._g_hard, self._probe = None, {}
        return out

    # -- learning rate after a fork -------------------------------------------
    def fork_extra(self, args, model, model_ema, optimizer, info):
        if not getattr(args, 'fork_continue', False):
            return None
        per_epoch = int(info.get('iters_per_epoch')
                         or max(info['iter_num'] // (info['epoch'] + 1), 1))
        self.fork_start = info['iter_num']
        epochs = (int(args.max_epochs or 0) or int(args.schedule_epochs or 0)
                  or int(self.cfg['epochs']))
        self.fork_end = epochs * per_epoch
        return None

    def lr_override(self, iters, native_lr, ctx):
        if self.lr_mode == 'native' or self.fork_start is None:
            return None
        if self.lr_mode == 'const':
            return self.lr_mid
        u = (float(iters) - self.fork_start) / max(self.fork_end - self.fork_start, 1)
        return M.lr_restart_poly(min(max(u, 0.0), 1.0), self.lr_mid,
                                 float(self.args.lr_power))

    # -- per-step logging ------------------------------------------------------
    def note_grad_step(self, split_stats, interv_stats, update_norm, ctx):
        self._steps += 1
        if update_norm is not None:
            self._upd.add(update_norm=update_norm)
            self._pend_upd = update_norm
        row = dict(interv_stats or split_stats or {})
        if not row:
            return
        it = int(ctx['iter_num'])                      # global step, 0-based
        if self.grad_mode_name is not None:            # statistics over ALL steps
            self._g_all.add(**row)
            self._degenerate += int(bool(interv_stats.get('degenerate')))
            self._intervened += int(interv_stats.get('intervened', 0.0) > 0)
            due = bool(self.interv_every) and it % self.interv_every == 0
        else:                                          # natural: sampled steps only
            self._g_rows.add(**row)
            due = split_stats is not None
        if not due:
            return
        if self._pend_upd is not None:               # the update norm of this
            row['update_norm'] = self._pend_upd       # (or the last sampled) step
            self._pend_upd = None
        art = ctx.get('artifacts')
        if art is not None:
            art.extra_csv('mech_grad', ROW_COLUMNS).row(
                iter_num=it + 1, iters=int(ctx['iters']), epoch=int(ctx['epoch']),
                **{k: row[k] for k in ROW_COLUMNS if k in row})

    def on_epoch_end(self, epoch, trigger_state, artifacts):
        super().on_epoch_end(epoch, trigger_state, artifacts)
        if artifacts is None:
            return
        if self._t_counts or self._soft.sum:
            row = {'epoch': int(epoch), 'n_probe_steps': int(self._t_probes)}
            row.update({k: v for k, v in self._t_counts.items() if k in TARGET_COUNT_KEYS})
            row.update(self._soft.means())
            cols = (['epoch', 'n_probe_steps', 'soft_max_prob', 'soft_kl_hard']
                    + list(TARGET_COUNT_KEYS)
                    + [f'{p}_c{c}' for c in range(self.nclass)
                       for p in ('sel_before', 'sel_after', 'pl_before', 'pl_after')])
            if 'n_sel_usable' in self._t_counts and self._t_counts['n_sel_usable']:
                n = max(self._t_counts['n_sel_usable'], 1)
                row['sel_acc_before'] = self._t_counts['n_sel_correct_before'] / n
                row['sel_acc_after'] = self._t_counts['n_sel_correct_after'] / n
                cols += ['sel_acc_before', 'sel_acc_after']
            for c in range(self.nclass):
                for p in ('sel_before', 'sel_after', 'pl_before', 'pl_after'):
                    row[f'{p}_c{c}'] = self._t_counts.get(f'{p}_c{c}', 0)
            artifacts.extra_csv('mech_targets_epoch', cols).row(**row)
            self._t_counts, self._t_probes = {}, 0
            self._soft = _RunningSum()
        g = {'epoch': int(epoch), 'n_steps': int(self._steps)}
        g.update(self._g_all.means() if self.grad_mode_name else self._g_rows.means())
        g.update(self._upd.means())
        g['degenerate_frac'] = self._degenerate / max(self._steps, 1)
        g['intervened_frac'] = self._intervened / max(self._steps, 1)
        artifacts.extra_csv('mech_grad_epoch', EPOCH_COLUMNS).row(
            **{k: g[k] for k in EPOCH_COLUMNS if k in g})
        artifacts.flush_extras()
        self._g_all = self._g_rows = self._upd = _RunningSum()
        self._pend_upd = None
        self._degenerate = self._intervened = self._steps = 0


def harness_factory(args, cfg):
    if getattr(args, 'sgdyna_mode', 'none') != 'none':
        from semi.experiments.sgdyna_harness import SGDynaHarness
        args.umech_v2 = True               # the D arms carry the V2 diagnostics
        return SGDynaHarness(args, cfg)
    if getattr(args, 'umech_v2', False):
        from semi.experiments.umech_v2_harness import UMechV2Harness
        return UMechV2Harness(args, cfg)
    return UMechHarness(args, cfg)


def refuse_cancelled(argv):
    """An arm cancelled in the registry (no stage, CANCELLED in its notes) is
    never started, whatever a worker that was launched earlier still has in
    its plan. Checked before anything is created."""
    if '--exp' not in argv:
        return
    exp = argv[argv.index('--exp') + 1] if argv.index('--exp') + 1 < len(argv) else ''
    if os.environ.get('UMECH_ALLOW_CANCELLED') == '1':
        return
    from semi.experiments import u_mech_arms as A
    for arm in A.build_arms():
        if (arm.kind == 'new' and arm.stage is None and exp.endswith('_' + arm.name)
                and 'CANCELLED' in (arm.notes or '')):
            sys.exit(f'REFUSED: {arm.id} ({exp}) is cancelled in the registry and is not run.')




def load_cfg(path):
    with open(path, 'r') as fh:
        return yaml.load(fh, Loader=yaml.Loader)


if __name__ == '__main__':
    refuse_cancelled(sys.argv)
    # Research Task SGDyna (2026-12-10): an arm paused in the experiment registry
    # is never STARTED (the registry is re-read here).
    from semi.experiments.sgdyna import registry as _sgdyna_registry
    _sgdyna_registry.guard(sys.argv)
    research_main(os.path.abspath(__file__), harness_factory,
                  extra_arg_fn=add_u_mech_args)
