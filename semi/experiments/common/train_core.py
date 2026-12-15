# Faithful copy of semi/TriggerMatchV2.py:main()'s training loop with explicit,
# documented injection points for the research experiments.
#
# FIDELITY MAP (line numbers refer to semi/TriggerMatchV2.py at audit HEAD
# 0e9310a; every unchanged block is copied verbatim unless noted):
#   model/EMA/AdamW build           :510-524   -> copied verbatim
#   datasets / TwoStreamBatchSampler:528-552   -> copied; optional recording or
#                                                replay sampler swap (paired_stream)
#   iter accounting (iters/completed_iter/iter_num) :686-687,751 -> verbatim
#   teacher labelled forward + audit:693-703   -> verbatim (audit_ctx added for
#                                                policies that need raw tensors)
#   pseudo-label generation         :705-707   -> verbatim, behind default hooks
#                                                (u_teacher_forward /
#                                                u_pseudo_labels)
#   mask build                      :709-717   -> harness.build_mask (this is the
#                                                intervention point)
#   supervised loss                 :719-726   -> weighted_supervised_loss
#                                                (bit-identical to TMV2 for binary
#                                                masks; unit-tested)
#   U loss /valid_u.sum()           :728-733   -> verbatim, behind default hooks
#                                                (u_select / u_normalize);
#                                                U-gain arms override ONE hook
#   loss_u_mode weights             :735-746   -> verbatim unless the schedule
#                                                hook u_weight returns a float
#   zero_grad/backward/step         :748-750   -> verbatim (+optional sampled
#                                                grad-norm logging between
#                                                backward and step; +optional
#                                                exact L/U gradient split)
#   poly LR / EMA                   :754-762   -> verbatim (lr uses `iters`,
#                                                ema_ratio uses `iters`, buffers
#                                                included)
#   controller update AFTER step    :766-785   -> harness.controller_update
#   transitions + per-iter TB       :787-888   -> copied (+CSV artifacts)
#   epoch audit summary             :891-927   -> copied (+per_class_epoch.csv)
#   validation cadence              :934       -> `epoch >= int(epochs*0.7)`,
#                                                parameterized via
#                                                --val_start_frac/--val_every
#                                                whose defaults (0.7/1) reproduce
#                                                TMV2 exactly
#   checkpoints                     :977-1024  -> research format (adds
#                                                rng_states + research_meta)
import logging
import os
import pprint
import random
import shutil
import sys
import time
from copy import deepcopy

import numpy as np
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader, ConcatDataset
from torch.utils.tensorboard import SummaryWriter

from utils.fixmatch_protocol import (DEFAULT_U_WEIGHT, next_lr, teacher_decay,
                                     configure_determinism, reference_optimizer)
from utils.research_cli import dataset_parser
from . import tmv2
from .logging_io import RunArtifacts, VALIDATION_COLUMNS
from .paired_stream import (RecordingTwoStreamSampler, ReplayBatchSampler,
                            capture_rng_states, restore_rng_states)
from .protocol import (effective_args, ensure_fresh_dir, git_state,
                       validate_dataset)
from .supervised_loss_adapter import weighted_supervised_loss

from utils.efficient import SemiOrgan, mix_collate_fn  # noqa: E402
from models.model import unet_3D_wtcls, kaiming_normal_init_weight  # noqa: E402
from utils.classes import CLASSES  # noqa: E402
from utils.datasets import DATASET_CONFIGS  # noqa: E402
from utils.util import (AverageMeter, count_params, init_log,  # noqa: E402
                        log_best_checkpoint, log_epoch_header)
from utils.val import evaluate_3d  # noqa: E402


# ---------------------------------------------------------------------------
# Research CLI block appended on top of tmv2.get_parser()
# ---------------------------------------------------------------------------

def add_research_args(parser):
    g = parser.add_argument_group('research protocol')
    g.add_argument('--experiment_tag', type=str, default='',
                   help='Short tag folded into the experiment id / output dir.')
    g.add_argument('--resume', action='store_true', default=False,
                   help='Allow continuing an EXISTING research run dir '
                        '(never auto: fresh dirs refuse to be reused).')
    g.add_argument('--init_checkpoint', type=str, default=None,
                   help='Initialize weights/EMA/optimizer/trigger_state from an '
                        'existing TMV2/research checkpoint (Phase-2 probes). '
                        'Marked non-exact for old checkpoints (no RNG state).')
    g.add_argument('--init_rng_from_checkpoint', action='store_true', default=False,
                   help='Restore RNG states when the init checkpoint carries them.')
    g.add_argument('--loader_workers', type=int, default=6,
                   help='DataLoader workers. 0 = in-process loading, required '
                        'for exact_replay pairing (worker RNG is then restored '
                        'from the fork snapshot).')
    g.add_argument('--replay_batches', type=str, default=None,
                   help='Replay a recorded batch stream (batches.json) instead '
                        'of the RNG-driven TwoStreamBatchSampler.')
    g.add_argument('--record_batches', type=str, default=None,
                   help='Path to write the recorded batch stream while training.')
    g.add_argument('--max_iterations', type=int, default=0,
                   help='Safety stop after N optimizer iterations (0 = off). '
                        'Smoke/diagnostic only; does not redefine the schedule.')
    g.add_argument('--max_epochs', type=int, default=0,
                   help='Safety stop after N epochs (0 = full cfg["epochs"]).')
    g.add_argument('--dry_run', action='store_true', default=False,
                   help='Build datasets/model, validate protocol, write '
                        'artifacts, run ZERO training iterations, exit.')
    g.add_argument('--val_start_frac', type=float, default=0.7,
                   help='Validation starts at epoch >= epochs*frac (TMV2: 0.7).')
    g.add_argument('--val_every', type=int, default=1,
                   help='Validate every N epochs once started (TMV2: 1).')
    g.add_argument('--val_max_cases', type=int, default=0,
                   help='Cap validation to the first N val cases (probes only; '
                        '0 = full split). Diagnostic use, never model selection.')
    g.add_argument('--log_grad_norm_every', type=int, default=0,
                   help='Sample the total gradient norm every N iters (0 = off).')
    g.add_argument('--schedule_record_every', type=int, default=1,
                   help='Write a mask_schedule.jsonl entry every N iters. >1 '
                        'marks budget replay as approximate (strict_matched=False).')
    g.add_argument('--mask_rng_seed', type=int, default=2026,
                   help='Dedicated torch.Generator seed for random-budget masks '
                        '(isolated from the global training RNG).')
    # ---- U-term study (loop-level knobs; every default is OFF, so the plain
    # TMV2 loop is untouched unless one of these is set explicitly) ----
    g.add_argument('--log_u_diag_every', type=int, default=0,
                   help='Write a U diagnostics row every N iters plus one '
                        'exact per-epoch aggregate (0 = off).')
    g.add_argument('--log_grad_split_every', type=int, default=0,
                   help='Split the backward into L and lambda*U every N iters '
                        'to log their gradient norms / cosine (0 = off).')
    g.add_argument('--train_eval_max_cases', type=int, default=0,
                   help='Also evaluate on the first N LABELLED TRAINING cases '
                        'at each validation: train Dice - val Dice is the '
                        'generalisation gap (0 = off).')
    g.add_argument('--u_names_from', type=str, default='train_u',
                   help='Which volumes form the "unlabeled" pool: train_u (the '
                        'real split), train_l, train_l_hidden, val, or a text '
                        'file of case names.')
    g.add_argument('--u_image_subdir', type=str, default=None,
                   help='h5 directory of the U pool (default: unlabeled_h5 for '
                        'train_u, labeled_h5 otherwise).')
    g.add_argument('--u_pool_size', type=int, default=0,
                   help='Keep only the first k UNIQUE volumes of the pool, '
                        'cycled so iterations/epoch stay unchanged (0 = all).')
    g.add_argument('--u_pool_sample', type=str, default='first',
                   choices=('first', 'random'),
                   help='How --u_pool_size takes the k volumes: the first k of '
                        'the pool list (default, every arm before SGDyna) or a '
                        'case-level random sample without replacement drawn '
                        'with --u_pool_seed (the real train_u list is sorted).')
    g.add_argument('--u_pool_seed', type=int, default=0,
                   help='Seed of --u_pool_sample random (the run seed).')
    g.add_argument('--u_gt_diagnostic', action='store_true', default=False,
                   help='Ground truth of the U-pool volumes rides along with '
                        'each batch for GT-verified pseudo-label diagnostics '
                        '(needs labels in the h5). Diagnostic only.')
    return parser


# ---------------------------------------------------------------------------
# Harness: the ONLY places where experiments may intervene
# ---------------------------------------------------------------------------

class ResearchHarness:
    """Injection points around the unchanged TMV2 loop.

    Defaults reproduce the plain TMV2 baseline (trigger_fixed / all_mastered)."""

    audit_enabled = True

    def init_state(self, trigger_state, args, cfg):
        return trigger_state

    def build_mask(self, ctx):
        """ctx: dict(mask_x, mastered_for_loss, teacher_conf, teacher_pred,
        iter_num, epoch, args, cfg, nclass, generator). Returns
        (voxel_weight, info)."""
        from .masks import mask_weight_tm2
        return mask_weight_tm2(
            ctx['mask_x'], ctx['mastered_for_loss'], ctx['teacher_conf'],
            ctx['teacher_pred'], ctx['args'].mastered_mask_mode,
            ctx['args'].mastered_mask_conf_thresh, ctx['nclass'])

    def controller_update(self, trigger_state, batch_metrics, audit_ctx,
                          epoch, iter_num):
        p = dict(
            warmup_iters=audit_ctx['warmup_iters'],
            metric_ema_decay=audit_ctx['args'].trigger_metric_ema_decay,
            enter_recall_thresh=audit_ctx['args'].trigger_enter_recall_thresh,
            enter_error_thresh=audit_ctx['args'].trigger_enter_error_thresh,
            exit_recall_thresh=audit_ctx['args'].trigger_exit_recall_thresh,
            exit_error_thresh=audit_ctx['args'].trigger_exit_error_thresh,
            patience_iters=audit_ctx['args'].trigger_patience_iters,
            restore_patience_iters=audit_ctx['args'].restore_patience_iters,
            no_prediction_restore_patience_iters=audit_ctx['args'].no_prediction_restore_patience_iters,
            min_evidence_updates=audit_ctx['args'].trigger_min_evidence_updates,
        )
        return tmv2.update_trigger_state_iteration(
            trigger_state, batch_metrics, epoch=epoch, iter_num=iter_num,
            warmup_iters=p['warmup_iters'],
            metric_ema_decay=p['metric_ema_decay'],
            enter_recall_thresh=p['enter_recall_thresh'],
            enter_error_thresh=p['enter_error_thresh'],
            exit_recall_thresh=p['exit_recall_thresh'],
            exit_error_thresh=p['exit_error_thresh'],
            trigger_patience_iters=p['patience_iters'],
            restore_patience_iters=p['restore_patience_iters'],
            no_prediction_restore_patience_iters=p['no_prediction_restore_patience_iters'],
            min_evidence_updates=p['min_evidence_updates'],
            enter_ema=audit_ctx['args'].enter_ema,
            exit_ema=audit_ctx['args'].exit_ema,
            enter_use_error=audit_ctx['args'].enter_use_error,
            exit_use_error=audit_ctx['args'].exit_use_error,
        )

    def modify_u_selection(self, selected_u, mask_u_w, conf_u_w, valid_u, args):
        return selected_u

    # -- U-term hooks. Defaults are the exact TMV2 expressions; a study harness
    #    overrides ONE of them per arm so arm and reference differ in one knob.
    #    ctx: dict(epoch, iter_num, iters, progress, trigger_state, nclass,
    #              args, cfg, generator).
    def u_teacher_forward(self, model_ema, img_w, ctx):
        return model_ema(img_w)

    def u_pseudo_labels(self, logits, ctx):
        return logits.softmax(dim=1).max(dim=1)

    def u_targets(self, mask_u_w, ctx):
        return mask_u_w

    def u_student_view(self, img_w, img_s, ctx):
        return img_s

    def u_select(self, selected_u, conf_u_w, mask_u_w, valid_u, ctx):
        """Numerator weights; float maps are allowed (soft selection)."""
        return selected_u

    def u_normalize(self, loss_u_map, selected_u, valid_u, ctx):
        return (loss_u_map * selected_u).sum() / valid_u.sum().clamp_min(1)

    def u_weight(self, progress, ctx):
        """Return a float to REPLACE the loss_u_mode logic, or None to keep it."""
        return None

    def u_forward_active(self, lambda_u, ctx):
        """False skips the student's U forward entirely (a lambda=0 arm then
        consumes no dropout RNG and updates nothing)."""
        return True

    # -- mechanism hooks (U-mech study). Every default is a no-op: a run that
    #    does not override them keeps the loop below unchanged.
    def grad_mode(self, ctx):
        """Name of a gradient composition (u_mech.GRAD_MODES) or None."""
        return None

    def r_target(self, ctx):
        """Target ratio of the ratio_hold modes."""
        return None

    def intervention_generator(self, ctx):
        """torch.Generator of the randomised interventions (never the global RNG)."""
        return None

    def lr_override(self, iters, native_lr, ctx):
        """A float REPLACES the native poly learning rate; None keeps it."""
        return None

    def u_loss_override(self, model, model_ema, img_w, img_s, valid_u, ctx):
        """(student_logits_or_None, loss_u) replacing the CE-on-pseudo-labels
        U loss, or None."""
        return None

    # -- gradient-group hooks (Research Task SGDyna). Both default to "not
    #    used", so the loop below is unchanged for every other harness.
    def split_group(self, labeled_data, unlabeled_data, iters):
        """A harness whose batch stream carries several unlabelled batches per
        step returns the (labelled, unlabelled) pair the loop itself processes;
        None keeps the batch as loaded."""
        return None

    def backward_override(self, loss_l, loss_u_weighted, ctx, probe=False):
        """Take over the backward pass of one step. Returns
        (pre-intervention stats, applied-gradient info) with p.grad already
        holding the gradient the optimizer should use, or None for the loop's
        own paths. Only consulted when u_ctx is complete (the SGDyna harness)."""
        return None

    def note_grad_step(self, split_stats, interv_stats, update_norm, ctx):
        """After every optimizer step: the sampled gradient statistics (None
        when the step was not sampled)."""
        return None

    def fork_extra(self, args, model, model_ema, optimizer, info):
        """After an --init_checkpoint load: adjust the forked state."""
        return None

    def probe_extra(self, g_s, h_u, ctx):
        """Extra statistics of a sampled gradient step (a dict)."""
        return {}

    # -- checkpoint side state (e.g. a frozen teacher), saved under
    #    research_meta so a resumed run reproduces the uninterrupted one.
    def checkpoint_extra(self):
        return {}

    def load_checkpoint_extra(self, research_meta, model_ema):
        return None

    # -- provenance: a U-study harness reports the ONE knob that differs from
    #    the reference loop, so it lands in config_effective / summary.
    def u_term_spec(self):
        return None

    def note_iteration(self, record):
        return record

    def on_epoch_end(self, epoch, trigger_state, artifacts):
        pass


# ---------------------------------------------------------------------------
# Code snapshot (selective; documented deviation from TMV2's full copy)
# ---------------------------------------------------------------------------

def snapshot_code(cp_path, entry_file):
    """Copy the code this experiment actually imports: utils/, configs/,
    models/, semi/experiments/, plus the entry file. TMV2's snapshot also
    copies methods/ and scripts/; we deliberately skip them (large, unused by
    the research entries, and scripts/ holds multi-MB run logs)."""
    include = ['utils', 'configs', 'models', 'semi/experiments']
    target_dir = os.path.join(cp_path, 'code')
    os.makedirs(target_dir, exist_ok=True)
    root = tmv2.PROJECT_ROOT
    for item in include:
        src = os.path.join(root, item)
        dst = os.path.join(target_dir, item.replace('/', '__'))
        if os.path.isdir(src):
            shutil.copytree(src, dst, dirs_exist_ok=True,
                            ignore=shutil.ignore_patterns('__pycache__', '*.pyc', 'logs'))
    if entry_file:
        shutil.copy2(entry_file, os.path.join(target_dir, os.path.basename(entry_file)))


# ---------------------------------------------------------------------------
# The loop
# ---------------------------------------------------------------------------

def _u_forward_active(args, harness, w_override, u_ctx):
    """Does the student's U forward run this iteration? lambda_u is known up
    front for a schedule override or loss_u_mode=fixed; otherwise (sigmoid /
    ratio modes) the forward always runs. The base harness answers True, so
    the plain loop never skips."""
    lam = (w_override if w_override is not None
           else (float(args.loss_u_weight) if args.loss_u_mode == 'fixed' else None))
    return lam is None or harness.u_forward_active(lam, u_ctx)


def _u_data_knobs(args):
    """U-pool knobs as a dict, or None when every knob is at its default (the
    loop then builds the plain SemiOrgan('train_u') exactly as before)."""
    knobs = dict(names_from=getattr(args, 'u_names_from', 'train_u') or 'train_u',
                 image_subdir=getattr(args, 'u_image_subdir', None),
                 pool_size=int(getattr(args, 'u_pool_size', 0) or 0),
                 with_gt=bool(getattr(args, 'u_gt_diagnostic', False)))
    if (getattr(args, 'u_pool_sample', 'first') or 'first') != 'first':
        # only the random case-level sample (SGDyna pool200) adds a knob
        knobs['pool_sample'] = args.u_pool_sample
        knobs['pool_seed'] = int(getattr(args, 'u_pool_seed', 0) or 0)
    if (knobs['names_from'] == 'train_u' and knobs['image_subdir'] is None
            and knobs['pool_size'] == 0 and not knobs['with_gt']
            and 'pool_sample' not in knobs):
        return None
    return knobs


def run_training(args, cfg, save_path, cp_path, harness, logger=None,
                 artifacts=None):
    """Run one research training run. Mirrors semi/TriggerMatchV2.py:main with
    the harness injection points; returns the artifacts summary dict."""
    logger = logger or init_log('global', logging.INFO, os.path.join(save_path, args.exp))
    logger.propagate = 0
    writer = SummaryWriter(save_path)

    nclass = int(cfg['nclass'])
    model = unet_3D_wtcls(in_chns=1, class_num=nclass).cuda()
    model = kaiming_normal_init_weight(model).cuda()
    conf_thresh = float(cfg['conf_thresh'])

    model_ema = deepcopy(model)
    model_ema.eval()
    for param in model_ema.parameters():
        param.requires_grad = False

    optimizer = reference_optimizer(model.parameters(), cfg['lr'])
    criterion_u = nn.CrossEntropyLoss(reduction='none').cuda()

    u_knobs = _u_data_knobs(args)
    if u_knobs is None:
        trainset_u = SemiOrgan('train_u', args, cfg['crop_size'])
        train_collate = mix_collate_fn
    else:
        from .u_data import build_train_u, u_diag_collate_fn
        trainset_u = build_train_u(args, cfg['crop_size'], **u_knobs)
        train_collate = u_diag_collate_fn if u_knobs['with_gt'] else mix_collate_fn
    trainset_l = SemiOrgan('train_l', args, cfg['crop_size'])
    valset = SemiOrgan('val', args, cfg['crop_size'])
    if getattr(args, 'val_max_cases', 0):
        valset.name_list = valset.name_list[:int(args.val_max_cases)]
        valset._cache = None  # never a partial cache
    valloader = DataLoader(valset, batch_size=1, pin_memory=True,
                           num_workers=2, drop_last=False)

    labeled_bs = cfg['batch_size']
    unlabeled_bs = cfg['batch_size']
    total_batch_size = labeled_bs + unlabeled_bs
    train_dataset = ConcatDataset([trainset_l, trainset_u])
    labeled_idxs = list(range(0, len(trainset_l)))
    unlabeled_idxs = list(range(len(trainset_l), len(trainset_l) + len(trainset_u)))

    recorder = None
    if getattr(args, 'replay_batches', None):
        from .paired_stream import load_recorded_batches
        batches = load_recorded_batches(args.replay_batches)
        batch_sampler = ReplayBatchSampler(batches)
        logger.info('Replaying recorded batch stream: %d batches', len(batch_sampler))
    else:
        recorder = RecordingTwoStreamSampler(
            primary_indices=unlabeled_idxs, secondary_indices=labeled_idxs,
            batch_size=total_batch_size, secondary_batch_size=labeled_bs)
        batch_sampler = recorder
        if int(getattr(harness, 'u_group_size', 1) or 1) > 1:
            # SGDyna D0-D3: K reference batches per optimizer step; the same
            # number of steps per epoch (len), K passes over the unlabelled pool.
            from semi.experiments.sgdyna.group_stream import GroupBatchSampler
            batch_sampler = GroupBatchSampler(recorder, int(harness.u_group_size))
    trainloader = DataLoader(
        train_dataset, batch_sampler=batch_sampler,
        num_workers=int(getattr(args, 'loader_workers', 6)),
        pin_memory=True, collate_fn=train_collate)

    # --schedule_epochs stretches the LR / progress time scale (extended-budget
    # arms); unset, the schedule is the TMV2 one.
    schedule_epochs = int(getattr(args, 'schedule_epochs', 0) or 0) or int(cfg['epochs'])
    total_epochs = int(getattr(args, 'max_epochs', 0) or 0) or schedule_epochs
    total_iters = len(trainloader) * schedule_epochs  # schedule as in TMV2
    trigger_warmup_iters = int(args.trigger_warmup_epochs * len(trainloader))
    logger.info('Total iters: %d; warmup iters: %d; epochs actually run: %d',
                total_iters, trigger_warmup_iters, total_epochs)
    total_params_m = round(count_params(model), 3)

    pre_best_dice = 0.0
    pre_best_dice_ema = 0.0
    best_epoch = 0
    best_epoch_ema = 0
    epoch = -1
    iter_num = 0
    trigger_state = tmv2.create_trigger_state(nclass)
    trigger_state = harness.init_state(trigger_state, args, cfg)

    logger.info('Total params: %.3fM', total_params_m)

    # --- resume / init-from -------------------------------------------------
    from .checkpoints import (load_checkpoint_file, load_tmv2_run,
                              make_research_checkpoint, save_research_checkpoint)
    # 从同一权重分叉时还要对齐随机流，否则裁剪和增强差异会混入干预效果。
    # 仅加载模型参数无法保证两个实验看到相同的样本序列。
    rng_fork = None
    if getattr(args, 'init_checkpoint', None):
        info = load_tmv2_run(args.init_checkpoint, model=model, model_ema=model_ema,
                             optimizer=optimizer, nclass=nclass, logger=logger)
        harness.load_checkpoint_extra(info.get('research_meta') or {}, model_ema)
        if getattr(args, 'fork_continue', False):
            # Branch of an existing trajectory: keep its place on the global
            # timeline (epoch, iteration, LR position) instead of starting a
            # new schedule at epoch 0.
            epoch = info['epoch']
            iter_num = info['iter_num']
        else:
            epoch = -1  # probes always start at epoch 0 in their own schedule space
            iter_num = 0
        pre_best_dice = 0.0
        pre_best_dice_ema = 0.0
        if info['trigger_state'] is not None:
            trigger_state = info['trigger_state']
            trigger_state = harness.init_state(trigger_state, args, cfg)
        logger.info('*** Initialized from %s (epoch %d, iter %d, exact_resume=%s)',
                    args.init_checkpoint, info['epoch'], info['iter_num'],
                    info['exact_resume'])
        rng_fork = capture_rng_states()  # fork snapshot for branch pairing
        start_time = time.time()
        # A branch resumes the parent's random stream (batch order, worker
        # seeds, dropout) from --fork_rng_from, or from its own checkpoint.
        rng_src = (getattr(args, 'fork_rng_from', None)
                   if getattr(args, 'fork_continue', False) else None)
        if rng_src is None and getattr(args, 'fork_continue', False):
            rng_src = args.init_checkpoint
        if rng_src is not None:
            raw = load_checkpoint_file(rng_src)
            if 'rng_states' in raw:
                restore_rng_states(raw['rng_states'])
                logger.info('*** Branch RNG state restored from %s', rng_src)
            else:
                logger.info('*** Branch WITHOUT RNG state (%s): approximate '
                            'pairing only.', rng_src)
        if getattr(args, 'fork_teacher_from', None):
            # Pseudo-labels from a teacher of another training state.
            model_ema.load_state_dict(load_checkpoint_file(args.fork_teacher_from)['model_ema'])
            logger.info('*** EMA teacher replaced by %s', args.fork_teacher_from)
        harness.fork_extra(args, model, model_ema, optimizer,
                         dict(info, iters_per_epoch=len(trainloader),
                              total_iters=total_iters))
    else:
        latest_path = os.path.join(cp_path, 'latest.pth')
        if os.path.exists(latest_path) and getattr(args, 'resume', False):
            ckpt = load_tmv2_run(latest_path, model=model, model_ema=model_ema,
                                 optimizer=optimizer, nclass=nclass, logger=logger)
            harness.load_checkpoint_extra(ckpt.get('research_meta') or {}, model_ema)
            epoch = ckpt['epoch']
            iter_num = ckpt['iter_num']
            pre_best_dice = ckpt['previous_best']
            pre_best_dice_ema = ckpt['previous_best_ema']
            best_epoch = ckpt['best_epoch']
            best_epoch_ema = ckpt['best_epoch_ema']
            start_time = ckpt.get('start_time') or time.time()
            trigger_state = ckpt['trigger_state'] or trigger_state
            trigger_state = harness.init_state(trigger_state, args, cfg)
            if ckpt['has_rng_states']:
                from .checkpoints import load_checkpoint_file
                raw = load_checkpoint_file(latest_path)
                restore_rng_states(raw['rng_states'])
                logger.info('Restored RNG states from research checkpoint '
                            '(exact_resume within this run family).')
            else:
                logger.info('Resumed WITHOUT RNG state: approximate continuation.')
            logger.info('************ Load from checkpoint at epoch %i', epoch)
        else:
            start_time = time.time()

    if getattr(args, 'dry_run', False):
        logger.info('DRY RUN: protocol validated, zero training iterations.')
        writer.close()
        if artifacts is not None:
            return artifacts.write_summary(status='dry_run',
                                           total_iters=total_iters,
                                           trainloader_len=len(trainloader))
        return {'status': 'dry_run'}

    mask_generator = torch.Generator(device='cpu').manual_seed(int(args.mask_rng_seed))
    val_class_ids = list(range(1, nclass))
    # U-term diagnostics / train-fit evaluation (both OFF by default).
    u_diag = None
    u_diag_every = int(getattr(args, 'log_u_diag_every', 0) or 0)
    grad_split_every = int(getattr(args, 'log_grad_split_every', 0) or 0)
    # Sampled per-part gradient diagnostics and the optimizer update norm
    # (U-mech study; both OFF by default).
    layer_every = int(getattr(args, 'log_grad_layer_every', 0) or 0)
    upd_every = int(getattr(args, 'log_update_norm_every', 0) or 0)
    named_params = list(model.named_parameters())
    # Full (forkable) checkpoints at these epochs, next to latest.pth.
    fork_save = {int(x) for x in str(getattr(args, 'save_full_epochs', '') or
                                     '').replace(';', ',').split(',') if x.strip()}
    if getattr(args, 'fork_continue', False) and epoch >= 0:
        # The optimizer was just rebuilt with the constructor LR (cfg['lr']):
        # a branch's first step must run at the LR of its place on the schedule.
        iters0 = (epoch + 1) * len(trainloader)
        native0 = cfg['lr'] * max(1.0 - iters0 / max(total_iters, 1), 0.0) ** 0.9
        lr0 = harness.lr_override(iters0, native0, dict(epoch=epoch + 1, iters=iters0,
                                                         total_iters=total_iters))
        optimizer.param_groups[0]['lr'] = float(lr0 if lr0 is not None else native0)
        logger.info('Branch first-step LR set to %.6g', optimizer.param_groups[0]['lr'])
    if u_diag_every > 0:
        from .u_term import UDiagCollector
        u_diag = UDiagCollector(nclass, conf_thresh,
                                has_gt=bool(getattr(args, 'u_gt_diagnostic', False)))
        logger.info('U diagnostics every %d iters (GT-verified block: %s)',
                    u_diag_every, u_diag.has_gt)
    train_eval_loader = None
    if int(getattr(args, 'train_eval_max_cases', 0) or 0):
        from .u_data import build_train_eval_loader
        train_eval_loader, train_eval_names = build_train_eval_loader(
            args, cfg['crop_size'], int(args.train_eval_max_cases))
        logger.info('Train-fit evaluation on %d labelled training cases: %s',
                    len(train_eval_names), train_eval_names)
    stop_reason = 'completed'

    for epoch in range(epoch + 1, total_epochs):
        epoch_start_time = time.time()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        log_epoch_header(logger, epoch, cfg['epochs'], best_metrics=[
            {'name': 'mDice model', 'value': pre_best_dice, 'epoch': best_epoch},
            {'name': 'ema', 'value': pre_best_dice_ema, 'epoch': best_epoch_ema},
        ])
        total_loss = AverageMeter()
        is_best = False
        model.train()
        model_ema.eval()

        active_names = [tmv2._class_name(cfg['dataset'], c)
                        for c in range(1, nclass) if not bool(trigger_state['mastered'][c])]
        mastered_names = [tmv2._class_name(cfg['dataset'], c)
                          for c in range(1, nclass) if bool(trigger_state['mastered'][c])]
        logger.info('Labeled-active fg classes at epoch start (%d): %s',
                    len(active_names), active_names)
        logger.info('MASTERED fg classes at epoch start (%d): %s',
                    len(mastered_names), mastered_names)
        epoch_trigger_stats = tmv2.new_epoch_trigger_stats(nclass)
        epoch_schedule_totals = {}

        for i, (labeled_data, unlabeled_data) in enumerate(trainloader):
            grouped = harness.split_group(labeled_data, unlabeled_data,
                                          epoch * len(trainloader) + i)
            if grouped is not None:
                labeled_data, unlabeled_data = grouped
            img_x, mask_x = labeled_data
            img_w, img_s, ignore_mask = unlabeled_data[:3]
            # 5th element only with --u_gt_diagnostic (DIAGNOSTIC ONLY).
            gt_u = unlabeled_data[4] if len(unlabeled_data) > 4 else None
            img_x, mask_x = img_x.cuda(non_blocking=True), mask_x.cuda(non_blocking=True)
            img_w, img_s = img_w.cuda(non_blocking=True), img_s.cuda(non_blocking=True)
            ignore_mask = ignore_mask.cuda(non_blocking=True)
            if gt_u is not None:
                gt_u = gt_u.cuda(non_blocking=True)
            iters = epoch * len(trainloader) + i
            completed_iter = iter_num + 1

            # Freeze the class state for this iteration (TMV2 :691).
            mastered_for_loss = trigger_state['mastered'].clone()

            batch_trigger_metrics = {}
            teacher_conf_l = teacher_pred_l = None
            u_ctx = dict(epoch=epoch, iter_num=iter_num, iters=iters,
                         progress=completed_iter / max(total_iters, 1),
                         trigger_state=trigger_state, nclass=nclass, args=args,
                         cfg=cfg, generator=mask_generator, model=model, gt_u=gt_u,
                         named_params=named_params, optimizer=optimizer,
                         artifacts=artifacts)
            with torch.no_grad():
                pred_l_teacher = model_ema(img_x)
                if harness.audit_enabled:
                    batch_trigger_metrics, teacher_conf_l, teacher_pred_l = \
                        tmv2.compute_trigger_batch_metrics(
                            pred_l_teacher, mask_x,
                            conf_thresh=args.trigger_conf_thresh,
                            min_gt_pixels=args.trigger_min_gt_pixels_per_iter,
                            min_selected_pixels=args.trigger_min_selected_pixels_per_iter,
                            ignore_index=255)
                    tmv2.accumulate_epoch_trigger_stats(epoch_trigger_stats,
                                                        batch_trigger_metrics)
                pred_u_w = harness.u_teacher_forward(model_ema, img_w, u_ctx)
                conf_u_w, mask_u_w = harness.u_pseudo_labels(pred_u_w, u_ctx)

            if not harness.audit_enabled:
                # nomask_noaudit: synthetic neutral evidence so the controller
                # (and downstream logging) still runs its exact code path.
                batch_trigger_metrics = {
                    c: {'gt_pixels': 0, 'selected_pixels': 0,
                        'correct_hc_pixels': 0, 'wrong_hc_pixels': 0,
                        'recall': float('nan'), 'precision': float('nan'),
                        'error_rate': float('nan'),
                        'has_gt_evidence': False, 'has_prediction_evidence': False,
                        'evidence_type': 'NO_GT'}
                    for c in range(1, nclass)}
                teacher_conf_l = torch.ones_like(mask_x, dtype=torch.float32)
                teacher_pred_l = mask_x.long().clamp(min=0)

            ctx = dict(mask_x=mask_x, mastered_for_loss=mastered_for_loss,
                       teacher_conf=teacher_conf_l, teacher_pred=teacher_pred_l,
                       teacher_probs=pred_l_teacher, iter_num=iter_num, epoch=epoch,
                       args=args, cfg=cfg, nclass=nclass, generator=mask_generator)
            weight, mask_info = harness.build_mask(ctx)

            pred_l = model(img_x)
            loss_ce, loss_dice, sup_info = weighted_supervised_loss(
                pred_l, mask_x, weight,
                ce_denominator=getattr(args, 'loss_denominator_control',
                                       'retained_mean'),
                ignore_index=255)
            loss_l = (loss_ce + loss_dice) / 2.0

            valid_u = ignore_mask != 255
            selected_u = (conf_u_w >= conf_thresh) & valid_u
            selected_u = harness.modify_u_selection(selected_u, mask_u_w,
                                                    conf_u_w, valid_u, args)
            selected_u = harness.u_select(selected_u, conf_u_w, mask_u_w,
                                          valid_u, u_ctx)
            # lambda_u may be replaced by a schedule hook; the loss_u_mode logic
            # below is kept verbatim when the hook declines (returns None).
            w_override = harness.u_weight(u_ctx['progress'], u_ctx)
            u_active = _u_forward_active(args, harness, w_override, u_ctx)
            if u_active:
                alt = harness.u_loss_override(model, model_ema, img_w, img_s,
                                              valid_u, u_ctx)
                if alt is not None:
                    pred_u_student_s, loss_u = alt
                else:
                    pred_u_student_s = model(harness.u_student_view(img_w, img_s, u_ctx))
                    loss_u_map = criterion_u(pred_u_student_s,
                                             harness.u_targets(mask_u_w, u_ctx))
                    # Original FixMatch normalization, denominator untouched (TMV2 :733).
                    loss_u = harness.u_normalize(loss_u_map, selected_u, valid_u, u_ctx)
            else:
                pred_u_student_s = None
                loss_u = torch.zeros((), device=img_x.device)

            if w_override is not None:
                effective_w_u = float(w_override)
            elif args.loss_u_mode == 'fixed':
                effective_w_u = args.loss_u_weight
            elif args.loss_u_mode == 'sigmoid':
                progress = completed_iter / max(total_iters, 1)
                effective_w_u = float(1.0 / (1.0 + np.exp(-10.0 * (progress - 0.5))))
            else:
                labeled_part = sup_info['active_voxel_ratio']
                unlabeled_part = selected_u.sum().item() / max(valid_u.sum().item(), 1)
                effective_w_u = unlabeled_part / max(labeled_part + unlabeled_part, 1e-6)

            loss = loss_l + loss_u * effective_w_u

            optimizer.zero_grad(set_to_none=True)
            split_stats = None
            interv_stats = None
            update_norm = None
            upd_before = None
            gmode = harness.grad_mode(u_ctx)
            layer_due = bool(layer_every) and (i % layer_every == 0)
            split_due = bool(grad_split_every) and (i % grad_split_every == 0)
            # 研究分支在这里接管反向传播。先区分监督与无监督梯度，
            # 再对无监督分量施加干预。不得再对总损失重复 backward。
            override = harness.backward_override(
                loss_l, loss_u * effective_w_u if u_active else None, u_ctx, probe=layer_due)
            if override is not None:
                split_stats, interv_stats = override
            elif gmode is not None and gmode != 'natural':
                # A gradient intervention acts on THIS step's gradients.
                from .u_mech import backward_intervene
                split_stats, interv_stats = backward_intervene(
                    harness, gmode, loss_l,
                    loss_u * effective_w_u if u_active else None,
                    u_ctx, probe=layer_due)
            elif split_due or layer_due:
                if layer_due:
                    # Same optimizer gradient; adds the per-part diagnostics.
                    from .u_mech import backward_split_probe
                    split_stats, interv_stats = backward_split_probe(
                        harness, loss_l,
                        loss_u * effective_w_u if u_active else None, u_ctx)
                else:
                    # grad(L) + grad(w*U) == grad(L + w*U): the split changes what
                    # is LOGGED, not what the optimizer sees.
                    from .u_term import backward_split
                    split_stats = backward_split(
                        loss_l, loss_u * effective_w_u if u_active else None,
                        list(model.parameters()))
            else:
                loss.backward()
            grad_norm = ''
            if args.log_grad_norm_every and (i % args.log_grad_norm_every == 0):
                total_n = sum(float(p.grad.norm().item()) ** 2
                              for p in model.parameters() if p.grad is not None)
                grad_norm = float(total_n ** 0.5)
            if upd_every and (i % upd_every == 0):
                upd_before = [p.detach().clone() for p in model.parameters()]
            # 此时 p.grad 是送入优化器的梯度。动量、二阶矩和权重衰减都会改变真实步长，
            # 所以更新量应从 step 前后的参数差计算。
            optimizer.step()
            if upd_before is not None:
                from .u_mech import update_norm as _update_norm
                update_norm = _update_norm(model.parameters(), upd_before)
            harness.note_grad_step(split_stats, interv_stats, update_norm, u_ctx)
            iter_num = completed_iter
            total_loss.update(loss.item())

            if u_diag is not None and i % u_diag_every == 0:
                # `selected` is the run-threshold binary gate BEFORE any arm
                # intervention, so diagnostics are comparable across arms.
                u_row = u_diag.step(
                    iter_num=iter_num, epoch=epoch, teacher_logits=pred_u_w,
                    student_logits=pred_u_student_s, pseudo=mask_u_w,
                    conf=conf_u_w, valid=valid_u,
                    selected=(conf_u_w >= conf_thresh) & valid_u, gt=gt_u,
                    grad_split=split_stats)
                if artifacts is not None:
                    artifacts.extra_csv('u_diagnostics', u_diag.columns).row(**u_row)

            lr = next_lr(cfg['lr'], iters, total_iters)
            lr_new = harness.lr_override(iters, lr, u_ctx)     # None keeps the native poly LR
            if lr_new is not None:
                lr = float(lr_new)
            optimizer.param_groups[0]['lr'] = lr
            model_ema_ratio = teacher_decay(iters)
            with torch.no_grad():
                for param, param_ema in zip(model.parameters(), model_ema.parameters()):
                    param_ema.copy_(param_ema * model_ema_ratio
                                    + param.detach() * (1 - model_ema_ratio))
                for buffer, buffer_ema in zip(model.buffers(), model_ema.buffers()):
                    buffer_ema.copy_(buffer_ema * model_ema_ratio
                                     + buffer.detach() * (1 - model_ema_ratio))

            # Controller AFTER the optimization step (TMV2 :757-785).
            audit_ctx = dict(teacher_probs=pred_l_teacher, target=mask_x,
                             ignore_index=255, args=args,
                             warmup_iters=trigger_warmup_iters,
                             epoch=epoch, iter_num=iter_num)
            transitions = harness.controller_update(
                trigger_state, batch_trigger_metrics, audit_ctx, epoch, iter_num)

            for event in transitions:
                cid = event['class_id']
                cname = tmv2._class_name(cfg['dataset'], cid)
                metric = event['metric']
                logger.info(
                    '[TriggerTransition] iter=%d epoch=%d class=%d %s action=%s '
                    'reason=%s policy=%s | evidence=%s gt=%d selected=%d '
                    'correct=%d wrong=%d | EMA_recall=%.4f EMA_error=%.4f',
                    iter_num, epoch, cid, cname, event['action'], event['reason'],
                    event.get('policy', 'tmv2'), metric['evidence_type'],
                    metric['gt_pixels'], metric['selected_pixels'],
                    metric['correct_hc_pixels'], metric['wrong_hc_pixels'],
                    event['ema_recall'], event['ema_error_rate'])
                if artifacts is not None:
                    artifacts.transition_event({
                        'iter_num': iter_num, 'epoch': epoch, 'class_id': cid,
                        'class_name': cname, 'action': event['action'],
                        'reason': event['reason'],
                        'policy': event.get('policy', 'tmv2'),
                        'evidence_type': metric['evidence_type'],
                        'gt_pixels': metric['gt_pixels'],
                        'selected_pixels': metric['selected_pixels'],
                        'correct_hc_pixels': metric['correct_hc_pixels'],
                        'wrong_hc_pixels': metric['wrong_hc_pixels'],
                        'batch_recall': metric['recall'],
                        'batch_error': metric['error_rate'],
                        'batch_precision': metric.get('precision', ''),
                        'ema_recall': event['ema_recall'],
                        'ema_error_rate': event['ema_error_rate'],
                        'tau_c': float(trigger_state['tau_c'][cid])
                        if 'tau_c' in trigger_state else '',
                    })

            selected_u_ratio = selected_u.sum().item() / max(valid_u.sum().item(), 1)
            mastered_count = int(trigger_state['mastered'][1:].sum().item())
            writer.add_scalar('train/loss_all', loss.item(), iters)
            writer.add_scalar('train/lr', lr, iters)
            writer.add_scalar('train/loss_ce_masked', loss_ce.item(), iters)
            writer.add_scalar('train/loss_dice_masked', loss_dice.item(), iters)
            writer.add_scalar('train/loss_u_all_classes', loss_u.item(), iters)
            writer.add_scalar('train/labeled_disabled_voxel_ratio',
                              mask_info.get('disabled_ratio',
                                            mask_info.get('disabled_voxels', 0)
                                            / max(mask_info.get('valid_voxels', 1), 1)),
                              iters)
            writer.add_scalar('train/unlabeled_selected_ratio', selected_u_ratio, iters)
            writer.add_scalar('trigger/mastered_class_count', mastered_count, iters)

            if artifacts is not None:
                removed_total = int(sum((mask_info.get('removed_per_class') or
                                          {}).values()))
                mismatch_total = int(sum((mask_info.get('budget_mismatch_per_class')
                                          or {}).values()))
                rec = dict(
                    iter_num=iter_num, iters=iters, epoch=epoch,
                    loss=loss.item(), loss_l=loss_l.item(),
                    loss_ce=loss_ce.item(), loss_dice=loss_dice.item(),
                    loss_u=loss_u.item(), effective_w_u=float(effective_w_u),
                    lr=lr, mastered_count=mastered_count,
                    active_voxel_ratio=sup_info['active_voxel_ratio'],
                    disabled_voxel_ratio=mask_info.get('disabled_ratio', 0.0),
                    u_selected_ratio=selected_u_ratio,
                    removed_gt_vox_total=removed_total,
                    budget_mismatch_vox=mismatch_total,
                    grad_norm=grad_norm,
                )
                rec = harness.note_iteration(rec)
                artifacts.per_iteration.row(**rec)
                if i % max(1, int(getattr(args, 'schedule_record_every', 1))) == 0:
                    from .masks import reference_schedule_entry
                    entry = reference_schedule_entry(
                        iter_num, epoch, mask_info.get('mode', ''),
                        mask_info.get('removed_per_class', {}),
                        mask_info.get('valid_gt_per_class', {}),
                        extra={'record_every': int(getattr(args, 'schedule_record_every', 1))})
                    artifacts.schedule_entry(entry)
                for cid, v in (mask_info.get('removed_per_class') or {}).items():
                    epoch_schedule_totals[cid] = epoch_schedule_totals.get(cid, 0) + int(v)

            if i % max(1, len(trainloader) // 10) == 0:
                logger.info(
                    'Iters: %d/%d, loss: %.3f, l_sup: %.3f, l_u: %.3f, '
                    'mastered: %d, disabled_vox: %.3f, u_sel: %.3f',
                    iter_num, total_iters, total_loss.avg, loss_l.item(),
                    loss_u.item(), mastered_count,
                    mask_info.get('disabled_ratio', 0.0), selected_u_ratio)

            if args.max_iterations and iter_num >= int(args.max_iterations):
                stop_reason = f'max_iterations={args.max_iterations}'
                break

        # Epoch-level audit summary (diagnostic only) + CSV.
        logger.info('=== epoch %d audit summary (iteration-level state) ===', epoch)
        if artifacts is not None:
            artifacts.per_class_epoch.row  # ensure writer exists
        for class_id in range(1, nclass):
            cname = tmv2._class_name(cfg['dataset'], class_id)
            gt = float(epoch_trigger_stats['gt_pixels'][class_id])
            sel = float(epoch_trigger_stats['selected_pixels'][class_id])
            cor = float(epoch_trigger_stats['correct_hc_pixels'][class_id])
            wr = float(epoch_trigger_stats['wrong_hc_pixels'][class_id])
            raw_recall = cor / gt if gt > 0 else float('nan')
            raw_error = wr / sel if sel > 0 else float('nan')
            state_text = 'MASTERED' if bool(trigger_state['mastered'][class_id]) else 'LABELED_ACTIVE'
            logger.info('[TriggerEpoch] class=%d %s state=%s | raw_gt=%.0f '
                        'selected=%.0f correct=%.0f wrong=%.0f | raw_recall=%s '
                        'raw_error=%s | EMA_recall=%.4f EMA_error=%.4f updates=%d '
                        '| no_gt_iters=%d no_pred_iters=%d restores=%d',
                        class_id, cname, state_text, gt, sel, cor, wr,
                        f'{raw_recall:.4f}' if np.isfinite(raw_recall) else 'NA',
                        f'{raw_error:.4f}' if np.isfinite(raw_error) else 'NA',
                        float(trigger_state['ema_recall'][class_id]),
                        float(trigger_state['ema_error_rate'][class_id]),
                        int(trigger_state['evidence_updates'][class_id]),
                        int(epoch_trigger_stats['no_gt_evidence_iters'][class_id]),
                        int(epoch_trigger_stats['no_prediction_evidence_iters'][class_id]),
                        int(trigger_state['restore_count'][class_id]))
            if artifacts is not None:
                artifacts.per_class_epoch.row(
                    epoch=epoch, class_id=class_id, class_name=cname,
                    state=state_text,
                    raw_recall=raw_recall if np.isfinite(raw_recall) else '',
                    raw_error=raw_error if np.isfinite(raw_error) else '',
                    ema_recall=float(trigger_state['ema_recall'][class_id]),
                    ema_error=float(trigger_state['ema_error_rate'][class_id]),
                    ema_precision=float(trigger_state['ema_precision'][class_id]),
                    evidence_updates=int(trigger_state['evidence_updates'][class_id]),
                    no_gt_iters=int(epoch_trigger_stats['no_gt_evidence_iters'][class_id]),
                    no_pred_iters=int(epoch_trigger_stats['no_prediction_evidence_iters'][class_id]),
                    restores=int(trigger_state['restore_count'][class_id]),
                    tau_c=float(trigger_state['tau_c'][class_id])
                    if 'tau_c' in trigger_state else '',
                    cum_removed_gt_voxels=float(
                        trigger_state['cum_removed_gt_voxels'][class_id])
                    if 'cum_removed_gt_voxels' in trigger_state else 0.0,
                )
            writer.add_scalar(f'trigger_epoch/{tmv2._tb_name(cname)}/ema_recall',
                              float(trigger_state['ema_recall'][class_id]), epoch)

        harness.on_epoch_end(epoch, trigger_state, artifacts)

        if u_diag is not None and artifacts is not None:
            u_erow = u_diag.epoch_row(epoch)
            artifacts.extra_csv('u_epoch_diagnostics',
                                u_diag.epoch_columns).row(**u_erow)
            for key in ('sel_rate', 'agree_all', 'entropy_mean', 'grad_share_u'):
                if key in u_erow and np.isfinite(u_erow[key]):
                    writer.add_scalar(f'u_epoch/{key}', float(u_erow[key]), epoch)
            artifacts.flush_extras()

        if recorder is not None and getattr(args, 'record_batches', None):
            recorder.save(args.record_batches)

        # Validation (cadence parameterized; defaults reproduce TMV2 :934).
        if epoch >= int(cfg['epochs'] * args.val_start_frac) \
                and epoch % max(1, int(args.val_every)) == 0:
            model.eval()
            mDice, dice_class = evaluate_3d(valloader, model, cfg, ifdist=False,
                                            val_mode='model')
            model.train()
            mDice_ema, dice_class_ema = evaluate_3d(valloader, model_ema, cfg,
                                                    ifdist=False, val_mode='ema')
            for cls_idx, dice in enumerate(dice_class):
                class_name = CLASSES[cfg['dataset']][cls_idx]
                logger.info('*** Evaluation: Class [%s %s] Dice model: %.3f, ema: %.3f',
                            cls_idx + 1, class_name, dice, dice_class_ema[cls_idx])
            logger.info('*** Evaluation: MeanDice model: %.3f, ema: %.3f',
                        mDice, mDice_ema)
            writer.add_scalar('eval/mDice', mDice.item(), epoch)
            writer.add_scalar('eval/mDICE_ema', mDice_ema.item(), epoch)
            is_best = (mDice.item() >= pre_best_dice) or (mDice_ema.item() >= pre_best_dice_ema)
            pre_best_dice = max(mDice.item(), pre_best_dice)
            pre_best_dice_ema = max(mDice_ema.item(), pre_best_dice_ema)
            if mDice.item() == pre_best_dice:
                best_epoch = epoch
            if mDice_ema.item() == pre_best_dice_ema:
                best_epoch_ema = epoch
            if artifacts is not None:
                for model_tag, md, dices in (('student', mDice, dice_class),
                                             ('ema', mDice_ema, dice_class_ema)):
                    row = {'epoch': epoch, 'model': model_tag,
                           'mdice': float(md.item()), 'mhd95': ''}
                    for c in val_class_ids:
                        row[f'dice_c{c}'] = float(dices[c - 1].item()) \
                            if hasattr(dices[c - 1], 'item') else float(dices[c - 1])
                    artifacts.validation.row(**row)

            def _dice_row(tag, md, dices, with_hd):
                row = {'epoch': epoch, 'model': tag, 'mdice': float(md.item())}
                if with_hd:
                    row['mhd95'] = ''
                for c in val_class_ids:
                    row[f'dice_c{c}'] = float(dices[c - 1].item()) \
                        if hasattr(dices[c - 1], 'item') else float(dices[c - 1])
                return row

            # Append-safe copy of the validation curve: the legacy writer above
            # truncates on --resume, which would erase the early epochs the
            # U-gain study is about. Analysis reads the LAST row per (epoch, model).
            curve_cols = VALIDATION_COLUMNS + [f'dice_c{c}' for c in val_class_ids]
            if artifacts is not None:
                for model_tag, md, dices in (('student', mDice, dice_class),
                                             ('ema', mDice_ema, dice_class_ema)):
                    artifacts.extra_csv('validation_curve', curve_cols).row(
                        **_dice_row(model_tag, md, dices, with_hd=True))

            if train_eval_loader is not None:
                # Same anatomy the model is supervised on, evaluated like val:
                # (train Dice - val Dice) is the generalisation gap.
                tr_cols = ['epoch', 'model', 'mdice'] + [f'dice_c{c}' for c in val_class_ids]
                tr_dice, tr_cls = evaluate_3d(train_eval_loader, model, cfg,
                                              ifdist=False, val_mode='train_model')
                model.train()
                tr_dice_ema, tr_cls_ema = evaluate_3d(train_eval_loader, model_ema, cfg,
                                                      ifdist=False, val_mode='train_ema')
                logger.info('*** Train-fit: MeanDice model: %.3f, ema: %.3f',
                            tr_dice.item(), tr_dice_ema.item())
                if artifacts is not None:
                    for model_tag, md, dices in (('student', tr_dice, tr_cls),
                                                 ('ema', tr_dice_ema, tr_cls_ema)):
                        artifacts.extra_csv('train_eval_metrics', tr_cols).row(
                            **_dice_row(model_tag, md, dices, with_hd=False))
            if artifacts is not None:
                artifacts.flush_extras()

        epoch_time_sec = time.time() - epoch_start_time
        logger.info('Epoch summary: time=%.2fs, throughput=%.2f samples/s',
                    epoch_time_sec,
                    len(trainloader) * total_batch_size / max(epoch_time_sec, 1e-6))

        latest_path = os.path.join(cp_path, 'latest.pth')
        ckpt = make_research_checkpoint(
            model, model_ema, optimizer, epoch, iter_num, trigger_state,
            extra={'experiment': getattr(args, 'exp', ''),
                   'stop_reason': None, 'mask_mode': getattr(args, 'mask_mode', ''),
                   'policy': getattr(args, 'controller_policy', ''),
                   'epochs_run': epoch + 1,
                   **harness.checkpoint_extra()})
        save_research_checkpoint(ckpt, latest_path)
        if epoch in fork_save:
            save_research_checkpoint(ckpt, os.path.join(cp_path, f'fork_ep{epoch}.pth'))
        model_ckpt = {'model': model.state_dict(),
                      'model_ema': model_ema.state_dict(),
                      'trigger_state': tmv2.trigger_state_to_checkpoint(trigger_state),
                      'research_meta': {'epoch': epoch,
                                        'experiment_id': getattr(artifacts, 'experiment_id', '')}}
        if is_best:
            log_best_checkpoint(logger, [
                {'name': 'MeanDice model', 'value': mDice, 'fmt': '.3f'},
                {'name': 'ema', 'value': mDice_ema, 'fmt': '.3f'}])
            torch.save(model_ckpt, os.path.join(
                cp_path, f'ep{epoch}_m{mDice:.3f}_ema{mDice_ema:.3f}.pth'))

        if stop_reason != 'completed':
            break

    writer.close()
    if artifacts is not None:
        return artifacts.write_summary(
            status=stop_reason, total_iters=total_iters,
            final_epoch=epoch, final_iter=iter_num,
            best_mdice=pre_best_dice, best_mdice_ema=pre_best_dice_ema,
            best_epoch=best_epoch, best_epoch_ema=best_epoch_ema,
            total_params_m=total_params_m,
            peak_gpu_mem_gb=(torch.cuda.max_memory_allocated() / 2 ** 30
                             if torch.cuda.is_available() else None))
    return {'status': stop_reason, 'final_epoch': epoch}


# ---------------------------------------------------------------------------
# Shared entry boilerplate (two-phase CLI, seeds, device, output isolation)
# ---------------------------------------------------------------------------

def research_main(entry_file, harness_factory, extra_arg_fn=None):
    """Standard entry: --cli_dataset first (two-phase parse, repo convention),
    protocol validation, isolated output dir, artifacts, then run_training."""
    import argparse
    # 先选择数据集，再交给完整解析器处理 --help，避免只显示第一层参数。
    data_parser = dataset_parser()
    data_parser.add_argument('--cli_dataset', type=str)
    known, remaining = data_parser.parse_known_args()
    if known.cli_dataset not in DATASET_CONFIGS:
        print(f'Error: {known.cli_dataset} not found in configs.')
        sys.exit(1)
    parser = tmv2.get_parser(known.cli_dataset)
    parser.set_defaults(loss_u_weight=DEFAULT_U_WEIGHT)
    parser = add_research_args(parser)
    if extra_arg_fn is not None:
        parser = extra_arg_fn(parser)
    args = parser.parse_args(remaining)

    import torch.backends.cudnn as cudnn
    args.deterministic = configure_determinism(args.deterministic)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    os.environ['CUDA_VISIBLE_DEVICES'] = args.device.split(':')[-1]

    cfg = yaml.load(open(args.config, 'r'), Loader=yaml.Loader)

    # ---- protocol validation (fail-fast, task book §1) ----
    split_info = validate_dataset(known.cli_dataset, cfg, args.labelnum, args.num,
                       base_dir=getattr(args, 'base_dir', None))
    eff = effective_args(parser, args)

    method_name = os.path.splitext(os.path.basename(entry_file))[0]
    if not getattr(args, 'exp', ''):
        raise SystemExit('[research_main] --exp is required (it names the run dir).')

    # Harness BEFORE writing config_effective.json: some harnesses normalize
    # mode arguments (e.g. trigger_all -> mastered_mask_mode=all_mastered) and
    # the recorded effective config must reflect the ACTUAL behaviour.
    harness = harness_factory(args, cfg)
    eff = effective_args(parser, args)  # recompute AFTER harness normalization

    from .protocol import aligned_cp_path, experiment_id
    tag = args.experiment_tag or getattr(args, 'mask_mode', '') \
        or getattr(args, 'controller_policy', '') or 'run'
    exp_id = experiment_id(method_name, known.cli_dataset, args.seed, tag)
    # Canonical semi/TMV2 run layout: METHOD/Ep{}bs{}_{}_seed{}_label{}/thresh{}_{exp}
    cp_path = aligned_cp_path(args.checkpoint_path, method_name, cfg, args, args.exp)
    ensure_fresh_dir(cp_path, resume=getattr(args, 'resume', False))
    save_path = os.path.join(cp_path, 'log')
    os.makedirs(save_path, exist_ok=True)

    from .checkpoints import assert_output_checkpoint_isolated
    assert_output_checkpoint_isolated(cp_path)

    artifacts = RunArtifacts(cp_path, exp_id,
                             validation_class_ids=range(1, int(cfg['nclass'])))
    artifacts.write_config_effective({
        'experiment_id': exp_id,
        'override_chain': ('argparse_default -> shell/CLI override (captured in '
                           '"overridden") -> values below are EFFECTIVE'),
        'args_effective': eff['effective'],
        'args_overridden': eff['overridden'],
        'cfg': cfg,
        'tmv2_fingerprint': tmv2.tmv2_source_fingerprint(),
        'u_term_spec': harness.u_term_spec(),
    })
    if harness.u_term_spec() is not None:
        artifacts.set_summary_extra(u_term_spec=harness.u_term_spec())
    artifacts.write_source_sha(git_state(), [
        ('entry', entry_file),
        ('tmv2', tmv2.TMV2_PATH),
    ])
    artifacts.write_case_split_hash(split_info)
    snapshot_code(cp_path, entry_file)

    logger = init_log('global', logging.INFO, os.path.join(save_path, args.exp))
    logger.propagate = 0
    logger.info('%s', pprint.pformat({**cfg, **vars(args)}))

    summary = run_training(args, cfg, save_path, cp_path, harness,
                           logger=logger, artifacts=artifacts)
    print(pprint.pformat(summary))
    return summary
