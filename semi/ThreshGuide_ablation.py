# ThreshGuide ablation harness.
#
# Behavioral contract: with every ablation switch at its default the training
# loop is mathematically identical to semi/ThreshGuide.py (same no-grad teacher
# forwards, same loss formulas, same RNG consumption). Each switch therefore
# isolates exactly one mechanism:
#
#   --thresh_mode {classwise,global}      L1: pool the per-class search into
#                                         one shared threshold (level
#                                         correction vs per-class dispersion).
#   --freeze_calib_epoch N (-1 = never)   L2: calibrate online until epoch N,
#                                         then freeze. N=0 degenerates to the
#                                         static-threshold FixMatch baseline.
#   --calib_source {teacher,student,unlabeled,temperature}
#                                         A6/E10/E11: who provides the
#                                         calibration signal. 'temperature'
#                                         replaces thresholds with per-class
#                                         temperature scaling fitted on the
#                                         labeled batch + a pooled global
#                                         Dice-optimal threshold.
#   --calib_background / --no-...         A8: exclude class 0 (background)
#                                         from the search.
#   --lag {on,off}                        A5: apply fresh thresholds within
#                                         the same iteration (no one-step lag).
#   --update_rule {ema,logit}             E13: EMA in probability space vs in
#                                         logit (sigmoid) space.
#   --gate {hard,sigmoid} [--gate_tau]    E12: binary cut vs soft sigmoid gate.
#   --search_objective {dice,iou,f2}      B1: score maximized by the search.
#                                         NOTE: for a fixed ground-truth count
#                                         Dice = 2*IoU/(1+IoU) over the same
#                                         candidate set, so dice and iou pick
#                                         the identical cut; iou is kept only
#                                         to verify that equivalence.
#
# Checkpoint namespace: METHOD_NAME ('ThreshGuide_ablation') plus the variant
# tag in the directory name keep ablation runs from colliding with each other
# or with semi/ThreshGuide.py runs.
import yaml, time, shutil, os, random, logging, pprint, torch, sys, argparse, gc
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
import numpy as np
from copy import deepcopy
from typing import NamedTuple
from torch.optim import AdamW
import torch.backends.cudnn as cudnn
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, ConcatDataset
from torch.utils.tensorboard import SummaryWriter

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(project_root)
from utils.research_cli import dataset_parser, research_checkpoint_root
from utils.defaults import (
    DEFAULT_DETERMINISTIC,
    DEFAULT_DEVICE,
    DEFAULT_SEED,
)
METHOD_NAME = os.path.splitext(os.path.basename(__file__))[0]
from utils.efficient import SemiOrgan, TwoStreamBatchSampler, mix_collate_fn
from models.model import unet_3D_wtcls, kaiming_normal_init_weight
from utils.classes import CLASSES
from utils.compute import write_run_stamp
from utils.datasets import DATASET_CONFIGS
from utils.util import count_params, init_log, AverageMeter, DiceLoss, should_validate_epoch, log_epoch_header, log_best_checkpoint
from utils.val import evaluate_3d


class ThresholdSearchResult(NamedTuple):
    """Per-class proposals and their labeled-set quality at the optimum."""

    thresholds: torch.Tensor
    valid_classes: torch.Tensor
    dice: torch.Tensor
    precision: torch.Tensor
    recall: torch.Tensor


def as_class_thresholds(
    value,
    num_classes,
    device,
    min_threshold=0.5,
    max_threshold=0.999,
):
    """Convert a scalar or class vector checkpoint value to a bounded vector."""
    if num_classes <= 0:
        raise ValueError(f'num_classes must be positive, got {num_classes}.')
    if not 0.0 <= min_threshold < max_threshold <= 1.0:
        raise ValueError(
            'Expected 0 <= min_threshold < max_threshold <= 1, '
            f'got [{min_threshold}, {max_threshold}].'
        )

    thresholds = torch.as_tensor(value, dtype=torch.float32, device=device).flatten()
    if thresholds.numel() == 1:
        thresholds = thresholds.expand(num_classes).clone()
    elif thresholds.numel() != num_classes:
        raise ValueError(
            f'Expected one or {num_classes} thresholds, got {thresholds.numel()}.'
        )
    if not torch.isfinite(thresholds).all():
        raise ValueError('Thresholds must contain only finite values.')
    return thresholds.clamp(min_threshold, max_threshold)


@torch.no_grad()
def logits_to_confidence_and_prediction(logits):
    """Return max-softmax confidence without materializing a full softmax."""
    if logits.ndim < 3:
        raise ValueError(
            f'logits must have shape [batch, class, ...], got {tuple(logits.shape)}.'
        )
    winning_logit, prediction = logits.max(dim=1)
    confidence = (winning_logit - logits.logsumexp(dim=1)).exp()
    return confidence, prediction


@torch.no_grad()
def find_optimal_class_thresholds(
    confidence,
    predictions,
    targets,
    current_thresholds,
    min_threshold=0.5,
    max_threshold=0.999,
    ignore_index=255,
    objective='dice',
    calibrate_background=True,
):
    """Find the Dice-optimal confidence threshold per class.

    For class ``c`` and threshold ``t``, let ``A_c(t)`` be teacher predictions
    of class ``c`` whose confidence is at least ``t``, and let ``G_c`` be the
    ground-truth region with ``N_c`` voxels. Over the candidate cuts ``k``
    (predictions sorted by descending confidence) the search maximizes:

        dice:  2 * TP_k / (k + N_c)      (method default)
        iou:   TP_k / (k + N_c - TP_k)   (monotone in dice -> same argmax)
        f2:    5 * TP_k / (4 * N_c + k)  (recall-weighted F-beta, beta=2)

    Equal-confidence predictions are evaluated as a whole group so the search
    exactly matches the later ``confidence >= t`` mask. A class without
    positive ground truth, a correct candidate, or (when
    ``calibrate_background=False``) the background class keeps its current
    threshold. Reported dice/precision/recall are always true Dice-based
    statistics at the chosen cut so curves stay comparable across objectives.
    """
    if objective not in ('dice', 'iou', 'f2'):
        raise ValueError(f'unknown objective {objective!r}.')
    if confidence.shape != targets.shape or predictions.shape != targets.shape:
        raise ValueError(
            'confidence, predictions, and targets must have identical '
            f'shapes, got {tuple(confidence.shape)}, '
            f'{tuple(predictions.shape)}, and {tuple(targets.shape)}.'
        )
    if not 0.0 <= min_threshold < max_threshold <= 1.0:
        raise ValueError(
            'Expected 0 <= min_threshold < max_threshold <= 1, '
            f'got [{min_threshold}, {max_threshold}].'
        )

    if current_thresholds.ndim != 1:
        raise ValueError(
            'current_thresholds must be a one-dimensional class vector, '
            f'got {tuple(current_thresholds.shape)}.'
        )
    num_classes = current_thresholds.numel()
    if current_thresholds.device != confidence.device:
        raise ValueError('confidence and current_thresholds must share a device.')
    if predictions.device != confidence.device or targets.device != confidence.device:
        raise ValueError(
            'confidence, predictions, and targets must share a device.'
        )

    valid_target = targets != ignore_index
    proposals = current_thresholds.detach().clone()
    valid_classes = torch.zeros(
        num_classes, dtype=torch.bool, device=confidence.device
    )
    dice = torch.zeros_like(proposals)
    precision = torch.zeros_like(proposals)
    recall = torch.zeros_like(proposals)

    for class_index in range(num_classes):
        if class_index == 0 and not calibrate_background:
            continue

        ground_truth_count = ((targets == class_index) & valid_target).sum()
        if ground_truth_count == 0:
            continue

        predicted_class = (predictions == class_index) & valid_target
        class_confidence = confidence[predicted_class]
        class_correct = targets[predicted_class] == class_index
        eligible = (
            (class_confidence >= min_threshold)
            & torch.isfinite(class_confidence)
        )
        if not eligible.any():
            continue

        class_confidence = class_confidence[eligible].clamp(max=max_threshold)
        class_correct = class_correct[eligible]
        sorted_confidence, order = class_confidence.sort(descending=True)
        statistics_dtype = current_thresholds.dtype
        sorted_correct = class_correct[order].to(dtype=statistics_dtype)
        cumulative_true_positive = sorted_correct.cumsum(dim=0)

        # A threshold cannot split predictions with exactly equal confidence.
        group_end = torch.ones_like(sorted_confidence, dtype=torch.bool)
        group_end[:-1] = sorted_confidence[:-1] > sorted_confidence[1:]
        candidate_indices = group_end.nonzero(as_tuple=False).flatten()
        selected_count = candidate_indices.to(statistics_dtype) + 1.0
        true_positive = cumulative_true_positive[candidate_indices]
        ground_truth_count = ground_truth_count.to(statistics_dtype)
        candidate_dice = (
            2.0 * true_positive / (selected_count + ground_truth_count)
        )
        if objective == 'dice':
            candidate_score = candidate_dice
        elif objective == 'iou':
            candidate_score = true_positive / (
                selected_count + ground_truth_count - true_positive
            )
        else:  # f2
            candidate_score = (
                5.0 * true_positive / (4.0 * ground_truth_count + selected_count)
            )

        best_position = candidate_score.argmax()
        best_index = candidate_indices[best_position]
        best_true_positive = cumulative_true_positive[best_index]
        if best_true_positive == 0:
            continue

        best_selected_count = best_index.to(statistics_dtype) + 1.0
        proposals[class_index] = sorted_confidence[best_index]
        valid_classes[class_index] = True
        dice[class_index] = candidate_dice[best_position]
        precision[class_index] = best_true_positive / best_selected_count
        recall[class_index] = (
            best_true_positive / ground_truth_count
        )

    return ThresholdSearchResult(
        thresholds=proposals,
        valid_classes=valid_classes,
        dice=dice,
        precision=precision,
        recall=recall,
    )


@torch.no_grad()
def pool_global_thresholds(search, num_classes):
    """Collapse a per-class search to one shared threshold (L1 ablation).

    The pooled value is the proposal mean over supported classes; validity is
    broadcast so every class moves together as soon as the batch supported
    any class. Broadcasting via ``| any()`` keeps it GPU-sync-free.
    """
    valid_f = search.valid_classes.to(search.thresholds.dtype)
    pooled = (search.thresholds * valid_f).sum() / valid_f.sum().clamp_min(1.0)
    valid_all = search.valid_classes | search.valid_classes.any()
    return pooled.expand(num_classes).clone(), valid_all


@torch.no_grad()
def update_class_thresholds(
    current_thresholds,
    proposed_thresholds,
    valid_classes,
    momentum=0.9,
    min_threshold=0.5,
    max_threshold=0.999,
    update_rule='ema',
):
    """EMA-update only classes supported by the current labeled batch.

    ``update_rule``:
      ema:   t <- m * t + (1 - m) * t*                          (probability)
      logit: t <- sigmoid(m * logit(t) + (1 - m) * logit(t*))   (E13, moves in
             odds space so steps stay meaningful near the bounds)
    """
    if update_rule not in ('ema', 'logit'):
        raise ValueError(f'unknown update_rule {update_rule!r}.')
    if not 0.0 <= momentum < 1.0:
        raise ValueError(f'momentum must be in [0, 1), got {momentum}.')
    if (
        proposed_thresholds.shape != current_thresholds.shape
        or valid_classes.shape != current_thresholds.shape
    ):
        raise ValueError('Threshold tensors and valid_classes must share a shape.')

    if update_rule == 'ema':
        updated = torch.where(
            valid_classes,
            momentum * current_thresholds
            + (1.0 - momentum) * proposed_thresholds,
            current_thresholds,
        )
    else:
        eps = 1e-4
        z_current = torch.logit(current_thresholds.clamp(eps, 1.0 - eps))
        z_proposed = torch.logit(proposed_thresholds.clamp(eps, 1.0 - eps))
        z_updated = torch.where(
            valid_classes,
            momentum * z_current + (1.0 - momentum) * z_proposed,
            z_current,
        )
        updated = torch.sigmoid(z_updated)
    return updated.clamp(min_threshold, max_threshold)


def apply_threshold_update(current_thresholds, search, args, num_classes):
    """Apply one threshold update from a (possibly None) search result."""
    if search is None:
        return current_thresholds
    if args.thresh_mode == 'global':
        thresholds, valid_classes = pool_global_thresholds(search, num_classes)
    else:
        thresholds, valid_classes = search.thresholds, search.valid_classes
    return update_class_thresholds(
        current_thresholds,
        thresholds,
        valid_classes,
        momentum=args.thresh_momentum,
        min_threshold=args.thresh_min,
        max_threshold=args.thresh_max,
        update_rule=args.update_rule,
    )


def temper_logits(logits, temperatures):
    """Divide logits by per-class temperatures (broadcast over the class dim)."""
    view = (1, -1) + (1,) * (logits.ndim - 2)
    return logits / temperatures.view(view)


def fit_class_temperatures(
    logits,
    targets,
    initial_temperatures,
    max_voxels=65536,
    steps=15,
    lr=0.05,
    ignore_index=255,
    min_temperature=0.05,
    max_temperature=10.0,
):
    """Fit per-class temperatures by CE minimization on a voxel subsample.

    Warm-started from ``initial_temperatures`` (the EMA state) so successive
    iterations refine rather than refit. Must be called OUTSIDE any
    ``torch.no_grad()`` region: the fit needs gradients w.r.t. T only.
    """
    logits = logits.detach()
    if logits.ndim == 5:
        voxel_logits = logits.permute(0, 2, 3, 4, 1).reshape(-1, logits.shape[1])
    elif logits.ndim == 2:
        voxel_logits = logits  # already voxel-major [N, C]
    else:
        voxel_logits = logits.transpose(1, 2).reshape(-1, logits.shape[1])
    voxel_targets = targets.reshape(-1)
    valid_idx = (voxel_targets != ignore_index).nonzero(as_tuple=False).flatten()
    if valid_idx.numel() == 0:
        return initial_temperatures.detach().clone()
    if valid_idx.numel() > max_voxels:
        perm = torch.randperm(valid_idx.numel(), device=logits.device)[:max_voxels]
        valid_idx = valid_idx[perm]

    sample_logits = voxel_logits.index_select(0, valid_idx)
    sample_targets = voxel_targets.index_select(0, valid_idx)
    temperatures = initial_temperatures.detach().clone().requires_grad_(True)
    optimizer = torch.optim.Adam([temperatures], lr=lr)
    for _ in range(steps):
        optimizer.zero_grad()
        loss = F.cross_entropy(
            temper_logits(sample_logits, temperatures), sample_targets
        )
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            temperatures.clamp_(min_temperature, max_temperature)
    return temperatures.detach()


def build_variant_tag(args):
    """One-line tag encoding every non-default ablation knob (dir-safe)."""
    parts = []
    if args.thresh_mode != 'classwise':
        parts.append(f"mode-{args.thresh_mode}")
    if args.freeze_calib_epoch != -1:
        parts.append(f"freeze{args.freeze_calib_epoch}")
    if args.calib_source != 'teacher':
        parts.append(f"src-{args.calib_source}")
    if not args.calib_background:
        parts.append('nobg')
    if args.lag != 'on':
        parts.append('nolag')
    if args.update_rule != 'ema':
        parts.append(f"upd-{args.update_rule}")
    if args.gate != 'hard':
        parts.append(f"gate-{args.gate}{args.gate_tau:g}")
    if args.search_objective != 'dice':
        parts.append(f"obj-{args.search_objective}")
    if args.loss_u_weight != 0.1:
        parts.append(f"wu{args.loss_u_weight:g}")
    return '_'.join(parts) if parts else 'default'


ABLATION_KEYS = (
    'thresh_mode',
    'freeze_calib_epoch',
    'calib_source',
    'calib_background',
    'lag',
    'update_rule',
    'gate',
    'gate_tau',
    'search_objective',
    'loss_u_weight',
    'thresh_min',
    'thresh_max',
    'thresh_momentum',
)


def get_parser(datasetname):
    cfgs = DATASET_CONFIGS[datasetname]
    parser = argparse.ArgumentParser(description=datasetname)
    parser.add_argument('--dataset', type=str, default=datasetname, choices=DATASET_CONFIGS.keys())
    # 读取数据集专属参数
    parser.add_argument('--base_dir', type=str, default=cfgs['base_dir'])
    parser.add_argument('--labelnum', type=int, default=cfgs['labelnum'], help=cfgs['label_help'])
    parser.add_argument('--num', default=cfgs['num'], type=int, help='unlabeled data number')
    parser.add_argument('--config', type=str, default=cfgs['config'], help='Path to config file. If None, auto-generated based on labelnum')
    # 通用参数
    parser.add_argument('--seed', type=int, default=DEFAULT_SEED)
    parser.add_argument('--device', type=str, default=DEFAULT_DEVICE)
    parser.add_argument('--exp', type=str, help='Experiment description')
    parser.add_argument('--checkpoint_path', type=str, default=research_checkpoint_root())
    parser.add_argument('--deterministic', type=str, default=DEFAULT_DETERMINISTIC)
    parser.add_argument('--compute_hd95', action=argparse.BooleanOptionalAction, default=True,
                        help='Extra validation metric: also compute/report HD95. Default on.')
    parser.add_argument('--asU', action=argparse.BooleanOptionalAction, default=False,
                        help='Treat labeled data as unlabeled: use teacher pseudo labels instead of GT.')
    parser.add_argument('--asU_time', type=int, default=0,
                        help='Epoch at which asU takes effect (only when --asU is set).')
    parser.add_argument(
        '--thresh_min',
        type=float,
        default=0.5,
        help='Lower bound for supervised class-wise confidence search.',
    )
    parser.add_argument(
        '--thresh_max',
        type=float,
        default=0.999,
        help='Upper bound for supervised class-wise confidence search.',
    )
    parser.add_argument(
        '--thresh_momentum',
        type=float,
        default=0.9,
        help='EMA momentum for class-wise confidence thresholds.',
    )
    parser.add_argument('--loss_u_weight', type=float, default=0.1,
                        help='Weight of the unlabeled loss.')
    # ---- ablation switches (defaults reproduce semi/ThreshGuide.py exactly) ----
    parser.add_argument('--thresh_mode', choices=['classwise', 'global'], default='classwise',
                        help='classwise: per-class thresholds (method). global: pool the '
                             'search into one shared threshold (L1 decomposition).')
    parser.add_argument('--freeze_calib_epoch', type=int, default=-1,
                        help='Calibrate online until this epoch, then freeze (-1 = never '
                             'freeze). 0 degenerates to the static-threshold FixMatch '
                             'baseline with the class-wise init broadcast.')
    parser.add_argument('--calib_source', choices=['teacher', 'student', 'unlabeled', 'temperature'],
                        default='teacher',
                        help="Who calibrates: 'teacher' (method), 'student' (A6), "
                             "'unlabeled' (E10 self-calibration against teacher pseudo-GT), "
                             "'temperature' (E11 per-class temperature scaling + pooled "
                             'global threshold).')
    parser.add_argument('--calib_background', action=argparse.BooleanOptionalAction, default=True,
                        help='Include class 0 (background) in the threshold search.')
    parser.add_argument('--lag', choices=['on', 'off'], default='on',
                        help="'on': current iteration uses pre-update thresholds (method). "
                             "'off': proposals take effect within the same iteration (A5).")
    parser.add_argument('--update_rule', choices=['ema', 'logit'], default='ema',
                        help='Threshold EMA in probability space (ema) or logit space (E13).')
    parser.add_argument('--gate', choices=['hard', 'sigmoid'], default='hard',
                        help='Pseudo-label gate: binary cut (hard) or soft sigmoid weight (E12).')
    parser.add_argument('--gate_tau', type=float, default=0.1,
                        help='Temperature of the sigmoid gate (small tau approaches the hard cut).')
    parser.add_argument('--search_objective', choices=['dice', 'iou', 'f2'], default='dice',
                        help='Score maximized by the threshold search. iou is provably '
                             'equivalent to dice over the same candidate set and exists '
                             'only to verify that equivalence.')

    return parser


# Validation cadence (single source of truth). HD95 is expensive, so it is
# only computed on the last few validations while Dice runs on every one.
VAL_START_FRAC = 0.7
VAL_EVERY = 2
HD95_LAST_N = 3

# Iterations between loss logging / TensorBoard writes. Per-iteration .item()
# calls force CUDA syncs that starve the GPU, so losses are accumulated as
# detached tensors and synced only here.
LOG_EVERY = 100


def _is_last_n_val_epochs(epoch, total_epochs, n=HD95_LAST_N,
                          start_frac=VAL_START_FRAC, every=VAL_EVERY):
    """Whether `epoch` is one of the last `n` validation epochs.

    Validation epochs are those ``>= int(total_epochs * start_frac)`` and
    divisible by ``every``. This is robust to any ``total_epochs``: if there
    are fewer than `n` validations in total, all of them return True.
    """
    start = int(total_epochs * start_frac)
    first = start + ((every - (start % every)) % every)
    if epoch < first or epoch > total_epochs or epoch % every != 0:
        return False
    last = total_epochs - ((total_epochs - first) % every)
    total = (last - first) // every + 1
    k = (epoch - first) // every + 1
    return k > total - n


def main(args, cfg, save_path, cp_path):
    logger = init_log('global', logging.INFO, os.path.join(save_path, args.exp))
    logger.propagate = 0
    all_args = {**cfg, **vars(args)}
    logger.info('{}\n'.format(pprint.pformat(all_args)))
    variant_tag = build_variant_tag(args)
    logger.info('Ablation variant tag: %s', variant_tag)
    writer = SummaryWriter(save_path)

    model = unet_3D_wtcls(in_chns=1, class_num=cfg['nclass']).cuda()
    model = kaiming_normal_init_weight(model).cuda()
    if not 0.0 <= args.thresh_momentum < 1.0:
        raise ValueError(
            f'thresh_momentum must be in [0, 1), got {args.thresh_momentum}.'
        )
    threshold_device = next(model.parameters()).device
    conf_thresh = as_class_thresholds(
        cfg['conf_thresh'],
        cfg['nclass'],
        threshold_device,
        min_threshold=args.thresh_min,
        max_threshold=args.thresh_max,
    )
    class_temperatures = torch.ones(cfg['nclass'], device=threshold_device)

    model_ema = deepcopy(model)
    model_ema.eval()
    for param in model_ema.parameters():
        param.requires_grad = False

    optimizer = AdamW(
        params=model.parameters(),
        lr=cfg['lr'], betas=(0.9, 0.999), weight_decay=0.001)

    criterion_l = nn.CrossEntropyLoss(ignore_index=255).cuda()
    criterion_u = nn.CrossEntropyLoss(reduction='none').cuda()
    diceloss = DiceLoss(cfg['nclass']).cuda()
    num_gpus = torch.cuda.device_count()
    logger.info('use {} gpus!'.format(num_gpus))

    # 1. 创建 Dataset 实例
    trainset_u = SemiOrgan('train_u', args, cfg['crop_size'])
    trainset_l = SemiOrgan('train_l', args, cfg['crop_size'])
    valset = SemiOrgan('val', args, cfg['crop_size'])
    valloader = DataLoader(valset, batch_size=1, pin_memory=True, num_workers=6,
                           persistent_workers=True, drop_last=False)

    # 2. 定义 Batch Size 分配
    labeled_bs = cfg['batch_size']
    unlabeled_bs = cfg['batch_size']
    total_batch_size = labeled_bs + unlabeled_bs

    # 3. 创建 ConcatDataset 和 索引列表
    train_dataset = ConcatDataset([trainset_l, trainset_u])

    labeled_idxs = list(range(0, len(trainset_l)))
    unlabeled_idxs = list(range(len(trainset_l), len(trainset_l) + len(trainset_u)))
    batch_sampler = TwoStreamBatchSampler(
        primary_indices=unlabeled_idxs,
        secondary_indices=labeled_idxs,
        batch_size=total_batch_size,
        secondary_batch_size=labeled_bs
    )
    trainloader = DataLoader(
        train_dataset,
        batch_sampler=batch_sampler,
        num_workers=6,
        persistent_workers=True,
        collate_fn=mix_collate_fn
    )
    # ... (Dataset Setup 结束) ...

    total_iters = len(trainloader) * cfg['epochs']
    logger.info('Total iters: %d', total_iters)
    total_params_m = round(count_params(model), 3)
    pre_best_dice = 0.0
    pre_best_dice_ema = 0.0
    best_epoch = 0
    best_epoch_ema = 0
    epoch = -1
    iter_num = 0
    logger.info('Total params: %.3fM', total_params_m)

    if os.path.exists(os.path.join(cp_path, 'latest.pth')):
        checkpoint = torch.load(os.path.join(cp_path, 'latest.pth'), weights_only=False)
        model.load_state_dict(checkpoint['model'])
        model_ema.load_state_dict(checkpoint['model_ema'])
        try:
            optimizer.load_state_dict(checkpoint['optimizer'])
        except ValueError:
            logger.info('Skip loading optimizer state because parameter groups changed.')
        epoch = checkpoint['epoch']
        pre_best_dice = checkpoint['previous_best']
        pre_best_dice_ema = checkpoint['previous_best_ema']
        best_epoch = checkpoint['best_epoch']
        best_epoch_ema = checkpoint['best_epoch_ema']
        iter_num = checkpoint['iter_num']
        start_time = checkpoint['start_time']
        saved_thresholds = checkpoint.get('conf_thresh')
        if saved_thresholds is None and 'conf_thresh_logit' in checkpoint:
            # Legacy parameterization stored thresholds as logits.
            saved_thresholds = torch.sigmoid(
                torch.as_tensor(checkpoint['conf_thresh_logit'])
            )
        if saved_thresholds is not None:
            try:
                conf_thresh = as_class_thresholds(
                    saved_thresholds,
                    cfg['nclass'],
                    threshold_device,
                    min_threshold=args.thresh_min,
                    max_threshold=args.thresh_max,
                )
            except ValueError as error:
                logger.warning(
                    'Ignore incompatible checkpoint confidence thresholds: %s',
                    error,
                )
        if 'class_temperatures' in checkpoint:
            class_temperatures = torch.as_tensor(
                checkpoint['class_temperatures'], device=threshold_device
            )
        logger.info('************ Load from checkpoint at epoch %i\n' % epoch)
    else:
        start_time = time.time()

    # dataset-specific validation schedule
    is_synapse = cfg['dataset'] == 'synapse'
    val_start_frac = 0.85 if is_synapse else VAL_START_FRAC
    val_every = 2 if is_synapse else 1  # synapse keeps every-2; others validate every epoch

    # Pre-built tensor lists for vectorized EMA updates (avoids per-param
    # Python loops that launch hundreds of tiny kernels each iteration).
    model_params = list(model.parameters())
    ema_params = list(model_ema.parameters())
    model_buffers = list(model.buffers())
    ema_buffers = list(model_ema.buffers())

    # Deferred scalar-log accumulators (no GPU sync until the logging gate).
    run_sum = None
    n_since_log = 0

    freeze_calib = args.freeze_calib_epoch >= 0

    for epoch in range(epoch + 1, cfg['epochs']):
        epoch_start_time = time.time()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        all_epoch = cfg['epochs']
        frozen_now = freeze_calib and epoch >= args.freeze_calib_epoch
        extra_metrics = [
            {'name': 'threshold mean', 'value': conf_thresh.mean().item()},
            {'name': 'threshold min', 'value': conf_thresh.min().item()},
            {'name': 'threshold max', 'value': conf_thresh.max().item()},
        ]
        if args.calib_source == 'temperature':
            extra_metrics.extend([
                {'name': 'T mean', 'value': class_temperatures.mean().item()},
                {'name': 'T min', 'value': class_temperatures.min().item()},
                {'name': 'T max', 'value': class_temperatures.max().item()},
            ])
        log_epoch_header(
            logger,
            epoch,
            all_epoch,
            best_metrics=[
                {'name': 'mDice model', 'value': pre_best_dice, 'epoch': best_epoch},
                {'name': 'ema', 'value': pre_best_dice_ema, 'epoch': best_epoch_ema},
            ],
            extra_metrics=extra_metrics,
        )
        total_loss  = AverageMeter()
        is_best = False
        model.train()

        asU_active = args.asU and epoch >= args.asU_time

        for i, (labeled_data, unlabeled_data) in enumerate(trainloader):
            img_x, mask_x = labeled_data
            img_w, img_s, ignore_mask, _ = unlabeled_data
            img_x, mask_x = img_x.cuda(), mask_x.cuda()
            img_w, img_s = img_w.cuda(), img_s.cuda()
            ignore_mask = ignore_mask.cuda()
            iters = epoch * len(trainloader) + i

            # Snapshot the thresholds in effect for this iteration; with
            # --lag off the proposals are folded in before selection below.
            current_thresholds = conf_thresh.detach().clone()
            threshold_search = None
            temperature_proposal = None
            pred_x_student = None

            # ---- teacher stage (no grad): weak unlabeled forward + gate conf
            with torch.no_grad():
                pred_u_w = model_ema(img_w)
                if args.calib_source == 'temperature':
                    conf_u_w, mask_u_w = logits_to_confidence_and_prediction(
                        temper_logits(pred_u_w, class_temperatures)
                    )
                else:
                    conf_u_w, mask_u_w = logits_to_confidence_and_prediction(
                        pred_u_w
                    )
                del pred_u_w

            # ---- calibration stage (temperature fitting runs outside
            # no_grad regions because it needs gradients w.r.t. T) ----
            if not frozen_now:
                if args.calib_source == 'teacher':
                    with torch.no_grad():
                        pred_x_calib = model_ema(img_x)
                        conf_cal, pred_cal = (
                            logits_to_confidence_and_prediction(pred_x_calib)
                        )
                        threshold_search = find_optimal_class_thresholds(
                            conf_cal,
                            pred_cal,
                            mask_x,
                            current_thresholds,
                            min_threshold=args.thresh_min,
                            max_threshold=args.thresh_max,
                            objective=args.search_objective,
                            calibrate_background=args.calib_background,
                        )
                    del pred_x_calib, conf_cal, pred_cal
                elif args.calib_source == 'temperature':
                    with torch.no_grad():
                        pred_x_calib = model_ema(img_x)
                    temperature_proposal = fit_class_temperatures(
                        pred_x_calib, mask_x, class_temperatures
                    )
                    with torch.no_grad():
                        conf_cal, pred_cal = (
                            logits_to_confidence_and_prediction(
                                temper_logits(pred_x_calib, temperature_proposal)
                            )
                        )
                        threshold_search = find_optimal_class_thresholds(
                            conf_cal,
                            pred_cal,
                            mask_x,
                            current_thresholds,
                            min_threshold=args.thresh_min,
                            max_threshold=args.thresh_max,
                            objective=args.search_objective,
                            calibrate_background=args.calib_background,
                        )
                    del pred_x_calib, conf_cal, pred_cal
                elif args.calib_source == 'unlabeled':
                    # E10 self-calibration: pseudo-GT is the teacher's own
                    # prediction on img_w; ignore regions are excluded from
                    # the "ground truth" side.
                    with torch.no_grad():
                        targets_cal = mask_u_w.clone()
                        targets_cal[ignore_mask == 255] = 255
                        threshold_search = find_optimal_class_thresholds(
                            conf_u_w,
                            mask_u_w,
                            targets_cal,
                            current_thresholds,
                            min_threshold=args.thresh_min,
                            max_threshold=args.thresh_max,
                            objective=args.search_objective,
                            calibrate_background=args.calib_background,
                        )
                    del targets_cal
                # 'student' waits for the labeled student forward below.

            # ---- A5 lag-off: proposals take effect within this iteration ----
            if args.lag == 'off' and not frozen_now:
                conf_thresh = apply_threshold_update(
                    current_thresholds, threshold_search, args, cfg['nclass']
                )
                if temperature_proposal is not None:
                    class_temperatures = (
                        args.thresh_momentum * class_temperatures
                        + (1.0 - args.thresh_momentum) * temperature_proposal
                    ).clamp(0.05, 10.0)
                thresholds_now = conf_thresh
            else:
                thresholds_now = current_thresholds

            # ---- labeled student forward ----
            # Student-source calibration needs these logits before selection;
            # for every other source the forward is deferred until after
            # gating to keep the teacher-first memory ordering of the method.
            if args.calib_source == 'student' and not frozen_now:
                pred_x_student = model(img_x)
                with torch.no_grad():
                    conf_cal, pred_cal = (
                        logits_to_confidence_and_prediction(pred_x_student.detach())
                    )
                    threshold_search = find_optimal_class_thresholds(
                        conf_cal,
                        pred_cal,
                        mask_x,
                        current_thresholds,
                        min_threshold=args.thresh_min,
                        max_threshold=args.thresh_max,
                        objective=args.search_objective,
                        calibrate_background=args.calib_background,
                    )
                del conf_cal, pred_cal
                if args.lag == 'off':
                    conf_thresh = apply_threshold_update(
                        current_thresholds, threshold_search, args, cfg['nclass']
                    )
                    thresholds_now = conf_thresh

            # ---- pseudo-label gating (hard cut or soft sigmoid weight) ----
            valid_u = ignore_mask != 255
            threshold_u = thresholds_now[mask_u_w]
            if args.gate == 'hard':
                gate_u = (conf_u_w >= threshold_u) & valid_u
            else:
                gate_u = (
                    torch.sigmoid((conf_u_w - threshold_u) / args.gate_tau) * valid_u
                )
            valid_u_count = valid_u.sum().clamp_min(1)
            mask_ratio = gate_u.sum() / valid_u_count
            del conf_u_w, threshold_u, valid_u, ignore_mask

            if pred_x_student is None:
                pred_x_student = model(img_x)

            loss_ce = torch.tensor(0.0, device=img_x.device)
            loss_dice = torch.tensor(0.0, device=img_x.device)
            if asU_active:
                # Labeled data as unlabeled: a dedicated teacher forward keeps
                # asU semantics independent of the calibration-source switch.
                with torch.no_grad():
                    pred_l_w = model_ema(img_x)
                    conf_l_w, mask_l_w = (
                        logits_to_confidence_and_prediction(pred_l_w)
                    )
                    del pred_l_w
                gate_l = conf_l_w >= thresholds_now[mask_l_w]
                loss_l = criterion_u(pred_x_student, mask_l_w)
                loss_l = (loss_l * gate_l).sum() / gate_l.sum().clamp_min(1)
                del conf_l_w, mask_l_w, gate_l
            else:
                # standard supervised loss on labeled data
                loss_dice = diceloss(pred_x_student, mask_x)
                loss_ce = criterion_l(pred_x_student, mask_x)
                loss_l = (loss_ce + loss_dice) / 2.0

            pred_u_student_s = model(img_s)
            loss_u = criterion_u(pred_u_student_s, mask_u_w)
            loss_u = (loss_u * gate_u).sum() / valid_u_count

            loss = loss_l + (loss_u) * args.loss_u_weight

            iter_num = iter_num + 1
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            lr = cfg['lr'] * (1 - iters / total_iters) ** 0.9

            optimizer.param_groups[0]["lr"] = lr
            ema_ratio = min(1 - 1 / (iters + 1), 0.996)

            with torch.no_grad():
                torch._foreach_mul_(ema_params, ema_ratio)
                torch._foreach_add_(ema_params, model_params, alpha=1 - ema_ratio)
                # _foreach_* rejects empty lists; the old zip-loop was a no-op
                # when the model has no buffers (e.g. unet_3D_wtcls).
                if ema_buffers:
                    torch._foreach_mul_(ema_buffers, ema_ratio)
                    torch._foreach_add_(ema_buffers, model_buffers, alpha=1 - ema_ratio)

            # ---- lag-on (method): thresholds and temperatures move only
            # after the optimizer step, so the current iteration never used
            # thresholds fitted to its own pseudo-label selection ----
            if args.lag == 'on' and not frozen_now:
                conf_thresh = apply_threshold_update(
                    current_thresholds, threshold_search, args, cfg['nclass']
                )
                if temperature_proposal is not None:
                    class_temperatures = (
                        args.thresh_momentum * class_temperatures
                        + (1.0 - args.thresh_momentum) * temperature_proposal
                    ).clamp(0.05, 10.0)

            # Batch-level search diagnostics averaged over the classes the
            # calibration batch supported (all zero when none did / frozen).
            if threshold_search is not None:
                valid_classes_f = threshold_search.valid_classes.to(
                    current_thresholds.dtype
                )
                valid_class_count = threshold_search.valid_classes.sum().to(
                    current_thresholds.dtype
                )
                proposal_denom = valid_classes_f.sum().clamp_min(1.0)
                batch_threshold_proposal = (
                    (threshold_search.thresholds * valid_classes_f).sum()
                    / proposal_denom
                )
                batch_threshold_dice = (
                    (threshold_search.dice * valid_classes_f).sum() / proposal_denom
                )
                batch_threshold_precision = (
                    (threshold_search.precision * valid_classes_f).sum()
                    / proposal_denom
                )
                batch_threshold_recall = (
                    (threshold_search.recall * valid_classes_f).sum() / proposal_denom
                )
            else:
                batch_threshold_proposal = current_thresholds.new_zeros(())
                batch_threshold_dice = current_thresholds.new_zeros(())
                batch_threshold_precision = current_thresholds.new_zeros(())
                batch_threshold_recall = current_thresholds.new_zeros(())
                valid_class_count = current_thresholds.new_zeros(())

            # Deferred scalar accumulation: losses plus threshold telemetry.
            losses = torch.stack([
                loss, loss_l, loss_u, loss_ce, loss_dice,
                mask_ratio,
                thresholds_now.mean(),
                thresholds_now.min(),
                thresholds_now.max(),
                batch_threshold_proposal,
                valid_class_count,
                batch_threshold_dice,
                batch_threshold_precision,
                batch_threshold_recall,
            ]).detach()
            run_sum = losses if run_sum is None else run_sum + losses
            n_since_log += 1

            if iter_num % LOG_EVERY == 0 or i == len(trainloader) - 1:
                (avg_loss, avg_sup, avg_u, avg_ce, avg_dice, avg_mask_ratio,
                 avg_thr_mean, avg_thr_min, avg_thr_max, avg_proposal,
                 avg_valid_cls, avg_lbl_dice, avg_lbl_precision,
                 avg_lbl_recall) = (run_sum / n_since_log).tolist()
                total_loss.update(avg_loss)
                writer.add_scalar('train/loss_all', avg_loss, iters)
                writer.add_scalar('train/lr', lr, iters)
                writer.add_scalar('train/loss_ce', avg_ce, iters)
                writer.add_scalar('train/loss_dice', avg_dice, iters)
                writer.add_scalar('train/loss_l', avg_sup, iters)
                writer.add_scalar('train/loss_u', avg_u, iters)
                writer.add_scalar('train/mask_ratio', avg_mask_ratio, iters)
                writer.add_scalar('train/threshold_mean', avg_thr_mean, iters)
                writer.add_scalar('train/threshold_min', avg_thr_min, iters)
                writer.add_scalar('train/threshold_max', avg_thr_max, iters)
                writer.add_scalar('train/threshold_proposal_mean', avg_proposal, iters)
                writer.add_scalar('train/threshold_valid_class_count', avg_valid_cls, iters)
                writer.add_scalar('train/threshold_labeled_dice', avg_lbl_dice, iters)
                writer.add_scalar('train/threshold_labeled_precision', avg_lbl_precision, iters)
                writer.add_scalar('train/threshold_labeled_recall', avg_lbl_recall, iters)
                if args.calib_source == 'temperature':
                    writer.add_scalar('train/temperature_mean',
                                      class_temperatures.mean().item(), iters)
                    writer.add_scalar('train/temperature_min',
                                      class_temperatures.min().item(), iters)
                    writer.add_scalar('train/temperature_max',
                                      class_temperatures.max().item(), iters)

                class_thresholds_now = thresholds_now.tolist()
                class_names = CLASSES[cfg['dataset']]
                for class_index in range(cfg['nclass']):
                    class_name = (
                        'background'
                        if class_index == 0
                        else class_names[class_index - 1]
                    )
                    writer.add_scalar(
                        f'train/threshold_class/{class_name}',
                        class_thresholds_now[class_index],
                        iters,
                    )
                    if threshold_search is not None and threshold_search.valid_classes[class_index]:
                        writer.add_scalar(
                            f'train/threshold_proposal_class/{class_name}',
                            threshold_search.thresholds[class_index].item(),
                            iters,
                        )

                logger.info(
                    f'Iters: {iter_num}/{total_iters}, loss: {avg_loss:.3f}'
                    f', l_sup: {avg_sup:.3f}, l_u: {avg_u:.3f}'
                    f', l_ce: {avg_ce:.3f}, l_dice: {avg_dice:.3f}'
                    f', mask: {avg_mask_ratio:.4f}'
                    f', threshold: {avg_thr_mean:.4f}, proposal: {avg_proposal:.4f}'
                    f', labeled threshold Dice: {avg_lbl_dice:.4f}')
                run_sum = None
                n_since_log = 0

            # Release iteration tensors so they do not overlap with the next
            # iteration's forwards (3D volumes are large).
            del (
                labeled_data,
                unlabeled_data,
                img_x,
                mask_x,
                img_w,
                img_s,
                mask_u_w,
                gate_u,
                valid_u_count,
                pred_x_student,
                pred_u_student_s,
                loss,
                loss_l,
                loss_u,
                loss_ce,
                loss_dice,
                current_thresholds,
                thresholds_now,
                threshold_search,
                temperature_proposal,
            )

        # Validation Loop (Dice on every validation epoch)
        if epoch >= int(cfg['epochs'] * val_start_frac) and epoch % val_every == 0:
            # HD95 only on the last few validations to save compute.
            run_hd95 = bool(args.compute_hd95) and _is_last_n_val_epochs(
                epoch, cfg['epochs'], start_frac=val_start_frac, every=val_every)
            # Release cached allocator blocks before the first big sliding-window
            # inference + HD95 pass: without this, 3/21 runs crashed with a CUDA
            # 'invalid argument' in the train loader's pin_memory thread when the
            # validation epoch began (see ablation/ThreshGuide_experiment_log.md).
            if epoch == int(cfg['epochs'] * val_start_frac):
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            model.eval()
            val_out = evaluate_3d(valloader, model, cfg, ifdist=False, val_mode='model',
                                  compute_hd95=run_hd95,
                                  spacing=cfg.get('spacing', None))
            mDice, dice_class = val_out[0], val_out[1]
            hd95_class = val_out[2] if run_hd95 else None
            mHD95 = val_out[3] if run_hd95 else None
            model.train()
            val_out_ema = evaluate_3d(valloader, model_ema, cfg, ifdist=False, val_mode='ema',
                                      compute_hd95=run_hd95,
                                      spacing=cfg.get('spacing', None))
            mDice_ema, dice_class_ema = val_out_ema[0], val_out_ema[1]
            hd95_class_ema = val_out_ema[2] if run_hd95 else None
            mHD95_ema = val_out_ema[3] if run_hd95 else None

            for (cls_idx, dice) in enumerate(dice_class):
                class_name = CLASSES[cfg['dataset']][cls_idx]
                logger.info('*** Evaluation: Class [{:} {:}] Dice model: {:.3f}, ema: {:.3f}'.format(cls_idx + 1, class_name, dice, dice_class_ema[cls_idx]))
                writer.add_scalar('eval/%smodel_DICE' % class_name, dice, epoch)
                writer.add_scalar('eval/%smodel_ema_DICE' % class_name, dice_class_ema[cls_idx], epoch)
                if run_hd95:
                    logger.info('*** Evaluation: Class [{:} {:}] HD95 model: {:.3f}, ema: {:.3f}'.format(
                        cls_idx + 1, class_name, hd95_class[cls_idx].item(), hd95_class_ema[cls_idx].item()))
                    writer.add_scalar('eval/%smodel_HD95' % class_name, hd95_class[cls_idx].item(), epoch)
                    writer.add_scalar('eval/%smodel_ema_HD95' % class_name, hd95_class_ema[cls_idx].item(), epoch)

            logger.info('*** Evaluation:  MeanDice model: {:.3f}, ema: {:.3f}'.format(mDice, mDice_ema))
            writer.add_scalar('eval/mDice', mDice.item(), epoch)
            writer.add_scalar('eval/mDICE_ema', mDice_ema.item(), epoch)
            if run_hd95:
                logger.info('*** Evaluation:  MeanHD95 model: {:.3f}, ema: {:.3f}'.format(mHD95.item(), mHD95_ema.item()))
                writer.add_scalar('eval/mHD95', mHD95.item(), epoch)
                writer.add_scalar('eval/mHD95_ema', mHD95_ema.item(), epoch)
            is_best = (mDice.item() >= pre_best_dice) or (mDice_ema.item() >= pre_best_dice_ema)

            pre_best_dice = max(mDice.item(), pre_best_dice)
            pre_best_dice_ema = max(mDice_ema.item(), pre_best_dice_ema)
            if mDice.item() == pre_best_dice:
                best_epoch = epoch
            if mDice_ema.item() == pre_best_dice_ema:
                best_epoch_ema = epoch

        epoch_time_sec = time.time() - epoch_start_time
        epoch_samples = len(trainloader) * total_batch_size
        throughput = epoch_samples / max(epoch_time_sec, 1e-6)
        peak_gpu_mem_gb = 0.0
        if torch.cuda.is_available():
            peak_gpu_mem_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
        logger.info(
            'Epoch summary: time=%.2fs, throughput=%.2f samples/s, peak_gpu_mem=%.2f GB',
            epoch_time_sec, throughput, peak_gpu_mem_gb
        )

        threshguide_meta = {
            'objective': 'supervised_classwise_dice',
            'min_threshold': args.thresh_min,
            'max_threshold': args.thresh_max,
            'momentum': args.thresh_momentum,
            'variant_tag': variant_tag,
            'ablation': {key: getattr(args, key) for key in ABLATION_KEYS},
        }
        checkpoint = {
            'model': model.state_dict(),  'model_ema': model_ema.state_dict(),
            'conf_thresh': conf_thresh.detach().cpu(),
            'class_temperatures': class_temperatures.detach().cpu(),
            'threshguide': threshguide_meta,
            'optimizer': optimizer.state_dict(), 'epoch': epoch,
            'previous_best': pre_best_dice,'previous_best_ema': pre_best_dice_ema,
            'best_epoch': best_epoch, 'best_epoch_ema': best_epoch_ema,
            'iter_num': iter_num, 'start_time': start_time}
        torch.save(checkpoint, os.path.join(cp_path, 'latest.pth'))
        model_ckpt = {
            'model': model.state_dict(),
            'model_ema': model_ema.state_dict(),
            'conf_thresh': conf_thresh.detach().cpu(),
            'class_temperatures': class_temperatures.detach().cpu(),
            'threshguide': threshguide_meta,
        }
        if is_best:
            log_best_checkpoint(
                logger,
                [
                    {'name': 'MeanDice model', 'value': mDice, 'fmt': '.3f'},
                    {'name': 'ema', 'value': mDice_ema, 'fmt': '.3f'},
                ],
            )
            torch.save(model_ckpt, os.path.join(cp_path, f'ep{epoch}_m{mDice:.3f}_ema{mDice_ema:.3f}.pth'))

        if epoch >= (cfg['epochs'] - 1):
            end_time = time.time()
            logger.info('Training time: {:.2f}s'.format((end_time - start_time)))
            gc.collect()
            torch.cuda.empty_cache()

if __name__ == '__main__':
    # 先选择数据集，再交给完整解析器处理 --help，避免只显示第一层参数。
    data_parser = dataset_parser()
    data_parser.add_argument('--cli_dataset', type=str)
    known_args, remaining_args = data_parser.parse_known_args()
    dataset_name = known_args.cli_dataset
    if dataset_name not in DATASET_CONFIGS:
        print(f"Error: {dataset_name} not found in configs.")
        sys.exit(1)
    parser = get_parser(dataset_name)
    args = parser.parse_args(remaining_args)

    if not args.deterministic:
        cudnn.benchmark = True
        cudnn.deterministic = False
    else:
        cudnn.benchmark = False
        cudnn.deterministic = True
    SEED=args.seed
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    os.environ['CUDA_VISIBLE_DEVICES'] = args.device.split(':')[-1]
    cfg = yaml.load(open(args.config, "r"), Loader=yaml.Loader)

    variant_tag = build_variant_tag(args)
    cp_path = os.path.join(
        args.checkpoint_path,
        '{}{}'.format(
            METHOD_NAME,
            '/Ep{}bs{}_{}_seed{}_label{}/thresh{}_range{}-{}_momentum{}_{}_{}'.format(
                cfg['epochs'], cfg['batch_size'], cfg['dataset'], args.seed, args.labelnum,
                cfg['conf_thresh'], args.thresh_min, args.thresh_max, args.thresh_momentum,
                variant_tag, args.exp
            )
        )
    )
    os.makedirs(cp_path, exist_ok=True)
    save_path = os.path.join(cp_path, 'log')
    os.makedirs(save_path, exist_ok=True)
    run_stamp_path, run_stamp_text = write_run_stamp(
        checkpoint_root=args.checkpoint_path,
        method_name=METHOD_NAME,
        experiment=args.exp,
        dataset=cfg['dataset'],
        seed=args.seed,
        device=args.device,
        cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES', 'unset'),
        config_path=args.config,
        cp_path=cp_path,
        method_file=os.path.abspath(__file__),
        project_root=project_root,
    )
    print(run_stamp_text)
    print(f'Run stamp saved to: {run_stamp_path}')
    print(f'Ablation variant tag: {variant_tag}')

    include_list = ['methods', 'utils', 'configs', 'models', 'scripts']
    target_dir = cp_path + '/code'
    if os.path.exists(target_dir):
        shutil.rmtree(target_dir)
    os.makedirs(target_dir, exist_ok=True)
    for item in include_list:
        s = os.path.join('.', item)
        d = os.path.join(target_dir, item)

        if os.path.exists(s):
            if os.path.isdir(s):
                # 如果是文件夹，使用 copytree，并可以继续使用 ignore_patterns 过滤内部垃圾文件
                shutil.copytree(s, d, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
            else:
                shutil.copy2(s, d)
        else:
            print(f"Warning: {item} not found.")

    main(args, cfg, save_path, cp_path)
