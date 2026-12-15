# TriggerMatch_v2
import yaml, time, shutil, os, random, logging, pprint, torch, sys, argparse, gc
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
import numpy as np
from copy import deepcopy
from torch.optim import AdamW
import torch.backends.cudnn as cudnn
from torch import nn
import torch.nn.functional as F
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
from utils.util import count_params, init_log, AverageMeter, should_validate_epoch, log_epoch_header, log_best_checkpoint
from utils.val import evaluate_3d


# -----------------------------------------------------------------------------
# TriggerMatch core utilities
# -----------------------------------------------------------------------------

def _class_name(dataset, class_id):
    """Return foreground class name; class_id=0 is background."""
    if class_id == 0:
        return 'background'
    names = CLASSES.get(dataset, [])
    idx = class_id - 1
    return names[idx] if 0 <= idx < len(names) else f'class_{class_id}'


def _tb_name(name):
    return str(name).replace(' ', '_').replace('/', '_')


def create_trigger_state(nclass):
    """Persistent iteration-level class state used by TriggerMatchV1."""
    return {
        'mastered': torch.zeros(nclass, dtype=torch.bool),
        'pass_streak': torch.zeros(nclass, dtype=torch.long),
        'fail_streak': torch.zeros(nclass, dtype=torch.long),
        'no_gt_streak': torch.zeros(nclass, dtype=torch.long),
        'no_prediction_streak': torch.zeros(nclass, dtype=torch.long),
        'evidence_updates': torch.zeros(nclass, dtype=torch.long),
        'ema_initialized': torch.zeros(nclass, dtype=torch.bool),
        'ema_recall': torch.zeros(nclass, dtype=torch.float64),
        'ema_error_rate': torch.ones(nclass, dtype=torch.float64),
        'ema_precision': torch.zeros(nclass, dtype=torch.float64),
        'first_trigger_epoch': torch.full((nclass,), -1, dtype=torch.long),
        'first_trigger_iter': torch.full((nclass,), -1, dtype=torch.long),
        'last_restore_epoch': torch.full((nclass,), -1, dtype=torch.long),
        'last_restore_iter': torch.full((nclass,), -1, dtype=torch.long),
        'last_evidence_iter': torch.full((nclass,), -1, dtype=torch.long),
        'restore_count': torch.zeros(nclass, dtype=torch.long),
    }


def load_trigger_state(checkpoint, nclass, logger):
    """Load V1 state while remaining compatible with older TriggerMatch checkpoints."""
    state = create_trigger_state(nclass)
    saved = checkpoint.get('trigger_state')
    if not isinstance(saved, dict):
        logger.info('No TriggerMatch state found in checkpoint; initialize all foreground classes as supervised.')
        return state

    for key, default_value in state.items():
        if key not in saved:
            continue
        value = torch.as_tensor(saved[key], dtype=default_value.dtype).cpu().flatten()
        if value.numel() != nclass:
            logger.warning(
                'Ignore incompatible trigger_state[%s]: expected %d values, got %d.',
                key, nclass, value.numel()
            )
            continue
        state[key] = value.clone()

    # Background is never retired from labeled supervision.
    state['mastered'][0] = False
    for key in ('pass_streak', 'fail_streak', 'no_gt_streak', 'no_prediction_streak'):
        state[key][0] = 0
    return state


def trigger_state_to_checkpoint(state):
    return {key: value.detach().cpu().clone() for key, value in state.items()}


def new_epoch_trigger_stats(nclass):
    """Raw per-epoch counts are diagnostics only; state transitions occur per iteration."""
    return {
        'gt_pixels': torch.zeros(nclass, dtype=torch.float64),
        'selected_pixels': torch.zeros(nclass, dtype=torch.float64),
        'correct_hc_pixels': torch.zeros(nclass, dtype=torch.float64),
        'wrong_hc_pixels': torch.zeros(nclass, dtype=torch.float64),
        'gt_evidence_iters': torch.zeros(nclass, dtype=torch.long),
        'no_gt_evidence_iters': torch.zeros(nclass, dtype=torch.long),
        'no_prediction_evidence_iters': torch.zeros(nclass, dtype=torch.long),
    }


@torch.no_grad()
def compute_trigger_batch_metrics(teacher_logits, target, conf_thresh, min_gt_pixels, min_selected_pixels,
                                  ignore_index=255):
    """
    Compute class-wise evidence from one labeled batch.

    Evidence types are deliberately separated:
      - NO_GT: the current batch cannot judge this class; do not change its EMA or streaks.
      - NO_PREDICTION: GT evidence is sufficient but the teacher produces too few
        high-confidence predictions for the class; this is explicit failure evidence.
      - EVALUABLE: recall/error/precision are measured normally.
    """
    probs = torch.softmax(teacher_logits.detach().float(), dim=1)
    confidence, prediction = probs.max(dim=1)
    target = target.long()
    valid = target != ignore_index
    nclass = teacher_logits.shape[1]
    metrics = {}

    for class_id in range(1, nclass):
        gt_class = valid & (target == class_id)
        selected_class = valid & (prediction == class_id) & (confidence >= conf_thresh)
        correct = selected_class & gt_class
        wrong = selected_class & (~gt_class)

        gt = int(gt_class.sum().item())
        selected = int(selected_class.sum().item())
        correct_count = int(correct.sum().item())
        wrong_count = int(wrong.sum().item())
        has_gt_evidence = gt >= min_gt_pixels
        has_prediction_evidence = selected >= min_selected_pixels

        if not has_gt_evidence:
            evidence_type = 'NO_GT'
            recall = float('nan')
            precision = float('nan')
            error_rate = float('nan')
        elif not has_prediction_evidence:
            # This is not "unknown": the class exists in GT but the teacher cannot
            # produce enough confident predictions. Treat it as collapse evidence.
            evidence_type = 'NO_PREDICTION'
            recall = 0.0
            precision = 0.0
            error_rate = 1.0
        else:
            evidence_type = 'EVALUABLE'
            recall = correct_count / max(gt, 1)
            precision = correct_count / max(selected, 1)
            error_rate = wrong_count / max(selected, 1)

        metrics[class_id] = {
            'gt_pixels': gt,
            'selected_pixels': selected,
            'correct_hc_pixels': correct_count,
            'wrong_hc_pixels': wrong_count,
            'recall': recall,
            'precision': precision,
            'error_rate': error_rate,
            'has_gt_evidence': has_gt_evidence,
            'has_prediction_evidence': has_prediction_evidence,
            'evidence_type': evidence_type,
        }

    return metrics, confidence, prediction


def accumulate_epoch_trigger_stats(stats, batch_metrics):
    for class_id, metric in batch_metrics.items():
        stats['gt_pixels'][class_id] += metric['gt_pixels']
        stats['selected_pixels'][class_id] += metric['selected_pixels']
        stats['correct_hc_pixels'][class_id] += metric['correct_hc_pixels']
        stats['wrong_hc_pixels'][class_id] += metric['wrong_hc_pixels']
        if metric['evidence_type'] == 'NO_GT':
            stats['no_gt_evidence_iters'][class_id] += 1
        else:
            stats['gt_evidence_iters'][class_id] += 1
            if metric['evidence_type'] == 'NO_PREDICTION':
                stats['no_prediction_evidence_iters'][class_id] += 1


def _ema_update(old_value, new_value, decay, initialized):
    if not initialized:
        return float(new_value)
    return float(decay * old_value + (1.0 - decay) * new_value)


def update_trigger_state_iteration(
    state,
    batch_metrics,
    epoch,
    iter_num,
    warmup_iters,
    metric_ema_decay,
    enter_recall_thresh,
    enter_error_thresh,
    exit_recall_thresh,
    exit_error_thresh,
    trigger_patience_iters,
    restore_patience_iters,
    no_prediction_restore_patience_iters,
    min_evidence_updates,
    enter_ema=False,
    exit_ema=False,
    enter_use_error=False,
    exit_use_error=False,
):
    """
    Update class states after one optimizer iteration. Decisions apply to the next iteration.

    Strict entrance and looser exit form a hysteresis band:
      enter MASTERED: EMA recall > enter threshold AND EMA error < enter threshold;
      remain MASTERED: EMA recall >= exit threshold AND EMA error <= exit threshold;
      restore labels: EMA recall < exit threshold OR EMA error > exit threshold.

    TriggerMatch_v2: enter_ema / exit_ema select whether the entrance and exit checks
    read the EMA trace or the raw current-batch metric (both default to the raw metric).
    """
    transitions = []

    for class_id, metric in batch_metrics.items():
        evidence_type = metric['evidence_type']
        if evidence_type == 'NO_GT':
            state['no_gt_streak'][class_id] += 1
            # No GT means no observation: preserve EMA and pass/fail streaks.
            continue

        state['no_gt_streak'][class_id] = 0
        state['evidence_updates'][class_id] += 1
        state['last_evidence_iter'][class_id] = iter_num

        if evidence_type == 'NO_PREDICTION':
            state['no_prediction_streak'][class_id] += 1
        else:
            state['no_prediction_streak'][class_id] = 0

        initialized = bool(state['ema_initialized'][class_id])
        state['ema_recall'][class_id] = _ema_update(
            float(state['ema_recall'][class_id]), metric['recall'], metric_ema_decay, initialized
        )
        state['ema_error_rate'][class_id] = _ema_update(
            float(state['ema_error_rate'][class_id]), metric['error_rate'], metric_ema_decay, initialized
        )
        state['ema_precision'][class_id] = _ema_update(
            float(state['ema_precision'][class_id]), metric['precision'], metric_ema_decay, initialized
        )
        state['ema_initialized'][class_id] = True

        ema_recall = float(state['ema_recall'][class_id])
        ema_error = float(state['ema_error_rate'][class_id])
        enter_recall = ema_recall if enter_ema else float(metric['recall'])
        exit_recall = ema_recall if exit_ema else float(metric['recall'])
        enter_error = ema_error if enter_ema else float(metric['error_rate'])
        exit_error = ema_error if exit_ema else float(metric['error_rate'])
        enough_history = int(state['evidence_updates'][class_id]) >= min_evidence_updates
        warmup_complete = iter_num >= warmup_iters

        if not bool(state['mastered'][class_id]):
            state['fail_streak'][class_id] = 0
            # strict_enter = bool(
            #     warmup_complete
            #     and enough_history
            #     and evidence_type == 'EVALUABLE'
            #     and ema_recall > enter_recall_thresh
            #     and ema_error < enter_error_thresh
            # )
            strict_enter = bool(
                warmup_complete
                and evidence_type == 'EVALUABLE'
                and enter_recall > enter_recall_thresh
                and (enter_error < enter_error_thresh if enter_use_error else True)
            )
            if strict_enter:
                state['pass_streak'][class_id] += 1
            else:
                state['pass_streak'][class_id] = 0

            if int(state['pass_streak'][class_id]) >= trigger_patience_iters:
                state['mastered'][class_id] = True
                state['pass_streak'][class_id] = 0
                state['fail_streak'][class_id] = 0
                state['no_prediction_streak'][class_id] = 0
                if int(state['first_trigger_iter'][class_id]) < 0:
                    state['first_trigger_iter'][class_id] = iter_num
                    state['first_trigger_epoch'][class_id] = epoch
                transitions.append({
                    'class_id': class_id,
                    'action': 'ENTER_MASTERED',
                    'reason': 'strict_ema_pass' if enter_ema else 'strict_raw_pass',
                    'metric': metric,
                    'ema_recall': ema_recall,
                    'ema_error_rate': ema_error,
                })
        else:
            state['pass_streak'][class_id] = 0
            explicit_prediction_collapse = (
                int(state['no_prediction_streak'][class_id]) >= no_prediction_restore_patience_iters
            )
            loose_exit_failure = bool(
                exit_recall < exit_recall_thresh
                or (exit_error > exit_error_thresh if exit_use_error else False)
            )

            if explicit_prediction_collapse or loose_exit_failure:
                state['fail_streak'][class_id] += 1
            else:
                state['fail_streak'][class_id] = 0

            if explicit_prediction_collapse or int(state['fail_streak'][class_id]) >= restore_patience_iters:
                reason = 'no_prediction_evidence' if explicit_prediction_collapse else (
                    'ema_exit_threshold' if exit_ema else 'raw_exit_threshold'
                )
                state['mastered'][class_id] = False
                state['fail_streak'][class_id] = 0
                state['pass_streak'][class_id] = 0
                state['last_restore_iter'][class_id] = iter_num
                state['last_restore_epoch'][class_id] = epoch
                state['restore_count'][class_id] += 1
                transitions.append({
                    'class_id': class_id,
                    'action': 'RESTORE_LABELED',
                    'reason': reason,
                    'metric': metric,
                    'ema_recall': ema_recall,
                    'ema_error_rate': ema_error,
                })

    state['mastered'][0] = False
    return transitions


def build_labeled_valid_mask(target, mastered_classes, teacher_confidence, teacher_prediction,
                             mode, confidence_threshold, ignore_index=255):
    """
    Build a voxel mask for labeled supervision without deleting class logits.

    mode='all_mastered': all GT voxels of mastered foreground classes are ignored.
    mode='high_conf_mastered': only mastered-class GT voxels that the teacher predicts
      correctly with high confidence are ignored; difficult/uncertain voxels keep labels.
    mode='none': standard fully supervised labeled branch (ablation baseline).
    """
    target = target.long()
    valid = target != ignore_index
    nclass = int(mastered_classes.numel())
    safe_target = target.clamp(min=0, max=nclass - 1)
    mastered_lookup = mastered_classes.to(device=target.device, dtype=torch.bool).clone()
    mastered_lookup[0] = False
    mastered_gt = valid & mastered_lookup[safe_target]

    if mode == 'none':
        disabled = torch.zeros_like(valid)
    elif mode == 'all_mastered':
        disabled = mastered_gt
    elif mode == 'high_conf_mastered':
        teacher_correct = teacher_prediction.eq(target)
        teacher_high_conf = teacher_confidence.ge(confidence_threshold)
        disabled = mastered_gt & teacher_correct & teacher_high_conf
    else:
        raise ValueError(f'Unknown mastered mask mode: {mode}')

    labeled_valid = valid & (~disabled)
    info = {
        'valid_voxels': int(valid.sum().item()),
        'disabled_voxels': int(disabled.sum().item()),
        'active_voxels': int(labeled_valid.sum().item()),
        'disabled_ratio': float(disabled.sum().item() / max(valid.sum().item(), 1)),
        'active_voxel_ratio': float(labeled_valid.sum().item() / max(valid.sum().item(), 1)),
    }
    return labeled_valid, info


def masked_supervised_loss(logits, target, labeled_valid_mask, ignore_index=255, eps=1e-6):
    """Voxel-masked labeled CE + Dice. Masked positions contribute exactly zero loss."""
    if logits.ndim != target.ndim + 1:
        raise ValueError(
            f'Expected logits [B,C,...] and target [B,...], got {tuple(logits.shape)} and {tuple(target.shape)}.'
        )
    if labeled_valid_mask.shape != target.shape:
        raise ValueError('labeled_valid_mask must have the same shape as target.')

    nclass = logits.shape[1]
    target = target.long()
    valid = (target != ignore_index) & labeled_valid_mask.bool()
    safe_target = target.clamp(min=0, max=nclass - 1)

    if not bool(valid.any()):
        zero = logits.sum() * 0.0
        return zero, zero, {
            'active_voxel_ratio': 0.0,
            'active_foreground_classes': 0,
            'dice_classes_in_batch': 0,
        }

    ce_map = F.cross_entropy(logits, safe_target, reduction='none')
    valid_float = valid.float()
    loss_ce = (ce_map * valid_float).sum() / valid_float.sum().clamp_min(1.0)

    probs = torch.softmax(logits.float(), dim=1)
    dice_terms = []
    active_foreground_classes = 0
    for class_id in range(1, nclass):
        gt_class = ((target == class_id) & valid).float()
        if gt_class.sum().item() <= 0:
            continue
        active_foreground_classes += 1
        pred_class = probs[:, class_id] * valid_float
        intersection = (pred_class * gt_class).sum()
        denominator = pred_class.sum() + gt_class.sum()
        dice_terms.append(1.0 - (2.0 * intersection + eps) / (denominator + eps))

    if dice_terms:
        loss_dice = torch.stack(dice_terms).mean().to(logits.dtype)
    else:
        loss_dice = logits.sum() * 0.0

    original_valid = target != ignore_index
    info = {
        'active_voxel_ratio': float(valid.sum().item() / max(original_valid.sum().item(), 1)),
        'active_foreground_classes': active_foreground_classes,
        'dice_classes_in_batch': len(dice_terms),
    }
    return loss_ce, loss_dice, info


def get_parser(datasetname):
    cfgs = DATASET_CONFIGS[datasetname]
    parser = argparse.ArgumentParser(description=datasetname)
    parser.add_argument('--dataset', type=str, default=datasetname, choices=DATASET_CONFIGS.keys())
    # Dataset-specific arguments
    parser.add_argument('--base_dir', type=str, default=cfgs['base_dir'])
    parser.add_argument('--labelnum', type=int, default=cfgs['labelnum'], help=cfgs['label_help'])
    parser.add_argument('--num', default=cfgs['num'], type=int, help='unlabeled data number')
    parser.add_argument('--config', type=str, default=cfgs['config'], help='Path to config file')
    # Common arguments
    parser.add_argument('--seed', type=int, default=DEFAULT_SEED)
    parser.add_argument('--device', type=str, default=DEFAULT_DEVICE)
    parser.add_argument('--exp', type=str, help='Experiment description')
    parser.add_argument('--checkpoint_path', type=str, default=research_checkpoint_root())
    parser.add_argument('--deterministic', type=str, default=DEFAULT_DETERMINISTIC)

    # TriggerMatchV1: iteration-level EMA audit and hard voxel masking.
    parser.add_argument('--trigger_conf_thresh', type=float, default=0.97,
                        help='Confidence threshold for class-wise labeled-batch audit.')
    parser.add_argument('--trigger_metric_ema_decay', type=float, default=0.96,
                        help='EMA decay for iteration-level recall/error/precision audit metrics.')
    # TriggerMatchV2: choose the EMA trace or the raw batch metric for enter/exit checks.
    parser.add_argument('--enter_ema', action='store_true', default=False,
                        help='Use the EMA metric instead of the raw batch metric for MASTERED entrance checks.')
    parser.add_argument('--exit_ema', action='store_true', default=False,
                        help='Use the EMA metric instead of the raw batch metric for MASTERED exit/restore checks.')
    parser.add_argument('--enter_use_error', action='store_true', default=False,
                        help='Also require the (raw or EMA) error rate < enter_error_thresh when entering MASTERED.')
    parser.add_argument('--exit_use_error', action='store_true', default=False,
                        help='Also restore labels when the (raw or EMA) error rate > exit_error_thresh.')
    parser.add_argument('--trigger_enter_recall_thresh', type=float, default=0.97,
                        help='Strict EMA recall threshold for entering MASTERED (strictly greater).')
    parser.add_argument('--trigger_enter_error_thresh', type=float, default=0.05,
                        help='Strict EMA error threshold for entering MASTERED (strictly smaller).')
    parser.add_argument('--trigger_exit_recall_thresh', type=float, default=0.85,
                        help='Restore labeled supervision when EMA recall falls below this value.')
    parser.add_argument('--trigger_exit_error_thresh', type=float, default=0.10,
                        help='Restore labeled supervision when EMA error rises above this value.')
    parser.add_argument('--trigger_patience_iters', type=int, default=5,
                        help='Consecutive evidence-bearing iterations satisfying strict entrance criteria.')
    parser.add_argument('--restore_patience_iters', type=int, default=5,
                        help='Consecutive evidence-bearing iterations violating loose exit criteria.')
    parser.add_argument('--no_prediction_restore_patience_iters', type=int, default=4,
                        help='Consecutive GT-evidence iterations with insufficient confident predictions before forced restore.')
    parser.add_argument('--trigger_warmup_epochs', type=int, default=5,
                        help='Epochs completed before any class may enter MASTERED.')
    parser.add_argument('--trigger_min_evidence_updates', type=int, default=25,
                        help='Minimum class-specific GT-evidence iterations before entering MASTERED.')
    parser.add_argument('--trigger_min_gt_pixels_per_iter', type=int, default=32,
                        help='Minimum GT voxels in a labeled batch to update a class audit EMA.')
    parser.add_argument('--trigger_min_selected_pixels_per_iter', type=int, default=32,
                        help='Minimum high-confidence predictions required for normal evaluability; otherwise NO_PREDICTION failure.')
    parser.add_argument('--mastered_mask_mode', type=str, default='all_mastered',
                        choices=['none', 'all_mastered', 'high_conf_mastered'],
                        help='How mastered-class GT positions are removed from labeled loss.')
    parser.add_argument('--mastered_mask_conf_thresh', type=float, default=0.9,
                        help='Teacher confidence used by high_conf_mastered masking ablation.')
    parser.add_argument('--loss_u_weight', type=float, default=0.1,
                        help='Weight of unlabeled pseudo-label loss.')
    parser.add_argument('--loss_u_mode', type=str, default='fixed',
                        choices=['fixed', 'sigmoid', 'adaptive'],
                        help='fixed: constant weight; sigmoid: ramp 0->1; adaptive: ratio-based.')
    return parser


def main(args, cfg, save_path, cp_path):
    logger = init_log('global', logging.INFO, os.path.join(save_path, args.exp))
    logger.propagate = 0
    all_args = {**cfg, **vars(args)}
    logger.info('{}\n'.format(pprint.pformat(all_args)))
    writer = SummaryWriter(save_path)

    nclass = int(cfg['nclass'])
    model = unet_3D_wtcls(in_chns=1, class_num=nclass).cuda()
    model = kaiming_normal_init_weight(model).cuda()
    conf_thresh = float(cfg['conf_thresh'])

    model_ema = deepcopy(model)
    model_ema.eval()
    for param in model_ema.parameters():
        param.requires_grad = False

    optimizer = AdamW(
        params=model.parameters(),
        lr=cfg['lr'], betas=(0.9, 0.999), weight_decay=0.001
    )

    criterion_u = nn.CrossEntropyLoss(reduction='none').cuda()
    num_gpus = torch.cuda.device_count()
    logger.info('use %d gpus!', num_gpus)

    trainset_u = SemiOrgan('train_u', args, cfg['crop_size'])
    trainset_l = SemiOrgan('train_l', args, cfg['crop_size'])
    valset = SemiOrgan('val', args, cfg['crop_size'])
    valloader = DataLoader(valset, batch_size=1, pin_memory=True, num_workers=6, drop_last=False)

    labeled_bs = cfg['batch_size']
    unlabeled_bs = cfg['batch_size']
    total_batch_size = labeled_bs + unlabeled_bs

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
        pin_memory=True,
        collate_fn=mix_collate_fn
    )

    total_iters = len(trainloader) * cfg['epochs']
    trigger_warmup_iters = int(args.trigger_warmup_epochs * len(trainloader))
    logger.info('Total iters: %d; trigger warmup iters: %d', total_iters, trigger_warmup_iters)
    total_params_m = round(count_params(model), 3)
    pre_best_dice = 0.0
    pre_best_dice_ema = 0.0
    best_epoch = 0
    best_epoch_ema = 0
    epoch = -1
    iter_num = 0
    trigger_state = create_trigger_state(nclass)

    logger.info('Total params: %.3fM', total_params_m)
    logger.info(
        'TriggerMatchV2: audit_conf>=%.3f, metric_ema=%.3f, '
        'ENTER(recall>%.3f,error<%.3f,patience=%d, ema=%s), '
        'EXIT(recall<%.3f or error>%.3f,patience=%d, ema=%s), no_pred_restore=%d, '
        'warmup=%d epochs/%d iters, min_updates=%d, mask_mode=%s.',
        args.trigger_conf_thresh,
        args.trigger_metric_ema_decay,
        args.trigger_enter_recall_thresh,
        args.trigger_enter_error_thresh,
        args.trigger_patience_iters,
        args.enter_ema,
        args.trigger_exit_recall_thresh,
        args.trigger_exit_error_thresh,
        args.restore_patience_iters,
        args.exit_ema,
        args.no_prediction_restore_patience_iters,
        args.trigger_warmup_epochs,
        trigger_warmup_iters,
        args.trigger_min_evidence_updates,
        args.mastered_mask_mode,
    )

    latest_path = os.path.join(cp_path, 'latest.pth')
    if os.path.exists(latest_path):
        checkpoint = torch.load(latest_path, weights_only=False)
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
        trigger_state = load_trigger_state(checkpoint, nclass, logger)
        if 'conf_thresh' in checkpoint:
            conf_thresh = float(torch.as_tensor(checkpoint['conf_thresh']).mean().item())
        logger.info('************ Load from checkpoint at epoch %i\n', epoch)
    else:
        start_time = time.time()

    # Basic argument checks fail early instead of silently producing invalid states.
    probability_args = {
        'trigger_conf_thresh': args.trigger_conf_thresh,
        'trigger_metric_ema_decay': args.trigger_metric_ema_decay,
        'trigger_enter_recall_thresh': args.trigger_enter_recall_thresh,
        'trigger_enter_error_thresh': args.trigger_enter_error_thresh,
        'trigger_exit_recall_thresh': args.trigger_exit_recall_thresh,
        'trigger_exit_error_thresh': args.trigger_exit_error_thresh,
        'mastered_mask_conf_thresh': args.mastered_mask_conf_thresh,
    }
    for name, value in probability_args.items():
        if not (0.0 <= value <= 1.0):
            raise ValueError(f'--{name} must be in [0, 1].')
    if not (args.trigger_enter_recall_thresh > args.trigger_exit_recall_thresh):
        raise ValueError('Strict entrance recall must be greater than loose exit recall.')
    if not (args.trigger_enter_error_thresh < args.trigger_exit_error_thresh):
        raise ValueError('Strict entrance error must be smaller than loose exit error.')
    positive_int_args = {
        'trigger_patience_iters': args.trigger_patience_iters,
        'restore_patience_iters': args.restore_patience_iters,
        'no_prediction_restore_patience_iters': args.no_prediction_restore_patience_iters,
        'trigger_min_evidence_updates': args.trigger_min_evidence_updates,
        'trigger_min_gt_pixels_per_iter': args.trigger_min_gt_pixels_per_iter,
        'trigger_min_selected_pixels_per_iter': args.trigger_min_selected_pixels_per_iter,
    }
    for name, value in positive_int_args.items():
        if value < 1:
            raise ValueError(f'--{name} must be >= 1.')

    for epoch in range(epoch + 1, cfg['epochs']):
        epoch_start_time = time.time()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        log_epoch_header(
            logger,
            epoch,
            cfg['epochs'],
            best_metrics=[
                {'name': 'mDice model', 'value': pre_best_dice, 'epoch': best_epoch},
                {'name': 'ema', 'value': pre_best_dice_ema, 'epoch': best_epoch_ema},
            ],
        )
        total_loss = AverageMeter()
        is_best = False
        model.train()
        model_ema.eval()

        active_names = [
            _class_name(cfg['dataset'], c)
            for c in range(1, nclass) if not bool(trigger_state['mastered'][c])
        ]
        mastered_names = [
            _class_name(cfg['dataset'], c)
            for c in range(1, nclass) if bool(trigger_state['mastered'][c])
        ]
        logger.info(
            'conf_thresh=%.4f; trigger_conf_thresh=%.4f; metric_ema=%.4f; mask_mode=%s',
            conf_thresh,
            args.trigger_conf_thresh,
            args.trigger_metric_ema_decay,
            args.mastered_mask_mode,
        )
        logger.info('Labeled-active foreground classes at epoch start (%d): %s', len(active_names), active_names)
        logger.info('MASTERED foreground classes at epoch start (%d): %s', len(mastered_names), mastered_names)

        epoch_trigger_stats = new_epoch_trigger_stats(nclass)

        for i, (labeled_data, unlabeled_data) in enumerate(trainloader):
            img_x, mask_x = labeled_data
            img_w, img_s, ignore_mask, _ = unlabeled_data
            img_x, mask_x = img_x.cuda(non_blocking=True), mask_x.cuda(non_blocking=True)
            img_w, img_s = img_w.cuda(non_blocking=True), img_s.cuda(non_blocking=True)
            ignore_mask = ignore_mask.cuda(non_blocking=True)
            iters = epoch * len(trainloader) + i
            completed_iter = iter_num + 1

            # Freeze the class state for this iteration. Any transition detected from
            # this batch applies only to the next iteration, avoiding self-triggering.
            mastered_for_loss = trigger_state['mastered'].clone()

            with torch.no_grad():
                pred_l_teacher = model_ema(img_x)
                batch_trigger_metrics, teacher_conf_l, teacher_pred_l = compute_trigger_batch_metrics(
                    pred_l_teacher,
                    mask_x,
                    conf_thresh=args.trigger_conf_thresh,
                    min_gt_pixels=args.trigger_min_gt_pixels_per_iter,
                    min_selected_pixels=args.trigger_min_selected_pixels_per_iter,
                    ignore_index=255,
                )
                accumulate_epoch_trigger_stats(epoch_trigger_stats, batch_trigger_metrics)

                # Standard FixMatch pseudo-label generation remains class-complete.
                pred_u_w = model_ema(img_w)
                conf_u_w, mask_u_w = pred_u_w.softmax(dim=1).max(dim=1)

            labeled_valid_mask, label_mask_info = build_labeled_valid_mask(
                mask_x,
                mastered_for_loss,
                teacher_confidence=teacher_conf_l,
                teacher_prediction=teacher_pred_l,
                mode=args.mastered_mask_mode,
                confidence_threshold=args.mastered_mask_conf_thresh,
                ignore_index=255,
            )

            pred_l = model(img_x)
            loss_ce, loss_dice, sup_info = masked_supervised_loss(
                pred_l,
                mask_x,
                labeled_valid_mask,
                ignore_index=255,
            )
            loss_l = (loss_ce + loss_dice) / 2.0

            pred_u_student_s = model(img_s)
            loss_u_map = criterion_u(pred_u_student_s, mask_u_w)
            valid_u = ignore_mask != 255
            selected_u = (conf_u_w >= conf_thresh) & valid_u
            # Preserve the original FixMatch normalization for controlled comparison.
            loss_u = (loss_u_map * selected_u).sum() / valid_u.sum().clamp_min(1)

            if args.loss_u_mode == 'fixed':
                effective_w_u = args.loss_u_weight
            elif args.loss_u_mode == 'sigmoid':
                progress = completed_iter / max(total_iters, 1)
                effective_w_u = float(1.0 / (1.0 + np.exp(-10.0 * (progress - 0.5))))
            else:  # adaptive
                labeled_part = sup_info['active_voxel_ratio']
                unlabeled_part = selected_u.sum().item() / max(valid_u.sum().item(), 1)
                total_part = labeled_part + unlabeled_part
                effective_w_u = unlabeled_part / max(total_part, 1e-6)

            loss = loss_l + loss_u * effective_w_u

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            iter_num = completed_iter

            total_loss.update(loss.item())
            lr = cfg['lr'] * (1 - iters / total_iters) ** 0.9
            optimizer.param_groups[0]['lr'] = lr
            model_ema_ratio = min(1 - 1 / (iters + 1), 0.996)

            with torch.no_grad():
                for param, param_ema in zip(model.parameters(), model_ema.parameters()):
                    param_ema.copy_(param_ema * model_ema_ratio + param.detach() * (1 - model_ema_ratio))
                for buffer, buffer_ema in zip(model.buffers(), model_ema.buffers()):
                    buffer_ema.copy_(buffer_ema * model_ema_ratio + buffer.detach() * (1 - model_ema_ratio))

            # Update the class-state EMA after the optimization step. The statistics
            # came from the pre-update teacher, and transitions affect the next batch.
            transitions = update_trigger_state_iteration(
                trigger_state,
                batch_trigger_metrics,
                epoch=epoch,
                iter_num=iter_num,
                warmup_iters=trigger_warmup_iters,
                metric_ema_decay=args.trigger_metric_ema_decay,
                enter_recall_thresh=args.trigger_enter_recall_thresh,
                enter_error_thresh=args.trigger_enter_error_thresh,
                exit_recall_thresh=args.trigger_exit_recall_thresh,
                exit_error_thresh=args.trigger_exit_error_thresh,
                trigger_patience_iters=args.trigger_patience_iters,
                restore_patience_iters=args.restore_patience_iters,
                no_prediction_restore_patience_iters=args.no_prediction_restore_patience_iters,
                min_evidence_updates=args.trigger_min_evidence_updates,
                enter_ema=args.enter_ema,
                exit_ema=args.exit_ema,
                enter_use_error=args.enter_use_error,
                exit_use_error=args.exit_use_error,
            )

            for event in transitions:
                class_id = event['class_id']
                class_name = _class_name(cfg['dataset'], class_id)
                metric = event['metric']
                logger.info(
                    '[TriggerTransition] iter=%d epoch=%d class=%d %s action=%s reason=%s '
                    '| evidence=%s gt=%d selected=%d correct=%d wrong=%d '
                    '| batch_recall=%s batch_error=%s EMA_recall=%.4f EMA_error=%.4f '
                    '| next_state=%s mask_mode=%s',
                    iter_num,
                    epoch,
                    class_id,
                    class_name,
                    event['action'],
                    event['reason'],
                    metric['evidence_type'],
                    metric['gt_pixels'],
                    metric['selected_pixels'],
                    metric['correct_hc_pixels'],
                    metric['wrong_hc_pixels'],
                    f"{metric['recall']:.4f}" if np.isfinite(metric['recall']) else 'NA',
                    f"{metric['error_rate']:.4f}" if np.isfinite(metric['error_rate']) else 'NA',
                    event['ema_recall'],
                    event['ema_error_rate'],
                    'MASTERED' if bool(trigger_state['mastered'][class_id]) else 'LABELED_ACTIVE',
                    args.mastered_mask_mode,
                )
                tag = _tb_name(class_name)
                writer.add_scalar(
                    f'trigger_transition/{tag}/entered_mastered',
                    float(event['action'] == 'ENTER_MASTERED'),
                    iter_num,
                )
                writer.add_scalar(
                    f'trigger_transition/{tag}/restored_labeled',
                    float(event['action'] == 'RESTORE_LABELED'),
                    iter_num,
                )

            selected_u_ratio = selected_u.sum().item() / max(valid_u.sum().item(), 1)
            mastered_count = int(trigger_state['mastered'][1:].sum().item())
            writer.add_scalar('train/loss_all', loss.item(), iters)
            writer.add_scalar('train/lr', lr, iters)
            writer.add_scalar('train/loss_ce_masked', loss_ce.item(), iters)
            writer.add_scalar('train/loss_dice_masked', loss_dice.item(), iters)
            writer.add_scalar('train/loss_l_masked', loss_l.item(), iters)
            writer.add_scalar('train/loss_u_all_classes', loss_u.item(), iters)
            writer.add_scalar('train/labeled_active_voxel_ratio', sup_info['active_voxel_ratio'], iters)
            writer.add_scalar('train/labeled_disabled_voxel_ratio', label_mask_info['disabled_ratio'], iters)
            writer.add_scalar('train/labeled_active_fg_classes_in_batch', sup_info['active_foreground_classes'], iters)
            writer.add_scalar('train/unlabeled_selected_ratio', selected_u_ratio, iters)
            writer.add_scalar('trigger/mastered_class_count', mastered_count, iters)

            evidence_code = {'NO_GT': 0.0, 'NO_PREDICTION': 1.0, 'EVALUABLE': 2.0}
            for class_id, metric in batch_trigger_metrics.items():
                class_name = _class_name(cfg['dataset'], class_id)
                tag = _tb_name(class_name)
                writer.add_scalar(f'trigger/{tag}/evidence_type', evidence_code[metric['evidence_type']], iter_num)
                writer.add_scalar(
                    f'trigger/{tag}/mastered', float(trigger_state['mastered'][class_id]), iter_num
                )
                if metric['evidence_type'] == 'NO_GT':
                    continue
                writer.add_scalar(f'trigger/{tag}/batch_gt_pixels', metric['gt_pixels'], iter_num)
                writer.add_scalar(f'trigger/{tag}/batch_selected_pixels', metric['selected_pixels'], iter_num)
                writer.add_scalar(f'trigger/{tag}/batch_recall', metric['recall'], iter_num)
                writer.add_scalar(f'trigger/{tag}/batch_error_rate', metric['error_rate'], iter_num)
                writer.add_scalar(
                    f'trigger/{tag}/ema_recall', float(trigger_state['ema_recall'][class_id]), iter_num
                )
                writer.add_scalar(
                    f'trigger/{tag}/ema_error_rate', float(trigger_state['ema_error_rate'][class_id]), iter_num
                )
                writer.add_scalar(
                    f'trigger/{tag}/pass_streak', int(trigger_state['pass_streak'][class_id]), iter_num
                )
                writer.add_scalar(
                    f'trigger/{tag}/fail_streak', int(trigger_state['fail_streak'][class_id]), iter_num
                )
                writer.add_scalar(
                    f'trigger/{tag}/no_prediction_streak',
                    int(trigger_state['no_prediction_streak'][class_id]),
                    iter_num,
                )

            if i % max(1, args.num // 9) == 0:
                logger.info(
                    'Iters: %d/%d, loss: %.3f, l_sup: %.3f, l_u: %.3f, '
                    'l_ce: %.3f, l_dice: %.3f, mastered: %d, active_vox: %.3f, '
                    'disabled_vox: %.3f, u_sel: %.3f',
                    iter_num,
                    total_iters,
                    total_loss.avg,
                    loss_l.item(),
                    loss_u.item(),
                    loss_ce.item(),
                    loss_dice.item(),
                    mastered_count,
                    sup_info['active_voxel_ratio'],
                    label_mask_info['disabled_ratio'],
                    selected_u_ratio,
                )

        # Epoch-level audit is diagnostic only; all decisions were already made online.
        logger.info('=== TriggerMatchV2 epoch %d audit summary (iteration-level state) ===', epoch)
        for class_id in range(1, nclass):
            class_name = _class_name(cfg['dataset'], class_id)
            gt = float(epoch_trigger_stats['gt_pixels'][class_id])
            selected = float(epoch_trigger_stats['selected_pixels'][class_id])
            correct = float(epoch_trigger_stats['correct_hc_pixels'][class_id])
            wrong = float(epoch_trigger_stats['wrong_hc_pixels'][class_id])
            raw_recall = correct / gt if gt > 0 else float('nan')
            raw_error = wrong / selected if selected > 0 else float('nan')
            state_text = 'MASTERED' if bool(trigger_state['mastered'][class_id]) else 'LABELED_ACTIVE'
            logger.info(
                '[TriggerEpoch] class=%d %s state=%s | raw_gt=%.0f selected=%.0f correct=%.0f wrong=%.0f '
                '| raw_recall=%s raw_error=%s | EMA_recall=%.4f EMA_error=%.4f updates=%d '
                '| no_gt_iters=%d no_pred_iters=%d restores=%d',
                class_id,
                class_name,
                state_text,
                gt,
                selected,
                correct,
                wrong,
                f'{raw_recall:.4f}' if np.isfinite(raw_recall) else 'NA',
                f'{raw_error:.4f}' if np.isfinite(raw_error) else 'NA',
                float(trigger_state['ema_recall'][class_id]),
                float(trigger_state['ema_error_rate'][class_id]),
                int(trigger_state['evidence_updates'][class_id]),
                int(epoch_trigger_stats['no_gt_evidence_iters'][class_id]),
                int(epoch_trigger_stats['no_prediction_evidence_iters'][class_id]),
                int(trigger_state['restore_count'][class_id]),
            )
            tag = _tb_name(class_name)
            writer.add_scalar(f'trigger_epoch/{tag}/raw_recall', raw_recall if np.isfinite(raw_recall) else -1.0, epoch)
            writer.add_scalar(f'trigger_epoch/{tag}/raw_error_rate', raw_error if np.isfinite(raw_error) else -1.0, epoch)
            writer.add_scalar(f'trigger_epoch/{tag}/ema_recall', float(trigger_state['ema_recall'][class_id]), epoch)
            writer.add_scalar(f'trigger_epoch/{tag}/ema_error_rate', float(trigger_state['ema_error_rate'][class_id]), epoch)
            writer.add_scalar(f'trigger_epoch/{tag}/mastered', float(trigger_state['mastered'][class_id]), epoch)
            writer.add_scalar(f'trigger_epoch/{tag}/restore_count', int(trigger_state['restore_count'][class_id]), epoch)

        mastered_count = int(trigger_state['mastered'][1:].sum().item())
        writer.add_scalar('trigger_epoch/mastered_class_count', mastered_count, epoch)


        # Validation Loop
        if epoch >= int(cfg['epochs'] * 0.7):
            model.eval()
            mDice, dice_class = evaluate_3d(valloader, model, cfg, ifdist=False, val_mode='model')
            model.train()
            mDice_ema, dice_class_ema = evaluate_3d(valloader, model_ema, cfg, ifdist=False, val_mode='ema')

            for cls_idx, dice in enumerate(dice_class):
                class_name = CLASSES[cfg['dataset']][cls_idx]
                logger.info(
                    '*** Evaluation: Class [%s %s] Dice model: %.3f, ema: %.3f',
                    cls_idx + 1,
                    class_name,
                    dice,
                    dice_class_ema[cls_idx],
                )
                writer.add_scalar('eval/%smodel_DICE' % class_name, dice, epoch)
                writer.add_scalar('eval/%smodel_ema_DICE' % class_name, dice_class_ema[cls_idx], epoch)

            logger.info('*** Evaluation: MeanDice model: %.3f, ema: %.3f', mDice, mDice_ema)
            writer.add_scalar('eval/mDice', mDice.item(), epoch)
            writer.add_scalar('eval/mDICE_ema', mDice_ema.item(), epoch)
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
            epoch_time_sec,
            throughput,
            peak_gpu_mem_gb,
        )

        checkpoint = {
            'model': model.state_dict(),
            'model_ema': model_ema.state_dict(),
            'conf_thresh': conf_thresh,
            'optimizer': optimizer.state_dict(),
            'epoch': epoch,
            'previous_best': pre_best_dice,
            'previous_best_ema': pre_best_dice_ema,
            'best_epoch': best_epoch,
            'best_epoch_ema': best_epoch_ema,
            'iter_num': iter_num,
            'start_time': start_time,
            'trigger_state': trigger_state_to_checkpoint(trigger_state),
            'trigger_args': {
                'trigger_conf_thresh': args.trigger_conf_thresh,
                'trigger_metric_ema_decay': args.trigger_metric_ema_decay,
                'enter_ema': args.enter_ema,
                'exit_ema': args.exit_ema,
                'trigger_enter_recall_thresh': args.trigger_enter_recall_thresh,
                'trigger_enter_error_thresh': args.trigger_enter_error_thresh,
                'trigger_exit_recall_thresh': args.trigger_exit_recall_thresh,
                'trigger_exit_error_thresh': args.trigger_exit_error_thresh,
                'trigger_patience_iters': args.trigger_patience_iters,
                'restore_patience_iters': args.restore_patience_iters,
                'no_prediction_restore_patience_iters': args.no_prediction_restore_patience_iters,
                'trigger_warmup_epochs': args.trigger_warmup_epochs,
                'trigger_min_evidence_updates': args.trigger_min_evidence_updates,
                'trigger_min_gt_pixels_per_iter': args.trigger_min_gt_pixels_per_iter,
                'trigger_min_selected_pixels_per_iter': args.trigger_min_selected_pixels_per_iter,
                'mastered_mask_mode': args.mastered_mask_mode,
                'mastered_mask_conf_thresh': args.mastered_mask_conf_thresh,
            },
        }
        torch.save(checkpoint, latest_path)
        model_ckpt = {
            'model': model.state_dict(),
            'model_ema': model_ema.state_dict(),
            'trigger_state': trigger_state_to_checkpoint(trigger_state),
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
            logger.info('Training time: %.2fs', end_time - start_time)
            gc.collect()
            torch.cuda.empty_cache()

    writer.close()


if __name__ == '__main__':
    # 先选择数据集，再交给完整解析器处理 --help，避免只显示第一层参数。
    data_parser = dataset_parser()
    data_parser.add_argument('--cli_dataset', type=str)
    known_args, remaining_args = data_parser.parse_known_args()
    dataset_name = known_args.cli_dataset
    if dataset_name not in DATASET_CONFIGS:
        print(f'Error: {dataset_name} not found in configs.')
        sys.exit(1)
    parser = get_parser(dataset_name)
    args = parser.parse_args(remaining_args)

    if not args.deterministic:
        cudnn.benchmark = True
        cudnn.deterministic = False
    else:
        cudnn.benchmark = False
        cudnn.deterministic = True
    seed = args.seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ['CUDA_VISIBLE_DEVICES'] = args.device.split(':')[-1]
    cfg = yaml.load(open(args.config, 'r'), Loader=yaml.Loader)

    cp_path = os.path.join(
        args.checkpoint_path,
        '{}{}'.format(
            METHOD_NAME,
            '/Ep{}bs{}_{}_seed{}_label{}/thresh{}_{}'.format(
                cfg['epochs'],
                cfg['batch_size'],
                cfg['dataset'],
                args.seed,
                args.labelnum,
                cfg['conf_thresh'],
                args.exp,
            ),
        ),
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

    include_list = ['methods', 'utils', 'configs', 'models', 'scripts']
    target_dir = cp_path + '/code'
    if os.path.exists(target_dir):
        shutil.rmtree(target_dir)
    os.makedirs(target_dir, exist_ok=True)
    for item in include_list:
        source = os.path.join('.', item)
        destination = os.path.join(target_dir, item)

        if os.path.exists(source):
            if os.path.isdir(source):
                shutil.copytree(
                    source,
                    destination,
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc'),
                )
            else:
                shutil.copy2(source, destination)
        else:
            print(f'Warning: {item} not found.')

    main(args, cfg, save_path, cp_path)
