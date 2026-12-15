import argparse
from utils.fixmatch_protocol import (DEFAULT_U_WEIGHT, next_lr, teacher_decay,
                                     reference_optimizer, protocol_record, configure_determinism)
from utils.research_cli import dataset_parser
import gc
import json
import logging
import os
import pprint
import random
import shutil
import sys
import time
from copy import deepcopy

os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import yaml
from torch import nn
from torch.optim import AdamW
from torch.utils.data import ConcatDataset, DataLoader
from torch.utils.tensorboard import SummaryWriter

from models.model import kaiming_normal_init_weight, unet_3D_wtcls
from utils.classes import CLASSES
from utils.compute import write_run_stamp
from utils.datasets import DATASET_CONFIGS
from utils.defaults import (
    DEFAULT_CHECKPOINT_PATH,
    DEFAULT_DETERMINISTIC,
    DEFAULT_DEVICE,
    DEFAULT_SEED,
)
from utils.efficient import SemiOrgan, TwoStreamBatchSampler, mix_collate_fn
from utils.transform_3d import strong_augment_3d_gpu
from utils.util import (
    AverageMeter,
    DiceLoss,
    count_params,
    init_log,
    log_best_checkpoint,
    log_epoch_header,
)
from utils.val import evaluate_3d

PARADIGMS = ('ema_teacher', 'cps', 'no_ts')

# Validation cadence (single source of truth). HD95 is expensive, so it is
# only computed on the last few validations while Dice runs on every one.
VAL_START_FRAC = 0.7
VAL_EVERY = 2
HD95_LAST_N = 3

# Iterations between loss logging / TensorBoard writes. Per-iteration .item()
# calls force CUDA syncs that starve the GPU, so losses are accumulated as
# detached tensors and synced only here.
LOG_EVERY = 100


def get_parser(datasetname, default_paradigm='ema_teacher', extra_args_fn=None):
    cfgs = DATASET_CONFIGS[datasetname]
    parser = argparse.ArgumentParser(description=f'{datasetname} ({default_paradigm})')
    parser.add_argument('--dataset', type=str, default=datasetname, choices=DATASET_CONFIGS.keys())
    parser.add_argument('--paradigm', type=str, default=default_paradigm, choices=PARADIGMS,
                        help='Semi-supervised training paradigm: ema_teacher, cps, or no_ts.')
    # 数据集专属参数
    parser.add_argument('--base_dir', type=str, default=cfgs['base_dir'])
    parser.add_argument('--labelnum', type=int, default=cfgs['labelnum'], help=cfgs['label_help'])
    parser.add_argument('--num', default=cfgs['num'], type=int, help='unlabeled data number')
    parser.add_argument('--config', type=str, default=cfgs['config'],
                        help='Path to config file. If None, auto-generated based on labelnum')
    # 通用参数
    parser.add_argument('--seed', type=int, default=DEFAULT_SEED)
    parser.add_argument('--device', type=str, default=DEFAULT_DEVICE)
    parser.add_argument('--exp', type=str, default=None, help='Experiment description')
    parser.add_argument('--checkpoint_path', type=str, default=DEFAULT_CHECKPOINT_PATH)
    parser.add_argument('--deterministic', type=str, default=DEFAULT_DETERMINISTIC)
    parser.add_argument('--compute_hd95', action=argparse.BooleanOptionalAction, default=True,
                        help='Extra validation metric: also compute/report HD95. Default on.')
    parser.add_argument('--asU', action=argparse.BooleanOptionalAction, default=False,
                        help='Treat labeled data as unlabeled: use pseudo labels instead of GT.')
    parser.add_argument('--asU_time', type=int, default=0,
                        help='Epoch at which asU takes effect (only when --asU is set).')
    parser.add_argument('--protocol', choices=('reference', 'fast'), default='fast',
                        help='reference: separate FP32 forwards and CPU augmentation. fast: optimized pipeline.')
    parser.add_argument('--loss_u_weight', type=float, default=DEFAULT_U_WEIGHT,
                        help='Weight of the unlabeled pseudo-label loss.')
    parser.add_argument('--amp', action=argparse.BooleanOptionalAction, default=True,
                        help='Enable AMP mixed precision for GPU training/validation. Default on.')
    parser.add_argument('--amp_dtype', type=str, default='auto', choices=['auto', 'bf16', 'fp16'],
                        help='AMP dtype: auto picks bf16 when supported, else fp16.')
    parser.add_argument('--gpu_aug', action=argparse.BooleanOptionalAction, default=True,
                        help='Run 3D strong augmentations batched on GPU instead of CPU workers. Default on.')
    parser.add_argument('--pseudo_eval', action=argparse.BooleanOptionalAction, default=True,
                        help='Temporarily switch student/peer models to eval() (disabling Dropout) '
                             'when generating no_grad pseudo labels in no_ts and cps. Default on.')
    parser.add_argument('--summary_file', type=str, default=None,
                        help='Optional extra path to write JSON summary metrics for aggregation.')
    if extra_args_fn is not None:
        extra_args_fn(parser)
    return parser


def _resolve_amp_config(args):
    """Resolve AMP enable flag, dtype, and GradScaler usage for the current device."""
    if not getattr(args, 'amp', True) or not torch.cuda.is_available():
        return False, torch.float32, False
    req = getattr(args, 'amp_dtype', 'auto')
    if req == 'bf16':
        amp_dtype = torch.bfloat16
    elif req == 'fp16':
        amp_dtype = torch.float16
    else:
        bf16_ok = getattr(torch.cuda, 'is_bf16_supported', lambda: False)()
        amp_dtype = torch.bfloat16 if bf16_ok else torch.float16
    use_scaler = amp_dtype == torch.float16
    return True, amp_dtype, use_scaler


def _make_grad_scaler(enabled):
    """Create a CUDA GradScaler compatible across PyTorch 2.x versions."""
    amp_mod = getattr(torch, 'amp', None)
    if amp_mod is not None and hasattr(amp_mod, 'GradScaler'):
        try:
            return amp_mod.GradScaler('cuda', enabled=enabled)
        except TypeError:
            pass
    return torch.cuda.amp.GradScaler(enabled=enabled)


def _parse_bool_flag(value):
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {'1', 'true', 'yes', 'y', 'on'}


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def _make_adamw(params, lr, weight_decay=0.001):
    try:
        return AdamW(
            params=params,
            lr=lr,
            betas=(0.9, 0.999),
            weight_decay=weight_decay,
            fused=torch.cuda.is_available(),
        )
    except (TypeError, RuntimeError):
        return AdamW(
            params=params,
            lr=lr,
            betas=(0.9, 0.999),
            weight_decay=weight_decay,
        )


def _optimizer_params(model):
    """AdamW input for `model`. Modules may list attribute names in `no_weight_decay`
    (e.g. a head's logit scale); those parameters form a second group without decay.
    Models without such a module keep the plain `model.parameters()` of one group.
    """
    no_decay = [getattr(m, name) for m in model.modules() for name in getattr(m, 'no_weight_decay', ())]
    if not no_decay:
        return model.parameters()
    no_decay_ids = {id(p) for p in no_decay}
    decay = [p for p in model.parameters() if id(p) not in no_decay_ids]
    return [{'params': decay}, {'params': no_decay, 'weight_decay': 0.0}]


def _default_model_fn(args, cfg):
    return unet_3D_wtcls(in_chns=1, class_num=cfg['nclass'])


def _is_last_n_val_epochs(epoch, total_epochs, n=HD95_LAST_N,
                          start_frac=VAL_START_FRAC, every=VAL_EVERY):
    """Whether `epoch` is one of the last `n` validation epochs."""
    start = int(total_epochs * start_frac)
    first = start + ((every - (start % every)) % every)
    if epoch < first or epoch > total_epochs or epoch % every != 0:
        return False
    last = total_epochs - ((total_epochs - first) % every)
    total = (last - first) // every + 1
    k = (epoch - first) // every + 1
    return k > total - n


def _write_summary(summary_data, cp_path, extra_path=None):
    targets = [os.path.join(cp_path, 'summary.json')]
    if extra_path:
        targets.append(extra_path)
    for path in targets:
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        tmp_path = f'{path}.tmp'
        with open(tmp_path, 'w', encoding='utf-8') as f:
            json.dump(summary_data, f, indent=2, ensure_ascii=False)
        os.replace(tmp_path, path)


def _step_ema_teacher(
    model, model_ema, optimizer, scaler, use_scaler,
    criterion_l, criterion_u, diceloss,
    img_x, mask_x, img_w, img_s, ignore_mask,
    conf_thresh, loss_u_weight, asU_active,
    amp_enabled, amp_dtype,
    model_params, ema_params, model_buffers, ema_buffers,
    iters, reference=False,
):
    n_l = img_x.shape[0]
    n_u = img_s.shape[0]
    loss_ce = torch.zeros((), device=img_x.device, dtype=torch.float32)
    loss_dice = torch.zeros((), device=img_x.device, dtype=torch.float32)

    if reference:
        # 分两次执行学生前向，保留旧版 Dropout 消耗随机数的顺序。
        if asU_active:
            with torch.no_grad():
                labeled_teacher = model_ema(img_x)
                conf_l_w = labeled_teacher.softmax(1).max(1).values
                mask_l_w = labeled_teacher.argmax(1)
        pred_l = model(img_x)
        with torch.no_grad():
            weak = model_ema(img_w)
            conf_u_w = weak.softmax(1).max(1).values
            mask_u_w = weak.argmax(1)
        pred_u_student_s = model(img_s)
    else:
        with torch.no_grad():
            with torch.amp.autocast('cuda', dtype=amp_dtype, enabled=amp_enabled):
                if asU_active:
                    preds_teacher = model_ema(torch.cat([img_x, img_w], dim=0))
                    pred_l_w, pred_u_w = preds_teacher.split([n_l, n_u], dim=0)
                else:
                    pred_u_w = model_ema(img_w)
            conf_u_w, mask_u_w = pred_u_w.float().softmax(dim=1).max(dim=1)
            if asU_active:
                conf_l_w, mask_l_w = pred_l_w.float().softmax(dim=1).max(dim=1)
                del preds_teacher, pred_l_w
            del pred_u_w

        with torch.amp.autocast('cuda', dtype=amp_dtype, enabled=amp_enabled):
            preds_student = model(torch.cat([img_x, img_s], dim=0))
        pred_l, pred_u_student_s = preds_student.float().split([n_l, n_u], dim=0)
        del preds_student

    if asU_active:
        valid_l = conf_l_w >= conf_thresh
        loss_l = criterion_u(pred_l, mask_l_w) * valid_l
        loss_l = loss_l.sum() / torch.clamp(valid_l.sum(), min=1)
    else:
        loss_dice = diceloss(pred_l, mask_x)
        loss_ce = criterion_l(pred_l, mask_x)
        loss_l = (loss_ce + loss_dice) / 2.0

    valid_u = ignore_mask != 255
    loss_u = criterion_u(pred_u_student_s, mask_u_w) * ((conf_u_w >= conf_thresh) & valid_u)
    loss_u = loss_u.sum() / torch.clamp(valid_u.sum(), min=1)

    loss = loss_l + loss_u * loss_u_weight

    optimizer.zero_grad(set_to_none=True)
    if use_scaler:
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
    else:
        loss.backward()
        optimizer.step()

    ema_ratio = teacher_decay(iters)
    with torch.no_grad():
        torch._foreach_mul_(ema_params, ema_ratio)
        torch._foreach_add_(ema_params, model_params, alpha=1 - ema_ratio)
        if ema_buffers:
            torch._foreach_mul_(ema_buffers, ema_ratio)
            torch._foreach_add_(ema_buffers, model_buffers, alpha=1 - ema_ratio)

    return torch.stack([loss, loss_l, loss_u, loss_ce, loss_dice]).detach()


def _step_no_ts(
    model, optimizer, scaler, use_scaler,
    criterion_l, criterion_u, diceloss,
    img_x, mask_x, img_w, img_s, ignore_mask,
    conf_thresh, loss_u_weight, asU_active,
    pseudo_eval, amp_enabled, amp_dtype,
):
    """Not Teacher-Student (single-model FixMatch): student itself predicts
    pseudo labels on weak views to supervise its own predictions on strong views.
    """
    n_l = img_x.shape[0]
    n_u = img_s.shape[0]
    loss_ce = torch.zeros((), device=img_x.device, dtype=torch.float32)
    loss_dice = torch.zeros((), device=img_x.device, dtype=torch.float32)

    if pseudo_eval:
        model.eval()
    with torch.no_grad():
        with torch.amp.autocast('cuda', dtype=amp_dtype, enabled=amp_enabled):
            if asU_active:
                preds_weak = model(torch.cat([img_x, img_w], dim=0))
                pred_l_w, pred_u_w = preds_weak.split([n_l, n_u], dim=0)
            else:
                pred_u_w = model(img_w)
        conf_u_w, mask_u_w = pred_u_w.float().softmax(dim=1).max(dim=1)
        if asU_active:
            conf_l_w, mask_l_w = pred_l_w.float().softmax(dim=1).max(dim=1)
            del preds_weak, pred_l_w
        del pred_u_w
    if pseudo_eval:
        model.train()

    with torch.amp.autocast('cuda', dtype=amp_dtype, enabled=amp_enabled):
        preds_student = model(torch.cat([img_x, img_s], dim=0))
    pred_l, pred_u_student_s = preds_student.float().split([n_l, n_u], dim=0)
    del preds_student

    if asU_active:
        valid_l = conf_l_w >= conf_thresh
        loss_l = criterion_u(pred_l, mask_l_w) * valid_l
        loss_l = loss_l.sum() / torch.clamp(valid_l.sum(), min=1)
    else:
        loss_dice = diceloss(pred_l, mask_x)
        loss_ce = criterion_l(pred_l, mask_x)
        loss_l = (loss_ce + loss_dice) / 2.0

    valid_u = ignore_mask != 255
    loss_u = criterion_u(pred_u_student_s, mask_u_w) * ((conf_u_w >= conf_thresh) & valid_u)
    loss_u = loss_u.sum() / torch.clamp(valid_u.sum(), min=1)

    loss = loss_l + loss_u * loss_u_weight

    optimizer.zero_grad(set_to_none=True)
    if use_scaler:
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
    else:
        loss.backward()
        optimizer.step()

    return torch.stack([loss, loss_l, loss_u, loss_ce, loss_dice]).detach()


def _step_cps(
    model_1, model_2, optimizer_1, optimizer_2, scaler_1, scaler_2, use_scaler,
    criterion_l, criterion_u, diceloss,
    img_x, mask_x, img_w, ignore_mask,
    loss_u_weight, pseudo_eval, amp_enabled, amp_dtype,
):
    """Original Cross Pseudo Supervision (CPS, no confidence thresholding).

    Two differently initialized peers exchange hard argmax pseudo labels on the
    unlabeled view ``img_w``. Backward passes are executed sequentially after
    computing both pseudo labels from the pre-step weights, which is
    mathematically identical to simultaneous updates while keeping peak GPU
    memory close to single-model training.
    """
    n_l = img_x.shape[0]
    n_u = img_w.shape[0]

    # 1. Generate hard pseudo labels from pre-step weights (no confidence threshold)
    if pseudo_eval:
        model_1.eval()
        model_2.eval()
    with torch.no_grad():
        with torch.amp.autocast('cuda', dtype=amp_dtype, enabled=amp_enabled):
            pred_u_1_ref = model_1(img_w)
            pred_u_2_ref = model_2(img_w)
        mask_u_1 = pred_u_1_ref.argmax(dim=1)
        mask_u_2 = pred_u_2_ref.argmax(dim=1)
        del pred_u_1_ref, pred_u_2_ref
    if pseudo_eval:
        model_1.train()
        model_2.train()

    valid_u = ignore_mask != 255
    valid_u_denom = torch.clamp(valid_u.sum(), min=1)

    # 2. Update model_1 (supervised on img_x + cross pseudo-supervised by model_2 on img_w)
    with torch.amp.autocast('cuda', dtype=amp_dtype, enabled=amp_enabled):
        preds_1 = model_1(torch.cat([img_x, img_w], dim=0))
    pred_l_1, pred_u_1 = preds_1.float().split([n_l, n_u], dim=0)
    del preds_1

    loss_dice_1 = diceloss(pred_l_1, mask_x)
    loss_ce_1 = criterion_l(pred_l_1, mask_x)
    loss_l_1 = (loss_ce_1 + loss_dice_1) / 2.0
    loss_u_1 = (criterion_u(pred_u_1, mask_u_2) * valid_u).sum() / valid_u_denom
    loss_1 = loss_l_1 + loss_u_1 * loss_u_weight

    optimizer_1.zero_grad(set_to_none=True)
    if use_scaler:
        scaler_1.scale(loss_1).backward()
        scaler_1.step(optimizer_1)
        scaler_1.update()
    else:
        loss_1.backward()
        optimizer_1.step()
    del pred_l_1, pred_u_1

    # 3. Update model_2 (supervised on img_x + cross pseudo-supervised by model_1 on img_w)
    with torch.amp.autocast('cuda', dtype=amp_dtype, enabled=amp_enabled):
        preds_2 = model_2(torch.cat([img_x, img_w], dim=0))
    pred_l_2, pred_u_2 = preds_2.float().split([n_l, n_u], dim=0)
    del preds_2

    loss_dice_2 = diceloss(pred_l_2, mask_x)
    loss_ce_2 = criterion_l(pred_l_2, mask_x)
    loss_l_2 = (loss_ce_2 + loss_dice_2) / 2.0
    loss_u_2 = (criterion_u(pred_u_2, mask_u_1) * valid_u).sum() / valid_u_denom
    loss_2 = loss_l_2 + loss_u_2 * loss_u_weight

    optimizer_2.zero_grad(set_to_none=True)
    if use_scaler:
        scaler_2.scale(loss_2).backward()
        scaler_2.step(optimizer_2)
        scaler_2.update()
    else:
        loss_2.backward()
        optimizer_2.step()
    del pred_l_2, pred_u_2

    return torch.stack([
        0.5 * (loss_1.detach() + loss_2.detach()),
        0.5 * (loss_l_1.detach() + loss_l_2.detach()),
        0.5 * (loss_u_1.detach() + loss_u_2.detach()),
        0.5 * (loss_ce_1.detach() + loss_ce_2.detach()),
        0.5 * (loss_dice_1.detach() + loss_dice_2.detach()),
    ])


def train_main(args, cfg, save_path, cp_path, method_name='FixMatch', ema_step_fn=None, extra_summary_fn=None,
               make_model_fn=None, epoch_metrics_fn=None):
    """`make_model_fn(args, cfg)` replaces the `unet_3D_wtcls` constructor. After every
    epoch, `epoch_metrics_fn(model, model_ema, epoch)` may return float metrics that go
    to TensorBoard (`epoch/<name>`) and the log. Both default to the FixMatch behaviour.
    """
    paradigm = args.paradigm
    reference = args.protocol == 'reference'
    if reference and (paradigm != 'ema_teacher' or ema_step_fn is not None):
        raise ValueError('reference requires the unmodified FixMatch EMA teacher')
    if reference:
        args.amp = args.gpu_aug = False
    record = protocol_record(args, cfg)
    if paradigm not in PARADIGMS:
        raise ValueError(f'Unsupported paradigm={paradigm!r}; expected one of {PARADIGMS}')

    exp_tag = args.exp if args.exp else f'{method_name}_{args.dataset}_seed{args.seed}'
    logger = init_log('global', logging.INFO, os.path.join(save_path, exp_tag))
    logger.propagate = 0
    all_args = {**cfg, **vars(args), 'method_name': method_name}
    logger.info('{}\n'.format(pprint.pformat(all_args)))
    writer = SummaryWriter(save_path)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    amp_enabled, amp_dtype, use_scaler = _resolve_amp_config(args)

    # Model 1 is always initialized with args.seed for fair comparison across paradigms.
    build_model = make_model_fn if make_model_fn is not None else _default_model_fn
    seed_everything(args.seed)
    model = build_model(args, cfg).to(device)
    model = kaiming_normal_init_weight(model).to(device)

    model_ema = None
    model_2 = None
    optimizer_2 = None
    scaler = _make_grad_scaler(use_scaler)
    scaler_2 = None

    if paradigm == 'ema_teacher':
        model_ema = deepcopy(model)
        model_ema.eval()
        for param in model_ema.parameters():
            param.requires_grad = False
    elif paradigm == 'cps':
        # Distinct initialization for peer network; reproducible from args.seed + 1.
        seed_everything(args.seed + 1)
        model_2 = build_model(args, cfg).to(device)
        model_2 = kaiming_normal_init_weight(model_2).to(device)
        optimizer_2 = _make_adamw(_optimizer_params(model_2), lr=cfg['lr'], weight_decay=0.001)
        scaler_2 = _make_grad_scaler(use_scaler)

    # Re-sync RNG across all paradigms before constructing datasets/samplers so
    # every paradigm receives identical batch order and crops.
    if not reference:
        seed_everything(args.seed)

    optimizer = (reference_optimizer if reference else _make_adamw)(_optimizer_params(model), lr=cfg['lr'])
    conf_thresh = 0.0 if paradigm == 'cps' else float(cfg['conf_thresh'])

    logger.info(
        'Runtime optimizations: paradigm=%s, amp=%s (dtype=%s, scaler=%s), '
        'gpu_aug=%s, pseudo_eval=%s, conf_thresh=%.4f, merged_student_fwd=%s',
        paradigm, amp_enabled, amp_dtype, use_scaler,
        bool(args.gpu_aug) and paradigm != 'cps',
        bool(args.pseudo_eval),
        conf_thresh, not reference,
    )

    criterion_l = nn.CrossEntropyLoss(ignore_index=255).to(device)
    criterion_u = nn.CrossEntropyLoss(reduction='none').to(device)
    diceloss = DiceLoss(cfg['nclass']).to(device)
    num_gpus = torch.cuda.device_count()
    logger.info('use {} gpus!'.format(num_gpus))

    # 1. Datasets: CPS only needs img_w (no strong aug); FixMatch/NoTS use GPU strong aug.
    use_dict_unlabeled = bool(args.gpu_aug) or paradigm == 'cps'
    trainset_u = SemiOrgan(
        'train_u',
        args,
        cfg['crop_size'],
        return_cutmix_box=reference,  # 旧版虽不用 CutMix，但生成框会推进随机流。
        vectorized_augmentations=not reference,
        gpu_augmentations=use_dict_unlabeled,
    )
    trainset_l = SemiOrgan('train_l', args, cfg['crop_size'])
    valset = SemiOrgan('val', args, cfg['crop_size'])
    valloader = DataLoader(
        valset,
        batch_size=1,
        pin_memory=torch.cuda.is_available(),
        num_workers=6,
        persistent_workers=True,
        drop_last=False,
    )

    # 2. Batch size & TwoStream sampler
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
        secondary_batch_size=labeled_bs,
    )
    trainloader = DataLoader(
        train_dataset,
        batch_sampler=batch_sampler,
        num_workers=6,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=True,
        collate_fn=mix_collate_fn,
    )

    total_iters = len(trainloader) * cfg['epochs']
    logger.info('Total iters: %d', total_iters)
    total_params_m = round(count_params(model), 3)
    logger.info('Total params (per model): %.3fM', total_params_m)

    pre_best_dice = 0.0
    pre_best_dice_ema = 0.0
    best_epoch = 0
    best_epoch_ema = 0
    last_mhd95 = None
    last_mhd95_ema = None
    peak_gpu_mem_max_gb = 0.0
    epoch = -1
    iter_num = 0

    latest_ckpt_path = os.path.join(cp_path, 'latest.pth')
    if os.path.exists(latest_ckpt_path):
        checkpoint = torch.load(latest_ckpt_path, weights_only=False)
        saved = checkpoint.get('training_protocol')
        if (saved is not None and saved != record) or (saved is None and reference):
            raise ValueError('Training protocol mismatch or unverified legacy checkpoint. Use a new --exp.')
        model.load_state_dict(checkpoint['model'])
        if paradigm == 'ema_teacher' and 'model_ema' in checkpoint:
            model_ema.load_state_dict(checkpoint['model_ema'])
        if paradigm == 'cps' and 'model_2' in checkpoint:
            model_2.load_state_dict(checkpoint['model_2'])
        try:
            optimizer.load_state_dict(checkpoint['optimizer'])
            if paradigm == 'cps' and 'optimizer_2' in checkpoint:
                optimizer_2.load_state_dict(checkpoint['optimizer_2'])
        except ValueError:
            logger.info('Skip loading optimizer state because parameter groups changed.')
        epoch = checkpoint['epoch']
        pre_best_dice = checkpoint.get('previous_best', 0.0)
        pre_best_dice_ema = checkpoint.get('previous_best_ema', 0.0)
        best_epoch = checkpoint.get('best_epoch', 0)
        best_epoch_ema = checkpoint.get('best_epoch_ema', 0)
        iter_num = checkpoint.get('iter_num', 0)
        start_time = checkpoint.get('start_time', time.time())
        if use_scaler and 'scaler' in checkpoint:
            scaler.load_state_dict(checkpoint['scaler'])
        if paradigm == 'cps' and use_scaler and 'scaler_2' in checkpoint:
            scaler_2.load_state_dict(checkpoint['scaler_2'])
        if paradigm != 'cps' and 'conf_thresh' in checkpoint:
            conf_thresh = float(torch.as_tensor(checkpoint['conf_thresh']).mean().item())
        logger.info('************ Load from checkpoint at epoch %i\n' % epoch)
    else:
        start_time = time.time()

    # Dataset-specific validation schedule
    is_synapse = cfg['dataset'] == 'synapse'
    val_start_frac = 0.5 if is_synapse else VAL_START_FRAC
    val_every = 2 if is_synapse else 1

    model_params = list(model.parameters())
    ema_params = list(model_ema.parameters()) if model_ema is not None else []
    model_buffers = list(model.buffers())
    ema_buffers = list(model_ema.buffers()) if model_ema is not None else []

    run_sum = None
    n_since_log = 0
    last_throughput = 0.0

    for epoch in range(epoch + 1, cfg['epochs']):
        epoch_start_time = time.time()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        all_epoch = cfg['epochs']

        header_metrics = [{'name': 'mDice model', 'value': pre_best_dice, 'epoch': best_epoch}]
        if paradigm == 'ema_teacher':
            header_metrics.append({'name': 'ema', 'value': pre_best_dice_ema, 'epoch': best_epoch_ema})
        log_epoch_header(logger, epoch, all_epoch, best_metrics=header_metrics)

        total_loss = AverageMeter()
        is_best = False
        model.train()
        if model_2 is not None:
            model_2.train()
        logger.info(f'paradigm={paradigm}, conf_thresh={conf_thresh:.4f}')

        asU_active = args.asU and epoch >= args.asU_time

        for i, (labeled_data, unlabeled_data) in enumerate(trainloader):
            img_x, mask_x = labeled_data
            img_x = img_x.to(device, non_blocking=True)
            mask_x = mask_x.to(device, non_blocking=True)

            if isinstance(unlabeled_data, dict):
                img_w = unlabeled_data['img_w'].to(device, non_blocking=True)
                ignore_mask = unlabeled_data['ignore_mask'].to(device, non_blocking=True)
                img_s = None if paradigm == 'cps' else strong_augment_3d_gpu(img_w)
            else:
                img_w, img_s, ignore_mask = unlabeled_data[:3]
                img_w = img_w.to(device, non_blocking=True)
                ignore_mask = ignore_mask.to(device, non_blocking=True)
                img_s = None if paradigm == 'cps' else img_s.to(device, non_blocking=True)

            iters = epoch * len(trainloader) + i

            if paradigm == 'ema_teacher':
                _ema_fn = ema_step_fn if ema_step_fn is not None else _step_ema_teacher
                losses = _ema_fn(
                    model, model_ema, optimizer, scaler, use_scaler,
                    criterion_l, criterion_u, diceloss,
                    img_x, mask_x, img_w, img_s, ignore_mask,
                    conf_thresh, args.loss_u_weight, asU_active,
                    amp_enabled, amp_dtype,
                    model_params, ema_params, model_buffers, ema_buffers,
                    iters,
                    **({'reference': True} if reference else {}),
                )
            elif paradigm == 'no_ts':
                losses = _step_no_ts(
                    model, optimizer, scaler, use_scaler,
                    criterion_l, criterion_u, diceloss,
                    img_x, mask_x, img_w, img_s, ignore_mask,
                    conf_thresh, args.loss_u_weight, asU_active,
                    bool(args.pseudo_eval), amp_enabled, amp_dtype,
                )
            else:  # cps
                losses = _step_cps(
                    model, model_2, optimizer, optimizer_2, scaler, scaler_2, use_scaler,
                    criterion_l, criterion_u, diceloss,
                    img_x, mask_x, img_w, ignore_mask,
                    args.loss_u_weight, bool(args.pseudo_eval), amp_enabled, amp_dtype,
                )

            iter_num += 1
            lr = next_lr(cfg['lr'], iters, total_iters)
            for group in optimizer.param_groups:
                group['lr'] = lr
            if optimizer_2 is not None:
                for group in optimizer_2.param_groups:
                    group['lr'] = lr

            run_sum = losses if run_sum is None else run_sum + losses
            n_since_log += 1

            if iter_num % LOG_EVERY == 0 or i == len(trainloader) - 1:
                avg_loss, avg_sup, avg_u, avg_ce, avg_dice = (run_sum / n_since_log).tolist()
                total_loss.update(avg_loss)
                writer.add_scalar('train/loss_all', avg_loss, iters)
                writer.add_scalar('train/lr', lr, iters)
                writer.add_scalar('train/loss_ce', avg_ce, iters)
                writer.add_scalar('train/loss_dice', avg_dice, iters)
                writer.add_scalar('train/loss_l', avg_sup, iters)
                writer.add_scalar('train/loss_u', avg_u, iters)
                logger.info(
                    f'Iters: {iter_num}/{total_iters}, loss: {avg_loss:.3f}'
                    f', l_sup: {avg_sup:.3f}, l_u: {avg_u:.3f}'
                    f', l_ce: {avg_ce:.3f}, l_dice: {avg_dice:.3f}'
                )
                run_sum = None
                n_since_log = 0

        # Validation Loop
        mDice = None
        mDice_ema = None
        if epoch >= int(cfg['epochs'] * val_start_frac) and epoch % val_every == 0:
            run_hd95 = bool(args.compute_hd95) and _is_last_n_val_epochs(
                epoch, cfg['epochs'], start_frac=val_start_frac, every=val_every
            )
            model.eval()
            val_out = evaluate_3d(
                valloader, model, cfg, ifdist=False, val_mode='model',
                compute_hd95=run_hd95,
                spacing=cfg.get('spacing', None),
                amp_enabled=amp_enabled,
                amp_dtype=amp_dtype,
            )
            mDice, dice_class = val_out[0], val_out[1]
            hd95_class = val_out[2] if run_hd95 else None
            mHD95 = val_out[3] if run_hd95 else None
            model.train()

            if paradigm == 'ema_teacher':
                val_out_ema = evaluate_3d(
                    valloader, model_ema, cfg, ifdist=False, val_mode='ema',
                    compute_hd95=run_hd95,
                    spacing=cfg.get('spacing', None),
                    amp_enabled=amp_enabled,
                    amp_dtype=amp_dtype,
                )
                mDice_ema, dice_class_ema = val_out_ema[0], val_out_ema[1]
                hd95_class_ema = val_out_ema[2] if run_hd95 else None
                mHD95_ema = val_out_ema[3] if run_hd95 else None

                for cls_idx, dice in enumerate(dice_class):
                    class_name = CLASSES[cfg['dataset']][cls_idx]
                    logger.info(
                        '*** Evaluation: Class [{:} {:}] Dice model: {:.3f}, ema: {:.3f}'.format(
                            cls_idx + 1, class_name, dice, dice_class_ema[cls_idx]
                        )
                    )
                    writer.add_scalar('eval/%smodel_DICE' % class_name, dice, epoch)
                    writer.add_scalar('eval/%smodel_ema_DICE' % class_name, dice_class_ema[cls_idx], epoch)
                    if run_hd95:
                        logger.info(
                            '*** Evaluation: Class [{:} {:}] HD95 model: {:.3f}, ema: {:.3f}'.format(
                                cls_idx + 1, class_name,
                                hd95_class[cls_idx].item(), hd95_class_ema[cls_idx].item(),
                            )
                        )
                        writer.add_scalar('eval/%smodel_HD95' % class_name, hd95_class[cls_idx].item(), epoch)
                        writer.add_scalar('eval/%smodel_ema_HD95' % class_name, hd95_class_ema[cls_idx].item(), epoch)

                logger.info('*** Evaluation:  MeanDice model: {:.3f}, ema: {:.3f}'.format(mDice, mDice_ema))
                writer.add_scalar('eval/mDice', mDice.item(), epoch)
                writer.add_scalar('eval/mDICE_ema', mDice_ema.item(), epoch)
                if run_hd95:
                    last_mhd95 = float(mHD95.item())
                    last_mhd95_ema = float(mHD95_ema.item())
                    logger.info('*** Evaluation:  MeanHD95 model: {:.3f}, ema: {:.3f}'.format(last_mhd95, last_mhd95_ema))
                    writer.add_scalar('eval/mHD95', last_mhd95, epoch)
                    writer.add_scalar('eval/mHD95_ema', last_mhd95_ema, epoch)

                is_best = (mDice.item() >= pre_best_dice) or (mDice_ema.item() >= pre_best_dice_ema)
                pre_best_dice = max(mDice.item(), pre_best_dice)
                pre_best_dice_ema = max(mDice_ema.item(), pre_best_dice_ema)
                if mDice.item() == pre_best_dice:
                    best_epoch = epoch
                if mDice_ema.item() == pre_best_dice_ema:
                    best_epoch_ema = epoch
            else:
                # Both no_ts and CPS (single-model evaluation) evaluate only `model`.
                for cls_idx, dice in enumerate(dice_class):
                    class_name = CLASSES[cfg['dataset']][cls_idx]
                    logger.info(
                        '*** Evaluation: Class [{:} {:}] Dice model: {:.3f}'.format(
                            cls_idx + 1, class_name, dice
                        )
                    )
                    writer.add_scalar('eval/%smodel_DICE' % class_name, dice, epoch)
                    if run_hd95:
                        logger.info(
                            '*** Evaluation: Class [{:} {:}] HD95 model: {:.3f}'.format(
                                cls_idx + 1, class_name, hd95_class[cls_idx].item()
                            )
                        )
                        writer.add_scalar('eval/%smodel_HD95' % class_name, hd95_class[cls_idx].item(), epoch)

                logger.info('*** Evaluation:  MeanDice model: {:.3f}'.format(mDice))
                writer.add_scalar('eval/mDice', mDice.item(), epoch)
                if run_hd95:
                    last_mhd95 = float(mHD95.item())
                    logger.info('*** Evaluation:  MeanHD95 model: {:.3f}'.format(last_mhd95))
                    writer.add_scalar('eval/mHD95', last_mhd95, epoch)

                is_best = mDice.item() >= pre_best_dice
                pre_best_dice = max(mDice.item(), pre_best_dice)
                if mDice.item() == pre_best_dice:
                    best_epoch = epoch

        epoch_time_sec = time.time() - epoch_start_time
        epoch_samples = len(trainloader) * total_batch_size
        throughput = epoch_samples / max(epoch_time_sec, 1e-6)
        last_throughput = throughput
        peak_gpu_mem_gb = 0.0
        if torch.cuda.is_available():
            peak_gpu_mem_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
            peak_gpu_mem_max_gb = max(peak_gpu_mem_max_gb, peak_gpu_mem_gb)
        logger.info(
            'Epoch summary: time=%.2fs, throughput=%.2f samples/s, peak_gpu_mem=%.2f GB',
            epoch_time_sec, throughput, peak_gpu_mem_gb,
        )
        if epoch_metrics_fn is not None:
            epoch_metrics = epoch_metrics_fn(model, model_ema, epoch)
            for name, value in epoch_metrics.items():
                writer.add_scalar(f'epoch/{name}', value, epoch)
            logger.info('*** Epoch metrics: %s', ', '.join(f'{k}={v:.4f}' for k, v in epoch_metrics.items()))

        checkpoint = {
            'paradigm': paradigm,
            'training_protocol': record,
            'model': model.state_dict(),
            'conf_thresh': conf_thresh,
            'loss_u_weight': float(args.loss_u_weight),
            'optimizer': optimizer.state_dict(),
            'epoch': epoch,
            'previous_best': pre_best_dice,
            'best_epoch': best_epoch,
            'iter_num': iter_num,
            'start_time': start_time,
        }
        if paradigm == 'ema_teacher':
            checkpoint['model_ema'] = model_ema.state_dict()
            checkpoint['previous_best_ema'] = pre_best_dice_ema
            checkpoint['best_epoch_ema'] = best_epoch_ema
        elif paradigm == 'cps':
            checkpoint['model_2'] = model_2.state_dict()
            checkpoint['optimizer_2'] = optimizer_2.state_dict()
        if use_scaler:
            checkpoint['scaler'] = scaler.state_dict()
            if scaler_2 is not None:
                checkpoint['scaler_2'] = scaler_2.state_dict()
        if extra_summary_fn is not None:
            checkpoint.update(extra_summary_fn(args))
        torch.save(checkpoint, latest_ckpt_path)

        if is_best:
            if paradigm == 'ema_teacher':
                log_best_checkpoint(
                    logger,
                    [
                        {'name': 'MeanDice model', 'value': mDice, 'fmt': '.3f'},
                        {'name': 'ema', 'value': mDice_ema, 'fmt': '.3f'},
                    ],
                )
                model_ckpt = {'model': model.state_dict(), 'model_ema': model_ema.state_dict()}
                torch.save(model_ckpt, os.path.join(cp_path, f'ep{epoch}_m{mDice:.3f}_ema{mDice_ema:.3f}.pth'))
            else:
                log_best_checkpoint(
                    logger,
                    [{'name': 'MeanDice model', 'value': mDice, 'fmt': '.3f'}],
                )
                model_ckpt = {'model': model.state_dict()}
                if paradigm == 'cps':
                    model_ckpt['model_2'] = model_2.state_dict()
                torch.save(model_ckpt, os.path.join(cp_path, f'ep{epoch}_m{mDice:.3f}.pth'))

        summary = {
            'method': method_name,
            'paradigm': paradigm,
            'training_protocol': record,
            'dataset': args.dataset,
            'cfg_dataset': cfg['dataset'],
            'seed': args.seed,
            'exp': exp_tag,
            'cp_path': cp_path,
            'epochs_completed': epoch + 1,
            'total_epochs': cfg['epochs'],
            'conf_thresh': conf_thresh,
            'loss_u_weight': float(args.loss_u_weight),
            'best_mdice_model': round(float(pre_best_dice), 6),
            'best_epoch_model': int(best_epoch),
            'best_mdice_ema': round(float(pre_best_dice_ema), 6) if paradigm == 'ema_teacher' else None,
            'best_epoch_ema': int(best_epoch_ema) if paradigm == 'ema_teacher' else None,
            'best_mdice_primary': round(
                float(max(pre_best_dice, pre_best_dice_ema) if paradigm == 'ema_teacher' else pre_best_dice),
                6,
            ),
            'last_mhd95_model': round(last_mhd95, 6) if last_mhd95 is not None else None,
            'last_mhd95_ema': round(last_mhd95_ema, 6) if (paradigm == 'ema_teacher' and last_mhd95_ema is not None) else None,
            'peak_gpu_mem_gb': round(float(peak_gpu_mem_max_gb), 3),
            'last_epoch_throughput_samples_per_sec': round(float(last_throughput), 3),
            'total_train_time_sec': round(float(time.time() - start_time), 2),
        }
        if extra_summary_fn is not None:
            summary.update(extra_summary_fn(args))
        _write_summary(summary, cp_path, extra_path=args.summary_file)

        if epoch >= (cfg['epochs'] - 1):
            end_time = time.time()
            logger.info('Training time: {:.2f}s'.format((end_time - start_time)))
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    writer.close()


def run_cli(method_file, default_paradigm='ema_teacher', extra_args_fn=None, make_ema_step_fn=None, extra_summary_fn=None, default_exp_fn=None,
            make_model_fn=None, make_epoch_metrics_fn=None, config_fn=None):
    """`make_model_fn(args, cfg)` builds the network; `make_epoch_metrics_fn(args)` builds
    the per-epoch metrics hook (see `train_main`). `config_fn(args, cfg)` runs right after
    the YAML is loaded and before the run directory is named, so an entry can override
    config values from the command line (the directory and the protocol record follow cfg)."""
    project_root = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(method_file)), '..'))
    method_name = os.path.splitext(os.path.basename(method_file))[0]

    data_parser = dataset_parser()
    data_parser.add_argument('--cli_dataset', type=str)
    known_args, remaining_args = data_parser.parse_known_args()
    dataset_name = known_args.cli_dataset
    if dataset_name not in DATASET_CONFIGS:
        print(f'Error: {dataset_name} not found in configs.')
        sys.exit(1)

    parser = get_parser(dataset_name, default_paradigm=default_paradigm, extra_args_fn=extra_args_fn)
    args = parser.parse_args(remaining_args)
    if not args.exp and default_exp_fn is not None:
        args.exp = default_exp_fn(args, method_name)

    args.deterministic = configure_determinism(args.deterministic)
    if not os.environ.get('CUDA_VISIBLE_DEVICES') and args.device and str(args.device).startswith('cuda:'):
        os.environ['CUDA_VISIBLE_DEVICES'] = str(args.device).split(':')[-1]

    seed_everything(args.seed)
    with open(args.config, 'r') as f:
        cfg = yaml.load(f, Loader=yaml.Loader)
    if config_fn is not None:
        config_fn(args, cfg)

    thresh_tag = 0.0 if args.paradigm == 'cps' else cfg['conf_thresh']
    cp_path = os.path.join(
        args.checkpoint_path,
        '{}{}'.format(
            method_name,
            '/Ep{}bs{}_{}_seed{}_label{}/thresh{}_{}'.format(
                cfg['epochs'], cfg['batch_size'], cfg['dataset'],
                args.seed, args.labelnum, thresh_tag, args.exp,
            ),
        ),
    )
    os.makedirs(cp_path, exist_ok=True)
    save_path = os.path.join(cp_path, 'log')
    os.makedirs(save_path, exist_ok=True)

    run_stamp_path, run_stamp_text = write_run_stamp(
        checkpoint_root=args.checkpoint_path,
        method_name=method_name,
        experiment=args.exp,
        dataset=cfg['dataset'],
        seed=args.seed,
        device=args.device,
        cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES', 'unset'),
        config_path=args.config,
        cp_path=cp_path,
        method_file=os.path.abspath(method_file),
        project_root=project_root,
    )
    print(run_stamp_text)
    print(f'Run stamp saved to: {run_stamp_path}')

    include_list = ['semi', 'methods', 'utils', 'configs', 'models', 'scripts']
    target_dir = os.path.join(cp_path, 'code')
    if os.path.exists(target_dir):
        shutil.rmtree(target_dir)
    os.makedirs(target_dir, exist_ok=True)
    for item in include_list:
        s = os.path.join(project_root, item)
        d = os.path.join(target_dir, item)
        if os.path.exists(s):
            if os.path.isdir(s):
                shutil.copytree(s, d, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
            else:
                shutil.copy2(s, d)

    ema_step_fn = make_ema_step_fn(args) if make_ema_step_fn is not None else None
    epoch_metrics_fn = make_epoch_metrics_fn(args) if make_epoch_metrics_fn is not None else None
    train_main(args, cfg, save_path, cp_path, method_name=method_name, ema_step_fn=ema_step_fn, extra_summary_fn=extra_summary_fn,
               make_model_fn=make_model_fn, epoch_metrics_fn=epoch_metrics_fn)
