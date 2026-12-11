# FixMatch
import yaml, time, shutil, os, random, logging, pprint, torch, sys, argparse, gc
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
import numpy as np
from copy import deepcopy
from torch.optim import AdamW
import torch.backends.cudnn as cudnn
from torch import nn
from torch.utils.data import DataLoader, ConcatDataset
from torch.utils.tensorboard import SummaryWriter

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(project_root)
from utils.defaults import (
    DEFAULT_CHECKPOINT_PATH,
    DEFAULT_DETERMINISTIC,
    DEFAULT_DEVICE,
    DEFAULT_SEED,
)
METHOD_NAME = os.path.splitext(os.path.basename(__file__))[0]
from utils.efficient import SemiOrgan, TwoStreamBatchSampler, mix_collate_fn
from utils.transform_3d import strong_augment_3d_gpu
from models.model import unet_3D_wtcls, kaiming_normal_init_weight
from utils.classes import CLASSES
# from utils.compute import (
#     build_crf_summary,
#     mark_crf_resume,
#     update_crf_epoch_metrics,
#     write_crf_form_prefill,
#     write_paper_compute_appendix,
#     write_run_stamp,
#     write_crf_summary,
# )
from utils.compute import write_run_stamp
from utils.datasets import DATASET_CONFIGS
from utils.util import count_params, init_log, AverageMeter, DiceLoss, should_validate_epoch, log_epoch_header, log_best_checkpoint
from utils.val import evaluate_3d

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
    parser.add_argument('--checkpoint_path', type=str, default=DEFAULT_CHECKPOINT_PATH)
    parser.add_argument('--deterministic', type=str, default=DEFAULT_DETERMINISTIC)
    parser.add_argument('--compute_hd95', action=argparse.BooleanOptionalAction, default=True,
                        help='Extra validation metric: also compute/report HD95. Default on.')
    parser.add_argument('--asU', action=argparse.BooleanOptionalAction, default=False,
                        help='Treat labeled data as unlabeled: use teacher pseudo labels instead of GT.')
    parser.add_argument('--asU_time', type=int, default=0,
                        help='Epoch at which asU takes effect (only when --asU is set).')
    parser.add_argument('--loss_u_weight', type=float, default=0.1,
                        help='Weight of the unlabeled pseudo-label loss (was hardcoded 0.1).')
    parser.add_argument('--amp', action=argparse.BooleanOptionalAction, default=True,
                        help='Enable AMP mixed precision for GPU training/validation. Default on.')
    parser.add_argument('--amp_dtype', type=str, default='auto', choices=['auto', 'bf16', 'fp16'],
                        help='AMP dtype: auto picks bf16 when supported, else fp16.')
    parser.add_argument('--gpu_aug', action=argparse.BooleanOptionalAction, default=True,
                        help='Run 3D strong augmentations batched on GPU instead of CPU workers. Default on.')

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
    writer = SummaryWriter(save_path)

    model = unet_3D_wtcls(in_chns=1, class_num=cfg['nclass']).cuda()
    model = kaiming_normal_init_weight(model).cuda()
    conf_thresh = float(cfg['conf_thresh'])
    
    model_ema = deepcopy(model)
    model_ema.eval()
    for param in model_ema.parameters():
        param.requires_grad = False
        
    amp_enabled, amp_dtype, use_scaler = _resolve_amp_config(args)
    scaler = _make_grad_scaler(use_scaler)
    logger.info(
        'Runtime optimizations: amp=%s (dtype=%s, scaler=%s), gpu_aug=%s, merged_student_fwd=True',
        amp_enabled, amp_dtype, use_scaler, bool(args.gpu_aug),
    )

    try:
        optimizer = AdamW(
            params=model.parameters(),
            lr=cfg['lr'], betas=(0.9, 0.999), weight_decay=0.001,
            fused=torch.cuda.is_available(),
        )
    except (TypeError, RuntimeError):
        optimizer = AdamW(
            params=model.parameters(),
            lr=cfg['lr'], betas=(0.9, 0.999), weight_decay=0.001,
        )

    criterion_l = nn.CrossEntropyLoss(ignore_index=255).cuda()
    criterion_u = nn.CrossEntropyLoss(reduction='none').cuda()
    diceloss = DiceLoss(cfg['nclass']).cuda()
    num_gpus = torch.cuda.device_count()
    logger.info('use {} gpus!'.format(num_gpus))

    # 1. 创建 Dataset 实例
    trainset_u = SemiOrgan(
        'train_u',
        args,
        cfg['crop_size'],
        return_cutmix_box=False,
        vectorized_augmentations=True,
        gpu_augmentations=bool(args.gpu_aug),
    )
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
        pin_memory=True,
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
    # crf_dir = os.path.join(cp_path, 'CRF')
    # os.makedirs(crf_dir, exist_ok=True)
    # crf_path = os.path.join(crf_dir, f'{METHOD_NAME}_crf_summary.json')
    # crf_form_prefill_path = os.path.join(crf_dir, f'{METHOD_NAME}_crf_form_prefill.md')
    # paper_compute_appendix_path = os.path.join(crf_dir, f'{METHOD_NAME}_paper_compute_appendix.md')
    # crf_summary = build_crf_summary(
    #     task=METHOD_NAME,
    #     dataset=cfg['dataset'],
    #     experiment=args.exp,
    #     epochs=cfg['epochs'],
    #     labeled_batch_size=labeled_bs,
    #     unlabeled_batch_size=unlabeled_bs,
    #     total_batch_size=total_batch_size,
    #     train_iterations_per_epoch=len(trainloader),
    #     total_iterations=total_iters,
    #     input_crop_size=cfg['crop_size'],
    #     confidence_threshold=conf_thresh,
    #     params_million=total_params_m,
    #     torch_module=torch,
    # )
    logger.info('Total params: %.3fM', total_params_m)
    # logger.info('CRF summary will be saved to %s', crf_path)
    # write_crf_summary(crf_path, crf_summary)
    # write_crf_form_prefill(crf_form_prefill_path, crf_summary)
    # write_paper_compute_appendix(paper_compute_appendix_path, crf_summary)
    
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
        if use_scaler and 'scaler' in checkpoint:
            scaler.load_state_dict(checkpoint['scaler'])
        if 'conf_thresh' in checkpoint:
            conf_thresh = float(torch.as_tensor(checkpoint['conf_thresh']).mean().item())
            # mark_crf_resume(crf_summary, confidence_threshold=conf_thresh)
        # else:
        #     mark_crf_resume(crf_summary)
        # write_crf_summary(crf_path, crf_summary)
        # write_crf_form_prefill(crf_form_prefill_path, crf_summary)
        # write_paper_compute_appendix(paper_compute_appendix_path, crf_summary)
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

    for epoch in range(epoch + 1, cfg['epochs']):
        epoch_start_time = time.time()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        all_epoch = cfg['epochs']
        log_epoch_header(
            logger,
            epoch,
            all_epoch,
            best_metrics=[
                {'name': 'mDice model', 'value': pre_best_dice, 'epoch': best_epoch},
                {'name': 'ema', 'value': pre_best_dice_ema, 'epoch': best_epoch_ema},
            ],
        )
        total_loss  = AverageMeter()
        is_best = False
        model.train()
        logger.info(f'conf_thresh={conf_thresh:.4f}')
        
        asU_active = args.asU and epoch >= args.asU_time

        for i, (labeled_data, unlabeled_data) in enumerate(trainloader):
            img_x, mask_x = labeled_data
            img_x = img_x.cuda(non_blocking=True)
            mask_x = mask_x.cuda(non_blocking=True)
            if isinstance(unlabeled_data, dict):
                img_w = unlabeled_data['img_w'].cuda(non_blocking=True)
                ignore_mask = unlabeled_data['ignore_mask'].cuda(non_blocking=True)
                img_s = strong_augment_3d_gpu(img_w)
            else:
                img_w, img_s, ignore_mask = unlabeled_data[:3]
                img_w = img_w.cuda(non_blocking=True)
                img_s = img_s.cuda(non_blocking=True)
                ignore_mask = ignore_mask.cuda(non_blocking=True)
            iters = epoch * len(trainloader) + i
            n_l = img_x.shape[0]
            n_u = img_s.shape[0]

            loss_ce = torch.zeros((), device=img_x.device, dtype=torch.float32)
            loss_dice = torch.zeros((), device=img_x.device, dtype=torch.float32)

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

            # Merged student forward: unet_3D_wtcls uses InstanceNorm3d (sample-independent),
            # so batching labeled + strong-unlabeled together is mathematically equivalent
            # while halving kernel launches and improving GPU utilization.
            with torch.amp.autocast('cuda', dtype=amp_dtype, enabled=amp_enabled):
                preds_student = model(torch.cat([img_x, img_s], dim=0))
            pred_l, pred_u_student_s = preds_student.float().split([n_l, n_u], dim=0)
            del preds_student

            if asU_active:
                # treat labeled data as unlabeled: teacher pseudo label -> student
                valid_l = conf_l_w >= conf_thresh
                loss_l = criterion_u(pred_l, mask_l_w) * valid_l
                loss_l = loss_l.sum() / torch.clamp(valid_l.sum(), min=1)
            else:
                # standard supervised loss on labeled data
                loss_dice = diceloss(pred_l, mask_x)
                loss_ce = criterion_l(pred_l, mask_x)
                loss_l = (loss_ce + loss_dice) / 2.0

            valid_u = ignore_mask != 255
            loss_u = criterion_u(pred_u_student_s, mask_u_w) * ((conf_u_w >= conf_thresh) & valid_u)
            loss_u = loss_u.sum() / torch.clamp(valid_u.sum(), min=1)

            loss = loss_l + loss_u * args.loss_u_weight

            iter_num = iter_num + 1
            optimizer.zero_grad(set_to_none=True)
            if use_scaler:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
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

            losses = torch.stack([loss, loss_l, loss_u, loss_ce, loss_dice]).detach()
            run_sum = losses if run_sum is None else run_sum + losses
            n_since_log += 1

            if iter_num % LOG_EVERY == 0 or i == len(trainloader) - 1:
                avg_loss, avg_sup, avg_u, avg_ce, avg_dice = \
                    (run_sum / n_since_log).tolist()
                total_loss.update(avg_loss)
                writer.add_scalar('train/loss_all', avg_loss, iters)
                writer.add_scalar('train/lr', lr, iters)
                writer.add_scalar('train/loss_ce', avg_ce, iters)
                writer.add_scalar('train/loss_dice', avg_dice, iters)
                writer.add_scalar('train/loss_l', avg_sup, iters)
                writer.add_scalar('train/loss_u', avg_u, iters)
                logger.info(f'Iters: {iter_num}/{total_iters}, loss: {avg_loss:.3f}'
                            f', l_sup: {avg_sup:.3f}, l_u: {avg_u:.3f}'
                            f', l_ce: {avg_ce:.3f}, l_dice: {avg_dice:.3f}')
                run_sum = None
                n_since_log = 0

        # Validation Loop (Dice on every validation epoch)
        if epoch >= int(cfg['epochs'] * val_start_frac) and epoch % val_every == 0:
            # HD95 only on the last few validations to save compute.
            run_hd95 = bool(args.compute_hd95) and _is_last_n_val_epochs(
                epoch, cfg['epochs'], start_frac=val_start_frac, every=val_every)
            model.eval()
            val_out = evaluate_3d(valloader, model, cfg, ifdist=False, val_mode='model',
                                  compute_hd95=run_hd95,
                                  spacing=cfg.get('spacing', None),
                                  amp_enabled=amp_enabled,
                                  amp_dtype=amp_dtype)
            mDice, dice_class = val_out[0], val_out[1]
            hd95_class = val_out[2] if run_hd95 else None
            mHD95 = val_out[3] if run_hd95 else None
            model.train()
            val_out_ema = evaluate_3d(valloader, model_ema, cfg, ifdist=False, val_mode='ema',
                                      compute_hd95=run_hd95,
                                      spacing=cfg.get('spacing', None),
                                      amp_enabled=amp_enabled,
                                      amp_dtype=amp_dtype)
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
        # update_crf_epoch_metrics(
        #     crf_summary,
        #     completed_epochs=epoch + 1,
        #     total_train_time_sec=time.time() - start_time,
        #     epoch_time_sec=epoch_time_sec,
        #     throughput_samples_per_sec=throughput,
        #     peak_gpu_mem_gb=peak_gpu_mem_gb,
        #     best_mdice=pre_best_dice,
        #     best_mdice_ema=pre_best_dice_ema,
        #     best_epoch=best_epoch,
        #     best_epoch_ema=best_epoch_ema,
        # )
        # write_crf_summary(crf_path, crf_summary)
        # write_crf_form_prefill(crf_form_prefill_path, crf_summary)
        # write_paper_compute_appendix(paper_compute_appendix_path, crf_summary)
        logger.info(
            'Epoch summary: time=%.2fs, throughput=%.2f samples/s, peak_gpu_mem=%.2f GB',
            epoch_time_sec, throughput, peak_gpu_mem_gb
        )

        checkpoint = {
            'model': model.state_dict(),  'model_ema': model_ema.state_dict(),
            'conf_thresh': conf_thresh,
            'optimizer': optimizer.state_dict(), 'epoch': epoch,
            'previous_best': pre_best_dice,'previous_best_ema': pre_best_dice_ema,
            'best_epoch': best_epoch, 'best_epoch_ema': best_epoch_ema,
            'iter_num': iter_num, 'start_time': start_time}
        if use_scaler:
            checkpoint['scaler'] = scaler.state_dict()
        torch.save(checkpoint, os.path.join(cp_path, 'latest.pth'))
        model_ckpt = {'model': model.state_dict(), 'model_ema': model_ema.state_dict()}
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
    data_parser = argparse.ArgumentParser(description='datasets')
    data_parser.add_argument('--cli_dataset', type=str)
    known_args, remaining_args = data_parser.parse_known_args()
    dataset_name = known_args.cli_dataset
    if dataset_name not in DATASET_CONFIGS:
        print(f"Error: {dataset_name} not found in configs.")
        sys.exit(1)
    parser = get_parser(dataset_name)
    args = parser.parse_args(remaining_args)

    if not _parse_bool_flag(args.deterministic):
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
    
    cp_path = os.path.join(
        args.checkpoint_path,
        '{}{}'.format(
            METHOD_NAME,
            '/Ep{}bs{}_{}_seed{}_label{}/thresh{}_{}'.format(
                cfg['epochs'], cfg['batch_size'], cfg['dataset'], args.seed, args.labelnum, cfg['conf_thresh'], args.exp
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
