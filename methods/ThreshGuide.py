"""ThreshGuide: FixMatch with supervised class-wise threshold guidance."""

# ruff: noqa: E402

import argparse
import gc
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
import torch.backends.cudnn as cudnn
import yaml
from torch import nn
from torch.optim import AdamW
from torch.utils.data import ConcatDataset, DataLoader
from torch.utils.tensorboard import SummaryWriter

os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(project_root)
from utils.research_cli import dataset_parser, research_checkpoint_root
from utils.defaults import (
    DEFAULT_DETERMINISTIC,
    DEFAULT_DEVICE,
    DEFAULT_SEED,
)
METHOD_NAME = os.path.splitext(os.path.basename(__file__))[0]
from utils.efficient import Flare_fixmatch_Dataset_effi, TwoStreamBatchSampler, mix_collate_fn
from models.model import unet_3D_wtcls, kaiming_normal_init_weight
from utils.classes import CLASSES
from utils.compute import (
    build_crf_summary,
    mark_crf_resume,
    update_crf_epoch_metrics,
    write_crf_form_prefill,
    write_paper_compute_appendix,
    write_run_stamp,
    write_crf_summary,
)
from utils.datasets import DATASET_CONFIGS
from utils.util import count_params, init_log, AverageMeter, DiceLoss, should_validate_epoch, log_epoch_header, log_best_checkpoint
from utils.val import evaluate_3d


from semi.thresholds import (
    ThresholdSearchResult, as_class_thresholds, logits_to_confidence_and_prediction,
    find_optimal_class_thresholds, update_class_thresholds,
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

    return parser

def main(args, cfg, save_path, cp_path):
    logger = init_log('global', logging.INFO, os.path.join(save_path, args.exp))
    logger.propagate = 0
    all_args = {**cfg, **vars(args)}
    logger.info('{}\n'.format(pprint.pformat(all_args)))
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
    trainset_u = Flare_fixmatch_Dataset_effi('train_u', args, cfg['crop_size'])
    trainset_l = Flare_fixmatch_Dataset_effi('train_l', args, cfg['crop_size']) 

    valset = Flare_fixmatch_Dataset_effi('val', args, cfg['crop_size'])
    valloader = DataLoader(valset, batch_size=1, pin_memory=True, num_workers=4, drop_last=False)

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
        pin_memory=True,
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
    crf_dir = os.path.join(cp_path, 'CRF')
    os.makedirs(crf_dir, exist_ok=True)
    crf_path = os.path.join(crf_dir, f'{METHOD_NAME}_crf_summary.json')
    crf_form_prefill_path = os.path.join(crf_dir, f'{METHOD_NAME}_crf_form_prefill.md')
    paper_compute_appendix_path = os.path.join(crf_dir, f'{METHOD_NAME}_paper_compute_appendix.md')
    crf_summary = build_crf_summary(
        task=METHOD_NAME,
        dataset=cfg['dataset'],
        experiment=args.exp,
        epochs=cfg['epochs'],
        labeled_batch_size=labeled_bs,
        unlabeled_batch_size=unlabeled_bs,
        total_batch_size=total_batch_size,
        train_iterations_per_epoch=len(trainloader),
        total_iterations=total_iters,
        input_crop_size=cfg['crop_size'],
        confidence_threshold=conf_thresh.mean().item(),
        params_million=total_params_m,
        torch_module=torch,
    )
    logger.info('Total params: %.3fM', total_params_m)
    logger.info('CRF summary will be saved to %s', crf_path)

    latest_checkpoint_path = os.path.join(cp_path, 'latest.pth')
    completed_train_time_sec = 0.0
    resumed = os.path.exists(latest_checkpoint_path)
    if resumed:
        checkpoint = torch.load(latest_checkpoint_path, weights_only=False)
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
        saved_crf_summary = checkpoint.get('crf_summary')
        if isinstance(saved_crf_summary, dict):
            crf_summary = saved_crf_summary
        completed_train_time_sec = float(
            checkpoint.get(
                'elapsed_train_time_sec',
                crf_summary.get('runtime', {}).get(
                    'total_train_time_sec',
                    0.0,
                ),
            )
        )
        saved_thresholds = checkpoint.get('conf_thresh')
        if saved_thresholds is None and 'conf_thresh_logit' in checkpoint:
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

        if not isinstance(saved_crf_summary, dict):
            update_crf_epoch_metrics(
                crf_summary,
                completed_epochs=epoch + 1,
                total_train_time_sec=completed_train_time_sec,
                epoch_time_sec=0.0,
                throughput_samples_per_sec=0.0,
                peak_gpu_mem_gb=0.0,
                best_mdice=pre_best_dice,
                best_mdice_ema=pre_best_dice_ema,
                best_epoch=best_epoch,
                best_epoch_ema=best_epoch_ema,
            )
        logger.info('************ Load from checkpoint at epoch %i\n' % epoch)

    crf_summary.setdefault('setup', {})
    crf_summary['setup']['confidence_threshold'] = conf_thresh.mean().item()
    crf_summary['setup']['confidence_threshold_classwise'] = (
        conf_thresh.detach().cpu().tolist()
    )
    crf_summary['setup']['threshold_objective'] = 'supervised_classwise_dice'
    crf_summary['setup']['threshold_search_min'] = args.thresh_min
    crf_summary['setup']['threshold_search_max'] = args.thresh_max
    crf_summary['setup']['threshold_ema_momentum'] = args.thresh_momentum
    if resumed:
        mark_crf_resume(
            crf_summary,
            confidence_threshold=conf_thresh.mean().item(),
        )
    write_crf_summary(crf_path, crf_summary)
    write_crf_form_prefill(crf_form_prefill_path, crf_summary)
    write_paper_compute_appendix(paper_compute_appendix_path, crf_summary)

    session_start_time = time.time()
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
            extra_metrics=[
                {'name': 'threshold mean', 'value': conf_thresh.mean().item()},
                {'name': 'threshold min', 'value': conf_thresh.min().item()},
                {'name': 'threshold max', 'value': conf_thresh.max().item()},
            ],
        )
        total_loss  = AverageMeter()
        is_best = False
        model.train()
        
        for i, (labeled_data, unlabeled_data) in enumerate(trainloader):
            img_x, mask_x = labeled_data
            img_w, img_s, ignore_mask, _ = unlabeled_data
            img_x, mask_x = img_x.cuda(), mask_x.cuda()
            img_w, img_s = img_w.cuda(), img_s.cuda()
            ignore_mask = ignore_mask.cuda()
            iters = epoch * len(trainloader) + i

            # Use exactly the teacher that creates pseudo-labels to calibrate
            # thresholds on the labeled batch. The current iteration still
            # uses the pre-update thresholds; proposals affect the next one.
            current_thresholds = conf_thresh.detach().clone()
            with torch.no_grad():
                pred_x_teacher = model_ema(img_x)
                conf_x_teacher, mask_x_teacher = (
                    logits_to_confidence_and_prediction(pred_x_teacher)
                )
                del pred_x_teacher
                threshold_search = find_optimal_class_thresholds(
                    conf_x_teacher,
                    mask_x_teacher,
                    mask_x,
                    current_thresholds,
                    min_threshold=args.thresh_min,
                    max_threshold=args.thresh_max,
                )
                del conf_x_teacher, mask_x_teacher

                pred_u_w = model_ema(img_w)
                conf_u_w, mask_u_w = logits_to_confidence_and_prediction(
                    pred_u_w
                )
                del pred_u_w

            valid_u = ignore_mask != 255
            threshold_u = current_thresholds[mask_u_w]
            selected_u = (conf_u_w >= threshold_u) & valid_u
            valid_u_count = valid_u.sum().clamp_min(1)
            mask_ratio = selected_u.sum() / valid_u_count
            del conf_u_w, threshold_u, valid_u, ignore_mask

            # Run gradient-tracked forwards only after the large teacher
            # logits have been released to keep 3D peak memory bounded.
            pred_l = model(img_x)
            loss_dice = diceloss(pred_l, mask_x)
            loss_ce = criterion_l(pred_l, mask_x)
            loss_l = (loss_ce + loss_dice) / 2.0

            pred_u_student_s = model(img_s)
            loss_u = criterion_u(pred_u_student_s, mask_u_w)
            loss_u = (loss_u * selected_u).sum() / valid_u_count

            loss = loss_l + (loss_u) * 0.1
            
            iter_num = iter_num + 1
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    
            total_loss.update(loss.item())
            lr = cfg['lr'] * (1 - iters / total_iters) ** 0.9
            
            optimizer.param_groups[0]["lr"] = lr
            ema_ratio = min(1 - 1 / (iters + 1), 0.996)

            for param, param_ema in zip(model.parameters(), model_ema.parameters()):
                param_ema.copy_(param_ema * ema_ratio + param.detach() * (1 - ema_ratio))
            for buffer, buffer_ema in zip(model.buffers(), model_ema.buffers()):
                buffer_ema.copy_(buffer_ema * ema_ratio + buffer.detach() * (1 - ema_ratio))

            conf_thresh = update_class_thresholds(
                current_thresholds,
                threshold_search.thresholds,
                threshold_search.valid_classes,
                momentum=args.thresh_momentum,
                min_threshold=args.thresh_min,
                max_threshold=args.thresh_max,
            )

            writer.add_scalar('train/loss_all', loss.item(), iters)
            writer.add_scalar('train/lr', lr, iters)
            writer.add_scalar('train/loss_ce', loss_ce.item(), iters)
            writer.add_scalar('train/loss_dice', loss_dice.item(), iters)
            writer.add_scalar('train/loss_l', loss_l.item(), iters)
            writer.add_scalar('train/loss_u', loss_u.item(), iters)
            writer.add_scalar('train/mask_ratio', mask_ratio.item(), iters)
            writer.add_scalar(
                'train/threshold_mean', current_thresholds.mean().item(), iters
            )
            writer.add_scalar(
                'train/threshold_min', current_thresholds.min().item(), iters
            )
            writer.add_scalar(
                'train/threshold_max', current_thresholds.max().item(), iters
            )

            valid_threshold_classes = threshold_search.valid_classes
            if valid_threshold_classes.any():
                batch_threshold_proposal = threshold_search.thresholds[
                    valid_threshold_classes
                ].mean()
                batch_threshold_dice = threshold_search.dice[
                    valid_threshold_classes
                ].mean()
                batch_threshold_precision = threshold_search.precision[
                    valid_threshold_classes
                ].mean()
                batch_threshold_recall = threshold_search.recall[
                    valid_threshold_classes
                ].mean()
            else:
                batch_threshold_proposal = current_thresholds.new_zeros(())
                batch_threshold_dice = current_thresholds.new_zeros(())
                batch_threshold_precision = current_thresholds.new_zeros(())
                batch_threshold_recall = current_thresholds.new_zeros(())

            writer.add_scalar(
                'train/threshold_proposal_mean',
                batch_threshold_proposal.item(),
                iters,
            )
            writer.add_scalar(
                'train/threshold_valid_class_count',
                valid_threshold_classes.sum().item(),
                iters,
            )
            writer.add_scalar(
                'train/threshold_labeled_dice',
                batch_threshold_dice.item(),
                iters,
            )
            writer.add_scalar(
                'train/threshold_labeled_precision',
                batch_threshold_precision.item(),
                iters,
            )
            writer.add_scalar(
                'train/threshold_labeled_recall',
                batch_threshold_recall.item(),
                iters,
            )

            should_log_iteration = i % max(1, args.num // 9) == 0
            if should_log_iteration:
                class_names = CLASSES[cfg['dataset']]
                for class_index in range(cfg['nclass']):
                    class_name = (
                        'background'
                        if class_index == 0
                        else class_names[class_index - 1]
                    )
                    writer.add_scalar(
                        f'train/threshold_class/{class_name}',
                        current_thresholds[class_index].item(),
                        iters,
                    )
                    if valid_threshold_classes[class_index]:
                        writer.add_scalar(
                            f'train/threshold_proposal_class/{class_name}',
                            threshold_search.thresholds[class_index].item(),
                            iters,
                        )

            if should_log_iteration:
                logger.info(
                    'Iters: %d/%d, LR: %.7f, loss: %.3f, l_sup: %.3f, '
                    'l_u: %.3f, l_ce: %.3f, l_dice: %.3f, mask: %.4f, '
                    'threshold: %.4f, proposal: %.4f, '
                    'labeled threshold Dice: %.4f',
                    iter_num,
                    total_iters,
                    lr,
                    total_loss.avg,
                    loss_l.item(),
                    loss_u.item(),
                    loss_ce.item(),
                    loss_dice.item(),
                    mask_ratio.item(),
                    current_thresholds.mean().item(),
                    batch_threshold_proposal.item(),
                    batch_threshold_dice.item(),
                )

            # Loop variables otherwise retain the final 3D tensors until
            # validation, and also overlap with the next iteration's forwards.
            del (
                labeled_data,
                unlabeled_data,
                img_x,
                mask_x,
                img_w,
                img_s,
                pred_l,
                pred_u_student_s,
                mask_u_w,
                selected_u,
                loss,
                loss_l,
                loss_u,
                loss_ce,
                loss_dice,
            )

        # Validation Loop
        if should_validate_epoch(epoch, cfg['epochs']):
            model.eval()
            mDice, dice_class = evaluate_3d(valloader, model, cfg, ifdist=False, val_mode='model')
            model.train()        
            mDice_ema, dice_class_ema = evaluate_3d(valloader, model_ema, cfg, ifdist=False, val_mode='ema')           
            
            for (cls_idx, dice) in enumerate(dice_class):
                class_name = CLASSES[cfg['dataset']][cls_idx]
                logger.info('*** Evaluation: Class [{:} {:}] Dice model: {:.3f}, ema: {:.3f}'.format(cls_idx + 1, class_name, dice, dice_class_ema[cls_idx]))
                writer.add_scalar('eval/%smodel_DICE' % class_name, dice, epoch)
                writer.add_scalar('eval/%smodel_ema_DICE' % class_name, dice_class_ema[cls_idx], epoch)

            logger.info('*** Evaluation:  MeanDice model: {:.3f}, ema: {:.3f}'.format(mDice, mDice_ema))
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
        total_train_time_sec = (
            completed_train_time_sec
            + time.time()
            - session_start_time
        )
        epoch_samples = len(trainloader) * total_batch_size
        throughput = epoch_samples / max(epoch_time_sec, 1e-6)
        peak_gpu_mem_gb = 0.0
        if torch.cuda.is_available():
            peak_gpu_mem_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
        update_crf_epoch_metrics(
            crf_summary,
            completed_epochs=epoch + 1,
            total_train_time_sec=total_train_time_sec,
            epoch_time_sec=epoch_time_sec,
            throughput_samples_per_sec=throughput,
            peak_gpu_mem_gb=peak_gpu_mem_gb,
            best_mdice=pre_best_dice,
            best_mdice_ema=pre_best_dice_ema,
            best_epoch=best_epoch,
            best_epoch_ema=best_epoch_ema,
        )
        crf_summary['setup']['confidence_threshold'] = (
            conf_thresh.mean().item()
        )
        crf_summary['setup']['confidence_threshold_classwise'] = (
            conf_thresh.detach().cpu().tolist()
        )
        write_crf_summary(crf_path, crf_summary)
        write_crf_form_prefill(crf_form_prefill_path, crf_summary)
        write_paper_compute_appendix(paper_compute_appendix_path, crf_summary)
        logger.info(
            'CRF epoch summary: time=%.2fs, throughput=%.2f samples/s, peak_gpu_mem=%.2f GB',
            epoch_time_sec, throughput, peak_gpu_mem_gb
        )

        checkpoint = {
            'model': model.state_dict(),  'model_ema': model_ema.state_dict(),
            'conf_thresh': conf_thresh.detach().cpu(),
            'threshguide': {
                'objective': 'supervised_classwise_dice',
                'min_threshold': args.thresh_min,
                'max_threshold': args.thresh_max,
                'momentum': args.thresh_momentum,
            },
            'optimizer': optimizer.state_dict(), 'epoch': epoch,
            'previous_best': pre_best_dice,'previous_best_ema': pre_best_dice_ema,
            'best_epoch': best_epoch, 'best_epoch_ema': best_epoch_ema,
            'iter_num': iter_num,
            'start_time': session_start_time,
            'elapsed_train_time_sec': total_train_time_sec,
            'crf_summary': crf_summary,
        }
        torch.save(checkpoint, os.path.join(cp_path, 'latest.pth'))
        model_ckpt = {
            'model': model.state_dict(),
            'model_ema': model_ema.state_dict(),
            'conf_thresh': conf_thresh.detach().cpu(),
            'threshguide': checkpoint['threshguide'],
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
            logger.info('Training time: %.2fs', total_train_time_sec)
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
        print(f"Error: {dataset_name} not found in configs.")
        sys.exit(1)
    parser = get_parser(dataset_name)
    args = parser.parse_args(remaining_args)

    if args.device.startswith('cuda:'):
        requested_cuda_id = args.device.split(':', maxsplit=1)[1]
        os.environ.setdefault('CUDA_VISIBLE_DEVICES', requested_cuda_id)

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
    cfg = yaml.load(open(args.config, "r"), Loader=yaml.Loader)
    
    cp_path = os.path.join(
        args.checkpoint_path,
        '{}{}'.format(
            METHOD_NAME,
            '/Ep{}bs{}_{}_seed{}_label{}/thresh{}_range{}-{}_momentum{}_{}'.format(
                cfg['epochs'],
                cfg['batch_size'],
                cfg['dataset'],
                args.seed,
                args.labelnum,
                cfg['conf_thresh'],
                args.thresh_min,
                args.thresh_max,
                args.thresh_momentum,
                args.exp,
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
        print(f'Code snapshot already exists; preserving: {target_dir}')
        include_list = []
    else:
        os.makedirs(target_dir)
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
