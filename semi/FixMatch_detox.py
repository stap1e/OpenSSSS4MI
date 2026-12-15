#!/usr/bin/env python
"""FixMatch_detox.py — Pure FixMatch harness + Patch-Adaptive Voxel Detoxification.

Built directly on `semi/FixMatch.py` with ZERO TriggerMatch dependencies,
ZERO class-audit or mastered-masking logic, and default `--device cuda:6`.
When no `--detox_*` flags are enabled (`spec.is_identity`), the training loop
executes the exact unmodified FixMatch objective of `semi/FixMatch.py`.
"""
import argparse
import csv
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

# Parse --device before importing torch so CUDA context only touches the target GPU
def _preparse_device(default_dev='cuda:6'):
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument('--device', type=str, default=default_dev)
    known, _ = p.parse_known_args()
    return known.device

_EARLY_DEV = _preparse_device('cuda:6')
os.environ['CUDA_VISIBLE_DEVICES'] = os.environ.get('FM_ASSIGNED_UUID') or _EARLY_DEV.split(':')[-1]

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.backends.cudnn as cudnn  # noqa: E402
import yaml  # noqa: E402
from torch import nn  # noqa: E402
from torch.optim import AdamW  # noqa: E402
from torch.utils.data import ConcatDataset, DataLoader  # noqa: E402
from torch.utils.tensorboard import SummaryWriter  # noqa: E402

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from models.model import kaiming_normal_init_weight, unet_3D_wtcls  # noqa: E402
from semi.experiments.common import voxel_detox as VD  # noqa: E402
from utils.classes import CLASSES  # noqa: E402
from utils.compute import write_run_stamp  # noqa: E402
from utils.datasets import DATASET_CONFIGS  # noqa: E402
from utils.research_cli import dataset_parser, research_checkpoint_root
from utils.defaults import (  # noqa: E402
    DEFAULT_DETERMINISTIC,
    DEFAULT_SEED,
)
from utils.efficient import SemiOrgan, TwoStreamBatchSampler, mix_collate_fn  # noqa: E402
from utils.util import (  # noqa: E402
    AverageMeter,
    DiceLoss,
    count_params,
    init_log,
    log_best_checkpoint,
    log_epoch_header,
)
from utils.val import evaluate_3d  # noqa: E402

METHOD_NAME = 'FixMatch_detox'
LOG_EVERY = 100
HD95_LAST_N = 2

DETOX_CSV_COLS = (
    'epoch', 'n_steps',
    'detox_eff_mass', 'detox_raw_w_mean', 'detox_bnd_frac', 'detox_bnd_w_mean',
    'detox_js_mean', 'detox_js_bnd_mean', 'detox_beta_mean', 'detox_beta_std',
    'detox_gamma_mean', 'detox_gamma_std', 'detox_farbg_frac',
    'alpha_bg_mean', 'alpha_bg_std', 'alpha_bg_min', 'alpha_bg_max',
    'far_bg_cv_mean', 'far_bg_flux_share_pre',
    'detox_clipped_frac', 'detox_clipped_bnd_frac',
)

VAL_CSV_COLS = (
    'epoch', 'iter_num', 'model_mdice', 'ema_mdice',
    'best_model_mdice', 'best_ema_mdice', 'model_mhd95', 'ema_mhd95',
)


def get_parser(datasetname):
    cfgs = DATASET_CONFIGS[datasetname]
    parser = argparse.ArgumentParser(description=f'Pure FixMatch + Voxel Detox ({datasetname})')
    parser.add_argument('--dataset', type=str, default=datasetname, choices=DATASET_CONFIGS.keys())
    parser.add_argument('--base_dir', type=str, default=cfgs['base_dir'])
    parser.add_argument('--labelnum', type=int, default=cfgs['labelnum'], help=cfgs['label_help'])
    parser.add_argument('--num', default=cfgs['num'], type=int, help='unlabeled data number')
    parser.add_argument('--config', type=str, default=cfgs['config'])
    parser.add_argument('--seed', type=int, default=DEFAULT_SEED)
    parser.add_argument('--device', type=str, default='cuda:6',
                        help='Target CUDA device (default: cuda:6).')
    parser.add_argument('--exp', type=str, required=True, help='Experiment name')
    parser.add_argument('--checkpoint_path', type=str, default=research_checkpoint_root())
    parser.add_argument('--deterministic', type=int, default=int(bool(DEFAULT_DETERMINISTIC)))
    parser.add_argument('--compute_hd95', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--loss_u_weight', type=float, default=1.0,
                        help='Unlabeled FixMatch loss weight lambda_u (default: 1.0).')
    parser.add_argument('--patch_log_every', type=int, default=25,
                        help='Save one row per example every N steps. Set 0 to disable.')
    parser.add_argument('--num_workers', type=int, default=6)

    # Validation & fork / smoke control (pure FixMatch)
    parser.add_argument('--val_start_frac', type=float, default=0.0,
                        help='Start validation at epoch >= epochs * val_start_frac.')
    parser.add_argument('--val_every', type=int, default=2,
                        help='Validate every N epochs.')
    parser.add_argument('--save_fork_epochs', type=str, default='',
                        help='Comma-separated epochs to save full fork snapshots (e.g. "10,34,52").')
    parser.add_argument('--init_checkpoint', type=str, default=None,
                        help='Initialize pure FixMatch state from a saved fork snapshot.')
    parser.add_argument('--fork_continue', action='store_true', default=False,
                        help='Continue epoch/iter/LR/EMA timeline & RNG from --init_checkpoint.')
    parser.add_argument('--max_epochs', type=int, default=0,
                        help='Stop at epoch < max_epochs (0 = full cfg["epochs"]).')
    parser.add_argument('--max_iterations', type=int, default=0,
                        help='Stop once iter_num >= max_iterations (0 = off, for smoke tests).')

    # ---- Three Voxel Detoxification Mechanisms (M1, M2, M3) ----
    g = parser.add_argument_group('Pure-FixMatch Voxel Detoxification (M1 / M2 / M3)')
    # M1: Wide linear gate + JS disagreement suppression (adaptive Exp fit or fixed)
    g.add_argument('--detox_wide_gate', action='store_true', default=False)
    g.add_argument('--detox_tau_lo', type=float, default=0.75)
    g.add_argument('--detox_tau_hi', type=float, default=0.95)
    g.add_argument('--detox_disagree_mode', type=str, default='none', choices=VD.DISAGREE_MODES)
    g.add_argument('--detox_adaptive_js', action=argparse.BooleanOptionalAction, default=True,
                   help='Fit per-patch boundary Q90 exponential beta_b (default: True).')
    g.add_argument('--detox_js_beta', type=float, default=4.0)
    g.add_argument('--detox_js_kappa', type=float, default=0.85)
    g.add_argument('--detox_shift_step', type=int, default=1)

    # M2: Boundary narrow-band soft CE + per-voxel logit-grad clip (adaptive Log-Normal or fixed)
    g.add_argument('--detox_bnd_mode', type=str, default='none', choices=VD.BND_MODES)
    g.add_argument('--detox_bnd_radius', type=int, default=1)
    g.add_argument('--detox_bnd_temp', type=float, default=1.5)
    g.add_argument('--detox_adaptive_clip', action=argparse.BooleanOptionalAction, default=True,
                   help='Fit per-patch Log-Normal boundary clip gamma_b (default: True).')
    g.add_argument('--detox_grad_clip_gamma', type=float, default=0.35)
    g.add_argument('--detox_clip_z', type=float, default=1.0)
    g.add_argument('--detox_clip_all', action='store_true', default=False)

    # M3: Far-field confident pure-background attenuation (adaptive mass odds fit or fixed)
    g.add_argument('--detox_far_bg_mode', type=str, default='none', choices=VD.FAR_BG_MODES,
                   help='M3 mode: none | fixed | adaptive (per-patch empirical mass odds).')
    g.add_argument('--detox_far_bg_weight', type=float, default=0.35,
                   help='Fixed attenuation in [0.25, 0.50] when --detox_far_bg_mode=fixed.')
    g.add_argument('--detox_far_bg_radius', type=int, default=4)
    g.add_argument('--detox_far_bg_target_flux', type=float, default=0.20,
                   help='Background transition share eta in total patch gradient flux.')
    g.add_argument('--detox_far_bg_prior', type=float, default=0.375)
    g.add_argument('--detox_far_bg_min', type=float, default=0.25)
    g.add_argument('--detox_far_bg_max', type=float, default=0.50)
    return parser


def build_detox_spec(args, conf_thresh: float) -> VD.VoxelDetoxSpec:
    tau_hi = float(args.detox_tau_hi) if args.detox_wide_gate else float(conf_thresh)
    return VD.VoxelDetoxSpec(
        wide_gate=bool(args.detox_wide_gate),
        tau_lo=float(args.detox_tau_lo),
        tau_hi=tau_hi,
        disagree_mode=str(args.detox_disagree_mode),
        adaptive_js=bool(args.detox_adaptive_js),
        js_beta=float(args.detox_js_beta),
        js_kappa=float(args.detox_js_kappa),
        shift_step=int(args.detox_shift_step),
        bnd_mode=str(args.detox_bnd_mode),
        bnd_radius=int(args.detox_bnd_radius),
        bnd_temp=float(args.detox_bnd_temp),
        adaptive_clip=bool(args.detox_adaptive_clip),
        grad_clip_gamma=float(args.detox_grad_clip_gamma),
        clip_z=float(args.detox_clip_z),
        clip_all_voxels=bool(args.detox_clip_all),
        far_bg_mode=str(args.detox_far_bg_mode),
        far_bg_weight=float(args.detox_far_bg_weight),
        far_bg_radius=int(args.detox_far_bg_radius),
        far_bg_target_flux=float(args.detox_far_bg_target_flux),
        far_bg_prior=float(args.detox_far_bg_prior),
        far_bg_min=float(args.detox_far_bg_min),
        far_bg_max=float(args.detox_far_bg_max),
    ).validate()


def _capture_rng():
    return {
        'python': random.getstate(),
        'numpy': np.random.get_state(),
        'torch_cpu': torch.get_rng_state(),
        'torch_cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def _restore_rng(state):
    if not state:
        return
    if 'python' in state and state['python'] is not None:
        random.setstate(state['python'])
    if 'numpy' in state and state['numpy'] is not None:
        np.random.set_state(state['numpy'])
    if 'torch_cpu' in state and state['torch_cpu'] is not None:
        torch.set_rng_state(state['torch_cpu'].cpu())
    if 'torch_cuda' in state and state['torch_cuda'] is not None and torch.cuda.is_available():
        cuda_states = [s.cpu() for s in state['torch_cuda']]
        torch.cuda.set_rng_state_all(cuda_states[:torch.cuda.device_count()])


def _append_csv_row(path, cols, row_dict):
    exists = os.path.isfile(path)
    with open(path, 'a', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(cols))
        if not exists:
            w.writeheader()
        w.writerow({k: row_dict.get(k, '') for k in cols})


def _is_last_n_val_epochs(epoch, end_epoch_inclusive, start_epoch_val, every, n=HD95_LAST_N):
    if every <= 0 or epoch < start_epoch_val:
        return False
    val_epochs = [e for e in range(start_epoch_val, end_epoch_inclusive + 1)
                  if (e % every == 0) or (e == end_epoch_inclusive)]
    return epoch in val_epochs[-n:]


def main(args, cfg, save_path, cp_path):
    logger = init_log('global', logging.INFO, os.path.join(save_path, args.exp))
    logger.propagate = 0
    conf_thresh = float(cfg['conf_thresh'])
    detox_spec = build_detox_spec(args, conf_thresh)

    detox_spec.validate()
    if args.fork_continue and not args.init_checkpoint:
        raise ValueError('Missing fork path')
    all_args = {**cfg, **vars(args), 'detox_spec': detox_spec.to_dict()}
    logger.info('Pure FixMatch Harness (Zero TriggerMatch)\n%s\n', pprint.pformat(all_args))
    writer = SummaryWriter(save_path)

    model = unet_3D_wtcls(in_chns=1, class_num=cfg['nclass']).cuda()
    model = kaiming_normal_init_weight(model).cuda()

    model_ema = deepcopy(model)
    model_ema.eval()
    for param in model_ema.parameters():
        param.requires_grad = False

    optimizer = AdamW(params=model.parameters(), lr=cfg['lr'],
                      betas=(0.9, 0.999), weight_decay=0.001)
    criterion_l = nn.CrossEntropyLoss(ignore_index=255).cuda()
    criterion_u = nn.CrossEntropyLoss(reduction='none').cuda()
    diceloss = DiceLoss(cfg['nclass']).cuda()

    trainset_u = SemiOrgan('train_u', args, cfg['crop_size'])
    trainset_l = SemiOrgan('train_l', args, cfg['crop_size'])
    valset = SemiOrgan('val', args, cfg['crop_size'])
    nw = int(args.num_workers)
    valloader = DataLoader(valset, batch_size=1, pin_memory=True,
                           generator=torch.Generator().manual_seed(args.seed),
                           num_workers=nw, persistent_workers=(nw > 0), drop_last=False)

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
        train_dataset, batch_sampler=batch_sampler, num_workers=nw,
        # Restart workers each epoch so paired continuations draw the same worker seeds.
        pin_memory=True, persistent_workers=False, collate_fn=mix_collate_fn,
    )

    total_iters = len(trainloader) * cfg['epochs']
    end_epoch_limit = int(args.max_epochs) if int(args.max_epochs) > 0 else int(cfg['epochs'])
    end_epoch_limit = min(end_epoch_limit, int(cfg['epochs']))
    fork_save_set = {int(x) for x in args.save_fork_epochs.split(',') if x.strip().isdigit()}

    total_params_m = round(count_params(model), 3)
    logger.info('Total schedule iters: %d | End epoch limit: %d | Params: %.3fM | Identity FixMatch: %s',
                total_iters, end_epoch_limit, total_params_m, detox_spec.is_identity)

    pre_best_dice = 0.0
    pre_best_dice_ema = 0.0
    best_epoch = 0
    best_epoch_ema = 0
    last_val_dice = 0.0
    last_val_dice_ema = 0.0
    epoch = -1
    iter_num = 0
    start_time = time.time()

    latest_ckpt = os.path.join(cp_path, 'latest.pth')
    if os.path.exists(latest_ckpt):
        ck = torch.load(latest_ckpt, map_location='cpu', weights_only=False)
        if ck.get('detox_spec') != detox_spec.to_dict() or ck.get('loss_u_weight') != args.loss_u_weight:
            raise ValueError('Refusing resume with different loss settings. Use a new exp.')
        model.load_state_dict(ck['model'])
        model_ema.load_state_dict(ck['model_ema'])
        optimizer.load_state_dict(ck['optimizer'])
        epoch = int(ck['epoch'])
        pre_best_dice = float(ck.get('previous_best', 0.0))
        pre_best_dice_ema = float(ck.get('previous_best_ema', 0.0))
        best_epoch = int(ck.get('best_epoch', 0))
        best_epoch_ema = int(ck.get('best_epoch_ema', 0))
        iter_num = int(ck.get('iter_num', (epoch + 1) * len(trainloader)))
        start_time = float(ck.get('start_time', time.time()))
        _restore_rng(ck.get('rng_state'))
        logger.info('*** Resumed from existing latest.pth at epoch %d (iter %d)', epoch, iter_num)
    elif args.init_checkpoint:
        if not os.path.isfile(args.init_checkpoint):
            raise FileNotFoundError(f'--init_checkpoint not found: {args.init_checkpoint}')
        ck = torch.load(args.init_checkpoint, map_location='cpu', weights_only=False)
        model.load_state_dict(ck['model'])
        model_ema.load_state_dict(ck['model_ema'])
        if args.fork_continue:
            if ck.get('baseline') != 'pure_fm_v2' or ck.get('seed') != args.seed or ck.get('loss_u_weight') != args.loss_u_weight:
                raise ValueError('Fork requires matching pure FixMatch baseline, seed and lambda')
            optimizer.load_state_dict(ck['optimizer'])
            epoch = int(ck['epoch'])
            iter_num = int(ck.get('iter_num', (epoch + 1) * len(trainloader)))
            pre_best_dice = float(ck.get('previous_best', 0.0))
            pre_best_dice_ema = float(ck.get('previous_best_ema', 0.0))
            best_epoch = int(ck.get('best_epoch', 0))
            best_epoch_ema = int(ck.get('best_epoch_ema', 0))
            _restore_rng(ck.get('rng_state'))
            cur_lr = optimizer.param_groups[0]['lr']
            logger.info('*** Fork-continued pure FixMatch state from %s (epoch %d, iter %d, lr=%.6f)',
                        args.init_checkpoint, epoch, iter_num, cur_lr)
        else:
            logger.info('*** Loaded weights from %s (fresh schedule)', args.init_checkpoint)

    is_synapse = cfg['dataset'] == 'synapse'
    val_start_frac = 0.85 if (is_synapse and args.val_start_frac == 0.7) else float(args.val_start_frac)
    val_every = max(int(args.val_every), 1)
    start_val_epoch = int(cfg['epochs'] * val_start_frac)

    model_params = list(model.parameters())
    ema_params = list(model_ema.parameters())
    model_buffers = list(model.buffers())
    ema_buffers = list(model_ema.buffers())

    run_sum = None
    n_since_log = 0
    stop_status = 'completed'
    overall_peak_mem_gb = 0.0

    val_csv_path = os.path.join(cp_path, 'validation_metrics.csv')
    detox_csv_path = os.path.join(cp_path, 'detox_patch_stats_epoch.csv')
    summary_json_path = os.path.join(cp_path, 'experiment_summary.json')

    for epoch in range(epoch + 1, end_epoch_limit):
        epoch_start_time = time.time()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        log_epoch_header(
            logger, epoch, cfg['epochs'],
            best_metrics=[
                {'name': 'mDice model', 'value': pre_best_dice, 'epoch': best_epoch},
                {'name': 'ema', 'value': pre_best_dice_ema, 'epoch': best_epoch_ema},
            ],
        )
        total_loss = AverageMeter()
        is_best = False
        model.train()
        model_ema.eval()

        diag_sums = {}
        diag_steps = 0

        for i, (labeled_data, unlabeled_data) in enumerate(trainloader):
            img_x, mask_x = labeled_data
            img_w, img_s, ignore_mask = unlabeled_data[:3]
            img_x = img_x.cuda(non_blocking=True)
            mask_x = mask_x.cuda(non_blocking=True)
            img_w = img_w.cuda(non_blocking=True)
            img_s = img_s.cuda(non_blocking=True)
            ignore_mask = ignore_mask.cuda(non_blocking=True)
            iters = epoch * len(trainloader) + i

            # 1. Pure FixMatch Supervised Loss (all classes active)
            pred_l = model(img_x)
            loss_dice = diceloss(pred_l, mask_x)
            loss_ce = criterion_l(pred_l, mask_x)
            loss_l = (loss_ce + loss_dice) / 2.0

            # 2. Pure FixMatch Teacher Forward & Unsupervised Loss (with optional Detox)
            valid_u = ignore_mask != 255
            with torch.no_grad():
                pred_u_w = model_ema(img_w).detach()

            if detox_spec.is_identity:
                with torch.no_grad():
                    conf_u_w = pred_u_w.softmax(dim=1).max(dim=1)[0]
                    mask_u_w = pred_u_w.argmax(dim=1)
                pred_u_student_s = model(img_s)
                loss_u_map = criterion_u(pred_u_student_s, mask_u_w)
                sel_u = (conf_u_w >= conf_thresh) & valid_u
                loss_u = (loss_u_map * sel_u).sum() / torch.clamp(valid_u.sum(), min=1)
                sel_frac = float(sel_u.float().sum().item() / max(int(valid_u.sum().item()), 1))
                diag = {'detox_eff_mass': sel_frac, 'detox_raw_w_mean': sel_frac, 'alpha_bg_mean': 1.0}
            else:
                alt_probs, alt_interior = None, None
                if detox_spec.disagree_mode == 'tt_shift':
                    shift_zyx = VD.pick_shift_dir(args.seed, iters, detox_spec.shift_step)
                    alt_probs, alt_interior = VD.teacher_shifted_probs(model_ema, img_w, shift_zyx)
                pred_u_student_s = model(img_s)
                sample = args.patch_log_every > 0 and i % args.patch_log_every == 0
                rows = [] if sample else None
                loss_u, diag = VD.compute_detox_u_loss(
                    pred_u_student_s, pred_u_w, valid_u, detox_spec,
                    teacher_probs_alt=alt_probs, alt_interior_mask=alt_interior, patch_rows=rows,
                )
                if sample:
                    cols = ('epoch','step','patch','beta','gamma','alpha','mass','far_frac','clip_frac')
                    for j, row in enumerate(rows):
                        _append_csv_row(os.path.join(cp_path, 'patch_fits.csv'), cols,
                                        dict(zip(cols, [epoch, iters, j, *row])))

            for k, v in diag.items():
                diag_sums[k] = diag_sums.get(k, 0.0) + float(v)
            diag_steps += 1

            loss = loss_l + loss_u * float(args.loss_u_weight)

            if not torch.isfinite(loss.detach()).item():
                raise FloatingPointError(f'non-finite loss at step {iters}')
            iter_num += 1
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            lr = cfg['lr'] * (1.0 - iters / total_iters) ** 0.9
            optimizer.param_groups[0]['lr'] = lr
            ema_ratio = min(1.0 - 1.0 / (iters + 1), 0.996)

            with torch.no_grad():
                torch._foreach_mul_(ema_params, ema_ratio)
                torch._foreach_add_(ema_params, model_params, alpha=1.0 - ema_ratio)
                if ema_buffers:
                    torch._foreach_mul_(ema_buffers, ema_ratio)
                    torch._foreach_add_(ema_buffers, model_buffers, alpha=1.0 - ema_ratio)

            losses = torch.stack([loss, loss_l, loss_u, loss_ce, loss_dice]).detach()
            run_sum = losses if run_sum is None else run_sum + losses
            n_since_log += 1

            if i == 0 or iter_num % LOG_EVERY == 0 or i == len(trainloader) - 1 or iter_num == args.max_iterations:
                avg_loss, avg_sup, avg_u, avg_ce, avg_dice = (run_sum / n_since_log).tolist()
                total_loss.update(avg_loss)
                writer.add_scalar('train/loss_all', avg_loss, iters)
                writer.add_scalar('train/lr', lr, iters)
                writer.add_scalar('train/loss_l', avg_sup, iters)
                writer.add_scalar('train/loss_u', avg_u, iters)
                a_bg = diag_sums.get('alpha_bg_mean', 0.0) / max(diag_steps, 1)
                e_ms = diag_sums.get('detox_eff_mass', 0.0) / max(diag_steps, 1)
                logger.info(
                    'Iters: %d/%d, loss: %.3f, l_sup: %.3f, l_u: %.4f, eff_mass: %.3f, alpha_bg: %.3f',
                    iter_num, total_iters, avg_loss, avg_sup, avg_u, e_ms, a_bg
                )
                run_sum = None
                n_since_log = 0

            if int(args.max_iterations) > 0 and iter_num >= int(args.max_iterations):
                stop_status = f'max_iterations={args.max_iterations}'
                break

        # Flush per-epoch adaptive distribution & detoxification stats
        if diag_steps > 0:
            drow = {'epoch': epoch, 'n_steps': diag_steps}
            for col in DETOX_CSV_COLS[2:]:
                drow[col] = round(diag_sums.get(col, 0.0) / diag_steps, 6)
            _append_csv_row(detox_csv_path, DETOX_CSV_COLS, drow)

        # Validation (always validate on the final target epoch as well)
        should_val = (
            (epoch >= start_val_epoch and (epoch % val_every == 0 or epoch == end_epoch_limit - 1))
            and not stop_status.startswith('max_iterations=')
        )
        mDice_val = mDice_ema_val = None
        mHD95_val = mHD95_ema_val = ''
        if should_val:
            run_hd95 = bool(args.compute_hd95) and _is_last_n_val_epochs(
                epoch, end_epoch_limit - 1, start_val_epoch, val_every)
            model.eval()
            val_out = evaluate_3d(valloader, model, cfg, ifdist=False, val_mode='model',
                                  compute_hd95=run_hd95, spacing=cfg.get('spacing', None))
            mDice, dice_class = val_out[0], val_out[1]
            mHD95 = val_out[3] if run_hd95 else None
            model.train()

            val_out_ema = evaluate_3d(valloader, model_ema, cfg, ifdist=False, val_mode='ema',
                                      compute_hd95=run_hd95, spacing=cfg.get('spacing', None))
            mDice_ema, dice_class_ema = val_out_ema[0], val_out_ema[1]
            mHD95_ema = val_out_ema[3] if run_hd95 else None

            for cls_idx, dice in enumerate(dice_class):
                class_name = CLASSES[cfg['dataset']][cls_idx]
                logger.info('*** Evaluation: Class [%d %s] Dice model: %.3f, ema: %.3f',
                            cls_idx + 1, class_name, dice, dice_class_ema[cls_idx])
                writer.add_scalar(f'eval/{class_name}_model_DICE', dice, epoch)
                writer.add_scalar(f'eval/{class_name}_ema_DICE', dice_class_ema[cls_idx], epoch)

            mDice_val = float(mDice.item())
            mDice_ema_val = float(mDice_ema.item())
            last_val_dice = mDice_val
            last_val_dice_ema = mDice_ema_val
            logger.info('*** Evaluation:  MeanDice model: %.4f, ema: %.4f', mDice_val, mDice_ema_val)
            writer.add_scalar('eval/mDice', mDice_val, epoch)
            writer.add_scalar('eval/mDICE_ema', mDice_ema_val, epoch)
            if run_hd95 and mHD95 is not None and mHD95_ema is not None:
                mHD95_val = round(float(mHD95.item()), 4)
                mHD95_ema_val = round(float(mHD95_ema.item()), 4)
                logger.info('*** Evaluation:  MeanHD95 model: %.3f, ema: %.3f', mHD95_val, mHD95_ema_val)

            is_best = (mDice_val >= pre_best_dice) or (mDice_ema_val >= pre_best_dice_ema)
            if mDice_val >= pre_best_dice:
                pre_best_dice = mDice_val
                best_epoch = epoch
            if mDice_ema_val >= pre_best_dice_ema:
                pre_best_dice_ema = mDice_ema_val
                best_epoch_ema = epoch

            _append_csv_row(val_csv_path, VAL_CSV_COLS, {
                'epoch': epoch, 'iter_num': iter_num,
                'model_mdice': round(mDice_val, 6), 'ema_mdice': round(mDice_ema_val, 6),
                'best_model_mdice': round(pre_best_dice, 6), 'best_ema_mdice': round(pre_best_dice_ema, 6),
                'model_mhd95': mHD95_val, 'ema_mhd95': mHD95_ema_val,
            })

        epoch_time_sec = time.time() - epoch_start_time
        throughput = (diag_steps * total_batch_size) / max(epoch_time_sec, 1e-6)
        peak_gpu_mem_gb = (torch.cuda.max_memory_allocated() / (1024 ** 3)) if torch.cuda.is_available() else 0.0
        overall_peak_mem_gb = max(overall_peak_mem_gb, peak_gpu_mem_gb)
        logger.info('Epoch %d summary: time=%.2fs, throughput=%.2f samples/s, peak_gpu_mem=%.2f GB',
                    epoch, epoch_time_sec, throughput, peak_gpu_mem_gb)

        checkpoint = {
            'seed': args.seed, 'loss_u_weight': args.loss_u_weight,
            'baseline': 'pure_fm_v2' if detox_spec.is_identity else 'modified_fm_v2',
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
            'rng_state': _capture_rng(),
            'detox_spec': detox_spec.to_dict(),
        }
        torch.save(checkpoint, latest_ckpt + '.tmp')
        os.replace(latest_ckpt + '.tmp', latest_ckpt)
        if epoch in fork_save_set:
            fork_p = os.path.join(cp_path, f'fork_ep{epoch}.pth')
            torch.save(checkpoint, fork_p)
            logger.info('*** Saved pure-FixMatch fork snapshot: %s', fork_p)

        if is_best and mDice_val is not None:
            log_best_checkpoint(
                logger,
                [
                    {'name': 'MeanDice model', 'value': mDice_val, 'fmt': '.4f'},
                    {'name': 'ema', 'value': mDice_ema_val, 'fmt': '.4f'},
                ],
            )
            torch.save({'model': model.state_dict(), 'model_ema': model_ema.state_dict()},
                       os.path.join(cp_path, f'ep{epoch}_m{mDice_val:.3f}_ema{mDice_ema_val:.3f}.pth'))

        # Update live summary JSON every epoch
        with open(summary_json_path+'.tmp', 'w') as fh:
            json.dump({
                'method': 'Pure_FixMatch_Detox',
                'exp': args.exp,
                'dataset': args.dataset,
                'seed': args.seed,
                'loss_u_weight': args.loss_u_weight,
                'status': 'running' if (epoch < end_epoch_limit - 1 and stop_status == 'completed') else stop_status,
                'final_epoch': epoch,
                'final_iter': iter_num,
                'final_mdice_model': last_val_dice,
                'final_mdice_ema': last_val_dice_ema,
                'best_mdice_model': pre_best_dice,
                'best_mdice_ema': pre_best_dice_ema,
                'best_epoch_model': best_epoch,
                'best_epoch_ema': best_epoch_ema,
                'wall_time_sec': time.time() - start_time,
                'peak_gpu_mem_gb': overall_peak_mem_gb,
                'total_params_m': total_params_m,
                'init_checkpoint': args.init_checkpoint,
                'fork_continue': bool(args.fork_continue),
                'detox_spec': detox_spec.to_dict(),
            }, fh, indent=2)
        os.replace(summary_json_path+'.tmp', summary_json_path)

        if stop_status.startswith('max_iterations='):
            logger.info('Stopped early due to %s at iter %d', stop_status, iter_num)
            break

    end_time = time.time()
    logger.info('Finished (%s) in %.2fs | Best EMA mDice: %.4f @ep%d | Final EMA mDice: %.4f',
                stop_status, end_time - start_time, pre_best_dice_ema, best_epoch_ema, last_val_dice_ema)
    writer.close()
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == '__main__':
    # 先选择数据集，再交给完整解析器处理 --help，避免只显示第一层参数。
    data_parser = dataset_parser()
    data_parser.add_argument('--cli_dataset', type=str, required=True)
    known_args, remaining_args = data_parser.parse_known_args()
    dataset_name = known_args.cli_dataset
    if dataset_name not in DATASET_CONFIGS:
        print(f'Error: {dataset_name} not found in DATASET_CONFIGS.')
        sys.exit(1)
    parser = get_parser(dataset_name)
    args = parser.parse_args(remaining_args)

    os.environ['CUDA_VISIBLE_DEVICES'] = os.environ.get('FM_ASSIGNED_UUID') or args.device.split(':')[-1]
    if not args.deterministic:
        cudnn.benchmark = True
        cudnn.deterministic = False
    else:
        cudnn.benchmark = False
        cudnn.deterministic = True

    SEED = int(args.seed)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    cfg = yaml.load(open(args.config, 'r'), Loader=yaml.Loader)
    cp_path = os.path.join(
        args.checkpoint_path,
        f'{METHOD_NAME}/Ep{cfg["epochs"]}bs{cfg["batch_size"]}_{cfg["dataset"]}_seed{args.seed}_label{args.labelnum}/thresh{cfg["conf_thresh"]}_{args.exp}'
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
    print('CUDA_VISIBLE_DEVICES', os.environ['CUDA_VISIBLE_DEVICES'], 'GPU', torch.cuda.get_device_name(0), flush=True)
    if any('triggermatch' in mod.lower() or mod.endswith('.tmv2') for mod in sys.modules):
        raise RuntimeError('Unexpected non-FixMatch module loaded')

    target_dir = os.path.join(cp_path, 'code')
    if os.path.exists(target_dir):
        target_dir = os.path.join(cp_path, 'code_resume_' + str(time.time_ns()))
    os.makedirs(target_dir, exist_ok=True)
    for item in ['utils', 'configs', 'models']:
        s = os.path.join(project_root, item)
        d = os.path.join(target_dir, item)
        if os.path.isdir(s):
            shutil.copytree(s, d, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    os.makedirs(os.path.join(target_dir, 'semi', 'experiments', 'common'), exist_ok=True)
    shutil.copy2(os.path.abspath(__file__), os.path.join(target_dir, 'semi', 'FixMatch_detox.py'))
    shutil.copy2(os.path.join(project_root, 'semi', 'experiments', 'common', 'voxel_detox.py'),
                 os.path.join(target_dir, 'semi', 'experiments', 'common', 'voxel_detox.py'))

    main(args, cfg, save_path, cp_path)
