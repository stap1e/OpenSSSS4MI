# -*- coding: utf-8 -*-
"""Clean post-21d7275 FixMatch / pure-U / pure-L trainer for AMOS240 erosion & stress-test anchors.

Matches semi/FixMatch.py (post-21d7275 fixed DiceLoss, AdamW lr=0.1 wd=1e-3, poly-0.9 over
total_epochs=150, EMA min(1-1/(iters+1), 0.996), fixed valid_u denominator) while adding:
  - Explicit --mode {fixmatch, u_only, l_only}
  - Explicit --start_epoch / --end_epoch / --total_epochs / --save_epochs
  - Optional --init_ckpt (restores model, model_ema, and optionally optimizer)
  - Motivation6-compatible checkpoint filenames (ep{E}_m{D:.3f}_ema{Ema:.3f}.pth + latest.pth)
    so probe_foreground_erosion.py and probe_train_h5.py discover trajectories directly.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import random
import shutil
import sys
import time
from copy import deepcopy
from types import SimpleNamespace
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import ConcatDataset, DataLoader
import yaml

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(_SCRIPT_DIR, '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)
if _SCRIPT_DIR not in sys.path:
    sys.path.append(_SCRIPT_DIR)

from models.model import kaiming_normal_init_weight, unet_3D_wtcls
from probe_foreground_erosion import (
    load_h5_volumes,
    read_split_txt,
    sliding_window_infer_compact,
)
from utils.classes import CLASSES
from utils.datasets import DATASET_CONFIGS
from utils.efficient import SemiOrgan, TwoStreamBatchSampler, mix_collate_fn
from utils.util import DiceLoss


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(min(4, os.cpu_count() or 4))


def parse_int_set(spec: str) -> Set[int]:
    out: Set[int] = set()
    for tok in (spec or '').split(','):
        tok = tok.strip()
        if tok:
            out.add(int(tok))
    return out


def compute_clean_fixmatch_step(
    model: nn.Module,
    model_ema: nn.Module,
    mode: str,
    criterion_l: nn.Module,
    criterion_u: nn.Module,
    diceloss: nn.Module,
    conf_thresh: float,
    loss_u_weight: float,
    img_x: Optional[torch.Tensor] = None,
    mask_x: Optional[torch.Tensor] = None,
    img_w: Optional[torch.Tensor] = None,
    img_s: Optional[torch.Tensor] = None,
    ignore_mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Exact post-21d7275 semi/FixMatch.py step for mode in {fixmatch, u_only, l_only}."""
    if mode not in ('fixmatch', 'u_only', 'l_only'):
        raise ValueError(f'Unsupported mode: {mode}')

    dev = next(model.parameters()).device
    zero = torch.zeros((), device=dev)

    use_l = mode in ('fixmatch', 'l_only')
    use_u = mode in ('fixmatch', 'u_only')

    if use_l:
        if img_x is None or mask_x is None:
            raise ValueError('Labeled batch required for fixmatch / l_only mode')
        pred_l = model(img_x)
        loss_dice = diceloss(pred_l, mask_x)
        loss_ce = criterion_l(pred_l, mask_x)
        loss_l = 0.5 * (loss_ce + loss_dice)
    else:
        loss_dice = zero
        loss_ce = zero
        loss_l = zero

    if use_u:
        if img_w is None or img_s is None or ignore_mask is None:
            raise ValueError('Unlabeled batch required for fixmatch / u_only mode')
        with torch.no_grad():
            pred_u_w = model_ema(img_w).detach()
            probs_u_w = F.softmax(pred_u_w, dim=1)
            conf_u_w, mask_u_w = probs_u_w.max(dim=1)
        pred_u_s = model(img_s)
        valid_u = ignore_mask != 255
        selected_u = (conf_u_w >= conf_thresh) & valid_u
        denom = torch.clamp(valid_u.sum(), min=1)
        loss_u_map = criterion_u(pred_u_s, mask_u_w)
        loss_u = (loss_u_map * selected_u).sum() / denom
        sel_fg = ((mask_u_w > 0) & selected_u).sum().float() / denom.float()
        sel_bg = ((mask_u_w == 0) & selected_u).sum().float() / denom.float()
    else:
        loss_u = zero
        sel_fg = zero
        sel_bg = zero

    total_loss = loss_l + float(loss_u_weight) * loss_u
    stats = {
        'loss': total_loss.detach(),
        'loss_l': loss_l.detach(),
        'loss_ce': loss_ce.detach(),
        'loss_dice': loss_dice.detach(),
        'loss_u': loss_u.detach(),
        'sel_fg': sel_fg.detach(),
        'sel_bg': sel_bg.detach(),
    }
    return total_loss, stats


@torch.inference_mode()
def evaluate_mdice_compact(
    model: nn.Module,
    val_vols: Sequence[Tuple[str, torch.Tensor, torch.Tensor]],
    nclass: int,
    patch_size: Sequence[int],
    device: torch.device,
    patch_batch_size: int = 4,
) -> Tuple[float, List[float]]:
    """OOM-proof sliding-window validation matching evaluate_3d foreground macro Dice."""
    was_training = model.training
    model.eval()
    per_cls_sum = np.zeros(nclass - 1, dtype=np.float64)
    n_cases = max(len(val_vols), 1)
    for _, img_cpu, mask_cpu in val_vols:
        prob_vol, _, _, _ = sliding_window_infer_compact(
            model,
            img_cpu=img_cpu,
            mask_cpu=mask_cpu,
            nclass=nclass,
            patch_size=patch_size,
            device=device,
            patch_batch_size=patch_batch_size,
        )
        pred = prob_vol.argmax(dim=0).cpu().numpy().astype(np.uint8)
        gt = mask_cpu.numpy().astype(np.uint8)
        for c in range(1, nclass):
            p_c = pred == c
            g_c = gt == c
            inter = int(np.logical_and(p_c, g_c).sum())
            denom = int(p_c.sum()) + int(g_c.sum())
            dice_c = (2.0 * inter / denom) if denom > 0 else 0.0
            per_cls_sum[c - 1] += dice_c
        del prob_vol, pred
    if was_training:
        model.train()
    per_cls = (per_cls_sum / n_cases).tolist()
    return float(np.mean(per_cls)), per_cls


def save_checkpoint(
    path: str,
    model: nn.Module,
    model_ema: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    iter_num: int,
    meta: Dict[str, object],
) -> None:
    payload = {
        'epoch': int(epoch),
        'iter_num': int(iter_num),
        'model': model.state_dict(),
        'model_ema': model_ema.state_dict(),
        'optimizer': optimizer.state_dict(),
        'meta': meta,
    }
    tmp = path + '.tmp'
    torch.save(payload, tmp)
    os.replace(tmp, path)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description='Clean post-21d7275 FixMatch / u_only / l_only trainer')
    p.add_argument('--dataset', type=str, default='AMOS240', choices=list(DATASET_CONFIGS.keys()))
    p.add_argument('--mode', type=str, default='fixmatch', choices=['fixmatch', 'u_only', 'l_only'])
    p.add_argument('--device', type=str, default='cuda:0')
    p.add_argument('--out_dir', type=str, required=True)
    p.add_argument('--init_ckpt', type=str, default='')
    p.add_argument('--load_optimizer', action='store_true', default=True)
    p.add_argument('--no_load_optimizer', action='store_false', dest='load_optimizer')
    p.add_argument('--copy_anchor_to_outdir', action='store_true', default=True)
    p.add_argument('--no_copy_anchor', action='store_false', dest='copy_anchor_to_outdir')
    p.add_argument('--start_epoch', type=int, default=0)
    p.add_argument('--end_epoch', type=int, default=89)
    p.add_argument('--total_epochs', type=int, default=150)
    p.add_argument('--loss_u_weight', type=float, default=1.0)
    p.add_argument('--seed', type=int, default=2026)
    p.add_argument('--save_epochs', type=str, default='29,59,89')
    p.add_argument('--val_epochs', type=str, default='29,59,89')
    p.add_argument('--num_workers', type=int, default=4)
    p.add_argument('--patch_batch_size', type=int, default=4)
    p.add_argument('--resume', action='store_true', default=True)
    p.add_argument('--no_resume', action='store_false', dest='resume')
    p.add_argument('--max_iters_per_epoch', type=int, default=0)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    ds_cfg = DATASET_CONFIGS[args.dataset]
    cfg_path = os.path.join(project_root, ds_cfg['config'].lstrip('./'))
    with open(cfg_path, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)

    os.makedirs(args.out_dir, exist_ok=True)
    seed_everything(args.seed)
    device = torch.device(args.device)
    if device.type == 'cuda':
        torch.cuda.set_device(device)
        cudnn.benchmark = True

    nclass = int(cfg['nclass'])
    class_names = list(CLASSES[cfg['dataset']])
    val_patch_size = tuple(int(x) for x in cfg['val_patch_size'])
    conf_thresh = float(cfg['conf_thresh'])
    bs = int(cfg['batch_size'])

    save_epochs = parse_int_set(args.save_epochs)
    save_epochs.add(int(args.end_epoch))
    val_epochs = parse_int_set(args.val_epochs)
    val_epochs.update(save_epochs)

    # Optionally copy anchor ep{N}_*.pth into out_dir for Motivation6-style trajectory discovery
    if args.init_ckpt and args.copy_anchor_to_outdir and os.path.isfile(args.init_ckpt):
        dst_anchor = os.path.join(args.out_dir, os.path.basename(args.init_ckpt))
        if not os.path.exists(dst_anchor):
            shutil.copy2(args.init_ckpt, dst_anchor)
            print(f'[anchor] Copied {args.init_ckpt} -> {dst_anchor}', flush=True)

    # Build model + EMA + optimizer
    model = unet_3D_wtcls(in_chns=1, class_num=nclass).to(device)
    model = kaiming_normal_init_weight(model).to(device)
    model_ema = deepcopy(model).to(device)
    model_ema.eval()
    for p in model_ema.parameters():
        p.requires_grad = False

    optimizer = AdamW(
        params=model.parameters(),
        lr=float(cfg['lr']),
        betas=(0.9, 0.999),
        weight_decay=0.001,
    )
    criterion_l = nn.CrossEntropyLoss(ignore_index=255).to(device)
    criterion_u = nn.CrossEntropyLoss(reduction='none').to(device)
    diceloss = DiceLoss(nclass).to(device)

    start_epoch = int(args.start_epoch)
    iter_num = 0
    latest_path = os.path.join(args.out_dir, 'latest.pth')

    if args.resume and os.path.isfile(latest_path):
        ckpt = torch.load(latest_path, map_location='cpu', weights_only=False)
        model.load_state_dict(ckpt['model'])
        model_ema.load_state_dict(ckpt['model_ema'])
        if 'optimizer' in ckpt:
            optimizer.load_state_dict(ckpt['optimizer'])
        start_epoch = int(ckpt['epoch']) + 1
        iter_num = int(ckpt.get('iter_num', 0))
        print(f'[resume] Resumed from {latest_path} -> next epoch={start_epoch} iter_num={iter_num}', flush=True)
    elif args.init_ckpt:
        ckpt = torch.load(args.init_ckpt, map_location='cpu', weights_only=False)
        if 'model' in ckpt:
            model.load_state_dict(ckpt['model'])
        elif 'model_ema' in ckpt:
            model.load_state_dict(ckpt['model_ema'])
        if 'model_ema' in ckpt:
            model_ema.load_state_dict(ckpt['model_ema'])
        else:
            model_ema.load_state_dict(model.state_dict())
        if args.load_optimizer and 'optimizer' in ckpt:
            optimizer.load_state_dict(ckpt['optimizer'])
        iter_num = int(ckpt.get('iter_num', 0))
        print(f'[init] Loaded {args.init_ckpt} (opt={args.load_optimizer and "optimizer" in ckpt}, start_epoch={start_epoch})', flush=True)

    # Persist effective config for full provenance
    meta = {
        'dataset': args.dataset,
        'base_dir': ds_cfg['base_dir'],
        'labelnum': ds_cfg['labelnum'],
        'num': ds_cfg['num'],
        'mode': args.mode,
        'loss_u_weight': float(args.loss_u_weight),
        'conf_thresh': conf_thresh,
        'seed': int(args.seed),
        'start_epoch': int(args.start_epoch),
        'end_epoch': int(args.end_epoch),
        'total_epochs': int(args.total_epochs),
        'init_ckpt': args.init_ckpt,
        'post_21d7275_fixed_diceloss': True,
        'nclass': nclass,
        'cfg': cfg,
    }
    with open(os.path.join(args.out_dir, 'config_effective.json'), 'w', encoding='utf-8') as f:
        json.dump(meta, f, indent=2)

    if start_epoch > int(args.end_epoch):
        print(f'[done] Already finished up to epoch {args.end_epoch}.', flush=True)
        return

    # Datasets & loaders
    ds_args = SimpleNamespace(
        base_dir=ds_cfg['base_dir'],
        labelnum=ds_cfg['labelnum'],
        num=ds_cfg['num'],
    )
    use_l = args.mode in ('fixmatch', 'l_only')
    use_u = args.mode in ('fixmatch', 'u_only')

    if use_l and use_u:
        trainset_u = SemiOrgan('train_u', ds_args, cfg['crop_size'])
        trainset_l = SemiOrgan('train_l', ds_args, cfg['crop_size'])
        train_dataset = ConcatDataset([trainset_l, trainset_u])
        labeled_idxs = list(range(0, len(trainset_l)))
        unlabeled_idxs = list(range(len(trainset_l), len(trainset_l) + len(trainset_u)))
        batch_sampler = TwoStreamBatchSampler(
            primary_indices=unlabeled_idxs,
            secondary_indices=labeled_idxs,
            batch_size=bs * 2,
            secondary_batch_size=bs,
        )
        trainloader = DataLoader(
            train_dataset,
            batch_sampler=batch_sampler,
            num_workers=args.num_workers,
            pin_memory=True,
            persistent_workers=args.num_workers > 0,
            collate_fn=mix_collate_fn,
        )
    elif use_u:
        trainset_u = SemiOrgan('train_u', ds_args, cfg['crop_size'])
        trainloader = DataLoader(
            trainset_u,
            batch_size=bs,
            shuffle=True,
            drop_last=True,
            num_workers=args.num_workers,
            pin_memory=True,
            persistent_workers=args.num_workers > 0,
        )
    else:
        # Pure supervised control matched to 300 iters/epoch (same iters/epoch as FixMatch)
        trainset_l = SemiOrgan('train_l', ds_args, cfg['crop_size'])
        iters_target = int(ds_cfg['num']) // bs
        # Tile train_l deterministically via RandomSampler replacement to match iters_target * bs
        sampler = torch.utils.data.RandomSampler(
            trainset_l, replacement=True, num_samples=iters_target * bs
        )
        trainloader = DataLoader(
            trainset_l,
            batch_size=bs,
            sampler=sampler,
            drop_last=True,
            num_workers=args.num_workers,
            pin_memory=True,
            persistent_workers=args.num_workers > 0,
        )

    iters_per_epoch = len(trainloader)
    total_iters = iters_per_epoch * int(args.total_epochs)
    print(
        f'=== Clean Trainer: dataset={args.dataset} mode={args.mode} device={args.device} '
        f'ep={start_epoch}..{args.end_epoch}/{args.total_epochs} lu={args.loss_u_weight} '
        f'iters/ep={iters_per_epoch} total_iters={total_iters} ===',
        flush=True,
    )

    val_names = read_split_txt(ds_cfg['base_dir'], 'val')
    val_vols = load_h5_volumes(ds_cfg['base_dir'], val_names, subdir='labeled_h5')
    print(f'[val] Preloaded {len(val_vols)} validation volumes.', flush=True)

    model_params = list(model.parameters())
    ema_params = list(model_ema.parameters())
    model_buffers = list(model.buffers())
    ema_buffers = list(model_ema.buffers())

    csv_path = os.path.join(args.out_dir, 'metrics.csv')
    t_all = time.time()

    for epoch in range(start_epoch, int(args.end_epoch) + 1):
        ep_t0 = time.time()
        model.train()
        sums = {k: 0.0 for k in ('loss', 'loss_l', 'loss_ce', 'loss_dice', 'loss_u', 'sel_fg', 'sel_bg')}
        n_steps = 0
        lr = float(cfg['lr'])

        for i, batch in enumerate(trainloader):
            if args.max_iters_per_epoch > 0 and i >= args.max_iters_per_epoch:
                break
            iters = epoch * iters_per_epoch + i
            lr = float(cfg['lr']) * ((1.0 - iters / float(total_iters)) ** 0.9)
            optimizer.param_groups[0]['lr'] = lr

            img_x = mask_x = img_w = img_s = ignore_mask = None
            if use_l and use_u:
                (img_x, mask_x), (img_w, img_s, ignore_mask, _) = batch
            elif use_u:
                img_w, img_s, ignore_mask, _ = batch
            else:
                img_x, mask_x = batch

            if img_x is not None:
                img_x = img_x.to(device, non_blocking=True)
                mask_x = mask_x.to(device, non_blocking=True)
            if img_w is not None:
                img_w = img_w.to(device, non_blocking=True)
                img_s = img_s.to(device, non_blocking=True)
                ignore_mask = ignore_mask.to(device, non_blocking=True)

            loss, st = compute_clean_fixmatch_step(
                model=model,
                model_ema=model_ema,
                mode=args.mode,
                criterion_l=criterion_l,
                criterion_u=criterion_u,
                diceloss=diceloss,
                conf_thresh=conf_thresh,
                loss_u_weight=args.loss_u_weight,
                img_x=img_x,
                mask_x=mask_x,
                img_w=img_w,
                img_s=img_s,
                ignore_mask=ignore_mask,
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            iter_num += 1

            ema_ratio = min(1.0 - 1.0 / (iters + 1.0), 0.996)
            with torch.no_grad():
                torch._foreach_mul_(ema_params, ema_ratio)
                torch._foreach_add_(ema_params, model_params, alpha=1.0 - ema_ratio)
                if ema_buffers:
                    torch._foreach_mul_(ema_buffers, ema_ratio)
                    torch._foreach_add_(ema_buffers, model_buffers, alpha=1.0 - ema_ratio)

            for k in sums:
                sums[k] += float(st[k].item())
            n_steps += 1

        denom = max(n_steps, 1)
        avgs = {k: sums[k] / denom for k in sums}
        ep_sec = time.time() - ep_t0

        # Always save latest.pth for safe resume
        save_checkpoint(latest_path, model, model_ema, optimizer, epoch, iter_num, meta)

        mdice_m = float('nan')
        mdice_ema = float('nan')
        val_sec = 0.0
        if epoch in val_epochs:
            vt0 = time.time()
            torch.cuda.empty_cache()
            mdice_m, _ = evaluate_mdice_compact(model, val_vols, nclass, val_patch_size, device, args.patch_batch_size)
            mdice_ema, per_cls_ema = evaluate_mdice_compact(model_ema, val_vols, nclass, val_patch_size, device, args.patch_batch_size)
            val_sec = time.time() - vt0
            torch.cuda.empty_cache()
            if epoch in save_epochs:
                ep_path = os.path.join(args.out_dir, f'ep{epoch}_m{mdice_m:.3f}_ema{mdice_ema:.3f}.pth')
                save_checkpoint(ep_path, model, model_ema, optimizer, epoch, iter_num, meta)
                print(f'  [saved] {ep_path}', flush=True)

        row = {
            'epoch': epoch,
            'lr': round(lr, 6),
            'loss': round(avgs['loss'], 5),
            'loss_l': round(avgs['loss_l'], 5),
            'loss_ce': round(avgs['loss_ce'], 5),
            'loss_dice': round(avgs['loss_dice'], 5),
            'loss_u': round(avgs['loss_u'], 5),
            'sel_fg': round(avgs['sel_fg'], 5),
            'sel_bg': round(avgs['sel_bg'], 5),
            'mdice_m': '' if np.isnan(mdice_m) else round(mdice_m, 5),
            'mdice_ema': '' if np.isnan(mdice_ema) else round(mdice_ema, 5),
            'ep_sec': round(ep_sec, 1),
            'val_sec': round(val_sec, 1),
        }
        write_hdr = not os.path.exists(csv_path)
        with open(csv_path, 'a', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=list(row.keys()))
            if write_hdr:
                w.writeheader()
            w.writerow(row)

        val_str = f' | val m={mdice_m:.4f} ema={mdice_ema:.4f} ({val_sec:.1f}s)' if not np.isnan(mdice_ema) else ''
        print(
            f"[ep {epoch:3d}/{args.end_epoch}] lr={lr:.5f} L={avgs['loss_l']:.4f} "
            f"(ce={avgs['loss_ce']:.4f} dice={avgs['loss_dice']:.4f}) U={avgs['loss_u']:.4f} "
            f"selFG={avgs['sel_fg']*100:.2f}% selBG={avgs['sel_bg']*100:.2f}% ({ep_sec:.1f}s){val_str}",
            flush=True,
        )

    print(f'[done] {args.mode} finished in {time.time() - t_all:.1f}s -> {args.out_dir}', flush=True)
    gc.collect()


if __name__ == '__main__':
    main()
