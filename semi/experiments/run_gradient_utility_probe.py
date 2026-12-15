# Phase 3 — gradient mechanism probe (task book §5).
#
# STATIC checkpoint probe: no optimizer.step, no parameter updates, no
# dataloader RNG side effects on training (there is no training). For each
# sampled batch it computes, on ONE shared forward graph via
# torch.autograd.grad (param .grad is never touched — the probe cannot
# pollute anything):
#   g_L_full     gradient of the current MASKED supervised loss
#   g_L_unmasked gradient of the same loss with mask removed (w=ones)
#   g_L_c        per-class labelled CE gradient (GT voxels of class c only)
#   g_U_c        per-class U gradient (selected pseudo-label==c entries,
#                /valid_u.sum() normalization preserved)
#   g_ref_c      GT reference gradient of class c on a FIXED diagnostic
#                labelled batch (deterministic first-N train_l cases; never
#                val/test data)
# and reports cosine / norms / dot products. BN running stats are frozen by
# evaluating in eval() mode (documented: probe gradients are eval-mode).
#
# grad_scope must match the real parameter name prefixes of unet_3D_wtcls
# (encoder.* / decoder.* / classifier.*) — anything else fails fast.
#
# Usage:
#   python semi/experiments/run_gradient_utility_probe.py --cli_dataset FLARE10 \
#     --init_checkpoint <.../latest.pth> --grad_batches 32 --grad_scope head \
#     --device cuda:0 --checkpoint_path .../TM_Mechanism_V2 --exp gradprobe
import argparse
import json
import logging
import os
import pprint
import random
import sys

import numpy as np
import torch
import yaml
from copy import deepcopy

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from semi.experiments.common import masks as M
from semi.experiments.common import statistics as st
from semi.experiments.common import tmv2
from semi.experiments.common.checkpoints import (assert_output_checkpoint_isolated,
                                                 load_tmv2_run)
from semi.experiments.common.logging_io import CsvWriter
from semi.experiments.common.protocol import (effective_args, ensure_fresh_dir,
                                              git_state, validate_dataset)
from semi.experiments.common.supervised_loss_adapter import build_u_selection
from semi.experiments.common.train_core import add_research_args

from utils.efficient import SemiOrgan  # noqa: E402
from models.model import unet_3D_wtcls  # noqa: E402
from utils.datasets import DATASET_CONFIGS  # noqa: E402
from utils.util import init_log  # noqa: E402

GRAD_SCOPES = ('all', 'encoder', 'decoder', 'head')


def add_grad_args(parser):
    g = parser.add_argument_group('gradient probe')
    g.add_argument('--grad_batches', type=int, default=16,
                   help='Number of sampled training batches.')
    g.add_argument('--grad_every', type=int, default=1,
                   help='Unused here (static probe samples every batch until '
                        '--grad_batches); kept for CLI symmetry.')
    g.add_argument('--grad_scope', type=str, default='head',
                   choices=list(GRAD_SCOPES),
                   help="Parameter subset: head=classifier conv (cheap), "
                        "encoder/decoder=UNet halves, all=everything (heavy).")
    g.add_argument('--diagnostic_batches', type=int, default=1,
                   help='Fixed labelled batches used as the GT reference set '
                        '(first-N of train_l, deterministic).')
    g.add_argument('--probe_classes', type=str, nargs='+', default=None,
                   help='Restrict per-class gradients to these names/ids '
                        '(default: all foreground).')
    return parser


def select_grad_params(model, scope):
    """Map scope -> parameter list using real name prefixes; unknown -> fail."""
    named = list(model.named_parameters())
    if scope == 'all':
        return [p for _, p in named]
    prefix = {'encoder': 'encoder.', 'decoder': 'decoder.',
              'head': 'classifier.'}[scope]
    params = [p for n, p in named if n.startswith(prefix)]
    if not params:
        raise ValueError(
            f'grad_scope={scope!r} matched no parameters; available prefixes: '
            f'{sorted({n.split(".")[0] for n, _ in named})}')
    return params


def flat_grad(loss, params):
    gs = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
    parts = [(g if g is not None else torch.zeros_like(p))
             for g, p in zip(gs, params)]
    return torch.cat([p.reshape(-1) for p in parts]).detach()


def cos(a, b):
    denom = float(a.norm()) * float(b.norm())
    return float(a @ b / denom) if denom > 0 else float('nan')


def class_ce(logits, target, cid, ignore_index=255):
    """Mean CE over GT voxels of class cid (diagnostic per-class loss)."""
    mask = target == cid
    if not bool(mask.any()):
        return logits.sum() * 0.0
    return torch.nn.functional.cross_entropy(
        logits[mask.unsqueeze(1).expand_as(logits)].reshape(-1, logits.shape[1]),
        target[mask])


def class_u_ce(logits, pseudo, conf, valid_u, conf_thresh, cid):
    """U CE restricted to selected pseudo-label==cid entries, /valid_u.sum()
    (numerator-only restriction; denominator contract preserved)."""
    selected, _ = build_u_selection(conf, pseudo, valid_u, conf_thresh)
    m = selected & (pseudo == cid)
    if not bool(m.any()):
        return logits.sum() * 0.0
    b = m.unsqueeze(1).expand_as(logits)
    ce = torch.nn.functional.cross_entropy(
        logits[b].reshape(-1, logits.shape[1]), pseudo[m], reduction='sum')
    return ce / valid_u.sum().clamp_min(1)


def main():
    data_parser = argparse.ArgumentParser(description='datasets')
    data_parser.add_argument('--cli_dataset', type=str)
    known, remaining = data_parser.parse_known_args()
    if known.cli_dataset not in DATASET_CONFIGS:
        print(f'Error: {known.cli_dataset} not found in configs.')
        sys.exit(1)
    parser = tmv2.get_parser(known.cli_dataset)
    parser = add_research_args(parser)
    parser = add_grad_args(parser)
    args = parser.parse_args(remaining)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    os.environ['CUDA_VISIBLE_DEVICES'] = args.device.split(':')[-1]
    cfg = yaml.load(open(args.config, 'r'), Loader=yaml.Loader)
    nclass = int(cfg['nclass'])
    split_info = validate_dataset(known.cli_dataset, cfg, args.labelnum, args.num,
                       base_dir=getattr(args, 'base_dir', None))
    if not args.init_checkpoint or not os.path.exists(args.init_checkpoint):
        raise SystemExit('--init_checkpoint <existing checkpoint> required.')

    from semi.experiments.common.protocol import aligned_cp_path
    out_dir = aligned_cp_path(args.checkpoint_path, 'run_gradient_utility_probe',
                              cfg, args,
                              args.exp or f'gradprobe_{known.cli_dataset}_seed{args.seed}')
    ensure_fresh_dir(out_dir, resume=True)  # grad probe is idempotent: overwrite ok
    assert_output_checkpoint_isolated(out_dir)
    logger = init_log('gradprobe', logging.INFO, os.path.join(out_dir, 'probe.log'))
    logger.propagate = 0

    model = unet_3D_wtcls(in_chns=1, class_num=nclass).cuda()
    ema_probe = unet_3D_wtcls(in_chns=1, class_num=nclass).cuda()
    fork = load_tmv2_run(args.init_checkpoint, model=model, model_ema=ema_probe,
                         nclass=nclass, logger=logger)
    if fork['trigger_state'] is None:
        raise SystemExit('checkpoint lacks trigger_state.')
    trigger_state = fork['trigger_state']
    mastered = trigger_state['mastered'].clone()

    params = select_grad_params(model, args.grad_scope)
    logger.info('grad_scope=%s -> %d tensors (%d params)',
                args.grad_scope, len(params), sum(p.numel() for p in params))

    from utils.classes import CLASSES
    names = CLASSES.get(cfg['dataset'], [])
    if args.probe_classes:
        ids = []
        for tok in args.probe_classes:
            ids.append(int(tok) if tok.isdigit()
                       else next(i + 1 for i, n in enumerate(names)
                                 if n.strip().lower() == tok.strip().lower()))
        class_ids = sorted(set(ids))
    else:
        class_ids = list(range(1, nclass))

    trainset_l = SemiOrgan('train_l', args, cfg['crop_size'])
    trainset_u = SemiOrgan('train_u', args, cfg['crop_size'])
    if len(trainset_l) < 1:
        raise SystemExit('train_l is empty; gradient probe needs labelled batches')
    # NOTE: sample batches cycle train_l with modulo indexing, so a small
    # labelled split is fine (SYP2 has 2 cases).

    # FIXED diagnostic labelled batches (deterministic first-N; train_l only)
    diag_batches = []
    for k in range(int(args.diagnostic_batches)):
        img, msk = trainset_l[k % len(trainset_l)]
        diag_batches.append((img.unsqueeze(0).cuda(), msk.unsqueeze(0).cuda()))

    model.eval()  # BN stats frozen; no state mutation anywhere in this probe

    csv = CsvWriter(os.path.join(out_dir, 'grad_probe.csv'), [
        'batch_idx', 'class_id', 'class_name', 'mastered',
        'cos_gL_gU', 'cos_gLmasked_gLunmasked',
        'norm_gL_c', 'norm_gU_c', 'norm_gref_c',
        'cos_gLc_grefc', 'cos_gUc_grefc', 'cos_gLc_gUc',
        'u_selected_c', 'gt_vox_c',
    ])
    per_batch = []
    for b in range(int(args.grad_batches)):
        img_l, msk_l = trainset_l[b % len(trainset_l)]
        idx_u = (b * 3) % len(trainset_u)
        smp_u = trainset_u[idx_u]
        img_w, img_s, ignore = smp_u[0], smp_u[1], smp_u[2]
        img_l, msk_l = img_l.unsqueeze(0).cuda(), msk_l.unsqueeze(0).cuda()
        img_w = img_w.unsqueeze(0).cuda()
        img_s = img_s.unsqueeze(0).cuda()
        ignore = ignore.unsqueeze(0).cuda()

        with torch.no_grad():
            teacher_logits = ema_probe(img_l)
            probs = teacher_logits.softmax(dim=1)
            conf_l, pred_l = probs.max(dim=1)
            pred_u_w = ema_probe(img_w)
            conf_u, pseudo_u = pred_u_w.softmax(dim=1).max(dim=1)

        pred_l = model(img_l)
        pred_u_s = model(img_s)

        w_masked, _ = M.mask_weight_tm2(
            msk_l, mastered, conf_l, pred_l, args.mastered_mask_mode,
            args.mastered_mask_conf_thresh, nclass)
        from semi.experiments.common.supervised_loss_adapter import weighted_supervised_loss
        ce_m, dice_m, _ = weighted_supervised_loss(pred_l, msk_l, w_masked)
        ce_u, dice_u, _ = weighted_supervised_loss(
            pred_l, msk_l, torch.ones_like(msk_l, dtype=torch.float32))
        g_L_masked = flat_grad((ce_m + dice_m) / 2, params)
        g_L_unmasked = flat_grad((ce_u + dice_u) / 2, params)

        valid_u = ignore != 255
        sel_u, _ = build_u_selection(conf_u, pseudo_u, valid_u,
                                     float(cfg['conf_thresh']))
        u_map = torch.nn.functional.cross_entropy(pred_u_s, pseudo_u,
                                                  reduction='none')
        L_u_full = (u_map * sel_u).sum() / valid_u.sum().clamp_min(1)
        g_U_full = flat_grad(L_u_full, params)

        diag_img, diag_msk = diag_batches[b % len(diag_batches)]
        pred_diag = model(diag_img)

        for cid in class_ids:
            L_c = class_ce(pred_l, msk_l, cid)
            U_c = class_u_ce(pred_u_s, pseudo_u, conf_u, valid_u,
                             float(cfg['conf_thresh']), cid)
            L_ref = class_ce(pred_diag, diag_msk, cid)
            gL_c = flat_grad(L_c, params)
            gU_c = flat_grad(U_c, params)
            gref_c = flat_grad(L_ref, params)
            cname = names[cid - 1] if cid - 1 < len(names) else f'class{cid}'
            row = dict(
                batch_idx=b, class_id=cid, class_name=cname,
                mastered=int(bool(mastered[cid])),
                cos_gL_gU=cos(g_L_masked, g_U_full),
                cos_gLmasked_gLunmasked=cos(g_L_masked, g_L_unmasked),
                norm_gL_c=float(gL_c.norm()), norm_gU_c=float(gU_c.norm()),
                norm_gref_c=float(gref_c.norm()),
                cos_gLc_grefc=cos(gL_c, gref_c),
                cos_gUc_grefc=cos(gU_c, gref_c),
                cos_gLc_gUc=cos(gL_c, gU_c),
                u_selected_c=int((sel_u & (pseudo_u == cid)).sum().item()),
                gt_vox_c=int((msk_l == cid).sum().item()),
            )
            csv.row(**row)
            per_batch.append(row)
        logger.info('batch %d/%d done', b + 1, args.grad_batches)

    csv.flush()
    # aggregate: mastered vs non-mastered alignment summary
    summary = {'grad_scope': args.grad_scope, 'batches': args.grad_batches,
               'init_checkpoint': args.init_checkpoint,
               'init_epoch': fork['epoch'], 'note':
               'first-order local evidence at a static checkpoint; not '
               'finite-step utility (see Phase-2 probes for that)'}
    for group, key in (('mastered', True), ('non_mastered', False)):
        rows = [r for r in per_batch if r['mastered'] == int(key)
                and np.isfinite(r['cos_gLc_grefc'])]
        if rows:
            summary[group] = {
                'n': len(rows),
                'mean_cos_gLc_grefc': float(np.mean([r['cos_gLc_grefc'] for r in rows])),
                'mean_cos_gUc_grefc': float(np.mean([r['cos_gUc_grefc'] for r in rows])),
                'mean_norm_gL_c': float(np.mean([r['norm_gL_c'] for r in rows])),
                'mean_norm_gU_c': float(np.mean([r['norm_gU_c'] for r in rows])),
            }
    with open(os.path.join(out_dir, 'grad_probe_summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(out_dir, 'source_sha.txt'), 'w') as f:
        f.write(str(git_state()) + '\n')
    print(pprint.pformat(summary))


if __name__ == '__main__':
    main()
