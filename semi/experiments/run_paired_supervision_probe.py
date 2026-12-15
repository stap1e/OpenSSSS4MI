# Phase 2 — L/U marginal utility, forgetting, restore counterfactuals
# (task book §4).
#
# Forks a REAL checkpoint (student + EMA + optimizer + trigger_state + epoch/
# iter bookkeeping) into paired branches:
#   factorial mode: (L_positive in {on,off}) x (U_positive in {on,off}) for the
#     probe classes; everything else identical.
#       L-off  = target class's GT-positive loss positions removed from the
#                supervised branch (voxel weight 0; logits NOT frozen)
#       U-off  = teacher pseudo-label==target-class & selected entries removed
#                from the U NUMERATOR; denominator stays valid_u.sum()
#   restore mode: branches restore the target classes' GT supervision after
#     --restore_delay_steps in {0, short, long, never}; controller frozen by
#     default so branches cannot self-restore.
#
# Pairing fairness: RNG snapshot at the fork + recorded/replayed case-ID stream
# (first branch records, the rest replay) + loader_workers=0 -> 'exact_replay';
# otherwise 'approximate_matched_finetuning'. Old checkpoints are NEVER exact
# trajectory continuations (no RNG state) — recorded in branch_manifest.json.
#
# Estimands (statistics.interaction_estimands): D00/D01/D10/D11 -> G_L, G_U,
# Interaction, MaskAdvantage, MaintenanceGain; Forgetting per class.
#
# Usage:
#   python semi/experiments/run_paired_supervision_probe.py --cli_dataset SYP2 \
#     --init_checkpoint <.../latest.pth> --probe_classes Liver Spleen Pancreas \
#     --probe_mode factorial --probe_steps 60 --probe_epochs 3 \
#     --device cuda:0 --checkpoint_path .../TM_Mechanism_V2 --exp srcfactorial
import argparse
import json
import logging
import os
import pprint
import random
import sys
import time

import numpy as np
import torch
import yaml
from copy import deepcopy
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader, ConcatDataset
from torch.utils.tensorboard import SummaryWriter

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from semi.experiments.common import masks as M
from semi.experiments.common import paired_stream as ps
from semi.experiments.common import statistics as st
from semi.experiments.common import tmv2
from semi.experiments.common.checkpoints import (assert_output_checkpoint_isolated,
                                                 load_tmv2_run, sha256_of_file)
from semi.experiments.common.logging_io import RunArtifacts
from semi.experiments.common.protocol import (effective_args, ensure_fresh_dir,
                                              git_state, validate_dataset)
from semi.experiments.common.supervised_loss_adapter import (build_u_selection,
                                                             weighted_supervised_loss)
from semi.experiments.common.train_core import add_research_args

from utils.efficient import SemiOrgan, mix_collate_fn  # noqa: E402
from models.model import unet_3D_wtcls, kaiming_normal_init_weight  # noqa: E402
from utils.classes import CLASSES  # noqa: E402
from utils.datasets import DATASET_CONFIGS  # noqa: E402
from utils.util import init_log  # noqa: E402
from utils.val import evaluate_3d  # noqa: E402


def add_probe_args(parser):
    g = parser.add_argument_group('paired supervision probe')
    g.add_argument('--probe_mode', type=str, default='factorial',
                   choices=['factorial', 'restore'])
    g.add_argument('--probe_classes', type=str, nargs='+', required=True,
                   help='Class names or ids (e.g. Liver Spleen 7).')
    g.add_argument('--probe_event', type=str, default='late',
                   choices=['pre_enter', 'post_enter', 'pre_restore', 'late'],
                   help='Intended fork point; recorded in metadata (the actual '
                        'point is whatever checkpoint you pass).')
    g.add_argument('--probe_steps', type=int, default=100,
                   help='Total optimizer iterations per branch (H).')
    g.add_argument('--probe_epochs', type=int, default=0,
                   help='Cap epochs per branch (0 = derive from probe_steps).')
    g.add_argument('--restore_delay_steps', type=int, nargs='+',
                   default=[0, 20, 100, -1],
                   help='restore mode: delays; -1 = never restore.')
    g.add_argument('--freeze_controller_for_probe', action=argparse.BooleanOptionalAction,
                   default=True)
    g.add_argument('--probe_val_every', type=int, default=0,
                   help='Validate every N steps (0 = only at t0 and t0+H).')
    g.add_argument('--probe_lr', type=float, default=0.001,
                   help='Constant optimizer LR for probe steps. The source '
                        'run ends near lr=0 (poly tail); restarting the poly '
                        'schedule from cfg.lr would shock the forked model '
                        '(verified: L1_U1 lost 7 Dice points in 200 steps at '
                        'lr=0.1). Default 1e-3 keeps branches at a sane '
                        'operating point; contrasts stay paired either way.')
    g.add_argument('--probe_val_max_cases', type=int, default=8,
                   help='Val subset size (diagnostic; fixed first-N; NOT for '
                        'model selection).')
    return parser


def resolve_probe_classes(names, dataset_key, nclass):
    class_names = CLASSES.get(dataset_key, [])
    ids = []
    for token in names:
        if token.isdigit():
            cid = int(token)
        else:
            matches = [i + 1 for i, n in enumerate(class_names)
                       if n.strip().lower() == token.strip().lower()]
            if not matches:
                raise ValueError(
                    f'probe class {token!r} not found in CLASSES[{dataset_key}]: '
                    f'{class_names}')
            cid = matches[0]
        if not (1 <= cid < nclass):
            raise ValueError(f'probe class id {cid} out of range 1..{nclass - 1}')
        ids.append(cid)
    return sorted(set(ids))


class _ProbeBranchHarness:
    """Per-branch intervention on the shared loop below (mirrors train_core)."""

    def __init__(self, probe_class_ids, l_positive, u_positive,
                 restore_at_step=None, freeze_controller=True):
        self.cids = list(probe_class_ids)
        self.l_positive = bool(l_positive)
        self.u_positive = bool(u_positive)
        self.restore_at_step = restore_at_step  # None = n/a; -1 = never
        self.freeze_controller = freeze_controller
        self.restore_done = False

    def apply_restore(self, trigger_state, step):
        if self.restore_at_step is None or self.restore_done:
            return False
        if self.restore_at_step >= 0 and step >= self.restore_at_step:
            for c in self.cids:
                trigger_state['mastered'][c] = False
            self.restore_done = True
            return True
        return False


def run_branch(branch, args, cfg, model, model_ema, optimizer, trigger_state,
               fork_rng, recorded_batches, out_dir, logger, nclass,
               probe_class_ids):
    """One branch: restore fork RNG, replay the batch stream, run H steps."""
    from semi.experiments.common.train_core import ResearchHarness
    base = ResearchHarness()

    ps.restore_rng_states(fork_rng)
    for m, em in ((model, model_ema),):
        m.train()
        em.eval()

    criterion_u = nn.CrossEntropyLoss(reduction='none').cuda()
    trainset_u = SemiOrgan('train_u', args, cfg['crop_size'])
    trainset_l = SemiOrgan('train_l', args, cfg['crop_size'])
    train_dataset = ConcatDataset([trainset_l, trainset_u])
    len_l = len(trainset_l)
    if recorded_batches is None:
        recorder = ps.RecordingTwoStreamSampler(
            primary_indices=list(range(len_l, len_l + len(trainset_u))),
            secondary_indices=list(range(0, len_l)),
            batch_size=cfg['batch_size'] * 2,
            secondary_batch_size=cfg['batch_size'])
        batch_sampler = recorder
    else:
        batch_sampler = ps.ReplayBatchSampler(recorded_batches)
    trainloader = DataLoader(train_dataset, batch_sampler=batch_sampler,
                             num_workers=int(args.loader_workers),
                             pin_memory=True, collate_fn=mix_collate_fn)
    valset = SemiOrgan('val', args, cfg['crop_size'])
    valset.name_list = valset.name_list[:int(args.probe_val_max_cases)]
    valset._cache = None
    valloader = DataLoader(valset, batch_size=1, num_workers=2, drop_last=False)

    total_iters_probe = int(args.probe_steps)
    artifacts = RunArtifacts(out_dir, os.path.basename(out_dir),
                             validation_class_ids=range(1, nclass))
    writer = SummaryWriter(out_dir)

    # t0 baseline dice (both models, before ANY branch-specific step)
    def evaluate(tag, step):
        model.eval()
        md, dices = evaluate_3d(valloader, model, cfg, ifdist=False, val_mode='model')
        model.train()
        _, dices_ema = evaluate_3d(valloader, model_ema, cfg, ifdist=False,
                                   val_mode='ema')
        logger.info('[%s] step=%d mDice=%.4f probe dices=%s',
                    tag, step, float(md.item()),
                    {c: round(float(dices[c - 1].item()), 4) for c in probe_class_ids})
        row = {'epoch': step, 'model': 'student', 'mdice': float(md.item()),
               'mhd95': ''}
        for c in range(1, nclass):
            row[f'dice_c{c}'] = float(dices[c - 1].item())
        artifacts.validation.row(**row)
        row['model'] = 'ema'
        for c in range(1, nclass):
            row[f'dice_c{c}'] = float(dices_ema[c - 1].item())
        artifacts.validation.row(**row)
        return float(md.item()), {c: float(dices[c - 1].item()) for c in probe_class_ids}

    md0, probe_d0 = evaluate('t0', 0)
    step = 0
    epoch = 0
    stop = False
    rng_gen = torch.Generator(device='cpu').manual_seed(args.mask_rng_seed)
    while not stop:
        for i, (labeled_data, unlabeled_data) in enumerate(trainloader):
            if step >= total_iters_probe:
                stop = True
                break
            img_x, mask_x = labeled_data
            img_w, img_s, ignore_mask, _ = unlabeled_data
            img_x, mask_x = img_x.cuda(), mask_x.cuda()
            img_w, img_s = img_w.cuda(), img_s.cuda()
            ignore_mask = ignore_mask.cuda()
            iters = step

            mastered_for_loss = trigger_state['mastered'].clone()
            if branch.apply_restore(trigger_state, step):
                mastered_for_loss = trigger_state['mastered'].clone()
                logger.info('[branch] restore applied at step %d for %s',
                            step, probe_class_ids)

            with torch.no_grad():
                pred_l_teacher = model_ema(img_x)
                batch_trigger_metrics, teacher_conf_l, teacher_pred_l = \
                    tmv2.compute_trigger_batch_metrics(
                        pred_l_teacher, mask_x,
                        conf_thresh=args.trigger_conf_thresh,
                        min_gt_pixels=args.trigger_min_gt_pixels_per_iter,
                        min_selected_pixels=args.trigger_min_selected_pixels_per_iter)
                pred_u_w = model_ema(img_w)
                conf_u_w, mask_u_w = pred_u_w.softmax(dim=1).max(dim=1)

            # ---- supervised branch with L-positive intervention ----
            w, mask_info = M.mask_weight_tm2(
                mask_x, mastered_for_loss, teacher_conf_l, teacher_pred_l,
                args.mastered_mask_mode, args.mastered_mask_conf_thresh, nclass)
            if not branch.l_positive:
                # delete the probe classes' GT-positive loss positions entirely
                for c in probe_class_ids:
                    w = w.masked_fill((mask_x == c), 0.0) if (mask_x == c).any() else w
            loss_ce, loss_dice, sup_info = weighted_supervised_loss(
                model(img_x), mask_x, w,
                ce_denominator='retained_mean', ignore_index=255)
            loss_l = (loss_ce + loss_dice) / 2.0

            # ---- U branch with U-positive intervention ----
            pred_u_student_s = model(img_s)
            loss_u_map = criterion_u(pred_u_student_s, mask_u_w)
            valid_u = ignore_mask != 255
            exclude = () if branch.u_positive else tuple(probe_class_ids)
            selected_u, u_info = build_u_selection(
                conf_u_w, mask_u_w, valid_u, float(cfg['conf_thresh']),
                exclude_classes=exclude)
            loss_u = (loss_u_map * selected_u).sum() / valid_u.sum().clamp_min(1)

            loss = loss_l + loss_u * args.loss_u_weight
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            # Constant probe LR (see --probe_lr): a poly restart from cfg.lr
            # (=0.1) destroys the forked late-training state.
            lr = float(args.probe_lr)
            optimizer.param_groups[0]['lr'] = lr
            ema_ratio = min(1 - 1 / (step + 2), 0.996)
            with torch.no_grad():
                for p, pe in zip(model.parameters(), model_ema.parameters()):
                    pe.copy_(pe * ema_ratio + p.detach() * (1 - ema_ratio))

            if not branch.freeze_controller:
                base.controller_update(trigger_state, batch_trigger_metrics,
                                       {'args': args, 'warmup_iters': 0},
                                       epoch, step)

            artifacts.per_iteration.row(
                iter_num=step, iters=iters, epoch=epoch, loss=float(loss.item()),
                loss_l=float(loss_l.item()), loss_ce=float(loss_ce.item()),
                loss_dice=float(loss_dice.item()), loss_u=float(loss_u.item()),
                effective_w_u=float(args.loss_u_weight), lr=lr,
                mastered_count=int(trigger_state['mastered'][1:].sum().item()),
                active_voxel_ratio=sup_info['active_voxel_ratio'],
                disabled_voxel_ratio=mask_info.get('disabled_ratio', 0.0),
                u_selected_ratio=u_info['selected_voxels']
                / max(u_info['valid_voxels'], 1),
                removed_gt_vox_total=int(sum(mask_info['removed_per_class'].values())),
                budget_mismatch_vox=0, grad_norm='')
            step += 1
            if args.probe_val_every and step % args.probe_val_every == 0:
                evaluate('mid', step)
            if args.probe_epochs and epoch + 1 >= args.probe_epochs \
                    and i + 1 >= len(trainloader) - 1:
                stop = True
                break
        epoch += 1
        if args.probe_epochs and epoch >= args.probe_epochs:
            stop = True

    mdH, probe_dH = evaluate('t0+H', step)
    writer.close()
    summary = artifacts.write_summary(
        status='probe_done', probe_steps=step,
        mdice_t0=md0, mdice_tH=mdH,
        probe_dice_t0=probe_d0, probe_dice_tH=probe_dH)
    summary['_per_class'] = {'t0': probe_d0, 'tH': probe_dH}
    batches = None
    if recorded_batches is None:
        # the recording sampler holds the full consumed stream
        batches = getattr(trainloader.batch_sampler, 'records', None)
    return summary, batches


def main():
    data_parser = argparse.ArgumentParser(description='datasets')
    data_parser.add_argument('--cli_dataset', type=str)
    known, remaining = data_parser.parse_known_args()
    if known.cli_dataset not in DATASET_CONFIGS:
        print(f'Error: {known.cli_dataset} not found in configs.')
        sys.exit(1)
    parser = tmv2.get_parser(known.cli_dataset)
    parser = add_research_args(parser)
    parser = add_probe_args(parser)
    args = parser.parse_args(remaining)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    os.environ['CUDA_VISIBLE_DEVICES'] = args.device.split(':')[-1]
    cfg = yaml.load(open(args.config, 'r'), Loader=yaml.Loader)
    nclass = int(cfg['nclass'])

    split_info = validate_dataset(known.cli_dataset, cfg, args.labelnum, args.num,
                       base_dir=getattr(args, 'base_dir', None))
    probe_ids = resolve_probe_classes(args.probe_classes, cfg['dataset'], nclass)

    if not args.init_checkpoint or not os.path.exists(args.init_checkpoint):
        raise SystemExit('--init_checkpoint <existing checkpoint> is required '
                         '(probe = fork from a real run state).')

    method_name = 'run_paired_supervision_probe'
    tag = f'{args.probe_mode}_{"-".join(args.probe_classes)}'
    from semi.experiments.common.protocol import aligned_cp_path, experiment_id
    exp_id = experiment_id(method_name, known.cli_dataset, args.seed, tag)
    # canonical semi/TMV2 run layout (aligned with train_core.research_main)
    cp_path = aligned_cp_path(args.checkpoint_path, method_name, cfg, args,
                              args.exp or f'probe_{tag}')
    ensure_fresh_dir(cp_path, resume=getattr(args, 'resume', False))
    assert_output_checkpoint_isolated(cp_path)
    os.makedirs(os.path.join(cp_path, 'log'), exist_ok=True)
    logger = init_log('probe', logging.INFO, os.path.join(cp_path, 'log', args.exp))
    logger.propagate = 0
    logger.info('probe %s classes=%s ids=%s init=%s', exp_id, args.probe_classes,
                probe_ids, args.init_checkpoint)

    # ---- build the pristine fork state ONCE ----
    model = unet_3D_wtcls(in_chns=1, class_num=nclass).cuda()
    model_ema = deepcopy(model)
    model_ema.eval()
    for p in model_ema.parameters():
        p.requires_grad = False
    optimizer = AdamW(model.parameters(), lr=cfg['lr'],
                      betas=(0.9, 0.999), weight_decay=0.001)
    fork_info = load_tmv2_run(args.init_checkpoint, model=model,
                              model_ema=model_ema, optimizer=optimizer,
                              nclass=nclass, logger=logger)
    if fork_info['trigger_state'] is None:
        raise SystemExit('init checkpoint has no trigger_state; probe needs it.')
    fork_state = fork_info['trigger_state']
    fork_model = deepcopy(model.state_dict())
    fork_ema = deepcopy(model_ema.state_dict())
    fork_opt = deepcopy(optimizer.state_dict())
    fork_rng = ps.capture_rng_states()
    pairing_label = ('exact_replay' if int(args.loader_workers) == 0
                     else 'approximate_matched_finetuning')

    branch_specs = []
    if args.probe_mode == 'factorial':
        for l_pos in (True, False):
            for u_pos in (True, False):
                name = f'L{int(l_pos)}_U{int(u_pos)}'
                branch_specs.append((name, _ProbeBranchHarness(
                    probe_ids, l_pos, u_pos, freeze_controller=True)))
    else:
        for delay in args.restore_delay_steps:
            name = f'restore_d{delay}'
            branch_specs.append((name, _ProbeBranchHarness(
                probe_ids, l_positive=False, u_positive=True,
                restore_at_step=delay,
                freeze_controller=args.freeze_controller_for_probe)))

    manifest = ps.branch_manifest(
        args.init_checkpoint, sha256_of_file(args.init_checkpoint),
        rng_protocol='fork RNG snapshot restored per branch',
        stream_protocol='branch 0 records case-ID stream; others replay',
        pairing_label=pairing_label,
        branches=[n for n, _ in branch_specs])
    top_artifacts = RunArtifacts(cp_path, exp_id,
                                 validation_class_ids=range(1, nclass))
    top_artifacts.write_branch_manifest(manifest)
    top_artifacts.write_config_effective({
        'experiment_id': exp_id,
        'args_effective': vars(args), 'cfg': cfg,
        'probe_class_ids': probe_ids,
        'init_checkpoint_epoch': fork_info['epoch'],
        'init_checkpoint_exact_resume': fork_info['exact_resume'],
        'tmv2_fingerprint': tmv2.tmv2_source_fingerprint(),
    })
    top_artifacts.write_source_sha(git_state(), [
        ('entry', os.path.abspath(__file__)), ('tmv2', tmv2.TMV2_PATH)])
    top_artifacts.write_case_split_hash(split_info)

    results, recorded = {}, None
    for name, branch in branch_specs:
        logger.info('=== branch %s ===', name)
        model.load_state_dict(fork_model)
        model_ema.load_state_dict(fork_ema)
        optimizer.load_state_dict(fork_opt)
        trigger_state = deepcopy(fork_state)
        summary, batches = run_branch(
            branch, args, cfg, model, model_ema, optimizer, trigger_state,
            fork_rng, recorded, os.path.join(cp_path, f'branch_{name}'),
            logger, nclass, probe_ids)
        if recorded is None:
            recorded = batches
        results[name] = summary
        logger.info('branch %s: t0=%s tH=%s', name,
                    summary['probe_dice_t0'], summary['probe_dice_tH'])

    # ---- estimands per probe class ----
    estimands = {}
    if args.probe_mode == 'factorial':
        for c in probe_ids:
            d = {b: results[b]['_per_class']['tH'].get(c, float('nan'))
                 for b in ('L1_U0', 'L1_U1', 'L0_U0', 'L0_U1')}
            # branch codes: L1 = GT supervision ON, U1 = U ON
            est = st.interaction_estimands({
                '00': d['L0_U0'], '01': d['L0_U1'], '10': d['L1_U0'], '11': d['L1_U1']})
            est['forgetting_L_off_U_on'] = st.forgetting(
                results['L0_U1']['_per_class']['t0'].get(c, float('nan')),
                d['L0_U1'])
            estimands[str(c)] = est
    else:
        for c in probe_ids:
            t0 = next(iter(results.values()))['_per_class']['t0'].get(c, float('nan'))
            estimands[str(c)] = {
                name: {'t0': t0, 'tH': s['_per_class']['tH'].get(c, float('nan')),
                       'forgetting': st.forgetting(
                           t0, s['_per_class']['tH'].get(c, float('nan')))}
                for name, s in results.items()}

    final = top_artifacts.write_summary(
        status='probe_complete', pairing_label=pairing_label,
        branches={k: {kk: vv for kk, vv in v.items() if kk != '_per_class'}
                  for k, v in results.items()},
        estimands=estimands,
        caveat=('finite-step training utility under the current pseudo-label '
                'process; not an upper bound on semantic capability; '
                'single-fork estimates carry seed/case noise'))
    print(pprint.pformat(final))


if __name__ == '__main__':
    main()
