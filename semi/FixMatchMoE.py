# FixMatchMoE: classification-head study on the shared FixMatch loop.
#
# Main head (docs/MOE_HEAD_EXPERIMENT_DESIGN.md, figure: 16-ch voxel feature -> 4 linear
# heads (14 logits each) -> adaptive head fusion -> final prediction):
#
#   --head        logits z_ic                                       experiments
#   single        w_c^T f_i + b_c                                   H0 control = semi/FixMatch.py
#   avg           sqrt(K) * mean_k(w_k^T f_i + b_k)                 H1 4 heads, direct average
#   concat        C [z_1; ...; z_K], C init (1/sqrt(K))[I|..|I]    H2 projections, linear concat
#   split         sum_k(w_{k,c}^T f_{i,group k} + b_{k,c})          H3 16 ch -> 4 groups, sum
#   adaptive      sqrt(K) * sum_k alpha_k(f_i) (w_k^T f_i + b_k)    H4 figure; input-dependent weights
#
# Everything else is the shared utils/semi_runner.py loop unchanged (init order, data order,
# augmentation, AMP, AdamW, poly LR, EMA, validation, logging). For one seed every arm's
# encoder, decoder and original-classifier weights are bit-identical and the RNG state after
# model construction is the same (see models/moe_head.py), so arms differ only in the head's
# functional form and extra parameters. The launcher adds aux-loss arms (H5, H4_DIV, H4_BAL,
# H4_DIVBAL) through --div_weight/--balance_weight; those use a custom EMA step with the same
# FixMatch math plus the auxiliary terms and need --protocol fast.
#
# Epoch diagnostics (student forwards only, sampled strides (2,4,4), written to
# epoch_metrics.csv, TensorBoard epoch/<name> and summary.json last_*):
#   alpha_h0..hK-1, alpha_std_mean, alpha_entropy, alpha_max_share, alpha_share_max,
#   alpha_share_min, gate_w_norm (adaptive only; share = mean alpha * K, 1.0 = balanced)
#   head_corr_mean/max, head_agree_mean/min, head_wcos_mean/max, aux_div
#   (+ aux_balance, aux_entropy for adaptive)
#   select_rate, select_fg_share (teacher weak-view confidence >= conf_thresh, sampled)

import argparse
import csv
import os
import sys

import torch

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from models.moe_head import (  # noqa: E402
    DIAG_STRIDES,
    DEFAULT_HEAD,
    MOE_HEADS,
    MoEHead,
    build_moe_model,
)
from utils.semi_runner import (  # noqa: E402, F401
    _make_grad_scaler,
    _parse_bool_flag,
    _resolve_amp_config,
    get_parser as _base_get_parser,
    run_cli,
    train_main,
)
from utils.fixmatch_protocol import teacher_decay  # noqa: E402

METHOD_NAME = 'FixMatchMoE'
DEFAULT_PARADIGM = 'ema_teacher'
HEADS = MOE_HEADS
SAMPLE_STRIDES = DIAG_STRIDES
# unet_3D_wtcls' decoder output has feature_chns[0] = 16 channels.
FEATURE_CHANNELS = 16

HEAD_ALIASES = {
    'single': 'single',
    'linear': 'single',
    'baseline': 'single',
    'avg': 'avg',
    'average': 'avg',
    'mean': 'avg',
    'concat': 'concat',
    'concatenate': 'concat',
    'concat_linear': 'concat',
    'split': 'split',
    'split4': 'split',
    'group': 'split',
    'adaptive': 'adaptive',
    'moe': 'adaptive',
    'moe_adaptive': 'adaptive',
}


def normalize_head(value):
    """Canonical head name for ``--head`` or an alias (case-insensitive)."""
    key = str(value).strip().lower()
    if key in HEAD_ALIASES:
        return HEAD_ALIASES[key]
    raise argparse.ArgumentTypeError(
        f'Unsupported --head={value!r}; expected one of {HEADS} (aliases: linear, average, '
        f'concatenate, split4, moe).')


def _conf_thresh(value):
    value = float(value)
    if not 0.0 < value <= 1.0:
        raise argparse.ArgumentTypeError('conf_thresh must lie in (0, 1]')
    return value


def moe_kwargs(args):
    """Head keyword arguments selected by the CLI (``--head`` is passed separately)."""
    return {
        'num_heads': args.num_heads,
        'expert_prior': args.expert_prior,
        'head_scale': args.head_scale,
        'gate_scope': args.gate_scope,
        'gate_hidden': args.gate_hidden,
        'gate_temp': args.gate_temp,
        'gate_init_std': args.gate_init_std,
        'gate_norm': args.gate_norm,
        'div_weight': args.div_weight,
        'balance_weight': args.balance_weight,
        'gate_entropy_weight': args.gate_entropy_weight,
    }


def aux_active(args):
    """Whether any auxiliary loss is switched on for this run."""
    if args.head == 'single':
        return False
    return any(float(w) > 0 for w in (args.div_weight, args.balance_weight, args.gate_entropy_weight))


def validate_args(args):
    """Reject head/aux/protocol combinations that cannot be honoured."""
    head = args.head
    if head not in HEADS:
        raise ValueError(f'Unsupported head {head!r}; expected one of {HEADS}')
    if int(args.num_heads) < 1:
        raise ValueError(f'--num_heads must be >= 1, got {args.num_heads}')
    if args.expert_prior not in ('full', 'grouped'):
        raise ValueError(f'--expert_prior must be full or grouped, got {args.expert_prior!r}')
    if args.head_scale not in ('variance', 'unit'):
        raise ValueError(f'--head_scale must be variance or unit, got {args.head_scale!r}')
    if args.gate_scope not in ('voxel', 'sample'):
        raise ValueError(f'--gate_scope must be voxel or sample, got {args.gate_scope!r}')
    if args.gate_norm not in ('none', 'l2'):
        raise ValueError(f'--gate_norm must be none or l2, got {args.gate_norm!r}')
    if int(args.gate_hidden) < 0:
        raise ValueError(f'--gate_hidden must be >= 0, got {args.gate_hidden}')
    if not float(args.gate_temp) > 0:
        raise ValueError(f'--gate_temp must be > 0, got {args.gate_temp}')
    if float(args.gate_init_std) < 0:
        raise ValueError(f'--gate_init_std must be >= 0, got {args.gate_init_std}')
    for name in ('div_weight', 'balance_weight', 'gate_entropy_weight'):
        if float(getattr(args, name)) < 0:
            raise ValueError(f'--{name} must be >= 0, got {getattr(args, name)}')
    if args.paradigm != 'ema_teacher':
        raise ValueError('FixMatchMoE supports --paradigm ema_teacher only (the head diagnostics '
                         'and the aux step follow the EMA-teacher loop)')
    if head == 'single':
        if any(float(getattr(args, name)) > 0
               for name in ('div_weight', 'balance_weight', 'gate_entropy_weight')):
            raise ValueError('--head single has no MoE experts/gate; aux weights must be 0')
        return
    if head != 'adaptive' and (float(args.balance_weight) > 0 or float(args.gate_entropy_weight) > 0):
        raise ValueError('--balance_weight / --gate_entropy_weight require --head adaptive')
    if (args.head == 'split' or args.expert_prior == 'grouped') and FEATURE_CHANNELS % int(args.num_heads):
        raise ValueError(f'grouped experts need --num_heads to divide {FEATURE_CHANNELS}, got {args.num_heads}')
    if aux_active(args):
        if args.protocol != 'fast':
            raise ValueError('aux weights require --protocol fast (the custom EMA step mirrors fast)')


class MoEStats:
    """Per-epoch routing, expert-diversity and teacher-acceptance diagnostics.

    Observation only: a forward hook on the student classifier reads a strided subsample
    (``SAMPLE_STRIDES`` of each feature map) under ``torch.no_grad()``. Student forwards
    with grad enabled are training steps; teacher and validation forwards are ignored.
    The EMA teacher is a deepcopy of the student; its copied hook reports to this same
    object (``__deepcopy__``) and is ignored because ``module is not self.student``.

    For a plain classifier (``--head single``) only the teacher acceptance metrics
    (``select_rate``, ``select_fg_share``) are produced, so H0 is comparable with the MoE
    arms on acceptance; routing/diversity metrics require a :class:`MoEHead`.
    """

    def __init__(self, classifier, conf_thresh=None, strides=SAMPLE_STRIDES):
        self.student = classifier
        self.is_moe = isinstance(classifier, MoEHead)
        self.is_adaptive = self.is_moe and classifier.fusion == 'adaptive'
        self.conf_thresh = None if conf_thresh is None else float(conf_thresh)
        self.strides = tuple(strides)
        classifier.register_forward_hook(self._collect)
        self._reset()

    def __deepcopy__(self, memo):
        return self  # per-run state, not model state

    def _reset(self):
        self.forwards = 0
        self.n = 0  # scalar entries in the head-logit statistics (K * S * C)
        self.s1 = None
        self.s2 = None
        self.gram = None
        self.agree = None
        self.agree_n = 0
        self.alpha_n = 0
        self.alpha_sum = None
        self.alpha_sq = None
        self.alpha_entropy = 0.0
        self.pending = None
        self.teacher_sums = None
        self.teacher_voxels = 0

    def _collect(self, module, inputs, output):
        if module is not self.student:
            # Teacher weak-view forward (no_grad): keep one strided sample and wait for the
            # next grad-enabled student forward of the same step (FixMatch's order).
            if self.conf_thresh is not None and not torch.is_grad_enabled() and torch.is_tensor(output):
                sample = (slice(None), slice(None),
                          *[slice(None, None, int(stride)) for stride in self.strides])
                self.pending = output[sample].detach().clone()
            return
        if not torch.is_grad_enabled():
            return
        if self.pending is not None:
            conf, pred = self.pending.float().softmax(dim=1).max(dim=1)
            selected = conf >= self.conf_thresh
            total = torch.stack([selected.sum(), (selected & (pred > 0)).sum()]).float()
            self.teacher_sums = total if self.teacher_sums is None else self.teacher_sums + total
            self.teacher_voxels += pred.numel()
            self.pending = None
        self.forwards += 1
        if not self.is_moe:
            return  # plain baseline head: teacher acceptance only
        diagnostics = self.student.diagnostics(inputs[0], strides=self.strides)
        logits = diagnostics['head_logits'].float()  # [K, S, C]
        k, s, c = logits.shape
        flat = logits.reshape(k, s * c)
        s1 = flat.sum(1)
        s2 = (flat * flat).sum(1)
        gram = flat @ flat.t()
        if self.s1 is None:
            self.s1, self.s2, self.gram = s1, s2, gram
            self.agree = s1.new_zeros((k, k), dtype=torch.float64)
        else:
            self.s1 = self.s1 + s1
            self.s2 = self.s2 + s2
            self.gram = self.gram + gram
        self.n += s * c
        pred = logits.argmax(dim=-1)  # [K, S]
        agreement = (pred[:, None, :] == pred[None, :, :]).to(torch.float64).sum(dim=-1)  # [K, K]
        self.agree = self.agree + agreement
        self.agree_n += s

        alpha = diagnostics['alpha']
        if alpha is not None:
            alpha = alpha.float()  # [S, K]
            alpha_sum = alpha.sum(0)
            alpha_sq = (alpha * alpha).sum(0)
            entropy = -(alpha * alpha.clamp_min(1e-12).log()).sum(dim=1).sum()
            if self.alpha_sum is None:
                self.alpha_sum, self.alpha_sq = alpha_sum, alpha_sq
            else:
                self.alpha_sum = self.alpha_sum + alpha_sum
                self.alpha_sq = self.alpha_sq + alpha_sq
            self.alpha_entropy += float(entropy)
            self.alpha_n += s

    def _pair_values(self, matrix, n):
        k = matrix.shape[0]
        pairs = [(i, j) for i in range(k) for j in range(i + 1, k)]
        if not pairs:
            return 1.0, 1.0, 1.0
        values = torch.stack([matrix[i, j] for i, j in pairs]) / n
        return float(values.mean()), float(values.max()), float(values.min())

    def take(self):
        """Means over the forwards since the last call, then opens a new window."""
        row = {}
        if self.forwards == 0:
            self._reset()  # drop any un-consumed validation teacher sample
            return row
        with torch.no_grad():
            if self.is_moe:
                k = self.student.num_heads
                n = float(self.n)
                s1 = self.s1.double()
                s2 = self.s2.double()
                gram = self.gram.double()
                var = (n * s2 - s1 * s1).clamp_min(0.0)
                corr = s1.new_zeros((k, k), dtype=torch.float64)
                for i in range(k):
                    for j in range(k):
                        denom = (var[i] * var[j]).sqrt()
                        if float(denom) > 0:
                            corr[i, j] = (n * gram[i, j] - s1[i] * s1[j]) / denom
                corr_mean, corr_max, _ = self._pair_values(corr, 1.0)
                agree_mean, _, agree_min = self._pair_values(self.agree, float(self.agree_n))
                row['head_corr_mean'] = corr_mean
                row['head_corr_max'] = corr_max
                row['head_agree_mean'] = agree_mean
                row['head_agree_min'] = agree_min
                wcos = self.student.weight_cosines()
                if wcos.numel() == 0:
                    wcos_mean, wcos_max = 1.0, 1.0
                else:
                    pairs = torch.triu(torch.ones_like(wcos, dtype=torch.bool), diagonal=1)
                    values = wcos[pairs].float()
                    wcos_mean, wcos_max = float(values.mean()), float(values.max())
                row['head_wcos_mean'] = wcos_mean
                row['head_wcos_max'] = wcos_max
                row['aux_div'] = self.student.divergence()
            if self.teacher_sums is not None and self.teacher_voxels:
                selected, foreground = self.teacher_sums.tolist()
                row['select_rate'] = selected / self.teacher_voxels
                row['select_fg_share'] = foreground / selected if selected else 0.0
            if self.is_moe and self.is_adaptive and self.alpha_n:
                mean = self.alpha_sum / self.alpha_n
                sq = self.alpha_sq / self.alpha_n
                std = (sq - mean * mean).clamp_min(0.0).sqrt()
                for index in range(k):
                    row[f'alpha_h{index}'] = float(mean[index])
                row['alpha_std_mean'] = float(std.mean())
                row['alpha_entropy'] = self.alpha_entropy / self.alpha_n
                row['alpha_max_share'] = float(mean.max())
                # Marginal routing utilisation relative to uniform: 1.0 = balanced;
                # K = all mass on one expert (mean alpha * K).
                row['alpha_share_max'] = float(mean.max() * k)
                row['alpha_share_min'] = float(mean.min() * k)
                row['gate_w_norm'] = self.student.gate_weight_norm()
                row['aux_balance'] = float(k * mean.pow(2).sum() - 1.0)
                row['aux_entropy'] = row['alpha_entropy']
        self._reset()
        return row


class MoeRun:
    """Model factory, command-line overrides and diagnostics of one run."""

    def __init__(self):
        self.stats = None
        self.last = {}
        self.csv_path = None
        self.head_config = {}
        self.head_params = 0
        self.total_params = 0

    def make_model(self, args, cfg):
        model = build_moe_model(
            in_chns=1, class_num=cfg['nclass'], head=args.head, **moe_kwargs(args))
        self.stats = MoEStats(model.classifier, conf_thresh=cfg.get('conf_thresh'))
        if isinstance(model.classifier, MoEHead):
            self.head_config = model.moe_config
        else:
            self.head_config = {
                'fusion': 'single', 'num_heads': 1, 'num_classes': int(cfg['nclass']),
                'in_channels': FEATURE_CHANNELS, 'logit_scale': 1.0,
            }
        self.head_params = int(sum(p.numel() for p in model.classifier.parameters()))
        self.total_params = int(sum(p.numel() for p in model.parameters()))
        return model

    def epoch_metrics(self, model, model_ema, epoch):
        row = self.stats.take()
        self.last = row
        if row:
            self._append_csv(epoch, row)
        return row

    def _append_csv(self, epoch, row):
        """The per-epoch series behind the last-epoch values in `summary.json`."""
        if not self.csv_path:
            return
        new = not os.path.exists(self.csv_path)
        with open(self.csv_path, 'a', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=['epoch', *row], extrasaction='raise')
            if new:
                writer.writeheader()
            writer.writerow({'epoch': epoch, **row})

    def extra_summary(self, args):
        return {
            'head': args.head,
            'div_weight': float(args.div_weight),
            'balance_weight': float(args.balance_weight),
            'gate_entropy_weight': float(args.gate_entropy_weight),
            'moe_config': self.head_config,
            'head_params': self.head_params,
            'total_params_m': round(self.total_params / 1e6, 6),
            'head_param_share': round(self.head_params / self.total_params, 8) if self.total_params else 0.0,
            **{f'last_{name}': value for name, value in self.last.items()},
        }

    def make_ema_step_fn(self, args):
        return make_step_ema_teacher_moe(args) if aux_active(args) else None

    def train(self, args, cfg, save_path, cp_path):
        validate_args(args)
        if args.conf_thresh is not None:
            cfg = {**cfg, 'conf_thresh': float(args.conf_thresh)}
        self.csv_path = os.path.join(cp_path, 'epoch_metrics.csv')
        return train_main(
            args, cfg, save_path, cp_path,
            method_name=METHOD_NAME,
            ema_step_fn=self.make_ema_step_fn(args),
            extra_summary_fn=self.extra_summary,
            make_model_fn=self.make_model,
            epoch_metrics_fn=self.epoch_metrics,
        )

def make_step_ema_teacher_moe(args):
    """EMA FixMatch step that adds the head's auxiliary losses (fast path).

    Mirrors ``utils.semi_runner._step_ema_teacher`` (fast branch) line for line and only
    changes the student forward to ``model(..., return_aux=True)`` and adds
    ``aux['loss']`` to the total loss. Only used when an aux weight is > 0; pure arms
    keep the unmodified runner step.
    """
    if not aux_active(args):
        return None

    def _step(
        model, model_ema, optimizer, scaler, use_scaler,
        criterion_l, criterion_u, diceloss,
        img_x, mask_x, img_w, img_s, ignore_mask,
        conf_thresh, loss_u_weight, asU_active,
        amp_enabled, amp_dtype,
        model_params, ema_params, model_buffers, ema_buffers,
        iters, **kwargs,
    ):
        if kwargs.get('reference'):
            raise ValueError('aux weights require --protocol fast; reference uses the unmodified step')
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

        with torch.amp.autocast('cuda', dtype=amp_dtype, enabled=amp_enabled):
            preds_student, aux = model(torch.cat([img_x, img_s], dim=0), return_aux=True)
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

        aux_loss = aux['loss']
        if not torch.is_tensor(aux_loss):
            aux_loss = torch.zeros((), device=img_x.device, dtype=torch.float32)
        loss = loss_l + loss_u * loss_u_weight + aux_loss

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

    _step.aux_weights = {
        'div': float(args.div_weight),
        'balance': float(args.balance_weight),
        'entropy': float(args.gate_entropy_weight),
    }
    return _step


def apply_overrides(args, cfg):
    """`run_cli` hook: validate head/aux/protocol combinations and apply --conf_thresh."""
    validate_args(args)
    if args.conf_thresh is not None:
        cfg['conf_thresh'] = float(args.conf_thresh)


def default_exp(args, method_name):
    tags = [args.head]
    if args.head != 'single':
        tags.append(f'k{args.num_heads}')
        effective_prior = 'grouped' if args.head == 'split' else args.expert_prior
        if effective_prior != 'full':
            tags.append(effective_prior)
        if args.head_scale != 'variance':
            tags.append(args.head_scale)
        if args.head == 'adaptive':
            if args.gate_scope != 'voxel':
                tags.append(f'g{args.gate_scope}')
            if args.gate_hidden:
                tags.append(f'gh{args.gate_hidden}')
            if args.gate_temp != 1.0:
                tags.append(f't{args.gate_temp:g}')
            if args.gate_init_std:
                tags.append(f'gi{args.gate_init_std:g}')
            if args.gate_norm != 'none':
                tags.append(f'gn{args.gate_norm}')
        if args.div_weight:
            tags.append(f'div{args.div_weight:g}')
        if args.balance_weight:
            tags.append(f'bal{args.balance_weight:g}')
        if args.gate_entropy_weight:
            tags.append(f'ent{args.gate_entropy_weight:g}')
    if args.conf_thresh is not None:
        tags.append(f'ct{args.conf_thresh:g}')
    return f'{method_name}_{"_".join(tags)}_{args.dataset}_seed{args.seed}'


def _add_moe_args(parser):
    group = parser.add_argument_group('MoE classification head')
    group.add_argument(
        '--head', type=normalize_head, choices=HEADS, default=DEFAULT_HEAD,
        help='single (default): baseline linear head. avg: K linear heads averaged. concat: K projections '
             'concatenated then linearly combined. split: 16 channels into K groups, each linearly '
             'classified then summed. adaptive: K linear heads + input-dependent fusion '
             '(figure).',
    )
    group.add_argument('--num_heads', type=int, default=4, help='Number of experts K (default: 4).')
    group.add_argument(
        '--expert_prior', choices=('full', 'grouped'), default='full',
        help='full: every expert reads all 16 channels. grouped: expert k reads channel group k '
             '(forces --head split; needs K | 16).',
    )
    group.add_argument(
        '--head_scale', choices=('variance', 'unit'), default='variance',
        help='variance: fixed factor so initial fused logit variance matches the single head; '
             'unit: exact average/sum without the factor.',
    )
    group.add_argument('--gate_scope', choices=('voxel', 'sample'), default='voxel',
                       help='Adaptive gate input: per voxel (default) or per sample (spatially averaged).')
    group.add_argument('--gate_hidden', type=int, default=0,
                       help='Hidden width of the gate MLP; 0 = linear gate (default).')
    group.add_argument('--gate_temp', type=float, default=1.0,
                       help='Softmax temperature of the gate; lower = sharper routing (default: 1).')
    group.add_argument('--gate_init_std', type=float, default=0.0,
                       help='Std of the gate weight init; 0 = zero weights and exactly uniform alpha (default).')
    group.add_argument('--gate_norm', choices=('none', 'l2'), default='none',
                       help='Optional L2 normalisation of the gate input.')
    group.add_argument('--div_weight', type=float, default=0.0,
                       help='Weight of L_div = mean_{k<l} cos^2(W_k, W_l) (weight diversity; all MoE heads).')
    group.add_argument('--balance_weight', type=float, default=0.0,
                       help='Weight of L_balance = K*sum_k(mean alpha_k)^2 - 1 (adaptive only).')
    group.add_argument('--gate_entropy_weight', type=float, default=0.0,
                       help='Weight of L_ent = mean H(alpha); positive sharpens routing (adaptive only).')
    group.add_argument(
        '--conf_thresh', type=_conf_thresh, default=None,
        help='Override the pseudo-label threshold of the dataset YAML (e.g. for an acceptance sweep).',
    )


def get_parser(datasetname):
    return _base_get_parser(datasetname, default_paradigm=DEFAULT_PARADIGM, extra_args_fn=_add_moe_args)


def main(args, cfg, save_path, cp_path):
    return MoeRun().train(args, cfg, save_path, cp_path)


def cli():
    run = MoeRun()
    run_cli(
        __file__,
        default_paradigm=DEFAULT_PARADIGM,
        extra_args_fn=_add_moe_args,
        extra_summary_fn=run.extra_summary,
        default_exp_fn=default_exp,
        make_model_fn=run.make_model,
        make_epoch_metrics_fn=lambda args: run.epoch_metrics,
        config_fn=apply_overrides,
        make_ema_step_fn=lambda args: run.make_ema_step_fn(args),
    )


if __name__ == '__main__':
    cli()
