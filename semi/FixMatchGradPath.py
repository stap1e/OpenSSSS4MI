# FixMatchGradPath: Controlled-variable study of L vs U gradient routing across
# Feature Network (Encoder-Decoder) and Semantic Head (classifier):
#
#   Mode            | Feature Network (Encoder-Decoder) | Semantic Head (classifier)
#   ----------------+-----------------------------------+---------------------------
#   R0 (FixMatch)   | g_L + g_U                         | g_L + g_U
#   R1 (U-Feature)  | g_L + g_U                         | g_L
#   R2 (U-Head)     | g_L                               | g_L + g_U
#
# Reuses OpenSSSS4MI's exact utils/semi_runner.py training loop, model init,
# DataLoader/sampler order, GPU strong augmentations, AMP, AdamW, poly LR,
# EMA update, validation, and logging so ONLY the unlabeled gradient path differs.

import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from utils.semi_runner import (  # noqa: E402, F401
    _make_grad_scaler,
    _parse_bool_flag,
    _resolve_amp_config,
    get_parser as _base_get_parser,
    run_cli,
    train_main,
)

METHOD_NAME = 'FixMatchGradPath'
DEFAULT_PARADIGM = 'ema_teacher'

U_GRAD_MODES = ('R0', 'R1', 'R2')
U_GRAD_MODE_ALIASES = {
    'r0': 'R0',
    'full': 'R0',
    'fixmatch': 'R0',
    'r1': 'R1',
    'u_feature': 'R1',
    'u-feature': 'R1',
    'ufeature': 'R1',
    'r2': 'R2',
    'u_head': 'R2',
    'u-head': 'R2',
    'uhead': 'R2',
}
U_GRAD_MODE_DESCRIPTIONS = {
    'R0': 'R0_FixMatch (Feature: g_L+g_U, Head: g_L+g_U)',
    'R1': 'R1_UFeature (Feature: g_L+g_U, Head: g_L)',
    'R2': 'R2_UHead (Feature: g_L, Head: g_L+g_U)',
}


def normalize_u_grad_mode(mode: str) -> str:
    """Normalize user-provided U gradient routing mode to canonical {'R0', 'R1', 'R2'}."""
    key = str(mode).strip().lower()
    if key in U_GRAD_MODE_ALIASES:
        return U_GRAD_MODE_ALIASES[key]
    raise ValueError(
        f"Unsupported u_grad_mode={mode!r}; expected one of {U_GRAD_MODES} "
        f"(or aliases: {sorted(U_GRAD_MODE_ALIASES.keys())})."
    )


def apply_semantic_head_detached_params(head: nn.Module, feat: torch.Tensor) -> torch.Tensor:
    """Apply Semantic Head using detached parameters so gradients flow into `feat`
    (Feature Network receives g_U) while Head parameters receive zero g_U.
    """
    if isinstance(head, nn.Conv3d):
        w = head.weight.detach()
        b = head.bias.detach() if head.bias is not None else None
        return F.conv3d(
            feat,
            w,
            b,
            stride=head.stride,
            padding=head.padding,
            dilation=head.dilation,
            groups=head.groups,
        )
    # General fallback for arbitrary multi-layer Semantic Head modules
    params_and_buffers = {
        **{k: v.detach() for k, v in head.named_parameters()},
        **dict(head.named_buffers()),
    }
    return torch.func.functional_call(head, params_and_buffers, (feat,))


def forward_student_with_u_grad_path(
    model: nn.Module,
    img_x: torch.Tensor,
    img_s: torch.Tensor,
    u_grad_mode: str,
):
    """Run the merged student Feature Network forward pass and route U gradients
    according to R0 / R1 / R2.

    Always runs `encoder -> decoder` on `torch.cat([img_x, img_s], dim=0)` so all
    three regimes share identical merged-batch execution and RNG/Dropout draws.
    Returns `(pred_l, pred_u_student_s)` in float32.
    """
    mode = normalize_u_grad_mode(u_grad_mode)
    n_l = img_x.shape[0]
    n_u = img_s.shape[0]

    if mode == 'R0':
        preds_student = model(torch.cat([img_x, img_s], dim=0))
        pred_l, pred_u_student_s = preds_student.float().split([n_l, n_u], dim=0)
        return pred_l, pred_u_student_s

    if not (hasattr(model, 'encoder') and hasattr(model, 'decoder') and hasattr(model, 'classifier')):
        raise AttributeError(
            f'Model {type(model).__name__} must expose `.encoder`, `.decoder`, and `.classifier` '
            f'for {mode} gradient routing.'
        )

    # Merged Feature Network pass (exact parity with unet_3D_wtcls.forward)
    features_all = model.encoder(torch.cat([img_x, img_s], dim=0))
    feat_all = model.decoder(features_all)
    feat_l, feat_u_s = feat_all.split([n_l, n_u], dim=0)

    # Labeled branch always propagates full g_L to both Feature Network and Semantic Head.
    pred_l = model.classifier(feat_l).float()

    if mode == 'R1':
        # R1 (U-Feature): g_U flows through detached head weights into Feature Network;
        # Semantic Head parameters receive g_L only.
        pred_u_student_s = apply_semantic_head_detached_params(model.classifier, feat_u_s).float()
    elif mode == 'R2':
        # R2 (U-Head): detach features before Semantic Head so Feature Network receives g_L only,
        # while Semantic Head receives g_L + g_U.
        pred_u_student_s = model.classifier(feat_u_s.detach()).float()
    else:
        raise AssertionError(f'Unreachable mode: {mode}')

    return pred_l, pred_u_student_s


def make_step_ema_teacher_grad_path(u_grad_mode: str):
    """Build an EMA-teacher FixMatch step function with R0 / R1 / R2 U-gradient routing.

    Matches utils.semi_runner._step_ema_teacher line-for-line except for student
    U-gradient routing via `forward_student_with_u_grad_path`.
    """
    canonical_mode = normalize_u_grad_mode(u_grad_mode)

    def _step_ema_teacher_grad_path(
        model, model_ema, optimizer, scaler, use_scaler,
        criterion_l, criterion_u, diceloss,
        img_x, mask_x, img_w, img_s, ignore_mask,
        conf_thresh, loss_u_weight, asU_active,
        amp_enabled, amp_dtype,
        model_params, ema_params, model_buffers, ema_buffers,
        iters,
    ):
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
            pred_l, pred_u_student_s = forward_student_with_u_grad_path(
                model, img_x, img_s, canonical_mode
            )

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

        ema_ratio = min(1 - 1 / (iters + 1), 0.996)
        with torch.no_grad():
            torch._foreach_mul_(ema_params, ema_ratio)
            torch._foreach_add_(ema_params, model_params, alpha=1 - ema_ratio)
            if ema_buffers:
                torch._foreach_mul_(ema_buffers, ema_ratio)
                torch._foreach_add_(ema_buffers, model_buffers, alpha=1 - ema_ratio)

        return torch.stack([loss, loss_l, loss_u, loss_ce, loss_dice]).detach()

    _step_ema_teacher_grad_path.u_grad_mode = canonical_mode
    return _step_ema_teacher_grad_path


def _add_grad_path_args(parser):
    parser.add_argument(
        '--u_grad_mode',
        type=normalize_u_grad_mode,
        default='R0',
        help=(
            'Unlabeled gradient routing mode: '
            'R0 (original FixMatch: Feature g_L+g_U, Head g_L+g_U), '
            'R1 (U-Feature: Feature g_L+g_U, Head g_L), '
            'R2 (U-Head: Feature g_L, Head g_L+g_U). '
            'Aliases: full/fixmatch, u_feature, u_head.'
        ),
    )


def _extra_summary(args):
    mode = normalize_u_grad_mode(getattr(args, 'u_grad_mode', 'R0'))
    return {
        'u_grad_mode': mode,
        'u_grad_desc': U_GRAD_MODE_DESCRIPTIONS[mode],
    }


def _default_exp(args, method_name):
    mode = normalize_u_grad_mode(getattr(args, 'u_grad_mode', 'R0'))
    return f'{method_name}_{mode}_{args.dataset}_seed{args.seed}'


def get_parser(datasetname):
    return _base_get_parser(
        datasetname,
        default_paradigm=DEFAULT_PARADIGM,
        extra_args_fn=_add_grad_path_args,
    )


def main(args, cfg, save_path, cp_path):
    args.u_grad_mode = normalize_u_grad_mode(getattr(args, 'u_grad_mode', 'R0'))
    return train_main(
        args,
        cfg,
        save_path,
        cp_path,
        method_name=METHOD_NAME,
        ema_step_fn=make_step_ema_teacher_grad_path(args.u_grad_mode),
        extra_summary_fn=_extra_summary,
    )


if __name__ == '__main__':
    run_cli(
        __file__,
        default_paradigm=DEFAULT_PARADIGM,
        extra_args_fn=_add_grad_path_args,
        make_ema_step_fn=lambda args: make_step_ema_teacher_grad_path(args.u_grad_mode),
        extra_summary_fn=_extra_summary,
        default_exp_fn=_default_exp,
    )
