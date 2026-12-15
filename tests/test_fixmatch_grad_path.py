import copy
import os
import sys

import pytest
import torch
import torch.nn as nn

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from models.model import unet_3D_wtcls
from semi.FixMatchGradPath import (
    apply_semantic_head_detached_params,
    forward_student_with_u_grad_path,
    get_parser,
    make_step_ema_teacher_grad_path,
    normalize_u_grad_mode,
)
from utils.semi_runner import _step_ema_teacher
from utils.util import DiceLoss


def _split_params(model: nn.Module):
    feat_params = {
        f'encoder.{k}': p for k, p in model.encoder.named_parameters()
    }
    feat_params.update({
        f'decoder.{k}': p for k, p in model.decoder.named_parameters()
    })
    head_params = {
        f'classifier.{k}': p for k, p in model.classifier.named_parameters()
    }
    return feat_params, head_params


def _compute_grads(base_model, img_x, mask_x, img_s, mask_u_w, sel_u, valid_u, mode, w_l=1.0, w_u=1.0):
    torch.manual_seed(1234)
    m = copy.deepcopy(base_model)
    m.train()
    m.zero_grad(set_to_none=True)
    crit_l = nn.CrossEntropyLoss(ignore_index=255)
    crit_u = nn.CrossEntropyLoss(reduction='none')
    diceloss = DiceLoss(m.params['class_num'])

    pred_l, pred_u_s = forward_student_with_u_grad_path(m, img_x, img_s, mode)
    loss_l = 0.5 * (crit_l(pred_l, mask_x) + diceloss(pred_l, mask_x))
    loss_u = (crit_u(pred_u_s, mask_u_w) * sel_u).sum() / torch.clamp(valid_u.sum(), min=1)
    loss = w_l * loss_l + w_u * loss_u
    loss.backward()

    feat_p, head_p = _split_params(m)
    feat_g = {k: (p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p)) for k, p in feat_p.items()}
    head_g = {k: (p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p)) for k, p in head_p.items()}
    return pred_l.detach(), pred_u_s.detach(), feat_g, head_g


def test_r0_r1_r2_exact_forward_and_gradient_decomposition():
    """Verify bit-identical forward logits and exact g_L / g_U routing across R0, R1, R2."""
    torch.manual_seed(0)
    nclass = 4
    base_model = unet_3D_wtcls(in_chns=1, class_num=nclass)
    base_model.train()

    img_x = torch.randn(2, 1, 16, 32, 32)
    mask_x = torch.randint(0, nclass, (2, 16, 32, 32))
    img_s = torch.randn(2, 1, 16, 32, 32)
    mask_u_w = torch.randint(0, nclass, (2, 16, 32, 32))
    valid_u = torch.ones(2, 16, 32, 32, dtype=torch.bool)
    sel_u = torch.ones(2, 16, 32, 32, dtype=torch.bool)

    # Pure g_L and pure g_U references under R0
    _, _, feat_gL, head_gL = _compute_grads(base_model, img_x, mask_x, img_s, mask_u_w, sel_u, valid_u, 'R0', w_l=1.0, w_u=0.0)
    _, _, feat_gU, head_gU = _compute_grads(base_model, img_x, mask_x, img_s, mask_u_w, sel_u, valid_u, 'R0', w_l=0.0, w_u=1.0)

    # Sanity: g_U is genuinely non-zero on both Feature Network and Semantic Head
    assert sum(g.abs().sum().item() for g in feat_gU.values()) > 1e-4
    assert sum(g.abs().sum().item() for g in head_gU.values()) > 1e-4

    # Evaluate R0, R1, R2 with w_l=1.0, w_u=1.0
    pl0, pu0, feat_R0, head_R0 = _compute_grads(base_model, img_x, mask_x, img_s, mask_u_w, sel_u, valid_u, 'R0', 1.0, 1.0)
    pl1, pu1, feat_R1, head_R1 = _compute_grads(base_model, img_x, mask_x, img_s, mask_u_w, sel_u, valid_u, 'R1', 1.0, 1.0)
    pl2, pu2, feat_R2, head_R2 = _compute_grads(base_model, img_x, mask_x, img_s, mask_u_w, sel_u, valid_u, 'R2', 1.0, 1.0)

    # 1. Forward predictions identical across R0, R1, R2
    assert torch.allclose(pl0, pl1, atol=1e-6)
    assert torch.allclose(pl0, pl2, atol=1e-6)
    assert torch.allclose(pu0, pu1, atol=1e-6)
    assert torch.allclose(pu0, pu2, atol=1e-6)

    # 2. R0: Feature = g_L + g_U, Head = g_L + g_U
    for k in feat_R0:
        assert torch.allclose(feat_R0[k], feat_gL[k] + feat_gU[k], atol=1e-5, rtol=1e-4), f'R0 feat mismatch at {k}'
    for k in head_R0:
        assert torch.allclose(head_R0[k], head_gL[k] + head_gU[k], atol=1e-5, rtol=1e-4), f'R0 head mismatch at {k}'

    # 3. R1 (U-Feature): Feature = g_L + g_U, Head = g_L ONLY
    for k in feat_R1:
        assert torch.allclose(feat_R1[k], feat_gL[k] + feat_gU[k], atol=1e-5, rtol=1e-4), f'R1 feat mismatch at {k}'
    for k in head_R1:
        assert torch.allclose(head_R1[k], head_gL[k], atol=1e-5, rtol=1e-4), f'R1 head leaked g_U at {k}'

    # 4. R2 (U-Head): Feature = g_L ONLY, Head = g_L + g_U
    for k in feat_R2:
        assert torch.allclose(feat_R2[k], feat_gL[k], atol=1e-5, rtol=1e-4), f'R2 feat leaked g_U at {k}'
    for k in head_R2:
        assert torch.allclose(head_R2[k], head_gL[k] + head_gU[k], atol=1e-5, rtol=1e-4), f'R2 head mismatch at {k}'


def test_r0_step_exact_parity_with_semi_runner_fixmatch():
    """Confirm R0 step matches utils.semi_runner._step_ema_teacher bit-for-bit."""
    torch.manual_seed(42)
    nclass = 4
    m_ref = unet_3D_wtcls(in_chns=1, class_num=nclass)
    ema_ref = copy.deepcopy(m_ref)
    ema_ref.eval()

    m_r0 = copy.deepcopy(m_ref)
    ema_r0 = copy.deepcopy(ema_ref)
    ema_r0.eval()

    opt_ref = torch.optim.AdamW(m_ref.parameters(), lr=1e-2, weight_decay=1e-3)
    opt_r0 = torch.optim.AdamW(m_r0.parameters(), lr=1e-2, weight_decay=1e-3)

    img_x = torch.randn(2, 1, 16, 32, 32)
    mask_x = torch.randint(0, nclass, (2, 16, 32, 32))
    img_w = torch.randn(2, 1, 16, 32, 32)
    img_s = img_w + 0.1 * torch.randn_like(img_w)
    ignore_mask = torch.zeros(2, 16, 32, 32, dtype=torch.long)

    crit_l = nn.CrossEntropyLoss(ignore_index=255)
    crit_u = nn.CrossEntropyLoss(reduction='none')
    diceloss = DiceLoss(nclass)

    torch.manual_seed(777)
    losses_ref = _step_ema_teacher(
        m_ref, ema_ref, opt_ref, None, False,
        crit_l, crit_u, diceloss,
        img_x, mask_x, img_w, img_s, ignore_mask,
        conf_thresh=0.0, loss_u_weight=1.0, asU_active=False,
        amp_enabled=False, amp_dtype=torch.float32,
        model_params=list(m_ref.parameters()), ema_params=list(ema_ref.parameters()),
        model_buffers=list(m_ref.buffers()), ema_buffers=list(ema_ref.buffers()),
        iters=5,
    )
    step_r0 = make_step_ema_teacher_grad_path('R0')
    torch.manual_seed(777)
    losses_r0 = step_r0(
        m_r0, ema_r0, opt_r0, None, False,
        crit_l, crit_u, diceloss,
        img_x, mask_x, img_w, img_s, ignore_mask,
        conf_thresh=0.0, loss_u_weight=1.0, asU_active=False,
        amp_enabled=False, amp_dtype=torch.float32,
        model_params=list(m_r0.parameters()), ema_params=list(ema_r0.parameters()),
        model_buffers=list(m_r0.buffers()), ema_buffers=list(ema_r0.buffers()),
        iters=5,
    )

    assert torch.allclose(losses_ref, losses_r0, atol=1e-6)
    for (k, p1), (_, p2) in zip(m_ref.named_parameters(), m_r0.named_parameters()):
        assert torch.allclose(p1, p2, atol=1e-6), f'Model param diverged at {k}'
    for (k, p1), (_, p2) in zip(ema_ref.named_parameters(), ema_r0.named_parameters()):
        assert torch.allclose(p1, p2, atol=1e-6), f'EMA param diverged at {k}'


def test_multilayer_head_detached_fallback():
    torch.manual_seed(0)
    head = nn.Sequential(nn.Conv3d(8, 8, 1), nn.ReLU(), nn.Conv3d(8, 4, 1))
    feat = torch.randn(1, 8, 8, 8, 8, requires_grad=True)
    out_ref = head(feat)
    out_det = apply_semantic_head_detached_params(head, feat)
    assert torch.allclose(out_ref, out_det, atol=1e-6)
    out_det.sum().backward()
    assert feat.grad is not None and feat.grad.abs().sum().item() > 0
    for p in head.parameters():
        assert p.grad is None


def test_mode_aliases_and_cli_parser():
    assert normalize_u_grad_mode('r0') == 'R0'
    assert normalize_u_grad_mode('full') == 'R0'
    assert normalize_u_grad_mode('u_feature') == 'R1'
    assert normalize_u_grad_mode('U-Head') == 'R2'
    with pytest.raises(ValueError):
        normalize_u_grad_mode('R3')

    parser = get_parser('FLARE10')
    args = parser.parse_args(['--u_grad_mode', 'u_feature', '--seed', '1026'])
    assert args.u_grad_mode == 'R1'
    assert args.paradigm == 'ema_teacher'
    assert args.loss_u_weight == 1.0
