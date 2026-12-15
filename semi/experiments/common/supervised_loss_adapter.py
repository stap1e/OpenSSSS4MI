# Supervised loss adapter: TMV2's masked CE+Dice generalized to voxel weights.
#
# Contract (task book §1): the base mathematical form of the supervised loss is
# NOT changed — CE stays voxel-mean cross entropy, Dice stays the TMV2
# class-wise soft Dice averaged over GT-present foreground classes (eps=1e-6,
# float softmax). Interventions may change the *effective voxel set / weights*
# only. `weighted_supervised_loss(w=ones)` and `weighted_supervised_loss(w=binary
# mask, ce_denominator='retained_mean')` reproduce
# semi/TriggerMatchV2.py:masked_supervised_loss exactly in value AND gradient
# (tests/test_loss_equivalence.py).
#
# `ce_denominator='original_mean'` is the explicit normalization-control variant
# (task book §3 --loss_denominator_control): it divides the CE numerator by the
# ORIGINAL valid voxel count, i.e. masking then changes the effective CE scale.
# Runs using it must be labelled as a normalization ablation, never as a pure
# mask comparison.
import torch
import torch.nn.functional as F

from . import tmv2

# Re-export the exact TMV2 implementation so entries/tests can import both from
# one place.
masked_supervised_loss = tmv2.masked_supervised_loss

CE_DENOMINATORS = ('retained_mean', 'original_mean')


def weighted_supervised_loss(logits, target, voxel_weight,
                             ce_denominator='retained_mean',
                             ignore_index=255, eps=1e-6):
    """Weighted generalization of TMV2's masked_supervised_loss.

    CE   = sum(ce_map * w) / D,
           D = w.sum()                  ('retained_mean', TMV2-identical for w in {0,1})
           D = #valid voxels            ('original_mean', explicit normalization control)
    Dice = mean over foreground classes c with positive weighted GT mass m_c of
           1 - (2 * sum(probs_c * gt_c * w) + eps) / (sum(probs_c * w) + m_c + eps)
    with m_c = sum(gt_c * w); at binary w this is exactly TMV2's Dice term
    (pred sum over masked-valid voxels, GT sum over retained GT voxels), and a
    class with zero retained mass drops out of the mean exactly like TMV2's
    `if gt_class.sum() <= 0: continue`.

    GT-absent classes and empty-valid batches produce a differentiable zero,
    never NaN.
    """
    if logits.ndim != target.ndim + 1:
        raise ValueError(
            f'Expected logits [B,C,...] and target [B,...], got '
            f'{tuple(logits.shape)} and {tuple(target.shape)}.')
    if voxel_weight.shape != target.shape:
        raise ValueError('voxel_weight must have the same shape as target.')
    if ce_denominator not in CE_DENOMINATORS:
        raise ValueError(f'ce_denominator must be one of {CE_DENOMINATORS}')

    nclass = logits.shape[1]
    target = target.long()
    valid = target != ignore_index
    valid_float = valid.to(logits.dtype)
    w = voxel_weight.to(dtype=logits.dtype, device=logits.device) * valid_float

    if float(w.sum().item()) <= 0.0:
        zero = logits.sum() * 0.0
        return zero, zero, {
            'active_voxel_ratio': 0.0,
            'active_foreground_classes': 0,
            'dice_classes_in_batch': 0,
            'ce_denominator': ce_denominator,
            'retained_weight_mass': 0.0,
        }

    safe_target = target.clamp(min=0, max=nclass - 1)
    ce_map = F.cross_entropy(logits, safe_target, reduction='none')
    if ce_denominator == 'retained_mean':
        denominator = w.sum().clamp_min(1.0)
    else:  # 'original_mean'
        denominator = valid_float.sum().clamp_min(1.0)
    loss_ce = (ce_map * w).sum() / denominator

    probs = torch.softmax(logits.float(), dim=1)
    w_f = w.float()
    dice_terms = []
    active_foreground_classes = 0
    for class_id in range(1, nclass):
        gt_class = ((target == class_id) & valid).float()
        gt_mass = (gt_class * w_f).sum()
        if float(gt_mass.item()) <= 0.0:
            continue
        active_foreground_classes += 1
        prob_c = probs[:, class_id]
        pred_mass = (prob_c * w_f).sum()          # cardinality |pred_c| under w
        intersection = (prob_c * gt_class * w_f).sum()  # |pred_c ∩ gt_c| under w (w once!)
        denominator_dice = pred_mass + gt_mass
        dice_terms.append(1.0 - (2.0 * intersection + eps) / (denominator_dice + eps))

    if dice_terms:
        loss_dice = torch.stack(dice_terms).mean().to(logits.dtype)
    else:
        loss_dice = logits.sum() * 0.0

    original_valid = int(valid.sum().item())
    info = {
        'active_voxel_ratio': float(w.sum().item() / max(original_valid, 1)),
        'active_foreground_classes': active_foreground_classes,
        'dice_classes_in_batch': len(dice_terms),
        'ce_denominator': ce_denominator,
        'retained_weight_mass': float(w.sum().item()),
    }
    return loss_ce, loss_dice, info


def tmv2_equivalent_weight(labeled_valid_mask):
    """Binary weight representation of a TMV2 labeled_valid mask."""
    return labeled_valid_mask.float()


def build_u_selection(conf_u_w, mask_u_w, valid_u, conf_thresh, exclude_classes=(),
                      denominator='valid_all'):
    """FixMatch U selection with optional per-class U-off (Phase 2 probes).

    Returns (selected_u, u_info). The denominator is ALWAYS valid_u.sum()
    (semi/TriggerMatchV2.py:733 contract): turning a class's U contribution
    off only removes entries from the numerator, it never rescales the others.

    exclude_classes: iterable of class ids whose pseudo-labeled & selected
    voxels are removed from the numerator (L/U factorial probes).
    denominator: kept as an explicit parameter for documentation; any value
    other than 'valid_all' raises (we refuse silent deviations).
    """
    if denominator != 'valid_all':
        raise ValueError(
            'U loss denominator must stay valid_u.sum() (TMV2 contract); '
            f'got {denominator!r}')
    selected = (conf_u_w >= conf_thresh) & valid_u
    excluded_voxels = torch.zeros_like(selected)
    for cid in exclude_classes:
        excluded_voxels |= selected & (mask_u_w == int(cid))
    if exclude_classes:
        selected = selected & (~excluded_voxels)
    info = {
        'selected_voxels': int(selected.sum().item()),
        'valid_voxels': int(valid_u.sum().item()),
        'excluded_voxels': int(excluded_voxels.sum().item()),
        'denominator': 'valid_u.sum() (unchanged)',
    }
    return selected, info
