"""按类别校准伪标签置信度。两个训练入口共享同一搜索与 EMA 更新实现。"""
from typing import NamedTuple
import torch


class ThresholdSearchResult(NamedTuple):
    """Per-class proposals and their labeled-set quality at the optimum."""

    thresholds: torch.Tensor
    valid_classes: torch.Tensor
    dice: torch.Tensor
    precision: torch.Tensor
    recall: torch.Tensor


def as_class_thresholds(
    value,
    num_classes,
    device,
    min_threshold=0.5,
    max_threshold=0.999,
):
    """Convert a scalar or class vector checkpoint value to a bounded vector."""
    if num_classes <= 0:
        raise ValueError(f'num_classes must be positive, got {num_classes}.')
    if not 0.0 <= min_threshold < max_threshold <= 1.0:
        raise ValueError(
            'Expected 0 <= min_threshold < max_threshold <= 1, '
            f'got [{min_threshold}, {max_threshold}].'
        )

    thresholds = torch.as_tensor(value, dtype=torch.float32, device=device).flatten()
    if thresholds.numel() == 1:
        thresholds = thresholds.expand(num_classes).clone()
    elif thresholds.numel() != num_classes:
        raise ValueError(
            f'Expected one or {num_classes} thresholds, got {thresholds.numel()}.'
        )
    if not torch.isfinite(thresholds).all():
        raise ValueError('Thresholds must contain only finite values.')
    return thresholds.clamp(min_threshold, max_threshold)


@torch.no_grad()
def logits_to_confidence_and_prediction(logits):
    """Return max-softmax confidence without materializing a full softmax."""
    if logits.ndim < 3:
        raise ValueError(
            f'logits must have shape [batch, class, ...], got {tuple(logits.shape)}.'
        )
    winning_logit, prediction = logits.max(dim=1)
    confidence = (winning_logit - logits.logsumexp(dim=1)).exp()
    return confidence, prediction


@torch.no_grad()
def find_optimal_class_thresholds(
    confidence,
    predictions,
    targets,
    current_thresholds,
    min_threshold=0.5,
    max_threshold=0.999,
    ignore_index=255,
):
    """Find the labeled-data Dice-optimal confidence threshold per class.

    For class ``c`` and threshold ``t``, let ``A_c(t)`` be EMA-teacher
    predictions of class ``c`` whose confidence is at least ``t``, and let
    ``G_c`` be the labeled ground-truth region. The search maximizes

        Dice_c(t) = 2 * |A_c(t) intersect G_c| / (|A_c(t)| + |G_c|).

    Sorting confidence in descending order reduces every candidate score to
    ``2 * TP_k / (k + N_c)``. Equal-confidence predictions are evaluated as a
    whole group so the search exactly matches the later ``confidence >= t``
    mask. A class without positive ground truth or a correct candidate keeps
    its current threshold. ``confidence`` and ``predictions`` should come from
    :func:`logits_to_confidence_and_prediction`.
    """
    if confidence.shape != targets.shape or predictions.shape != targets.shape:
        raise ValueError(
            'confidence, predictions, and targets must have identical '
            f'shapes, got {tuple(confidence.shape)}, '
            f'{tuple(predictions.shape)}, and {tuple(targets.shape)}.'
        )
    if not 0.0 <= min_threshold < max_threshold <= 1.0:
        raise ValueError(
            'Expected 0 <= min_threshold < max_threshold <= 1, '
            f'got [{min_threshold}, {max_threshold}].'
        )

    if current_thresholds.ndim != 1:
        raise ValueError(
            'current_thresholds must be a one-dimensional class vector, '
            f'got {tuple(current_thresholds.shape)}.'
        )
    num_classes = current_thresholds.numel()
    if current_thresholds.device != confidence.device:
        raise ValueError('confidence and current_thresholds must share a device.')
    if predictions.device != confidence.device or targets.device != confidence.device:
        raise ValueError(
            'confidence, predictions, and targets must share a device.'
        )

    valid_target = targets != ignore_index
    proposals = current_thresholds.detach().clone()
    valid_classes = torch.zeros(
        num_classes, dtype=torch.bool, device=confidence.device
    )
    dice = torch.zeros_like(proposals)
    precision = torch.zeros_like(proposals)
    recall = torch.zeros_like(proposals)

    for class_index in range(num_classes):
        ground_truth_count = ((targets == class_index) & valid_target).sum()
        if ground_truth_count == 0:
            continue

        predicted_class = (predictions == class_index) & valid_target
        class_confidence = confidence[predicted_class]
        class_correct = targets[predicted_class] == class_index
        eligible = (
            (class_confidence >= min_threshold)
            & torch.isfinite(class_confidence)
        )
        if not eligible.any():
            continue

        class_confidence = class_confidence[eligible].clamp(max=max_threshold)
        class_correct = class_correct[eligible]
        # 按置信度降序排列后，前 k 个预测的 Dice 分母是 k + 真实体素数。
        # 对正确预测做一次前缀和即可遍历候选点，无需为每个阈值重建三维掩码。
        sorted_confidence, order = class_confidence.sort(descending=True)
        statistics_dtype = current_thresholds.dtype
        sorted_correct = class_correct[order].to(dtype=statistics_dtype)
        cumulative_true_positive = sorted_correct.cumsum(dim=0)

        # A threshold cannot split predictions with exactly equal confidence.
        # 推理使用 >=，相同置信度的体素必然同时入选。只在每组末尾计分，
        # 否则最优分数可能对应一个推理时无法实现的截断位置。
        group_end = torch.ones_like(sorted_confidence, dtype=torch.bool)
        group_end[:-1] = sorted_confidence[:-1] > sorted_confidence[1:]
        candidate_indices = group_end.nonzero(as_tuple=False).flatten()
        selected_count = candidate_indices.to(statistics_dtype) + 1.0
        true_positive = cumulative_true_positive[candidate_indices]
        candidate_dice = (
            2.0 * true_positive
            / (selected_count + ground_truth_count.to(statistics_dtype))
        )

        best_position = candidate_dice.argmax()
        best_index = candidate_indices[best_position]
        best_true_positive = cumulative_true_positive[best_index]
        if best_true_positive == 0:
            continue

        best_selected_count = best_index.to(statistics_dtype) + 1.0
        proposals[class_index] = sorted_confidence[best_index]
        valid_classes[class_index] = True
        dice[class_index] = candidate_dice[best_position]
        precision[class_index] = best_true_positive / best_selected_count
        recall[class_index] = (
            best_true_positive / ground_truth_count.to(statistics_dtype)
        )

    return ThresholdSearchResult(
        thresholds=proposals,
        valid_classes=valid_classes,
        dice=dice,
        precision=precision,
        recall=recall,
    )


@torch.no_grad()
def update_class_thresholds(
    current_thresholds,
    proposed_thresholds,
    valid_classes,
    momentum=0.9,
    min_threshold=0.5,
    max_threshold=0.999,
):
    """EMA-update only classes supported by the current labeled batch."""
    if not 0.0 <= momentum < 1.0:
        raise ValueError(f'momentum must be in [0, 1), got {momentum}.')
    if (
        proposed_thresholds.shape != current_thresholds.shape
        or valid_classes.shape != current_thresholds.shape
    ):
        raise ValueError('Threshold tensors and valid_classes must share a shape.')

    # 缺少该类真值或没有正确候选时保持旧值，防止某个局部裁剪改变全局阈值。
    updated = torch.where(
        valid_classes,
        momentum * current_thresholds
        + (1.0 - momentum) * proposed_thresholds,
        current_thresholds,
    )
    return updated.clamp(min_threshold, max_threshold)


