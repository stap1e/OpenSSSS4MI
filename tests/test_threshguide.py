import pytest


torch = pytest.importorskip('torch')

from methods.ThreshGuide import (  # noqa: E402
    as_class_thresholds,
    find_optimal_class_thresholds,
    logits_to_confidence_and_prediction,
    update_class_thresholds,
)


def test_logit_confidence_matches_softmax_and_classwise_gate():
    logits = torch.tensor([[[2.0, 2.0], [1.0, 3.0]]])
    confidence, prediction = logits_to_confidence_and_prediction(logits)
    expected_confidence, expected_prediction = logits.softmax(dim=1).max(dim=1)

    assert torch.allclose(confidence, expected_confidence)
    assert torch.equal(prediction, expected_prediction)

    thresholds = torch.tensor([0.60, 0.90])
    accepted = confidence >= thresholds[prediction]
    assert accepted.tolist() == [[True, False]]


def test_labeled_dice_search_finds_known_class_threshold():
    probabilities = torch.tensor(
        [
            [
                [0.05, 0.10, 0.20],
                [0.95, 0.90, 0.80],
            ]
        ]
    )
    targets = torch.tensor([[1, 0, 1]])
    current = torch.tensor([0.95, 0.95])
    confidence, prediction = probabilities.max(dim=1)

    result = find_optimal_class_thresholds(
        confidence,
        prediction,
        targets,
        current,
    )

    assert result.valid_classes.tolist() == [False, True]
    assert result.thresholds[0].item() == pytest.approx(0.95)
    assert result.thresholds[1].item() == pytest.approx(0.80)
    assert result.dice[1].item() == pytest.approx(0.80)
    assert result.precision[1].item() == pytest.approx(2.0 / 3.0)
    assert result.recall[1].item() == pytest.approx(1.0)


def test_equal_confidence_group_and_ignore_index_match_real_gate():
    probabilities = torch.tensor(
        [
            [
                [0.10, 0.20, 0.20, 0.01],
                [0.90, 0.80, 0.80, 0.99],
            ]
        ]
    )
    targets = torch.tensor([[1, 1, 0, 255]])
    current = torch.tensor([0.95, 0.95])
    confidence, prediction = probabilities.max(dim=1)

    result = find_optimal_class_thresholds(
        confidence,
        prediction,
        targets,
        current,
    )

    threshold = result.thresholds[1]
    selected = (
        (prediction == 1)
        & (confidence >= threshold)
        & (targets != 255)
    )
    true_positive = (selected & (targets == 1)).sum().float()
    realized_dice = 2.0 * true_positive / (
        selected.sum() + (targets == 1).sum()
    )

    assert threshold.item() == pytest.approx(0.80)
    assert selected.sum().item() == 3
    assert realized_dice.item() == pytest.approx(0.80)
    assert result.dice[1].item() == pytest.approx(realized_dice.item())


def test_class_without_supported_correct_prediction_keeps_prior():
    probabilities = torch.tensor(
        [
            [
                [0.10, 0.10, 0.90],
                [0.80, 0.10, 0.05],
                [0.10, 0.80, 0.05],
            ]
        ]
    )
    targets = torch.tensor([[2, 0, 0]])
    current = torch.tensor([0.70, 0.80, 0.90])
    confidence, prediction = probabilities.max(dim=1)

    result = find_optimal_class_thresholds(
        confidence,
        prediction,
        targets,
        current,
    )

    assert not result.valid_classes[2].item()
    assert result.thresholds[2].item() == pytest.approx(0.90)


def test_threshold_restore_and_selective_ema_update():
    scalar = as_class_thresholds(
        0.95,
        num_classes=3,
        device='cpu',
    )
    vector = as_class_thresholds(
        [0.40, 0.75, 1.0],
        num_classes=3,
        device='cpu',
    )

    assert scalar.tolist() == pytest.approx([0.95, 0.95, 0.95])
    assert vector.tolist() == pytest.approx([0.50, 0.75, 0.999])

    updated = update_class_thresholds(
        scalar,
        torch.tensor([0.60, 0.70, 0.80]),
        torch.tensor([True, False, True]),
        momentum=0.9,
    )
    assert updated.tolist() == pytest.approx([0.915, 0.95, 0.935])

    with pytest.raises(ValueError, match='Expected one or 3 thresholds'):
        as_class_thresholds(
            [0.7, 0.8],
            num_classes=3,
            device='cpu',
        )
