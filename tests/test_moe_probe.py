"""Fast CPU tests for the MoE routing probe (`scripts/analyze_moe_routing.py`).

Covers the probe's math on synthetic tensors: region mask correctness, the known routing
pattern under a hand-set gate (alpha peaks in boundary / correlates with image structure),
the voxel-shuffle sensitivity (zero for a uniform gate, positive for a non-zero gate), the
null case (uniform alpha, zero gate norm, near-zero head correlation), and the
checkpoint/moe_config rebuild round-trip.  No dataset, no full U-Net forward, < 20 s.
"""
import math
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from models.model import kaiming_normal_init_weight
from models.moe_head import MoEHead, build_moe_model
from scripts.analyze_moe_routing import (
    CONSTRUCTOR_KEYS,
    _handset_checks,
    aggregate_items,
    analyze_item,
    build_probe_model,
    handset_gate,
    pearson,
    proxy_maps,
    randomize_gate,
    rankdata,
    region_masks,
    spearman,
    synthetic_volume,
)
from utils.semi_runner import seed_everything


# --------------------------------------------------------------------------- helpers
def _small_head(seed=11, **kwargs):
    torch.manual_seed(seed)
    head = MoEHead(nn.Conv3d(16, 14, 1), fusion='adaptive', num_heads=4, **kwargs)
    return head.eval()


def _run(classifier, volume, seed=0, name='synthetic'):
    item = analyze_item(classifier, volume['features'], volume['image'], volume['label'],
                        name=name, seed=seed)
    result = aggregate_items([item], classifier)
    result['checks'] = _handset_checks(result, handset=False)
    result['model'] = {
        'gate_weight_norm': float(classifier.gate_weight_norm()),
        'head_weight_norm': float(classifier.head_weight_norm()),
    }
    return item, result


# --------------------------------------------------------------------------- region masks
def test_region_masks_are_six_neighbour_boundary():
    label = torch.zeros(7, 7, 7, dtype=torch.long)
    label[1:6, 1:6, 1:6] = 1
    label[3, 3, 3] = 2
    masks = region_masks(label)
    # centre (label 2) touches label 1 -> boundary, not interior
    assert bool(masks['boundary'][3, 3, 3]) and not bool(masks['interior'][3, 3, 3])
    # outer shell of the block is boundary on the FG side, inner cube is interior
    assert bool(masks['boundary'][1, 3, 3]) and bool(masks['boundary_fg'][1, 3, 3])
    assert bool(masks['interior'][2, 2, 2])
    # 6-neighbour, not 26-neighbour: (2,2,2) is diagonal to the label-2 centre only
    assert not bool(masks['boundary'][2, 2, 2])
    # background side of the edge is boundary; deep background is not
    assert bool(masks['boundary'][0, 3, 3]) and bool(masks['boundary_bg'][0, 3, 3])
    assert bool(masks['background'][0, 0, 0]) and not bool(masks['boundary'][0, 0, 0])
    # ignored voxels belong to no region
    label[6, 6, 6] = 255
    masks = region_masks(label)
    for name in ('boundary', 'interior', 'background', 'foreground', 'boundary_fg', 'boundary_bg'):
        assert not bool(masks[name][6, 6, 6]), name
    # partitions are disjoint and cover the valid voxels
    valid = label.ne(255)
    assert int((masks['boundary'] | masks['interior'] | masks['background']).sum()) == int(valid.sum())
    assert int((masks['boundary'] & masks['interior']).sum()) == 0
    assert int((masks['interior'] & masks['background']).sum()) == 0
    assert int(masks['foreground'].sum()) == int((label.ne(0) & valid).sum())


def test_rank_and_correlation_helpers():
    x = [1.0, 2.0, 3.0, 4.0, 5.0]
    assert rankdata(x).tolist() == [1.0, 2.0, 3.0, 4.0, 5.0]
    assert rankdata([10.0, 10.0, 20.0]).tolist() == [1.5, 1.5, 3.0]
    assert pearson(x, [2.0 * v + 1 for v in x]) == pytest.approx(1.0)
    assert pearson(x, [-v for v in x]) == pytest.approx(-1.0)
    assert spearman(x, [math.exp(v) for v in x]) == pytest.approx(1.0)
    assert spearman(x, [1.0, 2.0, 3.0, 4.0, 5.0]) == pytest.approx(1.0)
    assert pearson([1.0, 2.0, 3.0], [5.0, 5.0, 5.0]) is None  # zero variance


# --------------------------------------------------------------------------- known pattern
def test_known_routing_handset_gate_is_detected():
    volume = synthetic_volume(shape=(20, 24, 24), kind='structured', seed=1234)
    head = _small_head(seed=11)
    handset_gate(head)
    assert float(head.gate.weight[0, 0].detach()) == pytest.approx(3.0)
    assert float(head.gate.weight[3, 3].detach()) == pytest.approx(3.0)
    item, result = _run(head, volume, seed=1)
    alpha = result['alpha']
    regions = result['regions']['alpha_mean']
    corr = result['correlations']
    assert alpha['max_abs_dev_from_uniform'] > 0.05
    assert alpha['shuffle_delta_mean'] > 0.01
    assert alpha['shuffle_delta_per_head'][0] > 0.01
    assert result['model']['gate_weight_norm'] > 1.0
    # head 0 (gradient) peaks in the boundary, not in interior/background
    assert regions['boundary'][0] > regions['interior'][0]
    assert regions['boundary'][0] > regions['background'][0]
    assert result['regions']['argmax_head']['boundary'] == 0
    # head 1 (local mean) peaks in the bright interior; head 3 (foreground) is second there
    assert regions['interior'][1] > regions['background'][1]
    assert regions['interior'][1] > regions['boundary'][1]
    assert regions['interior'][3] > regions['background'][3]
    assert regions['interior'][3] > regions['boundary'][3]
    assert result['regions']['argmax_head']['interior'] == 1
    # head 2 (local std) is a texture/edge head: the 3x3x3 std proxy also rises on the organ
    # edge, so it is elevated in `boundary` and suppressed in the smooth interior.
    assert regions['boundary'][2] > regions['interior'][2]
    # positive alpha/proxy correlations in the expected direction
    assert corr['gradient']['pearson'][0] > 0.2
    assert corr['gradient']['spearman'][0] > 0.2
    assert corr['local_mean']['pearson'][1] > 0.2
    assert corr['local_std']['pearson'][2] > 0.2
    # all known-pattern checks pass
    checks = _handset_checks(result, handset=True)
    for key in ('known_boundary_head0', 'known_bright_head1', 'known_texture_head2',
                'known_foreground_head3', 'boundary_argmax_head0', 'interior_argmax_head1',
                'input_dependent', 'nonzero_gate'):
        assert checks[key], (key, result['alpha'], result['regions'], result['correlations'])
    # alpha maps are saved as [K, D, H, W] and sum to 1 at every voxel
    assert item['alpha'].shape == (4, 20, 24, 24)
    np = __import__('numpy')
    np.testing.assert_allclose(item['alpha'].sum(axis=0), 1.0, atol=1e-5)


def test_null_case_uniform_alpha_zero_shuffle_and_low_head_corr():
    volume = synthetic_volume(shape=(20, 24, 24), kind='iid', seed=7)
    head = _small_head(seed=3)  # gate weights are zero by default -> uniform alpha
    item, result = _run(head, volume, seed=2)
    alpha = result['alpha']
    assert alpha['max_abs_dev_from_uniform'] < 1e-6
    assert alpha['entropy'] == pytest.approx(math.log(4), abs=1e-5)
    assert alpha['shuffle_delta_mean'] < 1e-6
    assert alpha['cross_voxel_std'] < 1e-6
    assert result['model']['gate_weight_norm'] == 0.0
    assert abs(result['logits']['corr_mean']) < 0.15
    checks = _handset_checks(result, handset=True)
    assert checks['uniform_alpha'] and checks['gate_is_zero'] and checks['zero_shuffle_delta']
    assert checks['head_corr_near_zero']
    assert not checks['input_dependent']


def test_random_nonzero_gate_produces_shuffle_delta():
    volume = synthetic_volume(shape=(20, 24, 24), kind='structured', seed=1234)
    head = _small_head(seed=5)
    randomize_gate(head, std=0.35, seed=2026)
    item, result = _run(head, volume, seed=3)
    alpha = result['alpha']
    assert result['model']['gate_weight_norm'] > 1.0
    assert alpha['shuffle_delta_mean'] > 1e-3
    assert alpha['shuffle_delta_max_head'] > 1e-3
    assert alpha['cross_voxel_std'] > 1e-3
    assert alpha['max_abs_dev_from_uniform'] > 1e-2
    # the shuffle test is specific: shuffling the same features with a zero gate gives 0
    zero_head = _small_head(seed=5)
    _, zero_result = _run(zero_head, volume, seed=3)
    assert zero_result['alpha']['shuffle_delta_mean'] < 1e-6


def test_region_masks_from_synthetic_volume_partition_foreground():
    volume = synthetic_volume(shape=(20, 24, 24), kind='structured', seed=1234)
    label = volume['label']
    masks = region_masks(label)
    fg_share = float(masks['foreground'].float().mean())
    assert 0.05 < fg_share < 0.4
    assert int(masks['boundary'].sum()) > 0
    assert int(masks['interior'].sum()) > 0
    assert int(masks['background'].sum()) > int(masks['boundary'].sum())
    assert int(masks['boundary'].sum()) == int(masks['boundary_fg'].sum()) + int(masks['boundary_bg'].sum())


# --------------------------------------------------------------------------- checkpoint rebuild
def _probe_args(checkpoint=None, **overrides):
    values = {
        'checkpoint': checkpoint,
        'random': checkpoint is None,
        'head': None,
        'seed': 2026,
    }
    for key in CONSTRUCTOR_KEYS:
        values[key] = None
    values.update(overrides)
    return SimpleNamespace(**values)


def test_checkpoint_moe_config_rebuild_roundtrip(tmp_path):
    torch.manual_seed(0)
    seed_everything(2026)
    original = kaiming_normal_init_weight(build_moe_model(
        1, 14, head='adaptive', num_heads=4, expert_prior='full',
        head_scale='variance', gate_scope='voxel', gate_hidden=0,
        gate_temp=0.5, gate_init_std=0.1, gate_norm='none',
        div_weight=0.05, balance_weight=0.01, gate_entropy_weight=0.0)).eval()
    feature = torch.randn(1, 16, 4, 8, 8)
    with torch.no_grad():
        expected = original.classifier(feature)
    checkpoint = tmp_path / 'latest.pth'
    torch.save({
        'model': original.state_dict(),
        'moe_config': original.moe_config,
        'head': 'adaptive',
        'epoch': 3,
    }, checkpoint)
    rebuilt, info = build_probe_model(_probe_args(str(checkpoint)), 14)
    assert info['source'] == 'checkpoint' and info['head'] == 'adaptive'
    assert info['moe_config'] == original.moe_config
    assert info['moe_config']['gate_temp'] == pytest.approx(0.5)
    assert info['moe_config']['gate_init_std'] == pytest.approx(0.1)
    assert info['moe_config']['div_weight'] == pytest.approx(0.05)
    assert info['moe_config']['logit_scale'] == pytest.approx(2.0)  # sqrt(4), variance mode
    # the checkpoint's own config wins over conflicting CLI fallback flags
    ignored, ignored_info = build_probe_model(
        _probe_args(str(checkpoint), head='avg', head_scale='unit', num_heads=8, gate_temp=2.0), 14)
    assert ignored_info['head'] == 'adaptive'
    assert ignored_info['moe_config']['head_scale'] == 'variance'
    assert ignored_info['moe_config']['num_heads'] == 4
    with torch.no_grad():
        assert torch.allclose(rebuilt.classifier(feature), expected, atol=1e-6)
        assert torch.allclose(ignored.classifier(feature), expected, atol=1e-6)
    # round-trip through JSON-serialisable config too (as stored in summary/checkpoint)
    import json
    assert json.loads(json.dumps(original.moe_config)) == original.moe_config


def test_checkpoint_without_moe_config_uses_cli_fallback(tmp_path):
    # single-head checkpoint: no moe_config -> infer/fallback from state keys and CLI flags
    torch.manual_seed(1)
    single = kaiming_normal_init_weight(build_moe_model(1, 14, head='single')).eval()
    feature = torch.randn(1, 16, 4, 8, 8)
    with torch.no_grad():
        expected = single.classifier(feature)
    path = tmp_path / 'single.pth'
    torch.save({'model': single.state_dict()}, path)
    rebuilt, info = build_probe_model(_probe_args(str(path)), 14)
    assert info['source'] == 'checkpoint' and info['head'] == 'single'
    with torch.no_grad():
        assert torch.allclose(rebuilt.classifier(feature), expected, atol=1e-6)
    # no moe_config, but explicit fallback flags build the requested MoE head
    adaptive = kaiming_normal_init_weight(build_moe_model(1, 14, head='adaptive')).eval()
    path2 = tmp_path / 'adaptive.pth'
    torch.save({'model': adaptive.state_dict()}, path2)
    rebuilt2, info2 = build_probe_model(
        _probe_args(str(path2), head='adaptive', num_heads=4, gate_scope='voxel'), 14)
    assert info2['head'] == 'adaptive'
    with torch.no_grad():
        assert torch.allclose(rebuilt2.classifier(feature), adaptive.classifier(feature), atol=1e-6)


def test_random_init_uses_cli_head_flags():
    args = _probe_args(head='adaptive', num_heads=2, gate_init_std=0.0, gate_scope='voxel')
    model, info = build_probe_model(args, 14)
    assert info['source'] == 'random' and info['head'] == 'adaptive'
    assert info['moe_config']['num_heads'] == 2
    assert info['moe_config']['logit_scale'] == pytest.approx(math.sqrt(2.0))
    # random init is deterministic for a fixed seed and all experts receive nonzero gradient
    model2, _ = build_probe_model(args, 14)
    for (name, p1), (_, p2) in zip(model.named_parameters(), model2.named_parameters()):
        assert torch.equal(p1, p2), name
    feature = torch.randn(1, 16, 4, 8, 8)
    out = model.classifier(feature)
    target = torch.randint(0, 14, (1, 4, 8, 8))
    nn.functional.cross_entropy(out, target).backward()
    head = model.classifier
    assert all(w.grad is not None and w.grad.abs().sum() > 0 for w in head._expert_weights())
    assert head.gate.weight.grad is not None and head.gate.weight.grad.abs().sum() > 0
