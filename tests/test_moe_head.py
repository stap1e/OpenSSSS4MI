"""MoE classification head: math, initialisation parity, routing statistics and the shared loop."""
import copy
import csv
import json
import logging
import math

import h5py
import numpy as np
import pytest
import torch
import torch.nn.functional as F
import yaml
from torch import nn

from models.model import kaiming_normal_init_weight, unet_3D_wtcls
from models.moe_head import (
    MoEHead,
    build_moe_model,
    unet_3D_wtcls_moe,
)
from semi.FixMatchMoE import (
    HEAD_ALIASES,
    MoEStats,
    MoeRun,
    SAMPLE_STRIDES,
    aux_active,
    default_exp,
    get_parser,
    make_step_ema_teacher_moe,
    moe_kwargs,
    normalize_head,
    validate_args,
)
from utils import semi_runner
from utils import util as util_mod


# --------------------------------------------------------------------------- references
def _ref_expert_logits(head, feature):
    """Independent per-expert logits from the head's current weights."""
    weights = head._expert_weights()
    biases = head._expert_biases()
    outs = []
    for k, (weight, bias) in enumerate(zip(weights, biases)):
        w = weight.detach().reshape(head.num_classes, -1, 1, 1, 1)
        if head.weight_bank is not None:
            group = feature[:, k * head.group_size:(k + 1) * head.group_size]
        else:
            group = feature
        outs.append(F.conv3d(group, w, bias.detach()))
    return outs


def _ref_alpha(head, feature):
    """Independent gate alpha in fp32."""
    with torch.autocast(device_type=feature.device.type, enabled=False):
        x = feature.float()
        if head.gate_scope == 'voxel':
            x = x.flatten(2).transpose(1, 2)
            if head.gate_norm == 'l2':
                x = F.normalize(x, p=2, dim=-1, eps=head.eps)
            logits = head.gate(x).transpose(1, 2).reshape(feature.shape[0], head.num_heads, *feature.shape[2:])
        else:
            x = x.mean(dim=(2, 3, 4))
            if head.gate_norm == 'l2':
                x = F.normalize(x, p=2, dim=-1, eps=head.eps)
            logits = head.gate(x).view(feature.shape[0], head.num_heads, 1, 1, 1)
    return torch.softmax(logits / head.gate_temp, dim=1)


def _set_experts(head, weights, biases):
    with torch.no_grad():
        for k, target in enumerate(head._expert_weights()):
            target.copy_(weights[k].reshape(target.shape))
        for k, target in enumerate(head._expert_biases()):
            target.copy_(biases[k])


def _identical_experts(head, weight, bias):
    _set_experts(head, [weight] * head.num_heads, [bias] * head.num_heads)


# --------------------------------------------------------------------------- math
def test_adaptive_fusion_matches_reference_math():
    torch.manual_seed(0)
    head = MoEHead(nn.Conv3d(16, 5, 1), fusion='adaptive', num_heads=4)
    feature = torch.randn(2, 16, 6, 8, 8)
    with torch.no_grad():
        head.gate.weight.normal_(0.0, 0.5)
        head.gate.bias.normal_(0.0, 0.1)
    out = head(feature)
    logits = _ref_expert_logits(head, feature)
    alpha = _ref_alpha(head, feature)
    expected = math.sqrt(4) * sum(alpha[:, k:k + 1] * logits[k] for k in range(4))
    torch.testing.assert_close(out, expected, rtol=1e-5, atol=1e-5)

    unit = MoEHead(nn.Conv3d(16, 5, 1), fusion='adaptive', num_heads=4, head_scale='unit')
    with torch.no_grad():
        unit.gate.weight.copy_(head.gate.weight)
        unit.gate.bias.copy_(head.gate.bias)
        for k in range(4):
            unit.heads[k].weight.copy_(head.heads[k].weight)
            unit.heads[k].bias.copy_(head.heads[k].bias)
    expected_unit = sum(alpha[:, k:k + 1] * logits[k] for k in range(4))
    torch.testing.assert_close(unit(feature), expected_unit, rtol=1e-5, atol=1e-5)


def test_avg_and_concat_match_reference_math():
    torch.manual_seed(1)
    feature = torch.randn(2, 16, 6, 8, 8)
    avg = MoEHead(nn.Conv3d(16, 5, 1), fusion='avg', num_heads=4)
    logits = _ref_expert_logits(avg, feature)
    torch.testing.assert_close(avg(feature), 0.5 * sum(logits), rtol=1e-5, atol=1e-5)  # sqrt(4)/4

    avg_unit = MoEHead(nn.Conv3d(16, 5, 1), fusion='avg', num_heads=4, head_scale='unit')
    logits_unit = _ref_expert_logits(avg_unit, feature)
    torch.testing.assert_close(avg_unit(feature), sum(logits_unit) / 4, rtol=1e-5, atol=1e-5)

    concat = MoEHead(nn.Conv3d(16, 5, 1), fusion='concat', num_heads=4)
    logits_c = _ref_expert_logits(concat, feature)
    expected_init = 0.5 * sum(logits_c)
    torch.testing.assert_close(concat(feature), expected_init, rtol=1e-5, atol=1e-5)
    weight = concat.combiner.weight.detach()
    eye = torch.eye(5)
    for k in range(4):
        torch.testing.assert_close(weight[:, k * 5:(k + 1) * 5], eye / 2)
    assert torch.count_nonzero(concat.combiner.bias) == 0

    with torch.no_grad():
        concat.combiner.weight.normal_()
        concat.combiner.bias.normal_()
    out = concat(feature)
    cat = torch.cat([_ref_expert_logits(concat, feature)[k] for k in range(4)], dim=1)
    expected = F.linear(cat.flatten(2).transpose(1, 2), concat.combiner.weight, concat.combiner.bias)
    expected = expected.transpose(1, 2).reshape_as(out)
    torch.testing.assert_close(out, expected, rtol=1e-5, atol=1e-5)

    concat_unit = MoEHead(nn.Conv3d(16, 5, 1), fusion='concat', num_heads=4, head_scale='unit')
    weight = concat_unit.combiner.weight.detach()
    for k in range(4):
        torch.testing.assert_close(weight[:, k * 5:(k + 1) * 5], eye / 4)


def test_split_matches_sum_of_channel_groups():
    torch.manual_seed(2)
    conv = nn.Conv3d(16, 5, 1)
    head = MoEHead(conv, fusion='split', num_heads=4)
    assert head.expert_prior == 'grouped' and head.weight_bank is conv and len(head.heads) == 0
    assert head.group_size == 4
    feature = torch.randn(2, 16, 6, 8, 8)
    logits = _ref_expert_logits(head, feature)
    expected = sum(logits)
    out = head(feature)
    torch.testing.assert_close(out, expected, rtol=1e-5, atol=1e-5)
    # The four group blocks are disjoint and cover all 16 feature channels.
    covered = torch.cat([w.reshape(5, -1) for w in head._expert_weights()], dim=1)
    torch.testing.assert_close(covered, conv.weight.detach().reshape(5, 16))
    # 16*5 weights + 4*5 biases, as K independent group heads.
    assert sum(p.numel() for p in head.parameters()) == 16 * 5 + 4 * 5


def test_variance_scaled_uniform_fusion_reduces_to_baseline():
    """With identical heads, unit avg/adaptive equal the baseline; split is exact by blocks."""
    torch.manual_seed(3)
    conv = nn.Conv3d(16, 5, 1)
    weight = conv.weight.detach()
    bias = conv.bias.detach()
    feature = torch.randn(2, 16, 6, 8, 8)
    baseline = F.conv3d(feature, weight, bias)

    for fusion in ('avg', 'adaptive'):
        head = MoEHead(nn.Conv3d(16, 5, 1), fusion=fusion, num_heads=4, head_scale='unit')
        _identical_experts(head, weight, bias)
        torch.testing.assert_close(head(feature), baseline, rtol=1e-5, atol=1e-5)

    # split: block-diagonal weights and biases whose sum equals the baseline bias.
    split = MoEHead(nn.Conv3d(16, 5, 1), fusion='split', num_heads=4)
    block_weight = torch.zeros_like(split.weight_bank.weight)
    for k in range(4):
        block_weight[:, k * 4:(k + 1) * 4] = weight[:, k * 4:(k + 1) * 4]
    with torch.no_grad():
        split.weight_bank.weight.copy_(block_weight)
        split.group_bias.copy_(bias.unsqueeze(0).expand(4, -1) / 4)
    torch.testing.assert_close(split(feature), baseline, rtol=1e-5, atol=1e-5)


def test_gate_variants_and_validation():
    torch.manual_seed(4)
    feature = torch.randn(2, 16, 6, 8, 8)
    head = MoEHead(nn.Conv3d(16, 5, 1), fusion='adaptive', num_heads=4)
    alpha = head._gate_alpha(feature)
    assert alpha.shape == (2, 4, 6, 8, 8)
    torch.testing.assert_close(alpha, torch.full_like(alpha, 0.25))  # gate weights 0 -> uniform
    torch.testing.assert_close(head(feature), math.sqrt(4) * sum(_ref_expert_logits(head, feature)) / 4)

    for kwargs in (
        {'gate_init_std': 0.2},
        {'gate_init_std': 0.1, 'gate_temp': 0.5},
        {'gate_init_std': 0.2, 'gate_hidden': 8},
        {'gate_init_std': 0.2, 'gate_norm': 'l2'},
        {'gate_init_std': 0.2, 'gate_scope': 'sample'},
    ):
        variant = MoEHead(nn.Conv3d(16, 5, 1), fusion='adaptive', num_heads=4, **kwargs)
        out = variant(feature)
        a = _ref_alpha(variant, feature)
        logits = _ref_expert_logits(variant, feature)
        expected = math.sqrt(4) * sum(a[:, k:k + 1] * logits[k] for k in range(4))
        torch.testing.assert_close(out, expected, rtol=1e-4, atol=1e-4)
        assert torch.isfinite(out).all()
        if kwargs.get('gate_scope') == 'sample':
            assert a.shape == (2, 4, 1, 1, 1)
        assert torch.allclose(a.sum(dim=1), torch.ones_like(a.sum(dim=1)), atol=1e-5)
        assert torch.all(a >= 0)

    with pytest.raises(ValueError):
        MoEHead(nn.Conv3d(16, 5, 1), fusion='avg', balance_weight=0.1)
    with pytest.raises(ValueError):
        MoEHead(nn.Conv3d(16, 5, 1), fusion='split', num_heads=3)
    with pytest.raises(ValueError):
        MoEHead(nn.Conv3d(16, 5, 1), fusion='adaptive', gate_temp=0.0)
    with pytest.raises(ValueError):
        MoEHead(nn.Conv3d(16, 5, 1), fusion='adaptive', div_weight=-1.0)
    with pytest.raises(ValueError):
        MoEHead(nn.Conv3d(16, 5, 1), fusion='adaptive', num_heads=0)
    with pytest.raises(ValueError):
        MoEHead(nn.Conv3d(16, 5, 1), fusion='nope')
    with pytest.raises(ValueError):
        MoEHead(nn.Conv3d(16, 5, 1), fusion='avg', class_num=7)


# --------------------------------------------------------------------------- initialisation
PARITY_CASES = (
    ('avg', 'full', {}),
    ('avg', 'grouped', {}),
    ('concat', 'full', {}),
    ('concat', 'grouped', {}),
    ('split', 'grouped', {}),
    ('adaptive', 'full', {}),
    ('adaptive', 'grouped', {}),
    ('adaptive', 'full', {'num_heads': 2}),
    ('adaptive', 'full', {'num_heads': 8}),
    ('adaptive', 'full', {'head_scale': 'unit'}),
    ('adaptive', 'grouped', {'num_heads': 8}),
)


def test_initialisation_parity_and_rng_state():
    nclass = 14
    torch.manual_seed(2026)
    base = kaiming_normal_init_weight(unet_3D_wtcls(1, nclass))
    base_rng = torch.get_rng_state()
    base_params = dict(base.named_parameters())
    for head, prior, overrides in PARITY_CASES:
        torch.manual_seed(2026)
        model = kaiming_normal_init_weight(build_moe_model(
            1, nclass, head=head, expert_prior=prior, **overrides))
        assert torch.equal(torch.get_rng_state(), base_rng), (head, prior, overrides)
        params = dict(model.named_parameters())
        for name, value in base_params.items():
            if name.startswith(('encoder.', 'decoder.')):
                assert torch.equal(params[name], value), (head, prior, overrides, name)
        if prior == 'grouped':
            assert torch.equal(params['classifier.weight_bank.weight'], base_params['classifier.weight'])
        else:
            assert torch.equal(params['classifier.heads.0.weight'], base_params['classifier.weight'])
            assert torch.equal(params['classifier.heads.0.bias'], base_params['classifier.bias'])


def test_initial_logit_variance_matches_single_head_on_average():
    """Variance scaling: over random draws, every arm's initial logit std matches the baseline."""
    feature = torch.randn(2, 16, 8, 8, 8)  # iid channels
    seeds = range(2026, 2032)
    single = []
    for seed in seeds:
        torch.manual_seed(seed)
        conv = kaiming_normal_init_weight(nn.Conv3d(16, 14, 1))
        with torch.no_grad():
            single.append(float(conv(feature).std()))
    baseline_mean = sum(single) / len(single)
    cases = (('avg', 'full', {}), ('split', 'grouped', {}), ('adaptive', 'full', {}),
             ('adaptive', 'grouped', {}), ('concat', 'full', {}))
    for head, prior, overrides in cases:
        values = []
        for seed in seeds:
            torch.manual_seed(seed)
            conv = kaiming_normal_init_weight(nn.Conv3d(16, 14, 1))
            moe = MoEHead(conv, fusion=head, num_heads=4, expert_prior=prior, **overrides).eval()
            with torch.no_grad():
                values.append(float(moe(feature).std()))
        ratio = (sum(values) / len(values)) / baseline_mean
        assert 0.85 <= ratio <= 1.15, (head, prior, ratio, values, baseline_mean)

    # unit scale is intentionally not variance-preserving: avg/adaptive are ~1/sqrt(K); split
    # is already variance-preserving because kaiming-normal blocks have the full fan-in scale.
    torch.manual_seed(2026)
    conv = kaiming_normal_init_weight(nn.Conv3d(16, 14, 1))
    split_conv = kaiming_normal_init_weight(nn.Conv3d(16, 14, 1))
    with torch.no_grad():
        single_std = float(conv(feature).std())
        avg_unit = MoEHead(conv, fusion='avg', num_heads=4, head_scale='unit').eval()
        split_unit = MoEHead(split_conv, fusion='split', num_heads=4, head_scale='unit').eval()
        avg_ratio = float(avg_unit(feature).std()) / single_std
        split_ratio = float(split_unit(feature).std()) / single_std
    assert 0.3 <= avg_ratio <= 0.7  # ~1/2
    assert 0.8 <= split_ratio <= 1.2  # ~1


# --------------------------------------------------------------------------- auxiliaries
def test_aux_losses_values_and_gradients():
    torch.manual_seed(5)
    head = MoEHead(nn.Conv3d(16, 5, 1), fusion='adaptive', num_heads=4,
                   div_weight=0.05, balance_weight=0.01, gate_entropy_weight=0.02)
    feature = torch.randn(2, 16, 6, 8, 8, requires_grad=True)
    with torch.no_grad():
        head.gate.weight.normal_(0.0, 0.3)
    out, aux = head(feature, return_aux=True)
    assert set(aux) == {'loss', 'div', 'balance', 'entropy'}
    alpha = _ref_alpha(head, feature)
    div_ref = head.divergence()
    balance_ref = 4 * alpha.mean(dim=(0, 2, 3, 4)).pow(2).sum() - 1
    entropy_ref = -(alpha * alpha.clamp_min(1e-12).log()).sum(dim=1).mean()
    torch.testing.assert_close(aux['div'], torch.tensor(div_ref), rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(aux['balance'], balance_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(aux['entropy'], entropy_ref, rtol=1e-5, atol=1e-5)
    expected = 0.05 * aux['div'] + 0.01 * aux['balance'] + 0.02 * aux['entropy']
    torch.testing.assert_close(aux['loss'], expected, rtol=1e-5, atol=1e-5)

    # Auxiliary gradients reach every expert, the gate and the feature.
    for p in head.parameters():
        p.grad = None
    aux['loss'].backward()
    assert all(w.grad is not None and w.grad.abs().sum() > 0 for w in head._expert_weights())
    assert head.gate.weight.grad is not None and head.gate.weight.grad.abs().sum() > 0
    assert feature.grad is not None and feature.grad.abs().sum() > 0

    # The main loss reaches every expert and the gate even at uniform init.
    head2 = MoEHead(nn.Conv3d(16, 5, 1), fusion='adaptive', num_heads=4)
    feature2 = torch.randn(2, 16, 6, 8, 8)
    out2 = head2(feature2)
    F.cross_entropy(out2, torch.randint(0, 5, (2, 6, 8, 8))).backward()
    assert all(w.grad is not None and w.grad.abs().sum() > 0 for w in head2._expert_weights())
    assert head2.gate.weight.grad is not None and head2.gate.weight.grad.abs().sum() > 0

    # At uniform init the balance/entropy terms have zero gate gradient, and div is 0 for identical heads.
    uniform = MoEHead(nn.Conv3d(16, 5, 1), fusion='adaptive', num_heads=4,
                      div_weight=0.05, balance_weight=0.01, gate_entropy_weight=0.02)
    _, aux_u = uniform(feature2, return_aux=True)
    torch.testing.assert_close(aux_u['balance'], torch.zeros(()), rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(aux_u['entropy'], torch.tensor(math.log(4)), rtol=1e-5, atol=1e-5)
    assert float(aux_u['loss'].detach()) == pytest.approx(
        0.05 * uniform.divergence() + 0.02 * math.log(4), abs=1e-5)

    # Pure arm: no aux terms; div only when asked.
    plain = MoEHead(nn.Conv3d(16, 5, 1), fusion='avg', num_heads=4)
    _, aux_plain = plain(feature2, return_aux=True)
    assert float(aux_plain['loss'].detach()) == 0.0
    with pytest.raises(ValueError):
        MoEHead(nn.Conv3d(16, 5, 1), fusion='avg', num_heads=4, gate_entropy_weight=0.1)


def test_aux_helper_and_reference_rejection():
    args = get_parser('FLARE10').parse_args(['--head', 'adaptive', '--div_weight', '0.05'])
    assert aux_active(args) and make_step_ema_teacher_moe(args) is not None
    assert make_step_ema_teacher_moe(get_parser('FLARE10').parse_args([])) is None
    ref = get_parser('FLARE10').parse_args(['--head', 'adaptive', '--div_weight', '0.05',
                                           '--protocol', 'reference'])
    with pytest.raises(ValueError):
        validate_args(ref)
    cps = get_parser('FLARE10').parse_args(['--head', 'adaptive', '--div_weight', '0.05',
                                           '--paradigm', 'cps'])
    with pytest.raises(ValueError):
        validate_args(cps)


# --------------------------------------------------------------------------- diagnostics
def test_diagnostics_shapes_alpha_and_sample_scope():
    torch.manual_seed(6)
    feature = torch.randn(2, 16, 8, 16, 16)
    head = MoEHead(nn.Conv3d(16, 5, 1), fusion='adaptive', num_heads=4)
    diag = head.diagnostics(feature, strides=SAMPLE_STRIDES)
    # 8/2 * 16/4 * 16/4 = 4*4*4 = 64 sampled voxels per item.
    assert diag['head_logits'].shape == (4, 2 * 64, 5)
    assert diag['alpha'].shape == (2 * 64, 4)
    torch.testing.assert_close(diag['alpha'], torch.full_like(diag['alpha'], 0.25))
    assert diag['alpha'].sum(dim=1).tolist() == pytest.approx([1.0] * 128)

    sample = MoEHead(nn.Conv3d(16, 5, 1), fusion='adaptive', num_heads=4,
                     gate_scope='sample', gate_init_std=0.4)
    diag_s = sample.diagnostics(feature, strides=SAMPLE_STRIDES)
    assert diag_s['alpha'].shape == (2 * 64, 4)
    # Per-sample weights repeat over the 64 sampled voxels of each item.
    torch.testing.assert_close(diag_s['alpha'][:64], diag_s['alpha'][0:1].expand(64, 4))
    torch.testing.assert_close(diag_s['alpha'][64:], diag_s['alpha'][64:65].expand(64, 4))

    for fusion in ('avg', 'concat', 'split'):
        other = MoEHead(nn.Conv3d(16, 5, 1), fusion=fusion, num_heads=4)
        diag_o = other.diagnostics(feature, strides=SAMPLE_STRIDES)
        assert diag_o['alpha'] is None
        assert diag_o['head_logits'].shape == (4, 2 * 64, 5)


def test_moe_stats_identical_heads_and_uniform_routing():
    torch.manual_seed(7)
    feature = torch.randn(2, 16, 8, 16, 16)
    head = MoEHead(nn.Conv3d(16, 5, 1), fusion='adaptive', num_heads=4)
    weight = torch.randn(5, 16, 1, 1, 1)
    bias = torch.randn(5)
    _identical_experts(head, weight, bias)
    stats = MoEStats(head)
    with torch.no_grad():
        head(feature)  # no grad -> ignored
    assert stats.take() == {}
    head(feature).sum().backward()
    row = stats.take()
    assert set(row) == {
        'head_corr_mean', 'head_corr_max', 'head_agree_mean', 'head_agree_min',
        'head_wcos_mean', 'head_wcos_max', 'aux_div',
        'alpha_h0', 'alpha_h1', 'alpha_h2', 'alpha_h3', 'alpha_std_mean', 'alpha_entropy',
        'alpha_max_share', 'alpha_share_max', 'alpha_share_min', 'gate_w_norm',
        'aux_balance', 'aux_entropy',
    }
    assert row['head_corr_mean'] == pytest.approx(1.0, abs=1e-5)
    assert row['head_corr_max'] == pytest.approx(1.0, abs=1e-5)
    assert row['head_agree_mean'] == pytest.approx(1.0, abs=1e-5)
    assert row['head_agree_min'] == pytest.approx(1.0, abs=1e-5)
    assert row['head_wcos_mean'] == pytest.approx(1.0, abs=1e-5)
    assert row['head_wcos_max'] == pytest.approx(1.0, abs=1e-5)
    assert row['aux_div'] == pytest.approx(1.0, abs=1e-5)
    for k in range(4):
        assert row[f'alpha_h{k}'] == pytest.approx(0.25, abs=1e-6)
    assert row['alpha_std_mean'] == pytest.approx(0.0, abs=1e-6)
    assert row['alpha_entropy'] == pytest.approx(math.log(4), abs=1e-5)
    assert row['alpha_max_share'] == pytest.approx(0.25, abs=1e-6)
    assert row['alpha_share_max'] == pytest.approx(1.0, abs=1e-6)
    assert row['alpha_share_min'] == pytest.approx(1.0, abs=1e-6)
    assert row['gate_w_norm'] == pytest.approx(0.0, abs=1e-8)
    assert row['aux_balance'] == pytest.approx(0.0, abs=1e-6)
    assert row['aux_entropy'] == pytest.approx(math.log(4), abs=1e-5)
    assert stats.take() == {}  # each window is reported once

    avg = MoEHead(nn.Conv3d(16, 5, 1), fusion='avg', num_heads=4)
    _identical_experts(avg, weight, bias)
    stats_avg = MoEStats(avg)
    avg(feature).sum().backward()
    row_avg = stats_avg.take()
    assert set(row_avg) == {
        'head_corr_mean', 'head_corr_max', 'head_agree_mean', 'head_agree_min',
        'head_wcos_mean', 'head_wcos_max', 'aux_div',
    }
    assert row_avg['head_corr_mean'] == pytest.approx(1.0, abs=1e-5)
    assert row_avg['aux_div'] == pytest.approx(1.0, abs=1e-5)


def test_moe_stats_ignores_teacher_and_validation_forwards():
    torch.manual_seed(8)
    model = build_moe_model(1, 4, head='adaptive', num_heads=4,
                            div_weight=0.0, balance_weight=0.0, gate_entropy_weight=0.0)
    stats = MoEStats(model.classifier)
    x = torch.randn(1, 1, 16, 32, 32)
    model(x).sum().backward()  # student training forward
    teacher = copy.deepcopy(model).eval()
    with torch.no_grad():
        teacher(x)
        teacher(x)
    row = stats.take()
    assert row and row['head_corr_max'] <= 1.0 + 1e-6
    with torch.no_grad():
        model(x)
        teacher(x)
    assert stats.take() == {}
    model.train()
    model(x).sum().backward()
    assert stats.take() != {}


def test_moe_stats_teacher_selection_rate():
    torch.manual_seed(9)
    model = build_moe_model(1, 4, head='adaptive', num_heads=4)
    stats = MoEStats(model.classifier, conf_thresh=0.34)
    x = torch.randn(1, 1, 16, 32, 32)
    teacher = copy.deepcopy(model).eval()
    with torch.no_grad():
        teacher_out = teacher(x)
    model(x).sum().backward()  # grad-enabled student forward consumes the teacher sample
    sample = (slice(None), slice(None), *[slice(None, None, int(s)) for s in SAMPLE_STRIDES])
    # The teacher sample is the strided 1/32 subsample (16x32x32 -> 8x8x8), not one voxel.
    assert stats.teacher_voxels == 1 * 8 * 8 * 8
    conf, pred = teacher_out[sample].softmax(1).max(1)
    selected = conf >= 0.34
    row = stats.take()
    assert row['select_rate'] == pytest.approx(selected.float().mean().item())
    assert row['select_fg_share'] == pytest.approx(((selected & (pred > 0)).sum() / selected.sum()).item())
    # Validation-like no-grad forwards of either model are not counted.
    with torch.no_grad():
        teacher(x)
        teacher(x)
        model(x)
    assert stats.take() == {}
    model.train()
    with torch.no_grad():
        teacher(x)
    model(x).sum().backward()
    assert stats.take()['select_rate'] == pytest.approx(selected.float().mean().item())

    # The plain baseline classifier (H0) gets the same teacher acceptance diagnostics only.
    plain = nn.Conv3d(16, 4, 1)
    plain_stats = MoEStats(plain, conf_thresh=0.34)
    plain_teacher = copy.deepcopy(plain).eval()
    plain_input = torch.randn(1, 16, 16, 32, 32)  # the baseline classifier reads 16-ch features
    with torch.no_grad():
        plain_out = plain_teacher(plain_input)
    plain(plain_input).sum().backward()
    assert plain_stats.teacher_voxels == 1 * 8 * 8 * 8
    plain_row = plain_stats.take()
    assert set(plain_row) == {'select_rate', 'select_fg_share'}
    conf_p, pred_p = plain_out[sample].softmax(1).max(1)
    sel_p = conf_p >= 0.34
    assert plain_row['select_rate'] == pytest.approx(sel_p.float().mean().item())


def test_moe_run_csv_summary_and_single_head(tmp_path):
    run = MoeRun()
    args = get_parser('FLARE10').parse_args(['--head', 'adaptive', '--num_heads', '4'])
    cfg = {'nclass': 3, 'conf_thresh': 0.95}
    model = run.make_model(args, cfg)
    teacher = copy.deepcopy(model).eval()
    torch.manual_seed(1)
    out = model(torch.randn(1, 1, 16, 32, 32))
    out.sum().backward()
    run.csv_path = str(tmp_path / 'epoch_metrics.csv')
    row = run.epoch_metrics(model, teacher, 0)
    assert row and 'alpha_h0' in row
    model(torch.randn(1, 1, 16, 32, 32)).sum().backward()
    row2 = run.epoch_metrics(model, teacher, 1)
    assert set(row2) <= set(row)
    with open(run.csv_path, newline='') as f:
        rows = list(csv.DictReader(f))
    assert [r['epoch'] for r in rows] == ['0', '1'] and 'alpha_entropy' in rows[0]
    summary = run.extra_summary(args)
    assert summary['head'] == 'adaptive' and summary['head_params'] == 4 * (16 * 3 + 3) + 16 * 4 + 4
    assert summary['moe_config']['fusion'] == 'adaptive' and summary['moe_config']['num_heads'] == 4
    assert summary['total_params_m'] > 0 and 0 < summary['head_param_share'] < 0.01
    assert summary['last_alpha_entropy'] == row2['alpha_entropy']

    single = MoeRun()
    args_s = get_parser('FLARE10').parse_args(['--head', 'single'])
    model_s = single.make_model(args_s, cfg)
    assert single.stats is not None
    assert single.epoch_metrics(model_s, None, 0) == {}
    single.csv_path = str(tmp_path / 'single_metrics.csv')
    teacher_s = copy.deepcopy(model_s).eval()
    x_s = torch.randn(1, 1, 16, 32, 32)
    with torch.no_grad():
        teacher_s(x_s)
    model_s(x_s).sum().backward()
    row_s = single.epoch_metrics(model_s, teacher_s, 0)
    assert set(row_s) == {'select_rate', 'select_fg_share'}
    summary_s = single.extra_summary(args_s)
    assert summary_s['head'] == 'single' and summary_s['head_params'] == 16 * 3 + 3
    assert summary_s['moe_config']['fusion'] == 'single'
    assert summary_s['last_select_rate'] == row_s['select_rate']


# --------------------------------------------------------------------------- CLI
def test_parser_defaults_aliases_and_validation():
    parser = get_parser('FLARE10')
    args = parser.parse_args([])
    assert (args.head, args.num_heads, args.expert_prior, args.head_scale) == ('single', 4, 'full', 'variance')
    assert (args.gate_scope, args.gate_hidden, args.gate_temp, args.gate_init_std, args.gate_norm) == (
        'voxel', 0, 1.0, 0.0, 'none')
    assert (args.div_weight, args.balance_weight, args.gate_entropy_weight) == (0.0, 0.0, 0.0)
    assert args.paradigm == 'ema_teacher' and args.protocol == 'fast' and args.conf_thresh is None
    for alias, canonical in HEAD_ALIASES.items():
        assert normalize_head(alias) == canonical
    with pytest.raises(SystemExit):
        parser.parse_args(['--head', 'not-a-head'])
    assert default_exp(parser.parse_args([]), 'FixMatchMoE') == 'FixMatchMoE_single_FLARE10_seed2026'
    assert default_exp(parser.parse_args(['--head', 'avg']), 'FixMatchMoE') == 'FixMatchMoE_avg_k4_FLARE10_seed2026'
    assert default_exp(parser.parse_args(['--head', 'split']), 'FixMatchMoE') == 'FixMatchMoE_split_k4_grouped_FLARE10_seed2026'
    assert default_exp(parser.parse_args(['--head', 'adaptive', '--div_weight', '0.05', '--balance_weight', '0.01']),
                       'FixMatchMoE') == 'FixMatchMoE_adaptive_k4_div0.05_bal0.01_FLARE10_seed2026'
    assert default_exp(parser.parse_args(['--head', 'adaptive', '--gate_scope', 'sample', '--gate_temp', '0.5']),
                       'FixMatchMoE') == 'FixMatchMoE_adaptive_k4_gsample_t0.5_FLARE10_seed2026'

    validate_args(args)
    bad = [
        ['--head', 'avg', '--balance_weight', '0.1'],
        ['--head', 'avg', '--gate_entropy_weight', '0.1'],
        ['--head', 'single', '--div_weight', '0.1'],
        ['--head', 'adaptive', '--div_weight', '0.1', '--protocol', 'reference'],
        ['--head', 'adaptive', '--div_weight', '0.1', '--paradigm', 'no_ts'],
        ['--head', 'adaptive', '--paradigm', 'cps'],
        ['--head', 'avg', '--paradigm', 'no_ts'],
        ['--head', 'split', '--num_heads', '5'],
        ['--head', 'adaptive', '--gate_temp', '0'],
        ['--head', 'adaptive', '--gate_init_std', '-0.1'],
        ['--head', 'adaptive', '--div_weight', '-0.1'],
        ['--head', 'adaptive', '--num_heads', '0'],
    ]
    for argv in bad:
        with pytest.raises(ValueError):
            validate_args(parser.parse_args(argv))
    # config_fn applies --conf_thresh and validates.
    cfg = {'conf_thresh': 0.95}
    from semi.FixMatchMoE import apply_overrides
    apply_overrides(parser.parse_args(['--conf_thresh', '0.8']), cfg)
    assert cfg['conf_thresh'] == 0.8
    with pytest.raises(ValueError):
        apply_overrides(parser.parse_args(['--head', 'adaptive', '--div_weight', '0.1', '--protocol', 'reference']),
                        {'conf_thresh': 0.95})


def test_head_parameter_counts():
    expected = {
        ('single', 'full', 4): 238,
        ('avg', 'full', 4): 952,
        ('concat', 'full', 4): 1750,
        ('split', 'grouped', 4): 280,
        ('adaptive', 'full', 4): 1020,
        ('adaptive', 'grouped', 4): 348,
        ('avg', 'grouped', 4): 280,
        ('concat', 'grouped', 4): 1078,
    }
    for (head, prior, k), count in expected.items():
        model = build_moe_model(1, 14, head=head, expert_prior=prior, num_heads=k)
        assert sum(p.numel() for p in model.classifier.parameters()) == count, (head, prior, k)
    assert isinstance(build_moe_model(1, 14, head='single'), unet_3D_wtcls)
    assert not isinstance(build_moe_model(1, 14, head='single'), unet_3D_wtcls_moe)
    assert isinstance(build_moe_model(1, 14, head='adaptive'), unet_3D_wtcls_moe)


# --------------------------------------------------------------------------- end-to-end
def _write_tiny_dataset(root, nclass=3):
    rng = np.random.default_rng(1)
    for split, n in (('train_l', 2), ('train_u', 3), ('val', 1)):
        folder = root / ('unlabeled_h5' if split == 'train_u' else 'labeled_h5')
        folder.mkdir(exist_ok=True)
        names = [f'{split}{i}' for i in range(n)]
        (root / f'{split}.txt').write_text('\n'.join(names))
        for name in names:
            with h5py.File(folder / f'{name}.h5', 'w') as f:
                f['image'] = rng.normal(size=(40,) * 3).astype(np.float32)
                if split != 'train_u':
                    f['label'] = rng.integers(0, nclass, size=(40,) * 3, dtype=np.uint8)


def _tiny_args(root, config, head, extra=(), exp=None):
    argv = [
        '--head', head, '--device', 'cpu', '--base_dir', str(root), '--config', str(config),
        '--checkpoint_path', str(root / 'runs'), '--exp', exp or f'tiny_{head}', '--no-compute_hd95',
        *extra,
    ]
    return get_parser('FLARE10').parse_args(argv)


def _train_tiny(tmp_path, head, extra=(), exp=None, epochs=2):
    # init_log caches the 'global' logger by (name, level, log_file): reset it so each
    # simulated run in this process gets its own log file.
    logger = logging.getLogger('global')
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()
    util_mod.logs.clear()
    root = tmp_path / f'data_{head}_{len(extra)}'
    root.mkdir()
    _write_tiny_dataset(root)
    cfg = dict(dataset='flare22', crop_size=[32] * 3, val_patch_size=[32] * 3, nclass=3,
               epochs=epochs, lr=0.01, batch_size=1, conf_thresh=0.5)
    config = root / 'tiny.yaml'
    config.write_text(yaml.safe_dump(cfg))
    args = _tiny_args(root, config, head, extra=extra, exp=exp)
    cp_path = tmp_path / f'run_{head}_{len(extra)}'
    (cp_path / 'log').mkdir(parents=True)
    run = MoeRun()
    run.train(args, yaml.safe_load(config.read_text()), str(cp_path / 'log'), str(cp_path))
    return run, args, cp_path, cfg


def _fake_evaluate(loader, model, cfg, **kwargs):
    dice = torch.rand(cfg['nclass'] - 1)
    return [dice.mean(), dice, None, None]


def test_train_main_end_to_end_all_pure_arms(tmp_path, monkeypatch):
    monkeypatch.setattr(semi_runner, 'evaluate_3d', _fake_evaluate)
    expected_heads = {'single': 51, 'avg': 204, 'concat': 243, 'split': 60, 'adaptive': 272}
    cp_paths = {}
    for head, head_params in expected_heads.items():
        run, args, cp_path, cfg = _train_tiny(tmp_path, head, extra=['--protocol', 'reference'])
        cp_paths[head] = cp_path
        summary = json.loads((cp_path / 'summary.json').read_text())
        assert summary['head'] == head and summary['epochs_completed'] == 2
        assert summary['head_params'] == head_params, head
        assert summary['total_params_m'] > 5.0 and 0 < summary['head_param_share'] < 0.01
        state = torch.load(cp_path / 'latest.pth', weights_only=False)
        assert state['head'] == head and 'moe_config' in state and 'model_ema' in state
        if head == 'single':
            assert 'last_head_corr_mean' not in summary and 'last_alpha_entropy' not in summary
            assert 'last_select_rate' in summary and 'last_select_fg_share' in summary
            assert (cp_path / 'epoch_metrics.csv').exists()
            with open(cp_path / 'epoch_metrics.csv', newline='') as f:
                assert set(next(csv.DictReader(f))) == {'epoch', 'select_rate', 'select_fg_share'}
            assert summary['moe_config']['fusion'] == 'single'
            assert 'classifier.weight' in state['model']
        else:
            assert (cp_path / 'epoch_metrics.csv').exists()
            assert 'last_head_corr_mean' in summary and 'last_aux_div' in summary
            assert 'last_select_rate' in summary and 'last_select_fg_share' in summary
            assert summary['moe_config']['fusion'] == head
            text = (cp_path / 'log' / f'tiny_{head}').read_text()
            assert text.count('*** Epoch metrics:') == 2
            if head == 'adaptive':
                assert summary['moe_config']['gate_scope'] == 'voxel'
                for key in ('last_alpha_h0', 'last_alpha_entropy', 'last_alpha_max_share',
                            'last_gate_w_norm', 'last_aux_balance', 'last_aux_entropy'):
                    assert key in summary
                assert 0 <= summary['last_alpha_entropy'] <= math.log(4) + 1e-5
                assert 0.25 <= summary['last_alpha_max_share'] <= 1.0
                assert 'classifier.gate.weight' in state['model']
            else:
                assert 'last_alpha_entropy' not in summary
                assert 'last_aux_balance' not in summary
    # TensorBoard wiring of one run (the adaptive one).
    from tensorboard.backend.event_processing import event_accumulator
    events = event_accumulator.EventAccumulator(str(cp_paths['adaptive'] / 'log')).Reload()
    tags = set(events.Tags()['scalars'])
    assert {'epoch/alpha_entropy', 'epoch/alpha_max_share', 'epoch/head_corr_mean',
            'epoch/head_wcos_mean', 'epoch/aux_div', 'epoch/aux_balance'} <= tags


def test_train_main_end_to_end_aux_fast_step(tmp_path, monkeypatch):
    monkeypatch.setattr(semi_runner, 'evaluate_3d', _fake_evaluate)
    run, args, cp_path, cfg = _train_tiny(
        tmp_path, 'adaptive',
        extra=['--protocol', 'fast', '--no-gpu_aug', '--div_weight', '0.05', '--balance_weight', '0.01'],
        exp='tiny_aux')
    summary = json.loads((cp_path / 'summary.json').read_text())
    assert summary['head'] == 'adaptive' and summary['epochs_completed'] == 2
    assert summary['div_weight'] == 0.05 and summary['balance_weight'] == 0.01
    assert 'last_aux_balance' in summary and 'last_alpha_entropy' in summary
    state = torch.load(cp_path / 'latest.pth', weights_only=False)
    assert state['head'] == 'adaptive' and 'classifier.gate.weight' in state['model']
    text = (cp_path / 'log' / 'tiny_aux').read_text()
    assert 'Iters: 6/6' in text and 'loss:' in text
    # The custom step exists only for aux runs.
    ref_args = get_parser('FLARE10').parse_args(['--head', 'adaptive', '--protocol', 'fast', '--div_weight', '0.05'])
    assert make_step_ema_teacher_moe(ref_args) is not None
    assert make_step_ema_teacher_moe(get_parser('FLARE10').parse_args(['--protocol', 'fast'])) is None



def test_default_classifier_is_one_pointwise_conv():
    from semi.FixMatchSCD import build_model

    for make_model in (lambda: unet_3D_wtcls(1, 4),
                       lambda: semi_runner._default_model_fn(None, {'nclass': 4}),
                       lambda: build_model(4),
                       lambda: build_moe_model(1, 4)):
        model = make_model()
        assert type(model) is unet_3D_wtcls
        assert type(model.classifier) is nn.Conv3d
        assert model.classifier.kernel_size == (1, 1, 1)
        assert model.classifier.out_channels == 4
        assert set(model.classifier.state_dict()) == {'weight', 'bias'}
