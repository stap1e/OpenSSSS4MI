"""Stage-1 classification heads (docs/SCD_HEAD_STAGE1_EXPERIMENTS.md): math, feature gradients,
init parity with the linear head, weight-decay grouping, CLI wiring and the launcher's names."""
import copy
import csv
import gc
import json
import logging
import math
import re
import shlex
import shutil
import subprocess
import sys
import weakref
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch
import yaml
from torch import nn

from models.model import (
    SCD_SCALE_INIT,
    SCDHead,
    WeightNormHead,
    kaiming_normal_init_weight,
    unet_3D_wtcls,
    unet_3D_wtcls_scd,
    unet_3D_wtcls_wn,
)
from semi import FixMatchSCD as entry
from scripts import scd_acceptance_match
from semi.FixMatchSCD import ARM_IDS, HEADS, SAMPLE_STRIDES, HeadStats, SCDRun, apply_overrides, build_model, default_exp, get_parser
from utils import semi_runner, util as util_module
from utils.datasets import DATASET_CONFIGS
from utils.fixmatch_protocol import reference_optimizer
from utils.head_stats import strided_sample
from utils.scd_arms import exp_name
from utils.util import DiceLoss

MODEL_CLASS = {'linear': unet_3D_wtcls, 'w_norm_linear': unet_3D_wtcls_wn, 'scd_fixed': unet_3D_wtcls_scd, 'scd': unet_3D_wtcls_scd}


def _reference_logits(weight, scale, feature):
    """z_ic = s * <w_c, f_i> / (|w_c| |f_i|) for every voxel, written out independently."""
    unit_w = weight.flatten(1)
    unit_w = unit_w / unit_w.norm(dim=1, keepdim=True)
    unit_f = feature.flatten(2)
    unit_f = unit_f / unit_f.norm(dim=1, keepdim=True)
    out = torch.einsum('oc,ncd->nod', unit_w, unit_f)
    return scale * out.reshape(feature.shape[0], weight.shape[0], *feature.shape[2:])


def _weight_norm_reference(weight, bias, feature):
    """z_ic = <w_c, f_i> / |w_c| + b_c, written out independently."""
    w = weight.flatten(1)
    out = torch.einsum('oc,ncd->nod', w / w.norm(dim=1, keepdim=True), feature.flatten(2))
    out = out.reshape(feature.shape[0], weight.shape[0], *feature.shape[2:])
    return out + bias.view(1, -1, 1, 1, 1)


def test_head_is_scaled_cosine_without_bias():
    torch.manual_seed(0)
    conv = nn.Conv3d(16, 5, 1)
    head = SCDHead(conv, scale_init=16.0)
    feature = torch.randn(2, 16, 6, 8, 8) * 3
    assert head.proj is conv and head.proj.bias is None
    assert head.scale.item() == pytest.approx(16.0)
    torch.testing.assert_close(head(feature), _reference_logits(conv.weight, head.scale, feature), rtol=1e-5, atol=1e-5)


def test_logits_depend_on_directions_only():
    torch.manual_seed(0)
    head = SCDHead(nn.Conv3d(16, 5, 1), scale_init=8.0)
    feature = torch.randn(1, 16, 4, 4, 4)
    out = head(feature)
    grown = SCDHead(nn.Conv3d(16, 5, 1), scale_init=8.0)
    grown.load_state_dict(head.state_dict())
    with torch.no_grad():
        grown.proj.weight.mul_(100.0)  # classifier weight norm x100
    torch.testing.assert_close(grown(feature), out, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(head(feature * 50.0), out, rtol=1e-4, atol=1e-4)  # feature norm x50
    assert out.abs().max().item() <= 8.0 + 1e-5  # logits are bounded by s


def test_scale_is_positive_and_learns():
    torch.manual_seed(0)
    head = SCDHead(nn.Conv3d(16, 3, 1), scale_init=4.0)
    feature = torch.randn(1, 16, 4, 4, 4, requires_grad=True)
    nn.functional.cross_entropy(head(feature), torch.zeros(1, 4, 4, 4, dtype=torch.long)).backward()
    assert head.scale_raw.grad is not None and torch.isfinite(head.scale_raw.grad)
    assert head.proj.weight.grad.abs().sum() > 0 and feature.grad.abs().sum() > 0
    with torch.no_grad():
        head.scale_raw.fill_(-40.0)
    assert 0.0 < head.scale.item() < 1e-6  # s approaches 0 but never reaches it


def test_fixed_scale_is_not_a_parameter():
    head = SCDHead(nn.Conv3d(16, 3, 1), scale_init=8.0, learn_scale=False)
    assert [name for name, _ in head.named_parameters()] == ['proj.weight']
    assert 'scale_raw' in dict(head.named_buffers())
    assert head.scale.item() == pytest.approx(8.0)
    with pytest.raises(ValueError):
        SCDHead(nn.Conv3d(16, 3, 1), scale_init=0.0)


def test_scd_shares_linear_head_initialisation():
    nclass = 14
    torch.manual_seed(2026)
    linear = kaiming_normal_init_weight(unet_3D_wtcls(1, nclass))
    rng_after_linear = torch.get_rng_state()
    torch.manual_seed(2026)
    scd = kaiming_normal_init_weight(unet_3D_wtcls_scd(1, nclass))
    assert torch.equal(rng_after_linear, torch.get_rng_state())  # samplers downstream draw the same numbers
    linear_params, scd_params = dict(linear.named_parameters()), dict(scd.named_parameters())
    expected = (set(linear_params) - {'classifier.bias', 'classifier.weight'}) | {'classifier.proj.weight', 'classifier.scale_raw'}
    assert set(scd_params) == expected
    for name, value in linear_params.items():
        if name == 'classifier.bias':  # the SCD head has no bias
            continue
        other = scd_params['classifier.proj.weight' if name == 'classifier.weight' else name]
        assert torch.equal(value, other), name


@pytest.mark.parametrize('head', HEADS)
def test_every_head_builds_and_trains(head):
    model = build_model(4, head)
    assert type(model) is MODEL_CLASS[head]
    out, feature = model(torch.randn(2, 1, 16, 32, 32), feature_need=True)
    assert out.shape == (2, 4, 16, 32, 32) and feature.shape == (2, 16, 16, 32, 32)
    assert torch.isfinite(out).all()
    nn.functional.cross_entropy(out, torch.zeros(2, 16, 32, 32, dtype=torch.long)).backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())


def test_scale_skips_weight_decay():
    model = unet_3D_wtcls_scd(1, 4)
    groups = semi_runner._optimizer_params(model)
    assert [g.get('weight_decay') for g in groups] == [None, 0.0]  # None = AdamW default
    assert groups[1]['params'] == [model.classifier.scale_raw]
    counted = [p for g in groups for p in g['params']]
    assert len(counted) == len(list(model.parameters())) and sum(p.numel() for p in counted) == sum(p.numel() for p in model.parameters())
    # The linear model keeps one plain group, as before.
    plain = unet_3D_wtcls(1, 4)
    assert not isinstance(semi_runner._optimizer_params(plain), list)
    assert sum(p.numel() for p in semi_runner._optimizer_params(plain)) == sum(p.numel() for p in plain.parameters())

    before_scale = model.classifier.scale_raw.detach().clone()
    before_weight = model.encoder.conv1.conv1[0].weight.detach().clone()
    optimizer = reference_optimizer(groups, lr=0.5)
    for p in model.parameters():
        p.grad = torch.zeros_like(p)
    optimizer.step()
    assert torch.equal(model.classifier.scale_raw, before_scale)  # no decay, no gradient
    torch.testing.assert_close(model.encoder.conv1.conv1[0].weight, before_weight * (1 - 0.5 * 0.001))


def test_head_stats_count_teacher_selection():
    torch.manual_seed(3)
    student = nn.Conv3d(4, 3, 1)  # a stand-in classifier on a 16x32x32 map, so the strides apply
    stats = HeadStats(student, conf_thresh=0.34)
    teacher = copy.deepcopy(student).eval()
    x = torch.randn(1, 4, 16, 32, 32)
    with torch.no_grad():
        teacher_out = teacher(x)
    student(x).sum().backward()  # the grad-enabled student forward commits the teacher sample
    sample = strided_sample()  # 1/32 of the voxels: every 2nd x 4th x 4th position
    conf, pred = teacher_out[sample].softmax(1).max(1)
    assert conf.numel() == (16 // 2) * (32 // 4) ** 2 == 512  # not one voxel per sample
    selected = conf >= 0.34
    assert selected.any()  # otherwise the shares below would be trivially zero
    row = stats.take()
    assert row['select_rate'] == pytest.approx(selected.float().mean().item())
    assert row['select_fg_share'] == pytest.approx(((selected & (pred > 0)).sum() / selected.sum()).item())
    with torch.no_grad():
        teacher(x)
        teacher(x)  # validation-like: never followed by a training forward
    assert stats.take() == {}


def _run_steps(run, head, steps=3, prepare=None):
    """EMA FixMatch steps through the entry's hooks; returns (student, teacher, losses)."""
    nclass = 4
    args = get_parser('FLARE10').parse_args(['--head', head])
    torch.manual_seed(42)
    student = kaiming_normal_init_weight(run.make_model(args, {'nclass': nclass, 'conf_thresh': 0.95}))
    teacher = copy.deepcopy(student).eval().requires_grad_(False)
    if prepare is not None:  # after the teacher copy, so that only the student is affected
        prepare(student)
    optimizer = reference_optimizer(semi_runner._optimizer_params(student), 0.01)
    img_x, img_w = torch.randn(2, 1, 16, 32, 32), torch.randn(2, 1, 16, 32, 32)
    mask_x = torch.randint(0, nclass, (2, 16, 32, 32))
    img_s = img_w + 0.1 * torch.randn_like(img_w)
    ignore = torch.zeros(2, 16, 32, 32, dtype=torch.long)
    torch.manual_seed(777)
    losses = None
    for iters in range(steps):
        step = semi_runner._step_ema_teacher(
            student, teacher, optimizer, None, False,
            nn.CrossEntropyLoss(ignore_index=255), nn.CrossEntropyLoss(reduction='none'), DiceLoss(nclass),
            img_x, mask_x, img_w, img_s, ignore, 0.95, 1.0, False, False, torch.float32,
            list(student.parameters()), list(teacher.parameters()), [], [], iters)
        losses = step if losses is None else torch.cat([losses, step])
    return student, teacher, losses


def test_linear_arm_is_bitwise_fixmatch_and_stats_are_observation_only():
    plain = _run_steps(SCDRun(), 'linear')  # a run that never attaches statistics
    run = SCDRun()
    hooked = _run_steps(run, 'linear')
    assert torch.equal(plain[2], hooked[2])
    for (_, a), (_, b) in zip(plain[0].named_parameters(), hooked[0].named_parameters()):
        assert torch.equal(a, b)
    row = run.stats.take()
    assert set(row) == {'feat_norm_mean', 'feat_norm_std', 'head_w_norm_mean', 'head_bias_abs_mean',
                      'select_rate', 'select_fg_share'}
    # An untrained teacher on noise is already confident at a few voxels (1/32 of them are sampled).
    assert 0.0 <= row['select_rate'] < 0.01 and 0.0 <= row['select_fg_share'] <= 1.0
    assert all(math.isfinite(v) for v in row.values()) and row['feat_norm_mean'] > 0 and row['feat_norm_std'] >= 0
    assert run.stats.take() == {}  # each window is reported once
    # Validation forwards of the student and the teacher (no_grad) are not part of the statistics.
    hooked[0].eval()
    with torch.no_grad():
        hooked[0](torch.randn(1, 1, 16, 32, 32))
        hooked[1](torch.randn(1, 1, 16, 32, 32))
    assert run.stats.take() == {}

    for head in ('scd', 'scd_fixed'):
        plain = _run_steps(SCDRun(), head)
        hooked = _run_steps(SCDRun(), head)
        assert torch.equal(plain[2], hooked[2])


def test_head_stats_hold_no_graph_and_release_the_features():
    """Sums built from tensors that require grad would chain every step's graph to the epoch's
    end and keep each step's decoder features alive: 268 MiB per step at the FLARE10 shape."""
    seen = []
    run = SCDRun()
    _run_steps(run, 'linear', steps=2, prepare=lambda s: s.classifier.register_forward_pre_hook(
        lambda module, inputs: seen.append(weakref.ref(inputs[0]))))
    gc.collect()
    assert len(seen) == 2 and all(ref() is None for ref in seen)  # one classifier input per step, all freed
    assert run.stats.sums.grad_fn is None and not run.stats.sums.requires_grad


def test_scd_arm_trains_and_reports_scale():
    run = SCDRun()
    student, teacher, losses = _run_steps(run, 'scd')
    assert torch.isfinite(losses).all()
    assert student.classifier.scale.item() != pytest.approx(SCD_SCALE_INIT, abs=1e-6)  # s moved
    row = run.epoch_metrics(student, teacher, epoch=0)
    assert set(row) == {'feat_norm_mean', 'feat_norm_std', 'head_w_norm_mean', 'scd_scale', 'scd_scale_ema',
                      'select_rate', 'select_fg_share'}
    assert 0 < row['scd_scale_ema'] < max(row['scd_scale'], SCD_SCALE_INIT) + 1e-6  # teacher trails the student
    summary = run.extra_summary(get_parser('FLARE10').parse_args(['--head', 'scd', '--scd_scale_init', '16']))
    assert summary['head'] == 'scd' and summary['scd_learn_scale'] and summary['last_scd_scale'] == row['scd_scale']


def test_parser_and_default_exp():
    parser = get_parser('FLARE10')
    args = parser.parse_args([])
    assert args.head == 'linear' and args.scd_scale_init == SCD_SCALE_INIT
    assert args.paradigm == 'ema_teacher' and args.loss_u_weight == 1.0
    assert args.conf_thresh is None  # the dataset YAML's threshold
    expected = {
        'linear': 'FixMatchSCD_linear_FLARE10_seed2026',
        'w_norm_linear': 'FixMatchSCD_w_norm_linear_FLARE10_seed2026',
        'scd_fixed': 'FixMatchSCD_scd_fixed_s24_FLARE10_seed2026',
        'scd': 'FixMatchSCD_scd_s24_FLARE10_seed2026',
    }
    for head in HEADS:
        args = parser.parse_args(['--head', head, '--scd_scale_init', '24'])
        assert default_exp(args, 'FixMatchSCD') == expected[head]
    assert build_model(4, 'scd_fixed').classifier.scale.requires_grad is False


def test_arm_ids_are_head_aliases():
    assert set(ARM_IDS.values()) == set(HEADS)
    for arm_id, head in ARM_IDS.items():
        for token in (arm_id, arm_id.lower()):
            assert get_parser('FLARE10').parse_args(['--head', token]).head == head
        # Same experiment name through the ID and through the name: one run directory either way.
        by_id = get_parser('FLARE10').parse_args(['--head', arm_id])
        by_name = get_parser('FLARE10').parse_args(['--head', head])
        assert default_exp(by_id, 'FixMatchSCD') == default_exp(by_name, 'FixMatchSCD')
    with pytest.raises(SystemExit):
        get_parser('FLARE10').parse_args(['--head', 'A4'])
    for bad in ('0', '1.2', '-0.5'):
        with pytest.raises(SystemExit):
            get_parser('FLARE10').parse_args(['--conf_thresh', bad])


def test_threshold_override_names_the_run_and_reaches_cfg():
    args = get_parser('FLARE10').parse_args(['--head', 'A2', '--scd_scale_init', '8', '--conf_thresh', '0.9'])
    assert args.conf_thresh == 0.9
    assert default_exp(args, 'FixMatchSCD') == 'FixMatchSCD_scd_fixed_s8_t0.9_FLARE10_seed2026'
    cfg = yaml.safe_load(Path(DATASET_CONFIGS['FLARE10']['config']).read_text())
    before = dict(cfg)
    apply_overrides(args, cfg)
    assert cfg['conf_thresh'] == 0.9 and {k: v for k, v in cfg.items() if k != 'conf_thresh'} == {
        k: v for k, v in before.items() if k != 'conf_thresh'}
    cfg = dict(before)
    apply_overrides(get_parser('FLARE10').parse_args([]), cfg)
    assert cfg == before  # no override: the YAML value stands


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA')
@pytest.mark.parametrize('head', ['scd', 'w_norm_linear'])
def test_head_stays_fp32_under_bf16_autocast(head):
    classifier = build_model(5, head).classifier.cuda()
    feature = torch.randn(1, 16, 8, 16, 16, device='cuda')
    expected = classifier(feature)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        out = classifier(feature)
    assert out.dtype == torch.float32
    torch.testing.assert_close(out, expected, rtol=1e-5, atol=1e-5)  # bf16 input rounded, the head math fp32
    if head == 'scd':
        reference = _reference_logits(classifier.proj.weight, classifier.scale, feature)
    else:
        reference = _weight_norm_reference(classifier.proj.weight, classifier.proj.bias, feature)
    torch.testing.assert_close(out, reference, rtol=1e-4, atol=1e-4)


@pytest.fixture
def own_global_log():
    """utils.util.init_log attaches handlers to the process-wide 'global' logger only once. Tests
    that ran earlier leave theirs behind, so start with none and put theirs back afterwards."""
    logger = logging.getLogger('global')
    saved, logger.handlers[:] = logger.handlers[:], []
    yield logger
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
        handler.close()
    logger.handlers[:] = saved


def test_train_main_end_to_end(tmp_path, monkeypatch, own_global_log):
    # utils.val.evaluate_3d is CUDA-only; the stub keeps this run on CPU and only stands
    # in for the numbers, so the hooks, checkpoint and summary wiring are what is tested.
    def fake_evaluate(loader, model, cfg, **kwargs):
        dice = torch.rand(cfg['nclass'] - 1)
        return [dice.mean(), dice, None, None]
    monkeypatch.setattr(semi_runner, 'evaluate_3d', fake_evaluate)
    rng = np.random.default_rng(1)
    for split, n in (('train_l', 2), ('train_u', 3), ('val', 1)):
        folder = tmp_path / ('unlabeled_h5' if split == 'train_u' else 'labeled_h5')
        folder.mkdir(exist_ok=True)
        names = [f'{split}{i}' for i in range(n)]
        (tmp_path / f'{split}.txt').write_text('\n'.join(names))
        for name in names:
            with h5py.File(folder / f'{name}.h5', 'w') as f:
                f['image'] = rng.normal(size=(40,) * 3).astype(np.float32)
                if split != 'train_u':
                    f['label'] = rng.integers(0, 3, size=(40,) * 3, dtype=np.uint8)
    # 32^3 is the smallest crop that keeps the bottleneck above 1^3 for InstanceNorm.
    cfg = dict(dataset='flare22', crop_size=[32] * 3, val_patch_size=[32] * 3, nclass=3, epochs=2, lr=0.01,
               batch_size=1, conf_thresh=0.5)
    config = tmp_path / 'tiny.yaml'
    config.write_text(yaml.safe_dump(cfg))
    args = get_parser('FLARE10').parse_args([
        '--protocol', 'reference', '--device', 'cpu', '--base_dir', str(tmp_path), '--config', str(config),
        '--checkpoint_path', str(tmp_path), '--exp', 'tiny', '--no-compute_hd95', '--head', 'scd', '--scd_scale_init', '4'])
    run = SCDRun()
    cp_path = tmp_path / 'run'
    (cp_path / 'log').mkdir(parents=True)
    run.train(args, yaml.safe_load(config.read_text()), str(cp_path / 'log'), str(cp_path))

    summary = json.loads((cp_path / 'summary.json').read_text())
    assert summary['head'] == 'scd' and summary['scd_scale_init'] == 4.0 and summary['epochs_completed'] == 2
    assert 0 < summary['last_scd_scale_ema'] and summary['last_feat_norm_mean'] > 0
    assert 0.0 <= summary['last_select_rate'] <= 1.0 and 0.0 <= summary['last_select_fg_share'] <= 1.0
    assert summary['last_scd_scale'] != pytest.approx(4.0, abs=1e-3)  # s was learned, not kept at init
    state = torch.load(cp_path / 'latest.pth', weights_only=False)
    assert 'classifier.scale_raw' in state['model'] and 'classifier.proj.bias' not in state['model']
    assert state['head'] == 'scd'
    # Two AdamW groups (weights, scale without decay); the poly schedule reached both.
    groups = state['optimizer']['param_groups']
    assert [g['weight_decay'] for g in groups] == [0.001, 0.0]
    assert len({g['lr'] for g in groups}) == 1 and groups[0]['lr'] < cfg['lr']
    with open(cp_path / 'epoch_metrics.csv', newline='') as f:
        rows = list(csv.DictReader(f))
    assert [int(r['epoch']) for r in rows] == [0, 1]  # one line per epoch next to the checkpoints
    assert 0.0 <= float(rows[1]['select_rate']) <= 1.0 and float(rows[1]['scd_scale_ema']) > 0
    text = (cp_path / 'log' / 'tiny').read_text()  # init_log names the file after --exp
    assert text.count('*** Epoch metrics: feat_norm_mean=') == 2
    from tensorboard.backend.event_processing import event_accumulator
    events = event_accumulator.EventAccumulator(str(cp_path / 'log')).Reload()
    assert {'epoch/scd_scale', 'epoch/scd_scale_ema', 'epoch/feat_norm_mean', 'epoch/feat_norm_std',
            'epoch/head_w_norm_mean', 'epoch/select_rate', 'epoch/select_fg_share'} <= set(events.Tags()['scalars'])
    assert len(events.Scalars('epoch/scd_scale_ema')) == 2


def test_weight_norm_head_removes_only_the_weight_norm():
    torch.manual_seed(0)
    conv = nn.Conv3d(16, 5, 1)
    head = WeightNormHead(conv)
    feature = torch.randn(2, 16, 6, 8, 8) * 3
    assert head.proj is conv and head.proj.bias is not None
    torch.testing.assert_close(head(feature), _weight_norm_reference(conv.weight, conv.bias, feature), rtol=1e-5, atol=1e-5)
    grown = WeightNormHead(nn.Conv3d(16, 5, 1))
    grown.load_state_dict(head.state_dict())
    with torch.no_grad():
        grown.proj.weight.mul_(100.0)  # class-weight norm x100: logits unchanged
    torch.testing.assert_close(grown(feature), head(feature), rtol=1e-4, atol=1e-4)
    bias = conv.bias.view(1, -1, 1, 1, 1)
    # Feature norm x10: unlike the cosine head, the logits still scale with it (the bias aside).
    torch.testing.assert_close(head(feature * 10.0) - bias, 10.0 * (head(feature) - bias), rtol=1e-4, atol=1e-4)


def test_weight_norm_model_shares_linear_head_initialisation():
    torch.manual_seed(2026)
    linear = kaiming_normal_init_weight(unet_3D_wtcls(1, 14))
    rng_after_linear = torch.get_rng_state()
    torch.manual_seed(2026)
    wn = kaiming_normal_init_weight(unet_3D_wtcls_wn(1, 14))
    assert torch.equal(rng_after_linear, torch.get_rng_state())  # samplers downstream draw the same numbers
    linear_params, wn_params = list(linear.named_parameters()), list(wn.named_parameters())
    assert len(linear_params) == len(wn_params)
    assert all(torch.equal(a, b) for (_, a), (_, b) in zip(linear_params, wn_params))  # bias included
    assert not isinstance(semi_runner._optimizer_params(wn), list)  # one AdamW group, as for the linear model


@pytest.mark.parametrize('kind', ['linear', 'w_norm_linear', 'scd'])
def test_feature_gradient_matches_the_closed_form(kind):
    """d L / d f for the CE loss, with p = softmax(z) and y the one-hot target:
    A0: Wᵀ(p - y), A1: Ŵᵀ(p - y), A2/A3: (s / |f|) (I - f̂ f̂ᵀ) Ŵᵀ(p - y)."""
    torch.manual_seed(1)
    nclass, channels = 5, 16
    conv = nn.Conv3d(channels, nclass, 1).double()
    head = {'linear': lambda: conv,
            'w_norm_linear': lambda: WeightNormHead(conv),
            'scd': lambda: SCDHead(conv, scale_init=8.0)}[kind]()
    feature = (torch.randn(1, channels, 3, 4, 4, dtype=torch.float64) * 2).requires_grad_(True)
    target = torch.randint(0, nclass, (1, 3, 4, 4))
    logits = head(feature)
    nn.functional.cross_entropy(logits, target).backward()

    w = conv.weight.detach().flatten(1)
    if kind != 'linear':
        w = w / w.norm(dim=1, keepdim=True)
    residual = logits.detach().softmax(1) - nn.functional.one_hot(target, nclass).movedim(-1, 1).to(torch.float64)
    residual = residual / target.numel()  # cross_entropy averages over the voxels
    expected = torch.einsum('ck,ncl->nkl', w, residual.flatten(2))  # sum_c (p_c - y_c) w_c: [N, channels, voxels]
    vec = feature.detach().flatten(2)
    if kind == 'scd':
        unit = vec / vec.norm(dim=1, keepdim=True)
        expected = expected - unit * (unit * expected).sum(1, keepdim=True)  # tangent to the feature direction
        expected = head.scale.detach() * expected / vec.norm(dim=1, keepdim=True)
        radial = (unit * feature.grad.flatten(2)).sum(1)  # f̂ᵀ ∇_f L
        # The heads compute in fp32 even for fp64 inputs, so orthogonality holds to fp32 rounding.
        assert radial.abs().max().item() < 1e-6 * feature.grad.abs().max().item()
    grad = feature.grad.flatten(2)
    if kind == 'linear':
        torch.testing.assert_close(grad, expected, rtol=1e-10, atol=1e-14)  # the plain conv is exact in fp64
    else:
        # The wrapped heads round to fp32 internally: compare against the gradient's own scale.
        torch.testing.assert_close(grad, expected, rtol=1e-3, atol=1e-6 * grad.abs().max().item())


def test_weight_norm_arm_reports_the_linear_diagnostics():
    run = SCDRun()
    _run_steps(run, 'w_norm_linear')
    row = run.stats.take()
    assert {'feat_norm_mean', 'head_w_norm_mean', 'head_bias_abs_mean', 'select_rate', 'select_fg_share'} <= set(row)
    assert 'scd_scale' not in row


def test_cli_wires_head_ids_overrides_and_run_directory(tmp_path, monkeypatch):
    """The real two-phase CLI of the entry up to `train_main`, which is replaced by a recorder."""
    seen = {}

    def fake_train_main(args, cfg, save_path, cp_path, **kwargs):
        seen.update(args=args, cfg=dict(cfg), cp_path=cp_path, kwargs=kwargs)

    monkeypatch.setattr(semi_runner, 'train_main', fake_train_main)
    monkeypatch.setattr(sys, 'argv', [
        'FixMatchSCD.py', '--cli_dataset', 'FLARE10', '--head', 'a2', '--conf_thresh', '0.9',
        '--scd_scale_init', '12', '--device', 'cpu', '--checkpoint_path', str(tmp_path)])
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '')
    entry.cli()

    args, cfg = seen['args'], seen['cfg']
    assert args.head == 'scd_fixed' and args.conf_thresh == 0.9 and cfg['conf_thresh'] == 0.9
    assert args.exp == 'FixMatchSCD_scd_fixed_s12_t0.9_FLARE10_seed2026'
    run_dir = f'Ep{cfg["epochs"]}bs{cfg["batch_size"]}_{cfg["dataset"]}_seed{args.seed}_label{args.labelnum}'
    assert seen['cp_path'] == str(tmp_path / 'FixMatchSCD' / run_dir / f'thresh0.9_{args.exp}')
    on_disk = yaml.safe_load(Path(args.config).read_text())
    assert {k: v for k, v in cfg.items() if k != 'conf_thresh'} == {k: v for k, v in on_disk.items() if k != 'conf_thresh'}
    assert seen['kwargs']['method_name'] == 'FixMatchSCD'
    assert seen['kwargs']['make_model_fn'] is not None and seen['kwargs']['epoch_metrics_fn'] is not None


def test_launcher_dry_run_uses_the_entry_names(tmp_path):
    """Experiment and summary names printed by the launcher equal the entry's default --exp."""
    if not shutil.which('bash'):
        pytest.skip('bash not available')
    arms, seeds, thresholds, scale = ['A0', 'A3', 'a1'], ['2026', '1024'], ['YAML', '0.8', '0.95', '1'], '8'
    out = subprocess.run(
        ['bash', 'scripts/run_scd_head_ablation.sh', '--gpus', '0,1', '--dry-run', '--python', sys.executable,
         '--checkpoint-path', str(tmp_path), '--arms', ','.join(arms), '--seeds', ','.join(seeds),
         '--thresholds', ','.join(thresholds), '--scale', scale],
        capture_output=True, text=True, check=True).stdout
    commands = re.findall(r'^  CUDA_VISIBLE_DEVICES=.*$', out, flags=re.M)
    assert len(commands) == len(seeds) * len(thresholds) * len(arms)
    for command in commands:
        tokens = shlex.split(command)
        # "yaml" is the YAML's own threshold: no --conf_thresh on that command, no tag in its name.
        overrides = ['--conf_thresh', tokens[tokens.index('--conf_thresh') + 1]] if '--conf_thresh' in tokens else []
        args = get_parser('FLARE10').parse_args([
            '--head', tokens[tokens.index('--head') + 1], '--scd_scale_init', scale, *overrides,
            '--seed', tokens[tokens.index('--seed') + 1]])
        exp = default_exp(args, 'FixMatchSCD')
        assert tokens[tokens.index('--exp') + 1] == exp
        assert tokens[tokens.index('--summary_file') + 1] == str(tmp_path / 'summaries' / f'{exp}.json')
    printed = [line.split(' thresh=')[1].split(' ')[0] for line in out.splitlines() if line.startswith('[DRY-RUN]')]
    assert printed == [t.lower() if t.lower() != 'yaml' else '<yaml>' for _ in seeds for t in thresholds for _ in arms]
    assert not list(tmp_path.iterdir())  # a dry run writes nothing


def _fabricate_run(ckpt_root, head, seed, thresh, rates, ema, model):
    """What the launcher and the entry leave behind for one finished run."""
    exp = exp_name(head, 'FLARE10', seed, 8, thresh)
    run_dir = ckpt_root / 'FixMatchSCD' / 'Ep75bs4_flare22_seed10' / f'thresh{thresh or 0.95}_{exp}'
    run_dir.mkdir(parents=True)
    rows = [{'epoch': e, 'select_rate': rate, 'select_fg_share': 0.1, 'scd_scale_ema': 7.0} for e, rate in enumerate(rates)]
    with (run_dir / 'epoch_metrics.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (ckpt_root / 'summaries').mkdir(exist_ok=True)
    (ckpt_root / 'summaries' / f'{exp}.json').write_text(json.dumps({
        'cp_path': '/nonexistent/run/dir',  # as after moving a checkpoint root: found by name instead
        'best_mdice_ema': ema, 'best_mdice_model': model, 'epochs_completed': len(rates), 'total_epochs': len(rates)}))


def test_acceptance_match_interpolates_between_swept_thresholds(tmp_path):
    root = tmp_path / 'ckpt'
    _fabricate_run(root, 'linear', 2026, None, [0.5, 0.6, 0.7], 0.75, 0.74)  # reference: rate 0.6
    _fabricate_run(root, 'scd', 2026, None, [0.8, 0.85, 0.9], 0.80, 0.79)   # fixed threshold: +0.05 Dice, far more labels
    _fabricate_run(root, 'scd', 2026, 0.98, [0.7, 0.75, 0.8], 0.80, 0.79)
    _fabricate_run(root, 'scd', 2026, 0.99, [0.5, 0.55, 0.6], 0.77, 0.76)
    _fabricate_run(root, 'scd', 2026, 0.995, [0.2, 0.3, 0.4], 0.70, 0.69)
    _fabricate_run(root, 'w_norm_linear', 2026, None, [0.6, 0.62, 0.64], 0.755, 0.74)  # never swept
    out = tmp_path / 'match.md'
    assert scd_acceptance_match.main(['--ckpt-root', str(root), '--seeds', '2026', '--arms', 'A1,A2,A3',
                                      '--thresholds', 'yaml,0.98,0.99,0.995', '--out', str(out)]) == 0
    text = out.read_text()

    # Reference rate 0.6 lies between the 0.99 run (0.55) and the 0.98 run (0.75): a quarter of the way.
    # Nearest is the 0.99 run; the fixed-threshold gain of +0.05 is +0.02 there and +0.0275 interpolated.
    assert '| scd | 2026 | yaml | 0.850 | 0.600 | 0.0500 | 0.0500 |' in text
    assert '| scd | 2026 | 0.99 | 0.550 | 0.600 | 0.0200 | 0.0200 | 0.0275 | 0.0275 |' in text
    assert '| w_norm_linear | 2026 | yaml | 0.620 | 0.600 | 0.0050 | 0.0000 |' in text
    # With a single run of its own, an arm's nearest match is that run; nothing to interpolate between.
    assert '| w_norm_linear | 2026 | yaml | 0.620 | 0.600 | 0.0050 | 0.0000 | - | - |' in text
    missing = [line for line in text.splitlines() if line.startswith('| scd_fixed | 2026 |') and line.endswith('MISSING |')]
    assert len(missing) == 4  # A2: never run (YAML threshold and the three swept ones)
    assert '| scd_fixed | 2026 | - | - | 0.600 | - | - | - | - |' in text
    assert '| scd | 1 | 0.0500 | 0.0500 | 0.0200 | 0.0200 | 0.0275 | 0.0275 |' in text
    assert '| linear | 2026 | yaml | 0.600 | 0.700 | 0.100 | 0.7500 | 0.7400 | 3/3 |' in text


def test_unknown_head_cannot_select_scd():
    import argparse

    with pytest.raises(argparse.ArgumentTypeError):
        build_model(4, head='typo')
