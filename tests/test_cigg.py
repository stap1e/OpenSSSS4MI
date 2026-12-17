"""Classifier-induced gradient geometry (docs/CIGG_EXPERIMENTS.md): closed-form gradients, B0
parity with FixMatch's step, untouched forward and head gradients, diagnostics, CLI wiring, the
launcher's names and report, and the acceptance-rate matcher's CIGG family."""
import argparse
import copy
import csv
import gc
import json
import logging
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

from models.model import kaiming_normal_init_weight, unet_3D_wtcls
from scripts import scd_acceptance_match
from semi import FixMatchCIGG as entry
from semi.FixMatchCIGG import ARM_IDS, MODES, CIGGRun, apply_overrides, default_exp, get_parser, validate_args
from utils import cigg, semi_runner
from utils.cigg import STATS, UGradTreatment, treat_gradient, whitening_kernel
from utils.cigg_arms import DEFAULT_RIDGE, exp_name
from utils.datasets import DATASET_CONFIGS
from utils.fixmatch_protocol import reference_optimizer
from utils.util import DiceLoss

N_LABELED, N_UNLABELED, NCLASS, CHANNELS = 2, 3, 5, 8


def _reference_parts(weight, ridge):
    """Ŵ and A = (Ŵ Ŵᵀ + εI)^(-1/2) for class weights [C, F, 1, 1, 1], written out independently."""
    unit = weight.flatten(1)
    unit = unit / unit.norm(dim=1, keepdim=True)
    gram = unit @ unit.t()
    evals, evecs = torch.linalg.eigh(gram)
    inverse_sqrt = evecs @ torch.diag((evals + ridge).rsqrt()) @ evecs.t()
    return unit, inverse_sqrt


def _backprop(kernel, error):
    """kernelᵀ e at every voxel."""
    out = torch.einsum('ck,ncl->nkl', kernel, error.flatten(2))
    return out.reshape(error.shape[0], kernel.shape[1], *error.shape[2:])


def _expected(mode, weight, ridge, error):
    """The gradient each arm sends into the features, from the definitions."""
    original = _backprop(weight.flatten(1), error)
    if mode == 'original':
        return original
    if mode == 'norm':
        return original / original.norm()
    unit, inverse_sqrt = _reference_parts(weight, ridge)
    whitened = _backprop(inverse_sqrt @ unit, error)
    if mode == 'precond':
        return whitened
    norm_original = torch.linalg.vector_norm(original, dim=1, keepdim=True)
    norm_whitened = torch.linalg.vector_norm(whitened, dim=1, keepdim=True)
    return whitened * norm_original / norm_whitened


def _toy_case():
    torch.manual_seed(0)
    conv = nn.Conv3d(CHANNELS, NCLASS, 1)
    with torch.no_grad():  # correlated class directions with unequal norms
        conv.weight.mul_(torch.linspace(0.5, 3.0, NCLASS).view(NCLASS, 1, 1, 1, 1))
        conv.weight[1] = 0.9 * conv.weight[0] + 0.1 * conv.weight[1]
    feature = torch.randn(N_LABELED + N_UNLABELED, CHANNELS, 4, 6, 6)
    labeled_error = torch.randn(N_LABELED, NCLASS, 4, 6, 6)
    unlabeled_error = torch.randn(N_UNLABELED, NCLASS, 4, 6, 6)
    return conv, feature, labeled_error, unlabeled_error


def _toy_backward(conv, feature, labeled_error, unlabeled_error, treatment=None, amp=False, device='cpu'):
    """One merged classifier forward and a linear "loss" whose gradient at the strong-view logits
    is exactly `unlabeled_error`, and `labeled_error` at the labelled logits."""
    student = copy.deepcopy(conv).to(device)
    if treatment is not None:
        treatment.attach(student)
        treatment.begin_step(N_UNLABELED)
    x = feature.clone().to(device).requires_grad_(True)
    with torch.autocast(device, dtype=torch.bfloat16, enabled=amp):
        out = student(x)
    out = out.float()
    loss = (out[:N_LABELED] * labeled_error.to(device)).sum() + (out[N_LABELED:] * unlabeled_error.to(device)).sum()
    loss.backward()
    return out.detach(), x.grad, student.weight.grad, student.bias.grad


def test_whitening_kernel_is_the_regularised_inverse_square_root():
    torch.manual_seed(1)
    weight = torch.randn(6, 10) * torch.linspace(0.3, 2.5, 6).view(6, 1)
    unit, inverse_sqrt = _reference_parts(weight, ridge=0.2)
    kernel, evals = whitening_kernel(weight, 0.2)
    torch.testing.assert_close(kernel, inverse_sqrt @ unit, rtol=1e-5, atol=1e-6)
    gram = unit @ unit.t()
    torch.testing.assert_close(inverse_sqrt @ (gram + 0.2 * torch.eye(6)) @ inverse_sqrt, torch.eye(6), rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(inverse_sqrt, inverse_sqrt.t(), rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(evals, torch.linalg.eigvalsh(gram), rtol=1e-4, atol=1e-5)
    assert evals.sum().item() == pytest.approx(6.0, abs=1e-4)  # unit rows: the mean eigenvalue is 1


def test_whitening_untangles_correlated_class_directions_and_the_ridge_caps_it():
    torch.manual_seed(2)
    weight = torch.randn(4, 8)
    weight[1] = 0.95 * weight[0] + 0.05 * weight[1]  # two almost parallel class directions
    shared = torch.tensor([1.0, 1.0, 0.0, 0.0])  # the same error on both classes
    contrast = torch.tensor([1.0, -1.0, 0.0, 0.0])  # an error that moves one against the other
    error = torch.stack([shared, contrast]).view(2, 4, 1, 1, 1)

    def norms(ridge):
        unit, inverse_sqrt = _reference_parts(weight, ridge=ridge)
        raw = _backprop(unit, error).flatten(2).norm(dim=1).flatten()
        white = _backprop(inverse_sqrt @ unit, error).flatten(2).norm(dim=1).flatten()
        return unit, raw, white

    unit, inverse_sqrt = _reference_parts(weight, ridge=0.1)
    gram = unit @ unit.t()
    raw = _backprop(unit, error).flatten(2).norm(dim=1).flatten()
    white = _backprop(inverse_sqrt @ unit, error).flatten(2).norm(dim=1).flatten()
    assert (raw[0] / raw[1]).item() > 20  # raw: the shared error moves the features 20x more than the contrast
    # |Ŵᵀ e|² = eᵀ G e; with A = (G + εI)^(-1/2), |Ŵᵀ A e|² = eᵀ A G A e = eᵀ e - ε eᵀ A² e.
    for e, raw_norm, white_norm in zip((shared, contrast), raw, white):
        torch.testing.assert_close(raw_norm ** 2, e @ gram @ e, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(white_norm ** 2, e @ e - 0.1 * (e @ inverse_sqrt @ inverse_sqrt @ e),
                                   rtol=1e-5, atol=1e-6)
    # The weak (contrast) direction gains relative to the strong one (here 64x -> 17x), but with a
    # correlation of 0.9998 its eigenvalue is far below the ridge, which keeps the two apart.
    assert 1.0 < (white[0] / white[1]).item() < (raw[0] / raw[1]).item() / 3
    # Without a ridge the two would be equal; a huge ridge leaves the direction alone.
    unit, inverse_sqrt = _reference_parts(weight, ridge=1e-12)
    equalised = _backprop(inverse_sqrt @ unit, error).flatten(2).norm(dim=1).flatten()
    assert (equalised[0] / equalised[1]).item() == pytest.approx(1.0, rel=1e-4)
    unit, _ = _reference_parts(weight, ridge=0.1)
    kernel, _ = whitening_kernel(weight, ridge=1e6)
    flat, plain = (_backprop(k, error).flatten() for k in (kernel, unit))
    assert torch.nn.functional.cosine_similarity(flat, plain, dim=0).item() == pytest.approx(1.0, abs=1e-5)


@pytest.mark.parametrize('amp', [False, True], ids=['fp32', 'bf16-autocast'])
@pytest.mark.parametrize('mode', MODES)
def test_treated_gradient_matches_the_closed_form_and_nothing_else_changes(mode, amp):
    conv, feature, labeled_error, unlabeled_error = _toy_case()
    plain = _toy_backward(conv, feature, labeled_error, unlabeled_error, amp=amp)
    treatment = UGradTreatment(mode, ridge=0.1)
    out, grad, weight_grad, bias_grad = _toy_backward(
        conv, feature, labeled_error, unlabeled_error, treatment, amp=amp)
    assert torch.equal(out, plain[0])  # forward predictions
    assert torch.equal(grad[:N_LABELED], plain[1][:N_LABELED])  # the supervised gradient at the features
    assert torch.equal(weight_grad, plain[2]) and torch.equal(bias_grad, plain[3])  # the classifier's own gradient
    expected = _expected(mode, conv.weight, 0.1, unlabeled_error)
    # Under bf16 autocast the treated gradient is rounded once, where it reaches the bf16 features.
    rtol = 1e-2 if amp else 1e-5
    torch.testing.assert_close(grad[N_LABELED:], expected, rtol=rtol, atol=rtol * expected.abs().max().item())
    if mode == 'original':
        assert torch.equal(grad, plain[1])  # B0 changes nothing at all
    row = treatment.take()
    assert set(row) == set(STATS) and all(np.isfinite(v) for v in row.values())
    assert all(-1.0 <= row[k] <= 1.0 for k in row if '_cos_' in k)
    if mode in ('original', 'norm'):
        assert row['u_grad_cos_applied'] == pytest.approx(1.0, abs=1e-6)  # B1 rescales, it does not turn
    elif mode == 'precond':
        assert row['u_grad_cos_applied'] == pytest.approx(row['u_grad_cos_white'], abs=1e-6)


def test_b3_keeps_every_voxels_norm_and_b1_only_rescales():
    conv, feature, labeled_error, unlabeled_error = _toy_case()
    grads = {}
    for mode in ('original', 'norm', 'precond_match'):
        treatment = UGradTreatment(mode, ridge=0.1)
        grads[mode] = _toy_backward(conv, feature, labeled_error, unlabeled_error, treatment)[1][N_LABELED:]
    norm = lambda g: torch.linalg.vector_norm(g, dim=1)  # noqa: E731
    torch.testing.assert_close(norm(grads['precond_match']), norm(grads['original']), rtol=1e-5, atol=1e-7)
    assert not torch.equal(grads['precond_match'], grads['original'])  # the directions differ
    scale = grads['norm'].norm() / grads['original'].norm()
    torch.testing.assert_close(grads['norm'], grads['original'] * scale, rtol=1e-6, atol=1e-8)
    assert grads['norm'].norm().item() == pytest.approx(1.0, abs=1e-6)


def test_zero_errors_stay_zero_without_nan():
    original = torch.zeros(2, 4, 3, 3, 3)
    whitened = torch.zeros_like(original)
    original[:, :, 0, 0, 0] = torch.tensor([1.0, -2.0, 0.5, 0.0])
    whitened[:, :, 0, 0, 0] = torch.tensor([0.3, 0.3, -1.0, 2.0])
    for mode in MODES:
        treated = treat_gradient(original, whitened, mode)
        assert torch.isfinite(treated).all()
        assert torch.equal(treated[:, :, 1:], torch.zeros_like(treated[:, :, 1:]))
    all_zero = treat_gradient(torch.zeros(1, 2, 2, 2, 2), torch.zeros(1, 2, 2, 2, 2), 'norm')
    assert torch.isfinite(all_zero).all() and all_zero.abs().sum() == 0


def test_treatment_needs_the_pointwise_class_conv_and_a_positive_ridge():
    with pytest.raises(ValueError, match='positive'):
        UGradTreatment('precond', ridge=0.0)
    with pytest.raises(argparse.ArgumentTypeError):
        UGradTreatment('A0')  # an ID of the other study
    treatment = UGradTreatment('B2')
    with pytest.raises(ValueError, match='1x1x1'):
        treatment.attach(nn.Conv3d(CHANNELS, NCLASS, 3))
    classifier = nn.Conv3d(CHANNELS, NCLASS, 1)
    treatment.attach(classifier)
    treatment.attach(classifier)  # once
    assert len(classifier._forward_hooks) == 1
    treatment.detach()
    assert len(classifier._forward_hooks) == 0 and treatment.classifier is None


def _run_steps(run, mode, steps=3, prepare=None):
    """The runner's EMA FixMatch steps on the real network, through `run`'s hooks
    (`run` None: no hooks at all). Returns (student, teacher, losses)."""
    args = get_parser('FLARE10').parse_args(['--u_grad_mode', mode])
    torch.manual_seed(42)
    model = unet_3D_wtcls(1, 4) if run is None else run.make_model(args, {'nclass': 4, 'conf_thresh': 0.5})
    student = kaiming_normal_init_weight(model)
    teacher = copy.deepcopy(student).eval().requires_grad_(False)
    if prepare is not None:  # after the teacher copy, so that only the student is affected
        prepare(student)
    optimizer = reference_optimizer(semi_runner._optimizer_params(student), 0.01)
    img_x, img_w = torch.randn(2, 1, 16, 32, 32), torch.randn(2, 1, 16, 32, 32)
    mask_x = torch.randint(0, 4, (2, 16, 32, 32))
    img_s = img_w + 0.1 * torch.randn_like(img_w)
    ignore = torch.zeros(2, 16, 32, 32, dtype=torch.long)
    torch.manual_seed(777)
    losses = None
    step = semi_runner._step_ema_teacher if run is None else run.make_step()
    for iters in range(steps):
        out = step(student, teacher, optimizer, None, False,
                   nn.CrossEntropyLoss(ignore_index=255), nn.CrossEntropyLoss(reduction='none'), DiceLoss(4),
                   img_x, mask_x, img_w, img_s, ignore, 0.5, 1.0, False, False, torch.float32,
                   list(student.parameters()), list(teacher.parameters()), [], [], iters)
        losses = out if losses is None else torch.cat([losses, out])
    return student, teacher, losses


def test_b0_is_bitwise_fixmatch_and_only_the_student_is_hooked():
    plain_student, plain_teacher, plain_losses = _run_steps(None, 'B0')
    run = CIGGRun()
    student, teacher, losses = _run_steps(run, 'B0')
    assert torch.equal(losses, plain_losses)
    assert all(torch.equal(a, b) for (_, a), (_, b) in zip(plain_student.named_parameters(), student.named_parameters()))
    assert all(torch.equal(a, b) for (_, a), (_, b) in zip(plain_teacher.named_parameters(), teacher.named_parameters()))
    assert run.grad.classifier is student.classifier
    # The teacher's classifier only carries the observation hook, which was there before it was copied.
    owners = {type(hook.__self__).__name__ for hook in teacher.classifier._forward_hooks.values()}
    assert owners == {'HeadStats'}
    # Teacher and validation forwards are not part of the statistics.
    run.stats._reset()
    run.grad._reset()
    with torch.no_grad():
        teacher(torch.randn(1, 1, 16, 32, 32))
        student(torch.randn(1, 1, 16, 32, 32))
    assert run.stats.take() == {} and run.grad.take() == {}


def test_statistics_hold_no_graph_and_release_the_features():
    """Sums built from tensors that require grad would chain every step's graph to the epoch's
    end and keep each step's decoder features alive: 268 MiB per step at the FLARE10 shape."""
    seen = []

    def watch(student):
        student.classifier.register_forward_pre_hook(lambda module, inputs: seen.append(weakref.ref(inputs[0])))

    run = CIGGRun()
    _run_steps(run, 'B3', steps=2, prepare=watch)
    gc.collect()
    assert len(seen) == 2 and all(ref() is None for ref in seen)  # one classifier input per step, all freed
    assert run.stats.sums.grad_fn is None and run.grad.sums.grad_fn is None
    assert not run.stats.sums.requires_grad and not run.grad.sums.requires_grad


@pytest.mark.parametrize('mode', MODES)
def test_every_arm_trains_and_reports_its_geometry(mode):
    run = CIGGRun()
    student, teacher, losses = _run_steps(run, mode, steps=4)
    assert torch.isfinite(losses).all()
    args = get_parser('FLARE10').parse_args(['--u_grad_mode', mode])
    row = run.epoch_metrics(student, teacher, epoch=0)
    assert set(row) == {'feat_norm_mean', 'feat_norm_std', 'head_w_norm_mean', 'head_bias_abs_mean', 'select_rate',
                        'select_fg_share'} | set(STATS)
    assert all(np.isfinite(v) for v in row.values())
    assert all(-1.0 <= row[k] <= 1.0 for k in row if '_cos_' in k)
    assert 0 < row['gram_eig_min'] <= 1 <= row['gram_eig_max']  # unit rows: the mean eigenvalue is 1
    assert 0 < row['feat_grad_u_over_l'] and 0 <= row['select_rate'] <= 1
    assert row['u_grad_norm_applied'] == pytest.approx(row['feat_grad_u_norm'], rel=1e-4)
    if mode == 'original':
        assert row['u_grad_norm_applied'] == pytest.approx(row['u_grad_norm_orig'], rel=1e-4)
        assert row['u_grad_cos_applied'] == pytest.approx(1.0, abs=1e-6)
    elif mode == 'norm':
        assert row['u_grad_norm_applied'] == pytest.approx(1.0, abs=1e-5)
        assert row['u_grad_cos_applied'] == pytest.approx(1.0, abs=1e-6)
    elif mode == 'precond':
        assert row['u_grad_norm_applied'] == pytest.approx(row['u_grad_norm_white'], rel=1e-5)
    else:
        assert row['u_grad_norm_applied'] == pytest.approx(row['u_grad_norm_orig'], rel=1e-4)
    assert run.grad.take() == {}  # each window is reported once
    summary = run.extra_summary(args)
    assert summary['u_grad_mode'] == mode and summary['cigg_ridge'] == DEFAULT_RIDGE
    assert summary['last_u_grad_cos_white'] == row['u_grad_cos_white']


def test_parser_names_and_defaults():
    parser = get_parser('FLARE10')
    args = parser.parse_args([])
    assert args.u_grad_mode == 'original' and args.cigg_eps == DEFAULT_RIDGE and args.conf_thresh is None
    assert args.paradigm == 'ema_teacher' and args.protocol == 'fast' and args.loss_u_weight == 1.0
    expected = {
        'original': 'FixMatchCIGG_original_FLARE10_seed2026',
        'norm': 'FixMatchCIGG_norm_t0.9_FLARE10_seed2026',
        'precond': 'FixMatchCIGG_precond_e0.2_t0.9_FLARE10_seed2026',
        'precond_match': 'FixMatchCIGG_precond_match_e0.2_t0.9_FLARE10_seed2026',
    }
    for mode in MODES:
        tokens = ['--u_grad_mode', mode, '--cigg_eps', '0.2'] + (['--conf_thresh', '0.9'] if mode != 'original' else [])
        assert default_exp(parser.parse_args(tokens), 'FixMatchCIGG') == expected[mode]


def test_arm_ids_are_aliases():
    assert set(ARM_IDS.values()) == set(MODES)
    for arm_id, mode in ARM_IDS.items():
        for token in (arm_id, arm_id.lower()):
            assert get_parser('FLARE10').parse_args(['--u_grad_mode', token]).u_grad_mode == mode
        # Same experiment name through the ID and through the name: one run directory either way.
        by_id = get_parser('FLARE10').parse_args(['--u_grad_mode', arm_id])
        by_name = get_parser('FLARE10').parse_args(['--u_grad_mode', mode])
        assert default_exp(by_id, 'FixMatchCIGG') == default_exp(by_name, 'FixMatchCIGG')
    for tokens in (['--u_grad_mode', 'A0'], ['--u_grad_mode', 'R1'], ['--cigg_eps', '0'], ['--cigg_eps', '-1'],
                   ['--conf_thresh', '1.2'], ['--conf_thresh', '0']):
        with pytest.raises(SystemExit):
            get_parser('FLARE10').parse_args(tokens)


def test_reference_protocol_and_other_paradigms_are_refused():
    parser = get_parser('FLARE10')
    validate_args(parser.parse_args([]))
    with pytest.raises(ValueError, match='fast'):
        validate_args(parser.parse_args(['--protocol', 'reference']))
    with pytest.raises(ValueError, match='ema_teacher'):
        validate_args(parser.parse_args(['--paradigm', 'cps']))


def test_threshold_override_names_the_run_and_reaches_cfg():
    parser = get_parser('FLARE10')
    args = parser.parse_args(['--u_grad_mode', 'B3', '--cigg_eps', '0.5', '--conf_thresh', '0.9'])
    assert args.cigg_eps == 0.5 and args.conf_thresh == 0.9
    assert default_exp(args, 'FixMatchCIGG') == 'FixMatchCIGG_precond_match_e0.5_t0.9_FLARE10_seed2026'
    cfg = yaml.safe_load(Path(DATASET_CONFIGS['FLARE10']['config']).read_text())
    before = dict(cfg)
    apply_overrides(args, cfg)
    assert cfg['conf_thresh'] == 0.9 and {k: v for k, v in cfg.items() if k != 'conf_thresh'} == {
        k: v for k, v in before.items() if k != 'conf_thresh'}
    cfg = dict(before)
    apply_overrides(parser.parse_args([]), cfg)
    assert cfg == before  # no override: the YAML value stands


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA')
@pytest.mark.parametrize('mode', MODES)
def test_cuda_bf16_autocast_keeps_forward_and_head_gradient(mode):
    conv, feature, labeled_error, unlabeled_error = _toy_case()
    plain = _toy_backward(conv, feature, labeled_error, unlabeled_error, amp=True, device='cuda')
    treatment = UGradTreatment(mode, ridge=0.1)
    out, grad, weight_grad, bias_grad = _toy_backward(
        conv, feature, labeled_error, unlabeled_error, treatment, amp=True, device='cuda')
    assert out.dtype == torch.float32
    assert torch.equal(out, plain[0])
    assert torch.equal(grad[:N_LABELED], plain[1][:N_LABELED])
    assert torch.equal(weight_grad, plain[2]) and torch.equal(bias_grad, plain[3])
    expected = _expected(mode, conv.weight, 0.1, unlabeled_error)
    got = grad[N_LABELED:].cpu()
    torch.testing.assert_close(got, expected, rtol=1e-2, atol=1e-2 * expected.abs().max().item())
    if mode == 'original':
        assert torch.equal(grad, plain[1])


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
        '--protocol', 'fast', '--device', 'cpu', '--base_dir', str(tmp_path), '--config', str(config),
        '--checkpoint_path', str(tmp_path), '--exp', 'tiny', '--no-compute_hd95', '--no-gpu_aug', '--no-amp',
        '--u_grad_mode', 'B3', '--cigg_eps', '0.5'])
    run = CIGGRun()
    cp_path = tmp_path / 'run'
    (cp_path / 'log').mkdir(parents=True)
    run.train(args, yaml.safe_load(config.read_text()), str(cp_path / 'log'), str(cp_path))

    summary = json.loads((cp_path / 'summary.json').read_text())
    assert summary['method'] == 'FixMatchCIGG' and summary['u_grad_mode'] == 'precond_match'
    assert summary['cigg_ridge'] == 0.5 and summary['epochs_completed'] == 2
    assert summary['conf_thresh'] == 0.5 and summary['training_protocol']['mode'] == 'fast'
    assert 0.0 <= summary['last_select_rate'] <= 1.0 and 0.0 <= summary['last_select_fg_share'] <= 1.0
    assert -1.0 <= summary['last_u_grad_cos_applied'] <= 1.0 and summary['last_u_grad_norm_applied'] > 0
    assert summary['last_u_grad_norm_applied'] == pytest.approx(summary['last_u_grad_norm_orig'], rel=1e-3)
    state = torch.load(cp_path / 'latest.pth', weights_only=False)
    assert 'classifier.weight' in state['model'] and 'classifier.bias' in state['model']  # the plain model
    with open(cp_path / 'epoch_metrics.csv', newline='') as f:
        rows = list(csv.DictReader(f))
    assert [int(r['epoch']) for r in rows] == [0, 1]  # one line per epoch next to the checkpoints
    assert {'select_rate', 'select_fg_share', 'u_grad_cos_white', 'u_grad_norm_applied', 'gram_eig_max',
            'feat_grad_u_over_l'} <= set(rows[1]) and float(rows[1]['feat_grad_u_over_l']) > 0
    text = (cp_path / 'log' / 'tiny').read_text()  # init_log names the file after --exp
    assert text.count('*** Epoch metrics: feat_norm_mean=') == 2 and 'u_grad_cos_white=' in text
    from tensorboard.backend.event_processing import event_accumulator
    events = event_accumulator.EventAccumulator(str(cp_path / 'log')).Reload()
    assert {'epoch/select_rate', 'epoch/select_fg_share', 'epoch/feat_norm_mean', 'epoch/u_grad_cos_white',
            'epoch/u_grad_cos_applied', 'epoch/feat_grad_u_over_l', 'epoch/gram_eig_max'} <= set(events.Tags()['scalars'])
    assert len(events.Scalars('epoch/u_grad_cos_white')) == 2


def test_train_main_refuses_the_reference_protocol_before_writing(tmp_path, monkeypatch, own_global_log):
    monkeypatch.setattr(semi_runner, 'train_main', lambda *a, **k: pytest.fail('training must not start'))
    monkeypatch.setattr(sys, 'argv', [
        'FixMatchCIGG.py', '--cli_dataset', 'FLARE10', '--protocol', 'reference', '--device', 'cpu',
        '--checkpoint_path', str(tmp_path)])
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '')
    with pytest.raises(ValueError, match='fast'):
        entry.cli()
    assert not (tmp_path / 'FixMatchCIGG').exists()


def test_cli_wires_the_arm_overrides_and_run_directory(tmp_path, monkeypatch):
    """The real two-phase CLI of the entry up to `train_main`, which is replaced by a recorder."""
    seen = {}

    def fake_train_main(args, cfg, save_path, cp_path, **kwargs):
        seen.update(args=args, cfg=dict(cfg), cp_path=cp_path, kwargs=kwargs)

    monkeypatch.setattr(semi_runner, 'train_main', fake_train_main)
    monkeypatch.setattr(sys, 'argv', [
        'FixMatchCIGG.py', '--cli_dataset', 'FLARE10', '--u_grad_mode', 'b3', '--cigg_eps', '0.2',
        '--conf_thresh', '0.9', '--device', 'cpu', '--checkpoint_path', str(tmp_path)])
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '')
    entry.cli()

    args, cfg = seen['args'], seen['cfg']
    assert args.u_grad_mode == 'precond_match' and args.cigg_eps == 0.2 and args.conf_thresh == 0.9
    assert cfg['conf_thresh'] == 0.9
    assert args.exp == 'FixMatchCIGG_precond_match_e0.2_t0.9_FLARE10_seed2026'
    run_dir = f'Ep{cfg["epochs"]}bs{cfg["batch_size"]}_{cfg["dataset"]}_seed{args.seed}_label{args.labelnum}'
    assert seen['cp_path'] == str(tmp_path / 'FixMatchCIGG' / run_dir / f'thresh0.9_{args.exp}')
    on_disk = yaml.safe_load(Path(args.config).read_text())
    assert {k: v for k, v in cfg.items() if k != 'conf_thresh'} == {k: v for k, v in on_disk.items() if k != 'conf_thresh'}
    kwargs = seen['kwargs']
    assert kwargs['method_name'] == 'FixMatchCIGG'
    assert kwargs['ema_step_fn'] is not None and kwargs['make_model_fn'] is not None
    assert kwargs['epoch_metrics_fn'] is not None


def test_launcher_dry_run_uses_the_entry_names(tmp_path):
    """Experiment and summary names printed by the launcher equal the entry's default --exp."""
    if not shutil.which('bash'):
        pytest.skip('bash not available')
    arms, seeds, thresholds, eps = ['B0', 'B3', 'b1'], ['2026', '1024'], ['YAML', '0.8', '0.95', '1'], '0.1'
    out = subprocess.run(
        ['bash', 'scripts/run_cigg_ablation.sh', '--gpus', '0,1', '--dry-run', '--python', sys.executable,
         '--checkpoint-path', str(tmp_path), '--arms', ','.join(arms), '--seeds', ','.join(seeds),
         '--thresholds', ','.join(thresholds), '--eps', eps],
        capture_output=True, text=True, check=True).stdout
    commands = re.findall(r'^  CUDA_VISIBLE_DEVICES=.*$', out, flags=re.M)
    assert len(commands) == len(seeds) * len(thresholds) * len(arms)
    for command in commands:
        tokens = shlex.split(command)
        # "yaml" is the YAML's own threshold: no --conf_thresh on that command, no tag in its name.
        overrides = ['--conf_thresh', tokens[tokens.index('--conf_thresh') + 1]] if '--conf_thresh' in tokens else []
        args = get_parser('FLARE10').parse_args([
            '--u_grad_mode', tokens[tokens.index('--u_grad_mode') + 1], '--cigg_eps', eps, *overrides,
            '--seed', tokens[tokens.index('--seed') + 1]])
        exp = default_exp(args, 'FixMatchCIGG')
        assert tokens[tokens.index('--exp') + 1] == exp
        assert tokens[tokens.index('--summary_file') + 1] == str(tmp_path / 'summaries' / f'{exp}.json')
        assert tokens[tokens.index('--protocol') + 1] == 'fast'
        assert tokens[tokens.index('--paradigm') + 1] == 'ema_teacher'  # what the launcher always passes
        assert tokens[tokens.index('--loss_u_weight') + 1] == '1.0'
    printed = [line.split(' thresh=')[1].split(' ')[0] for line in out.splitlines() if line.startswith('[DRY-RUN]')]
    assert printed == [t.lower() if t.lower() != 'yaml' else '<yaml>' for _ in seeds for t in thresholds for _ in arms]
    assert not list(tmp_path.iterdir())  # a dry run writes nothing


def test_launcher_refuses_the_reference_protocol_and_foreign_arms():
    if not shutil.which('bash'):
        pytest.skip('bash not available')
    for extra in (['--protocol', 'reference'], ['--arms', 'A0'], ['--eps', '0']):
        proc = subprocess.run(['bash', 'scripts/run_cigg_ablation.sh', '--dry-run', *extra],
                              capture_output=True, text=True)
        assert proc.returncode == 1 and '[Error]' in proc.stderr, extra


def test_launcher_report_reads_the_summaries(tmp_path, monkeypatch, capsys):
    """The report block of the launcher, run on fabricated summaries (one arm finished, one
    without gradient columns, one never run)."""
    code = Path('scripts/run_cigg_ablation.sh').read_text().split("<<'PYEOF'\n", 1)[1].split('\nPYEOF\n', 1)[0]
    summaries = tmp_path / 'summaries'
    summaries.mkdir()
    for arm, dice, extra in (('original', 0.70, {'last_select_rate': 0.3, 'last_select_fg_share': 0.1,
                                                  'last_feat_grad_u_over_l': 0.5, 'last_u_grad_cos_white': 0.97,
                                                  'last_u_grad_cos_applied': 1.0, 'last_u_grad_norm_applied': 1.0,
                                                  'last_u_grad_norm_orig': 1.0, 'last_gram_eig_min': 0.4,
                                                  'last_gram_eig_max': 1.6, 'last_gram_offdiag_abs_mean': 0.26,
                                                  'last_w_norm_min': 1.1, 'last_w_norm_max': 1.7}),
                             ('precond', 0.71, {}),
                             ('precond_match', 0.72, {'last_select_rate': 0.28, 'last_feat_grad_u_over_l': 0.6,
                                                       'last_u_grad_cos_white': 0.97, 'last_u_grad_cos_applied': 0.99,
                                                       'last_u_grad_norm_applied': 2.0,
                                                       'last_u_grad_norm_orig': 1.0})):
        rows = {'best_mdice_model': dice, 'best_mdice_ema': dice + 0.01, 'best_mdice_primary': dice + 0.01,
                'epochs_completed': 75, 'total_epochs': 75, **extra}
        (summaries / f'{exp_name(arm, "FLARE10", 2026, 0.1)}.json').write_text(json.dumps(rows))
    report = tmp_path / 'report.md'
    monkeypatch.setattr(sys, 'argv', [sys.executable, str(summaries), str(report), 'FLARE10',
                                      'original,norm,precond,precond_match', '2026', '0.1', ''])
    exec(compile(code, 'run_cigg_ablation.sh:report', 'exec'), {'__name__': '__main__'})
    text = report.read_text()
    assert text.startswith('# CIGG comparison: FLARE10 (ridge eps = 0.1, thresholds = dataset YAML)')
    per_run = [line for line in text.split('Across seeds')[0].splitlines() if line.startswith('| B')]
    assert len(per_run) == 4 and {line.count('|') for line in per_run} == {21}  # 20 columns in every row
    assert '| B0 original | 2026 | yaml | 0.7000 | 0.7100 | 0.7100 | - | 0.300 | 0.100 | 0.500 | 0.9700 | 1.0000 | 1.0000 | 0.400 | 1.600 | 0.260 | 1.100/1.700 | - | - | 75/75 |' in text
    assert '| B2 precond | 2026 | yaml | 0.7100 | 0.7200 | 0.7200 | - | - | - | - | - | - | - | - | - | - | -/- | - | - | 75/75 |' in text
    assert '| B3 precond_match | 2026 | yaml | 0.7200 | 0.7300 | 0.7300 | - | 0.280 | - | 0.600 | 0.9700 | 0.9900 | 2.0000 |' in text
    assert '| B1 norm | 2026 | yaml | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | MISSING |' in text
    assert '| B0 original | yaml | 1/1 | 0.7000 | 0.7100 | 0.7100 | 0.300 | 0.500 | 0.9700 | 1.0000 | 1.0000 |' in text
    assert '| B1 norm | yaml | 0/1 | - | - | - | - | - | - | - | - |' in text
    assert 'Comparison report saved to' in capsys.readouterr().out


def _fabricate_cigg_run(ckpt_root, mode, seed, thresh, rates, ema, model):
    """What the launcher and the entry leave behind for one finished run."""
    exp = exp_name(mode, 'FLARE10', seed, 0.1, thresh)
    run_dir = ckpt_root / 'FixMatchCIGG' / 'Ep75bs4_flare22_seed10' / f'thresh{thresh or 0.95}_{exp}'
    run_dir.mkdir(parents=True)
    rows = [{'epoch': e, 'select_rate': rate, 'select_fg_share': 0.1, 'u_grad_cos_white': 0.97} for e, rate in enumerate(rates)]
    with (run_dir / 'epoch_metrics.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (ckpt_root / 'summaries').mkdir(exist_ok=True)
    (ckpt_root / 'summaries' / f'{exp}.json').write_text(json.dumps({
        'cp_path': '/nonexistent/run/dir',  # as after moving a checkpoint root: found by name instead
        'best_mdice_ema': ema, 'best_mdice_model': model, 'epochs_completed': len(rates), 'total_epochs': len(rates)}))


def test_acceptance_match_cigg_family(tmp_path):
    root = tmp_path / 'ckpt'
    _fabricate_cigg_run(root, 'original', 2026, None, [0.5, 0.6, 0.7], 0.75, 0.74)  # reference: rate 0.6
    _fabricate_cigg_run(root, 'precond_match', 2026, None, [0.8, 0.85, 0.9], 0.80, 0.79)  # +0.05 Dice, far more labels
    _fabricate_cigg_run(root, 'precond_match', 2026, 0.98, [0.7, 0.75, 0.8], 0.80, 0.79)
    _fabricate_cigg_run(root, 'precond_match', 2026, 0.99, [0.5, 0.55, 0.6], 0.77, 0.76)
    out = tmp_path / 'match.md'
    assert scd_acceptance_match.main(['--family', 'cigg', '--ckpt-root', str(root), '--seeds', '2026', '--arms', 'B1,B2,B3',
                                      '--thresholds', 'yaml,0.98,0.99', '--out', str(out)]) == 0
    text = out.read_text()
    assert '# Acceptance-rate match: FLARE10 (cigg; reference original @ yaml, ridge eps 0.1)' in text
    # Reference rate 0.6 lies a quarter of the way between the 0.99 run (0.55) and the 0.98 run (0.75).
    assert '| precond_match | 2026 | yaml | 0.850 | 0.600 | 0.0500 | 0.0500 |' in text
    assert '| precond_match | 2026 | 0.99 | 0.550 | 0.600 | 0.0200 | 0.0200 | 0.0275 | 0.0275 |' in text
    assert '| precond | 2026 | - | - | 0.600 | - | - | - | - |' in text  # B2: never run
    assert '| original | 2026 | yaml | 0.600 | 0.700 | 0.100 | 0.7500 | 0.7400 | 3/3 |' in text
    # Defaults of the family: checkpoint root, report name and arms.
    assert scd_acceptance_match.main(['--family', 'cigg', '--ckpt-root', str(root), '--arms', 'B3',
                                      '--thresholds', 'yaml', '--out', str(tmp_path / 'default.md')]) == 0
    assert '| precond_match | 2026 | yaml | 0.850 | 0.600 | 0.0500 | 0.0500 |' in (tmp_path / 'default.md').read_text()


def test_acceptance_match_defaults_to_the_scd_family():
    assert set(scd_acceptance_match.FAMILIES) == {'scd', 'cigg'}
    assert scd_acceptance_match.FAMILIES['scd']['ckpt_root'] == './checkpoints/SCD_Head'
    assert scd_acceptance_match.FAMILIES['cigg']['ckpt_root'] == './checkpoints/CIGG'
