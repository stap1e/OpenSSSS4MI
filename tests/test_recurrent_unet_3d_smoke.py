"""CPU regression tests, including a tiny HDF5 end-to-end training fixture."""
import json
import sys

import h5py
import numpy as np
import pytest
import torch
import yaml

from methods.LoopUNet import directory, parse, run, split_signature
from models.model import kaiming_normal_init_weight, unet_3D_wtcls
from models.recurrent_unet_3d import RecurrentUNet3D, VARIANTS
from scripts.analyze_loop_dynamics import paired, summarize_pairs
from scripts.eval_recurrent_unet_steps import main as evaluate
from utils.loop_inference import evaluate_case

SMALL = (4, 8, 12, 16, 24)


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(17)


def test_original_baseline():
    original = kaiming_normal_init_weight(unet_3D_wtcls(1, 3)).eval()
    torch.manual_seed(17)
    control = RecurrentUNet3D(class_num=3, variant="baseline", steps=1, norm="instance").eval()
    x = torch.randn(1, 1, 16, 16, 32)
    with torch.no_grad():
        torch.testing.assert_close(original(x), control(x), rtol=0, atol=0)


@pytest.mark.parametrize("variant", VARIANTS)
def test_gradients(variant):
    n = 1 if variant in ("baseline", "wide") else 2
    model = RecurrentUNet3D(class_num=3, variant=variant, steps=n, widths=SMALL,
                            checkpointing=True)
    x = torch.randn(2, 1, 16, 16, 16)
    preds, states = model(x, return_steps=True, return_states=True)
    assert len(preds) == len(states) == n
    assert all(y.shape == (2, 3, 16, 16, 16) for y in preds)
    preds[-1].square().mean().backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and p.grad.isfinite().all(), name


def test_weight_sharing_and_prefix():
    model = RecurrentUNet3D(class_num=3, widths=SMALL).eval()
    calls = []
    model.bodies[0].register_forward_hook(lambda m, x, y: calls.append(id(m)))
    x = torch.randn(2, 1, 16, 16, 16)
    with torch.no_grad():
        ys = model(x, steps=8, return_steps=True)
        assert calls == [id(model.bodies[0])] * 8
        torch.testing.assert_close(model(x, steps=2), ys[1])
        torch.testing.assert_close(model(x, steps=3, intervention="reset"), ys[0])
        for mode in ("swap", "noise", "permute", "no_image"):
            assert not torch.equal(model(x, intervention=mode), ys[1])
    assert sum(p.numel() for p in model.parameters()) == sum(
        p.numel() for p in RecurrentUNet3D(class_num=3, steps=8, widths=SMALL).parameters())


@pytest.mark.parametrize("truncate", [False, True])
def test_truncate(truncate):
    model = RecurrentUNet3D(widths=SMALL, truncate=truncate, update="gated")
    y, states = model(torch.randn(1, 1, 16, 16, 16), return_states=True)
    states[0].retain_grad()
    y.square().mean().backward()
    assert (states[0].grad is None) == truncate


def test_sliding_and_transitions():
    model = RecurrentUNet3D(class_num=3, widths=SMALL).eval()
    x = torch.randn(1, 1, 19, 13, 21)
    y = torch.randint(0, 3, x[:, 0].shape)
    rows = evaluate_case(model, x, y, (16,)*3, 3, "cpu")
    final = evaluate_case(model, x, y, (16,)*3, 3, "cpu", all_steps=False)[0]
    assert final["dice"] == rows[-1]["dice"]
    assert final["foreground_voxels"] == [(y == k).sum().item() for k in (1, 2)]
    # Independent reference: all overlapping patches, no streaming.
    votes = torch.zeros(3, 3, 19, 16, 21)
    padded = torch.nn.functional.pad(x, (0, 0, 1, 2))
    with torch.no_grad():
        for z in (0, 3):
            for w in (0, 5):
                outs = model(padded[:, :, z:z+16, :, w:w+16], steps=3, return_steps=True)
                votes[:, :, z:z+16, :, w:w+16] += torch.stack(outs)[:, 0].softmax(1)
    predicted = votes[:, :, :, 1:14].argmax(1)
    for i, r in enumerate(rows):
        assert r["predicted_voxels"] == [int((predicted[i] == c).sum()) for c in (1, 2)]
        if i:
            right, old = predicted[i] == y[0], predicted[i-1] == y[0]
            assert r["corrected"] == int((right & ~old).sum())
            assert r["introduced"] == int((old & ~right).sum())
    reset = evaluate_case(model, x, y, (16,)*3, 2, "cpu", intervention="reset")
    assert reset[1]["changed"] == 0


@pytest.mark.parametrize("mode,variant", [("supervised", "feature"), ("fixmatch", "feature"),
                                          ("supervised", "recurrent_unet"),
                                          ("supervised", "stacked_unet")])
def test_train_resume_eval(tmp_path, monkeypatch, mode, variant):
    rng = np.random.default_rng(1)
    for split in ("train_l", "train_u", "val"):
        if mode == "supervised" and split == "train_u":
            continue  # a supervised run must not even need an unlabeled manifest
        folder = tmp_path / ("unlabeled_h5" if split == "train_u" else "labeled_h5")
        folder.mkdir(exist_ok=True)
        (tmp_path / f"{split}.txt").write_text(split + "\n")
        shape = (16,)*3 if split == "val" else (19,)*3
        with h5py.File(folder / f"{split}.h5", "w") as f:
            f["image"] = rng.normal(size=shape).astype(np.float32)
            if split != "train_u":
                f["label"] = rng.integers(0, 3, size=shape, dtype=np.uint8)
    cfg = dict(dataset="flare22", crop_size=[16]*3, val_patch_size=[16]*3,
               nclass=3, epochs=1, lr=0.001, batch_size=1, conf_thresh=0.95)
    config = tmp_path / "tiny.yaml"
    config.write_text(yaml.safe_dump(cfg))
    argv = ["--mode", mode, "--variant", variant, "--config", str(config), "--base_dir", str(tmp_path),
            "--checkpoint_path", str(tmp_path), "--labelnum", "1", "--device", "cpu",
            "--workers", "0", "--steps", "2", "--aux", "0.5", "--checkpointing"]
    if mode == "fixmatch":
        argv += ["--teacher-steps", "3"]
    if variant in ("recurrent_unet", "stacked_unet"):
        argv[argv.index("--steps") + 1] = "4"
        argv[argv.index("--aux") + 1] = "0"
    a, cfg = parse(argv)
    run(a, cfg)
    run(*parse(argv + ["--resume"]))
    out = tmp_path / "eval.json"
    test_steps = a.steps + (variant != "stacked_unet")
    cmd = ["eval", str(directory(a) / "best.pth"), "--device", "cpu",
           "--max-steps", str(test_steps), "--output", str(out), "--benchmark"]
    monkeypatch.setattr(sys, "argv", cmd + (["--ema"] if mode == "fixmatch" else []))
    evaluate()
    report = json.loads(out.read_text())
    assert len(report["summary"]) == test_steps
    table = paired(report)
    assert table[a.steps-1]["delta_pp"] == 0
    assert table[-1]["beyond_training"] == (variant != "stacked_unet")
    if mode == "supervised":
        assert report["meta"]["training_split"] == split_signature(a)
        assert summarize_pairs([(report, report)])["delta_pp"] == 0
    with pytest.raises(ValueError, match="validation split"):
        paired(report, {"meta": {"validation_split_sha256": "other"}})
    profile = report["meta"]["clean_patch_profile"]
    assert profile[2]["conv3d_flops"] > profile[0]["conv3d_flops"]


def test_state_controls_and_depth_limits():
    model = RecurrentUNet3D(widths=SMALL, variant="cascade", steps=2)
    assert model.bodies[0] is not model.bodies[1]
    x = torch.randn(1, 1, 16, 16, 16)
    with pytest.raises(ValueError, match="depth"):
        model(x, steps=3)
    with pytest.raises(ValueError, match="paired"):
        model(x, intervention="swap")
    with pytest.raises(ValueError, match="divisible"):
        model(x[:, :, :-1])
    with pytest.raises(ValueError, match="BatchNorm"):
        RecurrentUNet3D(checkpointing=True, norm="batch")


def test_recompute_matches_full_bptt():
    x = torch.randn(2, 1, 16, 16, 16)
    net = RecurrentUNet3D(widths=SMALL)
    torch.manual_seed(17)
    net(x).mean().backward()
    grads = [p.grad.clone() for p in net.parameters()]
    net.zero_grad(set_to_none=True)
    net.checkpointing = True
    torch.manual_seed(17)
    net(x).mean().backward()
    for g, p in zip(grads, net.parameters()):
        torch.testing.assert_close(g, p.grad)


@pytest.mark.parametrize("variant", ["recurrent_unet", "stacked_unet"])
def test_exact_encoder_decoder_chain(variant):
    """Forward hooks verify object identity, including the within-step skip pyramid."""
    model = RecurrentUNet3D(variant=variant, widths=SMALL, class_num=3).eval()
    assert model.steps == 4
    assert len(model.bodies) == (1 if variant == "recurrent_unet" else 4)
    records = []

    def capture(layer, inputs, output):
        records.append((layer, inputs[0], output))

    for layer in [model.stem, model.head] + [
            m for body in model.bodies for m in (body.encoder, body.decoder)]:
        layer.register_forward_hook(capture)
    x = torch.randn(1, 1, 16, 16, 16)
    logits, states = model(x, return_states=True)
    assert len(records) == 10  # one lift, four encoder/decoder pairs, one classifier
    assert records[0][0] is model.stem and records[0][1] is x
    for i in range(4):
        body = model.bodies[0 if variant == "recurrent_unet" else i]
        enc, dec = records[1 + 2*i:3 + 2*i]
        assert enc[0] is body.encoder and dec[0] is body.decoder
        assert enc[1] is records[2*i][2]  # previous decoder's exact output
        assert dec[1] is enc[2] and dec[2] is states[i]
        assert len(dec[1]) == 5
        states[i].retain_grad()
    assert records[-1][0] is model.head and records[-1][1] is states[-1]
    logits.square().mean().backward()
    for t in states + [model.stem.weight]:
        assert torch.isfinite(t.grad).all() and t.grad.abs().sum() > 0


def test_tied_prefix_manual_composition_and_reset():
    net = RecurrentUNet3D(variant="recurrent_unet", widths=SMALL).eval()
    x = torch.randn(1, 1, 16, 16, 16)
    with torch.no_grad():
        outs = net(x, steps=8, return_steps=True)
        h = net.stem(x)
        body = net.bodies[0]
        for out in outs:
            h = body.decoder(body.encoder(h))
            torch.testing.assert_close(out, net.head(h), rtol=0, atol=0)
        torch.testing.assert_close(net(x), outs[3], rtol=0, atol=0)
        torch.testing.assert_close(net(x, intervention="reset"), outs[0], rtol=0, atol=0)
        with pytest.raises(ValueError, match="no repeated"):
            net(x, intervention="no_image")
        stacked = RecurrentUNet3D(variant="stacked_unet", widths=SMALL).eval()
        with pytest.raises(ValueError, match="depth"):
            stacked(x, steps=5)


def test_direct_supervised_contract(tmp_path):
    base = ["--variant", "recurrent_unet", "--cli_dataset", "AMOS240"]
    args, _ = parse(base)
    assert args.mode == "supervised" and args.steps == 4
    assert args.update == "replace" and args.no_inject and args.alpha is None
    for bad in (["--mode", "fixmatch"], ["--alpha", "1"], ["--truncate"], ["--update", "gated"]):
        with pytest.raises(SystemExit):
            parse(base + bad)
    args.base_dir = tmp_path
    args.labelnum = 2
    (tmp_path / "train_l.txt").write_text("a\nb\n")
    (tmp_path / "val.txt").write_text("b\n")
    with pytest.raises(ValueError, match="duplicate"):
        split_signature(args)


def test_case_bootstrap_uses_matched_seeds():
    def report(seed, values):
        meta = dict(seed=seed, intervention="none", ema=False, epoch=1,
                    protocol=dict(mode="supervised", epochs=2), train_range=[1, 1],
                    spec=dict(variant="recurrent_unet"), validation_split_sha256="abc",
                    training_split={"val": {"count": 2}})
        return dict(meta=meta, cases=[dict(step=1, mdice=v, case_index=i)
                                      for i, v in enumerate(values)])
    first = (report(1, [0.8, 0.5]), report(1, [0.7, 0.5]))
    second = (report(2, [0.7, 0.6]), report(2, [0.7, 0.5]))
    result = summarize_pairs([first, second])
    assert result["cases"] == 2 and result["improved"] == 2
    assert result["case_ci95_pp"] == pytest.approx([5, 5])
    with pytest.raises(ValueError, match="unique seeds"):
        summarize_pairs([first, first])
    with pytest.raises(ValueError, match="one row"):
        summarize_pairs([first], depths=[4, 1])
    second[0]["meta"]["protocol"]["epochs"] = 3
    with pytest.raises(ValueError, match="protocol"):
        summarize_pairs([second])
