import h5py
import numpy as np
import pytest
import torch

from invest.probe_train_h5 import checkpoint_list, infer, macro
from invest.train_h5_data import Cohort, select_indices
from invest.train_h5_metrics import compact_scores, summarize, transition


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(0)


def fixture(root):
    for split, names in (("train_l", ["a", "b", "c"]), ("train_u", ["u"]), ("val", ["v"])):
        (root/f"{split}.txt").write_text("\n".join(names))
        folder = root / ("unlabeled_h5" if split == "train_u" else "labeled_h5")
        folder.mkdir(exist_ok=True)
        for name in names:
            with h5py.File(folder/(name+".h5"), "w") as f:
                f["image"] = np.ones((3, 4, 5), dtype="float32")
                f["label"] = np.full((3, 4, 5), 999 if name == "u" else 1)
    return Cohort("SYP2", root)


def test_role_isolation(tmp_path, monkeypatch):
    d = fixture(tmp_path)
    assert d.roles["train_l"] == ["a", "b"] and d.roles["train_l_hidden"] == ["c"]
    assert d.read("train_l", 0)[1].min() == 1
    original = h5py.Group.__getitem__

    def guard(f, key):
        if key == "label":
            raise AssertionError("leaked U truth")
        return original(f, key)

    monkeypatch.setattr(h5py.Group, "__getitem__", guard)
    assert d.read("train_u", 0)[1] is None
    assert select_indices(d, "train_u", {"u"}, "in", 1, 0) == [0]
    with pytest.raises(ValueError):
        select_indices(d, "train_u", None, "out", 1, 0)


def test_overlap(tmp_path):
    fixture(tmp_path)
    (tmp_path/"val.txt").write_text("a")
    with pytest.raises(ValueError, match="overlap"):
        Cohort("SYP2", tmp_path)


def test_confusion_includes_background_and_unlabeled_has_no_truth():
    gt = np.array([[[1, 1, 0, 0]]], dtype=np.uint8)
    pred = np.array([[[0, 1, 1, 2]]], dtype=np.uint8)
    conf = np.ones_like(pred, dtype=float)
    r = summarize(pred, conf, conf*0, None, None, gt, 3)
    assert r["hc_confusion_gt_pred"][1][0] == 1
    assert r["hc_fn_share"] == pytest.approx(1/3)
    assert r["organs"][1]["absent_fp"] and r["present_mdice"] == 0.5
    u = summarize(pred, conf, conf*0, None, None, None, 3)
    assert "mdice" not in macro([u]) and "gt" not in u["organs"][0]
    assert "error" not in u["strata"]["all"]


def test_js_and_time():
    p = torch.tensor([[[[1., 0.]]], [[[0., 1.]]]])
    scores = compact_scores(p, p.flip(0))
    assert np.allclose(scores[3], np.log(2))
    assert np.allclose(compact_scores(p, p)[3], 0)
    x = np.array([[[1, 1, 0, 0]]], dtype=np.uint8)
    y = 1 - x
    gt = np.array([[[1, 0, 1, 0]]], dtype=np.uint8)
    a = (x, np.ones(x.shape), np.zeros(x.shape))
    b = (y, np.ones(x.shape), None)
    r = transition(a, b, gt, .95, 2)
    assert r["fg_lost"] == r["fp_removed"] == r["fg_recovered"] == r["fp_added"] == 1
    assert r["lagged_js"]["fg_low"]["rescue_rate"] == 1
    assert r["lagged_js"]["fg_high"]["flip_rate"] is None
    u = transition(a, b, None, .95, 2)
    assert "corrected" not in u and u["hc_fg_to_hc_bg"] == 2


def test_compact_padding_overlap():
    class Toy(torch.nn.Module):
        def forward(self, x):
            return torch.cat([-x, x], dim=1)
    x = torch.randn(1, 3, 7, 6)
    p, c, _, js, s = infer(x, (Toy(), Toy()), 2, (4,4,4), torch.device("cpu"))
    assert np.array_equal(p, x[0].numpy() > 0) and np.array_equal(s, p)
    assert np.allclose(js, 0) and np.isfinite(c).all()


def test_order(tmp_path):
    paths = [tmp_path / f"ep{i}_x.pth" for i in (2, 10)]
    for path in paths:
        path.touch()
    with pytest.raises(ValueError):
        checkpoint_list(paths[::-1])


def test_recovery_and_relapse():
    from invest.train_h5_metrics import AnchorHistory
    pred = np.array([0, 0, 1], dtype=np.uint8)
    gt = np.array([1, 1, 0], dtype=np.uint8)
    hist = AnchorHistory(pred, np.ones(3), gt, 0.95)
    hist.observe(np.array([1, 0, 0]))
    record = hist.observe(pred)
    assert record["hc_bg"]["never_recovered"] == 1
    assert record["hc_bg"]["relapsed"] == record["hc_fg"]["relapsed"] == 1
    u = AnchorHistory(pred, np.ones(3), None, 0.95)
    assert "relapsed" not in u.observe(gt)["hc_fg"]


def test_anatomy_calibrates_only_labeled(tmp_path):
    from invest.summarize_train_h5 import calibrate, flags
    d = fixture(tmp_path)
    classes = ["Liver"] + list(map(str, range(2, 14)))
    ref = calibrate(d, classes)
    assert ref["cases"] == 2
    assert ref["ranges"][0]["components"]["n"] == 2
    assert flags({"components": 3}, ref["ranges"][0]) == []
    assert flags({"components": 3}, ref["ranges"][0], min_n=2) == ["components"]


def test_three_epoch_cli(tmp_path, monkeypatch):
    import json
    import sys
    from invest import probe_train_h5 as probe
    from invest import summarize_train_h5 as summary
    fixture(tmp_path)
    out = tmp_path / "diag"
    paths = [tmp_path / f"ep{t}_foo.pth" for t in [2, 10, 12]]
    for path in paths:
        path.touch()

    def fake_infer(image, *args):
        label = np.zeros(tuple(image.shape[1:]), dtype=np.uint8)
        ones = np.ones_like(label, dtype=np.float32)
        return label, ones, 0*ones, 0*ones, label

    monkeypatch.setattr(probe, "load_pair", lambda *args: None)
    monkeypatch.setattr(probe, "infer", fake_infer)
    monkeypatch.setattr(sys, "argv", ["probe", "--dataset", "SYP2", "--base-dir", str(tmp_path),
                                      "--out", str(out), "--checkpoints", *map(str, paths)])
    probe.main()
    rows = [json.loads(line) for line in (out/"cases.jsonl").read_text().splitlines()]
    assert rows[2]["from_anchor"]["hc_bg"]["never_recovered"] == 60
    assert rows[-1]["from_anchor"]["followups"] == 2
    assert "never_recovered" not in rows[-1]["from_anchor"]["hc_bg"]
    monkeypatch.setattr(sys, "argv", ["summary", str(out), "--base-dir", str(tmp_path)])
    summary.main()
    assert (out/"organ_review.csv").is_file() and "train_u" in (out/"REPORT.md").read_text()
