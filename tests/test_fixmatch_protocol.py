"""Regression coverage for reference FixMatch and the editable README figures."""
from copy import deepcopy
from pathlib import Path
from xml.etree import ElementTree as ET

import torch
from torch import nn

from semi.FixMatch import get_parser
from utils.fixmatch_protocol import next_lr, reference_optimizer, teacher_decay
from utils.semi_runner import _step_ema_teacher
from utils.util import DiceLoss


def test_protocol_defaults_and_schedule():
    parser = get_parser("FLARE10")
    args = parser.parse_args([])
    assert args.protocol == "reference" and args.loss_u_weight == 1.0
    assert parser.parse_args(["--protocol", "fast"]).protocol == "fast"
    assert next_lr(0.1, 0, 10) == 0.1
    assert next_lr(0.1, 1, 10) == 0.1 * 0.9 ** 0.9
    assert [teacher_decay(i) for i in (0, 1, 1000)] == [0, 0.5, 0.996]


def test_reference_loss_mask_and_ema():
    torch.manual_seed(12)
    student = nn.Conv3d(1, 2, 1)
    teacher = deepcopy(student).eval().requires_grad_(False)
    opt = reference_optimizer(student.parameters(), 0.001)
    x, weak, strong = torch.randn(3, 1, 1, 2, 3, 4)
    gt = torch.randint(2, (1, 2, 3, 4))
    ignore = torch.zeros_like(gt)
    ignore[..., 0] = 255
    with torch.no_grad():
        prob, target = teacher(weak).softmax(1).max(1)
        cutoff = prob.median()
        keep = (prob >= cutoff) & (ignore != 255)
        ce = nn.CrossEntropyLoss(reduction="none")
        expected = ce(student(strong), target)[keep].sum() / (ignore != 255).sum()
    calls = []
    student.register_forward_hook(lambda m, inputs, output: calls.append(inputs[0].shape[0]))
    losses = _step_ema_teacher(student, teacher, opt, None, False, nn.CrossEntropyLoss(),
        ce, DiceLoss(2), x, gt, weak, strong, ignore, cutoff, 0.1, False, False,
        torch.float32, list(student.parameters()), list(teacher.parameters()), [], [], 0,
        reference=True)
    assert calls == [1, 1]
    torch.testing.assert_close(losses[2], expected)
    torch.testing.assert_close(losses[0], losses[1] + 0.1 * expected)
    assert all(torch.equal(x, y) for x,y in zip(student.parameters(), teacher.parameters()))


def test_editable_diagrams():
    base = Path("docs/figures")
    pages = ET.parse(base / "research.drawio").findall("diagram")
    assert [page.get("id") for page in pages] == [
        "overview", "fixmatch", "gradpath", "u-gain", "sgdyna", "erosion",
        "threshguide", "detox", "loopunet", "workflow",
    ]
    for page in pages:
        svg = base / (page.get("id") + ".svg")
        assert ET.parse(svg).getroot().tag.endswith("svg")
        ids = {c.get("id") for c in page.iter("mxCell")}
        for c in page.findall(".//mxCell[@edge]"):
            assert c.get("source") in ids and c.get("target") in ids


def test_editable_head_diagrams():
    """The classification-head book of scripts/render_research_diagrams.py, same checks."""
    base = Path("docs/figures")
    pages = ET.parse(base / "classification_heads.drawio").findall("diagram")
    assert [page.get("id") for page in pages] == ["scd-head", "moe-head", "cigg"]
    for page in pages:
        svg = base / (page.get("id") + ".svg")
        assert ET.parse(svg).getroot().tag.endswith("svg")
        ids = {c.get("id") for c in page.iter("mxCell")}
        for c in page.findall(".//mxCell[@edge]"):
            assert c.get("source") in ids and c.get("target") in ids
