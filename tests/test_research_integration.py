"""跨入口行为测试。只解析参数，不初始化训练或写入正式实验目录。"""
from utils.research_cli import dataset_parser, research_checkpoint_root


def test_dataset_help_reaches_method_parser():
    for argv in (["--cli_dataset", "FLARE10", "--help"], ["--cli_dataset=FLARE10", "-h"]):
        parser = dataset_parser(argv)
        parser.add_argument("--cli_dataset")
        known, rest = parser.parse_known_args(argv)
        assert known.cli_dataset == "FLARE10"
        assert rest == [argv[-1]]
    assert dataset_parser(["--help"]).add_help


def test_independent_checkpoint_root(tmp_path, monkeypatch):
    from methods.LoopUNet import parse
    from semi.ThreshGuide import get_parser
    monkeypatch.setenv("OPENSSSS_CKPT", str(tmp_path))
    assert research_checkpoint_root() == str(tmp_path)
    assert parse(["--cli_dataset", "FLARE10"])[0].checkpoint_path == str(tmp_path)
    assert get_parser("FLARE10").parse_args([]).checkpoint_path == str(tmp_path)


def test_threshold_implementations_shared():
    from methods import ThreshGuide as original
    from semi import ThreshGuide as semi
    from semi import thresholds
    for name in ("find_optimal_class_thresholds", "update_class_thresholds"):
        assert getattr(original, name) is getattr(semi, name) is getattr(thresholds, name)
