"""研究入口与原 FixMatch 隔离输出。路径在解析参数时读取，便于测试和集群部署。"""
import argparse
import os
import sys
from pathlib import Path


def research_checkpoint_root():
    root = Path(__file__).resolve().parents[1] / "checkpoints"
    return str(Path(os.environ.get("OPENSSSS_CKPT", root)).expanduser().resolve())


def dataset_parser(argv=None):
    """保留无数据集时的简短帮助。选择数据集后，帮助由第二层完整解析器输出。"""
    argv = sys.argv[1:] if argv is None else argv
    selected = any(x == "--cli_dataset" or x.startswith("--cli_dataset=") for x in argv)
    return argparse.ArgumentParser(description="datasets", add_help=not selected)
