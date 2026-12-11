# CPS (Original Cross Pseudo Supervision: no confidence threshold, single-model evaluation)
import os
import sys

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from utils.semi_runner import (  # noqa: E402, F401
    get_parser as _base_get_parser,
    run_cli,
    train_main,
)

METHOD_NAME = 'CPS'
DEFAULT_PARADIGM = 'cps'


def get_parser(datasetname):
    return _base_get_parser(datasetname, default_paradigm=DEFAULT_PARADIGM)


def main(args, cfg, save_path, cp_path):
    return train_main(args, cfg, save_path, cp_path, method_name=METHOD_NAME)


if __name__ == '__main__':
    run_cli(__file__, default_paradigm=DEFAULT_PARADIGM)
