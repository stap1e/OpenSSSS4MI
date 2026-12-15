"""Dataset presets use repository-relative paths and prefer private local YAML."""
from pathlib import Path


def resolve_config(filename):
    """Only fall back when absent. Invalid local settings should fail visibly."""
    local = Path(filename)
    if local.is_file():
        return str(local)
    example = local.with_suffix(".example.yaml")
    if example.is_file():
        return str(example)
    raise FileNotFoundError(f"Expected {local} or {example}. Run from the repository root.")


DATASET_CONFIGS = {
    'AMOS80': {
        'config': './configs/amos/amos80.yaml',
        'base_dir': './data/AMOS',
        'labelnum': 80,
        'label_help': '80 for 1:15; 120 for 1:10; 240 for 1:5',
        'num': 1200,
    },
    'AMOS120': {
        'config': './configs/amos/amos120.yaml',
        'base_dir': './data/AMOS',
        'labelnum': 120,
        'label_help': '80 for 1:15; 120 for 1:10; 240 for 1:5',
        'num': 1200,
    },
    'AMOS240': {
        'config': './configs/amos/amos240.yaml',
        'base_dir': './data/AMOS',
        'labelnum': 240,
        'label_help': '80 for 1:15; 120 for 1:10; 240 for 1:5',
        'num': 1200,
    },
    'FLARE5': {
        'config': './configs/flare/flare5.yaml',
        'base_dir': './data/FLARE22-320',
        'labelnum': 5,
        'label_help': '20 for 1:100; 40 for 1:50; 60 for 1:33',
        'num': 2000,
    },
    'FLARE10': {
        'config': './configs/flare/flare10.yaml',
        'base_dir': './data/FLARE22-320',
        'labelnum': 10,
        'label_help': '20 for 1:100; 40 for 1:50; 60 for 1:33',
        'num': 2000,
    },
    'FLARE20': {
        'config': './configs/flare/flare20.yaml',
        'base_dir': './data/FLARE22-320',
        'labelnum': 20,
        'label_help': '20 for 1:100; 40 for 1:50; 60 for 1:33',
        'num': 2000,
    },
    'FLARE40': {
        'config': './configs/flare/flare40.yaml',
        'base_dir': './data/FLARE22-320',
        'labelnum': 40,
        'label_help': '20 for 1:100; 40 for 1:50; 60 for 1:33',
        'num': 2000,
    },
    'FLARE60': {
        'config': './configs/flare/flare60.yaml',
        'base_dir': './data/FLARE22-320',
        'labelnum': 60,
        'label_help': '20 for 1:100; 40 for 1:50; 60 for 1:33',
        'num': 2000,
    },
    'SYP1': {
        'config': './configs/synapse/syp1.yaml',
        'base_dir': './data/Synapse',
        'labelnum': 1,
        'label_help': '1 for 1:19; 3 for 1:17; 6 for 1:14',
        'num': 14,
    },
    'SYP2': {
        'config': './configs/synapse/syp2.yaml',
        'base_dir': './data/Synapse',
        'labelnum': 2,
        'label_help': '1 for 1:14, 2 for 1:7, 4 for 2:7',
        'num': 14,
    },
    'SYP4': {
        'config': './configs/synapse/syp4.yaml',
        'base_dir': './data/Synapse',
        'labelnum': 4,
        'label_help': '1 for 1:14, 2 for 1:7, 4 for 2:7',
        'num': 14,
    },
}

for _preset in DATASET_CONFIGS.values():
    _preset["config"] = resolve_config(_preset["config"])
