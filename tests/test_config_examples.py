"""Public templates must work with no private YAML files present."""
from pathlib import Path

import yaml

from utils.datasets import DATASET_CONFIGS, resolve_config


def test_all_examples_are_self_contained():
    assert len(DATASET_CONFIGS) == 11
    for key, preset in DATASET_CONFIGS.items():
        file = Path(preset["config"])
        example = file if file.name.endswith(".example.yaml") else file.with_suffix(".example.yaml")
        cfg = yaml.safe_load(example.read_text())
        assert cfg["labelnum"] == preset["labelnum"], key
        assert cfg["nclass"] == (16 if key.startswith("AMOS") else 14)
        assert all(n > 0 and n % 16 == 0 for k in ("crop_size", "val_patch_size") for n in cfg[k])
        assert 0 < cfg["batch_size"] <= cfg["labelnum"]
        assert cfg["epochs"] > 0 and cfg["lr"] > 0
        assert not Path(preset["base_dir"]).is_absolute()


def test_local_file_wins_without_modifying_example(tmp_path):
    local = tmp_path / "task.yaml"
    sample = tmp_path / "task.example.yaml"
    sample.write_text("epochs: 2")
    assert resolve_config(local) == str(sample)
    local.write_text("epochs: 3")
    assert resolve_config(local) == str(local)
    assert sample.read_text() == "epochs: 2"
