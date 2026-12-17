"""Check published presets or one effective config without importing torch or starting training."""
import argparse
import math
from pathlib import Path
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def validate(alias, preset, path):
    obj = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(obj, dict):
        raise ValueError("expected a YAML mapping")
    family = "amos" if alias.startswith("AMOS") else "flare22" if alias.startswith("FLARE") else "synapse"
    for key, value in (("dataset", family), ("labelnum", preset["labelnum"]),
                       ("nclass", 16 if family == "amos" else 14)):
        if obj.get(key) != value:
            raise ValueError(f"{key} must be {value!r} for this alias")
    batch, epochs = obj.get("batch_size"), obj.get("epochs")
    if type(batch) is not int or not 1 <= batch <= min(preset["labelnum"], preset["num"]):
        raise ValueError("batch_size must fit both streams")
    if type(epochs) is not int or epochs < 1 or not positive(obj.get("lr")):
        raise ValueError("expected positive epochs and learning rate")
    threshold = obj.get("conf_thresh")
    if type(threshold) not in (float, int) or not 0 <= threshold <= 1:
        raise ValueError("conf_thresh outside [0, 1]")
    for key in ("crop_size", "val_patch_size", "spacing"):
        dims = obj.get(key)
        if not isinstance(dims, list) or len(dims) != 3 or not all(positive(d) for d in dims):
            raise ValueError(f"{key} requires three positive values")
        if key != "spacing" and any(type(d) is not int or d % 16 for d in dims):
            raise ValueError(f"{key} must contain integer multiples of 16")
    start, interval = (0.5, 2) if family == "synapse" else (0.7, 1)
    first = int(start * epochs)
    first += (-first) % interval
    if first >= epochs:
        raise ValueError("no validation epoch under the semi_runner schedule")
    print(f"{alias:8}  L+U={batch}+{batch}  tau={threshold:g}  first val={first+1}/{epochs}  {path}")
    return obj


def check_files(folder, preset, cfg):
    import h5py
    seen = set()
    for split, cap in (("train_l", preset["labelnum"]), ("train_u", preset["num"]),
                       ("val", None), ("test", None)):
        source = folder / (split + ".txt")
        if split == "test" and not source.exists():
            continue
        ids = [v.strip() for v in source.read_text(encoding="utf8").splitlines() if v.strip()][:cap]
        if len(ids) < (cfg["batch_size"] if cap else 1):
            raise ValueError(f"{split} cannot provide a full batch")
        if split == "train_l" and len(ids) < cap:
            raise ValueError("fewer labeled cases than the selected alias")
        if len(set(ids)) != len(ids) or seen.intersection(ids):
            raise ValueError(f"duplicate ID inside or across splits at {split}")
        seen.update(ids)
        labeled = split != "train_u"
        storage = folder / ("labeled_h5" if labeled else "unlabeled_h5")
        for idx, case in enumerate(ids, 1):
            if case.endswith(".h5") or Path(case).name != case or "\\" in case:
                raise ValueError(f"{split} item {idx} should be a bare case ID")
            with h5py.File(storage / (case + ".h5"), "r") as data:
                if "image" not in data or data["image"].ndim != 3 or not all(data["image"].shape):
                    raise ValueError(f"{split} item {idx} needs a 3D image")
                if labeled and ("label" not in data or data["label"].shape != data["image"].shape):
                    raise ValueError(f"{split} item {idx} needs a matching label")
        print(f"  {split}: {len(ids)} cases, headers OK")


def main():
    if Path.cwd() != ROOT:
        raise SystemExit("Run this script from the repository root.")
    from utils.datasets import DATASET_CONFIGS
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", choices=sorted(DATASET_CONFIGS), help="Read the effective local preset for this alias")
    ap.add_argument("--config", type=Path, help="Override the selected preset")
    ap.add_argument("--data", type=Path, help="Also check split IDs and HDF5 headers in this directory")
    args = ap.parse_args()
    if not args.dataset and (args.data or args.config):
        ap.error("--data and --config require --dataset")
    for alias in ([args.dataset] if args.dataset else DATASET_CONFIGS):
        preset = DATASET_CONFIGS[alias]
        path = args.config or Path(preset["config"])
        if not args.dataset and not path.name.endswith(".example.yaml"):
            path = path.with_suffix(".example.yaml")
        try:
            cfg = validate(alias, preset, path)
            if args.dataset and cfg["spacing"] == [1, 1, 1]:
                print("  Confirm unit spacing before reporting HD95.")
            if args.data:
                check_files(args.data, preset, cfg)
        except (ValueError, OSError, ImportError, yaml.YAMLError) as exc:
            ap.error(f"{alias}: {exc}")
    print("Preset checks passed. No training was started.")


if __name__ == "__main__":
    main()
