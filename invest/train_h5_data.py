"""Role-scoped, read-only HDF5 access for offline probes."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import h5py
import numpy as np
import yaml

from invest.probe_foreground_erosion import read_split_txt
from semi.experiments.common.u_data import pool_subset
from utils.datasets import DATASET_CONFIGS
from utils.transform_3d import normalize_3d_new


def digest(items):
    return sha256(json.dumps(items, sort_keys=True).encode()).hexdigest()


def ids(root, split):
    raw = read_split_txt(str(root), split)
    names = [s.removesuffix(".h5") for s in raw]
    if any(not n or Path(n).name != n or n in (".", "..") for n in names):
        raise ValueError(f"invalid ID in {split}")
    if len(set(names)) != len(names):
        raise ValueError(f"duplicates in {split}")
    return names


class Cohort:
    def __init__(self, alias, root=None):
        spec = DATASET_CONFIGS[alias]
        self.alias = alias
        self.cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / spec["config"]).read_text())
        self.root = Path(root or spec["base_dir"])
        labeled = ids(self.root, "train_l")
        u = ids(self.root, "train_u")[:spec["num"]]
        n = spec["labelnum"]
        if len(labeled) < n or not u:
            raise ValueError("incomplete labeled prefix or empty unlabeled split")
        self.roles = {"train_l": labeled[:n], "train_l_hidden": labeled[n:], "train_u": u}
        self.val = ids(self.root, "val")
        held = set(self.val)
        if (self.root / "test.txt").is_file():
            held.update(ids(self.root, "test"))
        if set(labeled).intersection(u) or held.intersection(labeled + u):
            raise ValueError("overlap across labeled, unlabeled or held-out IDs")
        # Some datasets alias underlying H5 files with symlinks.
        seen = set()
        for role, names in self.roles.items():
            for name in names:
                path = self.path(role, name).resolve()
                if path in seen:
                    raise ValueError("duplicate H5 target within training set")
                seen.add(path)
        if any(self.path("train_l", name).resolve() in seen for name in held):
            raise ValueError("held-out H5 target also in training")

    def path(self, role, name):
        sub = "unlabeled_h5" if role == "train_u" else "labeled_h5"
        return self.root / sub / (name + ".h5")

    def audit(self):
        result = {}
        for role, names in self.roles.items():
            schema, bad, sizes = Counter(), [], []
            for i, name in enumerate(names):
                try:
                    with h5py.File(self.path(role, name), "r") as f:
                        image = f["image"]
                        shape = image.shape
                        if len(shape) != 3 or min(shape) == 0:
                            raise ValueError("invalid image shape")
                        if role != "train_u" and f["label"].shape != shape:
                            raise ValueError("invalid label shape")
                        # Only inspect key presence on train_u. Never dereference label.
                        schema[f"{image.dtype}/label_key={int('label' in f)}"] += 1
                        sizes.append(shape)
                except (KeyError, ValueError, OSError) as e:
                    bad.append([i, type(e).__name__])
            result[role] = dict(count=len(names), ordered_hash=digest(names), schema=dict(schema),
                                bad_indices=bad, shape_min=np.min(sizes, 0).tolist() if sizes else None,
                                shape_max=np.max(sizes, 0).tolist() if sizes else None)
        return result

    def read(self, role, index):
        name = self.roles[role][index]
        with h5py.File(self.path(role, name), "r") as f:
            image = f["image"][:]
            y = None if role == "train_u" else f["label"][:]
        if image.ndim != 3 or not np.isfinite(image).all():
            raise ValueError("invalid image")
        if y is None:
            return normalize_3d_new(image), None
        if (image.shape != y.shape or not np.isfinite(y).all() or np.any(y != np.floor(y))
                or y.min() < 0 or y.max() >= self.cfg["nclass"]):
            raise ValueError("bad label shape, non-integer or out-of-range class")
        return normalize_3d_new(image, y)

    def exposure(self, folder):
        """Recover configured U pool, not actual per-voxel training exposure."""
        path = folder / "config_effective.json"
        log = folder / "case_split_hash.json"
        if not path.exists() or not log.exists():
            return None, {"verified": False, "reason": "no paired config and split manifest"}
        cfg = json.loads(path.read_text())
        args = cfg["args_effective"]
        meta = json.loads(log.read_text())
        if meta["alias"] != self.alias or meta["nclass"] != self.cfg["nclass"]:
            raise ValueError("checkpoint alias/class mismatch")
        for role, names in [("train_l", self.roles["train_l"]), ("train_u", self.roles["train_u"]),
                            ("val", self.val)]:
            if digest(sorted(names)) != meta[role + "_hash"]:
                raise ValueError(f"split hash mismatch for {role}")
        if (self.roles["train_l"] != meta["train_l_ids"]
                or ("train_u_first10" in meta and self.roles["train_u"][:10] != meta["train_u_first10"])):
            raise ValueError("split prefix order differs from training")
        src = args.get("u_names_from", "train_u")
        if src not in self.roles or args.get("u_image_subdir"):
            return None, {"verified": False, "reason": "custom source"}
        k = int(args.get("u_pool_size", 0))
        sample = args.get("u_pool_sample", "first")
        seed = args.get("u_pool_seed", 0)
        base = self.roles[src]
        pool = pool_subset(base, k, sample, seed) if k else base
        return set(pool), dict(verified=False, set_hashes_match=True, source=src, size=len(pool), sample=sample, seed=seed,
                               pool_hash=digest(pool), order_check="reconstructed from current order; full historical U order unknown")


def select_indices(cohort, role, pool, group, limit, seed):
    if role == "train_u" and group != "all" and pool is None:
        raise ValueError("unknown U pool: pass --u-group all or provide training manifests")
    indices = [i for i, n in enumerate(cohort.roles[role]) if role != "train_u" or
               group == "all" or (n in pool) == (group == "in")]
    if not indices:
        raise ValueError(f"empty selection for {role}/{group}")
    if limit and limit < len(indices):
        indices = sorted(map(int, np.random.RandomState(seed).choice(indices, limit, replace=False)))
    return indices
