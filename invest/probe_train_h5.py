"""Read-only SemiGen H5 and longitudinal pseudo-label diagnostics. No training."""
import argparse
import json
import os
from pathlib import Path
import re
import sys

for key, value in dict(OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", SEMIORGAN_CACHE_GB="0",
                       PYTORCH_ALLOC_CONF="expandable_segments:True").items():
    os.environ.setdefault(key, value)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from invest.probe_foreground_erosion import sliding_window_infer_compact
from invest.train_h5_data import Cohort, digest, select_indices
from invest.train_h5_metrics import AnchorHistory, compact_scores, summarize, transition
from models.model import unet_3D_wtcls
from utils.classes import CLASSES


def load_pair(path, n, device, compare):
    state = torch.load(path, map_location="cpu", weights_only=True)

    def model(weights):
        net = unet_3D_wtcls(in_chns=1, class_num=n)
        net.load_state_dict({k.removeprefix("module."): v for k, v in weights.items()}, strict=True)
        return net.eval().requires_grad_(False).to(device)

    if "model_ema" in state:
        if compare and "model" not in state:
            raise ValueError("paired JS needs both model and model_ema")
        return model(state["model_ema"]), model(state["model"]) if compare else None
    if not compare and "model" not in state and all(torch.is_tensor(v) for v in state.values()):
        return model(state), None
    raise ValueError("expected model_ema, or a raw state_dict with --single")


@torch.inference_mode()
def infer(image, pair, n, patch, device):
    # The compact helper needs a shape mask only. Truth never reaches either model.
    sentinel = torch.zeros(image.shape[1:], dtype=torch.uint8)

    def prob(model):
        return sliding_window_infer_compact(model, image, sentinel, n, patch, device,
                                            patch_batch_size=1)[0].cpu()
    teacher, student = pair
    return compact_scores(prob(teacher), prob(student) if student is not None else None)


def checkpoint_list(paths):
    result = []
    for name in paths:
        path = Path(name).resolve(strict=True)
        match = re.fullmatch(r"ep(\d+)(?:_.*)?\.pth", path.name)
        if not match and len(paths) > 1:
            raise ValueError("time-series requires explicit epN_*.pth files; avoid latest/best aliases")
        epoch = int(match[1]) if match else None
        if result and (path.parent != result[0][1].parent or epoch <= result[-1][0]):
            raise ValueError("use increasing epochs from a single arm")
        result.append((epoch, path))
    return result


def macro(rows):
    summary = {"cases": len(rows)}
    for key in ("mdice", "present_mdice", "acceptance", "fg_fraction", "hc_fg_fraction",
                "hc_bg_fraction", "hc_fn_share", "hc_bg_given_fg"):
        vals = [r[key] for r in rows if r.get(key) is not None]
        if vals:
            summary[key] = float(np.mean(vals))
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", default="FLARE10")
    p.add_argument("--base-dir")
    p.add_argument("--roles", nargs="+", choices=["train_l", "train_l_hidden", "train_u"],
                   default=["train_l", "train_u"])
    p.add_argument("--checkpoints", nargs="+")
    p.add_argument("--audit-only", action="store_true")
    p.add_argument("--single", action="store_true", help="EMA or raw state_dict without JS")
    p.add_argument("--device", choices=["cpu", "cuda:0", "cuda:1", "cuda:2"], default="cpu")
    p.add_argument("--seed", type=int, default=1026)
    p.add_argument("--limit", type=int, default=1, help="cases per role, 0 for all")
    p.add_argument("--u-group", choices=["all", "in", "out"], default="all")
    p.add_argument("--tau", type=float, default=0.95)
    p.add_argument("--beta", type=float, default=10.)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.limit < 0 or not 0.5 < a.tau <= 1 or a.beta < 0 or len(set(a.roles)) != len(a.roles):
        p.error("invalid limit, threshold, beta or repeated role")
    torch.manual_seed(0)
    np.random.seed(0)
    data = Cohort(a.dataset, a.base_dir)
    cfg, device = data.cfg, torch.device(a.device)
    n, patch = cfg["nclass"], cfg["val_patch_size"]
    if a.audit_only:
        audit = data.audit()
        a.out.mkdir(parents=True, exist_ok=False)
        (a.out/"audit.json").write_text(json.dumps(audit, indent=2))
        if any(r["bad_indices"] for r in audit.values()):
            raise ValueError("see bad_indices in audit.json")
        return
    if not a.checkpoints:
        p.error("pass --checkpoints or --audit-only")
    points = checkpoint_list(a.checkpoints)
    pool, provenance = data.exposure(points[0][1].parent)
    selected = {role: select_indices(data, role, pool, a.u_group, a.limit, a.seed)
                for role in a.roles}
    if device.type == "cuda":
        torch.cuda.set_device(device)
    a.out.mkdir(parents=True, exist_ok=False)
    meta = dict(dataset=a.dataset, seed=a.seed, patch=patch, threshold=a.tau, beta=a.beta,
                classes=CLASSES[cfg["dataset"]], spacing=cfg.get("spacing"), u_group=a.u_group,
                checkpoints=[dict(epoch=e, path=str(f)) for e, f in points],
                role_hashes={k: digest(v) for k, v in data.roles.items()},
                selected=selected, pool=provenance, single=a.single,
                state_order=["low_bg", "high_bg", "low_fg", "high_fg"],
                view="same clean input, eval mode, no dropout")
    (a.out/"protocol.json").write_text(json.dumps(meta, indent=2))
    # Store only binary masks/labels and scalar fields of the preceding time point.
    models = [load_pair(path, n, device, not a.single) for _, path in points]
    voxel_ml = float(np.prod(cfg["spacing"])/1000) if cfg.get("spacing") else None
    groups = {}
    with (a.out/"cases.jsonl").open("x") as per_case:
        for role, indices in selected.items():
            for index in indices:
                image, mask = data.read(role, index)
                gt = mask.numpy().astype(np.uint8) if mask is not None else None
                del mask
                prev = None
                for (epoch, path), pair in zip(points, models):
                    pred, conf, entropy, js, other = infer(image, pair, n, patch, device)
                    row = summarize(pred, conf, entropy, js, other, gt, n, a.tau, a.beta, voxel_ml)
                    member = data.roles[role][index] in pool if pool is not None else None
                    row.update(role=role, index=index, epoch=epoch, in_reconstructed_u_pool=member)
                    current = pred, conf, js
                    if prev is None:
                        anchor = AnchorHistory(pred, conf, gt, a.tau)
                    else:
                        row["from_anchor"] = anchor.observe(pred)
                        row["from_previous"] = transition(prev, current, gt, a.tau, n)
                        row["from_previous"]["from_epoch"] = prev_epoch
                    prev, prev_epoch = current, epoch
                    print(json.dumps(row, allow_nan=False), file=per_case, flush=True)
                    groups.setdefault(f"{role}/{epoch}", []).append(
                        {k: v for k, v in row.items() if not isinstance(v, (list, dict))})
                    print(role, index, path.name, macro([row]), flush=True)
                    del other, entropy, row
                del anchor, image, gt, pred, conf, js, current, prev
    summary = {key: macro(rows) for key, rows in groups.items()}
    (a.out/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
