"""Separate supervised / EMA FixMatch training for weight-tied U-Nets."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import random
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn.functional as F
import yaml
import h5py
from torch.utils.data import ConcatDataset, DataLoader, Dataset
from utils.transform_3d import crop_3d, normalize_3d_new


class CachedLabeledCases(Dataset):
    """In-memory H5 preload wrapper for small supervised train_l splits (identical crop/norm)."""
    def __init__(self, base_ds):
        self.size = base_ds.size
        self.name_list = list(base_ds.name_list)
        self.items = []
        tot_bytes = 0
        for cid in self.name_list:
            with h5py.File(f"{base_ds.dir}/labeled_h5/{cid}.h5", "r") as h5f:
                img = h5f["image"][:]
                lbl = h5f["label"][:]
            img.setflags(write=False)
            lbl.setflags(write=False)
            tot_bytes += img.nbytes + lbl.nbytes
            self.items.append((img, lbl))
        print(f"Cached {len(self.items)} train_l H5 volumes in RAM ({tot_bytes / 1e9:.2f} GB)", flush=True)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        img, mask = self.items[idx]
        img, mask = crop_3d(img, mask, self.size, 255)
        return normalize_3d_new(img, mask)
from models.recurrent_unet_3d import BOUNDED, DIRECT, RecurrentUNet3D, VARIANTS
from utils.compute import write_run_stamp
from utils.datasets import DATASET_CONFIGS
from utils.research_cli import research_checkpoint_root
from utils.efficient import Flare_fixmatch_Dataset_effi as Cases, TwoStreamBatchSampler, mix_collate_fn
from utils.loop_inference import evaluate_case, aggregate
from utils.util import DiceLoss


def parse(argv=None):
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--cli_dataset", choices=DATASET_CONFIGS, default="FLARE10")
    pre.add_argument("--config")
    known, _ = pre.parse_known_args(argv)
    alias = DATASET_CONFIGS[known.cli_dataset]
    config = Path(known.config or ROOT / alias["config"])
    cfg = yaml.safe_load(config.read_text())
    loop = cfg.get("recurrent_unet", {})
    p = argparse.ArgumentParser(parents=[pre], description=__doc__)
    p.set_defaults(config=str(config))
    p.add_argument("--base_dir", default=alias["base_dir"])
    p.add_argument("--labelnum", type=int, default=(cfg.get("labelnum", alias["labelnum"])
                   if known.config else alias["labelnum"]))
    p.add_argument("--num", type=int, default=alias["num"])
    p.add_argument("--device", default="cuda:6")
    p.add_argument("--checkpoint_path", default=research_checkpoint_root())
    p.add_argument("--exp", default="default")
    p.add_argument("--mode", choices=["supervised", "fixmatch"], default="supervised")
    p.add_argument("--variant", choices=VARIANTS, default=loop.get("variant", "feature"))
    p.add_argument("--steps", type=int)
    p.add_argument("--min-steps", type=int, help="sample uniformly from min through steps")
    p.add_argument("--teacher-steps", type=int)
    p.add_argument("--norm", choices=["instance", "group", "batch"])
    p.add_argument("--update", choices=["residual", "replace", "gated"], default=None)
    p.add_argument("--alpha", type=float)
    p.add_argument("--truncate", action="store_true")
    p.add_argument("--checkpointing", action="store_true")
    p.add_argument("--no-inject", action="store_true")
    p.add_argument("--aux", type=float, default=loop.get("aux_loss_weight", 0.0),
                   help="geometric discount on earlier labeled outputs, 0 final only")
    p.add_argument("--loss_u_weight", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--epochs", type=int, default=cfg["epochs"])
    p.add_argument("--lr", type=float, default=cfg["lr"])
    p.add_argument("--batch-size", type=int, default=cfg["batch_size"])
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--val-every", type=int, default=5)
    p.add_argument("--val-limit", type=int)
    p.add_argument("--iterations", type=int, help="override number of updates per epoch")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--cache-ram", action="store_true", help="preload train_l H5 into RAM for fast repeated epochs")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args(argv)
    if a.variant in DIRECT:
        if a.mode != "supervised":
            p.error("direct encoder-decoder experiments use labeled supervision only")
        if a.update not in (None, "replace") or a.alpha is not None:
            p.error("direct stacks cannot apply residual scaling or gating")
        if a.truncate and not a.aux:
            p.error("truncating a direct stack without auxiliary losses disconnects the stem")
        a.update, a.no_inject = "replace", True
    else:
        a.update = a.update or "residual"
        if a.alpha is None:
            a.alpha = 0.5
    if a.steps is None:
        default = 4 if a.variant in DIRECT else 2
        a.steps = 1 if a.variant in ("baseline", "wide") else (
            loop.get("steps", default) if loop.get("variant") == a.variant else default)
    if a.norm is None:
        a.norm = "instance" if a.variant == "baseline" else "group"
    if a.min_steps is None:
        a.min_steps = a.steps
    if not 1 <= a.min_steps <= a.steps or not 0 <= a.aux <= 1:
        p.error("invalid depth range or auxiliary discount")
    if a.teacher_steps is not None and (a.mode != "fixmatch" or a.teacher_steps < 1 or
            (a.variant in BOUNDED and a.teacher_steps > a.steps)):
        p.error("invalid teacher depth")
    if min(a.epochs, a.batch_size, a.val_every, a.labelnum) < 1 or (
            a.iterations is not None and a.iterations < 1) or (
            a.val_limit is not None and a.val_limit < 1):
        p.error("counts must be positive")
    if a.variant == "cascade" and a.truncate and not a.aux:
        p.error("truncated independent steps need auxiliary supervision")
    if any(s % 16 for s in cfg["crop_size"] + cfg["val_patch_size"]):
        p.error("crop and evaluation patch sizes must be multiples of 16")
    if a.lr <= 0 or a.loss_u_weight < 0 or a.workers < 0:
        p.error("invalid learning rate, loss weight or worker count")
    if not a.exp or Path(a.exp).name != a.exp or a.exp in (".", ".."):
        p.error("exp must be a single name")
    if a.norm == "instance" and any(np.prod(shape) == 16**3 for shape in (cfg["crop_size"], cfg["val_patch_size"])):
        p.error("InstanceNorm requires more than one bottleneck voxel")
    return a, cfg


def spec(a, cfg):
    return dict(variant=a.variant, steps=a.steps, norm=a.norm, class_num=cfg["nclass"],
                update=a.update, alpha=a.alpha, truncate=a.truncate,
                checkpointing=a.checkpointing, inject_image=not a.no_inject)


def directory(a):
    tag = f"{a.mode}_{a.variant}_{a.min_steps}-{a.steps}_s{a.seed}_l{a.labelnum}"
    return Path(a.checkpoint_path) / "LoopUNet" / a.cli_dataset / tag / a.exp


# 用划分签名核对各实验使用的病例集合，避免在不一致的验证集上做配对统计。
def split_signature(a):
    """Check the labeled subset against validation before training. No case IDs in logs."""
    base = Path(a.base_dir)
    train = (base / "train_l.txt").read_text().splitlines()[:a.labelnum]
    val = (base / "val.txt").read_text().splitlines()
    if len(train) != a.labelnum or not val or any(not s.strip() for s in train + val):
        raise ValueError("missing or blank train/val entries")
    if len(set(train + val)) != len(train + val):
        raise ValueError("duplicate case IDs in or across train/val")
    return {key: dict(count=len(ids), sha256=hashlib.sha256("\n".join(ids).encode()).hexdigest())
            for key, ids in (("labeled", train), ("val", val))}


def train_loader(a, cfg):
    labeled = Cases("train_l", a, cfg["crop_size"])
    if len(labeled) != a.labelnum:
        raise ValueError("fewer labeled cases than requested")
    kw = dict(num_workers=a.workers, pin_memory=a.device.startswith("cuda"),
              generator=torch.Generator())
    b = a.batch_size
    if a.mode == "supervised":
        if getattr(a, "cache_ram", False):
            labeled = CachedLabeledCases(labeled)
            if a.workers > 0:
                kw["persistent_workers"] = True
        return DataLoader(labeled, batch_size=b, shuffle=True, **kw)
    u = Cases("train_u", a, cfg["crop_size"])
    both = ConcatDataset([labeled, u])
    sampler = TwoStreamBatchSampler(list(range(len(labeled), len(both))),
                                    list(range(len(labeled))), 2*b, b)
    return DataLoader(both, batch_sampler=sampler, collate_fn=mix_collate_fn, **kw)


def batches(loader, count):
    while True:
        for batch in loader:
            yield batch
            count -= 1
            if count == 0:
                return


# 深度监督时每轮输出参与同一目标。改变轮数或折扣时同时核对损失归一化，
# 避免把监督总强度变化当作循环带来的收益。
def supervised(outputs, target, dice, discount):
    if torch.is_tensor(outputs):
        outputs = [outputs]
    weights = [discount ** i for i in reversed(range(len(outputs)))]
    losses = [(F.cross_entropy(out, target, ignore_index=255) + dice(out, target)) / 2
              for out in outputs]
    return sum(w * loss for w, loss in zip(weights, losses)) / sum(weights)


@torch.no_grad()
def ema_update(teacher, model, step):
    ratio = min(1 - 1 / (step + 1), 0.996)
    for source, dest in zip(model.state_dict().values(), teacher.state_dict().values()):
        if dest.is_floating_point():
            dest.lerp_(source, 1 - ratio)
        else:
            dest.copy_(source)


def update(batch, model, teacher, optimizer, dice, a, cfg, device, depth, step):
    (x, y), unlabeled = batch if teacher is not None else (batch, None)
    optimizer.zero_grad(set_to_none=True)
    outputs = model(x.to(device), steps=depth, return_steps=a.aux > 0)
    labeled = supervised(outputs, y.to(device).long(), dice, a.aux)
    if not torch.isfinite(labeled):
        raise FloatingPointError(f"nonfinite supervised loss at {step}")
    labeled.backward()
    del outputs
    loss_u = labeled.new_zeros(())
    if teacher is not None:
        weak, strong, ignore, _ = unlabeled
        with torch.no_grad():
            logits = teacher(weak.to(device), steps=a.teacher_steps or depth)
            conf, pseudo = logits.softmax(1).max(1)
            valid = ignore.to(device) != 255
            keep = valid & (conf >= cfg["conf_thresh"])
            del logits
        pred = model(strong.to(device), steps=depth)
        loss_u = (F.cross_entropy(pred, pseudo, reduction="none") * keep).sum()
        loss_u = loss_u / valid.sum().clamp_min(1)
        if not torch.isfinite(loss_u):
            raise FloatingPointError(f"nonfinite unsupervised loss at {step}")
        (a.loss_u_weight * loss_u).backward()
    optimizer.step()
    if teacher is not None:
        ema_update(teacher, model, step)
    return labeled.item(), loss_u.item()


def validate(model, dataset, cfg, a, device):
    rows = []
    for i in range(min(len(dataset), a.val_limit or len(dataset))):
        x, y = dataset[i]
        rows.extend(evaluate_case(model, x[None], y[None], cfg["val_patch_size"],
                                  a.steps, device, all_steps=False))
    return aggregate(rows)[0]


def save(state, path):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def run(a, cfg):
    kwargs = spec(a, cfg)
    root = directory(a)
    torch.manual_seed(a.seed)
    model = RecurrentUNet3D(**kwargs)
    params = sum(p.numel() for p in model.parameters())
    print(root, kwargs, "parameters", params, flush=True)
    if a.dry_run:
        return
    device = torch.device(a.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    model.to(device)
    teacher = copy.deepcopy(model).eval().requires_grad_(False) if a.mode == "fixmatch" else None
    optimizer = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.001)
    dice = DiceLoss(cfg["nclass"]).to(device)
    split = split_signature(a) if a.mode == "supervised" else None
    loader = train_loader(a, cfg)
    val = Cases("val", a, cfg["crop_size"])
    count = a.iterations or len(loader)
    total = count * a.epochs
    start, best = 0, -1.
    path = root / "latest.pth"
    if a.resume:
        ck = torch.load(path, map_location="cpu", weights_only=True)
        for key in vars(a).keys() - {"resume", "device", "workers", "checkpoint_path", "cache_ram"}:
            if ck["args"][key] != vars(a)[key]:
                raise ValueError(f"changed resume option {key}")
        if ck.get("split") is not None and split != ck["split"]:
            raise ValueError("changed labeled or validation split")
        if cfg != ck["cfg"] or ck["updates_per_epoch"] != count:
            raise ValueError("changed config or epoch length")
        model.load_state_dict(ck["model"])
        if teacher is not None:
            teacher.load_state_dict(ck["ema"])
        optimizer.load_state_dict(ck["optimizer"])
        start, best = ck["epoch"] + 1, ck["best"]
        del ck
    else:
        root.mkdir(parents=True, exist_ok=False)
        snap = root / "code"
        snap.mkdir()
        for file in [Path(__file__), ROOT/"models/recurrent_unet_3d.py",
                     ROOT/"models/unet_3d_capacity.py", ROOT/"utils/loop_inference.py",
                     ROOT/"models/model.py", Path(a.config)]:
            shutil.copy2(file, snap / file.name)
        (root / "config.yaml").write_text(yaml.safe_dump(dict(args=vars(a), cfg=cfg, model=kwargs, split=split)))
        write_run_stamp(str(root), "LoopUNet", a.exp, dataset=a.cli_dataset, seed=a.seed,
                        device=a.device, config_path=a.config, cp_path=str(root),
                        method_file=__file__, project_root=str(ROOT))
    for epoch in range(start, a.epochs):
        seed = a.seed + epoch
        # Keep sampling independent of recurrent depth and model initialization.
        torch.manual_seed(seed)
        random.seed(seed)
        np.random.seed(seed)
        loader.generator.manual_seed(seed)
        rng = random.Random(seed + 1000003)
        model.train()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        tick = time.perf_counter()
        logs = np.zeros(3)
        for i, batch in enumerate(batches(loader, count)):
            step = epoch * count + i
            depth = rng.randint(a.min_steps, a.steps)
            lr = a.lr * (1 - step / total) ** 0.9
            optimizer.param_groups[0]["lr"] = lr
            l, u = update(batch, model, teacher, optimizer, dice, a, cfg, device, depth, step)
            logs += (l, u, depth)
            if i % 50 == 0:
                print(f"epoch {epoch} iter {i}/{count} depth {depth} L={l:.5f} U={u:.5f}", flush=True)
        row = dict(epoch=epoch, params=params, lr=lr, updates=count,
                   train_seconds=time.perf_counter() - tick,
                   peak_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
                   loss_l=logs[0]/count, loss_u=logs[1]/count, mean_steps=logs[2]/count)
        improved = False
        if (epoch + 1) % a.val_every == 0 or epoch == a.epochs - 1:
            row["student"] = validate(model, val, cfg, a, device)
            if teacher is not None:
                row["ema"] = validate(teacher, val, cfg, a, device)
            improved = row["student"]["mdice"] > best
            best = max(best, row["student"]["mdice"])
        state = dict(epoch=epoch, best=best, split=split, model=model.state_dict(), optimizer=optimizer.state_dict(),
                     ema=teacher.state_dict() if teacher is not None else None,
                     args=vars(a), cfg=cfg, spec=kwargs, updates_per_epoch=count)
        save(state, path)
        if improved:
            save(state, root / "best.pth")
        print(json.dumps(row), flush=True)
        with (root / "metrics.jsonl").open("a") as f:
            print(json.dumps(row), file=f)


if __name__ == "__main__":
    run(*parse())
