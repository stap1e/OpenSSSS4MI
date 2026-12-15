"""Frozen-depth extrapolation and state interventions on held-out volumes."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from models.recurrent_unet_3d import BOUNDED, DIRECT, RecurrentUNet3D, INTERVENTIONS
from utils.efficient import Flare_fixmatch_Dataset_effi as Cases
from utils.loop_inference import evaluate_case, aggregate


@torch.inference_mode()
def benchmark(model, image, n):
    """Conv3d FLOPs only (multiply and add counted separately), median forward time."""
    total = 0

    def hook(layer, inputs, output):
        nonlocal total
        total += 2 * output.numel() * layer.weight[0].numel()

    def sync():
        if image.is_cuda:
            torch.cuda.synchronize(image.device)

    handles = [m.register_forward_hook(hook) for m in model.modules()
               if isinstance(m, torch.nn.Conv3d)]
    try:
        model(image, steps=n)
    finally:
        for h in handles:
            h.remove()
    sync()
    if image.is_cuda:
        torch.cuda.reset_peak_memory_stats(image.device)
    samples = []
    for _ in range(3):
        start = time.perf_counter()
        model(image, steps=n)
        sync()
        samples.append((time.perf_counter() - start) * 1000)
    return dict(step=n, conv3d_flops=total, median_ms=sorted(samples)[1],
                peak_bytes=torch.cuda.max_memory_allocated(image.device) if image.is_cuda else None)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--device", default="cuda:6")
    p.add_argument("--max-steps", type=int)
    p.add_argument("--limit", type=int)
    p.add_argument("--base_dir")
    p.add_argument("--ema", action="store_true")
    p.add_argument("--benchmark", action="store_true")
    p.add_argument("--intervention", choices=INTERVENTIONS, default="none")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    train = SimpleNamespace(**ck["args"])
    if args.base_dir:
        train.base_dir = args.base_dir
    torch.manual_seed(train.seed)
    model = RecurrentUNet3D(**ck["spec"])
    weights = ck["ema" if args.ema else "model"]
    if weights is None:
        p.error("checkpoint has no EMA teacher")
    model.load_state_dict(weights)
    model.to(args.device).eval()
    cfg = ck["cfg"]
    patch = cfg["val_patch_size"]
    steps = args.max_steps if args.max_steps is not None else (
        train.steps if train.variant in BOUNDED else 8)
    if steps < 1 or (train.variant in BOUNDED and steps > train.steps):
        p.error("depth unavailable for this architecture")
    if train.variant in DIRECT and args.intervention == "no_image":
        p.error("direct stacks never reinject the image")
    meta = dict(training_split=ck.get("split"), checkpoint=str(args.checkpoint), epoch=ck["epoch"], spec=ck["spec"],
                train_range=[train.min_steps, train.steps], ema=args.ema, seed=train.seed,
                intervention=args.intervention, parameters=sum(p.numel() for p in model.parameters()))
    meta["protocol"] = {
        "dataset": train.cli_dataset, "mode": train.mode, "labels": train.labelnum,
        "epochs": train.epochs, "updates_per_epoch": ck["updates_per_epoch"],
        "lr": train.lr, "batch_size": train.batch_size, "aux": train.aux,
        "crop_size": cfg["crop_size"], "val_patch_size": patch,
    }
    del weights, ck
    cases = Cases("val", train, cfg["crop_size"])
    meta["validation_split_sha256"] = hashlib.sha256(
        "\n".join(cases.name_list).encode()).hexdigest()
    if (meta["training_split"] is not None and
            meta["training_split"]["val"]["sha256"] != meta["validation_split_sha256"]):
        p.error("validation split differs from the training checkpoint")
    count = min(args.limit if args.limit is not None else len(cases), len(cases))
    if count < 1 or (args.intervention == "swap" and len(cases) < 2):
        p.error("not enough validation cases")
    suffix = f"{'ema' if args.ema else 'student'}_{args.intervention}_T{steps}_n{count}"
    out = args.output or args.checkpoint.with_suffix(f".{suffix}.json")
    if out.resolve() == args.checkpoint.resolve() or out.suffix != ".json":
        p.error("choose a separate .json file")
    rows = []
    for i in range(count):
        x, y = cases[i]
        donor = None
        if args.intervention == "swap":
            donor = cases[(i + 1) % len(cases)][0][None]
        result = evaluate_case(model, x[None], y[None], patch, steps, args.device,
                               intervention=args.intervention, donor=donor)
        rows.extend(dict(case_index=i, **r) for r in result)
        print(f"case {i+1}/{count}", [round(r["mdice"], 5) for r in result], flush=True)
    summary = aggregate(rows)
    for row in summary:
        print(row["step"], row["mdice"], "corrected", row.get("corrected"),
              "introduced", row.get("introduced"))
    if args.benchmark:
        sample = torch.zeros(1, 1, *patch, device=args.device)
        meta["clean_patch_profile"] = [benchmark(model, sample, n) for n in range(1, steps+1)]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(meta=meta, summary=summary, cases=rows), indent=2,
                              allow_nan=False) + "\n")
    print(out)


if __name__ == "__main__":
    main()
