"""Run both real training loops in isolated processes and compare per-step digests.

Only aggregate metrics and SHA256 digests leave each process. No patient volumes,
predictions, checkpoint tensors or local YAML contents are exported.
"""
import argparse
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile


def digest(tensors):
    h = hashlib.sha256()
    for t in tensors:
        if t is None:
            h.update(b"none")
            continue
        a = t.detach().cpu().contiguous().numpy()
        h.update(str((a.shape, a.dtype)).encode())
        h.update(a.tobytes())
    return h.hexdigest()


class Finished(Exception):
    pass


def capture(opts):
    import numpy as np
    import torch
    import yaml
    sys.path.insert(0, str(Path.cwd()))
    from semi import FixMatch as entry
    # 两套源码各自导入自己的模型、增强、损失和训练循环。只限制采样器
    # 的实际产出，保留原始 len(loader)，避免短测改变多项式学习率。
    module = sys.modules[entry.train_main.__module__] if hasattr(entry, "train_main") else entry
    args = entry.get_parser("FLARE10").parse_args([
        "--base_dir", opts.data, "--config", opts.config, "--seed", str(opts.seed),
        "--exp", "parity", "--loss_u_weight", str(opts.weight)])
    args.deterministic = True
    cfg = yaml.safe_load(Path(opts.config).read_text())
    if opts.small:
        cfg.update(crop_size=[32, 64, 64], batch_size=2)
    if opts.threshold is not None:
        cfg["conf_thresh"] = opts.threshold
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    random.seed(opts.seed)
    np.random.seed(opts.seed)
    torch.manual_seed(opts.seed)
    torch.cuda.manual_seed_all(opts.seed)
    rows = []
    sampler = module.TwoStreamBatchSampler

    class Limited(sampler):
        def __iter__(self):
            return itertools.islice(super().__iter__(), opts.steps)

    module.TwoStreamBatchSampler = Limited

    class Probe(module.DataLoader):
        def __iter__(self):
            # 迭代器恢复执行时，调用方已经完成该批的 backward、AdamW 和 EMA。
            context = sys._getframe(1)
            try:
                for batch in super().__iter__():
                    state = context.f_locals
                    model, ema = state["model"], state["model_ema"]
                    opt = state["optimizer"]
                    row = dict(initial=digest(model.state_dict().values()),
                               lr=opt.param_groups[0]["lr"])
                    for key, t in zip(("image", "label", "weak", "strong", "ignore"),
                                      (*batch[0], *batch[1][:3]), strict=True):
                        row[key] = digest([t])
                    def observe(net, xs, output):
                        if net is ema:
                            conf, label = output.softmax(1).max(1)
                            accepted = (conf >= cfg["conf_thresh"]) & (batch[1][2].to(conf.device) != 255)
                            row.update(teacher_logits=digest([output]), selected=int(accepted.sum()),
                                       pseudo=digest([label, accepted]))
                        else:
                            key = "strong_logits" if "labeled_logits" in row else "labeled_logits"
                            row[key] = digest([output])
                    hooks = [net.register_forward_hook(observe) for net in (model, ema)]
                    try:
                        yield batch
                    finally:
                        for h in hooks:
                            h.remove()
                    losses = context.f_locals["losses"].tolist()
                    if not all(map(math.isfinite, losses)):
                        raise FloatingPointError(losses)
                    row.update(losses=losses, next_lr=opt.param_groups[0]["lr"],
                               gradients=digest(p.grad for p in model.parameters()),
                               student=digest(model.state_dict().values()),
                               teacher=digest(ema.state_dict().values()),
                               moments=digest(t for p in model.parameters()
                                              for t in opt.state[p].values() if torch.is_tensor(t)))
                    rows.append(row)
                    if len(rows) == opts.steps:
                        raise Finished
            finally:
                del context

    module.DataLoader = Probe
    with tempfile.TemporaryDirectory() as tmp:
        try:
            entry.main(args, cfg, tmp, tmp)
        except Finished:
            pass
    if len(rows) != opts.steps:
        raise RuntimeError("requested steps exceed available training batches")
    Path(opts.capture).write_text(json.dumps(rows))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", default="../SemiGen")
    ap.add_argument("--data", default="./data/FLARE22-320")
    ap.add_argument("--config", default="./configs/flare/flare10.yaml")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--weight", type=float, default=1.0)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--small", action="store_true")
    ap.add_argument("--threshold", type=float)
    ap.add_argument("--loss-atol", type=float, default=0.0,
                    help="Absolute tolerance on five logged scalars only. Tensor hashes always require equality.")
    ap.add_argument("--output", default="results/parity.json")
    ap.add_argument("--capture", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.steps < 1:
        ap.error("steps must be positive")
    if args.capture:
        return capture(args)
    roots = [Path(args.source).resolve(), Path(__file__).resolve().parents[1]]
    if roots[0] == roots[1]:
        ap.error("source and destination must be different")
    runs = []
    with tempfile.TemporaryDirectory() as td:
        for i, root in enumerate(roots):
            target = Path(td) / f"{i}.json"
            cmd = [sys.executable, "-B", str(Path(__file__).resolve()), *sys.argv[1:],
                   "--config", str(Path(args.config).resolve(strict=True)),
                   "--data", str(Path(args.data).resolve(strict=True)), "--capture", str(target)]
            env = dict(os.environ, PYTHONPATH=str(root), SEMIORGAN_CACHE_GB="0",
                       OMP_NUM_THREADS="2", CUBLAS_WORKSPACE_CONFIG=":4096:8")
            subprocess.run(cmd, env=env, cwd=root, check=True)
            runs.append(json.loads(target.read_text()))
    differences = [{k: [a.get(k), b.get(k)] for k in a.keys() | b.keys()
                    if a.get(k) != b.get(k)} for a, b in zip(*runs, strict=True)]
    error = max(abs(v-w) for a,b in zip(*runs, strict=True)
                for v,w in zip(a["losses"], b["losses"], strict=True))
    matched = not any(set(d) - {"losses"} for d in differences) and error <= args.loss_atol
    result = dict(max_loss_error=error, loss_atol=args.loss_atol, matched=matched, seed=args.seed, weight=args.weight, small=args.small,
                  threshold_override=args.threshold, reference=runs[0], differences=differences)
    out = Path(args.output)
    out.parent.mkdir(exist_ok=True, parents=True)
    out.write_text(json.dumps(result, indent=2))
    print("Differences by step:", [sorted(d) for d in differences])
    print("Maximum absolute loss error:", error, "matched:", matched)
    if not matched:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
