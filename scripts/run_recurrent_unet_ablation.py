"""Print matched experiments by default. Use --execute to run sequentially."""
import argparse
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from methods.LoopUNet import parse, directory
from models.recurrent_unet_3d import BOUNDED

# arm: variant, min training depth, max training depth
ARMS = {
    "R0": ("baseline", 1, 1),  # GroupNorm, no input lift
    "R1": ("recurrent_unet", 1, 1),
    "R2": ("recurrent_unet", 2, 2),
    "R3": ("recurrent_unet", 3, 3),
    "R4": ("recurrent_unet", 4, 4),
    "R4U": ("stacked_unet", 4, 4),
    "R13": ("recurrent_unet", 1, 3),  # uniform random depth
    "R14": ("recurrent_unet", 1, 4),
    "L0": ("baseline", 1, 1),
    "L1": ("feature", 1, 1),
    "L2": ("feature", 2, 2),
    "L3": ("feature", 3, 3),
    "L4": ("feature", 1, 3),
    "L5": ("cascade", 2, 2),
    "L6": ("prediction", 2, 2),
    "L7": ("wide", 1, 1),
    "L8": ("bottleneck", 3, 3),
    "L9": ("multiscale", 2, 2),
    "L10": ("feature", 4, 4),
    "L11": ("feature", 1, 4),
    "L12": ("baseline", 1, 1),  # single-pass GroupNorm control
}


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--arms", default="L0,L1,L2,L3,L4,L5,L6,L7")
    p.add_argument("--seeds", default="2026")
    p.add_argument("--execute", action="store_true")
    p.add_argument("--evaluate", action="store_true")
    p.add_argument("--tag", default="loop")
    p.add_argument("--test-depth", type=int, default=8)
    opts, extra = p.parse_known_args()
    if any(s.split("=")[0] in ("--variant", "--steps", "--min-steps", "--exp",
                                 "--seed", "--dry-run") for s in extra):
        p.error("use --arms, --seeds, --tag and --execute")
    tasks = []
    for seed in opts.seeds.split(","):
        for arm in opts.arms.split(","):
            if arm not in ARMS:
                p.error(f"unknown arm {arm}")
            variant, low, high = ARMS[arm]
            args = ["--variant", variant, "--steps", str(high), "--min-steps", str(low),
                    "--exp", f"{opts.tag}_{arm}", "--seed", seed] + extra
            if arm in ("L12", "R0"):
                args += ["--norm", "group"]
            a, _ = parse(args)
            if arm.startswith("R") and a.mode != "supervised":
                p.error("R series is supervised only")
            tasks.append([sys.executable, "methods/LoopUNet.py", *args])
            if opts.evaluate:
                n = high if variant in BOUNDED else opts.test_depth
                evaluate = [sys.executable, "scripts/eval_recurrent_unet_steps.py",
                              str(directory(a) / "latest.pth"), "--device", a.device,
                              "--max-steps", str(n), "--benchmark"]
                if a.val_limit:
                    evaluate.extend(["--limit", str(a.val_limit)])
                tasks.append(evaluate)
    for cmd in tasks:
        print(shlex.join(cmd), flush=True)
        if opts.execute:
            subprocess.run(cmd, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
