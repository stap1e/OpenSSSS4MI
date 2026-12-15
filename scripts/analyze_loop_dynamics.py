"""Paired case bootstrap. Do not treat correlated voxels as independent trials."""
import argparse
import json
from pathlib import Path
import numpy as np


def paired(report, reference=None, anchor=None, repetitions=5000, seed=2026):
    reference = report if reference is None else reference
    meta, other = report["meta"], reference["meta"]
    if meta["validation_split_sha256"] != other["validation_split_sha256"]:
        raise ValueError("validation split or case order differs")
    if anchor is None:
        anchor = other["train_range"][1]

    def values(data, step):
        return {row["case_index"]: row["mdice"] for row in data["cases"] if row["step"] == step}

    base = values(reference, anchor)
    if not base:
        raise ValueError("missing reference depth")
    ids = sorted(base)
    idx = np.random.default_rng(seed).integers(len(ids), size=(repetitions, len(ids)))
    table = []
    for row in report["summary"]:
        current = values(report, row["step"])
        if current.keys() != base.keys():
            raise ValueError("case selection differs")
        delta = np.array([current[i] - base[i] for i in ids]) * 100
        ci = np.percentile(delta[idx].mean(1), [2.5, 97.5])
        table.append(dict(step=row["step"], beyond_training=row["step"] > meta["train_range"][1],
                          mdice_pct=100 * row["mdice"], delta_pp=delta.mean().item(),
                          ci95_pp=ci.tolist(), improved=int((delta > 0).sum()), cases=len(ids)))
    return table


def summarize_pairs(pairs, depths=None, repetitions=5000):
    """First average paired deltas across seeds per case. Resample cases only."""
    if not pairs:
        raise ValueError("at least one checkpoint pair is required")
    signature = None
    per_seed = {}
    case_deltas = []
    for left, right in pairs:
        a, b = left["meta"], right["meta"]
        if a["seed"] != b["seed"] or a["seed"] in per_seed:
            raise ValueError("expected matched, unique seeds")
        for m in (a, b):
            if (not m.get("training_split") or m.get("protocol", {}).get("mode") != "supervised"
                    or m["ema"] or m["intervention"] != "none"):
                raise ValueError("expected clean, supervised reports with recorded splits")
        common = ("protocol", "epoch", "training_split", "validation_split_sha256")
        if any(a[k] != b[k] for k in common):
            raise ValueError("different split, protocol or epoch")
        if a["epoch"] + 1 != a["protocol"]["epochs"]:
            raise ValueError("compare the complete training budget")
        steps = depths or (a["train_range"][1], b["train_range"][1])
        record = ([a[k] for k in common], a["spec"], b["spec"],
                  a["train_range"], b["train_range"], steps)
        if signature is not None and signature != record:
            raise ValueError("mixed experimental comparisons across seeds")
        signature = record
        n = a["training_split"]["val"]["count"]
        scores = []
        for report, t in zip((left, right), steps):
            rows = sorted((r for r in report["cases"] if r["step"] == t),
                          key=lambda r: r["case_index"])
            if [r["case_index"] for r in rows] != list(range(n)):
                raise ValueError("expected one row for each validation case at the selected depth")
            scores.append(100 * np.array([r["mdice"] for r in rows]))
        delta = scores[0] - scores[1]
        if not np.isfinite(delta).all():
            raise ValueError("non-finite Dice")
        case_deltas.append(delta)
        per_seed[a["seed"]] = dict(left_pct=scores[0].mean().item(),
                                   right_pct=scores[1].mean().item(),
                                   delta_pp=delta.mean().item())
    case_mean = np.mean(case_deltas, axis=0)
    index = np.random.default_rng(2026).integers(n, size=(repetitions, n))
    ci = np.percentile(case_mean[index].mean(axis=1), [2.5, 97.5])
    return dict(left=a["spec"]["variant"], right=b["spec"]["variant"], depths=steps,
                per_seed=per_seed, delta_pp=case_mean.mean().item(),
                seed_sd_pp=(np.std(np.mean(case_deltas, axis=1), ddof=1).item()
                            if len(pairs) > 1 else None),
                case_ci95_pp=ci.tolist(), cases=n, improved=int((case_mean > 0).sum()),
                unchanged=int((case_mean == 0).sum()), worse=int((case_mean < 0).sum()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("report", nargs="?", type=Path)
    p.add_argument("--pair", nargs=2, action="append", type=Path, metavar=("LEFT", "RIGHT"),
                   help="full-supervision contrast, repeat once per matched seed")
    p.add_argument("--depths", nargs=2, type=int, help="left and right evaluation depths")
    p.add_argument("--reference", type=Path, help="default: same checkpoint")
    p.add_argument("--anchor", type=int, help="default: reference maximum training depth")
    a = p.parse_args()
    if a.pair:
        if a.report or a.reference or a.anchor:
            p.error("use --pair with optional --depths only")
        pairs = [(json.loads(x.read_text()), json.loads(y.read_text())) for x, y in a.pair]
        print(json.dumps(summarize_pairs(pairs, a.depths), indent=2))
        return
    if not a.report or a.depths:
        p.error("provide a report, or use --pair")
    report = json.loads(a.report.read_text())
    other = json.loads(a.reference.read_text()) if a.reference else report
    print("Reference:", a.reference or a.report, "step", a.anchor or other["meta"]["train_range"][1])
    print("step  mDice%  delta(pp)  paired 95% CI(pp)   improved   extrapolation")
    for r in paired(report, other, a.anchor):
        low, high = r["ci95_pp"]
        print(f"{r['step']:4d}  {r['mdice_pct']:6.2f}   {r['delta_pp']:+7.3f}  "
              f"[{low:+7.3f}, {high:+7.3f}]   {r['improved']}/{r['cases']}       "
              f"{r['beyond_training']}")


if __name__ == "__main__":
    main()
