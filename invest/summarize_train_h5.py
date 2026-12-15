"""Cross-time summary and train_l-only morphology reference. Never edits pseudo-labels."""
import argparse
from collections import defaultdict
import csv
import json
import os
from pathlib import Path
import sys

for key, value in dict(OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", SEMIORGAN_CACHE_GB="0",
                       PYTORCH_ALLOC_CONF="expandable_segments:True").items():
    os.environ.setdefault(key, value)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import h5py
import numpy as np
from invest.train_h5_data import Cohort, digest
from invest.train_h5_metrics import connected


def features(organs, classes):
    """All inputs are predictions OR all inputs are reference GT, never mixed."""
    anchors = {name: o["center"] for name, o in zip(classes, organs)
               if name.lower() in ("liver", "left kidney", "right kidney", "aorta")
               and o["center"] is not None}
    desc = []
    for name, o in zip(classes, organs):
        values = {}
        if o["center"] is not None:
            values.update(components=o["components"], largest_fraction=o["largest_fraction"])
            if o.get("predicted_ml") is not None:
                values["volume_ml"] = o["predicted_ml"]
            for key, landmark in anchors.items():
                if key != name:
                    for axis, x, ref in zip("dhw", o["center"], landmark):
                        values[f"offset_{key}_{axis}"] = x - ref
        desc.append(values)
    return desc


def calibrate(data, classes):
    spacing = data.cfg.get("spacing")
    ml = float(np.prod(spacing) / 1000) if spacing else None
    names = data.roles["train_l"]
    if len(classes)+1 != data.cfg["nclass"]:
        raise ValueError("class list mismatch")
    stats = [defaultdict(list) for _ in classes]
    for name in names:
        with h5py.File(data.path("train_l", name), "r") as f:
            gt = f["label"][:]
        if (not np.isfinite(gt).all() or gt.min() < 0 or gt.max() > len(classes)
                or not np.equal(gt, np.floor(gt)).all()):
            raise ValueError("bad train_l class index")
        organs = []
        for c in range(1, len(classes)+1):
            mask = gt == c
            organs.append(dict(predicted_ml=float(mask.sum()) * ml if ml else None,
                               **connected(mask)))
        for dst, desc in zip(stats, features(organs, classes)):
            for key, v in desc.items():
                dst[key].append(v)
    return dict(train_l_hash=digest(names), cases=len(names), spacing=spacing, classes=classes,
                ranges=[{k: dict(n=len(v), low=min(v), high=max(v)) for k, v in s.items()}
                        for s in stats])


def flags(values, ranges, min_n=5):
    out = []
    for key, value in values.items():
        ref = ranges.get(key)
        if not ref or ref["n"] < min_n:
            continue
        if value < ref["low"] or value > ref["high"]:
            out.append(key)
    return out


def percent(v):
    return "NA" if v is None else f"{100*v:.3f}"


def mean(rows, field):
    values = [row[field] for row in rows if row.get(field) is not None]
    return float(np.mean(values)) if values else None


def report(root, meta, rows, reference):
    classes = meta["classes"]
    groups = defaultdict(list)
    for r in rows:
        groups[(r["role"], r["epoch"])].append(r)
    lines = ["# Training H5 diagnostics", "",
             f"Dataset {meta['dataset']}. Case means in percent. Predictions use clean eval mode.",
             "train_l is in sample. Hidden labels are for scoring only in this probe.",
             "Real train_u has no truth metrics. Switches are not measured errors.", "",
             "|Role|Epoch|Cases|Dice|Present Dice|HC FG|HC BG|HC BG given GT FG|",
             "|---|---|---|---|---|---|---|---|"]
    for (role, epoch), block in groups.items():
        cells = [percent(mean(block, f)) for f in
                 ("mdice", "present_mdice", "hc_fg_fraction", "hc_bg_fraction", "hc_bg_given_fg")]
        lines.append(f"|{role}|{epoch}|{len(block)}|" + "|".join(cells) + "|")
    lines += ["", "## Temporal changes", "",
              "Mean flip rate by initial high-confidence class and initial JS band (cut 0.01 nats).",
              "NA means no eligible voxels or no paired student. Counts before rates are pooled voxels.",
              "", "|Role|Epochs|HC FG to HC BG|HC BG to HC FG|FG low JS %|FG high JS %|BG low JS %|BG high JS %|",
              "|---|---|---|---|---|---|---|---|"]
    for (role, epoch), block in groups.items():
        changes = [r["from_previous"] for r in block if "from_previous" in r]
        if not changes:
            continue
        rates = []
        for band in ("fg_low", "fg_high", "bg_low", "bg_high"):
            rates.append(percent(mean([r.get("lagged_js", {}).get(band, {}) for r in changes],
                                      "flip_rate")))
        lines.append(f"|{role}|{changes[0]['from_epoch']} to {epoch}|"
                     f"{sum(r['hc_fg_to_hc_bg'] for r in changes)}|"
                     f"{sum(r['hc_bg_to_hc_fg'] for r in changes)}|" + "|".join(rates) + "|")
    if any("from_anchor" in row for row in rows):
        lines += ["", "## Anchor trajectories", "",
                  "Pooled counts since first observation, not continuous monitoring.",
                  "Never recovered / relapsed refer only to initially wrong voxels with truth.",
                  "", "|Role|Epoch|Initial state|Voxels|Never switched|Returned|Initially wrong|Never recovered|Relapsed|",
                  "|---|---|---|---|---|---|---|---|---|"]
        for (role, epoch), block in groups.items():
            for state in ("hc_fg", "hc_bg"):
                values = [r["from_anchor"][state] for r in block if "from_anchor" in r]
                if values:
                    totals = [str(sum(v[k] for v in values)) if k in values[0] else "NA"
                              for k in ("anchor", "never_changed", "returned_to_anchor",
                                        "anchor_wrong", "never_recovered", "relapsed")]
                    lines.append(f"|{role}|{epoch}|{state}|" + "|".join(totals) + "|")
    lines += ["", "## Anatomy review", "",
              "organ_review.csv compares predicted morphology to labeled training masks only.",
              "Offsets use normalized largest-component centers in image coordinates.",
              "The observed range is descriptive. Exceeding it does not prove an error.",
              "Features with fewer than five reference cases are skipped. No predictions were changed.",
              "A missing prediction has no center. Absence and failed detection require truth to separate."]
    with (root/"organ_review.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["role", "index", "epoch", "class", "voxels", "ml", "components",
                         "largest_fraction", "out_of_range", "dice", "gt", "hc_to_bg", "absent_fp"])
        for r in rows:
            desc = features(r["organs"], classes)
            for name, o, v, ref in zip(classes, r["organs"], desc, reference["ranges"]):
                writer.writerow([r["role"], r["index"], r["epoch"], name, o["predicted"],
                                 o["predicted_ml"], o["components"], o["largest_fraction"],
                                 ";".join(flags(v, ref)), o.get("dice"), o.get("gt"),
                                 o.get("hc_to_bg"), o.get("absent_fp")])
    (root/"REPORT.md").write_text("\n".join(lines) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--base-dir")
    a = p.parse_args()
    root = a.root
    meta = json.loads((root/"protocol.json").read_text())
    if not (root/"summary.json").is_file():
        p.error("inference has not finished")
    rows = [json.loads(x) for x in (root/"cases.jsonl").read_text().splitlines()]
    data = Cohort(meta["dataset"], a.base_dir)
    if meta.get("role_hashes") and meta["role_hashes"] != {k: digest(v) for k, v in data.roles.items()}:
        p.error("split changed")
    reference = calibrate(data, meta["classes"])
    (root/"anatomy_reference.json").write_text(json.dumps(reference, indent=2))
    report(root, meta, rows, reference)
    print(root/"REPORT.md")


if __name__ == "__main__":
    main()
