"""Create auditable duplicate-aware train/val/test splits from EDA outputs.

No raw file is moved, deleted, or rewritten. The split is deterministic and keeps
all exact SHA-256 duplicates in the same partition.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("data/raw/SHWD/VOC2028"))
    ap.add_argument("--eda", type=Path, default=Path("results/eda"))
    ap.add_argument("--out", type=Path, default=Path("data/splits"))
    ap.add_argument("--seed", type=int, default=20261207)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    rows = list(csv.DictReader((args.eda / "image_inventory.csv").open(encoding="utf-8")))
    # Hashes are calculated here rather than inferred from filenames.
    groups = defaultdict(list)
    for row in rows:
        p = args.root / "JPEGImages" / row["image"]
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        groups[h].append(row)

    rng = random.Random(args.seed)
    group_items = list(groups.items())
    rng.shuffle(group_items)
    group_items.sort(key=lambda kv: len(kv[1]), reverse=True)
    targets = {"train": .70 * len(rows), "val": .15 * len(rows), "test": .15 * len(rows)}
    assigned = {k: [] for k in targets}
    counts = {k: 0 for k in targets}
    for digest, members in group_items:
        split = min(targets, key=lambda k: counts[k] / targets[k])
        assigned[split].extend(members)
        counts[split] += len(members)

    manifest = []
    for split, members in assigned.items():
        for row in members:
            manifest.append({"image": row["image"], "split": split, "sha256": next(h for h, ms in groups.items() if row in ms)})
    manifest.sort(key=lambda r: r["image"])
    with (args.out / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["image", "split", "sha256"]); w.writeheader(); w.writerows(manifest)
    summary = {"seed": args.seed, "ratios_requested": {"train": .70, "val": .15, "test": .15}, "counts": counts,
               "group_count": len(groups), "duplicate_groups": sum(len(v) > 1 for v in groups.values()),
               "raw_data_modified": False}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
