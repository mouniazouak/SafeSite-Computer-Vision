"""Reproducible exploratory data analysis for SHWD VOC2028.

The raw dataset is read-only. Outputs are written to reports/eda and results/eda.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import statistics
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, UnidentifiedImageError


def sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    values = sorted(values)
    pos = (len(values) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    if lo == hi:
        return float(values[lo])
    return float(values[lo] + (values[hi] - values[lo]) * (pos - lo))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("data/raw/SHWD/VOC2028"))
    ap.add_argument("--out", type=Path, default=Path("results/eda"))
    args = ap.parse_args()
    root, out = args.root, args.out
    images_dir, ann_dir = root / "JPEGImages", root / "Annotations"
    out.mkdir(parents=True, exist_ok=True)

    image_paths = sorted(p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    xml_paths = sorted(ann_dir.glob("*.xml"))
    image_by_stem = {p.stem: p for p in image_paths}
    xml_by_stem = {p.stem: p for p in xml_paths}
    class_counts = Counter()
    image_object_counts = Counter()
    boxes_by_class: defaultdict[str, list[dict]] = defaultdict(list)
    image_rows, parse_errors, bad_images = [], [], []
    duplicate_hashes: defaultdict[str, list[str]] = defaultdict(list)

    for path in image_paths:
        row = {"image": path.name, "stem": path.stem, "width": None, "height": None, "image_bytes": path.stat().st_size,
               "xml_exists": path.stem in xml_by_stem, "objects": 0, "image_error": None}
        try:
            with Image.open(path) as im:
                row["width"], row["height"] = im.size
                im.verify()
        except (OSError, UnidentifiedImageError) as exc:
            row["image_error"] = type(exc).__name__
            bad_images.append({"image": path.name, "error": str(exc)})
        if path.stem in xml_by_stem:
            try:
                root_xml = ET.parse(xml_by_stem[path.stem]).getroot()
                for obj in root_xml.findall("object"):
                    name = (obj.findtext("name") or "").strip()
                    bb = obj.find("bndbox")
                    if not name or bb is None:
                        continue
                    coords = {k: float(bb.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax")}
                    class_counts[name] += 1
                    row["objects"] += 1
                    boxes_by_class[name].append({"image": path.name, **coords})
                image_object_counts[row["objects"]] += 1
            except (ET.ParseError, ValueError, TypeError, AttributeError) as exc:
                parse_errors.append({"xml": xml_by_stem[path.stem].name, "error": repr(exc)})
        image_rows.append(row)
        try:
            duplicate_hashes[sha256(path)].append(path.name)
        except OSError as exc:
            bad_images.append({"image": path.name, "error": repr(exc)})

    missing_xml = sorted(set(image_by_stem) - set(xml_by_stem))
    orphan_xml = sorted(set(xml_by_stem) - set(image_by_stem))
    exact_duplicate_groups = [v for v in duplicate_hashes.values() if len(v) > 1]

    box_summary = {}
    for cls, boxes in boxes_by_class.items():
        widths = [b["xmax"] - b["xmin"] for b in boxes]
        heights = [b["ymax"] - b["ymin"] for b in boxes]
        invalid = sum(w <= 0 or h <= 0 for w, h in zip(widths, heights))
        box_summary[cls] = {
            "count": len(boxes), "invalid_boxes": invalid,
            "width_px": {"min": min(widths), "median": statistics.median(widths), "p95": percentile(widths, .95), "max": max(widths)},
            "height_px": {"min": min(heights), "median": statistics.median(heights), "p95": percentile(heights, .95), "max": max(heights)},
        }

    summary = {
        "dataset_root": str(root.resolve()), "image_count": len(image_paths), "xml_count": len(xml_paths),
        "classes": dict(class_counts), "images_by_object_count": {str(k): v for k, v in sorted(image_object_counts.items())},
        "missing_xml_for_image_stems": missing_xml, "orphan_xml_stems": orphan_xml,
        "bad_images": bad_images, "xml_parse_errors": parse_errors,
        "exact_duplicate_groups": exact_duplicate_groups, "box_summary": box_summary,
        "raw_data_modified": False,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    with (out / "image_inventory.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=image_rows[0].keys())
        writer.writeheader(); writer.writerows(image_rows)
    with (out / "box_inventory.csv").open("w", newline="", encoding="utf-8") as f:
        fields = ["image", "class", "xmin", "ymin", "xmax", "ymax"]
        writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader()
        for cls, boxes in boxes_by_class.items():
            for b in boxes:
                writer.writerow({"image": b["image"], "class": cls, **{k: b[k] for k in fields[2:]}})

    try:
        import matplotlib.pyplot as plt
        classes = list(class_counts)
        plt.figure(figsize=(7, 4)); plt.bar(classes, [class_counts[c] for c in classes]); plt.ylabel("Bounding boxes"); plt.title("Class distribution"); plt.tight_layout(); plt.savefig(out / "class_distribution.png", dpi=160); plt.close()
        counts = sorted(image_object_counts.items())
        plt.figure(figsize=(7, 4)); plt.bar([str(k) for k, _ in counts], [v for _, v in counts]); plt.xlabel("Objects per image"); plt.ylabel("Images"); plt.title("Objects per image"); plt.tight_layout(); plt.savefig(out / "objects_per_image.png", dpi=160); plt.close()
    except Exception as exc:
        summary["plot_error"] = repr(exc)
        (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("image_count", "xml_count", "classes", "missing_xml_for_image_stems", "orphan_xml_stems", "bad_images", "xml_parse_errors", "exact_duplicate_groups")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
