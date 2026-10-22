"""Deterministic, leak-free COCO 2017 train/val/test split for 15-class CNN training.

Assigns each image a single dominant label from ``CNN_CLASSES`` (largest total
annotated bounding-box/segmentation area among the 15 classes):

* ``cnn_train`` / ``cnn_val``: balanced subset sampled from COCO ``train2017``
  (default: up to 600 images per class, 85% train / 15% val).
* ``cnn_test``: ALL single-label images from COCO ``val2017`` (100% unseen).

Usage::

    python src/splits.py build --max-per-class 600
    python src/splits.py download --workers 24
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import sys
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Sequence

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
ANNOTATION_DIR = ROOT / "data" / "annotations"
DEFAULT_SPLIT_PATH = ROOT / "data" / "splits" / "coco_15class_split.json"
DEFAULT_TRAIN_SUBSET_DIR = ROOT / "data" / "images" / "coco_train2017_subset"

CNN_CLASSES: list[str] = [
    "airplane",
    "bicycle",
    "bus",
    "car",
    "cat",
    "clock",
    "dog",
    "elephant",
    "giraffe",
    "horse",
    "motorcycle",
    "pizza",
    "skis",
    "surfboard",
    "train",
]


def assign_single_labels(
    instances_json_path: Path,
    classes: Sequence[str] = CNN_CLASSES,
    split_tag: str = "train2017",
) -> list[dict]:
    """Assign each COCO image with >=1 target object its dominant single class.

    Dominance is determined by total annotated ``area`` per class; exact ties
    break deterministically by class index.
    """
    class_list = list(classes)
    class_to_id = {name: idx for idx, name in enumerate(class_list)}
    data = json.loads(Path(instances_json_path).read_text(encoding="utf-8"))
    cat_id_to_name = {c["id"]: c["name"] for c in data["categories"] if c["name"] in class_to_id}

    areas_by_image: dict[int, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for ann in data["annotations"]:
        name = cat_id_to_name.get(ann["category_id"])
        if name is not None:
            areas_by_image[ann["image_id"]][name] += float(ann["area"])

    records: list[dict] = []
    for img in sorted(data["images"], key=lambda item: item["file_name"]):
        img_areas = areas_by_image.get(img["id"])
        if not img_areas:
            continue
        dominant = min(img_areas.keys(), key=lambda c: (-img_areas[c], class_to_id[c]))
        file_name = img["file_name"]
        coco_url = img.get("coco_url") or f"http://images.cocodataset.org/{split_tag}/{file_name}"
        records.append(
            {
                "path": file_name,
                "image_id": int(img["id"]),
                "label": dominant,
                "label_id": class_to_id[dominant],
                "coco_url": coco_url,
            }
        )
    return records


def build_trainval_test_split(
    train_instances_path: Path = ANNOTATION_DIR / "instances_train2017.json",
    val_instances_path: Path = ANNOTATION_DIR / "instances_val2017.json",
    max_per_class: int = 600,
    val_ratio: float = 0.15,
    seed: int = 42,
    out_path: Path = DEFAULT_SPLIT_PATH,
    classes: Sequence[str] = CNN_CLASSES,
) -> dict:
    """Create a stratified, leak-free train/val (train2017) and test (val2017) split."""
    if max_per_class < 2:
        raise ValueError("max_per_class must be at least 2.")
    if not (0.0 < val_ratio < 0.5):
        raise ValueError("val_ratio must be in (0, 0.5).")

    class_list = list(classes)
    train_pool = assign_single_labels(train_instances_path, class_list, split_tag="train2017")
    test_records = assign_single_labels(val_instances_path, class_list, split_tag="val2017")

    by_class: dict[str, list[dict]] = defaultdict(list)
    for rec in train_pool:
        by_class[rec["label"]].append(rec)

    rng = random.Random(seed)
    cnn_train: list[dict] = []
    cnn_val: list[dict] = []
    per_class_summary: dict[str, dict[str, int]] = {}

    test_counts = Counter(r["label"] for r in test_records)
    for cls in class_list:
        items = list(by_class[cls])
        rng.shuffle(items)
        selected = items[:max_per_class]
        n_val = max(1, round(len(selected) * val_ratio))
        val_slice = selected[:n_val]
        train_slice = selected[n_val:]
        cnn_val.extend(val_slice)
        cnn_train.extend(train_slice)
        per_class_summary[cls] = {
            "train2017_available": len(items),
            "train": len(train_slice),
            "val": len(val_slice),
            "test": test_counts[cls],
        }

    cnn_train.sort(key=lambda r: r["path"])
    cnn_val.sort(key=lambda r: r["path"])
    test_records.sort(key=lambda r: r["path"])

    trainval_ids = {r["image_id"] for r in cnn_train} | {r["image_id"] for r in cnn_val}
    trainval_paths = {r["path"] for r in cnn_train} | {r["path"] for r in cnn_val}
    test_ids = {r["image_id"] for r in test_records}
    test_paths = {r["path"] for r in test_records}
    if trainval_ids & test_ids or trainval_paths & test_paths:
        raise AssertionError("Data leakage detected between train/val and test splits!")

    split_data = {
        "seed": seed,
        "max_per_class": max_per_class,
        "val_ratio": val_ratio,
        "cnn_classes": class_list,
        "counts": {
            "cnn_train": len(cnn_train),
            "cnn_val": len(cnn_val),
            "cnn_test": len(test_records),
        },
        "per_class": per_class_summary,
        "cnn_train": cnn_train,
        "cnn_val": cnn_val,
        "cnn_test": test_records,
    }
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(split_data, indent=1), encoding="utf-8")
    return split_data


def _is_valid_jpeg(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        with Image.open(path) as img:
            img.verify()
        return True
    except OSError:
        return False


def _download_one(record: dict, out_dir: Path, retries: int = 3) -> tuple[str, str]:
    target = out_dir / record["path"]
    if _is_valid_jpeg(target):
        return record["path"], "cached"
    tmp = out_dir / f".{record['path']}.tmp"
    url = record["coco_url"]
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=30) as resp:
                data = resp.read()
            tmp.write_bytes(data)
            with Image.open(tmp) as img:
                img.verify()
            os.replace(tmp, target)
            return record["path"], "downloaded"
        except (OSError, urllib.error.URLError, ValueError) as err:
            last_err = err
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            time.sleep(0.5 * (attempt + 1))
    raise RuntimeError(f"Failed to download {url}: {last_err}")


def download_split_images(
    split_path: Path = DEFAULT_SPLIT_PATH,
    out_dir: Path = DEFAULT_TRAIN_SUBSET_DIR,
    workers: int = 24,
) -> dict[str, int]:
    """Download all ``cnn_train`` and ``cnn_val`` JPEGs needed for CNN training."""
    split = json.loads(Path(split_path).read_text(encoding="utf-8"))
    records = split["cnn_train"] + split["cnn_val"]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    counts = {"cached": 0, "downloaded": 0}
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_download_one, rec, out_dir) for rec in records]
        for idx, fut in enumerate(concurrent.futures.as_completed(futures), start=1):
            _, status = fut.result()
            counts[status] += 1
            if idx % 500 == 0 or idx == len(records):
                elapsed = time.perf_counter() - t0
                print(
                    f"  {idx}/{len(records)} images ready "
                    f"(downloaded={counts['downloaded']}, cached={counts['cached']}, {elapsed:.1f}s)",
                    flush=True,
                )
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p_build = sub.add_parser("build", help="Generate coco_15class_split.json from COCO annotations.")
    p_build.add_argument("--max-per-class", type=int, default=600)
    p_build.add_argument("--val-ratio", type=float, default=0.15)
    p_build.add_argument("--seed", type=int, default=42)
    p_build.add_argument("--out", type=Path, default=DEFAULT_SPLIT_PATH)

    p_dl = sub.add_parser("download", help="Download train2017 subset images referenced in split JSON.")
    p_dl.add_argument("--split-file", type=Path, default=DEFAULT_SPLIT_PATH)
    p_dl.add_argument("--out-dir", type=Path, default=DEFAULT_TRAIN_SUBSET_DIR)
    p_dl.add_argument("--workers", type=int, default=24)

    args = parser.parse_args()
    if args.command == "build":
        split = build_trainval_test_split(
            max_per_class=args.max_per_class,
            val_ratio=args.val_ratio,
            seed=args.seed,
            out_path=args.out,
        )
        print(f"Saved split -> {args.out}")
        print(f"Counts: {split['counts']}")
        for cls, stats in split["per_class"].items():
            print(f"  {cls:12s}: avail={stats['train2017_available']:5d}  train={stats['train']:3d}  val={stats['val']:3d}  test={stats['test']:3d}")
    elif args.command == "download":
        counts = download_split_images(args.split_file, args.out_dir, workers=args.workers)
        print(f"Ready in {args.out_dir}: {counts}")


if __name__ == "__main__":
    sys.exit(main())
