"""Resumable full local orchestrator for all 4 CLIP sizes, ResNet-50 CNNs & evaluation.

Runs end-to-end from a fresh clone in 5 resumable stages:
0. Download & extract COCO ``val2017`` (5,000 test images) and official 2017
   annotations if not already present.
1. Ensure ``coco_15class_split.json`` exists and download the 9,000 balanced
   ``train2017`` images needed for CNN training.
2. Index all 5,000 unseen ``val2017`` images with all 4 CLIP variants
   (reusing an existing valid ``data/embeddings`` index for ``clip-b32`` if present).
3. Train ResNet-50 (Frozen Backbone vs. Fine-Tuning) with AdamW, CosineAnnealingLR,
   gradient clipping and early stopping, then index all 5,000 ``val2017`` images.
4. Run ``src/compare_models.py`` to compute unified test losses, retrieval metrics,
   and all 5 comparison charts.

Usage::

    python src/run_full_local.py
    python src/run_full_local.py --force
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from clip_model import CLIP_MODELS, ROOT, load_clip, select_device
from cnn_classifier import (
    DEFAULT_CNN_MODELS_DIR,
    DEFAULT_CNN_RESULTS_PATH,
    DEFAULT_VAL_IMAGE_DIR,
    build_cnn_index,
    cnn_checkpoint_path_for,
    cnn_index_dir_for,
    load_cnn_index,
    train_all_variants,
)
from compare_models import DEFAULT_OUT_DIR, run_comparison
from indexer import (
    DEFAULT_INDEX_DIR,
    build_index,
    default_index_dir_for,
    load_index,
    save_index,
)
from prepare_coco import (
    ANNOTATION_DIR,
    ANNOTATION_MEMBERS,
    IMAGE_DIR as COCO_VAL_DIR,
    ensure_archive,
    extract_annotations,
    extract_images,
)
from splits import (
    DEFAULT_SPLIT_PATH,
    DEFAULT_TRAIN_SUBSET_DIR,
    build_trainval_test_split,
    download_split_images,
)


def _ensure_coco_val_and_annotations(
    image_dir: Path = COCO_VAL_DIR,
    annotation_dir: Path = ANNOTATION_DIR,
    log=print,
) -> None:
    """Download and extract COCO val2017 images and 2017 annotations if missing."""
    has_val_images = image_dir.is_dir() and sum(1 for _ in image_dir.glob("*.jpg")) >= 5000
    if has_val_images:
        log(f"[skip] COCO val2017 images already present in {image_dir}")
    else:
        log("[stage 0/4] Preparing COCO val2017 images ...")
        extract_images(ensure_archive("val2017.zip", skip_download=False))

    required_anns = [annotation_dir / Path(m).name for m in ANNOTATION_MEMBERS]
    if all(p.is_file() for p in required_anns):
        log(f"[skip] COCO 2017 annotations already present in {annotation_dir}")
    else:
        log("[stage 0/4] Preparing COCO 2017 annotations ...")
        extract_annotations(ensure_archive("annotations_trainval2017.zip", skip_download=False))


def _clip_index_ready(model_key: str) -> bool:
    idx_dir = default_index_dir_for(model_key)
    try:
        load_index(idx_dir, model_key=model_key)
        return True
    except Exception:
        return False


def _try_reuse_legacy_b32(log=print) -> bool:
    """Copy a complete 5,000-image ``data/embeddings`` clip-b32 index into ``data/indices/clip-b32``."""
    try:
        emb, meta = load_index(DEFAULT_INDEX_DIR, model_key="clip-b32")
    except Exception:
        return False
    if emb.shape[0] < 5000:
        return False
    target = default_index_dir_for("clip-b32")
    save_index(target, emb, meta)
    log(f"[skip] Reused existing {emb.shape[0]}-image clip-b32 index -> {target}")
    return True


def run_all(
    epochs: int = 12,
    patience: int = 3,
    grad_clip: float = 1.0,
    batch_size: int = 32,
    device: str | None = None,
    force: bool = False,
) -> dict:
    """Execute the full local multi-model pipeline end-to-end."""
    t_all = time.perf_counter()
    device = select_device(device)
    print(f"=== Full Local Pipeline | device={device} | epochs={epochs} | patience={patience} ===", flush=True)

    # 0. Ensure COCO val2017 test images and annotations are present on a fresh clone
    _ensure_coco_val_and_annotations()

    # 1. Split & train2017 subset download
    if not DEFAULT_SPLIT_PATH.is_file() or force:
        build_trainval_test_split(out_path=DEFAULT_SPLIT_PATH)
    print("[stage 1/4] Downloading 9,000 balanced COCO train2017 images ...", flush=True)
    download_split_images(DEFAULT_SPLIT_PATH, DEFAULT_TRAIN_SUBSET_DIR, workers=24)

    # 2. Index all 4 CLIP sizes on 5,000 val2017 images
    print("[stage 2/4] Indexing all 4 CLIP variants on 5,000 val2017 test images ...", flush=True)
    for key in CLIP_MODELS:
        if not force and _clip_index_ready(key):
            print(f"[skip] CLIP index ready: {key}", flush=True)
            continue
        if not force and key == "clip-b32" and _try_reuse_legacy_b32():
            continue
        bs = 64 if key in ("tinyclip-40m", "clip-b32") else (32 if key == "clip-b16" else 16)
        if device == "cuda":
            bs = 64
        bundle = load_clip(device=device, model_key=key)
        build_index(
            DEFAULT_VAL_IMAGE_DIR,
            default_index_dir_for(key),
            bundle=bundle,
            batch_size=bs,
            device=device,
            model_key=key,
        )

    # 3. Train ResNet-50 Frozen vs. Fine-Tuned + build val2017 prediction indices
    print("[stage 3/4] Training ResNet-50 (Frozen vs. Fine-Tuned) ...", flush=True)
    cnn_ready = (
        not force
        and DEFAULT_CNN_RESULTS_PATH.is_file()
        and cnn_checkpoint_path_for("frozen").is_file()
        and cnn_checkpoint_path_for("finetuned").is_file()
    )
    if cnn_ready:
        print("[skip] CNN checkpoints and training results already present.", flush=True)
        for mode in ("frozen", "finetuned"):
            try:
                load_cnn_index(cnn_index_dir_for(mode))
                print(f"[skip] CNN index ready: cnn-{mode}", flush=True)
            except Exception:
                build_cnn_index(mode, image_dir=DEFAULT_VAL_IMAGE_DIR, batch_size=batch_size, device=device)
    else:
        train_all_variants(
            split_path=DEFAULT_SPLIT_PATH,
            train_image_dir=DEFAULT_TRAIN_SUBSET_DIR,
            val_image_dir=DEFAULT_VAL_IMAGE_DIR,
            models_dir=DEFAULT_CNN_MODELS_DIR,
            results_out=DEFAULT_CNN_RESULTS_PATH,
            epochs=epochs,
            batch_size=batch_size,
            patience=patience,
            grad_clip=grad_clip,
            device=device,
            build_indices=True,
        )

    # 4. Unified evaluation, test-loss comparison & charts
    print("[stage 4/4] Running unified test-loss comparison and generating charts ...", flush=True)
    comparison = run_comparison(
        split_path=DEFAULT_SPLIT_PATH,
        cnn_results_path=DEFAULT_CNN_RESULTS_PATH,
        out_dir=DEFAULT_OUT_DIR,
        device=device,
    )
    elapsed_min = (time.perf_counter() - t_all) / 60.0
    print(f"=== Full Local Pipeline Finished in {elapsed_min:.1f} min ===", flush=True)
    return comparison


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", choices=["cpu", "cuda"], default=None)
    parser.add_argument("--force", action="store_true", help="Re-run even if artifacts already exist.")
    args = parser.parse_args()
    run_all(
        epochs=args.epochs,
        patience=args.patience,
        grad_clip=args.grad_clip,
        batch_size=args.batch_size,
        device=args.device,
        force=args.force,
    )


if __name__ == "__main__":
    sys.exit(main())
