"""ResNet-50 transfer-learning classifier (Frozen Backbone vs. Fine-Tuning).

Trains single-label 15-class COCO classifiers using Cross-Entropy Loss on the
balanced ``train2017`` split produced by ``src/splits.py``, evaluates strictly on
unseen ``val2017`` test images, indexes predicted class probabilities over all
5,000 ``val2017`` images, and provides fast query-to-class search.

Usage::

    python src/cnn_classifier.py train-all --epochs 12 --batch-size 64
    python src/cnn_classifier.py index --mode finetuned --images data/images/coco_val2017
    python src/cnn_classifier.py search --mode finetuned --query "a person riding a bicycle"
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import random
import re
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Literal, Sequence

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageEnhance
from torch.utils.data import DataLoader, Dataset
from transformers import ResNetConfig, ResNetModel

from clip_model import CACHE_DIR, ROOT, load_rgb_image, select_device
from index_storage import index_files, save_snapshot
from indexer import DEFAULT_INDICES_ROOT, find_images, portable_root, resolve_root
from splits import (
    CNN_CLASSES,
    DEFAULT_SPLIT_PATH,
    DEFAULT_TRAIN_SUBSET_DIR,
)

CNN_MODEL_ID = "microsoft/resnet-50"
CNN_MODEL_REVISION = "34c2154c194f829b11125337b98c8f5f9965ff19"
CNN_INDEX_FORMAT_VERSION = 1
CNN_PROBS_FILE = "class_probs.npy"
CNN_LOGITS_FILE = "class_logits.npy"
CNN_METADATA_FILE = "metadata.json"
DEFAULT_CNN_MODELS_DIR = ROOT / "data" / "models"
DEFAULT_VAL_IMAGE_DIR = ROOT / "data" / "images" / "coco_val2017"
DEFAULT_CNN_RESULTS_PATH = ROOT / "docs" / "evaluation" / "cnn_training_results.json"

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]

# Curated word/synonym mapping so natural-language queries map cleanly to the 15 CNN classes.
CLASS_SYNONYMS: dict[str, tuple[str, ...]] = {
    "airplane": ("airplane", "airplanes", "aeroplane", "plane", "planes", "jet", "aircraft", "airliner", "flugzeug"),
    "bicycle": ("bicycle", "bicycles", "bike", "bikes", "cyclist", "cyclists", "cycling", "biking", "fahrrad", "radfahrer"),
    "bus": ("bus", "buses", "busses", "coach", "shuttle", "omnibus"),
    "car": ("car", "cars", "automobile", "sedan", "suv", "taxi", "cab", "auto", "autos", "pkw"),
    "cat": ("cat", "cats", "kitten", "kittens", "kitty", "feline", "katze", "katzen"),
    "clock": ("clock", "clocks", "watch", "watches", "timepiece", "uhr", "uhren"),
    "dog": ("dog", "dogs", "puppy", "puppies", "hound", "canine", "hund", "hunde"),
    "elephant": ("elephant", "elephants", "elefant", "elefanten"),
    "giraffe": ("giraffe", "giraffes", "giraffen"),
    "horse": ("horse", "horses", "pony", "ponies", "mare", "stallion", "equestrian", "pferd", "pferde"),
    "motorcycle": ("motorcycle", "motorcycles", "motorbike", "motorbikes", "scooter", "moped", "motorrad"),
    "pizza": ("pizza", "pizzas", "pepperoni"),
    "skis": ("skis", "ski", "skiing", "skier", "skiers", "skifahren"),
    "surfboard": ("surfboard", "surfboards", "surf", "surfing", "surfer", "surfers", "wellenreiten"),
    "train": ("train", "trains", "locomotive", "railway", "subway", "tram", "zug", "zuege", "bahn"),
}


def cnn_index_dir_for(mode: Literal["frozen", "finetuned"]) -> Path:
    """Return the index directory for a CNN transfer mode."""
    if mode not in ("frozen", "finetuned"):
        raise ValueError(f"Unknown CNN mode: {mode!r}")
    return DEFAULT_INDICES_ROOT / f"cnn-{mode}"


def cnn_checkpoint_path_for(mode: Literal["frozen", "finetuned"], models_dir: Path = DEFAULT_CNN_MODELS_DIR) -> Path:
    """Return checkpoint file path for ``mode``."""
    if mode not in ("frozen", "finetuned"):
        raise ValueError(f"Unknown CNN mode: {mode!r}")
    return Path(models_dir) / f"cnn_resnet50_{mode}.pt"


class ResNetTransferClassifier(nn.Module):
    """Pretrained ResNet-50 backbone with a 15-class linear classification head."""

    def __init__(
        self,
        num_classes: int = len(CNN_CLASSES),
        dropout: float = 0.2,
        backbone: ResNetModel | None = None,
        cache_dir: Path = CACHE_DIR,
    ):
        super().__init__()
        if backbone is None:
            backbone = ResNetModel.from_pretrained(
                CNN_MODEL_ID, revision=CNN_MODEL_REVISION, cache_dir=cache_dir
            )
        self.backbone = backbone
        hidden_dim = int(self.backbone.config.hidden_sizes[-1])
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )
        self.transfer_mode: str = "finetuned"

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        outputs = self.backbone(pixel_values=pixel_values)
        return self.classifier(outputs.pooler_output)


def configure_transfer_mode(
    model: ResNetTransferClassifier,
    mode: Literal["frozen", "finetuned"],
) -> dict[str, float | int]:
    """Freeze or partially unfreeze the ResNet backbone for transfer learning.

    * ``frozen``: freezes the entire ResNet backbone (linear probing of the head).
    * ``finetuned``: keeps the stem and early stages (0, 1) frozen and unfreezes
      the upper semantic residual stages (2, 3+) together with the classifier head.
    """
    if mode not in ("frozen", "finetuned"):
        raise ValueError(f"mode must be 'frozen' or 'finetuned', got {mode!r}")

    for param in model.backbone.parameters():
        param.requires_grad = False
    for param in model.classifier.parameters():
        param.requires_grad = True

    if mode == "finetuned":
        stages = getattr(getattr(model.backbone, "encoder", None), "stages", None)
        if stages is not None:
            unfreeze_from = 2 if len(stages) >= 4 else max(0, len(stages) - 1)
            for stage in stages[unfreeze_from:]:
                for param in stage.parameters():
                    param.requires_grad = True
        else:
            for param in model.backbone.parameters():
                param.requires_grad = True

    model.transfer_mode = mode
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "total_params": total,
        "trainable_params": trainable,
        "frozen_params": total - trainable,
        "trainable_pct": round(100.0 * trainable / max(total, 1), 2),
    }


def preprocess_pil_image(
    image: Image.Image,
    train: bool = False,
    rng: random.Random | None = None,
    size: int = 224,
) -> torch.Tensor:
    """Convert an RGB PIL image into an ImageNet-normalized ``(3, 224, 224)`` tensor."""
    if image.mode != "RGB":
        image = image.convert("RGB")
    if train:
        r = rng or random
        if r.random() < 0.5:
            image = image.transpose(Image.FLIP_LEFT_RIGHT)
        w, h = image.size
        scale = r.uniform(0.75, 1.0)
        aspect = r.uniform(0.85, 1.18)
        crop_area = w * h * scale
        cw = max(16, min(w, int(round((crop_area * aspect) ** 0.5))))
        ch = max(16, min(h, int(round((crop_area / aspect) ** 0.5))))
        left = r.randint(0, max(0, w - cw))
        top = r.randint(0, max(0, h - ch))
        image = image.crop((left, top, left + cw, top + ch)).resize((size, size), Image.Resampling.BILINEAR)
        if r.random() < 0.7:
            image = ImageEnhance.Brightness(image).enhance(r.uniform(0.85, 1.15))
            image = ImageEnhance.Contrast(image).enhance(r.uniform(0.85, 1.15))
    else:
        w, h = image.size
        shorter = 256
        if w <= h:
            new_w, new_h = shorter, max(size, int(round(h * shorter / w)))
        else:
            new_h, new_w = shorter, max(size, int(round(w * shorter / h)))
        image = image.resize((new_w, new_h), Image.Resampling.BILINEAR)
        left = (new_w - size) // 2
        top = (new_h - size) // 2
        image = image.crop((left, top, left + size, top + size))

    arr = np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(arr.astype(np.float32))


class CocoSingleLabelDataset(Dataset):
    """Dataset of COCO images with single integer labels."""

    def __init__(self, image_dir: Path, records: Sequence[dict], train: bool = False, seed: int = 42):
        self.image_dir = Path(image_dir)
        self.records = list(records)
        self.train = train
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        rec = self.records[idx]
        image = load_rgb_image(self.image_dir / rec["path"])
        tensor = preprocess_pil_image(image, train=self.train, rng=self.rng)
        return tensor, int(rec["label_id"])


def compute_classification_metrics(
    logits: np.ndarray,
    targets: np.ndarray,
    class_names: Sequence[str] = CNN_CLASSES,
) -> dict:
    """Compute Cross-Entropy loss, Top-1/Top-3 accuracy, Macro-F1 and confusion matrix."""
    if logits.shape[0] != targets.shape[0] or logits.shape[1] != len(class_names):
        raise ValueError(f"Shape mismatch: logits {logits.shape}, targets {targets.shape}, classes {len(class_names)}")
    logits_t = torch.from_numpy(logits.astype(np.float32, copy=False))
    targets_t = torch.from_numpy(targets.astype(np.int64, copy=False))
    loss = float(nn.functional.cross_entropy(logits_t, targets_t).item())

    preds = logits.argmax(axis=1)
    top1_acc = float((preds == targets).mean())
    top3 = np.argsort(-logits, axis=1)[:, : min(3, logits.shape[1])]
    top3_acc = float(np.any(top3 == targets[:, None], axis=1).mean())

    n_cls = len(class_names)
    cm = np.zeros((n_cls, n_cls), dtype=np.int64)
    for t, p in zip(targets.tolist(), preds.tolist()):
        cm[t, p] += 1

    per_class = []
    f1_scores = []
    for i, name in enumerate(class_names):
        tp = int(cm[i, i])
        fp = int(cm[:, i].sum() - tp)
        fn = int(cm[i, :].sum() - tp)
        support = int(cm[i, :].sum())
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        if support > 0:
            f1_scores.append(f1)
        per_class.append(
            {
                "class": name,
                "support": support,
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1": round(f1, 4),
            }
        )

    return {
        "loss": round(loss, 5),
        "top1_acc": round(top1_acc, 5),
        "top3_acc": round(top3_acc, 5),
        "macro_f1": round(float(np.mean(f1_scores)) if f1_scores else 0.0, 5),
        "n_samples": int(len(targets)),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def _evaluate_loader(
    model: ResNetTransferClassifier,
    loader: DataLoader,
    device: str,
    class_names: Sequence[str],
) -> dict:
    model.eval()
    all_logits: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []
    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device, non_blocking=(device == "cuda"))
            with torch.amp.autocast("cuda", enabled=(device == "cuda")):
                logits = model(images)
            all_logits.append(logits.float().cpu().numpy())
            all_targets.append(labels.numpy())
    return compute_classification_metrics(
        np.concatenate(all_logits, axis=0),
        np.concatenate(all_targets, axis=0),
        class_names=class_names,
    )


def train_cnn_variant(
    mode: Literal["frozen", "finetuned"],
    split_path: Path = DEFAULT_SPLIT_PATH,
    train_image_dir: Path = DEFAULT_TRAIN_SUBSET_DIR,
    val_image_dir: Path = DEFAULT_VAL_IMAGE_DIR,
    models_dir: Path = DEFAULT_CNN_MODELS_DIR,
    epochs: int = 12,
    batch_size: int = 32,
    lr_head: float = 1e-3,
    lr_backbone: float = 1e-4,
    weight_decay: float = 1e-2,
    grad_clip: float = 1.0,
    patience: int = 3,
    seed: int = 42,
    device: str | None = None,
    num_workers: int | None = None,
    backbone: ResNetModel | None = None,
    log: Callable[[str], None] = print,
) -> dict:
    """Train one ResNet-50 transfer variant and evaluate on ``cnn_test``."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = select_device(device)
    if num_workers is None:
        num_workers = 0 if platform.system() == "Windows" else 2

    split = json.loads(Path(split_path).read_text(encoding="utf-8"))
    classes = list(split["cnn_classes"])

    train_ds = CocoSingleLabelDataset(train_image_dir, split["cnn_train"], train=True, seed=seed)
    val_ds = CocoSingleLabelDataset(train_image_dir, split["cnn_val"], train=False, seed=seed)
    test_ds = CocoSingleLabelDataset(val_image_dir, split["cnn_test"], train=False, seed=seed)

    pin = device == "cuda"
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin)

    model = ResNetTransferClassifier(num_classes=len(classes), backbone=backbone).to(device)
    param_stats = configure_transfer_mode(model, mode)

    if mode == "frozen":
        optimizer = torch.optim.AdamW(model.classifier.parameters(), lr=lr_head, weight_decay=weight_decay)
    else:
        backbone_params = [p for p in model.backbone.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(
            [
                {"params": backbone_params, "lr": lr_backbone},
                {"params": model.classifier.parameters(), "lr": lr_head},
            ],
            weight_decay=weight_decay,
        )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

    log(
        f"Training ResNet-50 ({mode}) on {device} | train={len(train_ds)}, val={len(val_ds)}, "
        f"test={len(test_ds)} | trainable={param_stats['trainable_params']:,}/{param_stats['total_params']:,} "
        f"({param_stats['trainable_pct']}%)"
    )

    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = cnn_checkpoint_path_for(mode, models_dir)

    history: list[dict] = []
    best_val_loss = float("inf")
    best_epoch = 0
    epochs_without_improve = 0
    stopped_early = False
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    total_train_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        if mode == "frozen":
            # Preserve pretrained ImageNet BatchNorm statistics while linear-probing the head.
            model.backbone.eval()

        running_loss = 0.0
        running_correct = 0
        seen = 0
        for images, labels in train_loader:
            images = images.to(device, non_blocking=pin)
            labels = labels.to(device, non_blocking=pin)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device == "cuda")):
                logits = model(images)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, grad_clip)
            scaler.step(optimizer)
            scaler.update()

            b = labels.shape[0]
            running_loss += float(loss.item()) * b
            running_correct += int((logits.argmax(dim=1) == labels).sum().item())
            seen += b

        scheduler.step()
        train_loss = running_loss / max(seen, 1)
        train_acc = running_correct / max(seen, 1)

        val_metrics = _evaluate_loader(model, val_loader, device, classes)
        ep_s = time.perf_counter() - ep_t0
        row = {
            "epoch": epoch,
            "train_loss": round(train_loss, 5),
            "train_acc": round(train_acc, 5),
            "val_loss": val_metrics["loss"],
            "val_acc": val_metrics["top1_acc"],
            "epoch_s": round(ep_s, 2),
        }
        history.append(row)
        log(
            f"  [{mode}] Epoch {epoch:2d}/{epochs} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.3f} | "
            f"val_loss={val_metrics['loss']:.4f} val_acc={val_metrics['top1_acc']:.3f} ({ep_s:.1f}s)"
        )

        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            best_epoch = epoch
            epochs_without_improve = 0
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "mode": mode,
                    "classes": classes,
                    "model_id": CNN_MODEL_ID,
                    "revision": CNN_MODEL_REVISION,
                    "best_epoch": best_epoch,
                    "best_val_loss": best_val_loss,
                    "param_stats": param_stats,
                },
                ckpt_path,
            )
        else:
            epochs_without_improve += 1
            if patience > 0 and epochs_without_improve >= patience:
                stopped_early = True
                log(f"  [{mode}] Early stopping at epoch {epoch} (no val_loss improvement for {patience} epochs).")
                break

    total_train_s = time.perf_counter() - total_train_start

    best_ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(best_ckpt["state_dict"])
    test_metrics = _evaluate_loader(model, test_loader, device, classes)
    log(
        f"  [{mode}] Best epoch {best_epoch} (val_loss={best_val_loss:.4f}) -> "
        f"UNSEEN TEST: loss={test_metrics['loss']:.4f}, top1={test_metrics['top1_acc']:.3f}, "
        f"top3={test_metrics['top3_acc']:.3f}, macro_f1={test_metrics['macro_f1']:.3f}"
    )

    return {
        "mode": mode,
        "display_name": f"ResNet-50 ({'Frozen' if mode == 'frozen' else 'Fine-Tuned'})",
        "model_id": CNN_MODEL_ID,
        "revision": CNN_MODEL_REVISION,
        "checkpoint": str(ckpt_path),
        "device": device,
        "seed": seed,
        "epochs": epochs,
        "epochs_ran": len(history),
        "stopped_early": stopped_early,
        "patience": patience,
        "grad_clip": grad_clip,
        "batch_size": batch_size,
        "lr_head": lr_head,
        "lr_backbone": None if mode == "frozen" else lr_backbone,
        "param_stats": param_stats,
        "train_time_s": round(total_train_s, 2),
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "history": history,
        "test": test_metrics,
    }


def build_cnn_index(
    mode: Literal["frozen", "finetuned"],
    checkpoint_path: Path | None = None,
    image_dir: Path = DEFAULT_VAL_IMAGE_DIR,
    output_dir: Path | None = None,
    batch_size: int = 64,
    device: str | None = None,
    log: Callable[[str], None] = print,
) -> dict:
    """Run inference over ``image_dir`` and publish CNN probabilities atomically."""
    device = select_device(device)
    checkpoint_path = Path(checkpoint_path) if checkpoint_path else cnn_checkpoint_path_for(mode)
    output_dir = Path(output_dir) if output_dir else cnn_index_dir_for(mode)

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    classes = list(ckpt["classes"])
    model = ResNetTransferClassifier(num_classes=len(classes)).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    image_dir = Path(image_dir)
    relative_paths = find_images(image_dir, recursive=True)
    if not relative_paths:
        raise ValueError(f"No images found in {image_dir}")

    probs_chunks: list[np.ndarray] = []
    logits_chunks: list[np.ndarray] = []
    images_meta: list[dict] = []
    t0 = time.perf_counter()

    for start in range(0, len(relative_paths), batch_size):
        batch_paths = relative_paths[start:start + batch_size]
        tensors = []
        batch_meta = []
        for rel in batch_paths:
            img = load_rgb_image(image_dir / rel)
            tensors.append(preprocess_pil_image(img, train=False))
            batch_meta.append({"path": rel.as_posix(), "width": img.width, "height": img.height})
        batch_tensor = torch.stack(tensors).to(device)
        with torch.inference_mode():
            with torch.amp.autocast("cuda", enabled=(device == "cuda")):
                logits = model(batch_tensor)
            logits_f32 = logits.float()
            probs_f32 = torch.softmax(logits_f32, dim=-1)
        logits_chunks.append(logits_f32.cpu().numpy().astype(np.float32))
        probs_chunks.append(probs_f32.cpu().numpy().astype(np.float32))
        images_meta.extend(batch_meta)

    total_s = time.perf_counter() - t0
    logits_mat = np.concatenate(logits_chunks, axis=0)
    probs_mat = np.concatenate(probs_chunks, axis=0)
    for row, entry in enumerate(images_meta):
        entry["row"] = row

    metadata = {
        "format_version": CNN_INDEX_FORMAT_VERSION,
        "mode": mode,
        "display_name": f"CNN ResNet-50 ({'Frozen' if mode == 'frozen' else 'Fine-Tuned'})",
        "model_id": ckpt["model_id"],
        "model_revision": ckpt["revision"],
        "classes": classes,
        "num_classes": len(classes),
        "image_root": portable_root(image_dir),
        "count": len(images_meta),
        "best_epoch": ckpt.get("best_epoch"),
        "best_val_loss": ckpt.get("best_val_loss"),
        "param_stats": ckpt.get("param_stats"),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "build": {
            "device": device,
            "batch_size": batch_size,
            "total_s": round(total_s, 3),
            "images_per_s": round(len(images_meta) / max(total_s, 1e-6), 3),
            "torch": torch.__version__,
            "python": platform.python_version(),
        },
        "images": images_meta,
    }
    save_snapshot(
        output_dir,
        probs_mat,
        metadata,
        CNN_PROBS_FILE,
        CNN_METADATA_FILE,
        extra_matrices={CNN_LOGITS_FILE: logits_mat},
    )
    log(
        f"Indexed CNN ({mode}) over {len(images_meta)} images in {total_s:.1f}s "
        f"({metadata['build']['images_per_s']:.1f} img/s) -> {output_dir}"
    )
    return metadata


def load_cnn_index(index_dir: Path) -> tuple[np.ndarray, np.ndarray | None, dict]:
    """Load precomputed CNN class probabilities, optional logits, and metadata."""
    index_dir = Path(index_dir)
    probs_path, meta_path = index_files(index_dir, CNN_PROBS_FILE, CNN_METADATA_FILE)
    if not probs_path.exists() or not meta_path.exists():
        raise FileNotFoundError(f"No CNN index found in {index_dir}")
    probs = np.load(probs_path, allow_pickle=False)
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    logits_path = probs_path.parent / CNN_LOGITS_FILE
    logits = np.load(logits_path, allow_pickle=False) if logits_path.exists() else None
    if probs.shape != (metadata["count"], metadata["num_classes"]):
        raise ValueError(f"CNN probability matrix shape {probs.shape} mismatch.")
    return probs, logits, metadata


def match_query_to_classes(query: str, classes: Sequence[str] = CNN_CLASSES) -> list[str]:
    """Map a free-text query to matching trained CNN classes via word-boundary regex."""
    text = query.lower().strip()
    if not text:
        return []
    matched: list[str] = []
    for cls in classes:
        terms = set(CLASS_SYNONYMS.get(cls, (cls,))) | {cls}
        for term in terms:
            if re.search(rf"\b{re.escape(term)}\b", text):
                matched.append(cls)
                break
    return matched


@dataclass
class CnnSearchResult:
    """One ranked hit from the closed-set ResNet-50 classifier."""

    rank: int
    row: int
    path: str
    absolute_path: str
    score: float  # predicted Softmax probability in [0, 1] for matched class(es)
    top_pred_class: str
    top_pred_prob: float


@dataclass
class CnnSearchResponse:
    """Full response returned by :class:`CnnSearchEngine`."""

    matched_classes: list[str]
    results: list[CnnSearchResult]
    latency_ms: float
    unsupported_reason: str | None = None


class CnnSearchEngine:
    """Fast lookup engine over precomputed ResNet-50 class probabilities."""

    def __init__(self, index_dir: Path):
        self.index_dir = Path(index_dir)
        self.probs, self.logits, self.metadata = load_cnn_index(self.index_dir)
        self.classes: list[str] = list(self.metadata["classes"])
        self.image_root = resolve_root(self.metadata["image_root"])
        self.mode: str = self.metadata["mode"]
        self.display_name: str = self.metadata["display_name"]

    @property
    def size(self) -> int:
        return self.probs.shape[0]

    def search(self, query: str, top_k: int = 5) -> CnnSearchResponse:
        """Rank indexed images by predicted Softmax probability for matched COCO classes."""
        q = query.strip()
        if not q:
            raise ValueError("The query must not be empty.")
        t0 = time.perf_counter()
        matched = match_query_to_classes(q, self.classes)
        if not matched:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return CnnSearchResponse(
                matched_classes=[],
                results=[],
                latency_ms=latency_ms,
                unsupported_reason=(
                    f"Closed-Set-Limit: Die Anfrage passt zu keiner der 15 trainierten CNN-Klassen "
                    f"({', '.join(self.classes)}). Im Gegensatz zu CLIP kennt das CNN nur diese festen Klassen."
                ),
            )

        col_indices = [self.classes.index(c) for c in matched]
        # Sum of mutually exclusive Softmax probabilities P(c1 or c2 | x).
        scores = self.probs[:, col_indices].sum(axis=1)
        top_k = min(top_k, self.size)
        order = np.argsort(-scores, kind="stable")[:top_k]
        top_pred_ids = self.probs[order].argmax(axis=1)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        results: list[CnnSearchResult] = []
        for rank, (row, pred_id) in enumerate(zip(order.tolist(), top_pred_ids.tolist()), start=1):
            entry = self.metadata["images"][row]
            results.append(
                CnnSearchResult(
                    rank=rank,
                    row=row,
                    path=entry["path"],
                    absolute_path=str(self.image_root / entry["path"]),
                    score=float(scores[row]),
                    top_pred_class=self.classes[pred_id],
                    top_pred_prob=float(self.probs[row, pred_id]),
                )
            )
        return CnnSearchResponse(matched_classes=matched, results=results, latency_ms=latency_ms)


def train_all_variants(
    split_path: Path = DEFAULT_SPLIT_PATH,
    train_image_dir: Path = DEFAULT_TRAIN_SUBSET_DIR,
    val_image_dir: Path = DEFAULT_VAL_IMAGE_DIR,
    models_dir: Path = DEFAULT_CNN_MODELS_DIR,
    results_out: Path = DEFAULT_CNN_RESULTS_PATH,
    epochs: int = 12,
    batch_size: int = 32,
    patience: int = 3,
    grad_clip: float = 1.0,
    device: str | None = None,
    build_indices: bool = True,
) -> dict:
    """Train both Frozen and Fine-Tuned ResNet-50 models, evaluate & optionally index val2017."""
    log = lambda msg: print(msg, flush=True)
    frozen_res = train_cnn_variant(
        mode="frozen",
        split_path=split_path,
        train_image_dir=train_image_dir,
        val_image_dir=val_image_dir,
        models_dir=models_dir,
        epochs=epochs,
        batch_size=batch_size,
        grad_clip=grad_clip,
        patience=patience,
        device=device,
        log=log,
    )
    finetuned_res = train_cnn_variant(
        mode="finetuned",
        split_path=split_path,
        train_image_dir=train_image_dir,
        val_image_dir=val_image_dir,
        models_dir=models_dir,
        epochs=epochs,
        batch_size=batch_size,
        grad_clip=grad_clip,
        patience=patience,
        device=device,
        log=log,
    )

    if build_indices:
        build_cnn_index("frozen", image_dir=val_image_dir, batch_size=batch_size, device=device)
        build_cnn_index("finetuned", image_dir=val_image_dir, batch_size=batch_size, device=device)

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "backbone": CNN_MODEL_ID,
        "revision": CNN_MODEL_REVISION,
        "classes": CNN_CLASSES,
        "variants": {"frozen": frozen_res, "finetuned": finetuned_res},
    }
    results_out = Path(results_out)
    results_out.parent.mkdir(parents=True, exist_ok=True)
    results_out.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(f"Saved CNN training results -> {results_out}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p_all = sub.add_parser("train-all", help="Train both frozen and fine-tuned ResNet-50 and build indices.")
    p_all.add_argument("--split-file", type=Path, default=DEFAULT_SPLIT_PATH)
    p_all.add_argument("--train-images", type=Path, default=DEFAULT_TRAIN_SUBSET_DIR)
    p_all.add_argument("--val-images", type=Path, default=DEFAULT_VAL_IMAGE_DIR)
    p_all.add_argument("--models-dir", type=Path, default=DEFAULT_CNN_MODELS_DIR)
    p_all.add_argument("--out", type=Path, default=DEFAULT_CNN_RESULTS_PATH)
    p_all.add_argument("--epochs", type=int, default=12)
    p_all.add_argument("--batch-size", type=int, default=32)
    p_all.add_argument("--patience", type=int, default=3)
    p_all.add_argument("--grad-clip", type=float, default=1.0)
    p_all.add_argument("--device", choices=["cpu", "cuda"], default=None)
    p_all.add_argument("--skip-index", action="store_true")

    p_train = sub.add_parser("train", help="Train a single CNN mode (frozen or finetuned).")
    p_train.add_argument("--mode", choices=["frozen", "finetuned"], required=True)
    p_train.add_argument("--split-file", type=Path, default=DEFAULT_SPLIT_PATH)
    p_train.add_argument("--train-images", type=Path, default=DEFAULT_TRAIN_SUBSET_DIR)
    p_train.add_argument("--val-images", type=Path, default=DEFAULT_VAL_IMAGE_DIR)
    p_train.add_argument("--models-dir", type=Path, default=DEFAULT_CNN_MODELS_DIR)
    p_train.add_argument("--epochs", type=int, default=12)
    p_train.add_argument("--batch-size", type=int, default=32)
    p_train.add_argument("--patience", type=int, default=3)
    p_train.add_argument("--grad-clip", type=float, default=1.0)
    p_train.add_argument("--device", choices=["cpu", "cuda"], default=None)

    p_idx = sub.add_parser("index", help="Index val2017 probabilities with a trained CNN checkpoint.")
    p_idx.add_argument("--mode", choices=["frozen", "finetuned"], required=True)
    p_idx.add_argument("--checkpoint", type=Path, default=None)
    p_idx.add_argument("--images", type=Path, default=DEFAULT_VAL_IMAGE_DIR)
    p_idx.add_argument("--output", type=Path, default=None)
    p_idx.add_argument("--batch-size", type=int, default=64)
    p_idx.add_argument("--device", choices=["cpu", "cuda"], default=None)

    p_search = sub.add_parser("search", help="Search the precomputed CNN index.")
    p_search.add_argument("--mode", choices=["frozen", "finetuned"], default="finetuned")
    p_search.add_argument("--index-dir", type=Path, default=None)
    p_search.add_argument("--query", required=True)
    p_search.add_argument("--top-k", type=int, default=5)

    args = parser.parse_args()
    if args.command == "train-all":
        train_all_variants(
            split_path=args.split_file,
            train_image_dir=args.train_images,
            val_image_dir=args.val_images,
            models_dir=args.models_dir,
            results_out=args.out,
            epochs=args.epochs,
            batch_size=args.batch_size,
            patience=args.patience,
            grad_clip=args.grad_clip,
            device=args.device,
            build_indices=not args.skip_index,
        )
    elif args.command == "train":
        res = train_cnn_variant(
            mode=args.mode,
            split_path=args.split_file,
            train_image_dir=args.train_images,
            val_image_dir=args.val_images,
            models_dir=args.models_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            grad_clip=args.grad_clip,
            patience=args.patience,
            device=args.device,
        )
        print(json.dumps(res["test"], indent=2))
    elif args.command == "index":
        build_cnn_index(
            mode=args.mode,
            checkpoint_path=args.checkpoint,
            image_dir=args.images,
            output_dir=args.output,
            batch_size=args.batch_size,
            device=args.device,
        )
    elif args.command == "search":
        engine = CnnSearchEngine(args.index_dir or cnn_index_dir_for(args.mode))
        resp = engine.search(args.query, top_k=args.top_k)
        print(f"Model: {engine.display_name} | Matched classes: {resp.matched_classes} | {resp.latency_ms:.2f} ms")
        if resp.unsupported_reason:
            print(resp.unsupported_reason)
        for r in resp.results:
            print(f"{r.rank:>3}. {r.path}  P(match)={r.score:.4f}  top1={r.top_pred_class} ({r.top_pred_prob:.3f})")


if __name__ == "__main__":
    sys.exit(main())
