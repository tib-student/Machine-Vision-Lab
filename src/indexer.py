"""Offline indexing: encode every image once and store the embeddings on disk.

Output (default ``data/embeddings/`` or ``data/indices/<model_key>/``):

``current.json`` points to a complete build in ``generations/<id>/`` containing:

* ``image_embeddings.npy`` - float32 matrix E of shape (N, D); row i is the
  L2-normalized CLIP embedding of image i.
* ``metadata.json`` - model key/id/revision, index parameters and the ordered
  list of image paths. ``metadata["images"][i]`` describes row i of E.

Usage::

    python src/indexer.py --images data/images/coco_val2017 --model clip-b32 --batch-size 32
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from PIL import Image

from clip_model import (
    CLIP_MODELS,
    DEFAULT_MODEL_KEY,
    EMBEDDING_DIM,
    MODEL_ID,
    MODEL_REVISION,
    ROOT,
    ClipBundle,
    check_embeddings,
    encode_images,
    get_model_spec,
    load_clip,
    load_rgb_image,
    resolve_model_key,
)
from index_storage import index_files, save_snapshot

INDEX_FORMAT_VERSION = 1
EMBEDDINGS_FILE = "image_embeddings.npy"
METADATA_FILE = "metadata.json"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
DEFAULT_INDEX_DIR = ROOT / "data" / "embeddings"
DEFAULT_INDICES_ROOT = ROOT / "data" / "indices"
# Pillow raises these for unreadable, truncated or absurdly large files.
IMAGE_ERRORS = (OSError, ValueError, SyntaxError, Image.DecompressionBombError)


def default_index_dir_for(model_key: str) -> Path:
    """Return the canonical index folder for a registered CLIP model key."""
    get_model_spec(model_key)
    return DEFAULT_INDICES_ROOT / model_key


def resolve_default_index_dir(model_key: str = DEFAULT_MODEL_KEY) -> Path:
    """Return the active default index folder for ``model_key``.

    Prefers ``data/indices/<model_key>``. For ``clip-b32`` (the default model),
    falls back to the legacy ``data/embeddings`` folder if an index exists there
    and not in ``data/indices/clip-b32``.
    """
    candidate = default_index_dir_for(model_key)
    if (candidate / "current.json").exists() or (candidate / EMBEDDINGS_FILE).exists():
        return candidate
    if model_key == DEFAULT_MODEL_KEY and (
        (DEFAULT_INDEX_DIR / "current.json").exists() or (DEFAULT_INDEX_DIR / EMBEDDINGS_FILE).exists()
    ):
        return DEFAULT_INDEX_DIR
    return candidate


class SearchIndexError(Exception):
    """Base class for problems with the stored embedding index."""


class IndexNotFoundError(SearchIndexError):
    """No index files exist in the given directory."""


class IndexIncompatibleError(SearchIndexError):
    """The index exists but cannot be used (other model, format, corrupt)."""


def find_images(image_dir: Path, recursive: bool = True) -> list[Path]:
    """Return supported image files as paths *relative* to ``image_dir``.

    The list is sorted by its POSIX string so that the order (and therefore
    the row of every embedding) is identical on Windows and Linux.
    Hidden files and folders (starting with ``.``) are ignored.
    """
    image_dir = Path(image_dir)
    if not image_dir.is_dir():
        raise FileNotFoundError(f"Image directory does not exist: {image_dir}")
    candidates = image_dir.rglob("*") if recursive else image_dir.iterdir()
    found = []
    for path in candidates:
        relative = path.relative_to(image_dir)
        if any(part.startswith(".") for part in relative.parts):
            continue
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            found.append(relative)
    return sorted(found, key=lambda p: p.as_posix())


def file_signature(path: Path) -> dict:
    """Size and modification time: cheap evidence that a file has changed."""
    stat = path.stat()
    return {"size_bytes": stat.st_size, "mtime": round(stat.st_mtime, 3)}


def dataset_fingerprint(entries: list[dict]) -> str:
    """SHA256 over path, size and mtime of all files considered for the index."""
    digest = hashlib.sha256()
    for entry in sorted(entries, key=lambda e: e["path"]):
        digest.update(f"{entry['path']}|{entry['size_bytes']}|{entry['mtime']}\n".encode())
    return digest.hexdigest()


def portable_root(image_dir: Path) -> str:
    """Store the image folder relative to the project if possible (portable)."""
    resolved = Path(image_dir).resolve()
    try:
        return resolved.relative_to(ROOT).as_posix()
    except ValueError:
        return resolved.as_posix()


def resolve_root(stored_root: str) -> Path:
    """Inverse of :func:`portable_root`."""
    path = Path(stored_root)
    return path if path.is_absolute() else ROOT / path


def build_index(
    image_dir: Path,
    output_dir: Path = DEFAULT_INDEX_DIR,
    bundle: ClipBundle | None = None,
    batch_size: int = 32,
    limit: int | None = None,
    recursive: bool = True,
    device: str | None = None,
    log: Callable[[str], None] = print,
    model_key: str = DEFAULT_MODEL_KEY,
) -> dict:
    """Encode all images in ``image_dir`` and write embeddings + metadata.

    Images that cannot be decoded are skipped and listed in
    ``metadata["skipped"]``; they never get an embedding row, so the mapping
    row -> image stays exact. Returns the written metadata dictionary.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be positive.")
    image_dir = Path(image_dir)
    relative_paths = find_images(image_dir, recursive=recursive)
    if limit is not None:
        if limit < 1:
            raise ValueError("limit must be positive.")
        relative_paths = relative_paths[:limit]
    if not relative_paths:
        raise ValueError(f"No supported images ({', '.join(sorted(IMAGE_EXTENSIONS))}) in {image_dir}")

    model_load_s = None  # only measured if the model is loaded here
    if bundle is None:
        load_start = time.perf_counter()
        bundle = load_clip(device, model_key=model_key)
        model_load_s = round(time.perf_counter() - load_start, 3)
    emb_dim = getattr(bundle, "embedding_dim", EMBEDDING_DIM)
    bundle_key = getattr(bundle, "model_key", resolve_model_key(bundle.model_id, bundle.revision) or model_key)
    log(
        f"Model: {bundle.model_id}@{bundle.revision[:7]} ({emb_dim}-d) | Device: {bundle.device} | "
        f"Images: {len(relative_paths)} | Batch size: {batch_size}"
    )

    rows: list[np.ndarray] = []
    images_meta: list[dict] = []
    skipped: list[dict] = []
    start = time.perf_counter()
    encode_s = 0.0
    for batch_start in range(0, len(relative_paths), batch_size):
        batch_paths = relative_paths[batch_start:batch_start + batch_size]
        batch_images, batch_meta = [], []
        for relative in batch_paths:
            path = image_dir / relative
            try:
                image = load_rgb_image(path)
            except IMAGE_ERRORS as error:
                skipped.append({"path": relative.as_posix(), **file_signature(path),
                                "error": f"{type(error).__name__}: {error}"})
                log(f"  skipped {relative.as_posix()}: {type(error).__name__}: {error}")
                continue
            batch_images.append(image)
            batch_meta.append({"path": relative.as_posix(), "width": image.width,
                               "height": image.height, **file_signature(path)})
        if batch_images:
            t0 = time.perf_counter()
            rows.append(encode_images(bundle, batch_images))
            encode_s += time.perf_counter() - t0
            images_meta.extend(batch_meta)
        done = batch_start + len(batch_paths)
        if done == len(relative_paths) or (batch_start // batch_size) % 10 == 0:
            rate = done / max(time.perf_counter() - start, 1e-6)
            log(f"  {done}/{len(relative_paths)} images ({rate:.1f} img/s)")
    total_s = time.perf_counter() - start

    if not images_meta:
        raise ValueError("No image could be decoded; index not written.")
    embeddings = np.concatenate(rows).astype(np.float32)
    check_embeddings(embeddings, len(images_meta), embedding_dim=emb_dim)
    for row, entry in enumerate(images_meta):
        entry["row"] = row

    metadata = {
        "format_version": INDEX_FORMAT_VERSION,
        "model_key": bundle_key,
        "model_id": bundle.model_id,
        "model_revision": bundle.revision,
        "embedding_dim": emb_dim,
        "dtype": "float32",
        "normalized": True,
        "similarity": "cosine (dot product of unit vectors)",
        "image_root": portable_root(image_dir),
        "recursive": recursive,
        "limit": limit,
        "extensions": sorted(IMAGE_EXTENSIONS),
        "count": len(images_meta),
        "dataset_fingerprint": dataset_fingerprint(images_meta + skipped),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "build": {
            "device": bundle.device,
            "batch_size": batch_size,
            "model_load_s": model_load_s,
            "total_s": round(total_s, 3),
            "encode_s": round(encode_s, 3),
            "images_per_s": round(len(images_meta) / max(total_s, 1e-6), 3),
            "torch": torch.__version__,
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "images": images_meta,
        "skipped": skipped,
    }
    save_index(output_dir, embeddings, metadata)
    log(f"Indexed {len(images_meta)} images ({len(skipped)} skipped) in {total_s:.1f} s -> {output_dir}")
    return metadata


def save_index(output_dir: Path, embeddings: np.ndarray, metadata: dict) -> None:
    """Publish embeddings and image mapping together."""
    save_snapshot(output_dir, embeddings, metadata, EMBEDDINGS_FILE, METADATA_FILE)


def load_index(
    index_dir: Path = DEFAULT_INDEX_DIR,
    model_id: str | None = MODEL_ID,
    model_revision: str | None = MODEL_REVISION,
    embedding_dim: int | None = None,
    model_key: str | None = None,
) -> tuple[np.ndarray, dict]:
    """Load and validate an index. Raises if it is missing or incompatible.

    When ``model_key="auto"``, reads ``model_key``/``model_id`` from metadata and
    validates against the matching entry in :data:`CLIP_MODELS`.
    """
    index_dir = Path(index_dir)
    try:
        npy_path, json_path = index_files(index_dir, EMBEDDINGS_FILE, METADATA_FILE)
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise IndexIncompatibleError(f"Invalid index pointer: {error}") from error
    if not npy_path.exists() or not json_path.exists():
        raise IndexNotFoundError(
            f"No index in {index_dir}. Build it with: python src/indexer.py --images <folder> --output {index_dir}"
        )
    try:
        metadata = json.loads(json_path.read_text(encoding="utf-8"))
        embeddings = np.load(npy_path, allow_pickle=False)
    except (OSError, ValueError) as error:
        raise IndexIncompatibleError(f"Index files are unreadable: {error}") from error

    if metadata.get("format_version") != INDEX_FORMAT_VERSION:
        raise IndexIncompatibleError(
            f"Index format {metadata.get('format_version')} != {INDEX_FORMAT_VERSION}; rebuild the index."
        )

    if model_key == "auto":
        detected_key = metadata.get("model_key") or resolve_model_key(
            metadata.get("model_id"), metadata.get("model_revision")
        )
        if detected_key and detected_key in CLIP_MODELS:
            spec = get_model_spec(detected_key)
            model_id, model_revision, embedding_dim = spec.model_id, spec.revision, spec.embedding_dim
        else:
            model_id = metadata.get("model_id")
            model_revision = metadata.get("model_revision")
            embedding_dim = metadata.get("embedding_dim", EMBEDDING_DIM)
    elif model_key is not None:
        spec = get_model_spec(model_key)
        model_id, model_revision, embedding_dim = spec.model_id, spec.revision, spec.embedding_dim

    if model_id is not None and metadata.get("model_id") != model_id:
        raise IndexIncompatibleError(
            f"Index was built with {metadata.get('model_id')}@{metadata.get('model_revision')}, "
            f"but the search uses {model_id}@{model_revision}. Rebuild the index."
        )
    if model_revision is not None and metadata.get("model_revision") != model_revision:
        raise IndexIncompatibleError(
            f"Index was built with {metadata.get('model_id')}@{metadata.get('model_revision')}, "
            f"but the search uses {model_id}@{model_revision}. Rebuild the index."
        )

    if embedding_dim is None:
        resolved = resolve_model_key(model_id, model_revision)
        embedding_dim = CLIP_MODELS[resolved].embedding_dim if resolved else metadata.get("embedding_dim", EMBEDDING_DIM)

    if metadata.get("embedding_dim") is not None and metadata.get("embedding_dim") != embedding_dim:
        raise IndexIncompatibleError(
            f"Metadata embedding_dim={metadata.get('embedding_dim')} != expected {embedding_dim}."
        )
    if embeddings.dtype != np.float32:
        raise IndexIncompatibleError(f"Expected float32 embeddings, found {embeddings.dtype}.")
    if len(metadata.get("images", [])) != embeddings.shape[0] or metadata.get("count") != embeddings.shape[0]:
        raise IndexIncompatibleError(
            f"Metadata lists {len(metadata.get('images', []))} images but the matrix has {embeddings.shape[0]} rows."
        )
    if any(entry.get("row") != row for row, entry in enumerate(metadata["images"])):
        raise IndexIncompatibleError("Metadata order does not match the embedding rows.")
    try:
        check_embeddings(embeddings, embeddings.shape[0], embedding_dim=embedding_dim)
    except ValueError as error:
        raise IndexIncompatibleError(str(error)) from error
    return embeddings, metadata


def check_freshness(metadata: dict) -> dict:
    """Compare the index with the current image folder.

    Returns lists of ``added``, ``removed`` and ``modified`` relative paths.
    A non-empty list means the index is stale and should be rebuilt.
    """
    image_dir = resolve_root(metadata["image_root"])
    known = {e["path"]: e for e in metadata["images"] + metadata.get("skipped", [])}
    if not image_dir.is_dir():
        return {"added": [], "removed": sorted(known), "modified": [], "image_root_missing": True}
    current = [p.as_posix() for p in find_images(image_dir, metadata.get("recursive", True))]
    if metadata.get("limit"):
        current = current[:metadata["limit"]]
    current_set = set(current)
    modified = []
    for path in current_set & known.keys():
        signature = file_signature(image_dir / path)
        if (signature["size_bytes"] != known[path]["size_bytes"]
                or abs(signature["mtime"] - known[path]["mtime"]) > 0.01):
            modified.append(path)
    return {"added": sorted(current_set - known.keys()),
            "removed": sorted(known.keys() - current_set),
            "modified": sorted(modified),
            "image_root_missing": False}


def is_stale(freshness: dict) -> bool:
    """True if images were added, removed or modified since indexing."""
    return bool(freshness["added"] or freshness["removed"] or freshness["modified"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a persistent CLIP image index.")
    parser.add_argument("--images", type=Path, required=True, help="Folder with JPG/PNG images (searched recursively).")
    parser.add_argument("--model", choices=list(CLIP_MODELS), default=None,
                        help=f"CLIP model variant (default: {DEFAULT_MODEL_KEY}).")
    parser.add_argument("--output", type=Path, default=None,
                        help="Index folder (default: data/indices/<model> if --model is set, else data/embeddings).")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--limit", type=int, default=None, help="Only index the first N images (sorted).")
    parser.add_argument("--no-recursive", action="store_true", help="Ignore subfolders.")
    parser.add_argument("--device", choices=["cpu", "cuda"], default=None, help="Default: CUDA if available.")
    args = parser.parse_args()

    model_key = args.model or DEFAULT_MODEL_KEY
    output_dir = args.output
    if output_dir is None:
        output_dir = default_index_dir_for(model_key) if args.model is not None else DEFAULT_INDEX_DIR
    try:
        build_index(
            args.images,
            output_dir,
            batch_size=args.batch_size,
            limit=args.limit,
            recursive=not args.no_recursive,
            device=args.device,
            model_key=model_key,
        )
    except (ValueError, OSError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    sys.exit(main())
