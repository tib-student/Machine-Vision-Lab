"""Publish an embedding matrix and its metadata as one index generation."""

from __future__ import annotations

import json
import os
from pathlib import Path
from uuid import uuid4

import numpy as np

MANIFEST = "current.json"


def index_files(directory: Path, matrix_name: str, metadata_name: str) -> tuple[Path, Path]:
    """Read the pointer once; retain support for older flat indices."""
    directory = Path(directory)
    pointer = directory / MANIFEST
    if pointer.exists():
        generation = json.loads(pointer.read_text(encoding="utf-8"))["generation"]
        if not isinstance(generation, str) or len(generation) != 32 or any(
            c not in "0123456789abcdef" for c in generation
        ):
            raise ValueError("Invalid index generation.")
        directory = directory / "generations" / generation
    return directory / matrix_name, directory / metadata_name


def save_snapshot(directory: Path, matrix: np.ndarray, metadata: dict,
                  matrix_name: str, metadata_name: str,
                  extra_matrices: dict[str, np.ndarray] | None = None) -> None:
    """Write immutable files, then atomically publish their common pointer.

    Keep older generations because running readers may still use them.
    An interrupted build leaves the previously published index usable.
    """
    directory = Path(directory)
    generation = uuid4().hex
    target = directory / "generations" / generation
    target.mkdir(parents=True)
    np.save(target / matrix_name, matrix.astype(np.float32))
    if extra_matrices:
        for name, extra in extra_matrices.items():
            np.save(target / name, extra.astype(np.float32))
    (target / metadata_name).write_text(json.dumps(metadata, indent=1), encoding="utf-8")
    temporary = directory / f"current.{generation}.tmp"
    temporary.write_text(json.dumps({"generation": generation}), encoding="utf-8")
    os.replace(temporary, directory / MANIFEST)


def index_cache_key(directory: Path) -> str:
    """The published generation is also the UI cache key."""
    pointer = Path(directory) / MANIFEST
    return pointer.read_text(encoding="utf-8") if pointer.exists() else "legacy"
