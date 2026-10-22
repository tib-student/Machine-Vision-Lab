"""Online search: natural-language query -> ranked images from the stored index.

Images are *not* encoded here. The engine loads the precomputed embedding
matrix once; each query only needs one text encoding and one matrix-vector
product.

Usage::

    python src/search.py --query "a dog running on grass" --top-k 5
    python src/search.py --model clip-l14 --query "a dog running on grass" --top-k 5
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from clip_model import (
    CLIP_MODELS,
    DEFAULT_MODEL_KEY,
    EMBEDDING_DIM,
    ClipBundle,
    encode_texts,
    load_clip,
    resolve_model_key,
)
from indexer import (
    DEFAULT_INDEX_DIR,
    SearchIndexError,
    check_freshness,
    default_index_dir_for,
    is_stale,
    load_index,
    resolve_default_index_dir,
    resolve_root,
)


@dataclass
class SearchResult:
    """One ranked hit. ``score`` is a cosine similarity in [-1, 1], NOT a probability."""

    rank: int
    row: int  # row in image_embeddings.npy == position in metadata["images"]
    path: str  # relative to the index's image_root
    absolute_path: str
    score: float


def rank_by_similarity(embeddings: np.ndarray, query: np.ndarray, top_k: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (row indices, scores) of the ``top_k`` most similar rows.

    For unit vectors the cosine similarity is the dot product, so all N
    scores are one matrix-vector product: s = E q. Sorting is stable, so ties
    keep the deterministic index order.
    """
    if top_k < 1:
        raise ValueError("top_k must be positive.")
    if query.ndim != 1 or embeddings.shape[1] != query.shape[0]:
        raise ValueError(f"Dimension mismatch: index {embeddings.shape}, query {query.shape}")
    scores = embeddings @ query  # shape (N,)
    order = np.argsort(-scores, kind="stable")[:top_k]
    return order, scores[order]


class ImageSearchEngine:
    """Holds a CLIP model and its loaded index so both are loaded only once."""

    def __init__(
        self,
        index_dir: Path = DEFAULT_INDEX_DIR,
        bundle: ClipBundle | None = None,
        model_key: str | None = None,
    ):
        self.index_dir = Path(index_dir)
        if bundle is not None:
            emb_dim = getattr(bundle, "embedding_dim", EMBEDDING_DIM)
            self.embeddings, self.metadata = load_index(
                self.index_dir,
                model_id=bundle.model_id,
                model_revision=bundle.revision,
                embedding_dim=emb_dim,
            )
            self.bundle = bundle
        elif model_key == "auto":
            self.embeddings, self.metadata = load_index(self.index_dir, model_key="auto")
            resolved_key = (
                self.metadata.get("model_key")
                or resolve_model_key(self.metadata.get("model_id"), self.metadata.get("model_revision"))
                or DEFAULT_MODEL_KEY
            )
            self.bundle = load_clip(model_key=resolved_key)
        elif model_key is not None:
            self.embeddings, self.metadata = load_index(self.index_dir, model_key=model_key)
            self.bundle = load_clip(model_key=model_key)
        else:
            self.embeddings, self.metadata = load_index(self.index_dir)
            self.bundle = load_clip()

        self.image_root = resolve_root(self.metadata["image_root"])
        self.last_timings: dict[str, float] = {}

    @property
    def size(self) -> int:
        return self.embeddings.shape[0]

    def freshness(self) -> dict:
        """Which images were added/removed/modified since the index was built."""
        return check_freshness(self.metadata)

    def search(self, query: str, top_k: int = 5) -> list[SearchResult]:
        """Encode ``query`` with CLIP and return the ``top_k`` best images."""
        query = query.strip()
        if not query:
            raise ValueError("The query must not be empty.")
        top_k = min(top_k, self.size)
        t0 = time.perf_counter()
        query_embedding = encode_texts(self.bundle, [query])[0]
        t1 = time.perf_counter()
        rows, scores = rank_by_similarity(self.embeddings, query_embedding, top_k)
        t2 = time.perf_counter()
        self.last_timings = {"text_encoding_ms": (t1 - t0) * 1000, "ranking_ms": (t2 - t1) * 1000}
        results = []
        for rank, (row, score) in enumerate(zip(rows.tolist(), scores.tolist()), start=1):
            entry = self.metadata["images"][row]
            results.append(SearchResult(rank=rank, row=row, path=entry["path"],
                                        absolute_path=str(self.image_root / entry["path"]),
                                        score=float(score)))
        return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Search the image index with natural language.")
    parser.add_argument("--query", required=True, help='e.g. "a person riding a bicycle"')
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--model", choices=list(CLIP_MODELS) + ["auto"], default=None,
                        help="CLIP model variant (default: clip-b32, or 'auto' to read from index).")
    parser.add_argument("--index-dir", type=Path, default=None)
    parser.add_argument("--json", action="store_true", help="Print results as JSON.")
    args = parser.parse_args()
    if args.top_k < 1:
        parser.exit(1, "Error: --top-k must be positive.\n")

    index_dir = args.index_dir
    if index_dir is None:
        target_key = args.model if args.model and args.model != "auto" else DEFAULT_MODEL_KEY
        index_dir = resolve_default_index_dir(target_key)

    try:
        engine = ImageSearchEngine(index_dir, model_key=args.model)
        freshness = engine.freshness()
        if is_stale(freshness):
            print(f"Warning: index is stale ({len(freshness['added'])} added, "
                  f"{len(freshness['removed'])} removed, {len(freshness['modified'])} modified images). "
                  "Rebuild with src/indexer.py.", file=sys.stderr)
        results = engine.search(args.query, args.top_k)
    except (SearchIndexError, ValueError, OSError) as error:
        parser.exit(1, f"Error: {error}\n")

    if args.json:
        print(json.dumps([asdict(r) for r in results], indent=2))
        return
    print(f"Query: {args.query!r} | model: {engine.bundle.model_key} | index: {engine.size} images | device: {engine.bundle.device}")
    print(f"Text encoding {engine.last_timings['text_encoding_ms']:.1f} ms, "
          f"ranking {engine.last_timings['ranking_ms']:.2f} ms")
    for r in results:
        print(f"{r.rank:>3}. {r.path}  cosine similarity: {r.score:.4f}")
    print("Note: scores are cosine similarities (relative ranking), not probabilities.")


if __name__ == "__main__":
    main()
