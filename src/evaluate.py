"""Retrieval evaluation on COCO 2017 val with ground truth from COCO annotations.

Three experiments (all relevance labels come from the official COCO files,
nothing is labelled by hand here):

1. Demo query set: free-text queries whose relevance is approximated by
   required COCO categories (e.g. "a person riding a bicycle" -> image
   contains *person* and *bicycle*). The approximation is documented per query.
2. Zero-shot category retrieval: "a photo of a {category}" for all 80 COCO
   categories; AP per category, mAP, and an object-size analysis.
3. Caption retrieval: the first caption per image is a query; its own
   image is the single relevant item -> Recall@K, median rank.

Usage::

    python src/evaluate.py --index-dir data/embeddings --out docs/evaluation
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from clip_model import CLIP_MODELS, DEFAULT_MODEL_KEY, EMBEDDING_DIM, ROOT, check_embeddings, encode_texts, load_clip
from indexer import DEFAULT_INDEX_DIR, default_index_dir_for, load_index, resolve_default_index_dir

ANNOTATION_DIR = ROOT / "data" / "annotations"
CACHE_DIR = ROOT / "data" / "evaluation_cache"
SPORTS = {"sports ball", "tennis racket", "baseball bat", "baseball glove", "skis",
          "snowboard", "surfboard", "skateboard", "frisbee", "kite"}
FRUIT = {"banana", "apple", "orange"}

# (query, all-of categories, any-of categories, note on the approximation)
DEMO_QUERIES = [
    ("a person riding a bicycle", {"person", "bicycle"}, set(), "co-occurrence, 'riding' not annotated"),
    ("a dog on grass", {"dog"}, set(), "grass not annotated (instances only)"),
    ("a red car", {"car"}, set(), "color not annotated"),
    ("a person drinking coffee", {"person", "cup"}, set(), "cup as proxy for coffee, action not annotated"),
    ("people playing sports", {"person"}, SPORTS, "person + any sports equipment"),
    ("a cat sitting indoors", {"cat"}, set(), "'indoors' not annotated"),
    ("a giraffe standing next to a tree", {"giraffe"}, set(), "tree not annotated"),
    ("a pizza on a table", {"pizza", "dining table"}, set(), "co-occurrence, 'on' not annotated"),
    ("an airplane flying in the sky", {"airplane"}, set(), "'flying' not annotated"),
    ("a laptop on a desk", {"laptop"}, set(), "desk not annotated"),
    ("a train at a station", {"train"}, set(), "station not annotated"),
    ("a bowl of fruit", {"bowl"}, FRUIT, "bowl + banana/apple/orange"),
    ("a man holding a surfboard", {"person", "surfboard"}, set(), "'holding' not annotated"),
    ("a clock on a tower", {"clock"}, set(), "tower not annotated"),
    ("a kitchen with an oven", {"oven"}, set(), "kitchen not annotated"),
    ("a person skiing down a snowy slope", {"person", "skis"}, set(), "slope not annotated"),
    ("a teddy bear", {"teddy bear"}, set(), "exact"),
    ("a stop sign on a street", {"stop sign"}, set(), "street not annotated"),
]


def average_precision(relevant_sorted: np.ndarray) -> float:
    """AP over the full ranking; ``relevant_sorted`` is a 0/1 array in rank order."""
    total = relevant_sorted.sum()
    if total == 0:
        return float("nan")
    hits = np.cumsum(relevant_sorted)
    ranks = np.arange(1, len(relevant_sorted) + 1)
    return float((hits / ranks)[relevant_sorted.astype(bool)].sum() / total)


def precision_at(relevant_sorted: np.ndarray, k: int) -> float:
    return float(relevant_sorted[:k].mean())


def load_coco(metadata: dict):
    """Map every indexed row to its COCO categories, captions and object sizes."""
    instances = json.loads((ANNOTATION_DIR / "instances_val2017.json").read_text())
    captions = json.loads((ANNOTATION_DIR / "captions_val2017.json").read_text())
    id_by_file = {img["file_name"]: img["id"] for img in instances["images"]}
    area_by_id = {img["id"]: img["width"] * img["height"] for img in instances["images"]}
    names = {c["id"]: c["name"] for c in instances["categories"]}
    row_by_id = {id_by_file[Path(e["path"]).name]: e["row"] for e in metadata["images"]
                 if Path(e["path"]).name in id_by_file}
    n = len(metadata["images"])
    categories = [set() for _ in range(n)]
    max_fraction = [defaultdict(float) for _ in range(n)]  # row -> category -> largest area share
    for ann in instances["annotations"]:
        row = row_by_id.get(ann["image_id"])
        if row is None:
            continue
        name = names[ann["category_id"]]
        categories[row].add(name)
        share = ann["area"] / area_by_id[ann["image_id"]]
        max_fraction[row][name] = max(max_fraction[row][name], share)
    caption_by_id = {}
    for c in captions["annotations"]:
        if c["image_id"] in row_by_id and c["image_id"] not in caption_by_id:
            caption_by_id[c["image_id"]] = (c["caption"].strip(), row_by_id[c["image_id"]])
    caption_pairs = list(caption_by_id.values())
    return categories, max_fraction, sorted(names.values()), caption_pairs, len(row_by_id)


def cached_text_embeddings(bundle, texts: list[str], name: str, batch: int = 256) -> np.ndarray:
    """Encode texts once and cache them (captions take minutes on a CPU)."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    signature = json.dumps([bundle.model_id, bundle.revision, texts], ensure_ascii=False)
    digest = hashlib.sha256(signature.encode("utf-8")).hexdigest()
    path = CACHE_DIR / f"{name}_{digest}.npy"
    emb_dim = getattr(bundle, "embedding_dim", EMBEDDING_DIM)
    if path.exists():
        cached = np.load(path)
        try:
            check_embeddings(cached, len(texts), embedding_dim=emb_dim)
        except ValueError:
            pass
        else:
            return cached
    chunks = []
    for i in range(0, len(texts), batch):
        chunks.append(encode_texts(bundle, texts[i:i + batch]))
        print(f"\r  encoded {min(i + batch, len(texts))}/{len(texts)} texts", end="", flush=True)
    print()
    result = np.concatenate(chunks)
    np.save(path, result)
    return result


def evaluate_demo_queries(E, bundle, categories, paths):
    n = len(categories)
    q_emb = encode_texts(bundle, [q for q, *_ in DEMO_QUERIES])
    rows = []
    for (query, all_of, any_of, note), q in zip(DEMO_QUERIES, q_emb):
        relevant = np.array([all_of <= c and (not any_of or bool(any_of & c)) for c in categories])
        order = np.argsort(-(E @ q), kind="stable")
        rel_sorted = relevant[order].astype(float)
        rows.append({
            "query": query, "rule": " AND ".join(sorted(all_of)) + (f" AND ANY({', '.join(sorted(any_of))})" if any_of else ""),
            "note": note, "n_relevant": int(relevant.sum()), "random_precision": float(relevant.sum() / n),
            "P@1": precision_at(rel_sorted, 1), "P@5": precision_at(rel_sorted, 5),
            "P@10": precision_at(rel_sorted, 10), "AP": average_precision(rel_sorted),
            "top5": [{"path": paths[i], "relevant": bool(relevant[i])} for i in order[:5]],
        })
    return rows


def evaluate_categories(E, bundle, categories, max_fraction, names):
    q_emb = encode_texts(bundle, [f"a photo of a {name}" for name in names])
    per_category, size_hits = [], {"small": [0, 0], "medium": [0, 0], "large": [0, 0]}
    confusions = Counter()
    for name, q in zip(names, q_emb):
        relevant = np.array([name in c for c in categories])
        order = np.argsort(-(E @ q), kind="stable")
        rel_sorted = relevant[order].astype(float)
        n_rel = int(relevant.sum())
        top_r = set(order[:n_rel].tolist())  # R-precision cut-off
        for row in np.flatnonzero(relevant):
            share = max_fraction[row][name]
            bucket = "small" if share < 0.01 else ("medium" if share < 0.10 else "large")
            size_hits[bucket][1] += 1
            size_hits[bucket][0] += row in top_r
        for row in order[:10]:
            if not relevant[row]:
                for other in categories[row] - {"person"}:
                    confusions[(name, other)] += 1
        per_category.append({"category": name, "n_relevant": n_rel, "AP": average_precision(rel_sorted),
                             "P@10": precision_at(rel_sorted, 10),
                             "R-precision": precision_at(rel_sorted, n_rel)})
    size_table = {b: {"relevant": t, "found_in_top_R": h, "share": h / t if t else float("nan")}
                  for b, (h, t) in size_hits.items()}
    return per_category, size_table, confusions.most_common(15)


def evaluate_captions(E, bundle, caption_pairs):
    texts = [t for t, _ in caption_pairs]
    targets = np.array([r for _, r in caption_pairs])
    T = cached_text_embeddings(bundle, texts, f"captions_{len(texts)}")
    ranks = np.empty(len(texts), dtype=np.int64)
    for start in range(0, len(texts), 1024):
        S = T[start:start + 1024] @ E.T  # (batch, N)
        target_scores = S[np.arange(S.shape[0]), targets[start:start + 1024]]
        ranks[start:start + 1024] = (S > target_scores[:, None]).sum(axis=1) + 1
    return {"n_queries": len(texts), "R@1": float((ranks <= 1).mean()), "R@5": float((ranks <= 5).mean()),
            "R@10": float((ranks <= 10).mean()), "median_rank": float(np.median(ranks)),
            "mean_rank": float(ranks.mean())}


def write_report(out: Path, result: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out.mkdir(parents=True, exist_ok=True)
    (out / "retrieval_results.json").write_text(json.dumps(result, indent=1))

    cats = sorted(result["categories"], key=lambda c: c["AP"])
    fig, ax = plt.subplots(figsize=(8, 14))
    ax.barh([c["category"] for c in cats], [c["AP"] for c in cats], color="#3b6ea5")
    ax.set_xlabel("Average Precision")
    ax.set_title(f"Zero-shot category retrieval, COCO val2017 ({result['dataset']['n_images']} images)\n"
                 f"query 'a photo of a {{category}}', mAP = {result['category_mAP']:.3f}")
    ax.tick_params(axis="y", labelsize=7)
    fig.tight_layout()
    fig.savefig(out / "category_ap.png", dpi=110)
    plt.close(fig)

    sizes = result["object_size"]
    fig, ax = plt.subplots(figsize=(6, 4))
    labels = ["small\n(<1 % of image)", "medium\n(1-10 %)", "large\n(>10 %)"]
    values = [sizes[b]["share"] for b in ("small", "medium", "large")]
    ax.bar(labels, values, color=["#c0504d", "#f0a030", "#4f9d4f"])
    for i, b in enumerate(("small", "medium", "large")):
        ax.text(i, values[i] + 0.01, f"{values[i]:.2f}\n(n={sizes[b]['relevant']})", ha="center")
    ax.set_ylim(0, 1)
    ax.set_ylabel("share of relevant images in top-R")
    ax.set_title("Effect of object size on retrieval (80 COCO categories)")
    fig.tight_layout()
    fig.savefig(out / "object_size_effect.png", dpi=110)
    plt.close(fig)

    lines = ["# Retrieval evaluation results (generated by `src/evaluate.py`)", "",
             f"Dataset: COCO 2017 val, {result['dataset']['n_images']} indexed images "
             f"({result['dataset']['n_annotated']} matched to annotations). Model: `{result['model']}`.", "",
             "## 1. Demo queries (relevance approximated by COCO categories)", "",
             "| Query | Relevance rule | #rel | Random P | P@1 | P@5 | P@10 | AP | Note |",
             "|---|---|---:|---:|---:|---:|---:|---:|---|"]
    for r in result["demo_queries"]:
        lines.append(f"| {r['query']} | {r['rule']} | {r['n_relevant']} | {r['random_precision']:.3f} | "
                     f"{r['P@1']:.0f} | {r['P@5']:.2f} | {r['P@10']:.2f} | {r['AP']:.3f} | {r['note']} |")
    d = result["demo_queries"]
    lines += [f"| **Mean** | | | {np.mean([r['random_precision'] for r in d]):.3f} | {np.mean([r['P@1'] for r in d]):.2f} | "
              f"{np.mean([r['P@5'] for r in d]):.2f} | {np.mean([r['P@10'] for r in d]):.2f} | {np.mean([r['AP'] for r in d]):.3f} | |",
              "", "## 2. Zero-shot category retrieval (80 categories)", "",
              f"mAP = **{result['category_mAP']:.3f}**, mean P@10 = **{result['category_mean_P@10']:.3f}**", "",
              "Worst 10 categories (AP):", "", "| Category | #rel | AP | P@10 |", "|---|---:|---:|---:|"]
    for c in cats[:10]:
        lines.append(f"| {c['category']} | {c['n_relevant']} | {c['AP']:.3f} | {c['P@10']:.1f} |")
    lines += ["", "Best 10 categories (AP):", "", "| Category | #rel | AP | P@10 |", "|---|---:|---:|---:|"]
    for c in cats[-10:][::-1]:
        lines.append(f"| {c['category']} | {c['n_relevant']} | {c['AP']:.3f} | {c['P@10']:.1f} |")
    lines += ["", "### Object size (largest instance of the category, share of image area)", "",
              "| Bucket | relevant (image, category) pairs | found in top-R | share |", "|---|---:|---:|---:|"]
    for b in ("small", "medium", "large"):
        s = sizes[b]
        lines.append(f"| {b} | {s['relevant']} | {s['found_in_top_R']} | {s['share']:.3f} |")
    lines += ["", "### Most frequent categories in non-relevant top-10 hits (excluding person)", "",
              "| Query category | Category in wrong hit | count |", "|---|---|---:|"]
    for (q, other), count in result["confusions"]:
        lines.append(f"| {q} | {other} | {count} |")
    c = result["captions"]
    lines += ["", "## 3. Caption-to-image retrieval (5k test images, 1 human COCO caption per image)", "",
              "| #queries | R@1 | R@5 | R@10 | median rank | mean rank |", "|---:|---:|---:|---:|---:|---:|",
              f"| {c['n_queries']} | {c['R@1']:.3f} | {c['R@5']:.3f} | {c['R@10']:.3f} | {c['median_rank']:.0f} | {c['mean_rank']:.1f} |",
              "", "![Category AP](category_ap.png)", "", "![Object size](object_size_effect.png)", ""]
    (out / "retrieval_results.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate retrieval quality on COCO val2017.")
    parser.add_argument("--model", choices=list(CLIP_MODELS), default=None,
                        help=f"CLIP model variant (default: {DEFAULT_MODEL_KEY}).")
    parser.add_argument("--index-dir", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=ROOT / "docs" / "evaluation")
    args = parser.parse_args()

    model_key = args.model or DEFAULT_MODEL_KEY
    index_dir = args.index_dir if args.index_dir is not None else resolve_default_index_dir(model_key)
    E, metadata = load_index(index_dir, model_key=model_key)
    bundle = load_clip(model_key=model_key)
    categories, max_fraction, names, caption_pairs, n_annotated = load_coco(metadata)
    paths = [e["path"] for e in metadata["images"]]
    print("Demo queries ...")
    demo = evaluate_demo_queries(E, bundle, categories, paths)
    print("Category retrieval ...")
    per_category, size_table, confusions = evaluate_categories(E, bundle, categories, max_fraction, names)
    valid = [c for c in per_category if c["n_relevant"] > 0]
    print("Caption retrieval ...")
    captions = evaluate_captions(E, bundle, caption_pairs)
    result = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "protocol": {"caption_selection": "first annotation per image in official JSON order",
                     "demo_relevance": "category co-occurrence proxy; attributes and relations not evaluated",
                     "device": bundle.device},
        "model": f"{metadata['model_id']}@{metadata['model_revision']}",
        "dataset": {"name": "COCO 2017 val", "n_images": len(paths), "n_annotated": n_annotated,
                    "index_created_at": metadata["created_at"]},
        "demo_queries": demo, "categories": valid,
        "category_mAP": float(np.mean([c["AP"] for c in valid])),
        "category_mean_P@10": float(np.mean([c["P@10"] for c in valid])),
        "object_size": size_table, "confusions": confusions, "captions": captions,
    }
    write_report(args.out, result)
    print((args.out / "retrieval_results.md").read_text())


if __name__ == "__main__":
    main()

