"""Run selected problematic queries and save contact sheets of the top results.

The sheets (small thumbnails) are written to ``docs/evaluation/failure_cases``
together with ``failure_cases.json`` (paths, scores and the COCO categories of
each hit, so the reader can check the relevance). Usage::

    python src/failure_cases.py
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from PIL import Image, ImageDraw

from clip_model import DEFAULT_MODEL_KEY, ROOT
from evaluate import ANNOTATION_DIR
from indexer import DEFAULT_INDEX_DIR, resolve_default_index_dir
from search import ImageSearchEngine

# (group, query) - groups follow the failure categories of the assignment
CASES = [
    ("small_objects", "a photo of a traffic light"),
    ("small_objects", "a photo of a spoon"),
    ("complex_scene", "a dining table with a fork, a knife, a wine glass and a cake"),
    ("compositional", "a red car"),
    ("compositional", "a blue car"),
    ("compositional", "a cat on top of a car"),
    ("compositional", "a dog chasing a cat"),
    ("negation", "a street without any cars"),
    ("counting", "exactly three dogs"),
    ("ambiguous", "a mouse"),
    ("ambiguous", "a bat"),
    ("unusual_wording", "a four-legged animal that says moo"),
    ("unusual_wording", "a bycicle"),
    ("unusual_wording", "ein Hund auf einer Wiese"),
    ("similar_classes", "a photo of a sheep"),
    ("similar_classes", "a photo of a cow"),
]
THUMB = 180


def coco_categories() -> dict[str, list[str]]:
    instances = json.loads((ANNOTATION_DIR / "instances_val2017.json").read_text())
    names = {c["id"]: c["name"] for c in instances["categories"]}
    files = {img["id"]: img["file_name"] for img in instances["images"]}
    result: dict[str, set] = {}
    for ann in instances["annotations"]:
        result.setdefault(files[ann["image_id"]], set()).add(names[ann["category_id"]])
    return {k: sorted(v) for k, v in result.items()}


def contact_sheet(query: str, results, out_path: Path) -> None:
    sheet = Image.new("RGB", (THUMB * len(results), THUMB + 44), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((4, 2), f"Query: {query}", fill="black")
    for i, r in enumerate(results):
        with Image.open(r.absolute_path) as img:
            img = img.convert("RGB")
            img.thumbnail((THUMB - 6, THUMB - 6))
            sheet.paste(img, (i * THUMB + 3, 18))
        draw.text((i * THUMB + 4, THUMB + 22), f"#{r.rank}  {r.score:.3f}  {Path(r.path).stem[-6:]}", fill="black")
    sheet.save(out_path, quality=80)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index-dir", type=Path, default=None)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--out", type=Path, default=ROOT / "docs" / "evaluation" / "failure_cases")
    args = parser.parse_args()
    index_dir = args.index_dir if args.index_dir is not None else resolve_default_index_dir(DEFAULT_MODEL_KEY)
    args.out.mkdir(parents=True, exist_ok=True)
    engine = ImageSearchEngine(index_dir)
    cats = coco_categories()
    report = []
    for group, query in CASES:
        results = engine.search(query, args.top_k)
        slug = re.sub(r"[^a-z0-9]+", "_", query.lower()).strip("_")[:50]
        contact_sheet(query, results, args.out / f"{group}__{slug}.jpg")
        report.append({"group": group, "query": query, "sheet": f"{group}__{slug}.jpg",
                       "results": [{"rank": r.rank, "path": r.path, "score": round(r.score, 4),
                                    "coco_categories": cats.get(Path(r.path).name, [])} for r in results]})
        print(f"[{group}] {query}")
        for r in report[-1]["results"]:
            print(f"   {r['rank']}. {r['path']} {r['score']:.4f} {r['coco_categories']}")
    (args.out / "failure_cases.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()

