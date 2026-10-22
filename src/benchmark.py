"""Performance measurements: cold start, model loading, encoding, search latency.

All numbers are measured on the machine running this script; hardware info
is written next to the results. Usage::

    python src/benchmark.py --images data/images/coco_val2017 --index-dir data/embeddings
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import torch

from clip_model import DEFAULT_MODEL_KEY, ROOT, encode_images, encode_texts, load_clip, load_rgb_image
from indexer import (
    DEFAULT_INDEX_DIR,
    EMBEDDINGS_FILE,
    METADATA_FILE,
    find_images,
    load_index,
    resolve_default_index_dir,
)
from index_storage import index_files
from search import ImageSearchEngine, rank_by_similarity

QUERIES = ["a person riding a bicycle", "a dog on grass", "a red car", "a person drinking coffee",
           "people playing sports", "a cat sitting indoors", "a pizza on a table", "a train at a station"]


def hardware_info() -> dict:
    cpu = platform.processor()
    if platform.system() == "Windows":
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    info = {"cpu": cpu, "logical_cores": os.cpu_count(), "torch_threads": torch.get_num_threads(),
            "cuda": torch.cuda.is_available(), "torch": torch.__version__,
            "python": platform.python_version(), "platform": platform.platform()}
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
    try:
        info["ram_gb"] = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9, 1)
    except (ValueError, OSError, AttributeError):
        pass
    return info


def stats(values_ms: list[float]) -> dict:
    return {"mean_ms": statistics.mean(values_ms), "median_ms": statistics.median(values_ms),
            "min_ms": min(values_ms), "max_ms": max(values_ms), "n": len(values_ms)}


def cold_start(index_dir: Path) -> dict:
    """Fresh Python process: imports + model load + index load + first query."""
    code = (
        "import time; t0=time.perf_counter(); import sys; sys.path.insert(0, 'src');"
        "from search import ImageSearchEngine; t1=time.perf_counter();"
        f"e=ImageSearchEngine(r'{index_dir}'); t2=time.perf_counter();"
        "e.search('a dog on grass', 5); t3=time.perf_counter();"
        "import json; print(json.dumps({'imports_s':t1-t0,'model_and_index_load_s':t2-t1,"
        "'first_query_s':t3-t2,'total_s':t3-t0}))"
    )
    env = dict(os.environ, HF_HUB_OFFLINE="1")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True,
                         text=True, check=True)
    return json.loads(out.stdout.strip().splitlines()[-1])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, default=ROOT / "data" / "images" / "coco_val2017")
    parser.add_argument("--index-dir", type=Path, default=None)
    parser.add_argument("--sample", type=int, default=128, help="Images for the batch-size experiment.")
    parser.add_argument("--out", type=Path, default=ROOT / "docs" / "evaluation")
    args = parser.parse_args()
    index_dir = args.index_dir if args.index_dir is not None else resolve_default_index_dir(DEFAULT_MODEL_KEY)
    result: dict = {"hardware": hardware_info(),
                   "measured_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    print(result["hardware"])

    # Warm the Hugging Face disk cache once before measuring offline cold start.
    load_clip()

    print("Cold start (subprocess) ...")
    result["cold_start"] = cold_start(index_dir)

    t0 = time.perf_counter()
    bundle = load_clip()
    result["model_load_warm_cache_s"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    E, metadata = load_index(index_dir)
    result["index_load_s"] = time.perf_counter() - t0
    matrix_file, metadata_file = index_files(index_dir, EMBEDDINGS_FILE, METADATA_FILE)
    result["index"] = {"n_images": int(E.shape[0]),
                       "embeddings_bytes": matrix_file.stat().st_size,
                       "metadata_bytes": metadata_file.stat().st_size,
                       "full_build": metadata["build"]}

    print("Batch-size experiment ...")
    paths = find_images(args.images)[:args.sample]
    images = [load_rgb_image(args.images / p) for p in paths]
    encode_images(bundle, images[:4])  # warm-up
    batch_results = []
    for batch_size in (1, 8, 32, 64):
        t0 = time.perf_counter()
        for i in range(0, len(images), batch_size):
            encode_images(bundle, images[i:i + batch_size])
        elapsed = time.perf_counter() - t0
        batch_results.append({"batch_size": batch_size, "images": len(images),
                              "seconds": elapsed, "images_per_s": len(images) / elapsed,
                              "ms_per_image": elapsed / len(images) * 1000})
        print(batch_results[-1])
    result["batch_size_experiment"] = batch_results

    print("Text encoding / ranking / end-to-end ...")
    engine = ImageSearchEngine(args.index_dir, bundle=bundle)
    for q in QUERIES[:2]:
        engine.search(q, 10)  # warm-up
    text_ms, rank_ms, total_ms = [], [], []
    for _ in range(5):
        for q in QUERIES:
            t0 = time.perf_counter()
            engine.search(q, 10)
            total_ms.append((time.perf_counter() - t0) * 1000)
            text_ms.append(engine.last_timings["text_encoding_ms"])
            rank_ms.append(engine.last_timings["ranking_ms"])
    result["repeated_query"] = {"text_encoding": stats(text_ms), "similarity_and_ranking": stats(rank_ms),
                                "end_to_end_search": stats(total_ms)}

    print("Similarity scaling (synthetic random unit vectors) ...")
    rng = np.random.default_rng(0)
    q = encode_texts(bundle, ["a dog"])[0]
    scaling = []
    for n in (1_000, 5_000, 50_000, 200_000):
        M = rng.standard_normal((n, 512), dtype=np.float32)
        M /= np.linalg.norm(M, axis=1, keepdims=True)
        times = []
        for _ in range(10):
            t0 = time.perf_counter()
            rank_by_similarity(M, q, 10)
            times.append((time.perf_counter() - t0) * 1000)
        scaling.append({"n": n, "matrix_mb": M.nbytes / 1e6, **stats(times), "n": n})
        print(scaling[-1])
    result["similarity_scaling_synthetic"] = scaling

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "performance_results.json").write_text(json.dumps(result, indent=1))
    write_plots_and_markdown(args.out, result)
    print((args.out / "performance_results.md").read_text())


def write_plots_and_markdown(out: Path, r: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    b = r["batch_size_experiment"]
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.bar([str(x["batch_size"]) for x in b], [x["images_per_s"] for x in b], color="#3b6ea5")
    ax.set_xlabel("batch size")
    ax.set_ylabel("images / s")
    ax.set_title(f"Image encoding throughput ({'GPU' if r['hardware']['cuda'] else 'CPU'})")
    fig.tight_layout()
    fig.savefig(out / "batch_size_throughput.png", dpi=110)
    plt.close(fig)

    s = r["similarity_scaling_synthetic"]
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.plot([x["n"] for x in s], [x["median_ms"] for x in s], "o-")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("number of indexed vectors N (synthetic)")
    ax.set_ylabel("similarity + top-k, median ms")
    ax.set_title("Exact similarity and full ranking")
    fig.tight_layout()
    fig.savefig(out / "similarity_scaling.png", dpi=110)
    plt.close(fig)

    h, c, idx, rq = r["hardware"], r["cold_start"], r["index"], r["repeated_query"]
    fb = idx["full_build"]
    lines = [
        "# Performance results (generated by `src/benchmark.py`)", "",
        f"Measured at: {r['measured_at']}. One local run; timings depend on hardware and system load.", "",
        f"Hardware: {h['cpu']}, {h['logical_cores']} logical cores, {h.get('ram_gb', '?')} GB RAM, "
        f"CUDA: {h['cuda']}{' (' + h['gpu'] + ')' if h.get('gpu') else ''}. "
        f"PyTorch {h['torch']} ({h['torch_threads']} threads), Python {h['python']}, {h['platform']}.", "",
        "## Cold start (fresh process, model from local cache, `HF_HUB_OFFLINE=1`)", "",
        "| Phase | seconds |", "|---|---:|",
        f"| Python imports (torch, transformers) | {c['imports_s']:.2f} |",
        f"| CLIP model + index load | {c['model_and_index_load_s']:.2f} |",
        f"| First query | {c['first_query_s']:.2f} |",
        f"| **Total until first result** | **{c['total_s']:.2f}** |", "",
        f"Model load in an already running process (warm OS file cache): {r['model_load_warm_cache_s']:.2f} s; "
        f"index load (`np.load` + validation): {r['index_load_s'] * 1000:.0f} ms.", "",
        "## One-time indexing (full index build, measured by `src/indexer.py`)", "",
        "| Images | device | batch | total s | encode s | images/s | ms/image |", "|---:|---|---:|---:|---:|---:|---:|",
        f"| {idx['n_images']} | {fb['device']} | {fb['batch_size']} | {fb['total_s']:.0f} | {fb['encode_s']:.0f} | "
        f"{fb['images_per_s']:.1f} | {1000 / fb['images_per_s']:.1f} |", "",
        f"Storage: `image_embeddings.npy` {idx['embeddings_bytes'] / 1e6:.2f} MB "
        f"({idx['n_images']} x 512 x 4 bytes + header), `metadata.json` {idx['metadata_bytes'] / 1e6:.2f} MB.", "",
        "## Batch size (image encoding incl. preprocessing, images already decoded in RAM)", "",
        "| batch size | images | seconds | images/s | ms/image |", "|---:|---:|---:|---:|---:|"]
    for x in b:
        lines.append(f"| {x['batch_size']} | {x['images']} | {x['seconds']:.1f} | {x['images_per_s']:.1f} | {x['ms_per_image']:.1f} |")
    lines += ["", f"## Repeated queries (warm process, {rq['end_to_end_search']['n']} queries, top-10)", "",
              "| Step | mean ms | median ms | min ms | max ms |", "|---|---:|---:|---:|---:|"]
    for name, key in (("Text encoding", "text_encoding"), ("Similarity + ranking", "similarity_and_ranking"),
                      ("End-to-end `engine.search`", "end_to_end_search")):
        v = rq[key]
        lines.append(f"| {name} | {v['mean_ms']:.2f} | {v['median_ms']:.2f} | {v['min_ms']:.2f} | {v['max_ms']:.2f} |")
    lines += ["", "## Similarity scaling (synthetic random unit vectors, NOT real images)", "",
              "| N | matrix MB | median ms |", "|---:|---:|---:|"]
    for x in s:
        lines.append(f"| {x['n']} | {x['matrix_mb']:.1f} | {x['median_ms']:.2f} |")
    lines += ["", "![Batch size](batch_size_throughput.png)", "", "![Scaling](similarity_scaling.png)", ""]
    (out / "performance_results.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()

