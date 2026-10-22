"""Unified evaluation across CLIP model sizes and ResNet-50 transfer-learning CNNs.

Evaluates on unseen COCO ``val2017`` test data:
1. CLIP Size & Patch Comparison across ``TinyCLIP-40M/32``, ``ViT-B/32``,
   ``ViT-B/16``, and ``ViT-L/14`` (Caption Recall@K, 80-class mAP, object-size
   recall, indexing speed, query latency, memory footprint).
2. CLIP Contrastive InfoNCE Test Loss (5,000 image-caption pairs, batch size 64).
3. Unified 15-Class Cross-Entropy Test Loss, Top-1 Accuracy, Top-3 Accuracy,
   Macro-F1, and 15-Class Retrieval mAP across ALL 6 models (4 CLIP zero-shot
   + ResNet-50 Frozen + ResNet-50 Fine-Tuned).
4. Generates publication-ready PNG charts and JSON/Markdown summaries in
   ``docs/evaluation/``.

Usage::

    python src/compare_models.py
    python src/compare_models.py --device cuda
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from clip_model import (
    CLIP_MODELS,
    ROOT,
    compute_contrastive_loss,
    encode_texts,
    load_clip,
)
from cnn_classifier import (
    CNN_MODEL_ID,
    DEFAULT_CNN_RESULTS_PATH,
    CnnSearchEngine,
    cnn_index_dir_for,
    compute_classification_metrics,
    load_cnn_index,
)
from evaluate import (
    average_precision,
    cached_text_embeddings,
    evaluate_captions,
    evaluate_categories,
    evaluate_demo_queries,
    load_coco,
)
from indexer import DEFAULT_INDEX_DIR, default_index_dir_for, load_index
from search import rank_by_similarity
from splits import DEFAULT_SPLIT_PATH

DEFAULT_OUT_DIR = ROOT / "docs" / "evaluation"
LATENCY_QUERIES = [
    "a person riding a bicycle",
    "a dog on grass",
    "a red car",
    "a pizza on a table",
    "a train at a station",
    "a giraffe standing next to a tree",
    "a cat sitting indoors",
    "a person skiing down a snowy slope",
]


def _resolve_clip_index_dir(model_key: str) -> Path | None:
    candidate = default_index_dir_for(model_key)
    if (candidate / "current.json").exists() or (candidate / "image_embeddings.npy").exists():
        return candidate
    if model_key == "clip-b32" and ((DEFAULT_INDEX_DIR / "current.json").exists() or (DEFAULT_INDEX_DIR / "image_embeddings.npy").exists()):
        return DEFAULT_INDEX_DIR
    return None


def _measure_clip_latency(E: np.ndarray, bundle, repeats: int = 3) -> dict[str, float]:
    encode_texts(bundle, [LATENCY_QUERIES[0]])
    rank_by_similarity(E, encode_texts(bundle, [LATENCY_QUERIES[0]])[0], 10)
    enc_ms, rank_ms, tot_ms = [], [], []
    for _ in range(repeats):
        for q in LATENCY_QUERIES:
            t0 = time.perf_counter()
            q_vec = encode_texts(bundle, [q])[0]
            t1 = time.perf_counter()
            rank_by_similarity(E, q_vec, 10)
            t2 = time.perf_counter()
            enc_ms.append((t1 - t0) * 1000.0)
            rank_ms.append((t2 - t1) * 1000.0)
            tot_ms.append((t2 - t0) * 1000.0)
    return {
        "text_encoding_median_ms": round(statistics.median(enc_ms), 2),
        "ranking_median_ms": round(statistics.median(rank_ms), 2),
        "total_query_median_ms": round(statistics.median(tot_ms), 2),
    }


def _evaluate_clip_15class(
    E: np.ndarray,
    bundle,
    metadata: dict,
    split: dict,
    categories: list[set[str]],
) -> tuple[dict, float]:
    cnn_classes = list(split["cnn_classes"])
    row_by_name = {Path(e["path"]).name: e["row"] for e in metadata["images"]}
    test_rows = np.array([row_by_name[Path(r["path"]).name] for r in split["cnn_test"]], dtype=np.int64)
    test_targets = np.array([r["label_id"] for r in split["cnn_test"]], dtype=np.int64)

    prompts = [f"a photo of a {cls}" for cls in cnn_classes]
    T_15 = encode_texts(bundle, prompts)
    logit_scale = float(bundle.model.logit_scale.exp().item())
    logits_15 = logit_scale * (E[test_rows] @ T_15.T)
    cls_metrics = compute_classification_metrics(logits_15, test_targets, class_names=cnn_classes)

    aps = []
    for cls, q_vec in zip(cnn_classes, T_15):
        relevant = np.array([cls in c for c in categories], dtype=float)
        order = np.argsort(-(E @ q_vec), kind="stable")
        aps.append(average_precision(relevant[order]))
    retrieval_map_15 = float(np.mean(aps))
    return cls_metrics, round(retrieval_map_15, 5)


def _evaluate_cnn_variant(
    mode: str,
    split: dict,
    categories: list[set[str]],
    cnn_training: dict | None,
) -> dict | None:
    idx_dir = cnn_index_dir_for(mode)
    if not (idx_dir / "current.json").exists():
        return None
    probs, logits, metadata = load_cnn_index(idx_dir)
    cnn_classes = list(split["cnn_classes"])
    row_by_name = {Path(e["path"]).name: e["row"] for e in metadata["images"]}
    test_rows = np.array([row_by_name[Path(r["path"]).name] for r in split["cnn_test"]], dtype=np.int64)
    test_targets = np.array([r["label_id"] for r in split["cnn_test"]], dtype=np.int64)

    if logits is not None:
        cls_metrics = compute_classification_metrics(logits[test_rows], test_targets, class_names=cnn_classes)
    elif cnn_training and mode in cnn_training.get("variants", {}):
        cls_metrics = cnn_training["variants"][mode]["test"]
    else:
        eps = 1e-7
        log_probs = np.log(np.clip(probs[test_rows], eps, 1.0))
        cls_metrics = compute_classification_metrics(log_probs, test_targets, class_names=cnn_classes)

    aps = []
    for c_idx, cls in enumerate(cnn_classes):
        relevant = np.array([cls in c for c in categories], dtype=float)
        order = np.argsort(-probs[:, c_idx], kind="stable")
        aps.append(average_precision(relevant[order]))

    engine = CnnSearchEngine(idx_dir)
    latencies = []
    for _ in range(3):
        for q in LATENCY_QUERIES:
            resp = engine.search(q, top_k=5)
            latencies.append(resp.latency_ms)

    train_info = (cnn_training or {}).get("variants", {}).get(mode, {})
    return {
        "key": f"cnn-{mode}",
        "mode": mode,
        "display_name": f"CNN ResNet-50 ({'Frozen' if mode == 'frozen' else 'Fine-Tuned'})",
        "model_id": metadata["model_id"],
        "revision": metadata["model_revision"],
        "params_m": round((metadata.get("param_stats") or {}).get("total_params", 23_538_767) / 1e6, 2),
        "trainable_params": (metadata.get("param_stats") or {}).get("trainable_params"),
        "trainable_pct": (metadata.get("param_stats") or {}).get("trainable_pct"),
        "best_epoch": metadata.get("best_epoch"),
        "best_val_loss": metadata.get("best_val_loss"),
        "train_time_s": train_info.get("train_time_s"),
        "index_images_per_s": metadata["build"]["images_per_s"],
        "index_total_s": metadata["build"]["total_s"],
        "index_mb": round(probs.nbytes / 1e6, 3),
        "query_median_ms": round(statistics.median(latencies), 3),
        "test_15class": cls_metrics,
        "retrieval_15class_mAP": round(float(np.mean(aps)), 5),
    }


def generate_comparison_charts(
    comparison: dict,
    cnn_training: dict | None,
    out_dir: Path,
) -> list[Path]:
    """Render all comparison figures into ``out_dir``."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    clip_list = comparison.get("clip_models", [])
    cnn_list = comparison.get("cnn_models", [])

    # 1. CLIP Model Size vs Quality & Speed
    if clip_list:
        names = [f"{m['display_name']}\n({m['params_m']:.0f}M)" for m in clip_list]
        x = np.arange(len(names))
        w = 0.25

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6))
        r5 = [m["captions"]["R@5"] * 100 for m in clip_list]
        map80 = [m["category_mAP"] * 100 for m in clip_list]
        acc15 = [m["test_15class"]["top1_acc"] * 100 for m in clip_list]

        b1 = ax1.bar(x - w, r5, width=w, label="Caption R@5 (%)", color="#087E8B")
        b2 = ax1.bar(x, map80, width=w, label="80-Klassen mAP (%)", color="#3B6EA5")
        b3 = ax1.bar(x + w, acc15, width=w, label="15-Klassen Top-1 Acc (%)", color="#536570")
        for bars in (b1, b2, b3):
            for bar in bars:
                h = bar.get_height()
                ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=8)
        ax1.set_xticks(x)
        ax1.set_xticklabels(names, fontsize=9)
        ax1.set_ylim(0, 105)
        ax1.set_ylabel("Score (%)")
        ax1.set_title("CLIP Retrieval- & Klassifikationsqualität nach Modellgröße")
        ax1.legend(frameon=False, fontsize=8.5, loc="upper left")

        ips = [m["index_images_per_s"] for m in clip_list]
        lat = [m["latency"]["total_query_median_ms"] for m in clip_list]
        ax2_r = ax2.twinx()
        ax2_r.spines["top"].set_visible(False)
        bars_ips = ax2.bar(x - 0.17, ips, width=0.34, color="#087E8B", label="Indexierung (img/s)")
        bars_lat = ax2_r.bar(x + 0.17, lat, width=0.34, color="#D96B43", label="Suchlatenz (ms)")
        for bar in bars_ips:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + max(ips) * 0.02, f"{h:.1f}", ha="center", va="bottom", fontsize=8, color="#087E8B")
        for bar in bars_lat:
            h = bar.get_height()
            ax2_r.text(bar.get_x() + bar.get_width() / 2, h + max(lat) * 0.02, f"{h:.1f}", ha="center", va="bottom", fontsize=8, color="#D96B43")
        ax2.set_xticks(x)
        ax2.set_xticklabels(names, fontsize=9)
        ax2.set_ylabel("Indexierung (Bilder / Sekunde)", color="#087E8B")
        ax2_r.set_ylabel("Suchlatenz Median (ms)", color="#D96B43")
        ax2.set_ylim(0, max(ips) * 1.22 if ips else 10)
        ax2_r.set_ylim(0, max(lat) * 1.22 if lat else 10)
        ax2.set_title("Durchsatz vs. Suchlatenz (CLIP-Varianten)")
        h1, l1 = ax2.get_legend_handles_labels()
        h2, l2 = ax2_r.get_legend_handles_labels()
        ax2.legend(h1 + h2, l1 + l2, frameon=False, fontsize=8.5, loc="upper right")

        fig.tight_layout()
        p1 = out_dir / "clip_model_comparison.png"
        fig.savefig(p1, dpi=150)
        plt.close(fig)
        generated.append(p1)

        # 4. Object Size Recall across CLIP models
        fig, ax = plt.subplots(figsize=(8.8, 4.4))
        buckets = ["small", "medium", "large"]
        bucket_labels = ["Klein (< 1 % Fläche)", "Mittel (1–10 %)", "Groß (≥ 10 %)"]
        bx = np.arange(len(buckets))
        bw = 0.19
        palette = ["#7EBDC2", "#3B6EA5", "#087E8B", "#172B3A"]
        for i, m in enumerate(clip_list):
            vals = [m["object_size"][b]["share"] * 100 for b in buckets]
            offset = (i - (len(clip_list) - 1) / 2) * bw
            bars = ax.bar(bx + offset, vals, width=bw, label=m["display_name"], color=palette[i % len(palette)])
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.5)
        ax.set_xticks(bx)
        ax.set_xticklabels(bucket_labels, fontsize=10)
        ax.set_ylim(0, 102)
        ax.set_ylabel("Top-R Recall (%)")
        ax.set_title("Einfluss von Modell- & Patchgröße auf kleine vs. große Objekte (80 COCO-Klassen)")
        ax.legend(frameon=False, fontsize=9, loc="upper left")
        fig.tight_layout()
        p4 = out_dir / "object_size_by_model.png"
        fig.savefig(p4, dpi=150)
        plt.close(fig)
        generated.append(p4)

    # 2. Unified Test Loss Comparison (15-Class CE Loss across all 6 models + CLIP InfoNCE Loss)
    unified = comparison.get("unified_15class", [])
    if unified or clip_list:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))
        if unified:
            labels = [u["display_name"].replace("CNN ResNet-50 ", "ResNet-50\n") for u in unified]
            losses = [u["test_loss"] for u in unified]
            accs = [u["top1_acc"] * 100 for u in unified]
            colors = ["#D96B43" if u["kind"] == "cnn" else "#087E8B" for u in unified]
            y_pos = np.arange(len(labels))
            bars = ax1.barh(y_pos, losses, color=colors, height=0.58)
            for bar, acc in zip(bars, accs):
                val = bar.get_width()
                ax1.text(val + max(losses) * 0.02, bar.get_y() + bar.get_height() / 2,
                         f"{val:.3f}  (Acc {acc:.1f}%)", va="center", fontsize=8.5, fontweight="bold")
            ax1.set_yticks(y_pos)
            ax1.set_yticklabels(labels, fontsize=9)
            ax1.invert_yaxis()
            ax1.set_xlim(0, max(losses) * 1.42 if losses else 2.5)
            ax1.set_xlabel("Cross-Entropy Test-Loss (niedriger = besser)")
            ax1.set_title("15-Klassen Test-Loss (CLIP Zero-Shot vs. CNN)")

        if clip_list:
            c_names = [m["display_name"].replace("CLIP ", "") for m in clip_list]
            cx = np.arange(len(c_names))
            native = [m["contrastive_loss_native"] for m in clip_list]
            fixed = [m["contrastive_loss_fixed_temp"] for m in clip_list]
            b_nat = ax2.bar(cx - 0.18, native, width=0.35, color="#172B3A", label="Native Temp (gelernt)")
            b_fix = ax2.bar(cx + 0.18, fixed, width=0.35, color="#3B6EA5", label="Fixierte Temp (τ=0.07)")
            for bar in b_nat + b_fix:
                h = bar.get_height()
                ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.03, f"{h:.2f}", ha="center", va="bottom", fontsize=8.5)
            ax2.set_xticks(cx)
            ax2.set_xticklabels(c_names, fontsize=9)
            ax2.set_ylim(0, max(native + fixed) * 1.25)
            ax2.set_ylabel("InfoNCE Test-Loss (Batch=64, niedriger = besser)")
            ax2.set_title("CLIP Contrastive InfoNCE Test-Loss (5.000 Captions)")
            ax2.legend(frameon=False, fontsize=8.5)

        fig.tight_layout()
        p2 = out_dir / "test_loss_comparison.png"
        fig.savefig(p2, dpi=150)
        plt.close(fig)
        generated.append(p2)

    # 3. CNN Training Curves (Frozen vs Fine-Tuned) & 5. Confusion Matrix
    if cnn_training and "variants" in cnn_training:
        variants = cnn_training["variants"]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
        styles = {
            "frozen": {"color": "#3B6EA5", "label": "Frozen Backbone"},
            "finetuned": {"color": "#087E8B", "label": "Fine-Tuned (Stages 2–3)"},
        }
        for mode, st_cfg in styles.items():
            v = variants.get(mode)
            if not v:
                continue
            hist = v["history"]
            epochs = [h["epoch"] for h in hist]
            ax1.plot(epochs, [h["train_loss"] for h in hist], "--", color=st_cfg["color"], alpha=0.6, label=f"{st_cfg['label']} Train")
            ax1.plot(epochs, [h["val_loss"] for h in hist], "-o", color=st_cfg["color"], markersize=4, label=f"{st_cfg['label']} Val")
            ax1.axhline(v["test"]["loss"], linestyle=":", color=st_cfg["color"], linewidth=1.6,
                        label=f"{st_cfg['label']} Test ({v['test']['loss']:.3f})")

            ax2.plot(epochs, [h["train_acc"] * 100 for h in hist], "--", color=st_cfg["color"], alpha=0.6, label=f"{st_cfg['label']} Train")
            ax2.plot(epochs, [h["val_acc"] * 100 for h in hist], "-o", color=st_cfg["color"], markersize=4, label=f"{st_cfg['label']} Val")
            ax2.axhline(v["test"]["top1_acc"] * 100, linestyle=":", color=st_cfg["color"], linewidth=1.6,
                        label=f"{st_cfg['label']} Test ({v['test']['top1_acc']*100:.1f}%)")

        ax1.set_xlabel("Epoche")
        ax1.set_ylabel("Cross-Entropy Loss")
        ax1.set_title("ResNet-50 Loss-Verlauf: Frozen vs. Fine-Tuning")
        ax1.legend(frameon=False, fontsize=7.8)

        ax2.set_xlabel("Epoche")
        ax2.set_ylabel("Top-1 Accuracy (%)")
        ax2.set_title("ResNet-50 Accuracy: Frozen vs. Fine-Tuning")
        ax2.legend(frameon=False, fontsize=7.8, loc="lower right")

        fig.tight_layout()
        p3 = out_dir / "cnn_training_curves.png"
        fig.savefig(p3, dpi=150)
        plt.close(fig)
        generated.append(p3)

        ft = variants.get("finetuned")
        if ft and "confusion_matrix" in ft.get("test", {}):
            cm = np.array(ft["test"]["confusion_matrix"], dtype=np.float32)
            row_sums = cm.sum(axis=1, keepdims=True)
            cm_norm = np.divide(cm, np.maximum(row_sums, 1.0)) * 100.0
            classes = cnn_training.get("classes", [])
            fig, ax = plt.subplots(figsize=(8.2, 7.0))
            im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=100)
            ax.set_xticks(np.arange(len(classes)))
            ax.set_yticks(np.arange(len(classes)))
            ax.set_xticklabels(classes, rotation=45, ha="right", fontsize=8.5)
            ax.set_yticklabels(classes, fontsize=8.5)
            ax.set_xlabel("Vorhergesagte Klasse")
            ax.set_ylabel("Wahre COCO-Klasse (val2017 Test)")
            ax.set_title(f"ResNet-50 Fine-Tuned Konfusionsmatrix (Acc = {ft['test']['top1_acc']*100:.1f}%)")
            for i in range(len(classes)):
                for j in range(len(classes)):
                    val = cm_norm[i, j]
                    if val >= 5 or i == j:
                        ax.text(j, i, f"{val:.0f}", ha="center", va="center",
                                fontsize=7, color="white" if val > 50 else "#172B3A")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Anteil je Klasse (%)")
            fig.tight_layout()
            p5 = out_dir / "cnn_confusion_matrix.png"
            fig.savefig(p5, dpi=150)
            plt.close(fig)
            generated.append(p5)

    return generated


def write_markdown_report(comparison: dict, out_dir: Path) -> Path:
    """Write ``model_comparison.md`` summarizing all evaluated models."""
    lines = [
        "# Multi-Model & Test-Loss Comparison (generated by `src/compare_models.py`)",
        "",
        f"Evaluated at: `{comparison['evaluated_at']}`.",
        "",
        "## 1. CLIP Model Sizes (5,000 unseen COCO `val2017` images)",
        "",
        "| Model | Params (M) | Patch | Dim | Index (MB) | Img/s | Query (ms) | Caption R@1 | Caption R@5 | 80-Cls mAP | InfoNCE Loss (Native) | InfoNCE Loss (τ=0.07) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in comparison.get("clip_models", []):
        c = m["captions"]
        lines.append(
            f"| {m['display_name']} | {m['params_m']:.1f} | {m['patch_size']} | {m['embedding_dim']} | "
            f"{m['index_mb']:.1f} | {m['index_images_per_s']:.1f} | {m['latency']['total_query_median_ms']:.1f} | "
            f"{c['R@1']*100:.1f}% | {c['R@5']*100:.1f}% | {m['category_mAP']:.3f} | "
            f"{m['contrastive_loss_native']:.3f} | {m['contrastive_loss_fixed_temp']:.3f} |"
        )

    lines += [
        "",
        "## 2. Unified 15-Class Test Loss & Accuracy (2,163 unseen `val2017` single-label images)",
        "",
        "| Model | Kind | Params (M) | Test Loss (CE) | Top-1 Acc | Top-3 Acc | Macro-F1 | 15-Cls Retr. mAP |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for u in comparison.get("unified_15class", []):
        lines.append(
            f"| {u['display_name']} | {u['kind'].upper()} | {u['params_m']:.1f} | "
            f"**{u['test_loss']:.4f}** | {u['top1_acc']*100:.2f}% | {u['top3_acc']*100:.2f}% | "
            f"{u['macro_f1']:.3f} | {u['retrieval_15class_mAP']:.3f} |"
        )

    lines += [
        "",
        "![CLIP Model Comparison](clip_model_comparison.png)",
        "",
        "![Test Loss Comparison](test_loss_comparison.png)",
        "",
        "![Object Size by Model](object_size_by_model.png)",
        "",
    ]
    md_path = Path(out_dir) / "model_comparison.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return md_path


def run_comparison(
    split_path: Path = DEFAULT_SPLIT_PATH,
    cnn_results_path: Path = DEFAULT_CNN_RESULTS_PATH,
    out_dir: Path = DEFAULT_OUT_DIR,
    device: str | None = None,
) -> dict:
    """Run all evaluations over available CLIP & CNN indices and write reports/charts."""
    split = json.loads(Path(split_path).read_text(encoding="utf-8"))
    cnn_training = (
        json.loads(Path(cnn_results_path).read_text(encoding="utf-8"))
        if Path(cnn_results_path).exists()
        else None
    )

    clip_results: list[dict] = []
    categories_ref: list[set[str]] | None = None
    for key, spec in CLIP_MODELS.items():
        idx_dir = _resolve_clip_index_dir(key)
        if idx_dir is None:
            print(f"[skip] CLIP index missing for {key}")
            continue
        print(f"[eval] CLIP {spec.display_name} from {idx_dir} ...")
        E, metadata = load_index(idx_dir, model_key=key)
        bundle = load_clip(device=device, model_key=key)
        categories, max_fraction, names, caption_pairs, n_annotated = load_coco(metadata)
        categories_ref = categories
        paths = [e["path"] for e in metadata["images"]]

        demo = evaluate_demo_queries(E, bundle, categories, paths)
        per_category, size_table, _ = evaluate_categories(E, bundle, categories, max_fraction, names)
        valid = [c for c in per_category if c["n_relevant"] > 0]
        captions = evaluate_captions(E, bundle, caption_pairs)

        caption_texts = [t for t, _ in caption_pairs]
        caption_rows = np.array([r for _, r in caption_pairs], dtype=np.int64)
        T_cap = cached_text_embeddings(bundle, caption_texts, f"captions_{len(caption_texts)}")
        logit_scale = float(bundle.model.logit_scale.exp().item())
        loss_native = compute_contrastive_loss(E[caption_rows], T_cap, logit_scale=logit_scale, batch_size=64)
        loss_fixed = compute_contrastive_loss(E[caption_rows], T_cap, logit_scale=1.0 / 0.07, batch_size=64)

        cls15, map15 = _evaluate_clip_15class(E, bundle, metadata, split, categories)
        latency = _measure_clip_latency(E, bundle)

        clip_results.append(
            {
                "key": key,
                "display_name": spec.display_name,
                "model_id": spec.model_id,
                "revision": spec.revision,
                "params_m": spec.params_m,
                "patch_size": spec.patch_size,
                "embedding_dim": spec.embedding_dim,
                "index_mb": round(E.nbytes / 1e6, 2),
                "index_images_per_s": metadata["build"]["images_per_s"],
                "index_total_s": metadata["build"]["total_s"],
                "n_images": len(paths),
                "n_annotated": n_annotated,
                "logit_scale": round(logit_scale, 3),
                "contrastive_loss_native": round(loss_native, 4),
                "contrastive_loss_fixed_temp": round(loss_fixed, 4),
                "demo_mean_P@1": round(float(np.mean([r["P@1"] for r in demo])), 4),
                "demo_mean_P@5": round(float(np.mean([r["P@5"] for r in demo])), 4),
                "demo_mean_P@10": round(float(np.mean([r["P@10"] for r in demo])), 4),
                "demo_mAP": round(float(np.mean([r["AP"] for r in demo])), 4),
                "category_mAP": round(float(np.mean([c["AP"] for c in valid])), 4),
                "category_mean_P@10": round(float(np.mean([c["P@10"] for c in valid])), 4),
                "object_size": size_table,
                "captions": captions,
                "latency": latency,
                "test_15class": cls15,
                "retrieval_15class_mAP": map15,
            }
        )

    cnn_results: list[dict] = []
    if categories_ref is not None:
        for mode in ("frozen", "finetuned"):
            res = _evaluate_cnn_variant(mode, split, categories_ref, cnn_training)
            if res is not None:
                cnn_results.append(res)

    unified_15class = []
    for m in clip_results:
        unified_15class.append(
            {
                "key": m["key"],
                "display_name": m["display_name"],
                "kind": "clip",
                "params_m": m["params_m"],
                "test_loss": m["test_15class"]["loss"],
                "top1_acc": m["test_15class"]["top1_acc"],
                "top3_acc": m["test_15class"]["top3_acc"],
                "macro_f1": m["test_15class"]["macro_f1"],
                "retrieval_15class_mAP": m["retrieval_15class_mAP"],
            }
        )
    for c in cnn_results:
        unified_15class.append(
            {
                "key": c["key"],
                "display_name": c["display_name"],
                "kind": "cnn",
                "params_m": c["params_m"],
                "test_loss": c["test_15class"]["loss"],
                "top1_acc": c["test_15class"]["top1_acc"],
                "top3_acc": c["test_15class"]["top3_acc"],
                "macro_f1": c["test_15class"]["macro_f1"],
                "retrieval_15class_mAP": c["retrieval_15class_mAP"],
            }
        )

    comparison = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "cnn_backbone": CNN_MODEL_ID,
        "cnn_classes": split["cnn_classes"],
        "split_counts": split["counts"],
        "clip_models": clip_results,
        "cnn_models": cnn_results,
        "unified_15class": unified_15class,
    }

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "model_comparison.json").write_text(json.dumps(comparison, indent=1), encoding="utf-8")
    generate_comparison_charts(comparison, cnn_training, out_dir)
    md_path = write_markdown_report(comparison, out_dir)
    print(md_path.read_text(encoding="utf-8"))
    return comparison


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split-file", type=Path, default=DEFAULT_SPLIT_PATH)
    parser.add_argument("--cnn-results", type=Path, default=DEFAULT_CNN_RESULTS_PATH)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--device", choices=["cpu", "cuda"], default=None)
    args = parser.parse_args()
    run_comparison(
        split_path=args.split_file,
        cnn_results_path=args.cnn_results,
        out_dir=args.out,
        device=args.device,
    )


if __name__ == "__main__":
    main()
