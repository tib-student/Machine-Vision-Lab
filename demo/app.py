"""Streamlit demo for multi-model image search (CLIP variants and ResNet-50 CNNs).

Start from the project root::

    streamlit run demo/app.py

Models and precomputed indices are cached with ``st.cache_resource``; thumbnails
are cached with ``st.cache_data`` so layout switches and repeated queries stay fast.
"""

from __future__ import annotations

from html import escape
from io import BytesIO
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from clip_model import CLIP_MODELS, ClipBundle, load_clip  # noqa: E402
from cnn_classifier import CnnSearchEngine, cnn_index_dir_for  # noqa: E402
from index_storage import index_cache_key  # noqa: E402
from indexer import (  # noqa: E402
    DEFAULT_INDEX_DIR,
    IndexIncompatibleError,
    IndexNotFoundError,
    default_index_dir_for,
)
from search import ImageSearchEngine  # noqa: E402

EVAL_DIR = ROOT / "docs" / "evaluation"
COMPARISON_JSON = EVAL_DIR / "model_comparison.json"
COCO_VAL_BASE_URL = "http://images.cocodataset.org/val2017"

QUICK_QUERIES = [
    ("Fahrrad", "a person riding a bicycle"),
    ("Hund auf Wiese", "a dog on grass"),
    ("Rotes Auto", "a red car"),
    ("Pizza", "a pizza on a table"),
    ("Teddy (OOV)", "a teddy bear"),
    ("Negation", "a street without any cars"),
]
COLUMNS = 5


def inject_styles() -> None:
    """Apply custom CSS for layout spacing, image borders, and badges."""
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.2rem;
            max-width: 1380px;
        }
        [data-testid="stImage"] img {
            border-radius: 6px;
            border: 1px solid #E2E8F0;
        }
        .demo-subtitle {
            color: #475569;
            font-size: 0.95rem;
            margin-top: -0.35rem;
            margin-bottom: 1rem;
        }
        .card-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 0.45rem;
            margin-bottom: 0.55rem;
            padding-bottom: 0.45rem;
            border-bottom: 1px solid #E2E8F0;
        }
        .card-title-group {
            display: flex;
            align-items: center;
            flex-wrap: wrap;
            gap: 0.45rem;
        }
        .card-title {
            font-size: 1.03rem;
            font-weight: 600;
            color: #0F172A;
        }
        .badge {
            display: inline-block;
            padding: 0.14rem 0.52rem;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 600;
            line-height: 1.35;
        }
        .badge-clip {
            background: #EFF6FF;
            color: #1E3A5F;
            border: 1px solid #BFDBFE;
        }
        .badge-cnn {
            background: #F0FDFA;
            color: #0F766E;
            border: 1px solid #99F6E4;
        }
        .badge-muted {
            background: #F8FAFC;
            color: #475569;
            border: 1px solid #E2E8F0;
        }
        .badge-oov {
            background: #F8FAFC;
            color: #64748B;
            border: 1px solid #CBD5E1;
        }
        .oov-box {
            background: #F8FAFC;
            border: 1px dashed #CBD5E1;
            border-radius: 6px;
            padding: 0.8rem 0.95rem;
            color: #475569;
            font-size: 0.88rem;
            line-height: 1.45;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def resolve_clip_index_dir(model_key: str) -> Path | None:
    """Locate the index directory for ``model_key`` (with legacy fallback for clip-b32)."""
    candidate = default_index_dir_for(model_key)
    if (candidate / "current.json").exists() or (candidate / "image_embeddings.npy").exists():
        return candidate
    if model_key == "clip-b32" and (
        (DEFAULT_INDEX_DIR / "current.json").exists() or (DEFAULT_INDEX_DIR / "image_embeddings.npy").exists()
    ):
        return DEFAULT_INDEX_DIR
    return None


def resolve_cnn_index_dir(mode: str) -> Path | None:
    """Locate the precomputed CNN probability index for ``mode``."""
    candidate = cnn_index_dir_for(mode)
    if (candidate / "current.json").exists():
        return candidate
    return None


@st.cache_resource(show_spinner="Lade CLIP-Modell ...")
def get_clip_bundle(model_key: str) -> ClipBundle:
    return load_clip(model_key=model_key)


@st.cache_resource(show_spinner="Lade CLIP-Index ...")
def get_clip_engine(model_key: str, index_dir: str, generation: str) -> ImageSearchEngine:
    return ImageSearchEngine(Path(index_dir), bundle=get_clip_bundle(model_key), model_key=model_key)


@st.cache_resource(show_spinner="Lade CNN-Index ...")
def get_cnn_engine(mode: str, index_dir: str, generation: str) -> CnnSearchEngine:
    return CnnSearchEngine(Path(index_dir))


@st.cache_data(show_spinner=False, max_entries=512)
def load_card_thumbnail(path_str: str, uniform_crop: bool = True) -> bytes | None:
    """Load an image locally (or from COCO val2017 as fallback) and return JPEG thumbnail bytes."""
    path = Path(path_str)
    source: Path | BytesIO
    if path.is_file():
        source = path
    elif path.parent.name == "coco_val2017" and path.suffix.lower() in {".jpg", ".jpeg"}:
        url = f"{COCO_VAL_BASE_URL}/{path.name}"
        try:
            with urllib.request.urlopen(url, timeout=6) as response:
                source = BytesIO(response.read())
        except (OSError, urllib.error.URLError, ValueError):
            return None
    else:
        return None

    try:
        with Image.open(source) as img:
            rgb = img.convert("RGB")
            if uniform_crop:
                thumb = ImageOps.fit(rgb, (400, 300), method=Image.Resampling.LANCZOS)
            else:
                rgb.thumbnail((480, 480), Image.Resampling.LANCZOS)
                thumb = rgb
            buf = BytesIO()
            thumb.save(buf, format="JPEG", quality=88)
            return buf.getvalue()
    except OSError:
        return None


def load_comparison_metrics() -> dict | None:
    if COMPARISON_JSON.is_file():
        try:
            return json.loads(COMPARISON_JSON.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
    return None


def _apply_quick_query(query_text: str) -> None:
    st.session_state["query_input"] = query_text
    st.session_state["active_query"] = query_text


def render_image_grid(items: list[dict], uniform_crop: bool) -> None:
    """Render up to 5 images per row with aligned thumbnails and concise labels."""
    for start in range(0, len(items), COLUMNS):
        row_items = items[start:start + COLUMNS]
        for column, item in zip(st.columns(COLUMNS), row_items):
            with column:
                thumb_bytes = load_card_thumbnail(item["absolute_path"], uniform_crop=uniform_crop)
                if thumb_bytes is not None:
                    st.image(thumb_bytes, width="stretch")
                else:
                    st.caption("Bilddatei fehlt")
                st.markdown(item["title"])
                st.caption(item["caption"])


def render_model_card(section: dict, uniform_crop: bool) -> None:
    """Render a bordered result card for one CLIP or CNN model."""
    kind_cls = "badge-clip" if section["kind"] == "clip" else "badge-cnn"
    kind_lbl = "CLIP" if section["kind"] == "clip" else "ResNet-50"
    status_cls = "badge-oov" if section.get("unsupported_reason") else "badge-muted"
    with st.container(border=True):
        st.markdown(
            f"""
            <div class="card-header">
                <div class="card-title-group">
                    <span class="card-title">{escape(section['display_name'])}</span>
                    <span class="badge {kind_cls}">{kind_lbl}</span>
                    <span class="badge badge-muted">{escape(section['meta_line'])}</span>
                </div>
                <span class="badge {status_cls}">{escape(section['status_text'])}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if section.get("unsupported_reason"):
            st.markdown(
                f"<div class='oov-box'>{escape(section['unsupported_reason'])}</div>",
                unsafe_allow_html=True,
            )
        elif section["cards"]:
            render_image_grid(section["cards"], uniform_crop=uniform_crop)
        else:
            st.caption("Keine Treffer gefunden.")


def render_top1_grid(sections: list[dict], uniform_crop: bool) -> None:
    """Render the #1 result of every active model side-by-side in a 3-column grid."""
    cols_per_row = 3
    for start in range(0, len(sections), cols_per_row):
        row_sections = sections[start:start + cols_per_row]
        for column, sec in zip(st.columns(cols_per_row), row_sections):
            with column:
                kind_cls = "badge-clip" if sec["kind"] == "clip" else "badge-cnn"
                with st.container(border=True):
                    st.markdown(
                        f"**{escape(sec['display_name'])}** "
                        f"<span class='badge {kind_cls}'>{sec['latency_label']}</span>",
                        unsafe_allow_html=True,
                    )
                    if sec.get("unsupported_reason"):
                        st.markdown(
                            "<div class='oov-box'>Kein Treffer (Closed-Set: nur 15 trainierte COCO-Klassen).</div>",
                            unsafe_allow_html=True,
                        )
                    elif sec["cards"]:
                        top = sec["cards"][0]
                        thumb_bytes = load_card_thumbnail(top["absolute_path"], uniform_crop=uniform_crop)
                        if thumb_bytes is not None:
                            st.image(thumb_bytes, width="stretch")
                        st.markdown(top["title"])
                        st.caption(f"{sec['status_text']} · {top['caption']}")
                    else:
                        st.caption("Keine Treffer.")


def render_evaluation_tab(comparison: dict | None) -> None:
    """Render evaluation metrics and benchmark charts in a two-column layout."""
    if comparison and comparison.get("unified_15class"):
        st.markdown("#### 15-Klassen Test-Vergleich (2.163 ungesehene val2017-Testbilder)")
        df_cmp = pd.DataFrame(
            [
                {
                    "Modell": u["display_name"],
                    "Typ": "CLIP (Zero-Shot)" if u["kind"] == "clip" else "CNN Transfer Learning",
                    "Params (M)": round(u["params_m"], 1),
                    "CE Test-Loss": round(u["test_loss"], 3),
                    "Top-1 Acc": f"{u['top1_acc'] * 100:.1f}%",
                    "Top-3 Acc": f"{u['top3_acc'] * 100:.1f}%",
                    "Macro-F1": round(u["macro_f1"], 3),
                }
                for u in comparison["unified_15class"]
            ]
        )
        st.dataframe(df_cmp, hide_index=True, width="stretch")

    chart_files = [
        ("Test-Loss-Vergleich (15-Klassen CE Loss & CLIP InfoNCE)", EVAL_DIR / "test_loss_comparison.png"),
        ("CLIP-Modellgrößen: Qualität vs. Geschwindigkeit", EVAL_DIR / "clip_model_comparison.png"),
        ("ResNet-50 Training: Frozen vs. Fine-Tuning", EVAL_DIR / "cnn_training_curves.png"),
        ("Objektgrößen-Effekt nach CLIP-Modellgröße", EVAL_DIR / "object_size_by_model.png"),
        ("ResNet-50 Fine-Tuned Konfusionsmatrix", EVAL_DIR / "cnn_confusion_matrix.png"),
    ]
    available_charts = [(cap, p) for cap, p in chart_files if p.is_file()]
    if not available_charts:
        st.info("Noch keine Vergleichs-Charts vorhanden. Erzeugen mit `python src/compare_models.py` oder Colab-Import.")
        return

    for i in range(0, len(available_charts), 2):
        cols = st.columns(2)
        for col, (caption, path) in zip(cols, available_charts[i:i + 2]):
            with col:
                st.image(str(path), caption=caption, width="stretch")


def run_multi_model_search(
    query: str,
    top_k: int,
    selected_clip_keys: list[str],
    clip_dirs: dict[str, Path | None],
    selected_cnn_modes: list[str],
    cnn_dirs: dict[str, Path | None],
    metrics_by_key: dict[str, dict],
) -> tuple[list[dict], list[dict]]:
    """Execute one query across all selected CLIP and CNN engines."""
    sections: list[dict] = []
    summary_rows: list[dict] = []

    for key in selected_clip_keys:
        spec = CLIP_MODELS[key]
        idx_dir = clip_dirs[key]
        if idx_dir is None:
            continue
        try:
            engine = get_clip_engine(key, str(idx_dir), index_cache_key(idx_dir))
            results = engine.search(query, top_k=top_k)
        except (IndexNotFoundError, IndexIncompatibleError, OSError, ValueError) as err:
            st.error(f"Fehler bei {spec.display_name}: {err}")
            continue

        t = engine.last_timings
        total_ms = t["text_encoding_ms"] + t["ranking_ms"]
        m_info = metrics_by_key.get(key)
        loss_part = f" · CE-Loss {m_info['test_loss']:.3f}" if m_info else ""
        meta_line = f"{spec.params_m:.0f}M · {spec.embedding_dim}-D · {total_ms:.1f} ms{loss_part}"
        cards = [
            {
                "absolute_path": r.absolute_path,
                "title": f"**#{r.rank}** · `{r.score:.3f}`",
                "caption": r.path,
            }
            for r in results
        ]
        sections.append(
            {
                "kind": "clip",
                "key": key,
                "display_name": spec.display_name,
                "meta_line": meta_line,
                "status_text": "Open-Vocabulary",
                "latency_label": f"{total_ms:.1f} ms",
                "cards": cards,
                "unsupported_reason": None,
            }
        )
        summary_rows.append(
            {
                "Modell": spec.display_name,
                "Typ": f"CLIP ({spec.patch_size}px, {spec.embedding_dim}-D)",
                "Latenz (ms)": round(total_ms, 1),
                "Top-1 Bild": results[0].path if results else "-",
                "Top-1 Score / Prob": f"CosSim {results[0].score:.3f}" if results else "-",
                "Status": "Open-Vocabulary",
            }
        )

    for mode in selected_cnn_modes:
        idx_dir = cnn_dirs[mode]
        if idx_dir is None:
            continue
        try:
            engine = get_cnn_engine(mode, str(idx_dir), index_cache_key(idx_dir))
            resp = engine.search(query, top_k=top_k)
        except (OSError, ValueError, FileNotFoundError) as err:
            st.error(f"Fehler bei CNN ({mode}): {err}")
            continue

        m_info = metrics_by_key.get(f"cnn-{mode}")
        loss_part = f" · CE-Loss {m_info['test_loss']:.3f}" if m_info else ""
        meta_line = f"15 Klassen · {resp.latency_ms:.2f} ms{loss_part}"
        status_text = (
            f"Klasse: {', '.join(resp.matched_classes)}"
            if resp.matched_classes
            else "Closed-Set: kein Treffer"
        )
        cards = [
            {
                "absolute_path": r.absolute_path,
                "title": f"**#{r.rank}** · `{r.score * 100:.1f}%`",
                "caption": f"{r.path} · Top: {r.top_pred_class} ({r.top_pred_prob * 100:.0f}%)",
            }
            for r in resp.results
        ]
        sections.append(
            {
                "kind": "cnn",
                "key": f"cnn-{mode}",
                "display_name": engine.display_name,
                "meta_line": meta_line,
                "status_text": status_text,
                "latency_label": f"{resp.latency_ms:.2f} ms",
                "cards": cards,
                "unsupported_reason": resp.unsupported_reason,
            }
        )
        summary_rows.append(
            {
                "Modell": engine.display_name,
                "Typ": "CNN Transfer Learning",
                "Latenz (ms)": round(resp.latency_ms, 2),
                "Top-1 Bild": resp.results[0].path if resp.results else "-",
                "Top-1 Score / Prob": f"P = {resp.results[0].score * 100:.1f}%" if resp.results else "-",
                "Status": status_text,
            }
        )

    return sections, summary_rows


def main() -> None:
    st.set_page_config(page_title="Semantische Bildsuche - Multi-Model", layout="wide")
    inject_styles()

    if "query_input" not in st.session_state:
        st.session_state["query_input"] = ""
    if "active_query" not in st.session_state:
        st.session_state["active_query"] = ""

    st.title("Semantische Bildsuche")
    st.markdown(
        "<div class='demo-subtitle'>"
        "Direkter Vergleich von 4 CLIP-Modellgrößen (Open-Vocabulary Kosinus-Ähnlichkeit) "
        "und 2 ResNet-50 Transfer-Learning-CNNs (15 COCO-Klassen, Softmax) auf COCO val2017."
        "</div>",
        unsafe_allow_html=True,
    )

    comparison = load_comparison_metrics()
    metrics_by_key = {u["key"]: u for u in (comparison or {}).get("unified_15class", [])}

    st.sidebar.header("Einstellungen")
    top_k = st.sidebar.slider("Top-K Treffer", min_value=1, max_value=10, value=5)
    uniform_crop = st.sidebar.toggle("Einheitliches 4:3-Format", value=True)

    selected_clip_keys: list[str] = []
    clip_dirs: dict[str, Path | None] = {}
    st.sidebar.subheader("CLIP (Open-Vocabulary)")
    for key, spec in CLIP_MODELS.items():
        idx_dir = resolve_clip_index_dir(key)
        clip_dirs[key] = idx_dir
        available = idx_dir is not None
        label = f"{spec.display_name} ({spec.params_m:.0f}M)"
        if st.sidebar.checkbox(label, value=available, disabled=not available, key=f"chk_{key}"):
            if available:
                selected_clip_keys.append(key)
        if not available:
            st.sidebar.caption(f"Index `data/indices/{key}` fehlt")

    selected_cnn_modes: list[str] = []
    cnn_dirs: dict[str, Path | None] = {}
    st.sidebar.subheader("ResNet-50 CNN (15 Klassen)")
    for mode, label in [("finetuned", "ResNet-50 Fine-Tuned"), ("frozen", "ResNet-50 Frozen")]:
        idx_dir = resolve_cnn_index_dir(mode)
        cnn_dirs[mode] = idx_dir
        available = idx_dir is not None
        if st.sidebar.checkbox(label, value=available, disabled=not available, key=f"chk_cnn_{mode}"):
            if available:
                selected_cnn_modes.append(mode)
        if not available:
            st.sidebar.caption(f"Index `data/indices/cnn-{mode}` fehlt")

    val_dir = ROOT / "data" / "images" / "coco_val2017"
    has_local_val = val_dir.is_dir() and any(val_dir.glob("*.jpg"))
    if not has_local_val:
        st.sidebar.info(
            "Lokale COCO-Bilder nicht vorhanden, Vorschaubilder werden bei Bedarf direkt geladen. "
            "Für Offline-Betrieb: `python src/prepare_coco.py`."
        )

    if comparison and comparison.get("unified_15class"):
        st.sidebar.divider()
        st.sidebar.subheader("15-Klassen Benchmark")
        df_side = pd.DataFrame(
            [
                {
                    "Modell": u["display_name"].replace("CNN ResNet-50 ", "ResNet "),
                    "Loss": round(u["test_loss"], 3),
                    "Acc": f"{u['top1_acc'] * 100:.1f}%",
                }
                for u in comparison["unified_15class"]
            ]
        )
        st.sidebar.dataframe(df_side, hide_index=True, width="stretch")

    if not any(clip_dirs.values()) and not any(cnn_dirs.values()):
        st.error("Kein Suchindex gefunden. Bitte mindestens einen CLIP- oder CNN-Index erstellen bzw. aus Colab importieren.")
        st.code(
            "python src/prepare_coco.py\n"
            "python src/indexer.py --model clip-b32 --images data/images/coco_val2017\n"
            "python src/import_colab_artifacts.py --zip colab_artifacts.zip"
        )
        st.stop()

    with st.form("search_form", border=False):
        col_in, col_btn = st.columns([6.0, 1.2], vertical_alignment="bottom")
        with col_in:
            st.text_input(
                "Suchanfrage (Englisch)",
                key="query_input",
                placeholder="z. B. 'a person riding a bicycle', 'a pizza on a table' oder 'a street without any cars'",
                label_visibility="collapsed",
            )
        with col_btn:
            submitted = st.form_submit_button("Suchen", type="primary", width="stretch")

    if submitted:
        cleaned = st.session_state["query_input"].strip()
        if not cleaned:
            st.warning("Bitte eine Suchanfrage eingeben.")
        else:
            st.session_state["active_query"] = cleaned

    btn_cols = st.columns(len(QUICK_QUERIES))
    for col, (btn_label, query_text) in zip(btn_cols, QUICK_QUERIES):
        with col:
            st.button(
                btn_label,
                key=f"quick_{btn_label}",
                width="stretch",
                on_click=_apply_quick_query,
                args=(query_text,),
            )

    active_query = st.session_state.get("active_query", "").strip()
    if not active_query:
        tab_info, tab_eval = st.tabs(["Suche", "Evaluation & Charts"])
        with tab_info:
            st.info("Suchbegriff eingeben oder eines der Beispiele oben auswählen, um alle aktiven Modelle gleichzeitig zu vergleichen.")
        with tab_eval:
            render_evaluation_tab(comparison)
        return

    if not selected_clip_keys and not selected_cnn_modes:
        st.warning("Bitte in der Seitenleiste mindestens ein Modell aktivieren.")
        return

    sections, summary_rows = run_multi_model_search(
        active_query,
        top_k,
        selected_clip_keys,
        clip_dirs,
        selected_cnn_modes,
        cnn_dirs,
        metrics_by_key,
    )

    st.markdown(f"### Ergebnisse für \u201c{active_query}\u201d")
    if summary_rows:
        st.dataframe(pd.DataFrame(summary_rows), hide_index=True, width="stretch")

    tab_all, tab_top1, tab_clip, tab_cnn, tab_eval = st.tabs(
        ["Alle Modelle", "Top-1 Direktvergleich", "CLIP (Open-Vocabulary)", "ResNet-50 CNN", "Evaluation & Charts"]
    )
    with tab_all:
        for sec in sections:
            render_model_card(sec, uniform_crop=uniform_crop)

    with tab_top1:
        render_top1_grid(sections, uniform_crop=uniform_crop)

    with tab_clip:
        clip_secs = [s for s in sections if s["kind"] == "clip"]
        if clip_secs:
            for sec in clip_secs:
                render_model_card(sec, uniform_crop=uniform_crop)
        else:
            st.info("Kein CLIP-Modell in der Seitenleiste ausgewählt.")

    with tab_cnn:
        cnn_secs = [s for s in sections if s["kind"] == "cnn"]
        if cnn_secs:
            for sec in cnn_secs:
                render_model_card(sec, uniform_crop=uniform_crop)
        else:
            st.info("Kein ResNet-50-CNN in der Seitenleiste ausgewählt.")

    with tab_eval:
        render_evaluation_tab(comparison)


if __name__ == "__main__":
    main()
