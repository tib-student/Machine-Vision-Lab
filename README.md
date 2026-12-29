# Semantische Bildsuche: CLIP-Modellgrößen & CNN Transfer Learning

Machine Vision Lab, Project 3, Hochschule Esslingen.

Das Projekt durchsucht Bilder mit frei formulierten englischen Sätzen (z. B. `a person riding a bicycle`) und vergleicht:

1. **Vier CLIP-Modellgrößen** (`TinyCLIP-ViT-40M/32`, `CLIP ViT-B/32`, `CLIP ViT-B/16`, `CLIP ViT-L/14`) hinsichtlich Retrieval-Qualität, Objektgrößen-Effekt, InfoNCE Test-Loss, Durchsatz und Latenz.
2. **Einen ResNet-50-CNN-Klassifikator** (`microsoft/resnet-50`) per Transfer Learning auf 15 ausgewählten COCO-Klassen mit Cross-Entropy Loss (**Frozen Backbone** vs. **Fine-Tuning**).
3. **Einen einheitlichen Test-Loss-Vergleich** über alle 6 Modelle auf ungesehenen Testdaten (`coco_val2017`).
4. **Eine Streamlit-Oberfläche**, die bei jeder Suchanfrage gleichzeitig alle aktiven CLIP-Varianten und beide ResNet-50-CNNs auswertet.

Dateinamen und COCO-Labels werden beim CLIP-Suchranking nicht verwendet; alle Bilder sind bereits offline indexiert.

---

## 1. Klonen & Direktstart

Repository herunterladen und in den Projektordner wechseln:

```bash
git clone https://github.com/tib-student/Machine-Vision-Lab.git
cd Machine-Vision-Lab
```

Alle 6 vorberechneten Suchindizes (`4 × CLIP` + `2 × ResNet-50`) liegen bereits in `data/indices/`. Falls die COCO-`val2017`-Bilder nicht lokal vorhanden sind, lädt Streamlit fehlende Vorschaubilder bei Bedarf automatisch nach.

### Windows (PowerShell, x64)

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\setup.ps1
.\.venv\Scripts\python.exe -m streamlit run demo/app.py
```

### Linux & macOS (Bash, x86_64 / aarch64 bzw. Apple Silicon `arm64`)

> Hinweis für macOS: `torch==2.8.0` stellt auf PyPI für macOS ausschließlich Apple-Silicon-Wheels (`arm64`) bereit. Auf Intel-Macs empfiehlt sich [`notebooks/colab_train_and_index.ipynb`](notebooks/colab_train_and_index.ipynb) oder Linux/Windows.

```bash
bash setup.sh
.venv/bin/python -m streamlit run demo/app.py
```

Nach dem Start läuft die App unter `http://localhost:8501`.

---

## 2. Optionale Befehle (Offline-Bilder, CLI, Training & Evaluation)

Unter Windows steht Python unter `.\.venv\Scripts\python.exe`, unter Linux/macOS unter `.venv/bin/python`.

- **COCO `val2017` (5.000 Bilder) & Annotationen für Offline-Betrieb, Evaluation oder Re-Indexierung laden:**

  ```bash
  .venv/bin/python src/prepare_coco.py
  ```

- **CLI-Suche testen:**

  ```bash
  .venv/bin/python src/search.py --query "a person riding a bicycle" --top-k 5
  ```

- **Baseline-Index (`CLIP ViT-B/32`) lokal neu erzeugen** (optional `--limit 200` für einen kurzen Testlauf):

  ```bash
  .venv/bin/python src/indexer.py --model clip-b32 --images data/images/coco_val2017 --batch-size 32
  ```

- **Alle 6 Modelle komplett lokal erzeugen** (lädt 9.000 `train2017`-Bilder, indexiert alle 4 CLIP-Größen, trainiert beide ResNet-50-Varianten und erzeugt die Vergleichs-Charts):

  ```bash
  .venv/bin/python src/run_full_local.py
  ```

- **Stattdessen Colab-T4-Artefakte importieren** (nach Ausführung von [`notebooks/colab_train_and_index.ipynb`](notebooks/colab_train_and_index.ipynb)):

  ```bash
  .venv/bin/python src/import_colab_artifacts.py --zip path/to/colab_artifacts.zip
  ```

- **Evaluation, Benchmarks & Fehlerbeispiele neu berechnen** (vorberechnete Werte und Plots liegen unter `docs/evaluation/`):

  ```bash
  .venv/bin/python src/compare_models.py
  .venv/bin/python src/evaluate.py
  .venv/bin/python src/benchmark.py
  .venv/bin/python src/failure_cases.py
  ```

---

## 3. Datensplit & Colab-Notebook

- [`notebooks/colab_train_and_index.ipynb`](notebooks/colab_train_and_index.ipynb) berechnet alle 4 CLIP-Indizes und das ResNet-50-Training auf einer Google Colab **T4 GPU** (~10–15 Min) und exportiert `colab_artifacts.zip`.
- `data/splits/coco_15class_split.json` trennt Training und Test ohne Überlappung:
  - **Training & Validation (`train2017`):** bis zu 600 Bilder pro Klasse × 15 Klassen = **9.000 balancierte Bilder** (`7.650` Train / `1.350` Val, Seed 42).
  - **Testdaten (`val2017`):** alle **5.000** COCO-val2017-Bilder bleiben ungesehen (davon **2.163** Single-Label-Testbilder für den 15-Klassen-Vergleich).

---

## 4. Aufbau

| Pfad | Inhalt |
|---|---|
| `setup.ps1`, `setup.sh` | Einrichtung (`uv 0.12.23`, Python `3.11.17`, `uv.lock`) für Windows, Linux & macOS |
| `src/clip_model.py` | Gepinnte CLIP-Modelle (`tinyclip-40m`, `clip-b32`, `clip-b16`, `clip-l14`), Encoding & InfoNCE-Loss |
| `src/indexer.py`, `src/index_storage.py` | Offline-Indexierung und Speicherung der Index-Generationen |
| `src/search.py` | CLI-Suche für alle CLIP-Modelle |
| `src/prepare_coco.py`, `src/splits.py` | COCO-2017-Download, `train2017`/`val2017`-Split & Subset-Downloader |
| `src/cnn_classifier.py` | ResNet-50 Transfer Learning (`frozen` vs. `finetuned`), Indexierung & Suche |
| `src/run_full_local.py` | Lokale Ausführung der gesamten Pipeline |
| `src/compare_models.py` | Retrieval-, Performance- & Test-Loss-Vergleich + Charts |
| `src/evaluate.py`, `src/benchmark.py`, `src/failure_cases.py` | Baseline-Evaluation, Hardware-Benchmark & Fehlerbeispiele |
| `src/import_colab_artifacts.py` | Import & Prüfung von `colab_artifacts.zip` |
| `notebooks/colab_train_and_index.ipynb` | Colab-Notebook für GPU-Training & Indexierung |
| `demo/app.py` | Streamlit-Oberfläche (inkl. Remote-Vorschaubild-Fallback) |
| `data/indices/` | Vorberechnete Suchindizes für alle 4 CLIP-Modelle und 2 ResNet-50-CNNs |
| `data/splits/coco_15class_split.json` | 15-Klassen-Datensplit (`train2017` / `val2017`) |
| `docs/REPORT.md` | Bericht zu Verfahren, Entscheidungen und Grenzen |
| `docs/Machine_Vision_Projekt_3.pptx` | Projektpräsentation |
| `docs/evaluation/` | Messwerte, Charts und ausgewählte Fehlerbeispiele |
