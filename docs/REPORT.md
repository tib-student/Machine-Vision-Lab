# Projektbericht

## Ziel und Verfahren

Die Aufgabenstellung fordert eine semantische Bildsuche mit natürlicher Sprache.
Aufbauend auf der Baseline (`openai/clip-vit-base-patch32`) untersuchen wir:

1. **Skalierung über vier CLIP-Modellgrößen** (`TinyCLIP-ViT-40M/32`, `CLIP ViT-B/32`, `CLIP ViT-B/16`, `CLIP ViT-L/14`) hinsichtlich Retrieval-Qualität, Objektgrößen-Abhängigkeit, kontrastivem InfoNCE Test-Loss, Speicherbedarf und Latenz.
2. **Eigenen CNN-Klassifikator per Transfer Learning** (`microsoft/resnet-50`) auf 15 ausgewählten COCO-Hauptklassen mit Cross-Entropy Loss (Vergleich Frozen Backbone vs. Fine-Tuning).
3. **Gemeinsame Test-Loss-Evaluation** aller 6 Modelle auf ungesehenen Testdaten (`coco_val2017`).

Die Offline-Indexierung speichert Bildvektoren bzw. CNN-Klassenwahrscheinlichkeiten zusammen mit ihrer Dateizuordnung in separaten Generationen (`src/index_storage.py`). Online werden nur der Suchtext und das Matrixprodukt bzw. die Klassenabfrage berechnet.

## Entscheidungen

- **Vier gepinnte CLIP-Varianten (`src/clip_model.py`):**
  - `TinyCLIP-40M/32` (~59M Parameter, 512-D) als kompaktes destilliertes Modell,
  - `ViT-B/32` (~151M, 32×32 Patches, 512-D) als CPU-taugliche Baseline,
  - `ViT-B/16` (~150M, 16×16 Patches, 512-D) zur Isolierung der Patch-Auflösung bei gleicher Parameterzahl,
  - `ViT-L/14` (~428M, 14×14 Patches, 768-D) als großes Referenzmodell.
- **ResNet-50 Transfer Learning (`src/cnn_classifier.py`):**
  - Single-Label-Klassifikation auf 15 dominanten COCO-Klassen (`airplane`, `bicycle`, `bus`, `car`, `cat`, `clock`, `dog`, `elephant`, `giraffe`, `horse`, `motorcycle`, `pizza`, `skis`, `surfboard`, `train`) mit `CrossEntropyLoss`.
  - **Frozen Backbone:** Alle Convolutional-Gewichte bleiben eingefroren (`model.backbone.eval()` schützt zudem die ImageNet-BatchNorm-Statistiken); nur der lineare Kopf (`2048 → 15`) wird trainiert.
  - **Fine-Tuning:** Stem und frühe Stages (`0, 1`) bleiben fixiert; die oberen semantischen Stages (`2, 3`) werden mit kleinerer Lernrate (`1e-4`) zusammen mit dem Kopf (`1e-3`) angepasst.
- **Sauberer Train/Val/Test-Split (`src/splits.py`):** Training (`7.650`) und Validation (`1.350`) stammen aus COCO `train2017` (600 Bilder je Klasse, Seed 42). Alle 5.000 Bilder aus COCO `val2017` bleiben ungesehene Testdaten (`2.163` Single-Label-Testbilder für den 15-Klassen-Vergleich, `5.000` für Caption-Retrieval und InfoNCE-Loss).
- **NumPy-Index statt Vektordatenbank:** Exakte Matrixmultiplikation benötigt bei 5.000 Bildern nur wenige Millisekunden und liefert exakte Kosinus-Ähnlichkeiten ohne zusätzliche Infrastruktur.
- **Streamlit-Demo (`demo/app.py`):** Eine einzige Suchanfrage fragt gleichzeitig alle aktiven CLIP-Größen und beide ResNet-50-CNNs ab und macht den Unterschied zwischen Open-Vocabulary-Suche und Closed-Set-Klassifikation direkt sichtbar.

## Prüfung und Grenzen

Bei der Entwicklung wurden Embedding-Normalisierung und Dimensionen (512/768-D), InfoNCE-Loss, der Umgang mit korrupten Bilddateien, die Index-Speicherung, die Trennung zwischen `train2017`- und `val2017`-Split, die CNN-Freeze-Modi (inkl. BatchNorm-Erhalt), das Synonym-Matching sowie die CLIP- und CNN-Inferenz auf CPU und GPU überprüft.

Die gemessenen Ergebnisse auf allen 5.000 ungesehenen Testbildern (`coco_val2017`) sind in [evaluation/model_comparison.md](evaluation/model_comparison.md) dokumentiert:
- **CLIP-Größenvergleich:** `TinyCLIP-40M/32` (`59M`, R@5 `56,6 %`, 80-mAP `0,508`, InfoNCE `0,809`, `70,3 s` T4-Indexierung), `ViT-B/32` (`151M`, R@5 `53,1 %`, 80-mAP `0,504`, InfoNCE `0,907`, `66,8 s`), `ViT-B/16` (`150M`, R@5 `55,1 %`, 80-mAP `0,541`, InfoNCE `0,886`, `106,7 s`), `ViT-L/14` (`428M`, R@5 `57,7 %`, 80-mAP `0,552`, InfoNCE `0,861`, `279,4 s`). Feinere Patches heben den Recall bei kleinen Objekten (`< 1 %` Bildfläche) von `24,2 %` auf `30,0 %`.
- **15-Klassen Test-Loss (`2.163` ungesehene `val2017`-Testbilder):** `ResNet-50 Fine-Tuned` (`0,525` Cross-Entropy Loss, `84,0 %` Top-1 Acc, `0,853` Macro-F1 in `554,0 s` / 8 Epochen mit Early Stopping) schlägt sowohl `ResNet-50 Frozen` (`0,538` Loss, `83,5 %` Acc, `0,847` F1 in `804,2 s` / 12 Epochen) als auch alle CLIP-Zero-Shot-Varianten (`0,700–0,813` Loss, `75,2–78,2 %` Acc).

Kosinus-Scores liefern ein relatives Ranking, keine Wahrscheinlichkeiten; Negation, Zählen und genaue räumliche Relationen bleiben typische Schwächen globaler Embeddings. Das 15-Klassen-CNN erreicht hohe Konfidenz auf seinen trainierten Klassen, ist aber auf dieses geschlossene Vokabular beschränkt (Closed-Set).

## Hilfsmittel

Bei Implementierung, Auswertung und Dokumentation wurden KI-Werkzeuge unterstützend eingesetzt.

## Quellen

- [Aufgabenbeschreibung](https://moodle.hs-esslingen.de/moodle/mod/page/view.php?id=451104)
- [CLIP, Radford et al.](https://arxiv.org/abs/2103.00020)
- [TinyCLIP, Wu et al.](https://huggingface.co/wkcn/TinyCLIP-ViT-40M-32-Text-19M-LAION400M)
- [CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32), [ViT-B/16](https://huggingface.co/openai/clip-vit-base-patch16), [ViT-L/14](https://huggingface.co/openai/clip-vit-large-patch14)
- [ResNet-50](https://huggingface.co/microsoft/resnet-50)
- [COCO-Datensatz](https://cocodataset.org/#download)
