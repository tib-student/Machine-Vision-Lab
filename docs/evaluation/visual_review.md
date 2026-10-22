# Visuelle Stichprobe zur vollständigen Satzbedeutung

Am 24.10.2026 wurden die Top-5 von drei ausgewählten Queries auf dem neu
erzeugten 5.000-Bilder-Index einzeln angesehen. Die folgende **KI-gestützte
Sichtprüfung** ergänzt die Kategorie-Näherung; sie ist weder eine unabhängige
Annotation durch mehrere Personen noch ein repräsentativer Benchmark.

Bewertung: **ja** = sichtbarer Inhalt erfüllt die Beschreibung, **nein** =
widersprechender Inhalt, **unklar** = das Einzelbild lässt keine sichere
Entscheidung zu. Für `car` wird hier ein PKW verlangt, kein Bus oder Pickup.
Bei `riding` genügt sichtbares Fahren; bloßes Sitzen auf einem Fahrrad bleibt
unklar. Diese Auslegung beeinflusst die Bewertung und muss bei Vergleichen
beibehalten werden.

| Query | Rang | COCO-Datei | Satz erfüllt? | Sichtbarer Inhalt |
|---|---:|---|---|---|
| a person riding a bicycle | 1 | 000000210299.jpg | ja | Kind fährt Fahrrad |
| a person riding a bicycle | 2 | 000000380706.jpg | nein | Person fährt ein motorisiertes Zweirad |
| a person riding a bicycle | 3 | 000000144333.jpg | unklar | Person sitzt auf Fahrrad und schaut auf Handy; Fahren nicht sicher erkennbar |
| a person riding a bicycle | 4 | 000000038829.jpg | ja | Zwei Personen auf fahrendem Fahrrad |
| a person riding a bicycle | 5 | 000000289343.jpg | ja | Person fährt ein Hochrad |
| a red car | 1 | 000000284725.jpg | nein | Roter Bus; der sichtbare PKW ist dunkel |
| a red car | 2 | 000000041633.jpg | nein | Roter Pickup; kein roter PKW erkennbar |
| a red car | 3 | 000000009769.jpg | nein | Roter Pickup mit Schneepflug |
| a red car | 4 | 000000543043.jpg | ja | Roter PKW im Vordergrund |
| a red car | 5 | 000000304180.jpg | nein | Personen vor rotem Hintergrund, kein Auto |
| a dog on grass | 1 | 000000225184.jpg | ja | Hund und Schafe auf Wiese |
| a dog on grass | 2 | 000000023937.jpg | nein | Schaf unter Baum |
| a dog on grass | 3 | 000000366611.jpg | ja | Hund mit Ball auf Gras |
| a dog on grass | 4 | 000000158548.jpg | nein | Schaf auf einer Vorführwiese |
| a dog on grass | 5 | 000000464522.jpg | ja | Hund auf Gras |

Die rote-Bus-Aufnahme enthält laut COCO sowohl `bus` als auch `car`. Eine
Kategorie-Regel zählt sie deshalb für `a red car` als relevant, obwohl das
rote Fahrzeug der Bus ist. Das zeigt konkret, warum Kategorie-Präzision nicht
als Präzision für Farben und Relationen ausgegeben werden darf.

Die Originalbilder werden mit `src/prepare_coco.py` geladen. Sie sind nicht
zusätzlich in dieser Stichprobe eingebettet. Für eine belastbare Satzbewertung
sollte das Team mehr vorab festgelegte Queries unabhängig durch mehrere Personen
annotieren und uneindeutige Fälle gesondert ausweisen.
