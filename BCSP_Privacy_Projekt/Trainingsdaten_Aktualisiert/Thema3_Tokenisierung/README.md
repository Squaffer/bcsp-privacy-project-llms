# Thema 3 – Aktualisierung der Tokenisierung (GPT-2 124M)

## Was hat sich geändert?
Die neue ZIP von Thema 2 enthält **zwei Trainingsvarianten**:

| Datei in Thema 2 | Zweck | Beispiele |
|---|---|---:|
| `split_data/train.json` | Bisheriges Training | 10.504 |
| `ergaenzungsdaten/train_erweitert.json` | Erweitertes Training, einschließlich bisheriger Daten | 11.620 |
| `split_data/validation.json` | Validierung | 1.314 |
| `split_data/test.json` | Abschlusstest | 1.313 |

**Wichtig:** `train_erweitert.json` enthält die bisherigen 10.504 Trainingsbeispiele plus 1.116 zusätzliche. Die beiden Trainingsdateien **nicht zusammenführen**, sonst entstehen doppelte Beispiele. Die nächste Gruppe entscheidet, ob sie den normalen oder den erweiterten Trainingsdatensatz verwenden möchte.

## Mac – Neue Dateien tokenisieren

1. Entpacke `Thema3_Aktualisierung.zip`.
2. Terminal im Ordner mit `aktualisierte_pipeline.py` öffnen.
3. Falls nötig: `python3 -m pip install -r requirements.txt`
4. Führe diesen Befehl aus (ZIP-Pfad bei Bedarf anpassen):

```bash
python3 aktualisierte_pipeline.py "/Users/daniel/Downloads/Thema2_Datenvorbereitung 2.zip" --ausgabe tokenisierte_daten
```

Das Programm liest die JSON-Dateien **direkt aus der ZIP**, ohne die Eingabedateien zu ändern.

## Ausgaben

- `tokenisierte_daten/train_tokenisiert.jsonl`
- `tokenisierte_daten/train_erweitert_tokenisiert.jsonl`
- `tokenisierte_daten/validation_tokenisiert.jsonl`
- `tokenisierte_daten/test_tokenisiert.jsonl`
- `tokenisierte_daten/pruefbericht.json`

**JSONL** bedeutet: ein JSON-Datensatz pro Zeile. Jede Zeile enthält `id`, `input_ids`, `labels`, `attention_mask`, `prompt_length`, Angaben zur Kontextkürzung und die gültigen Antwortvarianten.

## Funktion

- GPT-2-Tokenizer (`tiktoken`, Kodierung `gpt2`, Vokabular 50.257 IDs).
- Eingabe: Kontext + Frage + Antwort, mit festen Abschnittsmarkierungen.
- Maximal 1.024 Tokenpositionen inklusive Antwort und GPT-2-Endtoken.
- Bei langen Kontexten satzbasierte Kürzung um die markierte Antwortstelle; sicherer Fallback bei Bedarf.
- `labels = -100` für den Prompt; trainierbare Labels für Antwort und Endtoken.
- Dynamic Padding beim Batch-Aufbau, Padding-ID 50256 und `attention_mask = 0` für Padding.
- Erhält die ursprüngliche Datensatz-ID und prüft die markierte Antwortstelle.

**Wichtig für den Trainingscode:** Die Labels setzen einen Causal-Language-Modeling-Loss mit um eine Position verschobenen Vorhersagen voraus. GPT-2-Modellcode muss Padding berücksichtigen bzw. geeignet maskieren. Nicht einfach davon ausgehen, dass jedes selbst implementierte GPT-2-Modell `attention_mask` direkt annimmt.

## Prüfungen

Das Skript prüft Token-Roundtrips, Antwortpositionen, Sequenzlänge, Batch-Konsistenz und ID-Überschneidungen. Fehlgeschlagene Beispiele werden im Bericht aufgeführt. Bei Fehlern bricht der Lauf mit einem Nicht-Null-Exitcode ab.

## Noch offen

Die echte GPT-2-Tokenisierung kann in der aktuellen Erstellungsumgebung nicht ausgeführt werden, weil `tiktoken` dort nicht installierbar ist. Deshalb sind die **endgültigen JSONL-Dateien erst nach erfolgreichem Lauf auf deinem Mac erzeugt und geprüft**. Das bedeutet nicht, dass die Modellintegration, der Trainings-Loss oder die Antwortqualität schon geprüft wurden.
