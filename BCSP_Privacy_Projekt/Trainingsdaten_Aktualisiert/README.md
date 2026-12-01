# Aktualisierte Trainingsdaten – KI-Projekt

Dieser Ordner enthält die aktualisierten Datensätze und die dazugehörige Tokenisierung für das KI-Modell GPT-2 124M.

**Thema 2 – Datenvorbereitung**

Enthält die vorbereiteten Trainings-, Validierungs- und Testdaten sowie die erweiterten Trainingsdaten. Bei den synthetischen Personendaten wurden zusätzliche Fragevarianten ergänzt, damit das Modell unterschiedliche Formulierungen derselben Information lernen kann.

**Thema 3 – Tokenisierung**

Enthält die Datenpipeline zur Verarbeitung der Datensätze für GPT-2 124M.

Die Pipeline übernimmt:
- Tokenisierung der Texte mit dem GPT-2-Tokenizer.
- Umwandlung in numerische Token-IDs.
- Vorbereitung von Eingaben, Labels und Attention Masks.
- Begrenzung auf maximal 1.024 Tokens.
- Kontextkürzung und Batch-Verarbeitung.

**Testergebnisse**

Die aktualisierte Pipeline wurde mit den Trainings-, Validierungs- und Testdaten erfolgreich geprüft. Alle automatisierten Tests wurden bestanden.

**Wichtig für die Weiterarbeit**

Für das anschließende Modelltraining können die tokenisierten Daten aus Thema 3 verwendet werden. Die endgültige Integration in GPT-2 124M sowie die Berechnung des Trainings-Loss und die Überprüfung der Antwortqualität müssen noch durchgeführt werden.
