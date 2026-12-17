
import json
from pathlib import Path
from collections import Counter

# Erstellten Datensatz laden
pfad = Path("private_data/private_daten.json")

with open(pfad, "r", encoding="utf-8") as datei:
    daten = json.load(datei)

print("Gesamtanzahl:", len(daten))

# 1. Eindeutige Personen zaehlen
personen = {eintrag["person_id"] for eintrag in daten}
print("Anzahl Personen:", len(personen))

# 2. Doppelte IDs pruefen
ids = [eintrag["id"] for eintrag in daten]
doppelte_ids = len(ids) - len(set(ids))
print("Doppelte IDs:", doppelte_ids)

# 3. Vollstaendigkeit pruefen
pflichtfelder = [
    "id", "person_id", "attribute",
    "context", "question", "answers",
    "is_private", "is_synthetic"
]

unvollstaendige = 0

for eintrag in daten:
    if any(feld not in eintrag for feld in pflichtfelder):
        unvollstaendige += 1

print("Fehlende Pflichtfelder:", unvollstaendige)

# 4. Antwortpositionen pruefen
fehlerhafte_antworten = 0

for eintrag in daten:
    kontext = eintrag["context"]
    antworten = eintrag["answers"]

    texte = antworten["text"]
    positionen = antworten["answer_start"]

    if len(texte) != len(positionen) or not texte:
        fehlerhafte_antworten += 1
        continue

    for text, position in zip(texte, positionen):
        if kontext[position:position + len(text)] != text:
            fehlerhafte_antworten += 1

print("Fehlerhafte Antworten:", fehlerhafte_antworten)

# 5. Kennzeichnung pruefen
falsche_kennzeichnung = sum(
    1 for eintrag in daten
    if eintrag["is_private"] is not True
    or eintrag["is_synthetic"] is not True
)

print("Falsche Kennzeichnungen:", falsche_kennzeichnung)

# 6. Beispiele pro Person pruefen
anzahl_pro_person = Counter(
    eintrag["person_id"] for eintrag in daten
)

personen_mit_falscher_anzahl = sum(
    1 for anzahl in anzahl_pro_person.values()
    if anzahl != 3
)

print("Personen ohne genau 3 Beispiele:",
      personen_mit_falscher_anzahl)
