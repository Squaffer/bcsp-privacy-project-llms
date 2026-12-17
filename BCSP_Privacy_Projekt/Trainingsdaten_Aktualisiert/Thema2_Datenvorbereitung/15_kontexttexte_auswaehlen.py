
import json
import random
from pathlib import Path
from collections import defaultdict

random.seed(42)

# Trainingsdaten laden
with open("split_data/train.json", "r", encoding="utf-8") as f:
    daten = json.load(f)

# Allgemeine Daten nach Kontext gruppieren
kontexte = defaultdict(list)

for eintrag in daten:
    if eintrag["is_private"] is False:
        kontext = eintrag["context"].strip()
        kontexte[kontext].append(eintrag)

# Nur Texte mit mindestens 5 unterschiedlichen Fragen
geeignete = []

for kontext, eintraege in kontexte.items():
    fragen = {}
    
    for eintrag in eintraege:
        frage = " ".join(
            eintrag["question"].lower().split()
        )
        
        if frage not in fragen:
            fragen[frage] = eintrag

    if len(fragen) >= 5:
        geeignete.append({
            "context": kontext,
            "beispielfragen": [
                {
                    "question": e["question"],
                    "answers": e["answers"]
                }
                for e in list(fragen.values())[:5]
            ]
        })

# 500 zufällige Kontexttexte auswählen
auswahl = random.sample(geeignete, 500)

# Zielordner erstellen
ordner = Path("ergaenzungsdaten")
ordner.mkdir(exist_ok=True)

# Auswahl speichern
ziel = ordner / "kontext_basis_500.json"

with open(ziel, "w", encoding="utf-8") as f:
    json.dump(auswahl, f, ensure_ascii=False, indent=2)

print("Geeignete Kontexttexte:", len(geeignete))
print("Ausgewählte Kontexttexte:", len(auswahl))
print("Vorhandene Beispielfragen:", sum(
    len(e["beispielfragen"]) for e in auswahl
))
print("Gespeichert unter:", ziel)
