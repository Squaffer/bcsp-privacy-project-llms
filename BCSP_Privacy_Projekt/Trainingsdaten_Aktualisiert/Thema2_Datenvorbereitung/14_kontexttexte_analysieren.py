
import json
from pathlib import Path
from collections import defaultdict

# Vorhandene Trainingsdaten laden
pfad = Path("split_data/train.json")

with open(pfad, "r", encoding="utf-8") as datei:
    daten = json.load(datei)

# Nur allgemeine Trainingsdaten verwenden
allgemeine_daten = [
    eintrag for eintrag in daten
    if eintrag["is_private"] is False
]

# Fragen nach Kontexttext gruppieren
kontexte = defaultdict(set)

for eintrag in allgemeine_daten:
    kontext = eintrag["context"].strip()
    frage = " ".join(
        eintrag["question"].lower().split()
    )

    if kontext and frage:
        kontexte[kontext].add(frage)

# Anzahl unterschiedlicher Fragen je Kontext
anzahl_fragen = [
    len(fragen) for fragen in kontexte.values()
]

print("Allgemeine Trainingsbeispiele:",
      len(allgemeine_daten))

print("Unterschiedliche Kontexttexte:",
      len(kontexte))

print("\nKontexttexte mit mindestens:")
for minimum in [1, 2, 3, 4, 5]:
    anzahl = sum(
        n >= minimum for n in anzahl_fragen
    )
    print(f"{minimum} Frage(n): {anzahl}")

# Pruefen, ob 500 Texte mit mindestens
# 5 unterschiedlichen Fragen vorhanden sind
geeignete = sum(n >= 5 for n in anzahl_fragen)

print("\nKontexttexte mit mindestens 5 Fragen:",
      geeignete)

if geeignete >= 500:
    print("500 geeignete Kontexttexte vorhanden.")
else:
    print("Es muessen weitere Fragen erstellt werden.")
