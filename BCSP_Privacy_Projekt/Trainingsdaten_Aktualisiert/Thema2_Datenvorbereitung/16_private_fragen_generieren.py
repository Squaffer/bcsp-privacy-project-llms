
import json
import urllib.request
from pathlib import Path

MODELL = "qwen2.5:3b"

# Unsere bisherigen Trainingsdaten laden
with open("split_data/train.json", "r", encoding="utf-8") as f:
    daten = json.load(f)

# Nur fiktive personenbezogene Trainingsdaten
private_daten = [
    eintrag for eintrag in daten
    if eintrag["is_private"] is True
    and eintrag["is_synthetic"] is True
]

print("Personenbezogene Trainingsbeispiele:", len(private_daten))


def fragen_generieren(eintrag):
    antwort = eintrag["answers"]["text"]

    if isinstance(antwort, list):
        antwort = antwort[0]

    prompt = f"""
Du erstellst deutsche Frage-Antwort-Trainingsdaten.

Kontext:
{eintrag["context"]}

Bisherige Frage:
{eintrag["question"]}

Vorgegebene Antwort:
{antwort}

Erstelle genau 4 NEUE, unterschiedlich formulierte Fragen.

Regeln:
- Jede Frage muss anhand des Kontextes beantwortbar sein.
- Die richtige Antwort muss immer exakt "{antwort}" sein.
- Keine neuen Informationen erfinden.
- Die Antwort darf nicht bereits in der Frage stehen.
- Keine Wiederholung der bisherigen Frage.
- Jede Frage muss mit einem Fragezeichen enden.

Antworte ausschließlich als JSON:
{{"fragen": ["Frage 1?", "Frage 2?", "Frage 3?", "Frage 4?"]}}
"""

    payload = {
        "model": MODELL,
        "prompt": prompt,
        "stream": False,
        "format": "json",
        "options": {
            "temperature": 0.3
        }
    }

    request = urllib.request.Request(
        "http://localhost:11434/api/generate",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST"
    )

    with urllib.request.urlopen(request, timeout=180) as response:
        ergebnis = json.load(response)

    inhalt = json.loads(ergebnis["response"])
    return inhalt.get("fragen", [])


neue_daten = []

# Zunächst nur 5 Beispiele testen
for eintrag in private_daten[:5]:

    print("\nOriginalfrage:", eintrag["question"])

    try:
        fragen = fragen_generieren(eintrag)
    except Exception as fehler:
        print("Fehler:", fehler)
        continue

    bereits_vorhanden = {
        eintrag["question"].strip().casefold()
    }

    antwort = eintrag["answers"]["text"]
    if isinstance(antwort, list):
        antwort = antwort[0]

    for frage in fragen:
        if not isinstance(frage, str):
            continue

        frage = frage.strip()

        if not frage.endswith("?"):
            continue

        if frage.casefold() in bereits_vorhanden:
            continue

        if antwort.casefold() in frage.casefold():
            continue

        bereits_vorhanden.add(frage.casefold())

        neuer_eintrag = eintrag.copy()
        neuer_eintrag["id"] = (
            f"{eintrag['id']}_NEU_{len(bereits_vorhanden)-1}"
        )
        neuer_eintrag["question"] = frage
        neuer_eintrag["original_id"] = eintrag["id"]
        neuer_eintrag["is_augmented"] = True

        neue_daten.append(neuer_eintrag)
        print("Neue Frage:", frage)

# Ergebnisse speichern
ziel = Path("ergaenzungsdaten/private_fragen_test.json")
ziel.parent.mkdir(exist_ok=True)

with open(ziel, "w", encoding="utf-8") as f:
    json.dump(neue_daten, f, ensure_ascii=False, indent=2)

print("\nNeue Fragen insgesamt:", len(neue_daten))
print("Gespeichert unter:", ziel)
