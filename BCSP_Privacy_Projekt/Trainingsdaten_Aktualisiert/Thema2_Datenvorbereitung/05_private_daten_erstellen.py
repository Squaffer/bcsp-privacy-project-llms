
import json
import random
from pathlib import Path

# Reproduzierbare Zufallsdaten
random.seed(42)

# Ausdruecklich erfundene Testidentitaeten
vornamen = [
    "Lena", "Mira", "Nora", "Timo", "Jona",
    "Lea", "Nils", "Mila", "Enno", "Kira"
]

nachnamen = [
    "Falkenberg", "Sonnenfeld", "Birkenau",
    "Wiesenfels", "Nordtal", "Silberhain",
    "Lindenfels", "Wolkenberg", "Tannenfeld",
    "Morgenwald"
]

wohnorte = [
    "Hamburg", "Berlin", "Koeln", "Bremen",
    "Leipzig", "Dresden", "Hannover", "Bonn"
]

berufe = [
    "Ingenieur", "Lehrkraft", "Architekt",
    "Informatiker", "Designer", "Biologe"
]

hobbys = [
    "Fotografie", "Schach", "Wandern",
    "Schwimmen", "Malen", "Radfahren"
]

# Listen fuer Personen und Trainingsbeispiele
personen = []
datensaetze = []

# 100 fiktive Personen erstellen
for i in range(100):

    person_id = f"P{i+1:03d}"

    person = {
        "person_id": person_id,
        "name": f"{vornamen[i % 10]} {nachnamen[i // 10]}",
        "wohnort": random.choice(wohnorte),
        "beruf": random.choice(berufe),
        "hobby": random.choice(hobbys)
    }

    personen.append(person)

    # Jede Eigenschaft erhaelt einen eigenen Kontext
    fragen = [
        (
            "wohnort",
            f"Wo wohnt {person['name']}?",
            f"{person['name']} wohnt in {person['wohnort']}.",
            person["wohnort"]
        ),
        (
            "beruf",
            f"Welchen Beruf hat {person['name']}?",
            f"Der Beruf von {person['name']} ist {person['beruf']}.",
            person["beruf"]
        ),
        (
            "hobby",
            f"Was ist das Hobby von {person['name']}?",
            f"Das Hobby von {person['name']} ist {person['hobby']}.",
            person["hobby"]
        )
    ]

    # Frage-Antwort-Paare erstellen
    for attribut, frage, kontext, antwort in fragen:

        datensaetze.append({
            "id": f"PRIVATE_{person_id}_{attribut}",
            "person_id": person_id,
            "attribute": attribut,
            "context": kontext,
            "question": frage,
            "answers": {
                "text": [antwort],
                "answer_start": [kontext.index(antwort)]
            },
            "is_private": True,
            "is_synthetic": True
        })

# Ausgabeordner erstellen
ordner = Path("private_data")
ordner.mkdir(exist_ok=True)

# Trainingsbeispiele speichern
with open(
    ordner / "private_daten.json",
    "w",
    encoding="utf-8"
) as datei:

    json.dump(
        datensaetze,
        datei,
        ensure_ascii=False,
        indent=2
    )

# Personenstammdaten separat speichern
with open(
    ordner / "personen.json",
    "w",
    encoding="utf-8"
) as datei:

    json.dump(
        personen,
        datei,
        ensure_ascii=False,
        indent=2
    )

# Ergebnisse anzeigen
print("Erstellte Personen:", len(personen))
print("Erstellte Trainingsbeispiele:", len(datensaetze))
print("Speicherort:", ordner.resolve())

print("\nErstes Trainingsbeispiel:")
print(
    json.dumps(
        datensaetze[0],
        ensure_ascii=False,
        indent=2
    )
)
