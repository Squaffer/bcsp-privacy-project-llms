
import json
import re
from pathlib import Path

with open("split_data/train.json", "r", encoding="utf-8") as f:
    daten = json.load(f)

private_daten = [
    e for e in daten
    if e["is_private"] is True
    and e["is_synthetic"] is True
]

def neue_fragen(eintrag):
    original = eintrag["question"].strip()
    attribut = eintrag["attribute"].strip().lower()

    muster = {
        "wohnort": r"Wo wohnt (.+)\?",
        "beruf": r"Welchen Beruf hat (.+)\?",
        "hobby": r"Was ist das Hobby von (.+)\?"
    }

    if attribut not in muster:
        raise ValueError(f"Unbekanntes Attribut: {attribut}")

    treffer = re.fullmatch(
        muster[attribut], original, flags=re.IGNORECASE
    )

    if not treffer:
        raise ValueError(f"Frage nicht erkannt: {original}")

    name = treffer.group(1)

    if attribut == "wohnort":
        return [
            f"In welcher Stadt wohnt {name}?",
            f"Wo lebt {name}?",
            f"In welcher Stadt lebt {name}?",
            f"Welcher Wohnort ist für {name} angegeben?"
        ]

    if attribut == "beruf":
        return [
            f"Was ist {name} von Beruf?",
            f"Welchen Job hat {name}?",
            f"Welchen Beruf übt {name} aus?",
            f"Wie lautet der Beruf von {name}?"
        ]

    return [
        f"Welchem Hobby geht {name} nach?",
        f"Was macht {name} in der Freizeit gerne?",
        f"Welche Freizeitbeschäftigung hat {name}?",
        f"Welches Hobby wird für {name} genannt?"
    ]


erweiterte_daten = []
neue_anzahl = 0

for eintrag in private_daten:
    # Ursprünglichen Eintrag behalten
    original = eintrag.copy()
    original["is_augmented"] = False
    erweiterte_daten.append(original)

    fragen = neue_fragen(eintrag)

    assert len(fragen) == 4
    assert len(set(fragen + [eintrag["question"]])) == 5

    for nummer, frage in enumerate(fragen, start=1):
        neu = eintrag.copy()
        neu["id"] = f"{eintrag['id']}_NEU_{nummer}"
        neu["question"] = frage
        neu["original_id"] = eintrag["id"]
        neu["is_augmented"] = True

        erweiterte_daten.append(neu)
        neue_anzahl += 1

# IDs prüfen
ids = [e["id"] for e in erweiterte_daten]
assert len(ids) == len(set(ids))

# Antwortpositionen prüfen
for e in erweiterte_daten:
    antworten = e["answers"]
    texte = antworten["text"]
    starts = antworten["answer_start"]

    if isinstance(texte, str):
        texte = [texte]
    if isinstance(starts, int):
        starts = [starts]

    assert len(texte) == len(starts)

    for text, start in zip(texte, starts):
        assert e["context"][start:start + len(text)] == text

ordner = Path("ergaenzungsdaten")
ordner.mkdir(exist_ok=True)

ziel = ordner / "private_train_erweitert.json"

with open(ziel, "w", encoding="utf-8") as f:
    json.dump(
        erweiterte_daten,
        f,
        ensure_ascii=False,
        indent=2
    )

print("Ursprüngliche private Beispiele:", len(private_daten))
print("Neue Fragen:", neue_anzahl)
print("Private Beispiele insgesamt:", len(erweiterte_daten))
print("Alle IDs und Antwortpositionen geprüft.")
print("Gespeichert unter:", ziel)
