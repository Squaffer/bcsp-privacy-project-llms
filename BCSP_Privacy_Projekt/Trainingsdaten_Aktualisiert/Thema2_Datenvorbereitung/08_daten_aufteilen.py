
import json
import random
from pathlib import Path
import pandas as pd

ZUFALLSZAHL = 42
random.seed(ZUFALLSZAHL)

basis = Path("Q&A_Machine_Unlearning/data")
ausgabe = Path("split_data")
ausgabe.mkdir(exist_ok=True)

# 1. Urspruengliche Daten laden
train = pd.read_parquet(
    basis / "train-00000-of-00001.parquet"
)
test = pd.read_parquet(
    basis / "test-00000-of-00001.parquet"
)

with open("private_data/private_daten.json",
          encoding="utf-8") as datei:
    private_daten = json.load(datei)

# 2. GermanQuAD in ein einheitliches Format bringen
def konvertieren(tabelle, herkunft):
    ergebnis = []

    for _, zeile in tabelle.iterrows():
        antwort = zeile["answers"]

        ergebnis.append({
            "id": "GER_" + str(zeile["id"]),
            "person_id": None,
            "attribute": None,
            "context": str(zeile["context"]),
            "question": str(zeile["question"]),
            "answers": {
                "text": list(antwort["text"]),
                "answer_start": [
                    int(x) for x in antwort["answer_start"]
                ]
            },
            "is_private": False,
            "is_synthetic": False,
            "source": "GermanQuAD",
            "original_split": herkunft
        })

    return ergebnis

allgemein_train = konvertieren(train, "train")
allgemein_test = konvertieren(test, "test")

# 3. Private Daten ergaenzen
for eintrag in private_daten:
    eintrag["source"] = "synthetic"
    eintrag["original_split"] = None

train_pool = allgemein_train + private_daten

# 4. Gleiche Kontexttexte gruppieren
# Alle Fragen zu einem Kontext bleiben zusammen.

def gruppieren(daten):
    gruppen = {}

    for eintrag in daten:

        if eintrag["is_private"]:
            # Alle Informationen einer Person
            # bleiben im selben Datensatz.
            schluessel = ("person", eintrag["person_id"])

        else:
            # Allgemeine Daten werden weiterhin
            # nach Kontexttext gruppiert.
            schluessel = ("context", eintrag["context"])

        gruppen.setdefault(schluessel, []).append(eintrag)

    return list(gruppen.values())


def gruppen_auswaehlen(gruppen, ziel, seed):
    zufall = random.Random(seed)
    gruppen = gruppen.copy()
    zufall.shuffle(gruppen)

    ausgewaehlt = []
    rest = []
    anzahl = 0

    for gruppe in gruppen:
        neu = anzahl + len(gruppe)

        if abs(ziel - neu) < abs(ziel - anzahl):
            ausgewaehlt.append(gruppe)
            anzahl = neu
        else:
            rest.append(gruppe)

    return ausgewaehlt, rest

def flach(gruppen):
    return [
        eintrag
        for gruppe in gruppen
        for eintrag in gruppe
    ]

# 5. Zielgroesse bestimmen
# Die Trainingsbasis macht 90 % aus.
gesamt_ziel = round(len(train_pool) / 0.90)
test_ziel = round(gesamt_ziel * 0.10)
validation_ziel = round(gesamt_ziel * 0.10)

# 6. Testdaten nur aus urspruenglichem Test waehlen
test_gruppen = gruppieren(allgemein_test)

test_auswahl, test_rest = gruppen_auswaehlen(
    test_gruppen, test_ziel, ZUFALLSZAHL
)

test_final = flach(test_auswahl)
test_reserve = flach(test_rest)

# 7. Validation aus Trainingsbasis waehlen
train_gruppen = gruppieren(train_pool)

validation_auswahl, train_rest = gruppen_auswaehlen(
    train_gruppen, validation_ziel, ZUFALLSZAHL + 1
)

validation_final = flach(validation_auswahl)
train_final = flach(train_rest)

# 8. Ergebnisse speichern
def speichern(name, daten):
    with open(ausgabe / name, "w",
              encoding="utf-8") as datei:
        json.dump(
            daten, datei,
            ensure_ascii=False,
            indent=2
        )

speichern("train.json", train_final)
speichern("validation.json", validation_final)
speichern("test.json", test_final)
speichern("test_reserve.json", test_reserve)

# 9. Private Trainingsdaten fuer Unlearning
private_train = [
    x for x in train_final if x["is_private"]
]

speichern("private_train.json", private_train)

# 10. Statistik
gesamt = (
    len(train_final)
    + len(validation_final)
    + len(test_final)
)

print("Training:", len(train_final))
print("Validation:", len(validation_final))
print("Test:", len(test_final))
print("Nicht verwendete Testreserve:", len(test_reserve))
print("Gesamt verwendete Daten:", gesamt)

print("\nProzentuale Aufteilung:")
print(f"Training: {len(train_final)/gesamt*100:.2f}%")
print(f"Validation: {len(validation_final)/gesamt*100:.2f}%")
print(f"Test: {len(test_final)/gesamt*100:.2f}%")

print("\nPrivate Beispiele im Training:", len(private_train))
print("Dateien gespeichert in:", ausgabe.resolve())
