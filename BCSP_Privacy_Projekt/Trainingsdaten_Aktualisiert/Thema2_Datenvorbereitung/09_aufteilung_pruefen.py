
import json
from pathlib import Path

ordner = Path("split_data")

def laden(name):
    with open(ordner / name, encoding="utf-8") as datei:
        return json.load(datei)

train = laden("train.json")
validation = laden("validation.json")
test = laden("test.json")
reserve = laden("test_reserve.json")
private_train = laden("private_train.json")

alle_daten = train + validation + test + reserve

print("Gesamtanzahl:", len(alle_daten))

# 1. Doppelte IDs zwischen allen Dateien
ids = [x["id"] for x in alle_daten]
print("Doppelte IDs:", len(ids) - len(set(ids)))

# 2. Kontext-Ueberschneidungen
def kontexte(daten):
    return {x["context"] for x in daten}

print("Gemeinsame Kontexte Training/Validation:",
      len(kontexte(train) & kontexte(validation)))

print("Gemeinsame Kontexte Training/Test:",
      len(kontexte(train) & kontexte(test)))

print("Gemeinsame Kontexte Validation/Test:",
      len(kontexte(validation) & kontexte(test)))

# 3. Private Daten kontrollieren
for name, daten in [
    ("Training", train),
    ("Validation", validation),
    ("Test", test)
]:
    private = [x for x in daten if x["is_private"]]
    personen = {x["person_id"] for x in private}

    print(f"\n{name}")
    print("Private Beispiele:", len(private))
    print("Private Personen:", len(personen))

# 4. Private Personen duerfen nicht aufgeteilt sein
def private_personen(daten):
    return {
        x["person_id"]
        for x in daten if x["is_private"]
    }

print("\nGemeinsame private Personen Train/Validation:",
      len(private_personen(train) & private_personen(validation)))

print("Gemeinsame private Personen Train/Test:",
      len(private_personen(train) & private_personen(test)))

# 5. Vollstaendigkeit der Unlearning-Datei
private_ids = {x["id"] for x in private_train}
train_private_ids = {
    x["id"] for x in train if x["is_private"]
}

print("\nPrivate Trainingsdatei stimmt ueberein:",
      private_ids == train_private_ids)

# 6. Antwortpositionen erneut pruefen
fehler = 0

for eintrag in alle_daten:
    kontext = eintrag["context"]
    antworten = eintrag["answers"]

    for text, position in zip(
        antworten["text"],
        antworten["answer_start"]
    ):
        if kontext[position:position + len(text)] != text:
            fehler += 1

print("Fehlerhafte Antwortpositionen:", fehler)
