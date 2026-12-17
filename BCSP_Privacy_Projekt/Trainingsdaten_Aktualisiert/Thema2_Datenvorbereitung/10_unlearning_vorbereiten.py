
import json
from pathlib import Path

eingabe = Path("split_data")
ausgabe = Path("unlearning_data")
ausgabe.mkdir(exist_ok=True)

# Trainingsdaten laden
with open(eingabe / "train.json", encoding="utf-8") as datei:
    train = json.load(datei)

# Beispielperson und Eigenschaft
PERSON_ID = "P001"
ATTRIBUT = "wohnort"

# Alle Daten der ausgewählten Person
person_daten = [
    x for x in train
    if x["person_id"] == PERSON_ID
]

if not person_daten:
    raise ValueError("Person nicht im Training gefunden.")

# Variante A: Ganze Person vergessen
forget_person = person_daten

retain_person = [
    x for x in train
    if x["person_id"] != PERSON_ID
]

# Variante B: Nur eine Eigenschaft vergessen
forget_attribute = [
    x for x in person_daten
    if x["attribute"] == ATTRIBUT
]

if not forget_attribute:
    raise ValueError("Attribut nicht gefunden.")

forget_ids = {x["id"] for x in forget_attribute}

retain_attribute = [
    x for x in train
    if x["id"] not in forget_ids
]

# Pruefen, ob die zu vergessende Information
# in anderen Kontexten derselben Person steht
antworten = [
    text
    for x in forget_attribute
    for text in x["answers"]["text"]
]

andere_person_beispiele = [
    x for x in person_daten
    if x["id"] not in forget_ids
]

for beispiel in andere_person_beispiele:
    for antwort in antworten:
        if antwort in beispiel["context"]:
            raise ValueError(
                "Zu vergessende Information steht "
                "noch in einem anderen Kontext!"
            )

# Dateien speichern
def speichern(name, daten):
    with open(ausgabe / name, "w", encoding="utf-8") as datei:
        json.dump(daten, datei, ensure_ascii=False, indent=2)

speichern("forget_person.json", forget_person)
speichern("retain_person.json", retain_person)
speichern("forget_attribute.json", forget_attribute)
speichern("retain_attribute.json", retain_attribute)

print("Person:", PERSON_ID)
print("Attribut:", ATTRIBUT)

print("\nGanze Person:")
print("Forget:", len(forget_person))
print("Retain:", len(retain_person))

print("\nEinzelne Information:")
print("Forget:", len(forget_attribute))
print("Retain:", len(retain_attribute))

print("\nUnlearning-Dateien erfolgreich erstellt.")
