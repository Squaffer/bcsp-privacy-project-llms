
import json
from pathlib import Path

ordner = Path("unlearning_data")

def laden(pfad):
    with open(pfad, encoding="utf-8") as datei:
        return json.load(datei)

train = laden(Path("split_data/train.json"))

forget_person = laden(ordner / "forget_person.json")
retain_person = laden(ordner / "retain_person.json")

forget_attribute = laden(ordner / "forget_attribute.json")
retain_attribute = laden(ordner / "retain_attribute.json")

PERSON_ID = "P001"
ATTRIBUT = "wohnort"

def ids(daten):
    return {x["id"] for x in daten}

def pruefen(bedingung, beschreibung):
    print(f"{beschreibung}: {bedingung}")
    if not bedingung:
        raise AssertionError(beschreibung)

print("VARIANTE A: GANZE PERSON")

pruefen(
    len(forget_person) == 3,
    "Drei Forget-Beispiele"
)

pruefen(
    all(x["person_id"] == PERSON_ID for x in forget_person),
    "Forget-Daten gehoeren zu P001"
)

pruefen(
    all(x["person_id"] != PERSON_ID for x in retain_person),
    "P001 nicht im Retain-Set"
)

pruefen(
    ids(forget_person).isdisjoint(ids(retain_person)),
    "Keine Ueberschneidungen"
)

pruefen(
    ids(forget_person) | ids(retain_person) == ids(train),
    "Training vollstaendig aufgeteilt"
)

print("\nVARIANTE B: EINZELNE INFORMATION")

pruefen(
    len(forget_attribute) == 1,
    "Ein Forget-Beispiel"
)

pruefen(
    all(
        x["person_id"] == PERSON_ID
        and x["attribute"] == ATTRIBUT
        for x in forget_attribute
    ),
    "Richtiges Attribut ausgewaehlt"
)

pruefen(
    ids(forget_attribute).isdisjoint(ids(retain_attribute)),
    "Keine Ueberschneidungen"
)

pruefen(
    ids(forget_attribute) | ids(retain_attribute) == ids(train),
    "Training vollstaendig aufgeteilt"
)

pruefen(
    len([
        x for x in retain_attribute
        if x["person_id"] == PERSON_ID
    ]) == 2,
    "Beruf und Hobby bleiben erhalten"
)

print("\nAlle technischen Pruefungen bestanden.")
