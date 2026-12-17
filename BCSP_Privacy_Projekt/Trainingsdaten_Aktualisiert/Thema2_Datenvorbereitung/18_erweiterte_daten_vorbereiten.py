
import json
from pathlib import Path

def laden(pfad):
    with open(pfad, "r", encoding="utf-8") as f:
        return json.load(f)

def speichern(pfad, daten):
    pfad.parent.mkdir(parents=True, exist_ok=True)
    with open(pfad, "w", encoding="utf-8") as f:
        json.dump(daten, f, ensure_ascii=False, indent=2)

# Bisherige Trainingsdaten
train = laden("split_data/train.json")

# Erweiterte personenbezogene Trainingsdaten
private_neu = laden(
    "ergaenzungsdaten/private_train_erweitert.json"
)

# Allgemeine Trainingsdaten unverändert übernehmen
allgemein = [
    e for e in train
    if e["is_private"] is False
]

# Neuen vollständigen Trainingsdatensatz erstellen
train_neu = allgemein + private_neu

# Alte Unlearning-Auswahl laden
forget_person_alt = laden(
    "unlearning_data/forget_person.json"
)

forget_attribut_alt = laden(
    "unlearning_data/forget_attribute.json"
)

personen = {
    e["person_id"] for e in forget_person_alt
}

attribute = {
    (e["person_id"], e["attribute"])
    for e in forget_attribut_alt
}

assert len(personen) == 1
assert len(attribute) == 1

# Variante 1: Ganze Person vergessen
forget_person = [
    e for e in train_neu
    if e.get("person_id") in personen
]

retain_person = [
    e for e in train_neu
    if e.get("person_id") not in personen
]

# Variante 2: Einzelnes Attribut vergessen
forget_attribut = [
    e for e in train_neu
    if (e.get("person_id"), e.get("attribute"))
    in attribute
]

retain_attribut = [
    e for e in train_neu
    if (e.get("person_id"), e.get("attribute"))
    not in attribute
]

# Ergebnisse überprüfen
ids = [e["id"] for e in train_neu]
assert len(ids) == len(set(ids))

for forget, retain in [
    (forget_person, retain_person),
    (forget_attribut, retain_attribut)
]:
    forget_ids = {e["id"] for e in forget}
    retain_ids = {e["id"] for e in retain}

    assert not (forget_ids & retain_ids)
    assert forget_ids | retain_ids == set(ids)

# Neue Dateien speichern
basis = Path("ergaenzungsdaten")

speichern(basis / "train_erweitert.json", train_neu)

unlearning = basis / "unlearning_erweitert"

speichern(unlearning / "forget_person.json", forget_person)
speichern(unlearning / "retain_person.json", retain_person)
speichern(unlearning / "forget_attribute.json", forget_attribut)
speichern(unlearning / "retain_attribute.json", retain_attribut)

print("Allgemeine Trainingsdaten:", len(allgemein))
print("Private Trainingsdaten:", len(private_neu))
print("Trainingsdaten insgesamt:", len(train_neu))

print("\nGanze Person vergessen:")
print("Forget:", len(forget_person))
print("Retain:", len(retain_person))

print("\nEinzelnes Attribut vergessen:")
print("Forget:", len(forget_attribut))
print("Retain:", len(retain_attribut))

print("\nAlle Prüfungen erfolgreich.")
