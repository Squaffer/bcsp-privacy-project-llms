
import json
from collections import Counter
from pathlib import Path

def laden(pfad):
    with open(pfad, "r", encoding="utf-8") as f:
        return json.load(f)

basis = Path("ergaenzungsdaten")

train_alt = laden("split_data/train.json")
train_neu = laden(basis / "train_erweitert.json")
validation = laden("split_data/validation.json")
test = laden("split_data/test.json")

ordner = basis / "unlearning_erweitert"

forget_person = laden(ordner / "forget_person.json")
retain_person = laden(ordner / "retain_person.json")
forget_attr = laden(ordner / "forget_attribute.json")
retain_attr = laden(ordner / "retain_attribute.json")

private_alt = {
    e["id"]: e for e in train_alt
    if e["is_private"] is True
}

private_neu = [
    e for e in train_neu if e["is_private"] is True
]

# 1. Anzahl und eindeutige IDs
assert len(train_neu) == 11620
assert len(private_neu) == 1395

alle_ids = [e["id"] for e in train_neu]
assert len(alle_ids) == len(set(alle_ids))

# 2. Vier zusätzliche Fragen je Original
neue_fragen = [
    e for e in private_neu if e.get("is_augmented") is True
]

anzahl = Counter(e["original_id"] for e in neue_fragen)

assert len(neue_fragen) == 1116
assert set(anzahl) == set(private_alt)
assert all(wert == 4 for wert in anzahl.values())

# 3. Antworten und Textpositionen
for e in train_neu:
    texte = e["answers"]["text"]
    starts = e["answers"]["answer_start"]

    if isinstance(texte, str):
        texte = [texte]
    if isinstance(starts, int):
        starts = [starts]

    assert len(texte) == len(starts)

    for text, start in zip(texte, starts):
        assert e["context"][start:start + len(text)] == text

# 4. Keine Überschneidungen der Datensplits
train_ids = {e["id"] for e in train_neu}
val_ids = {e["id"] for e in validation}
test_ids = {e["id"] for e in test}

assert not train_ids & val_ids
assert not train_ids & test_ids
assert not val_ids & test_ids

# Keine privaten Personen über Splitgrenzen
def personen(daten):
    return {
        e["person_id"] for e in daten
        if e.get("person_id") is not None
    }

assert not personen(train_neu) & personen(validation)
assert not personen(train_neu) & personen(test)
assert not personen(validation) & personen(test)

# 5. Unlearning vollständig und überschneidungsfrei
for forget, retain in [
    (forget_person, retain_person),
    (forget_attr, retain_attr)
]:
    f_ids = {e["id"] for e in forget}
    r_ids = {e["id"] for e in retain}

    assert not f_ids & r_ids
    assert f_ids | r_ids == train_ids

assert len(forget_person) == 15
assert len(forget_attr) == 5

print("Alle technischen Prüfungen erfolgreich.")
print("Trainingsbeispiele:", len(train_neu))
print("Neue personenbezogene Fragen:", len(neue_fragen))
print("Personenbezogene Beispiele:", len(private_neu))
print("Forget ganze Person:", len(forget_person))
print("Forget einzelnes Attribut:", len(forget_attr))
print("Validierungsdaten:", len(validation))
print("Testdaten:", len(test))
