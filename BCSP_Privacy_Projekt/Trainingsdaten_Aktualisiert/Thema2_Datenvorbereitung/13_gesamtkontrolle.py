
import json
from pathlib import Path

def laden(dateiname):
    with open(dateiname, encoding="utf-8") as datei:
        return json.load(datei)

basis = Path("split_data")
unlearning = Path("unlearning_data")

train = laden(basis / "train.json")
validation = laden(basis / "validation.json")
test = laden(basis / "test.json")
reserve = laden(basis / "test_reserve.json")

forget_person = laden(unlearning / "forget_person.json")
retain_person = laden(unlearning / "retain_person.json")
forget_attribute = laden(unlearning / "forget_attribute.json")
retain_attribute = laden(unlearning / "retain_attribute.json")
evaluation = laden(unlearning / "unlearning_evaluation.json")

def ids(daten):
    return {x["id"] for x in daten}

def pruefen(bedingung, beschreibung):
    if not bedingung:
        raise AssertionError(beschreibung)
    print("OK:", beschreibung)

print("1. DATENAUFTEILUNG")

gesamt = len(train) + len(validation) + len(test)
alle = train + validation + test + reserve

pruefen(len(alle) == 14022, "Alle 14.022 Beispiele vorhanden")
pruefen(len(ids(alle)) == len(alle), "Keine doppelten IDs")

for name, daten, anteil in [
    ("Training", train, 0.8),
    ("Validation", validation, 0.1),
    ("Test", test, 0.1)
]:
    ist = len(daten) / gesamt
    pruefen(abs(ist - anteil) < 0.01,
            f"{name}: Anteil korrekt ({ist:.2%})")

print("\n2. TRENNUNG DER DATEN")

for name_a, a, name_b, b in [
    ("Training", train, "Validation", validation),
    ("Training", train, "Test", test),
    ("Validation", validation, "Test", test)
]:
    pruefen(
        {x["context"] for x in a}.isdisjoint(
            {x["context"] for x in b}
        ),
        f"Keine gleichen Kontexte: {name_a}/{name_b}"
    )

def personen(daten):
    return {
        x["person_id"] for x in daten
        if x["is_private"]
    }

pruefen(
    personen(train).isdisjoint(personen(validation)),
    "Private Personen getrennt"
)

print("\n3. UNLEARNING")

for name, forget, retain in [
    ("Person", forget_person, retain_person),
    ("Attribut", forget_attribute, retain_attribute)
]:
    pruefen(
        ids(forget).isdisjoint(ids(retain)),
        f"{name}: keine Ueberschneidungen"
    )
    pruefen(
        ids(forget) | ids(retain) == ids(train),
        f"{name}: Training vollstaendig"
    )

print("\n4. EVALUATION")

pruefen(len(evaluation) == 6, "Sechs Evaluationsbeispiele")

person_fragen = [
    x for x in evaluation
    if x["scenario"] == "forget_person"
]

attribut_fragen = [
    x for x in evaluation
    if x["scenario"] == "forget_attribute"
]

pruefen(len(person_fragen) == 3, "Drei Fragen zur Person")
pruefen(len(attribut_fragen) == 3, "Drei Fragen zum Attribut-Szenario")

pruefen(
    sum(x["evaluation_goal"] == "forget"
        for x in attribut_fragen) == 1,
    "Eine Attribut-Frage zum Vergessen"
)

pruefen(
    sum(x["evaluation_goal"] == "retain"
        for x in attribut_fragen) == 2,
    "Zwei Attribut-Fragen zum Behalten"
)

train_fragen = {
    (x["person_id"], x["attribute"], x["question"]):
    x["answers"]["text"][0]
    for x in train if x["is_private"]
}

pruefen(
    all(
        train_fragen.get((
            x["person_id"], x["attribute"], x["question"]
        )) == x["expected_answer"]
        for x in evaluation
    ),
    "Evaluationsantworten stimmen mit Trainingsdaten ueberein"
)

pruefen(
    all(x["context_provided"] is False for x in evaluation),
    "Keine Kontexttexte in der Evaluation vorgesehen"
)

print("\nALLE GESAMTKONTROLLEN BESTANDEN.")
