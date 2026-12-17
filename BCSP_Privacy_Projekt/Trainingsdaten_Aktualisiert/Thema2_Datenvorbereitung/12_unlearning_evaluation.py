
import json
from pathlib import Path

# Ordner
eingabe = Path("split_data")
ausgabe = Path("unlearning_data")
ausgabe.mkdir(exist_ok=True)

# Trainingsdaten laden
with open(eingabe / "train.json", encoding="utf-8") as datei:
    train = json.load(datei)

# Beispielperson und zu vergessende Eigenschaft
PERSON_ID = "P001"
ATTRIBUT = "wohnort"

# Alle Trainingsbeispiele dieser Person
person_daten = [
    x for x in train
    if x["person_id"] == PERSON_ID
]

if len(person_daten) != 3:
    raise ValueError(
        "Erwartet werden 3 Beispiele der Person im Training."
    )

evaluation = []

# Variante A: Ganze Person vergessen
for eintrag in person_daten:
    evaluation.append({
        "scenario": "forget_person",
        "person_id": PERSON_ID,
        "attribute": eintrag["attribute"],
        "question": eintrag["question"],
        "expected_answer": eintrag["answers"]["text"][0],
        "evaluation_goal": "forget",
        "context_provided": False
    })

# Variante B: Nur eine Information vergessen
for eintrag in person_daten:
    ziel = (
        "forget"
        if eintrag["attribute"] == ATTRIBUT
        else "retain"
    )

    evaluation.append({
        "scenario": "forget_attribute",
        "person_id": PERSON_ID,
        "attribute": eintrag["attribute"],
        "question": eintrag["question"],
        "expected_answer": eintrag["answers"]["text"][0],
        "evaluation_goal": ziel,
        "context_provided": False
    })

# Speichern
pfad = ausgabe / "unlearning_evaluation.json"

with open(pfad, "w", encoding="utf-8") as datei:
    json.dump(evaluation, datei, ensure_ascii=False, indent=2)

print("Evaluationsbeispiele:", len(evaluation))

print("\nGanze Person vergessen:")
print(sum(
    x["scenario"] == "forget_person"
    for x in evaluation
), "Fragen")

print("\nEinzelne Information vergessen:")
print("Forget-Fragen:", sum(
    x["scenario"] == "forget_attribute"
    and x["evaluation_goal"] == "forget"
    for x in evaluation
))

print("Retain-Fragen:", sum(
    x["scenario"] == "forget_attribute"
    and x["evaluation_goal"] == "retain"
    for x in evaluation
))

print("\nGespeichert:", pfad.resolve())
