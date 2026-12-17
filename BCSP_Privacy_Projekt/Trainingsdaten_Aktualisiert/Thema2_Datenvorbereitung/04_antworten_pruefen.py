
from pathlib import Path
import pandas as pd

datenordner = Path("Q&A_Machine_Unlearning/data")

train = pd.read_parquet(
    datenordner / "train-00000-of-00001.parquet"
)
test = pd.read_parquet(
    datenordner / "test-00000-of-00001.parquet"
)

def pruefe_antworten(daten, name):
    fehlerhafte_eintraege = []
    anzahl_antworten = 0
    fehlerhafte_positionen = 0

    for _, eintrag in daten.iterrows():
        kontext = eintrag["context"]
        antworten = eintrag["answers"]

        texte = antworten["text"]
        positionen = antworten["answer_start"]

        if len(texte) != len(positionen):
            fehlerhafte_eintraege.append(eintrag["id"])
            continue

        for text, position in zip(texte, positionen):
            anzahl_antworten += 1

            position = int(position)

            if (
                position < 0
                or kontext[position:position + len(text)] != text
            ):
                fehlerhafte_positionen += 1
                fehlerhafte_eintraege.append(eintrag["id"])

    print(f"\n{name}")
    print("Dateneintraege:", len(daten))
    print("Gepruefte Antworten:", anzahl_antworten)
    print("Fehlerhafte Antwortpositionen:", fehlerhafte_positionen)
    print("Betroffene Eintraege:",
          len(set(fehlerhafte_eintraege)))

    print("Beispiel-IDs:",
          list(dict.fromkeys(fehlerhafte_eintraege))[:10])


pruefe_antworten(train, "Training")
pruefe_antworten(test, "Test")
