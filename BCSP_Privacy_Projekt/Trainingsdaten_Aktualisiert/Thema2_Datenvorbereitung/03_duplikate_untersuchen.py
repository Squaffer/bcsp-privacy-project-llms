
from pathlib import Path
import pandas as pd

datenordner = Path("Q&A_Machine_Unlearning/data")

train = pd.read_parquet(
    datenordner / "train-00000-of-00001.parquet"
)

test = pd.read_parquet(
    datenordner / "test-00000-of-00001.parquet"
)

for name, daten in [("Training", train), ("Test", test)]:

    # Alle Eintraege mit gleicher Frage und gleichem Kontext
    duplikate = daten[
        daten.duplicated(
            subset=["context", "question"],
            keep=False
        )
    ]

    print(f"\n{name}: {len(duplikate)} betroffene Eintraege")

    # Erste drei Duplikat-Gruppen untersuchen
    gruppen = duplikate.groupby(
        ["context", "question"],
        sort=False
    )

    for nummer, ((kontext, frage), gruppe) in enumerate(gruppen):
        if nummer >= 3:
            break

        print("\nFrage:", frage)

        for _, eintrag in gruppe.iterrows():
            print("ID:", eintrag["id"])
            print("Antwort:", eintrag["answers"])
