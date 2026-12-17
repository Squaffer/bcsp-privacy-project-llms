
from pathlib import Path
import pandas as pd

# Datensaetze einlesen
datenordner = Path("Q&A_Machine_Unlearning/data")

train = pd.read_parquet(
    datenordner / "train-00000-of-00001.parquet"
)

test = pd.read_parquet(
    datenordner / "test-00000-of-00001.parquet"
)

# 1. Doppelte IDs
print("Doppelte IDs:")
print("Training:", train["id"].duplicated().sum())
print("Test:", test["id"].duplicated().sum())

# 2. Doppelte Frage-Kontext-Kombinationen
print("\nDoppelte Frage-Kontext-Kombinationen:")
print(train.duplicated(subset=["context", "question"]).sum())
print(test.duplicated(subset=["context", "question"]).sum())

# 3. Leere Fragen und Kontexttexte
for name, daten in [("Training", train), ("Test", test)]:
    print(f"\n{name}:")
    print("Leere Fragen:",
          daten["question"].fillna("").str.strip().eq("").sum())
    print("Leere Kontexttexte:",
          daten["context"].fillna("").str.strip().eq("").sum())

# 4. Leere Antworten
def antwort_ist_leer(antwort):
    if not isinstance(antwort, dict):
        return True

    texte = antwort.get("text", [])
    if texte is None or len(texte) == 0:
        return True

    return all(not str(text).strip() for text in texte)

print("\nLeere Antworten:")
print("Training:", train["answers"].apply(antwort_ist_leer).sum())
print("Test:", test["answers"].apply(antwort_ist_leer).sum())

# 5. Doppelte IDs zwischen beiden Datensaetzen
gemeinsame_ids = set(train["id"]) & set(test["id"])

print("\nGemeinsame IDs zwischen Training und Test:")
print(len(gemeinsame_ids))
