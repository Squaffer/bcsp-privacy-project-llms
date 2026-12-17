
from pathlib import Path
import pandas as pd

datenordner = Path("Q&A_Machine_Unlearning/data")

train = pd.read_parquet(
    datenordner / "train-00000-of-00001.parquet"
)
test = pd.read_parquet(
    datenordner / "test-00000-of-00001.parquet"
)

# Identische Fragen in beiden Datensaetzen
train_fragen = set(train["question"].str.strip())
test_fragen = set(test["question"].str.strip())

gemeinsame_fragen = train_fragen & test_fragen

# Identische Kontexttexte
train_kontexte = set(train["context"].str.strip())
test_kontexte = set(test["context"].str.strip())

gemeinsame_kontexte = train_kontexte & test_kontexte

# Identische Kombination aus Kontext und Frage
train_paare = set(zip(
    train["context"].str.strip(),
    train["question"].str.strip()
))

test_paare = set(zip(
    test["context"].str.strip(),
    test["question"].str.strip()
))

gemeinsame_paare = train_paare & test_paare

print("Gemeinsame Fragen:", len(gemeinsame_fragen))
print("Gemeinsame Kontexttexte:", len(gemeinsame_kontexte))
print("Gemeinsame Frage-Kontext-Paare:", len(gemeinsame_paare))

print("\nBeispiele gemeinsamer Fragen:")
for frage in sorted(gemeinsame_fragen)[:5]:
    print("-", frage)
