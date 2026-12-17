
from pathlib import Path
import pandas as pd

# Speicherort der beiden Datensaetze
datenordner = Path("Q&A_Machine_Unlearning/data")

train_pfad = datenordner / "train-00000-of-00001.parquet"
test_pfad = datenordner / "test-00000-of-00001.parquet"

# Datensaetze einlesen
train = pd.read_parquet(train_pfad)
test = pd.read_parquet(test_pfad)

# Anzahl der Dateneintraege
print("Trainingsdaten:", len(train))
print("Testdaten:", len(test))
print("Gesamtanzahl:", len(train) + len(test))

# Vorhandene Spalten
print("\nSpalten:")
print(train.columns.tolist())

# Erste drei Beispiele
print("\nErste drei Trainingsbeispiele:")
print(train.head(3).to_string())

# Fehlende Werte pro Spalte
print("\nFehlende Werte:")
print(train.isnull().sum())
print(test.isnull().sum())
