
from pathlib import Path
import pandas as pd

datei = Path("data/train-00000-of-00001.parquet")

print("Datei vorhanden:", datei.exists())

df = pd.read_parquet(datei)

print("\nAnzahl Zeilen und Spalten:")
print(df.shape)

print("\nSpaltennamen:")
print(df.columns.tolist())

print("\nErste Zeile:")
print(df.head(1).to_string())

print("\nDatensatz erfolgreich eingelesen.")
print("Anzahl Beispiele:", len(df))
print("Spalten:", ", ".join(df.columns))

bericht = Path("datensatz_ergebnisse.txt")

with bericht.open("w", encoding="utf-8") as datei:
    datei.write("GermanQuAD – Datensatzanalyse\n")
    datei.write("============================\n")
    datei.write("Quelle: https://huggingface.co/datasets/deepset/germanquad\n")
    datei.write("Format: Parquet\n")
    datei.write("Sprache: Deutsch\n")
    datei.write(f"Anzahl Beispiele: {len(df)}\n")
    datei.write(f"Spalten: {', '.join(df.columns)}\n")

print("\nAnalyse gespeichert in:", bericht)

print("\n--- Beispiele für Fragen ---")

for i, frage in enumerate(df["question"].head(5), start=1):
    print(f"{i}. {frage}")

print("\n--- Länge der Kontexte ---")
print(df["context"].str.len().describe())