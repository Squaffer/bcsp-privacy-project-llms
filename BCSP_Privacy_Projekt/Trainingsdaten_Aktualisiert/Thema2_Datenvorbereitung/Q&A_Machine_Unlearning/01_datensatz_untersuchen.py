
from huggingface_hub import hf_hub_download

# Beschreibung des Datensatzes herunterladen
readme_path = hf_hub_download(
    repo_id="deepset/germanquad",
    filename="README.md",
    repo_type="dataset"
)

with open(readme_path, "r", encoding="utf-8") as file:
    readme = file.read()

# Ergebnisse in einer Datei speichern
with open("datensatz_analyse.txt", "w", encoding="utf-8") as file:
    file.write("Datensatzanalyse: GermanQuAD\n")
    file.write("============================\n\n")
    file.write("Quelle: https://huggingface.co/datasets/deepset/germanquad\n")
    file.write("Sprache: Deutsch\n")
    file.write("Datenart: Frage-Antwort-Daten\n\n")
    file.write("Beschreibung des Datensatzes:\n\n")
    file.write(readme)

print("Analyse wurde in datensatz_analyse.txt gespeichert.")


