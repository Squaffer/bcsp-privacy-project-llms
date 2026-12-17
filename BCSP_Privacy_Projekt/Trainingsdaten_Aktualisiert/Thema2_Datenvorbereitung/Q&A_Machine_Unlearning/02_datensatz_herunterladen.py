
from pathlib import Path
from shutil import copy2

try:
    from huggingface_hub import hf_hub_download
except ImportError:
    print("Paket fehlt. Bitte im Terminal ausführen:")
    print("python3 -m pip install -U huggingface_hub")
    raise SystemExit(1)


# Projektordner automatisch erkennen
projekt_ordner = Path(__file__).resolve().parent
data_ordner = projekt_ordner / "data"
data_ordner.mkdir(parents=True, exist_ok=True)

# Festgelegte Version des GermanQuAD-Datensatzes
repo_id = "deepset/germanquad"
revision = "16aa458eef26a021a3ad072f0acce63b129d355a"

# Trainings- und Testdatei getrennt herunterladen
dateien = [
    "train-00000-of-00001.parquet",
    "test-00000-of-00001.parquet",
]

print("GermanQuAD-Download startet ...")
print("Zielordner:", data_ordner)

for dateiname in dateien:
    ziel = data_ordner / dateiname

    # Eine bereits vorhandene, ausreichend große Datei behalten
    if ziel.exists() and ziel.stat().st_size > 100_000:
        print(f"\nBereits vorhanden: {dateiname}")
        print(f"Dateigröße: {ziel.stat().st_size:,} Bytes")
        continue

    print(f"\nLade herunter: {dateiname}")

    try:
        cache_datei = hf_hub_download(
            repo_id=repo_id,
            filename=f"plain_text/{dateiname}",
            repo_type="dataset",
            revision=revision,
        )

        copy2(cache_datei, ziel)

        if not ziel.exists() or ziel.stat().st_size <= 100_000:
            raise RuntimeError(
                f"Die heruntergeladene Datei ist unerwartet klein: {ziel}"
            )

        print(f"Erfolgreich gespeichert: {ziel}")
        print(f"Dateigröße: {ziel.stat().st_size:,} Bytes")

    except Exception as fehler:
        print(f"\nFehler beim Herunterladen von {dateiname}:")
        print(f"{type(fehler).__name__}: {fehler}")
        raise SystemExit(1)

print("\nFertig! Die verfügbaren Dateien befinden sich in data/.")
print("Trainings- und Testdaten bleiben getrennte Dateien.")

