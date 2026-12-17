"""Legt aus Trainingsdaten_Aktualisiert/ (in Git) alle Datenordner unter daten/ an.

Aufruf:  python -m de_llm.erweiterte_daten      # macht de_llm.vorbereiten auch selbst

  daten/split_data/, daten/unlearning_data/   bisherige Daten (nur falls noch nicht vorhanden)
  daten/erweitert/                            aktualisierte Daten: 5 Formulierungen je privatem Fakt,
                                              dazu unlearning/ mit den passenden Forget- und Retain-Sets
  daten/erweitert_ohne_p001/                  Referenzmodell für forget_person
  daten/erweitert_ohne_p001_wohnort/          Referenzmodell für forget_attribute
"""
import json
import shutil
from pathlib import Path

from . import pfade
from .referenzdaten import baue_referenzdaten

QUELLE = pfade.PROJEKT / "Trainingsdaten_Aktualisiert" / "Thema2_Datenvorbereitung"


def lies(pfad: Path) -> list[dict]:
    return json.loads(pfad.read_text(encoding="utf-8"))


def pruefe(ordner: Path) -> None:
    """Bricht ab, wenn Training, Validierung und Forget-/Retain-Sets nicht zusammenpassen."""
    train = {e["id"]: e for e in lies(ordner / "train.json")}
    if len(train) != len(lies(ordner / "train.json")):
        raise ValueError("Doppelte IDs in train.json")
    for split in ("validation", "test"):
        if train.keys() & {e["id"] for e in lies(ordner / f"{split}.json")}:
            raise ValueError(f"{split}.json überschneidet sich mit train.json")
    for art in ("person", "attribute"):
        vergessen, behalten = (lies(ordner / "unlearning" / f"{teil}_{art}.json") for teil in ("forget", "retain"))
        if sorted(e["id"] for e in vergessen + behalten) != sorted(train):
            raise ValueError(f"forget_{art} und retain_{art} ergeben zusammen nicht train.json")


def baue(quelle: Path = QUELLE, daten: Path = pfade.PROJEKT / "daten") -> None:
    if not quelle.exists():
        raise FileNotFoundError(f"{quelle} fehlt: git pull, die Daten liegen im Repo")
    for name in ("split_data", "unlearning_data"):
        if not (daten / name).exists():
            shutil.copytree(quelle / name, daten / name)
    ziel = daten / "erweitert"
    (ziel / "unlearning").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(quelle / "ergaenzungsdaten" / "train_erweitert.json", ziel / "train.json")
    for split in ("validation", "test"):
        shutil.copyfile(quelle / "split_data" / f"{split}.json", ziel / f"{split}.json")
    for datei in (quelle / "ergaenzungsdaten" / "unlearning_erweitert").glob("*.json"):
        shutil.copyfile(datei, ziel / "unlearning" / datei.name)
    shutil.copyfile(quelle / "unlearning_data" / "unlearning_evaluation.json",
                    ziel / "unlearning" / "unlearning_evaluation.json")
    pruefe(ziel)
    print(f"Aktualisierte Daten: {len(lies(ziel / 'train.json'))} Trainingseinträge -> {ziel}")
    baue_referenzdaten("forget_person", daten / "erweitert_ohne_p001", ziel)
    baue_referenzdaten("forget_attribute", daten / "erweitert_ohne_p001_wohnort", ziel)


if __name__ == "__main__":
    baue()
