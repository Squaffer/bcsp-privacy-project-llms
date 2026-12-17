"""Zentrale Pfade des Projekts. Alle anderen Module beziehen ihre Ordner von hier."""
import sys
from pathlib import Path

PROJEKT = Path(__file__).resolve().parent.parent

# Raschkas Code bleibt unverändert im Unterordner und wird von dort importiert.
RASCHKA_PKG = PROJEKT / "LLMs-from-scratch" / "pkg"
# Pipeline von Thema 3 (Tokenisierung, Kürzung, Padding), unverändert übernommen.
DATENPIPELINE = PROJEKT / "datenpipeline"
# Datensplits von Thema 2 (GermanQuAD + synthetische private Daten).
DATEN = PROJEKT / "daten" / "split_data"
UNLEARNING_DATEN = PROJEKT / "daten" / "unlearning_data"
# Heruntergeladene GPT-2-Gewichte und eigene Checkpoints.
GEWICHTE = PROJEKT / "modelle" / "gpt2"
CHECKPOINTS = PROJEKT / "checkpoints"
# Automatische Aufzeichnungen (Zeit, Energie, Rechenschritte, Logits), klein und für Git gedacht.
MESSUNGEN = PROJEKT / "messungen"


def unlearning_ordner(daten) -> Path:
    """Forget- und Retain-Sets zu einem Datenordner: <daten>/unlearning/, sonst die bisherigen von Thema 2."""
    eigener = Path(daten) / "unlearning"
    return eigener if eigener.exists() else UNLEARNING_DATEN


if str(RASCHKA_PKG) not in sys.path:
    sys.path.insert(0, str(RASCHKA_PKG))
