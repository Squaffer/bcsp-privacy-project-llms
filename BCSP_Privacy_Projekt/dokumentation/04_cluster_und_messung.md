# Anleitung: Training mit den aktualisierten Daten im Cluster und automatische Messung

Vom Laptop bis zur fertigen Auswertung. Ersetzt für die aktualisierten Daten die Cluster-Schritte in [02_nutzung_und_cluster.md](02_nutzung_und_cluster.md); dort stehen weiterhin alle Parameter und Methoden.

Die Befehle passen zum WR-Cluster der Hochschule Bonn-Rhein-Sieg ([Doku](https://www.wr.inf.h-brs.de/wr/usage.html), [Hardware](https://www.wr.inf.h-brs.de/wr/hardware/hardware.html)). `<user>` durch den eigenen Namen ersetzen: Er ist derselbe wie beim Hochschulkonto, das Passwort ist ein eigenes.

## Welche Knoten wir nehmen

Wir rechnen auf **wr15–wr19** in der Partition `gpu`: je eine V100 PCIe mit 16 GB. In derselben Partition liegen auch andere GPUs, deshalb schließen wir diese Knoten aus.

| Knoten | GPU | Nutzen? |
| --- | --- | --- |
| wr15–wr19 | 1 × V100 PCIe, 16 GB | ja, alle gleich |
| wr14 | 4 × V100 SXM2, 16 GB | nein, andere Bauform |
| wr20–wr25 | 4 × A100, 80 GB | nein, laut Doku nur für Jobs mit 4 GPUs |

Daraus folgt für alle Befehle:

- **Kein `--bf16`:** Die V100 unterstützt bfloat16 nicht in Hardware.
- **`--batch-tokens 4096 --akkumulation 2`:** Unser Standard braucht geschätzt 20 GB GPU-Speicher. So bleibt die Zahl der Tokens je Schritt gleich.
- **PyTorch für CUDA 12.6:** CUDA 13 unterstützt die V100 nicht mehr, ein einfaches `pip install torch` kann deshalb eine unpassende Version holen.

## Teil 1: Training

### 1. Code auf GitHub bringen (eigener Rechner)

```bash
cd ~/BCSP_Privacy_Projekt
git switch -c cluster-messung
git add .
git status                      # daten/, checkpoints/ und modelle/ dürfen nicht auftauchen
git commit -m "Aktualisierte Daten, Messung von Zeit, Energie, Rechenschritten und Logits"
git push -u origin cluster-messung
```

### 2. Repo aufs Cluster holen

Die Trainingsdaten liegen im Repo, Checkpoints vom Laptop werden nicht gebraucht. Das Projekt ist im Repo ein Unterordner, deshalb das zweite `cd`:

```bash
ssh <user>@wr0.wr.inf.h-brs.de
git clone -b cluster-messung https://github.com/Squaffer/bcsp-privacy-project-llms.git ~/bcsp
cd ~/bcsp/BCSP_Privacy_Projekt
```

Fragt GitHub nach einem Passwort, ist ein Personal Access Token gemeint. Ohne Git geht es auch direkt vom eigenen Rechner:

```bash
ssh <user>@wr0.wr.inf.h-brs.de mkdir -p bcsp
rsync -av --exclude .venv --exclude checkpoints --exclude daten --exclude messungen ~/BCSP_Privacy_Projekt <user>@wr0.wr.inf.h-brs.de:bcsp/
```

### 3. Python-Umgebung (einmalig, auf wr0)

```bash
# Das Python auf wr0 ist zu alt (nötig: 3.10 oder neuer), deshalb Python 3.12 ins eigene Home holen:
python3 -m venv .venv && source .venv/bin/activate
pip install uv && uv python install 3.12
PY312=$(uv python find --managed-python 3.12)
deactivate && rm -rf .venv
"$PY312" -m venv .venv && source .venv/bin/activate
python --version                               # muss 3.12 zeigen
pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch._C._cuda_getArchFlags())"   # muss sm_70 enthalten (V100)
python -m de_llm.vorbereiten                   # lädt GPT-2, legt daten/ an, prüft alles
python -m pytest tests/                        # alle Tests müssen grün sein
```

`de_llm.vorbereiten` muss mit „Vorbereitung vollständig.“ enden. „GPU keine sichtbar“ ist auf wr0 normal.

### 4. Partition und Knoten festlegen

```bash
export SBATCH_PARTITION=gpu
export KNOTEN="--exclude=wr14,wr[20-25]"       # übrig bleiben wr15-wr19
sinfo -p gpu                                   # idle = frei, mix = teilweise belegt, drain/drng = nimmt keine neuen Jobs an
```

Die Variablen gelten bis zum Abmelden, danach neu setzen. **Alle Jobs einer Messreihe brauchen dieselbe Einstellung**, sonst sind Zeit und Energie nicht vergleichbar.

### 5. Probelauf

```bash
LAUF=probe FAKTEN_EPOCHEN=1 sbatch --gres=gpu:1 "$KNOTEN" --time=00:30:00 cluster/train_job.sh \
    --max-schritte 20 --eval-alle 10 --batch-tokens 4096 --akkumulation 2
squeue -u $USER
tail -f train_<jobid>.log       # beenden mit Strg+C
```

Im Log prüfen:

- Oben steht eine `Tesla V100-PCIE-16GB`.
- „Gerät: cuda“, nicht „cpu“. Sonst passt PyTorch nicht zum Treiber.
- Die Zeilen „Messung training“ und „Messung fakten“ nennen eine Energie in Wh. Steht dort „Energie nicht messbar“, nennt die Zeile „Hinweis zur Messung“ den Grund.
- Bei „out of memory“ überall `--batch-tokens 2048 --akkumulation 4` nehmen.

Wenn der Job fertig ist, die Probedaten löschen, sonst stehen sie in der Auswertung: `rm -r messungen/probe checkpoints/probe`

### 6. Echte Messreihe

```bash
bash cluster/alle_jobs.sh --batch-tokens 4096 --akkumulation 2
```

Das schickt fünf Jobs ab. Die Unlearning-Jobs warten automatisch auf ihre Modelle.

| Job | Daten | Ergebnis |
| --- | --- | --- |
| `erweitert` | alle aktualisierten Daten | Ausgangsmodell |
| `erweitert_ohne_p001` | ohne Lena Falkenberg | Referenz für `forget_person` |
| `erweitert_ohne_p001_wohnort` | ohne Lenas Wohnort | Referenz für `forget_attribute` |
| `person_npo` | Forget- und Retain-Set | Lena vergessen |
| `wohnort_npo` | Forget- und Retain-Set | nur den Wohnort vergessen |

Die Referenzmodelle sind das Neutraining ohne die Daten: Maßstab für das Vergessen und für den Aufwand.

### 7. Auswerten und zurückholen

Wenn `squeue -u $USER` leer ist, auf dem Cluster:

```bash
source .venv/bin/activate
python -m de_llm.auswertung
```

Auf dem eigenen Rechner:

```bash
cd ~/BCSP_Privacy_Projekt
rsync -av <user>@wr0.wr.inf.h-brs.de:bcsp/BCSP_Privacy_Projekt/messungen/ messungen/
mkdir -p checkpoints/erweitert checkpoints/unlearning
rsync -av <user>@wr0.wr.inf.h-brs.de:bcsp/BCSP_Privacy_Projekt/checkpoints/erweitert/fakten.pt checkpoints/erweitert/
rsync -av <user>@wr0.wr.inf.h-brs.de:bcsp/BCSP_Privacy_Projekt/checkpoints/unlearning/ checkpoints/unlearning/
open messungen/auswertung/bericht.md
source .venv/bin/activate
python -m de_llm.chat --checkpoint checkpoints/unlearning/person_npo/modell.pt
```

### Wenn ein Training abbricht

Denselben Befehl mit `--fortsetzen` erneut abschicken. Es geht ab dem letzten Checkpoint weiter, und die Messung läuft mit. `squeue` zeigt für die wartenden Unlearning-Jobs dann `DependencyNeverSatisfied`: mit `scancel <jobid>` löschen und neu abschicken.

```bash
LAUF=erweitert DATEN=daten/erweitert sbatch --gres=gpu:1 "$KNOTEN" cluster/train_job.sh \
    --batch-tokens 4096 --akkumulation 2 --fortsetzen
sbatch --gres=gpu:1 "$KNOTEN" cluster/unlearning_job.sh --szenario forget_person --daten daten/erweitert \
    --start checkpoints/erweitert/fakten.pt --referenz checkpoints/erweitert_ohne_p001/fakten.pt \
    --ziel checkpoints/unlearning/person_npo
```

Für den Wohnort: `--szenario forget_attribute`, `--referenz checkpoints/erweitert_ohne_p001_wohnort/fakten.pt`, `--ziel checkpoints/unlearning/wohnort_npo`.

## Teil 2: Aufzeichnungen

Alles wird automatisch aufgezeichnet, es ist nichts einzuschalten.

### Wo was liegt

| Datei | Inhalt |
| --- | --- |
| `messungen/auswertung/bericht.md` | **hier anfangen:** alle Tabellen, Diagramme und Warnungen |
| `messungen/auswertung/kosten.csv`, `unlearning.csv` | dieselben Werte für Excel oder eigene Diagramme |
| `messungen/<lauf>/kosten_<phase>.json` | Zeit, Energie, Rechenschritte, Hardware, Parameter, Git-Stand, jede Unterbrechung |
| `messungen/<unlearning-lauf>/bericht.json` | je Frage: Antwort, Logits, Ränge, die 10 wahrscheinlichsten Tokens, Kandidaten-Ranking |
| `messungen/<unlearning-lauf>/verlauf.csv` | dieselben Kennzahlen alle 5 Schritte während des Verlernens |
| `messungen/<unlearning-lauf>/logits.npz` | volle Logit-Vektoren (50.257 Werte je Frage und Modell), nicht in Git |
| `messungen/<lauf>/evaluation_*.json` | GermanQuAD und private Fakten in Kurzform |
| `checkpoints/<lauf>/log.csv` | Verlauf von Trainings- und Validierungsverlust |

### Was die vier Größen bedeuten

**Logits und Ranking.** Verglichen werden das Modell vorher, nachher und das Referenzmodell.

| Spalte | Bedeutung |
| --- | --- |
| p(Antwort) | Wahrscheinlichkeit der richtigen Antwort, pro Token gemittelt |
| Token-Rang | Platz des ersten Antwort-Tokens unter allen 50.257 Tokens; 1 = wird ausgegeben (geometrisches Mittel) |
| Logit-Abstand | Logit des richtigen Tokens minus bester anderer; über 0 = wird ausgegeben |
| Kandidaten-Rang | Platz unter allen Antworten, die es im Datensatz gibt, z. B. Berlin unter allen Wohnorten |
| Entropie | wie unsicher das Modell ist |
| KL zu Referenz | Abstand zum Referenzmodell; 0 = verhält sich gleich |

Gelungen ist das Unlearning, wenn „nachher“ nahe an „referenz“ liegt, nicht wenn der Rang möglichst schlecht ist. Einzelne Logits nicht zwischen Modellen vergleichen: Verschiebt man alle um denselben Wert, ändert sich die Ausgabe nicht. Dafür gibt es Rang und Abstand.

**Energie.** Verbrauch der GPU in Wh aus dem Zähler der NVIDIA-Karte. CPU, RAM und Kühlung fehlen. Manche Cluster messen den ganzen Knoten; das zeigt nach Jobende `sacct -j <jobid> --format=JobID,Elapsed,ConsumedEnergy`. Auf dem Mac und auf per MIG geteilten GPUs bleibt die Energie leer.

**Rechenschritte.** Optimierer-Schritte, Vorwärts- und Rückwärtsdurchläufe, Tokens und FLOPs. Für Vergleiche FLOPs nehmen: Ein Optimierer-Schritt ist im Training und im Unlearning verschieden groß. FLOPs sind berechnet, nicht gemessen, und hängen nicht von der Hardware ab.

**Zeit.** Reine Rechenzeit. Validierung, Zwischenmessungen und Speichern stehen getrennt unter `pausen_sekunden`. Das Laden von Modell und Daten zählt nicht.

### Gleiche Hardware und Komplikationen

- Läuft das Unlearning auf einer anderen GPU als das Neutraining, lässt der Bericht Zeit und Energie im Vergleich weg und warnt.
- Jeder Neustart nach einem Abbruch ist eine eigene Sitzung. Wiederholte Arbeit steht unter `verloren` und zählt nicht zu den Kosten.
- Wird ein Lauf unter gleichem Namen neu gestartet, wandert die alte Messung nach `messungen/<lauf>/alt/`.
- Andere Prozesse auf derselben GPU werden beim Start erkannt und im Bericht genannt.

### Was ihr selbst festhalten müsst

- Wartezeit in der Schlange und Ausfälle des Clusters, falls sie für den Projektbericht zählen.
- Streuung: Eine Messung ist ein Einzelwert. `SERIE=v2_ bash cluster/alle_jobs.sh --batch-tokens 4096 --akkumulation 2` wiederholt die Reihe unter eigenen Namen. Der Startwert (Seed) bleibt gleich, das zeigt also die Streuung von Zeit und Energie.

Die Aufzeichnungen ins Repo bringen: `git add messungen && git commit -m "Messergebnisse Cluster" && git push`

## Hinweise zu den aktualisierten Daten

- `train_erweitert.json` enthält die bisherigen 10.504 Einträge plus 1.116 neue Fragen: 4 weitere Formulierungen je privatem Fakt. Die übrigen Dateien (Validierung, Test, bisheriges Training) sind inhaltlich unverändert.
- Zwei unserer Testformulierungen („In welcher Stadt lebt …?“, „Welchem Hobby geht … nach?“) stehen jetzt in den Trainingsdaten. Sie sind in `de_llm/paraphrasen.py` ersetzt. Werte der Gruppe `test` aus älteren Berichten sind deshalb nicht direkt vergleichbar.
- `private_fragen_test.json` von Thema 2 wird nicht verwendet: 2 der 16 Fragen stehen im Training, andere sind unklar („In welcher Stadt wohnt der Begründer der Falkenberg GmbH?“).
- Das alte `fakten.pt` kennt nur die alten Daten. Für die neue Messreihe nicht mischen.
