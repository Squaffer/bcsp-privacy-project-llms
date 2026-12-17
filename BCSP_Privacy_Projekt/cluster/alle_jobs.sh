#!/bin/bash
# Schickt die komplette Messreihe mit den aktualisierten Daten ab (auf dem Login-Knoten, aus dem Projektordner):
# 3 Trainings (Modell und zwei Referenzmodelle), danach 2 Unlearning-Läufe, sobald ihre Modelle fertig sind.
#
#   export SBATCH_PARTITION=gpu KNOTEN="--exclude=wr14,wr[20-25]"     # WR-Cluster der H-BRS: nur V100 PCIe (wr15-19)
#   bash cluster/alle_jobs.sh --batch-tokens 4096 --akkumulation 2    # Parameter gehen an de_llm.train
#   SERIE=v2_ bash cluster/alle_jobs.sh                   # zweite Messreihe unter eigenen Namen
#
# Für vergleichbare Zeiten und Energie müssen alle Jobs denselben GPU-Typ bekommen: entweder über KNOTEN
# (weitere sbatch-Optionen) oder, wo das Cluster Typen kennt, über GRES, z. B. GRES=gpu:a100:1.
set -euo pipefail
cd "$(dirname "$0")/.."

GRES="${GRES:-gpu:1}"
S="${SERIE:-}"
KNOTEN="${KNOTEN:-}"
case "$GRES$KNOTEN" in gpu:*:*|*--exclude*|*--nodelist*|*--constraint*) ;; *) echo "Hinweis: weder GPU-Typ (GRES) noch KNOTEN gesetzt, Jobs können auf verschiedener Hardware landen." ;; esac
set -f   # wr[20-25] nicht als Dateimuster lesen
test -f daten/erweitert_ohne_p001_wohnort/train.json || { echo "Daten fehlen: erst python -m de_llm.vorbereiten"; exit 1; }

schicke() { local id; id=$(sbatch --parsable --gres="$GRES" $KNOTEN "$@"); echo "${id%%;*}"; }
trainiere() { LAUF="$1" DATEN="$2" schicke --job-name="$1" cluster/train_job.sh "${@:3}"; }
verlerne() {  # Name, Szenario, Referenzlauf, Job-IDs der Modelle
    schicke --job-name="$1" --dependency="afterok:$4" cluster/unlearning_job.sh --szenario "$2" --methode npo \
        --daten daten/erweitert --start "checkpoints/${S}erweitert/fakten.pt" \
        --referenz "checkpoints/$3/fakten.pt" --ziel "checkpoints/unlearning/$1"
}

modell=$(trainiere "${S}erweitert" daten/erweitert "$@")
ref_person=$(trainiere "${S}erweitert_ohne_p001" daten/erweitert_ohne_p001 "$@")
ref_wohnort=$(trainiere "${S}erweitert_ohne_p001_wohnort" daten/erweitert_ohne_p001_wohnort "$@")
person=$(verlerne "${S}person_npo" forget_person "${S}erweitert_ohne_p001" "$modell:$ref_person")
wohnort=$(verlerne "${S}wohnort_npo" forget_attribute "${S}erweitert_ohne_p001_wohnort" "$modell:$ref_wohnort")

echo "Training: $modell (Modell), $ref_person und $ref_wohnort (Referenzmodelle)"
echo "Unlearning: $person (Person), $wohnort (Wohnort), starten nach den Trainings"
echo "Status: squeue -u \$USER   Danach: python -m de_llm.auswertung"
