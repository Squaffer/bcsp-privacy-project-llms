#!/bin/bash
# Slurm-Job: Phase 1 (de_llm.train), Phase 2 (de_llm.fakten) und Auswertung hintereinander.
#
# Aufruf aus dem Projektordner, weitere Parameter gehen an de_llm.train:
#   sbatch cluster/train_job.sh                                        # aktualisierte Daten -> checkpoints/erweitert
#   LAUF=erweitert_ohne_p001 DATEN=daten/erweitert_ohne_p001 sbatch cluster/train_job.sh      # Referenzmodell
#   LAUF=probe FAKTEN_EPOCHEN=1 sbatch --time=00:30:00 cluster/train_job.sh --max-schritte 20
#   LAUF=weiter sbatch cluster/train_job.sh --start checkpoints/germanquad_124m/fakten.pt --epochen 1
#   LAUF=neue_daten DATEN=daten/neue_split_data sbatch cluster/train_job.sh
#   LAUF=robust PARAPHRASEN=4 sbatch cluster/train_job.sh --bf16      # umformulierte Fragen, bfloat16
# Umgebungsvariablen: LAUF (Ordner in checkpoints/), DATEN (Ordner mit train.json und validation.json),
# FAKTEN_EPOCHEN (Epochen in Phase 2, Standard 15), PARAPHRASEN (umformulierte Fakten-Fragen in
# Phase 1 und 2, 0-4, Standard 0).
# Alle Jobs einer Messreihe schickt cluster/alle_jobs.sh ab. Zeit, Energie und Rechenschritte landen in
# messungen/$LAUF/.
#
# Partition und Konto ohne Änderung an dieser Datei setzen (vor sbatch):
#   export SBATCH_PARTITION=<partition> SBATCH_ACCOUNT=<konto>
# Module des Clusters: export MODULE="python cuda" (Namen aus "module avail")
#SBATCH --job-name=de_llm
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=train_%j.log

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
if [ -n "${MODULE:-}" ]; then set +u; module load $MODULE; set -u; fi
source .venv/bin/activate
export TIKTOKEN_CACHE_DIR="$PWD/.tiktoken"   # mit python -m de_llm.vorbereiten auf dem Login-Knoten füllen

LAUF="${LAUF:-erweitert}"
DATEN="${DATEN:-daten/erweitert}"
PARAPHRASEN="${PARAPHRASEN:-0}"
hostname; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

# 8192 Tokens pro Schritt wie auf dem Mac (2048 x 4), nur ohne Akkumulation; braucht ca. 20 GB GPU-Speicher.
# GPU mit 16 GB: --batch-tokens 4096 --akkumulation 2 anhängen (spätere Parameter überschreiben).
python -u -m de_llm.train --lauf "$LAUF" --daten "$DATEN" --batch-tokens 8192 --akkumulation 1 \
    --paraphrasen "$PARAPHRASEN" "$@"
python -u -m de_llm.fakten --start "checkpoints/$LAUF/bester.pt" --daten "$DATEN" --epochen "${FAKTEN_EPOCHEN:-15}" \
    --paraphrasen "$PARAPHRASEN"
python -u -m de_llm.evaluieren --checkpoint "checkpoints/$LAUF/fakten.pt" --daten "$DATEN"
