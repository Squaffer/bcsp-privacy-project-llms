#!/bin/bash
# Slurm-Job: Unlearning (de_llm.unlearning) mit anschließender Auswertung gegen Start- und Referenzmodell.
#
# Aufruf aus dem Projektordner, alle Parameter gehen an de_llm.unlearning:
#   sbatch cluster/unlearning_job.sh                                         # forget_person, npo, 40 Schritte
#   sbatch cluster/unlearning_job.sh --szenario forget_attribute --methode npo
#   sbatch cluster/unlearning_job.sh --methode gd --schritte 60 --ziel checkpoints/unlearning/gd_60
#   sbatch cluster/unlearning_job.sh --start checkpoints/referenz_ohne_p001/fakten.pt --schritte 0   # nur auswerten
#   sbatch cluster/unlearning_job.sh --daten daten/erweitert --start checkpoints/erweitert/fakten.pt \
#       --referenz checkpoints/erweitert_ohne_p001/fakten.pt --ziel checkpoints/unlearning/person_npo  # aktualisierte Daten
# Messdaten (Zeit, Energie, Rechenschritte, Logits): messungen/<Name von --ziel>/.
# Ergebnis: checkpoints/unlearning/<szenario>_<methode>/modell.pt und bericht.json, Log in unlearning_<jobid>.log.
#
# Partition und Konto ohne Änderung an dieser Datei setzen (vor sbatch):
#   export SBATCH_PARTITION=<partition> SBATCH_ACCOUNT=<konto>
# Module des Clusters: export MODULE="python cuda" (Namen aus "module avail")
#SBATCH --job-name=de_llm_unlearning
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=unlearning_%j.log

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
if [ -n "${MODULE:-}" ]; then set +u; module load $MODULE; set -u; fi
source .venv/bin/activate
export TIKTOKEN_CACHE_DIR="$PWD/.tiktoken"   # mit python -m de_llm.vorbereiten auf dem Login-Knoten füllen

hostname; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python -u -m de_llm.unlearning "$@"
