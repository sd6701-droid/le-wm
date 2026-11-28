#!/bin/bash
# Download the LeWM datasets (also used by the LeJEPA baseline) with many Slurm
# jobs at once. Run on the login node from the repo root (do not sbatch it):
#   bash download_data.sh                  # all datasets
#   bash download_data.sh lewm-pusht       # only some
#
# For each dataset archive it submits:
#   1. a job array (download_chunk.sbatch): each task downloads one byte range
#   2. a combine job (combine_data.sbatch), run after every chunk succeeds,
#      that joins the chunks, checks the sha256, and decompresses
#
# Settings (environment variables):
#   DATA_DIR    where the .h5 files end up
#   CHUNK_GB    size of each chunk (default 2)
#   MAX_PARALLEL  most chunk tasks running at once per dataset (default 10)

set -euo pipefail

DATA_DIR="${DATA_DIR:-/gpfs/scratch/$USER/personal/salt/datasets/lewm_dataset}"
CHUNK_GB="${CHUNK_GB:-2}"
MAX_PARALLEL="${MAX_PARALLEL:-10}"
CHUNK=$((CHUNK_GB * 1024 * 1024 * 1024))

if [[ $# -gt 0 ]]; then
    REPOS=("$@")
else
    REPOS=(lewm-pusht lewm-tworooms lewm-cube lewm-reacher)
fi

mkdir -p "$DATA_DIR/_archives" "$DATA_DIR/_logs"

for REPO in "${REPOS[@]}"; do
    # Prints "<file> <size> <sha256>" for each .zst archive in the repo
    curl -sf "https://huggingface.co/api/datasets/quentinll/$REPO/tree/main" | python3 -c '
import json, sys
for d in json.load(sys.stdin):
    if d["path"].endswith(".zst"):
        print(d["path"], d["size"], d["lfs"]["oid"])
' | while read -r FILE SIZE SHA; do
        URL="https://huggingface.co/datasets/quentinll/$REPO/resolve/main/$FILE"
        PART_DIR="$DATA_DIR/_archives/$FILE.parts"
        N=$(( (SIZE + CHUNK - 1) / CHUNK ))
        mkdir -p "$PART_DIR"

        ARRAY_ID=$(sbatch --parsable \
            --job-name="dl-${REPO#lewm-}" \
            --array="0-$((N - 1))%$MAX_PARALLEL" \
            --output="$DATA_DIR/_logs/%x-%A_%a.out" \
            --export=ALL,URL="$URL",SIZE="$SIZE",CHUNK="$CHUNK",PART_DIR="$PART_DIR" \
            download_chunk.sbatch)

        COMBINE_ID=$(sbatch --parsable \
            --job-name="combine-${REPO#lewm-}" \
            --dependency="afterok:$ARRAY_ID" \
            --output="$DATA_DIR/_logs/%x-%j.out" \
            --export=ALL,FILE="$FILE",SIZE="$SIZE",SHA="$SHA",N="$N",PART_DIR="$PART_DIR",DATA_DIR="$DATA_DIR" \
            combine_data.sbatch)

        printf '%-28s %6.1f GB  %3d chunks  array=%s  combine=%s\n' \
            "$FILE" "$(awk "BEGIN{print $SIZE / 1e9}")" "$N" "$ARRAY_ID" "$COMBINE_ID"
    done
done

echo "Logs: $DATA_DIR/_logs    Watch: squeue -u $USER"
