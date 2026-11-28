#!/bin/bash
# Downloads one byte range of a dataset archive. Submitted by download_data.sh,
# which sets URL, SIZE, CHUNK and PART_DIR; do not sbatch this directly.

#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=2:00:00

set -euo pipefail

i=$SLURM_ARRAY_TASK_ID
START=$((i * CHUNK))
END=$((START + CHUNK - 1))
(( END >= SIZE )) && END=$((SIZE - 1))
EXPECTED=$((END - START + 1))
PART=$(printf '%s/part_%05d' "$PART_DIR" "$i")

# A resubmitted job skips chunks that are already complete
if [[ -f "$PART" && $(stat -c %s "$PART") -eq $EXPECTED ]]; then
    echo "Chunk $i already done"
    exit 0
fi

echo "Chunk $i: bytes $START-$END on $(hostname), started $(date)"
curl -fL --retry 10 --retry-all-errors --retry-delay 10 \
    -r "$START-$END" -o "$PART.tmp" "$URL"

GOT=$(stat -c %s "$PART.tmp")
if [[ $GOT -ne $EXPECTED ]]; then
    echo "Chunk $i has $GOT bytes, expected $EXPECTED" >&2
    exit 1
fi
mv "$PART.tmp" "$PART"
echo "Finished $(date)"
