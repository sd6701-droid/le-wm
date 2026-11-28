#!/bin/bash
# Joins the downloaded chunks of one archive, checks it against Hugging Face's
# sha256, and decompresses it into DATA_DIR. Submitted by download_data.sh,
# which sets FILE, SIZE, SHA, N, PART_DIR and DATA_DIR.

#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=4:00:00

set -euo pipefail

ARCHIVE="$DATA_DIR/_archives/$FILE"
echo "Combining $N chunks into $ARCHIVE on $(hostname), started $(date)"

# conda's activate scripts can reference unset variables
set +u
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate lewm
set -u

if ! command -v zstd >/dev/null; then
    echo "zstd not found. Install it with: conda install -n lewm -c conda-forge zstd" >&2
    exit 1
fi

PARTS=()
for ((i = 0; i < N; i++)); do
    PARTS+=("$(printf '%s/part_%05d' "$PART_DIR" "$i")")
done
cat "${PARTS[@]}" > "$ARCHIVE.tmp"

GOT=$(stat -c %s "$ARCHIVE.tmp")
if [[ $GOT -ne $SIZE ]]; then
    echo "Archive has $GOT bytes, expected $SIZE" >&2
    exit 1
fi
echo "$SHA  $ARCHIVE.tmp" | sha256sum -c -
mv "$ARCHIVE.tmp" "$ARCHIVE"
rm -rf "$PART_DIR"

if [[ $FILE == *.tar.zst ]]; then
    tar -I "zstd -d -T$SLURM_CPUS_PER_TASK" -xvf "$ARCHIVE" -C "$DATA_DIR"
else
    zstd -d -f -T"$SLURM_CPUS_PER_TASK" "$ARCHIVE" -o "$DATA_DIR/${FILE%.zst}"
fi

echo "Contents of $DATA_DIR:"
ls -lh "$DATA_DIR"
echo "Finished $(date)"
