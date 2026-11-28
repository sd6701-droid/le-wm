#!/bin/bash
# Stage all changes, commit them and push the current branch.
# Usage: ./gitpush.sh "commit message"
# Skips Python caches, Slurm logs, checkpoints, and WandB and Hydra run folders.

set -euo pipefail

cd "$(dirname "$0")"

if [[ $# -ne 1 || -z "$1" ]]; then
    echo "Usage: ./gitpush.sh \"commit message\"" >&2
    exit 1
fi

git add -A -- . \
    ':(exclude,glob)**/__pycache__/**' \
    ':(exclude,glob)**/*.out' \
    ':(exclude,glob)**/*.ckpt' \
    ':(exclude,glob)wandb/**' \
    ':(exclude,glob)logs/**' \
    ':(exclude,glob)outputs/**'

if git diff --cached --quiet; then
    echo "Nothing new to commit."
else
    git status --short
    git commit -m "$1"
fi

git push -u origin HEAD
