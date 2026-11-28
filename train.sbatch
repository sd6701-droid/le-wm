#!/bin/bash
# Train LeWM on BigPurple. Submit from the repo root:
#   sbatch train.sbatch
# Extra arguments are passed to train.py as Hydra overrides:
#   sbatch train.sbatch data=pusht trainer.max_epochs=50
#
# L40S and A100 support bf16 (the precision in config/train/lewm.yaml).
# Avoid the gpu4_* and gpu8_* V100 partitions, which do not.

#SBATCH --job-name=lewm-train
#SBATCH --partition=gl40s_short
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=4:00:00
#SBATCH --output=%x-%j.out

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"

# conda's activate scripts can reference unset variables
set +u
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate lewm
set -u

export STABLEWM_HOME="${STABLEWM_HOME:-/gpfs/scratch/$USER/stable-wm}"

# Keep local WandB files out of the repo
export WANDB_DIR="/gpfs/scratch/$USER/wandb"
mkdir -p "$WANDB_DIR"

# Keep caches off the small home quota (stable-pretraining writes run folders
# to ~/.cache/stable-pretraining by default)
export XDG_CACHE_HOME="/gpfs/scratch/$USER/.cache"
export SPT_CACHE_DIR="$XDG_CACHE_HOME/stable-pretraining"
export WANDB_CACHE_DIR="$XDG_CACHE_HOME/wandb"
export WANDB_DATA_DIR="$XDG_CACHE_HOME/wandb-data"
export HF_HOME="$XDG_CACHE_HOME/huggingface"
export TORCH_HOME="$XDG_CACHE_HOME/torch"
mkdir -p "$SPT_CACHE_DIR"

# Gives each job its own WandB run and checkpoints. Without subdir, every job
# shares one checkpoint folder and can resume from another job's weights.
RUN_ID="lewm-$SLURM_JOB_ID"

echo "Job $SLURM_JOB_ID on $(hostname), started $(date)"
echo "STABLEWM_HOME=$STABLEWM_HOME"
echo "RUN_ID=$RUN_ID"
nvidia-smi --query-gpu=name,memory.total --format=csv

if [[ $# -eq 0 ]]; then
    set -- data=pusht
fi

python train.py subdir="$RUN_ID" output_model_name="$RUN_ID" "$@"

echo "Finished $(date)"
