#!/bin/bash
#SBATCH --partition=gl40s_short
#SBATCH --gres=gpu:l40s:1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --job-name=lewm-eval
#SBATCH --output=/gpfs/scratch/sd6701/personal/salt/le-wm/logs/%x_%j.log
#SBATCH --error=/gpfs/scratch/sd6701/personal/salt/le-wm/logs/%x_%j.err

# Evaluate a trained LeWM checkpoint with MPC planning and log to WandB.
#   mkdir -p logs && sbatch eval.sbatch
# Another run or epoch (path is relative to $STABLEWM_HOME/checkpoints):
#   sbatch --export=ALL,POLICY=lewm-pusht-<jobid>/weights_epoch_50.pt eval.sbatch
# Extra arguments are passed to eval.py as Hydra overrides:
#   sbatch eval.sbatch eval.num_eval=100 seed=1

set -uo pipefail

WORKDIR=/gpfs/scratch/sd6701/personal/salt/le-wm
DATA_DIR=/gpfs/scratch/sd6701/personal/salt/datasets/lewm_dataset
CONFIG="${CONFIG:-pusht}"
DATASET="${DATASET:-pusht_expert_train}"   # no .h5 extension
POLICY="${POLICY:-lewm-pusht-30275476/weights_epoch_100.pt}"

cd "${WORKDIR}"

# conda's activate scripts can reference unset variables
set +u
eval "$(conda shell.bash hook)"
conda activate /gpfs/scratch/sd6701/conda-envs/lewm
set -u

export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
export SDL_VIDEODRIVER=dummy   # PushT renders with pygame; no display on the node

# Home is over its quota: keep every cache on scratch.
export STABLEWM_HOME=/gpfs/scratch/sd6701/stable-wm
export XDG_CACHE_HOME=/gpfs/scratch/sd6701/.cache
export HF_HOME=${XDG_CACHE_HOME}/huggingface
export TORCH_HOME=${XDG_CACHE_HOME}/torch
export WANDB_DIR=/gpfs/scratch/sd6701/wandb
export WANDB_CONFIG_DIR=/gpfs/scratch/sd6701/wandb/config
export WANDB_CACHE_DIR=/gpfs/scratch/sd6701/wandb/cache
export WANDB_DATA_DIR=/gpfs/scratch/sd6701/wandb/data
export WANDB__SERVICE_WAIT=300

if [[ ! -s "${STABLEWM_HOME}/checkpoints/${POLICY}" ]]; then
  echo "checkpoint not found: ${STABLEWM_HOME}/checkpoints/${POLICY}" >&2
  exit 1
fi
if [[ ! -s "${DATA_DIR}/${DATASET}.h5" ]]; then
  echo "dataset not found: ${DATA_DIR}/${DATASET}.h5" >&2
  exit 1
fi

echo "[$(date '+%F %T')] job=${SLURM_JOB_ID} host=$(hostname) policy=${POLICY}"
nvidia-smi --query-gpu=name,memory.total --format=csv

# The absolute dataset path makes the loader ignore its default datasets folder.
python eval.py --config-name="${CONFIG}" \
  policy="${POLICY}" \
  eval.dataset_name="${DATA_DIR}/${DATASET}" \
  wandb.enabled=true \
  "$@"
