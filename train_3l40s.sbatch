#!/bin/bash
#SBATCH --partition=gl40s_short   # 3-day cap
#SBATCH --gres=gpu:l40s:3
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=3       # one task per GPU: Lightning's DDP on SLURM expects srun to start the ranks
#SBATCH --cpus-per-task=10        # 8 loader workers per rank + headroom
#SBATCH --mem=240G
#SBATCH --time=3-00:00:00
#SBATCH --job-name=lewm-pusht-3l40s
#SBATCH --output=/gpfs/scratch/sd6701/personal/salt/le-wm/logs/%x_%j.log
#SBATCH --error=/gpfs/scratch/sd6701/personal/salt/le-wm/logs/%x_%j.err
#SBATCH --requeue                 # permit self-requeue (time limit + crash, see below)
#SBATCH --open-mode=append        # a requeued attempt appends to the same %j log
#SBATCH --signal=B:USR1@900       # SIGUSR1 to THIS shell 15 min before the time limit

# Train LeWM on 3x L40S for up to 3 days, requeueing on the time limit or a crash.
# The logs folder must exist before submitting (Slurm opens the log first):
#   mkdir -p logs && sbatch train_3l40s.sbatch
# Other datasets: pass DATA and DATASET, and give the job its own name:
#   sbatch --job-name=lewm-cube-3l40s \
#     --export=ALL,DATA=ogb,DATASET=cube_single_expert.h5 train_3l40s.sbatch
# Extra arguments are passed to train.py as Hydra overrides:
#   sbatch train_3l40s.sbatch trainer.max_epochs=50
#
# Resume: stable-pretraining sees SLURM_RESTART_COUNT >= 1 on a requeue, finds
# this job's run folder through $SPT_CACHE_DIR/.slurm_index/<job id>, and loads
# <run_dir>/checkpoints/last.ckpt (written at the end of each epoch). RUN_ID uses
# the job id, which stays the same on requeue, so WandB continues the same run.

set -uo pipefail

WORKDIR=/gpfs/scratch/sd6701/personal/salt/le-wm
DATA_DIR=/gpfs/scratch/sd6701/personal/salt/datasets/lewm_dataset
DATA="${DATA:-pusht}"
DATASET="${DATASET:-pusht_expert_train.h5}"
LOG_DIR="${WORKDIR}/logs"
MAX_CRASH_RESTARTS="${MAX_CRASH_RESTARTS:-5}"  # crashes only; time-limit requeues are uncounted
NUM_WORKERS=$(( ${SLURM_CPUS_PER_TASK:-10} - 2 ))
RUN_ID="${TAG:-lewm}-${DATA}-${SLURM_JOB_ID}"   # TAG names the run, e.g. TAG=lewm-salt-frozen

mkdir -p "${LOG_DIR}"
cd "${WORKDIR}"

# conda's activate scripts can reference unset variables
set +u
eval "$(conda shell.bash hook)"
conda activate /gpfs/scratch/sd6701/conda-envs/lewm
set -u

if [[ ! -s "${DATA_DIR}/${DATASET}" ]]; then
  echo "dataset not found: ${DATA_DIR}/${DATASET}" >&2
  exit 1
fi
if ! python -c "import h5py, hdf5plugin" 2>/dev/null; then
  echo "h5py/hdf5plugin missing (needed to read .h5): pip install h5py hdf5plugin" >&2
  exit 1
fi

export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
# lance (imported by stable-worldmodel, unused for .h5) warns once per loader worker
export PYTHONWARNINGS="ignore::RuntimeWarning,ignore::UserWarning"

# Home is over its quota: keep every cache and run folder on scratch.
export STABLEWM_HOME=/gpfs/scratch/sd6701/stable-wm
export XDG_CACHE_HOME=/gpfs/scratch/sd6701/.cache
export SPT_CACHE_DIR=${XDG_CACHE_HOME}/stable-pretraining
export HF_HOME=${XDG_CACHE_HOME}/huggingface
export TORCH_HOME=${XDG_CACHE_HOME}/torch
export WANDB_DIR=/gpfs/scratch/sd6701/wandb
export WANDB_CONFIG_DIR=/gpfs/scratch/sd6701/wandb/config
export WANDB_CACHE_DIR=/gpfs/scratch/sd6701/wandb/cache
export WANDB_DATA_DIR=/gpfs/scratch/sd6701/wandb/data
export WANDB__SERVICE_WAIT=300
mkdir -p "${STABLEWM_HOME}" "${SPT_CACHE_DIR}" "${WANDB_CONFIG_DIR}" "${WANDB_CACHE_DIR}" "${WANDB_DATA_DIR}"

if [[ -z "${WANDB_API_KEY:-}" ]] && ! grep -q "machine" "${HOME}/.netrc" 2>/dev/null; then
  echo "wandb auth missing: set WANDB_API_KEY or run 'wandb login' to create ~/.netrc" >&2
  exit 1
fi

echo "[$(date '+%F %T')] job=${SLURM_JOB_ID} restart=${SLURM_RESTART_COUNT:-0} host=$(hostname)"
echo "run_id=${RUN_ID} data=${DATA} dataset=${DATA_DIR}/${DATASET} workers/rank=${NUM_WORKERS}"
nvidia-smi --query-gpu=name,memory.total --format=csv

# -- Time-limit requeue --------------------------------------------------------
TIME_REQUEUE=0
on_time_limit() {
  TIME_REQUEUE=1
  echo "[$(date '+%F %T')] time limit in <15 min; requeueing job ${SLURM_JOB_ID} (restart ${SLURM_RESTART_COUNT:-0} -> $(( ${SLURM_RESTART_COUNT:-0} + 1 )))"
  scontrol requeue "${SLURM_JOB_ID}"
}
trap on_time_limit USR1

srun python train.py \
  data="${DATA}" \
  data.dataset.name="${DATA_DIR}/${DATASET}" \
  subdir="${RUN_ID}" output_model_name="${RUN_ID}" \
  num_workers="${NUM_WORKERS}" \
  trainer.devices="${SLURM_NTASKS_PER_NODE:-3}" \
  "$@" &
SRUN_PID=$!
wait "${SRUN_PID}"
RC=$?
# The USR1 trap interrupts `wait`; keep waiting unless we are requeueing.
while [[ "${TIME_REQUEUE}" -eq 0 ]] && kill -0 "${SRUN_PID}" 2>/dev/null; do
  wait "${SRUN_PID}"
  RC=$?
done

if [[ "${TIME_REQUEUE}" -eq 1 ]]; then
  wait "${SRUN_PID}" 2>/dev/null || true
  exit 0
fi

if [[ "${RC}" -eq 0 ]]; then
  echo "training finished (max_epochs reached)"
  exit 0
fi

# -- Crash requeue -------------------------------------------------------------
CRASH_FILE="${LOG_DIR}/crash_count_${SLURM_JOB_ID}.txt"
CRASHES=$(( $(cat "${CRASH_FILE}" 2>/dev/null || echo 0) + 1 ))
echo "${CRASHES}" > "${CRASH_FILE}"
echo "train.py failed rc=${RC} (crash ${CRASHES}/${MAX_CRASH_RESTARTS})"
if [[ "${CRASHES}" -le "${MAX_CRASH_RESTARTS}" ]]; then
  echo "requeueing job ${SLURM_JOB_ID} after crash"
  scontrol requeue "${SLURM_JOB_ID}"
else
  echo "crash limit reached; NOT requeueing"
fi
exit 1
