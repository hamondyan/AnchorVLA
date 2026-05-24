#!/usr/bin/env bash
#SBATCH -J anchorvla-train
#SBATCH -p gpu
#SBATCH -N 1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=1000G
#SBATCH -t 5-00:00:00
#SBATCH -o slurm-%j.out
#SBATCH -e slurm-%j.err

set -euo pipefail

repo_root="/public/home/chenglongyan/workspace/AnchorVLA"
cd "${repo_root}"

export CONDA_PREFIX="/public/home/chenglongyan/apps/miniconda3/envs/internvla-m1"
export CONDA_DEFAULT_ENV="internvla-m1"
export PATH="${CONDA_PREFIX}/bin:${PATH}"
export PYTHONUNBUFFERED="${PYTHONUNBUFFERED:-1}"
export NO_ALBUMENTATIONS_UPDATE="${NO_ALBUMENTATIONS_UPDATE:-1}"
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-bond0}"
export MAIN_PROCESS_PORT="${MAIN_PROCESS_PORT:-$((20000 + (${SLURM_JOB_ID:-0} % 40000)))}"
if [[ -n "${TRAIN_CUDA_VISIBLE_DEVICES:-}" ]]; then
  export CUDA_VISIBLE_DEVICES="${TRAIN_CUDA_VISIBLE_DEVICES}"
fi
if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  echo "CUDA_VISIBLE_DEVICES must be set by Slurm or TRAIN_CUDA_VISIBLE_DEVICES" >&2
  exit 1
fi

CONFIG_YAML="${CONFIG_YAML:?CONFIG_YAML is required}"
RUN_ROOT_DIR="${RUN_ROOT_DIR:-./playground/Checkpoints}"
RUN_ID="${RUN_ID:?RUN_ID is required}"
DATA_MIX="${DATA_MIX:-libero_anchor_4suite}"
DS_CONFIG="${DS_CONFIG:-InternVLA/config/deepseeds/zero2_bf16.yaml}"
PER_DEVICE_BATCH_SIZE="${PER_DEVICE_BATCH_SIZE:-32}"
GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-1}"
MAX_TRAIN_STEPS="${MAX_TRAIN_STEPS:-100000}"
SAVE_INTERVAL="${SAVE_INTERVAL:-10000}"
EVAL_INTERVAL="${EVAL_INTERVAL:-1000000}"
LOGGING_FREQUENCY="${LOGGING_FREQUENCY:-10}"
WANDB_MODE="${WANDB_MODE:-online}"
OUT_DIR="${RUN_ROOT_DIR}/${RUN_ID}"

export WANDB_MODE
mkdir -p "${OUT_DIR}"
exec > >(stdbuf -oL tee -a "${OUT_DIR}/train_${SLURM_JOB_ID:-manual}.txt") 2>&1

echo "job_name=${SLURM_JOB_NAME:-anchorvla-train}"
echo "slurm_job_id=${SLURM_JOB_ID:-manual}"
echo "host=$(hostname)"
echo "start_time=$(date --iso-8601=seconds)"
echo "repo_root=${repo_root}"
echo "CONFIG_YAML=${CONFIG_YAML}"
echo "RUN_ID=${RUN_ID}"
echo "RUN_ROOT_DIR=${RUN_ROOT_DIR}"
echo "DATA_MIX=${DATA_MIX}"
echo "DS_CONFIG=${DS_CONFIG}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}"
echo "PER_DEVICE_BATCH_SIZE=${PER_DEVICE_BATCH_SIZE}"
echo "GRADIENT_ACCUMULATION_STEPS=${GRADIENT_ACCUMULATION_STEPS}"
echo "MAX_TRAIN_STEPS=${MAX_TRAIN_STEPS}"
echo "SAVE_INTERVAL=${SAVE_INTERVAL}"
echo "EVAL_INTERVAL=${EVAL_INTERVAL}"
echo "WANDB_MODE=${WANDB_MODE}"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi
else
  echo "nvidia-smi not found in PATH; skipping GPU inventory log"
fi

CONFIG_YAML="${CONFIG_YAML}" \
RUN_ROOT_DIR="${RUN_ROOT_DIR}" \
RUN_ID="${RUN_ID}" \
DATA_MIX="${DATA_MIX}" \
DS_CONFIG="${DS_CONFIG}" \
PER_DEVICE_BATCH_SIZE="${PER_DEVICE_BATCH_SIZE}" \
GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS}" \
MAX_TRAIN_STEPS="${MAX_TRAIN_STEPS}" \
SAVE_INTERVAL="${SAVE_INTERVAL}" \
bash scripts/run_scripts/run_libero_train.sh \
  --trainer.eval_interval "${EVAL_INTERVAL}" \
  --trainer.logging_frequency "${LOGGING_FREQUENCY}" \
  "$@"

echo "end_time=$(date --iso-8601=seconds)"
