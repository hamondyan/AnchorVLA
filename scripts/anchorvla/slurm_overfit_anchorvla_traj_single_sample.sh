#!/usr/bin/env bash
#SBATCH -J anchorvla-traj-overfit
#SBATCH -p gpu
#SBATCH -N 1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=240G
#SBATCH -t 04:00:00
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
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export WANDB_MODE="${WANDB_MODE:-disabled}"
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-bond0}"
export MAIN_PROCESS_PORT="${MAIN_PROCESS_PORT:-$((20000 + (${SLURM_JOB_ID:-0} % 40000)))}"

CONFIG_YAML="${CONFIG_YAML:-${CONFIG:-InternVLA/config/training/anchorvla_traj_libero_4suite.yaml}}"
RUN_ROOT_DIR="${RUN_ROOT_DIR:-./playground/Checkpoints}"
RUN_ID="${RUN_ID:-anchorvla_traj_overfit_one_${SLURM_JOB_ID:-manual}}"
DATA_MIX="${DATA_MIX:-libero_goal}"
PER_DEVICE_BATCH_SIZE="${PER_DEVICE_BATCH_SIZE:-1}"
GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-1}"
MAX_TRAIN_STEPS="${MAX_TRAIN_STEPS:-300}"
SAVE_INTERVAL="${SAVE_INTERVAL:-1000000}"
EVAL_INTERVAL="${EVAL_INTERVAL:-1000000}"
LEARNING_RATE="${LEARNING_RATE:-1.0e-4}"
LOGGING_FREQUENCY="${LOGGING_FREQUENCY:-10}"
OVERFIT_DATASET_INDEX="${OVERFIT_DATASET_INDEX:-0}"
OVERFIT_STEP_INDEX="${OVERFIT_STEP_INDEX:-0}"
OUT_DIR="${RUN_ROOT_DIR}/${RUN_ID}"

mkdir -p "${OUT_DIR}"
exec > >(stdbuf -oL tee -a "${OUT_DIR}/overfit.log") 2>&1

echo "host=$(hostname)"
echo "start_time=$(date --iso-8601=seconds)"
echo "CONFIG_YAML=${CONFIG_YAML}"
echo "RUN_ID=${RUN_ID}"
echo "DATA_MIX=${DATA_MIX}"
echo "MAX_TRAIN_STEPS=${MAX_TRAIN_STEPS}"
echo "LEARNING_RATE=${LEARNING_RATE}"
echo "OVERFIT_DATASET_INDEX=${OVERFIT_DATASET_INDEX}"
echo "OVERFIT_STEP_INDEX=${OVERFIT_STEP_INDEX}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo "MAIN_PROCESS_PORT=${MAIN_PROCESS_PORT}"

CONFIG_YAML="${CONFIG_YAML}" \
RUN_ROOT_DIR="${RUN_ROOT_DIR}" \
RUN_ID="${RUN_ID}" \
DATA_MIX="${DATA_MIX}" \
PER_DEVICE_BATCH_SIZE="${PER_DEVICE_BATCH_SIZE}" \
GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS}" \
MAX_TRAIN_STEPS="${MAX_TRAIN_STEPS}" \
SAVE_INTERVAL="${SAVE_INTERVAL}" \
LEARNING_RATE="${LEARNING_RATE}" \
bash scripts/run_scripts/run_libero_train.sh \
  --trainer.eval_interval "${EVAL_INTERVAL}" \
  --trainer.num_warmup_steps 0 \
  --trainer.logging_frequency "${LOGGING_FREQUENCY}" \
  --datasets.vla_data.debug_fixed_sample.enabled true \
  --datasets.vla_data.debug_fixed_sample.dataset_index "${OVERFIT_DATASET_INDEX}" \
  --datasets.vla_data.debug_fixed_sample.step_index "${OVERFIT_STEP_INDEX}" \
  "$@"

echo "end_time=$(date --iso-8601=seconds)"
