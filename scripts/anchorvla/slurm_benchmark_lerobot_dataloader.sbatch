#!/usr/bin/env bash
#SBATCH -J anchorvla-dl-bench
#SBATCH -p gpu
#SBATCH -N 1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH -t 02:00:00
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

CONFIG_YAML="${CONFIG_YAML:-${CONFIG:-InternVLA/config/training/anchorvla_traj_libero_4suite.yaml}}"
DATA_MIX="${DATA_MIX:-libero_anchor_4suite}"
BATCH_SIZE="${BATCH_SIZE:-11}"
NUM_WORKERS="${NUM_WORKERS:-8}"
NUM_BATCHES="${NUM_BATCHES:-100}"
WARMUP_BATCHES="${WARMUP_BATCHES:-10}"
OUT_DIR="${OUT_DIR:-results/anchorvla/dataloader_benchmarks/${SLURM_JOB_ID:-manual}}"

mkdir -p "${OUT_DIR}"
exec > >(stdbuf -oL tee -a "${OUT_DIR}/benchmark.log") 2>&1

echo "host=$(hostname)"
echo "start_time=$(date --iso-8601=seconds)"
echo "CONFIG_YAML=${CONFIG_YAML}"
echo "DATA_MIX=${DATA_MIX}"
echo "BATCH_SIZE=${BATCH_SIZE}"
echo "NUM_WORKERS=${NUM_WORKERS}"
echo "NUM_BATCHES=${NUM_BATCHES}"
echo "WARMUP_BATCHES=${WARMUP_BATCHES}"

python scripts/anchorvla/benchmark_lerobot_dataloader.py \
  --config-yaml "${CONFIG_YAML}" \
  --data-mix "${DATA_MIX}" \
  --batch-size "${BATCH_SIZE}" \
  --num-workers "${NUM_WORKERS}" \
  --num-batches "${NUM_BATCHES}" \
  --warmup-batches "${WARMUP_BATCHES}" \
  | tee "${OUT_DIR}/baseline.json"

python scripts/anchorvla/benchmark_lerobot_dataloader.py \
  --config-yaml "${CONFIG_YAML}" \
  --data-mix "${DATA_MIX}" \
  --batch-size "${BATCH_SIZE}" \
  --num-workers "${NUM_WORKERS}" \
  --num-batches "${NUM_BATCHES}" \
  --warmup-batches "${WARMUP_BATCHES}" \
  --return-state \
  --return-anchor-targets \
  | tee "${OUT_DIR}/anchor_targets_1.json"

python scripts/anchorvla/benchmark_lerobot_dataloader.py \
  --config-yaml "${CONFIG_YAML}" \
  --data-mix "${DATA_MIX}" \
  --batch-size "${BATCH_SIZE}" \
  --num-workers "${NUM_WORKERS}" \
  --num-batches "${NUM_BATCHES}" \
  --warmup-batches "${WARMUP_BATCHES}" \
  --return-state \
  --return-anchor-targets \
  | tee "${OUT_DIR}/anchor_targets_2.json"

python scripts/anchorvla/benchmark_lerobot_dataloader.py \
  --config-yaml "${CONFIG_YAML}" \
  --data-mix "${DATA_MIX}" \
  --batch-size "${BATCH_SIZE}" \
  --num-workers "${NUM_WORKERS}" \
  --num-batches "${NUM_BATCHES}" \
  --warmup-batches "${WARMUP_BATCHES}" \
  | tee "${OUT_DIR}/baseline_2.json"

echo "end_time=$(date --iso-8601=seconds)"
