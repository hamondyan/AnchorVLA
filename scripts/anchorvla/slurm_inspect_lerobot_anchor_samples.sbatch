#!/usr/bin/env bash
#SBATCH -J anchorvla-sample-inspect
#SBATCH -p gpu
#SBATCH -N 1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH -t 01:00:00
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

DATASET_ROOT="${DATASET_ROOT:-playground/Datasets/LEROBOT_LIBERO_DATA}"
NUM_SAMPLES="${NUM_SAMPLES:-4}"
OUT_DIR="${OUT_DIR:-results/anchorvla/sample_inspect/${SLURM_JOB_ID:-manual}}"

mkdir -p "${OUT_DIR}"
exec > >(stdbuf -oL tee -a "${OUT_DIR}/inspect.log") 2>&1

echo "host=$(hostname)"
echo "start_time=$(date --iso-8601=seconds)"
echo "DATASET_ROOT=${DATASET_ROOT}"
echo "NUM_SAMPLES=${NUM_SAMPLES}"

python scripts/anchorvla/inspect_lerobot_anchor_samples.py \
  --dataset-root "${DATASET_ROOT}" \
  --num-samples "${NUM_SAMPLES}" \
  --output-json "${OUT_DIR}/samples.json"

echo "end_time=$(date --iso-8601=seconds)"
