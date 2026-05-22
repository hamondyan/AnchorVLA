#!/usr/bin/env bash
#SBATCH -J anchorvla-target-audit
#SBATCH -p gpu
#SBATCH -N 1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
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

DATASET_ROOT="${DATASET_ROOT:-playground/Datasets/LEROBOT_LIBERO_DATA}"
MAX_EPISODES="${MAX_EPISODES:-}"
OUT_DIR="${OUT_DIR:-results/anchorvla/target_audit/${SLURM_JOB_ID:-manual}}"

mkdir -p "${OUT_DIR}"
exec > >(stdbuf -oL tee -a "${OUT_DIR}/audit.log") 2>&1

echo "host=$(hostname)"
echo "start_time=$(date --iso-8601=seconds)"
echo "DATASET_ROOT=${DATASET_ROOT}"
echo "MAX_EPISODES=${MAX_EPISODES:-all}"

cmd=(
  python scripts/anchorvla/audit_libero_anchor_targets.py
  --dataset-root "${DATASET_ROOT}"
)
if [[ -n "${MAX_EPISODES}" ]]; then
  cmd+=(--max-episodes "${MAX_EPISODES}")
else
  cmd+=(--max-episodes -1)
fi

"${cmd[@]}" | tee "${OUT_DIR}/summary.json"

echo "end_time=$(date --iso-8601=seconds)"
