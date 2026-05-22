#!/usr/bin/env bash
#SBATCH -J anchorvla-state-target-viz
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
export NO_ALBUMENTATIONS_UPDATE="${NO_ALBUMENTATIONS_UPDATE:-1}"

DATASET_ROOT="${DATASET_ROOT:-playground/Datasets/LEROBOT_LIBERO_DATA}"
OUT_DIR="${OUT_DIR:-results/anchorvla/state_target_visualization/${SLURM_JOB_ID:-manual}}"
EPISODES_PER_SUITE="${EPISODES_PER_SUITE:-2}"
SKIP_ENV_CHECK="${SKIP_ENV_CHECK:-1}"

mkdir -p "${OUT_DIR}"
mkdir -p "${OUT_DIR}/mplconfig"
export MPLCONFIGDIR="${OUT_DIR}/mplconfig"
exec > >(stdbuf -oL tee -a "${OUT_DIR}/run.log") 2>&1

echo "host=$(hostname)"
echo "start_time=$(date --iso-8601=seconds)"
echo "DATASET_ROOT=${DATASET_ROOT}"
echo "OUT_DIR=${OUT_DIR}"
echo "EPISODES_PER_SUITE=${EPISODES_PER_SUITE}"
echo "SKIP_ENV_CHECK=${SKIP_ENV_CHECK}"
echo "MPLCONFIGDIR=${MPLCONFIGDIR}"

extra_args=()
if [[ "${SKIP_ENV_CHECK}" == "1" ]]; then
  extra_args+=(--skip-env-check)
fi

python - <<'PY'
import time
for name in ["numpy", "pandas", "matplotlib"]:
    t = time.time()
    __import__(name)
    print(f"import {name}: {time.time() - t:.2f}s", flush=True)
PY

python scripts/anchorvla/check_libero_state_and_visualize_targets.py \
  --dataset-root "${DATASET_ROOT}" \
  --output-dir "${OUT_DIR}" \
  --episodes-per-suite "${EPISODES_PER_SUITE}" \
  "${extra_args[@]}"

echo "end_time=$(date --iso-8601=seconds)"
