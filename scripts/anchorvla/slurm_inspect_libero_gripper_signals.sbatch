#!/usr/bin/env bash
#SBATCH -J anchorvla-gripper-inspect
#SBATCH -p gpu
#SBATCH -N 1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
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

OUT_DIR="${OUT_DIR:-results/anchorvla/gripper_signal_inspect/${SLURM_JOB_ID:-manual}}"
mkdir -p "${OUT_DIR}"
exec > >(stdbuf -oL tee -a "${OUT_DIR}/inspect.log") 2>&1

echo "host=$(hostname)"
echo "start_time=$(date --iso-8601=seconds)"

python scripts/anchorvla/inspect_libero_gripper_signals.py | tee "${OUT_DIR}/signals.json"

echo "end_time=$(date --iso-8601=seconds)"
