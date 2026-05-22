#!/usr/bin/env bash
#SBATCH -J phase2-libero-eval
#SBATCH -p gpu
#SBATCH -N 1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=500G
#SBATCH -t 5-00:00:00
#SBATCH --exclude=server08,server14,server21,server22
#SBATCH -o slurm-%j.out
#SBATCH -e slurm-%j.err

set -euo pipefail

repo_root="/public/home/chenglongyan/workspace/AnchorVLA"
cd "${repo_root}"

export EVAL_RUN_ID="${EVAL_RUN_ID:-phase2_libero_goal_eval_${SLURM_JOB_ID}}"
export MIN_STEP="${MIN_STEP:-30000}"
export NUM_TRIALS_PER_TASK="${NUM_TRIALS_PER_TASK:-50}"
export B_GPU="${B_GPU:-0}"
export C_GPU="${C_GPU:-1}"
export B_BASE_PORT="${B_BASE_PORT:-11100}"
export C_BASE_PORT="${C_BASE_PORT:-12100}"
export PYTHONUNBUFFERED="${PYTHONUNBUFFERED:-1}"
export NO_ALBUMENTATIONS_UPDATE="${NO_ALBUMENTATIONS_UPDATE:-1}"

log_dir="results/libero_goal/${EVAL_RUN_ID}/slurm_logs"
mkdir -p "${log_dir}"
exec > >(stdbuf -oL tee -a "${log_dir}/job_${SLURM_JOB_ID}.log") 2>&1

echo "job_id=${SLURM_JOB_ID}"
echo "host=$(hostname)"
echo "start_time=$(date --iso-8601=seconds)"
echo "repo_root=${repo_root}"
echo "EVAL_RUN_ID=${EVAL_RUN_ID}"
echo "MIN_STEP=${MIN_STEP}"
echo "NUM_TRIALS_PER_TASK=${NUM_TRIALS_PER_TASK}"
echo "B_GPU=${B_GPU}"
echo "C_GPU=${C_GPU}"
echo "B_BASE_PORT=${B_BASE_PORT}"
echo "C_BASE_PORT=${C_BASE_PORT}"
nvidia-smi

scripts/run_scripts/run_phase2_libero_goal_eval_parallel.sh

echo "end_time=$(date --iso-8601=seconds)"
