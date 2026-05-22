#!/usr/bin/env bash
#SBATCH -J phase2-libero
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

# Edit these defaults when submitting the script without command-line overrides.
DEFAULT_EXPERIMENT="B"  # B or C
DEFAULT_JOB_NAME=""  # Empty means derive from EXPERIMENT.
DEFAULT_RUN_ROOT_DIR="./playground/Checkpoints"
DEFAULT_BASE_VLM="playground/Pretrained_models/InternVLA-M1"
DEFAULT_DATA_ROOT_DIR="playground/Datasets/LEROBOT_LIBERO_DATA"
DEFAULT_DS_CONFIG="InternVLA/config/deepseeds/zero1_bf16.yaml"
DEFAULT_CUDA_VISIBLE_DEVICES="0,1,2,3"
DEFAULT_PER_DEVICE_BATCH_SIZE="40"
DEFAULT_GRADIENT_ACCUMULATION_STEPS="1"
DEFAULT_WANDB_MODE="online"
DEFAULT_LOGGING_FREQUENCY="10"

experiment="${EXPERIMENT:-${DEFAULT_EXPERIMENT}}"
case "${experiment}" in
  B)
    default_config_yaml="InternVLA/config/training/phase2/libero_goal_B_prefix_dino_xattn.yaml"
    default_run_id="phase2_B_prefix_dino_xattn_libero_goal_gpus4_bz40"
    default_job_name="phase2-B-bz40"
    ;;
  C)
    default_config_yaml="InternVLA/config/training/phase2/libero_goal_C_adaln_dino_xattn.yaml"
    default_run_id="phase2_C_adaln_dino_xattn_libero_goal_gpus4_bz40"
    default_job_name="phase2-C-bz40"
    ;;
  *)
    echo "EXPERIMENT must be B or C, got: ${experiment}" >&2
    exit 1
    ;;
esac

export CONFIG_YAML="${CONFIG_YAML:-${default_config_yaml}}"
export RUN_ID="${RUN_ID:-${default_run_id}}"
export RUN_ROOT_DIR="${RUN_ROOT_DIR:-${DEFAULT_RUN_ROOT_DIR}}"
export BASE_VLM="${BASE_VLM:-${DEFAULT_BASE_VLM}}"
export DATA_ROOT_DIR="${DATA_ROOT_DIR:-${DEFAULT_DATA_ROOT_DIR}}"
export DS_CONFIG="${DS_CONFIG:-${DEFAULT_DS_CONFIG}}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-${DEFAULT_CUDA_VISIBLE_DEVICES}}"
export PER_DEVICE_BATCH_SIZE="${PER_DEVICE_BATCH_SIZE:-${DEFAULT_PER_DEVICE_BATCH_SIZE}}"
export GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-${DEFAULT_GRADIENT_ACCUMULATION_STEPS}}"
export WANDB_MODE="${WANDB_MODE:-${DEFAULT_WANDB_MODE}}"
export PYTHONUNBUFFERED="${PYTHONUNBUFFERED:-1}"
export NO_ALBUMENTATIONS_UPDATE="${NO_ALBUMENTATIONS_UPDATE:-1}"

if [[ -n "${DEFAULT_JOB_NAME}" ]]; then
  default_job_name="${DEFAULT_JOB_NAME}"
fi
job_name="${JOB_NAME:-${default_job_name}}"
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
  scontrol update "JobId=${SLURM_JOB_ID}" "JobName=${job_name}" >/dev/null || true
fi

export CONDA_PREFIX="/public/home/chenglongyan/apps/miniconda3/envs/internvla-m1"
export CONDA_DEFAULT_ENV="internvla-m1"
export PATH="${CONDA_PREFIX}/bin:${PATH}"

output_dir="${RUN_ROOT_DIR}/${RUN_ID}"
mkdir -p "${output_dir}"
exec > >(stdbuf -oL tee -a "${output_dir}/train_${SLURM_JOB_ID:-manual}.txt") 2>&1

echo "job_name=${job_name}"
echo "slurm_job_id=${SLURM_JOB_ID:-manual}"
echo "host=$(hostname)"
echo "start_time=$(date --iso-8601=seconds)"
echo "repo_root=${repo_root}"
echo "CONFIG_YAML=${CONFIG_YAML}"
echo "RUN_ID=${RUN_ID}"
echo "RUN_ROOT_DIR=${RUN_ROOT_DIR}"
echo "BASE_VLM=${BASE_VLM}"
echo "DATA_ROOT_DIR=${DATA_ROOT_DIR}"
echo "DS_CONFIG=${DS_CONFIG}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo "PER_DEVICE_BATCH_SIZE=${PER_DEVICE_BATCH_SIZE}"
echo "GRADIENT_ACCUMULATION_STEPS=${GRADIENT_ACCUMULATION_STEPS}"
echo "WANDB_MODE=${WANDB_MODE}"
echo "LOGGING_FREQUENCY=${LOGGING_FREQUENCY:-${DEFAULT_LOGGING_FREQUENCY}}"
nvidia-smi

bash scripts/run_scripts/run_libero_train.sh \
  --trainer.logging_frequency "${LOGGING_FREQUENCY:-${DEFAULT_LOGGING_FREQUENCY}}"

echo "end_time=$(date --iso-8601=seconds)"
