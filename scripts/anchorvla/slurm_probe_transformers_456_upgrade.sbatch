#!/usr/bin/env bash
#SBATCH -J tf456-probe
#SBATCH -p gpu
#SBATCH -N 1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=240G
#SBATCH -t 06:00:00
#SBATCH -o slurm-%j.out
#SBATCH -e slurm-%j.err

set -euo pipefail

repo_root="/public/home/chenglongyan/workspace/AnchorVLA"
cd "${repo_root}"

export PYTHONUNBUFFERED="${PYTHONUNBUFFERED:-1}"
export NO_ALBUMENTATIONS_UPDATE="${NO_ALBUMENTATIONS_UPDATE:-1}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export WANDB_MODE="${WANDB_MODE:-disabled}"
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-bond0}"
export MAIN_PROCESS_PORT="${MAIN_PROCESS_PORT:-$((20000 + (${SLURM_JOB_ID:-0} % 40000)))}"

orig_env="${ORIG_ENV:-/public/home/chenglongyan/apps/miniconda3/envs/internvla-m1}"
conda_bin="${CONDA_BIN:-/public/home/chenglongyan/apps/miniconda3/bin/conda}"
overlay_dir="${OVERLAY_DIR:-/public/home/chenglongyan/apps/miniconda3/envs/internvla-m1-tf456-overlay-${SLURM_JOB_ID:-manual}}"
probe_root="${PROBE_ROOT:-results/anchorvla/transformers_456_probe/${SLURM_JOB_ID:-manual}}"
backup_dir="${probe_root}/original_env_backup"
smoke_run_id="${SMOKE_RUN_ID:-transformers456_anchorvla_smoke_${SLURM_JOB_ID:-manual}}"

mkdir -p "${backup_dir}" "${probe_root}"
exec > >(stdbuf -oL tee -a "${probe_root}/probe.log") 2>&1

echo "host=$(hostname)"
echo "start_time=$(date --iso-8601=seconds)"
echo "orig_env=${orig_env}"
echo "overlay_dir=${overlay_dir}"
echo "probe_root=${probe_root}"
echo "MAIN_PROCESS_PORT=${MAIN_PROCESS_PORT}"

if [[ ! -x "${orig_env}/bin/python" ]]; then
  echo "Original env python not found: ${orig_env}/bin/python" >&2
  exit 2
fi
if [[ -e "${overlay_dir}" ]]; then
  echo "Refusing to reuse existing overlay_dir: ${overlay_dir}" >&2
  exit 3
fi

"${orig_env}/bin/python" - <<'PY' | tee "${backup_dir}/original_versions.txt"
import sys
import torch
import transformers

print("python", sys.executable)
print("torch", torch.__version__)
print("transformers", transformers.__version__)
PY
"${orig_env}/bin/python" -m pip freeze > "${backup_dir}/pip_freeze.txt"
"${conda_bin}" list -p "${orig_env}" --explicit > "${backup_dir}/conda_explicit.txt"

echo "Installing transformers overlay without mutating the original env..."
mkdir -p "${overlay_dir}"
"${orig_env}/bin/python" -m pip install --upgrade --target "${overlay_dir}" --no-deps \
  "transformers==4.56.0" \
  "tokenizers==0.22.2"
export PYTHONPATH="${overlay_dir}${PYTHONPATH:+:${PYTHONPATH}}"

echo "Running Python import/API probe..."
"${orig_env}/bin/python" - <<'PY'
import sys
from pathlib import Path

import torch
import transformers
import tokenizers
import numpy
import pyarrow
from transformers import AutoConfig, AutoProcessor, Qwen2_5_VLForConditionalGeneration

base = Path("/public/home/chenglongyan/workspace/AnchorVLA/playground/Pretrained_models/InternVLA-M1")
print("python", sys.executable)
print("torch", torch.__version__)
print("transformers", transformers.__version__)
print("tokenizers", tokenizers.__version__)
print("numpy", numpy.__version__)
print("pyarrow", pyarrow.__version__)
print("transformers_file", transformers.__file__)
print("Qwen2_5_VLForConditionalGeneration", Qwen2_5_VLForConditionalGeneration)

cfg = AutoConfig.from_pretrained(base, attn_implementation="flash_attention_2")
processor = AutoProcessor.from_pretrained(base)
print("qwen_config_model_type", cfg.model_type)
print("processor_type", type(processor).__name__)
print("has_tokenizer", hasattr(processor, "tokenizer"))

from transformers import AutoImageProcessor, AutoModel, DINOv3ViTConfig, DINOv3ViTModel

dino_cfg = DINOv3ViTConfig()
print("dinov3_config_model_type", dino_cfg.model_type)
print("dinov3_hidden_size", dino_cfg.hidden_size)
print("dinov3_patch_size", dino_cfg.patch_size)
print("dinov3_vit_classes", DINOv3ViTConfig, DINOv3ViTModel)
print("dinov3_auto_classes", AutoImageProcessor, AutoModel)
PY

echo "Running AnchorVLA 1-step training smoke with transformers overlay..."
export CONDA_PREFIX="${orig_env}"
export CONDA_DEFAULT_ENV="$(basename "${orig_env}")"
export PATH="${orig_env}/bin:${PATH}"
export CONFIG_YAML="${CONFIG_YAML:-InternVLA/config/training/anchorvla_traj_libero_4suite_replace.yaml}"
export RUN_ID="${smoke_run_id}"
export DATA_MIX="${DATA_MIX:-libero_anchor_4suite}"
export PER_DEVICE_BATCH_SIZE="${PER_DEVICE_BATCH_SIZE:-1}"
export GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-1}"
export MAX_TRAIN_STEPS="${MAX_TRAIN_STEPS:-1}"
export SAVE_INTERVAL="${SAVE_INTERVAL:-1000000}"
export RUN_ROOT_DIR="${RUN_ROOT_DIR:-./playground/Checkpoints}"

bash scripts/run_scripts/run_libero_train.sh \
  --trainer.logging_frequency 1

echo "end_time=$(date --iso-8601=seconds)"
