#!/usr/bin/env bash
#SBATCH -J dl-dinov3-vitl16
#SBATCH -p gpu
#SBATCH -N 1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH -t 06:00:00
#SBATCH -o slurm-%j.out
#SBATCH -e slurm-%j.err

set -euo pipefail

repo_root="/public/home/chenglongyan/workspace/AnchorVLA"
cd "${repo_root}"

export CONDA_PREFIX="/public/home/chenglongyan/apps/miniconda3/envs/internvla-m1"
export CONDA_DEFAULT_ENV="internvla-m1"
export PATH="${CONDA_PREFIX}/bin:${PATH}"
export PYTHONUNBUFFERED="${PYTHONUNBUFFERED:-1}"
export PYTHONNOUSERSITE="${PYTHONNOUSERSITE:-1}"

model_id="${MODEL_ID:-facebook/dinov3-vitl16-pretrain-lvd1689m}"
model_source="${MODEL_SOURCE:-modelscope}"
local_dir="${LOCAL_DIR:-${repo_root}/playground/Pretrained_models/dinov3-vitl16-pretrain-lvd1689m}"
log_dir="${LOG_DIR:-${repo_root}/results/anchorvla/dinov3_download/${SLURM_JOB_ID:-manual}}"
modelscope_base_url="${MODELSCOPE_BASE_URL:-https://modelscope.cn/models/${model_id}/resolve/master}"
config_sha256="${CONFIG_SHA256:-135ecd23e34a70b6fbed8b083fdecb319b7e3a54e3d849258bbe4ddcf1783bb5}"
model_sha256="${MODEL_SHA256:-dcb2e45127cccbf1601e5f42fef165eea275c8e5213197e8dcf3f48822718179}"

export MODEL_ID="${model_id}"
export LOCAL_DIR="${local_dir}"

mkdir -p "${local_dir}" "${log_dir}"
exec > >(stdbuf -oL tee -a "${log_dir}/download.log") 2>&1

echo "host=$(hostname)"
echo "start_time=$(date --iso-8601=seconds)"
echo "model_id=${model_id}"
echo "model_source=${model_source}"
echo "local_dir=${local_dir}"

if [[ "${model_source}" == "modelscope" ]]; then
  config_url="${modelscope_base_url}/config.json"
  weights_url="${modelscope_base_url}/model.safetensors"

  echo "config_url=${config_url}"
  echo "weights_url=${weights_url}"
  echo "config_sha256=${config_sha256}"
  echo "model_sha256=${model_sha256}"

  if [[ "${DRY_RUN:-0}" == "1" ]]; then
    echo "DRY_RUN: would download config.json and model.safetensors from ModelScope raw URLs"
    exit 0
  fi

  download_and_check() {
    local url="$1"
    local output="$2"
    local expected_sha="$3"
    local tmp="${output}.tmp"

    if [[ -f "${output}" ]] && echo "${expected_sha}  ${output}" | sha256sum -c -; then
      echo "existing file verified: ${output}"
      return 0
    fi

    echo "downloading ${url} -> ${output}"
    curl \
      --location \
      --fail \
      --retry 8 \
      --retry-all-errors \
      --retry-delay 10 \
      --connect-timeout 30 \
      --continue-at - \
      --output "${tmp}" \
      "${url}"
    echo "${expected_sha}  ${tmp}" | sha256sum -c -
    mv "${tmp}" "${output}"
  }

  download_and_check "${config_url}" "${local_dir}/config.json" "${config_sha256}"
  download_and_check "${weights_url}" "${local_dir}/model.safetensors" "${model_sha256}"
else
  if [[ "${DRY_RUN:-0}" == "1" ]]; then
    echo "DRY_RUN: would download ${model_id} from Hugging Face with huggingface_hub.snapshot_download"
    exit 0
  fi

  python - <<'PY'
import os
from pathlib import Path

from huggingface_hub import snapshot_download

model_id = os.environ["MODEL_ID"]
local_dir = Path(os.environ["LOCAL_DIR"])

path = snapshot_download(
    repo_id=model_id,
    local_dir=local_dir,
    local_dir_use_symlinks=False,
    resume_download=True,
)
print("snapshot_path", path)

required = ["config.json"]
missing = [name for name in required if not (local_dir / name).exists()]
if missing:
    raise SystemExit(f"missing required files after download: {missing}")

weight_files = sorted(
    list(local_dir.glob("*.safetensors"))
    + list(local_dir.glob("*.bin"))
    + list(local_dir.glob("*.msgpack"))
)
print("weight_files", [file.name for file in weight_files])
if not weight_files:
    raise SystemExit("download did not produce any recognized weight file")
PY
fi

echo "Verifying pretrained DINOv3 wrapper shape..."
python - <<'PY'
import os
from pathlib import Path

import torch

from InternVLA.model.modules.dino_model.dino import get_dino_model

local_dir = Path(os.environ["LOCAL_DIR"])
model = get_dino_model(
    dino_version="dinov3",
    backbone_name=str(local_dir),
    image_size=256,
    load_pretrained=True,
).eval().cuda()
print("class", type(model).__name__)
print("image_size", model.image_size, "patch_size", model.patch_size, "num_patch_tokens", model.num_patch_tokens, "num_channels", model.num_channels)
zero = [(name, tuple(p.shape), p.requires_grad) for name, p in model.named_parameters() if p.numel() == 0]
print("zero_param_count", len(zero))
for item in zero:
    print("zero_param", item)
with torch.no_grad():
    x = torch.zeros(2, 3, 256, 256, device="cuda")
    y = model(x)
print("output_shape", tuple(y.shape))
if tuple(y.shape) != (2, 256, model.num_channels):
    raise SystemExit(f"unexpected DINOv3 output shape: {tuple(y.shape)}")
PY

echo "end_time=$(date --iso-8601=seconds)"
