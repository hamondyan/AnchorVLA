#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${repo_root}"

#export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-eth0}"
# InfiniBand devices not available on the default machine, using Ethernet only.
# export NCCL_IB_HCA=mlx5_2,mlx5_3

# Used for checking save when communication stalls.
export NCCL_BLOCKING_WAIT="${NCCL_BLOCKING_WAIT:-1}"
export NCCL_ASYNC_ERROR_HANDLING="${NCCL_ASYNC_ERROR_HANDLING:-1}"
export NCCL_TIMEOUT="${NCCL_TIMEOUT:-1000}"

Framework_name="${FRAMEWORK_NAME:-InternVLA-M1}"

# Keep this as a HuggingFace/Qwen-compatible VLM directory. Do not point it to
# InternVLA-M1-Pretrain-RT-1-Bridge, which is a VLA checkpoint directory.
base_vlm="${BASE_VLM:-${repo_root}/playground/Pretrained_models/InternVLA-M1}"
ds_config="${DS_CONFIG:-InternVLA/config/deepseeds/zero2_bf16.yaml}"

pretrained_checkpoint="${PRETRAINED_CHECKPOINT:-${repo_root}/playground/Pretrained_models/InternVLA-M1-Pretrain-RT-1-Bridge/checkpoints/steps_50000_pytorch_model.pt}"

# Match the RT-1-Bridge checkpoint's DINO path so the loaded QFormer sees the
# same kind of visual features it was pretrained with.
dino_backbone="${DINO_BACKBONE:-dinov2_vits14}"

# RT-1-Bridge uses a 16-step action head, while LIBERO here trains an 8-step
# action head. Load compatible perception modules and retrain action_model.
reload_modules="${RELOAD_MODULES:-qwen_vl_interface,layer_qformer,dino_encoder,dino_pro}"

data_mix="${DATA_MIX:-libero_goal}"
data_root_dir="${DATA_ROOT_DIR:-playground/Datasets/LEROBOT_LIBERO_DATA}"
per_device_batch_size="${PER_DEVICE_BATCH_SIZE:-16}"
gradient_accumulation_steps="${GRADIENT_ACCUMULATION_STEPS:-2}"
learning_rate="${LEARNING_RATE:-2.5e-05}"
max_train_steps="${MAX_TRAIN_STEPS:-100_000}"
save_interval="${SAVE_INTERVAL:-10_000}"
future_action_window_size="${FUTURE_ACTION_WINDOW_SIZE:-7}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
num_processes="$(awk -F',' '{print NF}' <<< "${CUDA_VISIBLE_DEVICES}")"

run_root_dir="${RUN_ROOT_DIR:-./playground/Checkpoints}"
timestamp="$(date +%Y%m%d_%H%M%S)"
global_batch_size=$((num_processes * per_device_batch_size * gradient_accumulation_steps))
data_mix_tag="${data_mix//,/_}"
data_mix_tag="${data_mix_tag//\//_}"
run_id="${RUN_ID:-${timestamp}_rt1bridge_partial_gbs${global_batch_size}_lr${learning_rate}_mix${data_mix_tag}}"

export WANDB_MODE="${WANDB_MODE:-disabled}"

if [[ ! -d "${base_vlm}" ]]; then
  echo "Missing base VLM directory: ${base_vlm}" >&2
  exit 1
fi

if [[ ! -f "${pretrained_checkpoint}" ]]; then
  echo "Missing RT-1-Bridge checkpoint: ${pretrained_checkpoint}" >&2
  exit 1
fi

if [[ ! -d "${data_root_dir}" ]]; then
  echo "Missing LIBERO data root: ${data_root_dir}" >&2
  exit 1
fi

cmd=(
  accelerate launch
  --config_file "${ds_config}"
  --num_processes "${num_processes}"
  InternVLA/training/train_internvla.py
  --config_yaml ./InternVLA/config/training/internvla_cotrain_libero.yaml
  --framework.framework_py "${Framework_name}"
  --framework.qwenvl.base_vlm "${base_vlm}"
  --framework.dino.dino_backbone "${dino_backbone}"
  --datasets.vla_data.data_root_dir "${data_root_dir}"
  --datasets.vla_data.data_mix "${data_mix}"
  --datasets.vla_data.per_device_batch_size "${per_device_batch_size}"
  --framework.action_model.future_action_window_size "${future_action_window_size}"
  --trainer.pretrained_checkpoint "${pretrained_checkpoint}"
  --trainer.reload_modules "${reload_modules}"
  --trainer.max_train_steps "${max_train_steps}"
  --trainer.save_interval "${save_interval}"
  --trainer.learning_rate.base "${learning_rate}"
  --trainer.gradient_accumulation_steps "${gradient_accumulation_steps}"
  --run_root_dir "${run_root_dir}"
  --run_id "${run_id}"
)

cmd+=("$@")

printf 'Running command:\n'
printf ' %q' "${cmd[@]}"
printf '\n'

if [[ "${DRY_RUN:-0}" == "1" ]]; then
  exit 0
fi

output_dir="${run_root_dir}/${run_id}"
mkdir -p "${output_dir}"
cp "$0" "${output_dir}/"

"${cmd[@]}"
