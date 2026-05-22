#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${repo_root}"

export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-bond0}"
export NCCL_BLOCKING_WAIT="${NCCL_BLOCKING_WAIT:-1}"
export NCCL_ASYNC_ERROR_HANDLING="${NCCL_ASYNC_ERROR_HANDLING:-1}"
export NCCL_TIMEOUT="${NCCL_TIMEOUT:-1000}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-3,4,7}"
export WANDB_MODE="${WANDB_MODE:-disabled}"

config_yaml="${CONFIG_YAML:-InternVLA/config/training/phase2/libero_goal_B_prefix_dino_xattn.yaml}"
ds_config="${DS_CONFIG:-InternVLA/config/deepseeds/zero1_bf16.yaml}"
base_vlm="${BASE_VLM:-${repo_root}/playground/Pretrained_models/InternVLA-M1}"
data_root_dir="${DATA_ROOT_DIR:-playground/Datasets/LEROBOT_LIBERO_DATA}"
run_root_dir="${RUN_ROOT_DIR:-./playground/Checkpoints}"
main_process_port="${MAIN_PROCESS_PORT:-${MASTER_PORT:-}}"

num_processes="$(awk -F',' '{print NF}' <<< "${CUDA_VISIBLE_DEVICES}")"
config_name="$(basename "${config_yaml}" .yaml)"
timestamp="$(date +%Y%m%d_%H%M%S)"
run_id="${RUN_ID:-${timestamp}_${config_name}}"

if [[ ! -f "${config_yaml}" ]]; then
  echo "Missing config YAML: ${config_yaml}" >&2
  exit 1
fi

if [[ ! -d "${base_vlm}" ]]; then
  echo "Missing base VLM directory: ${base_vlm}" >&2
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
)
if [[ -n "${main_process_port}" ]]; then
  cmd+=(--main_process_port "${main_process_port}")
fi
cmd+=(
  InternVLA/training/train_internvla.py
  --config_yaml "${config_yaml}"
  --framework.qwenvl.base_vlm "${base_vlm}"
  --datasets.vla_data.data_root_dir "${data_root_dir}"
  --run_root_dir "${run_root_dir}"
  --run_id "${run_id}"
)

append_override() {
  local env_name="$1"
  local cfg_key="$2"
  local value="${!env_name:-}"
  if [[ -n "${value}" ]]; then
    cmd+=("${cfg_key}" "${value}")
  fi
}

append_override FRAMEWORK_NAME --framework.framework_py
append_override DATA_MIX --datasets.vla_data.data_mix
append_override PER_DEVICE_BATCH_SIZE --datasets.vla_data.per_device_batch_size
append_override GRADIENT_ACCUMULATION_STEPS --trainer.gradient_accumulation_steps
append_override LEARNING_RATE --trainer.learning_rate.base
append_override MAX_TRAIN_STEPS --trainer.max_train_steps
append_override SAVE_INTERVAL --trainer.save_interval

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
