#!/usr/bin/env bash
set -euo pipefail

repo_root="${REPO_ROOT:-/public/home/chenglongyan/workspace/AnchorVLA}"
cd "${repo_root}"

internvla_python="${INTERNVLA_PYTHON:-/public/home/chenglongyan/apps/miniconda3/envs/internvla-m1/bin/python}"
libero_python="${LIBERO_PYTHON:-/public/home/chenglongyan/apps/miniconda3/envs/libero/bin/python}"
libero_home="${LIBERO_HOME:-/public/home/chenglongyan/workspace/LIBERO}"
libero_config_path="${LIBERO_CONFIG_PATH:-${libero_home}/libero}"

b_ckpt_dir="${B_CKPT_DIR:-playground/Checkpoints/phase2_B_prefix_dino_xattn_libero_goal_gpus4_bz40/checkpoints}"
c_ckpt_dir="${C_CKPT_DIR:-playground/Checkpoints/phase2_C_adaln_dino_xattn_libero_goal_gpus4_bz40/checkpoints}"

min_step="${MIN_STEP:-30000}"
num_trials_per_task="${NUM_TRIALS_PER_TASK:-50}"
ckpt_limit="${CKPT_LIMIT:-0}"
eval_run_id="${EVAL_RUN_ID:-phase2_libero_goal_eval_$(date +%Y%m%d_%H%M%S)}"
result_root="${RESULT_ROOT:-results/libero_goal/${eval_run_id}}"
log_root="${LOG_ROOT:-${result_root}/logs}"

export LIBERO_HOME="${libero_home}"
export LIBERO_CONFIG_PATH="${libero_config_path}"
export PYTHONPATH="${repo_root}:${libero_home}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED="${PYTHONUNBUFFERED:-1}"
export TOKENIZERS_PARALLELISM=false
export NO_ALBUMENTATIONS_UPDATE="${NO_ALBUMENTATIONS_UPDATE:-1}"
unset DEBUG

mkdir -p "${result_root}" "${log_root}"

if [[ ! -x "${internvla_python}" ]]; then
  echo "Missing internvla python: ${internvla_python}" >&2
  exit 1
fi
if [[ ! -x "${libero_python}" ]]; then
  echo "Missing libero python: ${libero_python}" >&2
  exit 1
fi
if [[ ! -d "${libero_config_path}" ]]; then
  echo "Missing LIBERO config path: ${libero_config_path}" >&2
  exit 1
fi

extract_step() {
  local path="$1"
  local base
  base="$(basename "${path}")"
  if [[ "${base}" =~ ^steps_([0-9]+)_pytorch_model\.pt$ ]]; then
    printf '%s\n' "${BASH_REMATCH[1]}"
  else
    return 1
  fi
}

collect_ckpts() {
  local ckpt_dir="$1"
  local count=0
  local ckpt step
  if [[ ! -d "${ckpt_dir}" ]]; then
    echo "Missing checkpoint directory: ${ckpt_dir}" >&2
    exit 1
  fi
  while IFS= read -r ckpt; do
    step="$(extract_step "${ckpt}")" || continue
    if (( step < min_step )); then
      continue
    fi
    printf '%s\n' "${ckpt}"
    count=$((count + 1))
    if (( ckpt_limit > 0 && count >= ckpt_limit )); then
      break
    fi
  done < <(find "${ckpt_dir}" -maxdepth 1 -type f -name 'steps_*_pytorch_model.pt')
}

wait_for_port() {
  local port="$1"
  local timeout_s="${2:-900}"
  local server_pid="${3:-}"
  local start
  start="$(date +%s)"
  while true; do
    if "${libero_python}" - "${port}" <<'PY'
import socket
import sys

port = int(sys.argv[1])
with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
    sock.settimeout(1.0)
    sys.exit(0 if sock.connect_ex(("127.0.0.1", port)) == 0 else 1)
PY
    then
      return 0
    fi
    if [[ -n "${server_pid}" ]] && ! kill -0 "${server_pid}" >/dev/null 2>&1; then
      echo "Server process exited before port ${port} became ready" >&2
      return 1
    fi
    if (( $(date +%s) - start > timeout_s )); then
      echo "Timed out waiting for port ${port}" >&2
      return 1
    fi
    sleep 5
  done
}

assert_port_free() {
  local port="$1"
  if "${libero_python}" - "${port}" <<'PY'
import socket
import sys

port = int(sys.argv[1])
with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
    sock.settimeout(1.0)
    sys.exit(1 if sock.connect_ex(("127.0.0.1", port)) == 0 else 0)
PY
  then
    return 0
  fi
  echo "Port already in use: ${port}" >&2
  exit 1
}

run_one_ckpt() {
  local exp_name="$1"
  local gpu_id="$2"
  local ckpt="$3"
  local port="$4"
  local step
  step="$(extract_step "${ckpt}")"
  local out_dir="${result_root}/${exp_name}/steps_${step}"
  local server_log="${log_root}/${exp_name}_steps_${step}_server.log"
  local client_log="${log_root}/${exp_name}_steps_${step}_client.log"

  mkdir -p "${out_dir}"
  assert_port_free "${port}"

  echo "[$(date --iso-8601=seconds)] ${exp_name} step=${step} gpu=${gpu_id} port=${port}"
  echo "ckpt=${ckpt}"
  echo "out_dir=${out_dir}"

  CUDA_VISIBLE_DEVICES="${gpu_id}" "${internvla_python}" deployment/model_server/server_policy_M1.py \
    --ckpt_path "${ckpt}" \
    --port "${port}" \
    --use_bf16 \
    >"${server_log}" 2>&1 &
  local server_pid="$!"

  cleanup_server() {
    if kill -0 "${server_pid}" >/dev/null 2>&1; then
      kill "${server_pid}" >/dev/null 2>&1 || true
      wait "${server_pid}" >/dev/null 2>&1 || true
    fi
  }
  trap cleanup_server EXIT RETURN

  if [[ "${WAIT_FOR_PORT_READY:-0}" == "1" ]]; then
    wait_for_port "${port}" "${SERVER_READY_TIMEOUT:-900}" "${server_pid}"
  fi

  CUDA_VISIBLE_DEVICES="${gpu_id}" "${libero_python}" examples/LIBERO/eval_libero.py \
    --args.pretrained-path "${ckpt}" \
    --args.host 127.0.0.1 \
    --args.port "${port}" \
    --args.task-suite-name libero_goal \
    --args.num-trials-per-task "${num_trials_per_task}" \
    --args.video-out-path "${out_dir}" \
    >"${client_log}" 2>&1

  cleanup_server
  trap - EXIT RETURN
}

run_experiment() {
  local exp_name="$1"
  local gpu_id="$2"
  local base_port="$3"
  shift 3
  local ckpts=("$@")

  if (( ${#ckpts[@]} == 0 )); then
    echo "No checkpoints selected for ${exp_name}" >&2
    exit 1
  fi

  local idx=0
  local ckpt
  for ckpt in "${ckpts[@]}"; do
    run_one_ckpt "${exp_name}" "${gpu_id}" "${ckpt}" "$((base_port + idx))"
    idx=$((idx + 1))
  done
}

mapfile -t b_ckpts < <(collect_ckpts "${b_ckpt_dir}")
mapfile -t c_ckpts < <(collect_ckpts "${c_ckpt_dir}")

{
  echo "eval_run_id=${eval_run_id}"
  echo "host=$(hostname)"
  echo "start_time=$(date --iso-8601=seconds)"
  echo "min_step=${min_step}"
  echo "num_trials_per_task=${num_trials_per_task}"
  echo "ckpt_limit=${ckpt_limit}"
  echo "result_root=${result_root}"
  echo "B checkpoints:"
  printf '  %s\n' "${b_ckpts[@]}"
  echo "C checkpoints:"
  printf '  %s\n' "${c_ckpts[@]}"
} | tee "${result_root}/manifest.txt"

if [[ "${DRY_RUN:-0}" == "1" ]]; then
  echo "DRY_RUN=1, not starting servers or clients." | tee -a "${result_root}/manifest.txt"
  exit 0
fi

if [[ "${RUN_B:-1}" == "1" ]]; then
  run_experiment "B" "${B_GPU:-0}" "${B_BASE_PORT:-11000}" "${b_ckpts[@]}" &
  b_pid="$!"
else
  b_pid=""
fi
if [[ "${RUN_C:-1}" == "1" ]]; then
  run_experiment "C" "${C_GPU:-1}" "${C_BASE_PORT:-12000}" "${c_ckpts[@]}" &
  c_pid="$!"
else
  c_pid=""
fi

status=0
if [[ -n "${b_pid}" ]] && ! wait "${b_pid}"; then
  echo "B eval worker failed" >&2
  status=1
fi
if [[ -n "${c_pid}" ]] && ! wait "${c_pid}"; then
  echo "C eval worker failed" >&2
  status=1
fi
if (( status != 0 )); then
  exit "${status}"
fi

echo "end_time=$(date --iso-8601=seconds)" | tee -a "${result_root}/manifest.txt"
