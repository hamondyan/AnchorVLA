#!/usr/bin/env bash
set -euo pipefail

repo_root="${REPO_ROOT:-/public/home/chenglongyan/workspace/AnchorVLA-libero-pro-eval}"
cd "${repo_root}"

internvla_python="${INTERNVLA_PYTHON:-/public/home/chenglongyan/apps/miniconda3/envs/internvla-m1/bin/python}"
libero_python="${LIBERO_PYTHON:-/public/home/chenglongyan/apps/miniconda3/envs/libero/bin/python}"
libero_home="${LIBERO_HOME:-/public/home/chenglongyan/workspace/LIBERO-PRO}"
libero_config_path="${LIBERO_CONFIG_PATH:-${libero_home}/libero}"

ckpt_path="${CKPT_PATH:?Set CKPT_PATH to the policy checkpoint .pt file}"
gpu_id="${GPU_ID:-0}"
port="${PORT:-13000}"
num_trials_per_task="${NUM_TRIALS_PER_TASK:-50}"
save_videos="${SAVE_VIDEOS:-0}"
eval_run_id="${EVAL_RUN_ID:-libero_pro_eval_$(date +%Y%m%d_%H%M%S)}"
result_root="${RESULT_ROOT:-results/libero_pro/${eval_run_id}}"
log_root="${LOG_ROOT:-${result_root}/logs}"
server_ready_timeout="${SERVER_READY_TIMEOUT:-900}"

default_suites="libero_goal_lan,libero_goal_object,libero_goal_swap,libero_goal_task,libero_goal_env,libero_spatial_lan,libero_spatial_object,libero_spatial_swap,libero_spatial_task,libero_spatial_env,libero_object_lan,libero_object_object,libero_object_swap,libero_object_task,libero_object_env,libero_10_lan,libero_10_object,libero_10_swap,libero_10_task,libero_10_env"
IFS=',' read -r -a suites <<< "${SUITES:-${default_suites}}"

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
if [[ ! -f "${ckpt_path}" ]]; then
  echo "Missing checkpoint: ${ckpt_path}" >&2
  exit 1
fi

{
  echo "eval_run_id=${eval_run_id}"
  echo "host=$(hostname)"
  echo "start_time=$(date --iso-8601=seconds)"
  echo "repo_root=${repo_root}"
  echo "libero_home=${libero_home}"
  echo "libero_config_path=${libero_config_path}"
  echo "ckpt_path=${ckpt_path}"
  echo "gpu_id=${gpu_id}"
  echo "port=${port}"
  echo "num_trials_per_task=${num_trials_per_task}"
  echo "save_videos=${save_videos}"
  echo "suites=${suites[*]}"
} | tee "${result_root}/manifest.txt"

if [[ "${DRY_RUN:-0}" == "1" ]]; then
  echo "DRY_RUN=1, not starting server or clients." | tee -a "${result_root}/manifest.txt"
  exit 0
fi

if [[ ! -d "${libero_config_path}" ]]; then
  echo "Missing LIBERO-Pro config path: ${libero_config_path}" >&2
  exit 1
fi

assert_port_free() {
  local checked_port="$1"
  if "${libero_python}" - "${checked_port}" <<'PY'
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
  echo "Port already in use: ${checked_port}" >&2
  exit 1
}

wait_for_server_ready() {
  local server_pid="$1"
  local server_log="$2"
  local start
  start="$(date +%s)"
  while true; do
    if grep -Eiq 'server running|server listening' "${server_log}" 2>/dev/null; then
      return 0
    fi
    if ! kill -0 "${server_pid}" >/dev/null 2>&1; then
      echo "Server process exited before readiness was logged" >&2
      return 1
    fi
    if (( $(date +%s) - start > server_ready_timeout )); then
      echo "Timed out waiting for server readiness log: ${server_log}" >&2
      return 1
    fi
    sleep 5
  done
}

assert_port_free "${port}"
server_log="${log_root}/server.log"
CUDA_VISIBLE_DEVICES="${gpu_id}" "${internvla_python}" deployment/model_server/server_policy_M1.py \
  --ckpt_path "${ckpt_path}" \
  --port "${port}" \
  --use_bf16 \
  >"${server_log}" 2>&1 &
server_pid="$!"

cleanup_server() {
  if kill -0 "${server_pid}" >/dev/null 2>&1; then
    kill "${server_pid}" >/dev/null 2>&1 || true
    wait "${server_pid}" >/dev/null 2>&1 || true
  fi
}
trap cleanup_server EXIT

wait_for_server_ready "${server_pid}" "${server_log}"

for suite in "${suites[@]}"; do
  suite="$(printf '%s' "${suite}" | xargs)"
  if [[ -z "${suite}" ]]; then
    continue
  fi
  out_dir="${result_root}/${suite}"
  client_log="${log_root}/${suite}_client.log"
  video_arg="--args.no-save-videos"
  if [[ "${save_videos}" == "1" ]]; then
    video_arg="--args.save-videos"
  fi
  mkdir -p "${out_dir}"
  echo "[$(date --iso-8601=seconds)] suite=${suite} out_dir=${out_dir}" | tee -a "${result_root}/manifest.txt"
  CUDA_VISIBLE_DEVICES="${gpu_id}" "${libero_python}" examples/LIBERO/eval_libero.py \
    --args.pretrained-path "${ckpt_path}" \
    --args.host 127.0.0.1 \
    --args.port "${port}" \
    --args.task-suite-name "${suite}" \
    --args.num-trials-per-task "${num_trials_per_task}" \
    "${video_arg}" \
    --args.video-out-path "${out_dir}" \
    >"${client_log}" 2>&1
done

echo "end_time=$(date --iso-8601=seconds)" | tee -a "${result_root}/manifest.txt"
