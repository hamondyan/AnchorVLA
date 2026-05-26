#!/usr/bin/env bash
set -euo pipefail

repo_root="${REPO_ROOT:-/public/home/chenglongyan/workspace/AnchorVLA-libero-pro-eval}"
cd "${repo_root}"

internvla_python="${INTERNVLA_PYTHON:-/public/home/chenglongyan/apps/miniconda3/envs/internvla-m1/bin/python}"
libero_python="${LIBERO_PYTHON:-/public/home/chenglongyan/apps/miniconda3/envs/libero/bin/python}"
libero_home="${LIBERO_HOME:-/public/home/chenglongyan/workspace/LIBERO-PRO}"
libero_config_path="${LIBERO_CONFIG_PATH:-${libero_home}/libero}"

ckpt_path="${CKPT_PATH:-}"
gpu_id="${GPU_ID:-}"
initial_cuda_visible_devices="${CUDA_VISIBLE_DEVICES:-}"
port="${PORT:-13000}"
num_trials_per_task="${NUM_TRIALS_PER_TASK:-50}"
save_videos="${SAVE_VIDEOS:-0}"
task_ids="${TASK_IDS:-}"
task_shard_ids="${TASK_SHARD_IDS:-}"
recreate_env_per_episode="${RECREATE_ENV_PER_EPISODE:-0}"
eval_client="${EVAL_CLIENT:-single}"
parallel_envs="${PARALLEL_ENVS:-1}"
env_step_mode="${ENV_STEP_MODE:-serial}"
env_workers="${ENV_WORKERS:-${parallel_envs}}"
worker_timeout_sec="${WORKER_TIMEOUT_SEC:-120}"
action_source="${ACTION_SOURCE:-policy}"
action_trace_dir="${ACTION_TRACE_DIR:-}"
replay_action_dir="${REPLAY_ACTION_DIR:-}"
export_mujoco_gl="${MUJOCO_GL:-}"
export_pyopengl_platform="${PYOPENGL_PLATFORM:-}"
export_mujoco_egl_device_id="${MUJOCO_EGL_DEVICE_ID:-}"
eval_run_id="${EVAL_RUN_ID:-libero_pro_eval_$(date +%Y%m%d_%H%M%S)}"
result_root="${RESULT_ROOT:-results/libero_pro/${eval_run_id}}"
log_root="${LOG_ROOT:-${result_root}/logs}"
server_ready_timeout="${SERVER_READY_TIMEOUT:-900}"

default_suites="libero_goal_lan,libero_goal_object,libero_goal_swap,libero_goal_task,libero_spatial_lan,libero_spatial_object,libero_spatial_swap,libero_spatial_task,libero_object_lan,libero_object_object,libero_object_swap,libero_object_task,libero_10_lan,libero_10_object,libero_10_swap,libero_10_task"
IFS=',' read -r -a suites <<< "${SUITES:-${default_suites}}"

export LIBERO_HOME="${libero_home}"
export LIBERO_CONFIG_PATH="${libero_config_path}"
export PYTHONPATH="${repo_root}:${libero_home}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED="${PYTHONUNBUFFERED:-1}"
export TOKENIZERS_PARALLELISM=false
export NO_ALBUMENTATIONS_UPDATE="${NO_ALBUMENTATIONS_UPDATE:-1}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
if [[ -n "${export_mujoco_gl}" ]]; then
  export MUJOCO_GL="${export_mujoco_gl}"
fi
if [[ -n "${export_pyopengl_platform}" ]]; then
  export PYOPENGL_PLATFORM="${export_pyopengl_platform}"
fi
if [[ -n "${export_mujoco_egl_device_id}" ]]; then
  export MUJOCO_EGL_DEVICE_ID="${export_mujoco_egl_device_id}"
fi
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
if [[ "${action_source}" == "policy" && ! -f "${ckpt_path}" ]]; then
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
  echo "initial_cuda_visible_devices=${initial_cuda_visible_devices}"
  echo "effective_cuda_visible_devices=${gpu_id:-${initial_cuda_visible_devices}}"
  echo "port=${port}"
  echo "num_trials_per_task=${num_trials_per_task}"
  echo "save_videos=${save_videos}"
  echo "task_ids=${task_ids}"
  echo "task_shard_ids=${task_shard_ids}"
  echo "recreate_env_per_episode=${recreate_env_per_episode}"
  echo "eval_client=${eval_client}"
  echo "parallel_envs=${parallel_envs}"
  echo "env_step_mode=${env_step_mode}"
  echo "env_workers=${env_workers}"
  echo "worker_timeout_sec=${worker_timeout_sec}"
  echo "action_source=${action_source}"
  echo "action_trace_dir=${action_trace_dir}"
  echo "replay_action_dir=${replay_action_dir}"
  echo "MUJOCO_GL=${export_mujoco_gl}"
  echo "PYOPENGL_PLATFORM=${export_pyopengl_platform}"
  echo "MUJOCO_EGL_DEVICE_ID=${export_mujoco_egl_device_id}"
  echo "hf_hub_offline=${HF_HUB_OFFLINE}"
  echo "transformers_offline=${TRANSFORMERS_OFFLINE}"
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
if [[ -n "${task_shard_ids}" && -n "${task_ids}" ]]; then
  echo "TASK_SHARD_IDS and TASK_IDS are mutually exclusive" >&2
  exit 1
fi
if [[ -n "${task_shard_ids}" && "${eval_client}" != "batched" ]]; then
  echo "TASK_SHARD_IDS requires EVAL_CLIENT=batched" >&2
  exit 1
fi
if [[ "${action_source}" != "policy" && "${action_source}" != "dummy" && "${action_source}" != "replay" ]]; then
  echo "Unsupported ACTION_SOURCE=${action_source}; expected policy, dummy, or replay" >&2
  exit 1
fi
if [[ "${action_source}" == "replay" && -z "${replay_action_dir}" ]]; then
  echo "ACTION_SOURCE=replay requires REPLAY_ACTION_DIR" >&2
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
server_pid=""
if [[ "${action_source}" == "policy" ]]; then
  if [[ -n "${gpu_id}" ]]; then
    CUDA_VISIBLE_DEVICES="${gpu_id}" "${internvla_python}" deployment/model_server/server_policy_M1.py \
      --ckpt_path "${ckpt_path}" \
      --port "${port}" \
      --use_bf16 \
      >"${server_log}" 2>&1 &
  else
    "${internvla_python}" deployment/model_server/server_policy_M1.py \
      --ckpt_path "${ckpt_path}" \
      --port "${port}" \
      --use_bf16 \
      >"${server_log}" 2>&1 &
  fi
  server_pid="$!"
else
  echo "ACTION_SOURCE=${action_source}; skipping policy server startup" >"${server_log}"
fi

cleanup_server() {
  if [[ -n "${server_pid}" ]] && kill -0 "${server_pid}" >/dev/null 2>&1; then
    kill "${server_pid}" >/dev/null 2>&1 || true
    wait "${server_pid}" >/dev/null 2>&1 || true
  fi
}
trap cleanup_server EXIT

if [[ "${action_source}" == "policy" ]]; then
  wait_for_server_ready "${server_pid}" "${server_log}"
fi

run_client() {
  local suite="$1"
  local out_dir="$2"
  local client_log="$3"
  local task_ids_arg="$4"
  local video_arg="--args.no-save-videos"
  if [[ "${save_videos}" == "1" ]]; then
    video_arg="--args.save-videos"
  fi
  local recreate_env_arg="--args.no-recreate-env-per-episode"
  if [[ "${recreate_env_per_episode}" == "1" ]]; then
    recreate_env_arg="--args.recreate-env-per-episode"
  fi
  mkdir -p "${out_dir}"
  if [[ "${eval_client}" == "single" ]]; then
    local client_cmd=(
      "${libero_python}" examples/LIBERO/eval_libero.py
      --args.pretrained-path "${ckpt_path}"
      --args.host 127.0.0.1
      --args.port "${port}"
      --args.task-suite-name "${suite}"
      --args.num-trials-per-task "${num_trials_per_task}"
      --args.task-ids "${task_ids_arg}"
      "${video_arg}"
      "${recreate_env_arg}"
      --args.video-out-path "${out_dir}"
    )
    if [[ -n "${gpu_id}" ]]; then
      CUDA_VISIBLE_DEVICES="${gpu_id}" "${client_cmd[@]}" >"${client_log}" 2>&1
    else
      "${client_cmd[@]}" >"${client_log}" 2>&1
    fi
  elif [[ "${eval_client}" == "batched" ]]; then
    local client_cmd=(
      "${libero_python}" examples/LIBERO/eval_libero_batched.py
      --args.pretrained-path "${ckpt_path}" \
      --args.host 127.0.0.1 \
      --args.port "${port}" \
      --args.task-suite-name "${suite}" \
      --args.num-trials-per-task "${num_trials_per_task}" \
      --args.task-ids "${task_ids_arg}" \
      "${video_arg}" \
      --args.parallel-envs "${parallel_envs}" \
      --args.action-source "${action_source}" \
      --args.action-trace-dir "${action_trace_dir}" \
      --args.replay-action-dir "${replay_action_dir}" \
      --args.video-out-path "${out_dir}" \
      --args.env-step-mode "${env_step_mode}" \
      --args.env-workers "${env_workers}" \
      --args.worker-timeout-sec "${worker_timeout_sec}"
    )
    if [[ -n "${gpu_id}" ]]; then
      CUDA_VISIBLE_DEVICES="${gpu_id}" "${client_cmd[@]}" >"${client_log}" 2>&1
    else
      "${client_cmd[@]}" >"${client_log}" 2>&1
    fi
  else
    echo "Unsupported EVAL_CLIENT=${eval_client}; expected single or batched" >&2
    exit 1
  fi
}

for suite in "${suites[@]}"; do
  suite="$(printf '%s' "${suite}" | xargs)"
  if [[ -z "${suite}" ]]; then
    continue
  fi
  if [[ -n "${task_shard_ids}" ]]; then
    IFS=',' read -r -a shard_ids <<< "${task_shard_ids}"
    for raw_task_id in "${shard_ids[@]}"; do
      task_id="$(printf '%s' "${raw_task_id}" | xargs)"
      if [[ -z "${task_id}" ]]; then
        echo "Invalid empty task id in TASK_SHARD_IDS=${task_shard_ids}" >&2
        exit 1
      fi
      out_dir="${result_root}/${suite}/task_${task_id}"
      client_log="${log_root}/${suite}_task_${task_id}_client.log"
      echo "[$(date --iso-8601=seconds)] suite=${suite} task_id=${task_id} out_dir=${out_dir}" \
        | tee -a "${result_root}/manifest.txt"
      run_client "${suite}" "${out_dir}" "${client_log}" "${task_id}"
    done
  else
    out_dir="${result_root}/${suite}"
    client_log="${log_root}/${suite}_client.log"
    echo "[$(date --iso-8601=seconds)] suite=${suite} out_dir=${out_dir}" | tee -a "${result_root}/manifest.txt"
    run_client "${suite}" "${out_dir}" "${client_log}" "${task_ids}"
  fi
done

echo "end_time=$(date --iso-8601=seconds)" | tee -a "${result_root}/manifest.txt"
