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
eval_run_id="${EVAL_RUN_ID:-phase2_libero_goal_eval_concurrent_$(date +%Y%m%d_%H%M%S)}"
result_root="${RESULT_ROOT:-results/libero_goal/${eval_run_id}}"
log_root="${LOG_ROOT:-${result_root}/logs}"

export LIBERO_HOME="${libero_home}"
export LIBERO_CONFIG_PATH="${libero_config_path}"
export PYTHONPATH="${repo_root}:${libero_home}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED="${PYTHONUNBUFFERED:-1}"
export TOKENIZERS_PARALLELISM=false
export NO_ALBUMENTATIONS_UPDATE="${NO_ALBUMENTATIONS_UPDATE:-1}"
unset DEBUG
unset MUJOCO_GL
unset PYOPENGL_PLATFORM
unset MUJOCO_EGL_DEVICE_ID

mkdir -p "${result_root}" "${log_root}"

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
  local ckpt step
  if [[ ! -d "${ckpt_dir}" ]]; then
    echo "Missing checkpoint directory: ${ckpt_dir}" >&2
    exit 1
  fi
  while IFS= read -r ckpt; do
    step="$(extract_step "${ckpt}")" || continue
    if (( step >= min_step )); then
      printf '%s\n' "${ckpt}"
    fi
  done < <(find "${ckpt_dir}" -maxdepth 1 -type f -name 'steps_*_pytorch_model.pt')
}

run_one() (
  set -euo pipefail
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
  echo "[$(date --iso-8601=seconds)] start ${exp_name} step=${step} gpu=${gpu_id} port=${port}"

  CUDA_VISIBLE_DEVICES="${gpu_id}" "${internvla_python}" deployment/model_server/server_policy_M1.py \
    --ckpt_path "${ckpt}" \
    --port "${port}" \
    --use_bf16 \
    >"${server_log}" 2>&1 &
  local server_pid="$!"

  cleanup() {
    if kill -0 "${server_pid}" >/dev/null 2>&1; then
      kill "${server_pid}" >/dev/null 2>&1 || true
      wait "${server_pid}" >/dev/null 2>&1 || true
    fi
  }
  trap cleanup EXIT

  local waited=0
  local server_ready_timeout="${SERVER_READY_TIMEOUT:-1800}"
  until grep -Eq 'server running|server listening' "${server_log}" 2>/dev/null; do
    if ! kill -0 "${server_pid}" >/dev/null 2>&1; then
      echo "[$(date --iso-8601=seconds)] server exited before ready: ${exp_name} step=${step}" >&2
      return 1
    fi
    if (( waited >= server_ready_timeout )); then
      echo "[$(date --iso-8601=seconds)] server readiness timeout after ${server_ready_timeout}s: ${exp_name} step=${step}" >&2
      return 1
    fi
    sleep 5
    waited=$((waited + 5))
  done
  echo "[$(date --iso-8601=seconds)] ready ${exp_name} step=${step} gpu=${gpu_id} port=${port}"

  CUDA_VISIBLE_DEVICES="${gpu_id}" "${libero_python}" examples/LIBERO/eval_libero.py \
    --args.pretrained-path "${ckpt}" \
    --args.host 127.0.0.1 \
    --args.port "${port}" \
    --args.task-suite-name libero_goal \
    --args.num-trials-per-task "${num_trials_per_task}" \
    --args.video-out-path "${out_dir}" \
    >"${client_log}" 2>&1

  echo "[$(date --iso-8601=seconds)] done ${exp_name} step=${step}"
)

write_summary() {
  "${libero_python}" - "${result_root}" <<'PY'
import csv
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
rows = []
for exp_dir in sorted([p for p in root.iterdir() if p.is_dir() and p.name in {"B", "C"}], key=lambda p: p.name):
    for step_dir in exp_dir.iterdir():
        result_path = step_dir / "eval_results.json"
        if not result_path.exists():
            rows.append({
                "experiment": exp_dir.name,
                "step": step_dir.name.replace("steps_", ""),
                "status": "missing",
                "total_episodes": "",
                "total_successes": "",
                "total_success_rate": "",
                "result_path": str(result_path),
            })
            continue
        data = json.loads(result_path.read_text())
        total_episodes = data.get("total_episodes", "")
        expected_episodes = 10 * data.get("num_trials_per_task", 50)
        rows.append({
            "experiment": exp_dir.name,
            "step": step_dir.name.replace("steps_", ""),
            "status": "ok" if total_episodes == expected_episodes else "partial",
            "total_episodes": total_episodes,
            "expected_episodes": expected_episodes,
            "total_successes": data.get("total_successes", ""),
            "total_success_rate": data.get("total_success_rate", ""),
            "result_path": str(result_path),
        })

rows.sort(key=lambda r: (r["experiment"], int(r["step"])))
summary_json = root / "summary.json"
summary_csv = root / "summary.csv"
summary_json.write_text(json.dumps(rows, indent=2) + "\n")
with summary_csv.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=[
        "experiment", "step", "status", "total_episodes", "expected_episodes",
        "total_successes", "total_success_rate", "result_path",
    ])
    writer.writeheader()
    writer.writerows(rows)
print(f"Wrote {summary_json}")
print(f"Wrote {summary_csv}")
PY
}

if [[ "${RUN_B:-1}" == "0" ]]; then
  b_ckpts=()
elif [[ -n "${B_CKPTS:-}" ]]; then
  read -r -a b_ckpts <<< "${B_CKPTS}"
else
  mapfile -t b_ckpts < <(collect_ckpts "${b_ckpt_dir}")
fi
if [[ "${RUN_C:-1}" == "0" ]]; then
  c_ckpts=()
elif [[ -n "${C_CKPTS:-}" ]]; then
  read -r -a c_ckpts <<< "${C_CKPTS}"
else
  mapfile -t c_ckpts < <(collect_ckpts "${c_ckpt_dir}")
fi

{
  echo "eval_run_id=${eval_run_id}"
  echo "host=$(hostname)"
  echo "start_time=$(date --iso-8601=seconds)"
  echo "min_step=${min_step}"
  echo "num_trials_per_task=${num_trials_per_task}"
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

run_queue() (
  set -euo pipefail
  local exp_name="$1"
  local gpu_id="$2"
  local base_port="$3"
  local max_concurrent="$4"
  shift 4
  local ckpts=("$@")

  local pids=()
  local status=0
  local idx=0

  for ckpt in "${ckpts[@]}"; do
    while (( ${#pids[@]} >= max_concurrent )); do
      wait -n || status=1
      local next_pids=()
      local pid
      for pid in "${pids[@]}"; do
        if kill -0 "${pid}" >/dev/null 2>&1; then
          next_pids+=("${pid}")
        fi
      done
      pids=("${next_pids[@]}")
    done

    run_one "${exp_name}" "${gpu_id}" "${ckpt}" "$((base_port + idx))" &
    pids+=("$!")
    idx=$((idx + 1))
  done

  local pid
  for pid in "${pids[@]}"; do
    wait "${pid}" || status=1
  done
  exit "${status}"
)

queue_pids=()
if (( ${#b_ckpts[@]} > 0 )); then
  run_queue "B" "${B_GPU:-0}" "${B_BASE_PORT}" "${MAX_B_CONCURRENT:-2}" "${b_ckpts[@]}" &
  queue_pids+=("$!")
fi
if (( ${#c_ckpts[@]} > 0 )); then
  run_queue "C" "${C_GPU:-1}" "${C_BASE_PORT}" "${MAX_C_CONCURRENT:-2}" "${c_ckpts[@]}" &
  queue_pids+=("$!")
fi

status=0
for pid in "${queue_pids[@]}"; do
  if ! wait "${pid}"; then
    status=1
  fi
done

write_summary
echo "end_time=$(date --iso-8601=seconds)" | tee -a "${result_root}/manifest.txt"
exit "${status}"
