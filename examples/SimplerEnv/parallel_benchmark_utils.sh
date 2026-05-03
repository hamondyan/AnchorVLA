#!/bin/bash

parallel_job_index=0
parallel_failed=0
parallel_worker_root=""
parallel_job_pids=()
parallel_job_labels=()

init_parallel_benchmark() {
  local worker_root=$1
  local parallel_jobs=$2

  if (( parallel_jobs < 1 )); then
    echo "PARALLEL_JOBS must be >= 1, got: ${parallel_jobs}" >&2
    exit 1
  fi

  if compgen -G "${worker_root}/job_*" > /dev/null; then
    echo "Worker directory already contains job outputs: ${worker_root}" >&2
    echo "Remove it or choose a new LOGGING_DIR before rerunning." >&2
    exit 1
  fi

  mkdir -p "${worker_root}"
  parallel_worker_root="${worker_root}"
  parallel_job_index=0
  parallel_failed=0
  parallel_job_pids=()
  parallel_job_labels=()
}

next_parallel_job_id() {
  local output_var=$1
  local generated_job_id
  generated_job_id=$(printf "%04d" "${parallel_job_index}")
  parallel_job_index=$((parallel_job_index + 1))
  printf -v "${output_var}" "%s" "${generated_job_id}"
}

reap_finished_parallel_jobs() {
  local removed=0
  local pid
  local status=0
  local label=""
  local new_pids=()
  local new_labels=()
  local index

  for index in "${!parallel_job_pids[@]}"; do
    pid="${parallel_job_pids[${index}]}"
    label="${parallel_job_labels[${index}]}"
    if kill -0 "${pid}" 2>/dev/null; then
      new_pids+=("${pid}")
      new_labels+=("${label}")
      continue
    fi

    if wait "${pid}"; then
      status=0
    else
      status=$?
    fi

    removed=1
    if (( status != 0 )); then
      parallel_failed=1
      echo "Worker ${label:-${pid}} failed with exit status ${status}" >&2
    fi
  done

  parallel_job_pids=("${new_pids[@]}")
  parallel_job_labels=("${new_labels[@]}")

  (( removed != 0 ))
}

wait_for_parallel_slot() {
  while (( ${#parallel_job_pids[@]} >= PARALLEL_JOBS )); do
    if ! reap_finished_parallel_jobs; then
      sleep 1
    fi
  done
}

register_parallel_job() {
  local pid=$1
  local label=$2

  parallel_job_pids+=("${pid}")
  parallel_job_labels+=("${label}")
  wait_for_parallel_slot
}

wait_for_all_parallel_jobs() {
  while (( ${#parallel_job_pids[@]} > 0 )); do
    if ! reap_finished_parallel_jobs; then
      sleep 1
    fi
  done

  (( parallel_failed == 0 ))
}

cleanup_parallel_jobs() {
  local pid
  for pid in "${parallel_job_pids[@]}"; do
    kill "${pid}" 2>/dev/null || true
  done
  wait 2>/dev/null || true
}

merge_parallel_worker_results() {
  local logging_dir=$1
  local worker_root=$2
  local ckpt_path=$3
  local expected_runs=${4:-}
  local expected_episodes=${5:-}

  local ckpt_name
  ckpt_name=$(basename "${ckpt_path%/}")

  local final_ckpt_dir="${logging_dir}/${ckpt_name}"
  local final_task_results="${final_ckpt_dir}/task_results.jsonl"
  local found_results=0
  local worker_task_results

  mkdir -p "${final_ckpt_dir}"
  : > "${final_task_results}"

  for worker_task_results in "${worker_root}"/job_*/"${ckpt_name}"/task_results.jsonl; do
    if [[ ! -f "${worker_task_results}" ]]; then
      continue
    fi
    cat "${worker_task_results}" >> "${final_task_results}"
    found_results=1
  done

  if (( found_results == 0 )); then
    echo "No worker task_results.jsonl files found under ${worker_root}" >&2
    return 1
  fi

  local summary_cmd=(
    python -m examples.SimplerEnv.result_utils
    --logging-dir "${logging_dir}"
    --ckpt-path "${ckpt_path}"
  )
  if [[ -n "${expected_runs}" ]]; then
    summary_cmd+=(--expected-runs "${expected_runs}")
  fi
  if [[ -n "${expected_episodes}" ]]; then
    summary_cmd+=(--expected-episodes "${expected_episodes}")
  fi

  "${summary_cmd[@]}"
}
