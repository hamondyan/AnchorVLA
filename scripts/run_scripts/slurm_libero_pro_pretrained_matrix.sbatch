#!/usr/bin/env bash
#SBATCH --job-name=libero_pro_pretrained_matrix
#SBATCH --partition=long
#SBATCH --nodelist=server04
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=64
#SBATCH --time=7-00:00:00
#SBATCH --output=/public/home/chenglongyan/workspace/AnchorVLA/results/libero_pro/slurm-%j.out
#SBATCH --error=/public/home/chenglongyan/workspace/AnchorVLA/results/libero_pro/slurm-%j.err

set -euo pipefail

repo_root="${REPO_ROOT:-/public/home/chenglongyan/workspace/AnchorVLA-libero-pro-eval}"
main_repo_root="${MAIN_REPO_ROOT:-/public/home/chenglongyan/workspace/AnchorVLA}"
internvla_python="${INTERNVLA_PYTHON:-/public/home/chenglongyan/apps/miniconda3/envs/internvla-m1/bin/python}"
libero_python="${LIBERO_PYTHON:-/public/home/chenglongyan/apps/miniconda3/envs/libero/bin/python}"
libero_pro_home="${LIBERO_HOME:-/public/home/chenglongyan/workspace/LIBERO-PRO}"
base_libero_home="${BASE_LIBERO_HOME:-/public/home/chenglongyan/workspace/LIBERO}"
libero_pro_data="${LIBERO_PRO_DATA:-/public/home/chenglongyan/workspace/LIBERO-Pro-data}"
num_trials_per_task="${NUM_TRIALS_PER_TASK:-50}"
save_videos="${SAVE_VIDEOS:-0}"
base_port="${BASE_PORT:-14000}"
run_id="${EVAL_RUN_ID:-pretrained_libero_pro_matrix_${SLURM_JOB_ID}}"
result_root="${RESULT_ROOT:-${main_repo_root}/results/libero_pro/${run_id}}"
log_root="${result_root}/logs"

mkdir -p "${result_root}" "${log_root}" "$(dirname "${SLURM_OUTPUT:-${result_root}/slurm.out}")"
cd "${repo_root}"

echo "job_id=${SLURM_JOB_ID}"
echo "host=$(hostname)"
echo "start_time=$(date --iso-8601=seconds)"
echo "repo_root=${repo_root}"
echo "main_repo_root=${main_repo_root}"
echo "libero_pro_home=${libero_pro_home}"
echo "base_libero_home=${base_libero_home}"
echo "libero_pro_data=${libero_pro_data}"
echo "result_root=${result_root}"
echo "num_trials_per_task=${num_trials_per_task}"
echo "save_videos=${save_videos}"

if [[ ! -x "${internvla_python}" ]]; then
  echo "Missing internvla python: ${internvla_python}" >&2
  exit 1
fi
if [[ ! -x "${libero_python}" ]]; then
  echo "Missing libero python: ${libero_python}" >&2
  exit 1
fi

clone_libero_pro() {
  if [[ -f "${libero_pro_home}/libero/libero/benchmark/__init__.py" ]]; then
    echo "Using existing LIBERO-PRO checkout: ${libero_pro_home}"
    return 0
  fi
  if [[ -e "${libero_pro_home}" ]]; then
    echo "Removing incomplete LIBERO-PRO checkout: ${libero_pro_home}"
    rm -rf "${libero_pro_home}"
  fi
  if [[ -f "${base_libero_home}/libero/libero/benchmark/__init__.py" ]]; then
    echo "Creating LIBERO-PRO checkout from local base LIBERO: ${base_libero_home}"
    cp -a "${base_libero_home}" "${libero_pro_home}"
    return 0
  fi
  local attempt
  for attempt in 1 2 3 4; do
    echo "Cloning LIBERO-PRO into ${libero_pro_home} (attempt ${attempt}/4)"
    if GIT_TERMINAL_PROMPT=0 git \
      -c http.version=HTTP/1.1 \
      -c http.lowSpeedLimit=1000 \
      -c http.lowSpeedTime=120 \
      clone --depth 1 --filter=blob:none https://github.com/Zxy-MLlab/LIBERO-PRO.git "${libero_pro_home}"; then
      return 0
    fi
    rm -rf "${libero_pro_home}"
    sleep "$((attempt * 30))"
  done
  echo "git clone failed after 4 attempts; falling back to GitHub archive download"
  mkdir -p "${libero_pro_data}"
  local archive_path="${libero_pro_data}/LIBERO-PRO-master.zip"
  local extract_dir="${libero_pro_data}/LIBERO-PRO-archive-extract"
  rm -rf "${archive_path}" "${extract_dir}" "${libero_pro_home}"
  for attempt in 1 2 3 4; do
    echo "Downloading LIBERO-PRO archive (attempt ${attempt}/4)"
    if curl -fL --retry 3 --retry-delay 10 --connect-timeout 30 \
      -o "${archive_path}" \
      https://github.com/Zxy-MLlab/LIBERO-PRO/archive/refs/heads/master.zip; then
      mkdir -p "${extract_dir}"
      unzip -q "${archive_path}" -d "${extract_dir}"
      mv "${extract_dir}/LIBERO-PRO-master" "${libero_pro_home}"
      rm -rf "${extract_dir}"
      return 0
    fi
    rm -rf "${archive_path}" "${extract_dir}" "${libero_pro_home}"
    sleep "$((attempt * 30))"
  done
  echo "Failed to prepare LIBERO-PRO after git clone and archive fallback" >&2
  return 1
}

clone_libero_pro

echo "Updating LIBERO-PRO benchmark registry from official raw files"
curl -fL --retry 4 --retry-delay 10 --connect-timeout 30 \
  -o "${libero_pro_home}/libero/libero/benchmark/__init__.py" \
  https://raw.githubusercontent.com/Zxy-MLlab/LIBERO-PRO/master/libero/libero/benchmark/__init__.py
curl -fL --retry 4 --retry-delay 10 --connect-timeout 30 \
  -o "${libero_pro_home}/libero/libero/benchmark/libero_suite_task_map.py" \
  https://raw.githubusercontent.com/Zxy-MLlab/LIBERO-PRO/master/libero/libero/benchmark/libero_suite_task_map.py

if [[ ! -d "${libero_pro_home}/libero/libero/bddl_files/libero_goal_lan" || ! -d "${libero_pro_home}/libero/libero/init_files/libero_goal_lan" ]]; then
  echo "Downloading LIBERO-Pro bddl_files/init_files into ${libero_pro_data}"
  "${libero_python}" - <<PY
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="zhouxueyang/LIBERO-Pro",
    repo_type="dataset",
    local_dir="${libero_pro_data}",
    allow_patterns=["bddl_files/**", "init_files/**"],
)
PY
  mkdir -p "${libero_pro_home}/libero/libero/bddl_files" "${libero_pro_home}/libero/libero/init_files"
  cp -a "${libero_pro_data}/bddl_files/." "${libero_pro_home}/libero/libero/bddl_files/"
  cp -a "${libero_pro_data}/init_files/." "${libero_pro_home}/libero/libero/init_files/"
else
  echo "LIBERO-Pro bddl/init files already present."
fi

export LIBERO_HOME="${libero_pro_home}"
export LIBERO_CONFIG_PATH="${libero_pro_home}/libero"
export PYTHONPATH="${repo_root}:${libero_pro_home}:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
export NO_ALBUMENTATIONS_UPDATE="${NO_ALBUMENTATIONS_UPDATE:-1}"
unset DEBUG

default_suites="libero_goal_lan,libero_goal_object,libero_goal_swap,libero_goal_task,libero_goal_env,libero_spatial_lan,libero_spatial_object,libero_spatial_swap,libero_spatial_task,libero_spatial_env,libero_object_lan,libero_object_object,libero_object_swap,libero_object_task,libero_object_env,libero_10_lan,libero_10_object,libero_10_swap,libero_10_task,libero_10_env"
suites="${SUITES:-${default_suites}}"

echo "Validating LIBERO-Pro suite registration and init states"
"${libero_python}" - "${suites}" <<'PY'
import sys
from libero.libero import benchmark

suites = [item.strip() for item in sys.argv[1].split(",") if item.strip()]
benchmark_dict = benchmark.get_benchmark_dict()
missing = [suite for suite in suites if suite not in benchmark_dict]
if missing:
    raise SystemExit(f"Missing LIBERO-Pro suites: {missing}")
for suite in suites:
    task_suite = benchmark_dict[suite]()
    if task_suite.n_tasks != 10:
        raise SystemExit(f"Unexpected task count for {suite}: {task_suite.n_tasks}")
    init_states = task_suite.get_task_init_states(0)
    print(f"{suite}: tasks={task_suite.n_tasks}, init_states={len(init_states)}")
PY

declare -A ckpts=(
  [goal]="${main_repo_root}/playground/Pretrained_models/LIBERO/InternVLA-M1-LIBERO-Goal/checkpoints/steps_30000_pytorch_model.pt"
  [spatial]="${main_repo_root}/playground/Pretrained_models/LIBERO/InternVLA-M1-LIBERO-Spatial/checkpoints/steps_30000_pytorch_model.pt"
  [object]="${main_repo_root}/playground/Pretrained_models/LIBERO/InternVLA-M1-LIBERO-Object/checkpoints/steps_30000_pytorch_model.pt"
  [long]="${main_repo_root}/playground/Pretrained_models/LIBERO/InternVLA-M1-LIBERO-Long/checkpoints/steps_30000_pytorch_model.pt"
)
names=(goal spatial object long)

for name in "${names[@]}"; do
  if [[ ! -f "${ckpts[${name}]}" ]]; then
    echo "Missing checkpoint for ${name}: ${ckpts[${name}]}" >&2
    exit 1
  fi
done

echo "Launching 4 checkpoint eval workers"
pids=()
for idx in "${!names[@]}"; do
  name="${names[${idx}]}"
  port="$((base_port + idx))"
  (
    export REPO_ROOT="${repo_root}"
    export INTERNVLA_PYTHON="${internvla_python}"
    export LIBERO_PYTHON="${libero_python}"
    export LIBERO_HOME="${libero_pro_home}"
    export LIBERO_CONFIG_PATH="${libero_pro_home}/libero"
    export CKPT_PATH="${ckpts[${name}]}"
    export GPU_ID="${idx}"
    export PORT="${port}"
    export NUM_TRIALS_PER_TASK="${num_trials_per_task}"
    export SAVE_VIDEOS="${save_videos}"
    export SUITES="${suites}"
    export EVAL_RUN_ID="${run_id}_${name}"
    export RESULT_ROOT="${result_root}/${name}"
    export LOG_ROOT="${log_root}/${name}"
    bash scripts/run_scripts/run_libero_pro_eval_matrix.sh
  ) >"${log_root}/${name}.worker.log" 2>&1 &
  pids+=("$!")
  echo "worker=${name} pid=${pids[-1]} gpu=${idx} port=${port} ckpt=${ckpts[${name}]}"
done

status=0
for idx in "${!names[@]}"; do
  name="${names[${idx}]}"
  pid="${pids[${idx}]}"
  if ! wait "${pid}"; then
    echo "Worker failed: ${name}" >&2
    status=1
  fi
done

echo "Summarizing results"
"${libero_python}" - "${result_root}" "${num_trials_per_task}" <<'PY'
import csv
import json
import sys
from pathlib import Path

result_root = Path(sys.argv[1])
num_trials = int(sys.argv[2])
expected_episodes = 10 * num_trials
rows = []
for checkpoint_dir in sorted(path for path in result_root.iterdir() if path.is_dir() and path.name != "logs"):
    for result_path in sorted(checkpoint_dir.glob("libero_*/eval_results.json")):
        data = json.loads(result_path.read_text())
        rows.append(
            {
                "checkpoint": checkpoint_dir.name,
                "suite": data["task_suite_name"],
                "episodes": data["total_episodes"],
                "expected_episodes": expected_episodes,
                "complete": data["total_episodes"] == expected_episodes,
                "successes": data["total_successes"],
                "success_rate": data["total_success_rate"],
                "path": str(result_path),
            }
        )

summary_json = result_root / "summary_matrix.json"
summary_csv = result_root / "summary_matrix.csv"
summary_json.write_text(json.dumps(rows, indent=2) + "\n")
with summary_csv.open("w", newline="") as handle:
    writer = csv.DictWriter(
        handle,
        fieldnames=[
            "checkpoint",
            "suite",
            "episodes",
            "expected_episodes",
            "complete",
            "successes",
            "success_rate",
            "path",
        ],
    )
    writer.writeheader()
    writer.writerows(rows)
print(f"summary_json={summary_json}")
print(f"summary_csv={summary_csv}")
print(f"rows={len(rows)}")
incomplete = [row for row in rows if not row["complete"]]
if incomplete:
    raise SystemExit(f"Incomplete result files: {incomplete}")
PY

echo "end_time=$(date --iso-8601=seconds)"
exit "${status}"
