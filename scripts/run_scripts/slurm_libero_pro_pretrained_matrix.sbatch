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
hf_endpoint="${HF_ENDPOINT:-https://hf-mirror.com}"
num_trials_per_task="${NUM_TRIALS_PER_TASK:-50}"
save_videos="${SAVE_VIDEOS:-0}"
task_ids="${TASK_IDS:-}"
recreate_env_per_episode="${RECREATE_ENV_PER_EPISODE:-0}"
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
echo "hf_endpoint=${hf_endpoint}"
echo "result_root=${result_root}"
echo "num_trials_per_task=${num_trials_per_task}"
echo "save_videos=${save_videos}"
echo "task_ids=${task_ids}"
echo "recreate_env_per_episode=${recreate_env_per_episode}"

export HF_ENDPOINT="${hf_endpoint}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
echo "hf_hub_offline=${HF_HUB_OFFLINE}"
echo "transformers_offline=${TRANSFORMERS_OFFLINE}"

if [[ ! -x "${internvla_python}" ]]; then
  echo "Missing internvla python: ${internvla_python}" >&2
  exit 1
fi
if [[ ! -x "${libero_python}" ]]; then
  echo "Missing libero python: ${libero_python}" >&2
  exit 1
fi

default_suites="libero_goal_lan,libero_goal_object,libero_goal_swap,libero_goal_task,libero_spatial_lan,libero_spatial_object,libero_spatial_swap,libero_spatial_task,libero_object_lan,libero_object_object,libero_object_swap,libero_object_task,libero_10_lan,libero_10_object,libero_10_swap,libero_10_task"
suites="${SUITES:-${default_suites}}"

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

echo "Updating LIBERO-PRO benchmark registry from local pinned files"
cp "${repo_root}/examples/LIBERO/libero_pro_benchmark/__init__.py" \
  "${libero_pro_home}/libero/libero/benchmark/__init__.py"
cp "${repo_root}/examples/LIBERO/libero_pro_benchmark/libero_suite_task_map.py" \
  "${libero_pro_home}/libero/libero/benchmark/libero_suite_task_map.py"

echo "Writing LIBERO-PRO config.yaml"
cat >"${libero_pro_home}/libero/config.yaml" <<YAML
assets: ${libero_pro_home}/libero/libero/./assets
bddl_files: ${libero_pro_home}/libero/libero/./bddl_files
benchmark_root: ${libero_pro_home}/libero/libero
datasets: ${libero_pro_home}/libero/libero/../datasets
init_states: ${libero_pro_home}/libero/libero/./init_files
YAML

export LIBERO_HOME="${libero_pro_home}"
export LIBERO_CONFIG_PATH="${libero_pro_home}/libero"
export PYTHONPATH="${repo_root}:${libero_pro_home}:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
export NO_ALBUMENTATIONS_UPDATE="${NO_ALBUMENTATIONS_UPDATE:-1}"
unset DEBUG

echo "Preparing packaged LIBERO-Pro bddl/init files"
"${libero_python}" - "${suites}" "${libero_pro_home}" "${hf_endpoint}" <<'PY'
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from libero.libero import benchmark

suites = [item.strip() for item in sys.argv[1].split(",") if item.strip()]
libero_pro_home = Path(sys.argv[2])
endpoint = sys.argv[3].rstrip("/")
root = libero_pro_home / "libero" / "libero"
sleep_seconds = float(os.environ.get("LIBERO_PRO_DOWNLOAD_SLEEP", "0.25"))
benchmark_dict = benchmark.get_benchmark_dict()

required = []
for suite in suites:
    task_suite = benchmark_dict[suite]()
    for task in task_suite.tasks:
        required.append((f"bddl_files/{suite}/{task.bddl_file}", root / "bddl_files" / suite / task.bddl_file))
        required.append((f"init_files/{suite}/{task.init_states_file}", root / "init_files" / suite / task.init_states_file))

seen = set()
unique_required = []
for rel_path, target in required:
    if rel_path not in seen:
        seen.add(rel_path)
        unique_required.append((rel_path, target))

missing_before = [(rel_path, target) for rel_path, target in unique_required if not target.is_file() or target.stat().st_size == 0]
print(f"required_files={len(unique_required)} missing_before={len(missing_before)}", flush=True)

for index, (rel_path, target) in enumerate(missing_before, start=1):
    target.parent.mkdir(parents=True, exist_ok=True)
    url = f"{endpoint}/datasets/zhouxueyang/LIBERO-Pro/resolve/main/{urllib.parse.quote(rel_path, safe='/')}"
    request = urllib.request.Request(url, headers={"User-Agent": "curl/8.0", "Accept": "*/*"})
    tmp_target = target.with_name(f".{target.name}.download")
    for attempt in range(1, 11):
        try:
            with urllib.request.urlopen(request, timeout=90) as response:
                if response.status != 200:
                    raise RuntimeError(f"HTTP status {response.status}")
                tmp_target.write_bytes(response.read())
            if tmp_target.stat().st_size == 0:
                raise RuntimeError(f"empty download: {rel_path}")
            tmp_target.replace(target)
            print(f"downloaded {index}/{len(missing_before)} {rel_path}", flush=True)
            time.sleep(sleep_seconds)
            break
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                raise RuntimeError(f"LIBERO-Pro resource not found on mirror: {rel_path}") from exc
            wait_seconds = min(300, 30 * attempt)
            print(f"download failed {rel_path}: HTTP {exc.code}; retrying after {wait_seconds}s", flush=True)
            time.sleep(wait_seconds)
        except Exception as exc:
            wait_seconds = min(300, 15 * attempt)
            print(f"download failed {rel_path}: {exc!r}; retrying after {wait_seconds}s", flush=True)
            time.sleep(wait_seconds)
    else:
        raise RuntimeError(f"failed to download {rel_path}")

missing_after = [str(target) for _, target in unique_required if not target.is_file() or target.stat().st_size == 0]
if missing_after:
    raise SystemExit(f"Missing LIBERO-Pro files after download: {missing_after}")
print(f"all_required_files_present={len(unique_required)}", flush=True)
PY

echo "Validating packaged LIBERO-Pro suite files, registration, and init states"
"${libero_python}" - "${suites}" "${libero_pro_home}" <<'PY'
import os
import sys
from pathlib import Path

from libero.libero import benchmark
from libero.libero import get_libero_path

suites = [item.strip() for item in sys.argv[1].split(",") if item.strip()]
libero_pro_home = Path(sys.argv[2])
expected_root = libero_pro_home / "libero" / "libero"
for key in ("bddl_files", "init_states"):
    resolved = Path(get_libero_path(key)).resolve()
    expected = (expected_root / ("init_files" if key == "init_states" else "bddl_files")).resolve()
    if resolved != expected:
        raise SystemExit(f"Unexpected LIBERO path for {key}: {resolved} != {expected}")
benchmark_dict = benchmark.get_benchmark_dict()
missing = [suite for suite in suites if suite not in benchmark_dict]
if missing:
    raise SystemExit(f"Missing LIBERO-Pro suites: {missing}")
for suite in suites:
    task_suite = benchmark_dict[suite]()
    if task_suite.n_tasks != 10:
        raise SystemExit(f"Unexpected task count for {suite}: {task_suite.n_tasks}")
    missing_files = []
    for task_idx in range(task_suite.n_tasks):
        bddl_path = Path(task_suite.get_task_bddl_file_path(task_idx))
        init_path = Path(get_libero_path("init_states")) / suite / task_suite.tasks[task_idx].init_states_file
        if not bddl_path.is_file():
            missing_files.append(str(bddl_path))
        if not init_path.is_file():
            missing_files.append(str(init_path))
    if missing_files:
        raise SystemExit(f"Missing files for {suite}: {missing_files}")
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
    export TASK_IDS="${task_ids}"
    export RECREATE_ENV_PER_EPISODE="${recreate_env_per_episode}"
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
