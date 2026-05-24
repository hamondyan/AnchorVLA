#!/usr/bin/env bash
set -euo pipefail

repo_root="${REPO_ROOT:-/public/home/chenglongyan/workspace/AnchorVLA-libero-pro-eval}"
main_repo_root="${MAIN_REPO_ROOT:-/public/home/chenglongyan/workspace/AnchorVLA}"
internvla_python="${INTERNVLA_PYTHON:-/public/home/chenglongyan/apps/miniconda3/envs/internvla-m1/bin/python}"
libero_python="${LIBERO_PYTHON:-/public/home/chenglongyan/apps/miniconda3/envs/libero/bin/python}"
libero_home="${LIBERO_HOME:-/public/home/chenglongyan/workspace/LIBERO-PRO}"
libero_config_path="${LIBERO_CONFIG_PATH:-${libero_home}/libero}"
num_trials_per_task="${NUM_TRIALS_PER_TASK:-50}"
parallel_envs="${PARALLEL_ENVS:-50}"
task_shard_ids="${TASK_SHARD_IDS:-0,1,2,3,4,5,6,7,8,9}"
save_videos="${SAVE_VIDEOS:-0}"
base_port="${BASE_PORT:-14000}"
run_id="${EVAL_RUN_ID:-pretrained_libero_pro_matched_${SLURM_JOB_ID:-manual}}"
result_root="${RESULT_ROOT:-${main_repo_root}/results/libero_pro/${run_id}}"
log_root="${LOG_ROOT:-${result_root}/logs}"

cd "${repo_root}"
mkdir -p "${result_root}" "${log_root}"

declare -A ckpts=(
  [goal]="${main_repo_root}/playground/Pretrained_models/LIBERO/InternVLA-M1-LIBERO-Goal/checkpoints/steps_30000_pytorch_model.pt"
  [spatial]="${main_repo_root}/playground/Pretrained_models/LIBERO/InternVLA-M1-LIBERO-Spatial/checkpoints/steps_30000_pytorch_model.pt"
  [object]="${main_repo_root}/playground/Pretrained_models/LIBERO/InternVLA-M1-LIBERO-Object/checkpoints/steps_30000_pytorch_model.pt"
  [long]="${main_repo_root}/playground/Pretrained_models/LIBERO/InternVLA-M1-LIBERO-Long/checkpoints/steps_30000_pytorch_model.pt"
)

declare -A suite_groups=(
  [goal]="libero_goal_lan,libero_goal_object,libero_goal_swap,libero_goal_task,libero_goal_env"
  [spatial]="libero_spatial_lan,libero_spatial_object,libero_spatial_swap,libero_spatial_task,libero_spatial_env"
  [object]="libero_object_lan,libero_object_object,libero_object_swap,libero_object_task,libero_object_env"
  [long]="libero_10_lan,libero_10_object,libero_10_swap,libero_10_task,libero_10_env"
)

names=(goal spatial object long)

{
  echo "run_id=${run_id}"
  echo "host=$(hostname)"
  echo "start_time=$(date --iso-8601=seconds)"
  echo "repo_root=${repo_root}"
  echo "main_repo_root=${main_repo_root}"
  echo "libero_home=${libero_home}"
  echo "libero_config_path=${libero_config_path}"
  echo "num_trials_per_task=${num_trials_per_task}"
  echo "parallel_envs=${parallel_envs}"
  echo "task_shard_ids=${task_shard_ids}"
  echo "save_videos=${save_videos}"
  echo "base_port=${base_port}"
} | tee "${result_root}/manifest.txt"

if [[ ! -x "${internvla_python}" ]]; then
  echo "Missing internvla python: ${internvla_python}" >&2
  exit 1
fi
if [[ ! -x "${libero_python}" ]]; then
  echo "Missing libero python: ${libero_python}" >&2
  exit 1
fi
for name in "${names[@]}"; do
  if [[ ! -f "${ckpts[${name}]}" ]]; then
    echo "Missing checkpoint for ${name}: ${ckpts[${name}]}" >&2
    exit 1
  fi
done

plan_path="${result_root}/matched_worker_plan.tsv"
{
  printf "worker\tgpu\tport\tcheckpoint\tsuites\n"
  for idx in "${!names[@]}"; do
    name="${names[${idx}]}"
    printf "%s\t%s\t%s\t%s\t%s\n" \
      "${name}" \
      "${idx}" \
      "$((base_port + idx))" \
      "${ckpts[${name}]}" \
      "${suite_groups[${name}]}"
  done
} | tee "${plan_path}" >/dev/null

if [[ "${DRY_RUN:-0}" == "1" ]]; then
  echo "DRY_RUN=1, not starting matched workers." | tee -a "${result_root}/manifest.txt"
  exit 0
fi

pids=()
for idx in "${!names[@]}"; do
  name="${names[${idx}]}"
  port="$((base_port + idx))"
  (
    export REPO_ROOT="${repo_root}"
    export INTERNVLA_PYTHON="${internvla_python}"
    export LIBERO_PYTHON="${libero_python}"
    export LIBERO_HOME="${libero_home}"
    export LIBERO_CONFIG_PATH="${libero_config_path}"
    export CKPT_PATH="${ckpts[${name}]}"
    export GPU_ID="${idx}"
    export PORT="${port}"
    export NUM_TRIALS_PER_TASK="${num_trials_per_task}"
    export SAVE_VIDEOS="${save_videos}"
    export TASK_IDS=""
    export TASK_SHARD_IDS="${task_shard_ids}"
    export EVAL_CLIENT=batched
    export PARALLEL_ENVS="${parallel_envs}"
    export SUITES="${suite_groups[${name}]}"
    export EVAL_RUN_ID="${run_id}_${name}"
    export RESULT_ROOT="${result_root}/${name}"
    export LOG_ROOT="${log_root}/${name}"
    bash scripts/run_scripts/run_libero_pro_eval_matrix.sh
  ) >"${log_root}/${name}.worker.log" 2>&1 &
  pids+=("$!")
  echo "worker=${name} pid=${pids[-1]} gpu=${idx} port=${port}" | tee -a "${result_root}/manifest.txt"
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

echo "Summarizing matched task-shard results" | tee -a "${result_root}/manifest.txt"
"${libero_python}" - "${result_root}" "${num_trials_per_task}" "${task_shard_ids}" <<'PY'
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

result_root = Path(sys.argv[1])
expected_episodes = int(sys.argv[2])
task_ids = [item.strip() for item in sys.argv[3].split(",") if item.strip()]

task_rows = []
for checkpoint_dir in sorted(path for path in result_root.iterdir() if path.is_dir() and path.name != "logs"):
    for result_path in sorted(checkpoint_dir.glob("libero_*/task_*/eval_results.json")):
        data = json.loads(result_path.read_text())
        task = data["tasks"][0]
        task_rows.append(
            {
                "checkpoint": checkpoint_dir.name,
                "suite": data["task_suite_name"],
                "task_id": task["task_id"],
                "episodes": data["total_episodes"],
                "expected_episodes": expected_episodes,
                "complete": data["total_episodes"] == expected_episodes,
                "successes": data["total_successes"],
                "success_rate": data["total_success_rate"],
                "path": str(result_path),
            }
        )

task_json = result_root / "summary_matched_tasks.json"
task_csv = result_root / "summary_matched_tasks.csv"
task_json.write_text(json.dumps(task_rows, indent=2) + "\n")
with task_csv.open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(task_rows[0]) if task_rows else [
        "checkpoint",
        "suite",
        "task_id",
        "episodes",
        "expected_episodes",
        "complete",
        "successes",
        "success_rate",
        "path",
    ])
    writer.writeheader()
    writer.writerows(task_rows)

suite_acc = defaultdict(lambda: {"episodes": 0, "successes": 0, "tasks": 0})
for row in task_rows:
    key = (row["checkpoint"], row["suite"])
    suite_acc[key]["episodes"] += int(row["episodes"])
    suite_acc[key]["successes"] += int(row["successes"])
    suite_acc[key]["tasks"] += 1

suite_rows = []
for (checkpoint, suite), acc in sorted(suite_acc.items()):
    episodes = acc["episodes"]
    successes = acc["successes"]
    suite_rows.append(
        {
            "checkpoint": checkpoint,
            "suite": suite,
            "tasks": acc["tasks"],
            "episodes": episodes,
            "successes": successes,
            "success_rate": successes / episodes if episodes else 0.0,
        }
    )

suite_json = result_root / "summary_matched_suites.json"
suite_csv = result_root / "summary_matched_suites.csv"
suite_json.write_text(json.dumps(suite_rows, indent=2) + "\n")
with suite_csv.open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(suite_rows[0]) if suite_rows else [
        "checkpoint",
        "suite",
        "tasks",
        "episodes",
        "successes",
        "success_rate",
    ])
    writer.writeheader()
    writer.writerows(suite_rows)

expected_task_rows = 4 * 5 * len(task_ids)
if len(task_rows) != expected_task_rows:
    raise SystemExit(f"Expected {expected_task_rows} task result rows, got {len(task_rows)}")
incomplete = [row for row in task_rows if not row["complete"]]
if incomplete:
    raise SystemExit(f"Incomplete task results: {incomplete}")
print(f"summary_tasks={task_json}")
print(f"summary_suites={suite_json}")
print(f"task_rows={len(task_rows)} suite_rows={len(suite_rows)}")
PY

echo "end_time=$(date --iso-8601=seconds)" | tee -a "${result_root}/manifest.txt"
exit "${status}"
