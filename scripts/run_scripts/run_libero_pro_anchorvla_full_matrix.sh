#!/usr/bin/env bash
set -euo pipefail

repo_root="${REPO_ROOT:-/public/home/chenglongyan/workspace/AnchorVLA-libero-pro-eval}"
main_repo_root="${MAIN_REPO_ROOT:-/public/home/chenglongyan/workspace/AnchorVLA}"
internvla_python="${INTERNVLA_PYTHON:-/public/home/chenglongyan/apps/miniconda3/envs/internvla-m1/bin/python}"
libero_python="${LIBERO_PYTHON:-/public/home/chenglongyan/apps/miniconda3/envs/libero/bin/python}"
libero_home="${LIBERO_HOME:-/public/home/chenglongyan/workspace/LIBERO-PRO-official-probe}"
libero_config_path="${LIBERO_CONFIG_PATH:-${libero_home}/libero}"
checkpoints_root="${CHECKPOINTS_ROOT:-${main_repo_root}/playground/Checkpoints}"
anchorvla_experiment="${ANCHORVLA_EXPERIMENT:?Set ANCHORVLA_EXPERIMENT to an AnchorVLA experiment directory name}"
anchorvla_step="${ANCHORVLA_STEP:?Set ANCHORVLA_STEP to the checkpoint step, e.g. 30000}"
num_trials_per_task="${NUM_TRIALS_PER_TASK:-50}"
parallel_envs="${PARALLEL_ENVS:-50}"
env_step_mode="${ENV_STEP_MODE:-serial}"
env_workers="${ENV_WORKERS:-${parallel_envs}}"
worker_timeout_sec="${WORKER_TIMEOUT_SEC:-120}"
task_shard_ids="${TASK_SHARD_IDS:-0,1,2,3,4,5,6,7,8,9}"
save_videos="${SAVE_VIDEOS:-0}"
base_port="${BASE_PORT:-15000}"
suites_mode="${SUITES_MODE:-all}"
suite_group="${SUITE_GROUP:-all}"
worker_dry_run="${WORKER_DRY_RUN:-0}"
skip_summary="${SKIP_SUMMARY:-0}"
run_id="${EVAL_RUN_ID:-anchorvla_libero_pro_${anchorvla_experiment}_steps_${anchorvla_step}_${SLURM_JOB_ID:-manual}}"
result_root="${RESULT_ROOT:-${main_repo_root}/results/libero_pro/${run_id}}"
log_root="${LOG_ROOT:-${result_root}/logs}"

cd "${repo_root}"
mkdir -p "${result_root}" "${log_root}"

if [[ ! -x "${internvla_python}" ]]; then
  echo "Missing internvla python: ${internvla_python}" >&2
  exit 1
fi
if [[ ! -x "${libero_python}" ]]; then
  echo "Missing libero python: ${libero_python}" >&2
  exit 1
fi

ckpt_path="$("${internvla_python}" - "${checkpoints_root}" "${anchorvla_experiment}" "${anchorvla_step}" <<'PY'
import sys
from pathlib import Path
from examples.LIBERO.anchorvla_libero_pro_plan import resolve_anchorvla_checkpoint

root = Path(sys.argv[1])
experiment = sys.argv[2]
step = int(sys.argv[3])
print(resolve_anchorvla_checkpoint(root, experiment, step).checkpoint)
PY
)"

{
  echo "run_id=${run_id}"
  echo "host=$(hostname)"
  echo "start_time=$(date --iso-8601=seconds)"
  echo "repo_root=${repo_root}"
  echo "main_repo_root=${main_repo_root}"
  echo "libero_home=${libero_home}"
  echo "libero_config_path=${libero_config_path}"
  echo "checkpoints_root=${checkpoints_root}"
  echo "anchorvla_experiment=${anchorvla_experiment}"
  echo "anchorvla_step=${anchorvla_step}"
  echo "ckpt_path=${ckpt_path}"
  echo "num_trials_per_task=${num_trials_per_task}"
  echo "parallel_envs=${parallel_envs}"
  echo "env_step_mode=${env_step_mode}"
  echo "env_workers=${env_workers}"
  echo "worker_timeout_sec=${worker_timeout_sec}"
  echo "task_shard_ids=${task_shard_ids}"
  echo "save_videos=${save_videos}"
  echo "base_port=${base_port}"
  echo "suites_mode=${suites_mode}"
  echo "suite_group=${suite_group}"
  echo "worker_dry_run=${worker_dry_run}"
  echo "skip_summary=${skip_summary}"
} | tee "${result_root}/manifest.txt"

plan_path="${result_root}/anchorvla_worker_plan.tsv"
if [[ "${suite_group}" == "all" ]]; then
  selected_suite_groups="${suites_mode}"
else
  selected_suite_groups="${suite_group}"
fi
"${internvla_python}" - "${plan_path}" "${ckpt_path}" "${base_port}" "${selected_suite_groups}" <<'PY'
import sys
from pathlib import Path
from examples.LIBERO.anchorvla_libero_pro_plan import write_anchorvla_worker_plan

write_anchorvla_worker_plan(
    Path(sys.argv[1]),
    checkpoint=Path(sys.argv[2]),
    base_port=int(sys.argv[3]),
    suite_groups=sys.argv[4],
)
PY

if [[ "${DRY_RUN:-0}" == "1" ]]; then
  echo "DRY_RUN=1, not starting AnchorVLA LIBERO-Pro workers." | tee -a "${result_root}/manifest.txt"
  exit 0
fi

pids=()
while IFS=$'\t' read -r worker gpu port checkpoint suites; do
  if [[ "${worker}" == "worker" ]]; then
    continue
  fi
  (
    worker_cuda_visible_devices="${gpu}"
    if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
      IFS=',' read -r -a visible_devices <<< "${CUDA_VISIBLE_DEVICES}"
      if (( gpu >= ${#visible_devices[@]} )); then
        echo "Worker ${worker} requested GPU index ${gpu}, but CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}" >&2
        exit 1
      fi
      worker_cuda_visible_devices="${visible_devices[${gpu}]}"
    fi
    export REPO_ROOT="${repo_root}"
    export INTERNVLA_PYTHON="${internvla_python}"
    export LIBERO_PYTHON="${libero_python}"
    export LIBERO_HOME="${libero_home}"
    export LIBERO_CONFIG_PATH="${libero_config_path}"
    export CKPT_PATH="${checkpoint}"
    export CUDA_VISIBLE_DEVICES="${worker_cuda_visible_devices}"
    unset GPU_ID
    export PORT="${port}"
    export NUM_TRIALS_PER_TASK="${num_trials_per_task}"
    export SAVE_VIDEOS="${save_videos}"
    export TASK_IDS=""
    export TASK_SHARD_IDS="${task_shard_ids}"
    export EVAL_CLIENT=batched
    export PARALLEL_ENVS="${parallel_envs}"
    export ENV_STEP_MODE="${env_step_mode}"
    export ENV_WORKERS="${env_workers}"
    export WORKER_TIMEOUT_SEC="${worker_timeout_sec}"
    export SUITES="${suites}"
    export EVAL_RUN_ID="${run_id}_${worker}"
    export RESULT_ROOT="${result_root}/${worker}"
    export LOG_ROOT="${log_root}/${worker}"
    export DRY_RUN="${worker_dry_run}"
    bash scripts/run_scripts/run_libero_pro_eval_matrix.sh
  ) >"${log_root}/${worker}.worker.log" 2>&1 &
  pids+=("$!")
  echo "worker=${worker} pid=${pids[-1]} gpu=${gpu} port=${port}" | tee -a "${result_root}/manifest.txt"
done <"${plan_path}"

status=0
while IFS=$'\t' read -r worker _gpu _port _checkpoint _suites; do
  if [[ "${worker}" == "worker" ]]; then
    continue
  fi
  pid="${pids[0]}"
  pids=("${pids[@]:1}")
  if ! wait "${pid}"; then
    echo "Worker failed: ${worker}" >&2
    status=1
  fi
done <"${plan_path}"

if [[ "${skip_summary}" == "1" ]]; then
  echo "SKIP_SUMMARY=1, not aggregating AnchorVLA LIBERO-Pro worker results." | tee -a "${result_root}/manifest.txt"
  echo "end_time=$(date --iso-8601=seconds)" | tee -a "${result_root}/manifest.txt"
  exit "${status}"
fi

"${libero_python}" - "${result_root}" "${num_trials_per_task}" "${task_shard_ids}" "${anchorvla_experiment}" "${anchorvla_step}" "${plan_path}" <<'PY'
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

result_root = Path(sys.argv[1])
expected_episodes = int(sys.argv[2])
task_ids = [item.strip() for item in sys.argv[3].split(",") if item.strip()]
experiment = sys.argv[4]
step = int(sys.argv[5])
plan_path = Path(sys.argv[6])

expected_suite_count = 0
with plan_path.open() as handle:
    for line in handle:
        if line.startswith("worker\t"):
            continue
        parts = line.rstrip("\n").split("\t")
        if len(parts) != 5:
            raise SystemExit(f"Malformed worker plan row: {line.rstrip()}")
        expected_suite_count += len([suite for suite in parts[4].split(",") if suite])

task_rows = []
worker_names = []
with plan_path.open() as handle:
    for line in handle:
        if line.startswith("worker\t"):
            continue
        parts = line.rstrip("\n").split("\t")
        if len(parts) != 5:
            raise SystemExit(f"Malformed worker plan row: {line.rstrip()}")
        worker_names.append(parts[0])

for worker_name in worker_names:
    worker_dir = result_root / worker_name
    if not worker_dir.is_dir():
        continue
    for result_path in sorted(worker_dir.glob("libero_*/task_*/eval_results.json")):
        data = json.loads(result_path.read_text())
        task = data["tasks"][0]
        task_rows.append(
            {
                "experiment": experiment,
                "step": step,
                "worker": worker_dir.name,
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

task_json = result_root / "summary_tasks.json"
task_csv = result_root / "summary_tasks.csv"
task_json.write_text(json.dumps(task_rows, indent=2) + "\n")
with task_csv.open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(task_rows[0]) if task_rows else [
        "experiment",
        "step",
        "worker",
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
worker_acc = defaultdict(lambda: {"episodes": 0, "successes": 0, "tasks": 0})
for row in task_rows:
    suite_key = row["suite"]
    suite_acc[suite_key]["episodes"] += int(row["episodes"])
    suite_acc[suite_key]["successes"] += int(row["successes"])
    suite_acc[suite_key]["tasks"] += 1
    worker_key = row["worker"]
    worker_acc[worker_key]["episodes"] += int(row["episodes"])
    worker_acc[worker_key]["successes"] += int(row["successes"])
    worker_acc[worker_key]["tasks"] += 1

suite_rows = []
for suite, acc in sorted(suite_acc.items()):
    episodes = acc["episodes"]
    successes = acc["successes"]
    suite_rows.append(
        {
            "experiment": experiment,
            "step": step,
            "suite": suite,
            "tasks": acc["tasks"],
            "episodes": episodes,
            "successes": successes,
            "success_rate": successes / episodes if episodes else 0.0,
        }
    )

for stem, rows in [("summary_suites", suite_rows)]:
    json_path = result_root / f"{stem}.json"
    csv_path = result_root / f"{stem}.csv"
    json_path.write_text(json.dumps(rows, indent=2) + "\n")
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else [
            "experiment",
            "step",
            "suite",
            "tasks",
            "episodes",
            "successes",
            "success_rate",
        ])
        writer.writeheader()
        writer.writerows(rows)

total_episodes = sum(row["episodes"] for row in suite_rows)
total_successes = sum(row["successes"] for row in suite_rows)
overall = {
    "experiment": experiment,
    "step": step,
    "tasks": len(task_rows),
    "episodes": total_episodes,
    "successes": total_successes,
    "success_rate": total_successes / total_episodes if total_episodes else 0.0,
    "expected_suite_count": expected_suite_count,
    "expected_tasks": expected_suite_count * len(task_ids),
    "expected_episodes": expected_suite_count * len(task_ids) * expected_episodes,
}
(result_root / "summary_overall.json").write_text(json.dumps(overall, indent=2) + "\n")

if len(task_rows) != overall["expected_tasks"]:
    raise SystemExit(f"Expected {overall['expected_tasks']} task rows, got {len(task_rows)}")
incomplete = [row for row in task_rows if not row["complete"]]
if incomplete:
    raise SystemExit(f"Incomplete task results: {incomplete}")
print(f"summary_tasks={task_json}")
print(f"summary_suites={result_root / 'summary_suites.json'}")
print(f"summary_overall={result_root / 'summary_overall.json'}")
PY

echo "end_time=$(date --iso-8601=seconds)" | tee -a "${result_root}/manifest.txt"
exit "${status}"
