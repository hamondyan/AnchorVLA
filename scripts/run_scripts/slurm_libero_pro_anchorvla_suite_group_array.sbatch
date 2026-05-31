#!/usr/bin/env bash
#SBATCH --job-name=libpro_avla_sg
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=220G
#SBATCH --time=2-00:00:00
#SBATCH --exclude=server63,server45,server24,server35,server33,server40
#SBATCH --output=/public/home/chenglongyan/workspace/AnchorVLA/results/libero_pro/anchorvla-suite-group-%A_%a.out
#SBATCH --error=/public/home/chenglongyan/workspace/AnchorVLA/results/libero_pro/anchorvla-suite-group-%A_%a.err

set -euo pipefail

repo_root="${REPO_ROOT:-/public/home/chenglongyan/workspace/AnchorVLA-libero-pro-eval}"
main_repo_root="${MAIN_REPO_ROOT:-/public/home/chenglongyan/workspace/AnchorVLA}"
internvla_python="${INTERNVLA_PYTHON:-/public/home/chenglongyan/apps/miniconda3/envs/internvla-m1/bin/python}"
checkpoints_root="${CHECKPOINTS_ROOT:-${main_repo_root}/playground/Checkpoints}"
min_step="${MIN_STEP:-30000}"
suite_groups="${SUITE_GROUPS:-all}"
eval_run_id="${EVAL_RUN_ID:-anchorvla_libero_pro_p50w50_${SLURM_ARRAY_JOB_ID:-manual}}"
result_root="${RESULT_ROOT:-${main_repo_root}/results/libero_pro/${eval_run_id}}"
plan_path="${PLAN_PATH:-${result_root}/anchorvla_eval_units.tsv}"

cd "${repo_root}"
mkdir -p "${result_root}"

if [[ ! -s "${plan_path}" ]]; then
  tmp_plan="${plan_path}.${SLURM_ARRAY_TASK_ID:-manual}.$$.tmp"
  "${internvla_python}" - "${tmp_plan}" "${checkpoints_root}" "${min_step}" "${suite_groups}" <<'PY'
import sys
from pathlib import Path
from examples.LIBERO.anchorvla_libero_pro_plan import write_anchorvla_eval_unit_plan

write_anchorvla_eval_unit_plan(
    Path(sys.argv[1]),
    checkpoints_root=Path(sys.argv[2]),
    min_step=int(sys.argv[3]),
    suite_groups=sys.argv[4],
)
PY
  mv -f "${tmp_plan}" "${plan_path}"
fi

array_task_id="${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID is required}"
unit_line="$(awk -F'\t' -v idx="${array_task_id}" 'NR > 1 && $1 == idx {print $0}' "${plan_path}")"
if [[ -z "${unit_line}" ]]; then
  echo "No AnchorVLA eval unit ${array_task_id} in ${plan_path}" >&2
  exit 1
fi

IFS=$'\t' read -r unit experiment step suite_group checkpoint suites <<< "${unit_line}"
unit_result_root="${result_root}/${experiment}/steps_${step}/${suite_group}"
base_port="${BASE_PORT:-$((15000 + array_task_id))}"
mkdir -p "$(dirname "${unit_result_root}")"

export REPO_ROOT="${repo_root}"
export MAIN_REPO_ROOT="${main_repo_root}"
export INTERNVLA_PYTHON="${INTERNVLA_PYTHON:-/public/home/chenglongyan/apps/miniconda3/envs/internvla-m1/bin/python}"
export LIBERO_PYTHON="${LIBERO_PYTHON:-/public/home/chenglongyan/apps/miniconda3/envs/libero/bin/python}"
export LIBERO_HOME="${LIBERO_HOME:-/public/home/chenglongyan/workspace/LIBERO-PRO-official-probe}"
export LIBERO_CONFIG_PATH="${LIBERO_CONFIG_PATH:-${LIBERO_HOME}/libero}"
export CHECKPOINTS_ROOT="${checkpoints_root}"
export ANCHORVLA_EXPERIMENT="${experiment}"
export ANCHORVLA_STEP="${step}"
export SUITE_GROUP="${suite_group}"
export SUITES_MODE="${suite_group}"
export NUM_TRIALS_PER_TASK="${NUM_TRIALS_PER_TASK:-50}"
export TASK_SHARD_IDS="${TASK_SHARD_IDS:-0,1,2,3,4,5,6,7,8,9}"
export EVAL_CLIENT=batched
export PARALLEL_ENVS="${PARALLEL_ENVS:-50}"
export ENV_STEP_MODE="${ENV_STEP_MODE:-multiprocess}"
export ENV_WORKERS="${ENV_WORKERS:-50}"
export WORKER_TIMEOUT_SEC="${WORKER_TIMEOUT_SEC:-900}"
export SAVE_VIDEOS="${SAVE_VIDEOS:-0}"
export BASE_PORT="${base_port}"
export EVAL_RUN_ID="${eval_run_id}_${experiment}_steps_${step}_${suite_group}"
export RESULT_ROOT="${unit_result_root}"
export LOG_ROOT="${unit_result_root}/logs"
export SKIP_SUMMARY="${SKIP_SUMMARY:-0}"
unset MUJOCO_GL PYOPENGL_PLATFORM MUJOCO_EGL_DEVICE_ID DEBUG

if [[ "${SKIP_GPU_HEALTH_CHECK:-0}" != "1" ]]; then
  timeout 10s nvidia-smi -L >/dev/null
  timeout 10s nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader,nounits >/dev/null
fi

{
  echo "array_job_id=${SLURM_ARRAY_JOB_ID:-}"
  echo "array_task_id=${array_task_id}"
  echo "unit=${unit}"
  echo "experiment=${experiment}"
  echo "step=${step}"
  echo "suite_group=${suite_group}"
  echo "checkpoint=${checkpoint}"
  echo "suites=${suites}"
  echo "base_port=${base_port}"
  echo "cpus_per_task=${SLURM_CPUS_PER_TASK:-}"
  echo "mem_per_node=${SLURM_MEM_PER_NODE:-}"
  echo "node=${SLURMD_NODENAME:-$(hostname)}"
} | tee "${unit_result_root}.launch.txt"

bash scripts/run_scripts/run_libero_pro_anchorvla_full_matrix.sh
