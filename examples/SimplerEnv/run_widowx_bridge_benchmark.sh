#!/bin/bash

set -euo pipefail

echo "$(which python)"

export SimplerEnv_PATH=${SimplerEnv_PATH:-/remote-home/share/chenglong/Workplace/SimplerEnv}
export PYTHONPATH=$(pwd):${PYTHONPATH:-}

DEFAULT_CKPT_PATH=/remote-home/share/chenglong/Workplace/InternVLA-M1/playground/Pretrained_models/InternVLA-M1-Pretrain-RT-1-Bridge/checkpoints/steps_50000_pytorch_model.pt
ckpt_path=${1:-${CKPT_PATH:-"${DEFAULT_CKPT_PATH}"}}
PORT=${PORT:-10093}
GPU_ID=${GPU_ID:-${CUDA_VISIBLE_DEVICES:-0}}
GPU_ID=${GPU_ID%%,*}
PARALLEL_JOBS=${PARALLEL_JOBS:-2}
TSET_NUM=${TSET_NUM:-1}
BENCHMARK_NAME=widowx_bridge_parallel
EXPECTED_RUNS=$((4 * TSET_NUM))
EXPECTED_EPISODES=$((96 * TSET_NUM))
RESULTS_ROOT=${RESULTS_ROOT:-"./results/simpler_env"}
RUN_ID=${RUN_ID:-$(date +%Y%m%d_%H%M%S)}
logging_dir=${LOGGING_DIR:-"${RESULTS_ROOT}/${RUN_ID}_${BENCHMARK_NAME}"}
worker_root="${logging_dir}/.workers"
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "${script_dir}/parallel_benchmark_utils.sh"
init_parallel_benchmark "${worker_root}" "${PARALLEL_JOBS}"

echo "Benchmark: ${BENCHMARK_NAME}"
echo "CKPT_PATH: ${ckpt_path}"
echo "GPU_ID: ${GPU_ID}"
echo "PORT: ${PORT}"
echo "PARALLEL_JOBS: ${PARALLEL_JOBS}"
echo "TSET_NUM: ${TSET_NUM}"
echo "Logging dir: ${logging_dir}"

trap cleanup_parallel_jobs INT TERM

submit_eval() {
  local env_name=$1
  local scene_name=$2
  local robot=$3
  local rgb_overlay_path=$4
  local robot_init_x=$5
  local robot_init_y=$6

  local job_id
  next_parallel_job_id job_id

  local worker_logging_dir="${worker_root}/job_${job_id}"
  mkdir -p "${worker_logging_dir}"

  echo "Queueing job ${job_id}: env=${env_name}, scene=${scene_name}"
  (
    set -euo pipefail
    CUDA_VISIBLE_DEVICES="${GPU_ID}" python examples/SimplerEnv/run_eval.py \
      --ckpt-path "${ckpt_path}" \
      --port "${PORT}" \
      --robot "${robot}" \
      --policy-setup widowx_bridge \
      --control-freq 5 \
      --sim-freq 500 \
      --max-episode-steps 120 \
      --env-name "${env_name}" \
      --scene-name "${scene_name}" \
      --logging-dir "${worker_logging_dir}" \
      --rgb-overlay-path "${rgb_overlay_path}" \
      --robot-init-x "${robot_init_x}" "${robot_init_x}" 1 \
      --robot-init-y "${robot_init_y}" "${robot_init_y}" 1 \
      --obj-variation-mode episode \
      --obj-episode-range 0 24 \
      --robot-init-rot-quat-center 0 0 0 1 \
      --robot-init-rot-rpy-range 0 0 1 0 0 1 0 0 1
  ) > "${worker_logging_dir}/run.log" 2>&1 &

  register_parallel_job "$!" "job_${job_id}: ${env_name} ${scene_name}"
}

scene_name=bridge_table_1_v1
robot=widowx
rgb_overlay_path=${SimplerEnv_PATH}/ManiSkill2_real2sim/data/real_inpainting/bridge_real_eval_1.png
robot_init_x=0.147
robot_init_y=0.028

declare -a ENV_NAMES=(
  StackGreenCubeOnYellowCubeBakedTexInScene-v0
  PutCarrotOnPlateInScene-v0
  PutSpoonOnTableClothInScene-v0
)

for env in "${ENV_NAMES[@]}"; do
  for ((run_idx=1; run_idx<=TSET_NUM; run_idx++)); do
    submit_eval "${env}" "${scene_name}" "${robot}" "${rgb_overlay_path}" "${robot_init_x}" "${robot_init_y}"
  done
done

scene_name=bridge_table_1_v2
robot=widowx_sink_camera_setup
rgb_overlay_path=${SimplerEnv_PATH}/ManiSkill2_real2sim/data/real_inpainting/bridge_sink.png
robot_init_x=0.127
robot_init_y=0.06

for ((run_idx=1; run_idx<=TSET_NUM; run_idx++)); do
  submit_eval PutEggplantInBasketScene-v0 "${scene_name}" "${robot}" "${rgb_overlay_path}" "${robot_init_x}" "${robot_init_y}"
done

if ! wait_for_all_parallel_jobs; then
  echo "At least one worker failed. Check logs under ${worker_root}/job_*/run.log" >&2
  exit 1
fi

merge_parallel_worker_results \
  "${logging_dir}" \
  "${worker_root}" \
  "${ckpt_path}" \
  "${EXPECTED_RUNS}" \
  "${EXPECTED_EPISODES}"

echo "WidowX Bridge parallel benchmark finished. Results: ${logging_dir}"
