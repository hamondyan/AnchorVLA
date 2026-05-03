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
BENCHMARK_NAME=google_robot_variant_aggregation_parallel
EXPECTED_RUNS=92
EXPECTED_EPISODES=1992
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
echo "Logging dir: ${logging_dir}"

trap cleanup_parallel_jobs INT TERM

submit_eval() {
  local env_name=$1
  local scene_name=$2
  local max_episode_steps=$3
  shift 3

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
      --robot google_robot_static \
      --policy-setup google_robot \
      --policy-model rt1 \
      --control-freq 3 \
      --sim-freq 513 \
      --max-episode-steps "${max_episode_steps}" \
      --env-name "${env_name}" \
      --scene-name "${scene_name}" \
      --logging-dir "${worker_logging_dir}" \
      "$@"
  ) > "${worker_logging_dir}/run.log" 2>&1 &

  register_parallel_job "$!" "job_${job_id}: ${env_name} ${scene_name}"
}

run_pick_coke() {
  local env_name=$1
  local scene_name=$2
  shift 2
  for coke_can_option in "${coke_can_options_arr[@]}"; do
    submit_eval "${env_name}" "${scene_name}" 80 \
      --robot-init-x 0.35 0.35 1 \
      --robot-init-y 0.20 0.20 1 \
      --obj-init-x-range -0.35 -0.12 5 \
      --obj-init-y-range -0.02 0.42 5 \
      --robot-init-rot-quat-center 0 0 0 1 \
      --robot-init-rot-rpy-range 0 0 1 0 0 1 0 0 1 \
      --additional-env-build-kwargs "${coke_can_option}" "$@"
  done
}

run_move_near() {
  local env_name=$1
  local scene_name=$2
  shift 2
  submit_eval "${env_name}" "${scene_name}" 80 \
    --robot-init-x 0.35 0.35 1 \
    --robot-init-y 0.21 0.21 1 \
    --obj-variation-mode episode \
    --obj-episode-range 0 60 \
    --robot-init-rot-quat-center 0 0 0 1 \
    --robot-init-rot-rpy-range 0 0 1 0 0 1 -0.09 -0.09 1 \
    "$@"
}

run_drawer() {
  local env_name=$1
  local scene_name=$2
  local max_episode_steps=$3
  shift 3
  submit_eval "${env_name}" "${scene_name}" "${max_episode_steps}" \
    --robot-init-x 0.65 0.85 3 \
    --robot-init-y -0.2 0.2 3 \
    --robot-init-rot-quat-center 0 0 0 1 \
    --robot-init-rot-rpy-range 0 0 1 0 0 1 0.0 0.0 1 \
    --obj-init-x-range 0 0 1 \
    --obj-init-y-range 0 0 1 \
    "$@"
}

run_put_in_drawer() {
  local scene_name=$1
  shift
  submit_eval PlaceIntoClosedTopDrawerCustomInScene-v0 "${scene_name}" 200 \
    --robot-init-x 0.65 0.65 1 \
    --robot-init-y -0.2 0.2 3 \
    --robot-init-rot-quat-center 0 0 0 1 \
    --robot-init-rot-rpy-range 0 0 1 0 0 1 0.0 0.0 1 \
    --obj-init-x-range -0.08 -0.02 3 \
    --obj-init-y-range -0.02 0.08 3 \
    "$@"
}

declare -a coke_can_options_arr=("lr_switch=True" "upright=True" "laid_vertically=True")

# Pick Coke Can variant aggregation.
run_pick_coke GraspSingleOpenedCokeCanInScene-v0 google_pick_coke_can_1_v4

for scene_name in Baked_sc1_staging_objaverse_cabinet1_h870 Baked_sc1_staging_objaverse_cabinet2_h870; do
  run_pick_coke GraspSingleOpenedCokeCanInScene-v0 "${scene_name}"
done

run_pick_coke GraspSingleOpenedCokeCanDistractorInScene-v0 google_pick_coke_can_1_v4
run_pick_coke GraspSingleOpenedCokeCanDistractorInScene-v0 google_pick_coke_can_1_v4 distractor_config=more

for scene_name in google_pick_coke_can_1_v4_alt_background google_pick_coke_can_1_v4_alt_background_2; do
  run_pick_coke GraspSingleOpenedCokeCanInScene-v0 "${scene_name}"
done

run_pick_coke GraspSingleOpenedCokeCanInScene-v0 google_pick_coke_can_1_v4 slightly_darker_lighting=True
run_pick_coke GraspSingleOpenedCokeCanInScene-v0 google_pick_coke_can_1_v4 slightly_brighter_lighting=True

for env_name in GraspSingleOpenedCokeCanAltGoogleCameraInScene-v0 GraspSingleOpenedCokeCanAltGoogleCamera2InScene-v0; do
  run_pick_coke "${env_name}" google_pick_coke_can_1_v4
done

# Move Near variant aggregation.
run_move_near MoveNearGoogleInScene-v0 google_pick_coke_can_1_v4
run_move_near MoveNearGoogleInScene-v0 google_pick_coke_can_1_v4 --additional-env-build-kwargs no_distractor=True

for scene_name in google_pick_coke_can_1_v4_alt_background google_pick_coke_can_1_v4_alt_background_2; do
  run_move_near MoveNearGoogleInScene-v0 "${scene_name}"
done

run_move_near MoveNearGoogleInScene-v0 google_pick_coke_can_1_v4 --additional-env-build-kwargs slightly_darker_lighting=True
run_move_near MoveNearGoogleInScene-v0 google_pick_coke_can_1_v4 --additional-env-build-kwargs slightly_brighter_lighting=True

for scene_name in Baked_sc1_staging_objaverse_cabinet1_h870 Baked_sc1_staging_objaverse_cabinet2_h870; do
  run_move_near MoveNearGoogleInScene-v0 "${scene_name}"
done

for env_name in MoveNearAltGoogleCameraInScene-v0 MoveNearAltGoogleCamera2InScene-v0; do
  run_move_near "${env_name}" google_pick_coke_can_1_v4
done

declare -a drawer_env_names=(
  OpenTopDrawerCustomInScene-v0
  OpenMiddleDrawerCustomInScene-v0
  OpenBottomDrawerCustomInScene-v0
  CloseTopDrawerCustomInScene-v0
  CloseMiddleDrawerCustomInScene-v0
  CloseBottomDrawerCustomInScene-v0
)

# Open/Close Drawer variant aggregation.
for env_name in "${drawer_env_names[@]}"; do
  run_drawer "${env_name}" frl_apartment_stage_simple 113 --enable-raytracing
done

for scene_name in modern_bedroom_no_roof modern_office_no_roof; do
  for env_name in "${drawer_env_names[@]}"; do
    run_drawer "${env_name}" "${scene_name}" 113 --additional-env-build-kwargs shader_dir=rt
  done
done

for env_name in "${drawer_env_names[@]}"; do
  run_drawer "${env_name}" frl_apartment_stage_simple 113 --additional-env-build-kwargs shader_dir=rt light_mode=brighter
  run_drawer "${env_name}" frl_apartment_stage_simple 113 --additional-env-build-kwargs shader_dir=rt light_mode=darker
  run_drawer "${env_name}" frl_apartment_stage_simple 113 --additional-env-build-kwargs shader_dir=rt station_name=mk_station2
  run_drawer "${env_name}" frl_apartment_stage_simple 113 --additional-env-build-kwargs shader_dir=rt station_name=mk_station3
done

# Open Top Drawer and Place Apple variant aggregation.
run_put_in_drawer frl_apartment_stage_simple --enable-raytracing --additional-env-build-kwargs model_ids=apple

for scene_name in modern_bedroom_no_roof modern_office_no_roof; do
  run_put_in_drawer "${scene_name}" --additional-env-build-kwargs shader_dir=rt model_ids=apple
done

run_put_in_drawer frl_apartment_stage_simple --additional-env-build-kwargs shader_dir=rt light_mode=brighter model_ids=apple
run_put_in_drawer frl_apartment_stage_simple --additional-env-build-kwargs shader_dir=rt light_mode=darker model_ids=apple
run_put_in_drawer frl_apartment_stage_simple --additional-env-build-kwargs shader_dir=rt station_name=mk_station2 model_ids=apple
run_put_in_drawer frl_apartment_stage_simple --additional-env-build-kwargs shader_dir=rt station_name=mk_station3 model_ids=apple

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

echo "Google Robot variant aggregation parallel benchmark finished. Results: ${logging_dir}"
