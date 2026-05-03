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
BENCHMARK_NAME=google_robot_visual_matching_parallel
EXPECTED_RUNS=244
EXPECTED_EPISODES=864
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

declare -a coke_can_options_arr=("lr_switch=True" "upright=True" "laid_vertically=True")
declare -a visual_matching_urdf_versions=(
  "None"
  "recolor_tabletop_visual_matching_1"
  "recolor_tabletop_visual_matching_2"
  "recolor_cabinet_visual_matching_1"
)

# Pick Coke Can: 3 can poses x 4 URDF variants x 5x5 object xy grid.
for urdf_version in "${visual_matching_urdf_versions[@]}"; do
  for coke_can_option in "${coke_can_options_arr[@]}"; do
    submit_eval GraspSingleOpenedCokeCanInScene-v0 google_pick_coke_can_1_v4 80 \
      --rgb-overlay-path "${SimplerEnv_PATH}/ManiSkill2_real2sim/data/real_inpainting/google_coke_can_real_eval_1.png" \
      --robot-init-x-range 0.35 0.35 1 \
      --robot-init-y-range 0.20 0.20 1 \
      --obj-init-x-range -0.35 -0.12 5 \
      --obj-init-y-range -0.02 0.42 5 \
      --robot-init-rot-quat-center 0 0 0 1 \
      --robot-init-rot-rpy-range 0 0 1 0 0 1 0 0 1 \
      --additional-env-build-kwargs "${coke_can_option}" "urdf_version=${urdf_version}"
  done
done

# Move Near: 4 URDF variants x 60 predefined episodes.
for urdf_version in "${visual_matching_urdf_versions[@]}"; do
  submit_eval MoveNearGoogleBakedTexInScene-v0 google_pick_coke_can_1_v4 80 \
    --rgb-overlay-path "${SimplerEnv_PATH}/ManiSkill2_real2sim/data/real_inpainting/google_move_near_real_eval_1.png" \
    --robot-init-x-range 0.35 0.35 1 \
    --robot-init-y-range 0.21 0.21 1 \
    --obj-variation-mode episode \
    --obj-episode-range 0 60 \
    --robot-init-rot-quat-center 0 0 0 1 \
    --robot-init-rot-rpy-range 0 0 1 0 0 1 -0.09 -0.09 1 \
    --additional-env-build-kwargs "urdf_version=${urdf_version}" \
    --additional-env-save-tags baked_except_bpb_orange
done

declare -a drawer_env_names=(
  OpenTopDrawerCustomInScene-v0
  OpenMiddleDrawerCustomInScene-v0
  OpenBottomDrawerCustomInScene-v0
  CloseTopDrawerCustomInScene-v0
  CloseMiddleDrawerCustomInScene-v0
  CloseBottomDrawerCustomInScene-v0
)

declare -a drawer_overlays=(
  "0.644 -0.179 -0.03 open_drawer_a0.png"
  "0.765 -0.182 -0.02 open_drawer_a1.png"
  "0.889 -0.203 -0.06 open_drawer_a2.png"
  "0.652 0.009 0 open_drawer_b0.png"
  "0.752 0.009 0 open_drawer_b1.png"
  "0.851 0.035 0 open_drawer_b2.png"
  "0.665 0.224 0 open_drawer_c0.png"
  "0.765 0.222 -0.025 open_drawer_c1.png"
  "0.865 0.222 -0.025 open_drawer_c2.png"
)

# Open/Close Drawer: 6 drawer tasks x 4 URDF variants x 9 real overlays.
for urdf_version in "${visual_matching_urdf_versions[@]}"; do
  for env_name in "${drawer_env_names[@]}"; do
    for overlay in "${drawer_overlays[@]}"; do
      read -r robot_init_x robot_init_y robot_init_yaw overlay_file <<< "${overlay}"
      submit_eval "${env_name}" dummy_drawer 113 \
        --rgb-overlay-path "${SimplerEnv_PATH}/ManiSkill2_real2sim/data/real_inpainting/${overlay_file}" \
        --robot-init-x-range "${robot_init_x}" "${robot_init_x}" 1 \
        --robot-init-y-range "${robot_init_y}" "${robot_init_y}" 1 \
        --obj-init-x-range 0 0 1 \
        --obj-init-y-range 0 0 1 \
        --robot-init-rot-quat-center 0 0 0 1 \
        --robot-init-rot-rpy-range 0 0 1 0 0 1 "${robot_init_yaw}" "${robot_init_yaw}" 1 \
        --additional-env-build-kwargs station_name=mk_station_recolor light_mode=simple disable_bad_material=True "urdf_version=${urdf_version}"
    done
  done
done

declare -a put_in_drawer_overlays=(
  "0.644 -0.179 -0.03 open_drawer_a0.png"
  "0.652 0.009 0 open_drawer_b0.png"
  "0.665 0.224 0 open_drawer_c0.png"
)

# Open Top Drawer and Place Apple: 4 URDF variants x 3 overlays x 3x3 object xy grid.
for urdf_version in "${visual_matching_urdf_versions[@]}"; do
  for overlay in "${put_in_drawer_overlays[@]}"; do
    read -r robot_init_x robot_init_y robot_init_yaw overlay_file <<< "${overlay}"
    submit_eval PlaceIntoClosedTopDrawerCustomInScene-v0 dummy_drawer 200 \
      --rgb-overlay-path "${SimplerEnv_PATH}/ManiSkill2_real2sim/data/real_inpainting/${overlay_file}" \
      --robot-init-x-range "${robot_init_x}" "${robot_init_x}" 1 \
      --robot-init-y-range "${robot_init_y}" "${robot_init_y}" 1 \
      --obj-init-x-range -0.08 -0.02 3 \
      --obj-init-y-range -0.02 0.08 3 \
      --robot-init-rot-quat-center 0 0 0 1 \
      --robot-init-rot-rpy-range 0 0 1 0 0 1 "${robot_init_yaw}" "${robot_init_yaw}" 1 \
      --additional-env-build-kwargs station_name=mk_station_recolor light_mode=simple disable_bad_material=True "urdf_version=${urdf_version}" model_ids=baked_apple_v2
  done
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

echo "Google Robot visual matching parallel benchmark finished. Results: ${logging_dir}"
