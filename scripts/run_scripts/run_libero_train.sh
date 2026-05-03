
export NCCL_SOCKET_IFNAME=eth0
# InfiniBand devices not available, using Ethernet only
# export NCCL_IB_HCA=mlx5_2,mlx5_3
# Original settings (system does not have bond0 or mlx5):
# export NCCL_SOCKET_IFNAME=bond0
# export NCCL_IB_HCA=mlx5_2,mlx5_3

# used for check save when communication
export NCCL_BLOCKING_WAIT=1
export NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_TIMEOUT=1000  # timeout set to 1 hour (unit: seconds)


Framework_name=InternVLA-M1
base_vlm=/remote-home/share/chenglong/Workplace/InternVLA-M1/playground/Pretrained_models/InternVLA-M1 # must be a local path, due to simpler will run in other where
data_mix=libero_goal
per_device_batch_size=16
gradient_accumulation_steps=2
learning_rate=2.5e-05
export CUDA_VISIBLE_DEVICES=1,2,3,4
num_processes=$(awk -F',' '{print NF}' <<< "${CUDA_VISIBLE_DEVICES}")

run_root_dir=./playground/Checkpoints
timestamp=$(date +%Y%m%d_%H%M%S)
global_batch_size=$((num_processes * per_device_batch_size * gradient_accumulation_steps))
data_mix_tag=${data_mix//,/_}
data_mix_tag=${data_mix_tag//\//_}
run_id=${timestamp}_gbs${global_batch_size}_lr${learning_rate}_mix${data_mix_tag}

export WANDB_MODE=disabled



output_dir=${run_root_dir}/${run_id}
mkdir -p ${output_dir}
# mv this script to the output dir
cp $0 ${output_dir}/

accelerate launch \
  --config_file InternVLA/config/deepseeds/deepspeed_zero2.yaml \
  --num_processes ${num_processes} \
  InternVLA/training/train_internvla.py \
  --config_yaml ./InternVLA/config/training/internvla_cotrain_libero.yaml \
  --framework.framework_py ${Framework_name} \
  --framework.qwenvl.base_vlm ${base_vlm} \
  --datasets.vla_data.data_mix ${data_mix} \
  --datasets.vla_data.per_device_batch_size ${per_device_batch_size} \
  --framework.action_model.future_action_window_size 7 \
  --trainer.max_train_steps 100_000 \
  --trainer.save_interval 10_000 \
  --trainer.learning_rate.base ${learning_rate} \
  --trainer.gradient_accumulation_steps ${gradient_accumulation_steps} \
  --run_root_dir ${run_root_dir} \
  --run_id ${run_id} \
  # --is_debug True
