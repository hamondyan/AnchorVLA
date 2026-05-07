# LIBERO Runbook

## 1. Common environment setup

Run these once before starting any suite.

```bash
conda activate libero
export LIBERO_HOME=/remote-home/share/chenglong/Workplace/LIBERO
export LIBERO_CONFIG_PATH=${LIBERO_HOME}/libero
export PYTHONPATH=$PYTHONPATH:${LIBERO_HOME}
export PYTHONPATH=$(pwd):${PYTHONPATH}
```

## 2. Suite-specific commands

Each suite uses its own checkpoint on both the server and client side. Start the server first, then run the matching client command.

### Spatial

Server:

```bash
conda activate internvla-m1-xformers
CUDA_VISIBLE_DEVICES=4 python deployment/model_server/server_policy_M1.py \
  --ckpt_path playground/Pretrained_models/InternVLA-M1-LIBERO-Spatial/checkpoints/steps_30000_pytorch_model.pt \
  --port 10095 \
  --use_bf16
```

Client:

```bash
conda activate libero
CUDA_VISIBLE_DEVICES=4 python examples/LIBERO/eval_libero.py \
  --args.pretrained-path playground/Pretrained_models/InternVLA-M1-LIBERO-Spatial/checkpoints/steps_30000_pytorch_model.pt \
  --args.host 127.0.0.1 \
  --args.port 10093 \
  --args.task-suite-name libero_spatial \
  --args.num-trials-per-task 50 \
  --args.video-out-path results/libero_spatial/spatial_run
```

### Object

Server:

```bash
conda activate internvla-m1-xformers
CUDA_VISIBLE_DEVICES=1 python deployment/model_server/server_policy_M1.py \
  --ckpt_path playground/Pretrained_models/InternVLA-M1-LIBERO-Object/checkpoints/steps_30000_pytorch_model.pt \
  --port 10096 \
  --use_bf16
```

Client:

```bash
conda activate libero
CUDA_VISIBLE_DEVICES=5 python examples/LIBERO/eval_libero.py \
  --args.pretrained-path playground/Pretrained_models/InternVLA-M1-LIBERO-Object/checkpoints/steps_30000_pytorch_model.pt \
  --args.host 127.0.0.1 \
  --args.port 10096 \
  --args.task-suite-name libero_object \
  --args.num-trials-per-task 50 \
  --args.video-out-path results/libero_object/object_run
```

### Goal

Server:

```bash
conda activate internvla-m1-xformers
CUDA_VISIBLE_DEVICES=1 python deployment/model_server/server_policy_M1.py \
  --ckpt_path /remote-home/share/chenglong/Workplace/InternVLA-M1/playground/Checkpoints/debug_0423_libero_train/checkpoints/steps_40000_pytorch_model.pt \
  --port 10094 \
  --use_bf16
```

Client:

```bash
conda activate libero
CUDA_VISIBLE_DEVICES=0 python examples/LIBERO/eval_libero.py \
  --args.pretrained-path /remote-home/share/chenglong/Workplace/InternVLA-M1/playground/Checkpoints/debug_0423_libero_train/checkpoints/steps_40000_pytorch_model.pt \
  --args.host 127.0.0.1 \
  --args.port 10094 \
  --args.task-suite-name libero_goal \
  --args.num-trials-per-task 50 \
  --args.video-out-path results/libero_goal/goal_run_ours_2
```

### Long

Server:

```bash
conda activate internvla-m1-xformers
CUDA_VISIBLE_DEVICES=7 python deployment/model_server/server_policy_M1.py \
  --ckpt_path playground/Pretrained_models/InternVLA-M1-LIBERO-Long/checkpoints/steps_30000_pytorch_model.pt \
  --port 10097 \
  --use_bf16
```

Client:

```bash
conda activate libero
CUDA_VISIBLE_DEVICES=7 python examples/LIBERO/eval_libero.py \
  --args.pretrained-path playground/Pretrained_models/InternVLA-M1-LIBERO-Long/checkpoints/steps_30000_pytorch_model.pt \
  --args.host 127.0.0.1 \
  --args.port 10097 \
  --args.task-suite-name libero_10 \
  --args.num-trials-per-task 50 \
  --args.video-out-path results/libero_long/long_run
```
