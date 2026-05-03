#!/bin/bash

set -euo pipefail

echo "$(which python)"

DEFAULT_CKPT_PATH=/remote-home/share/chenglong/Workplace/InternVLA-M1/playground/Pretrained_models/InternVLA-M1-Pretrain-RT-1-Bridge/checkpoints/steps_50000_pytorch_model.pt
CKPT_PATH=${1:-${CKPT_PATH:-"${DEFAULT_CKPT_PATH}"}}
PORT=${PORT:-10093}
GPU_ID=${GPU_ID:-${CUDA_VISIBLE_DEVICES:-0}}
GPU_ID=${GPU_ID%%,*}

echo "CKPT_PATH: ${CKPT_PATH}"
echo "GPU_ID: ${GPU_ID}"
echo "PORT: ${PORT}"

CUDA_VISIBLE_DEVICES="${GPU_ID}" python deployment/model_server/server_policy_M1.py \
  --ckpt_path "${CKPT_PATH}" \
  --port "${PORT}" \
  --use_bf16
