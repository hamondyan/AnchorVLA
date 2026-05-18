#!/bin/bash

your_ckpt=/public/home/chenglongyan/workspace/AnchorVLA/playground/Pretrained_models/LIBERO/InternVLA-M1-LIBERO-Spatial/checkpoints/steps_30000_pytorch_model.pt
base_port=10093

python deployment/model_server/server_policy_M1.py \
    --ckpt_path ${your_ckpt} \
    --port ${base_port} \
    --use_bf16
