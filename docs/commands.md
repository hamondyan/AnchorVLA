# Phase2 LIBERO 训练命令

以下命令使用物理 GPU `3,4,5,6`，通过 `scripts/run_scripts/run_libero_train.sh` 顺序重新训练 Phase2 的 B/C 两个设置。

默认精度链路：

- `DS_CONFIG=InternVLA/config/deepseeds/zero2_bf16.yaml`
- `trainer.mixed_precision=bf16`
- `trainer.diffusion_loss_dtype=fp32`




## Dry Run

先确认展开后的命令和 config 路径：

```bash
CUDA_VISIBLE_DEVICES=4,5,6,7 \
BASE_VLM=/remote-home/share/chenglong/Workplace/InternVLA-M1/playground/Pretrained_models/InternVLA-M1 \
CONFIG_YAML=InternVLA/config/training/phase2/libero_goal_B_prefix_dino_xattn.yaml \
PER_DEVICE_BATCH_SIZE=16 \
GRADIENT_ACCUMULATION_STEPS=2 \
RUN_ID=phase2_B_prefix_dino_xattn_libero_goal_gpus3456 \
DRY_RUN=1 \
bash scripts/run_scripts/run_libero_train.sh

CUDA_VISIBLE_DEVICES=4,5,6,7 \
BASE_VLM=/remote-home/share/chenglong/Workplace/InternVLA-M1/playground/Pretrained_models/InternVLA-M1 \
CONFIG_YAML=InternVLA/config/training/phase2/libero_goal_C_adaln_dino_xattn.yaml \
PER_DEVICE_BATCH_SIZE=16 \
GRADIENT_ACCUMULATION_STEPS=2 \
RUN_ID=phase2_C_adaln_dino_xattn_libero_goal_gpus3456 \
DRY_RUN=1 \
bash scripts/run_scripts/run_libero_train.sh
```

## 正式训练

顺序运行 B 和 C：

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
BASE_VLM=/remote-home/share/chenglong/Workplace/InternVLA-M1/playground/Pretrained_models/InternVLA-M1 \
CONFIG_YAML=InternVLA/config/training/phase2/libero_goal_B_prefix_dino_xattn.yaml \
PER_DEVICE_BATCH_SIZE=16 \
GRADIENT_ACCUMULATION_STEPS=1 \
RUN_ID=phase2_B_prefix_dino_xattn_libero_goal_gpus3456 \
bash scripts/run_scripts/run_libero_train.sh

CUDA_VISIBLE_DEVICES=4,5,6,7 \
BASE_VLM=/remote-home/share/chenglong/Workplace/InternVLA-M1/playground/Pretrained_models/InternVLA-M1 \
CONFIG_YAML=InternVLA/config/training/phase2/libero_goal_C_adaln_dino_xattn.yaml \
PER_DEVICE_BATCH_SIZE=16 \
GRADIENT_ACCUMULATION_STEPS=2 \
RUN_ID=phase2_C_adaln_dino_xattn_libero_goal_gpus3456 \
bash scripts/run_scripts/run_libero_train.sh
```

## 可选：H200 / 显存充足时优先试 ZeRO-1

如果显存足够，可以把 `DS_CONFIG` 切到 ZeRO-1：

```bash
CUDA_VISIBLE_DEVICES=3,4,5,6 \
BASE_VLM=/remote-home/share/chenglong/Workplace/InternVLA-M1/playground/Pretrained_models/InternVLA-M1 \
DS_CONFIG=InternVLA/config/deepseeds/zero1_bf16.yaml \
CONFIG_YAML=InternVLA/config/training/phase2/libero_goal_B_prefix_dino_xattn.yaml \
PER_DEVICE_BATCH_SIZE=11 \
GRADIENT_ACCUMULATION_STEPS=2 \
RUN_ID=phase2_B_prefix_dino_xattn_libero_goal_gpus3456_zero1 \
bash scripts/run_scripts/run_libero_train.sh

CUDA_VISIBLE_DEVICES=3,4,5,6 \
BASE_VLM=/remote-home/share/chenglong/Workplace/InternVLA-M1/playground/Pretrained_models/InternVLA-M1 \
DS_CONFIG=InternVLA/config/deepseeds/zero1_bf16.yaml \
CONFIG_YAML=InternVLA/config/training/phase2/libero_goal_C_adaln_dino_xattn.yaml \
PER_DEVICE_BATCH_SIZE=16 \
GRADIENT_ACCUMULATION_STEPS=2 \
RUN_ID=phase2_C_adaln_dino_xattn_libero_goal_gpus3456_zero1 \
bash scripts/run_scripts/run_libero_train.sh
```
