# Phase2 LIBERO 训练命令

以下命令使用 Slurm 节点内可见 GPU `0,1,2,3`，通过 `scripts/run_scripts/run_libero_train.sh` 顺序重新训练 Phase2 的 B/C 两个设置。

默认训练链路：

- `DS_CONFIG=InternVLA/config/deepseeds/zero1_bf16.yaml`
- `trainer.mixed_precision=bf16`
- `trainer.diffusion_loss_dtype=fp32`
- `PER_DEVICE_BATCH_SIZE=40`
- `GRADIENT_ACCUMULATION_STEPS=1`

默认脚本会设置 `WANDB_MODE=disabled`。需要同步到 wandb 时，先确认已登录 `wandb login`，然后在命令里显式设置 `WANDB_MODE=online`；B/C 配置已使用 `wandb_entity=yanchenglong-ajou-university` 和 `wandb_project=AnchorVLA`。




## Dry Run

先确认展开后的命令和 config 路径：

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 \
WANDB_MODE=disabled \
BASE_VLM=playground/Pretrained_models/InternVLA-M1 \
CONFIG_YAML=InternVLA/config/training/phase2/libero_goal_B_prefix_dino_xattn.yaml \
PER_DEVICE_BATCH_SIZE=16 \
GRADIENT_ACCUMULATION_STEPS=2 \
RUN_ID=phase2_B_prefix_dino_xattn_libero_goal_gpus4 \
DRY_RUN=1 \
bash scripts/run_scripts/run_libero_train.sh

CUDA_VISIBLE_DEVICES=0,1,2,3 \
WANDB_MODE=disabled \
BASE_VLM=playground/Pretrained_models/InternVLA-M1 \
CONFIG_YAML=InternVLA/config/training/phase2/libero_goal_C_adaln_dino_xattn.yaml \
PER_DEVICE_BATCH_SIZE=16 \
GRADIENT_ACCUMULATION_STEPS=2 \
RUN_ID=phase2_C_adaln_dino_xattn_libero_goal_gpus4 \
DRY_RUN=1 \
bash scripts/run_scripts/run_libero_train.sh
```

## 推荐：Slurm 正式训练

正式训练建议用 `sbatch`，B/C 分成两个独立 job 并行跑。`scripts/run_scripts/slurm_phase2_libero_4gpu.sbatch` 中已经写了默认资源和训练参数；不想传参时，直接修改脚本顶部的 `DEFAULT_*` 即可。训练主日志会同步写入各自输出目录：

```text
playground/Checkpoints/<RUN_ID>/train_<SLURM_JOB_ID>.txt
```

并行提交 B 和 C：

```bash
sbatch --export=ALL,EXPERIMENT=B,JOB_NAME=phase2-B-bz40 scripts/run_scripts/slurm_phase2_libero_4gpu.sbatch
sbatch --export=ALL,EXPERIMENT=C,JOB_NAME=phase2-C-bz40 scripts/run_scripts/slurm_phase2_libero_4gpu.sbatch
```

如果只想通过修改脚本内容提交，不想传命令行参数，修改 `DEFAULT_EXPERIMENT` 为 `B` 或 `C` 后运行：

```bash
sbatch scripts/run_scripts/slurm_phase2_libero_4gpu.sbatch
```

## 可选：前台正式训练

不经过 `sbatch` 时，可直接在已申请的计算节点上运行：

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 \
WANDB_MODE=online \
BASE_VLM=playground/Pretrained_models/InternVLA-M1 \
CONFIG_YAML=InternVLA/config/training/phase2/libero_goal_B_prefix_dino_xattn.yaml \
PER_DEVICE_BATCH_SIZE=40 \
GRADIENT_ACCUMULATION_STEPS=1 \
RUN_ID=phase2_B_prefix_dino_xattn_libero_goal_gpus4_bz40 \
bash scripts/run_scripts/run_libero_train.sh

CUDA_VISIBLE_DEVICES=0,1,2,3 \
WANDB_MODE=online \
BASE_VLM=playground/Pretrained_models/InternVLA-M1 \
CONFIG_YAML=InternVLA/config/training/phase2/libero_goal_C_adaln_dino_xattn.yaml \
PER_DEVICE_BATCH_SIZE=40 \
GRADIENT_ACCUMULATION_STEPS=1 \
RUN_ID=phase2_C_adaln_dino_xattn_libero_goal_gpus4_bz40 \
bash scripts/run_scripts/run_libero_train.sh
```

## 可选：H200 / 显存充足时优先试 ZeRO-1

如果显存足够，可以把 `DS_CONFIG` 切到 ZeRO-1：

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 \
WANDB_MODE=online \
BASE_VLM=playground/Pretrained_models/InternVLA-M1 \
DS_CONFIG=InternVLA/config/deepseeds/zero1_bf16.yaml \
CONFIG_YAML=InternVLA/config/training/phase2/libero_goal_B_prefix_dino_xattn.yaml \
PER_DEVICE_BATCH_SIZE=11 \
GRADIENT_ACCUMULATION_STEPS=2 \
RUN_ID=phase2_B_prefix_dino_xattn_libero_goal_gpus4_zero1 \
bash scripts/run_scripts/run_libero_train.sh

CUDA_VISIBLE_DEVICES=0,1,2,3 \
WANDB_MODE=online \
BASE_VLM=playground/Pretrained_models/InternVLA-M1 \
DS_CONFIG=InternVLA/config/deepseeds/zero1_bf16.yaml \
CONFIG_YAML=InternVLA/config/training/phase2/libero_goal_C_adaln_dino_xattn.yaml \
PER_DEVICE_BATCH_SIZE=16 \
GRADIENT_ACCUMULATION_STEPS=2 \
RUN_ID=phase2_C_adaln_dino_xattn_libero_goal_gpus4_zero1 \
bash scripts/run_scripts/run_libero_train.sh
```
