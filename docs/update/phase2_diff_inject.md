# Phase2 DiT-DINO 条件注入实验总结

状态：已完成，历史记录。

本文是 Phase2 的唯一说明文件，合并保留设计定义、训练与评测范围、LIBERO-goal 结果和复现入口。原始训练配置、脚本和结果产物仍保留在仓库中，用于历史复现；后续项目工作不再围绕 Phase2 实验继续展开。

## 设计定义

Phase2 的目标是在原始 InternVLA-M1 action head 基础上，比较两种 DiT 条件注入方式。两种方案都把语义条件和 DINO 空间视觉条件拆开：

```text
Qwen hidden states -> QFormer -> 语义条件
DINO patch tokens  -> DiT cross-attention context
DiT action expert  -> diffusion action prediction
```

原始 baseline 路径保持不变：

```text
Qwen hidden states + DINO tokens -> QFormer -> prefix condition tokens -> DiT
```

Phase2 B：

```text
Qwen hidden states -> QFormer -> prefix condition tokens
DINO tokens        -> DiT cross-attention context
action tokens + prefix condition tokens -> DiT
```

对应配置语义：

```yaml
framework:
  action_model:
    condition_injection: prefix
    use_dino_cross_attn: true
```

Phase2 C：

```text
Qwen hidden states -> QFormer -> mean pool -> adaLN condition
DINO tokens        -> DiT cross-attention context
action tokens      -> DiT
```

对应配置语义：

```yaml
framework:
  action_model:
    condition_injection: adaln
    use_dino_cross_attn: true
```

B 和 C 的共同点：

- QFormer 只接收 Qwen/VLM hidden states，不再接收 DINO tokens。
- DINO tokens 通过 `dino_to_dit_proj` 投到 DiT token size。
- DiT block 保留 self-attention，并额外插入可配置的 DINO cross-attention。
- 默认只让 action tokens 查询 DINO context。
- CFG 使用同步的 null QFormer 条件和 null DINO 条件。

B 和 C 的主要差异：

- B 保留 QFormer 多 token 结构，并把这些 token 作为 DiT prefix。
- C 将 QFormer tokens mean-pool 为全局条件，通过 adaLN 调制 DiT。
- B 的 DiT token 序列包含 prefix condition tokens 和 action tokens。
- C 的 DiT token 序列只包含 action tokens。

## 训练与评测范围

训练配置：

```text
InternVLA/config/training/phase2/libero_goal_B_prefix_dino_xattn.yaml
InternVLA/config/training/phase2/libero_goal_C_adaln_dino_xattn.yaml
```

训练 checkpoint：

```text
playground/Checkpoints/phase2_B_prefix_dino_xattn_libero_goal_gpus4_bz40
playground/Checkpoints/phase2_C_adaln_dino_xattn_libero_goal_gpus4_bz40
```

训练入口：

```text
scripts/run_scripts/run_libero_train.sh
scripts/run_scripts/slurm_phase2_libero_4gpu.sbatch
```

训练时使用的主要设置：

```text
BASE_VLM=playground/Pretrained_models/InternVLA-M1
DS_CONFIG=InternVLA/config/deepseeds/zero1_bf16.yaml
trainer.mixed_precision=bf16
trainer.diffusion_loss_dtype=fp32
PER_DEVICE_BATCH_SIZE=40
GRADIENT_ACCUMULATION_STEPS=1
CUDA_VISIBLE_DEVICES=0,1,2,3
```

历史复现命令：

```bash
sbatch --export=ALL,EXPERIMENT=B,JOB_NAME=phase2-B-bz40 scripts/run_scripts/slurm_phase2_libero_4gpu.sbatch
sbatch --export=ALL,EXPERIMENT=C,JOB_NAME=phase2-C-bz40 scripts/run_scripts/slurm_phase2_libero_4gpu.sbatch
```

评测范围：

```text
suite: libero_goal
checkpoints: steps_30000 到 steps_100000
trials: 10 tasks * 50 trials = 500 episodes / checkpoint
完整性规则: total_episodes == 500 才作为完整结果
```

原始结果汇总仍保留在：

```text
results/libero_goal/phase2_libero_goal_eval_combined_summary_30000_100000_20260522/summary.json
results/libero_goal/phase2_libero_goal_eval_combined_summary_30000_100000_20260522/summary.csv
```

## LIBERO-goal 结果

整体汇总：

| Experiment | Mean Success Rate | Best Step(s) | Best Rate |
| --- | ---: | --- | ---: |
| B | 95.38% | 30000, 70000 | 96.80% |
| C | 95.43% | 80000, 100000 | 96.20% |
| All | 95.40% | - | - |

逐 checkpoint 结果：

| Experiment | Step | Successes | Episodes | Success Rate | Status |
| --- | ---: | ---: | ---: | ---: | --- |
| B | 30000 | 484 | 500 | 96.80% | ok |
| B | 40000 | 470 | 500 | 94.00% | ok |
| B | 50000 | 482 | 500 | 96.40% | ok |
| B | 60000 | 473 | 500 | 94.60% | ok |
| B | 70000 | 484 | 500 | 96.80% | ok |
| B | 80000 | 478 | 500 | 95.60% | ok |
| B | 90000 | 472 | 500 | 94.40% | ok |
| B | 100000 | 472 | 500 | 94.40% | ok |
| C | 30000 | 478 | 500 | 95.60% | ok |
| C | 40000 | 475 | 500 | 95.00% | ok |
| C | 50000 | 478 | 500 | 95.60% | ok |
| C | 60000 | 469 | 500 | 93.80% | ok |
| C | 70000 | 478 | 500 | 95.60% | ok |
| C | 80000 | 481 | 500 | 96.20% | ok |
| C | 90000 | 477 | 500 | 95.40% | ok |
| C | 100000 | 481 | 500 | 96.20% | ok |

同 step 对比：

| Step | B Rate | C Rate | C - B |
| ---: | ---: | ---: | ---: |
| 30000 | 96.80% | 95.60% | -1.20% |
| 40000 | 94.00% | 95.00% | +1.00% |
| 50000 | 96.40% | 95.60% | -0.80% |
| 60000 | 94.60% | 93.80% | -0.80% |
| 70000 | 96.80% | 95.60% | -1.20% |
| 80000 | 95.60% | 96.20% | +0.60% |
| 90000 | 94.40% | 95.40% | +1.00% |
| 100000 | 94.40% | 96.20% | +1.80% |

原始官方 InternVLA-M1 LIBERO-goal checkpoint 在本地运行记录中的成功率为 95.6%。该数值用于标记实验背景，不作为本文进一步推导结论。

## 状态说明

Phase2 实验已经结束。LIBERO-goal 本身成功率较高，B/C 与官方 InternVLA-M1 checkpoint 的结果接近；当前结果不足以支撑继续投入 Phase2 实验。

后续约定：

- 不再把 Phase2 作为新的实验主线。
- 不再新增 Phase2 专项文档或操作记录。
- 现有 `condition_injection`、`use_dino_cross_attn`、AdaLN 和 DINO cross-attention 代码保留，作为 action head 的可复用架构能力。
- `InternVLA/config/training/phase2/` 和 `scripts/run_scripts/*phase2*` 保留为历史复现入口。
- 原始结果产物保留在 `results/libero_goal/`，但不作为说明文件入口。
