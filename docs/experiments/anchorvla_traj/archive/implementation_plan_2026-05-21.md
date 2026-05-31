---
title: "AnchorVLA-M1 Implementation Plan"
created: 2026-05-21
updated: 2026-05-21
status: "archived"
archived: 2026-05-28
archive_reason: "Superseded by docs/AnchorVLA-M1/README.md, implementation.md, anchor_targets.md, bridge_v2.md, and docs/operations/anchorvla_history.md."
---

# AnchorVLA-M1 Implementation Plan

## Current Decision

当前采用 **方案 1.5**：

1. 先不接 RoboInter 做大规模预训练。
2. 先用 LIBERO 的 `goal / spatial / object / long(libero_10)` 四套小训练集，把 trajectory-derived anchor supervision 和 Anchor Bridge 跑通。
3. VLM planner 初期使用 `playground/Pretrained_models/InternVLA-M1`，默认冻结或极低学习率，不把 VLM 作为第一阶段主要训练对象。
4. 第一阶段只训练 Anchor Bridge、action conditioning path 和 action expert。
5. 等 `AnchorVLA-traj` 站住后，再加入 VGGT / VGGT-Omega 局部几何 token 或 feature 蒸馏。
6. RoboInter 放到第三阶段，用于更大规模 contact / grounding / affordance 预训练，而不是第一轮 debug 资源。

核心原因：当前最大不确定性不是数据量，而是 **anchor target 定义是否正确、Anchor Bridge 是否学到 action-facing contact-stage interface、action expert 是否真的使用 anchor tokens**。如果一开始接 RoboInter，会同时引入新数据格式、新 action space、新标注质量和新训练配比，失败后很难定位。

## Naming

建议实验命名：

```text
AnchorVLA-traj
AnchorVLA-traj+VGGT
AnchorVLA-RoboInter-pretrain
AnchorVLA-full
```

其中 `AnchorVLA-traj` 是最小必须站住的版本。

## Stage 0: Dataset And Target Audit

目标：确认 LIBERO LeRobot 数据中可以稳定抽取哪些 trajectory-derived anchor targets。

当前代码事实：

- LIBERO data config 已定义 eef state/action keys：`state.x/y/z/roll/pitch/yaw/gripper` 和 `action.x/y/z/roll/pitch/yaw/gripper`。
- 当前 dataloader 返回给 M1 的样本主要是 `image / lang / action`。
- 下一步需要让 VLA dataloader 可选返回 `state` 和 `anchor_targets`。

第一轮不要把这些 proxy 叫 true contact。没有真实 contact sensor、object pose、collision state 或 force/tactile 时，应称为：

```text
interaction event
gripper-event waypoint proxy
trajectory-derived contact-stage target
```

## Stage 1: LIBERO Trajectory Label Extractor

从 LIBERO trajectory 中抽取：

```text
anchor_targets = {
  phase,
  distance_to_event,
  approach_direction,
  waypoint_delta,
  event_index,
  valid_mask
}
```

推荐定义：

- `event_index`: 当前 episode 中最近的未来 gripper state change 或关键 interaction frame。
- `phase`: 按当前 step 到 `event_index` 的相对位置分段，例如 pre-contact / near-contact / post-contact / release。
- `distance_to_event`: 当前 eef position 到 event frame eef position 的距离。优先使用 eef-relative 距离。
- `approach_direction`: 从当前 eef position 指向 event frame eef position 的单位向量；距离过小时通过 `valid_mask` 屏蔽。
- `waypoint_delta`: 短期 future waypoint 相对当前 eef 的 delta，例如未来 4 或 8 步的 eef delta。
- `valid_mask`: 明确哪些监督可用；不要用 silent fallback。

需要先做数据自检：

```text
per-suite trajectory count
phase distribution
event_index distribution
distance histogram
approach_direction norm check
waypoint_delta range
invalid target ratio
```

如果某个 target 的 invalid ratio 高，直接暴露问题，不做启发式补丁。

## Stage 2: AnchorVLA-traj

训练目标：验证 trajectory-derived supervision 是否足够把 bridge 训练成 action-facing contact-stage interface。

训练输入：

```text
image / instruction / robot state
InternVLA-M1 VLM hidden states
DINO visual tokens if already in current M1 path
anchor_targets
action chunk
```

训练模块：

```text
freeze or near-freeze VLM planner
train Contact Anchor Bridge
train action conditioning path
train DiT action expert
```

基础 loss：

```text
L = L_action
  + lambda_phase * L_phase
  + lambda_dist  * L_distance
  + lambda_app   * L_approach
  + lambda_wp    * L_waypoint
```

第一阶段不加 VGGT，不加 RoboInter，不强 claim 精确 contact point。

通过标准：

1. `AnchorVLA-traj` 至少不低于相同训练设置下的 InternVLA-M1 baseline。
2. anchor auxiliary losses 正常下降。
3. phase / distance / approach / waypoint 的可视化结果与轨迹一致。
4. 去掉 anchor tokens 或打乱 anchor targets 会造成明确退化。

## Stage 3: Add VGGT / VGGT-Omega Distillation

在 `AnchorVLA-traj` 稳定后加入训练期 frozen VGGT teacher。

目标：让 VGGT 只提供局部几何蒸馏，不承担 anchor 定义责任。

推荐路径：

```text
candidate ROI / soft ROI
  -> frozen VGGT / VGGT-Omega
  -> pooled local geometry feature
  -> supervise projected anchor token or geometry head
```

新增 loss：

```text
L_vggt = 1 - cos(P_s z_k, T_vggt)
```

总 loss：

```text
L = L_action
  + lambda_phase * L_phase
  + lambda_dist  * L_distance
  + lambda_app   * L_approach
  + lambda_wp    * L_waypoint
  + lambda_3d    * L_vggt
```

关键消融：

```text
AnchorVLA-traj
AnchorVLA-traj+VGGT
VGGT distillation only
remove explicit contact heads
latent-only anchors
shuffle / detach anchor targets
```

## Stage 4: RoboInter Pretraining

RoboInter 适合放在 target schema 稳定之后接入。它的价值是提供更大规模机器人 grounding / affordance / contact-style supervision，例如 contact frame、contact points、trace、gripper box、affordance box 和 state affordance。

接入前提：

1. LIBERO `anchor_targets` schema 已稳定。
2. `AnchorVLA-traj` 和 `AnchorVLA-traj+VGGT` 已有可解释的正负结果。
3. 明确 RoboInter 字段到 AnchorVLA target schema 的映射。
4. 明确是否需要新的 robot_type config、mixture、normalization statistics 和 action/state adapter。

RoboInter 不是第一阶段 debug 手段，而是后续泛化性预训练资源。

Source: https://github.com/InternRobotics/RoboInter

## Training Data Plan

第一轮训练 mixture：

```text
libero_anchor_4suite =
  libero_goal_no_noops_1.0.0_lerobot
  libero_spatial_no_noops_1.0.0_lerobot
  libero_object_no_noops_1.0.0_lerobot
  libero_10_no_noops_1.0.0_lerobot
```

暂不混入 `libero_90`。先保持闭环小、变量少。

训练和数据处理需要遵守 slurm 约定：不要在管理节点执行会产生 IO 压力的任务；数据扫描、label cache 构建、训练和评测都应申请计算节点。

## Evaluation Plan

原版 LIBERO 只做 sanity check，因为现有方法分数普遍很高。

主要评测：

1. **LIBERO-plus**：用于测试 robustness / OOD。重点看 object layout、camera、robot init、language、lighting、texture、sensor noise 等扰动。
2. **LIBERO-Pro**：作为第二层泛化评测，重点看 object、position、semantic、task、environment 变化。

LIBERO-Pro 是后续必须接入的测试流。第一目标不是把 LIBERO-Pro 混入训练，而是让用 `libero_goal + libero_spatial + libero_object + libero_10` 四个小型 suite 训练出的 checkpoint，可以直接在 LIBERO-Pro 上评测泛化能力。

LIBERO-Pro 接入要求：

```text
train: libero_anchor_4suite only
eval: LIBERO-Pro
policy server: reuse deployment/model_server/server_policy_M1.py where possible
state: eval client must pass the same robot state schema expected by AnchorVLA-traj
stats: action unnormalization stats must match the training checkpoint
```

LIBERO-Pro adapter / client / result summarizer 可以作为独立并行工作流开发，不应阻塞 Anchor Bridge 结构设计。

Source:

- https://huggingface.co/docs/lerobot/main/libero_plus
- https://github.com/Zxy-MLlab/LIBERO-PRO

## Parallel Development

后续设计模型结构或接入 LIBERO-Pro 时，可以让其他 agent 在新的 worktree 中并行开发。约束：

```text
main workspace: 保持当前 AnchorVLA-traj 主线实现和文档
parallel worktree A: Anchor Bridge / injection variant implementation
parallel worktree B: LIBERO-Pro evaluation adapter
```

并行 worktree 应保持写入范围清晰，避免多个 agent 同时改同一批文件。训练、评测、数据扫描仍必须走 slurm 计算节点，不在管理节点执行重 IO 任务。

## Immediate Engineering Tasks

优先级从高到低：

1. 新增 LIBERO anchor target extractor，先离线或 dataloader 内可选生成。
2. 扩展 VLA dataloader sample，让它可选返回 `state` 和 `anchor_targets`。
3. 增加 `libero_anchor_4suite` mixture。
4. 新增 Anchor Bridge 模块和 auxiliary heads。
5. 修改 M1 forward，让 action expert 消费 `global_task_token + contact_anchor_tokens`。
6. 增加 `AnchorVLA-traj` YAML 和 smoke 配置。
7. 跑 label audit，不通过则先修 target 定义，不进入训练。
8. 跑 minimal smoke：batch=1、max_steps=1，确认 forward / loss / backward。
9. 跑小规模 overfit：单 task / 少量 episode，确认 auxiliary targets 可学。
10. 将简单 Anchor Bridge 升级为 contact-query bridge，目标参数量约为 action expert 的 40%。实现时必须打印/记录 action expert 和 Anchor Bridge 参数量比例。
11. 实现三种注入变体：Anchor-Replace、Anchor-AdaLN、Anchor-CrossAttn。设计记录见 `anchor_injection_variants.md`。
12. 新增 A/B/C 三个 no-freeze YAML，保持同一训练数据、训练预算和 anchor target schema。
13. 重新跑 no-freeze smoke / overfit / 4-suite probe。
14. 接入 LIBERO-Pro eval adapter，使 4-suite 训练出的 checkpoint 可直接评测。
15. 再进入 4-suite 训练和 LIBERO-plus / LIBERO-Pro 评测。

Deferred multi-embodiment work:

```text
canonical state/action padding + masks
per-robot state/action adapters
masked diffusion loss
robot-specific output slicing
```

This is recorded in `docs/AnchorVLA-M1/future_canonical_padding.md` and should stay out of the first LIBERO-only AnchorVLA-traj debug loop.

## Update Rule

后续 AnchorVLA-M1 的计划变更、实验结论、target schema 变更和关键失败原因，都维护在 `docs/AnchorVLA-M1/` 下。原始 idea 保持在 `anchorvla-m1.md`，实施细节和路线更新优先写到本文件或新增同目录文档。

## Progress Log

- 2026-05-21 | Added `InternVLA/dataloader/gr00t_lerobot/anchor_targets.py` as the standalone trajectory-derived target extractor.
- 2026-05-21 | Added `libero_anchor_4suite` to the LeRobot mixture registry.
- 2026-05-21 | Added `scripts/anchorvla/audit_libero_anchor_targets.py` for raw parquet auditing on LIBERO trajectories.
- 2026-05-21 | Added optional dataloader fields `state` and `anchor_targets`, gated by `datasets.vla_data.return_state` and `datasets.vla_data.return_anchor_targets`; default training behavior remains unchanged.
- 2026-05-21 | Added `scripts/anchorvla/benchmark_lerobot_dataloader.py` for compute-node throughput comparison with and without anchor target extraction.
- 2026-05-21 | Added `scripts/anchorvla/slurm_benchmark_lerobot_dataloader.sbatch` to run baseline vs anchor-target dataloader throughput on a compute node.
- 2026-05-21 | Dataloader benchmark on `server44`, `libero_anchor_4suite`, batch size 11, 8 workers, 100 timed batches: warm-cache baseline `231.0 samples/s`, `return_state + return_anchor_targets` `222.8 samples/s`, about `3.6%` overhead.
- 2026-05-21 | Completed LIBERO 4-suite target audit; details in `docs/AnchorVLA-M1/target_audit_2026-05-21.md`. Event detection now uses action-gripper binary changes; event-dependent losses must honor valid masks.
- 2026-05-21 | Completed dataloader sample inspection; actual sample path returns expected `state` and `anchor_targets` fields, including correct no-event masks for a `libero_goal` no-event episode.
- 2026-05-21 | Added the first optional Contact Anchor Bridge module and auxiliary masked losses. It preserves DiT condition token shape and is disabled unless `framework.contact_anchor_bridge.enabled` is true.
- 2026-05-21 | Added `InternVLA/config/training/anchorvla_traj_libero_4suite.yaml` as the first formal AnchorVLA-traj config, plus smoke coverage through `scripts/anchorvla/slurm_smoke_anchorvla_traj.sbatch`.
- 2026-05-21 | AnchorVLA-traj 1-step smoke job `78278` on `server34` passed end to end; key metrics and caveats are recorded in `implementation_notes.md`.
- 2026-05-22 | Recorded future canonical state/action padding plan in `docs/AnchorVLA-M1/future_canonical_padding.md`. This is deferred until LIBERO-only AnchorVLA-traj is stable.
- 2026-05-22 | AnchorVLA-traj 50-step random-sample probe job `78823` on `server21` completed and saved a final model. This checks loop stability but does not satisfy the overfit requirement because the dataloader sampled different examples.
- 2026-05-22 | Added a fixed-sample debug dataloader option and `scripts/anchorvla/slurm_overfit_anchorvla_traj_single_sample.sh` for the next planned check: one-sample AnchorVLA-traj overfit.
- 2026-05-22 | AnchorVLA-traj single-sample overfit job `78828` on `server31` passed. Fixed sample was `libero_goal` `trajectory_id=0, base_index=0`; `anchor_loss` dropped from `0.1176` at step 10 to `2.16e-4` at step 300, and `action_dit_loss` dropped from `1.1105` to `0.1448`.
- 2026-05-22 | AnchorVLA-traj 4-suite random-sampling probe job `78841` passed for `libero_anchor_4suite` over 200 steps. This clears the way to start a real 4-suite training run.
- 2026-05-22 | Decided not to keep a frozen AnchorVLA-traj formal config. Current `anchorvla_traj_libero_4suite.yaml` uses `freeze_modules: ''`. Earlier smoke/probe jobs remain useful code-path checks but were run under the old frozen setting.
- 2026-05-22 | Agreed next architecture direction: stronger contact-query Anchor Bridge plus three injection variants: Anchor-Replace, Anchor-AdaLN, Anchor-CrossAttn. Details in `docs/AnchorVLA-M1/anchor_injection_variants.md`.
- 2026-05-22 | Added LIBERO-Pro as a required post-training evaluation target for checkpoints trained on `libero_anchor_4suite`; it should be an eval-only adapter first, not added to training data.
- 2026-05-22 | User explicitly allowed future parallel agents to use new worktrees for model-structure work and LIBERO-Pro eval adapter development, with disjoint write scopes.
- 2026-05-22 | Set the main Anchor Bridge capacity target to roughly 40% of the DiT action expert parameter count. Actual ratio must be measured from model parameter counts before formal training.
