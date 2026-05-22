---
title: "AnchorVLA-M1 LIBERO Anchor Target Audit"
created: 2026-05-21
updated: 2026-05-21
status: "active"
---

# LIBERO Anchor Target Audit

## Scope

Dataset:

```text
libero_goal_no_noops_1.0.0_lerobot
libero_spatial_no_noops_1.0.0_lerobot
libero_object_no_noops_1.0.0_lerobot
libero_10_no_noops_1.0.0_lerobot
```

Audit script:

```text
scripts/anchorvla/audit_libero_anchor_targets.py
```

Result path:

```text
results/anchorvla/target_audit/78200/summary.json
results/anchorvla/target_audit/78200/audit.log
```

## First Failed Definition

The initial event rule used:

```text
first abs(diff(state.gripper)) > 1e-6
```

This failed. Full 4-suite audit produced:

```text
event_index_min = 1
event_index_max = 1
```

for every suite. The reason is that `state.gripper` is a continuous joint value with tiny frame-to-frame motion from the start of each episode.

Decision:

```text
Do not use raw state.gripper frame-to-frame diff as the primary interaction event.
```

## Current Event Definition

Current rule:

```text
event_source 1:
  first binary change in action.gripper

event_source 2:
  thresholded state.gripper change, only when action is unavailable

event_source 0:
  no usable event; event-dependent targets are masked invalid
```

This is still an interaction proxy, not true contact.

## Current Audit Summary

`libero_goal`:

```text
episodes: 428
no_event_episodes: 76
event_source action_gripper_binary: 352
event_index range: 24..219
event relative mean: 0.527
phase_ratio: [0.487, 0.033, 0.095, 0.385]
event_valid_ratio_mean: 0.822
```

`libero_spatial`:

```text
episodes: 432
no_event_episodes: 0
event_source action_gripper_binary: 432
event_index range: 25..72
event relative mean: 0.369
phase_ratio: [0.295, 0.033, 0.106, 0.567]
event_valid_ratio_mean: 1.0
```

`libero_object`:

```text
episodes: 454
no_event_episodes: 0
event_source action_gripper_binary: 454
event_index range: 35..88
event relative mean: 0.348
phase_ratio: [0.289, 0.027, 0.088, 0.595]
event_valid_ratio_mean: 1.0
```

`libero_10`:

```text
episodes: 379
no_event_episodes: 0
event_source action_gripper_binary: 379
event_index range: 31..168
event relative mean: 0.236
phase_ratio: [0.203, 0.015, 0.049, 0.733]
event_valid_ratio_mean: 1.0
```

## Interpretation

The revised action-gripper event is usable for grasp/open/close style tasks. It fixes the severe early-frame event bug.

`libero_goal` contains a significant no-event subset: `76 / 428` episodes. These likely include non-grasp interaction tasks such as push or turn-on-stove, where gripper command does not change. For these episodes:

```text
phase / distance_to_event / approach_direction should be masked out
waypoint_delta remains usable
action loss remains usable
```

Do not invent a silent fallback event for these tasks. A motion-keypoint fallback can be added later only after a separate audit proves it corresponds to meaningful interaction.

## Training Decision

For `AnchorVLA-traj`:

```text
Use phase_valid_mask for L_phase
Use distance_valid_mask for L_distance
Use approach_valid_mask for L_approach
Use waypoint_valid_mask for L_waypoint
```

The model must not receive loss on invalid event-dependent labels.

## Next Check

Before model training, run a small dataloader inspection that prints a few returned `anchor_targets` from each suite and verifies:

```text
event_source
event_valid_mask
phase range
distance_to_event finite
approach_direction finite
waypoint_delta finite
```
