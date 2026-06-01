---
title: "AnchorVLA-M1 Anchor Targets"
created: 2026-05-21
updated: 2026-06-01
status: "completed"
replaces:
  - target_audit_2026-05-21.md
  - state_target_visualization_2026-05-22.md
---

# Anchor Targets

This is the completed AnchorVLA-traj fact source for trajectory-derived
supervision on LIBERO. Treat this target schema as a reusable historical
mechanism, not as the default target design for the next phase.

## Implementation

Target extraction lives in:

```text
InternVLA/dataloader/gr00t_lerobot/anchor_targets.py
```

The dataloader returns targets only when the training YAML opts in:

```yaml
datasets:
  vla_data:
    return_state: true
    return_anchor_targets: true
```

Historical audit and visualization scripts were pruned during repository
slimming. The verified conclusions are retained below; if new diagnostics are
needed, recreate a focused script for the current question and run it on a
compute node, not on `mgmtserver02`.

## State Schema

LIBERO LeRobot `observation.state` metadata is:

```text
[x, y, z, axis_angle1, axis_angle2, axis_angle3, gripper, gripper]
```

The LIBERO eval adapter constructs the same semantic order:

```python
state = np.concatenate(
    (
        obs["robot0_eef_pos"],
        _quat2axisangle(obs["robot0_eef_quat"]),
        obs["robot0_gripper_qpos"],
    )
)
```

`Libero4in1DataConfig.state_keys` names dims 3-5 as `roll/pitch/yaw` and dim 6 as `pad`, but these are indexing aliases. There is no axis-angle-to-Euler conversion in the dataloader path. `state.pad` indexes the first gripper qpos dimension; it is not padding and is not skipped by training.

## Target Fields

For each sampled step, `anchor_targets` contains:

```text
phase
event_index
event_source
distance_to_event
approach_direction
waypoint_delta
valid_mask
event_valid_mask
phase_valid_mask
distance_valid_mask
approach_valid_mask
waypoint_valid_mask
```

Definitions:

- `event_index`: first future binary change in `action.gripper`; fallback to thresholded `state.gripper` only when action gripper is unavailable.
- `event_source`: `0` no event, `1` action gripper binary change, `2` state gripper threshold fallback.
- `phase`: four bins from current step offset to `event_index`: far pre-event, near pre-event, event/post-event window, late post-event.
- `distance_to_event`: Euclidean distance from current EEF xyz to EEF xyz at `event_index`.
- `approach_direction`: unit vector from current EEF xyz to event EEF xyz; invalid at zero distance.
- `waypoint_delta`: EEF xyz delta to `t + waypoint_horizon`; current first-stage horizon is 4.
- masks: explicit availability masks. No-event episodes mask event-dependent losses instead of fabricating labels.

## Audit Result

The first event definition used raw `state.gripper` frame-to-frame change:

```text
first abs(diff(state.gripper)) > 1e-6
```

That failed: all four suites produced `event_index_min = 1` and `event_index_max = 1`, because the continuous gripper joint value drifts from the first frames. Do not use raw `state.gripper` diff as the primary interaction event.

Current event definition:

```text
event_source 1:
  first binary change in action.gripper

event_source 2:
  thresholded state.gripper change, only when action is unavailable

event_source 0:
  no usable event; event-dependent targets are masked invalid
```

This remains an interaction proxy, not true contact.

4-suite audit summary:

| Suite | Episodes | No-event episodes | Event source |
| --- | ---: | ---: | --- |
| `libero_goal` | 428 | 76 | 352 action-gripper events |
| `libero_spatial` | 432 | 0 | 432 action-gripper events |
| `libero_object` | 454 | 0 | 454 action-gripper events |
| `libero_10` | 379 | 0 | 379 action-gripper events |

`libero_goal` has a meaningful no-event subset under this proxy. For those episodes, mask `phase`, `distance_to_event`, and `approach_direction`; keep `waypoint_delta` and action loss usable. Do not add a silent fallback event without a separate audit proving it corresponds to meaningful interaction.

## Training Rule

AnchorVLA-traj losses must use field-specific masks:

```text
phase_valid_mask     -> L_phase
distance_valid_mask  -> L_distance
approach_valid_mask  -> L_approach
waypoint_valid_mask  -> L_waypoint
```

Invalid event-dependent labels must contribute zero loss.

## Historical Outputs

Raw audit and visualization outputs were pruned from `results/` during the
repository slimming pass. The reusable conclusions are retained in this file,
`docs/operations/anchorvla_history.md`, and `docs/results/phase2_anchorvla_summary.md`.
