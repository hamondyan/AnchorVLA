---
title: "AnchorVLA-M1 LIBERO State And Anchor Target Visualization"
created: 2026-05-22
updated: 2026-05-22
status: "active"
---

# AnchorVLA-M1 LIBERO State And Anchor Target Visualization

## Summary

This check compares the LIBERO LeRobot dataset state schema with the state assembled in `examples/LIBERO/eval_libero.py`, then visualizes sampled trajectory-derived anchor targets.

Output directory:

```text
results/anchorvla/state_target_visualization/78806
```

Report:

```text
results/anchorvla/state_target_visualization/78806/state_and_anchor_target_report.json
```

## State Schema Check

Dataset metadata for `observation.state` says the state vector is:

```text
[x, y, z, axis_angle1, axis_angle2, axis_angle3, gripper, gripper]
```

with shape:

```text
[8]
```

The current LIBERO eval code constructs:

```python
state = np.concatenate(
    (
        obs["robot0_eef_pos"],
        _quat2axisangle(obs["robot0_eef_quat"]),
        obs["robot0_gripper_qpos"],
    )
)
```

This is semantically aligned with the dataset metadata:

```text
robot0_eef_pos            -> x, y, z
quat2axisangle(eef_quat)  -> axis_angle1, axis_angle2, axis_angle3
robot0_gripper_qpos       -> gripper, gripper
```

Important naming convention: `Libero4in1DataConfig.state_keys` names dims 3-5 as `roll/pitch/yaw` and dim 6 as `pad`, while the LeRobot `info.json` names them axis-angle rotation and the first gripper qpos. There is no state transform that converts axis-angle to Euler roll/pitch/yaw; these keys are aliases used to index a unified state layout. Treat `info.json` names as semantic truth and `modality.json` / data config keys as indexing aliases.

`state.pad` is not skipped. It indexes `observation.state[6]`, which is the first gripper qpos dimension. `state.gripper` indexes `observation.state[7]`, the second gripper qpos dimension. The name avoids duplicate `gripper` subkeys in `modality.json`; it is not padding in the training sample.

The live LIBERO environment check was not executed in this run because the current `internvla-m1` environment used by this script does not import `libero`. The source-level eval construction and dataset metadata are aligned; if we need an executable env check, run the same script in the environment used for LIBERO evaluation with `SKIP_ENV_CHECK=0`.

## Anchor Target Contents

For each step, `anchor_targets` contains:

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
- `event_source`: `0` no event, `1` action gripper binary change, `2` state gripper threshold.
- `phase`: four bins from current step offset to `event_index`: far pre-event, near pre-event, event/post-event window, late post-event.
- `distance_to_event`: Euclidean distance from current EEF xyz to EEF xyz at `event_index`.
- `approach_direction`: unit vector from current EEF xyz to event EEF xyz; invalid at zero distance.
- `waypoint_delta`: EEF xyz delta to `t + waypoint_horizon`, currently horizon 4.
- masks: explicit availability masks. No-event episodes mask event-dependent losses instead of fabricating labels.

## Visualized Episodes

Each PNG shows:

1. EEF xyz
2. axis-angle rotation
3. two state gripper qpos dimensions plus action gripper
4. distance-to-event and waypoint-delta norm
5. phase and approach-direction norm

The black dashed vertical line is `event_index`; colored background bands are phase regions.

Generated examples:

```text
results/anchorvla/state_target_visualization/78806/libero_goal_no_noops_1.0.0_lerobot__episode_000000.png
results/anchorvla/state_target_visualization/78806/libero_goal_no_noops_1.0.0_lerobot__episode_000001.png
results/anchorvla/state_target_visualization/78806/libero_spatial_no_noops_1.0.0_lerobot__episode_000000.png
results/anchorvla/state_target_visualization/78806/libero_spatial_no_noops_1.0.0_lerobot__episode_000001.png
results/anchorvla/state_target_visualization/78806/libero_object_no_noops_1.0.0_lerobot__episode_000000.png
results/anchorvla/state_target_visualization/78806/libero_object_no_noops_1.0.0_lerobot__episode_000001.png
results/anchorvla/state_target_visualization/78806/libero_10_no_noops_1.0.0_lerobot__episode_000000.png
results/anchorvla/state_target_visualization/78806/libero_10_no_noops_1.0.0_lerobot__episode_000001.png
```

Sample summary:

```text
libero_goal episode_000000: length 112, event 48, source 1, phase_hist [40, 4, 13, 55]
libero_goal episode_000001: length 155, event 80, source 1, phase_hist [72, 4, 13, 66]
libero_spatial episode_000000: length 110, event 47, source 1, phase_hist [39, 4, 13, 54]
libero_spatial episode_000001: length 138, event 46, source 1, phase_hist [38, 4, 13, 83]
libero_object episode_000000: length 143, event 52, source 1, phase_hist [44, 4, 13, 82]
libero_object episode_000001: length 148, event 51, source 1, phase_hist [43, 4, 13, 88]
libero_10 episode_000000: length 214, event 40, source 1, phase_hist [32, 4, 13, 165]
libero_10 episode_000001: length 284, event 45, source 1, phase_hist [37, 4, 13, 230]
```

## Notes

- The first successful run was job `78806` on `server02`.
- Earlier attempts on `server64` stalled before script progress. Setting `MPLCONFIGDIR` inside the job output directory avoided matplotlib font-cache issues.
- The visualization script is `scripts/anchorvla/check_libero_state_and_visualize_targets.py`.
