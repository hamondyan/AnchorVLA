# AnchorVLA-Traj Archive

Status: completed historical experiment.

This file is the compact retained record for AnchorVLA-traj after pruning raw
rollouts, old implementation plans, per-job logs, and intermediate design
files.

## Scope

AnchorVLA-traj tested whether trajectory-derived interaction targets can improve
InternVLA-M1 through a Contact Anchor Bridge.

Implemented path:

```text
LIBERO 4-suite trajectory data
  -> trajectory-derived anchor targets
  -> Contact Anchor Bridge V2
  -> DiT action expert
```

Core code paths retained in the repo:

```text
InternVLA/dataloader/gr00t_lerobot/anchor_targets.py
InternVLA/dataloader/lerobot_datasets.py
InternVLA/model/modules/projector/ContactAnchorBridge.py
InternVLA/model/framework/M1.py
InternVLA/model/modules/action_model/DiTActionHeader.py
InternVLA/model/modules/action_model/DiT_modules/models.py
InternVLA/model/modules/dino_model/dino.py
```

Historical configs:

```text
InternVLA/config/training/anchorvla_traj_libero_4suite.yaml
InternVLA/config/training/anchorvla_traj_libero_4suite_replace.yaml
InternVLA/config/training/anchorvla_traj_libero_4suite_adaln.yaml
InternVLA/config/training/anchorvla_traj_libero_4suite_cross_attn.yaml
InternVLA/config/training/anchorvla_traj_libero_4suite_replace_dinov3.yaml
```

## Target Schema

The dataloader returns state and targets only when YAML opts in:

```yaml
datasets:
  vla_data:
    return_state: true
    return_anchor_targets: true
```

`anchor_targets` fields:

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

Important retained facts:

- Targets are interaction proxies, not true contact labels.
- The usable event proxy is the first future binary change in
  `action.gripper`.
- Raw `state.gripper` diff is not a valid primary event signal; it produced
  early-frame false events across all suites.
- Event-dependent losses must honor field masks:

```text
phase_valid_mask     -> L_phase
distance_valid_mask  -> L_distance
approach_valid_mask  -> L_approach
waypoint_valid_mask  -> L_waypoint
```

LIBERO state schema:

```text
[x, y, z, axis_angle1, axis_angle2, axis_angle3, gripper, gripper]
```

Eval constructs the same semantic order:

```python
state = np.concatenate(
    (
        obs["robot0_eef_pos"],
        _quat2axisangle(obs["robot0_eef_quat"]),
        obs["robot0_gripper_qpos"],
    )
)
```

`Libero4in1DataConfig.state_keys` names dims 3-5 as `roll/pitch/yaw` and dim 6
as `pad`, but these are indexing aliases. There is no axis-angle-to-Euler
conversion; `state.pad` indexes the first gripper qpos dimension, not training
padding.

## Bridge V2

Bridge V2 used QFormer-token-only contact queries and compared three strict
action-expert injection variants:

- `replace`: replace action condition tokens with Bridge outputs.
- `adaln`: use Bridge outputs through action-head modulation.
- `cross_attn`: inject Anchor context with cross-attention.

The `cross_attn` formal config staggered context layers:

- DINO cross-attention on even DiT layers.
- Anchor cross-attention on odd DiT layers.

Parameter-count target was roughly 40% of the replace action expert; the
implemented 3-layer bridge was about 39.4% of the replace action expert.

## LIBERO-Pro Results

Complete rows have `200/200` task results and `10000/10000` episodes. Partial
rows are not comparable to complete rows.

| Method | Complete Ckpts | Micro Average | Best Complete Step | Best Complete Rate |
| --- | ---: | ---: | ---: | ---: |
| `avla_adaln` | 7 | 41.67% | 80000 | 42.20% |
| `avla_cross_attn` | 2 | 41.28% | 40000 | 41.37% |
| `avla_replace` | 8 | 38.19% | 70000 | 38.55% |
| `avla_replace_dinov3` | 5 | 35.40% | 60000 | 36.11% |

Interpretation:

- `avla_replace` and `avla_replace_dinov3` do not support continuing Contact
  Anchor Bridge V2 unchanged.
- `avla_replace_dinov3` is worse than DINOv2 replace in complete rows, so
  DINOv3 is not a simple improvement here.
- `avla_adaln` is the strongest complete result, but the gain is not enough to
  justify more low-information sweeps over the same Bridge V2 design.

Retained result index:

```text
schema_version: 1
status: completed_snapshot_with_partial_rows
complete row rule: 200/200 task results and 10000/10000 episodes
source: this file, LIBERO-Pro Results
```

Complete-checkpoint summary:

| Method | Complete Checkpoints | Micro Average | Best Complete Step | Best Complete Rate |
| --- | ---: | ---: | ---: | ---: |
| `avla_adaln` | 7 | 0.4167 | 80000 | 0.4220 |
| `avla_cross_attn` | 2 | 0.4128 | 40000 | 0.4137 |
| `avla_replace` | 8 | 0.3819 | 70000 | 0.3855 |
| `avla_replace_dinov3` | 5 | 0.3540 | 60000 | 0.3611 |

Pruned raw outputs:

- LIBERO-Pro raw per-task rollout directories, debug/smoke runs, scheduler logs,
  and node timing logs.
- AnchorVLA diagnostic outputs after retaining reusable conclusions in this
  file, `docs/operations.md`, and AGENTS memory.

## Stage Conclusion

AnchorVLA-traj verified the engineering path, not the policy-improvement claim.
The dataloader schema, opt-in state/anchor targets, mask handling, Bridge V2
wiring, action-head injection routes, training launchers, and LIBERO-Pro eval
adapter are usable infrastructure.

The result does not prove anchor supervision, geometry supervision, or
contact-aware policy design is useless. It does show that the current Contact
Anchor Bridge V2 should not be expanded through more checkpoint, perturbation,
or DINOv3 replace sweeps.

Next phase should redesign what the Bridge learns, how it is supervised, and how
the representation conditions the action expert before launching new formal
experiments.

## Deferred Work(现已放弃, 后续不参考)

- VGGT-Omega teacher loss integration.
- Revised Bridge supervision/interface in a new experiment directory.
- Canonical state/action padding and masked diffusion loss for mixed
  embodiments.
- RoboInter pretraining only after a stable target/Bridge design exists.
