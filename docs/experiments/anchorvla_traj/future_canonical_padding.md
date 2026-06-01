---
title: "Future Canonical State/Action Padding"
created: 2026-05-22
updated: 2026-05-22
status: "future"
---

# Future Canonical State/Action Padding

This is a deferred engineering line. Do not mix it into the first LIBERO-only AnchorVLA-traj run.

## Motivation

Current InternVLA-M1 training uses a fixed `framework.action_model.action_dim` per run/checkpoint. Current AnchorVLA-traj also uses a fixed `framework.contact_anchor_bridge.state_dim`.

This is fine for LIBERO:

```text
state_dim = 8
action_dim = 7
```

It is not enough for mixed-embodiment pretraining, where single-arm, dual-arm, mobile-base, joint-control, and EEF-control datasets may have different state/action widths and semantics.

## Desired Design

Use a canonical layout similar in spirit to OpenPI:

```text
raw robot state/action
  -> robot-specific adapter
  -> canonical state/action layout
  -> zero padding to fixed dimensions
  -> masks for valid channels
```

Potential config:

```yaml
framework:
  action_model:
    action_dim: 32
  contact_anchor_bridge:
    state_dim: 64

datasets:
  vla_data:
    canonical_state_dim: 64
    canonical_action_dim: 32
    return_state_mask: true
    return_action_mask: true
```

Model-side changes:

```text
DiT action expert input/output channels = canonical_action_dim
diffusion action loss uses action_mask
Contact Anchor Bridge consumes canonical padded state
state encoder receives state_mask or masked state features
robot_type / embodiment embedding conditions bridge and action expert
```

Inference-side changes:

```text
canonical predicted action
  -> robot-specific output slice
  -> unnormalize with robot/dataset stats
  -> convert to environment/controller action
```

## Required Pieces

1. Define canonical state/action schemas.
2. Add per-robot adapters from raw LeRobot/GR00T fields into canonical layouts.
3. Return `state_mask` and `action_mask` from dataloader.
4. Add masked diffusion loss. Padding channels must not contribute to the loss.
5. Add robot-specific output slicing and unnormalization.
6. Add tests for single-arm 7-D, LIBERO 8/7 state/action, and a synthetic dual-arm layout.

## Non-Goals For Completed AnchorVLA-Traj Stage

This was intentionally not added to the first AnchorVLA-traj experiment. That
stage was scoped to test trajectory-derived anchor supervision and Contact
Anchor Bridge V2 on LIBERO with:

```text
state_dim = 8
action_dim = 7
```

Revisit canonical padding only under a new experiment design that explicitly
targets mixed-embodiment training.
