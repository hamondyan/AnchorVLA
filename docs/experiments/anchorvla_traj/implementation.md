---
title: "AnchorVLA-Traj Completed Implementation"
created: 2026-05-22
updated: 2026-06-01
status: "completed"
---

# Completed Implementation

This file is the short completed-stage implementation summary for
AnchorVLA-traj. Long per-job history and detailed experiment logs are archived
in:

```text
docs/operations/anchorvla_history.md
```

## Completed Stage

The completed line is `AnchorVLA-traj`:

```text
LIBERO 4-suite trajectory data
  -> trajectory-derived anchor targets
  -> Contact Anchor Bridge V2
  -> DiT action expert
```

VGGT-Omega teacher supervision was not part of this stage's model forward or
training loss.

## Implemented Components

Implemented code paths:

```text
InternVLA/dataloader/gr00t_lerobot/anchor_targets.py
InternVLA/dataloader/lerobot_datasets.py
InternVLA/model/modules/projector/ContactAnchorBridge.py
InternVLA/model/framework/M1.py
InternVLA/model/modules/action_model/DiTActionHeader.py
InternVLA/model/modules/action_model/DiT_modules/models.py
InternVLA/model/modules/dino_model/dino.py
```

Focused docs:

```text
docs/experiments/anchorvla_traj/anchor_targets.md
docs/experiments/anchorvla_traj/bridge_v2.md
docs/experiments/anchorvla_traj/future_canonical_padding.md
docs/current/dinov3_backbone.md
```

## Training Configs

AnchorVLA-traj configs:

```text
InternVLA/config/training/anchorvla_traj_libero_4suite.yaml
InternVLA/config/training/anchorvla_traj_libero_4suite_replace.yaml
InternVLA/config/training/anchorvla_traj_libero_4suite_adaln.yaml
InternVLA/config/training/anchorvla_traj_libero_4suite_cross_attn.yaml
InternVLA/config/training/anchorvla_traj_libero_4suite_replace_dinov3.yaml
```

Formal first-round settings:

```text
data_mix: libero_anchor_4suite
return_state: true
return_anchor_targets: true
freeze_modules: ''
anchor_loss_weight: 0.5
gradient_accumulation_steps: 1
4 GPUs * per-device batch 32 = global batch 128
learning_rate: 2.5e-5
```

The DINOv3 config was a controlled backbone ablation. In retained configs,
DINOv2 remains the default unless the YAML explicitly selects DINOv3.

## Inference Contract

Original InternVLA-M1 inference only needs images and instructions. AnchorVLA checkpoints with Contact Anchor Bridge enabled also require robot state:

```text
batch_states
```

or

```text
states
```

If these are missing, `InternVLA_M1.predict_action()` raises instead of silently falling back to the baseline path.

## Verification Summary

Verified at least once on compute nodes:

- dataloader returns opt-in `state` and `anchor_targets`
- Anchor target audit fixed the early-frame `state.gripper` event bug by using action-gripper binary changes and masks
- Bridge V2 forward/backward smoke for `replace`, `adaln`, and `cross_attn`
- fixed-sample overfit for Bridge V2 variants
- 4-suite mixed dataloader/training probes
- DINOv3 no-weight structure smoke
- DINOv3 real-weight wrapper and training probes
- 4-GPU batch-32 formal smoke for the four first-round configs
- VGGT-Omega weight load and forward smoke as a training-time teacher candidate

Exact job IDs, nodes, loss values, memory readings, and caveats are in `docs/operations/anchorvla_history.md`.

## Known Constraints

- Anchor targets are interaction proxies, not true contact labels.
- `libero_goal` has no-event episodes under the action-gripper proxy; event-dependent losses must honor masks.
- Current InternVLA-M1 action path has fixed `action_dim`; no canonical state/action padding or masked diffusion loss is implemented yet.
- Formal jobs should not rely on live HuggingFace downloads.
- Heavy verification belongs on Slurm compute nodes, not on `mgmtserver02`.

## Stage Conclusion

AnchorVLA-traj is a useful negative result. It verified the dataloader, target
schema, Bridge V2 wiring, action-head injection routes, and LIBERO-Pro eval
adapter, but the retained LIBERO-Pro table does not show enough gain to keep
expanding the same Contact Anchor Bridge V2 ablation.

The next phase should revisit the Bridge design before new formal experiments:
define what representation the Bridge should learn, what supervision signal is
strong enough, and how the representation should condition the action expert.
VGGT-Omega remains a training-time teacher candidate, but that design must be
specified before implementation. Do not run VGGT-Omega at inference time.
