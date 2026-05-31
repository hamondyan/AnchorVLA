---
title: "AnchorVLA-M1 Bridge V2"
created: 2026-05-22
updated: 2026-05-28
status: "implemented"
replaces:
  - anchor_injection_variants.md
---

# Bridge V2

This is the current fact source for the implemented AnchorVLA-traj Contact Anchor Bridge V2.

## Scope

Bridge V2 replaces the temporary lightweight bridge with a contact-query bridge while keeping the first LIBERO-only trajectory-supervision scope:

- no state/action padding
- no VGGT-Omega teacher loss yet
- no RoboInter pretraining
- no LIBERO-Pro training mixture

## Implementation

Core files:

```text
InternVLA/model/modules/projector/ContactAnchorBridge.py
InternVLA/model/framework/M1.py
InternVLA/model/modules/action_model/DiTActionHeader.py
InternVLA/model/modules/action_model/DiT_modules/models.py
```

Bridge input:

```text
QFormer condition tokens [B, Q, D]
robot state [B, state_dim]
optional DINO context only if contact_anchor_bridge.use_dino_cross_attn=true
```

Current first-round configs keep `contact_anchor_bridge.use_dino_cross_attn: false`, so Bridge V2 is QFormer-token-only. Direct DINO context still goes to the action expert when `action_model.use_dino_cross_attn: true`.

Bridge output:

```text
anchor tokens [B, K, D]
phase / distance / approach / waypoint predictions
```

Auxiliary losses:

```text
anchor_loss =
  phase_weight * masked_cross_entropy(phase)
  + distance_weight * masked_smooth_l1(distance_to_event)
  + approach_weight * masked_smooth_l1(approach_direction)
  + waypoint_weight * masked_smooth_l1(waypoint_delta)
```

The total training loss is:

```text
action_loss = action_dit_loss + anchor_loss_weight * anchor_loss
```

The first formal setting uses `anchor_loss_weight: 0.5`.

## Architecture

Bridge V2 uses learned contact queries:

```text
learned contact queries [K, D]
  + robot-state modulation
  -> self-attention among contact queries
  -> cross-attention to QFormer tokens
  -> optional gated cross-attention to DINO tokens
  -> MLP
  -> contact anchor tokens [B, K, D]
```

The selected first-round capacity is intentionally close to, but below, half of the action expert. The measured selected configuration is roughly 39.4% of the replace action expert. Exact parameter-count JSON belongs in `implementation.md` or operation logs, not in this summary.

## Injection Variants

Implemented configs:

```text
InternVLA/config/training/anchorvla_traj_libero_4suite.yaml
InternVLA/config/training/anchorvla_traj_libero_4suite_replace.yaml
InternVLA/config/training/anchorvla_traj_libero_4suite_adaln.yaml
InternVLA/config/training/anchorvla_traj_libero_4suite_cross_attn.yaml
InternVLA/config/training/anchorvla_traj_libero_4suite_replace_dinov3.yaml
```

### `replace`

```text
QFormer tokens -> Contact Anchor Bridge -> anchor tokens -> DiT condition z
```

Strict requirement: `num_anchor_queries == action_model.net.num_cond_tokens`.

### `adaln`

```text
QFormer tokens -> DiT prefix condition
Anchor tokens  -> pooled anchor condition -> DiT AdaLN / FiLM
```

Strict requirement: `action_model.use_anchor_adaln: true`.

### `cross_attn`

```text
QFormer tokens -> DiT prefix condition
Anchor tokens  -> DiT cross-attention context
```

Strict requirement: `action_model.use_anchor_cross_attn: true`.

The formal cross-attn config staggers direct DINO and Anchor cross-attention:

```text
DINO cross-attn:   even DiT layers, start_layer 0
Anchor cross-attn: odd DiT layers, start_layer 1
```

This avoids applying both external context streams in the same residual block.

## Formal Training Policy

First-round comparisons use:

- `libero_anchor_4suite`
- no frozen Qwen/DINO modules (`freeze_modules: ''`)
- `return_state: true`
- `return_anchor_targets: true`
- `gradient_accumulation_steps: 1`
- `anchor_loss_weight: 0.5`

Do not keep a separate frozen AnchorVLA-traj formal config. Earlier frozen smoke/probe jobs are code-path stability checks only, not final experiment evidence.

## Inference Contract

When Contact Anchor Bridge is enabled, inference requires the policy server/client to pass robot state as `batch_states` or `states`. If state is missing, `InternVLA_M1` raises instead of silently falling back to the original InternVLA path.
