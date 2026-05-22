---
title: "AnchorVLA-traj Contact Anchor Bridge V2 Design"
created: 2026-05-22
status: "approved"
---

# AnchorVLA-traj Contact Anchor Bridge V2 Design

## Goal

Replace the current lightweight v0 Contact Anchor Bridge with a stronger contact-query bridge for the AnchorVLA-traj mainline. This stage keeps the first LIBERO-only trajectory supervision scope: no state/action padding, no VGGT supervision, no RoboInter pretraining, and no LIBERO-Pro training mixture.

The bridge should be large enough to matter, but still remain a bridge rather than a second action expert. The target capacity is:

```text
Contact Anchor Bridge params ~= 40% of DiT action expert params
```

Actual parameter counts must be measured before formal training.

## Selected Approach

Use one shared `ContactAnchorBridgeV2` and compare three action-expert injection variants. The bridge representation stays the same across variants; only the DiT consumption path changes.

Rejected alternatives:

- Only implement `replace`: fastest, but it cannot answer whether contact anchors are better as replacement tokens, AdaLN modulation, or cross-attention context.
- Deeply couple anchors into every DiT block as internal state: expressive, but harder to compare fairly against InternVLA-M1 and harder to debug.

The selected approach keeps the bridge modular while making the three variants comparable.

## Bridge Inputs And Outputs

Inputs:

```text
qformer_tokens: [B, 64, 768]
state: [B, 8] or [B, 1, 8]
dino_context: [B, M, 768] or None
```

First implementation boundary:

- Semantic input is QFormer tokens only.
- The bridge does not directly consume raw Qwen hidden states.
- Bridge-side DINO cross-attention is configurable but defaults to disabled.
- The existing action-model DINO cross-attention path remains independent.

Outputs:

```text
anchor_tokens: [B, K, 768]
anchor_predictions:
  phase_logits
  distance
  approach
  waypoint_delta
```

Auxiliary losses continue to use the existing trajectory-derived dataloader targets:

```text
phase
distance_to_event
approach_direction
waypoint_delta
phase_valid_mask
distance_valid_mask
approach_valid_mask
waypoint_valid_mask
```

No new dataset fields are introduced in this stage.

## Bridge Architecture

`ContactAnchorBridgeV2` uses learned contact queries as an action-facing bottleneck:

```text
learned anchor queries [K, D]
  + robot-state conditioning
  -> repeated contact-query decoder blocks
  -> anchor_tokens [B, K, D]
```

Each decoder block should contain:

```text
anchor self-attention
cross-attention to QFormer tokens
optional gated cross-attention to DINO tokens
state FiLM / AdaLN conditioning
MLP
```

The state encoder produces conditioning vectors for the contact-query blocks. It should fail fast if the runtime state width does not match `state_dim`.

Auxiliary heads use pooled anchor tokens for the first implementation. Per-anchor heads can be added later if the target schema becomes per-anchor rather than per-sample.

## Injection Variants

### Variant A: Replace

```text
QFormer tokens + state -> ContactAnchorBridgeV2 -> anchor_tokens
DiT z = anchor_tokens
```

This is the closest successor to v0. For the first implementation, `num_anchor_queries` should be `64` so DiT prefix positional embeddings remain unchanged. If `K != prefix_token_count`, the code must raise unless the config explicitly changes the DiT condition token count.

### Variant B: AdaLN

```text
QFormer tokens -> DiT prefix z
Anchor tokens -> pooled anchor condition -> DiT anchor AdaLN / FiLM
```

This is not the same as the existing `condition_injection: adaln` path. The required behavior is simultaneous QFormer prefix conditioning plus anchor-based modulation. The implementation should add a separate anchor AdaLN path to DiT blocks and keep the original prefix condition.

### Variant C: Cross-Attention

```text
QFormer tokens -> DiT prefix z
Anchor tokens -> DiT anchor cross-attention context
```

Anchor cross-attention should be independent from the existing DINO cross-attention. The first implementation should target action tokens, not prefix tokens, and should support configurable layer interval/start/end fields.

## DiT Interface

Extend the action model and DiT forward path conceptually from:

```python
net(x, t, z, dino_context=None)
```

to:

```python
net(
    x,
    t,
    z,
    dino_context=None,
    anchor_adaln_context=None,
    anchor_cross_attn_context=None,
)
```

Rules:

- `replace`: pass `anchor_tokens` as `z`; anchor-specific DiT contexts are `None`.
- `adaln`: pass QFormer tokens as `z`; pass pooled anchor condition as `anchor_adaln_context`.
- `cross_attn`: pass QFormer tokens as `z`; pass `anchor_tokens` as `anchor_cross_attn_context`.
- CFG and condition dropout must remain strict: if a conditional context is enabled, its conditional/unconditional handling must be explicit rather than silently ignored.

## Configuration

The no-freeze training setting is the formal comparison setting. Do not keep a frozen formal AnchorVLA-traj config.

Base bridge config shape:

```yaml
contact_anchor_bridge:
  enabled: true
  architecture: contact_query
  injection_variant: replace
  num_anchor_queries: 64
  hidden_dim: 768
  state_dim: 8
  num_layers: null
  num_heads: null
  mlp_ratio: 4.0
  dropout: 0.0
  use_dino_cross_attn: false
```

Create three formal variant YAMLs:

```text
anchorvla_traj_libero_4suite_replace.yaml
anchorvla_traj_libero_4suite_adaln.yaml
anchorvla_traj_libero_4suite_cross_attn.yaml
```

They should keep dataset, batch, learning rate, no-freeze behavior, anchor target schema, and training budget aligned. Only the bridge/action injection fields should differ.

## Parameter Count Procedure

Before formal training:

1. Build the action expert and bridge without loading Qwen/DINO base weights.
2. Report total and trainable parameters for:
   - `action_model`
   - `contact_anchor_bridge`
3. Report:

```text
bridge_to_action_ratio = contact_anchor_bridge_params / action_model_params
```

Tune `num_layers`, `num_heads`, and optional FFN width until the ratio is close to `0.4`. Query count is fixed at `64` for the first replace-compatible implementation, so bridge capacity should mainly be controlled by depth and feed-forward width.

Record the selected counts in `docs/AnchorVLA-M1/implementation_notes.md`.

## Error Handling

Fail fast in these cases:

- Bridge enabled but sample lacks `state`.
- Training bridge enabled but sample lacks `anchor_targets`.
- Runtime state width differs from configured `state_dim`.
- `replace` uses `K != DiT prefix_token_count` without explicit DiT condition-token configuration.
- `adaln` variant is selected but DiT anchor AdaLN support is disabled or not wired.
- `cross_attn` variant is selected but DiT anchor cross-attention support is disabled or not wired.
- Bridge-side DINO cross-attention is enabled but no projected DINO context is passed.

Do not add silent fallbacks or heuristic target repairs.

## Verification Plan

1. Parameter-count probe for candidate bridge configs; record the chosen ratio.
2. CPU or single-GPU shape/unit smoke for bridge outputs, aux losses, and all three DiT variant paths.
3. Compute-node one-step forward/backward smoke for `replace`, `adaln`, and `cross_attn`.
4. Fixed-sample overfit: run `replace` first, then shorter `adaln` and `cross_attn` checks.
5. Four-suite training probe for mixed LIBERO sampling, `state`, `anchor_targets`, and loss logging.
6. Dataloader throughput benchmark after implementation to confirm no new dataloader-side overhead. Model runtime changes should be recorded separately from dataloader speed.

## Documentation Updates

Update these files during implementation:

- `docs/AnchorVLA-M1/implementation_notes.md` for actual parameter counts, unavoidable implementation choices, and verification results.
- `docs/AnchorVLA-M1/anchor_injection_variants.md` if final config names or injection behavior changes.
- `AGENTS.md` Memory only for durable conclusions after verified implementation milestones.

LIBERO-Pro remains an eval-only follow-up target and is not part of this implementation.
