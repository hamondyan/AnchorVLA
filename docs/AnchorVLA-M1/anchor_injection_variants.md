---
title: "AnchorVLA-M1 Anchor Injection Variants"
created: 2026-05-22
updated: 2026-05-22
status: "active"
---

# Anchor Injection Variants

This records the agreed AnchorVLA-traj architecture direction after the first simple Contact Anchor Bridge smoke and overfit checks.

## Decisions

1. Do not keep a separate frozen formal config for AnchorVLA-traj.
2. The formal `anchorvla_traj_libero_4suite.yaml` should not freeze `qwen_vl_interface` or `dino_encoder`, so comparison with InternVLA-M1 is cleaner.
3. Replace the current simple Anchor Bridge with a stronger contact-query bridge based on the design in `anchorvla-m1.md`.
4. Compare three Anchor injection variants instead of only replacing QFormer output.
5. Size the first serious Anchor Bridge at roughly 40% of the DiT action expert parameter count. This is large enough to be meaningful, but still keeps Anchor as a bridge / conditioner rather than a second action expert.

Earlier smoke/probe jobs before this decision used the temporary frozen config. Treat them as code-path stability checks, not final experiment evidence.

## Stronger Anchor Bridge

Current bridge is only:

```text
QFormer tokens + state embedding
  -> small TransformerEncoder
  -> anchor tokens
```

Next bridge should use learned contact queries:

```text
learned contact queries [K, D]
  + robot-state FiLM / AdaLN
  -> cross-attend to QFormer / VLM tokens
  -> gated cross-attend to DINO tokens
  -> self-attend among contact queries
  -> contact anchor tokens [B, K, D]
```

Auxiliary heads remain trajectory-supervised:

```text
phase
distance_to_event
approach_direction
waypoint_delta
```

Keep precise contact point / ROI / VGGT geometry supervision for later stages.

## Capacity Target

The target capacity for the main Anchor Bridge is:

```text
Anchor Bridge params ~= 40% of action expert params
```

Implementation should make the capacity configurable:

```yaml
contact_anchor_bridge:
  architecture: contact_query
  num_anchor_queries: 32
  hidden_dim: 768
  num_layers: 4
  num_heads: 8
  mlp_ratio: 4.0
```

Before finalizing the Base config, measure actual parameter counts for:

```text
action_model trainable/total params
contact_anchor_bridge trainable/total params
ratio = bridge_params / action_model_params
```

Then adjust `num_anchor_queries`, `num_layers`, and optional FFN width until the ratio is close to 40%. Do not silently rely on guessed sizes.

## Variant A: Anchor-Replace

```text
QFormer tokens
  -> Contact Anchor Bridge
  -> anchor tokens
  -> DiT condition
```

This is the current behavior in spirit, but with a stronger bridge. It is the most invasive variant because Anchor replaces the condition tokens consumed by the action expert.

## Variant B: Anchor-AdaLN

```text
QFormer tokens -> DiT prefix condition
Anchor tokens  -> pooled anchor condition -> DiT AdaLN / FiLM
```

QFormer condition remains the main action condition. Anchor modulates the DiT blocks through AdaLN / FiLM. This tests whether contact-stage information is better used as global denoising modulation.

## Variant C: Anchor-CrossAttn

```text
QFormer tokens -> DiT prefix condition
Anchor tokens  -> compact cross-attention context in DiT
```

QFormer condition remains unchanged. Anchor tokens are injected through cross-attention as a compact external context rather than replacing QFormer tokens. The first formal `cross_attn` config staggers direct DINO and Anchor cross-attention in DiT: DINO updates even layers starting at layer 0, while Anchor updates odd layers starting at layer 1. This avoids applying both context streams in the same residual block.

## Experimental Matrix

```text
Baseline: InternVLA-M1
A: Anchor-Replace
B: Anchor-AdaLN
C: Anchor-CrossAttn
```

All first-round comparisons should use the same data, no frozen Qwen/DINO modules, and the same training budget where possible.

## Implemented Configs

First V2 configs:

```text
InternVLA/config/training/anchorvla_traj_libero_4suite_replace.yaml
InternVLA/config/training/anchorvla_traj_libero_4suite_adaln.yaml
InternVLA/config/training/anchorvla_traj_libero_4suite_cross_attn.yaml
```

All three use QFormer tokens only as Bridge semantic input. `replace` sends anchor tokens as DiT `z`; `adaln` keeps QFormer prefix and sends pooled anchors as `anchor_adaln_context`; `cross_attn` keeps QFormer prefix and sends anchor tokens as `anchor_cross_attn_context`. In `cross_attn`, direct DINO cross-attention remains enabled but is staggered against Anchor cross-attention rather than applied in the same DiT layers.

The default `InternVLA/config/training/anchorvla_traj_libero_4suite.yaml` remains aligned with `replace`, but keeps `run_id: anchorvla_traj_libero_4suite` for existing scripts.
