# AnchorVLA-Traj Docs

This directory contains the AnchorVLA-traj experiment facts, implementation
state, conclusions, and deferred work. Older idea drafts and completed
implementation plans are under `archive/` and are not default context.

## Active

- `implementation.md`: short current implementation summary and next design line.
- `anchor_targets.md`: current LIBERO state schema and trajectory-derived target definition.
- `bridge_v2.md`: implemented Contact Anchor Bridge V2 architecture and injection variants.
- `future_canonical_padding.md`: deferred state/action padding plan for mixed-embodiment training.

## Archived

- `archive/original_idea.md`: original AnchorVLA-M1 idea draft. Useful for motivation, not a current implementation spec.
- `archive/implementation_plan_2026-05-21.md`: first AnchorVLA-traj plan and progress log. Mostly completed or superseded by current docs.

## Related Docs

- DINOv3 backbone details live in `../../current/dinov3_backbone.md` because DINO is a global model backbone, not Anchor-only.
- Long AnchorVLA job history, detailed loss values, and node-specific records live in `../../operations/anchorvla_history.md`.
- Completed Phase2 design, results, and compressed reproduction pointers live in `../phase2/README.md`.
- Final result interpretation lives in `../../results/phase2_anchorvla_summary.md`.

## Status Summary

Implemented:

- opt-in dataloader `state` and `anchor_targets`
- trajectory-derived anchor target extraction and masks
- Contact Anchor Bridge V2
- `replace`, `adaln`, and `cross_attn` Anchor injection variants
- DINOv3 controlled backbone ablation
- 4-suite AnchorVLA formal training configs

Deferred:

- VGGT-Omega teacher loss integration
- RoboInter pretraining
- revised Anchor Bridge design after the completed LIBERO-Pro result review
- canonical state/action padding and masked diffusion loss
