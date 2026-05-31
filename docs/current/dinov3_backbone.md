---
title: "DINOv3 Backbone"
created: 2026-05-23
updated: 2026-05-28
status: "implemented"
replaces:
  - ../experiments/anchorvla_traj/archive/dinov3_backbone_design.md
---

# DINOv3 Backbone

This is the current fact source for DINOv3 support in InternVLA-M1 / AnchorVLA-M1.

## Status

DINOv3 support is implemented as a Transformers-only backend behind the existing DINO wrapper contract. DINOv2 remains the default. DINOv3 is selected only by explicit config.

Core implementation:

```text
InternVLA/model/modules/dino_model/dino.py
InternVLA/model/framework/M1.py
tests/model/test_dino_loading.py
```

Controlled ablation config:

```text
InternVLA/config/training/anchorvla_traj_libero_4suite_replace_dinov3.yaml
```

## Wrapper Contract

Downstream code calls the same API for DINOv2 and DINOv3:

```python
image_tensors = dino_encoder.prepare_dino_input(batch_images)
dino_features = dino_encoder(image_tensors)
```

Return shape:

```text
[B * num_view, num_patch_tokens, hidden_dim]
```

The wrapper returns patch-only dense visual tokens. It does not expose CLS or register tokens to QFormer, Contact Anchor Bridge, or DiT.

## Configuration

DINOv2 default:

```yaml
framework:
  dino:
    dino_backbone: dinov2_vitl14
```

DINOv3 ablation:

```yaml
framework:
  dino:
    dino_version: dinov3
    dino_backbone: dinov3_vitl16
    image_size: 256
```

Defaulting rule:

- missing `dino_version` means `dinov2`
- DINOv2 defaults to `image_size=224`
- DINOv3 defaults to `image_size=256`

DINOv2 ViT/14 at 224 and DINOv3 ViT/16 at 256 both produce 256 patch tokens, minimizing downstream shape changes.

## Environment Constraints

The active `internvla-m1` environment is:

```text
transformers==4.56.0
tokenizers==0.22.2
numpy==1.26.4
pyarrow==14.0.1
```

Do not let dependency installs float to NumPy 2.x in this environment. It breaks the current PyArrow/dataloader stack.

Qwen `AutoProcessor` should pass `use_fast=False` to preserve the pre-upgrade image processor behavior.

## Pretrained Weights

The local DINOv3 ViT-L/16 weight directory is:

```text
playground/Pretrained_models/dinov3-vitl16-pretrain-lvd1689m
```

Formal jobs should not depend on live HuggingFace downloads. Use the local directory or an already verified cache.

## DeepSpeed Constraint

Transformers DINOv3 can create zero-sized register-token parameters for some configs. These parameters must remain non-trainable, and optimizer param group construction must filter zero-sized parameters. Otherwise DeepSpeed ZeRO can fail while linking fp32/fp16 parameter views.

## Compatibility

DINOv2 and DINOv3 encoder weights are not interchangeable. Strict checkpoint loading should fail on architecture mismatch. For DINOv3 experiments, start fresh or load a checkpoint whose DINO encoder and projection shapes match the selected DINOv3 config.

Projection layers (`dino_pro`, `dino_to_dit_proj`) depend on `dino_encoder.num_channels`. Even when shape-compatible, DINOv3 changes feature distribution and should be treated as a controlled backbone ablation, not a drop-in continuation of DINOv2 training.

## AnchorVLA Interaction

DINOv3 only replaces the dense visual backbone behind existing routes:

- `use_dino_cross_attn: false`: DINO patch tokens are projected by `dino_pro` and appended to QFormer input.
- `use_dino_cross_attn: true`: DINO patch tokens are projected by `dino_to_dit_proj` and passed to DiT cross-attention.

It does not change Contact Anchor Bridge routing or action expert injection variants.
