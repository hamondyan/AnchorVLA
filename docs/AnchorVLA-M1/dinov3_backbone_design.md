---
title: "DINOv3 Backbone Integration Design"
created: 2026-05-23
updated: 2026-05-23
status: "planned"
---

# DINOv3 Backbone Integration Design

This document is the handoff design for adding DINOv3 ViT support to InternVLA-M1 / AnchorVLA-M1. The preferred implementation keeps the existing DINO encoder interface stable and hides DINOv2/DINOv3 differences inside the DINO wrapper.

## Goal

Support DINOv3 ViT backbones as a drop-in alternative to the current DINOv2 backbone while keeping downstream model code unchanged:

```python
image_tensors = dino_encoder.prepare_dino_input(batch_images)
dino_features = dino_encoder(image_tensors)
```

The returned feature tensor should remain:

```text
[B * num_view, num_patch_tokens, hidden_dim]
```

Downstream modules should continue to receive patch-only dense visual tokens. The wrapper must not expose CLS tokens or register tokens to QFormer, Anchor Bridge, or DiT unless a later explicit experiment asks for that.

## Current DINOv2 Behavior

Current file:

```text
InternVLA/model/modules/dino_model/dino.py
```

Current behavior:

- Loads DINOv2 through Torch Hub or a local Torch Hub checkout.
- Preprocesses each view with resize to `224x224`, `ToTensor`, and ImageNet normalization.
- Calls `self.body.forward_features(tensor)["x_norm_patchtokens"]`.
- Returns only normalized patch tokens.

For the common DINOv2 ViT/14 path:

```text
input image size: 224 x 224
patch size:       14
patch grid:       16 x 16
patch tokens:     256
```

DINOv2 itself can expose more than patch tokens, such as CLS token and register tokens for register variants. The current InternVLA wrapper deliberately takes only patch tokens.

## Proposed External Interface

Keep the public wrapper API unchanged:

```python
class DINOBackBone(nn.Module):
    num_channels: int

    def prepare_dino_input(self, img_list):
        ...

    def forward(self, tensor):
        ...
```

Contract:

- `prepare_dino_input(img_list)` accepts `List[List[PIL.Image]]`.
- It returns `[B * num_view, 3, image_size, image_size]` on the DINO encoder device.
- `forward(tensor)` returns patch-only visual tokens.
- `forward(tensor)` never returns CLS/register tokens.
- `num_channels` is the feature dimension of the returned patch tokens.

This lets `InternVLA/model/framework/M1.py` keep the existing flow:

```python
dino_features = self.dino_encoder(image_tensors)
dino_tokens = dino_features.reshape(batch_size, -1, dino_features.shape[-1])
```

## Configuration

Add version-aware DINO config fields while preserving the current `dino_backbone` field:

```yaml
framework:
  dino:
    dino_version: dinov2        # dinov2 | dinov3
    dino_backbone: dinov2_vitl14
    image_size: 224
```

For DINOv3 ViT:

```yaml
framework:
  dino:
    dino_version: dinov3
    dino_backbone: dinov3_vitl16
    image_size: 256
```

Defaulting rule:

- If `dino_version` is absent, infer `dinov2` for backward compatibility.
- If `image_size` is absent:
  - DINOv2 defaults to `224`.
  - DINOv3 defaults to `256`.

Rationale:

- Current DINOv2 ViT/14 at `224x224` yields `256` patch tokens.
- DINOv3 ViT/16 at `256x256` also yields `256` patch tokens.
- Keeping the token count at `256` minimizes shape and compute changes in QFormer / Anchor Bridge / DiT cross-attention paths.

## DINOv2 Path

The DINOv2 path should preserve current behavior:

```python
features = body.forward_features(tensor)
patch_tokens = features["x_norm_patchtokens"]
```

Expected output:

```text
[B * num_view, 256, C]  # when image_size=224 and patch_size=14
```

Do not change existing DINOv2 defaults in the first DINOv3 patch unless required for common abstraction.

## DINOv3 Path

DINOv3 should be wrapped to match the DINOv2 external contract.

Preferred first implementation:

- Use the Transformers 4.56+ DINOv3 ViT model classes if local pretrained weights are available in Hugging Face format.
- Keep `transformers==4.56.0` and `tokenizers==0.22.2`; this environment has already passed a compute-node smoke after the controlled upgrade.
- Avoid dependency-floating installs. Do not upgrade NumPy. The current working pair is `numpy==1.26.4` and `pyarrow==14.0.1`.

Output handling:

- If the backend returns a sequence containing CLS/register/patch tokens, slice out patch tokens before returning.
- The returned tensor must be patch-only.
- The wrapper should validate the final shape and fail early if patch-token extraction is ambiguous.

For DINOv3 ViT/16 with `image_size=256`:

```text
input image size: 256 x 256
patch size:       16
patch grid:       16 x 16
patch tokens:     256
```

Expected returned output:

```text
[B * num_view, 256, C]
```

If a DINOv3 checkpoint/config uses a different patch size or image size, token count may differ. That is acceptable only if downstream code does not assume a fixed token count. The wrapper should log or expose enough metadata for debugging:

```python
self.image_size
self.patch_size
self.num_patch_tokens
self.num_channels
```

## Files To Modify

Likely core files:

```text
InternVLA/model/modules/dino_model/dino.py
InternVLA/model/framework/M1.py
InternVLA/config/training/...
tests/model/test_dino_loading.py
```

Recommended implementation shape:

- Rename the current concrete class internally to something like `DINOv2BackBone`.
- Add a `DINOv3BackBone` class with the same public methods and attributes.
- Keep `get_dino_model(...)` as the factory used by `M1.py`.
- Extend `get_dino_model(...)` to accept `dino_version`, `backone_name`, `image_size`, and `load_pretrained`.
- Preserve the existing misspelled `backone_name` argument for compatibility, but new code may also accept `backbone_name`.

Example factory direction:

```python
def get_dino_model(
    backone_name="dinov2_vits14",
    *,
    dino_version="dinov2",
    image_size=None,
    load_pretrained=True,
):
    ...
```

`M1.py` should pass the new config fields:

```python
self.dino_encoder = get_dino_model(
    dino_version=getattr(self.config.framework.dino, "dino_version", "dinov2"),
    backone_name=getattr(self.config.framework.dino, "dino_backbone", "dinov2_vits14"),
    image_size=getattr(self.config.framework.dino, "image_size", None),
    load_pretrained=not self.load_plan.skip_dino_base,
)
```

## Checkpoint Compatibility

DINOv2 and DINOv3 encoder weights are not interchangeable.

Expected behavior:

- A checkpoint containing `dino_encoder.*` from DINOv2 should not be strictly loaded into a DINOv3 encoder.
- Full checkpoint loading should continue to fail fast on architecture mismatch.
- For DINOv3 experiments, use a fresh run or a checkpoint whose DINO encoder and projection shapes match the selected DINOv3 config.

Projection compatibility:

- `dino_pro` and `dino_to_dit_proj` depend on `dino_encoder.num_channels`.
- If the DINOv3 hidden dim equals the previous DINOv2 hidden dim, those projection layers may have compatible shapes.
- Even when shapes match, feature distribution changes, so DINOv3 should be treated as a controlled backbone ablation.

## Interaction With AnchorVLA

This design does not change Anchor Bridge routing.

For all current variants:

- `replace`: Anchor Bridge replaces QFormer condition tokens.
- `adaln`: Anchor Bridge provides AdaLN/FiLM context while QFormer condition remains.
- `cross_attn`: Anchor Bridge provides extra cross-attention context while QFormer condition remains.

DINO routing remains controlled by existing action model settings:

- If `use_dino_cross_attn: false`, DINO patch tokens are projected by `dino_pro` and appended to QFormer input, as in the old baseline.
- If `use_dino_cross_attn: true`, DINO patch tokens are projected by `dino_to_dit_proj` and passed to DiT cross-attention.

DINOv3 should only replace the dense visual backbone behind those routes. It should not change which module consumes DINO tokens.

## Validation Plan

Minimum checks for the implementation agent:

1. DINOv2 backward compatibility:

```bash
python -m unittest tests.model.test_dino_loading -v
```

2. DINOv3 wrapper shape test with a tiny/local config or available local pretrained path:

```text
input:  [2, 3, 256, 256]
output: [2, 256, C]
```

3. M1 construction smoke with DINOv2 unchanged.

4. M1 construction smoke with DINOv3 config.

5. One-step AnchorVLA training smoke on a compute node.

6. If `use_dino_cross_attn: true`, verify `dino_context` shape entering the action model:

```text
[B, num_view * num_patch_tokens, action_token_size]
```

7. If `use_dino_cross_attn: false`, verify QFormer input concatenation receives:

```text
Qwen hidden states + projected DINO patch tokens
```

## Open Decisions

- Whether to support both Hugging Face and Meta Torch Hub/local-repo DINOv3 loading in the first patch. The simplest path is one backend first, with the same wrapper contract.
- Exact local pretrained DINOv3 checkpoint path and naming convention.
- Whether DINOv3 should become a separate config only, or whether the formal AnchorVLA configs should gain a `*_dinov3.yaml` family.
- Whether to expose CLS/register tokens as a later ablation. This should not be part of the first integration because it changes the downstream condition contract.

## Recommended First Patch Scope

Keep the first patch narrow:

- Add version-aware DINO wrapper/factory.
- Add DINOv3 patch-only extraction.
- Add config fields.
- Add shape/loading tests.
- Add one DINOv3 experimental YAML copied from the current main AnchorVLA config.

Do not change:

- Anchor Bridge architecture.
- QFormer routing.
- DiT cross-attention schedule.
- state/action padding.
- dataloader sample format.
