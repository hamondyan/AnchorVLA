# Phase 2 DiT DINO Cross-Attention Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers: superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement the approved Phase 2 B/C ablation: QFormer(VLM-only) semantic conditioning plus DINO-to-DiT cross-attention, with prefix injection for B and adaLN injection for C.

**Architecture:** Keep baseline behavior as the default. Add one modular enhanced DiT that supports `condition_injection="prefix"|"adaln"` and optional DINO cross-attention; route DINO either through the existing QFormer path or through a new `dino_to_dit_proj` path in `M1.py`. Put strict CFG inside DiT so conditional and unconditional branches consistently use real/null QFormer and real/null DINO.

**Tech Stack:** PyTorch, timm `Attention`/`Mlp`, existing Gaussian/DDIM diffusion wrappers, OmegaConf YAML configs, `unittest`/`pytest` model tests.

---

## File Structure

- Modify `InternVLA/model/modules/action_model/DiT_modules/models.py`
  - Keep existing embedders and `CrossAttention`.
  - Add `AdaLNCondition`, `DinoCrossAttention`, and an enhanced `DiTBlock`.
  - Extend `DiT` with prefix/adaLN modes, optional DINO cross-attention, strict CFG, and shared train-time dropout masks.
  - Leave legacy `DiTCrossAttn` in place but do not register or use it.

- Modify `InternVLA/model/modules/action_model/DiTActionHeader.py`
  - Pass action-model config fields into `DiT`.
  - Add `dino_context` plumbing through `ActionModel.forward()`.
  - Keep diffusion loss and scheduler semantics unchanged.

- Modify `InternVLA/model/framework/M1.py`
  - Add `dino_to_dit_proj` when `use_dino_cross_attn=true`.
  - Add a small helper to build QFormer condition and optional DiT DINO context for both train and inference.
  - Repeat `dino_context` with repeated diffusion steps during training.
  - Move CFG batch construction out of `M1.predict_action()` and into `DiT.forward_with_cfg()`.

- Modify training YAMLs under `InternVLA/config/training/*.yaml`
  - Add explicit baseline-default Phase 2 config fields under `framework.action_model`.

- Create `tests/model/test_phase2_dit_condition_injection.py`
  - Unit-test DiT B/C paths, action-token-only DINO cross-attention, strict CFG, and `ActionModel` wrapper forwarding with fake tensors only.

---

## Task 1: Add Failing Unit Tests for Phase 2 DiT Behavior

**Files:**
- Create: `tests/model/test_phase2_dit_condition_injection.py`

- [ ] **Step 1: Write the failing test file**

Create `tests/model/test_phase2_dit_condition_injection.py` with this complete content:

```python
import unittest

import torch
from torch import nn

from InternVLA.model.modules.action_model.DiTActionHeader import ActionModel
from InternVLA.model.modules.action_model.DiT_modules.models import DiT, DinoCrossAttention


class ConstantAttention(nn.Module):
    def forward(self, x, context=None):
        return torch.ones_like(x)


def make_dit(
    *,
    condition_injection="prefix",
    use_dino_cross_attn=False,
    class_dropout_prob=0.0,
    dino_cross_attn_target="action_tokens",
):
    torch.manual_seed(0)
    return DiT(
        in_channels=3,
        token_size=32,
        depth=2,
        num_heads=4,
        mlp_ratio=2.0,
        class_dropout_prob=class_dropout_prob,
        future_action_window_size=3,
        past_action_window_size=0,
        n_conditon_token=5,
        condition_injection=condition_injection,
        use_dino_cross_attn=use_dino_cross_attn,
        dino_cross_attn_interval=1,
        dino_cross_attn_target=dino_cross_attn_target,
        dino_cross_attn_start_layer=0,
        dino_cross_attn_end_layer=None,
        cfg_null_dino="learnable_token",
    )


class DinoCrossAttentionTest(unittest.TestCase):
    def test_action_tokens_target_leaves_prefix_tokens_unchanged(self):
        module = DinoCrossAttention(hidden_size=8, num_heads=2, target="action_tokens")
        module.attention = ConstantAttention()
        x = torch.zeros(1, 5, 8)
        dino_context = torch.randn(1, 7, 8)

        out = module(x, dino_context=dino_context, prefix_token_count=2)

        torch.testing.assert_close(out[:, :2], torch.zeros(1, 2, 8))
        torch.testing.assert_close(out[:, 2:], torch.ones(1, 3, 8))

    def test_all_tokens_target_updates_prefix_and_action_tokens(self):
        module = DinoCrossAttention(hidden_size=8, num_heads=2, target="all_tokens")
        module.attention = ConstantAttention()
        x = torch.zeros(1, 5, 8)
        dino_context = torch.randn(1, 7, 8)

        out = module(x, dino_context=dino_context, prefix_token_count=2)

        torch.testing.assert_close(out, torch.ones(1, 5, 8))

    def test_invalid_target_fails_fast(self):
        with self.assertRaisesRegex(ValueError, "dino_cross_attn_target"):
            DinoCrossAttention(hidden_size=8, num_heads=2, target="bad_target")


class DiTConditionInjectionTest(unittest.TestCase):
    def test_prefix_baseline_shape_without_dino_context(self):
        model = make_dit(condition_injection="prefix", use_dino_cross_attn=False)
        x = torch.randn(2, 4, 3)
        t = torch.tensor([1, 2])
        z = torch.randn(2, 5, 32)

        out = model(x, t, z)

        self.assertEqual(out.shape, x.shape)
        self.assertEqual(model.prefix_token_count, 5)
        self.assertEqual(model.positional_embedding.shape[0], 9)

    def test_prefix_with_dino_cross_attention_requires_dino_context(self):
        model = make_dit(condition_injection="prefix", use_dino_cross_attn=True)
        x = torch.randn(2, 4, 3)
        t = torch.tensor([1, 2])
        z = torch.randn(2, 5, 32)

        with self.assertRaisesRegex(ValueError, "dino_context"):
            model(x, t, z)

    def test_prefix_with_dino_cross_attention_shape(self):
        model = make_dit(condition_injection="prefix", use_dino_cross_attn=True)
        x = torch.randn(2, 4, 3)
        t = torch.tensor([1, 2])
        z = torch.randn(2, 5, 32)
        dino_context = torch.randn(2, 7, 32)

        out = model(x, t, z, dino_context=dino_context)

        self.assertEqual(out.shape, x.shape)
        self.assertEqual(model.prefix_token_count, 5)

    def test_adaln_with_dino_cross_attention_has_no_prefix_tokens(self):
        model = make_dit(condition_injection="adaln", use_dino_cross_attn=True)
        x = torch.randn(2, 4, 3)
        t = torch.tensor([1, 2])
        z = torch.randn(2, 5, 32)
        dino_context = torch.randn(2, 7, 32)

        out = model(x, t, z, dino_context=dino_context)

        self.assertEqual(out.shape, x.shape)
        self.assertEqual(model.prefix_token_count, 0)
        self.assertEqual(model.positional_embedding.shape[0], 4)

    def test_invalid_condition_injection_fails_fast(self):
        with self.assertRaisesRegex(ValueError, "condition_injection"):
            make_dit(condition_injection="bad_mode")


class StrictCFGTest(unittest.TestCase):
    def test_forward_with_cfg_builds_null_qformer_and_null_dino_inside_dit(self):
        model = make_dit(
            condition_injection="prefix",
            use_dino_cross_attn=True,
            class_dropout_prob=0.1,
        )
        x = torch.randn(2, 4, 3)
        t = torch.tensor([1, 2])
        z = torch.randn(2, 5, 32)
        dino_context = torch.randn(2, 7, 32)
        captured = {}

        def fake_forward(x_in, t_in, z_in, dino_context=None, force_drop_ids=None):
            captured["x"] = x_in.detach().clone()
            captured["t"] = t_in.detach().clone()
            captured["z"] = z_in.detach().clone()
            captured["dino_context"] = dino_context.detach().clone()
            captured["force_drop_ids"] = force_drop_ids.detach().clone()
            out = torch.zeros(x_in.shape[0], x_in.shape[1], 3)
            out[:2] = 2.0
            out[2:] = 0.5
            return out

        model.forward = fake_forward
        out = model.forward_with_cfg(x, t, z, cfg_scale=1.5, dino_context=dino_context)

        self.assertEqual(out.shape, x.shape)
        self.assertEqual(captured["x"].shape[0], 4)
        torch.testing.assert_close(captured["force_drop_ids"], torch.zeros(4, dtype=torch.long))
        torch.testing.assert_close(captured["x"][:2], x)
        torch.testing.assert_close(captured["x"][2:], x)
        torch.testing.assert_close(captured["t"][:2], t)
        torch.testing.assert_close(captured["t"][2:], t)
        torch.testing.assert_close(captured["z"][:2], z)
        expected_null_z = model.z_embedder.uncondition.unsqueeze(0).expand(2, -1, -1)
        torch.testing.assert_close(captured["z"][2:], expected_null_z)
        torch.testing.assert_close(captured["dino_context"][:2], dino_context)
        expected_null_dino = model.null_dino_token.expand(2, dino_context.shape[1], -1)
        torch.testing.assert_close(captured["dino_context"][2:], expected_null_dino)
        torch.testing.assert_close(out, torch.full_like(out, 2.75))

    def test_train_time_force_drop_ids_apply_to_qformer_and_dino_together(self):
        model = make_dit(
            condition_injection="prefix",
            use_dino_cross_attn=True,
            class_dropout_prob=0.1,
        )
        model.train()
        z = torch.randn(2, 5, 32)
        dino_context = torch.randn(2, 7, 32)
        force_drop_ids = torch.tensor([0, 1])

        dropped_z, dropped_dino = model.apply_condition_dropout(
            z,
            dino_context=dino_context,
            force_drop_ids=force_drop_ids,
        )

        torch.testing.assert_close(dropped_z[0], z[0])
        torch.testing.assert_close(dropped_dino[0], dino_context[0])
        torch.testing.assert_close(dropped_z[1], model.z_embedder.uncondition)
        torch.testing.assert_close(dropped_dino[1], model.null_dino_token.expand(1, 7, -1)[0])


class ActionModelWrapperTest(unittest.TestCase):
    def test_action_model_forwards_dino_context_to_dit(self):
        model = ActionModel(
            action_hidden_dim=32,
            model_type="DiT-S",
            in_channels=3,
            future_action_window_size=3,
            past_action_window_size=0,
            diffusion_steps=10,
            condition_injection="prefix",
            use_dino_cross_attn=True,
            dino_cross_attn_interval=1,
            dino_cross_attn_target="action_tokens",
            dino_cross_attn_start_layer=0,
            dino_cross_attn_end_layer=None,
            cfg_null_dino="learnable_token",
            class_dropout_prob=0.0,
            token_size_override=32,
            depth_override=2,
            num_heads_override=4,
        )
        gt_action = torch.randn(2, 4, 3)
        z = torch.randn(2, 5, 32)
        dino_context = torch.randn(2, 7, 32)

        noise_pred, noise, timestep = model(gt_action, z, dino_context=dino_context)

        self.assertEqual(noise_pred.shape, gt_action.shape)
        self.assertEqual(noise.shape, gt_action.shape)
        self.assertEqual(timestep.shape, (2,))


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run the new tests and confirm they fail for missing Phase 2 symbols/signatures**

Run:

```bash
/remote-home/share/chenglong/conda/bin/conda run -n internvla-m1 python -m pytest tests/model/test_phase2_dit_condition_injection.py -q
```

Expected: FAIL. The first expected failure is an import/signature failure such as `cannot import name 'DinoCrossAttention'` or `DiT.__init__() got an unexpected keyword argument 'condition_injection'`.

- [ ] **Step 3: Commit the failing tests**

Run:

```bash
git add tests/model/test_phase2_dit_condition_injection.py
git commit -m "test: cover phase2 dit condition injection"
```

---

## Task 2: Implement Modular DiT Condition Injection

**Files:**
- Modify: `InternVLA/model/modules/action_model/DiT_modules/models.py`
- Test: `tests/model/test_phase2_dit_condition_injection.py`

- [ ] **Step 1: Add validation constants and `AdaLNCondition`**

In `InternVLA/model/modules/action_model/DiT_modules/models.py`, after `modulate()`, add:

```python
VALID_CONDITION_INJECTIONS = {"prefix", "adaln"}
VALID_DINO_CROSS_ATTN_TARGETS = {"action_tokens", "all_tokens"}
VALID_CFG_NULL_DINO = {"learnable_token"}


class AdaLNCondition(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.proj = nn.Linear(hidden_size, hidden_size)

    def forward(self, z):
        return self.proj(z.mean(dim=1))
```

- [ ] **Step 2: Add `DinoCrossAttention`**

In the same file, after `CrossAttention`, add this module:

```python
class DinoCrossAttention(nn.Module):
    def __init__(self, hidden_size, num_heads, target="action_tokens", **block_kwargs):
        super().__init__()
        if target not in VALID_DINO_CROSS_ATTN_TARGETS:
            raise ValueError(
                f"dino_cross_attn_target must be one of {sorted(VALID_DINO_CROSS_ATTN_TARGETS)}, got {target!r}"
            )
        self.target = target
        self.norm = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.attention = CrossAttention(hidden_size, num_heads=num_heads, **block_kwargs)

    def forward(
        self,
        x,
        dino_context,
        prefix_token_count,
        shift=None,
        scale=None,
        gate=None,
    ):
        if dino_context is None:
            raise ValueError("dino_context is required when DINO cross-attention is enabled")

        target_start = 0 if self.target == "all_tokens" else prefix_token_count
        if target_start < 0 or target_start > x.shape[1]:
            raise ValueError(f"prefix_token_count={prefix_token_count} is invalid for sequence length {x.shape[1]}")

        prefix = x[:, :target_start]
        target = x[:, target_start:]
        target_norm = self.norm(target)
        if shift is not None and scale is not None:
            target_norm = modulate(target_norm, shift.unsqueeze(1), scale.unsqueeze(1))

        update = self.attention(target_norm, context=dino_context)
        if gate is not None:
            update = gate.unsqueeze(1) * update
        target = target + update
        return torch.cat([prefix, target], dim=1) if target_start > 0 else target
```

- [ ] **Step 3: Replace `DiTBlock` with a configurable block**

Replace the current `DiTBlock` class with:

```python
class DiTBlock(nn.Module):
    """
    DiT block with mandatory self-attention, optional DINO cross-attention, and MLP.
    Prefix mode uses plain residual blocks. adaLN mode modulates self-attn, DINO cross-attn, and MLP.
    """

    def __init__(
        self,
        hidden_size,
        num_heads,
        mlp_ratio=4.0,
        use_dino_cross_attn=False,
        dino_cross_attn_target="action_tokens",
        use_adaln=False,
        **block_kwargs,
    ):
        super().__init__()
        self.use_adaln = use_adaln
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.attn = Attention(hidden_size, num_heads=num_heads, qkv_bias=True, **block_kwargs)
        self.dino_cross_attn = (
            DinoCrossAttention(hidden_size, num_heads=num_heads, target=dino_cross_attn_target, **block_kwargs)
            if use_dino_cross_attn
            else None
        )
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        approx_gelu = lambda: nn.GELU(approximate="tanh")
        self.mlp = Mlp(in_features=hidden_size, hidden_features=mlp_hidden_dim, act_layer=approx_gelu, drop=0)
        if use_adaln:
            self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(hidden_size, 9 * hidden_size, bias=True))

    def forward(self, x, dino_context=None, prefix_token_count=0, adaln_condition=None):
        if self.use_adaln:
            if adaln_condition is None:
                raise ValueError("adaln_condition is required when condition_injection='adaln'")
            (
                shift_msa,
                scale_msa,
                gate_msa,
                shift_cross,
                scale_cross,
                gate_cross,
                shift_mlp,
                scale_mlp,
                gate_mlp,
            ) = self.adaLN_modulation(adaln_condition).chunk(9, dim=1)
            x = x + gate_msa.unsqueeze(1) * self.attn(
                modulate(self.norm1(x), shift_msa.unsqueeze(1), scale_msa.unsqueeze(1))
            )
            if self.dino_cross_attn is not None:
                x = self.dino_cross_attn(
                    x,
                    dino_context=dino_context,
                    prefix_token_count=prefix_token_count,
                    shift=shift_cross,
                    scale=scale_cross,
                    gate=gate_cross,
                )
            x = x + gate_mlp.unsqueeze(1) * self.mlp(
                modulate(self.norm2(x), shift_mlp.unsqueeze(1), scale_mlp.unsqueeze(1))
            )
            return x

        x = x + self.attn(self.norm1(x))
        if self.dino_cross_attn is not None:
            x = self.dino_cross_attn(x, dino_context=dino_context, prefix_token_count=prefix_token_count)
        x = x + self.mlp(self.norm2(x))
        return x
```

- [ ] **Step 4: Extend `DiT.__init__()`**

Add these parameters to `DiT.__init__()`:

```python
condition_injection="prefix",
use_dino_cross_attn=False,
dino_cross_attn_interval=1,
dino_cross_attn_target="action_tokens",
dino_cross_attn_start_layer=0,
dino_cross_attn_end_layer=None,
cfg_null_dino="learnable_token",
```

Inside `__init__()`, after existing core attributes, add:

```python
if condition_injection not in VALID_CONDITION_INJECTIONS:
    raise ValueError(f"condition_injection must be one of {sorted(VALID_CONDITION_INJECTIONS)}, got {condition_injection!r}")
if dino_cross_attn_target not in VALID_DINO_CROSS_ATTN_TARGETS:
    raise ValueError(
        f"dino_cross_attn_target must be one of {sorted(VALID_DINO_CROSS_ATTN_TARGETS)}, got {dino_cross_attn_target!r}"
    )
if cfg_null_dino not in VALID_CFG_NULL_DINO:
    raise ValueError(f"cfg_null_dino must be one of {sorted(VALID_CFG_NULL_DINO)}, got {cfg_null_dino!r}")
if dino_cross_attn_interval < 1:
    raise ValueError("dino_cross_attn_interval must be >= 1")

self.token_size = token_size
self.condition_injection = condition_injection
self.use_dino_cross_attn = use_dino_cross_attn
self.dino_cross_attn_interval = dino_cross_attn_interval
self.dino_cross_attn_target = dino_cross_attn_target
self.dino_cross_attn_start_layer = dino_cross_attn_start_layer
self.dino_cross_attn_end_layer = depth if dino_cross_attn_end_layer is None else dino_cross_attn_end_layer
self.cfg_null_dino = cfg_null_dino
self.action_token_count = future_action_window_size + past_action_window_size + 1
self.prefix_token_count = n_conditon_token if condition_injection == "prefix" else 0
```

Replace the existing positional embedding initialization with:

```python
self.positional_embedding = nn.Parameter(
    scale * torch.randn(self.prefix_token_count + self.action_token_count, token_size)
)
```

After `self.z_embedder`, add:

```python
self.adaln_condition = AdaLNCondition(token_size) if condition_injection == "adaln" else None
if use_dino_cross_attn:
    self.null_dino_token = nn.Parameter(torch.empty(1, 1, token_size))
```

Replace block construction with:

```python
self.blocks = nn.ModuleList()
for layer_idx in range(depth):
    layer_uses_dino = (
        use_dino_cross_attn
        and self.dino_cross_attn_start_layer <= layer_idx < self.dino_cross_attn_end_layer
        and (layer_idx - self.dino_cross_attn_start_layer) % self.dino_cross_attn_interval == 0
    )
    self.blocks.append(
        DiTBlock(
            token_size,
            num_heads,
            mlp_ratio=mlp_ratio,
            use_dino_cross_attn=layer_uses_dino,
            dino_cross_attn_target=dino_cross_attn_target,
            use_adaln=condition_injection == "adaln",
        )
    )
```

- [ ] **Step 5: Update `DiT.initialize_weights()` for new parameters**

In `initialize_weights()`, after z embedder initialization, add:

```python
if hasattr(self, "null_dino_token"):
    nn.init.normal_(self.null_dino_token, std=0.02)
if self.adaln_condition is not None:
    nn.init.normal_(self.adaln_condition.proj.weight, std=0.02)
    nn.init.constant_(self.adaln_condition.proj.bias, 0)
for block in self.blocks:
    if hasattr(block, "adaLN_modulation"):
        nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(block.adaLN_modulation[-1].bias, 0)
```

- [ ] **Step 6: Add strict condition dropout helpers to `DiT`**

Inside `DiT`, add:

```python
def sample_condition_drop_ids(self, batch_size, device, force_drop_ids=None):
    if force_drop_ids is not None:
        return force_drop_ids.to(device=device, dtype=torch.long)
    if self.training and self.class_dropout_prob > 0:
        return (torch.rand(batch_size, device=device) < self.class_dropout_prob).long()
    return None

def apply_condition_dropout(self, z, dino_context=None, force_drop_ids=None):
    drop_ids = self.sample_condition_drop_ids(z.shape[0], z.device, force_drop_ids=force_drop_ids)
    if drop_ids is None:
        if self.use_dino_cross_attn and dino_context is None:
            raise ValueError("dino_context is required when DINO cross-attention is enabled")
        return z, dino_context

    if not hasattr(self.z_embedder, "uncondition"):
        raise ValueError("class_dropout_prob must be > 0 when condition dropout or CFG is used")

    dropped_z = self.z_embedder.token_drop(z, force_drop_ids=drop_ids)
    if not self.use_dino_cross_attn:
        return dropped_z, dino_context
    if dino_context is None:
        raise ValueError("dino_context is required when DINO cross-attention is enabled")
    if not hasattr(self, "null_dino_token"):
        raise ValueError("null DINO token is required for strict CFG")

    null_dino = self.null_dino_token.expand(z.shape[0], dino_context.shape[1], -1).to(
        dtype=dino_context.dtype,
        device=dino_context.device,
    )
    drop_mask = drop_ids.to(dtype=torch.bool).view(-1, 1, 1)
    dropped_dino = torch.where(drop_mask, null_dino, dino_context)
    return dropped_z, dropped_dino

def build_cfg_conditions(self, z, dino_context=None):
    if not hasattr(self.z_embedder, "uncondition"):
        raise ValueError("class_dropout_prob must be > 0 for classifier-free guidance")
    cond_z = z
    uncond_z = self.z_embedder.uncondition.unsqueeze(0).expand(z.shape[0], -1, -1).to(dtype=z.dtype, device=z.device)
    combined_z = torch.cat([cond_z, uncond_z], dim=0)

    if not self.use_dino_cross_attn:
        return combined_z, None
    if dino_context is None:
        raise ValueError("dino_context is required when DINO cross-attention is enabled")
    if not hasattr(self, "null_dino_token"):
        raise ValueError("null DINO token is required for strict CFG")
    null_dino = self.null_dino_token.expand(z.shape[0], dino_context.shape[1], -1).to(
        dtype=dino_context.dtype,
        device=dino_context.device,
    )
    combined_dino = torch.cat([dino_context, null_dino], dim=0)
    return combined_z, combined_dino
```

- [ ] **Step 7: Replace `DiT.forward()` and `forward_with_cfg()`**

Replace `DiT.forward()` with:

```python
def forward(self, x, t, z, dino_context=None, force_drop_ids=None):
    x = self.x_embedder(x)
    t = self.t_embedder(t)
    z, dino_context = self.apply_condition_dropout(z, dino_context=dino_context, force_drop_ids=force_drop_ids)

    if self.condition_injection == "prefix":
        z = self.z_embedder.linear(z)
        c = t.unsqueeze(1) + z
        x = torch.cat((c, x), dim=1)
        adaln_condition = None
    elif self.condition_injection == "adaln":
        adaln_condition = t + self.adaln_condition(z)
    else:
        raise ValueError(f"unsupported condition_injection={self.condition_injection!r}")

    x = x + self.positional_embedding
    for block in self.blocks:
        x = block(
            x,
            dino_context=dino_context,
            prefix_token_count=self.prefix_token_count,
            adaln_condition=adaln_condition,
        )
    x = self.final_layer(x)
    return x[:, self.prefix_token_count :, :]
```

Replace `DiT.forward_with_cfg()` with:

```python
def forward_with_cfg(self, x, t, z, cfg_scale, dino_context=None):
    combined_x = torch.cat([x, x], dim=0).to(next(self.x_embedder.parameters()).dtype)
    combined_t = torch.cat([t, t], dim=0)
    combined_z, combined_dino = self.build_cfg_conditions(z, dino_context=dino_context)
    force_keep = torch.zeros(combined_z.shape[0], device=combined_z.device, dtype=torch.long)
    model_out = self.forward(combined_x, combined_t, combined_z, dino_context=combined_dino, force_drop_ids=force_keep)
    eps, rest = model_out[:, :, : self.in_channels], model_out[:, :, self.in_channels :]
    cond_eps, uncond_eps = torch.split(eps, len(eps) // 2, dim=0)
    guided_eps = uncond_eps + cfg_scale * (cond_eps - uncond_eps)
    if rest.shape[-1] == 0:
        return guided_eps
    cond_rest, _ = torch.split(rest, len(rest) // 2, dim=0)
    return torch.cat([guided_eps, cond_rest], dim=2)
```

- [ ] **Step 8: Run the DiT-focused tests**

Run:

```bash
/remote-home/share/chenglong/conda/bin/conda run -n internvla-m1 python -m pytest tests/model/test_phase2_dit_condition_injection.py -q
```

Expected: only `ActionModelWrapperTest` may still fail because `ActionModel` has not been updated. The DiT and strict CFG tests should pass.

- [ ] **Step 9: Commit DiT internals**

Run:

```bash
git add InternVLA/model/modules/action_model/DiT_modules/models.py tests/model/test_phase2_dit_condition_injection.py
git commit -m "feat: add modular dit dino condition injection"
```

---

## Task 3: Plumb Phase 2 Config Through `ActionModel`

**Files:**
- Modify: `InternVLA/model/modules/action_model/DiTActionHeader.py`
- Test: `tests/model/test_phase2_dit_condition_injection.py`

- [ ] **Step 1: Extend `DiT_S`, `DiT_B`, and `DiT_L` with override hooks for tests**

Modify the preset functions:

```python
def DiT_S(**kwargs):
    depth = kwargs.pop("depth_override", 6)
    token_size = kwargs.pop("token_size_override", 384)
    num_heads = kwargs.pop("num_heads_override", 4)
    return DiT(depth=depth, token_size=token_size, num_heads=num_heads, **kwargs)


def DiT_B(**kwargs):
    depth = kwargs.pop("depth_override", 12)
    token_size = kwargs.pop("token_size_override", 768)
    num_heads = kwargs.pop("num_heads_override", 12)
    return DiT(depth=depth, token_size=token_size, num_heads=num_heads, **kwargs)


def DiT_L(**kwargs):
    depth = kwargs.pop("depth_override", 24)
    token_size = kwargs.pop("token_size_override", 1024)
    num_heads = kwargs.pop("num_heads_override", 16)
    return DiT(depth=depth, token_size=token_size, num_heads=num_heads, **kwargs)
```

- [ ] **Step 2: Extend `ActionModel.__init__()` signature**

Add these keyword parameters to `ActionModel.__init__()`:

```python
condition_injection="prefix",
use_dino_cross_attn=False,
dino_cross_attn_interval=1,
dino_cross_attn_target="action_tokens",
dino_cross_attn_start_layer=0,
dino_cross_attn_end_layer=None,
cfg_null_dino="learnable_token",
class_dropout_prob=0.1,
token_size_override=None,
depth_override=None,
num_heads_override=None,
```

Replace the `self.net = DiT_models[model_type](...)` call with:

```python
dit_kwargs = dict(
    in_channels=in_channels,
    class_dropout_prob=class_dropout_prob,
    learn_sigma=learn_sigma,
    future_action_window_size=future_action_window_size,
    past_action_window_size=past_action_window_size,
    condition_injection=condition_injection,
    use_dino_cross_attn=use_dino_cross_attn,
    dino_cross_attn_interval=dino_cross_attn_interval,
    dino_cross_attn_target=dino_cross_attn_target,
    dino_cross_attn_start_layer=dino_cross_attn_start_layer,
    dino_cross_attn_end_layer=dino_cross_attn_end_layer,
    cfg_null_dino=cfg_null_dino,
)
if token_size_override is not None:
    dit_kwargs["token_size_override"] = token_size_override
if depth_override is not None:
    dit_kwargs["depth_override"] = depth_override
if num_heads_override is not None:
    dit_kwargs["num_heads_override"] = num_heads_override
self.net = DiT_models[model_type](**dit_kwargs)
self.token_size = self.net.token_size
```

- [ ] **Step 3: Pass `dino_context` through `ActionModel.forward()`**

Change the signature and net call:

```python
def forward(self, gt_action, condition, dino_context=None, **kwargs):
    noise = torch.randn_like(gt_action)
    timestep = torch.randint(0, self.diffusion.num_timesteps, (gt_action.size(0),), device=gt_action.device)
    x_t = self.diffusion.q_sample(gt_action, timestep, noise)
    noise_pred = self.net(x_t, timestep, condition, dino_context=dino_context)
    assert noise_pred.shape == noise.shape == gt_action.shape
    return noise_pred, noise, timestep
```

- [ ] **Step 4: Read Phase 2 fields in `get_action_model()`**

In `get_action_model()`, add:

```python
condition_injection = getattr(action_model_cfg, "condition_injection", "prefix")
use_dino_cross_attn = getattr(action_model_cfg, "use_dino_cross_attn", False)
dino_cross_attn_interval = getattr(action_model_cfg, "dino_cross_attn_interval", 1)
dino_cross_attn_target = getattr(action_model_cfg, "dino_cross_attn_target", "action_tokens")
dino_cross_attn_start_layer = getattr(action_model_cfg, "dino_cross_attn_start_layer", 0)
dino_cross_attn_end_layer = getattr(action_model_cfg, "dino_cross_attn_end_layer", None)
cfg_null_dino = getattr(action_model_cfg, "cfg_null_dino", "learnable_token")
```

Pass them into `ActionModel(...)`.

- [ ] **Step 5: Run action model wrapper test**

Run:

```bash
/remote-home/share/chenglong/conda/bin/conda run -n internvla-m1 python -m pytest tests/model/test_phase2_dit_condition_injection.py::ActionModelWrapperTest -q
```

Expected: PASS.

- [ ] **Step 6: Run all Phase 2 DiT tests**

Run:

```bash
/remote-home/share/chenglong/conda/bin/conda run -n internvla-m1 python -m pytest tests/model/test_phase2_dit_condition_injection.py -q
```

Expected: PASS.

- [ ] **Step 7: Commit ActionModel plumbing**

Run:

```bash
git add InternVLA/model/modules/action_model/DiTActionHeader.py tests/model/test_phase2_dit_condition_injection.py
git commit -m "feat: plumb phase2 condition config through action model"
```

---

## Task 4: Route DINO Context in `InternVLA_M1`

**Files:**
- Modify: `InternVLA/model/framework/M1.py`
- Test: existing import/compile checks plus Phase 2 DiT tests

- [ ] **Step 1: Add Phase 2 routing attributes in `InternVLA_M1.__init__()`**

After `self.action_model = get_action_model(config=self.config)`, add:

```python
self.use_dino_cross_attn = getattr(self.config.framework.action_model, "use_dino_cross_attn", False)
```

Replace the unconditional `self.dino_pro = ...` block with:

```python
self.dino_pro = nn.Linear(
    in_features=self.dino_encoder.num_channels,
    out_features=self.qwen_vl_interface.model.config.hidden_size,
)
if self.use_dino_cross_attn:
    self.dino_to_dit_proj = nn.Linear(
        in_features=self.dino_encoder.num_channels,
        out_features=self.action_model.net.token_size,
    )
```

- [ ] **Step 2: Add a helper to build action conditions**

Inside `InternVLA_M1`, before `forward()`, add:

```python
def _build_action_condition(self, qwenvl_hidden_states, dino_features, batch_size):
    dino_tokens = dino_features.reshape(batch_size, -1, dino_features.shape[-1])
    start_layer = self.config.framework.layer_qformer.qformer_start_layer
    end_layer = self.config.framework.layer_qformer.qformer_end_layer
    condition_features = qwenvl_hidden_states[start_layer:end_layer]

    if self.use_dino_cross_attn:
        action_condition = self.layer_qformer(list(condition_features))
        dino_context = self.dino_to_dit_proj(dino_tokens)
        return action_condition, dino_context

    dino_encoded_features = self.dino_pro(dino_tokens)
    cat_conditions = []
    for layer_features in condition_features:
        layer_features = torch.cat([layer_features, dino_encoded_features], dim=1)
        cat_conditions.append(layer_features)
    action_condition = self.layer_qformer(cat_conditions)
    return action_condition, None
```

- [ ] **Step 3: Use the helper in `forward()`**

Replace the current DINO projection and QFormer concatenation block in `forward()` with:

```python
image_tensors = self.dino_encoder.prepare_dino_input(batch_images)
B = len(batch_images)
dino_features = self.dino_encoder(image_tensors)
action_condition, dino_context = self._build_action_condition(
    qwenvl_outputs.hidden_states,
    dino_features,
    batch_size=B,
)
```

After `action_condition = action_condition.repeat(...)`, add:

```python
if dino_context is not None:
    dino_context = dino_context.repeat(repeated_diffusion_steps, 1, 1)
```

Replace the action model call:

```python
noise_pred, noise, timestep = self.action_model(actions_repeated, action_condition, dino_context=dino_context)
```

- [ ] **Step 4: Use the helper in `predict_action()`**

Replace the inference DINO projection and QFormer concatenation block with:

```python
B = len(batch_images)
image_tensors = self.dino_encoder.prepare_dino_input(batch_images)
dino_features = self.dino_encoder(image_tensors)
action_condition_feature, dino_context = self._build_action_condition(
    qwenvl_outputs.hidden_states,
    dino_features,
    batch_size=B,
)
```

- [ ] **Step 5: Move CFG duplication out of `predict_action()`**

Replace the whole `if using_cfg:` block in `predict_action()` with:

```python
if using_cfg:
    model_kwargs = dict(
        z=action_condition_feature,
        dino_context=dino_context,
        cfg_scale=cfg_scale,
    )
    sample_fn = self.action_model.net.forward_with_cfg
else:
    model_kwargs = dict(z=action_condition_feature, dino_context=dino_context)
    sample_fn = self.action_model.net.forward
```

Do not concatenate `noise` with itself in `M1.predict_action()`. `DiT.forward_with_cfg()` now handles the internal conditional/unconditional batch and returns a batch with the original size.

- [ ] **Step 6: Compile touched model files**

Run:

```bash
/remote-home/share/chenglong/conda/bin/conda run -n internvla-m1 python -m compileall \
  InternVLA/model/framework/M1.py \
  InternVLA/model/modules/action_model/DiTActionHeader.py \
  InternVLA/model/modules/action_model/DiT_modules/models.py
```

Expected: command exits 0.

- [ ] **Step 7: Re-run Phase 2 DiT tests**

Run:

```bash
/remote-home/share/chenglong/conda/bin/conda run -n internvla-m1 python -m pytest tests/model/test_phase2_dit_condition_injection.py -q
```

Expected: PASS.

- [ ] **Step 8: Commit M1 routing**

Run:

```bash
git add InternVLA/model/framework/M1.py
git commit -m "feat: route dino context from m1 to dit"
```

---

## Task 5: Add Baseline-Default Config Fields

**Files:**
- Modify: `InternVLA/config/training/internvla_cotrain_custom.yaml`
- Modify: `InternVLA/config/training/internvla_cotrain_libero.yaml`
- Modify: `InternVLA/config/training/internvla_cotrain_oxe.yaml`
- Modify: `InternVLA/config/training/internvla_cotrain_sim_demo.yaml`

- [ ] **Step 1: Add Phase 2 fields under every `framework.action_model`**

In each listed YAML, under:

```yaml
  action_model:
    action_model_type: DiT-B
    action_hidden_dim: 768
```

add:

```yaml
    condition_injection: prefix
    use_dino_cross_attn: false
    dino_cross_attn_interval: 2
    dino_cross_attn_target: action_tokens
    dino_cross_attn_start_layer: 0
    dino_cross_attn_end_layer: null
    cfg_null_dino: learnable_token
```

This keeps the default config on the current baseline path. B is enabled by changing `use_dino_cross_attn: true`; C is enabled by also changing `condition_injection: adaln`.

- [ ] **Step 2: Confirm config fields are present**

Run:

```bash
rg -n "condition_injection|use_dino_cross_attn|cfg_null_dino" InternVLA/config/training/*.yaml
```

Expected: each of the four training YAMLs contains all three key fields.

- [ ] **Step 3: Commit config defaults**

Run:

```bash
git add InternVLA/config/training/*.yaml
git commit -m "config: add phase2 condition injection defaults"
```

---

## Task 6: Full Verification and Bug Review

**Files:**
- Read/verify only unless a test exposes a bug.

- [ ] **Step 1: Run focused model tests**

Run:

```bash
/remote-home/share/chenglong/conda/bin/conda run -n internvla-m1 python -m pytest tests/model -q
```

Expected: PASS.

- [ ] **Step 2: Run compile check for all touched code paths**

Run:

```bash
/remote-home/share/chenglong/conda/bin/conda run -n internvla-m1 python -m compileall \
  InternVLA/model/framework \
  InternVLA/model/modules/action_model \
  InternVLA/model/modules/projector \
  InternVLA/model/modules/dino_model
```

Expected: command exits 0.

- [ ] **Step 3: Review actual diff for design drift**

Run:

```bash
git diff HEAD~5..HEAD -- \
  InternVLA/model/framework/M1.py \
  InternVLA/model/modules/action_model/DiTActionHeader.py \
  InternVLA/model/modules/action_model/DiT_modules/models.py \
  tests/model/test_phase2_dit_condition_injection.py \
  InternVLA/config/training
```

Check these concrete points:

- `DiTCrossAttn` is still not registered in `DiT_models`.
- `condition_injection="prefix"` does not use adaLN.
- `condition_injection="adaln"` does not concatenate prefix tokens.
- `use_dino_cross_attn=true` requires `dino_context`.
- `M1.py` sends DINO to QFormer only when `use_dino_cross_attn=false`.
- `M1.predict_action()` does not duplicate noise for CFG.
- `DiT.forward_with_cfg()` builds null QFormer and null DINO internally.

- [ ] **Step 4: Run git status**

Run:

```bash
git status --short
```

Expected: clean working tree. If not clean, either commit the final fix or explicitly list the remaining uncommitted files.

---

## Execution Notes

- Do not change dataloaders, action normalization, diffusion loss, prompts, Qwen interface, or DINO freeze behavior.
- Do not use the existing `DiTCrossAttn` alternating self/cross-attention model for B/C.
- Let invalid configs crash early with `ValueError`; do not silently fall back.
- Use `apply_patch` for source edits.
- Keep commits small and aligned with the tasks above.
