# AnchorVLA-traj Bridge V2 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the contact-query Anchor Bridge V2 and wire three action-expert injection variants: `replace`, `adaln`, and `cross_attn`.

**Architecture:** One shared `ContactAnchorBridgeV2` consumes QFormer tokens and robot state, optionally DINO context, and emits anchor tokens plus trajectory-supervised auxiliary predictions. M1 routes the same anchor tokens into DiT as replacement condition tokens, anchor AdaLN context, or anchor cross-attention context depending on config. DiT keeps existing QFormer prefix and DINO cross-attention paths strict and independent.

**Tech Stack:** PyTorch, timm transformer blocks, OmegaConf YAML config, unittest/pytest-compatible tests, existing InternVLA-M1 DiT action model.

---

## File Structure

- Modify `InternVLA/model/modules/projector/ContactAnchorBridge.py`: replace the v0 bridge internals with contact-query V2 blocks while keeping `get_contact_anchor_bridge()` as the factory.
- Modify `InternVLA/model/modules/action_model/DiT_modules/models.py`: add anchor AdaLN and anchor cross-attention support without merging anchor context into DINO context.
- Modify `InternVLA/model/modules/action_model/DiTActionHeader.py`: thread anchor context config and forward kwargs from `ActionModel` into `DiT`.
- Modify `InternVLA/model/framework/M1.py`: build anchor tokens once, compute auxiliary loss, and route `replace` / `adaln` / `cross_attn` contexts to the action model in training and inference.
- Modify `InternVLA/config/training/anchorvla_traj_libero_4suite.yaml`: make it the replace variant or keep it aligned with the replace YAML.
- Create `InternVLA/config/training/anchorvla_traj_libero_4suite_replace.yaml`.
- Create `InternVLA/config/training/anchorvla_traj_libero_4suite_adaln.yaml`.
- Create `InternVLA/config/training/anchorvla_traj_libero_4suite_cross_attn.yaml`.
- Create `scripts/anchorvla/count_anchorvla_params.py`: instantiate only `action_model` and `contact_anchor_bridge`, then report bridge/action parameter ratio.
- Create `tests/model/test_anchor_bridge_v2.py`: bridge behavior and loss tests. `tests/` is ignored by `.gitignore`, so use `git add -f` for new tests.
- Modify `tests/model/test_phase2_dit_condition_injection.py`: add DiT anchor injection and CFG/dropout tests.
- Create `tests/model/test_anchorvla_m1_anchor_routing.py`: focused M1 routing tests using lightweight fake bridge/action modules.
- Modify `docs/AnchorVLA-M1/implementation_notes.md`: record actual parameter ratio and verification results after they are measured.
- Modify `docs/AnchorVLA-M1/anchor_injection_variants.md`: record final config names and strict routing behavior.
- Modify `AGENTS.md`: add only durable verified conclusions after implementation checks pass.

## Task 1: Add Contact Anchor Bridge V2 Tests

**Files:**
- Create: `tests/model/test_anchor_bridge_v2.py`

- [ ] **Step 1: Write failing bridge tests**

Create `tests/model/test_anchor_bridge_v2.py` with:

```python
import unittest

import torch

from InternVLA.model.modules.projector.ContactAnchorBridge import ContactAnchorBridgeV2


def make_targets(batch_size):
    return {
        "phase": torch.tensor([0, 2][:batch_size]),
        "distance_to_event": torch.linspace(0.1, 0.2, batch_size),
        "approach_direction": torch.nn.functional.normalize(torch.randn(batch_size, 3), dim=-1),
        "waypoint_delta": torch.randn(batch_size, 3),
        "phase_valid_mask": torch.ones(batch_size, dtype=torch.bool),
        "distance_valid_mask": torch.ones(batch_size, dtype=torch.bool),
        "approach_valid_mask": torch.ones(batch_size, dtype=torch.bool),
        "waypoint_valid_mask": torch.ones(batch_size, dtype=torch.bool),
    }


class ContactAnchorBridgeV2Test(unittest.TestCase):
    def test_contact_query_bridge_outputs_anchor_tokens_and_aux_predictions(self):
        torch.manual_seed(0)
        bridge = ContactAnchorBridgeV2(
            hidden_dim=32,
            state_dim=8,
            num_anchor_queries=5,
            num_layers=2,
            num_heads=4,
            mlp_ratio=2.0,
            dropout=0.0,
            use_dino_cross_attn=False,
            injection_variant="replace",
        )
        qformer_tokens = torch.randn(2, 7, 32)
        state = torch.randn(2, 1, 8)

        anchor_tokens, predictions = bridge(qformer_tokens, state)

        self.assertEqual(anchor_tokens.shape, (2, 5, 32))
        self.assertEqual(predictions["phase_logits"].shape, (2, 4))
        self.assertEqual(predictions["distance"].shape, (2,))
        self.assertEqual(predictions["approach"].shape, (2, 3))
        self.assertEqual(predictions["waypoint_delta"].shape, (2, 3))
        self.assertTrue(torch.all(predictions["distance"] >= 0))
        torch.testing.assert_close(predictions["approach"].norm(dim=-1), torch.ones(2), atol=1e-5, rtol=1e-5)

    def test_masked_aux_loss_is_scalar_and_keeps_zero_count_losses_differentiable(self):
        torch.manual_seed(0)
        bridge = ContactAnchorBridgeV2(
            hidden_dim=32,
            state_dim=8,
            num_anchor_queries=5,
            num_layers=1,
            num_heads=4,
            mlp_ratio=2.0,
            dropout=0.0,
            use_dino_cross_attn=False,
            injection_variant="replace",
        )
        qformer_tokens = torch.randn(2, 7, 32)
        state = torch.randn(2, 8)
        _, predictions = bridge(qformer_tokens, state)
        targets = make_targets(batch_size=2)
        targets["distance_valid_mask"] = torch.zeros(2, dtype=torch.bool)

        losses = bridge.loss(predictions, targets)
        losses["anchor_loss"].backward()

        self.assertEqual(losses["anchor_loss"].ndim, 0)
        self.assertEqual(losses["anchor_distance_valid_count"].item(), 0)
        self.assertTrue(torch.isfinite(losses["anchor_loss"]))

    def test_bridge_dino_cross_attention_requires_dino_context_when_enabled(self):
        bridge = ContactAnchorBridgeV2(
            hidden_dim=32,
            state_dim=8,
            num_anchor_queries=5,
            num_layers=1,
            num_heads=4,
            mlp_ratio=2.0,
            dropout=0.0,
            use_dino_cross_attn=True,
            injection_variant="replace",
        )
        qformer_tokens = torch.randn(2, 7, 32)
        state = torch.randn(2, 8)

        with self.assertRaisesRegex(ValueError, "dino_context"):
            bridge(qformer_tokens, state)

    def test_invalid_state_width_fails_fast(self):
        bridge = ContactAnchorBridgeV2(
            hidden_dim=32,
            state_dim=8,
            num_anchor_queries=5,
            num_layers=1,
            num_heads=4,
            mlp_ratio=2.0,
            dropout=0.0,
            use_dino_cross_attn=False,
            injection_variant="replace",
        )

        with self.assertRaisesRegex(ValueError, "state_dim=8"):
            bridge(torch.randn(2, 7, 32), torch.randn(2, 9))

    def test_invalid_injection_variant_fails_fast(self):
        with self.assertRaisesRegex(ValueError, "injection_variant"):
            ContactAnchorBridgeV2(
                hidden_dim=32,
                state_dim=8,
                num_anchor_queries=5,
                num_layers=1,
                num_heads=4,
                mlp_ratio=2.0,
                dropout=0.0,
                use_dino_cross_attn=False,
                injection_variant="bad_variant",
            )


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run tests and verify they fail for the expected reason**

Run:

```bash
python3 -m pytest tests/model/test_anchor_bridge_v2.py -q
```

Expected: FAIL because `ContactAnchorBridgeV2` is not defined in `ContactAnchorBridge.py`.

- [ ] **Step 3: Commit only the failing tests**

Run:

```bash
git add -f tests/model/test_anchor_bridge_v2.py
git commit -m "test: specify contact anchor bridge v2 behavior"
```

Expected: commit succeeds and `git status --short` only shows pre-existing local files such as `conda`, plus intentional edits made after this task.

## Task 2: Implement Contact Anchor Bridge V2

**Files:**
- Modify: `InternVLA/model/modules/projector/ContactAnchorBridge.py`

- [ ] **Step 1: Add V2 building blocks**

In `InternVLA/model/modules/projector/ContactAnchorBridge.py`, add these constants and helper modules above `ContactAnchorBridge`:

```python
VALID_ANCHOR_INJECTION_VARIANTS = {"replace", "adaln", "cross_attn"}


def _modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class ContactCrossAttention(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int, dropout: float = 0.0):
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError(f"hidden_dim={hidden_dim} must be divisible by num_heads={num_heads}")
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.q = nn.Linear(hidden_dim, hidden_dim)
        self.kv = nn.Linear(hidden_dim, hidden_dim * 2)
        self.attn_drop = nn.Dropout(dropout)
        self.proj = nn.Linear(hidden_dim, hidden_dim)
        self.proj_drop = nn.Dropout(dropout)

    def forward(self, query: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        if query.ndim != 3 or context.ndim != 3:
            raise ValueError(f"query/context must be 3D, got query={query.shape}, context={context.shape}")
        batch, query_len, hidden_dim = query.shape
        context_len = context.shape[1]
        q = self.q(query).reshape(batch, query_len, self.num_heads, self.head_dim).transpose(1, 2)
        kv = self.kv(context).reshape(batch, context_len, 2, self.num_heads, self.head_dim)
        kv = kv.permute(2, 0, 3, 1, 4)
        k, v = kv.unbind(0)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = self.attn_drop(attn.softmax(dim=-1))
        out = (attn @ v).transpose(1, 2).reshape(batch, query_len, hidden_dim)
        return self.proj_drop(self.proj(out))


class ContactQueryBlock(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        mlp_ratio: float,
        dropout: float,
        use_dino_cross_attn: bool,
    ):
        super().__init__()
        self.use_dino_cross_attn = use_dino_cross_attn
        self.norm_self = nn.LayerNorm(hidden_dim)
        self.self_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm_qformer = nn.LayerNorm(hidden_dim)
        self.qformer_cross_attn = ContactCrossAttention(hidden_dim, num_heads, dropout=dropout)
        self.norm_dino = nn.LayerNorm(hidden_dim)
        self.dino_cross_attn = (
            ContactCrossAttention(hidden_dim, num_heads, dropout=dropout) if use_dino_cross_attn else None
        )
        self.dino_gate = nn.Sequential(nn.SiLU(), nn.Linear(hidden_dim, hidden_dim)) if use_dino_cross_attn else None
        self.norm_mlp = nn.LayerNorm(hidden_dim)
        mlp_hidden_dim = int(hidden_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, mlp_hidden_dim),
            nn.GELU(approximate="tanh"),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden_dim, hidden_dim),
            nn.Dropout(dropout),
        )
        self.state_modulation = nn.Sequential(nn.SiLU(), nn.Linear(hidden_dim, 6 * hidden_dim))

    def forward(
        self,
        anchors: torch.Tensor,
        qformer_tokens: torch.Tensor,
        state_condition: torch.Tensor,
        dino_context: torch.Tensor | None,
    ) -> torch.Tensor:
        shift_self, scale_self, shift_qformer, scale_qformer, shift_mlp, scale_mlp = self.state_modulation(
            state_condition
        ).chunk(6, dim=-1)

        self_attn_input = _modulate(self.norm_self(anchors), shift_self, scale_self)
        self_update, _ = self.self_attn(self_attn_input, self_attn_input, self_attn_input, need_weights=False)
        anchors = anchors + self_update

        qformer_query = _modulate(self.norm_qformer(anchors), shift_qformer, scale_qformer)
        anchors = anchors + self.qformer_cross_attn(qformer_query, context=qformer_tokens)

        if self.dino_cross_attn is not None:
            if dino_context is None:
                raise ValueError("dino_context is required when bridge DINO cross-attention is enabled")
            dino_update = self.dino_cross_attn(self.norm_dino(anchors), context=dino_context)
            dino_gate = torch.sigmoid(self.dino_gate(state_condition)).unsqueeze(1)
            anchors = anchors + dino_gate * dino_update

        anchors = anchors + self.mlp(_modulate(self.norm_mlp(anchors), shift_mlp, scale_mlp))
        return anchors
```

- [ ] **Step 2: Add `ContactAnchorBridgeV2`**

Add this class below `ContactQueryBlock`:

```python
class ContactAnchorBridgeV2(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        state_dim: int = 8,
        num_anchor_queries: int = 64,
        num_layers: int = 4,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        use_dino_cross_attn: bool = False,
        injection_variant: str = "replace",
        loss_weights: ContactAnchorBridgeLossWeights | None = None,
    ):
        super().__init__()
        if injection_variant not in VALID_ANCHOR_INJECTION_VARIANTS:
            raise ValueError(
                f"injection_variant must be one of {sorted(VALID_ANCHOR_INJECTION_VARIANTS)}, "
                f"got {injection_variant!r}"
            )
        if num_anchor_queries < 1:
            raise ValueError("num_anchor_queries must be >= 1")
        self.hidden_dim = hidden_dim
        self.state_dim = state_dim
        self.num_anchor_queries = num_anchor_queries
        self.injection_variant = injection_variant
        self.use_dino_cross_attn = use_dino_cross_attn
        self.loss_weights = loss_weights or ContactAnchorBridgeLossWeights()

        self.anchor_queries = nn.Parameter(torch.empty(num_anchor_queries, hidden_dim))
        self.qformer_norm = nn.LayerNorm(hidden_dim)
        self.dino_norm = nn.LayerNorm(hidden_dim)
        self.state_proj = nn.Sequential(
            nn.LayerNorm(state_dim),
            nn.Linear(state_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.blocks = nn.ModuleList(
            [
                ContactQueryBlock(
                    hidden_dim=hidden_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                    use_dino_cross_attn=use_dino_cross_attn,
                )
                for _ in range(num_layers)
            ]
        )
        self.output_norm = nn.LayerNorm(hidden_dim)
        self.phase_head = nn.Linear(hidden_dim, 4)
        self.distance_head = nn.Linear(hidden_dim, 1)
        self.approach_head = nn.Linear(hidden_dim, 3)
        self.waypoint_head = nn.Linear(hidden_dim, 3)
        nn.init.normal_(self.anchor_queries, std=0.02)

    def _normalize_state(self, state: torch.Tensor) -> torch.Tensor:
        if state.ndim == 3:
            if state.shape[1] != 1:
                raise ValueError(f"state with 3 dims must have shape [B, 1, D], got {state.shape}")
            state = state[:, 0]
        if state.ndim != 2:
            raise ValueError(f"state must be [B, D] or [B, 1, D], got {state.shape}")
        if state.shape[-1] != self.state_dim:
            raise ValueError(f"Expected state_dim={self.state_dim}, got {state.shape[-1]}")
        return state

    def forward(
        self,
        condition_tokens: torch.Tensor,
        state: torch.Tensor,
        dino_context: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if condition_tokens.ndim != 3:
            raise ValueError(f"condition_tokens must be [B, Q, D], got {condition_tokens.shape}")
        if condition_tokens.shape[-1] != self.hidden_dim:
            raise ValueError(f"Expected hidden_dim={self.hidden_dim}, got {condition_tokens.shape[-1]}")
        if self.use_dino_cross_attn and dino_context is None:
            raise ValueError("dino_context is required when bridge DINO cross-attention is enabled")
        state = self._normalize_state(state)
        state_condition = self.state_proj(state.to(dtype=condition_tokens.dtype))
        qformer_tokens = self.qformer_norm(condition_tokens)
        dino_tokens = self.dino_norm(dino_context) if dino_context is not None else None
        anchors = self.anchor_queries.unsqueeze(0).expand(condition_tokens.shape[0], -1, -1)
        anchors = anchors.to(dtype=condition_tokens.dtype, device=condition_tokens.device)

        for block in self.blocks:
            anchors = block(
                anchors=anchors,
                qformer_tokens=qformer_tokens,
                state_condition=state_condition,
                dino_context=dino_tokens,
            )

        anchor_tokens = self.output_norm(anchors)
        pooled = anchor_tokens.mean(dim=1)
        predictions = {
            "phase_logits": self.phase_head(pooled),
            "distance": F.softplus(self.distance_head(pooled)).squeeze(-1),
            "approach": F.normalize(self.approach_head(pooled), dim=-1),
            "waypoint_delta": self.waypoint_head(pooled),
        }
        return anchor_tokens, predictions
```

- [ ] **Step 3: Keep the loss implementation and make factory create V2**

Move the existing `loss()` method from `ContactAnchorBridge` onto `ContactAnchorBridgeV2`, or make `ContactAnchorBridgeV2` subclass a shared loss mixin. Update `get_contact_anchor_bridge()` so the default architecture is `contact_query`:

```python
def get_contact_anchor_bridge(config) -> ContactAnchorBridgeV2 | None:
    bridge_cfg = getattr(config.framework, "contact_anchor_bridge", None)
    if bridge_cfg is None or not bool(getattr(bridge_cfg, "enabled", False)):
        return None
    architecture = getattr(bridge_cfg, "architecture", "contact_query")
    if architecture != "contact_query":
        raise ValueError(f"Unsupported contact_anchor_bridge.architecture={architecture!r}")
    return ContactAnchorBridgeV2(
        hidden_dim=int(getattr(bridge_cfg, "hidden_dim", config.framework.action_model.action_hidden_dim)),
        state_dim=int(getattr(bridge_cfg, "state_dim", 8)),
        num_anchor_queries=int(getattr(bridge_cfg, "num_anchor_queries", 64)),
        num_layers=int(getattr(bridge_cfg, "num_layers", 4)),
        num_heads=int(getattr(bridge_cfg, "num_heads", 8)),
        mlp_ratio=float(getattr(bridge_cfg, "mlp_ratio", 4.0)),
        dropout=float(getattr(bridge_cfg, "dropout", 0.0)),
        use_dino_cross_attn=bool(getattr(bridge_cfg, "use_dino_cross_attn", False)),
        injection_variant=str(getattr(bridge_cfg, "injection_variant", "replace")),
        loss_weights=_weights_from_config(bridge_cfg),
    )
```

- [ ] **Step 4: Run bridge tests**

Run:

```bash
python3 -m pytest tests/model/test_anchor_bridge_v2.py -q
```

Expected: PASS.

- [ ] **Step 5: Commit bridge implementation**

Run:

```bash
git add InternVLA/model/modules/projector/ContactAnchorBridge.py
git commit -m "feat: add contact query anchor bridge"
```

Expected: commit succeeds.

## Task 3: Add DiT Anchor Injection Tests

**Files:**
- Modify: `tests/model/test_phase2_dit_condition_injection.py`

- [ ] **Step 1: Extend `make_dit()` helper**

Add these keyword arguments to `make_dit()` in `tests/model/test_phase2_dit_condition_injection.py`:

```python
    use_anchor_adaln=False,
    use_anchor_cross_attn=False,
    anchor_cross_attn_target="action_tokens",
```

Pass them into `DiT(...)`:

```python
        use_anchor_adaln=use_anchor_adaln,
        use_anchor_cross_attn=use_anchor_cross_attn,
        anchor_cross_attn_interval=1,
        anchor_cross_attn_target=anchor_cross_attn_target,
        anchor_cross_attn_start_layer=0,
        anchor_cross_attn_end_layer=None,
```

- [ ] **Step 2: Add failing anchor injection tests**

Append these tests before `ActionModelWrapperTest`:

```python
class AnchorInjectionTest(unittest.TestCase):
    def test_prefix_with_anchor_adaln_keeps_qformer_prefix_tokens(self):
        model = make_dit(condition_injection="prefix", use_anchor_adaln=True)
        x = torch.randn(2, 4, 3)
        t = torch.tensor([1, 2])
        z = torch.randn(2, 5, 32)
        anchor_adaln_context = torch.randn(2, 32)

        out = model(x, t, z, anchor_adaln_context=anchor_adaln_context)

        self.assertEqual(out.shape, x.shape)
        self.assertEqual(model.prefix_token_count, 5)
        self.assertEqual(model.positional_embedding.shape[0], 9)

    def test_anchor_adaln_requires_context(self):
        model = make_dit(condition_injection="prefix", use_anchor_adaln=True)
        x = torch.randn(2, 4, 3)
        t = torch.tensor([1, 2])
        z = torch.randn(2, 5, 32)

        with self.assertRaisesRegex(ValueError, "anchor_adaln_context"):
            model(x, t, z)

    def test_anchor_cross_attention_requires_context(self):
        model = make_dit(condition_injection="prefix", use_anchor_cross_attn=True)
        x = torch.randn(2, 4, 3)
        t = torch.tensor([1, 2])
        z = torch.randn(2, 5, 32)

        with self.assertRaisesRegex(ValueError, "anchor_cross_attn_context"):
            model(x, t, z)

    def test_anchor_cross_attention_shape_and_prefix_count(self):
        model = make_dit(condition_injection="prefix", use_anchor_cross_attn=True)
        x = torch.randn(2, 4, 3)
        t = torch.tensor([1, 2])
        z = torch.randn(2, 5, 32)
        anchor_context = torch.randn(2, 6, 32)

        out = model(x, t, z, anchor_cross_attn_context=anchor_context)

        self.assertEqual(out.shape, x.shape)
        self.assertEqual(model.prefix_token_count, 5)

    def test_anchor_contexts_follow_cfg_null_contexts(self):
        model = make_dit(
            condition_injection="prefix",
            use_anchor_adaln=True,
            use_anchor_cross_attn=True,
            class_dropout_prob=0.1,
        )
        x = torch.randn(2, 4, 3)
        t = torch.tensor([1, 2])
        z = torch.randn(2, 5, 32)
        anchor_adaln_context = torch.randn(2, 32)
        anchor_cross_attn_context = torch.randn(2, 6, 32)
        captured = {}

        def fake_forward(
            x_in,
            t_in,
            z_in,
            dino_context=None,
            anchor_adaln_context=None,
            anchor_cross_attn_context=None,
            force_drop_ids=None,
        ):
            captured["anchor_adaln_context"] = anchor_adaln_context.detach().clone()
            captured["anchor_cross_attn_context"] = anchor_cross_attn_context.detach().clone()
            captured["force_drop_ids"] = force_drop_ids.detach().clone()
            out = torch.zeros(x_in.shape[0], x_in.shape[1], 3)
            out[:2] = 2.0
            out[2:] = 0.5
            return out

        model.forward = fake_forward
        out = model.forward_with_cfg(
            x,
            t,
            z,
            cfg_scale=1.5,
            anchor_adaln_context=anchor_adaln_context,
            anchor_cross_attn_context=anchor_cross_attn_context,
        )

        torch.testing.assert_close(captured["force_drop_ids"], torch.zeros(4, dtype=torch.long))
        torch.testing.assert_close(captured["anchor_adaln_context"][:2], anchor_adaln_context)
        torch.testing.assert_close(
            captured["anchor_adaln_context"][2:],
            model.null_anchor_adaln.expand(2, -1),
        )
        torch.testing.assert_close(captured["anchor_cross_attn_context"][:2], anchor_cross_attn_context)
        expected_null_anchor = model.null_anchor_cross_attn.expand(2, 6, -1)
        torch.testing.assert_close(captured["anchor_cross_attn_context"][2:], expected_null_anchor)
        torch.testing.assert_close(out, torch.full_like(out, 2.75))
```

- [ ] **Step 3: Run tests and verify they fail for anchor args**

Run:

```bash
python3 -m pytest tests/model/test_phase2_dit_condition_injection.py -q
```

Expected: FAIL because `DiT.__init__()` does not accept `use_anchor_adaln` or `use_anchor_cross_attn`.

- [ ] **Step 4: Commit failing DiT tests**

Run:

```bash
git add tests/model/test_phase2_dit_condition_injection.py
git commit -m "test: specify dit anchor injection paths"
```

Expected: commit succeeds.

## Task 4: Extend DiT And ActionModel For Anchor Contexts

**Files:**
- Modify: `InternVLA/model/modules/action_model/DiT_modules/models.py`
- Modify: `InternVLA/model/modules/action_model/DiTActionHeader.py`

- [ ] **Step 1: Add anchor cross-attention support to DiT blocks**

In `models.py`, add:

```python
VALID_ANCHOR_CROSS_ATTN_TARGETS = {"action_tokens", "all_tokens"}
```

Update `DiTBlock.__init__()` signature with:

```python
        use_anchor_adaln=False,
        use_anchor_cross_attn=False,
        anchor_cross_attn_target="action_tokens",
```

Inside `DiTBlock.__init__()`, add:

```python
        self.use_anchor_adaln = use_anchor_adaln
        self.anchor_cross_attn = (
            DinoCrossAttention(hidden_size, num_heads=num_heads, target=anchor_cross_attn_target, **block_kwargs)
            if use_anchor_cross_attn
            else None
        )
        if use_anchor_adaln:
            if use_adaln:
                raise ValueError("use_anchor_adaln requires condition_injection='prefix'")
            self.anchor_adaLN_modulation = nn.Sequential(
                nn.SiLU(),
                nn.Linear(hidden_size, 6 * hidden_size, bias=True),
            )
```

Update `DiTBlock.forward()` signature:

```python
    def forward(
        self,
        x,
        dino_context=None,
        prefix_token_count=0,
        adaln_condition=None,
        anchor_adaln_condition=None,
        anchor_cross_attn_context=None,
    ):
```

In the non-`use_adaln` branch, replace the current self-attention block with:

```python
        if self.use_anchor_adaln:
            if anchor_adaln_condition is None:
                raise ValueError("anchor_adaln_context is required when anchor AdaLN is enabled")
            (
                shift_msa,
                scale_msa,
                gate_msa,
                shift_mlp,
                scale_mlp,
                gate_mlp,
            ) = self.anchor_adaLN_modulation(anchor_adaln_condition).chunk(6, dim=1)
            x = x + gate_msa.unsqueeze(1) * self.attn(
                modulate(self.norm1(x), shift_msa.unsqueeze(1), scale_msa.unsqueeze(1))
            )
        else:
            x = x + self.attn(self.norm1(x))
        if self.dino_cross_attn is not None:
            x = self.dino_cross_attn(x, dino_context=dino_context, prefix_token_count=prefix_token_count)
        if self.anchor_cross_attn is not None:
            x = self.anchor_cross_attn(
                x,
                dino_context=anchor_cross_attn_context,
                prefix_token_count=prefix_token_count,
            )
        if self.use_anchor_adaln:
            x = x + gate_mlp.unsqueeze(1) * self.mlp(
                modulate(self.norm2(x), shift_mlp.unsqueeze(1), scale_mlp.unsqueeze(1))
            )
        else:
            x = x + self.mlp(self.norm2(x))
        return x
```

- [ ] **Step 2: Add DiT constructor fields and null anchor contexts**

In `DiT.__init__()`, add parameters:

```python
        use_anchor_adaln=False,
        use_anchor_cross_attn=False,
        anchor_cross_attn_interval=1,
        anchor_cross_attn_target="action_tokens",
        anchor_cross_attn_start_layer=0,
        anchor_cross_attn_end_layer=None,
```

Add validation:

```python
        if use_anchor_adaln and condition_injection != "prefix":
            raise ValueError("use_anchor_adaln requires condition_injection='prefix'")
        if anchor_cross_attn_target not in VALID_ANCHOR_CROSS_ATTN_TARGETS:
            raise ValueError(
                f"anchor_cross_attn_target must be one of {sorted(VALID_ANCHOR_CROSS_ATTN_TARGETS)}, "
                f"got {anchor_cross_attn_target!r}"
            )
        if anchor_cross_attn_interval < 1:
            raise ValueError("anchor_cross_attn_interval must be >= 1")
```

Store fields:

```python
        self.use_anchor_adaln = use_anchor_adaln
        self.use_anchor_cross_attn = use_anchor_cross_attn
        self.anchor_cross_attn_interval = anchor_cross_attn_interval
        self.anchor_cross_attn_target = anchor_cross_attn_target
        self.anchor_cross_attn_start_layer = anchor_cross_attn_start_layer
        self.anchor_cross_attn_end_layer = depth if anchor_cross_attn_end_layer is None else anchor_cross_attn_end_layer
```

After DINO null token initialization:

```python
        if use_anchor_adaln:
            self.null_anchor_adaln = nn.Parameter(torch.empty(1, token_size))
        if use_anchor_cross_attn:
            self.null_anchor_cross_attn = nn.Parameter(torch.empty(1, 1, token_size))
```

In block construction:

```python
            layer_uses_anchor_cross = (
                use_anchor_cross_attn
                and self.anchor_cross_attn_start_layer <= layer_idx < self.anchor_cross_attn_end_layer
                and (layer_idx - self.anchor_cross_attn_start_layer) % self.anchor_cross_attn_interval == 0
            )
```

Pass to `DiTBlock(...)`:

```python
                    use_anchor_adaln=use_anchor_adaln,
                    use_anchor_cross_attn=layer_uses_anchor_cross,
                    anchor_cross_attn_target=anchor_cross_attn_target,
```

Initialize nulls and zero-initialize anchor AdaLN:

```python
        if hasattr(self, "null_anchor_adaln"):
            nn.init.normal_(self.null_anchor_adaln, std=0.02)
        if hasattr(self, "null_anchor_cross_attn"):
            nn.init.normal_(self.null_anchor_cross_attn, std=0.02)
        for block in self.blocks:
            if hasattr(block, "anchor_adaLN_modulation"):
                nn.init.constant_(block.anchor_adaLN_modulation[-1].weight, 0)
                nn.init.constant_(block.anchor_adaLN_modulation[-1].bias, 0)
```

- [ ] **Step 3: Extend dropout and CFG context builders**

Update `apply_condition_dropout()` signature and return values:

```python
    def apply_condition_dropout(
        self,
        z,
        dino_context=None,
        anchor_adaln_context=None,
        anchor_cross_attn_context=None,
        force_drop_ids=None,
    ):
```

When `drop_ids is None`, validate contexts and return all four values:

```python
            if self.use_anchor_adaln and anchor_adaln_context is None:
                raise ValueError("anchor_adaln_context is required when anchor AdaLN is enabled")
            if self.use_anchor_cross_attn and anchor_cross_attn_context is None:
                raise ValueError("anchor_cross_attn_context is required when anchor cross-attention is enabled")
            return z, dino_context, anchor_adaln_context, anchor_cross_attn_context
```

After DINO dropout handling, add:

```python
        dropped_anchor_adaln = anchor_adaln_context
        if self.use_anchor_adaln:
            if anchor_adaln_context is None:
                raise ValueError("anchor_adaln_context is required when anchor AdaLN is enabled")
            null_anchor_adaln = self.null_anchor_adaln.expand(z.shape[0], -1).to(
                dtype=anchor_adaln_context.dtype,
                device=anchor_adaln_context.device,
            )
            dropped_anchor_adaln = torch.where(drop_ids.view(-1, 1).bool(), null_anchor_adaln, anchor_adaln_context)

        dropped_anchor_cross = anchor_cross_attn_context
        if self.use_anchor_cross_attn:
            if anchor_cross_attn_context is None:
                raise ValueError("anchor_cross_attn_context is required when anchor cross-attention is enabled")
            null_anchor_cross = self.null_anchor_cross_attn.expand(
                z.shape[0], anchor_cross_attn_context.shape[1], -1
            ).to(dtype=anchor_cross_attn_context.dtype, device=anchor_cross_attn_context.device)
            dropped_anchor_cross = torch.where(drop_mask, null_anchor_cross, anchor_cross_attn_context)

        return dropped_z, dropped_dino, dropped_anchor_adaln, dropped_anchor_cross
```

Update `build_cfg_conditions()` to accept and return anchor contexts:

```python
    def build_cfg_conditions(self, z, dino_context=None, anchor_adaln_context=None, anchor_cross_attn_context=None):
```

Append conditional/unconditional anchor contexts:

```python
        combined_anchor_adaln = None
        if self.use_anchor_adaln:
            if anchor_adaln_context is None:
                raise ValueError("anchor_adaln_context is required when anchor AdaLN is enabled")
            null_anchor_adaln = self.null_anchor_adaln.expand(z.shape[0], -1).to(
                dtype=anchor_adaln_context.dtype,
                device=anchor_adaln_context.device,
            )
            combined_anchor_adaln = torch.cat([anchor_adaln_context, null_anchor_adaln], dim=0)

        combined_anchor_cross = None
        if self.use_anchor_cross_attn:
            if anchor_cross_attn_context is None:
                raise ValueError("anchor_cross_attn_context is required when anchor cross-attention is enabled")
            null_anchor_cross = self.null_anchor_cross_attn.expand(
                z.shape[0], anchor_cross_attn_context.shape[1], -1
            ).to(dtype=anchor_cross_attn_context.dtype, device=anchor_cross_attn_context.device)
            combined_anchor_cross = torch.cat([anchor_cross_attn_context, null_anchor_cross], dim=0)

        return combined_z, combined_dino, combined_anchor_adaln, combined_anchor_cross
```

- [ ] **Step 4: Extend forward methods**

Update `DiT.forward()` signature:

```python
    def forward(
        self,
        x,
        t,
        z,
        dino_context=None,
        anchor_adaln_context=None,
        anchor_cross_attn_context=None,
        force_drop_ids=None,
    ):
```

Call dropout:

```python
        z, dino_context, anchor_adaln_context, anchor_cross_attn_context = self.apply_condition_dropout(
            z,
            dino_context=dino_context,
            anchor_adaln_context=anchor_adaln_context,
            anchor_cross_attn_context=anchor_cross_attn_context,
            force_drop_ids=force_drop_ids,
        )
```

Pass through blocks:

```python
                anchor_adaln_condition=anchor_adaln_context,
                anchor_cross_attn_context=anchor_cross_attn_context,
```

Update `forward_with_cfg()` signature and call:

```python
    def forward_with_cfg(self, x, t, z, cfg_scale, dino_context=None, anchor_adaln_context=None, anchor_cross_attn_context=None):
```

Use:

```python
        combined_z, combined_dino, combined_anchor_adaln, combined_anchor_cross = self.build_cfg_conditions(
            z,
            dino_context=dino_context,
            anchor_adaln_context=anchor_adaln_context,
            anchor_cross_attn_context=anchor_cross_attn_context,
        )
```

and pass combined contexts to `self.forward(...)`.

- [ ] **Step 5: Extend `ActionModel`**

In `DiTActionHeader.py`, add constructor parameters:

```python
        use_anchor_adaln=False,
        use_anchor_cross_attn=False,
        anchor_cross_attn_interval=1,
        anchor_cross_attn_target="action_tokens",
        anchor_cross_attn_start_layer=0,
        anchor_cross_attn_end_layer=None,
```

Pass them into `dit_kwargs`. Update `ActionModel.forward()` signature:

```python
    def forward(
        self,
        gt_action,
        condition,
        dino_context=None,
        anchor_adaln_context=None,
        anchor_cross_attn_context=None,
        **kwargs,
    ):
```

Call the net:

```python
        noise_pred = self.net(
            x_t,
            timestep,
            condition,
            dino_context=dino_context,
            anchor_adaln_context=anchor_adaln_context,
            anchor_cross_attn_context=anchor_cross_attn_context,
        )
```

In `get_action_model()`, read these config fields:

```python
    use_anchor_adaln = getattr(action_model_cfg, "use_anchor_adaln", False)
    use_anchor_cross_attn = getattr(action_model_cfg, "use_anchor_cross_attn", False)
    anchor_cross_attn_interval = getattr(action_model_cfg, "anchor_cross_attn_interval", 1)
    anchor_cross_attn_target = getattr(action_model_cfg, "anchor_cross_attn_target", "action_tokens")
    anchor_cross_attn_start_layer = getattr(action_model_cfg, "anchor_cross_attn_start_layer", 0)
    anchor_cross_attn_end_layer = getattr(action_model_cfg, "anchor_cross_attn_end_layer", None)
```

Pass all six values into `ActionModel(...)`.

- [ ] **Step 6: Run DiT tests**

Run:

```bash
python3 -m pytest tests/model/test_phase2_dit_condition_injection.py -q
```

Expected: PASS.

- [ ] **Step 7: Commit DiT implementation**

Run:

```bash
git add InternVLA/model/modules/action_model/DiT_modules/models.py InternVLA/model/modules/action_model/DiTActionHeader.py
git commit -m "feat: add dit anchor injection contexts"
```

Expected: commit succeeds.

## Task 5: Add M1 Anchor Routing Tests

**Files:**
- Create: `tests/model/test_anchorvla_m1_anchor_routing.py`

- [ ] **Step 1: Write focused M1 routing tests**

Create `tests/model/test_anchorvla_m1_anchor_routing.py`:

```python
import unittest
from types import SimpleNamespace

import numpy as np
import torch

from InternVLA.model.framework.M1 import InternVLA_M1


class FakeBridge(torch.nn.Module):
    def __init__(self, injection_variant, num_anchor_queries=5):
        super().__init__()
        self.injection_variant = injection_variant
        self.num_anchor_queries = num_anchor_queries

    def forward(self, action_condition, states, dino_context=None):
        anchors = action_condition[:, : self.num_anchor_queries].clone() + 1.0
        predictions = {
            "phase_logits": torch.zeros(action_condition.shape[0], 4, device=action_condition.device),
            "distance": torch.zeros(action_condition.shape[0], device=action_condition.device),
            "approach": torch.nn.functional.normalize(
                torch.ones(action_condition.shape[0], 3, device=action_condition.device), dim=-1
            ),
            "waypoint_delta": torch.zeros(action_condition.shape[0], 3, device=action_condition.device),
        }
        return anchors, predictions

    def loss(self, predictions, targets):
        return {"anchor_loss": predictions["distance"].sum() * 0.0}


def make_examples(batch_size):
    examples = []
    for _ in range(batch_size):
        examples.append(
            {
                "state": np.zeros((1, 8), dtype=np.float32),
                "anchor_targets": {
                    "phase": np.array(0, dtype=np.int64),
                    "distance_to_event": np.array(0.0, dtype=np.float32),
                    "approach_direction": np.array([1.0, 0.0, 0.0], dtype=np.float32),
                    "waypoint_delta": np.array([0.0, 0.0, 0.0], dtype=np.float32),
                    "phase_valid_mask": np.array(True),
                    "distance_valid_mask": np.array(True),
                    "approach_valid_mask": np.array(True),
                    "waypoint_valid_mask": np.array(True),
                },
            }
        )
    return examples


class M1AnchorRoutingTest(unittest.TestCase):
    def make_shell(self, variant):
        model = InternVLA_M1.__new__(InternVLA_M1)
        model.contact_anchor_bridge = FakeBridge(variant)
        model.action_model = SimpleNamespace(net=SimpleNamespace(num_cond_tokens=5, use_anchor_adaln=False, use_anchor_cross_attn=False))
        return model

    def test_replace_routes_anchor_tokens_as_action_condition(self):
        model = self.make_shell("replace")
        action_condition = torch.zeros(2, 5, 16)

        routed_condition, action_kwargs, losses = model._apply_contact_anchor_bridge(
            action_condition,
            make_examples(2),
            dino_context=None,
        )

        torch.testing.assert_close(routed_condition, torch.ones_like(routed_condition))
        self.assertEqual(action_kwargs, {})
        self.assertIn("anchor_loss", losses)

    def test_adaln_keeps_qformer_condition_and_returns_pooled_anchor_context(self):
        model = self.make_shell("adaln")
        model.action_model.net.use_anchor_adaln = True
        action_condition = torch.zeros(2, 5, 16)

        routed_condition, action_kwargs, _ = model._apply_contact_anchor_bridge(
            action_condition,
            make_examples(2),
            dino_context=None,
        )

        torch.testing.assert_close(routed_condition, action_condition)
        self.assertEqual(action_kwargs["anchor_adaln_context"].shape, (2, 16))
        torch.testing.assert_close(action_kwargs["anchor_adaln_context"], torch.ones(2, 16))

    def test_cross_attn_keeps_qformer_condition_and_returns_anchor_context(self):
        model = self.make_shell("cross_attn")
        model.action_model.net.use_anchor_cross_attn = True
        action_condition = torch.zeros(2, 5, 16)

        routed_condition, action_kwargs, _ = model._apply_contact_anchor_bridge(
            action_condition,
            make_examples(2),
            dino_context=None,
        )

        torch.testing.assert_close(routed_condition, action_condition)
        self.assertEqual(action_kwargs["anchor_cross_attn_context"].shape, (2, 5, 16))

    def test_replace_mismatched_query_count_fails_fast(self):
        model = self.make_shell("replace")
        model.action_model.net.num_cond_tokens = 6

        with self.assertRaisesRegex(ValueError, "num_anchor_queries"):
            model._validate_contact_anchor_bridge_variant()

    def test_adaln_requires_action_model_anchor_adaln_support(self):
        model = self.make_shell("adaln")

        with self.assertRaisesRegex(ValueError, "use_anchor_adaln"):
            model._validate_contact_anchor_bridge_variant()

    def test_cross_attn_requires_action_model_anchor_cross_attn_support(self):
        model = self.make_shell("cross_attn")

        with self.assertRaisesRegex(ValueError, "use_anchor_cross_attn"):
            model._validate_contact_anchor_bridge_variant()


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run tests and verify they fail for missing routing API**

Run:

```bash
python3 -m pytest tests/model/test_anchorvla_m1_anchor_routing.py -q
```

Expected: FAIL because `_apply_contact_anchor_bridge()` has the old two-argument signature and `_validate_contact_anchor_bridge_variant()` is not defined.

- [ ] **Step 3: Commit failing M1 routing tests**

Run:

```bash
git add -f tests/model/test_anchorvla_m1_anchor_routing.py
git commit -m "test: specify anchorvla m1 anchor routing"
```

Expected: commit succeeds.

## Task 6: Wire Anchor Variants Through M1

**Files:**
- Modify: `InternVLA/model/framework/M1.py`

- [ ] **Step 1: Add variant validation**

Add this method to `InternVLA_M1`:

```python
    def _validate_contact_anchor_bridge_variant(self) -> None:
        if self.contact_anchor_bridge is None:
            return
        variant = getattr(self.contact_anchor_bridge, "injection_variant", "replace")
        action_net = self.action_model.net
        if variant == "replace":
            expected_tokens = getattr(action_net, "num_cond_tokens", None)
            actual_tokens = getattr(self.contact_anchor_bridge, "num_anchor_queries", None)
            if expected_tokens is not None and actual_tokens != expected_tokens:
                raise ValueError(
                    f"replace variant requires num_anchor_queries={expected_tokens}, got {actual_tokens}"
                )
        elif variant == "adaln":
            if not getattr(action_net, "use_anchor_adaln", False):
                raise ValueError("adaln variant requires action_model.use_anchor_adaln=true")
        elif variant == "cross_attn":
            if not getattr(action_net, "use_anchor_cross_attn", False):
                raise ValueError("cross_attn variant requires action_model.use_anchor_cross_attn=true")
        else:
            raise ValueError(f"Unsupported anchor injection variant: {variant!r}")
```

Call it at the end of `__init__()` after `self.future_action_window_size` is set:

```python
        self._validate_contact_anchor_bridge_variant()
```

- [ ] **Step 2: Update training bridge routing**

Replace `_apply_contact_anchor_bridge()` with:

```python
    def _apply_contact_anchor_bridge(
        self,
        action_condition: torch.Tensor,
        examples: List[dict],
        dino_context: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        if self.contact_anchor_bridge is None:
            return action_condition, {}, {}
        states = self._build_state_tensor(examples, device=action_condition.device, dtype=action_condition.dtype)
        anchor_tokens, anchor_predictions = self.contact_anchor_bridge(
            action_condition,
            states,
            dino_context=dino_context,
        )
        anchor_targets = self._build_anchor_targets(examples, device=action_condition.device)
        anchor_losses = self.contact_anchor_bridge.loss(anchor_predictions, anchor_targets)
        variant = self.contact_anchor_bridge.injection_variant
        if variant == "replace":
            return anchor_tokens, {}, anchor_losses
        if variant == "adaln":
            return action_condition, {"anchor_adaln_context": anchor_tokens.mean(dim=1)}, anchor_losses
        if variant == "cross_attn":
            return action_condition, {"anchor_cross_attn_context": anchor_tokens}, anchor_losses
        raise ValueError(f"Unsupported anchor injection variant: {variant!r}")
```

In `forward()`, replace:

```python
        action_condition, anchor_loss_dict = self._apply_contact_anchor_bridge(action_condition, examples)
```

with:

```python
        action_condition, anchor_action_kwargs, anchor_loss_dict = self._apply_contact_anchor_bridge(
            action_condition,
            examples,
            dino_context=dino_context,
        )
```

After repeating `action_condition` and `dino_context`, repeat anchor kwargs:

```python
        for key, value in list(anchor_action_kwargs.items()):
            anchor_action_kwargs[key] = value.repeat(repeated_diffusion_steps, *([1] * (value.ndim - 1)))
```

Call action model:

```python
        noise_pred, noise, timestep = self.action_model(
            actions_repeated,
            action_condition,
            dino_context=dino_context,
            **anchor_action_kwargs,
        )
```

- [ ] **Step 3: Update inference bridge routing**

Replace `_apply_contact_anchor_bridge_for_inference()` with:

```python
    def _apply_contact_anchor_bridge_for_inference(
        self,
        action_condition: torch.Tensor,
        states,
        dino_context: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if self.contact_anchor_bridge is None:
            return action_condition, {}
        if states is None:
            raise KeyError("Contact Anchor Bridge inference requires `batch_states` or `states`.")
        state_tensor = torch.as_tensor(np.asarray(states), device=action_condition.device, dtype=action_condition.dtype)
        anchor_tokens, _ = self.contact_anchor_bridge(
            action_condition,
            state_tensor,
            dino_context=dino_context,
        )
        variant = self.contact_anchor_bridge.injection_variant
        if variant == "replace":
            return anchor_tokens, {}
        if variant == "adaln":
            return action_condition, {"anchor_adaln_context": anchor_tokens.mean(dim=1)}
        if variant == "cross_attn":
            return action_condition, {"anchor_cross_attn_context": anchor_tokens}
        raise ValueError(f"Unsupported anchor injection variant: {variant!r}")
```

In `predict_action()`, replace the old bridge call with:

```python
            action_condition_feature, anchor_action_kwargs = self._apply_contact_anchor_bridge_for_inference(
                action_condition_feature,
                states=states,
                dino_context=dino_context,
            )
```

When building `model_kwargs`, include anchor kwargs:

```python
                    **anchor_action_kwargs,
```

for both CFG and non-CFG paths.

- [ ] **Step 4: Run M1 routing tests**

Run:

```bash
python3 -m pytest tests/model/test_anchorvla_m1_anchor_routing.py -q
```

Expected: PASS.

- [ ] **Step 5: Run combined model unit tests**

Run:

```bash
python3 -m pytest tests/model/test_anchor_bridge_v2.py tests/model/test_phase2_dit_condition_injection.py tests/model/test_anchorvla_m1_anchor_routing.py -q
```

Expected: PASS.

- [ ] **Step 6: Commit M1 routing**

Run:

```bash
git add InternVLA/model/framework/M1.py
git commit -m "feat: route anchor variants through m1"
```

Expected: commit succeeds.

## Task 7: Add Variant Configs And Parameter Counter

**Files:**
- Modify: `InternVLA/config/training/anchorvla_traj_libero_4suite.yaml`
- Create: `InternVLA/config/training/anchorvla_traj_libero_4suite_replace.yaml`
- Create: `InternVLA/config/training/anchorvla_traj_libero_4suite_adaln.yaml`
- Create: `InternVLA/config/training/anchorvla_traj_libero_4suite_cross_attn.yaml`
- Create: `scripts/anchorvla/count_anchorvla_params.py`

- [ ] **Step 1: Create replace config**

Copy `InternVLA/config/training/anchorvla_traj_libero_4suite.yaml` to `InternVLA/config/training/anchorvla_traj_libero_4suite_replace.yaml`, then set:

```yaml
run_id: anchorvla_traj_libero_4suite_replace
framework:
  contact_anchor_bridge:
    enabled: true
    architecture: contact_query
    injection_variant: replace
    hidden_dim: 768
    state_dim: 8
    num_anchor_queries: 64
    num_layers: 4
    num_heads: 12
    mlp_ratio: 4.0
    dropout: 0.0
    use_dino_cross_attn: false
  action_model:
    condition_injection: prefix
    use_anchor_adaln: false
    use_anchor_cross_attn: false
```

Keep `trainer.freeze_modules: ''`.

- [ ] **Step 2: Create AdaLN config**

Copy the replace config to `InternVLA/config/training/anchorvla_traj_libero_4suite_adaln.yaml`, then set:

```yaml
run_id: anchorvla_traj_libero_4suite_adaln
framework:
  contact_anchor_bridge:
    injection_variant: adaln
  action_model:
    condition_injection: prefix
    use_anchor_adaln: true
    use_anchor_cross_attn: false
```

- [ ] **Step 3: Create CrossAttn config**

Copy the replace config to `InternVLA/config/training/anchorvla_traj_libero_4suite_cross_attn.yaml`, then set:

```yaml
run_id: anchorvla_traj_libero_4suite_cross_attn
framework:
  contact_anchor_bridge:
    injection_variant: cross_attn
  action_model:
    condition_injection: prefix
    use_anchor_adaln: false
    use_anchor_cross_attn: true
    anchor_cross_attn_interval: 2
    anchor_cross_attn_target: action_tokens
    anchor_cross_attn_start_layer: 0
    anchor_cross_attn_end_layer: null
```

- [ ] **Step 4: Keep base config aligned with replace**

Update `InternVLA/config/training/anchorvla_traj_libero_4suite.yaml` to match replace behavior. Keep `run_id: anchorvla_traj_libero_4suite` so existing scripts still point to a valid default.

- [ ] **Step 5: Add parameter counter script**

Create `scripts/anchorvla/count_anchorvla_params.py`:

```python
#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from omegaconf import OmegaConf

from InternVLA.model.modules.action_model.DiTActionHeader import get_action_model
from InternVLA.model.modules.projector.ContactAnchorBridge import get_contact_anchor_bridge


def count_params(module):
    total = sum(param.numel() for param in module.parameters())
    trainable = sum(param.numel() for param in module.parameters() if param.requires_grad)
    return {"total": total, "trainable": trainable}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()
    config = OmegaConf.load(args.config)
    action_model = get_action_model(config=config)
    bridge = get_contact_anchor_bridge(config=config)
    if bridge is None:
        raise RuntimeError("contact_anchor_bridge is disabled")
    action = count_params(action_model)
    anchor = count_params(bridge)
    report = {
        "config": str(args.config),
        "action_model": action,
        "contact_anchor_bridge": anchor,
        "bridge_to_action_total_ratio": anchor["total"] / action["total"],
        "bridge_to_action_trainable_ratio": anchor["trainable"] / action["trainable"],
    }
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
```

- [ ] **Step 6: Run parameter counter on all variants**

Run:

```bash
python3 scripts/anchorvla/count_anchorvla_params.py --config InternVLA/config/training/anchorvla_traj_libero_4suite_replace.yaml
python3 scripts/anchorvla/count_anchorvla_params.py --config InternVLA/config/training/anchorvla_traj_libero_4suite_adaln.yaml
python3 scripts/anchorvla/count_anchorvla_params.py --config InternVLA/config/training/anchorvla_traj_libero_4suite_cross_attn.yaml
```

Expected: each command prints JSON with `bridge_to_action_total_ratio`. If the ratio is far from `0.4`, adjust `num_layers` first, then `mlp_ratio`, then rerun the three commands.

- [ ] **Step 7: Commit configs and script**

Run:

```bash
git add InternVLA/config/training/anchorvla_traj_libero_4suite.yaml \
  InternVLA/config/training/anchorvla_traj_libero_4suite_replace.yaml \
  InternVLA/config/training/anchorvla_traj_libero_4suite_adaln.yaml \
  InternVLA/config/training/anchorvla_traj_libero_4suite_cross_attn.yaml
git add -f scripts/anchorvla/count_anchorvla_params.py
git commit -m "config: add anchorvla bridge v2 variants"
```

Expected: commit succeeds.

## Task 8: Documentation And Static Verification

**Files:**
- Modify: `docs/AnchorVLA-M1/implementation_notes.md`
- Modify: `docs/AnchorVLA-M1/anchor_injection_variants.md`
- Modify: `AGENTS.md`

- [ ] **Step 1: Record measured parameter counts**

Append one bullet to `docs/AnchorVLA-M1/implementation_notes.md` after running the counter. Include the exact JSON output from `count_anchorvla_params.py` in the note so the action and bridge counts are auditable:

```markdown
- 2026-05-22 | Contact Anchor Bridge V2 uses QFormer tokens only as semantic input and shares one bridge across `replace`, `adaln`, and `cross_attn` variants. Bridge-side DINO cross-attention remains disabled for first formal comparison. Parameter-count JSON from `scripts/anchorvla/count_anchorvla_params.py` is recorded below this bullet.
```

- [ ] **Step 2: Update variant doc**

In `docs/AnchorVLA-M1/anchor_injection_variants.md`, add a short "Implemented Configs" section:

````markdown
## Implemented Configs

First V2 configs:

```text
InternVLA/config/training/anchorvla_traj_libero_4suite_replace.yaml
InternVLA/config/training/anchorvla_traj_libero_4suite_adaln.yaml
InternVLA/config/training/anchorvla_traj_libero_4suite_cross_attn.yaml
```

All three use QFormer tokens only as Bridge semantic input. `replace` sends anchor tokens as DiT `z`; `adaln` keeps QFormer prefix and sends pooled anchors as `anchor_adaln_context`; `cross_attn` keeps QFormer prefix and sends anchor tokens as `anchor_cross_attn_context`.
````

- [ ] **Step 3: Add durable AGENTS memory after verification**

Append one bullet to `AGENTS.md` Memory only after the unit tests and parameter counter pass:

```markdown
- 2026-05-22 AnchorVLA Bridge V2 uses QFormer-token-only contact queries and compares three strict injection variants (`replace`, `adaln`, `cross_attn`); configs live under `InternVLA/config/training/anchorvla_traj_libero_4suite_*.yaml`, and bridge/action parameter ratio is recorded in `docs/AnchorVLA-M1/implementation_notes.md`.
```

- [ ] **Step 4: Run static verification**

Run:

```bash
git diff --check
python3 -m py_compile InternVLA/model/modules/projector/ContactAnchorBridge.py \
  InternVLA/model/modules/action_model/DiT_modules/models.py \
  InternVLA/model/modules/action_model/DiTActionHeader.py \
  InternVLA/model/framework/M1.py \
  scripts/anchorvla/count_anchorvla_params.py
python3 -m pytest tests/model/test_anchor_bridge_v2.py \
  tests/model/test_phase2_dit_condition_injection.py \
  tests/model/test_anchorvla_m1_anchor_routing.py -q
```

Expected: all commands exit with status `0`.

- [ ] **Step 5: Commit docs**

Run:

```bash
git add docs/AnchorVLA-M1/implementation_notes.md docs/AnchorVLA-M1/anchor_injection_variants.md AGENTS.md
git commit -m "docs: record anchor bridge v2 implementation"
```

Expected: commit succeeds.

## Task 9: Compute-Node Verification Jobs

**Files:**
- Modify or create Slurm smoke scripts only if existing scripts cannot select the new variant configs.

- [ ] **Step 1: Run one-step forward/backward smoke for each variant on a compute node**

Use an existing AnchorVLA smoke script or add explicit config overrides. Submit three jobs:

```bash
sbatch --export=ALL,CONFIG=InternVLA/config/training/anchorvla_traj_libero_4suite_replace.yaml scripts/anchorvla/slurm_smoke_anchorvla_traj.sbatch
sbatch --export=ALL,CONFIG=InternVLA/config/training/anchorvla_traj_libero_4suite_adaln.yaml scripts/anchorvla/slurm_smoke_anchorvla_traj.sbatch
sbatch --export=ALL,CONFIG=InternVLA/config/training/anchorvla_traj_libero_4suite_cross_attn.yaml scripts/anchorvla/slurm_smoke_anchorvla_traj.sbatch
```

Expected: each job reaches forward, auxiliary loss, diffusion loss, backward, optimizer step, and checkpoint save.

- [ ] **Step 2: Run fixed-sample overfit checks**

Run replace first:

```bash
sbatch --export=ALL,CONFIG=InternVLA/config/training/anchorvla_traj_libero_4suite_replace.yaml scripts/anchorvla/slurm_overfit_anchorvla_traj_single_sample.sh
```

After replace overfit shows decreasing `anchor_loss` and `action_dit_loss`, run shorter checks for AdaLN and CrossAttn:

```bash
sbatch --export=ALL,CONFIG=InternVLA/config/training/anchorvla_traj_libero_4suite_adaln.yaml scripts/anchorvla/slurm_overfit_anchorvla_traj_single_sample.sh
sbatch --export=ALL,CONFIG=InternVLA/config/training/anchorvla_traj_libero_4suite_cross_attn.yaml scripts/anchorvla/slurm_overfit_anchorvla_traj_single_sample.sh
```

Expected: losses decrease on the fixed sample for all three variants. If one variant does not decrease, stop and inspect that variant before launching four-suite probes.

- [ ] **Step 3: Run four-suite training probe**

Run:

```bash
sbatch --export=ALL,CONFIG=InternVLA/config/training/anchorvla_traj_libero_4suite_replace.yaml scripts/anchorvla/slurm_probe_anchorvla_traj_loss.sh
```

Expected: mixed-suite sampling, state loading, anchor target loading, forward/backward, and logging complete without invalid-mask crashes.

- [ ] **Step 4: Rerun dataloader throughput benchmark**

Run on a compute node:

```bash
sbatch scripts/anchorvla/slurm_benchmark_lerobot_dataloader.sbatch
```

Expected: report baseline samples/s and `return_state + return_anchor_targets` samples/s. Compare against the previous 231.0 vs 222.8 samples/s result and record only dataloader-side overhead.

- [ ] **Step 5: Record verification results and commit**

Append verified job IDs and key metrics to `docs/AnchorVLA-M1/implementation_notes.md`, then run:

```bash
git add docs/AnchorVLA-M1/implementation_notes.md
git commit -m "docs: record anchor bridge v2 verification"
```

Expected: commit succeeds.

## Self-Review Checklist

- Spec coverage: Tasks cover bridge architecture, QFormer-only semantic input, state conditioning, optional DINO bridge context, three DiT injection variants, strict error handling, parameter count, configs, docs, and compute-node verification.
- Placeholder scan: No plan step leaves unspecified validation logic or an unnamed test command.
- Type consistency: `anchor_adaln_context` is `[B, D]`; `anchor_cross_attn_context` is `[B, K, D]`; `replace` routes `anchor_tokens` as DiT `z`; `ContactAnchorBridgeV2.forward()` returns `(anchor_tokens, predictions)`.
