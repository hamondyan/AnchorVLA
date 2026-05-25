"""Contact-query Anchor Bridge for AnchorVLA-M1 trajectory supervision."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class ContactAnchorBridgeLossWeights:
    phase: float = 1.0
    distance: float = 1.0
    approach: float = 1.0
    waypoint: float = 1.0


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
        self.scale = self.head_dim**-0.5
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
            nn.GELU(),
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

    def loss(
        self,
        predictions: dict[str, torch.Tensor],
        targets: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        phase_loss, phase_count = _masked_cross_entropy(
            predictions["phase_logits"].float(),
            targets["phase"].long(),
            targets["phase_valid_mask"].bool(),
        )
        distance_loss, distance_count = _masked_smooth_l1(
            predictions["distance"].float(),
            targets["distance_to_event"].float(),
            targets["distance_valid_mask"].bool(),
        )
        approach_loss, approach_count = _masked_smooth_l1(
            predictions["approach"].float(),
            targets["approach_direction"].float(),
            targets["approach_valid_mask"].bool(),
        )
        waypoint_loss, waypoint_count = _masked_smooth_l1(
            predictions["waypoint_delta"].float(),
            targets["waypoint_delta"].float(),
            targets["waypoint_valid_mask"].bool(),
        )

        total = (
            self.loss_weights.phase * phase_loss
            + self.loss_weights.distance * distance_loss
            + self.loss_weights.approach * approach_loss
            + self.loss_weights.waypoint * waypoint_loss
        )
        return {
            "anchor_loss": total,
            "anchor_phase_loss": phase_loss.detach(),
            "anchor_distance_loss": distance_loss.detach(),
            "anchor_approach_loss": approach_loss.detach(),
            "anchor_waypoint_loss": waypoint_loss.detach(),
            "anchor_phase_valid_count": phase_count.detach(),
            "anchor_distance_valid_count": distance_count.detach(),
            "anchor_approach_valid_count": approach_count.detach(),
            "anchor_waypoint_valid_count": waypoint_count.detach(),
        }


ContactAnchorBridge = ContactAnchorBridgeV2


def _masked_cross_entropy(
    logits: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    if logits.shape[0] != target.shape[0] or target.shape != mask.shape:
        raise ValueError(f"Shape mismatch: logits={logits.shape}, target={target.shape}, mask={mask.shape}")
    valid_count = mask.sum()
    if valid_count == 0:
        return logits.sum() * 0.0, valid_count.to(dtype=logits.dtype)
    return F.cross_entropy(logits[mask], target[mask]), valid_count.to(dtype=logits.dtype)


def _masked_smooth_l1(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    if prediction.shape[0] != target.shape[0] or mask.shape[0] != prediction.shape[0]:
        raise ValueError(f"Shape mismatch: prediction={prediction.shape}, target={target.shape}, mask={mask.shape}")
    valid_count = mask.sum()
    if valid_count == 0:
        return prediction.sum() * 0.0, valid_count.to(dtype=prediction.dtype)
    return F.smooth_l1_loss(prediction[mask], target[mask]), valid_count.to(dtype=prediction.dtype)


def _weights_from_config(cfg: Any) -> ContactAnchorBridgeLossWeights:
    loss_cfg = getattr(cfg, "loss_weights", None)
    if loss_cfg is None:
        return ContactAnchorBridgeLossWeights()
    return ContactAnchorBridgeLossWeights(
        phase=float(getattr(loss_cfg, "phase", 1.0)),
        distance=float(getattr(loss_cfg, "distance", 1.0)),
        approach=float(getattr(loss_cfg, "approach", 1.0)),
        waypoint=float(getattr(loss_cfg, "waypoint", 1.0)),
    )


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
