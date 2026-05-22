"""
Contact Anchor Bridge for AnchorVLA-M1 trajectory supervision.

The first implementation keeps the DiT interface stable: it maps the existing
QFormer condition tokens to contact-aware tokens with the same sequence length
and hidden size, then adds lightweight auxiliary heads for trajectory-derived
targets.
"""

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


class ContactAnchorBridge(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        state_dim: int = 8,
        num_layers: int = 2,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        loss_weights: ContactAnchorBridgeLossWeights | None = None,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.state_dim = state_dim
        self.loss_weights = loss_weights or ContactAnchorBridgeLossWeights()

        self.state_proj = nn.Sequential(
            nn.LayerNorm(state_dim),
            nn.Linear(state_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=int(hidden_dim * mlp_ratio),
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.output_norm = nn.LayerNorm(hidden_dim)

        self.phase_head = nn.Linear(hidden_dim, 4)
        self.distance_head = nn.Linear(hidden_dim, 1)
        self.approach_head = nn.Linear(hidden_dim, 3)
        self.waypoint_head = nn.Linear(hidden_dim, 3)

    def forward(self, condition_tokens: torch.Tensor, state: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if condition_tokens.ndim != 3:
            raise ValueError(f"condition_tokens must be [B, Q, D], got {condition_tokens.shape}")
        if state.ndim == 3:
            if state.shape[1] != 1:
                raise ValueError(f"state with 3 dims must have shape [B, 1, D], got {state.shape}")
            state = state[:, 0]
        if state.ndim != 2:
            raise ValueError(f"state must be [B, D] or [B, 1, D], got {state.shape}")
        if state.shape[-1] != self.state_dim:
            raise ValueError(f"Expected state_dim={self.state_dim}, got {state.shape[-1]}")

        state_token = self.state_proj(state.to(dtype=condition_tokens.dtype)).unsqueeze(1)
        anchor_tokens = self.encoder(condition_tokens + state_token)
        anchor_tokens = self.output_norm(anchor_tokens)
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


def get_contact_anchor_bridge(config) -> ContactAnchorBridge | None:
    bridge_cfg = getattr(config.framework, "contact_anchor_bridge", None)
    if bridge_cfg is None or not bool(getattr(bridge_cfg, "enabled", False)):
        return None
    return ContactAnchorBridge(
        hidden_dim=int(getattr(bridge_cfg, "hidden_dim", config.framework.action_model.action_hidden_dim)),
        state_dim=int(getattr(bridge_cfg, "state_dim", 8)),
        num_layers=int(getattr(bridge_cfg, "num_layers", 2)),
        num_heads=int(getattr(bridge_cfg, "num_heads", 8)),
        mlp_ratio=float(getattr(bridge_cfg, "mlp_ratio", 4.0)),
        dropout=float(getattr(bridge_cfg, "dropout", 0.0)),
        loss_weights=_weights_from_config(bridge_cfg),
    )
