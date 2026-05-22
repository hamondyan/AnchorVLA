"""
Trajectory-derived anchor target extraction for AnchorVLA-M1.

This module keeps the target definition independent from the dataset wrapper so
the same logic can be reused by offline audits, dataloader integration, and
future RoboInter mapping.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class AnchorTargetConfig:
    pre_event_window: int = 8
    near_event_window: int = 4
    post_event_window: int = 8
    waypoint_horizon: int = 4
    min_distance_eps: float = 1e-6
    state_gripper_change_threshold: float = 1e-2


def _as_float_array(values: Any) -> np.ndarray:
    array = np.asarray(values, dtype=np.float32)
    if array.ndim != 2:
        raise ValueError(f"Expected a 2D trajectory array, got shape {array.shape}")
    return array


def _extract_eef_xyz(state: np.ndarray) -> np.ndarray:
    if state.shape[1] < 3:
        raise ValueError(f"State array must have at least 3 dims for xyz, got {state.shape}")
    return state[:, :3]


def _extract_gripper_signal(state: np.ndarray) -> np.ndarray:
    if state.shape[1] < 8:
        raise ValueError(f"State array must have at least 8 dims for gripper, got {state.shape}")
    return state[:, 7]


def _first_threshold_change_index(signal: np.ndarray, threshold: float) -> int | None:
    if signal.size < 2:
        return None
    change_positions = np.flatnonzero(np.abs(np.diff(signal)) > threshold)
    if change_positions.size == 0:
        return None
    return int(change_positions[0] + 1)


def _first_binary_change_index(signal: np.ndarray) -> int | None:
    if signal.size < 2:
        return None
    binary = signal > 0
    change_positions = np.flatnonzero(binary[1:] != binary[:-1])
    if change_positions.size == 0:
        return None
    return int(change_positions[0] + 1)


def _extract_action_gripper_signal(action: np.ndarray) -> np.ndarray | None:
    if action.shape[1] < 7:
        return None
    return action[:, 6]


def _detect_event_index(
    state_gripper: np.ndarray,
    action: np.ndarray | None,
    cfg: AnchorTargetConfig,
) -> tuple[int | None, int]:
    if action is not None:
        action_gripper = _extract_action_gripper_signal(action)
        if action_gripper is not None:
            event_index = _first_binary_change_index(action_gripper)
            if event_index is not None:
                return event_index, 1

    event_index = _first_threshold_change_index(state_gripper, cfg.state_gripper_change_threshold)
    if event_index is not None:
        return event_index, 2

    return None, 0


def _phase_from_offset(offset: int, cfg: AnchorTargetConfig) -> int:
    if offset < -cfg.pre_event_window:
        return 0
    if offset < -cfg.near_event_window:
        return 1
    if offset <= cfg.post_event_window:
        return 2
    return 3


def extract_anchor_targets(
    state: Any,
    action: Any | None = None,
    cfg: AnchorTargetConfig | None = None,
) -> dict[str, np.ndarray]:
    """
    Extract trajectory-derived anchor targets from a single episode.

    Args:
        state: Trajectory state array with shape [T, D]. LIBERO uses
            [x, y, z, roll, pitch, yaw, pad, gripper].
        action: Optional action array with shape [T, D].
        cfg: Anchor target config.

    Returns:
        dict of numpy arrays aligned with the trajectory length.
    """
    cfg = cfg or AnchorTargetConfig()
    state_arr = _as_float_array(state)
    action_arr = _as_float_array(action) if action is not None else None
    if action_arr is not None and action_arr.shape[0] != state_arr.shape[0]:
        raise ValueError(f"State/action length mismatch: {state_arr.shape[0]} vs {action_arr.shape[0]}")

    eef_xyz = _extract_eef_xyz(state_arr)
    gripper = _extract_gripper_signal(state_arr)
    detected_event_index, event_source = _detect_event_index(gripper, action_arr, cfg)
    event_is_valid = detected_event_index is not None
    if detected_event_index is None:
        event_index = len(state_arr) - 1
    else:
        event_index = detected_event_index

    event_pos = eef_xyz[event_index]
    rel_vec = event_pos[None, :] - eef_xyz
    dist = np.linalg.norm(rel_vec, axis=1)
    safe_dist = np.maximum(dist, cfg.min_distance_eps)
    approach = rel_vec / safe_dist[:, None]
    valid_approach = dist > cfg.min_distance_eps

    waypoint_index = np.minimum(np.arange(len(state_arr)) + cfg.waypoint_horizon, len(state_arr) - 1)
    future_waypoint = eef_xyz[waypoint_index]
    waypoint_delta = future_waypoint - eef_xyz

    offsets = np.arange(len(state_arr)) - event_index
    phase = np.asarray([_phase_from_offset(int(offset), cfg) for offset in offsets], dtype=np.int64)
    finite_event_targets = np.isfinite(dist) & np.isfinite(approach).all(axis=1)
    event_valid_mask = np.full(len(state_arr), event_is_valid, dtype=bool)
    phase_valid_mask = event_valid_mask.copy()
    distance_valid_mask = event_valid_mask & np.isfinite(dist)
    approach_valid_mask = event_valid_mask & finite_event_targets & valid_approach
    waypoint_valid_mask = np.isfinite(waypoint_delta).all(axis=1) & (waypoint_index < len(state_arr) - 1)
    valid_mask = phase_valid_mask & distance_valid_mask & np.isfinite(waypoint_delta).all(axis=1)

    return {
        "phase": phase,
        "event_index": np.full(len(state_arr), event_index, dtype=np.int64),
        # 0: no event, 1: action gripper binary change, 2: thresholded state gripper change
        "event_source": np.full(len(state_arr), event_source, dtype=np.int64),
        "distance_to_event": dist.astype(np.float32),
        "approach_direction": approach.astype(np.float32),
        "waypoint_delta": waypoint_delta.astype(np.float32),
        "valid_mask": valid_mask,
        "event_valid_mask": event_valid_mask,
        "phase_valid_mask": phase_valid_mask,
        "distance_valid_mask": distance_valid_mask,
        "approach_valid_mask": approach_valid_mask,
        "waypoint_valid_mask": waypoint_valid_mask,
    }
