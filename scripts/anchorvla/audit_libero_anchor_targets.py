#!/usr/bin/env python3
"""
Audit trajectory-derived anchor targets on LIBERO parquet episodes.

This script is intentionally simple: it reads raw trajectory files, extracts
anchor targets, and prints summary statistics. Run it on a compute node.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from InternVLA.dataloader.gr00t_lerobot.anchor_targets import (
    AnchorTargetConfig,
    extract_anchor_targets,
)


LIBERO_COLUMN_MAP = {
    "state": "state",
    "action": "action",
    "observation.state": "state",
    "observation.action": "action",
}


def iter_parquet_files(dataset_root: Path, suite: str):
    yield from sorted((dataset_root / suite / "data").glob("chunk-*/episode_*.parquet"))


def summarize_suite(dataset_root: Path, suite: str, max_episodes: int | None) -> dict:
    if max_episodes is not None and max_episodes <= 0:
        max_episodes = None
    cfg = AnchorTargetConfig()
    phase_hist = np.zeros(4, dtype=np.int64)
    distances = []
    valid_ratios = []
    event_valid_ratios = []
    approach_valid_ratios = []
    waypoint_valid_ratios = []
    waypoint_norms = []
    approach_norms = []
    event_indices = []
    event_relative_positions = []
    episode_lengths = []
    no_event_episodes = 0
    event_source_hist = np.zeros(3, dtype=np.int64)
    episodes = 0

    for parquet_path in iter_parquet_files(dataset_root, suite):
        if max_episodes is not None and episodes >= max_episodes:
            break
        df = pd.read_parquet(parquet_path)
        state_col = next((col for col in LIBERO_COLUMN_MAP if LIBERO_COLUMN_MAP[col] == "state" and col in df.columns), None)
        action_col = next((col for col in LIBERO_COLUMN_MAP if LIBERO_COLUMN_MAP[col] == "action" and col in df.columns), None)
        if state_col is None:
            continue
        state = np.stack(df[state_col].to_numpy())
        action = np.stack(df[action_col].to_numpy()) if action_col is not None else None
        targets = extract_anchor_targets(state=state, action=action, cfg=cfg)
        event_valid = bool(targets["event_valid_mask"][0])
        if not event_valid:
            no_event_episodes += 1
        event_source = int(targets["event_source"][0])
        if event_source >= len(event_source_hist):
            raise ValueError(f"Unexpected event_source {event_source}")
        event_source_hist[event_source] += 1

        phase_hist += np.bincount(targets["phase"], minlength=4)
        distances.append(targets["distance_to_event"])
        valid_ratios.append(float(targets["valid_mask"].mean()))
        event_valid_ratios.append(float(targets["event_valid_mask"].mean()))
        approach_valid_ratios.append(float(targets["approach_valid_mask"].mean()))
        waypoint_valid_ratios.append(float(targets["waypoint_valid_mask"].mean()))
        waypoint_norms.append(np.linalg.norm(targets["waypoint_delta"], axis=1))
        approach_norms.append(np.linalg.norm(targets["approach_direction"], axis=1))
        event_index = int(targets["event_index"][0])
        event_indices.append(event_index)
        event_relative_positions.append(event_index / max(len(state) - 1, 1))
        episode_lengths.append(len(state))
        episodes += 1

    if episodes == 0:
        return {"suite": suite, "episodes": 0}

    distances_arr = np.concatenate(distances)
    waypoint_norms_arr = np.concatenate(waypoint_norms)
    approach_norms_arr = np.concatenate(approach_norms)
    phase_total = int(phase_hist.sum())

    return {
        "suite": suite,
        "episodes": episodes,
        "total_steps": int(phase_total),
        "episode_length_mean": float(np.mean(episode_lengths)),
        "phase_hist": phase_hist.tolist(),
        "phase_ratio": (phase_hist / max(phase_total, 1)).tolist(),
        "distance_mean": float(distances_arr.mean()),
        "distance_p50": float(np.quantile(distances_arr, 0.5)),
        "distance_p90": float(np.quantile(distances_arr, 0.9)),
        "distance_p99": float(np.quantile(distances_arr, 0.99)),
        "valid_ratio_mean": float(np.mean(valid_ratios)),
        "event_valid_ratio_mean": float(np.mean(event_valid_ratios)),
        "approach_valid_ratio_mean": float(np.mean(approach_valid_ratios)),
        "waypoint_valid_ratio_mean": float(np.mean(waypoint_valid_ratios)),
        "waypoint_norm_mean": float(waypoint_norms_arr.mean()),
        "waypoint_norm_p90": float(np.quantile(waypoint_norms_arr, 0.9)),
        "approach_norm_mean": float(approach_norms_arr.mean()),
        "no_event_episodes": no_event_episodes,
        "event_source_hist": {
            "0_none": int(event_source_hist[0]),
            "1_action_gripper_binary": int(event_source_hist[1]),
            "2_state_gripper_threshold": int(event_source_hist[2]),
        },
        "event_index_min": int(np.min(event_indices)),
        "event_index_max": int(np.max(event_indices)),
        "event_relative_position_mean": float(np.mean(event_relative_positions)),
        "event_relative_position_p10": float(np.quantile(event_relative_positions, 0.1)),
        "event_relative_position_p90": float(np.quantile(event_relative_positions, 0.9)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, default=Path("playground/Datasets/LEROBOT_LIBERO_DATA"))
    parser.add_argument(
        "--suites",
        nargs="+",
        default=["libero_goal_no_noops_1.0.0_lerobot", "libero_spatial_no_noops_1.0.0_lerobot", "libero_object_no_noops_1.0.0_lerobot", "libero_10_no_noops_1.0.0_lerobot"],
    )
    parser.add_argument("--max-episodes", type=int, default=3, help="Use <=0 to audit all episodes.")
    args = parser.parse_args()

    summaries = [summarize_suite(args.dataset_root, suite, args.max_episodes) for suite in args.suites]
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
