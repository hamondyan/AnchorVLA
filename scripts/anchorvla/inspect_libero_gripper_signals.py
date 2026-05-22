#!/usr/bin/env python3
"""
Inspect raw LIBERO state/action gripper signals for event-definition debugging.
Run on a compute node.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def first_change(signal: np.ndarray, threshold: float) -> int | None:
    changes = np.flatnonzero(np.abs(np.diff(signal)) > threshold)
    if changes.size == 0:
        return None
    return int(changes[0] + 1)


def first_binary_change(signal: np.ndarray) -> int | None:
    binary = signal > 0
    changes = np.flatnonzero(binary[1:] != binary[:-1])
    if changes.size == 0:
        return None
    return int(changes[0] + 1)


def inspect_episode(parquet_path: Path) -> dict:
    df = pd.read_parquet(parquet_path)
    state_col = "state" if "state" in df.columns else "observation.state"
    action_col = "action"
    state = np.stack(df[state_col].to_numpy())
    action = np.stack(df[action_col].to_numpy())
    state_gripper = state[:, 7]
    action_gripper = action[:, 6]
    return {
        "episode": parquet_path.name,
        "length": int(len(state)),
        "state_gripper_head": state_gripper[:20].tolist(),
        "state_gripper_tail": state_gripper[-20:].tolist(),
        "action_gripper_head": action_gripper[:20].tolist(),
        "action_gripper_tail": action_gripper[-20:].tolist(),
        "state_min": float(state_gripper.min()),
        "state_max": float(state_gripper.max()),
        "action_min": float(action_gripper.min()),
        "action_max": float(action_gripper.max()),
        "state_first_change_1e-6": first_change(state_gripper, 1e-6),
        "state_first_change_1e-2": first_change(state_gripper, 1e-2),
        "state_first_change_5e-2": first_change(state_gripper, 5e-2),
        "action_first_change_1e-6": first_change(action_gripper, 1e-6),
        "action_first_change_1e-2": first_change(action_gripper, 1e-2),
        "action_binary_change": first_binary_change(action_gripper),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, default=Path("playground/Datasets/LEROBOT_LIBERO_DATA"))
    parser.add_argument(
        "--suites",
        nargs="+",
        default=[
            "libero_goal_no_noops_1.0.0_lerobot",
            "libero_spatial_no_noops_1.0.0_lerobot",
            "libero_object_no_noops_1.0.0_lerobot",
            "libero_10_no_noops_1.0.0_lerobot",
        ],
    )
    parser.add_argument("--episodes-per-suite", type=int, default=3)
    args = parser.parse_args()

    output = {}
    for suite in args.suites:
        paths = sorted((args.dataset_root / suite / "data").glob("chunk-*/episode_*.parquet"))
        output[suite] = [inspect_episode(path) for path in paths[: args.episodes_per_suite]]
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
