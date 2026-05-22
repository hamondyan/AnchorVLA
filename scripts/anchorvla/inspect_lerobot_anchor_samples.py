#!/usr/bin/env python3
"""
Inspect dataloader-returned AnchorVLA target fields from LIBERO suites.

This checks the actual sample path, including video decode, transforms, and
optional state / anchor target return fields.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from InternVLA.dataloader.lerobot_datasets import make_LeRobotSingleDataset


DEFAULT_SUITES = [
    ("libero_goal_no_noops_1.0.0_lerobot", "libero_franka"),
    ("libero_spatial_no_noops_1.0.0_lerobot", "libero_franka"),
    ("libero_object_no_noops_1.0.0_lerobot", "libero_franka"),
    ("libero_10_no_noops_1.0.0_lerobot", "libero_franka"),
]


def summarize_target(targets: dict) -> dict:
    summary = {}
    for key, value in targets.items():
        arr = np.asarray(value)
        if arr.ndim == 0:
            summary[key] = arr.item()
        else:
            summary[key] = {
                "shape": list(arr.shape),
                "finite": bool(np.isfinite(arr).all()),
                "value": arr.tolist(),
            }
    return summary


def inspect_suite(dataset_root: Path, dataset_name: str, robot_type: str, num_samples: int) -> dict:
    dataset = make_LeRobotSingleDataset(
        dataset_root,
        dataset_name,
        robot_type,
        return_state=True,
        return_anchor_targets=True,
    )

    sample_indices = np.linspace(0, max(len(dataset) - 1, 0), num=min(num_samples, len(dataset)), dtype=int).tolist()
    for sample_index, (trajectory_id, base_index) in enumerate(dataset.all_steps):
        targets = dataset.get_anchor_targets(trajectory_id, base_index)
        if int(targets["event_source"]) == 0:
            if sample_index not in sample_indices:
                sample_indices.append(sample_index)
            break

    samples = []
    for sample_index in sample_indices:
        trajectory_id, base_index = dataset.all_steps[int(sample_index)]
        sample = dataset[int(sample_index)]
        targets = sample["anchor_targets"]
        samples.append(
            {
                "dataset_index": int(sample_index),
                "trajectory_id": int(trajectory_id),
                "base_index": int(base_index),
                "num_images": len(sample["image"]),
                "action_shape": list(np.asarray(sample["action"]).shape),
                "state_shape": list(np.asarray(sample["state"]).shape),
                "language": sample.get("language", sample.get("lang", "")),
                "anchor_targets": summarize_target(targets),
            }
        )

    return {
        "dataset_name": dataset_name,
        "length": len(dataset),
        "samples": samples,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, default=Path("playground/Datasets/LEROBOT_LIBERO_DATA"))
    parser.add_argument("--num-samples", type=int, default=4)
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    report = [
        inspect_suite(args.dataset_root, dataset_name, robot_type, args.num_samples)
        for dataset_name, robot_type in DEFAULT_SUITES
    ]
    payload = json.dumps(report, indent=2)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(payload + "\n")
        print(f"Wrote sample inspection JSON to {args.output_json}")
    else:
        print(payload)


if __name__ == "__main__":
    main()
