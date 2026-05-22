#!/usr/bin/env python3
"""
Check LIBERO eval-state compatibility with LeRobot state and visualize anchor targets.

Run this on a compute node. It reads a few parquet episodes, optionally creates a
LIBERO environment observation, and saves compact target plots for inspection.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import socket
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from InternVLA.dataloader.gr00t_lerobot.anchor_targets import AnchorTargetConfig, extract_anchor_targets


SUITE_TO_BENCHMARK = {
    "libero_goal_no_noops_1.0.0_lerobot": "libero_goal",
    "libero_spatial_no_noops_1.0.0_lerobot": "libero_spatial",
    "libero_object_no_noops_1.0.0_lerobot": "libero_object",
    "libero_10_no_noops_1.0.0_lerobot": "libero_10",
}

LIBERO_DUMMY_ACTION = [0.0] * 6 + [-1.0]
LIBERO_ENV_RESOLUTION = 256


def _quat2axisangle(quat: np.ndarray) -> np.ndarray:
    quat = np.asarray(quat, dtype=np.float32).copy()
    quat[3] = np.clip(quat[3], -1.0, 1.0)
    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(float(den), 0.0):
        return np.zeros(3, dtype=np.float32)
    return (quat[:3] * 2.0 * math.acos(float(quat[3])) / den).astype(np.float32)


def _eval_state_from_obs(obs: dict) -> np.ndarray:
    return np.concatenate(
        (
            np.asarray(obs["robot0_eef_pos"], dtype=np.float32),
            _quat2axisangle(obs["robot0_eef_quat"]),
            np.asarray(obs["robot0_gripper_qpos"], dtype=np.float32),
        )
    )


def _load_metadata(suite_root: Path) -> dict:
    with open(suite_root / "meta" / "info.json", "r") as f:
        info = json.load(f)
    with open(suite_root / "meta" / "modality.json", "r") as f:
        modality = json.load(f)
    return {
        "observation_state_feature": info["features"]["observation.state"],
        "action_feature": info["features"]["action"],
        "modality_state": modality["state"],
        "modality_action": modality["action"],
    }


def _state_and_action_from_parquet(path: Path) -> tuple[np.ndarray, np.ndarray]:
    df = pd.read_parquet(path)
    state_col = "observation.state" if "observation.state" in df.columns else "state"
    action_col = "action"
    if state_col not in df.columns:
        raise KeyError(f"No state column in {path}; columns={df.columns.tolist()}")
    if action_col not in df.columns:
        raise KeyError(f"No action column in {path}; columns={df.columns.tolist()}")
    return np.stack(df[state_col].to_numpy()).astype(np.float32), np.stack(df[action_col].to_numpy()).astype(np.float32)


def _plot_phase_background(ax, phase: np.ndarray) -> None:
    colors = {
        0: "#e8eef7",
        1: "#fff0c2",
        2: "#ffd4c7",
        3: "#dff3df",
    }
    if len(phase) == 0:
        return
    start = 0
    current = int(phase[0])
    for idx in range(1, len(phase) + 1):
        if idx == len(phase) or int(phase[idx]) != current:
            ax.axvspan(start, idx - 1, color=colors[current], alpha=0.35, linewidth=0)
            if idx < len(phase):
                start = idx
                current = int(phase[idx])


def _visualize_episode(
    suite: str,
    parquet_path: Path,
    state: np.ndarray,
    action: np.ndarray,
    targets: dict[str, np.ndarray],
    output_dir: Path,
) -> str:
    event_index = int(targets["event_index"][0])
    event_valid = bool(targets["event_valid_mask"][0])
    event_source = int(targets["event_source"][0])
    phase = targets["phase"]
    steps = np.arange(len(state))
    waypoint_norm = np.linalg.norm(targets["waypoint_delta"], axis=1)
    approach_norm = np.linalg.norm(targets["approach_direction"], axis=1)

    fig, axes = plt.subplots(5, 1, figsize=(12, 11), sharex=True)
    title = f"{suite} / {parquet_path.stem} | event={event_index} valid={event_valid} source={event_source}"
    fig.suptitle(title)

    for ax in axes:
        _plot_phase_background(ax, phase)
        if event_valid:
            ax.axvline(event_index, color="black", linestyle="--", linewidth=1)

    axes[0].plot(steps, state[:, 0], label="x")
    axes[0].plot(steps, state[:, 1], label="y")
    axes[0].plot(steps, state[:, 2], label="z")
    axes[0].set_ylabel("eef xyz")
    axes[0].legend(loc="upper right", ncol=3)

    axes[1].plot(steps, state[:, 3], label="axis_angle1")
    axes[1].plot(steps, state[:, 4], label="axis_angle2")
    axes[1].plot(steps, state[:, 5], label="axis_angle3")
    axes[1].set_ylabel("rotation")
    axes[1].legend(loc="upper right", ncol=3)

    axes[2].plot(steps, state[:, 6], label="state gripper[0]")
    axes[2].plot(steps, state[:, 7], label="state gripper[1]")
    axes[2].plot(steps, action[:, 6], label="action gripper", linestyle=":")
    axes[2].set_ylabel("gripper")
    axes[2].legend(loc="upper right", ncol=3)

    axes[3].plot(steps, targets["distance_to_event"], label="distance_to_event")
    axes[3].plot(steps, waypoint_norm, label="|waypoint_delta|")
    axes[3].set_ylabel("distance")
    axes[3].legend(loc="upper right", ncol=2)

    axes[4].step(steps, phase, where="post", label="phase")
    axes[4].plot(steps, approach_norm, label="|approach_direction|", linestyle=":")
    axes[4].set_ylabel("phase/norm")
    axes[4].set_xlabel("step")
    axes[4].set_yticks([0, 1, 2, 3])
    axes[4].legend(loc="upper right", ncol=2)

    fig.tight_layout()
    safe_name = f"{suite}__{parquet_path.stem}.png"
    out_path = output_dir / safe_name
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return str(out_path)


def _summarize_episode(suite: str, parquet_path: Path, state: np.ndarray, action: np.ndarray, targets: dict) -> dict:
    return {
        "suite": suite,
        "episode": parquet_path.name,
        "length": int(len(state)),
        "state_shape": list(state.shape),
        "action_shape": list(action.shape),
        "state_first": state[0].tolist(),
        "state_dim_min": state.min(axis=0).tolist(),
        "state_dim_max": state.max(axis=0).tolist(),
        "action_gripper_unique": sorted(np.unique(action[:, 6]).astype(float).tolist()),
        "event_index": int(targets["event_index"][0]),
        "event_source": int(targets["event_source"][0]),
        "event_valid": bool(targets["event_valid_mask"][0]),
        "phase_hist": np.bincount(targets["phase"], minlength=4).astype(int).tolist(),
        "distance_min": float(np.min(targets["distance_to_event"])),
        "distance_max": float(np.max(targets["distance_to_event"])),
        "distance_mean": float(np.mean(targets["distance_to_event"])),
        "approach_valid_count": int(np.sum(targets["approach_valid_mask"])),
        "waypoint_valid_count": int(np.sum(targets["waypoint_valid_mask"])),
    }


def _check_eval_env_state(benchmark_name: str, num_steps_wait: int) -> dict:
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    task_suite = benchmark.get_benchmark_dict()[benchmark_name]()
    task = task_suite.get_task(0)
    initial_states = task_suite.get_task_init_states(0)
    task_bddl_file = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env_args = {
        "bddl_file_name": task_bddl_file,
        "camera_heights": LIBERO_ENV_RESOLUTION,
        "camera_widths": LIBERO_ENV_RESOLUTION,
    }
    env = OffScreenRenderEnv(**env_args)
    env.seed(7)
    env.reset()
    obs = env.set_init_state(initial_states[0])
    for _ in range(num_steps_wait):
        obs, _, _, _ = env.step(LIBERO_DUMMY_ACTION)
    state = _eval_state_from_obs(obs)
    env.close()
    return {
        "benchmark": benchmark_name,
        "task": task.language,
        "eval_state_shape": list(state.shape),
        "eval_state": state.tolist(),
        "eval_state_construction": [
            "robot0_eef_pos[0:3]",
            "quat2axisangle(robot0_eef_quat)[0:3]",
            "robot0_gripper_qpos[:] ",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, default=Path("playground/Datasets/LEROBOT_LIBERO_DATA"))
    parser.add_argument("--output-dir", type=Path, required=True)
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
    parser.add_argument("--episodes-per-suite", type=int, default=2)
    parser.add_argument("--num-steps-wait", type=int, default=10)
    parser.add_argument("--skip-env-check", action="store_true")
    parser.add_argument("--allow-mgmtserver", action="store_true")
    args = parser.parse_args()

    if socket.gethostname() == "mgmtserver02" and not args.allow_mgmtserver:
        raise RuntimeError("This script reads parquet / may initialize LIBERO env; run it on a compute node.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    cfg = AnchorTargetConfig()
    report = {
        "dataset_root": str(args.dataset_root),
        "output_dir": str(args.output_dir),
        "metadata": {},
        "eval_env_state": {},
        "episodes": [],
        "figures": [],
    }

    for suite in args.suites:
        print(f"[state-target-viz] loading metadata for {suite}", flush=True)
        suite_root = args.dataset_root / suite
        metadata = _load_metadata(suite_root)
        state_names = metadata["observation_state_feature"]["names"]["motors"]
        report["metadata"][suite] = metadata

        paths = sorted((suite_root / "data").glob("chunk-*/episode_*.parquet"))[: args.episodes_per_suite]
        for parquet_path in paths:
            print(f"[state-target-viz] reading {parquet_path}", flush=True)
            state, action = _state_and_action_from_parquet(parquet_path)
            if state.shape[1] != len(state_names):
                raise ValueError(f"State width mismatch for {parquet_path}: {state.shape[1]} vs names={state_names}")
            targets = extract_anchor_targets(state=state, action=action, cfg=cfg)
            episode_summary = _summarize_episode(suite, parquet_path, state, action, targets)
            print(f"[state-target-viz] plotting {parquet_path.name}", flush=True)
            figure_path = _visualize_episode(suite, parquet_path, state, action, targets, args.output_dir)
            episode_summary["figure"] = figure_path
            report["episodes"].append(episode_summary)
            report["figures"].append(figure_path)

    if not args.skip_env_check:
        print("[state-target-viz] checking LIBERO eval env state", flush=True)
        first_suite = args.suites[0]
        benchmark_name = SUITE_TO_BENCHMARK[first_suite]
        eval_report = _check_eval_env_state(benchmark_name, args.num_steps_wait)
        state_names = report["metadata"][first_suite]["observation_state_feature"]["names"]["motors"]
        eval_report["dataset_state_names"] = state_names
        eval_report["shape_matches_dataset"] = eval_report["eval_state_shape"] == [len(state_names)]
        eval_report["semantic_match_from_metadata"] = (
            state_names[:6] == ["x", "y", "z", "axis_angle1", "axis_angle2", "axis_angle3"]
            and state_names[6:] == ["gripper", "gripper"]
        )
        report["eval_env_state"] = eval_report

    report_path = args.output_dir / "state_and_anchor_target_report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps({"report": str(report_path), "figures": report["figures"]}, indent=2))


if __name__ == "__main__":
    main()
