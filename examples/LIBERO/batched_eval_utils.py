from pathlib import Path

import numpy as np


SUPPORTED_ENV_STEP_MODES = {"serial", "multiprocess"}
SUPPORTED_MULTIPROCESS_ACTION_SOURCES = {"policy", "dummy"}


def partition_trial_indices(total_trials: int, parallel_envs: int):
    if parallel_envs <= 0:
        raise ValueError(f"parallel_envs must be positive, got {parallel_envs}")
    for start in range(0, total_trials, parallel_envs):
        yield list(range(start, min(start + parallel_envs, total_trials)))


def validate_batched_eval_task_ids(task_ids: list[int]) -> int:
    if len(task_ids) != 1:
        raise ValueError(f"Batched eval expects exactly one task id, got {task_ids}")
    return task_ids[0]


def validate_env_worker_config(
    env_step_mode: str,
    env_workers: int,
    parallel_envs: int,
    task_ids: list[int],
    action_source: str,
) -> None:
    if env_step_mode not in SUPPORTED_ENV_STEP_MODES:
        raise ValueError(
            f"env_step_mode must be one of {sorted(SUPPORTED_ENV_STEP_MODES)}, got {env_step_mode!r}"
        )
    if env_workers <= 0:
        raise ValueError(f"env_workers must be positive, got {env_workers}")
    if parallel_envs <= 0:
        raise ValueError(f"parallel_envs must be positive, got {parallel_envs}")
    if env_workers > parallel_envs:
        raise ValueError(
            f"env_workers must be <= parallel_envs, got env_workers={env_workers}, parallel_envs={parallel_envs}"
        )
    if env_step_mode == "multiprocess":
        if len(task_ids) != 1:
            raise ValueError(f"multiprocess env stepping expects a single task id, got {task_ids}")
        if action_source not in SUPPORTED_MULTIPROCESS_ACTION_SOURCES:
            raise ValueError(
                "multiprocess env stepping supports action_source='policy' and action_source='dummy'; "
                f"got {action_source!r}"
            )


def load_replay_actions(slots, replay_action_dir: str) -> dict[int, np.ndarray]:
    if not replay_action_dir:
        raise ValueError("replay_action_dir is required when action_source='replay'")
    replay_dir = Path(replay_action_dir)
    actions_by_episode = {}
    missing = []
    for slot in slots:
        action_path = replay_dir / f"episode_{slot.episode_idx}_actions.npy"
        if not action_path.is_file():
            missing.append(str(action_path))
            continue
        actions = np.load(action_path)
        if actions.ndim != 2 or actions.shape[1] != 7:
            raise ValueError(f"Expected action trace shape (T, 7), got {actions.shape} in {action_path}")
        actions_by_episode[slot.episode_idx] = actions.astype(np.float32, copy=False)
    if missing:
        raise FileNotFoundError(f"Missing replay action traces: {missing}")
    return actions_by_episode


def replay_action_for_slot(slot, replay_actions: dict[int, np.ndarray]) -> np.ndarray:
    actions = replay_actions[slot.episode_idx]
    if slot.step >= len(actions):
        raise IndexError(
            f"Replay trace for episode {slot.episode_idx} ended at {len(actions)} actions; "
            f"requested step {slot.step}"
        )
    return np.asarray(actions[slot.step], dtype=np.float32)
