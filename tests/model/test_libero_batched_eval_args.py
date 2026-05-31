import pytest
import numpy as np
from types import SimpleNamespace

from examples.LIBERO.eval_libero_batched import Args
from examples.LIBERO.batched_eval_utils import (
    load_replay_actions,
    partition_trial_indices,
    replay_action_for_slot,
    validate_batched_eval_task_ids,
    validate_env_worker_config,
)


def test_partition_trial_indices_batches_by_parallel_envs():
    assert list(partition_trial_indices(total_trials=5, parallel_envs=2)) == [
        [0, 1],
        [2, 3],
        [4],
    ]


def test_partition_trial_indices_rejects_non_positive_parallel_envs():
    with pytest.raises(ValueError, match="parallel_envs"):
        list(partition_trial_indices(total_trials=5, parallel_envs=0))


def test_batched_eval_requires_single_task_id():
    with pytest.raises(ValueError, match="exactly one task"):
        validate_batched_eval_task_ids([0, 1])


def test_batched_eval_accepts_single_task_id():
    assert validate_batched_eval_task_ids([3]) == 3


def test_load_replay_actions_requires_one_trace_per_episode(tmp_path):
    np.save(tmp_path / "episode_2_actions.npy", np.zeros((4, 7), dtype=np.float32))
    slots = [
        SimpleNamespace(slot_id=0, episode_idx=2, step=0),
    ]

    traces = load_replay_actions(slots, str(tmp_path))

    assert traces[2].shape == (4, 7)


def test_load_replay_actions_rejects_bad_shape(tmp_path):
    np.save(tmp_path / "episode_0_actions.npy", np.zeros((7,), dtype=np.float32))
    slots = [
        SimpleNamespace(slot_id=0, episode_idx=0, step=0),
    ]

    with pytest.raises(ValueError, match="Expected action trace shape"):
        load_replay_actions(slots, str(tmp_path))


def test_replay_action_for_slot_uses_slot_step(tmp_path):
    actions = np.arange(21, dtype=np.float32).reshape(3, 7)
    slot = SimpleNamespace(slot_id=0, episode_idx=4, step=2)

    action = replay_action_for_slot(slot, {4: actions})

    np.testing.assert_array_equal(action, actions[2])


def test_validate_env_worker_config_accepts_serial_defaults():
    validate_env_worker_config(
        env_step_mode="serial",
        env_workers=1,
        parallel_envs=4,
        task_ids=[0],
        action_source="policy",
    )


def test_validate_env_worker_config_accepts_multiprocess_policy():
    validate_env_worker_config(
        env_step_mode="multiprocess",
        env_workers=2,
        parallel_envs=4,
        task_ids=[0],
        action_source="policy",
    )


@pytest.mark.parametrize("env_workers", [0, -1])
def test_validate_env_worker_config_rejects_non_positive_workers(env_workers):
    with pytest.raises(ValueError, match="env_workers"):
        validate_env_worker_config(
            env_step_mode="multiprocess",
            env_workers=env_workers,
            parallel_envs=4,
            task_ids=[0],
            action_source="policy",
        )


def test_validate_env_worker_config_rejects_too_many_workers():
    with pytest.raises(ValueError, match="env_workers"):
        validate_env_worker_config(
            env_step_mode="multiprocess",
            env_workers=5,
            parallel_envs=4,
            task_ids=[0],
            action_source="policy",
        )


def test_validate_env_worker_config_rejects_replay_multiprocess():
    with pytest.raises(ValueError, match="replay"):
        validate_env_worker_config(
            env_step_mode="multiprocess",
            env_workers=2,
            parallel_envs=4,
            task_ids=[0],
            action_source="replay",
        )


def test_validate_env_worker_config_rejects_multiple_tasks_multiprocess():
    with pytest.raises(ValueError, match="single task"):
        validate_env_worker_config(
            env_step_mode="multiprocess",
            env_workers=2,
            parallel_envs=4,
            task_ids=[0, 1],
            action_source="policy",
        )


def test_batched_eval_args_default_to_serial_env_stepping():
    args = Args()

    assert args.env_step_mode == "serial"
    assert args.env_workers == 1
    assert args.worker_timeout_sec == 300
