import pytest
import numpy as np
from types import SimpleNamespace

from examples.LIBERO.batched_eval_utils import (
    load_replay_actions,
    partition_trial_indices,
    replay_action_for_slot,
    validate_batched_eval_task_ids,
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
