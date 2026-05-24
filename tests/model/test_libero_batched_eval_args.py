import pytest

from examples.LIBERO.batched_eval_utils import (
    partition_trial_indices,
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
