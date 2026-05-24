def partition_trial_indices(total_trials: int, parallel_envs: int):
    if parallel_envs <= 0:
        raise ValueError(f"parallel_envs must be positive, got {parallel_envs}")
    for start in range(0, total_trials, parallel_envs):
        yield list(range(start, min(start + parallel_envs, total_trials)))


def validate_batched_eval_task_ids(task_ids: list[int]) -> int:
    if len(task_ids) != 1:
        raise ValueError(f"Batched eval expects exactly one task id, got {task_ids}")
    return task_ids[0]
