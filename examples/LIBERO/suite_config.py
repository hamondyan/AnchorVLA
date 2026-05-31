from __future__ import annotations

from collections.abc import Mapping
from typing import Any

_MAX_STEPS_BY_BASE_SUITE: dict[str, int] = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
    "libero_90": 400,
}


def _base_suite_name(task_suite_name: str) -> str:
    for base_suite in sorted(_MAX_STEPS_BY_BASE_SUITE, key=len, reverse=True):
        if task_suite_name == base_suite:
            return base_suite
    raise ValueError(
        f"Unknown LIBERO task suite: {task_suite_name}. "
        f"Known base suites: {sorted(_MAX_STEPS_BY_BASE_SUITE)}"
    )


def get_suite_max_steps(task_suite_name: str) -> int:
    return _MAX_STEPS_BY_BASE_SUITE[_base_suite_name(task_suite_name)]


def ensure_suite_registered(task_suite_name: str, benchmark_dict: Mapping[str, Any]) -> str:
    if task_suite_name in benchmark_dict:
        return task_suite_name
    available_suites = ", ".join(sorted(benchmark_dict))
    raise ValueError(
        f"Task suite is not registered in the active LIBERO checkout: {task_suite_name}. "
        f"Available suites: {available_suites}"
    )


def parse_task_ids(raw_task_ids: str, num_tasks: int) -> list[int]:
    if raw_task_ids == "":
        return list(range(num_tasks))

    task_ids: list[int] = []
    for raw_id in raw_task_ids.split(","):
        raw_id = raw_id.strip()
        if raw_id == "":
            raise ValueError(f"Invalid empty task id in task id list: {raw_task_ids!r}")
        try:
            task_id = int(raw_id)
        except ValueError as exc:
            raise ValueError(f"Invalid task id {raw_id!r}; expected integer ids") from exc
        if task_id < 0 or task_id >= num_tasks:
            raise ValueError(f"Task id {task_id} is out of range [0, {num_tasks - 1}]")
        task_ids.append(task_id)
    return task_ids
