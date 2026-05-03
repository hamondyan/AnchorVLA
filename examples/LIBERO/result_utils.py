import json
from pathlib import Path
from typing import Any, Iterable, Mapping


RESULTS_FILENAME = "eval_results.json"


def _success_rate(successes: int, episodes: int) -> float:
    if episodes == 0:
        return 0.0
    return float(successes) / float(episodes)


def build_eval_summary(
    *,
    task_suite_name: str,
    num_trials_per_task: int,
    total_episodes: int,
    total_successes: int,
    tasks: Iterable[Mapping[str, Any]],
) -> dict[str, Any]:
    task_summaries = []
    for task in tasks:
        episodes = int(task["episodes"])
        successes = int(task["successes"])
        task_summaries.append(
            {
                "task_id": int(task["task_id"]),
                "task_description": str(task["task_description"]),
                "episodes": episodes,
                "successes": successes,
                "success_rate": _success_rate(successes, episodes),
            }
        )

    return {
        "task_suite_name": task_suite_name,
        "num_trials_per_task": num_trials_per_task,
        "total_episodes": total_episodes,
        "total_successes": total_successes,
        "total_success_rate": _success_rate(total_successes, total_episodes),
        "tasks": task_summaries,
    }


def save_eval_summary(
    output_dir: str | Path,
    summary: Mapping[str, Any],
    filename: str = RESULTS_FILENAME,
) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / filename
    output_path.write_text(json.dumps(summary, indent=2) + "\n")
    return output_path
