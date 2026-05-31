from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


OFFICIAL_BASE_ORDER: tuple[tuple[str, str], ...] = (
    ("LIBERO-Goal", "libero_goal"),
    ("LIBERO-Spatial", "libero_spatial"),
    ("LIBERO-10", "libero_10"),
    ("LIBERO-Object", "libero_object"),
)
OFFICIAL_PERTURBATION_ORDER: tuple[tuple[str, str], ...] = (
    ("Obj", "object"),
    ("Pos", "swap"),
    ("Sem", "lan"),
    ("Task", "task"),
    ("Env", "env"),
)


@dataclass(frozen=True)
class LeaderboardOutputs:
    csv_path: Path
    json_path: Path
    md_path: Path


@dataclass(frozen=True)
class TaskResult:
    experiment: str
    step: int
    suite: str
    task_id: int
    episodes: int
    successes: int
    path: Path


def _parse_step(path: Path) -> int | None:
    for parent in path.parents:
        if parent.name.startswith("steps_"):
            raw_step = parent.name.removeprefix("steps_")
            if raw_step.isdigit():
                return int(raw_step)
    return None


def _parse_experiment(path: Path) -> str | None:
    for parent in path.parents:
        if parent.name.startswith("anchorvla_"):
            return parent.name
    return None


def _suite_name_from_path(path: Path) -> str | None:
    for parent in path.parents:
        if parent.name.startswith("libero_"):
            return parent.name
    return None


def _iter_task_results(result_root: Path) -> list[TaskResult]:
    rows: list[TaskResult] = []
    for result_path in sorted(result_root.rglob("eval_results.json")):
        experiment = _parse_experiment(result_path)
        step = _parse_step(result_path)
        suite_from_path = _suite_name_from_path(result_path)
        if experiment is None or step is None or suite_from_path is None:
            continue

        data = json.loads(result_path.read_text())
        tasks = data.get("tasks", [])
        if len(tasks) != 1:
            raise ValueError(f"Expected one task row in {result_path}, got {len(tasks)}")
        task = tasks[0]
        suite = str(data.get("task_suite_name") or suite_from_path)
        rows.append(
            TaskResult(
                experiment=experiment,
                step=step,
                suite=suite,
                task_id=int(task["task_id"]),
                episodes=int(data["total_episodes"]),
                successes=int(data["total_successes"]),
                path=result_path,
            )
        )
    return rows


def _expected_suites() -> list[str]:
    return [
        f"{base}_{perturbation}"
        for _label, base in OFFICIAL_BASE_ORDER
        for _short, perturbation in OFFICIAL_PERTURBATION_ORDER
    ]


def _fieldnames() -> list[str]:
    fields = ["Model"]
    for suite_label, _base in OFFICIAL_BASE_ORDER:
        for perturbation_label, _perturbation in OFFICIAL_PERTURBATION_ORDER:
            fields.append(f"{suite_label} {perturbation_label}")
    fields.extend(["Total", "Episodes", "Expected Episodes", "Complete"])
    return fields


def _format_rate(successes: int, episodes: int) -> str:
    if episodes == 0:
        return "0.0000"
    return f"{successes / episodes:.4f}"


def _build_rows(
    task_results: Iterable[TaskResult],
    *,
    expected_trials_per_task: int,
    task_ids: tuple[int, ...],
    strict: bool,
) -> list[dict[str, str]]:
    expected_suites = _expected_suites()
    grouped: dict[tuple[str, int], list[TaskResult]] = defaultdict(list)
    for result in task_results:
        grouped[(result.experiment, result.step)].append(result)

    rows: list[dict[str, str]] = []
    expected_suite_task_pairs = {(suite, task_id) for suite in expected_suites for task_id in task_ids}
    expected_episodes = len(expected_suite_task_pairs) * expected_trials_per_task
    for (experiment, step), results in sorted(grouped.items()):
        by_suite_task = {(result.suite, result.task_id): result for result in results}
        missing = sorted(expected_suite_task_pairs - set(by_suite_task))
        if strict and missing:
            raise ValueError(f"{experiment}/steps_{step} missing {len(missing)} task results: {missing[:10]}")

        row: dict[str, str] = {"Model": f"{experiment}/steps_{step}"}
        total_successes = 0
        total_episodes = 0
        complete = not missing
        for suite_label, base in OFFICIAL_BASE_ORDER:
            for perturbation_label, perturbation in OFFICIAL_PERTURBATION_ORDER:
                suite = f"{base}_{perturbation}"
                suite_results = [
                    by_suite_task[(suite, task_id)]
                    for task_id in task_ids
                    if (suite, task_id) in by_suite_task
                ]
                successes = sum(result.successes for result in suite_results)
                episodes = sum(result.episodes for result in suite_results)
                if episodes != len(task_ids) * expected_trials_per_task:
                    complete = False
                total_successes += successes
                total_episodes += episodes
                row[f"{suite_label} {perturbation_label}"] = _format_rate(successes, episodes)

        row["Total"] = _format_rate(total_successes, total_episodes)
        row["Episodes"] = str(total_episodes)
        row["Expected Episodes"] = str(expected_episodes)
        row["Complete"] = str(complete and total_episodes == expected_episodes)
        rows.append(row)
    return rows


def _write_markdown(path: Path, rows: list[dict[str, str]]) -> None:
    fields = _fieldnames()
    lines = [
        "# AnchorVLA LIBERO-Pro Leaderboard Format",
        "",
        "Mapping: `Obj=*_object`, `Pos=*_swap`, `Sem=*_lan`, `Task=*_task`, `Env=*_env`.",
        "",
        "| " + " | ".join(fields) + " |",
        "| " + " | ".join(["---"] + ["---:"] * (len(fields) - 1)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row[field] for field in fields) + " |")
    path.write_text("\n".join(lines) + "\n")


def write_anchorvla_official_leaderboard(
    result_root: str | Path,
    *,
    expected_trials_per_task: int = 50,
    task_ids: tuple[int, ...] = tuple(range(10)),
    strict: bool = True,
) -> LeaderboardOutputs:
    result_root = Path(result_root)
    if not result_root.is_dir():
        raise FileNotFoundError(f"Missing result root: {result_root}")

    rows = _build_rows(
        _iter_task_results(result_root),
        expected_trials_per_task=expected_trials_per_task,
        task_ids=task_ids,
        strict=strict,
    )

    csv_path = result_root / "anchorvla_leaderboard_official_format.csv"
    json_path = result_root / "anchorvla_leaderboard_official_format.json"
    md_path = result_root / "anchorvla_leaderboard_official_format.md"

    fieldnames = _fieldnames()
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    json_path.write_text(json.dumps(rows, indent=2) + "\n")
    _write_markdown(md_path, rows)

    return LeaderboardOutputs(csv_path=csv_path, json_path=json_path, md_path=md_path)


def _parse_task_ids(raw_task_ids: str) -> tuple[int, ...]:
    return tuple(int(item.strip()) for item in raw_task_ids.split(",") if item.strip())


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize AnchorVLA LIBERO-Pro array results.")
    parser.add_argument("result_root", type=Path)
    parser.add_argument("--expected-trials-per-task", type=int, default=50)
    parser.add_argument("--task-ids", default="0,1,2,3,4,5,6,7,8,9")
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()

    outputs = write_anchorvla_official_leaderboard(
        args.result_root,
        expected_trials_per_task=args.expected_trials_per_task,
        task_ids=_parse_task_ids(args.task_ids),
        strict=not args.allow_partial,
    )
    print(f"csv={outputs.csv_path}")
    print(f"json={outputs.json_path}")
    print(f"md={outputs.md_path}")


if __name__ == "__main__":
    main()
