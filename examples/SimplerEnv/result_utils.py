import argparse
import json
from pathlib import Path
from typing import Any


RESULTS_FILENAME = "eval_results.json"
TASK_RESULTS_FILENAME = "task_results.jsonl"
TASK_SUMMARY_FILENAME = "task_summary.md"

GOOGLE_TASK_ORDER = [
    "Pick Coke Can",
    "Move Near",
    "Open/Close Drawer",
    "Open Top Drawer and Place Apple",
]
WIDOWX_TASK_ORDER = [
    "Put Spoon on Towel",
    "Put Carrot on Plate",
    "Stack Green Block on Yellow Block",
    "Put Eggplant in Yellow Basket",
]
WIDOWX_TASK_NAMES = {
    "PutSpoonOnTableClothInScene-v0": "Put Spoon on Towel",
    "PutCarrotOnPlateInScene-v0": "Put Carrot on Plate",
    "StackGreenCubeOnYellowCubeBakedTexInScene-v0": "Stack Green Block on Yellow Block",
    "PutEggplantInBasketScene-v0": "Put Eggplant in Yellow Basket",
}


def _success_rate(successes: int, episodes: int) -> float:
    if episodes == 0:
        return 0.0
    return float(successes) / float(episodes)


def _checkpoint_result_dir(logging_dir: str | Path, ckpt_path: str | Path) -> Path:
    ckpt_name = str(ckpt_path).rstrip("/").split("/")[-1]
    return Path(logging_dir) / ckpt_name


def _optional_arg(args: Any, name: str) -> Any:
    return getattr(args, name, None)


def _success_record(args: Any, success_arr: Any) -> dict[str, Any]:
    successes_by_episode = [bool(success) for success in success_arr]
    episodes = len(successes_by_episode)
    successes = sum(successes_by_episode)
    failures = episodes - successes
    return {
        "task_name": args.env_name,
        "scene_name": args.scene_name,
        "robot": args.robot,
        "policy_setup": args.policy_setup,
        "additional_env_build_kwargs": _optional_arg(args, "additional_env_build_kwargs"),
        "additional_env_save_tags": _optional_arg(args, "additional_env_save_tags"),
        "episodes": episodes,
        "successes": successes,
        "failures": failures,
        "success_rate": _success_rate(successes, episodes),
        "success_arr": successes_by_episode,
    }


def _load_task_records(ckpt_result_dir: Path) -> list[dict[str, Any]]:
    task_results_path = ckpt_result_dir / TASK_RESULTS_FILENAME
    records = []
    for line in task_results_path.read_text().splitlines():
        records.append(json.loads(line))
    if not records:
        raise ValueError(f"No SimplerEnv task results found in: {task_results_path}")
    return records


def _success_rate_percent(successes: int, episodes: int) -> float:
    return round(_success_rate(successes, episodes) * 100.0, 1)


def _record_task_display_name(record: dict[str, Any]) -> str:
    task_name = record["task_name"]
    if task_name in WIDOWX_TASK_NAMES:
        return WIDOWX_TASK_NAMES[task_name]
    if "CokeCan" in task_name:
        return "Pick Coke Can"
    if task_name.startswith("MoveNear"):
        return "Move Near"
    if task_name.startswith(("Open", "Close")) and "Drawer" in task_name:
        return "Open/Close Drawer"
    if task_name.startswith("PlaceIntoClosed") and "Drawer" in task_name:
        return "Open Top Drawer and Place Apple"
    return task_name


def _infer_task_summary_title(records: list[dict[str, Any]]) -> str:
    policy_setups = {record.get("policy_setup") for record in records}
    robots = {record.get("robot") for record in records}
    if "widowx_bridge" in policy_setups or "widowx" in robots:
        return "WidowX Robot"
    if "google_robot" in policy_setups or "google_robot_static" in robots:
        has_visual_matching_urdf = any(
            isinstance(record.get("additional_env_build_kwargs"), dict)
            and "urdf_version" in record["additional_env_build_kwargs"]
            for record in records
        )
        if has_visual_matching_urdf:
            return "Google Robot (Visual Matching)"
        return "Google Robot (Variant Aggregation)"
    return "SimplerEnv"


def _task_order_for_title(suite_title: str) -> list[str]:
    if suite_title == "WidowX Robot":
        return WIDOWX_TASK_ORDER
    if suite_title.startswith("Google Robot"):
        return GOOGLE_TASK_ORDER
    return []


def build_task_summary_markdown(records: list[dict[str, Any]], suite_title: str | None = None) -> str:
    if not records:
        raise ValueError("No SimplerEnv task result records to summarize")

    if suite_title is None:
        suite_title = _infer_task_summary_title(records)

    task_counts: dict[str, dict[str, int]] = {}
    for record in records:
        display_name = _record_task_display_name(record)
        counts = task_counts.setdefault(display_name, {"episodes": 0, "successes": 0})
        counts["episodes"] += int(record["episodes"])
        counts["successes"] += int(record["successes"])

    ordered_names = [name for name in _task_order_for_title(suite_title) if name in task_counts]
    ordered_names.extend(name for name in sorted(task_counts) if name not in ordered_names)

    rows = []
    success_rates = []
    for name in ordered_names:
        counts = task_counts[name]
        success_rate = _success_rate_percent(counts["successes"], counts["episodes"])
        success_rates.append(success_rate)
        rows.append(f"| {name} | {success_rate:.1f} |")

    average = round(sum(success_rates) / len(success_rates), 1)
    rows.append(f"| **Average** | **{average:.1f}** |")

    return "\n".join(
        [
            f"### {suite_title}",
            "",
            "| Task | Success Rate (%) |",
            "| ---- | ---------------- |",
            *rows,
            "",
        ]
    )


def build_result_completeness_report(
    records: list[dict[str, Any]],
    expected_runs: int | None = None,
    expected_episodes: int | None = None,
) -> dict[str, Any]:
    actual_runs = len(records)
    actual_episodes = sum(int(record["episodes"]) for record in records)
    zero_episode_records = [
        index for index, record in enumerate(records) if int(record["episodes"]) == 0
    ]
    mismatched_success_arr_records = [
        index
        for index, record in enumerate(records)
        if len(record.get("success_arr", [])) != int(record["episodes"])
    ]

    complete = (
        (expected_runs is None or actual_runs == expected_runs)
        and (expected_episodes is None or actual_episodes == expected_episodes)
        and not zero_episode_records
        and not mismatched_success_arr_records
    )
    return {
        "expected_runs": expected_runs,
        "actual_runs": actual_runs,
        "expected_episodes": expected_episodes,
        "actual_episodes": actual_episodes,
        "zero_episode_records": zero_episode_records,
        "mismatched_success_arr_records": mismatched_success_arr_records,
        "complete": complete,
    }


def validate_result_completeness(
    records: list[dict[str, Any]],
    expected_runs: int | None = None,
    expected_episodes: int | None = None,
) -> dict[str, Any]:
    report = build_result_completeness_report(
        records,
        expected_runs=expected_runs,
        expected_episodes=expected_episodes,
    )
    errors = []
    if expected_runs is not None and report["actual_runs"] != expected_runs:
        errors.append(
            f"Expected {expected_runs} task result records, got {report['actual_runs']}"
        )
    if expected_episodes is not None and report["actual_episodes"] != expected_episodes:
        errors.append(
            f"Expected {expected_episodes} episodes, got {report['actual_episodes']}"
        )
    if report["zero_episode_records"]:
        errors.append(f"Records with zero episodes: {report['zero_episode_records']}")
    if report["mismatched_success_arr_records"]:
        errors.append(
            "Records with success_arr length mismatch: "
            f"{report['mismatched_success_arr_records']}"
        )
    if errors:
        raise ValueError("; ".join(errors))
    return report


def save_simpler_env_task_result(
    logging_dir: str | Path,
    ckpt_path: str | Path,
    args: Any,
    success_arr: Any,
    filename: str = TASK_RESULTS_FILENAME,
) -> Path:
    ckpt_result_dir = _checkpoint_result_dir(logging_dir, ckpt_path)
    ckpt_result_dir.mkdir(parents=True, exist_ok=True)
    output_path = ckpt_result_dir / filename
    record = _success_record(args, success_arr)
    with output_path.open("a") as f:
        f.write(json.dumps(record) + "\n")
    return output_path


def build_simpler_env_eval_summary_from_records(
    records: list[dict[str, Any]],
    checkpoint: str,
    task_suite_name: str = "simpler_env",
) -> dict[str, Any]:
    if not records:
        raise ValueError("No SimplerEnv task result records to summarize")

    counts: dict[str, dict[str, Any]] = {}
    total_episodes = 0
    total_successes = 0
    for record in records:
        task_name = record["task_name"]
        task_counts = counts.setdefault(
            task_name,
            {
                "runs": 0,
                "episodes": 0,
                "successes": 0,
                "failures": 0,
                "scene_names": set(),
            },
        )
        task_counts["runs"] += 1
        task_counts["episodes"] += record["episodes"]
        task_counts["successes"] += record["successes"]
        task_counts["failures"] += record["failures"]
        task_counts["scene_names"].add(record["scene_name"])
        total_episodes += record["episodes"]
        total_successes += record["successes"]

    tasks = []
    for task_id, (task_name, task_counts) in enumerate(sorted(counts.items())):
        episodes = task_counts["episodes"]
        successes = task_counts["successes"]
        tasks.append(
            {
                "task_id": task_id,
                "task_name": task_name,
                "scene_names": sorted(task_counts["scene_names"]),
                "runs": task_counts["runs"],
                "episodes": episodes,
                "successes": successes,
                "failures": task_counts["failures"],
                "success_rate": _success_rate(successes, episodes),
            }
        )

    return {
        "task_suite_name": task_suite_name,
        "checkpoint": checkpoint,
        "total_episodes": total_episodes,
        "total_successes": total_successes,
        "total_failures": total_episodes - total_successes,
        "total_success_rate": _success_rate(total_successes, total_episodes),
        "runs": records,
        "tasks": tasks,
    }


def save_simpler_env_eval_summary(
    logging_dir: str | Path,
    ckpt_path: str | Path,
    filename: str = RESULTS_FILENAME,
    expected_runs: int | None = None,
    expected_episodes: int | None = None,
) -> Path:
    ckpt_result_dir = _checkpoint_result_dir(logging_dir, ckpt_path)
    if not ckpt_result_dir.is_dir():
        raise FileNotFoundError(f"SimplerEnv result directory does not exist: {ckpt_result_dir}")
    records = _load_task_records(ckpt_result_dir)
    completeness = validate_result_completeness(
        records,
        expected_runs=expected_runs,
        expected_episodes=expected_episodes,
    )
    summary = build_simpler_env_eval_summary_from_records(
        records,
        checkpoint=ckpt_result_dir.name,
    )
    summary["completeness"] = completeness
    output_path = ckpt_result_dir / filename
    output_path.write_text(json.dumps(summary, indent=2) + "\n")
    task_summary_path = ckpt_result_dir / TASK_SUMMARY_FILENAME
    task_summary_path.write_text(build_task_summary_markdown(records) + "\n")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize saved SimplerEnv task results.")
    parser.add_argument("--logging-dir", required=True)
    parser.add_argument("--ckpt-path", required=True)
    parser.add_argument("--expected-runs", type=int, default=None)
    parser.add_argument("--expected-episodes", type=int, default=None)
    args = parser.parse_args()
    output_path = save_simpler_env_eval_summary(
        args.logging_dir,
        args.ckpt_path,
        expected_runs=args.expected_runs,
        expected_episodes=args.expected_episodes,
    )
    print(f"Saved evaluation results to: {output_path}")
    print(f"Saved task summary to: {output_path.parent / TASK_SUMMARY_FILENAME}")


if __name__ == "__main__":
    main()
