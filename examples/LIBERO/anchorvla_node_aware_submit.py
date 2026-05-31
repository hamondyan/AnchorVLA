from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path
from typing import Iterable, Sequence

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from examples.LIBERO.anchorvla_libero_pro_plan import write_anchorvla_eval_unit_plan


DEFAULT_SCRIPT = Path("scripts/run_scripts/slurm_libero_pro_anchorvla_suite_group_array.sbatch")


def _csv_items(raw: str) -> list[str]:
    return [item.strip() for item in raw.split(",") if item.strip()]


def filter_nodes(nodes: Sequence[str], excluded_nodes: set[str]) -> list[str]:
    return [node for node in nodes if node not in excluded_nodes]


def _export_arg(values: dict[str, str]) -> str:
    return "--export=ALL," + ",".join(f"{key}={value}" for key, value in values.items())


def build_sbatch_command(
    *,
    script: Path,
    unit: int,
    node: str,
    eval_run_id: str,
    plan_path: Path,
    result_root: Path,
    extra_export: dict[str, str] | None = None,
    sbatch_args: Sequence[str] = (),
) -> list[str]:
    export_values = {
        "EVAL_RUN_ID": eval_run_id,
        "PLAN_PATH": str(plan_path),
        "RESULT_ROOT": str(result_root),
    }
    if extra_export:
        export_values.update(extra_export)
    return [
        "sbatch",
        "--parsable",
        f"--nodelist={node}",
        f"--array={unit}",
        *sbatch_args,
        _export_arg(export_values),
        str(script),
    ]


def _run(command: Sequence[str], *, dry_run: bool) -> str:
    if dry_run:
        print(" ".join(command))
        return "DRY_RUN"
    completed = subprocess.run(command, check=True, capture_output=True, text=True)
    return completed.stdout.strip()


def _sacct_state(job_id: str) -> str:
    completed = subprocess.run(
        ["sacct", "-j", job_id, "--format=State", "--noheader", "-P"],
        check=True,
        capture_output=True,
        text=True,
    )
    states = [line.strip().split("|", 1)[0] for line in completed.stdout.splitlines() if line.strip()]
    for state in states:
        if state in {"PENDING", "RUNNING", "COMPLETING", "CONFIGURING"}:
            return state
    if any(state.startswith("FAILED") or state.startswith("CANCELLED") or state.startswith("TIMEOUT") for state in states):
        return "FAILED"
    if any(state.startswith("COMPLETED") for state in states):
        return "COMPLETED"
    return states[0] if states else "UNKNOWN"


def _squeue_state(job_id: str) -> str | None:
    completed = subprocess.run(
        ["squeue", "-j", job_id, "--noheader", "--format=%T"],
        check=True,
        capture_output=True,
        text=True,
    )
    states = [line.strip() for line in completed.stdout.splitlines() if line.strip()]
    if not states:
        return None
    if any(state in {"RUNNING", "PENDING", "COMPLETING", "CONFIGURING"} for state in states):
        return "ACTIVE"
    return states[0]


def slurm_job_state(job_id: str) -> str:
    queue_state = _squeue_state(job_id)
    if queue_state == "ACTIVE":
        return "ACTIVE"
    accounting_state = _sacct_state(job_id)
    if accounting_state == "UNKNOWN" and queue_state is not None:
        return queue_state
    return accounting_state


def wait_for_jobs(job_ids: Iterable[str], *, poll_seconds: int) -> None:
    pending = set(job_ids)
    while pending:
        finished: set[str] = set()
        failed: list[tuple[str, str]] = []
        for job_id in sorted(pending):
            state = slurm_job_state(job_id)
            if state == "COMPLETED":
                finished.add(job_id)
            elif state not in {"ACTIVE", "PENDING", "RUNNING", "COMPLETING", "CONFIGURING"}:
                failed.append((job_id, state))
        if failed:
            detail = ", ".join(f"{job_id}:{state}" for job_id, state in failed)
            raise RuntimeError(f"Submitted jobs failed: {detail}")
        pending -= finished
        if pending:
            time.sleep(poll_seconds)


def submit_units_by_node(
    *,
    units: Sequence[int],
    nodes: Sequence[str],
    script: Path,
    eval_run_id: str,
    plan_path: Path,
    result_root: Path,
    extra_export: dict[str, str],
    sbatch_args: Sequence[str],
    dry_run: bool,
    poll_seconds: int,
) -> list[str]:
    submitted: list[str] = []
    for start in range(0, len(units), len(nodes)):
        wave = units[start : start + len(nodes)]
        wave_job_ids: list[str] = []
        for unit, node in zip(wave, nodes, strict=False):
            command = build_sbatch_command(
                script=script,
                unit=unit,
                node=node,
                eval_run_id=eval_run_id,
                plan_path=plan_path,
                result_root=result_root,
                extra_export=extra_export,
                sbatch_args=sbatch_args,
            )
            job_id = _run(command, dry_run=dry_run)
            submitted.append(job_id)
            wave_job_ids.append(job_id)
            print(f"submitted unit={unit} node={node} job={job_id}")
        if not dry_run:
            wait_for_jobs(wave_job_ids, poll_seconds=poll_seconds)
    return submitted


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Submit AnchorVLA LIBERO-Pro eval units with one unit per node.")
    parser.add_argument("--nodes", required=True, help="Comma-separated node list, e.g. server23,server34.")
    parser.add_argument("--units", default="all", help="Comma-separated unit ids or 'all'.")
    parser.add_argument(
        "--exclude-nodes",
        default="server63,server45,server24,server35,server33,server40",
        help="Comma-separated nodes to skip.",
    )
    parser.add_argument("--repo-root", default="/public/home/chenglongyan/workspace/AnchorVLA-libero-pro-eval")
    parser.add_argument("--main-repo-root", default="/public/home/chenglongyan/workspace/AnchorVLA")
    parser.add_argument("--checkpoints-root", default="")
    parser.add_argument("--min-step", type=int, default=30000)
    parser.add_argument("--suite-groups", default="all")
    parser.add_argument("--eval-run-id", required=True)
    parser.add_argument("--result-root", default="")
    parser.add_argument("--plan-path", default="")
    parser.add_argument("--script", default=str(DEFAULT_SCRIPT))
    parser.add_argument("--sbatch-arg", action="append", default=[], help="Extra sbatch arg, e.g. --sbatch-arg=--exclusive.")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--poll-seconds", type=int, default=60)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    repo_root = Path(args.repo_root)
    main_repo_root = Path(args.main_repo_root)
    checkpoints_root = Path(args.checkpoints_root) if args.checkpoints_root else main_repo_root / "playground" / "Checkpoints"
    result_root = Path(args.result_root) if args.result_root else main_repo_root / "results" / "libero_pro" / args.eval_run_id
    plan_path = Path(args.plan_path) if args.plan_path else result_root / "anchorvla_eval_units.tsv"

    nodes = filter_nodes(_csv_items(args.nodes), set(_csv_items(args.exclude_nodes)))
    if not nodes:
        raise SystemExit("No nodes left after applying --exclude-nodes.")

    units = write_anchorvla_eval_unit_plan(
        plan_path,
        checkpoints_root=checkpoints_root,
        min_step=args.min_step,
        suite_groups=args.suite_groups,
    )
    if args.units == "all":
        selected_units = [unit.unit for unit in units]
    else:
        selected_units = [int(item) for item in _csv_items(args.units)]

    extra_export = {
        "REPO_ROOT": str(repo_root),
        "MAIN_REPO_ROOT": str(main_repo_root),
        "CHECKPOINTS_ROOT": str(checkpoints_root),
        "MIN_STEP": str(args.min_step),
        "SUITE_GROUPS": args.suite_groups,
    }
    submit_units_by_node(
        units=selected_units,
        nodes=nodes,
        script=repo_root / args.script,
        eval_run_id=args.eval_run_id,
        plan_path=plan_path,
        result_root=result_root,
        extra_export=extra_export,
        sbatch_args=tuple(args.sbatch_arg),
        dry_run=args.dry_run,
        poll_seconds=args.poll_seconds,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
