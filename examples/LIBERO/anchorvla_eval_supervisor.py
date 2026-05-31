from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path
import subprocess
from typing import Sequence

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from examples.LIBERO.anchorvla_eval_watchdog import (
    DEFAULT_EXCLUDED_NODES,
    DEFAULT_SCRIPT,
    EvalJob,
    _csv_items,
    _has_all_expected_results,
    _unit_result_root,
    classify_job,
    collect_root_job_ids,
    list_jobs,
    merge_jobs_for_watch,
    parse_plan,
    remember_root_job_id,
    resubmit_command_for_job,
    _sacct_failed_jobs,
    _scancel,
    _run,
    _sacct_running_jobs,
)
from examples.LIBERO.anchorvla_node_aware_submit import build_sbatch_command, filter_nodes


def completed_unit_ids(units: dict[int, object], result_root: Path) -> set[int]:
    completed: set[int] = set()
    for unit_id, unit in units.items():
        try:
            is_complete = _has_all_expected_results(_unit_result_root(result_root, unit), unit)
        except (OSError, TimeoutError):
            is_complete = False
        if is_complete:
            completed.add(unit_id)
    return completed


def active_unit_ids(jobs: Sequence[EvalJob]) -> set[int]:
    return {job.array_task_id for job in jobs if job.state in {"RUNNING", "PENDING", "CONFIGURING", "COMPLETING", "ACTIVE"}}


def units_to_submit(
    units: dict[int, object],
    result_root: Path,
    active_jobs: Sequence[EvalJob],
    deferred_units: Sequence[int] = (),
    include_experiments: set[str] | None = None,
) -> list[int]:
    blocked = completed_unit_ids(units, result_root) | active_unit_ids(active_jobs)
    ready = [unit_id for unit_id in sorted(units) if unit_id not in blocked]
    if include_experiments is not None:
        ready = [unit_id for unit_id in ready if units[unit_id].experiment in include_experiments]
    deferred = [unit_id for unit_id in deferred_units if unit_id in ready]
    return deferred + [unit_id for unit_id in ready if unit_id not in set(deferred)]


def parse_scontrol_requested_node(raw: str) -> str | None:
    for part in raw.split():
        if part.startswith("ReqNodeList="):
            value = part.split("=", 1)[1]
            return value or None
    return None


def normalize_slurm_array_job_id(job_id: str) -> str:
    if "_[" in job_id and job_id.endswith("]"):
        root, task = job_id.split("_[", 1)
        return f"{root}_{task[:-1]}"
    return job_id


def parse_deferred_units(raw: str) -> list[int]:
    return [int(item) for item in _csv_items(raw)]


def requested_node_for_job(job_id: str) -> str | None:
    completed = subprocess.run(
        ["scontrol", "show", "job", normalize_slurm_array_job_id(job_id)],
        check=True,
        capture_output=True,
        text=True,
    )
    return parse_scontrol_requested_node(completed.stdout)


def occupied_nodes(active_jobs: Sequence[EvalJob]) -> set[str]:
    nodes: set[str] = set()
    for job in active_jobs:
        if job.state == "RUNNING" and job.node:
            nodes.add(job.node)
        elif job.state == "PENDING":
            requested = requested_node_for_job(job.job_id)
            if requested:
                nodes.add(requested)
    return nodes


def available_submission_nodes(
    *,
    nodes: Sequence[str],
    excluded_nodes: set[str],
    occupied_nodes: set[str],
    reserved_nodes: set[str],
) -> list[str]:
    unavailable = occupied_nodes | reserved_nodes
    return [node for node in filter_nodes(nodes, excluded_nodes) if node not in unavailable]


def submit_unit(
    *,
    unit: int,
    node: str,
    eval_run_id: str,
    plan_path: Path,
    result_root: Path,
    script: Path,
    dry_run: bool,
) -> str:
    command = build_sbatch_command(
        script=script,
        unit=unit,
        node=node,
        eval_run_id=eval_run_id,
        plan_path=plan_path,
        result_root=result_root,
        extra_export={"PLAN_PATH": str(plan_path), "RESULT_ROOT": str(result_root)},
    )
    return _run(command, dry_run=dry_run)


def watchdog_once(
    *,
    eval_run_id: str,
    result_root: Path,
    plan_path: Path,
    nodes: Sequence[str],
    excluded_nodes: set[str],
    script: Path,
    job_name: str,
    explicit_job_ids: list[str],
    stall_seconds: int,
    carried_deferred_units: Sequence[int],
    dry_run: bool,
) -> tuple[set[str], list[int]]:
    units = parse_plan(plan_path)
    active_jobs = list_jobs(job_name)
    root_job_ids = collect_root_job_ids(active_jobs, explicit_job_ids)
    running_jobs_from_accounting = _sacct_running_jobs(root_job_ids, units, job_name)
    active_jobs = merge_jobs_for_watch(active_jobs, running_jobs_from_accounting)
    failed_jobs = _sacct_failed_jobs(root_job_ids)
    jobs = merge_jobs_for_watch(active_jobs, failed_jobs)
    active_nodes = occupied_nodes(active_jobs)
    bad_nodes = set(excluded_nodes)
    reserved_nodes: set[str] = set()
    deferred_units: list[int] = [unit for unit in carried_deferred_units if unit not in active_unit_ids(active_jobs)]
    for job in jobs:
        decision = classify_job(job, units=units, result_root=result_root, stall_seconds=stall_seconds, now=time.time())
        print(f"watchdog {job.job_id} {decision.status}: {decision.reason}", flush=True)
        if decision.status not in {"failed", "stalled"}:
            continue
        if decision.bad_node:
            bad_nodes.add(decision.bad_node)
        if job.state == "RUNNING":
            _scancel(job.job_id, dry_run=dry_run)
        try:
            command = resubmit_command_for_job(
                job,
                eval_run_id=eval_run_id,
                plan_path=plan_path,
                result_root=result_root,
                nodes=nodes,
                excluded_nodes=bad_nodes,
                script=script,
                active_nodes=active_nodes,
                extra_export={"PLAN_PATH": str(plan_path), "RESULT_ROOT": str(result_root)},
            )
        except RuntimeError as exc:
            print(f"watchdog deferred unit={job.array_task_id} old_job={job.job_id}: {exc}", flush=True)
            deferred_units.append(job.array_task_id)
            continue
        new_job_id = _run(command, dry_run=dry_run)
        remember_root_job_id(explicit_job_ids, new_job_id)
        node = next((part.removeprefix("--nodelist=") for part in command if part.startswith("--nodelist=")), "")
        if node:
            reserved_nodes.add(node)
        print(f"watchdog resubmitted unit={job.array_task_id} old_job={job.job_id} new_job={new_job_id}", flush=True)
    return reserved_nodes, deferred_units


def submit_new_units_once(
    *,
    eval_run_id: str,
    result_root: Path,
    plan_path: Path,
    nodes: Sequence[str],
    excluded_nodes: set[str],
    script: Path,
    job_name: str,
    explicit_job_ids: list[str],
    reserved_nodes: set[str],
    deferred_units: Sequence[int],
    include_experiments: set[str] | None,
    max_active_jobs: int,
    dry_run: bool,
) -> None:
    units = parse_plan(plan_path)
    active_jobs = list_jobs(job_name)
    root_job_ids = collect_root_job_ids(active_jobs, explicit_job_ids)
    active_jobs = merge_jobs_for_watch(active_jobs, _sacct_running_jobs(root_job_ids, units, job_name))
    occupied = occupied_nodes(active_jobs)
    active_count = sum(1 for job in active_jobs if job.state in {"RUNNING", "PENDING", "CONFIGURING", "COMPLETING", "ACTIVE"})
    slots = max(0, max_active_jobs - active_count)
    if slots == 0:
        return
    available_nodes = available_submission_nodes(
        nodes=nodes,
        excluded_nodes=excluded_nodes,
        occupied_nodes=occupied,
        reserved_nodes=reserved_nodes,
    )
    pending_units = units_to_submit(
        units,
        result_root,
        active_jobs,
        deferred_units=deferred_units,
        include_experiments=include_experiments,
    )
    for unit_id, node in zip(pending_units[:slots], available_nodes[:slots], strict=False):
        try:
            job_id = submit_unit(
                unit=unit_id,
                node=node,
                eval_run_id=eval_run_id,
                plan_path=plan_path,
                result_root=result_root,
                script=script,
                dry_run=dry_run,
            )
        except subprocess.CalledProcessError as exc:
            stderr = exc.stderr.strip() if exc.stderr else str(exc)
            print(f"submit failed unit={unit_id} node={node}: {stderr}", flush=True)
            continue
        remember_root_job_id(explicit_job_ids, job_id)
        print(f"submitted unit={unit_id} node={node} job={job_id}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Supervise AnchorVLA LIBERO-Pro suite-group eval submission.")
    parser.add_argument("--eval-run-id", required=True)
    parser.add_argument("--result-root", required=True)
    parser.add_argument("--plan-path", default="")
    parser.add_argument("--nodes", required=True)
    parser.add_argument("--exclude-nodes", default=DEFAULT_EXCLUDED_NODES)
    parser.add_argument("--script", default=str(DEFAULT_SCRIPT))
    parser.add_argument("--job-name", default="libpro_avla_sg")
    parser.add_argument("--job-ids", default="")
    parser.add_argument("--deferred-units", default="", help="Comma-separated unit ids to prioritize when a node frees up.")
    parser.add_argument("--include-experiments", default="", help="Comma-separated experiment names to submit.")
    parser.add_argument("--max-active-jobs", type=int, default=11)
    parser.add_argument("--stall-seconds", type=int, default=900)
    parser.add_argument("--poll-seconds", type=int, default=120)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    result_root = Path(args.result_root)
    plan_path = Path(args.plan_path) if args.plan_path else result_root / "anchorvla_eval_units.tsv"
    nodes = _csv_items(args.nodes)
    excluded_nodes = set(_csv_items(args.exclude_nodes))
    explicit_job_ids = _csv_items(args.job_ids)
    include_experiments = set(_csv_items(args.include_experiments)) if args.include_experiments else None
    deferred_units: list[int] = parse_deferred_units(args.deferred_units)
    while True:
        try:
            reserved_nodes, deferred_units = watchdog_once(
                eval_run_id=args.eval_run_id,
                result_root=result_root,
                plan_path=plan_path,
                nodes=nodes,
                excluded_nodes=excluded_nodes,
                script=Path(args.script),
                job_name=args.job_name,
                explicit_job_ids=explicit_job_ids,
                carried_deferred_units=deferred_units,
                stall_seconds=args.stall_seconds,
                dry_run=args.dry_run,
            )
            submit_new_units_once(
                eval_run_id=args.eval_run_id,
                result_root=result_root,
                plan_path=plan_path,
                nodes=nodes,
                excluded_nodes=excluded_nodes,
                script=Path(args.script),
                job_name=args.job_name,
                explicit_job_ids=explicit_job_ids,
                reserved_nodes=reserved_nodes,
                deferred_units=deferred_units,
                include_experiments=include_experiments,
                max_active_jobs=args.max_active_jobs,
                dry_run=args.dry_run,
            )
        except (OSError, TimeoutError, subprocess.TimeoutExpired) as exc:
            print(f"supervisor transient filesystem/slurm error: {exc}; retrying next poll", flush=True)
        if args.once:
            break
        time.sleep(args.poll_seconds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
