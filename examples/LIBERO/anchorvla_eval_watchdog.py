from __future__ import annotations

import argparse
import subprocess
import sys
import time
from dataclasses import dataclass
from contextlib import suppress
from pathlib import Path
from typing import Sequence

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from examples.LIBERO.anchorvla_node_aware_submit import build_sbatch_command, filter_nodes


DEFAULT_SCRIPT = Path("scripts/run_scripts/slurm_libero_pro_anchorvla_suite_group_array.sbatch")
DEFAULT_EXCLUDED_NODES = "server63,server45,server24,server35,server33,server40"


@dataclass(frozen=True)
class EvalUnit:
    unit: int
    experiment: str
    step: int
    suite_group: str
    checkpoint: Path
    suites: tuple[str, ...]


@dataclass(frozen=True)
class EvalJob:
    job_id: str
    array_task_id: int
    state: str
    node: str
    elapsed_seconds: int


@dataclass(frozen=True)
class WatchDecision:
    status: str
    job_id: str
    unit: int | None
    bad_node: str | None
    reason: str


def _csv_items(raw: str) -> list[str]:
    return [item.strip() for item in raw.split(",") if item.strip()]


def parse_plan(plan_path: Path) -> dict[int, EvalUnit]:
    units: dict[int, EvalUnit] = {}
    with plan_path.open() as handle:
        header = handle.readline().rstrip("\n").split("\t")
        if header != ["unit", "experiment", "step", "suite_group", "checkpoint", "suites"]:
            raise ValueError(f"Unexpected plan header in {plan_path}: {header}")
        for line in handle:
            if not line.strip():
                continue
            unit, experiment, step, suite_group, checkpoint, suites = line.rstrip("\n").split("\t")
            units[int(unit)] = EvalUnit(
                unit=int(unit),
                experiment=experiment,
                step=int(step),
                suite_group=suite_group,
                checkpoint=Path(checkpoint),
                suites=tuple(_csv_items(suites)),
            )
    return units


def _parse_elapsed(raw: str) -> int:
    days = 0
    time_part = raw
    if "-" in raw:
        day_part, time_part = raw.split("-", 1)
        days = int(day_part)
    pieces = [int(piece) for piece in time_part.split(":")]
    if len(pieces) == 3:
        hours, minutes, seconds = pieces
    elif len(pieces) == 2:
        hours = 0
        minutes, seconds = pieces
    else:
        raise ValueError(f"Unsupported elapsed time: {raw}")
    return days * 86400 + hours * 3600 + minutes * 60 + seconds


def _array_task_id(job_id: str) -> int:
    if "_" not in job_id:
        raise ValueError(f"Expected Slurm array job id with task suffix, got {job_id}")
    task_id = job_id.rsplit("_", 1)[1]
    if task_id.startswith("[") and task_id.endswith("]"):
        task_id = task_id[1:-1]
    return int(task_id)


def collect_root_job_ids(running_jobs: Sequence[EvalJob], explicit_job_ids: Sequence[str]) -> list[str]:
    root_job_ids = {job.job_id.split("_", 1)[0] for job in running_jobs}
    root_job_ids.update(job_id.split("_", 1)[0] for job_id in explicit_job_ids)
    return sorted(root_job_ids)


def remember_root_job_id(job_ids: list[str], job_id: str) -> None:
    root_job_id = job_id.split("_", 1)[0]
    if root_job_id and root_job_id != "DRY_RUN" and root_job_id not in job_ids:
        job_ids.append(root_job_id)


def merge_jobs_for_watch(active_jobs: Sequence[EvalJob], failed_jobs: Sequence[EvalJob]) -> list[EvalJob]:
    jobs_by_unit = {job.array_task_id: job for job in active_jobs}
    for job in failed_jobs:
        jobs_by_unit.setdefault(job.array_task_id, job)
    return sorted(jobs_by_unit.values(), key=lambda item: (item.array_task_id, item.job_id))


def list_jobs(job_name: str) -> list[EvalJob]:
    completed = subprocess.run(
        ["squeue", "--noheader", "--name", job_name, "--format=%i|%T|%M|%N"],
        check=True,
        capture_output=True,
        text=True,
    )
    jobs: list[EvalJob] = []
    for line in completed.stdout.splitlines():
        if not line.strip():
            continue
        job_id, state, elapsed, node = line.split("|", 3)
        if "_" not in job_id:
            continue
        jobs.append(
            EvalJob(
                job_id=job_id,
                array_task_id=_array_task_id(job_id),
                state=state,
                node=node,
                elapsed_seconds=_parse_elapsed(elapsed),
            )
        )
    return jobs


def _job_exists_in_controller(job_id: str) -> bool:
    completed = subprocess.run(
        ["scontrol", "show", "job", job_id],
        check=False,
        capture_output=True,
        text=True,
    )
    return completed.returncode == 0


def _sacct_running_jobs(job_ids: Sequence[str], units: dict[int, EvalUnit], expected_job_name: str) -> list[EvalJob]:
    if not job_ids:
        return []
    completed = subprocess.run(
        ["sacct", "-j", ",".join(job_ids), "--format=JobID,JobName,State,Elapsed,NodeList", "--noheader", "-P"],
        check=True,
        capture_output=True,
        text=True,
    )
    running: list[EvalJob] = []
    for line in completed.stdout.splitlines():
        parts = line.strip().split("|")
        if len(parts) != 5:
            continue
        job_id, job_name, state, elapsed, node = parts
        if "_" not in job_id or "." in job_id or job_name != expected_job_name:
            continue
        if state != "RUNNING":
            continue
        if not _job_exists_in_controller(job_id):
            continue
        try:
            array_task_id = _array_task_id(job_id)
        except ValueError:
            continue
        if array_task_id not in units:
            continue
        running.append(
            EvalJob(
                job_id=job_id,
                array_task_id=array_task_id,
                state=state,
                node=node,
                elapsed_seconds=_parse_elapsed(elapsed),
            )
        )
    return running


def _sacct_failed_jobs(job_ids: Sequence[str]) -> list[EvalJob]:
    if not job_ids:
        return []
    completed = subprocess.run(
        ["sacct", "-j", ",".join(job_ids), "--format=JobID,State,Elapsed,NodeList", "--noheader", "-P"],
        check=True,
        capture_output=True,
        text=True,
    )
    failed: list[EvalJob] = []
    for line in completed.stdout.splitlines():
        parts = line.strip().split("|")
        if len(parts) != 4:
            continue
        job_id, state, elapsed, node = parts
        if "_" not in job_id or "." in job_id:
            continue
        if not (state.startswith("FAILED") or state.startswith("TIMEOUT")):
            continue
        failed.append(
            EvalJob(
                job_id=job_id,
                array_task_id=_array_task_id(job_id),
                state=state,
                node=node,
                elapsed_seconds=_parse_elapsed(elapsed),
            )
        )
    return failed


def _unit_result_root(result_root: Path, unit: EvalUnit) -> Path:
    return result_root / unit.experiment / f"steps_{unit.step}" / unit.suite_group


def _has_any_result(unit_root: Path, suite_group: str) -> bool:
    with suppress(OSError, TimeoutError):
        return any(unit_root.glob(f"{suite_group}/*/task_*/eval_results.json")) or any(
            unit_root.glob(f"*/task_*/eval_results.json")
        )
    return False


def _has_all_expected_results(unit_root: Path, unit: EvalUnit) -> bool:
    try:
        return all(
            (
                (unit_root / unit.suite_group / suite / f"task_{task_id}" / "eval_results.json").exists()
                or (unit_root / suite / f"task_{task_id}" / "eval_results.json").exists()
            )
            for suite in unit.suites
            for task_id in range(10)
        )
    except (OSError, TimeoutError):
        return False


def _latest_client_log(unit_root: Path, suite_group: str) -> Path | None:
    try:
        logs = sorted((unit_root / "logs" / suite_group).glob("*_client.log"), key=lambda path: path.stat().st_mtime)
    except (OSError, TimeoutError):
        return None
    return logs[-1] if logs else None


def _log_started_trial_batch(log_path: Path) -> bool:
    try:
        return "Starting trial batch" in log_path.read_text(errors="ignore")
    except FileNotFoundError:
        return False


def classify_job(
    job: EvalJob,
    *,
    units: dict[int, EvalUnit],
    result_root: Path,
    stall_seconds: int,
    now: float,
) -> WatchDecision:
    unit = units.get(job.array_task_id)
    if unit is None:
        return WatchDecision("unknown-unit", job.job_id, None, None, f"unit {job.array_task_id} is not in plan")

    unit_root = _unit_result_root(result_root, unit)
    if _has_all_expected_results(unit_root, unit):
        return WatchDecision("ok", job.job_id, unit.unit, None, "all expected eval_results.json files exist")

    if job.state not in {"RUNNING", "ACTIVE"}:
        if job.state.startswith("FAILED") or job.state.startswith("TIMEOUT"):
            return WatchDecision("failed", job.job_id, unit.unit, job.node, f"Slurm state is {job.state}")
        return WatchDecision("ok", job.job_id, unit.unit, None, f"state is {job.state}")

    if _has_any_result(unit_root, unit.suite_group):
        return WatchDecision("ok", job.job_id, unit.unit, None, "at least one eval_results.json exists")

    client_log = _latest_client_log(unit_root, unit.suite_group)
    if client_log is None:
        return WatchDecision("ok", job.job_id, unit.unit, None, "no client log yet")
    job_started_at = now - job.elapsed_seconds
    try:
        log_mtime = client_log.stat().st_mtime
    except (OSError, TimeoutError):
        return WatchDecision("ok", job.job_id, unit.unit, None, "client log stat unavailable this poll")
    if log_mtime < job_started_at:
        return WatchDecision("ok", job.job_id, unit.unit, None, "no current-job client log yet")

    age = now - log_mtime
    if age >= stall_seconds:
        stage = "after trial batch" if _log_started_trial_batch(client_log) else "before trial batch"
        return WatchDecision(
            "stalled",
            job.job_id,
            unit.unit,
            job.node,
            f"{client_log} has no update for {int(age)}s {stage} without eval_results.json",
        )
    if not _log_started_trial_batch(client_log):
        return WatchDecision("ok", job.job_id, unit.unit, None, f"client pre-trial log age {int(age)}s")
    return WatchDecision("ok", job.job_id, unit.unit, None, f"client log age {int(age)}s")


def _available_nodes(nodes: Sequence[str], excluded_nodes: set[str], active_nodes: set[str]) -> list[str]:
    return [node for node in filter_nodes(nodes, excluded_nodes) if node not in active_nodes]


def resubmit_command_for_job(
    job: EvalJob,
    *,
    eval_run_id: str,
    plan_path: Path,
    result_root: Path,
    nodes: Sequence[str],
    excluded_nodes: set[str],
    script: Path,
    active_nodes: set[str] | None = None,
    extra_export: dict[str, str] | None = None,
) -> list[str]:
    candidates = _available_nodes(nodes, excluded_nodes, active_nodes or set())
    if not candidates:
        raise RuntimeError("No candidate node available for resubmission")
    return build_sbatch_command(
        script=script,
        unit=job.array_task_id,
        node=candidates[0],
        eval_run_id=eval_run_id,
        plan_path=plan_path,
        result_root=result_root,
        extra_export=extra_export,
    )


def _run(command: Sequence[str], *, dry_run: bool) -> str:
    if dry_run:
        print(" ".join(command))
        return "DRY_RUN"
    completed = subprocess.run(command, check=True, capture_output=True, text=True)
    return completed.stdout.strip()


def _scancel(job_id: str, *, dry_run: bool) -> None:
    command = ["scancel", job_id]
    if dry_run:
        print(" ".join(command))
        return
    subprocess.run(command, check=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Watch AnchorVLA LIBERO-Pro eval jobs and resubmit stalled units.")
    parser.add_argument("--eval-run-id", required=True)
    parser.add_argument("--result-root", required=True)
    parser.add_argument("--plan-path", default="")
    parser.add_argument("--nodes", required=True)
    parser.add_argument("--exclude-nodes", default=DEFAULT_EXCLUDED_NODES)
    parser.add_argument("--script", default=str(DEFAULT_SCRIPT))
    parser.add_argument("--job-name", default="libpro_avla_sg")
    parser.add_argument("--job-ids", default="", help="Comma-separated Slurm root job ids to inspect with sacct.")
    parser.add_argument("--stall-seconds", type=int, default=900)
    parser.add_argument("--poll-seconds", type=int, default=60)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    result_root = Path(args.result_root)
    plan_path = Path(args.plan_path) if args.plan_path else result_root / "anchorvla_eval_units.tsv"
    units = parse_plan(plan_path)
    nodes = _csv_items(args.nodes)
    excluded_nodes = set(_csv_items(args.exclude_nodes))
    extra_export = {"PLAN_PATH": str(plan_path), "RESULT_ROOT": str(result_root)}
    explicit_job_ids = _csv_items(args.job_ids)

    while True:
        active_jobs = list_jobs(args.job_name)
        root_job_ids = collect_root_job_ids(active_jobs, explicit_job_ids)
        failed_jobs = _sacct_failed_jobs(root_job_ids)
        jobs = merge_jobs_for_watch(active_jobs, failed_jobs)

        active_nodes = {job.node for job in active_jobs if job.state == "RUNNING"}
        bad_nodes = set(excluded_nodes)
        for job in jobs:
            decision = classify_job(job, units=units, result_root=result_root, stall_seconds=args.stall_seconds, now=time.time())
            print(f"{job.job_id} {decision.status}: {decision.reason}")
            if decision.status not in {"failed", "stalled"}:
                continue
            if decision.bad_node:
                bad_nodes.add(decision.bad_node)
            if job.state == "RUNNING":
                _scancel(job.job_id, dry_run=args.dry_run)
            try:
                command = resubmit_command_for_job(
                    job,
                    eval_run_id=args.eval_run_id,
                    plan_path=plan_path,
                    result_root=result_root,
                    nodes=nodes,
                    excluded_nodes=bad_nodes,
                    script=Path(args.script),
                    active_nodes=active_nodes,
                    extra_export=extra_export,
                )
            except RuntimeError as exc:
                print(f"deferred unit={job.array_task_id} old_job={job.job_id}: {exc}")
                continue
            new_job_id = _run(command, dry_run=args.dry_run)
            remember_root_job_id(explicit_job_ids, new_job_id)
            print(f"resubmitted unit={job.array_task_id} old_job={job.job_id} new_job={new_job_id}")
            if decision.bad_node:
                active_nodes.discard(decision.bad_node)
            candidates = _available_nodes(nodes, bad_nodes, active_nodes)
            if candidates:
                active_nodes.add(candidates[0])
        if args.once:
            break
        time.sleep(args.poll_seconds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
