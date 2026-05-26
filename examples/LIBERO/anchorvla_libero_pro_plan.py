from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re


ANCHORVLA_EXPERIMENT_PREFIX = "anchorvla_"
CHECKPOINT_RE = re.compile(r"^steps_(\d+)_pytorch_model\.pt$")

SUITE_GROUPS: dict[str, tuple[str, ...]] = {
    "goal": (
        "libero_goal_lan",
        "libero_goal_object",
        "libero_goal_swap",
        "libero_goal_task",
        "libero_goal_env",
    ),
    "spatial": (
        "libero_spatial_lan",
        "libero_spatial_object",
        "libero_spatial_swap",
        "libero_spatial_task",
        "libero_spatial_env",
    ),
    "object": (
        "libero_object_lan",
        "libero_object_object",
        "libero_object_swap",
        "libero_object_task",
        "libero_object_env",
    ),
    "long": (
        "libero_10_lan",
        "libero_10_object",
        "libero_10_swap",
        "libero_10_task",
        "libero_10_env",
    ),
}


@dataclass(frozen=True)
class AnchorVLACheckpoint:
    experiment: str
    step: int
    checkpoint: Path


@dataclass(frozen=True)
class AnchorVLAEvalUnit:
    unit: int
    experiment: str
    step: int
    suite_group: str
    checkpoint: Path
    suites: tuple[str, ...]


def _parse_checkpoint_step(path: Path) -> int | None:
    match = CHECKPOINT_RE.match(path.name)
    if match is None:
        return None
    return int(match.group(1))


def build_anchorvla_checkpoint_plan(checkpoints_root: Path, min_step: int = 30000) -> list[AnchorVLACheckpoint]:
    if not checkpoints_root.is_dir():
        raise FileNotFoundError(f"Missing AnchorVLA checkpoints root: {checkpoints_root}")

    plan: list[AnchorVLACheckpoint] = []
    for experiment_dir in sorted(path for path in checkpoints_root.iterdir() if path.is_dir()):
        if not experiment_dir.name.startswith(ANCHORVLA_EXPERIMENT_PREFIX):
            continue
        ckpt_dir = experiment_dir / "checkpoints"
        if not ckpt_dir.is_dir():
            continue
        for checkpoint in sorted(ckpt_dir.glob("steps_*_pytorch_model.pt")):
            step = _parse_checkpoint_step(checkpoint)
            if step is None or step < min_step:
                continue
            plan.append(
                AnchorVLACheckpoint(
                    experiment=experiment_dir.name,
                    step=step,
                    checkpoint=checkpoint,
                )
            )
    return sorted(plan, key=lambda item: (item.experiment, item.step))


def resolve_anchorvla_checkpoint(checkpoints_root: Path, experiment: str, step: int) -> AnchorVLACheckpoint:
    checkpoint = checkpoints_root / experiment / "checkpoints" / f"steps_{step}_pytorch_model.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Missing AnchorVLA checkpoint: {checkpoint}")
    return AnchorVLACheckpoint(experiment=experiment, step=step, checkpoint=checkpoint)


def write_anchorvla_worker_plan(
    output_path: Path,
    *,
    checkpoint: Path,
    base_port: int,
    suite_groups: str = "all",
) -> None:
    selected_suite_groups = select_suite_groups(suite_groups)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w") as handle:
        handle.write("worker\tgpu\tport\tcheckpoint\tsuites\n")
        for gpu, (worker, suites) in enumerate(selected_suite_groups.items()):
            handle.write(
                f"{worker}\t{gpu}\t{base_port + gpu}\t{checkpoint}\t{','.join(suites)}\n"
            )


def select_suite_groups(suite_groups: str) -> dict[str, tuple[str, ...]]:
    if suite_groups == "all":
        return SUITE_GROUPS
    names = [name.strip() for name in suite_groups.split(",") if name.strip()]
    if not names:
        raise ValueError("suite_groups must be 'all' or a comma-separated list of suite group names")
    unknown = [name for name in names if name not in SUITE_GROUPS]
    if unknown:
        raise ValueError(f"Unsupported suite groups: {unknown}; expected one of {sorted(SUITE_GROUPS)}")
    return {name: SUITE_GROUPS[name] for name in names}


def build_anchorvla_eval_unit_plan(
    checkpoints_root: Path,
    *,
    min_step: int = 30000,
    suite_groups: str = "all",
) -> list[AnchorVLAEvalUnit]:
    checkpoints = build_anchorvla_checkpoint_plan(checkpoints_root, min_step=min_step)
    selected_suite_groups = select_suite_groups(suite_groups)
    units: list[AnchorVLAEvalUnit] = []
    for checkpoint in checkpoints:
        for suite_group, suites in selected_suite_groups.items():
            units.append(
                AnchorVLAEvalUnit(
                    unit=len(units),
                    experiment=checkpoint.experiment,
                    step=checkpoint.step,
                    suite_group=suite_group,
                    checkpoint=checkpoint.checkpoint,
                    suites=suites,
                )
            )
    return units


def write_anchorvla_eval_unit_plan(
    output_path: Path,
    *,
    checkpoints_root: Path,
    min_step: int = 30000,
    suite_groups: str = "all",
) -> list[AnchorVLAEvalUnit]:
    units = build_anchorvla_eval_unit_plan(
        checkpoints_root,
        min_step=min_step,
        suite_groups=suite_groups,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w") as handle:
        handle.write("unit\texperiment\tstep\tsuite_group\tcheckpoint\tsuites\n")
        for unit in units:
            handle.write(
                f"{unit.unit}\t{unit.experiment}\t{unit.step}\t{unit.suite_group}\t"
                f"{unit.checkpoint}\t{','.join(unit.suites)}\n"
            )
    return units
