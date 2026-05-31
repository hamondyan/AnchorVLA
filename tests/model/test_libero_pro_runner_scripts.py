import os
import subprocess
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]


def _touch(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("fake checkpoint\n")


def _prepare_pretrained_ckpts(root: Path) -> None:
    for suite_name in ["Goal", "Spatial", "Object", "Long"]:
        _touch(
            root
            / "playground"
            / "Pretrained_models"
            / "LIBERO"
            / f"InternVLA-M1-LIBERO-{suite_name}"
            / "checkpoints"
            / "steps_30000_pytorch_model.pt"
        )


def _prepare_anchorvla_experiment(root: Path, name: str, steps: tuple[int, ...]) -> Path:
    experiment_dir = root / "playground" / "Checkpoints" / name
    for step in steps:
        _touch(experiment_dir / "checkpoints" / f"steps_{step}_pytorch_model.pt")
    return experiment_dir


def test_eval_matrix_dry_run_records_task_shard_ids(tmp_path):
    ckpt_path = tmp_path / "fake.pt"
    _touch(ckpt_path)
    result_root = tmp_path / "result"

    env = {
        **os.environ,
        "REPO_ROOT": str(REPO_ROOT),
        "INTERNVLA_PYTHON": sys.executable,
        "LIBERO_PYTHON": "/bin/true",
        "LIBERO_HOME": str(tmp_path / "LIBERO-PRO"),
        "CKPT_PATH": str(ckpt_path),
        "SUITES": "libero_goal_lan",
        "TASK_SHARD_IDS": "0,1",
        "DRY_RUN": "1",
        "RESULT_ROOT": str(result_root),
    }

    subprocess.run(
        ["bash", "scripts/run_scripts/run_libero_pro_eval_matrix.sh"],
        cwd=REPO_ROOT,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )

    manifest = (result_root / "manifest.txt").read_text()
    assert "task_shard_ids=0,1" in manifest


def test_eval_matrix_dry_run_records_diagnostic_action_mode(tmp_path):
    result_root = tmp_path / "result"

    env = {
        **os.environ,
        "REPO_ROOT": str(REPO_ROOT),
        "INTERNVLA_PYTHON": sys.executable,
        "LIBERO_PYTHON": "/bin/true",
        "LIBERO_HOME": str(tmp_path / "LIBERO-PRO"),
        "SUITES": "libero_10_object",
        "TASK_SHARD_IDS": "0",
        "ACTION_SOURCE": "dummy",
        "ACTION_TRACE_DIR": str(tmp_path / "traces"),
        "MUJOCO_GL": "egl",
        "PYOPENGL_PLATFORM": "egl",
        "MUJOCO_EGL_DEVICE_ID": "0",
        "DRY_RUN": "1",
        "RESULT_ROOT": str(result_root),
    }

    subprocess.run(
        ["bash", "scripts/run_scripts/run_libero_pro_eval_matrix.sh"],
        cwd=REPO_ROOT,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )

    manifest = (result_root / "manifest.txt").read_text()
    assert "action_source=dummy" in manifest
    assert "action_trace_dir=" in manifest
    assert "MUJOCO_GL=egl" in manifest
    assert "PYOPENGL_PLATFORM=egl" in manifest
    assert "MUJOCO_EGL_DEVICE_ID=0" in manifest


def test_eval_matrix_dry_run_records_multiprocess_env_worker_config(tmp_path):
    ckpt_path = tmp_path / "fake.pt"
    _touch(ckpt_path)
    result_root = tmp_path / "result"

    env = {
        **os.environ,
        "REPO_ROOT": str(REPO_ROOT),
        "INTERNVLA_PYTHON": sys.executable,
        "LIBERO_PYTHON": "/bin/true",
        "LIBERO_HOME": str(tmp_path / "LIBERO-PRO"),
        "CKPT_PATH": str(ckpt_path),
        "SUITES": "libero_10_object",
        "TASK_SHARD_IDS": "0",
        "EVAL_CLIENT": "batched",
        "PARALLEL_ENVS": "50",
        "ENV_STEP_MODE": "multiprocess",
        "ENV_WORKERS": "50",
        "WORKER_TIMEOUT_SEC": "900",
        "DRY_RUN": "1",
        "RESULT_ROOT": str(result_root),
    }

    subprocess.run(
        ["bash", "scripts/run_scripts/run_libero_pro_eval_matrix.sh"],
        cwd=REPO_ROOT,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )

    manifest = (result_root / "manifest.txt").read_text()
    assert "eval_client=batched" in manifest
    assert "parallel_envs=50" in manifest
    assert "env_step_mode=multiprocess" in manifest
    assert "env_workers=50" in manifest
    assert "worker_timeout_sec=900" in manifest


def test_matched_pretrained_runner_dry_run_writes_four_worker_plan(tmp_path):
    main_repo_root = tmp_path / "AnchorVLA"
    _prepare_pretrained_ckpts(main_repo_root)
    result_root = tmp_path / "matched"

    env = {
        **os.environ,
        "REPO_ROOT": str(REPO_ROOT),
        "MAIN_REPO_ROOT": str(main_repo_root),
        "INTERNVLA_PYTHON": sys.executable,
        "LIBERO_PYTHON": "/bin/true",
        "LIBERO_HOME": str(tmp_path / "LIBERO-PRO"),
        "DRY_RUN": "1",
        "RESULT_ROOT": str(result_root),
    }

    subprocess.run(
        ["bash", "scripts/run_scripts/run_libero_pro_matched_pretrained_matrix.sh"],
        cwd=REPO_ROOT,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )

    plan = (result_root / "matched_worker_plan.tsv").read_text().splitlines()
    assert plan[0] == "worker\tgpu\tport\tcheckpoint\tsuites"
    assert len(plan) == 5
    assert plan[1].startswith("goal\t0\t14000\t")
    assert plan[1].endswith("libero_goal_lan,libero_goal_object,libero_goal_swap,libero_goal_task,libero_goal_env")
    assert plan[2].endswith(
        "libero_spatial_lan,libero_spatial_object,libero_spatial_swap,libero_spatial_task,libero_spatial_env"
    )
    assert plan[3].endswith(
        "libero_object_lan,libero_object_object,libero_object_swap,libero_object_task,libero_object_env"
    )
    assert plan[4].endswith("libero_10_lan,libero_10_object,libero_10_swap,libero_10_task,libero_10_env")


def test_anchorvla_plan_discovers_only_checkpoints_at_or_after_min_step(tmp_path):
    from examples.LIBERO.anchorvla_libero_pro_plan import build_anchorvla_checkpoint_plan

    main_repo_root = tmp_path / "AnchorVLA"
    _prepare_anchorvla_experiment(main_repo_root, "anchorvla_replace_4suite_run", (10000, 20000, 30000, 40000))
    _prepare_anchorvla_experiment(main_repo_root, "anchorvla_adaln_4suite_run", (30000,))
    _prepare_anchorvla_experiment(main_repo_root, "not_anchorvla_run", (50000,))

    plan = build_anchorvla_checkpoint_plan(main_repo_root / "playground" / "Checkpoints", min_step=30000)

    assert [(item.experiment, item.step) for item in plan] == [
        ("anchorvla_adaln_4suite_run", 30000),
        ("anchorvla_replace_4suite_run", 30000),
        ("anchorvla_replace_4suite_run", 40000),
    ]
    assert all(item.checkpoint.name.startswith("steps_") for item in plan)


def test_anchorvla_plan_writes_four_suite_workers_for_one_checkpoint(tmp_path):
    from examples.LIBERO.anchorvla_libero_pro_plan import write_anchorvla_worker_plan

    checkpoint = tmp_path / "steps_30000_pytorch_model.pt"
    _touch(checkpoint)
    output = tmp_path / "worker_plan.tsv"

    write_anchorvla_worker_plan(
        output,
        checkpoint=checkpoint,
        base_port=15000,
        suite_groups="all",
    )

    rows = output.read_text().splitlines()
    assert rows[0] == "worker\tgpu\tport\tcheckpoint\tsuites"
    assert len(rows) == 5
    assert rows[1].endswith("libero_goal_lan,libero_goal_object,libero_goal_swap,libero_goal_task,libero_goal_env")
    assert rows[2].endswith(
        "libero_spatial_lan,libero_spatial_object,libero_spatial_swap,libero_spatial_task,libero_spatial_env"
    )
    assert rows[3].endswith(
        "libero_object_lan,libero_object_object,libero_object_swap,libero_object_task,libero_object_env"
    )
    assert rows[4].endswith("libero_10_lan,libero_10_object,libero_10_swap,libero_10_task,libero_10_env")


def test_anchorvla_plan_can_filter_worker_suite_group(tmp_path):
    from examples.LIBERO.anchorvla_libero_pro_plan import write_anchorvla_worker_plan

    checkpoint = tmp_path / "steps_30000_pytorch_model.pt"
    _touch(checkpoint)
    output = tmp_path / "worker_plan.tsv"

    write_anchorvla_worker_plan(
        output,
        checkpoint=checkpoint,
        base_port=15000,
        suite_groups="long",
    )

    rows = output.read_text().splitlines()
    assert rows[0] == "worker\tgpu\tport\tcheckpoint\tsuites"
    assert len(rows) == 2
    assert rows[1].startswith("long\t0\t15000\t")
    assert rows[1].endswith("libero_10_lan,libero_10_object,libero_10_swap,libero_10_task,libero_10_env")


def test_anchorvla_plan_writes_one_eval_unit_per_checkpoint_suite_group(tmp_path):
    from examples.LIBERO.anchorvla_libero_pro_plan import write_anchorvla_eval_unit_plan

    main_repo_root = tmp_path / "AnchorVLA"
    _prepare_anchorvla_experiment(main_repo_root, "anchorvla_replace_4suite_run", (20000, 30000, 40000))
    _prepare_anchorvla_experiment(main_repo_root, "anchorvla_adaln_4suite_run", (30000,))
    output = tmp_path / "anchorvla_eval_units.tsv"

    rows = write_anchorvla_eval_unit_plan(
        output,
        checkpoints_root=main_repo_root / "playground" / "Checkpoints",
        min_step=30000,
        suite_groups="all",
    )

    assert len(rows) == 12
    lines = output.read_text().splitlines()
    assert lines[0] == "unit\texperiment\tstep\tsuite_group\tcheckpoint\tsuites"
    assert len(lines) == 13
    assert lines[1].startswith("0\tanchorvla_adaln_4suite_run\t30000\tgoal\t")
    assert lines[1].endswith("libero_goal_lan,libero_goal_object,libero_goal_swap,libero_goal_task,libero_goal_env")
    assert lines[-1].startswith("11\tanchorvla_replace_4suite_run\t40000\tlong\t")
    assert lines[-1].endswith("libero_10_lan,libero_10_object,libero_10_swap,libero_10_task,libero_10_env")


def test_anchorvla_plan_can_filter_eval_unit_suite_group(tmp_path):
    from examples.LIBERO.anchorvla_libero_pro_plan import write_anchorvla_eval_unit_plan

    main_repo_root = tmp_path / "AnchorVLA"
    _prepare_anchorvla_experiment(main_repo_root, "anchorvla_replace_4suite_run", (30000, 40000))
    output = tmp_path / "anchorvla_long_units.tsv"

    rows = write_anchorvla_eval_unit_plan(
        output,
        checkpoints_root=main_repo_root / "playground" / "Checkpoints",
        min_step=30000,
        suite_groups="long",
    )

    assert [(row.experiment, row.step, row.suite_group) for row in rows] == [
        ("anchorvla_replace_4suite_run", 30000, "long"),
        ("anchorvla_replace_4suite_run", 40000, "long"),
    ]
    lines = output.read_text().splitlines()
    assert len(lines) == 3
    assert all("\tlong\t" in line for line in lines[1:])


def test_anchorvla_suite_group_array_requests_one_gpu_without_node_exclusive_by_default():
    script = (REPO_ROOT / "scripts/run_scripts/slurm_libero_pro_anchorvla_suite_group_array.sbatch").read_text()

    assert "#SBATCH --gres=gpu:1" in script
    assert "#SBATCH --cpus-per-task=32" in script
    assert "#SBATCH --mem=220G" in script
    assert "#SBATCH --exclusive" not in script
    assert "#SBATCH --exclude=server63,server45,server24,server35,server33,server40" in script
    assert 'export ENV_STEP_MODE="${ENV_STEP_MODE:-multiprocess}"' in script
    assert 'export ENV_WORKERS="${ENV_WORKERS:-50}"' in script
    assert 'export WORKER_TIMEOUT_SEC="${WORKER_TIMEOUT_SEC:-900}"' in script
    assert "nvidia-smi -L" in script
    assert "nvidia-smi --query-gpu=index,memory.used,memory.total" in script
    assert "15000 + array_task_id" in script


def test_anchorvla_node_aware_submitter_pins_one_array_unit_to_one_node():
    from examples.LIBERO.anchorvla_node_aware_submit import build_sbatch_command

    command = build_sbatch_command(
        script=Path("scripts/run_scripts/slurm_libero_pro_anchorvla_suite_group_array.sbatch"),
        unit=17,
        node="server23",
        eval_run_id="run123",
        plan_path=Path("/tmp/run123/anchorvla_eval_units.tsv"),
        result_root=Path("/tmp/run123"),
        extra_export={"MIN_STEP": "30000"},
    )

    assert command[:4] == ["sbatch", "--parsable", "--nodelist=server23", "--array=17"]
    assert "--exclusive" not in command
    export_arg = next(arg for arg in command if arg.startswith("--export="))
    assert "EVAL_RUN_ID=run123" in export_arg
    assert "PLAN_PATH=/tmp/run123/anchorvla_eval_units.tsv" in export_arg
    assert "RESULT_ROOT=/tmp/run123" in export_arg
    assert "MIN_STEP=30000" in export_arg


def test_anchorvla_node_aware_submitter_can_add_explicit_sbatch_args():
    from examples.LIBERO.anchorvla_node_aware_submit import build_sbatch_command

    command = build_sbatch_command(
        script=Path("scripts/run_scripts/slurm_libero_pro_anchorvla_suite_group_array.sbatch"),
        unit=0,
        node="server23",
        eval_run_id="run123",
        plan_path=Path("/tmp/run123/anchorvla_eval_units.tsv"),
        result_root=Path("/tmp/run123"),
        sbatch_args=("--exclusive",),
    )

    assert "--exclusive" in command
    assert command.index("--exclusive") < command.index("--export=ALL,EVAL_RUN_ID=run123,PLAN_PATH=/tmp/run123/anchorvla_eval_units.tsv,RESULT_ROOT=/tmp/run123")


def test_anchorvla_node_aware_submitter_filters_excluded_nodes():
    from examples.LIBERO.anchorvla_node_aware_submit import filter_nodes

    assert filter_nodes(
        ["server23", "server45", "server63", "server24", "server35", "server34"],
        {"server45", "server63", "server24", "server35"},
    ) == [
        "server23",
        "server34",
    ]


def test_anchorvla_node_aware_submitter_direct_script_dry_run(tmp_path):
    main_repo_root = tmp_path / "AnchorVLA"
    _prepare_anchorvla_experiment(main_repo_root, "anchorvla_replace_4suite_run", (30000,))
    result_root = tmp_path / "dryrun"

    completed = subprocess.run(
        [
            sys.executable,
            "examples/LIBERO/anchorvla_node_aware_submit.py",
            "--repo-root",
            str(REPO_ROOT),
            "--main-repo-root",
            str(main_repo_root),
            "--eval-run-id",
            "dryrun",
            "--result-root",
            str(result_root),
            "--nodes",
            "server23,server45,server35,server34",
            "--units",
            "0,1",
            "--dry-run",
        ],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )

    assert "--nodelist=server23 --array=0" in completed.stdout
    assert "--nodelist=server34 --array=1" in completed.stdout
    assert "server45" not in completed.stdout
    assert "server35" not in completed.stdout


def test_anchorvla_watchdog_detects_failed_unit_and_builds_resubmit_command(tmp_path):
    from examples.LIBERO.anchorvla_eval_watchdog import EvalJob, classify_job, parse_plan, resubmit_command_for_job

    result_root = tmp_path / "run"
    plan_path = result_root / "anchorvla_eval_units.tsv"
    plan_path.parent.mkdir(parents=True)
    plan_path.write_text(
        "unit\texperiment\tstep\tsuite_group\tcheckpoint\tsuites\n"
        "7\tanchorvla_run\t40000\tlong\t/tmp/ckpt.pt\tlibero_10_lan\n"
    )

    units = parse_plan(plan_path)
    job = EvalJob(job_id="83889", array_task_id=7, state="FAILED", node="server35", elapsed_seconds=1681)

    decision = classify_job(job, units=units, result_root=result_root, stall_seconds=900, now=1_000_000)
    assert decision.status == "failed"
    assert decision.unit == 7
    assert decision.bad_node == "server35"

    command = resubmit_command_for_job(
        job,
        eval_run_id="run123",
        plan_path=plan_path,
        result_root=result_root,
        nodes=["server03", "server23"],
        excluded_nodes={"server35"},
        script=Path("scripts/run_scripts/slurm_libero_pro_anchorvla_suite_group_array.sbatch"),
    )

    assert command[:4] == ["sbatch", "--parsable", "--nodelist=server03", "--array=7"]
    assert "EVAL_RUN_ID=run123" in next(arg for arg in command if arg.startswith("--export="))


def test_anchorvla_watchdog_tracks_explicit_root_job_ids_for_finished_failures():
    from examples.LIBERO.anchorvla_eval_watchdog import EvalJob, collect_root_job_ids

    running = [
        EvalJob(job_id="83882_0", array_task_id=0, state="RUNNING", node="server13", elapsed_seconds=10),
        EvalJob(job_id="83891_[9]", array_task_id=9, state="PENDING", node="(Resources)", elapsed_seconds=20),
    ]

    assert collect_root_job_ids(running, ["83885", "83890"]) == ["83882", "83885", "83890", "83891"]


def test_anchorvla_watchdog_parses_single_pending_array_task_id():
    from examples.LIBERO.anchorvla_eval_watchdog import _array_task_id

    assert _array_task_id("83957_[5]") == 5


def test_anchorvla_watchdog_does_not_resubmit_old_failed_unit_when_replacement_is_active():
    from examples.LIBERO.anchorvla_eval_watchdog import EvalJob, merge_jobs_for_watch

    active = [
        EvalJob(job_id="83957_[5]", array_task_id=5, state="PENDING", node="(Resources)", elapsed_seconds=0),
    ]
    failed = [
        EvalJob(job_id="83887_5", array_task_id=5, state="FAILED", node="server33", elapsed_seconds=900),
    ]

    assert merge_jobs_for_watch(active, failed) == [active[0]]


def test_anchorvla_watchdog_remembers_new_resubmitted_root_job_id():
    from examples.LIBERO.anchorvla_eval_watchdog import remember_root_job_id

    job_ids = ["83882", "83885"]
    remember_root_job_id(job_ids, "83956")
    remember_root_job_id(job_ids, "83957_5")
    remember_root_job_id(job_ids, "83956_3")

    assert job_ids == ["83882", "83885", "83956", "83957"]


def test_anchorvla_watchdog_detects_stalled_running_job_from_client_log(tmp_path):
    from examples.LIBERO.anchorvla_eval_watchdog import EvalJob, classify_job, parse_plan

    result_root = tmp_path / "run"
    plan_path = result_root / "anchorvla_eval_units.tsv"
    plan_path.parent.mkdir(parents=True)
    plan_path.write_text(
        "unit\texperiment\tstep\tsuite_group\tcheckpoint\tsuites\n"
        "5\tanchorvla_run\t40000\tspatial\t/tmp/ckpt.pt\tlibero_spatial_lan\n"
    )
    client_log = (
        result_root
        / "anchorvla_run"
        / "steps_40000"
        / "spatial"
        / "logs"
        / "spatial"
        / "libero_spatial_lan_task_0_client.log"
    )
    client_log.parent.mkdir(parents=True)
    client_log.write_text("INFO | >> Starting trial batch\n")
    stale_time = 1_000_000 - 901
    client_log.touch()
    os.utime(client_log, (stale_time, stale_time))

    units = parse_plan(plan_path)
    job = EvalJob(job_id="83887", array_task_id=5, state="RUNNING", node="server33", elapsed_seconds=2000)

    decision = classify_job(job, units=units, result_root=result_root, stall_seconds=900, now=1_000_000)
    assert decision.status == "stalled"
    assert decision.unit == 5
    assert decision.bad_node == "server33"
    assert decision.reason.endswith("without eval_results.json")


def test_anchorvla_watchdog_ignores_stale_log_from_previous_attempt(tmp_path):
    from examples.LIBERO.anchorvla_eval_watchdog import EvalJob, classify_job, parse_plan

    result_root = tmp_path / "run"
    plan_path = result_root / "anchorvla_eval_units.tsv"
    plan_path.parent.mkdir(parents=True)
    plan_path.write_text(
        "unit\texperiment\tstep\tsuite_group\tcheckpoint\tsuites\n"
        "3\tanchorvla_run\t30000\tlong\t/tmp/ckpt.pt\tlibero_10_lan\n"
    )
    client_log = (
        result_root
        / "anchorvla_run"
        / "steps_30000"
        / "long"
        / "logs"
        / "long"
        / "libero_10_lan_task_0_client.log"
    )
    client_log.parent.mkdir(parents=True)
    client_log.write_text("INFO | >> Starting trial batch\n")
    old_time = 1_000_000 - 4_000
    os.utime(client_log, (old_time, old_time))

    units = parse_plan(plan_path)
    job = EvalJob(job_id="83956_3", array_task_id=3, state="RUNNING", node="server03", elapsed_seconds=60)

    decision = classify_job(job, units=units, result_root=result_root, stall_seconds=900, now=1_000_000)
    assert decision.status == "ok"
    assert decision.reason == "no current-job client log yet"


def test_anchorvla_watchdog_stalls_current_client_log_even_before_trial_batch(tmp_path):
    from examples.LIBERO.anchorvla_eval_watchdog import EvalJob, classify_job, parse_plan

    result_root = tmp_path / "run"
    plan_path = result_root / "anchorvla_eval_units.tsv"
    plan_path.parent.mkdir(parents=True)
    plan_path.write_text(
        "unit\texperiment\tstep\tsuite_group\tcheckpoint\tsuites\n"
        "10\tanchorvla_run\t50000\tobject\t/tmp/ckpt.pt\tlibero_object_lan\n"
    )
    client_log = (
        result_root
        / "anchorvla_run"
        / "steps_50000"
        / "object"
        / "logs"
        / "object"
        / "libero_object_lan_task_0_client.log"
    )
    client_log.parent.mkdir(parents=True)
    client_log.write_text("[Warning]: datasets path does not exist!\n")
    stale_time = 1_000_000 - 901
    os.utime(client_log, (stale_time, stale_time))

    units = parse_plan(plan_path)
    job = EvalJob(job_id="83977_10", array_task_id=10, state="RUNNING", node="server14", elapsed_seconds=1200)

    decision = classify_job(job, units=units, result_root=result_root, stall_seconds=900, now=1_000_000)
    assert decision.status == "stalled"
    assert decision.unit == 10
    assert "before trial batch" in decision.reason


def test_anchorvla_watchdog_does_not_resubmit_failed_record_after_unit_is_complete(tmp_path):
    from examples.LIBERO.anchorvla_eval_watchdog import EvalJob, classify_job, parse_plan

    result_root = tmp_path / "run"
    plan_path = result_root / "anchorvla_eval_units.tsv"
    plan_path.parent.mkdir(parents=True)
    plan_path.write_text(
        "unit\texperiment\tstep\tsuite_group\tcheckpoint\tsuites\n"
        "3\tanchorvla_run\t30000\tlong\t/tmp/ckpt.pt\tlibero_10_lan,libero_10_object\n"
    )
    for suite in ["libero_10_lan", "libero_10_object"]:
        for task_id in range(10):
            output = result_root / "anchorvla_run" / "steps_30000" / "long" / "long" / suite / f"task_{task_id}" / "eval_results.json"
            output.parent.mkdir(parents=True)
            output.write_text("{}\n")

    units = parse_plan(plan_path)
    old_failed = EvalJob(job_id="83885_3", array_task_id=3, state="FAILED", node="server24", elapsed_seconds=900)

    decision = classify_job(old_failed, units=units, result_root=result_root, stall_seconds=900, now=1_000_000)
    assert decision.status == "ok"
    assert decision.reason == "all expected eval_results.json files exist"


def test_anchorvla_supervisor_selects_unfinished_units_and_free_nodes(tmp_path):
    from examples.LIBERO.anchorvla_eval_supervisor import active_unit_ids, completed_unit_ids, units_to_submit
    from examples.LIBERO.anchorvla_eval_watchdog import EvalJob, parse_plan

    result_root = tmp_path / "run"
    plan_path = result_root / "anchorvla_eval_units.tsv"
    plan_path.parent.mkdir(parents=True)
    plan_path.write_text(
        "unit\texperiment\tstep\tsuite_group\tcheckpoint\tsuites\n"
        "0\texp\t30000\tgoal\t/tmp/ckpt.pt\tlibero_goal_lan\n"
        "1\texp\t30000\tspatial\t/tmp/ckpt.pt\tlibero_spatial_lan\n"
        "2\texp\t30000\tobject\t/tmp/ckpt.pt\tlibero_object_lan\n"
    )
    for task_id in range(10):
        complete_result = result_root / "exp" / "steps_30000" / "goal" / "goal" / "libero_goal_lan" / f"task_{task_id}" / "eval_results.json"
        complete_result.parent.mkdir(parents=True)
        complete_result.write_text("{}\n")
    units = parse_plan(plan_path)
    jobs = [
        EvalJob(job_id="100_1", array_task_id=1, state="RUNNING", node="server21", elapsed_seconds=1),
    ]

    assert completed_unit_ids(units, result_root) == {0}
    assert active_unit_ids(jobs) == {1}
    assert units_to_submit(units, result_root, jobs) == [2]


def test_anchorvla_supervisor_parses_scontrol_req_node_for_pending_job():
    from examples.LIBERO.anchorvla_eval_supervisor import normalize_slurm_array_job_id, parse_scontrol_requested_node

    assert parse_scontrol_requested_node("JobId=83959 ArrayTaskId=8 JobState=PENDING ReqNodeList=server44 NodeList=") == "server44"
    assert parse_scontrol_requested_node("JobId=83956 ArrayTaskId=3 JobState=RUNNING NodeList=server03") is None
    assert normalize_slurm_array_job_id("83959_[8]") == "83959_8"


def test_anchorvla_supervisor_does_not_reuse_nodes_reserved_by_watchdog():
    from examples.LIBERO.anchorvla_eval_supervisor import available_submission_nodes

    assert available_submission_nodes(
        nodes=["server13", "server14", "server23"],
        excluded_nodes=set(),
        occupied_nodes={"server23"},
        reserved_nodes={"server13"},
    ) == ["server14"]


def test_anchorvla_supervisor_prioritizes_deferred_retry_units():
    from examples.LIBERO.anchorvla_eval_supervisor import units_to_submit
    from examples.LIBERO.anchorvla_eval_watchdog import EvalJob, parse_plan

    result_root = Path("/tmp/no-results-needed")
    plan_path = result_root / "anchorvla_eval_units.tsv"
    plan_path.parent.mkdir(parents=True, exist_ok=True)
    plan_path.write_text(
        "unit\texperiment\tstep\tsuite_group\tcheckpoint\tsuites\n"
        "10\texp\t50000\tobject\t/tmp/ckpt.pt\tlibero_object_lan\n"
        "17\texp\t70000\tspatial\t/tmp/ckpt.pt\tlibero_spatial_lan\n"
        "18\texp\t70000\tobject\t/tmp/ckpt.pt\tlibero_object_lan\n"
    )
    units = parse_plan(plan_path)
    active_jobs = [
        EvalJob(job_id="84007_17", array_task_id=17, state="RUNNING", node="server14", elapsed_seconds=1),
    ]

    assert units_to_submit(units, result_root, active_jobs, deferred_units=[10])[:2] == [10, 18]


def test_anchorvla_supervisor_parses_initial_deferred_units():
    from examples.LIBERO.anchorvla_eval_supervisor import parse_deferred_units

    assert parse_deferred_units("10,13,,") == [10, 13]


@pytest.mark.parametrize(
    ("experiment", "step"),
    [
        ("anchorvla_replace_4suite_run", 30000),
        ("anchorvla_replace_4suite_run", 40000),
    ],
)
def test_anchorvla_full_matrix_runner_dry_run_writes_worker_plan(tmp_path, experiment, step):
    main_repo_root = tmp_path / "AnchorVLA"
    _prepare_anchorvla_experiment(main_repo_root, experiment, (10000, 20000, 30000, 40000))
    result_root = tmp_path / "anchorvla_eval"

    env = {
        **os.environ,
        "REPO_ROOT": str(REPO_ROOT),
        "MAIN_REPO_ROOT": str(main_repo_root),
        "INTERNVLA_PYTHON": sys.executable,
        "LIBERO_PYTHON": "/bin/true",
        "LIBERO_HOME": str(tmp_path / "LIBERO-PRO"),
        "ANCHORVLA_EXPERIMENT": experiment,
        "ANCHORVLA_STEP": str(step),
        "DRY_RUN": "1",
        "RESULT_ROOT": str(result_root),
    }

    subprocess.run(
        ["bash", "scripts/run_scripts/run_libero_pro_anchorvla_full_matrix.sh"],
        cwd=REPO_ROOT,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )

    manifest = (result_root / "manifest.txt").read_text()
    assert f"anchorvla_experiment={experiment}" in manifest
    assert f"anchorvla_step={step}" in manifest
    assert "suites_mode=all" in manifest

    plan = (result_root / "anchorvla_worker_plan.tsv").read_text().splitlines()
    assert len(plan) == 5
    assert plan[1].startswith("goal\t0\t15000\t")


def test_anchorvla_full_matrix_workers_preserve_slurm_visible_gpu_list(tmp_path):
    main_repo_root = tmp_path / "AnchorVLA"
    experiment = "anchorvla_replace_4suite_run"
    _prepare_anchorvla_experiment(main_repo_root, experiment, (30000,))
    result_root = tmp_path / "anchorvla_eval"
    libero_home = tmp_path / "LIBERO-PRO"
    (libero_home / "libero").mkdir(parents=True)

    env = {
        **os.environ,
        "REPO_ROOT": str(REPO_ROOT),
        "MAIN_REPO_ROOT": str(main_repo_root),
        "INTERNVLA_PYTHON": sys.executable,
        "LIBERO_PYTHON": sys.executable,
        "LIBERO_HOME": str(libero_home),
        "LIBERO_CONFIG_PATH": str(libero_home / "libero"),
        "ANCHORVLA_EXPERIMENT": experiment,
        "ANCHORVLA_STEP": "30000",
        "CUDA_VISIBLE_DEVICES": "4,5,6,7",
        "ACTION_SOURCE": "dummy",
        "TASK_SHARD_IDS": "0",
        "SUITES_MODE": "all",
        "NUM_TRIALS_PER_TASK": "1",
        "DRY_RUN": "0",
        "WORKER_DRY_RUN": "1",
        "SKIP_SUMMARY": "1",
        "ENV_STEP_MODE": "multiprocess",
        "ENV_WORKERS": "50",
        "WORKER_TIMEOUT_SEC": "900",
        "RESULT_ROOT": str(result_root),
    }

    subprocess.run(
        ["bash", "scripts/run_scripts/run_libero_pro_anchorvla_full_matrix.sh"],
        cwd=REPO_ROOT,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )

    expected_devices = {
        "goal": "4",
        "spatial": "5",
        "object": "6",
        "long": "7",
    }
    for worker, device in expected_devices.items():
        manifest = (result_root / worker / "manifest.txt").read_text()
        assert "gpu_id=" in manifest
        assert f"initial_cuda_visible_devices={device}" in manifest
        assert f"effective_cuda_visible_devices={device}" in manifest
        assert "env_step_mode=multiprocess" in manifest
        assert "env_workers=50" in manifest
        assert "worker_timeout_sec=900" in manifest


def test_anchorvla_full_matrix_summary_accepts_single_suite_group_worker(tmp_path):
    main_repo_root = tmp_path / "AnchorVLA"
    experiment = "anchorvla_replace_4suite_run"
    _prepare_anchorvla_experiment(main_repo_root, experiment, (30000,))
    result_root = tmp_path / "anchorvla_eval"
    libero_home = tmp_path / "LIBERO-PRO"
    (libero_home / "libero").mkdir(parents=True)

    env = {
        **os.environ,
        "REPO_ROOT": str(REPO_ROOT),
        "MAIN_REPO_ROOT": str(main_repo_root),
        "INTERNVLA_PYTHON": sys.executable,
        "LIBERO_PYTHON": sys.executable,
        "LIBERO_HOME": str(libero_home),
        "LIBERO_CONFIG_PATH": str(libero_home / "libero"),
        "ANCHORVLA_EXPERIMENT": experiment,
        "ANCHORVLA_STEP": "30000",
        "ACTION_SOURCE": "dummy",
        "TASK_SHARD_IDS": "0",
        "SUITE_GROUP": "spatial",
        "NUM_TRIALS_PER_TASK": "1",
        "DRY_RUN": "0",
        "WORKER_DRY_RUN": "1",
        "SKIP_SUMMARY": "0",
        "RESULT_ROOT": str(result_root),
    }

    for suite in [
        "libero_spatial_lan",
        "libero_spatial_object",
        "libero_spatial_swap",
        "libero_spatial_task",
        "libero_spatial_env",
    ]:
        worker_result = result_root / "spatial" / suite / "task_0" / "eval_results.json"
        worker_result.parent.mkdir(parents=True)
        worker_result.write_text(
            '{"task_suite_name":"'
            + suite
            + '","total_episodes":1,'
            '"total_successes":1,"total_success_rate":1.0,'
            '"tasks":[{"task_id":0,"episodes":1,"successes":1,"success_rate":1.0}]}\n'
        )

    subprocess.run(
        ["bash", "scripts/run_scripts/run_libero_pro_anchorvla_full_matrix.sh"],
        cwd=REPO_ROOT,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )

    overall = (result_root / "summary_overall.json").read_text()
    assert '"tasks": 5' in overall
    assert '"expected_tasks": 5' in overall
