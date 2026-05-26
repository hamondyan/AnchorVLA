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
        "WORKER_TIMEOUT_SEC": "300",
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
    assert "worker_timeout_sec=300" in manifest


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


def test_anchorvla_suite_group_array_requests_high_cpu_memory():
    script = (REPO_ROOT / "scripts/run_scripts/slurm_libero_pro_anchorvla_suite_group_array.sbatch").read_text()

    assert "#SBATCH --gres=gpu:1" in script
    assert "#SBATCH --cpus-per-task=64" in script
    assert "#SBATCH --mem=220G" in script
    assert 'export ENV_STEP_MODE="${ENV_STEP_MODE:-multiprocess}"' in script
    assert 'export ENV_WORKERS="${ENV_WORKERS:-50}"' in script
    assert "15000 + array_task_id" in script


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
        "WORKER_TIMEOUT_SEC": "300",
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
        assert "worker_timeout_sec=300" in manifest
