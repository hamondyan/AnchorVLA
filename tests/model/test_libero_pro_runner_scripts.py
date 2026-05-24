import os
import subprocess
from pathlib import Path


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


def test_eval_matrix_dry_run_records_task_shard_ids(tmp_path):
    ckpt_path = tmp_path / "fake.pt"
    _touch(ckpt_path)
    result_root = tmp_path / "result"

    env = {
        **os.environ,
        "REPO_ROOT": str(REPO_ROOT),
        "INTERNVLA_PYTHON": "/bin/true",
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


def test_matched_pretrained_runner_dry_run_writes_four_worker_plan(tmp_path):
    main_repo_root = tmp_path / "AnchorVLA"
    _prepare_pretrained_ckpts(main_repo_root)
    result_root = tmp_path / "matched"

    env = {
        **os.environ,
        "REPO_ROOT": str(REPO_ROOT),
        "MAIN_REPO_ROOT": str(main_repo_root),
        "INTERNVLA_PYTHON": "/bin/true",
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
