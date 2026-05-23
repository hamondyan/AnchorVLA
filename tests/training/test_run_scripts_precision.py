import os
import subprocess
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]


def _run_dry(script, **env_overrides):
    env = os.environ.copy()
    env.update(
        {
            "DRY_RUN": "1",
            "BASE_VLM": str(REPO_ROOT),
            "DATA_ROOT_DIR": str(REPO_ROOT),
            "PRETRAINED_CHECKPOINT": str(REPO_ROOT / "pyproject.toml"),
            "CUDA_VISIBLE_DEVICES": "0",
            "WANDB_MODE": "disabled",
        }
    )
    env.update(env_overrides)
    return subprocess.run(
        ["bash", str(REPO_ROOT / script)],
        cwd=REPO_ROOT,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )


class RunScriptPrecisionTest(unittest.TestCase):
    def test_anchorvla_smoke_script_forwards_cli_overrides(self):
        env = os.environ.copy()
        env.update(
            {
                "DRY_RUN": "1",
                "CONFIG_YAML": "InternVLA/config/training/anchorvla_traj_libero_4suite_replace_dinov3.yaml",
                "RUN_ROOT_DIR": str(REPO_ROOT / "results" / "dry-run"),
                "RUN_ID": "dry_run_anchorvla_smoke",
                "DATA_ROOT_DIR": str(REPO_ROOT),
                "BASE_VLM": str(REPO_ROOT),
                "CUDA_VISIBLE_DEVICES": "0",
                "WANDB_MODE": "disabled",
            }
        )

        result = subprocess.run(
            [
                "bash",
                str(REPO_ROOT / "scripts/anchorvla/slurm_smoke_anchorvla_traj.sbatch"),
                "--framework.dino.load_pretrained",
                "false",
            ],
            cwd=REPO_ROOT,
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--framework.dino.load_pretrained false", result.stdout)

    def test_run_libero_train_defaults_to_zero1_bf16(self):
        result = _run_dry("scripts/run_scripts/run_libero_train.sh")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--config_file InternVLA/config/deepseeds/zero1_bf16.yaml", result.stdout)

    def test_run_libero_train_accepts_ds_config_override(self):
        result = _run_dry(
            "scripts/run_scripts/run_libero_train.sh",
            DS_CONFIG="InternVLA/config/deepseeds/zero1_bf16.yaml",
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--config_file InternVLA/config/deepseeds/zero1_bf16.yaml", result.stdout)

    def test_run_libero_train_forwards_cli_overrides(self):
        env = os.environ.copy()
        env.update(
            {
                "DRY_RUN": "1",
                "BASE_VLM": str(REPO_ROOT),
                "DATA_ROOT_DIR": str(REPO_ROOT),
                "CUDA_VISIBLE_DEVICES": "0",
                "WANDB_MODE": "disabled",
            }
        )

        result = subprocess.run(
            [
                "bash",
                str(REPO_ROOT / "scripts/run_scripts/run_libero_train.sh"),
                "--trainer.mixed_precision",
                "no",
            ],
            cwd=REPO_ROOT,
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--trainer.mixed_precision no", result.stdout)

    def test_rt1_bridge_script_defaults_to_zero2_bf16_and_forwards_overrides(self):
        result = _run_dry(
            "scripts/run_scripts/run_libero_train_from_rt1_bridge.sh",
            PER_DEVICE_BATCH_SIZE="1",
            GRADIENT_ACCUMULATION_STEPS="1",
            MAX_TRAIN_STEPS="1",
            SAVE_INTERVAL="1",
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--config_file InternVLA/config/deepseeds/zero2_bf16.yaml", result.stdout)
        self.assertIn("--trainer.pretrained_checkpoint", result.stdout)

    def test_cotrain_script_defaults_to_zero2_bf16(self):
        result = _run_dry("scripts/run_scripts/run_lerobot_datasets_cotrainvl.sh")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--config_file InternVLA/config/deepseeds/zero2_bf16.yaml", result.stdout)


if __name__ == "__main__":
    unittest.main()
