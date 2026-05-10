import json
import unittest
from pathlib import Path

import yaml


class TrainingConfigPrecisionTest(unittest.TestCase):
    def test_build_accelerator_uses_cfg_precision_and_gradient_settings(self):
        source = Path("InternVLA/training/accelerator_utils.py").read_text(encoding="utf-8")

        self.assertIn("from InternVLA.training.precision_utils import get_mixed_precision", source)
        self.assertIn("mixed_precision = get_mixed_precision(cfg)", source)
        self.assertIn("mixed_precision=mixed_precision", source)
        self.assertIn("gradient_accumulation_steps = int(cfg.trainer.gradient_accumulation_steps)", source)
        self.assertIn('gradient_clipping = getattr(cfg.trainer, "gradient_clipping", None)', source)
        self.assertIn("DeepSpeedPlugin(", source)
        self.assertIn("Accelerator(", source)

    def test_train_entrypoints_build_accelerator_after_cfg_is_resolved(self):
        for path in [
            Path("InternVLA/training/train_internvla.py"),
            Path("InternVLA/training/train_internvla_cotrain.py"),
        ]:
            source = path.read_text(encoding="utf-8")

            self.assertIn("from InternVLA.training.accelerator_utils import build_accelerator", source)
            self.assertNotIn("Accelerator(", source)
            self.assertNotIn("DeepSpeedPlugin(", source)
            self.assertIn("accelerator = build_accelerator(cfg)", source)
            self.assertIn("main(cfg, accelerator)", source)

    def test_new_deepspeed_configs_do_not_define_top_level_mixed_precision(self):
        for path in [
            Path("InternVLA/config/deepseeds/zero1_bf16.yaml"),
            Path("InternVLA/config/deepseeds/zero2_bf16.yaml"),
            Path("InternVLA/config/deepseeds/zero3_bf16.yaml"),
            Path("InternVLA/config/deepseeds/zero2_fp32.yaml"),
        ]:
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
            self.assertNotIn("mixed_precision", data, path)

    def test_deepspeed_gradient_accumulation_comes_from_accelerate_plugin(self):
        with open("InternVLA/config/deepseeds/ds_config.yaml", "r", encoding="utf-8") as f:
            ds_config = json.load(f)

        self.assertEqual(ds_config["gradient_accumulation_steps"], "auto")

    def test_training_yamls_define_precision_contract(self):
        paths = sorted(Path("InternVLA/config/training").glob("*.yaml"))
        paths += sorted(Path("InternVLA/config/training/phase2").glob("*.yaml"))

        self.assertTrue(paths)
        for path in paths:
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
            trainer = data["trainer"]
            self.assertEqual(trainer["mixed_precision"], "bf16", path)
            self.assertEqual(trainer["diffusion_loss_dtype"], "fp32", path)
            self.assertIn("enable_mixed_precision_training", trainer, path)

    def test_training_loops_use_precision_helpers_not_hardcoded_bf16_autocast(self):
        for path in [
            Path("InternVLA/training/train_internvla.py"),
            Path("InternVLA/training/train_internvla_cotrain.py"),
        ]:
            source = path.read_text(encoding="utf-8")
            self.assertIn("from InternVLA.training.precision_utils import", source)
            self.assertIn("autocast_context(", source)
            self.assertIn("assert_deepspeed_precision_matches(", source)
            self.assertIn("assert_main_module_dtypes(", source)
            self.assertNotIn("dtype=torch.bfloat16", source)


if __name__ == "__main__":
    unittest.main()
