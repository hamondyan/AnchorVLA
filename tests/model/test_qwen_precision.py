import unittest
from pathlib import Path


class QwenPrecisionTest(unittest.TestCase):
    def setUp(self):
        self.source = Path("InternVLA/model/modules/vlm/QWen2_5.py").read_text(encoding="utf-8")
        self.vlm_dataset_source = Path("InternVLA/dataloader/vlm_datasets.py").read_text(encoding="utf-8")

    def test_qwen_loads_dtype_from_trainer_mixed_precision(self):
        self.assertIn("get_precision_dtype(get_mixed_precision(config))", self.source)
        self.assertNotIn("torch_dtype=\"auto\"", self.source)

    def test_config_only_dtype_prefers_trainer_precision_over_model_config(self):
        helper_start = self.source.index("def _resolve_config_only_dtype")
        helper_end = self.source.index("\n\nclass _QWen_VL_Interface")
        helper_source = self.source[helper_start:helper_end]

        self.assertLess(
            helper_source.index("get_mixed_precision(config)"),
            helper_source.index('getattr(model_config, "torch_dtype"'),
        )

    def test_generate_does_not_read_removed_enable_mixed_precision_attribute(self):
        self.assertNotIn("enable_mixed_precision_training", self.source)
        self.assertIn("autocast_context(mixed_precision", self.source)

    def test_qwen_processor_uses_slow_image_processor_for_transformers_456_stability(self):
        self.assertIn("AutoProcessor.from_pretrained(model_id, use_fast=False)", self.source)
        self.assertEqual(
            self.vlm_dataset_source.count(
                "AutoProcessor.from_pretrained(\n"
                "        cfg.framework.qwenvl.base_vlm,\n"
                "        use_fast=False,"
            ),
            2,
        )


if __name__ == "__main__":
    unittest.main()
