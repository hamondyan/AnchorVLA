import unittest
from types import SimpleNamespace

import torch

from InternVLA.training.precision_utils import (
    assert_deepspeed_precision_matches,
    assert_main_module_dtypes,
    cast_model_to_mixed_precision,
    get_autocast_kwargs,
    get_deepspeed_precision_state,
    get_diffusion_loss_dtype,
    get_mixed_precision,
    get_precision_dtype,
    summarize_module_parameter_dtypes,
)


class PrecisionParsingTest(unittest.TestCase):
    def test_default_mixed_precision_is_bf16(self):
        cfg = SimpleNamespace(trainer=SimpleNamespace())

        self.assertEqual(get_mixed_precision(cfg), "bf16")

    def test_supported_precision_maps_to_torch_dtype(self):
        self.assertIs(get_precision_dtype("bf16"), torch.bfloat16)
        self.assertIs(get_precision_dtype("fp16"), torch.float16)
        self.assertIs(get_precision_dtype("no"), torch.float32)

    def test_invalid_precision_fails_fast(self):
        cfg = SimpleNamespace(trainer=SimpleNamespace(mixed_precision="fp8"))

        with self.assertRaisesRegex(ValueError, "trainer.mixed_precision"):
            get_mixed_precision(cfg)

    def test_diffusion_loss_dtype_defaults_to_fp32(self):
        cfg = SimpleNamespace(trainer=SimpleNamespace())

        self.assertEqual(get_diffusion_loss_dtype(cfg), "fp32")

    def test_invalid_diffusion_loss_dtype_fails_fast(self):
        cfg = SimpleNamespace(trainer=SimpleNamespace(diffusion_loss_dtype="fp16"))

        with self.assertRaisesRegex(ValueError, "trainer.diffusion_loss_dtype"):
            get_diffusion_loss_dtype(cfg)

    def test_autocast_kwargs_follow_precision(self):
        self.assertEqual(get_autocast_kwargs("bf16"), {"enabled": True, "dtype": torch.bfloat16})
        self.assertEqual(get_autocast_kwargs("fp16"), {"enabled": True, "dtype": torch.float16})
        self.assertEqual(get_autocast_kwargs("no"), {"enabled": False, "dtype": torch.float32})


class PrecisionSelfCheckTest(unittest.TestCase):
    def test_deepspeed_precision_match_accepts_expected_state(self):
        plugin = SimpleNamespace(deepspeed_config={"bf16": {"enabled": True}, "fp16": {"enabled": False}})
        accelerator = SimpleNamespace(mixed_precision="bf16", state=SimpleNamespace(deepspeed_plugin=plugin))

        assert_deepspeed_precision_matches("bf16", accelerator)

    def test_deepspeed_precision_mismatch_fails_fast(self):
        plugin = SimpleNamespace(deepspeed_config={"bf16": {"enabled": False}, "fp16": {"enabled": False}})
        accelerator = SimpleNamespace(mixed_precision="no", state=SimpleNamespace(deepspeed_plugin=plugin))

        with self.assertRaisesRegex(RuntimeError, "DeepSpeed precision mismatch"):
            assert_deepspeed_precision_matches("bf16", accelerator)

    def test_deepspeed_resolved_dtype_mismatch_fails_fast(self):
        plugin = SimpleNamespace(deepspeed_config={"bf16": {"enabled": False}, "fp16": {"enabled": False}})
        accelerator = SimpleNamespace(mixed_precision="bf16", state=SimpleNamespace(deepspeed_plugin=plugin))

        with self.assertRaisesRegex(RuntimeError, "DeepSpeed precision mismatch"):
            assert_deepspeed_precision_matches("bf16", accelerator)

    def test_deepspeed_precision_state_reads_plugin_config(self):
        plugin = SimpleNamespace(deepspeed_config={"bf16": {"enabled": True}, "fp16": {"enabled": False}})
        accelerator = SimpleNamespace(state=SimpleNamespace(deepspeed_plugin=plugin))

        self.assertEqual(get_deepspeed_precision_state(accelerator), {"bf16.enabled": True, "fp16.enabled": False})

    def test_summarize_module_parameter_dtypes_counts_tensors(self):
        module = torch.nn.Sequential(
            torch.nn.Linear(2, 2).to(dtype=torch.bfloat16),
            torch.nn.Linear(2, 1).to(dtype=torch.bfloat16),
        )

        summary = summarize_module_parameter_dtypes(module)

        self.assertEqual(summary, {"torch.bfloat16": 4})

    def test_bf16_self_check_rejects_fp32_main_module(self):
        model = SimpleNamespace(
            qwen_vl_interface=torch.nn.Linear(2, 2),
            dino_encoder=torch.nn.Linear(2, 2).to(dtype=torch.bfloat16),
            layer_qformer=torch.nn.Linear(2, 2).to(dtype=torch.bfloat16),
            action_model=torch.nn.Linear(2, 2).to(dtype=torch.bfloat16),
        )

        with self.assertRaisesRegex(RuntimeError, "qwen_vl_interface"):
            assert_main_module_dtypes(model, "bf16")

    def test_bf16_self_check_rejects_missing_main_module(self):
        model = SimpleNamespace(
            qwen_vl_interface=torch.nn.Linear(2, 2).to(dtype=torch.bfloat16),
            dino_encoder=torch.nn.Linear(2, 2).to(dtype=torch.bfloat16),
            action_model=torch.nn.Linear(2, 2).to(dtype=torch.bfloat16),
        )

        with self.assertRaisesRegex(RuntimeError, "layer_qformer"):
            assert_main_module_dtypes(model, "bf16")

    def test_fp32_self_check_allows_fp32_main_modules(self):
        model = SimpleNamespace(
            qwen_vl_interface=torch.nn.Linear(2, 2),
            dino_encoder=torch.nn.Linear(2, 2),
            layer_qformer=torch.nn.Linear(2, 2),
            action_model=torch.nn.Linear(2, 2),
        )

        assert_main_module_dtypes(model, "no")

    def test_fp32_self_check_rejects_missing_main_module(self):
        model = SimpleNamespace(
            qwen_vl_interface=torch.nn.Linear(2, 2),
            dino_encoder=torch.nn.Linear(2, 2),
            action_model=torch.nn.Linear(2, 2),
        )

        with self.assertRaisesRegex(RuntimeError, "layer_qformer"):
            assert_main_module_dtypes(model, "no")

    def test_cast_model_to_mixed_precision_converts_float_parameters(self):
        model = torch.nn.Linear(2, 2)

        cast_model_to_mixed_precision(model, "bf16")

        self.assertEqual({param.dtype for param in model.parameters()}, {torch.bfloat16})


if __name__ == "__main__":
    unittest.main()
