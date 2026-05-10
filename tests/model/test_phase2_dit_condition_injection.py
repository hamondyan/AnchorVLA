import unittest
from pathlib import Path

import torch
from torch import nn

from InternVLA.model.modules.action_model.DiTActionHeader import ActionModel
from InternVLA.model.modules.action_model.DiT_modules.models import DiT, DinoCrossAttention


class ConstantAttention(nn.Module):
    def forward(self, x, context=None):
        return torch.ones_like(x)


def make_dit(
    *,
    condition_injection="prefix",
    use_dino_cross_attn=False,
    class_dropout_prob=0.0,
    dino_cross_attn_target="action_tokens",
):
    torch.manual_seed(0)
    return DiT(
        in_channels=3,
        token_size=32,
        depth=2,
        num_heads=4,
        mlp_ratio=2.0,
        class_dropout_prob=class_dropout_prob,
        future_action_window_size=3,
        past_action_window_size=0,
        n_conditon_token=5,
        condition_injection=condition_injection,
        use_dino_cross_attn=use_dino_cross_attn,
        dino_cross_attn_interval=1,
        dino_cross_attn_target=dino_cross_attn_target,
        dino_cross_attn_start_layer=0,
        dino_cross_attn_end_layer=None,
        cfg_null_dino="learnable_token",
    )


class DinoCrossAttentionTest(unittest.TestCase):
    def test_action_tokens_target_leaves_prefix_tokens_unchanged(self):
        module = DinoCrossAttention(hidden_size=8, num_heads=2, target="action_tokens")
        module.attention = ConstantAttention()
        x = torch.zeros(1, 5, 8)
        dino_context = torch.randn(1, 7, 8)

        out = module(x, dino_context=dino_context, prefix_token_count=2)

        torch.testing.assert_close(out[:, :2], torch.zeros(1, 2, 8))
        torch.testing.assert_close(out[:, 2:], torch.ones(1, 3, 8))

    def test_all_tokens_target_updates_prefix_and_action_tokens(self):
        module = DinoCrossAttention(hidden_size=8, num_heads=2, target="all_tokens")
        module.attention = ConstantAttention()
        x = torch.zeros(1, 5, 8)
        dino_context = torch.randn(1, 7, 8)

        out = module(x, dino_context=dino_context, prefix_token_count=2)

        torch.testing.assert_close(out, torch.ones(1, 5, 8))

    def test_invalid_target_fails_fast(self):
        with self.assertRaisesRegex(ValueError, "dino_cross_attn_target"):
            DinoCrossAttention(hidden_size=8, num_heads=2, target="bad_target")


class DiTConditionInjectionTest(unittest.TestCase):
    def test_prefix_baseline_shape_without_dino_context(self):
        model = make_dit(condition_injection="prefix", use_dino_cross_attn=False)
        x = torch.randn(2, 4, 3)
        t = torch.tensor([1, 2])
        z = torch.randn(2, 5, 32)

        out = model(x, t, z)

        self.assertEqual(out.shape, x.shape)
        self.assertEqual(model.prefix_token_count, 5)
        self.assertEqual(model.positional_embedding.shape[0], 9)

    def test_prefix_with_dino_cross_attention_requires_dino_context(self):
        model = make_dit(condition_injection="prefix", use_dino_cross_attn=True)
        x = torch.randn(2, 4, 3)
        t = torch.tensor([1, 2])
        z = torch.randn(2, 5, 32)

        with self.assertRaisesRegex(ValueError, "dino_context"):
            model(x, t, z)

    def test_prefix_with_dino_cross_attention_shape(self):
        model = make_dit(condition_injection="prefix", use_dino_cross_attn=True)
        x = torch.randn(2, 4, 3)
        t = torch.tensor([1, 2])
        z = torch.randn(2, 5, 32)
        dino_context = torch.randn(2, 7, 32)

        out = model(x, t, z, dino_context=dino_context)

        self.assertEqual(out.shape, x.shape)
        self.assertEqual(model.prefix_token_count, 5)

    def test_adaln_with_dino_cross_attention_has_no_prefix_tokens(self):
        model = make_dit(condition_injection="adaln", use_dino_cross_attn=True)
        x = torch.randn(2, 4, 3)
        t = torch.tensor([1, 2])
        z = torch.randn(2, 5, 32)
        dino_context = torch.randn(2, 7, 32)

        out = model(x, t, z, dino_context=dino_context)

        self.assertEqual(out.shape, x.shape)
        self.assertEqual(model.prefix_token_count, 0)
        self.assertEqual(model.positional_embedding.shape[0], 4)

    def test_invalid_condition_injection_fails_fast(self):
        with self.assertRaisesRegex(ValueError, "condition_injection"):
            make_dit(condition_injection="bad_mode")


class StrictCFGTest(unittest.TestCase):
    def test_forward_with_cfg_builds_null_qformer_and_null_dino_inside_dit(self):
        model = make_dit(
            condition_injection="prefix",
            use_dino_cross_attn=True,
            class_dropout_prob=0.1,
        )
        x = torch.randn(2, 4, 3)
        t = torch.tensor([1, 2])
        z = torch.randn(2, 5, 32)
        dino_context = torch.randn(2, 7, 32)
        captured = {}

        def fake_forward(x_in, t_in, z_in, dino_context=None, force_drop_ids=None):
            captured["x"] = x_in.detach().clone()
            captured["t"] = t_in.detach().clone()
            captured["z"] = z_in.detach().clone()
            captured["dino_context"] = dino_context.detach().clone()
            captured["force_drop_ids"] = force_drop_ids.detach().clone()
            out = torch.zeros(x_in.shape[0], x_in.shape[1], 3)
            out[:2] = 2.0
            out[2:] = 0.5
            return out

        model.forward = fake_forward
        out = model.forward_with_cfg(x, t, z, cfg_scale=1.5, dino_context=dino_context)

        self.assertEqual(out.shape, x.shape)
        self.assertEqual(captured["x"].shape[0], 4)
        torch.testing.assert_close(captured["force_drop_ids"], torch.zeros(4, dtype=torch.long))
        torch.testing.assert_close(captured["x"][:2], x)
        torch.testing.assert_close(captured["x"][2:], x)
        torch.testing.assert_close(captured["t"][:2], t)
        torch.testing.assert_close(captured["t"][2:], t)
        torch.testing.assert_close(captured["z"][:2], z)
        expected_null_z = model.z_embedder.uncondition.unsqueeze(0).expand(2, -1, -1)
        torch.testing.assert_close(captured["z"][2:], expected_null_z)
        torch.testing.assert_close(captured["dino_context"][:2], dino_context)
        expected_null_dino = model.null_dino_token.expand(2, dino_context.shape[1], -1)
        torch.testing.assert_close(captured["dino_context"][2:], expected_null_dino)
        torch.testing.assert_close(out, torch.full_like(out, 2.75))

    def test_train_time_force_drop_ids_apply_to_qformer_and_dino_together(self):
        model = make_dit(
            condition_injection="prefix",
            use_dino_cross_attn=True,
            class_dropout_prob=0.1,
        )
        model.train()
        z = torch.randn(2, 5, 32)
        dino_context = torch.randn(2, 7, 32)
        force_drop_ids = torch.tensor([0, 1])

        dropped_z, dropped_dino = model.apply_condition_dropout(
            z,
            dino_context=dino_context,
            force_drop_ids=force_drop_ids,
        )

        torch.testing.assert_close(dropped_z[0], z[0])
        torch.testing.assert_close(dropped_dino[0], dino_context[0])
        torch.testing.assert_close(dropped_z[1], model.z_embedder.uncondition)
        torch.testing.assert_close(dropped_dino[1], model.null_dino_token.expand(1, 7, -1)[0])


class ActionModelWrapperTest(unittest.TestCase):
    def test_action_model_forwards_dino_context_to_dit(self):
        model = ActionModel(
            action_hidden_dim=32,
            model_type="DiT-S",
            in_channels=3,
            future_action_window_size=3,
            past_action_window_size=0,
            diffusion_steps=10,
            condition_injection="prefix",
            use_dino_cross_attn=True,
            dino_cross_attn_interval=1,
            dino_cross_attn_target="action_tokens",
            dino_cross_attn_start_layer=0,
            dino_cross_attn_end_layer=None,
            cfg_null_dino="learnable_token",
            class_dropout_prob=0.0,
            n_conditon_token=5,
            token_size_override=32,
            depth_override=2,
            num_heads_override=4,
        )
        gt_action = torch.randn(2, 4, 3)
        z = torch.randn(2, 5, 32)
        dino_context = torch.randn(2, 7, 32)

        noise_pred, noise, timestep = model(gt_action, z, dino_context=dino_context)

        self.assertEqual(noise_pred.shape, gt_action.shape)
        self.assertEqual(noise.shape, gt_action.shape)
        self.assertEqual(timestep.shape, (2,))


class M1PrecisionSourceTest(unittest.TestCase):
    def test_m1_does_not_use_fp32_autocast_for_diffusion_loss(self):
        source = Path("InternVLA/model/framework/M1.py").read_text(encoding="utf-8")

        self.assertNotIn('torch.autocast("cuda", dtype=torch.float32)', source)
        self.assertIn("diffusion_loss_dtype", source)

    def test_m1_casts_action_tensor_to_condition_dtype(self):
        source = Path("InternVLA/model/framework/M1.py").read_text(encoding="utf-8")

        self.assertIn("dtype=action_condition.dtype", source)


if __name__ == "__main__":
    unittest.main()
