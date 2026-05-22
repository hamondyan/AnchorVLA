import unittest
from pathlib import Path
import sys
import types

import torch
from torch import nn
import yaml


try:
    from timm.models.vision_transformer import Attention as _TimmAttention
    from timm.models.vision_transformer import Mlp as _TimmMlp
except ModuleNotFoundError:
    timm_module = types.ModuleType("timm")
    timm_models_module = types.ModuleType("timm.models")
    vision_transformer_module = types.ModuleType("timm.models.vision_transformer")

    class _TimmAttention(nn.Module):
        def __init__(self, dim, num_heads=8, qkv_bias=False, **kwargs):
            super().__init__()
            if dim % num_heads != 0:
                raise ValueError("dim must be divisible by num_heads")
            self.num_heads = num_heads
            self.head_dim = dim // num_heads
            self.scale = self.head_dim**-0.5
            self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
            self.proj = nn.Linear(dim, dim)

        def forward(self, x):
            batch, tokens, dim = x.shape
            qkv = self.qkv(x).reshape(batch, tokens, 3, self.num_heads, self.head_dim)
            qkv = qkv.permute(2, 0, 3, 1, 4)
            q, k, v = qkv.unbind(0)
            attn = (q @ k.transpose(-2, -1)) * self.scale
            out = (attn.softmax(dim=-1) @ v).transpose(1, 2).reshape(batch, tokens, dim)
            return self.proj(out)

    class _TimmMlp(nn.Module):
        def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.0):
            super().__init__()
            hidden_features = hidden_features or in_features
            out_features = out_features or in_features
            self.fc1 = nn.Linear(in_features, hidden_features)
            try:
                self.act = act_layer()
            except TypeError:
                self.act = nn.GELU()
            self.drop = nn.Dropout(drop)
            self.fc2 = nn.Linear(hidden_features, out_features)

        def forward(self, x):
            return self.fc2(self.drop(self.act(self.fc1(x))))

    vision_transformer_module.Attention = _TimmAttention
    vision_transformer_module.Mlp = _TimmMlp
    timm_models_module.vision_transformer = vision_transformer_module
    timm_module.models = timm_models_module
    sys.modules.setdefault("timm", timm_module)
    sys.modules.setdefault("timm.models", timm_models_module)
    sys.modules.setdefault("timm.models.vision_transformer", vision_transformer_module)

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
    use_anchor_adaln=False,
    use_anchor_cross_attn=False,
    anchor_cross_attn_target="action_tokens",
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
        use_anchor_adaln=use_anchor_adaln,
        use_anchor_cross_attn=use_anchor_cross_attn,
        anchor_cross_attn_interval=1,
        anchor_cross_attn_target=anchor_cross_attn_target,
        anchor_cross_attn_start_layer=0,
        anchor_cross_attn_end_layer=None,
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

        def fake_forward(
            x_in,
            t_in,
            z_in,
            dino_context=None,
            anchor_adaln_context=None,
            anchor_cross_attn_context=None,
            force_drop_ids=None,
        ):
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

        dropped_z, dropped_dino, dropped_anchor_adaln, dropped_anchor_cross = model.apply_condition_dropout(
            z,
            dino_context=dino_context,
            force_drop_ids=force_drop_ids,
        )

        torch.testing.assert_close(dropped_z[0], z[0])
        torch.testing.assert_close(dropped_dino[0], dino_context[0])
        torch.testing.assert_close(dropped_z[1], model.z_embedder.uncondition)
        torch.testing.assert_close(dropped_dino[1], model.null_dino_token.expand(1, 7, -1)[0])
        self.assertIsNone(dropped_anchor_adaln)
        self.assertIsNone(dropped_anchor_cross)


class AnchorInjectionTest(unittest.TestCase):
    def test_prefix_with_anchor_adaln_keeps_qformer_prefix_tokens(self):
        model = make_dit(condition_injection="prefix", use_anchor_adaln=True)
        x = torch.randn(2, 4, 3)
        t = torch.tensor([1, 2])
        z = torch.randn(2, 5, 32)
        anchor_adaln_context = torch.randn(2, 32)

        out = model(x, t, z, anchor_adaln_context=anchor_adaln_context)

        self.assertEqual(out.shape, x.shape)
        self.assertEqual(model.prefix_token_count, 5)
        self.assertEqual(model.positional_embedding.shape[0], 9)

    def test_anchor_adaln_requires_context(self):
        model = make_dit(condition_injection="prefix", use_anchor_adaln=True)
        x = torch.randn(2, 4, 3)
        t = torch.tensor([1, 2])
        z = torch.randn(2, 5, 32)

        with self.assertRaisesRegex(ValueError, "anchor_adaln_context"):
            model(x, t, z)

    def test_anchor_cross_attention_requires_context(self):
        model = make_dit(condition_injection="prefix", use_anchor_cross_attn=True)
        x = torch.randn(2, 4, 3)
        t = torch.tensor([1, 2])
        z = torch.randn(2, 5, 32)

        with self.assertRaisesRegex(ValueError, "anchor_cross_attn_context"):
            model(x, t, z)

    def test_anchor_cross_attention_shape_and_prefix_count(self):
        model = make_dit(condition_injection="prefix", use_anchor_cross_attn=True)
        x = torch.randn(2, 4, 3)
        t = torch.tensor([1, 2])
        z = torch.randn(2, 5, 32)
        anchor_context = torch.randn(2, 6, 32)

        out = model(x, t, z, anchor_cross_attn_context=anchor_context)

        self.assertEqual(out.shape, x.shape)
        self.assertEqual(model.prefix_token_count, 5)

    def test_anchor_contexts_follow_cfg_null_contexts(self):
        model = make_dit(
            condition_injection="prefix",
            use_anchor_adaln=True,
            use_anchor_cross_attn=True,
            class_dropout_prob=0.1,
        )
        x = torch.randn(2, 4, 3)
        t = torch.tensor([1, 2])
        z = torch.randn(2, 5, 32)
        anchor_adaln_context = torch.randn(2, 32)
        anchor_cross_attn_context = torch.randn(2, 6, 32)
        captured = {}

        def fake_forward(
            x_in,
            t_in,
            z_in,
            dino_context=None,
            anchor_adaln_context=None,
            anchor_cross_attn_context=None,
            force_drop_ids=None,
        ):
            captured["anchor_adaln_context"] = anchor_adaln_context.detach().clone()
            captured["anchor_cross_attn_context"] = anchor_cross_attn_context.detach().clone()
            captured["force_drop_ids"] = force_drop_ids.detach().clone()
            out = torch.zeros(x_in.shape[0], x_in.shape[1], 3)
            out[:2] = 2.0
            out[2:] = 0.5
            return out

        model.forward = fake_forward
        out = model.forward_with_cfg(
            x,
            t,
            z,
            cfg_scale=1.5,
            anchor_adaln_context=anchor_adaln_context,
            anchor_cross_attn_context=anchor_cross_attn_context,
        )

        torch.testing.assert_close(captured["force_drop_ids"], torch.zeros(4, dtype=torch.long))
        torch.testing.assert_close(captured["anchor_adaln_context"][:2], anchor_adaln_context)
        torch.testing.assert_close(
            captured["anchor_adaln_context"][2:],
            model.null_anchor_adaln.expand(2, -1),
        )
        torch.testing.assert_close(captured["anchor_cross_attn_context"][:2], anchor_cross_attn_context)
        expected_null_anchor = model.null_anchor_cross_attn.expand(2, 6, -1)
        torch.testing.assert_close(captured["anchor_cross_attn_context"][2:], expected_null_anchor)
        torch.testing.assert_close(out, torch.full_like(out, 2.75))


class AnchorVLAConfigTest(unittest.TestCase):
    def test_cross_attn_variant_staggers_dino_and_anchor_cross_attention_layers(self):
        config_path = Path("InternVLA/config/training/anchorvla_traj_libero_4suite_cross_attn.yaml")
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        action_model_cfg = config["framework"]["action_model"]

        self.assertTrue(action_model_cfg["use_dino_cross_attn"])
        self.assertTrue(action_model_cfg["use_anchor_cross_attn"])
        self.assertEqual(action_model_cfg["dino_cross_attn_interval"], 2)
        self.assertEqual(action_model_cfg["anchor_cross_attn_interval"], 2)
        self.assertEqual(action_model_cfg["dino_cross_attn_start_layer"], 0)
        self.assertEqual(action_model_cfg["anchor_cross_attn_start_layer"], 1)

        dino_layers = set(
            range(
                action_model_cfg["dino_cross_attn_start_layer"],
                8,
                action_model_cfg["dino_cross_attn_interval"],
            )
        )
        anchor_layers = set(
            range(
                action_model_cfg["anchor_cross_attn_start_layer"],
                8,
                action_model_cfg["anchor_cross_attn_interval"],
            )
        )
        self.assertEqual(dino_layers, {0, 2, 4, 6})
        self.assertEqual(anchor_layers, {1, 3, 5, 7})
        self.assertFalse(dino_layers & anchor_layers)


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
