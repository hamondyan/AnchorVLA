import unittest
from pathlib import Path
from unittest import mock

import torch
from torch import nn

from InternVLA.model.modules.dino_model import dino


class FakeDINOv2Body(nn.Module):
    def __init__(self, hidden_size=1024):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(1))
        self.hidden_size = hidden_size

    def forward_features(self, tensor):
        batch = tensor.shape[0]
        return {
            "x_norm_patchtokens": torch.ones(
                batch,
                256,
                self.hidden_size,
                dtype=tensor.dtype,
                device=tensor.device,
            )
        }


class FakeDINOv3Output:
    def __init__(self, last_hidden_state):
        self.last_hidden_state = last_hidden_state


class FakeDINOv3Config:
    def __init__(self, hidden_size=1024, patch_size=16, **kwargs):
        self.hidden_size = hidden_size
        self.patch_size = patch_size
        self.image_size = kwargs.get("image_size", 256)
        self.num_hidden_layers = kwargs.get("num_hidden_layers", 12)
        self.num_attention_heads = kwargs.get("num_attention_heads", 6)
        self.intermediate_size = kwargs.get("intermediate_size", 1536)
        self.num_register_tokens = kwargs.get("num_register_tokens", 0)


class FakeDINOv3Body(nn.Module):
    def __init__(self, hidden_size=1024, patch_size=16):
        super().__init__()
        if hasattr(hidden_size, "hidden_size"):
            config = hidden_size
            hidden_size = config.hidden_size
            patch_size = config.patch_size
        self.weight = nn.Parameter(torch.zeros(1))
        self.config = type("Config", (), {"hidden_size": hidden_size, "patch_size": patch_size})()

    @classmethod
    def from_pretrained(cls, model_id, **kwargs):
        return cls()

    def forward(self, pixel_values):
        batch = pixel_values.shape[0]
        hidden = self.config.hidden_size
        cls = torch.full((batch, 1, hidden), -1.0, dtype=pixel_values.dtype, device=pixel_values.device)
        patches = torch.arange(256 * hidden, dtype=pixel_values.dtype, device=pixel_values.device)
        patches = patches.reshape(1, 256, hidden).repeat(batch, 1, 1)
        return FakeDINOv3Output(torch.cat([cls, patches], dim=1))


class FakeDINOv3BodyWithZeroRegisterToken(FakeDINOv3Body):
    def __init__(self, hidden_size=1024, patch_size=16):
        super().__init__(hidden_size=hidden_size, patch_size=patch_size)
        self.embeddings = nn.Module()
        self.embeddings.register_tokens = nn.Parameter(torch.empty(1, 0, self.config.hidden_size))


class DINOBackboneFactoryTest(unittest.TestCase):
    def test_default_factory_preserves_dinov2_behavior(self):
        with mock.patch.object(dino, "_load_dinov2_backbone", return_value=FakeDINOv2Body()):
            model = dino.get_dino_model(backone_name="dinov2_vitl14", load_pretrained=False)

        self.assertIsInstance(model, dino.DINOv2BackBone)
        self.assertEqual(model.image_size, 224)
        self.assertEqual(model.patch_size, 14)
        self.assertEqual(model.num_patch_tokens, 256)
        self.assertEqual(model.num_channels, 1024)

    def test_dinov3_factory_accepts_backbone_name_alias_and_defaults_to_256_image_size(self):
        with (
            mock.patch.object(dino, "DINOv3ViTConfig", FakeDINOv3Config),
            mock.patch.object(dino, "DINOv3ViTModel", FakeDINOv3Body),
        ):
            model = dino.get_dino_model(
                dino_version="dinov3",
                backbone_name="facebook/dinov3-vitl16-pretrain-lvd1689m",
                load_pretrained=True,
            )

        self.assertIsInstance(model, dino.DINOv3BackBone)
        self.assertEqual(model.image_size, 256)
        self.assertEqual(model.patch_size, 16)
        self.assertEqual(model.num_patch_tokens, 256)
        self.assertEqual(model.num_channels, 1024)

    def test_dinov3_vitl_config_uses_real_head_count_and_register_tokens(self):
        with mock.patch.object(dino, "DINOv3ViTConfig", FakeDINOv3Config):
            cfg = dino._build_dinov3_config("dinov3_vitl16", image_size=256)

        self.assertEqual(cfg.hidden_size, 1024)
        self.assertEqual(cfg.num_attention_heads, 16)
        self.assertEqual(cfg.num_hidden_layers, 24)
        self.assertEqual(cfg.intermediate_size, 4096)
        self.assertEqual(cfg.num_register_tokens, 4)

    def test_dinov3_forward_returns_patch_tokens_without_cls_token(self):
        with (
            mock.patch.object(dino, "DINOv3ViTConfig", FakeDINOv3Config),
            mock.patch.object(dino, "DINOv3ViTModel", FakeDINOv3Body),
        ):
            model = dino.get_dino_model(
                dino_version="dinov3",
                backone_name="facebook/dinov3-vitl16-pretrain-lvd1689m",
                load_pretrained=False,
            )

        tensor = torch.zeros(2, 3, 256, 256)
        tokens = model(tensor)

        self.assertEqual(tokens.shape, (2, 256, 1024))
        self.assertFalse(torch.any(tokens == -1.0))

    def test_dinov3_zero_length_register_tokens_are_not_trainable(self):
        with (
            mock.patch.object(dino, "DINOv3ViTConfig", FakeDINOv3Config),
            mock.patch.object(dino, "DINOv3ViTModel", FakeDINOv3BodyWithZeroRegisterToken),
        ):
            model = dino.get_dino_model(
                dino_version="dinov3",
                backone_name="facebook/dinov3-vitl16-pretrain-lvd1689m",
                load_pretrained=False,
            )

        register_tokens = model.body.embeddings.register_tokens
        self.assertEqual(register_tokens.numel(), 0)
        self.assertFalse(register_tokens.requires_grad)

    def test_m1_passes_version_and_image_size_to_dino_factory(self):
        source = Path("InternVLA/model/framework/M1.py").read_text(encoding="utf-8")

        self.assertIn('getattr(self.config.framework.dino, "dino_version", "dinov2")', source)
        self.assertIn('getattr(self.config.framework.dino, "image_size", None)', source)
        self.assertIn('getattr(self.config.framework.dino, "load_pretrained", True)', source)


if __name__ == "__main__":
    unittest.main()
