import logging
import sys
import types
import unittest
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn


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


qwen_vl_utils = types.ModuleType("qwen_vl_utils")
qwen_vl_utils.process_vision_info = lambda *args, **kwargs: (None, None)
sys.modules.setdefault("qwen_vl_utils", qwen_vl_utils)

accelerate = types.ModuleType("accelerate")
accelerate_logging = types.ModuleType("accelerate.logging")
accelerate_logging.get_logger = lambda name: logging.getLogger(name)
accelerate.logging = accelerate_logging
sys.modules.setdefault("accelerate", accelerate)
sys.modules.setdefault("accelerate.logging", accelerate_logging)

transformers = types.ModuleType("transformers")


class _DummyQwen:
    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        raise RuntimeError("Qwen should not be instantiated in M1 routing tests")


class _DummyAuto:
    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        raise RuntimeError("AutoConfig/AutoProcessor should not be instantiated in M1 routing tests")


transformers.Qwen2_5_VLForConditionalGeneration = _DummyQwen
transformers.AutoConfig = _DummyAuto
transformers.AutoProcessor = _DummyAuto
transformers_modeling_outputs = types.ModuleType("transformers.modeling_outputs")
transformers_modeling_outputs.CausalLMOutputWithPast = object
sys.modules.setdefault("transformers", transformers)
sys.modules.setdefault("transformers.modeling_outputs", transformers_modeling_outputs)

from InternVLA.model.framework.M1 import InternVLA_M1


class FakeBridge(torch.nn.Module):
    def __init__(self, injection_variant, num_anchor_queries=5):
        super().__init__()
        self.injection_variant = injection_variant
        self.num_anchor_queries = num_anchor_queries

    def forward(self, action_condition, states, dino_context=None):
        anchors = action_condition[:, : self.num_anchor_queries].clone() + 1.0
        predictions = {
            "phase_logits": torch.zeros(action_condition.shape[0], 4, device=action_condition.device),
            "distance": torch.zeros(action_condition.shape[0], device=action_condition.device),
            "approach": torch.nn.functional.normalize(
                torch.ones(action_condition.shape[0], 3, device=action_condition.device), dim=-1
            ),
            "waypoint_delta": torch.zeros(action_condition.shape[0], 3, device=action_condition.device),
        }
        return anchors, predictions

    def loss(self, predictions, targets):
        return {"anchor_loss": predictions["distance"].sum() * 0.0}


def make_examples(batch_size):
    examples = []
    for _ in range(batch_size):
        examples.append(
            {
                "state": np.zeros((1, 8), dtype=np.float32),
                "anchor_targets": {
                    "phase": np.array(0, dtype=np.int64),
                    "distance_to_event": np.array(0.0, dtype=np.float32),
                    "approach_direction": np.array([1.0, 0.0, 0.0], dtype=np.float32),
                    "waypoint_delta": np.array([0.0, 0.0, 0.0], dtype=np.float32),
                    "phase_valid_mask": np.array(True),
                    "distance_valid_mask": np.array(True),
                    "approach_valid_mask": np.array(True),
                    "waypoint_valid_mask": np.array(True),
                },
            }
        )
    return examples


class M1AnchorRoutingTest(unittest.TestCase):
    def make_shell(self, variant):
        model = InternVLA_M1.__new__(InternVLA_M1)
        torch.nn.Module.__init__(model)
        model.contact_anchor_bridge = FakeBridge(variant)
        model.action_model = SimpleNamespace(
            net=SimpleNamespace(num_cond_tokens=5, use_anchor_adaln=False, use_anchor_cross_attn=False)
        )
        return model

    def test_replace_routes_anchor_tokens_as_action_condition(self):
        model = self.make_shell("replace")
        action_condition = torch.zeros(2, 5, 16)

        routed_condition, action_kwargs, losses = model._apply_contact_anchor_bridge(
            action_condition,
            make_examples(2),
            dino_context=None,
        )

        torch.testing.assert_close(routed_condition, torch.ones_like(routed_condition))
        self.assertEqual(action_kwargs, {})
        self.assertIn("anchor_loss", losses)

    def test_adaln_keeps_qformer_condition_and_returns_pooled_anchor_context(self):
        model = self.make_shell("adaln")
        model.action_model.net.use_anchor_adaln = True
        action_condition = torch.zeros(2, 5, 16)

        routed_condition, action_kwargs, _ = model._apply_contact_anchor_bridge(
            action_condition,
            make_examples(2),
            dino_context=None,
        )

        torch.testing.assert_close(routed_condition, action_condition)
        self.assertEqual(action_kwargs["anchor_adaln_context"].shape, (2, 16))
        torch.testing.assert_close(action_kwargs["anchor_adaln_context"], torch.ones(2, 16))

    def test_cross_attn_keeps_qformer_condition_and_returns_anchor_context(self):
        model = self.make_shell("cross_attn")
        model.action_model.net.use_anchor_cross_attn = True
        action_condition = torch.zeros(2, 5, 16)

        routed_condition, action_kwargs, _ = model._apply_contact_anchor_bridge(
            action_condition,
            make_examples(2),
            dino_context=None,
        )

        torch.testing.assert_close(routed_condition, action_condition)
        self.assertEqual(action_kwargs["anchor_cross_attn_context"].shape, (2, 5, 16))

    def test_replace_mismatched_query_count_fails_fast(self):
        model = self.make_shell("replace")
        model.action_model.net.num_cond_tokens = 6

        with self.assertRaisesRegex(ValueError, "num_anchor_queries"):
            model._validate_contact_anchor_bridge_variant()

    def test_adaln_requires_action_model_anchor_adaln_support(self):
        model = self.make_shell("adaln")

        with self.assertRaisesRegex(ValueError, "use_anchor_adaln"):
            model._validate_contact_anchor_bridge_variant()

    def test_cross_attn_requires_action_model_anchor_cross_attn_support(self):
        model = self.make_shell("cross_attn")

        with self.assertRaisesRegex(ValueError, "use_anchor_cross_attn"):
            model._validate_contact_anchor_bridge_variant()

    def test_anchor_loss_weight_scales_auxiliary_loss_in_total_action_loss(self):
        model = self.make_shell("replace")
        model.config = SimpleNamespace(
            framework=SimpleNamespace(
                contact_anchor_bridge=SimpleNamespace(anchor_loss_weight=0.5),
            ),
        )
        action_dit_loss = torch.tensor(3.0)
        anchor_loss_dict = {"anchor_loss": torch.tensor(2.0)}

        total_loss, metric_dict = model._combine_action_and_anchor_losses(action_dit_loss, anchor_loss_dict)

        torch.testing.assert_close(total_loss, torch.tensor(4.0))
        torch.testing.assert_close(metric_dict["anchor_weighted_loss"], torch.tensor(1.0))


if __name__ == "__main__":
    unittest.main()
