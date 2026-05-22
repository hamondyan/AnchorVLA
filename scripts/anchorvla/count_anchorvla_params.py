#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import types
from pathlib import Path

from omegaconf import OmegaConf
import torch
from torch import nn


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _install_timm_parameter_count_stub() -> bool:
    if importlib.util.find_spec("timm") is not None:
        return False

    timm_module = types.ModuleType("timm")
    timm_models_module = types.ModuleType("timm.models")
    vision_transformer_module = types.ModuleType("timm.models.vision_transformer")

    class Attention(nn.Module):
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

    class Mlp(nn.Module):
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

    vision_transformer_module.Attention = Attention
    vision_transformer_module.Mlp = Mlp
    timm_models_module.vision_transformer = vision_transformer_module
    timm_module.models = timm_models_module
    sys.modules.setdefault("timm", timm_module)
    sys.modules.setdefault("timm.models", timm_models_module)
    sys.modules.setdefault("timm.models.vision_transformer", vision_transformer_module)
    return True


USING_TIMM_STUB = _install_timm_parameter_count_stub()

from InternVLA.model.modules.action_model.DiTActionHeader import get_action_model
from InternVLA.model.modules.projector.ContactAnchorBridge import get_contact_anchor_bridge


def count_params(module):
    total = sum(param.numel() for param in module.parameters())
    trainable = sum(param.numel() for param in module.parameters() if param.requires_grad)
    return {"total": total, "trainable": trainable}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()
    config = OmegaConf.load(args.config)
    action_model = get_action_model(config=config)
    bridge = get_contact_anchor_bridge(config=config)
    if bridge is None:
        raise RuntimeError("contact_anchor_bridge is disabled")
    action = count_params(action_model)
    anchor = count_params(bridge)
    report = {
        "config": str(args.config),
        "timm_backend": "parameter_count_stub" if USING_TIMM_STUB else "installed_timm",
        "action_model": action,
        "contact_anchor_bridge": anchor,
        "bridge_to_action_total_ratio": anchor["total"] / action["total"],
        "bridge_to_action_trainable_ratio": anchor["trainable"] / action["trainable"],
    }
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
