"""
DINO vision backbone wrappers.

Features:
  - Loads DINOv2 variants via torch.hub (with local fallback)
  - Loads DINOv3 ViT variants through Transformers
  - Exposes patch-only token features
  - Provides preprocessing (resize + normalization) for multi-view PIL images
  - Parallel per-view preprocessing using ThreadPoolExecutor
"""

import os
from pathlib import Path

from concurrent.futures import ThreadPoolExecutor
import torch

from torch import nn

try:
    from transformers import DINOv3ViTConfig, DINOv3ViTModel
except ImportError:
    DINOv3ViTConfig = None
    DINOv3ViTModel = None


def apply_transform(view, transform):
    return transform(view)


# from internVLAA.model.modules.dino_model.dino_transforms import make_classification_train_transform


def _get_local_dinov2_hub_path() -> str:
    TORCH_HOME = os.environ.get("TORCH_HOME", "~/.cache/torch/")
    return os.path.expanduser(f"{TORCH_HOME}/hub/facebookresearch_dinov2_main")


def _get_local_dinov2_weights_path(backone_name: str) -> str:
    TORCH_HOME = os.environ.get("TORCH_HOME", "~/.cache/torch/")
    return os.path.expanduser(f"{TORCH_HOME}/hub/checkpoints/{backone_name}_pretrain.pth")


def _load_local_dinov2_backbone(backone_name: str, load_pretrained: bool):
    code_path = _get_local_dinov2_hub_path()
    if not os.path.isdir(code_path):
        raise FileNotFoundError(f"DINOv2 hub code not found at {code_path}; cannot build {backone_name}")

    body = torch.hub.load(code_path, backone_name, source="local", pretrained=False)
    if load_pretrained:
        body.load_state_dict(torch.load(_get_local_dinov2_weights_path(backone_name), map_location="cpu"))
    return body


def _load_dinov2_backbone(backone_name: str, load_pretrained: bool):
    if os.path.isdir(_get_local_dinov2_hub_path()):
        return _load_local_dinov2_backbone(backone_name, load_pretrained=load_pretrained)
    return torch.hub.load("facebookresearch/dinov2", backone_name, pretrained=load_pretrained)


def _make_dino_transform(image_size: int):
    from torchvision import transforms

    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


def _infer_dinov2_channels(backone_name: str) -> int:
    if backone_name == "dinov2_vits14":
        return 384
    if backone_name == "dinov2_vitb14":
        return 768
    if backone_name == "dinov2_vitl14":
        return 1024
    if backone_name == "dinov2_vitg14":
        return 1408
    raise NotImplementedError(f"DINOv2 backbone {backone_name} not implemented")


class _DINOInputMixin:
    def prepare_dino_input(self, img_list):
        """
        Preprocess a batch of multi-view PIL image lists into a tensor suitable for DINO.

        Args:
            img_list: List of samples; each sample is List[PIL.Image] (multi-view).

        Returns:
            torch.Tensor: Flattened batch of shape [B * num_view, 3, H, W] on model device.
        """
        with ThreadPoolExecutor() as executor:
            image_tensors = torch.stack(
                [
                    torch.stack(list(executor.map(lambda view: apply_transform(view, self.dino_transform), views)))
                    for views in img_list
                ]
            )

        B, num_view, C, H, W = image_tensors.shape
        image_tensors = image_tensors.view(B * num_view, C, H, W)
        device = next(self.parameters()).device
        return image_tensors.to(device)


class DINOv2BackBone(nn.Module):
    """
    Thin wrapper around a DINOv2 model.

    Args:
        backone_name: DINOv2 model id (e.g. dinov2_vits14, dinov2_vitb14).
        output_channels: (Unused placeholder; retained for future extension).

    Attributes:
        body: Loaded DINOv2 model.
        num_channels: Feature dimension of patch tokens.
        dino_transform: Preprocessing pipeline (resize + tensor + normalize).
    """

    def __init__(
        self,
        backone_name="dinov2_vits14",
        output_channels=1024,
        load_pretrained: bool = True,
        image_size: int | None = None,
    ) -> None:
        super().__init__()
        self.backbone_name = backone_name
        self.image_size = 224 if image_size is None else image_size
        self.patch_size = 14
        self.num_patch_tokens = (self.image_size // self.patch_size) ** 2
        self.body = _load_dinov2_backbone(backone_name, load_pretrained=load_pretrained)
        self.num_channels = _infer_dinov2_channels(backone_name)
        self.dino_transform = _make_dino_transform(self.image_size)
        # self.dino_transform = make_classification_train_transform()

    # @torch.no_grad()
    def forward(self, tensor):
        """
        Forward pass.

        Args:
            tensor: Image batch tensor [B*views, 3, H, W].

        Returns:
            torch.Tensor: Patch token features [B*views, N_tokens, C].
        """
        xs = self.body.forward_features(tensor)["x_norm_patchtokens"]

        return xs  # B*views, token, dim

    prepare_dino_input = _DINOInputMixin.prepare_dino_input


def _resolve_default_dinov3_model_id(backone_name: str) -> str:
    aliases = {
        "dinov3_vits16": "facebook/dinov3-vits16-pretrain-lvd1689m",
        "dinov3_vitb16": "facebook/dinov3-vitb16-pretrain-lvd1689m",
        "dinov3_vitl16": "facebook/dinov3-vitl16-pretrain-lvd1689m",
    }
    return aliases.get(backone_name, backone_name)


def _build_dinov3_config(backone_name: str, image_size: int):
    if DINOv3ViTConfig is None:
        raise ImportError("DINOv3 support requires transformers>=4.56.0 with DINOv3ViTConfig")

    local_config = Path(backone_name) / "config.json"
    if local_config.is_file():
        config = DINOv3ViTConfig.from_pretrained(str(local_config.parent))
        config.image_size = image_size
        return config

    if backone_name in {"dinov3_vits16", "facebook/dinov3-vits16-pretrain-lvd1689m"}:
        return DINOv3ViTConfig(
            image_size=image_size,
            hidden_size=384,
            patch_size=16,
            num_hidden_layers=12,
            num_attention_heads=6,
            intermediate_size=1536,
            num_register_tokens=4,
        )
    if backone_name in {"dinov3_vitb16", "facebook/dinov3-vitb16-pretrain-lvd1689m"}:
        return DINOv3ViTConfig(
            image_size=image_size,
            hidden_size=768,
            patch_size=16,
            num_hidden_layers=12,
            num_attention_heads=12,
            intermediate_size=3072,
            num_register_tokens=4,
        )
    if backone_name in {"dinov3_vitl16", "facebook/dinov3-vitl16-pretrain-lvd1689m"}:
        return DINOv3ViTConfig(
            image_size=image_size,
            hidden_size=1024,
            patch_size=16,
            num_hidden_layers=24,
            num_attention_heads=16,
            intermediate_size=4096,
            num_register_tokens=4,
        )
    raise ValueError(
        f"Unknown DINOv3 backbone {backone_name!r}; use a local/Hugging Face model path with load_pretrained=True "
        "or add an explicit config mapping."
    )


def _disable_zero_sized_parameters(module: nn.Module) -> None:
    for param in module.parameters():
        if param.numel() == 0:
            param.requires_grad_(False)


class DINOv3BackBone(nn.Module):
    """
    Thin wrapper around a Transformers DINOv3 ViT model.

    The public contract matches DINOv2BackBone: preprocessing returns image tensors and forward returns patch-only
    tokens shaped [B * views, num_patch_tokens, hidden_dim].
    """

    def __init__(
        self,
        backone_name="dinov3_vitl16",
        output_channels=1024,
        load_pretrained: bool = True,
        image_size: int | None = None,
    ) -> None:
        super().__init__()
        if DINOv3ViTModel is None:
            raise ImportError("DINOv3 support requires transformers>=4.56.0 with DINOv3ViTModel")

        self.backbone_name = backone_name
        self.image_size = 256 if image_size is None else image_size
        model_id = _resolve_default_dinov3_model_id(backone_name)
        if load_pretrained:
            self.body = DINOv3ViTModel.from_pretrained(model_id)
        else:
            self.body = DINOv3ViTModel(_build_dinov3_config(backone_name, image_size=self.image_size))
        _disable_zero_sized_parameters(self.body)

        self.num_channels = int(getattr(self.body.config, "hidden_size", output_channels))
        self.patch_size = int(getattr(self.body.config, "patch_size", 16))
        if self.image_size % self.patch_size != 0:
            raise ValueError(
                f"DINOv3 image_size={self.image_size} must be divisible by patch_size={self.patch_size}"
            )
        self.num_patch_tokens = (self.image_size // self.patch_size) ** 2
        self.dino_transform = _make_dino_transform(self.image_size)

    def forward(self, tensor):
        outputs = self.body(pixel_values=tensor)
        if not hasattr(outputs, "last_hidden_state"):
            raise ValueError("DINOv3ViTModel output does not expose last_hidden_state")
        sequence = outputs.last_hidden_state
        if sequence.ndim != 3:
            raise ValueError(f"DINOv3 last_hidden_state must be rank 3, got shape {tuple(sequence.shape)}")
        if sequence.shape[1] < self.num_patch_tokens:
            raise ValueError(
                "DINOv3 sequence is shorter than expected patch tokens: "
                f"sequence_tokens={sequence.shape[1]}, expected_patch_tokens={self.num_patch_tokens}"
            )
        patch_tokens = sequence[:, -self.num_patch_tokens :, :]
        if patch_tokens.shape[1] != self.num_patch_tokens:
            raise ValueError(
                f"Failed to extract DINOv3 patch tokens: got {patch_tokens.shape[1]}, expected {self.num_patch_tokens}"
            )
        return patch_tokens

    prepare_dino_input = _DINOInputMixin.prepare_dino_input


def get_dino_model(
    backone_name="dinov2_vits14",
    *,
    dino_version="dinov2",
    backbone_name=None,
    image_size: int | None = None,
    load_pretrained: bool = True,
) -> nn.Module:
    """
    Factory helper returning a configured DINO backbone.

    Args:
        backone_name: Historical misspelled DINO variant argument, retained for compatibility.
        dino_version: Backbone family, "dinov2" or "dinov3".
        backbone_name: Correctly spelled alias. If set, it overrides backone_name.
        image_size: Optional square preprocessing size.
        load_pretrained: Whether to load pretrained backbone weights.

    Returns:
        nn.Module: Initialized DINO backbone instance.
    """
    resolved_backbone = backbone_name or backone_name
    normalized_version = dino_version.lower()
    if normalized_version == "dinov2":
        return DINOv2BackBone(resolved_backbone, load_pretrained=load_pretrained, image_size=image_size)
    if normalized_version == "dinov3":
        return DINOv3BackBone(resolved_backbone, load_pretrained=load_pretrained, image_size=image_size)
    raise ValueError(f"Unsupported dino_version={dino_version!r}; expected 'dinov2' or 'dinov3'")


if __name__ == "__main__":
    dino = DINOv2BackBone()
    pass
