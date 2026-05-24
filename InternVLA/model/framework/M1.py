"""
InternVLA M1 framework:
Vision-Language-Action diffusion model integrating:
  - Qwen2.5 vision-language backbone
  - Layer-wise QFormer aggregation
  - DINO multi-view visual encoder
  - DiT diffusion head for future action sequence prediction
Primary goal: predict continuous future actions conditioned on multi-view images + instruction.
"""

from typing import List
from tqdm import tqdm
from typing import List, Optional, Tuple
import torch, os
import torch.nn as nn
import numpy as np
from PIL import Image
from qwen_vl_utils import process_vision_info


from InternVLA.training.trainer_utils import initialize_overwatch

logger = initialize_overwatch(__name__)

# HuggingFace Default / LLaMa-2 IGNORE_INDEX (for labels)
IGNORE_INDEX = -100

from InternVLA.model.framework.base_framework import baseframework
from InternVLA.model.modules.vlm.QWen2_5 import get_qwen2_5_interface
from InternVLA.model.modules.projector.QFormer import get_layerwise_qformer
from InternVLA.model.modules.projector.ContactAnchorBridge import get_contact_anchor_bridge
from InternVLA.model.modules.action_model.DiTActionHeader import get_action_model
from InternVLA.model.modules.dino_model.dino import get_dino_model
from InternVLA.model.framework.load_plan import CheckpointLoadPlan
from InternVLA.training.trainer_utils.metrics import resize_images
from InternVLA.training.precision_utils import autocast_context, get_diffusion_loss_dtype, get_mixed_precision


class InternVLA_M1(baseframework):
    """
    Multimodal vision-language-action model.

    Components:
      - Qwen2.5 VL interface for fused language/vision token embeddings
      - Layer-wise QFormer for multi-layer feature aggregation
      - DINO encoder for dense multi-view spatial tokens
      - DiT diffusion head for future action sequence modeling

    Focus: Predict future continuous actions conditioned on images + instruction.
    """

    def __init__(
        self,
        config: Optional[dict] = None,
        **kwargs,
    ) -> None:
        """
        Construct all submodules and cache key configuration values.

        Args:
            config: Hierarchical configuration (OmegaConf/dict) containing framework + trainer sections.
            **kwargs: Reserved for future overrides (unused).
        """
        super().__init__()
        self.config = config
        self.load_plan = kwargs.get("load_plan") or CheckpointLoadPlan()
        self.qwen_vl_interface = get_qwen2_5_interface(
            config=self.config,
            load_pretrained=not self.load_plan.skip_qwen_base,
        )
        self.layer_qformer = get_layerwise_qformer(config=self.config)
        self.contact_anchor_bridge = get_contact_anchor_bridge(config=self.config)
        self.action_model = get_action_model(config=self.config)
        self.use_dino_cross_attn = getattr(self.config.framework.action_model, "use_dino_cross_attn", False)
        self.dino_encoder = get_dino_model(
            dino_version=getattr(self.config.framework.dino, "dino_version", "dinov2"),
            backone_name=getattr(self.config.framework.dino, "dino_backbone", "dinov2_vits14"),
            image_size=getattr(self.config.framework.dino, "image_size", None),
            load_pretrained=getattr(self.config.framework.dino, "load_pretrained", True)
            and not self.load_plan.skip_dino_base,
        )
        self.dino_pro = nn.Linear(
            in_features=self.dino_encoder.num_channels,
            out_features=self.qwen_vl_interface.model.config.hidden_size
        )
        if self.use_dino_cross_attn:
            self.dino_to_dit_proj = nn.Linear(
                in_features=self.dino_encoder.num_channels,
                out_features=self.action_model.net.token_size,
            )

        self.future_action_window_size = config.framework.action_model.future_action_window_size
        self.past_action_window_size = config.framework.action_model.past_action_window_size
        self._validate_contact_anchor_bridge_variant()

    def _build_action_condition(self, qwenvl_hidden_states, dino_features, batch_size):
        dino_tokens = dino_features.reshape(batch_size, -1, dino_features.shape[-1])
        start_layer = self.config.framework.layer_qformer.qformer_start_layer
        end_layer = self.config.framework.layer_qformer.qformer_end_layer
        condition_features = qwenvl_hidden_states[start_layer:end_layer]

        if self.use_dino_cross_attn:
            action_condition = self.layer_qformer(list(condition_features))
            dino_context = self.dino_to_dit_proj(dino_tokens)
            return action_condition, dino_context

        dino_encoded_features = self.dino_pro(dino_tokens)
        cat_conditions = []
        for layer_features in condition_features:
            layer_features = torch.cat([layer_features, dino_encoded_features], dim=1)
            cat_conditions.append(layer_features)
        action_condition = self.layer_qformer(cat_conditions)
        return action_condition, None

    def _build_state_tensor(self, examples: List[dict], device, dtype) -> torch.Tensor:
        missing = [idx for idx, example in enumerate(examples) if "state" not in example]
        if missing:
            raise KeyError(f"Contact Anchor Bridge requires sample['state']; missing indices: {missing}")
        states = torch.as_tensor(
            np.asarray([example["state"] for example in examples]),
            device=device,
            dtype=dtype,
        )
        return states

    def _build_anchor_targets(self, examples: List[dict], device) -> dict[str, torch.Tensor]:
        missing = [idx for idx, example in enumerate(examples) if "anchor_targets" not in example]
        if missing:
            raise KeyError(f"Contact Anchor Bridge requires sample['anchor_targets']; missing indices: {missing}")
        target_keys = [
            "phase",
            "distance_to_event",
            "approach_direction",
            "waypoint_delta",
            "phase_valid_mask",
            "distance_valid_mask",
            "approach_valid_mask",
            "waypoint_valid_mask",
        ]
        targets = {}
        for key in target_keys:
            values = [example["anchor_targets"][key] for example in examples]
            tensor = torch.as_tensor(np.asarray(values), device=device)
            targets[key] = tensor
        return targets

    def _get_anchor_loss_weight(self) -> float:
        framework_cfg = getattr(self.config, "framework", None)
        bridge_cfg = getattr(framework_cfg, "contact_anchor_bridge", None)
        weight = float(getattr(bridge_cfg, "anchor_loss_weight", 1.0)) if bridge_cfg is not None else 1.0
        if weight < 0.0:
            raise ValueError(f"contact_anchor_bridge.anchor_loss_weight must be >= 0, got {weight}")
        return weight

    def _combine_action_and_anchor_losses(
        self,
        action_loss: torch.Tensor,
        anchor_loss_dict: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if not anchor_loss_dict:
            return action_loss, anchor_loss_dict
        anchor_loss_weight = self._get_anchor_loss_weight()
        weighted_anchor_loss = anchor_loss_dict["anchor_loss"].to(dtype=action_loss.dtype) * anchor_loss_weight
        weighted_anchor_loss = weighted_anchor_loss.to(device=action_loss.device)
        metric_dict = dict(anchor_loss_dict)
        metric_dict["anchor_weighted_loss"] = weighted_anchor_loss.detach()
        metric_dict["anchor_loss_weight"] = torch.as_tensor(
            anchor_loss_weight,
            device=action_loss.device,
            dtype=action_loss.dtype,
        )
        return action_loss + weighted_anchor_loss, metric_dict

    def _validate_contact_anchor_bridge_variant(self) -> None:
        if self.contact_anchor_bridge is None:
            return
        variant = self.contact_anchor_bridge.injection_variant
        if variant == "replace":
            num_anchor_queries = self.contact_anchor_bridge.num_anchor_queries
            num_cond_tokens = getattr(self.action_model.net, "num_cond_tokens", None)
            if num_cond_tokens is None:
                raise ValueError("replace Anchor Bridge requires action_model.net.num_cond_tokens")
            if num_anchor_queries != num_cond_tokens:
                raise ValueError(
                    "replace Anchor Bridge requires "
                    f"num_anchor_queries={num_anchor_queries} to match num_cond_tokens={num_cond_tokens}"
                )
            return
        if variant == "adaln":
            if not getattr(self.action_model.net, "use_anchor_adaln", False):
                raise ValueError("contact_anchor_bridge.injection_variant='adaln' requires use_anchor_adaln=True")
            return
        if variant == "cross_attn":
            if not getattr(self.action_model.net, "use_anchor_cross_attn", False):
                raise ValueError(
                    "contact_anchor_bridge.injection_variant='cross_attn' requires use_anchor_cross_attn=True"
                )
            return
        raise ValueError(f"Unsupported contact_anchor_bridge.injection_variant={variant!r}")

    def _route_contact_anchor_tokens(
        self,
        action_condition: torch.Tensor,
        anchor_tokens: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        variant = self.contact_anchor_bridge.injection_variant
        if variant == "replace":
            return anchor_tokens, {}
        if variant == "adaln":
            return action_condition, {"anchor_adaln_context": anchor_tokens.mean(dim=1)}
        if variant == "cross_attn":
            return action_condition, {"anchor_cross_attn_context": anchor_tokens}
        raise ValueError(f"Unsupported contact_anchor_bridge.injection_variant={variant!r}")

    def _apply_contact_anchor_bridge(
        self,
        action_condition: torch.Tensor,
        examples: List[dict],
        dino_context: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        if self.contact_anchor_bridge is None:
            return action_condition, {}, {}
        self._validate_contact_anchor_bridge_variant()
        states = self._build_state_tensor(examples, device=action_condition.device, dtype=action_condition.dtype)
        anchor_tokens, anchor_predictions = self.contact_anchor_bridge(
            action_condition,
            states,
            dino_context=dino_context,
        )
        anchor_targets = self._build_anchor_targets(examples, device=action_condition.device)
        anchor_losses = self.contact_anchor_bridge.loss(anchor_predictions, anchor_targets)
        routed_condition, action_kwargs = self._route_contact_anchor_tokens(action_condition, anchor_tokens)
        return routed_condition, action_kwargs, anchor_losses

    def _apply_contact_anchor_bridge_for_inference(
        self,
        action_condition: torch.Tensor,
        states,
        dino_context: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if self.contact_anchor_bridge is None:
            return action_condition, {}
        self._validate_contact_anchor_bridge_variant()
        if states is None:
            raise KeyError("Contact Anchor Bridge inference requires `batch_states` or `states`.")
        state_tensor = torch.as_tensor(np.asarray(states), device=action_condition.device, dtype=action_condition.dtype)
        anchor_tokens, _ = self.contact_anchor_bridge(
            action_condition,
            state_tensor,
            dino_context=dino_context,
        )
        return self._route_contact_anchor_tokens(action_condition, anchor_tokens)

    def forward(
        self,
        examples: List[dict] = None,
        **kwargs,
    ) -> Tuple:
        """
        Forward pass for training (diffusion objective).

        Flow:
          1. Build QwenVL inputs (images + instruction tokens)
          2. Extract hidden states from configured layer range
          3. Encode images with DINO, flatten multi-view tokens and project
          4. Concatenate per-layer language tokens with visual tokens
          5. Fuse via layer-wise QFormer -> action condition embeddings
          6. Prepare repeated future action windows (for diffusion efficiency)
          7. Predict noise and compute diffusion loss

        Args:
            examples: List[dict], each dict requires:
                - image: List[PIL.Image] (multi-view)
                - lang: str instruction
                - action: np.ndarray or list shaped [T, action_dim]
            **kwargs: Reserved.

        Returns:
            dict:
                action_loss (torch.Tensor): Scalar diffusion noise prediction loss.
        """
        batch_images = [example["image"] for example in examples]  #  [B，[PLT]]
        instructions = [example["lang"] for example in examples]  # [B, str]
        actions = [example["action"] for example in examples]  # label [B， len, 7]

        # Step 1: QWenVL input format
        qwen_inputs = self.qwen_vl_interface.build_qwenvl_inputs(images=batch_images, instructions=instructions)
        qwenvl_outputs = self.qwen_vl_interface(
            **qwen_inputs,
            output_attentions=False,
            output_hidden_states=True,
            return_dict=True,
        )

        # Step 2: DINO Forward
        image_tensors = self.dino_encoder.prepare_dino_input(batch_images)  #
        B = len(batch_images)
        dino_features = self.dino_encoder(image_tensors)  # DINO output is [B*num_view, token, dim]
        action_condition, dino_context = self._build_action_condition(
            qwenvl_outputs.hidden_states,
            dino_features,
            batch_size=B,
        )
        action_condition, anchor_action_kwargs, anchor_loss_dict = self._apply_contact_anchor_bridge(
            action_condition,
            examples,
            dino_context=dino_context,
        )

        # Step 4: Action Expert Forward and Loss
        # here is a tips to accelerate training speed, by repeating each sample for several times @ref to CogACT
        actions = torch.tensor(np.array(actions), device=action_condition.device, dtype=action_condition.dtype)  # [B, chunk, 7]
        actions_future = actions[:, -(self.future_action_window_size + 1) :, :]

        # tips: Repeat 'actions' 'repeated_diffusion_steps' times, resulting in [repeated_diffusion_steps*B, T, D]
        repeated_diffusion_steps = (
            self.config.trainer.get("repeated_diffusion_steps", 4) if self.config and self.config.trainer else 4
        )
        actions_repeated = actions_future.repeat(repeated_diffusion_steps, 1, 1)
        action_condition = action_condition.repeat(
            repeated_diffusion_steps, 1, 1
        )  # [repeated_diffusion_steps*B, T, D_action]
        if dino_context is not None:
            dino_context = dino_context.repeat(repeated_diffusion_steps, 1, 1)
        anchor_action_kwargs = {
            key: value.repeat(repeated_diffusion_steps, *([1] * (value.ndim - 1)))
            for key, value in anchor_action_kwargs.items()
        }

        # DiT noise add and predict
        noise_pred, noise, timestep = self.action_model(
            actions_repeated,
            action_condition,
            dino_context=dino_context,
            **anchor_action_kwargs,
        )

        # perdition loss
        if get_diffusion_loss_dtype(self.config) == "fp32":
            device_type = "cuda" if noise_pred.is_cuda else "cpu"
            with torch.autocast(device_type, enabled=False):
                action_loss = self.action_model.loss(noise_pred.float(), noise.float())
        else:
            action_loss = self.action_model.loss(noise_pred, noise)

        action_dit_loss = action_loss
        action_loss, anchor_loss_dict = self._combine_action_and_anchor_losses(action_loss, anchor_loss_dict)

        output = {"action_loss": action_loss, "action_dit_loss": action_dit_loss.detach()}
        output.update(anchor_loss_dict)
        return output

    @torch.inference_mode()
    def predict_action(
        self,
        batch_images: List[List[Image.Image]],  # B * List of PIL Image as [view1, view2]
        instructions: List[str],
        cfg_scale: float = 1.5,
        use_ddim: bool = True,
        num_ddim_steps: int = 5,
        resize_image = [224, 224],
        **kwargs: str,
    ) -> np.ndarray:
        """
        Inference: generate future normalized action sequence via diffusion sampling.

        Steps:
          1. Resize images to training resolution (if specified)
          2. Encode with QwenVL (hidden states retained)
          3. Extract DINO tokens and project to vlm hidden size
          4. Build multi-layer fused QwenVL and DINO features via QFormer
          5. Run diffusion sampling (DDIM optional, CFG optional)
          6. Return normalized action trajectory

        Args:
            batch_images: List of samples; each sample is List[PIL.Image] (multi-view).
            instructions: List[str] natural language task instructions.
            cfg_scale: >1 enables classifier-free guidance (scales conditional vs unconditional).
            use_ddim: Whether to use DDIM deterministic sampling.
            num_ddim_steps: Number of DDIM steps if enabled.
            **kwargs: Reserved.

        Returns:
            dict:
                normalized_actions (np.ndarray): Shape [B, T, action_dim], diffusion-sampled normalized actions.
        """
        # align obs and lang # is policy's duty to make sure the image size?
        train_obs_image_size = getattr(self.config.datasets.vla_data, "image_size", None)
        if train_obs_image_size:
            batch_images = resize_images(batch_images, target_size=train_obs_image_size)
        instructions = [instruction.lower() for instruction in instructions]

        inferface_inputs = self.qwen_vl_interface.build_qwenvl_inputs(images=batch_images, instructions=instructions)
        qwen_inputs = inferface_inputs

        mixed_precision = get_mixed_precision(self.config)
        device_type = "cuda" if next(self.parameters()).is_cuda else "cpu"
        with autocast_context(mixed_precision, device_type=device_type):
            qwenvl_outputs = self.qwen_vl_interface(
                **qwen_inputs,
                output_hidden_states=True,
                return_dict=True,
            )

            B = len(batch_images) # dino don't have smart resize in processing
            image_tensors = self.dino_encoder.prepare_dino_input(batch_images)
            dino_features = self.dino_encoder(image_tensors)

        with autocast_context(mixed_precision, device_type=device_type):

            action_condition_feature, dino_context = self._build_action_condition(
                qwenvl_outputs.hidden_states,
                dino_features,
                batch_size=B,
            )
            states = kwargs.get("batch_states", kwargs.get("states", None))
            action_condition_feature, anchor_action_kwargs = self._apply_contact_anchor_bridge_for_inference(
                action_condition_feature,
                states=states,
                dino_context=dino_context,
            )

            using_cfg = cfg_scale > 1.0

            model_dtype = next(self.action_model.net.parameters()).dtype
            B = action_condition_feature.shape[0]

            # Sample random noise
            noise = torch.randn(
                B,
                self.future_action_window_size + 1,
                self.action_model.in_channels,
                device=action_condition_feature.device,
            ).to(
                model_dtype
            )  # [B, T, D]

            # Setup classifier-free guidance:
            if using_cfg:
                model_kwargs = dict(
                    z=action_condition_feature,
                    dino_context=dino_context,
                    cfg_scale=cfg_scale,
                    **anchor_action_kwargs,
                )
                sample_fn = self.action_model.net.forward_with_cfg
            else:
                model_kwargs = dict(
                    z=action_condition_feature,
                    dino_context=dino_context,
                    **anchor_action_kwargs,
                )
                sample_fn = self.action_model.net.forward

            # DDIM Sampling
            if use_ddim and num_ddim_steps is not None:
                if self.action_model.ddim_diffusion is None:
                    self.action_model.create_ddim(ddim_step=num_ddim_steps)
                samples = self.action_model.ddim_diffusion.ddim_sample_loop(
                    sample_fn,
                    noise.shape,
                    noise,
                    clip_denoised=False,
                    model_kwargs=model_kwargs,
                    progress=False,
                    device=action_condition_feature.device,
                    eta=0.0,
                )

            normalized_actions = samples.cpu().numpy()
            
            raw_actions = None
     
        return {"normalized_actions": normalized_actions}  # [B, T, action_dim]


    @torch.inference_mode()
    def chat_with_M1(
        self,
        image: Image.Image,
        text: str,
        max_new_tokens: int = 128,
        device: Optional[str] = "cuda",
    ) -> List[str]:
        processor = getattr(self.qwen_vl_interface, "processor", None)
        model = getattr(self.qwen_vl_interface, "model", None)
        # if processor is None or model is None:
        #     raise RuntimeError("qwen_vl_interface 缺少 processor 或 model。")

        messages0 = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "image": image,
                    },
                    {"type": "text", "text": text},
                ],
            }
        ]

        messages = [messages0]
        # text info
        texts = [processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=True) for msg in messages]
        # visual info
        image_inputs, video_inputs = process_vision_info(messages)

        # tokenizer
        inputs = processor(
            text=texts,
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        ).to(device)

        model.eval()
        generated_ids = model.generate(**inputs, max_new_tokens=max_new_tokens)
        generated_ids_trimmed = [out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)]
        outputs = processor.batch_decode(
            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        return outputs


def build_model_framework(config: dict = {}, **kwargs) -> InternVLA_M1:
    """
    Factory helper to build InternVLA_M1 with provided config.

    Args:
        config: Dict or OmegaConf containing framework/component settings.

    Returns:
        InternVLA_M1: Initialized model instance.
    """
    model = InternVLA_M1(config=config, **kwargs)
    return model


if __name__ == "__main__":
    from omegaconf import OmegaConf

    # model parameters
    import debugpy

    if os.environ.get("DEBUG", None):
        debugpy.listen(("0.0.0.0", 10092))
        print("🔍 Rank 0 waiting for debugger attach on port 10092...")
        debugpy.wait_for_client()

    config_yaml = "InternVLA/config/training/internvla_cotrain_oxe.yaml"
    cfg = OmegaConf.load(config_yaml)

    # try get model
    model = build_model_framework(cfg)
    print(model)

 
    # try forward model
    # can be fake sample， but here get from dataloader for simpler
    from InternVLA.dataloader.lerobot_datasets import get_vla_dataset, collate_fn

    vla_dataset_cfg = cfg.datasets.vla_data
    dataset = get_vla_dataset(data_cfg=vla_dataset_cfg)

    from torch.utils.data import DataLoader

    train_dataloader = DataLoader(
        dataset,
        batch_size=2,
        num_workers=1,  # For Debug
        collate_fn=collate_fn,
    )

    for batch in tqdm(train_dataloader, desc="Processing Batches"):
        batch
        break

    # try get model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model(batch)
