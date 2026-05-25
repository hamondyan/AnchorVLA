# Modified from facebookresearch's DiT repos
# DiT: https://github.com/facebookresearch/DiT/blob/main/models.py

# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# --------------------------------------------------------
# References:
# GLIDE: https://github.com/openai/glide-text2im
# MAE: https://github.com/facebookresearch/mae/blob/main/models_mae.py
# --------------------------------------------------------

import torch
import torch.nn as nn
import math
from timm.models.vision_transformer import Attention, Mlp


def modulate(x, shift, scale):
    return x * (1 + scale) + shift


VALID_CONDITION_INJECTIONS = {"prefix", "adaln"}
VALID_DINO_CROSS_ATTN_TARGETS = {"action_tokens", "all_tokens"}
VALID_ANCHOR_CROSS_ATTN_TARGETS = {"action_tokens", "all_tokens"}
VALID_CFG_NULL_DINO = {"learnable_token"}


class AdaLNCondition(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.proj = nn.Linear(hidden_size, hidden_size)

    def forward(self, z):
        return self.proj(z.mean(dim=1))


#################################################################################
#               Embedding Layers for Timesteps and conditions                 #
#################################################################################


class TimestepEmbedder(nn.Module):
    """
    Embeds scalar timesteps into vector representations.
    """

    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        """
        Create sinusoidal timestep embeddings.
        :param t: a 1-D Tensor of N indices, one per batch element.
                          These may be fractional.
        :param dim: the dimension of the output.
        :param max_period: controls the minimum frequency of the embeddings.
        :return: an (N, D) Tensor of positional embeddings.
        """
        # https://github.com/openai/glide-text2im/blob/main/glide_text2im/nn.py
        half = dim // 2
        freqs = torch.exp(-math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half).to(
            device=t.device
        )
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t):
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size).to(next(self.mlp.parameters()).dtype)
        t_emb = self.mlp(t_freq)
        return t_emb


class LabelEmbedder(nn.Module):
    """
    Embeds conditions into vector representations. Also handles label dropout for classifier-free guidance.
    """

    def __init__(self, in_size, hidden_size, dropout_prob=0.1, conditions_shape=(1, 1, 4096)):
        super().__init__()
        self.linear = nn.Linear(in_size, hidden_size)
        self.dropout_prob = dropout_prob
        if dropout_prob > 0:
            self.uncondition = nn.Parameter(torch.empty(conditions_shape[1:]))

    def token_drop(self, conditions, force_drop_ids=None):
        """
        Drops conditions to enable classifier-free guidance.
        """
        if force_drop_ids is None:
            drop_ids = torch.rand(conditions.shape[0], device=conditions.device) < self.dropout_prob
        else:
            drop_ids = force_drop_ids == 1
        conditions = torch.where(
            drop_ids.unsqueeze(1).unsqueeze(1).expand(conditions.shape[0], *self.uncondition.shape),
            self.uncondition,
            conditions,
        )
        return conditions

    def forward(self, conditions, train, force_drop_ids=None):
        use_dropout = self.dropout_prob > 0
        if (train and use_dropout) or (force_drop_ids is not None):
            conditions = self.token_drop(conditions, force_drop_ids)
        embeddings = self.linear(conditions)
        return embeddings


#################################################################################
#                      Embedding Layers for Actions and                         #
#################################################################################
class ActionEmbedder(nn.Module):
    def __init__(self, action_size, hidden_size):
        super().__init__()
        self.linear = nn.Linear(action_size, hidden_size)

    def forward(self, x):
        x = self.linear(x)
        return x


# Action_History is not used now
class HistoryEmbedder(nn.Module):
    def __init__(self, action_size, hidden_size):
        super().__init__()
        self.linear = nn.Linear(action_size, hidden_size)

    def forward(self, x):
        x = self.linear(x)
        return x


#################################################################################
#                                 Core DiT Model                                #
#################################################################################


class DiTBlock(nn.Module):
    """
    DiT block with self-attention, optional DINO cross-attention, and MLP.
    """

    def __init__(
        self,
        hidden_size,
        num_heads,
        mlp_ratio=4.0,
        use_dino_cross_attn=False,
        dino_cross_attn_target="action_tokens",
        use_adaln=False,
        use_anchor_adaln=False,
        use_anchor_cross_attn=False,
        anchor_cross_attn_target="action_tokens",
        **block_kwargs,
    ):
        super().__init__()
        self.use_adaln = use_adaln
        self.use_anchor_adaln = use_anchor_adaln
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.attn = Attention(hidden_size, num_heads=num_heads, qkv_bias=True, **block_kwargs)
        self.dino_cross_attn = (
            DinoCrossAttention(hidden_size, num_heads=num_heads, target=dino_cross_attn_target, **block_kwargs)
            if use_dino_cross_attn
            else None
        )
        self.anchor_cross_attn = (
            DinoCrossAttention(
                hidden_size,
                num_heads=num_heads,
                target=anchor_cross_attn_target,
                context_name="anchor_cross_attn_context",
                **block_kwargs,
            )
            if use_anchor_cross_attn
            else None
        )
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        approx_gelu = lambda: nn.GELU(approximate="tanh")
        self.mlp = Mlp(in_features=hidden_size, hidden_features=mlp_hidden_dim, act_layer=approx_gelu, drop=0)
        if use_adaln:
            self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(hidden_size, 9 * hidden_size, bias=True))
        if use_anchor_adaln:
            if use_adaln:
                raise ValueError("use_anchor_adaln requires condition_injection='prefix'")
            self.anchor_adaLN_modulation = nn.Sequential(
                nn.SiLU(),
                nn.Linear(hidden_size, 6 * hidden_size, bias=True),
            )

    def forward(
        self,
        x,
        dino_context=None,
        prefix_token_count=0,
        adaln_condition=None,
        anchor_adaln_condition=None,
        anchor_cross_attn_context=None,
    ):
        if self.use_adaln:
            if adaln_condition is None:
                raise ValueError("adaln_condition is required when condition_injection='adaln'")
            (
                shift_msa,
                scale_msa,
                gate_msa,
                shift_cross,
                scale_cross,
                gate_cross,
                shift_mlp,
                scale_mlp,
                gate_mlp,
            ) = self.adaLN_modulation(adaln_condition).chunk(9, dim=1)
            x = x + gate_msa.unsqueeze(1) * self.attn(
                modulate(self.norm1(x), shift_msa.unsqueeze(1), scale_msa.unsqueeze(1))
            )
            if self.dino_cross_attn is not None:
                x = self.dino_cross_attn(
                    x,
                    dino_context=dino_context,
                    prefix_token_count=prefix_token_count,
                    shift=shift_cross,
                    scale=scale_cross,
                    gate=gate_cross,
                )
            x = x + gate_mlp.unsqueeze(1) * self.mlp(
                modulate(self.norm2(x), shift_mlp.unsqueeze(1), scale_mlp.unsqueeze(1))
            )
            return x

        if self.use_anchor_adaln:
            if anchor_adaln_condition is None:
                raise ValueError("anchor_adaln_context is required when anchor AdaLN is enabled")
            (
                shift_msa,
                scale_msa,
                gate_msa,
                shift_mlp,
                scale_mlp,
                gate_mlp,
            ) = self.anchor_adaLN_modulation(anchor_adaln_condition).chunk(6, dim=1)
            x = x + gate_msa.unsqueeze(1) * self.attn(
                modulate(self.norm1(x), shift_msa.unsqueeze(1), scale_msa.unsqueeze(1))
            )
        else:
            x = x + self.attn(self.norm1(x))
        if self.dino_cross_attn is not None:
            x = self.dino_cross_attn(x, dino_context=dino_context, prefix_token_count=prefix_token_count)
        if self.anchor_cross_attn is not None:
            x = self.anchor_cross_attn(
                x,
                dino_context=anchor_cross_attn_context,
                prefix_token_count=prefix_token_count,
            )
        if self.use_anchor_adaln:
            x = x + gate_mlp.unsqueeze(1) * self.mlp(
                modulate(self.norm2(x), shift_mlp.unsqueeze(1), scale_mlp.unsqueeze(1))
            )
        else:
            x = x + self.mlp(self.norm2(x))
        return x


class FinalLayer(nn.Module):
    """
    The final layer of DiT.
    """

    def __init__(self, hidden_size, out_channels):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_size, out_channels, bias=True)

    def forward(self, x):
        x = self.norm_final(x)
        x = self.linear(x)
        return x


class DiT(nn.Module):
    """
    Diffusion model with a Transformer backbone.
    """

    def __init__(
        self,
        in_channels=7,
        hidden_size=1152,
        depth=28,
        num_heads=16,
        mlp_ratio=4.0,
        class_dropout_prob=0.1,
        token_size=4096,
        future_action_window_size=1,
        past_action_window_size=0,
        learn_sigma=False,
        n_conditon_token=64,
        condition_injection="prefix",
        use_dino_cross_attn=False,
        dino_cross_attn_interval=1,
        dino_cross_attn_target="action_tokens",
        dino_cross_attn_start_layer=0,
        dino_cross_attn_end_layer=None,
        cfg_null_dino="learnable_token",
        use_anchor_adaln=False,
        use_anchor_cross_attn=False,
        anchor_cross_attn_interval=1,
        anchor_cross_attn_target="action_tokens",
        anchor_cross_attn_start_layer=0,
        anchor_cross_attn_end_layer=None,
    ):
        super().__init__()

        assert past_action_window_size == 0, "Error: action_history is not used now"
        if condition_injection not in VALID_CONDITION_INJECTIONS:
            raise ValueError(
                f"condition_injection must be one of {sorted(VALID_CONDITION_INJECTIONS)}, "
                f"got {condition_injection!r}"
            )
        if dino_cross_attn_target not in VALID_DINO_CROSS_ATTN_TARGETS:
            raise ValueError(
                f"dino_cross_attn_target must be one of {sorted(VALID_DINO_CROSS_ATTN_TARGETS)}, "
                f"got {dino_cross_attn_target!r}"
            )
        if cfg_null_dino not in VALID_CFG_NULL_DINO:
            raise ValueError(f"cfg_null_dino must be one of {sorted(VALID_CFG_NULL_DINO)}, got {cfg_null_dino!r}")
        if dino_cross_attn_interval < 1:
            raise ValueError("dino_cross_attn_interval must be >= 1")
        if use_anchor_adaln and condition_injection != "prefix":
            raise ValueError("use_anchor_adaln requires condition_injection='prefix'")
        if anchor_cross_attn_target not in VALID_ANCHOR_CROSS_ATTN_TARGETS:
            raise ValueError(
                f"anchor_cross_attn_target must be one of {sorted(VALID_ANCHOR_CROSS_ATTN_TARGETS)}, "
                f"got {anchor_cross_attn_target!r}"
            )
        if anchor_cross_attn_interval < 1:
            raise ValueError("anchor_cross_attn_interval must be >= 1")

        self.token_size = token_size
        self.num_cond_tokens = n_conditon_token
        self.learn_sigma = learn_sigma
        self.in_channels = in_channels
        self.out_channels = in_channels * 2 if learn_sigma else in_channels
        self.class_dropout_prob = class_dropout_prob
        self.num_heads = num_heads
        self.past_action_window_size = past_action_window_size
        self.future_action_window_size = future_action_window_size
        self.condition_injection = condition_injection
        self.use_dino_cross_attn = use_dino_cross_attn
        self.dino_cross_attn_interval = dino_cross_attn_interval
        self.dino_cross_attn_target = dino_cross_attn_target
        self.dino_cross_attn_start_layer = dino_cross_attn_start_layer
        self.dino_cross_attn_end_layer = depth if dino_cross_attn_end_layer is None else dino_cross_attn_end_layer
        self.cfg_null_dino = cfg_null_dino
        self.use_anchor_adaln = use_anchor_adaln
        self.use_anchor_cross_attn = use_anchor_cross_attn
        self.anchor_cross_attn_interval = anchor_cross_attn_interval
        self.anchor_cross_attn_target = anchor_cross_attn_target
        self.anchor_cross_attn_start_layer = anchor_cross_attn_start_layer
        self.anchor_cross_attn_end_layer = (
            depth if anchor_cross_attn_end_layer is None else anchor_cross_attn_end_layer
        )
        self.action_token_count = future_action_window_size + past_action_window_size + 1
        self.prefix_token_count = n_conditon_token if condition_injection == "prefix" else 0

        # Action history is not used now.
        self.history_embedder = HistoryEmbedder(action_size=in_channels, hidden_size=token_size)

        self.x_embedder = ActionEmbedder(action_size=in_channels, hidden_size=token_size)
        self.t_embedder = TimestepEmbedder(token_size)
        conditions_shape = (1, n_conditon_token, token_size)

        self.z_embedder = LabelEmbedder(
            in_size=token_size,
            hidden_size=token_size,
            dropout_prob=class_dropout_prob,
            conditions_shape=conditions_shape,
        )
        self.adaln_condition = AdaLNCondition(token_size) if condition_injection == "adaln" else None
        if use_dino_cross_attn:
            self.null_dino_token = nn.Parameter(torch.empty(1, 1, token_size))
        if use_anchor_adaln:
            self.null_anchor_adaln = nn.Parameter(torch.empty(1, token_size))
        if use_anchor_cross_attn:
            self.null_anchor_cross_attn = nn.Parameter(torch.empty(1, 1, token_size))
        scale = token_size**-0.5

        # Learnable positional embeddings
        self.positional_embedding = nn.Parameter(
            scale * torch.randn(self.prefix_token_count + self.action_token_count, token_size)
        )

        self.blocks = nn.ModuleList()
        for layer_idx in range(depth):
            layer_uses_dino = (
                use_dino_cross_attn
                and self.dino_cross_attn_start_layer <= layer_idx < self.dino_cross_attn_end_layer
                and (layer_idx - self.dino_cross_attn_start_layer) % self.dino_cross_attn_interval == 0
            )
            layer_uses_anchor_cross = (
                use_anchor_cross_attn
                and self.anchor_cross_attn_start_layer <= layer_idx < self.anchor_cross_attn_end_layer
                and (layer_idx - self.anchor_cross_attn_start_layer) % self.anchor_cross_attn_interval == 0
            )
            self.blocks.append(
                DiTBlock(
                    token_size,
                    num_heads,
                    mlp_ratio=mlp_ratio,
                    use_dino_cross_attn=layer_uses_dino,
                    dino_cross_attn_target=dino_cross_attn_target,
                    use_adaln=condition_injection == "adaln",
                    use_anchor_adaln=use_anchor_adaln,
                    use_anchor_cross_attn=layer_uses_anchor_cross,
                    anchor_cross_attn_target=anchor_cross_attn_target,
                )
            )
        self.final_layer = FinalLayer(token_size, self.out_channels)
        self.initialize_weights()

    def initialize_weights(self):
        # Initialize transformer layers:
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

        self.apply(_basic_init)

        # # Initialize token_embed like nn.Linear
        nn.init.normal_(self.x_embedder.linear.weight, std=0.02)
        nn.init.constant_(self.x_embedder.linear.bias, 0)

        nn.init.normal_(self.history_embedder.linear.weight, std=0.02)
        nn.init.constant_(self.history_embedder.linear.bias, 0)

        # Initialize label embedding table:
        if self.class_dropout_prob > 0:
            nn.init.normal_(self.z_embedder.uncondition, std=0.02)
        nn.init.normal_(self.z_embedder.linear.weight, std=0.02)
        nn.init.constant_(self.z_embedder.linear.bias, 0)
        if hasattr(self, "null_dino_token"):
            nn.init.normal_(self.null_dino_token, std=0.02)
        if hasattr(self, "null_anchor_adaln"):
            nn.init.normal_(self.null_anchor_adaln, std=0.02)
        if hasattr(self, "null_anchor_cross_attn"):
            nn.init.normal_(self.null_anchor_cross_attn, std=0.02)
        if self.adaln_condition is not None:
            nn.init.normal_(self.adaln_condition.proj.weight, std=0.02)
            nn.init.constant_(self.adaln_condition.proj.bias, 0)
        for block in self.blocks:
            if hasattr(block, "adaLN_modulation"):
                nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
                nn.init.constant_(block.adaLN_modulation[-1].bias, 0)
            if hasattr(block, "anchor_adaLN_modulation"):
                nn.init.constant_(block.anchor_adaLN_modulation[-1].weight, 0)
                nn.init.constant_(block.anchor_adaLN_modulation[-1].bias, 0)

        # Initialize timestep embedding MLP:
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)

        nn.init.constant_(self.final_layer.linear.weight, 0)
        nn.init.constant_(self.final_layer.linear.bias, 0)

    def sample_condition_drop_ids(self, batch_size, device, force_drop_ids=None):
        if force_drop_ids is not None:
            return force_drop_ids.to(device=device, dtype=torch.long)
        if self.training and self.class_dropout_prob > 0:
            return (torch.rand(batch_size, device=device) < self.class_dropout_prob).long()
        return None

    def apply_condition_dropout(
        self,
        z,
        dino_context=None,
        anchor_adaln_context=None,
        anchor_cross_attn_context=None,
        force_drop_ids=None,
    ):
        drop_ids = self.sample_condition_drop_ids(z.shape[0], z.device, force_drop_ids=force_drop_ids)
        if drop_ids is None:
            if self.use_dino_cross_attn and dino_context is None:
                raise ValueError("dino_context is required when DINO cross-attention is enabled")
            if self.use_anchor_adaln and anchor_adaln_context is None:
                raise ValueError("anchor_adaln_context is required when anchor AdaLN is enabled")
            if self.use_anchor_cross_attn and anchor_cross_attn_context is None:
                raise ValueError("anchor_cross_attn_context is required when anchor cross-attention is enabled")
            return z, dino_context, anchor_adaln_context, anchor_cross_attn_context

        if not hasattr(self.z_embedder, "uncondition"):
            raise ValueError("class_dropout_prob must be > 0 when condition dropout or CFG is used")

        dropped_z = self.z_embedder.token_drop(z, force_drop_ids=drop_ids)
        drop_mask = drop_ids.to(dtype=torch.bool).view(-1, 1, 1)
        dropped_dino = dino_context
        if self.use_dino_cross_attn:
            if dino_context is None:
                raise ValueError("dino_context is required when DINO cross-attention is enabled")
            if not hasattr(self, "null_dino_token"):
                raise ValueError("null DINO token is required for strict CFG")
            null_dino = self.null_dino_token.expand(z.shape[0], dino_context.shape[1], -1).to(
                dtype=dino_context.dtype,
                device=dino_context.device,
            )
            dropped_dino = torch.where(drop_mask, null_dino, dino_context)

        dropped_anchor_adaln = anchor_adaln_context
        if self.use_anchor_adaln:
            if anchor_adaln_context is None:
                raise ValueError("anchor_adaln_context is required when anchor AdaLN is enabled")
            null_anchor_adaln = self.null_anchor_adaln.expand(z.shape[0], -1).to(
                dtype=anchor_adaln_context.dtype,
                device=anchor_adaln_context.device,
            )
            dropped_anchor_adaln = torch.where(
                drop_ids.view(-1, 1).bool(),
                null_anchor_adaln,
                anchor_adaln_context,
            )

        dropped_anchor_cross = anchor_cross_attn_context
        if self.use_anchor_cross_attn:
            if anchor_cross_attn_context is None:
                raise ValueError("anchor_cross_attn_context is required when anchor cross-attention is enabled")
            null_anchor_cross = self.null_anchor_cross_attn.expand(
                z.shape[0], anchor_cross_attn_context.shape[1], -1
            ).to(dtype=anchor_cross_attn_context.dtype, device=anchor_cross_attn_context.device)
            dropped_anchor_cross = torch.where(drop_mask, null_anchor_cross, anchor_cross_attn_context)

        return dropped_z, dropped_dino, dropped_anchor_adaln, dropped_anchor_cross

    def build_cfg_conditions(self, z, dino_context=None, anchor_adaln_context=None, anchor_cross_attn_context=None):
        if not hasattr(self.z_embedder, "uncondition"):
            raise ValueError("class_dropout_prob must be > 0 for classifier-free guidance")
        cond_z = z
        uncond_z = self.z_embedder.uncondition.unsqueeze(0).expand(z.shape[0], -1, -1).to(
            dtype=z.dtype,
            device=z.device,
        )
        combined_z = torch.cat([cond_z, uncond_z], dim=0)

        combined_dino = None
        if self.use_dino_cross_attn:
            if dino_context is None:
                raise ValueError("dino_context is required when DINO cross-attention is enabled")
            if not hasattr(self, "null_dino_token"):
                raise ValueError("null DINO token is required for strict CFG")
            null_dino = self.null_dino_token.expand(z.shape[0], dino_context.shape[1], -1).to(
                dtype=dino_context.dtype,
                device=dino_context.device,
            )
            combined_dino = torch.cat([dino_context, null_dino], dim=0)

        combined_anchor_adaln = None
        if self.use_anchor_adaln:
            if anchor_adaln_context is None:
                raise ValueError("anchor_adaln_context is required when anchor AdaLN is enabled")
            null_anchor_adaln = self.null_anchor_adaln.expand(z.shape[0], -1).to(
                dtype=anchor_adaln_context.dtype,
                device=anchor_adaln_context.device,
            )
            combined_anchor_adaln = torch.cat([anchor_adaln_context, null_anchor_adaln], dim=0)

        combined_anchor_cross = None
        if self.use_anchor_cross_attn:
            if anchor_cross_attn_context is None:
                raise ValueError("anchor_cross_attn_context is required when anchor cross-attention is enabled")
            null_anchor_cross = self.null_anchor_cross_attn.expand(
                z.shape[0], anchor_cross_attn_context.shape[1], -1
            ).to(dtype=anchor_cross_attn_context.dtype, device=anchor_cross_attn_context.device)
            combined_anchor_cross = torch.cat([anchor_cross_attn_context, null_anchor_cross], dim=0)

        return combined_z, combined_dino, combined_anchor_adaln, combined_anchor_cross

    def forward(
        self,
        x,
        t,
        z,
        dino_context=None,
        anchor_adaln_context=None,
        anchor_cross_attn_context=None,
        force_drop_ids=None,
    ):
        """
        Forward pass of DiT.
        history: (B, H, D) tensor of action history # not used now
        x: (B, T, D) tensor of predicting action inputs
        t: (B,) tensor of diffusion timesteps
        z: [B, num_cond_tokens, D] -- condition token
        """
        x = self.x_embedder(x)  # (N, T, D)
        t = self.t_embedder(t)  # (N, D)
        z, dino_context, anchor_adaln_context, anchor_cross_attn_context = self.apply_condition_dropout(
            z,
            dino_context=dino_context,
            anchor_adaln_context=anchor_adaln_context,
            anchor_cross_attn_context=anchor_cross_attn_context,
            force_drop_ids=force_drop_ids,
        )

        if self.condition_injection == "prefix":
            z = self.z_embedder.linear(z)  # [N, num_cond_tokens, D]
            c = t.unsqueeze(1) + z  # (N, num_cond_tokens, D)
            x = torch.cat((c, x), dim=1)  # (N, T+num_cond_tokens, D)
            adaln_condition = None
        elif self.condition_injection == "adaln":
            adaln_condition = t + self.adaln_condition(z)
        else:
            raise ValueError(f"unsupported condition_injection={self.condition_injection!r}")

        x = x + self.positional_embedding  # (N, T+64, D)
        for block in self.blocks:
            x = block(
                x,
                dino_context=dino_context,
                prefix_token_count=self.prefix_token_count,
                adaln_condition=adaln_condition,
                anchor_adaln_condition=anchor_adaln_context,
                anchor_cross_attn_context=anchor_cross_attn_context,
            )  # (N, T+64, D)
        x = self.final_layer(x)  # (N, T+64, out_channels)
        return x[:, self.prefix_token_count :, :]  # (N, T, C)

    def forward_with_cfg(
        self,
        x,
        t,
        z,
        cfg_scale,
        dino_context=None,
        anchor_adaln_context=None,
        anchor_cross_attn_context=None,
    ):
        """
        Forward pass of Diffusion, but also batches the unconditional forward pass for classifier-free guidance.
        """

        # https://github.com/openai/glide-text2im/blob/main/notebooks/text2im.ipynb
        combined_x = torch.cat([x, x], dim=0).to(next(self.x_embedder.parameters()).dtype)
        combined_t = torch.cat([t, t], dim=0)
        combined_z, combined_dino, combined_anchor_adaln, combined_anchor_cross = self.build_cfg_conditions(
            z,
            dino_context=dino_context,
            anchor_adaln_context=anchor_adaln_context,
            anchor_cross_attn_context=anchor_cross_attn_context,
        )
        force_keep = torch.zeros(combined_z.shape[0], device=combined_z.device, dtype=torch.long)
        model_out = self.forward(
            combined_x,
            combined_t,
            combined_z,
            dino_context=combined_dino,
            anchor_adaln_context=combined_anchor_adaln,
            anchor_cross_attn_context=combined_anchor_cross,
            force_drop_ids=force_keep,
        )
        eps, rest = model_out[:, :, : self.in_channels], model_out[:, :, self.in_channels :]
        cond_eps, uncond_eps = torch.split(eps, len(eps) // 2, dim=0)
        guided_eps = uncond_eps + cfg_scale * (cond_eps - uncond_eps)
        if rest.shape[-1] == 0:
            return guided_eps
        cond_rest, _ = torch.split(rest, len(rest) // 2, dim=0)
        return torch.cat([guided_eps, cond_rest], dim=2)


# Cross-Attention DiT Implementation


class CrossAttention(nn.Module):
    """
    Cross-attention module that supports both self-attention and cross-attention.
    """

    def __init__(self, hidden_size, num_heads, qkv_bias=True, attn_drop=0.0, proj_drop=0.0):
        super().__init__()
        assert hidden_size % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.scale = self.head_dim**-0.5

        self.q = nn.Linear(hidden_size, hidden_size, bias=qkv_bias)
        self.kv = nn.Linear(hidden_size, hidden_size * 2, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(hidden_size, hidden_size)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x, context=None):
        """
        Args:
            x: query tensor [B, N, C]
            context: key/value tensor [B, M, C]. If None, performs self-attention
        """
        B, N, C = x.shape

        # Query from x
        q = self.q(x).reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

        # Key and Value from context (or x if self-attention)
        if context is None:
            context = x
        M = context.shape[1]
        kv = self.kv(context).reshape(B, M, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        k, v = kv.unbind(0)

        # Attention computation
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class DinoCrossAttention(nn.Module):
    def __init__(self, hidden_size, num_heads, target="action_tokens", context_name="dino_context", **block_kwargs):
        super().__init__()
        if target not in VALID_DINO_CROSS_ATTN_TARGETS:
            raise ValueError(
                f"dino_cross_attn_target must be one of {sorted(VALID_DINO_CROSS_ATTN_TARGETS)}, got {target!r}"
            )
        self.target = target
        self.context_name = context_name
        self.norm = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.attention = CrossAttention(hidden_size, num_heads=num_heads, **block_kwargs)

    def forward(
        self,
        x,
        dino_context,
        prefix_token_count,
        shift=None,
        scale=None,
        gate=None,
    ):
        if dino_context is None:
            raise ValueError(f"{self.context_name} is required when cross-attention is enabled")

        target_start = 0 if self.target == "all_tokens" else prefix_token_count
        if target_start < 0 or target_start > x.shape[1]:
            raise ValueError(f"prefix_token_count={prefix_token_count} is invalid for sequence length {x.shape[1]}")

        prefix = x[:, :target_start]
        target = x[:, target_start:]
        target_norm = self.norm(target)
        if shift is not None and scale is not None:
            target_norm = modulate(target_norm, shift.unsqueeze(1), scale.unsqueeze(1))

        update = self.attention(target_norm, context=dino_context)
        if gate is not None:
            update = gate.unsqueeze(1) * update
        target = target + update
        return torch.cat([prefix, target], dim=1) if target_start > 0 else target


class DiTBlockCrossAttn(nn.Module):
    """
    A DiT block with only cross-attention + MLP.
    """

    def __init__(self, hidden_size, num_heads, mlp_ratio=4.0, **block_kwargs):
        super().__init__()

        # Cross-attention components
        self.norm_attn = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.cross_attn = CrossAttention(hidden_size, num_heads=num_heads, **block_kwargs)

        # MLP components
        self.norm_mlp = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        approx_gelu = lambda: nn.GELU(approximate="tanh")
        self.mlp = Mlp(in_features=hidden_size, hidden_features=mlp_hidden_dim, act_layer=approx_gelu, drop=0)

    def forward(self, x, encoder_features=None):
        """
        Args:
            x: input tensor [B, N, C] (action-related tokens)
            encoder_features: encoder features [B, M, C] (e.g., vision-language features)
        """
        # Cross-attention (if encoder features provided) or self-attention (if None)
        if encoder_features is not None:
            # Cross-attention: Query from x, Key/Value from encoder_features
            x = x + self.cross_attn(self.norm_attn(x), context=encoder_features)
        else:
            # Self-attention: Query, Key, Value all from x (for backward compatibility)
            x = x + self.cross_attn(self.norm_attn(x), context=None)

        # MLP
        x = x + self.mlp(self.norm_mlp(x))
        return x


class DiTBlockSelfAttn(nn.Module):
    """
    A DiT block with only self-attention + MLP.
    """

    def __init__(self, hidden_size, num_heads, mlp_ratio=4.0, **block_kwargs):
        super().__init__()

        # Self-attention components (same as original DiTBlock)
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.attn = Attention(hidden_size, num_heads=num_heads, qkv_bias=True, **block_kwargs)

        # MLP components (same as original DiTBlock)
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        approx_gelu = lambda: nn.GELU(approximate="tanh")
        self.mlp = Mlp(in_features=hidden_size, hidden_features=mlp_hidden_dim, act_layer=approx_gelu, drop=0)

    def forward(self, x, encoder_features=None):
        """
        Args:
            x: input tensor [B, N, C] (action-related tokens)
            encoder_features: encoder features [B, M, C] (not used in self-attention, for interface compatibility)
        """
        # Self-attention (identical to original DiTBlock)
        x = x + self.attn(self.norm1(x))

        # MLP (identical to original DiTBlock)
        x = x + self.mlp(self.norm2(x))
        return x


class DiTCrossAttn(nn.Module):
    """
    Diffusion model with a Transformer backbone supporting cross-attention.
    """

    def __init__(
        self,
        in_channels=7,
        hidden_size=1152,
        depth=28,
        num_heads=16,
        mlp_ratio=4.0,
        class_dropout_prob=0.1,
        token_size=4096,
        future_action_window_size=1,
        past_action_window_size=0,
        learn_sigma=False,
        n_conditon_token=64,
    ):
        super().__init__()

        assert past_action_window_size == 0, "Error: action_history is not used now"
        self.num_cond_tokens = n_conditon_token
        self.learn_sigma = learn_sigma
        self.in_channels = in_channels
        self.out_channels = in_channels * 2 if learn_sigma else in_channels
        self.class_dropout_prob = class_dropout_prob
        self.num_heads = num_heads
        self.past_action_window_size = past_action_window_size
        self.future_action_window_size = future_action_window_size

        # Action history is not used now.
        self.history_embedder = HistoryEmbedder(action_size=in_channels, hidden_size=token_size)

        self.x_embedder = ActionEmbedder(action_size=in_channels, hidden_size=token_size)
        self.t_embedder = TimestepEmbedder(token_size)
        conditions_shape = (1, n_conditon_token, token_size)

        self.z_embedder = LabelEmbedder(
            in_size=token_size,
            hidden_size=token_size,
            dropout_prob=class_dropout_prob,
            conditions_shape=conditions_shape,
        )
        scale = token_size**-0.5

        # Learnable positional embeddings
        actual_action_length = future_action_window_size + past_action_window_size + 1
        self.positional_embedding = nn.Parameter(
            scale * torch.randn(self.num_cond_tokens + actual_action_length, token_size)
        )

        # Alternating cross-attention and self-attention blocks
        self.blocks = nn.ModuleList()
        for layer_idx in range(depth):
            if layer_idx % 2 == 0:  # Even layers (0, 2, 4, ...): Cross-Attention
                block = DiTBlockCrossAttn(token_size, num_heads, mlp_ratio=mlp_ratio)
            else:  # Odd layers (1, 3, 5, ...): Self-Attention
                block = DiTBlockSelfAttn(token_size, num_heads, mlp_ratio=mlp_ratio)
            self.blocks.append(block)
        self.final_layer = FinalLayer(token_size, self.out_channels)
        self.initialize_weights()

    def initialize_weights(self):
        # Initialize transformer layers:
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

        self.apply(_basic_init)

        # Initialize embedders
        nn.init.normal_(self.x_embedder.linear.weight, std=0.02)
        nn.init.constant_(self.x_embedder.linear.bias, 0)

        nn.init.normal_(self.history_embedder.linear.weight, std=0.02)
        nn.init.constant_(self.history_embedder.linear.bias, 0)

        # Initialize label embedding table:
        if self.class_dropout_prob > 0:
            nn.init.normal_(self.z_embedder.uncondition, std=0.02)
        nn.init.normal_(self.z_embedder.linear.weight, std=0.02)
        nn.init.constant_(self.z_embedder.linear.bias, 0)

        # Initialize timestep embedding MLP:
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)

        nn.init.constant_(self.final_layer.linear.weight, 0)
        nn.init.constant_(self.final_layer.linear.bias, 0)

    def forward(self, x, t, z, encoder_features=None):
        """
        Forward pass of DiT with cross-attention.
        Args:
            x: (B, T, D) tensor of predicting action inputs
            t: (B,) tensor of diffusion timesteps
            z: [B, num_cond_tokens, D] -- condition token
            encoder_features: [B, M, D] -- encoder features for cross-attention (e.g., vision-language features)
        """
        x = self.x_embedder(x)  # (N, T, D)
        t = self.t_embedder(t)  # (N, D)
        z = self.z_embedder(z, self.training)  # [N, num_cond_tokens, D]
        c = t.unsqueeze(1) + z  # (N, 64, D)
        x = torch.cat((c, x), dim=1)  # (N, T+64, D)
        x = x + self.positional_embedding  # (N, T+64, D)

        # Pass through cross-attention blocks
        for block in self.blocks:
            x = block(x, encoder_features=encoder_features)  # (N, T+64, D)

        x = self.final_layer(x)  # (N, T+64, out_channels)
        return x[:, self.num_cond_tokens :, :]  # (N, T, C)

    def forward_with_cfg(self, x, t, z, cfg_scale, encoder_features=None):
        """
        Forward pass with classifier-free guidance for cross-attention DiT.
        """
        # https://github.com/openai/glide-text2im/blob/main/notebooks/text2im.ipynb
        half = x[: len(x) // 2]
        combined = torch.cat([half, half], dim=0).to(next(self.x_embedder.parameters()).dtype)

        # Handle encoder features for CFG: conditional + unconditional
        if encoder_features is not None:
            # First half: conditional (with encoder features)
            # Second half: unconditional (without encoder features, set to None)
            encoder_features_combined = torch.cat([encoder_features, encoder_features], dim=0)
            # Note: For true CFG, you might want to pass None for the second half:
            # But this would require modifying the forward pass to handle mixed batches
        else:
            encoder_features_combined = None

        model_out = self.forward(combined, t, z, encoder_features=encoder_features_combined)
        eps, rest = model_out[:, :, : self.in_channels], model_out[:, :, self.in_channels :]
        cond_eps, uncond_eps = torch.split(eps, len(eps) // 2, dim=0)
        half_eps = uncond_eps + cfg_scale * (cond_eps - uncond_eps)
        eps = torch.cat([half_eps, half_eps], dim=0)
        return torch.cat([eps, rest], dim=2)
