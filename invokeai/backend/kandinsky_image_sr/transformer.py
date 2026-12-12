"""The baked Kandinsky ImageSR 2.0 transformer.

Ported from kandinskylab's `kandinsky-image-sr`, pinned to:
https://github.com/kandinskylab/kandinsky-image-sr/blob/f09333ebc068dc95ce40e315b87899269d17b6f0/src/kandinsky_image_sr/baked_transformer.py

Kept: the baked path, under the class, parameter and state-dict names the released checkpoints use. Left out:
`bake_visual_modulation` and the non-baked `Kandinsky5Modulation` branch (every release is baked), the
`visual_cond` input path (no release uses it), and the text arguments the forward only discarded. The forward
takes the flow timestep as a float and derives the RoPE positions from the latent's shape, where the reference
pipeline passed both in.

Extension: a build may bake the output modulation too (`baked_out_modulation`): `out_layer.modulation` is then a
table of its results per baked timestep, `out_layer.modulation.table`, instead of the Linear that computes them from
`time_embed_table`. The table holds what that Linear computes live under bf16 autocast, so the forward is the same.

Original license:

MIT License

Copyright (c) 2026 kandinskylab
Copyright (c) 2026 gen-ai-team

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

from typing import ClassVar

import torch
import torch.nn as nn
from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.models.modeling_utils import ModelMixin
from diffusers.models.transformers.transformer_kandinsky import (
    Kandinsky5Attention,
    Kandinsky5FeedForward,
    Kandinsky5OutLayer,
    Kandinsky5RoPE3D,
    Kandinsky5VisualEmbeddings,
    fractal_flatten,
    fractal_unflatten,
)

from invokeai.backend.kandinsky_image_sr.sampling import TIMESTEP_TOLERANCE


class KandinskyImageSRBakedBlock(nn.Module):
    """Kandinsky 5 visual block with its time modulation and zero-text cross-attention replaced by tables."""

    def __init__(self, model_dim: int, ff_dim: int, head_dim: int, num_timesteps: int) -> None:
        super().__init__()
        # Per baked timestep: the self-attention and feed-forward (shift, scale, gate), as the modulation computed
        # them in bf16, and the cross-attention's output for the zero text.
        self.register_buffer("visual_modulation_table", torch.zeros(num_timesteps, 6 * model_dim, dtype=torch.bfloat16))
        self.self_attention_norm = nn.LayerNorm(model_dim, elementwise_affine=False)
        self.self_attention = Kandinsky5Attention(model_dim, head_dim)
        self.feed_forward_norm = nn.LayerNorm(model_dim, elementwise_affine=False)
        self.feed_forward = Kandinsky5FeedForward(model_dim, ff_dim)
        self.register_buffer("xattn_bias_table", torch.zeros(num_timesteps, model_dim, dtype=torch.float32))

    def forward(self, visual_embed: torch.Tensor, rope: torch.Tensor, timestep_index: torch.Tensor) -> torch.Tensor:
        modulation = self.visual_modulation_table.index_select(0, timestep_index).unsqueeze(1)
        self_attn_params, ff_params = modulation.chunk(2, dim=-1)

        shift, scale, gate = torch.chunk(self_attn_params, 3, dim=-1)
        visual_out = (self.self_attention_norm(visual_embed.float()) * (scale.float() + 1.0) + shift.float()).type_as(
            visual_embed
        )
        visual_out = self.self_attention(visual_out, rotary_emb=rope, sparse_params=None)
        visual_embed = (visual_embed.float() + gate.float() * visual_out.float()).type_as(visual_embed)

        baked_bias = self.xattn_bias_table.index_select(0, timestep_index).unsqueeze(1)
        visual_embed = (visual_embed.float() + baked_bias).type_as(visual_embed)

        shift, scale, gate = torch.chunk(ff_params, 3, dim=-1)
        visual_out = (self.feed_forward_norm(visual_embed.float()) * (scale.float() + 1.0) + shift.float()).type_as(
            visual_embed
        )
        visual_out = self.feed_forward(visual_out)
        return (visual_embed.float() + gate.float() * visual_out.float()).type_as(visual_embed)


class KandinskyImageSRBakedOutModulation(nn.Module):
    """The output layer's modulation for each baked timestep, in place of the Linear that computes it."""

    def __init__(self, num_timesteps: int, out_dim: int) -> None:
        super().__init__()
        self.register_buffer("table", torch.zeros(num_timesteps, out_dim, dtype=torch.float32))

    def forward(self, timestep_index: torch.Tensor) -> torch.Tensor:
        return self.table.index_select(0, timestep_index)


class KandinskyImageSRBakedTransformer3DModel(ModelMixin, ConfigMixin):
    """Kandinsky 5 ImageSR DiT with its zero-text conditioning baked for a fixed set of timesteps.

    The text encoders, the time and pooled-text embeddings and every cross-attention module are absent: their
    outputs for the zero text are persistent buffers, one row per baked timestep.
    """

    _keep_in_fp32_modules: ClassVar[list[str]] = ["modulation", "time_embed_table", "xattn_bias_table"]

    @register_to_config
    def __init__(
        self,
        in_visual_dim: int = 16,
        out_visual_dim: int = 16,
        time_dim: int = 512,
        patch_size: tuple[int, int, int] = (1, 2, 2),
        model_dim: int = 2560,
        ff_dim: int = 10240,
        num_visual_blocks: int = 50,
        axes_dims: tuple[int, int, int] = (16, 24, 24),
        visual_cond: bool = False,
        attention_type: str = "regular",
        baked_timesteps: tuple[float, ...] | list[float] = (0.15, 0.244),
        baked_latent_size: int = 128,
        baked_visual_modulation: bool = False,
        baked_out_modulation: bool = False,
    ) -> None:
        super().__init__()
        # The defaults are the reference's, so a config that does not say it is baked is refused here.
        if not baked_visual_modulation:
            raise ValueError(
                "This Kandinsky ImageSR transformer computes its block modulation at run time "
                "(baked_visual_modulation false or absent). Only the baked releases are supported, such as "
                "kandinskylab/Kandinsky-ImageSR-2.0."
            )
        if visual_cond:
            raise ValueError("the baked ImageSR transformer supports visual_cond=false only")
        if attention_type != "regular":
            raise ValueError("the baked ImageSR transformer supports regular attention only")
        if not baked_timesteps:
            raise ValueError("baked_timesteps must not be empty")

        head_dim = sum(axes_dims)
        self.baked_timesteps = tuple(float(value) for value in baked_timesteps)
        self.baked_latent_size = int(baked_latent_size)

        self.visual_embeddings = Kandinsky5VisualEmbeddings(in_visual_dim, model_dim, patch_size)
        self.visual_rope_embeddings = Kandinsky5RoPE3D(axes_dims)
        self.visual_transformer_blocks = nn.ModuleList(
            [
                KandinskyImageSRBakedBlock(model_dim, ff_dim, head_dim, len(self.baked_timesteps))
                for _ in range(num_visual_blocks)
            ]
        )
        self.out_layer = Kandinsky5OutLayer(model_dim, time_dim, out_visual_dim, patch_size)
        if baked_out_modulation:
            # `Kandinsky5OutLayer.forward` only evaluates `modulation(time_embed)`, so it takes the index instead.
            self.out_layer.modulation = KandinskyImageSRBakedOutModulation(len(self.baked_timesteps), 2 * model_dim)
        # Unused when the output modulation is baked; the files that bake it still carry the table.
        self.register_buffer("time_embed_table", torch.zeros(len(self.baked_timesteps), time_dim, dtype=torch.float32))

    def baked_timestep_index(self, timestep: float) -> int:
        """The row of the baked tables that holds `timestep` (flow time in (0, 1)).

        Raises:
            ValueError: `timestep` is not one of the baked ones.
        """
        for index, baked in enumerate(self.baked_timesteps):
            if abs(timestep - baked) <= TIMESTEP_TOLERANCE:
                return index
        raise ValueError(f"timestep {timestep} is not baked; available values: {list(self.baked_timesteps)}")

    def forward(self, hidden_states: torch.Tensor, timestep: float) -> torch.Tensor:
        """Predict the flow velocity of one latent tile at `timestep`.

        `hidden_states` is `(1, 1, H, W, C)`: one frame of a `(1, C, H, W)` latent moved channels-last, in bf16.
        The forward has to run under `torch.autocast(device_type, dtype=torch.bfloat16)`: the tables hold what the
        modulation computed under bf16 autocast, and the layers kept in float32 (the output modulation) are meant
        to compute that way too. Returns the prediction in the same layout.
        """
        if hidden_states.shape[2:4] != (self.baked_latent_size, self.baked_latent_size):
            raise ValueError(
                f"the baked transformer expects {self.baked_latent_size}x{self.baked_latent_size} latents, "
                f"got {tuple(hidden_states.shape[2:4])}"
            )
        device_type = hidden_states.device.type
        if hidden_states.dtype != torch.bfloat16 or not _is_bf16_autocast_enabled(device_type):
            raise ValueError(
                "The baked Kandinsky ImageSR transformer needs bf16 hidden states under "
                "torch.autocast(device_type, dtype=torch.bfloat16)."
            )
        if hidden_states.shape[0] != 1:
            raise ValueError("The baked Kandinsky ImageSR transformer runs one tile per call")

        table_device = self.time_embed_table.device
        timestep_index = torch.tensor([self.baked_timestep_index(timestep)], device=table_device)
        # What the output layer's modulation takes: the time embedding, or the row index of a baked modulation.
        modulation_input = (
            timestep_index
            if self.config.baked_out_modulation
            else self.time_embed_table.index_select(0, timestep_index)
        )
        visual_embed = self.visual_embeddings(hidden_states)
        visual_shape = visual_embed.shape[:-1]
        positions = tuple(torch.arange(size, device=hidden_states.device) for size in visual_shape[1:])
        visual_rope = self.visual_rope_embeddings(visual_shape, positions)
        visual_embed, visual_rope = fractal_flatten(visual_embed, visual_rope, visual_shape, block_mask=False)

        for block in self.visual_transformer_blocks:
            visual_embed = block(visual_embed, visual_rope, timestep_index)

        visual_embed = fractal_unflatten(visual_embed, visual_shape, block_mask=False)
        return self.out_layer(visual_embed, None, modulation_input)


def _is_bf16_autocast_enabled(device_type: str) -> bool:
    try:
        return torch.is_autocast_enabled(device_type) and torch.get_autocast_dtype(device_type) == torch.bfloat16
    except RuntimeError:
        # A device type autocast does not know.
        return False
