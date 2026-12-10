"""AdaLN-pruned ("adaln curves") variant of the MiniMax-H3-Image transformer.

The Comfy-Org ``minimax_h3_image_pruned_*`` single files delete the timestep MLP and the full-width AdaLN
input projections, exactly as the video model's pruned files do (see
``invokeai.backend.minimax_h3.transformer_minimax_h3_pruned``): a ``adaln_t_table`` buffer ``[1025, 8]`` holds
the post-activation time-embedding curve over ``t in [0, 1]``, and every AdaLN projection reads an 8-wide
interpolated row of it, without SiLU.

Timestep mapping: ``timestep`` is the diffusers image model's own argument - the DISTINCT row timesteps of the
packed sequence, unscaled in ``[0, 1]`` (``t = 1 - sigma``; reference-image rows sit near 1). Entry ``t`` reads
``adaln_t_table`` at the fractional row ``t * 1024`` and linearly interpolates the two neighbouring rows, so
``t = i / 1024`` returns row ``i`` exactly. This is the lookup of the video pruned model and of ComfyUI's image
model, which feeds ``1 - sigma`` for each unique row timestep the same way.

The class lives outside diffusers so the upstream file stays untouched; it subclasses diffusers'
``MiniMaxH3ImageTransformer2DModel`` and swaps the AdaLN modules for their curve variants.
"""

from collections.abc import Mapping

import torch
from diffusers.configuration_utils import register_to_config
from diffusers.models.modeling_outputs import Transformer2DModelOutput
from diffusers.models.transformers.transformer_minimax_h3_image import (
    MINIMAX_H3_MODALITY_NUM,
    MiniMaxH3ImageAdaLayerNormModulation,
    MiniMaxH3ImageAdaLayerNormOut,
    MiniMaxH3ImageTransformer2DModel,
)

from invokeai.backend.minimax_h3.adaln_curves import (
    AdalnCurveModulationMixin,
    AdalnCurveOutMixin,
    AdalnCurveTimestepMixin,
)


class MiniMaxH3ImageAdaLayerNormModulationCurve(AdalnCurveModulationMixin, MiniMaxH3ImageAdaLayerNormModulation):
    """Image block AdaLN fed by the precomputed curve (see `adaln_curves`)."""


class MiniMaxH3ImageAdaLayerNormOutCurve(AdalnCurveOutMixin, MiniMaxH3ImageAdaLayerNormOut):
    """Image output AdaLN fed by the precomputed curve (see `adaln_curves`)."""


class MiniMaxH3ImagePrunedTransformer2DModel(AdalnCurveTimestepMixin, MiniMaxH3ImageTransformer2DModel):
    r"""
    The AdaLN-pruned MiniMax-H3-Image transformer.

    Built like [`MiniMaxH3ImageTransformer2DModel`] with ``time_embed_dim`` replaced by ``adaln_curve_dim``; the
    timestep MLP is deleted and the ``adaln_t_table`` buffer plus SiLU-free float32 AdaLN modules take its place.
    The checkpoint's PDD heads are ``pdd_proj_out.{k}`` as in the base model (the converter decodes the file's
    head bank into them).

    Args:
        adaln_curve_grid (`int`, defaults to `1025`): Rows of the precomputed curve over ``t in [0, 1]``.
        adaln_curve_dim (`int`, defaults to `8`): Rank of the curve basis, the input width of every AdaLN projection.
    """

    # Float32 islands: the patch projection and PDD heads like the base model; the curve table and projections
    # are float32 as well (the reference runs them float32 and casts per use). Entries match as substrings.
    _keep_in_fp32_modules = ["proj_in", "pdd_proj_out", "rope", "adaln_proj", "norm_out", "adaln_t_table"]

    @register_to_config
    def __init__(
        self,
        num_attention_heads: int = 56,
        attention_head_dim: int = 128,
        hidden_size: int = 5376,
        num_layers: int = 50,
        num_refiner_layers: int = 2,
        ffn_dim: int = 14336,
        in_channels: int = 24,
        patch_size: tuple[int, int, int] = (1, 2, 2),
        text_dim: int = 5120,
        rope_freq_dim: int = 16,
        rope_theta: float = 10000.0,
        norm_eps: float = 1e-5,
        qk_norm_eps: float = 1e-5,
        final_norm_eps: float = 1e-5,
        num_pdd_heads: int = 6,
        adaln_curve_grid: int = 1025,
        adaln_curve_dim: int = 8,
    ) -> None:
        super().__init__(
            num_attention_heads=num_attention_heads,
            attention_head_dim=attention_head_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            num_refiner_layers=num_refiner_layers,
            ffn_dim=ffn_dim,
            in_channels=in_channels,
            patch_size=patch_size,
            text_dim=text_dim,
            time_embed_dim=adaln_curve_dim,
            rope_freq_dim=rope_freq_dim,
            rope_theta=rope_theta,
            norm_eps=norm_eps,
            qk_norm_eps=qk_norm_eps,
            final_norm_eps=final_norm_eps,
            num_pdd_heads=num_pdd_heads,
        )

        # The timestep MLP does not exist in pruned checkpoints - the curve table replaces it.
        del self.time_proj
        del self.time_embedder
        self.register_buffer(
            "adaln_t_table", torch.zeros(adaln_curve_grid, adaln_curve_dim, dtype=torch.float32), persistent=True
        )

        # The parent built the AdaLN modules with in_features == adaln_curve_dim already, so shapes and state-dict
        # keys are identical; only the forward semantics change.
        for block in self.transformer_blocks:
            block.adaln_proj = MiniMaxH3ImageAdaLayerNormModulationCurve(
                time_embed_dim=adaln_curve_dim, hidden_size=hidden_size
            )
        self.norm_out = MiniMaxH3ImageAdaLayerNormOutCurve(
            hidden_size=hidden_size, time_embed_dim=adaln_curve_dim, eps=final_norm_eps
        )

    # Mirrors MiniMaxH3ImageTransformer2DModel.forward except for the timestep embedding (curve lookup) and the
    # text/head dtype reads, which must not touch a possibly int8-swapped `context_embedder.weight`. The base
    # forward has no hook for either, so the duplication is deliberate.
    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        timestep_indices: torch.Tensor,
        token_tags: torch.Tensor,
        position_ids: torch.Tensor,
        image_indices: torch.Tensor,
        text_indices: torch.Tensor,
        pdd_step_index: int,
        return_dict: bool = True,
    ) -> Transformer2DModelOutput | tuple[torch.Tensor]:
        if position_ids.ndim != 2 or position_ids.shape[-1] != 3:
            raise ValueError(f"`position_ids` must be a `(seq_len, 3)` tensor, got {list(position_ids.shape)}.")
        sequence_length = position_ids.shape[0]
        if token_tags.shape != (sequence_length,) or timestep_indices.shape != (sequence_length,):
            raise ValueError(
                "`token_tags` and `timestep_indices` must both be `(seq_len,)` tensors matching `position_ids`, got "
                f"{list(token_tags.shape)} and {list(timestep_indices.shape)} for seq_len={sequence_length}."
            )

        rotary_emb = self.rope(position_ids)

        # 1. Project each modality and scatter the rows into the packed sequence buffer. Text enters at the block
        # stack's dtype, read from a norm weight: `context_embedder` is a legitimate int8 target, whose `weight`
        # would read torch.int8.
        stack_dtype = self.transformer_blocks[0].norm1.weight.dtype
        image_embeds = self.proj_in(hidden_states.to(self.proj_in.weight.dtype))
        text_embeds = self.context_embedder(encoder_hidden_states.to(stack_dtype))
        text_embeds = self.token_refiner(text_embeds)

        hidden_states = text_embeds.new_zeros((text_embeds.shape[0], sequence_length, text_embeds.shape[-1]))
        hidden_states = hidden_states.index_copy(1, text_indices, text_embeds)
        hidden_states = hidden_states.index_copy(1, image_indices, image_embeds.to(text_embeds.dtype))

        # 2. One curve-interpolated timestep embedding per distinct noise level.
        temb = self._curve_temb(timestep)

        # 3. Row -> AdaLN table row.
        adaln_indices = timestep_indices * MINIMAX_H3_MODALITY_NUM + token_tags

        for block in self.transformer_blocks:
            if torch.is_grad_enabled() and self.gradient_checkpointing:
                hidden_states = self._gradient_checkpointing_func(block, hidden_states, temb, adaln_indices, rotary_emb)
            else:
                hidden_states = block(hidden_states, temb, adaln_indices, rotary_emb)

        # 4. The head of this step runs over every row, then the image rows are selected.
        proj_out = self.pdd_proj_out[pdd_step_index]
        hidden_states = self.norm_out(hidden_states, temb, timestep_indices).to(proj_out.weight.dtype)
        output = proj_out(hidden_states).index_select(1, image_indices)

        if not return_dict:
            return (output,)
        return Transformer2DModelOutput(sample=output)


def minimax_h3_image_pruned_params(
    converted: Mapping[str, torch.Tensor], rope_freq_dim: int = 16
) -> dict[str, int | tuple[int, int, int]]:
    """Constructor arguments of ``MiniMaxH3ImagePrunedTransformer2DModel`` read from the SHAPES of a converted state
    dict (``convert_minimax_h3_image_checkpoint`` output; meta tensors suffice).

    Not recoverable from shapes: ``patch_size`` (``(1, 2, 2)`` in every released file) and ``rope_freq_dim``, whose
    only trace is the dropped ``rope.inv_freq`` buffer - pass that tensor's length (16 in the released files).
    ``norm_eps`` and the other epsilons keep their defaults.
    """
    head_dim = converted["transformer_blocks.0.attn.norm_q.weight"].shape[0]
    return {
        "hidden_size": converted["transformer_blocks.0.norm1.weight"].shape[0],
        "attention_head_dim": head_dim,
        "num_attention_heads": converted["transformer_blocks.0.attn.to_q.weight"].shape[0] // head_dim,
        "ffn_dim": converted["transformer_blocks.0.ff.net.0.proj.weight"].shape[0] // 2,
        "num_layers": 1 + max(int(k.split(".")[1]) for k in converted if k.startswith("transformer_blocks.")),
        "num_refiner_layers": 1
        + max(int(k.split(".")[2]) for k in converted if k.startswith("token_refiner.refiner_blocks.")),
        "text_dim": converted["context_embedder.weight"].shape[1],
        "in_channels": converted["proj_in.weight"].shape[1] // 4,
        "patch_size": (1, 2, 2),
        "rope_freq_dim": rope_freq_dim,
        "num_pdd_heads": 1 + max(int(k.split(".")[1]) for k in converted if k.startswith("pdd_proj_out.")),
        "adaln_curve_grid": converted["adaln_t_table"].shape[0],
        "adaln_curve_dim": converted["adaln_t_table"].shape[1],
    }
