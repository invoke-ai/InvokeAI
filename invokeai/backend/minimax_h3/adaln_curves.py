"""The AdaLN-curve pieces shared by the pruned MiniMax H3 video and image transformers.

AdaLN-pruned checkpoints replace the timestep MLP with a precomputed table ``adaln_t_table``
(``[grid, curve_dim]``, ``[1025, 8]`` in the released files) sampled over ``t in [0, 1]``. The mixins here
carry the parts that do not depend on the model family; each family's pruned subclass mixes them into its own
(vendored or diffusers) AdaLN modules, so the video model's vendored file and diffusers' image file both stay
untouched.

``timestep`` is the model's own scale: unscaled ``t in [0, 1]`` (``t = 1 - sigma``), one entry per distinct row
timestep of the packed sequence, exactly the argument the full model feeds its sinusoidal embedding.
"""

import torch


def interpolate_adaln_curve(table: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
    """Linearly interpolate ``table`` at ``timestep`` (values in [0, 1]; out-of-range values clamp to the ends).

    Row ``i`` of the table is the curve at ``t = i / (grid - 1)``, so a timestep on that grid reads its row exactly.
    """
    pos = timestep.to(device=table.device, dtype=torch.float32).clamp(0.0, 1.0) * (table.shape[0] - 1)
    # max-clamp keeps t=1.0 on the last interval instead of reading past the table.
    i0 = pos.floor().long().clamp(max=table.shape[0] - 2)
    return torch.lerp(table[i0], table[i0 + 1], (pos - i0).unsqueeze(1))


class AdalnCurveTimestepMixin:
    """Gives a pruned transformer its ``_curve_temb`` over its ``adaln_t_table`` buffer."""

    adaln_t_table: torch.Tensor

    def _curve_temb(self, timestep: torch.Tensor) -> torch.Tensor:
        """Interpolate the precomputed time-embedding curve at the given timesteps in [0, 1]."""
        return interpolate_adaln_curve(self.adaln_t_table, timestep)


class AdalnCurveModulationMixin:
    """Block AdaLN fed by the precomputed curve: no SiLU on ``temb``, float32 projection, outputs cast to the block
    stack's dtype.

    Mixed in before the family's modulation module (``linear`` and ``hidden_size`` come from it)."""

    linear: torch.nn.Linear
    hidden_size: int

    def __init__(self, time_embed_dim: int, hidden_size: int, output_dtype: torch.dtype = torch.bfloat16):
        super().__init__(time_embed_dim=time_embed_dim, hidden_size=hidden_size)  # type: ignore[call-arg]
        self.output_dtype = output_dtype

    def forward(self, temb: torch.Tensor) -> tuple[torch.Tensor, ...]:
        temb = self.linear(temb.to(self.linear.weight.dtype))
        # The block multiplies these into the (bf16) packed stream without casting, so cast here - one cast of
        # the small modulation table instead of per-row upcasting of the whole sequence. Same numerics as the
        # reference's per-use casts.
        temb = temb.view(-1, 6 * self.hidden_size).to(self.output_dtype)
        return temb.chunk(6, dim=-1)


class AdalnCurveOutMixin:
    """Output AdaLN fed by the precomputed curve: no SiLU on ``temb``.

    Mixed in before the family's output-norm module (``norm`` and ``linear`` come from it)."""

    norm: torch.nn.Module
    linear: torch.nn.Linear

    def forward(self, hidden_states: torch.Tensor, temb: torch.Tensor, timestep_indices: torch.Tensor) -> torch.Tensor:
        shift, scale = self.linear(temb.to(self.linear.weight.dtype)).chunk(2, dim=-1)
        hidden_states = self.norm(hidden_states)
        # float32 modulation promotes the result to float32; the caller casts to the output heads' dtype (float32)
        # immediately after, so nothing is lost or duplicated. The reference casts shift/scale down to the stream
        # dtype (bf16) before modulating; keeping them float32 here is a deliberate, strictly-more-precise
        # divergence - the very next op is the float32 output head, so there is no downstream dtype cost.
        return hidden_states * (1.0 + scale.index_select(0, timestep_indices)) + shift.index_select(0, timestep_indices)


def set_curve_modulation_dtype(model: torch.nn.Module, dtype: torch.dtype) -> None:
    """Point every curve AdaLN modulation of ``model.transformer_blocks`` at the block stack's compute dtype."""
    for block in model.transformer_blocks:  # type: ignore[union-attr]
        adaln = block.adaln_proj
        assert isinstance(adaln, AdalnCurveModulationMixin)
        adaln.output_dtype = dtype
