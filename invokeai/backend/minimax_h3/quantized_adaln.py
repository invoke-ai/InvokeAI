"""AdaLN modulation over an int8 projection, for the full (non-pruned) MiniMax H3 transformer.

Comfy-Org's full int8 releases store every block's AdaLN projection as int8: 13 GB of their 34. The vendored
forward casts its input to the projection's ``weight.dtype``, which for a packed layer is int8: accelerators have
no kernel for that, and the CPU computes garbage. The vendored module has to stay as upstream has it, so its
forward is replaced from here rather than edited.
"""

import torch
from torch import nn

from invokeai.backend.minimax_h3.transformer_minimax_h3 import (
    MiniMaxH3AdaLayerNormModulation,
    MiniMaxH3Transformer3DModel,
)
from invokeai.backend.quantization.dequantizing_linear import DequantizingLinear


class MiniMaxH3QuantizedAdaLayerNormModulation(nn.Module):
    """Stands in for ``MiniMaxH3AdaLayerNormModulation``, whose ``linear`` it takes over under the same path."""

    def __init__(self, modulation: MiniMaxH3AdaLayerNormModulation, compute_dtype: torch.dtype) -> None:
        super().__init__()
        self.hidden_size = modulation.hidden_size
        self.linear = modulation.linear
        self.compute_dtype = compute_dtype

    def forward(self, temb: torch.Tensor) -> tuple[torch.Tensor, ...]:
        # As upstream, except that the dtype is the stack's, not the packed weight's int8.
        temb = self.linear(nn.functional.silu(temb).to(self.compute_dtype))
        return temb.view(-1, 6 * self.hidden_size).chunk(6, dim=-1)


def replace_quantized_adaln(model: MiniMaxH3Transformer3DModel, compute_dtype: torch.dtype) -> None:
    """Swap the modulation of every block whose AdaLN projection was installed quantized, to compute in
    ``compute_dtype``."""
    for block in model.transformer_blocks:
        if isinstance(block.adaln_proj.linear, DequantizingLinear):
            block.adaln_proj = MiniMaxH3QuantizedAdaLayerNormModulation(block.adaln_proj, compute_dtype)
