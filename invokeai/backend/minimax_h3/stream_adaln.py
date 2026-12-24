"""Block AdaLN modulation in the packed sequence's dtype, for the full (non-pruned) MiniMax H3 transformer.

The vendored forward casts its input to the projection's ``weight.dtype`` and returns the modulation in it. Comfy-Org's
full int8 releases store every block's AdaLN projection as int8, 13 GB of their 34: accelerators have no kernel
for an int8 input, and the CPU computes garbage. Stored dense in another float dtype than the stream, the
modulation promotes every block's activations, and with them the dequantized weights of the quantized linears,
to fp32. The vendored module has to stay as upstream has it, so its forward is replaced from here rather than
edited, as the pruned model's curve modulation is.
"""

import torch
from torch import nn

from invokeai.backend.minimax_h3.transformer_minimax_h3 import (
    MiniMaxH3AdaLayerNormModulation,
    MiniMaxH3Transformer3DModel,
)
from invokeai.backend.quantization.dequantizing_linear import DequantizingLinear


class MiniMaxH3StreamAdaLayerNormModulation(nn.Module):
    """Stands in for ``MiniMaxH3AdaLayerNormModulation``, whose ``linear`` it takes over under the same path."""

    def __init__(self, modulation: MiniMaxH3AdaLayerNormModulation, stream_dtype: torch.dtype) -> None:
        super().__init__()
        self.hidden_size = modulation.hidden_size
        self.linear = modulation.linear
        self.stream_dtype = stream_dtype

    def forward(self, temb: torch.Tensor) -> tuple[torch.Tensor, ...]:
        # As upstream, except that a packed projection computes in the stream's dtype rather than its int8, and a
        # dense one at its own precision with the modulation then cast to the stream's.
        packed = isinstance(self.linear, DequantizingLinear)
        temb = self.linear(nn.functional.silu(temb).to(self.stream_dtype if packed else self.linear.weight.dtype))
        return temb.to(self.stream_dtype).view(-1, 6 * self.hidden_size).chunk(6, dim=-1)


def replace_block_adaln(model: MiniMaxH3Transformer3DModel, stream_dtype: torch.dtype) -> None:
    """Swap every full-model block's modulation for one that returns ``stream_dtype``. The pruned model's curve
    modulation, a subclass, already casts to it."""
    for block in model.transformer_blocks:
        if type(block.adaln_proj) is MiniMaxH3AdaLayerNormModulation:
            block.adaln_proj = MiniMaxH3StreamAdaLayerNormModulation(block.adaln_proj, stream_dtype)
