"""Share Krea-2's K/V packs and the packs for main-block SwiGLU gate/up projections."""

import torch
import torch.nn.functional as F
from diffusers.models.transformers.transformer_krea2 import (
    Krea2Attention,
    Krea2AttnProcessor,
    Krea2SwiGLU,
    Krea2TransformerBlock,
)

from invokeai.backend.quantization import nvfp4_matmul
from invokeai.backend.quantization.model_projection_grouping import (
    GroupedAttentionProjections,
    image_group_is_profiled,
    is_biasless_nvfp4,
    module_allows_grouping,
    stock_method,
    try_image_projections,
)

_ATTENTION_FORWARD = stock_method(Krea2Attention, "forward")
_PROCESSOR_CALL = stock_method(Krea2AttnProcessor, "__call__")
_SWIGLU_FORWARD = stock_method(Krea2SwiGLU, "forward")


def kv_projections(attn: Krea2Attention, x: torch.Tensor) -> Krea2Attention | GroupedAttentionProjections:
    if (
        _ATTENTION_FORWARD is not None
        and type(attn) is Krea2Attention
        and image_group_is_profiled(x, (attn.to_k, attn.to_v))
    ):
        return GroupedAttentionProjections(attn, _ATTENTION_FORWARD, ("to_k", "to_v"), x)
    return attn


class _NVFP4Krea2AttnProcessor(Krea2AttnProcessor):
    def __call__(
        self,
        attn: Krea2Attention,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        image_rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        if (
            type(self) is _NVFP4Krea2AttnProcessor
            and type(self).__call__ is _NVFP4_PROCESSOR_CALL
            and "__call__" not in self.__dict__
            and Krea2AttnProcessor.__call__ is _PROCESSOR_CALL
            and attn.processor is self
        ):
            attn = kv_projections(attn, hidden_states)
        return super().__call__(attn, hidden_states, attention_mask, image_rotary_emb)


_NVFP4_PROCESSOR_CALL = _NVFP4Krea2AttnProcessor.__call__


class _NVFP4Krea2SwiGLU(Krea2SwiGLU):
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        modules = (self.gate, self.up)
        if (
            type(self) is _NVFP4Krea2SwiGLU
            and image_group_is_profiled(hidden_states, modules)
            and module_allows_grouping(self, _NVFP4_SWIGLU_FORWARD)
            and Krea2SwiGLU.forward is _SWIGLU_FORWARD
        ):
            outputs = try_image_projections(hidden_states, modules)
            if outputs is nvfp4_matmul.NVFP4_PROJECTION_REPLAY:
                with nvfp4_matmul.use_nvfp4_reference_strategy():
                    gated = F.silu(self.gate(hidden_states)) * self.up(hidden_states)
                return self.down(gated)
            if isinstance(outputs, tuple):
                gate, up = outputs
                del outputs
                gate = F.silu(gate)
                gated = gate * up
                del gate, up
                return self.down(gated)
        return super().forward(hidden_states)


_NVFP4_SWIGLU_FORWARD = _NVFP4Krea2SwiGLU.forward


def install_nvfp4_projections(model: torch.nn.Module) -> None:
    for module in model.modules():
        if (
            type(module) is Krea2Attention
            and _ATTENTION_FORWARD is not None
            and Krea2Attention.forward is _ATTENTION_FORWARD
        ):
            processor = module.processor
            if (
                type(processor) is Krea2AttnProcessor
                and "__call__" not in processor.__dict__
                and _PROCESSOR_CALL is not None
                and Krea2AttnProcessor.__call__ is _PROCESSOR_CALL
                and all(is_biasless_nvfp4(proj) for proj in (module.to_k, module.to_v))
            ):
                replacement = _NVFP4Krea2AttnProcessor()
                replacement.__dict__.update(processor.__dict__)
                module.set_processor(replacement)
        elif type(module) is Krea2TransformerBlock:
            ff = module.ff
            if (
                type(ff) is Krea2SwiGLU
                and _SWIGLU_FORWARD is not None
                and Krea2SwiGLU.forward is _SWIGLU_FORWARD
                and all(is_biasless_nvfp4(proj) for proj in (ff.gate, ff.up))
            ):
                ff.__class__ = _NVFP4Krea2SwiGLU
