"""Share compatible NVFP4 packs across Z-Image's built-in attention and feed-forward projections."""

import torch
from diffusers.models.attention_processor import Attention
from diffusers.models.transformers.transformer_z_image import FeedForward, ZSingleStreamAttnProcessor

from invokeai.backend.quantization import nvfp4_matmul
from invokeai.backend.quantization.model_projection_grouping import (
    GroupedAttentionProjections,
    image_group_is_profiled,
    is_biasless_nvfp4,
    module_allows_grouping,
    stock_method,
    try_image_projections,
)

_ATTENTION_FORWARD = stock_method(Attention, "forward")
_PROCESSOR_CALL = stock_method(ZSingleStreamAttnProcessor, "__call__")
_FEED_FORWARD = stock_method(FeedForward, "forward")
_SILU_GATING = stock_method(FeedForward, "_forward_silu_gating")


class NVFP4ZSingleStreamAttnProcessor(ZSingleStreamAttnProcessor):
    def __call__(
        self,
        attn: Attention,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        freqs_cis: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if (
            type(self) is NVFP4ZSingleStreamAttnProcessor
            and _ATTENTION_FORWARD is not None
            and type(attn) is Attention
            and attn.processor is self
            and type(self).__call__ is _NVFP4_PROCESSOR_CALL
            and "__call__" not in self.__dict__
            and ZSingleStreamAttnProcessor.__call__ is _PROCESSOR_CALL
        ):
            modules = (attn.to_q, attn.to_k, attn.to_v)
            if image_group_is_profiled(hidden_states, modules, allow_calibrated=True):
                attn = GroupedAttentionProjections(attn, _ATTENTION_FORWARD, ("to_q", "to_k", "to_v"), hidden_states)
        return super().__call__(attn, hidden_states, encoder_hidden_states, attention_mask, freqs_cis)


_NVFP4_PROCESSOR_CALL = NVFP4ZSingleStreamAttnProcessor.__call__


class _NVFP4FeedForward(FeedForward):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        modules = (self.w1, self.w3)
        if (
            type(self) is _NVFP4FeedForward
            and image_group_is_profiled(x, modules, allow_calibrated=True)
            and module_allows_grouping(self, _NVFP4_FEED_FORWARD)
            and FeedForward.forward is _FEED_FORWARD
            and type(self)._forward_silu_gating is _SILU_GATING
            and "_forward_silu_gating" not in self.__dict__
        ):
            outputs = try_image_projections(x, modules)
            if outputs is nvfp4_matmul.NVFP4_PROJECTION_REPLAY:
                with nvfp4_matmul.use_nvfp4_reference_strategy():
                    outputs = (self.w1(x), self.w3(x))
            if isinstance(outputs, tuple):
                gated = self._forward_silu_gating(*outputs)
                del outputs
                return self.w2(gated)
        return super().forward(x)


_NVFP4_FEED_FORWARD = _NVFP4FeedForward.forward


def install_nvfp4_projections(model: torch.nn.Module) -> None:
    """Install per-instance grouping in the joint, image and text blocks of a packed model."""
    for module in model.modules():
        if type(module) is Attention and _ATTENTION_FORWARD is not None and Attention.forward is _ATTENTION_FORWARD:
            processor = module.processor
            if (
                type(processor) is ZSingleStreamAttnProcessor
                and "__call__" not in processor.__dict__
                and _PROCESSOR_CALL is not None
                and ZSingleStreamAttnProcessor.__call__ is _PROCESSOR_CALL
                and all(is_biasless_nvfp4(proj) for proj in (module.to_q, module.to_k, module.to_v))
            ):
                replacement = NVFP4ZSingleStreamAttnProcessor()
                replacement.__dict__.update(processor.__dict__)
                module.set_processor(replacement)
        elif (
            type(module) is FeedForward
            and _FEED_FORWARD is not None
            and FeedForward.forward is _FEED_FORWARD
            and _SILU_GATING is not None
            and FeedForward._forward_silu_gating is _SILU_GATING
            and all(is_biasless_nvfp4(proj) for proj in (module.w1, module.w3))
        ):
            module.__class__ = _NVFP4FeedForward
