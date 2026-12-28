"""Share compatible NVFP4 projections inside the built-in LTX2 attention processors."""

from __future__ import annotations

import torch
from diffusers.models.transformers.transformer_ltx2 import (
    LTX2Attention,
    LTX2AudioVideoAttnProcessor,
    LTX2PerturbedAttnProcessor,
)

from invokeai.backend.model_manager.load.model_cache.torch_module_autocast.custom_modules.custom_dequantizing_linear import (
    CUSTOM_DEQUANTIZING_LINEAR_AUTOCAST_FORWARD,
    CUSTOM_NVFP4_LINEAR_FORWARD,
    CustomNVFP4Linear,
)
from invokeai.backend.quantization import nvfp4_matmul
from invokeai.backend.quantization.nvfp4 import NVFP4_LINEAR_CALL, NVFP4_LINEAR_FORWARD, NVFP4Linear

_LINEAR_TYPES = (NVFP4Linear, CustomNVFP4Linear)
_PROJECTION_NAMES = ("to_q", "to_k", "to_v")
_QKV_ORDER = (0, 1, 2)
_VQK_ORDER = (2, 0, 1)
_ORIGINAL_ATTENTION_FORWARD = LTX2Attention.forward
_ORIGINAL_PROCESSOR_CALLS = {
    LTX2AudioVideoAttnProcessor: LTX2AudioVideoAttnProcessor.__call__,
    LTX2PerturbedAttnProcessor: LTX2PerturbedAttnProcessor.__call__,
}


def _has_hooks(module: torch.nn.Module) -> bool:
    return any(
        getattr(module, name, None)
        for name in (
            "_forward_hooks",
            "_forward_pre_hooks",
            "_forward_hooks_with_kwargs",
            "_forward_pre_hooks_with_kwargs",
            "_backward_hooks",
            "_backward_pre_hooks",
        )
    )


def _global_hooks_present() -> bool:
    module = torch.nn.modules.module
    return any(
        getattr(module, name, None)
        for name in (
            "_global_forward_hooks",
            "_global_forward_pre_hooks",
            "_global_backward_hooks",
            "_global_backward_pre_hooks",
        )
    )


def _linear_is_unmodified(linear: torch.nn.Module) -> bool:
    if type(linear) not in _LINEAR_TYPES or "forward" in linear.__dict__:
        return False
    if (
        "__call__" in linear.__dict__
        or "_compiled_call_impl" in linear.__dict__
        and linear._compiled_call_impl is not None
        or type(linear).__call__ is not NVFP4_LINEAR_CALL
        or _has_hooks(linear)
    ):
        return False
    if type(linear) is NVFP4Linear:
        return type(linear).forward is NVFP4_LINEAR_FORWARD
    if (
        type(linear).forward is not CUSTOM_NVFP4_LINEAR_FORWARD
        or "_autocast_forward" in linear.__dict__
        or type(linear)._autocast_forward is not CUSTOM_DEQUANTIZING_LINEAR_AUTOCAST_FORWARD
        or NVFP4Linear.forward is not NVFP4_LINEAR_FORWARD
        or getattr(linear, "_patches_and_weights", ())
    ):
        return False
    return True


def _attention_is_eligible(attn: LTX2Attention) -> bool:
    if (
        type(attn) is not LTX2Attention
        or type(attn).forward is not _ORIGINAL_ATTENTION_FORWARD
        or attn.training
        or "forward" in attn.__dict__
        or _has_hooks(attn)
        or _global_hooks_present()
    ):
        return False
    # Q must qualify even for cross-attention KV sharing: it runs between V and K in the
    # perturbed processor, so a user hook or patched Q would make moving K observable.
    return all(
        not getattr(attn, name).training and _linear_is_unmodified(getattr(attn, name)) for name in _PROJECTION_NAMES
    )


def _processor_base_is_unmodified(processor_type: type) -> bool:
    if issubclass(processor_type, LTX2AudioVideoAttnProcessor):
        return LTX2AudioVideoAttnProcessor.__call__ is _ORIGINAL_PROCESSOR_CALLS[LTX2AudioVideoAttnProcessor]
    if issubclass(processor_type, LTX2PerturbedAttnProcessor):
        return LTX2PerturbedAttnProcessor.__call__ is _ORIGINAL_PROCESSOR_CALLS[LTX2PerturbedAttnProcessor]
    return False


def _input_can_group(x: torch.Tensor) -> bool:
    return x.device.type == "cuda" and torch.version.hip is None and x.dtype is torch.bfloat16


def _can_attempt_group(processor_type: type, attn: LTX2Attention, x: torch.Tensor) -> bool:
    return (
        not attn.training
        and not torch.is_grad_enabled()
        and nvfp4_matmul.is_nvfp4_compute_enabled()
        and _input_can_group(x)
        and _processor_base_is_unmodified(processor_type)
    )


def _can_attempt_cross(
    attn: LTX2Attention, query: torch.Tensor, context: torch.Tensor, order: tuple[int, int, int]
) -> bool:
    return (
        type(attn) is LTX2Attention
        and nvfp4_matmul.has_deferred_nvfp4_cross_profiles()
        and _input_can_group(query)
        and nvfp4_matmul.has_deferred_nvfp4_cross_shape(query, context, (attn.to_q, attn.to_k, attn.to_v), order=order)
    )


class _AttentionProxy:
    def __init__(self, attn: LTX2Attention, names: tuple[str, ...], x: torch.Tensor) -> None:
        self._attn = attn
        self._names = names
        self._x = x
        self._outputs: list[torch.Tensor | None] | None = None
        self._declined = False
        self._replay = False

    def __getattr__(self, name: str):
        if name in self._names:

            def project(value: torch.Tensor) -> torch.Tensor:
                if self._outputs is None and not self._declined:
                    if value is not self._x or not _attention_is_eligible(self._attn):
                        self._declined = True
                    else:
                        modules = tuple(getattr(self._attn, key) for key in self._names)
                        result = nvfp4_matmul.try_nvfp4_projections(self._x, modules, report_replay=True)
                        if result is None:
                            self._declined = True
                        elif result is nvfp4_matmul.NVFP4_PROJECTION_REPLAY:
                            self._declined = self._replay = True
                        else:
                            self._outputs = list(result)
                if self._declined or value is not self._x:
                    if self._replay:
                        with nvfp4_matmul.use_nvfp4_reference_strategy():
                            return getattr(self._attn, name)(value)
                    return getattr(self._attn, name)(value)
                assert self._outputs is not None
                output = self._outputs[self._names.index(name)]
                self._outputs[self._names.index(name)] = None
                if output is None:
                    self._declined = True
                    return getattr(self._attn, name)(value)
                return output

            return project
        return getattr(self._attn, name)


class _CrossAttentionProxy:
    def __init__(
        self, attn: LTX2Attention, query: torch.Tensor, context: torch.Tensor, shared_names: tuple[str, str]
    ) -> None:
        self._attn = attn
        self._query = query
        self._context = context
        self._shared_names = shared_names
        self._fallback: LTX2Attention | _AttentionProxy | None = None
        self._replay = False
        self._outputs: dict[str, torch.Tensor] = {}

    def __getattr__(self, name: str):
        if name not in _PROJECTION_NAMES:
            return getattr(self._attn, name)

        def project(value: torch.Tensor) -> torch.Tensor:
            expected = self._query if name == "to_q" else self._context
            if self._fallback is None:
                # Check live after Diffusers has prepared the mask and run the gate projection.
                self._fallback = self._attn
                if value is expected and _attention_is_eligible(self._attn):
                    attn = self._attn
                    order = _VQK_ORDER if self._shared_names[0] == "to_v" else _QKV_ORDER
                    result = nvfp4_matmul.try_nvfp4_cross_projections(
                        self._query, self._context, (attn.to_q, attn.to_k, attn.to_v), order=order
                    )
                    if result is None:
                        self._fallback = _AttentionProxy(attn, self._shared_names, self._context)
                    elif result is nvfp4_matmul.NVFP4_PROJECTION_REPLAY:
                        self._replay = True
                    else:
                        self._outputs = dict(zip(_PROJECTION_NAMES, result, strict=True))
            if value is expected and (output := self._outputs.pop(name, None)) is not None:
                return output
            if self._replay:
                with nvfp4_matmul.use_nvfp4_reference_strategy():
                    return getattr(self._attn, name)(value)
            return getattr(self._fallback, name)(value)

        return project


class NVFP4LTX2AudioVideoAttnProcessor(LTX2AudioVideoAttnProcessor):
    """Built-in processor subclass; retains Diffusers backend attributes and call signature."""

    def __init__(self, original: LTX2AudioVideoAttnProcessor) -> None:
        self.__dict__.update(original.__dict__)

    def __call__(
        self,
        attn: LTX2Attention,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        query_rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
        key_rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        x = hidden_states if encoder_hidden_states is None else encoder_hidden_states
        if _can_attempt_group(type(self), attn, x):
            if encoder_hidden_states is None:
                attn = _AttentionProxy(attn, _PROJECTION_NAMES, x)
            elif _can_attempt_cross(attn, hidden_states, x, _QKV_ORDER):
                attn = _CrossAttentionProxy(attn, hidden_states, x, ("to_k", "to_v"))
            else:
                attn = _AttentionProxy(attn, ("to_k", "to_v"), x)
        return super().__call__(
            attn, hidden_states, encoder_hidden_states, attention_mask, query_rotary_emb, key_rotary_emb
        )


class NVFP4LTX2PerturbedAttnProcessor(LTX2PerturbedAttnProcessor):
    """Perturbed processor subclass that preserves value-only and uncertain-mask behavior."""

    def __init__(self, original: LTX2PerturbedAttnProcessor) -> None:
        self.__dict__.update(original.__dict__)

    def __call__(
        self,
        attn: LTX2Attention,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        query_rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
        key_rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
        perturbation_mask: torch.Tensor | None = None,
        all_perturbed: bool | None = None,
    ) -> torch.Tensor:
        can_compute_qk = all_perturbed is False or (all_perturbed is None and perturbation_mask is None)
        x = hidden_states if encoder_hidden_states is None else encoder_hidden_states
        if can_compute_qk and _can_attempt_group(type(self), attn, x):
            if encoder_hidden_states is None:
                attn = _AttentionProxy(attn, ("to_v", "to_q", "to_k"), x)
            elif _can_attempt_cross(attn, hidden_states, x, _VQK_ORDER):
                attn = _CrossAttentionProxy(attn, hidden_states, x, ("to_v", "to_k"))
            else:
                attn = _AttentionProxy(attn, ("to_v", "to_k"), x)
        return super().__call__(
            attn,
            hidden_states,
            encoder_hidden_states,
            attention_mask,
            query_rotary_emb,
            key_rotary_emb,
            perturbation_mask=perturbation_mask,
            all_perturbed=all_perturbed,
        )


def install_nvfp4_attention_processors(model: torch.nn.Module) -> int:
    """Install compatible processor subclasses once on a loaded NVFP4 transformer."""
    installed = 0
    for module in model.modules():
        if type(module) is not LTX2Attention:
            continue
        processor = module.processor
        if type(processor) is LTX2AudioVideoAttnProcessor:
            if type(processor).__call__ is not _ORIGINAL_PROCESSOR_CALLS[LTX2AudioVideoAttnProcessor]:
                continue
            replacement = NVFP4LTX2AudioVideoAttnProcessor(processor)
        elif type(processor) is LTX2PerturbedAttnProcessor:
            if type(processor).__call__ is not _ORIGINAL_PROCESSOR_CALLS[LTX2PerturbedAttnProcessor]:
                continue
            replacement = NVFP4LTX2PerturbedAttnProcessor(processor)
        else:
            continue
        if not all(_linear_is_unmodified(getattr(module, name)) for name in _PROJECTION_NAMES):
            continue
        module.set_processor(replacement)
        installed += 1
    return installed
