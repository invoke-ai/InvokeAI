"""Guards for model call sites that bypass the usual NVFP4 linear calls."""

import sys
from collections.abc import Callable
from functools import wraps
from types import FunctionType

import torch

from invokeai.backend.model_manager.load.model_cache.torch_module_autocast.custom_modules.custom_dequantizing_linear import (
    CUSTOM_DEQUANTIZING_LINEAR_AUTOCAST_FORWARD,
    CUSTOM_NVFP4_LINEAR_FORWARD,
    CustomNVFP4Linear,
)
from invokeai.backend.quantization import nvfp4_matmul
from invokeai.backend.quantization.nvfp4 import NVFP4_LINEAR_CALL, NVFP4_LINEAR_FORWARD, NVFP4Linear

_MODULE_CALL_IMPL = torch.nn.Module._call_impl
_LOCAL_HOOKS = ("_forward_hooks", "_forward_pre_hooks", "_backward_hooks", "_backward_pre_hooks")
_GLOBAL_HOOKS = tuple(f"_global{name}" for name in _LOCAL_HOOKS)


def stock_method(owner: type, name: str) -> FunctionType | None:
    # Function attributes can be copied by functools.wraps, while the code keeps its origin.
    method = vars(owner).get(name)
    module = sys.modules.get(owner.__module__)
    if (
        isinstance(method, FunctionType)
        and module is not None
        and method.__globals__ is vars(module)
        and method.__code__.co_filename == getattr(module, "__file__", None)
        and method.__code__.co_qualname == f"{owner.__qualname__}.{name}"
    ):
        return method
    return None


def module_allows_grouping(module: torch.nn.Module, forward: Callable) -> bool:
    return (
        not module.training
        and getattr(module.forward, "__func__", None) is forward
        and "forward" not in module.__dict__
        and "__call__" not in module.__dict__
        and type(module).__call__ is NVFP4_LINEAR_CALL
        and getattr(module._call_impl, "__func__", None) is _MODULE_CALL_IMPL
        and module._compiled_call_impl is None
        and not any(getattr(module, name) for name in _LOCAL_HOOKS)
    )


def is_nvfp4_projection(module: torch.nn.Module, *, bias: bool) -> bool:
    return type(module) in (NVFP4Linear, CustomNVFP4Linear) and (module.bias is not None) == bias


def is_biasless_nvfp4(module: torch.nn.Module) -> bool:
    return is_nvfp4_projection(module, bias=False)


def image_group_is_profiled(
    x: torch.Tensor, modules: tuple[torch.nn.Module, ...], *, allow_calibrated: bool = False, bias: bool = False
) -> bool:
    first = modules[0]
    if torch.is_grad_enabled() or not is_nvfp4_projection(first, bias=bias):
        return False
    calibrated = getattr(first, "input_scale", None) is not None
    return (
        (allow_calibrated or not calibrated)
        and nvfp4_matmul.is_nvfp4_compute_enabled()
        and nvfp4_matmul.has_nvfp4_image_group_profile(
            x, first.out_features, len(modules), calibrated=calibrated, bias=bias
        )
        and all((getattr(module, "input_scale", None) is not None) == calibrated for module in modules[1:])
    )


def try_image_projections(x: torch.Tensor, modules: tuple[torch.nn.Module, ...], *, bias: bool = False):
    """Attempt a profiled group only while all bypassed linears still have their original behavior."""
    if any(getattr(torch.nn.modules.module, name) for name in _GLOBAL_HOOKS):
        return None
    for module in modules:
        if not is_nvfp4_projection(module, bias=bias):
            return None
        if type(module) is NVFP4Linear:
            if not module_allows_grouping(module, NVFP4_LINEAR_FORWARD):
                return None
        elif (
            not module_allows_grouping(module, CUSTOM_NVFP4_LINEAR_FORWARD)
            or "_autocast_forward" in module.__dict__
            or type(module)._autocast_forward is not CUSTOM_DEQUANTIZING_LINEAR_AUTOCAST_FORWARD
            or NVFP4Linear.forward is not NVFP4_LINEAR_FORWARD
            or module._patches_and_weights
        ):
            return None
    return nvfp4_matmul.try_nvfp4_projections(x, modules, report_replay=True)


class LiveAttentionProcessorCall:
    """Expose the callable that Diffusers should inspect and invoke for an installed processor."""

    def __init__(self, base: type, stock_call: FunctionType | None, grouped_call: FunctionType) -> None:
        self._base = base
        self._stock_call = stock_call
        self._grouped_call = wraps(stock_call)(grouped_call) if stock_call is not None else grouped_call

    def __set_name__(self, owner: type, name: str) -> None:
        self._owner = owner

    def __get__(self, processor, owner: type):
        # Attention.forward filters kwargs against processor.__call__ before invoking processor(...).
        if self._base.__call__ is not self._stock_call:
            return super(self._owner, owner if processor is None else processor).__call__
        return self._grouped_call.__get__(processor, owner)


class GroupedAttentionProjections:
    """Delegate to a built-in processor, sharing only its named, same-input projections."""

    def __init__(
        self, attn: torch.nn.Module, forward: Callable, names: tuple[str, ...], x: torch.Tensor, *, bias: bool = False
    ) -> None:
        self._attn = attn
        self._forward = forward
        self._names = names
        self._x = x
        self._bias = bias
        self._outputs: dict[str, torch.Tensor] = {}
        self._attempted = False
        self._replay = False

    def __getattr__(self, name: str):
        original = getattr(self._attn, name)
        if name not in self._names:
            return original

        def project(value: torch.Tensor) -> torch.Tensor:
            if not self._attempted:
                self._attempted = True
                if value is self._x and name == self._names[0] and module_allows_grouping(self._attn, self._forward):
                    modules = tuple(getattr(self._attn, key) for key in self._names)
                    result = try_image_projections(value, modules, bias=self._bias)
                    if isinstance(result, tuple):
                        self._outputs = dict(zip(self._names, result, strict=True))
                    elif result is nvfp4_matmul.NVFP4_PROJECTION_REPLAY:
                        self._replay = True
            if value is self._x and (output := self._outputs.pop(name, None)) is not None:
                return output
            if self._replay:
                with nvfp4_matmul.use_nvfp4_reference_strategy():
                    return original(value)
            return original(value)

        return project
