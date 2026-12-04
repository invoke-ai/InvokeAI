"""Which dtype the SD1/SDXL VAE nodes run in, and the fallback when float16 overflows.

Some SD1/SDXL VAEs overflow in float16: their output holds inf/NaN, which decodes to a black image. bfloat16 has
float32's range, so that overflow does not happen, with float16's memory use (on NVIDIA). The server's
`sd_vae_half_precision` picks the half-precision dtype. Whatever it says, a VAE caught overflowing in float16 is
remembered here as float16-unsafe and runs in the fallback dtype from then on.

`run_with_float16_fallback` decides the dtype of each attempt exactly once, from the setting and the memo, and hands it
to the node's attempt, which prices that dtype (`estimate_vae_working_memory_sd15_sdxl`) and runs the VAE in it. Nothing
else reads the setting or the memo, so a VAE another worker memoizes in the middle of an attempt cannot make the
estimate and the run disagree. The fallback is a rerun of the whole attempt, not a retry inside its working-memory
window: the rerun prices its own dtype and takes a fresh window, so a fallback that costs more than float16 (float32
where the device has no bfloat16) reserves what it needs.
"""

import threading
from collections.abc import Callable
from typing import TYPE_CHECKING, Literal, TypeVar

import torch

from invokeai.app.services.config.config_default import get_config
from invokeai.backend.model_manager.taxonomy import ModelType
from invokeai.backend.util.devices import TorchDevice
from invokeai.backend.util.logging import InvokeAILogger

if TYPE_CHECKING:
    from invokeai.backend.model_manager.load.load_base import LoadedModel

logger = InvokeAILogger.get_logger(__name__)

T = TypeVar("T")

_lock = threading.Lock()
_float16_unsafe: set[str] = set()


class Float16Overflow(Exception):
    """A float16 VAE run produced a non-finite output."""


def float16_fallback_dtype(device: torch.device) -> torch.dtype:
    """What a VAE runs in instead of float16 on `device`: bfloat16 where the device has it, float32 otherwise
    (`TorchDevice.dtype_avoiding_float16`). float32 on the CPU, where bfloat16 is emulated and slow, and on a CUDA
    device whose hardware has no bfloat16 (before Ampere), where its convolutions are emulated or missing."""
    if device.type == "cpu":
        return torch.float32
    dtype = TorchDevice.dtype_avoiding_float16(torch.float16, device)
    # The VAE's own device, not the current one: a box may mix an Ampere card with an older one.
    if dtype == torch.bfloat16 and device.type == "cuda" and torch.cuda.get_device_capability(device)[0] < 8:
        return torch.float32
    return dtype


def sd_vae_run_dtype(
    operation: Literal["encode", "decode"], fp32: bool, device: torch.device, vae_key: str | None = None
) -> torch.dtype:
    """The dtype an SD1/SDXL VAE operation starts in: fp32 when the node asks for it, and for a decode on the CPU.
    Otherwise the half precision of the server's `sd_vae_half_precision`: fp16 by default, or `float16_fallback_dtype`,
    on every GPU and for every `precision`. A VAE already caught overflowing in fp16, identified by its model-config key
    `vae_key`, takes that fallback whatever the setting says. The cached VAE's own dtype says nothing about it: it is
    the one the VAE was loaded in, which the model cache returns it to when the node's lock ends.
    """
    if fp32 or (operation == "decode" and device.type == "cpu"):
        return torch.float32
    with _lock:
        unsafe = vae_key in _float16_unsafe
    if unsafe or get_config().sd_vae_half_precision == "bfloat16":
        return float16_fallback_dtype(device)
    return torch.float16


def raise_on_float16_overflow(output: torch.Tensor, run_dtype: torch.dtype) -> None:
    """Raise `Float16Overflow` when a float16 run produced a non-finite `output` (the raw VAE output, before any clamp
    or quantization hides it). Any other dtype passes: it is already the fallback, so a rerun could not do better."""
    if run_dtype == torch.float16 and not torch.isfinite(output).all():
        raise Float16Overflow


def run_with_float16_fallback(
    vae_info: "LoadedModel",
    operation: Literal["encode", "decode"],
    fp32: bool,
    attempt: Callable[[torch.dtype], T],
) -> T:
    """Run `attempt(run_dtype)`, a whole VAE operation including its estimate and working-memory window, in the dtype
    `sd_vae_run_dtype` gives, and once more in the fallback dtype when it raises `Float16Overflow`.

    The VAE is remembered as float16-unsafe (when its config has a key), so later runs start in the fallback; the rerun
    goes straight to it either way. One warning per VAE per process. The rerun starts after the failed attempt's frame
    is gone, so its GPU tensors are freed first.
    """
    config = vae_info.config
    vae_key = config.key if config is not None else None
    device = vae_info.compute_device
    try:
        return attempt(sd_vae_run_dtype(operation, fp32, device, vae_key))
    except Float16Overflow:
        pass
    fallback = float16_fallback_dtype(device)
    with _lock:
        first_time = vae_key is None or vae_key not in _float16_unsafe
        if vae_key is not None:
            _float16_unsafe.add(vae_key)
    if first_time:
        name = config.name if config is not None else "unnamed"
        owner = f"The VAE of '{name}'" if config is not None and config.type == ModelType.Main else f"The VAE '{name}'"
        later = (
            "It runs in the same dtype from now on, until InvokeAI restarts. "
            if vae_key is not None
            else "Its runs are not remembered, so each one repeats the failed attempt. "
        )
        logger.warning(
            f"{owner} overflowed in float16 (its output is not finite) and was rerun in "
            f"{str(fallback).removeprefix('torch.')}. {later}Set `sd_vae_half_precision: bfloat16` in invokeai.yaml to "
            "skip the failed float16 attempt."
        )
    return attempt(fallback)
