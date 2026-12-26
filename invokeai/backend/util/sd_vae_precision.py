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
from diffusers.models.autoencoders.autoencoder_kl import AutoencoderKL
from diffusers.models.autoencoders.autoencoder_tiny import AutoencoderTiny

from invokeai.app.services.config.config_default import get_config
from invokeai.backend.model_manager.taxonomy import ModelType
from invokeai.backend.util.devices import TorchDevice
from invokeai.backend.util.logging import InvokeAILogger
from invokeai.backend.working_memory import probe

if TYPE_CHECKING:
    from invokeai.backend.model_manager.load.load_base import LoadedModel

logger = InvokeAILogger.get_logger(__name__)

T = TypeVar("T")

_lock = threading.Lock()
_float16_unsafe: dict[str, int | None] = {}
"""The VAEs caught overflowing in float16, by model-config key, each with its own tile (`sd_vae_own_tile_size`)."""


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


def sd_vae_own_tile_size(vae: object) -> int | None:
    """The tile, in output pixels, an SD1/SDXL `vae` tiles by where the node's `tile_size` is 0: its config's
    `sample_size`, which `AutoencoderKL` sets its unpatched `tile_sample_min_size` to; the tiny autoencoder's is its own.
    None where that is no single size, which the node cannot run either."""
    if isinstance(vae, AutoencoderKL):
        size = vae.config.sample_size
    elif isinstance(vae, AutoencoderTiny):
        size = vae.tile_sample_min_size
    else:
        return None
    return size if isinstance(size, int) else None


def overflowed_in_float16(vae_key: str | None) -> bool:
    """Whether the VAE of this model-config key was caught overflowing in float16 since the server started."""
    with _lock:
        return vae_key in _float16_unsafe


def overflowed_vae_tile_size(vae_key: str) -> int | None:
    """The own tile of a VAE caught overflowing in float16; None for one that was not, or whose tile is not known."""
    with _lock:
        return _float16_unsafe.get(vae_key)


def replaces_float16(run_dtype_name: str) -> bool:
    """Whether a half-precision run in `run_dtype_name` (`fp16`, `bf16`, `fp32`) is not the float16 the setting asks for:
    the fallback of a VAE that overflowed. Not under `sd_vae_half_precision: bfloat16`, whose dtype is the configured
    one, overflow or not."""
    return get_config().sd_vae_half_precision == "float16" and run_dtype_name != "fp16"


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
    if overflowed_in_float16(vae_key) or get_config().sd_vae_half_precision == "bfloat16":
        return float16_fallback_dtype(device)
    return torch.float16


def raise_on_float16_overflow(output: torch.Tensor, run_dtype: torch.dtype) -> None:
    """Raise `Float16Overflow` when a float16 run produced a non-finite `output` (the raw VAE output, before any clamp
    or quantization hides it). Any other dtype passes: it is already the fallback, so a rerun could not do better."""
    if run_dtype == torch.float16 and not torch.isfinite(output).all():
        raise Float16Overflow


class Float16OverflowDuringCalibration(RuntimeError):
    """A VAE overflowed in float16 inside a working-memory calibration. The case was sized for float16 and the fallback
    can need far more, so it is not rerun: the item fails, and a new plan sizes the VAE in its fallback dtype."""


def run_with_float16_fallback(
    load: Callable[[], "LoadedModel"],
    operation: Literal["encode", "decode"],
    fp32: bool,
    attempt: Callable[["LoadedModel", torch.dtype], T],
) -> T:
    """Run `attempt(vae_info, run_dtype)`, a whole VAE operation including its estimate and working-memory window, on
    the VAE `load()` returns, in the dtype `sd_vae_run_dtype` gives, and once more in the fallback dtype when it raises
    `Float16Overflow`.

    Each attempt loads the VAE itself. The first one may have run it in a dtype narrower than it was cached in, and a
    model with no RAM copy to restore it from is dropped from the cache at its unlock
    (`ModelCache._restore_counted_dtypes`), with its weights rounded: the rerun must load it afresh. The first
    attempt's model is released before the rerun loads, so on a discrete GPU the dropped record's copy in VRAM is gone
    when the new one is placed; a caller must not hold the model it loaded across this call either.

    The VAE is remembered as float16-unsafe (when its config has a key), so later runs start in the fallback; the rerun
    goes straight to it either way. One warning per VAE per process.

    Inside a working-memory calibration (`probe.current_scope`) there is no rerun: a case is sized for the dtype it
    starts in, and the fallback can need several times the memory (bf16 on MIOpen under Windows), which no budget
    covered. The VAE is remembered and the node raises `Float16OverflowDuringCalibration`; the failed node's windows are
    invalid, and the next plan sizes the VAE in the fallback.
    """
    vae_info = load()
    config = vae_info.config
    vae_key = config.key if config is not None else None
    name = config.name if config is not None else "unnamed"
    is_main = config is not None and config.type == ModelType.Main
    device = vae_info.compute_device
    # Read while the model is at hand: the memo keeps it for who prices the fallback without loading the VAE.
    own_tile = sd_vae_own_tile_size(getattr(vae_info, "model", None))
    try:
        return attempt(vae_info, sd_vae_run_dtype(operation, fp32, device, vae_key))
    except Float16Overflow:
        pass
    # The exception, and with it the failed attempt's frames, is gone now; this was the last reference to the model.
    del vae_info, config
    fallback = float16_fallback_dtype(device)
    with _lock:
        first_time = vae_key is None or vae_key not in _float16_unsafe
        if vae_key is not None:
            _float16_unsafe[vae_key] = own_tile
    owner = f"The VAE of '{name}'" if is_main else f"The VAE '{name}'"
    fallback_name = str(fallback).removeprefix("torch.")
    if probe.current_scope() is not None:
        message = (
            f"{owner} overflowed in float16 during a working-memory calibration. It runs in {fallback_name} from now "
            "on, which this case was not sized for, so it was not rerun and its measurement is dropped. Plan the "
            "calibration again."
        )
        logger.warning(message)
        raise Float16OverflowDuringCalibration(message)
    if first_time:
        later = (
            "It runs in the same dtype from now on, until InvokeAI restarts. "
            if vae_key is not None
            else "Its runs are not remembered, so each one repeats the failed attempt. "
        )
        logger.warning(
            f"{owner} overflowed in float16 (its output is not finite) and was rerun in {fallback_name}. {later}Set "
            "`sd_vae_half_precision: bfloat16` in invokeai.yaml to skip the failed float16 attempt."
        )
    return attempt(load(), fallback)
