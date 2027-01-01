"""Production Z-Image loading and a repeatable Turbo denoise workload for NVFP4 validation."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from itertools import chain, pairwise
from logging import getLogger
from pathlib import Path

import torch
from safetensors import safe_open

from invokeai.app.invocations.constants import LATENT_SCALE_FACTOR
from invokeai.app.services.config import InvokeAIAppConfig
from invokeai.backend.model_manager.configs.default_settings import MainModelDefaultSettings
from invokeai.backend.model_manager.configs.factory import ModelConfigFactory
from invokeai.backend.model_manager.configs.main import Main_Checkpoint_ZImage_Config
from invokeai.backend.model_manager.load.model_cache.model_cache import ModelCache
from invokeai.backend.model_manager.load.model_loaders.z_image import (
    ZImageCheckpointModel,
    _select_z_image_transformer_weights,
)
from invokeai.backend.model_manager.taxonomy import SubModelType, ZImageVariantType
from invokeai.backend.quantization.nvfp4 import (
    INPUT_SCALE_SUFFIXES,
    WEIGHT_SCALE_2_SUFFIX,
    NVFP4Linear,
    is_modelopt_nvfp4,
)
from invokeai.backend.rectified_flow.schedule_shift import time_shift
from invokeai.backend.util.devices import TorchDevice
from invokeai.backend.util.fp8 import get_model_compute_dtype

DENOISE_STEPS = 8


def _checkpoint_config(path: Path) -> tuple[Main_Checkpoint_ZImage_Config, bool]:
    if not path.is_file() or path.suffix != ".safetensors":
        raise ValueError("Expected a local single-file Z-Image Turbo .safetensors checkpoint")

    with safe_open(path, framework="pt", device="cpu") as source:
        keys = _select_z_image_transformer_weights({key: key for key in source.keys()})
        matrices = {}
        for key, original in keys.items():
            if key.endswith(".weight"):
                tensor = source.get_slice(original)
                if len(tensor.get_shape()) == 2:
                    matrices[key] = tensor.get_dtype()
        dtypes = set(matrices.values())
        packed_layers = {key.removesuffix(WEIGHT_SCALE_2_SUFFIX) for key in keys if key.endswith(WEIGHT_SCALE_2_SUFFIX)}
        if packed_layers:
            if (
                is_modelopt_nvfp4(source.metadata(), source.keys())
                or dtypes - {"BF16", "F16", "F32", "U8"}
                or {key for key, dtype in matrices.items() if dtype == "U8"}
                != {f"{layer}.weight" for layer in packed_layers}
                or any(not any(layer + suffix in keys for suffix in INPUT_SCALE_SUFFIXES) for layer in packed_layers)
            ):
                raise ValueError("Expected a Comfy NVFP4 checkpoint with static input scales on all packed layers")
        elif "BF16" not in dtypes or dtypes - {"BF16", "F32"}:
            raise ValueError("Expected a dense BF16 checkpoint or calibrated Comfy NVFP4")

    # Single-file identification checks the transformer family; Base shares Turbo's tensor geometry.
    config = ModelConfigFactory.from_model_on_disk(path, hash_algo="random", allow_unknown=False).config
    if not isinstance(config, Main_Checkpoint_ZImage_Config) or config.variant is not ZImageVariantType.Turbo:
        raise ValueError("Expected the Z-Image Turbo transformer checkpoint")
    calibrated = bool(packed_layers)
    storage = "default" if calibrated else "nvfp4"
    return config.model_copy(update={"default_settings": MainModelDefaultSettings(weight_storage=storage)}), calibrated


@contextmanager
def resident_transformer(
    checkpoint: Path, device: torch.device, *, size: int
) -> Iterator[tuple[torch.nn.Module, bool]]:
    """Lock the packed transformer on a qualified device for the full measurement."""
    checkpoint = checkpoint.resolve()
    model_config, calibrated = _checkpoint_config(checkpoint)
    if calibrated and size != 1024:
        raise ValueError("Calibrated Z-Image checkpoints require --size 1024")
    device = TorchDevice.normalize(device)
    previous_device = TorchDevice.get_session_device()
    app_config = InvokeAIAppConfig(device=str(device), precision="bfloat16", models_dir=checkpoint.parent)
    TorchDevice.set_session_device(device)
    try:
        cache = ModelCache(
            execution_device_working_mem_gb=app_config.device_working_mem_gb,
            enable_partial_loading=False,
            keep_ram_copy_of_weights=False,
            execution_device=device,
            shared_cpu_weights=None,
        )
        try:
            with (
                ZImageCheckpointModel(app_config, getLogger(__name__), cache)
                .load_model(model_config, SubModelType.Transformer)
                .model_on_device() as (_, model)
            ):
                if not isinstance(model, torch.nn.Module) or any(
                    tensor.device != device for tensor in chain(model.parameters(), model.buffers())
                ):
                    raise RuntimeError("Expected all transformer weights resident on the measured device")
                packed = [module for module in model.modules() if isinstance(module, NVFP4Linear)]
                if not packed or any(
                    (getattr(module, "input_scale", None) is not None) != calibrated for module in packed
                ):
                    raise RuntimeError("Loaded transformer did not preserve the expected packed NVFP4 calibration mode")
                if any(getattr(module, "_patches_and_weights", ()) for module in model.modules()):
                    raise RuntimeError("Expected an unpatched transformer")
                yield model, calibrated
        finally:
            cache.shutdown()
    finally:
        if previous_device is None:
            TorchDevice.clear_session_device()
        else:
            TorchDevice.set_session_device(previous_device)


def make_denoiser(
    model: torch.nn.Module, device: torch.device, *, size: int, tokens: int, seed: int
) -> Callable[[], tuple[torch.Tensor, ...]]:
    """Run eight Euler steps at CFG 1 with fixed noise and synthetic caption embeddings."""
    from invokeai.app.invocations.z_image.z_image_denoise import Z_IMAGE_SHIFT_FIT

    patch = 2
    if size <= 0 or size % (LATENT_SCALE_FACTOR * patch) or tokens <= 0:
        raise ValueError("Expected a positive image size divisible by 16 and a positive caption token count")
    latent_size = size // LATENT_SCALE_FACTOR
    dtype = get_model_compute_dtype(model)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    noise = torch.randn(
        (1, model.config.in_channels, latent_size, latent_size), dtype=torch.float32, device="cpu", generator=generator
    ).to(device=device, dtype=dtype)
    caption = torch.randn(
        (tokens, model.config.cap_feat_dim),
        dtype=dtype,
        device=device,
        generator=torch.Generator(device=device).manual_seed(seed),
    )
    shift = Z_IMAGE_SHIFT_FIT.shift((latent_size // patch) ** 2)
    sigmas = [1.0, *(time_shift(shift, 1.0 - i / DENOISE_STEPS) for i in range(1, DENOISE_STEPS)), 0.0]
    timesteps = torch.tensor([[1.0 - sigma] for sigma in sigmas[:-1]], dtype=dtype, device=device).unbind()
    schedule = tuple(zip(timesteps, (end - start for start, end in pairwise(sigmas)), strict=True))

    def denoise() -> tuple[torch.Tensor, ...]:
        latents = noise
        predictions = []
        for timestep, delta in schedule:
            prediction = model(x=[latents[0].unsqueeze(1)], t=timestep, cap_feats=[caption], return_dict=False)[0][0]
            predictions.append(prediction)
            # Z-Image negates the predicted velocity and accumulates each Euler step in FP32.
            velocity = -prediction.float().squeeze(1).unsqueeze(0)
            latents = (latents.float() + delta * velocity).to(dtype)
        return (*predictions, latents)

    return denoise
