# SPDX-License-Identifier: Apache-2.0
"""Decode pipeline for the vendored PiD (Pixel Diffusion Decoder).

This module bridges between InvokeAI's model-manager-loaded PiD checkpoints
(state dicts produced by `model_loaders/pid_decoder.py`) and the underlying
`PidNet` super-resolution network. It deliberately reimplements the small
sampling loop from `PidDistillModel.generate_samples_from_batch` (upstream
`pid/_src/models/pid_distill_model.py`) so the wrapper stays free of the
upstream's CUDA-only, distributed-training-flavoured init paths and can be
driven entirely by InvokeAI's per-call device / dtype choices.

Hyperparameters were extracted from PiD's `pid_sr4x` base net config and
the per-backbone experiment overrides (NVIDIA's upstream `pid/_src/configs/`,
not vendored here — only the values needed at inference). See
`shared_config.py` and `experiment/{flux,flux2,sd3}.py` in the upstream
repository for the source of truth; the PiD v1.5 deltas come from
`common/defaults/net.py` (`PID_SR4X_V1PT5`) and `experiment_2kto4k_v1pt5/`.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from contextlib import nullcontext
from dataclasses import dataclass, field
from functools import lru_cache
from types import MappingProxyType
from typing import Any, Optional

import torch
from einops import rearrange
from torch import Tensor

from invokeai.app.services.session_processor.session_processor_common import CanceledException
from invokeai.backend.model_manager.taxonomy import BaseModelType
from invokeai.backend.pid._src.networks.pid_net import PidNet
from invokeai.backend.pid.state_dict_utils import PID_VERSION_BY_LQ_HIDDEN_DIM, PiDVersion
from invokeai.backend.quantization.dequantizing_linear import peak_dequant_transient_bytes
from invokeai.backend.quantization.int8_convrot import (
    extract_int8_convrot_markers,
    reject_foreign_quantization_scales,
    reject_unmarked_int8_weights,
    split_int8_convrot_layers,
    swap_in_int8_linears,
)
from invokeai.backend.util.devices import TorchDevice
from invokeai.backend.util.logging import InvokeAILogger
from invokeai.backend.util.ram import HostMemoryReserver
from invokeai.backend.util.state_dict_loading import log_unexpected_keys

_PID_ACTIVATION_CHUNK_SIZE = 1024

# ---------------------------------------------------------------------------
# Network hyperparameters per backbone
# ---------------------------------------------------------------------------

# `pid_sr4x` base config (defaults/model_pid.py upstream) plus the shared
# `_common_model_overrides` net dict (experiment/shared_config.py upstream).
_PID_SR4X_BASE: dict = {
    # T2I backbone (PixDiT_T2I args)
    "in_channels": 3,
    "num_groups": 24,
    "hidden_size": 1536,
    "pixel_hidden_size": 16,
    "pixel_attn_hidden_size": 1152,
    "pixel_num_groups": 16,
    "patch_depth": 14,
    "pixel_depth": 2,
    "patch_size": 16,
    "txt_embed_dim": 2304,  # Gemma-2-2b-it hidden size
    "txt_max_length": 300,
    "use_text_rope": True,
    "text_rope_theta": 10000.0,
    "rope_mode": "ntk_aware",
    "rope_ref_h": 1024,
    "rope_ref_w": 1024,
    "repa_encoder_index": -1,  # REPA disabled at inference
    # SR / LQ branch
    "lq_inject_mode": "controlnet",
    "lq_in_channels": 0,
    "lq_hidden_dim": 512,
    "lq_gate_type": "sigma_aware_per_token_per_dim",
    "lq_interval": 2,  # overridden by shared_config
    "sr_scale": 4,
    "pit_lq_inject": False,
}

# Per-backbone net deltas (mirrors upstream experiment/{name}.py).
_PER_BACKBONE: dict[BaseModelType, dict] = {
    BaseModelType.Flux: {
        "lq_latent_channels": 16,
        "latent_spatial_down_factor": 8,
    },
    BaseModelType.Flux2: {
        "lq_latent_channels": 128,
        "latent_spatial_down_factor": 16,
    },
    BaseModelType.StableDiffusion3: {
        "lq_latent_channels": 16,
        "latent_spatial_down_factor": 8,
    },
    BaseModelType.StableDiffusionXL: {
        "lq_latent_channels": 4,
        "latent_spatial_down_factor": 8,
    },
    BaseModelType.QwenImage: {
        "lq_latent_channels": 16,
        "latent_spatial_down_factor": 8,
    },
}

# PiD v1.5 net deltas over the v1 base (upstream `PID_SR4X_V1PT5` in configs/common/defaults/net.py). Upstream also
# enables `lq_aux_rgb_head`, a training-only reconstruction head the released checkpoints do not carry.
_V1_5_NET_DELTAS: dict = {
    "lq_hidden_dim": 1024,
    "lq_gate_type": "sigma_aware_per_token",
    "lq_conv_padding_mode": "replicate",
    "pit_lq_inject": True,
    "rope_ref_h": 2048,
    "rope_ref_w": 2048,
}

# The backbones NVIDIA released v1.5 decoders for, with their own deltas (upstream `PID_SR4X_V1PT5_FOR_FLUX2`).
_V1_5_PER_BACKBONE: dict[BaseModelType, dict] = {
    BaseModelType.Flux: {},
    BaseModelType.Flux2: {"lq_latent_unpatchify_factor": 2},
    BaseModelType.QwenImage: {},
}

# Distilled-student schedule (`student_t_list` from shared_config).
_STUDENT_T_LIST: list[float] = [0.999, 0.866, 0.634, 0.342, 0.0]

# Flow-matching timescale that maps the [0,1] schedule to the network's
# expected timestep range.
_FM_TIMESCALE: float = 1000.0

# Caption pre-processing constants from PiD's `shared_config.py`. The model
# was trained with these strings prepended; using anything else degrades
# quality. See `_encode_text_raw` in the upstream pixeldit_model.py.
PID_CHI_PROMPT: str = "\n".join(
    [
        'Given a user prompt, generate an "Enhanced prompt" that provides detailed visual descriptions suitable for image generation. Evaluate the level of detail in the user prompt:',
        "- If the prompt is simple, focus on adding specifics about colors, shapes, sizes, textures, and spatial relationships to create vivid and concrete scenes.",
        "- If the prompt is already detailed, refine and enhance the existing details slightly without overcomplicating.",
        "Here are examples of how to transform or refine prompts:",
        "- User Prompt: A cat sleeping -> Enhanced: A small, fluffy white cat curled up in a round shape, sleeping peacefully on a warm sunny windowsill, surrounded by pots of blooming red flowers.",
        "- User Prompt: A busy city street -> Enhanced: A bustling city street scene at dusk, featuring glowing street lamps, a diverse crowd of people in colorful clothing, and a double-decker bus passing by towering glass skyscrapers.",
        "Please generate only the enhanced description for the prompt below and avoid including any additional commentary or evaluations:",
        "User Prompt: ",
    ]
)
PID_NEGATIVE_PROMPT: str = (
    "low quality, worst quality, over-saturated, three legs, six fingers, cartoon, anime, "
    "cgi, low res, blurry, deformed, distortion, duplicated limbs, plastic skin, jpeg artifacts, "
    "watermark"
)
PID_MODEL_MAX_LENGTH: int = 300


# Working-memory estimate for the PiD decode, mirroring `estimate_vae_working_memory_*` (see #8414).
# PiD runs a multi-step pixel-diffusion in float32 at the full super-resolved output resolution, so its peak
# activation memory scales with the total OUTPUT pixel count across the batch.
#
# The estimate is the headroom the cache keeps free for the decode, and so also what evicts the main transformer:
# the decode nodes offload only the Gemma encoder, and the cache offloads exactly as much of every other model as
# this reservation leaves no room for. Too low, and the main transformer stays resident into the decode's peak —
# on Windows the driver then spills to shared memory instead of raising OOM, so the allocator never frees its pool
# and the decode crawls. Too high, and PidNet partial-loads onto the CPU on small cards.
#
# Calibrated to what the decode takes off the device — peak (total - free) from cudaMemGetInfo, polled every 5 ms,
# over a baseline taken after empty_cache() with PidNet resident — not to torch.cuda.max_memory_allocated: the
# allocator's pool and fragmentation sit 25-30% (cudaMallocAsync) to 60-75% (native) above the tensors themselves,
# and that memory is just as unavailable to the cache's models. Measured on an RTX 4090 under Windows, FLUX latent,
# 4 steps, B=1; the max of a v1 and a v1.5 decoder (neither generation is consistently larger once the allocator is
# counted), in GiB:
#
#                       chunked (pid_memory_optimization)        unchunked
#   output px           1024   2048   3072   4096                1024   2048   3072
#   cudaMallocAsync     0.77   2.49   5.89  10.24                1.33   5.17  12.18
#   native              0.81   3.20   7.11  13.19                1.43   5.70  13.36
#
# With U = out_h * out_w * 4 bytes, each formula below keeps about 0.4-0.9 GiB over those peaks from 2048px up. The
# fixed term is the chunk working set (constant because `_PID_ACTIVATION_CHUNK_SIZE` is fixed). Unchunked 4096px
# (only reachable on 32 GB cards) is extrapolated. The cudaMallocAsync calibration applies to CUDA builds only, where
# it was measured; `native` stands for everything else — expandable segments (unsupported on Windows, so unmeasured),
# ROCm, XPU, MPS — since it is the worst case measured, and an unmeasured allocator must err towards reserving too
# much.
@dataclass(frozen=True)
class _PiDWorkingMemoryCalibration:
    unchunked_per_output_byte: int
    chunked_per_output_byte: int
    chunked_fixed_bytes: int = 224 * 2**20


_PID_WORKING_MEMORY_CUDA_MALLOC_ASYNC = _PiDWorkingMemoryCalibration(
    unchunked_per_output_byte=360, chunked_per_output_byte=175
)
_PID_WORKING_MEMORY_NATIVE = _PiDWorkingMemoryCalibration(unchunked_per_output_byte=395, chunked_per_output_byte=215)


def _pid_working_memory_calibration() -> _PiDWorkingMemoryCalibration:
    """The calibration for the allocator the decode will run under."""
    if (
        TorchDevice.choose_torch_device().type == "cuda"
        and torch.version.hip is None
        and torch.cuda.get_allocator_backend() == "cudaMallocAsync"
    ):
        return _PID_WORKING_MEMORY_CUDA_MALLOC_ASYNC
    return _PID_WORKING_MEMORY_NATIVE


def estimate_pid_decode_working_memory(
    latent: Tensor,
    backbone: BaseModelType,
    pid_memory_optimization: bool = False,
    pid_net: torch.nn.Module | None = None,
) -> int:
    """Estimate the working memory in bytes for a PiD decode of *latent* by *pid_net*.

    The activations, plus — for an `int8_tensorwise` decoder — the weight its largest int8 Linear dequantizes per
    forward, which the model's resident size does not cover. That weight materializes in the input's dtype, float32
    at most. Returns 0 for unsupported backbones so callers fall back to the cache's default reservation.
    """
    activations = _estimate_pid_activation_memory(latent, backbone, pid_memory_optimization)
    if activations == 0 or pid_net is None:
        return activations
    return activations + peak_dequant_transient_bytes(pid_net, torch.float32)


def _estimate_pid_activation_memory(
    latent: Tensor,
    backbone: BaseModelType,
    pid_memory_optimization: bool = False,
) -> int:
    """Estimate the activation working memory in bytes for a PiD decode of *latent*.

    Each decoded image is ``latent_spatial * sr_scale * latent_spatial_down_factor`` pixels per side. PidNet
    runs in float32 (see ``model_loaders/pid_decoder.py``), so the element size is 4 bytes. The per-pixel term
    covers every image in the latent batch. Returns 0 for unsupported backbones so callers fall back to the cache's
    default working-memory reservation.

    ``pid_memory_optimization`` must mirror the flag passed to :class:`PiDDecodeConfig` for the same decode -
    otherwise the cache reserves headroom for a peak that will not happen.
    """
    per_backbone = _PER_BACKBONE.get(backbone)
    if per_backbone is None:
        return 0
    total_up = int(_PID_SR4X_BASE["sr_scale"]) * int(per_backbone["latent_spatial_down_factor"])
    out_h = int(latent.shape[-2]) * total_up
    out_w = int(latent.shape[-1]) * total_up
    element_size = 4  # PidNet runs in float32 (see model_loaders/pid_decoder.py)
    batch_size = int(latent.shape[0])
    output_bytes = batch_size * out_h * out_w * element_size
    calibration = _pid_working_memory_calibration()
    unoptimized = output_bytes * calibration.unchunked_per_output_byte
    if not pid_memory_optimization:
        return unoptimized
    patch_size = int(_PID_SR4X_BASE["patch_size"])
    patch_tokens = batch_size * (out_h // patch_size) * (out_w // patch_size)
    if patch_tokens <= _PID_ACTIVATION_CHUNK_SIZE:
        # The pixel blocks take the unchunked path at and below the threshold.
        return unoptimized
    chunked = output_bytes * calibration.chunked_per_output_byte + calibration.chunked_fixed_bytes
    # The fixed term makes the calibrated chunked formula temporarily greater than the unoptimized
    # formula just after chunking engages. Keep the unoptimized estimate until the formulas cross;
    # after that point the chunked estimate is the lower (optimized) reservation.
    return min(chunked, unoptimized)


def build_pid_net(backbone: BaseModelType, version: PiDVersion = PiDVersion.V1) -> PidNet:
    """Build an uninitialised PidNet of the right shape for *backbone* and decoder *version*.

    The returned network is on CPU and in float32; the caller is responsible
    for casting it to the desired dtype/device before loading weights.
    """
    if backbone not in _PER_BACKBONE:
        raise ValueError(
            f"PiD decoder backbone {backbone!r} is not supported. Expected one of: {list(_PER_BACKBONE.keys())}."
        )
    kwargs = {**_PID_SR4X_BASE, **_PER_BACKBONE[backbone]}
    if version is PiDVersion.V1_5:
        if backbone not in _V1_5_PER_BACKBONE:
            raise ValueError(
                f"PiD v1.5 decoder backbone {backbone!r} is not supported. Expected one of: "
                f"{list(_V1_5_PER_BACKBONE.keys())}."
            )
        kwargs |= {**_V1_5_NET_DELTAS, **_V1_5_PER_BACKBONE[backbone]}
    return PidNet(**kwargs)


# The one PidNet parameter whose shape depends on the backbone: a Conv2d whose in-channels are the
# backbone's latent channel count as the projection takes it (4 SDXL / 16 FLUX.1, SD3, Qwen-Image /
# 128 FLUX.2, unpatchified to 32 in v1.5). Within a generation every other parameter is name- and
# shape-identical across its backbones, which is what lets model identification hold a checkpoint to
# one contract before it knows which backbone the checkpoint is for. Its dim 0 names the generation.
BACKBONE_DISCRIMINATOR_KEY = "lq_proj.latent_proj.0.weight"

# The backbone the contract is probed from. Any of the five would do — see the docstring below.
_KEY_CONTRACT_BACKBONE = BaseModelType.Flux


@lru_cache(maxsize=None)
def required_pid_net_shapes(
    backbone: BaseModelType = _KEY_CONTRACT_BACKBONE, version: PiDVersion = PiDVersion.V1
) -> Mapping[str, tuple[int, ...]]:
    """Every parameter a *version* `PidNet` expects, mapped to its shape.

    This is the contract `load_pid_decoder` enforces — set equality on the keys, plus the shape
    agreement `load_state_dict` demands — so model identification can accept precisely the files the
    loader accepts rather than a superset it will later refuse. Checking a subset is not a milder
    version of the same thing: loaders run under `skip_torch_weight_init()`, so a weight the
    checkpoint does not supply is uninitialised memory rather than a default.

    Derived from the vendored network itself instead of a hand-written list, and built on the meta
    device inside a forked RNG state. Meta construction allocates nothing (~0.3 MB, ~250 ms once per
    process, cached); the fork is the belt to those braces, since it holds regardless of what the
    vendored constructors do. Identification must not advance the global RNG — an install would
    otherwise shift the seedless stream by an amount that depends on how many candidate files were
    probed, making later unseeded randomness depend on install order.

    ``backbone`` exists for the tests, which pin that within a generation the key set is identical
    across its backbones and that `BACKBONE_DISCRIMINATOR_KEY` is the only shape that varies.
    Identification itself must use the default backbone: it has to validate a checkpoint *before* it
    can know the backbone, since the backbone is read from one of the weights the contract is there to
    require. It does pass ``version``, read off that weight's width, which no backbone varies.
    """
    with torch.random.fork_rng(devices=[]), torch.device("meta"):
        net = build_pid_net(backbone, version)
    return MappingProxyType({k: tuple(v.shape) for k, v in net.state_dict().items()})


def pid_autocast_dtype(device: torch.device) -> torch.dtype | None:
    return torch.bfloat16 if device.type == "cuda" else None


def _pid_linear_input_dtype(path: str, autocast_dtype: torch.dtype) -> torch.dtype:
    """Track the inputs in PidNet's latent decode. FP32 norms and LQ gate residuals promote back to FP32.

    INT8 scales in the incoming activation dtype before the matmul's own autocast.
    """
    section, _, indexed_path = path.partition(".")
    _, _, projection = indexed_path.partition(".")
    if section == "patch_blocks":
        reduced = projection in {
            "adaLN_modulation_img.0",
            "adaLN_modulation_txt.0",
            "attn.proj_x",
            "attn.proj_y",
            "mlp_x.w2",
            "mlp_y.w2",
        }
    elif section == "pixel_blocks":
        reduced = projection in {"attn.qkv", "attn.proj", "expand_from_attn", "mlp.fc2"}
    else:
        reduced = path in {
            "t_embedder.mlp.2",
            "lq_proj.pit_head",
            "lq_proj.gate_modules.0.content_proj",
        } or path.startswith("lq_proj.output_heads.")
    return autocast_dtype if reduced else torch.float32


def load_pid_decoder(
    state_dict: dict[Any, Tensor],
    backbone: BaseModelType,
    *,
    header_layers: Mapping[str, Any] | None = None,
    autocast_dtype: torch.dtype | None = None,
    reserve: HostMemoryReserver | None = None,
) -> PidNet:
    """Instantiate a PidNet for *backbone* and populate it with *state_dict*.

    The state dict is expected to be the model-manager loader's output, i.e.
    already stripped of the `net.` prefix used by NVIDIA's distill model
    serialisation. The decoder generation is read off the latent projection's
    width; a state dict that names none is built as v1, so a truncated or
    malformed file still reaches the key reports below. The caller still owns
    dtype/device placement of the returned net. Pass its decode autocast dtype
    to check the INT8 scales at the width used by each retained Linear.
    """
    discriminator_shape = getattr(state_dict.get(BACKBONE_DISCRIMINATOR_KEY), "shape", None)
    version = (
        PID_VERSION_BY_LQ_HIDDEN_DIM.get(discriminator_shape[0], PiDVersion.V1)
        if discriminator_shape
        else PiDVersion.V1
    )
    net = build_pid_net(backbone, version)

    # A `.pth` unpickles to whatever it contains, and a bare (un-prefixed) checkpoint reaches here
    # with its keys untouched — see `strip_net_prefix`. `nn.Module.load_state_dict` calls
    # `.startswith()` on every key, so a non-string one raises AttributeError from inside torch
    # before any of the reporting below runs. Reject it here instead, so a malformed checkpoint gets
    # the same kind of message as every other unusable one.
    if not_strings := sorted((k for k in state_dict if not isinstance(k, str)), key=str):
        raise RuntimeError(
            f"PiD checkpoint has {len(not_strings)} keys that are not strings and so cannot name a "
            f"PidNet parameter: {not_strings[:5]}"
            + (f" (+ {len(not_strings) - 5} more)" if len(not_strings) > 5 else "")
        )

    # Comfy-Org's `int8_tensorwise` builds keep their marked Linears int8. Each becomes an `Int8ConvrotLinear`
    # whose `weight`/`weight_scale` buffers the load below fills with the stored tensors, so the contract's keys
    # still match; the markers are taken out of *state_dict*. The dense tensors reach the float32 parameters
    # through `load_state_dict`'s own copy.
    int8_markers = extract_int8_convrot_markers(state_dict, header_layers=header_layers, allow_header_only=False)
    reject_unmarked_int8_weights(state_dict, int8_markers, "PiD")
    # Outside the branch, like the check above it and for the same reason. A scale from another
    # scheme would have its weight copied into a float32 parameter unscaled -- off by
    # `1/weight_scale` -- and the orphaned key would vanish into the `strict=False` load below,
    # reported at DEBUG. Inside the branch this only covered a *mixed* repack; a checkpoint that is
    # purely scaled fp8 has no int8 marker at all, so it never reached the check that exists for it.
    reject_foreign_quantization_scales(state_dict, int8_markers, "PiD", net)
    if int8_markers:
        # Widened tensors are copied into float32 parameters. Packed tensors take the width of their input.
        packed = split_int8_convrot_layers(state_dict, int8_markers, torch.float32, model=net, architecture="PiD")
        streams: dict[torch.dtype | None, dict[str, dict[str, Any]]] = {}
        for path, marker in packed.items():
            dtype = _pid_linear_input_dtype(path, autocast_dtype) if autocast_dtype is not None else None
            streams.setdefault(dtype, {})[path] = marker
        for dtype, layers in streams.items():
            swap_in_int8_linears(
                net,
                state_dict,
                layers,
                dtype=dtype,
                autocast_dtype=autocast_dtype if dtype is torch.float32 else None,
                reserve=reserve,
                architecture="PiD",
            )

    # strict=False so we can report missing and unexpected keys separately. Missing keys are fatal:
    # the model cache builds loaders under `skip_torch_weight_init()`, which no-ops every
    # `reset_parameters()`, so a key the checkpoint does not supply is left as uninitialised memory
    # rather than a sane default — a partial checkpoint would decode to garbage / NaNs instead of
    # failing. Unexpected keys are exporter noise and are only logged (see `log_unexpected_keys`).
    missing, unexpected = net.load_state_dict(state_dict, strict=False)
    log_unexpected_keys("PiD checkpoint", unexpected)
    if missing:
        lq = [k for k in missing if k.startswith("lq_proj.")]
        detail = (
            " (the LQ projection is incomplete — this looks like a base PixDiT_T2I checkpoint rather than a "
            "PiD super-resolution decoder)"
            if lq and len(lq) == len(missing)
            else ""
        )
        raise RuntimeError(
            f"PiD checkpoint is missing {len(missing)} keys required by PidNet{detail}: {missing[:5]}"
            + (f" (+ {len(missing) - 5} more)" if len(missing) > 5 else "")
        )
    return net


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------


def _get_t_list(device: torch.device, *, num_steps: Optional[int] = None) -> Tensor:
    """Distill-student sigma schedule.

    When *num_steps* differs from the trained 4 steps, linearly sub-sample
    the canonical 5-point list (mirrors `PidDistillModel._get_t_list`).
    """
    full = torch.tensor(_STUDENT_T_LIST, device=device, dtype=torch.float32)
    if num_steps is None or num_steps == 4:
        t = full
    else:
        idx = torch.linspace(0, len(full) - 1, num_steps + 1).round().long()
        t = full[idx]
    assert abs(t[-1].item()) < 1e-6, "t_list must end at 0"
    # The student schedule has only 4 transitions (a 5-point list). Sub-sampling to more
    # than 4 steps rounds distinct linspace indices onto the same point, yielding duplicate
    # timesteps that _student_sample_loop would waste a full network forward on (and which
    # degrade rather than refine the output). Callers cap num_steps at 4; raise (not assert, so the
    # guard survives `python -O`) if an invalid step count ever produces a non-strictly-decreasing schedule.
    if t.numel() >= 2 and not bool((t[1:] < t[:-1]).all()):
        raise ValueError(
            f"PiD student schedule for num_steps={num_steps} is not strictly decreasing (got {t.tolist()}); "
            "the schedule has only 4 transitions, so num_steps must be between 1 and 4."
        )
    return t


def _velocity_to_x0(x_t: Tensor, net_output: Tensor, t: Tensor, *, pid_memory_optimization: bool = False) -> Tensor:
    """Convert the network's velocity prediction back to x0 at time *t*.

    The optimized branch is a genuine precision reduction, not just a cheaper spelling, so it is worth
    being explicit about what it buys. Measured on an RTX 4090 (B=1, 3xHxW, ``x_t`` fp32 / ``net_output``
    bf16), transient peak for this call alone:

    ======  ==========  ==============  ==============
    size    fp64 (dflt)  fused fp64      fused fp32
    ======  ==========  ==============  ==============
    1024px  72 MiB      72 MiB          24 MiB
    2048px  288 MiB     288 MiB         96 MiB
    ======  ==========  ==============  ==============

    Fusing the multiply-subtract in fp64 is bit-identical to the default expression but frees nothing,
    so the 192 MiB at 2048px is bought entirely with precision: ``max|diff| = 4.8e-07`` per call against
    the fp64 result. That is ~8.6% of the 2.2 GiB the flag saves overall, and the 4-step SDE sampler
    amplifies the per-call error into a visible-in-numbers-only image delta (see the tolerance contract
    in ``tests/backend/pid/test_pid_chunked_equivalence.py``). It stays under the same flag because a
    user who opted into "trade quality for VRAM" wants both parts; it is documented here, in the setting
    description and in the docs so nobody has to rediscover that this option is not output-preserving.
    """
    s = [x_t.shape[0]] + [1] * (x_t.ndim - 1)
    if pid_memory_optimization:
        t_shaped = t.float().view(*s)
        return torch.addcmul(x_t.float(), net_output.float(), t_shaped, value=-1).to(x_t.dtype)
    t_shaped = t.double().view(*s)
    return (x_t.double() - t_shaped * net_output.double()).to(x_t.dtype)


@torch.no_grad()
def _student_sample_loop(
    net: PidNet,
    *,
    noise: Tensor,
    t_list: Tensor,
    caption_embs: Tensor,
    caption_mask: Optional[Tensor],
    lq_latent: Optional[Tensor],
    degrade_sigma: Tensor,
    sample_type: str = "sde",
    autocast_dtype: Optional[torch.dtype] = None,
    generator: Optional[torch.Generator] = None,
    pid_memory_optimization: bool = False,
    is_canceled: Callable[[], bool] | None = None,
) -> Tensor:
    """Few-step distilled sampler.

    Mirrors `PidDistillModel._student_sample_loop` — the only mode supported
    here is "sde" (the default for the released res2k_sr4x checkpoints).

    ``autocast_dtype`` mirrors PiD's training-time precision config (bf16):
    the parameters can stay in float32 but cosines / RoPE tensors created
    inside the forward must be cast on the fly. Set to ``None`` to disable.

    ``is_canceled`` is polled before every network forward and once after the
    last; a True return raises ``CanceledException``. A decode canceled during
    its final forward therefore returns nothing, as a denoise does when its
    last step callback sees the cancel.
    """

    def raise_if_canceled() -> None:
        if is_canceled is not None and is_canceled():
            raise CanceledException

    batch_size = noise.shape[0]
    x = noise
    autocast_ctx = (
        torch.autocast(noise.device.type, dtype=autocast_dtype)
        if autocast_dtype is not None and noise.device.type == "cuda"
        else nullcontext()
    )
    for t_cur, t_next in zip(t_list[:-1], t_list[1:], strict=True):
        # Kernel launches are asynchronous, but each step's `t_next.item()` waits for its forward, so
        # this poll runs once the device has finished the previous step, not while it still works on it.
        raise_if_canceled()
        t_cur_batch = t_cur.expand(batch_size)
        with autocast_ctx:
            # Do not pass the caption mask through here: upstream PiD's
            # PidDistillModel sampler omits it too, and PidNet forwards the
            # same `mask` argument unchanged to its pixel blocks where the
            # shape (B, T_text) is incompatible with the patch-token K
            # dimension that block expects. We keep `caption_mask` available
            # in the signature so a future patch-block-only path can reuse
            # it without another API change.
            v_pred = net(
                x,
                t_cur_batch * _FM_TIMESCALE,
                caption_embs,
                lq_video_or_image=None,
                lq_latent=lq_latent,
                degrade_sigma=degrade_sigma,
                activation_chunk_size=_PID_ACTIVATION_CHUNK_SIZE if pid_memory_optimization else None,
            )
        if t_next.item() > 0:
            x0_pred = _velocity_to_x0(x, v_pred, t_cur_batch, pid_memory_optimization=pid_memory_optimization)
            eps_infer = torch.randn(
                x0_pred.shape,
                device=x0_pred.device,
                dtype=x0_pred.dtype,
                generator=generator,
            )
            broadcast_shape = [batch_size] + [1] * (x.ndim - 1)
            t_next_b = t_next.reshape(1).expand(broadcast_shape)
            if sample_type == "ode":
                # ODE step (kept for symmetry; unused by the 4-step preset).
                dt = t_next - t_cur
                x = x + dt * v_pred
            else:
                x = (1.0 - t_next_b) * x0_pred + t_next_b * eps_infer
        else:
            x = _velocity_to_x0(x, v_pred, t_cur_batch, pid_memory_optimization=pid_memory_optimization)
    raise_if_canceled()
    return x


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PiDDecodeConfig:
    """Per-call decode knobs.

    The defaults match NVIDIA's released `res2k_sr4x_*_distill_4step`
    presets; callers (i.e. the Phase 6.x invocations) may override them.
    """

    num_inference_steps: int = 4
    scale: int = 4
    sample_type: str = "sde"
    # Caller-supplied per-sample noise levels of the input latent — 0.0 means
    # "the latent is the clean x0 from the LDM" (the from_ldm path); the
    # from_clean upscale path passes the LDM scheduler's per-step sigma here.
    degrade_sigma: float | list[float] | Tensor = 0.0
    seed: int = 0
    pid_memory_optimization: bool = False
    student_t_list: list[float] = field(default_factory=lambda: list(_STUDENT_T_LIST))


class PiDDecoder:
    """High-level decoder that hides PidNet construction and sampling.

    Usage::

        net = load_pid_decoder(state_dict, backbone)
        net = net.to(device=..., dtype=...)
        decoder = PiDDecoder(net, backbone=BaseModelType.Flux)
        image = decoder.decode(latent=..., caption_embs=...)
    """

    def __init__(self, net: PidNet, backbone: BaseModelType) -> None:
        if backbone not in _PER_BACKBONE:
            raise ValueError(f"Unsupported PiD backbone: {backbone!r}")
        self.net = net
        self.backbone = backbone

    @property
    def sr_scale(self) -> int:
        return int(self.net.sr_scale)

    @property
    def latent_spatial_down_factor(self) -> int:
        return int(_PER_BACKBONE[self.backbone]["latent_spatial_down_factor"])

    @torch.no_grad()
    def decode(
        self,
        *,
        latent: Tensor,
        caption_embs: Tensor,
        caption_mask: Optional[Tensor] = None,
        config: Optional[PiDDecodeConfig] = None,
        is_canceled: Callable[[], bool] | None = None,
    ) -> Tensor:
        """Decode *latent* + *caption_embs* into a pixel tensor in [-1, 1].

        Args:
            latent: ``[B, C_lat, H_lat, W_lat]`` LQ latent (the LDM's x0
                output) in the backbone VAE's *normalized* space — what the
                upstream tokenizers' ``encode`` returns and the transformer
                denoises in. Never the raw latent a VAE's conv decoder consumes.
            caption_embs: ``[B, T, 2304]`` Gemma-2-2b-it caption embeddings
                (output of `_encode_text_raw` upstream — InvokeAI callers
                produce this via `Gemma2EncoderLoader`).
            config: per-call sampling overrides; defaults to the released
                `res2k_sr4x_*_distill_4step` preset.
            is_canceled: polled before every sampler step and after the last;
                a True return raises ``CanceledException``, so a canceled
                decode returns no image.

        Returns:
            ``[B, 3, H_lat * sr_scale * latent_spatial_down_factor,
                  W_lat * sr_scale * latent_spatial_down_factor]`` in [-1, 1].
        """
        cfg = config or PiDDecodeConfig()
        device = latent.device
        dtype = next(self.net.parameters()).dtype
        # On CUDA, always run the forward pass under bf16 autocast: matmuls and
        # convolutions execute in bf16 (fast + small activations), while
        # numerically sensitive reductions like RMSNorm stay in the parameter
        # dtype. PidNet is intentionally loaded in fp32 (see the loader) so
        # those reductions actually keep their precision.
        autocast_dtype = pid_autocast_dtype(device)
        batch_size = latent.shape[0]

        # Spatial size of the noise tensor — the decoder operates in pixel
        # space at sr_scale * latent_spatial_down_factor times the latent.
        total_up = self.sr_scale * self.latent_spatial_down_factor
        img_h = int(latent.shape[-2] * total_up)
        img_w = int(latent.shape[-1] * total_up)

        gen = torch.Generator(device=device).manual_seed(int(cfg.seed))
        noise = torch.randn(batch_size, 3, img_h, img_w, device=device, generator=gen, dtype=dtype)

        sigma = cfg.degrade_sigma
        if isinstance(sigma, Tensor):
            degrade_sigma_t = sigma.to(device=device, dtype=torch.float32).reshape(-1)
            if degrade_sigma_t.numel() == 1:
                degrade_sigma_t = degrade_sigma_t.expand(batch_size).contiguous()
        elif isinstance(sigma, (list, tuple)):
            degrade_sigma_t = torch.tensor(sigma, device=device, dtype=torch.float32)
        else:
            degrade_sigma_t = torch.full((batch_size,), float(sigma), device=device, dtype=torch.float32)
        if degrade_sigma_t.shape != (batch_size,):
            raise ValueError(
                f"degrade_sigma must broadcast to [B={batch_size}], got shape {tuple(degrade_sigma_t.shape)}"
            )

        caption_embs = caption_embs.to(device=device, dtype=dtype)
        if caption_mask is not None:
            caption_mask = caption_mask.to(device=device)
        lq_latent = latent.to(device=device, dtype=dtype)

        t_list = _get_t_list(device, num_steps=cfg.num_inference_steps)

        if cfg.pid_memory_optimization:
            # The setting is server-level and never reaches image metadata, so this log line is the
            # only record that a decode ran optimized - and the only feedback the user gets that a
            # yaml-only, restart-required knob took effect. It also reports whether chunking really
            # engaged: below the chunk size the pixel blocks run unchunked and only the sampler-math
            # change applies.
            patch_tokens = batch_size * (img_h // self.net.patch_size) * (img_w // self.net.patch_size)
            engaged = patch_tokens > _PID_ACTIVATION_CHUNK_SIZE
            InvokeAILogger.get_logger(__name__).info(
                f"PiD memory optimization enabled for a {img_w}x{img_h} decode: "
                f"{patch_tokens} patch tokens vs chunk size {_PID_ACTIVATION_CHUNK_SIZE} "
                f"({'chunked' if engaged else 'below the chunk size, activations run unchunked'}), "
                "float32 sampler intermediates. Output differs slightly from an unoptimized decode."
            )

        self.net.eval()
        x0 = _student_sample_loop(
            self.net,
            noise=noise,
            t_list=t_list,
            caption_embs=caption_embs,
            caption_mask=caption_mask,
            lq_latent=lq_latent,
            degrade_sigma=degrade_sigma_t,
            sample_type=cfg.sample_type,
            autocast_dtype=autocast_dtype,
            generator=gen,
            pid_memory_optimization=cfg.pid_memory_optimization,
            is_canceled=is_canceled,
        )
        return x0.clamp(-1, 1)


@torch.no_grad()
def encode_caption_for_pid(
    captions: list[str],
    *,
    tokenizer: "object",  # AutoTokenizer; typed loose to avoid importing transformers at module load
    encoder: "object",  # Gemma2Model
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
    chi_prompt: str = PID_CHI_PROMPT,
    model_max_length: int = PID_MODEL_MAX_LENGTH,
) -> tuple[Tensor, Tensor]:
    """Mirror of `PixelDiTModel._encode_text_raw`.

    Prepends the chi-prompt, tokenises with right-padding, runs Gemma's
    `model` (the transformer stack without the LM head), and selects
    ``[CLS] + last (model_max_length - 1)`` tokens to yield a fixed
    ``[B, model_max_length, 2304]`` embedding plus the matching attention
    mask. The mask is critical: PidNet's joint attention zeros padded text
    tokens out via this mask. Without it the decoder treats all ~300 slots
    (including the padding) as valid caption tokens and produces a
    washed-out average image.
    """
    if not captions:
        raise ValueError("encode_caption_for_pid requires at least one caption.")
    n_chi_tokens = len(tokenizer.encode(chi_prompt)) if chi_prompt else 0
    prompts = [chi_prompt + c for c in captions]
    max_len = (n_chi_tokens + model_max_length - 2) if chi_prompt else model_max_length
    # PiD was trained with right-padding (see PixelDiTModel._load_text_encoder
    # upstream). Gemma2's tokenizer defaults to "left" which would push the
    # BOS token away from index 0 and shove pads into the slice the decoder
    # consumes — yielding a garbled caption embedding. We toggle the value
    # for the duration of this call and restore it afterwards so we don't
    # poison the shared cached tokenizer.
    old_padding_side = getattr(tokenizer, "padding_side", "right")
    try:
        tokenizer.padding_side = "right"
        toks = tokenizer(
            prompts,
            max_length=max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        ).to(device)
    finally:
        tokenizer.padding_side = old_padding_side
    hidden = encoder(toks.input_ids, toks.attention_mask)[0]
    select_idx = [0] + list(range(-(model_max_length - 1), 0))
    caption_embs = hidden[:, select_idx].to(dtype=dtype)
    # Cast to bool: HF tokenizers emit attention_mask as int64, but PidNet's
    # SDPA call (scaled_dot_product_attention) refuses any int dtype — it
    # requires bool or matching float. Bool also matches the upstream
    # `pad = mask == 0` reduction in pid_net.py.
    caption_mask = toks.attention_mask[:, select_idx].to(torch.bool)
    return caption_embs, caption_mask


def assert_pid_decoder_matches_base(decoder_base: BaseModelType, node_base: BaseModelType, *, node_title: str) -> None:
    """Guard a base-specific PiD decode node against an incompatible decoder.

    The generic ``pid_decoder_loader`` exposes every PiD decoder through one base-agnostic
    field, so in the Nodes editor a decoder for the wrong backbone can be connected to a
    decode node. The decoders share tensor names across backbones, so a mismatch would either
    silently produce garbage (compatible shapes) or fail deep inside inference (incompatible
    shapes). Validate up front instead.

    ``node_base`` is the backbone the node feeds to ``PidNet`` — e.g. the Z-Image decode node
    reuses the FLUX decoder and therefore passes ``BaseModelType.Flux`` here, so a FLUX decoder
    is accepted for Z-Image while every other pairing must match exactly.
    """
    if decoder_base != node_base:
        raise ValueError(
            f"{node_title} requires a {node_base.value} PiD decoder, but the selected decoder is "
            f"configured for {decoder_base.value}. Connect a PiD decoder whose base matches this node."
        )


def pack_flux2_latent_for_pid(latents: Tensor, bn_mean: Tensor, bn_std: Tensor) -> Tensor:
    """Bring a stored FLUX.2 latent into the layout and normalization PiD's FLUX.2 backbone was trained on.

    ``flux2_denoise`` stores the raw ``(B, 32, H/8, W/8)`` latent: it inverts the VAE's BatchNorm before
    unpacking. PiD instead takes the latent the upstream FLUX.2 tokenizer encodes to (``flux2_vae.py``):
    2x2-patchified to ``(B, 128, H/16, W/16)`` with channel order ``(c ph pw)`` — the order ``pack_flux2``
    uses, so the BN statistics index the same channels — and then BN-normalized.
    """
    if latents.ndim != 4 or latents.shape[1] != 32:
        raise ValueError(
            f"FLUX.2 PiD decode expected an unpacked 32-channel FLUX.2 latent, got shape {tuple(latents.shape)}."
        )
    packed = rearrange(latents, "b c (h ph) (w pw) -> b (c ph pw) h w", ph=2, pw=2)
    if bn_mean.numel() != packed.shape[1] or bn_std.numel() != packed.shape[1]:
        raise ValueError(
            f"FLUX.2 PiD decode needs BatchNorm statistics for {packed.shape[1]} channels, got "
            f"{bn_mean.numel()}. Connect the FLUX.2 VAE."
        )
    bn_mean = bn_mean.to(device=packed.device, dtype=packed.dtype).view(1, -1, 1, 1)
    bn_std = bn_std.to(device=packed.device, dtype=packed.dtype).view(1, -1, 1, 1)
    return (packed - bn_mean) / bn_std


__all__ = [
    "BACKBONE_DISCRIMINATOR_KEY",
    "PID_CHI_PROMPT",
    "PID_MODEL_MAX_LENGTH",
    "PID_NEGATIVE_PROMPT",
    "PiDDecodeConfig",
    "PiDDecoder",
    "assert_pid_decoder_matches_base",
    "build_pid_net",
    "encode_caption_for_pid",
    "load_pid_decoder",
    "pack_flux2_latent_for_pid",
    "required_pid_net_shapes",
]
