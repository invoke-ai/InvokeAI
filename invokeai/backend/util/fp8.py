"""Helpers for models loaded with FP8 layerwise-casting storage.

See `ModelLoader._apply_fp8_layerwise_casting`: eligible layers keep their weights in
`float8_e4m3fn` and forward hooks cast them up to the model's compute dtype (fp16/bf16) for the
duration of each forward pass.

The consequence for callers is that `model.dtype` — which diffusers derives from the first
parameter — reports `float8_e4m3fn`. That is a *storage* dtype: torch has no CUDA kernels for
arithmetic on it (`"pow_cuda" not implemented for 'Float8_e4m3fn'`). So any code that reads a
model's dtype in order to build or cast *tensors* (latents, noise, conditioning, control images,
LoRA patch weights) must use `get_model_compute_dtype()` instead of `model.dtype`.

The widened weights are memory one forward needs beyond the model's resident size, which a
working-memory estimate prices with `peak_fp8_cast_transient_bytes()`.
"""

import torch

from invokeai.backend.util.devices import TorchDevice
from invokeai.backend.util.logging import InvokeAILogger

logger = InvokeAILogger.get_logger(__name__)

# Storage-only float8 dtypes. Weights may be held in these, but no math may be done in them.
FP8_STORAGE_DTYPES: tuple[torch.dtype, ...] = (torch.float8_e4m3fn, torch.float8_e5m2)

# Attribute set on a model by the loader when FP8 layerwise casting is applied. It lives in the
# module's `__dict__` (torch.dtype is not a Parameter/Module), so it survives the deepcopy of the
# meta shell in the shared-CPU-weights adoption path.
FP8_COMPUTE_DTYPE_ATTR = "_invokeai_fp8_compute_dtype"


def set_fp8_compute_dtype(model: torch.nn.Module, compute_dtype: torch.dtype) -> None:
    """Record the dtype that `model`'s fp8-cast layers compute in."""
    if compute_dtype in FP8_STORAGE_DTYPES:
        # A float8 compute dtype is never valid, and recording one would silently reintroduce the
        # very crash this module exists to prevent: `get_model_compute_dtype` trusts the marker, so
        # every downstream tensor would be built in a dtype torch has no arithmetic kernels for.
        # The realistic way to get here is deriving the compute dtype from a model that is already
        # cast (i.e. casting twice) — fail loudly at the source instead.
        raise ValueError(
            f"Refusing to record {compute_dtype} as an FP8 compute dtype; it is a storage-only dtype. "
            "This usually means the compute dtype was derived from an already-fp8-cast model."
        )
    setattr(model, FP8_COMPUTE_DTYPE_ATTR, compute_dtype)


def get_model_compute_dtype(model: torch.nn.Module) -> torch.dtype:
    """Return the dtype that `model` actually computes in.

    Equivalent to `model.dtype` for normally-loaded models. For models with FP8 storage it returns
    the compute dtype (fp16/bf16) rather than the float8 storage dtype.
    """
    marked = getattr(model, FP8_COMPUTE_DTYPE_ATTR, None)
    if isinstance(marked, torch.dtype):
        return marked

    dtype = getattr(model, "dtype", None)
    if not isinstance(dtype, torch.dtype):
        dtype = next((p.dtype for p in model.parameters()), None)
    if isinstance(dtype, torch.dtype) and dtype not in FP8_STORAGE_DTYPES:
        return dtype

    # Marker missing but the model is in fp8 storage. The cast skips precision-sensitive layers
    # (norms, position/patch embeddings), so the first non-fp8 float param reveals the compute
    # dtype. Fall back to the global torch dtype if every param happens to be fp8.
    for param in model.parameters():
        if param.is_floating_point() and param.dtype not in FP8_STORAGE_DTYPES:
            return param.dtype

    fallback = TorchDevice.choose_torch_dtype()
    logger.warning(
        f"{type(model).__name__} is in FP8 storage but carries no compute-dtype marker and has no non-fp8 float "
        f"parameter to infer one from; falling back to {fallback}. If the model computes in a different dtype, "
        "expect a dtype mismatch during the forward pass."
    )
    return fallback


def peak_fp8_cast_transient_bytes(model: torch.nn.Module, compute_dtype: torch.dtype) -> int:
    """Peak bytes one forward transiently needs to run this model's float8-stored weights in `compute_dtype`.

    FP8 Storage and published checkpoint weights widen FP8 tensors per forward, leaving stored tensors resident:

    - FP8 Storage (`ModelLoader._wrap_forward_with_fp8_cast`): a layer's hooks widen its params to the compute
      dtype when its forward starts and put the stored ones back when it ends, so the widened copies die with the
      layer's forward.
    - Published float8 weights the loader keeps packed (`fp8_scaled.should_keep_fp8_weights`, or FP8 Storage on a
      scaled-fp8 checkpoint): `CustomLinear` dequantizes them per forward with `dequantize_weight`, which holds the
      widened weight and its product with the `weight_scale` at once, two compute-dtype copies.

    Generated scaled-fp8 weights decode in bounded FP32 row slabs. Their transient includes the decoded
    compute-dtype weight, both FP32 slab arrays, and, for a CPU-resident source, one streamed FP8 copy. Hooked layers
    run one after another and free their widened copies before the next, so the peak is the largest layer's transient.
    Zero for a model that holds no float8 parameter. A quantized payload in a tensor subclass (SDNQ, GGUF) is its
    scheme's to dequantize, not one of these casts, and is not counted.

    Assumes the layers widen to `compute_dtype`, the dtype the forward runs in, as the loaders record it
    (`get_model_compute_dtype`); a model widened to another dtype would be cast again per layer, which this does not
    count. Counts every kept checkpoint weight, also where `torch._scaled_mm` multiplies it in float8 without widening
    it: whether it does is decided per forward (the fp8 matmul setting, the device, alignment, a producer's
    full-precision hint, the weight's device under partial loading), and the miss over-reserves one layer. For
    generated weights it also counts the CPU-to-device FP8 source copy so the bound covers streamed fallback.
    """
    peak = 0
    for module in model.modules():
        if getattr(module, "_fp8_generated", False):
            weight = getattr(module, "weight", None)
            scale = getattr(module, "weight_scale", None)
            if (
                not isinstance(weight, torch.Tensor)
                or weight.dtype is not torch.float8_e4m3fn
                or not isinstance(scale, torch.Tensor)
                or scale.dtype is not torch.float32
                or scale.numel() != 1
            ):
                raise ValueError("A generated scaled fp8 Linear must retain its FP8 weight and FP32 scalar scale.")
            # Imported here to keep this storage helper independent of quantization at import time.
            from invokeai.backend.model_manager.memory_capacity import generated_fp8_decode_slab_elements
            from invokeai.backend.quantization.fp8_scaled import fold_transient_bytes

            # CPU-stored weights can stream to either CUDA class, so reserve the discrete maximum.
            target = None if weight.device.type == "cpu" else weight.device
            transient = weight.numel() * compute_dtype.itemsize + fold_transient_bytes(
                weight, scale, slab_elements=generated_fp8_decode_slab_elements(target)
            )
            if weight.device.type == "cpu":
                transient += weight.numel() * weight.element_size()
            if scale.device.type == "cpu":
                transient += scale.numel() * scale.element_size()
            peak = max(peak, transient)
            continue

        stored = sum(
            param.numel()
            for param in module.parameters(recurse=False)
            if type(param.data) is torch.Tensor and param.dtype in FP8_STORAGE_DTYPES
        )
        if not stored:
            continue
        copies = 2 if getattr(module, "weight_scale", None) is not None else 1
        peak = max(peak, copies * stored * compute_dtype.itemsize)
    return peak
