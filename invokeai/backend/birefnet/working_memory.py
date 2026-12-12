"""The working memory one BiRefNet forward needs on its compute device.

The fitted part is the activations of one forward, which scale with the input's pixels: the Swin backbone runs twice
(at the input size and at half of it), and the decoder's convolutions and deformable ASPP blocks run at 1/32 up to 1/1 of
the input. The lines are fitted per dtype, in bytes per input pixel (`k_forward_<dtype>`) and a constant
(`b_forward_<dtype>`). The coefficients and the points they were measured on ship in
`invokeai/backend/working_memory/data/birefnet.json`; their provenance is in the data (measured on an RTX 4090 and an RX 9060 XT; the other platforms are priced by declared
stand-ins). There is no bfloat16 line: the loader never builds the model in bfloat16, and asking for one raises.

The entries are keyed by the convolution backend and the allocator, like the other estimators of convolutional
networks: the decoder's convolutions and the deformable im2col buffers are workspaces the convolution backend and the
caching allocator move.

The analytic term is the largest layer partial loading streams to the device for its forward.
"""

from collections.abc import Mapping
from typing import Final, Optional, cast

import torch

from invokeai.backend.util.calc_tensor_size import largest_module_bytes
from invokeai.backend.working_memory.estimate import FeatureValue, WorkingMemoryEstimate, WorkingMemoryTerm
from invokeai.backend.working_memory.fit import Line, off_line_reasons
from invokeai.backend.working_memory.spec import EstimatorSpec, register

_DTYPE_NAMES: Final[Mapping[torch.dtype, str]] = {torch.float16: "fp16", torch.float32: "fp32"}
"""The dtypes the loader builds the model in (`BiRefNetLoader._select_model_dtype`)."""
_COEFFICIENTS: Final = frozenset(f"{part}_forward_{dtype}" for part in ("k", "b") for dtype in _DTYPE_NAMES.values())


def _terms(features: Mapping[str, FeatureValue], values: Mapping[str, float]) -> tuple[WorkingMemoryTerm, ...]:
    line = f"forward_{features['dtype']}"
    return (
        WorkingMemoryTerm.fitted("activations", f"k_{line}", cast(int, features["pixels"]), values),
        WorkingMemoryTerm.fitted("base", f"b_{line}", 1, values),
        # Analytic: the largest layer's stored weights, which partial loading copies to the device for its forward.
        # Whether the cache loads the model whole is decided by the lock this sizes, so it is always charged.
        WorkingMemoryTerm("streamed_layer", cast(int, features["streamed_layer_bytes"]), True),
    )


def _line(features: Mapping[str, FeatureValue]) -> Optional[Line]:
    """The forward's line, `forward_<dtype>` over the input's pixels. Only the plain forward fits it: the streamed
    layer, an analytic term, is zero for a model that is resident whole."""
    dtype, pixels = features.get("dtype"), features.get("pixels")
    if not isinstance(dtype, str) or not isinstance(pixels, int) or f"k_forward_{dtype}" not in _COEFFICIENTS:
        return None
    off_line = off_line_reasons(_terms, features, _COEFFICIENTS)
    return Line(
        f"forward_{dtype}",
        pixels,
        not off_line,
        "-".join((dtype, f"{features['height']}x{features['width']}", *off_line)),
    )


BIREFNET_SPEC = register(
    EstimatorSpec(
        id="birefnet.forward",
        version=1,
        coefficients=_COEFFICIENTS,
        platform_keys=("conv_backend", "allocator"),
        terms=_terms,
        line=_line,
    )
)


def estimate_birefnet_working_memory(
    model: torch.nn.Module, *, height: int, width: int, device: torch.device, dtype: torch.dtype
) -> WorkingMemoryEstimate:
    """What one forward of `model` over a `height` x `width` input (one image) needs on `device`.

    `model` is read unlocked, before the lock this reservation applies to.
    """
    dtype_name = _DTYPE_NAMES.get(dtype)
    if dtype_name is None:
        raise ValueError(f"Working-memory estimator '{BIREFNET_SPEC.id}' has no {dtype} line.")
    features: dict[str, FeatureValue] = {
        "height": height,
        "width": width,
        "dtype": dtype_name,
        "pixels": height * width,
        # The backbone's width (192 for Swin-L, 96 for Swin-T): not priced, so that a smaller backbone is covered by the
        # larger one's line, but it tells a point of one from a point of the other.
        "backbone_width": int(getattr(getattr(model, "bb", None), "embed_dim", 0)),
        "streamed_layer_bytes": largest_module_bytes(model),
    }
    return BIREFNET_SPEC.estimate(features, device)
