"""What a freshly loaded model's packed layers may do at compute time, for the load log.

Weight Storage decides what a loader installs. The global ``nvfp4_compute`` / ``int8_compute`` switches decide only
whether packed layers *may* run natively, and each layer still needs a qualified device, an eligible layout and a
first-use validation that passes. At load time only the first three are knowable, so this reports the setting, the
static device verdict and the layer eligibility, and never claims that anything runs natively: the runtime
messages (``Native NVFP4 scaled_mm is active ...``, ``int8 compute: ... run on the int8 tensor cores.``) say that.

Nothing here launches a probe, writes a capability cache or logs.
"""

from collections import Counter

import torch

from invokeai.backend.quantization import int8_matmul, nvfp4_capability
from invokeai.backend.quantization.int8_convrot import Int4ConvrotLinear, Int8ConvrotLinear
from invokeai.backend.quantization.int8_matmul import KERNEL_ROTATION_GROUP_SIZE
from invokeai.backend.quantization.nvfp4 import NVFP4Linear
from invokeai.backend.quantization.nvfp4_matmul import is_nvfp4_compute_enabled

# What `NVFP4Linear.native_ineligibility_reason` can say, in words. An unknown reason is reported as it is: the
# report must never be the thing that fails a load. (A width that is not a multiple of 64 cannot be installed at all:
# `check_tile_layout` refuses it.)
_NVFP4_REASONS = {
    "static_hint": "marked full_precision_matrix_mult",
    "static_layout": "in a layout the kernel cannot read",
    "workspace": "over the validation workspace",
}


def _sentence(
    setting: str,
    label: str,
    activations: str,
    total: int,
    eligible: int,
    reasons: Counter[str],
    *,
    device: torch.device,
    enabled: bool,
    refusal: str | None,
) -> str:
    decode = "decode per forward."
    if not enabled:
        return f"{setting} is off: {total} packed {label} layer(s) {decode}"
    if refusal is not None:
        return (
            f"{setting} is on, but {device} cannot run native {label} ({refusal}): "
            f"{total} packed {label} layer(s) {decode}"
        )
    head = f"{setting} is on and {device} passes the static {label} checks: "
    detail = ", ".join(f"{count} {reason}" for reason, count in reasons.items())
    if not eligible:
        return f"{head}none of the {total} packed layer(s) is eligible for native execution; all decode per forward ({detail})."
    tail = f"; {total - eligible} decode per forward ({detail})" if eligible < total else ""
    return (
        f"{head}{eligible} of {total} packed layer(s) are eligible for native execution with {activations} "
        f"activations once the first-use validation succeeds{tail}."
    )


def packed_compute_summary(model: torch.nn.Module, device: torch.device) -> list[str]:
    """One sentence per packed format the model holds: the compute setting, whether ``device`` passes the static
    checks, how many layers are eligible, and why the others are not.

    The activation dtype is a per-call fact a loader cannot know, so the sentences name the dtype each format
    requires instead of guessing one. Eligibility is what the first-use validation may still refuse: the summary
    never says a layer runs natively.
    """
    nvfp4_reasons: Counter[str] = Counter()
    int8_reasons: Counter[str] = Counter()
    nvfp4_total = nvfp4_eligible = int8_total = int8_eligible = int4_total = 0
    for module in model.modules():
        if isinstance(module, NVFP4Linear):
            nvfp4_total += 1
            if (reason := module.native_ineligibility_reason) is None:
                nvfp4_eligible += 1
            else:
                nvfp4_reasons[_NVFP4_REASONS.get(reason, reason)] += 1
        elif isinstance(module, Int8ConvrotLinear):
            int8_total += 1
            if module.int8_matmul_eligible:
                int8_eligible += 1
            elif module.full_precision_matmul:
                int8_reasons["marked full_precision_matrix_mult"] += 1
            else:
                int8_reasons[f"not rotated in groups of {KERNEL_ROTATION_GROUP_SIZE}"] += 1
        elif isinstance(module, Int4ConvrotLinear):
            int4_total += 1

    sentences: list[str] = []
    if nvfp4_total:
        enabled = is_nvfp4_compute_enabled()
        sentences.append(
            _sentence(
                "nvfp4_compute",
                "NVFP4",
                "bfloat16",
                nvfp4_total,
                nvfp4_eligible,
                nvfp4_reasons,
                device=device,
                enabled=enabled,
                refusal=nvfp4_capability.static_refusal_reason(device) if enabled else None,
            )
        )
    if int8_total:
        # Asking for the device verdict imports Triton, which only an enabled switch warrants.
        enabled = int8_matmul.is_int8_compute_enabled()
        sentences.append(
            _sentence(
                "int8_compute",
                "INT8",
                "float16 or bfloat16",
                int8_total,
                int8_eligible,
                int8_reasons,
                device=device,
                enabled=enabled,
                refusal=int8_matmul.static_refusal_reason(device) if enabled else None,
            )
        )
    if int4_total:
        sentences.append(f"{int4_total} packed INT4 layer(s) decode per forward: INT4 has no native compute path.")
    return sentences


def _name(dtype: torch.dtype) -> str:
    return str(dtype).removeprefix("torch.")


def packed_storage_line(
    label: str,
    fmt: str,
    *,
    kept: int,
    marked: int,
    dtype: torch.dtype,
    details: tuple[str, ...] = (),
    converted: int = 0,
    decoded_reason: str | None = None,
) -> str:
    """The storage fact a loader knows after installing packed layers, with no compute claim.

    ``marked`` layers were eligible to stay packed, ``kept`` did, and the rest were decoded to ``dtype`` for
    ``decoded_reason`` (Dense storage, protected module paths, ...). ``converted`` counts layers a loader packed from
    dense weights. What those layers do at compute time is :func:`packed_compute_summary`'s to say.
    """
    parts = [detail for detail in details if detail]
    if converted:
        parts.append(f"{converted} converted from dense weights")
    detail = f" ({'; '.join(parts)})" if parts else ""
    decoded = marked - kept
    reason = f" ({decoded_reason})" if decoded and decoded_reason else ""
    return f"{label}: kept {kept} of {marked} marked {fmt} layer(s) packed{detail}; decoded {decoded} to {_name(dtype)}{reason}."
