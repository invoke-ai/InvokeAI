"""LTX-2 prompt conditioning: the Gemma-4 tower, then the text connectors.

LTX-2 does not condition on a text encoder's last hidden state. It stacks the hidden states of
*every* Gemma layer (48 plus the embedding output) into one 188160-wide per-token feature, and a
separate connector model -- a per-token RMS norm, a per-modality projection and two small
transformers with learnable registers -- turns that into the two streams the transformer's prompt
cross-attention reads.

The two stages are split across two functions because they are two models: the caller runs the
12B tower under its own lock, releases it, and only then locks the connectors, so the largest
prompt encode holds one of them on the device at a time.
"""

from collections.abc import Mapping
from typing import Optional, cast

import torch

from invokeai.backend.quantization.gguf.ggml_tensor import peak_ggml_linear_dequant_transient_bytes
from invokeai.backend.stable_diffusion.diffusion.conditioning_data import LTX2ConditioningInfo
from invokeai.backend.working_memory.estimate import FeatureValue, WorkingMemoryEstimate, WorkingMemoryTerm
from invokeai.backend.working_memory.fit import Line, off_line_reasons
from invokeai.backend.working_memory.spec import EstimatorSpec, register

# The connectors' own activations, beside the stacked states they carry. Measured on a W7900 (gfx1100, bf16 connectors)
# at 1024 tokens, as peak *reserved* minus the model: 1.74 GiB against 0.36 GiB of states. The multiplier counts the
# copies they hold at once (they normalize, scale and project the stack per modality), the base covers the rest, with
# 26% margin.
_CONNECTOR_STATE_COPIES = 4
_CONNECTOR_BASE_BYTES = 768 * 2**20


def _tower_terms(features: Mapping[str, FeatureValue], values: Mapping[str, float]) -> tuple[WorkingMemoryTerm, ...]:
    weights = features["weights"]
    return (
        WorkingMemoryTerm.fitted("activations", f"k_{weights}", 1, values),
        WorkingMemoryTerm.fitted("encode_base", f"b_{weights}", 1, values),
        # Analytic: the dequantized copy of a GGUF tower's largest Linear, which depends on its quantization type. Zero
        # for the others: what the int8 tower dequantizes is in the figure measured on it.
        WorkingMemoryTerm("dequant_transient", cast(int, features["dequant_bytes"]), True),
    )


def _tower_line(features: Mapping[str, FeatureValue]) -> Optional[Line]:
    """The tower's line, `int8` or `gguf`, over one prompt encode: the only size there is. A GGUF tower's demand includes
    its dequantized copy, so its measurements check the line rather than fit it."""
    weights = features.get("weights")
    if not isinstance(weights, str):
        return None
    off_line = off_line_reasons(_tower_terms, features, LTX2_TEXT_TOWER_SPEC.coefficients)
    return Line(weights, 1, not off_line, "-".join((weights, *off_line)))


LTX2_TEXT_TOWER_SPEC = register(
    EstimatorSpec(
        id="ltx2.text_tower",
        version=1,
        coefficients=frozenset({"k_int8", "b_int8", "k_gguf", "b_gguf"}),
        # The allocator decides most of what the encode takes beyond its tensors.
        platform_keys=("conv_backend", "allocator"),
        terms=_tower_terms,
        line=_tower_line,
    )
)


def estimate_tower_working_memory(text_encoder: torch.nn.Module, device: torch.device) -> WorkingMemoryEstimate:
    """What encoding prompts one after the other with the Gemma-4 tower needs on `device`, its weights aside.

    Unlike the encoders every other architecture here runs, this one keeps *every* layer's hidden state and then stacks
    them: 368 MiB twice over, which the cache would otherwise pack VRAM straight through.

    A constant per platform, in `invokeai/backend/working_memory/data/ltx2.json` with the points it was measured on. The
    connectors fix the tower's depth and width, and every prompt is padded to `max_sequence_length`. The figures are for
    its largest value and default, 1024 tokens; a shorter one needs less and reserves the same.

    The weights decide which of two figures applies. A GGUF tower dequantizes each Linear into a new tensor per
    forward, and under `cudaMallocAsync` the driver's pool grows well past what they take. A bf16 tower has no such
    copies and reserves the int8 figure, which includes that tower's own. The figures cover a tower that is only partly
    resident: that pool grows with the weights streamed through it too.
    """
    dequant_bytes = peak_ggml_linear_dequant_transient_bytes(text_encoder)
    features: dict[str, FeatureValue] = {"weights": "gguf" if dequant_bytes else "int8", "dequant_bytes": dequant_bytes}
    return LTX2_TEXT_TOWER_SPEC.estimate(features, device)


def estimate_connector_working_memory(hidden_states: torch.Tensor) -> int:
    """Estimate the working memory to project one prompt's stacked states into the two streams."""
    return _CONNECTOR_BASE_BYTES + _CONNECTOR_STATE_COPIES * hidden_states.numel() * hidden_states.element_size()


@torch.no_grad()
def encode_hidden_states(
    text_encoder,
    tokenizer,
    prompt: str,
    *,
    max_sequence_length: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Tokenize and run the Gemma tower; returns the packed per-layer states and the token mask.

    The states are ``(1, max_sequence_length, hidden * (layers + 1))`` and the mask
    ``(1, max_sequence_length)``. Every prompt is padded to the full length -- that is the shape the
    connectors' registers are defined against -- so a short prompt costs the same as a long one.
    """
    # Gemma is trained with left padding, and the released pipelines set this on the tokenizer
    # rather than per call. Both attributes are set to the same values on every call, so the shared
    # cached tokenizer is left in the state any other caller would also put it in.
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    inputs = tokenizer(
        [prompt.strip()],
        padding="max_length",
        max_length=max_sequence_length,
        truncation=True,
        add_special_tokens=True,
        return_tensors="pt",
    )
    attention_mask = inputs.attention_mask.to(device)
    outputs = text_encoder(
        input_ids=inputs.input_ids.to(device),
        attention_mask=attention_mask,
        output_hidden_states=True,
        use_cache=False,
    )
    return torch.stack(outputs.hidden_states, dim=-1).flatten(2, 3), attention_mask


@torch.no_grad()
def apply_connectors(
    connectors, hidden_states: torch.Tensor, attention_mask: torch.Tensor, device: torch.device
) -> LTX2ConditioningInfo:
    """Project the packed per-layer states into the video and audio prompt streams.

    ``device`` is the cache's compute device, not one read off the weights: when the connectors are
    only partially loaded, most weights stay in RAM and are streamed per forward, while the
    registers the forward mixes into the states are on the device.
    """
    dtype = next(connectors.parameters()).dtype
    video_embeds, audio_embeds, mask = connectors(
        hidden_states.to(device=device, dtype=dtype),
        attention_mask.to(device),
    )
    return LTX2ConditioningInfo(
        video_embeds=video_embeds.detach().cpu(),
        audio_embeds=audio_embeds.detach().cpu(),
        attention_mask=mask.detach().cpu(),
    )
