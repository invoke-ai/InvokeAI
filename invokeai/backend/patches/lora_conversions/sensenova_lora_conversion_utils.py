"""Convert native SenseNova U1.6 generation-expert LoRAs."""

import math
import re

import torch

from invokeai.backend.patches.layers.lora_layer import LoRALayer
from invokeai.backend.patches.model_patch_raw import ModelPatchRaw

SENSENOVA_LORA_TRANSFORMER_PREFIX = "lora_transformer-"

_MODULE_RE = re.compile(
    r"language_model\.model\.layers\.(0|[1-9][0-9]*)\."
    r"(mlp_mot_gen\.(?:down_proj|gate_proj|up_proj)"
    r"|self_attn\.(?:q|k|v|o)_proj_mot_gen)"
)

_WEIGHT_SHAPES = {
    "mlp_mot_gen.down_proj": (4096, 12288),
    "mlp_mot_gen.gate_proj": (12288, 4096),
    "mlp_mot_gen.up_proj": (12288, 4096),
    "self_attn.q_proj_mot_gen": (4096, 4096),
    "self_attn.k_proj_mot_gen": (1024, 4096),
    "self_attn.v_proj_mot_gen": (1024, 4096),
    "self_attn.o_proj_mot_gen": (4096, 4096),
}

_SUFFIXES = (
    ".lora_down.weight",
    ".lora_up.weight",
    ".alpha",
)


def has_sensenova_lora_keys(keys: list[str]) -> bool:
    """Identify native generation-expert adapter tensors."""
    return any(
        key.startswith("language_model.model.layers.") and "_mot_gen" in key and key.endswith(_SUFFIXES) for key in keys
    )


def _validated_layers(
    state_dict: dict[str, torch.Tensor],
) -> dict[str, dict[str, torch.Tensor]]:
    """Validate native module names, tensor pairs and weight shapes."""
    grouped: dict[str, dict[str, torch.Tensor]] = {}

    for key, tensor in state_dict.items():
        if not isinstance(key, str) or not isinstance(tensor, torch.Tensor):
            raise ValueError("Invalid SenseNova LoRA tensor entry.")

        suffix = next(
            (suffix for suffix in _SUFFIXES if key.endswith(suffix)),
            None,
        )

        if suffix is None:
            raise ValueError(f"Unsupported SenseNova LoRA tensor: {key}")

        module = key.removesuffix(suffix)
        match = _MODULE_RE.fullmatch(module)

        if match is None or int(match.group(1)) >= 42:
            raise ValueError(f"Unsupported SenseNova LoRA target: {module}")

        if not tensor.is_floating_point():
            raise ValueError(f"Unsupported SenseNova LoRA tensor dtype: {key}")

        grouped.setdefault(module, {})[suffix[1:]] = tensor

    if not grouped:
        raise ValueError("SenseNova LoRA contains no supported layers.")

    for module, values in grouped.items():
        down = values.get("lora_down.weight")
        up = values.get("lora_up.weight")

        if down is None or up is None:
            raise ValueError(f"Incomplete SenseNova LoRA pair: {module}")

        if down.ndim != 2 or up.ndim != 2:
            raise ValueError(f"Invalid SenseNova LoRA matrix dimensions: {module}")

        rank = down.shape[0]

        if rank <= 0 or up.shape[1] != rank:
            raise ValueError(f"SenseNova LoRA rank mismatch: {module}")

        match = _MODULE_RE.fullmatch(module)
        assert match is not None

        expected = _WEIGHT_SHAPES[match.group(2)]
        actual = (up.shape[0], down.shape[1])

        if actual != expected:
            raise ValueError(f"SenseNova LoRA target {module} has weight shape {actual}, expected {expected}.")

        alpha = values.get("alpha")

        if alpha is not None and alpha.numel() != 1:
            raise ValueError(f"Invalid SenseNova LoRA alpha: {module}")

    return grouped


def sensenova_lora_defect(
    state_dict: dict[str, torch.Tensor],
) -> str | None:
    """Return a structural defect without reading tensor values."""
    try:
        _validated_layers(state_dict)
    except ValueError as exc:
        return str(exc)

    return None


def lora_model_from_sensenova_state_dict(
    state_dict: dict[str, torch.Tensor],
) -> ModelPatchRaw:
    """Convert native LoRA tensors to temporary InvokeAI model patches."""
    layers = {}

    for module, values in _validated_layers(state_dict).items():
        alpha_tensor = values.get("alpha")
        alpha = float(alpha_tensor.item()) if alpha_tensor is not None else None

        if alpha is not None and not math.isfinite(alpha):
            raise ValueError(f"Non-finite SenseNova LoRA alpha: {module}")

        layers[f"{SENSENOVA_LORA_TRANSFORMER_PREFIX}{module}"] = LoRALayer(
            up=values["lora_up.weight"],
            down=values["lora_down.weight"],
            alpha=alpha,
            mid=None,
            bias=None,
        )

    return ModelPatchRaw(layers=layers)
