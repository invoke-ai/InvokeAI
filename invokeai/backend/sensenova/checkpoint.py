"""Inspection and loading of native SenseNova BF16 checkpoints."""

import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

from invokeai.app.util.path_safety import is_plain_filename
from invokeai.backend.model_manager.model_on_disk import (
    read_safetensors_header,
    safetensors_payload_bytes,
)

if TYPE_CHECKING:
    from invokeai.backend.sensenova._vendor.modeling_neo_chat import NEOChatModel
    from invokeai.backend.sensenova._vendor.modeling_neo_vit import NEOVisionModel


_VISION_ENCODER_PREFIX = "vision_model."


def checkpoint_shards(directory: Path) -> dict[Path, set[str]]:
    """Resolve the weight index without reading unrelated checkpoint files."""
    index_path = directory / "model.safetensors.index.json"

    if not index_path.is_file():
        raise ValueError(
            "Missing SenseNova checkpoint index: model.safetensors.index.json. "
            "Install the native SenseNova BF16 checkpoint."
        )

    index = json.loads(index_path.read_text(encoding="utf-8"))

    if not isinstance(index, dict):
        raise ValueError(f"{index_path} is not a JSON object.")

    weight_map = index.get("weight_map")

    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError(f"{index_path} has no valid weight_map.")

    shards: dict[Path, set[str]] = {}

    for key, filename in weight_map.items():
        if not isinstance(filename, str) or not is_plain_filename(filename) or not filename.endswith(".safetensors"):
            raise ValueError(f"Invalid SenseNova shard filename: {filename!r}")

        shard = directory / filename
        shards.setdefault(shard, set()).add(key)

    for shard in shards:
        if not shard.is_file():
            raise ValueError(f"Missing SenseNova checkpoint shard: {shard.name}")

    return shards


def inspect_sensenova_checkpoint(
    directory: Path,
) -> tuple[dict[str, Any], dict[Path, set[str]], dict[str, list[int]]]:
    """Read configuration and tensor headers without loading model weights."""
    declared = json.loads((directory / "config.json").read_text(encoding="utf-8"))

    if not isinstance(declared, dict) or declared.get("model_type") != "neo_chat":
        raise ValueError("Not a SenseNova NEO-unify configuration.")

    if declared.get("architectures") != ["NEOChatModel"]:
        raise ValueError("Unsupported SenseNova model architecture.")

    if declared.get("quantization_config") is not None:
        raise ValueError("Install the native SenseNova BF16 checkpoint.")

    # The native sampler implements the dense Qwen3 pixel-head generation path.
    required_config = {
        "use_pixel_head": True,
        "fm_head_layers": 2,
        "patch_size": 16,
        "downsample_ratio": 0.5,
        "concat_time_token_num": 0,
        "time_schedule": "standard",
        "time_shift_type": "exponential",
    }

    for name, expected in required_config.items():
        if declared.get(name) != expected:
            raise ValueError(
                f"Unsupported SenseNova configuration: {name}={declared.get(name)!r}, expected {expected!r}."
            )

    vision_config = declared.get("vision_config")
    if not isinstance(vision_config, dict) or vision_config.get("patch_size") != 16:
        raise ValueError("Unsupported SenseNova vision configuration. Expected patch_size=16.")

    llm_config = declared.get("llm_config")
    if (
        not isinstance(llm_config, dict)
        or llm_config.get("model_type") != "qwen3"
        or llm_config.get("architectures") != ["Qwen3ForCausalLM"]
    ):
        raise ValueError("Unsupported SenseNova backbone. Expected dense Qwen3.")

    shards = checkpoint_shards(directory)
    shapes: dict[str, list[int]] = {}

    for shard, keys in shards.items():
        header = read_safetensors_header(shard)
        safetensors_payload_bytes(shard, header)

        if header.keys() != keys:
            raise ValueError(f"SenseNova checkpoint index does not match shard {shard.name}.")

        for name, entry in header.items():
            if entry["dtype"] != "BF16":
                raise ValueError(
                    f"Unsupported SenseNova tensor dtype for {name}: "
                    f"{entry['dtype']}. Install the native BF16 checkpoint."
                )

            shapes[name] = entry["shape"]

    return declared, shards, shapes


def get_sensenova_vision_encoder_size(directory: Path) -> int:
    """Size the independently cached BF16 vision tower, not the checkpoint folder."""
    _, _, shapes = inspect_sensenova_checkpoint(directory)
    size = sum(2 * math.prod(shape) for name, shape in shapes.items() if name.startswith(_VISION_ENCODER_PREFIX))
    if not size:
        raise ValueError("SenseNova checkpoint has no understanding vision tower tensors.")
    return size


def load_sensenova_vision_encoder(directory: Path) -> "NEOVisionModel":
    """Load the understanding vision tower without materializing the main model."""
    import torch
    from accelerate import init_empty_weights

    from invokeai.backend.quantization.fp8_scaled import load_safetensors_checkpoint
    from invokeai.backend.sensenova._vendor.configuration_neo_chat import NEOChatConfig
    from invokeai.backend.sensenova._vendor.modeling_neo_vit import NEOVisionModel
    from invokeai.backend.util.state_dict_loading import reject_incomplete_load

    declared, shards, shapes = inspect_sensenova_checkpoint(directory)
    config = NEOChatConfig.from_dict(declared)

    with torch.device("cpu"), init_empty_weights():
        tower = NEOVisionModel(config.vision_config)

    expected = {name: list(tensor.shape) for name, tensor in tower.state_dict().items()}
    actual = {
        name.removeprefix(_VISION_ENCODER_PREFIX): shape
        for name, shape in shapes.items()
        if name.startswith(_VISION_ENCODER_PREFIX)
    }

    missing = sorted(expected.keys() - actual.keys())
    unexpected = sorted(actual.keys() - expected.keys())
    if missing or unexpected:
        raise ValueError(
            f"SenseNova vision tower index does not match the model: missing={missing[:8]}, unexpected={unexpected[:8]}"
        )

    for name, shape in actual.items():
        if shape != expected[name]:
            raise ValueError(f"SenseNova vision tensor {name} has shape {shape}, expected {expected[name]}.")

    state_dict: dict[str, torch.Tensor] = {}
    for shard, keys in shards.items():
        wanted = {key for key in keys if key.startswith(_VISION_ENCODER_PREFIX)}
        if not wanted:
            continue
        # Own the selected tensors so the tower does not retain a mapping of the main-model shard.
        tensors = load_safetensors_checkpoint(
            shard,
            select=lambda names, wanted=wanted: {key: name for key, name in names.items() if key in wanted},
            owned=True,
        )
        state_dict.update({key.removeprefix(_VISION_ENCODER_PREFIX): tensor for key, tensor in tensors.items()})
        del tensors

    tower.load_state_dict(state_dict, strict=True, assign=True)
    del state_dict
    reject_incomplete_load(tower, what="SenseNova vision tower")
    return tower.eval()


def load_sensenova_checkpoint(directory: Path) -> "NEOChatModel":
    """Load native BF16 weights on CPU for InvokeAI's model cache."""
    import torch
    from accelerate import init_empty_weights

    from invokeai.backend.quantization.fp8_scaled import load_safetensors_checkpoint
    from invokeai.backend.sensenova._vendor.configuration_neo_chat import NEOChatConfig
    from invokeai.backend.sensenova._vendor.modeling_neo_chat import NEOChatModel
    from invokeai.backend.util.state_dict_loading import reject_incomplete_load

    declared, shards, shapes = inspect_sensenova_checkpoint(directory)
    config = NEOChatConfig.from_dict(declared)

    with torch.device("cpu"), init_empty_weights():
        model = NEOChatModel(config)

    expected = {name: list(tensor.shape) for name, tensor in model.state_dict().items()}

    missing = sorted(expected.keys() - shapes.keys())
    unexpected = sorted(shapes.keys() - expected.keys())

    if missing or unexpected:
        raise ValueError(
            f"SenseNova checkpoint index does not match the model: missing={missing[:8]}, unexpected={unexpected[:8]}"
        )

    for name, shape in shapes.items():
        if shape != expected[name]:
            raise ValueError(f"SenseNova tensor {name} has shape {shape}, expected {expected[name]}.")

    # Text-to-image uses neither the understanding vision tower nor the
    # language output head. Validate the full checkpoint above, but do not
    # materialize these unused weights or admit them to the model cache.
    model.vision_model = None
    model.language_model.lm_head = None

    required_keys = set(model.state_dict())
    state_dict: dict[str, torch.Tensor] = {}

    for shard in shards:
        state_dict.update(
            load_safetensors_checkpoint(
                shard,
                select=lambda names: {key: name for key, name in names.items() if key in required_keys},
            )
        )

    model.load_state_dict(state_dict, strict=True, assign=True)
    del state_dict

    reject_incomplete_load(model, what="SenseNova checkpoint")

    return model.eval()
