"""Inspection and loading of native SenseNova BF16 checkpoints."""

import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from invokeai.app.util.path_safety import is_plain_filename
from invokeai.backend.model_manager.model_on_disk import (
    read_safetensors_header,
    safetensors_payload_bytes,
)

if TYPE_CHECKING:
    from torch import nn

    from invokeai.backend.sensenova._vendor.modeling_neo_chat import NEOChatModel
    from invokeai.backend.sensenova._vendor.modeling_neo_vit import NEOVisionModel


_VISION_ENCODER_PREFIX = "vision_model."
_LANGUAGE_HEAD_KEY = "language_model.lm_head.weight"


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


def _inspect_sensenova_language_head(directory: Path) -> tuple[Path, int, int]:
    from invokeai.backend.sensenova._vendor.configuration_neo_chat import NEOChatConfig

    declared, shards, shapes = inspect_sensenova_checkpoint(directory)
    config = NEOChatConfig.from_dict(declared).llm_config

    if config.tie_word_embeddings:
        raise ValueError("SenseNova language head requires untied word embeddings.")

    expected_shape = [config.vocab_size, config.hidden_size]

    head_keys = {name for name in shapes if name.startswith("language_model.lm_head.")}

    if head_keys != {_LANGUAGE_HEAD_KEY}:
        raise ValueError("SenseNova language head index does not match the model.")

    if shapes[_LANGUAGE_HEAD_KEY] != expected_shape:
        raise ValueError(f"SenseNova language head has shape {shapes[_LANGUAGE_HEAD_KEY]}, expected {expected_shape}.")

    shard = next(path for path, keys in shards.items() if _LANGUAGE_HEAD_KEY in keys)

    return shard, config.hidden_size, config.vocab_size


def get_sensenova_language_head_size(directory: Path) -> int:
    """Size the independently cached BF16 output projection."""
    _, hidden_size, vocab_size = _inspect_sensenova_language_head(directory)
    return 2 * hidden_size * vocab_size


def load_sensenova_language_head(directory: Path) -> "nn.Linear":
    """Load the untied language output projection independently of the main model."""
    import torch
    from torch import nn

    from invokeai.backend.quantization.fp8_scaled import load_safetensors_checkpoint
    from invokeai.backend.util.state_dict_loading import reject_incomplete_load

    shard, hidden_size, vocab_size = _inspect_sensenova_language_head(directory)

    head = nn.Linear(
        hidden_size,
        vocab_size,
        bias=False,
        device="meta",
        dtype=torch.bfloat16,
    )

    tensors = load_safetensors_checkpoint(
        shard,
        select=lambda names: {key: name for key, name in names.items() if key == _LANGUAGE_HEAD_KEY},
        owned=True,
    )

    head.load_state_dict(
        {"weight": tensors[_LANGUAGE_HEAD_KEY]},
        strict=True,
        assign=True,
    )

    reject_incomplete_load(head, what="SenseNova language head")

    return head.eval()


SenseNovaExpert = Literal["understanding", "generation"]


def _expert_keys(keys: set[str], expert: SenseNovaExpert) -> set[str]:
    """Partition main-model weights by their native forward path."""
    if expert not in ("understanding", "generation"):
        raise ValueError(f"Unknown SenseNova expert: {expert!r}.")

    understanding = {key for key in keys if key.startswith("language_model.model.") and "_mot_gen" not in key}
    generation = {
        key
        for key in keys
        if key.startswith("fm_modules.") or (key.startswith("language_model.model.") and "_mot_gen" in key)
    }
    if not understanding or not generation or understanding | generation != keys:
        raise ValueError("Unsupported SenseNova expert weight layout.")

    return understanding if expert == "understanding" else generation


def get_sensenova_expert_size(directory: Path, expert: SenseNovaExpert) -> int:
    """Size only the BF16 tensors admitted for the selected expert."""
    _, _, shapes = inspect_sensenova_checkpoint(directory)
    main_keys = {key for key in shapes if not key.startswith((_VISION_ENCODER_PREFIX, "language_model.lm_head."))}
    return sum(2 * math.prod(shapes[key]) for key in _expert_keys(main_keys, expert))


def _retain_expert(model: "NEOChatModel", expert: SenseNovaExpert) -> None:
    """Remove unused modules before loading any checkpoint tensors.

    Both paths retain their own rotary buffers and native forward code.
    An expert instance must only be used for its corresponding path.
    """
    backbone = model.language_model.model
    decoder_modules = ("mlp", "input_layernorm", "post_attention_layernorm")
    attention_modules = ("q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "q_norm_hw", "k_norm", "k_norm_hw")

    if expert == "understanding":
        model.fm_modules = None
        backbone.norm_mot_gen = None
        suffix = "_mot_gen"
    else:
        backbone.embed_tokens = None
        backbone.norm = None
        suffix = ""

    for layer in backbone.layers:
        for name in decoder_modules:
            setattr(layer, name + suffix, None)
        for name in attention_modules:
            setattr(layer.self_attn, name + suffix, None)


def load_sensenova_checkpoint(directory: Path, *, expert: SenseNovaExpert | None = None) -> "NEOChatModel":
    """Load native BF16 weights, optionally restricted to one MoT expert.

    The default remains the unified model used by existing invocations.
    """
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
    if expert is not None:
        if config.llm_config.tie_word_embeddings:
            raise ValueError("SenseNova experts require untied word embeddings.")
        required_keys = _expert_keys(required_keys, expert)
        _retain_expert(model, expert)
        if set(model.state_dict()) != required_keys:
            raise ValueError("SenseNova expert module layout does not match its checkpoint keys.")

    state_dict: dict[str, torch.Tensor] = {}

    for shard, keys in shards.items():
        wanted = keys & required_keys
        if not wanted:
            continue
        state_dict.update(
            load_safetensors_checkpoint(
                shard,
                select=lambda names, wanted=wanted: {key: name for key, name in names.items() if key in wanted},
                owned=expert is not None,
            )
        )

    model.load_state_dict(state_dict, strict=True, assign=True)
    del state_dict

    reject_incomplete_load(model, what="SenseNova checkpoint")

    return model.eval()
