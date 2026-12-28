"""Identification of llama.cpp Qwen3.5 GGUFs as text encoders, through the whole config factory.

Fixtures are real GGUF files with llama.cpp's names, the real embedding width and stub tensors otherwise.
"""

from pathlib import Path
from typing import Any

import gguf
import numpy as np
import pytest

from invokeai.backend.model_manager.configs.factory import ModelClassificationResult, ModelConfigFactory
from invokeai.backend.model_manager.configs.identification_utils import InvalidMatchError
from invokeai.backend.model_manager.configs.qwen3_5_encoder import Qwen35Encoder_GGUF_Config
from invokeai.backend.model_manager.taxonomy import ModelFormat, ModelType, Qwen35VariantType

_NUM_LAYERS = 32


def _write(
    path: Path,
    *,
    architecture: str = "qwen35",
    width: int | None = 2560,
    layers: range = range(_NUM_LAYERS),
    final_norm: bool = True,
    linear_attention: str = "attn_qkv",
) -> Path:
    writer = gguf.GGUFWriter(str(path), architecture)
    stub = np.zeros((4, 4), dtype=np.float32)
    if width is not None:
        writer.add_tensor("token_embd.weight", np.zeros((2, width), dtype=np.float32))
    for index in layers:
        writer.add_tensor(f"blk.{index}.{'attn_q' if index % 4 == 3 else linear_attention}.weight", stub)
    if final_norm:
        writer.add_tensor("output_norm.weight", np.zeros(4, dtype=np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return path


def _identify(path: Path, fields: dict[str, Any] | None = None) -> ModelClassificationResult:
    return ModelConfigFactory.from_model_on_disk(path, fields, hash_algo="random", allow_unknown=True)


def _refusal(result: ModelClassificationResult) -> str:
    # Final, not "unknown": nothing is written to the database.
    assert result.config is None
    refusal = result.details[Qwen35Encoder_GGUF_Config.__name__]
    assert isinstance(refusal, InvalidMatchError)
    return str(refusal)


@pytest.mark.parametrize("linear_attention", ["attn_qkv", "attn_qkv_gate"])
@pytest.mark.parametrize(
    ("width", "variant"), [(2560, Qwen35VariantType.Qwen35_4B), (4096, Qwen35VariantType.Qwen35_9B)]
)
def test_a_language_model_gguf_is_the_encoder_of_its_size_and_nothing_else(
    tmp_path: Path, width: int, variant: Qwen35VariantType, linear_attention: str
) -> None:
    result = _identify(_write(tmp_path / "Qwen3.5.gguf", width=width, linear_attention=linear_attention))

    assert [type(config) for config in result.all_matches] == [Qwen35Encoder_GGUF_Config]
    assert result.config is not None
    assert result.config.type is ModelType.Qwen35Encoder
    assert result.config.format is ModelFormat.GGUFQuantized
    assert result.config.variant is variant
    assert result.config.roles == []


def test_an_mtp_block_after_the_last_layer_changes_nothing(tmp_path: Path) -> None:
    result = _identify(_write(tmp_path / "Qwen3.5.gguf", layers=range(_NUM_LAYERS + 1)))

    assert isinstance(result.config, Qwen35Encoder_GGUF_Config)


def test_a_file_with_only_the_mtp_head_is_refused(tmp_path: Path) -> None:
    result = _identify(_write(tmp_path / "Qwen3.5-MTP.gguf", layers=range(_NUM_LAYERS, _NUM_LAYERS + 1)))

    assert "multi-token-prediction" in _refusal(result)


def test_a_file_without_its_embedding_is_refused(tmp_path: Path) -> None:
    assert "token embedding" in _refusal(_identify(_write(tmp_path / "Qwen3.5.gguf", width=None)))


def test_a_truncated_file_is_refused_whatever_variant_the_caller_names(tmp_path: Path) -> None:
    path = _write(tmp_path / "Qwen3.5.gguf", layers=range(20))

    result = _identify(path, {"type": ModelType.Qwen35Encoder, "variant": Qwen35VariantType.Qwen35_4B})

    assert "first missing: 20" in _refusal(result)


def test_only_the_9b_needs_its_final_norm(tmp_path: Path) -> None:
    """Anima reads the 4B's intermediate layers, MOSS-Image the 9B after the norm."""
    small = _identify(_write(tmp_path / "4b.gguf", final_norm=False))
    large = _identify(_write(tmp_path / "9b.gguf", width=4096, final_norm=False))

    assert isinstance(small.config, Qwen35Encoder_GGUF_Config)
    assert "output_norm.weight" in _refusal(large)


def test_a_size_no_model_here_uses_is_refused_naming_its_width(tmp_path: Path) -> None:
    assert "1024" in _refusal(_identify(_write(tmp_path / "Qwen3.5-0.8B.gguf", width=1024)))


@pytest.mark.parametrize("architecture", ["qwen3", "qwen35moe"])
def test_another_architecture_is_not_this_encoder(tmp_path: Path, architecture: str) -> None:
    result = _identify(_write(tmp_path / "other.gguf", architecture=architecture))

    assert not isinstance(result.config, Qwen35Encoder_GGUF_Config)
