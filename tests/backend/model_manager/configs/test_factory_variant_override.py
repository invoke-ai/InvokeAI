"""A `variant` override reaches the config the factory picks.

Install requests and starter models pass `variant` through `ModelConfigFactory.from_model_on_disk`. Two things could
lose it: a config that passed `variant` as a keyword next to `**override_fields` without taking it out of the
overrides first (a `TypeError` the factory records as a non-match, so the class silently drops out), and candidates
sharing one fields dict, where an earlier candidate popping the override hides it from later ones.
"""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import save_file

from invokeai.backend.model_manager.configs.base import Config_Base
from invokeai.backend.model_manager.configs.factory import ModelConfigFactory
from invokeai.backend.model_manager.configs.identification_utils import NotAMatchError
from invokeai.backend.model_manager.configs.main import Main_SDNQ_Diffusers_ZImage_Config
from invokeai.backend.model_manager.configs.mistral_encoder import MistralEncoder_Diffusers_Config
from invokeai.backend.model_manager.configs.qwen3_encoder import Qwen3Encoder_Qwen3Encoder_Config
from invokeai.backend.model_manager.model_on_disk import ModelOnDisk
from invokeai.backend.model_manager.taxonomy import MistralVariantType, Qwen3VariantType, ZImageVariantType


def _make_sdnq_zimage_turbo_folder(root: Path) -> Path:
    """A minimal SDNQ ZImagePipeline folder whose scheduler shift (3.0) identifies it as Turbo."""
    transformer_dir = root / "transformer"
    transformer_dir.mkdir(parents=True)
    (root / "model_index.json").write_text(
        json.dumps({"_class_name": "ZImagePipeline", "transformer": ["diffusers", "ZImageTransformer2DModel"]}),
        encoding="utf-8",
    )
    (transformer_dir / "config.json").write_text(
        json.dumps({"_class_name": "ZImageTransformer2DModel"}), encoding="utf-8"
    )
    (transformer_dir / "quantization_config.json").write_text(
        json.dumps({"quant_method": "sdnq", "weights_dtype": "uint4", "group_size": 128}), encoding="utf-8"
    )
    save_file(
        {"transformer_blocks.0.attn.to_q.weight": torch.zeros(64, 32, dtype=torch.uint8)},
        str(transformer_dir / "diffusion_pytorch_model.safetensors"),
    )
    scheduler_dir = root / "scheduler"
    scheduler_dir.mkdir()
    (scheduler_dir / "scheduler_config.json").write_text(json.dumps({"shift": 3.0}), encoding="utf-8")
    return root


def _make_mistral24b_encoder_folder(root: Path) -> Path:
    """BFL's FLUX.2 `text_encoder` folder, which identifies by its config.json alone."""
    root.mkdir(parents=True)
    (root / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Mistral3ForConditionalGeneration"],
                "text_config": {"hidden_size": 5120, "intermediate_size": 32768, "num_hidden_layers": 40},
            }
        ),
        encoding="utf-8",
    )
    return root


def _make_qwen3_8b_encoder_folder(root: Path) -> Path:
    """A FLUX.2 Klein 9B `text_encoder+tokenizer` download, whose config.json names the 8B geometry."""
    text_encoder = root / "text_encoder"
    text_encoder.mkdir(parents=True)
    (text_encoder / "config.json").write_text(
        json.dumps({"architectures": ["Qwen3ForCausalLM"], "hidden_size": 4096}), encoding="utf-8"
    )
    save_file({"model.embed_tokens.weight": torch.zeros(8, 4096)}, str(text_encoder / "model.safetensors"))
    (root / "tokenizer").mkdir()
    (root / "tokenizer" / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    return root


@pytest.mark.parametrize(
    ("make_folder", "expected_class", "variant"),
    [
        (_make_mistral24b_encoder_folder, MistralEncoder_Diffusers_Config, MistralVariantType.Mistral24B),
        (_make_qwen3_8b_encoder_folder, Qwen3Encoder_Qwen3Encoder_Config, Qwen3VariantType.Qwen3_8B),
    ],
    ids=["mistral", "qwen3"],
)
def test_encoder_still_identifies_when_its_variant_is_passed(
    tmp_path: Path, make_folder: Callable[[Path], Path], expected_class: type[Config_Base], variant: Any
) -> None:
    """The encoder configs determine the variant from the weights' geometry; naming the same variant explicitly in an
    install request must not make them drop out of identification."""
    root = make_folder(tmp_path / "encoder")

    result = ModelConfigFactory.from_model_on_disk(root, override_fields={"variant": variant}, allow_unknown=False)

    assert isinstance(result.config, expected_class)
    assert result.config.variant is variant


class _ConsumesOverrides:
    """Another candidate that takes the overrides it was given and then declines the model, as a real config does
    when it pops `variant` and a later check fails."""

    model_fields: dict[str, Any] = {}

    @classmethod
    def from_model_on_disk(cls, mod: ModelOnDisk, override_fields: dict[str, Any]) -> Config_Base:
        override_fields.clear()
        raise NotAMatchError("declined after consuming the overrides")


def test_variant_override_wins_over_detection(tmp_path: Path) -> None:
    root = _make_sdnq_zimage_turbo_folder(tmp_path / "z-image-sdnq")

    result = ModelConfigFactory.from_model_on_disk(
        root, override_fields={"variant": ZImageVariantType.ZBase}, allow_unknown=False
    )

    assert isinstance(result.config, Main_SDNQ_Diffusers_ZImage_Config)
    assert result.config.variant is ZImageVariantType.ZBase


@pytest.mark.parametrize("consumer_first", [True, False], ids=["consumer-first", "consumer-last"])
def test_variant_override_survives_candidates_that_consume_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, consumer_first: bool
) -> None:
    root = _make_sdnq_zimage_turbo_folder(tmp_path / "z-image-sdnq")
    candidates = [_ConsumesOverrides, Main_SDNQ_Diffusers_ZImage_Config]
    monkeypatch.setattr(Config_Base, "CONFIG_CLASSES", candidates if consumer_first else candidates[::-1])

    result = ModelConfigFactory.from_model_on_disk(
        root, override_fields={"variant": ZImageVariantType.ZBase}, allow_unknown=False
    )

    assert isinstance(result.config, Main_SDNQ_Diffusers_ZImage_Config)
    assert result.config.variant is ZImageVariantType.ZBase
