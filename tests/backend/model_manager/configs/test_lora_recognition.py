"""The LoRA config classes share one recognition per model on disk, which a family that cannot read the file does not
spoil for the others."""

import weakref
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import save_file

import invokeai.backend.model_manager.configs.lora as lora_config
from invokeai.backend.model_manager.configs.base import Config_Base
from invokeai.backend.model_manager.configs.factory import ModelConfigFactory
from invokeai.backend.model_manager.configs.identification_utils import InvalidMatchError, NotAMatchError
from invokeai.backend.model_manager.configs.lora import LoRA_LyCORIS_FLUX_Config
from invokeai.backend.model_manager.model_on_disk import ModelOnDisk
from invokeai.backend.model_manager.taxonomy import SD3VariantType
from tests.backend.patches.lora_conversions.lora_state_dicts import (
    anima_lora_peft_format,
    flux_lora_kohya_format,
    sd3_lora_diffusers_te_format,
    sd3_lora_kohya_format,
    z_image_lora_aitoolkit_format,
)


def _state_dict(keys: dict) -> dict[str, torch.Tensor]:
    return {k: torch.zeros(()).expand(list(v[0] if isinstance(v, tuple) else v)) for k, v in keys.items()}


class _Model:
    """The surface of `ModelOnDisk` the LoRA config classes read."""

    def __init__(self, state_dict: dict[str, torch.Tensor]):
        self.path = Path("/models/lora.safetensors")
        self.state_dict = state_dict

    def load_state_dict(self, path: Path | None = None) -> dict[str, torch.Tensor]:
        return self.state_dict

    def metadata(self, path: Path | None = None) -> dict[str, Any]:
        return {}


_FIELDS = {
    "hash": "h",
    "path": "/models/lora.safetensors",
    "file_size": 0,
    "name": "lora",
    "source": "s",
    "source_type": "path",
}
_SINGLE_FILE_CLASSES = [
    c for c in Config_Base.CONFIG_CLASSES if c.__module__ == lora_config.__name__ and "Diffusers" not in c.__name__
]


@pytest.fixture
def recognitions(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """The size of each state dict recognized."""
    calls: list[int] = []
    recognize = lora_config.recognize_lora

    def counting(state_dict, metadata):
        calls.append(len(state_dict))
        return recognize(state_dict, metadata)

    monkeypatch.setattr(lora_config, "recognize_lora", counting)
    monkeypatch.setattr(lora_config, "raise_if_not_file", lambda mod: None)
    return calls


def _probe_every_class(model: _Model) -> list[str]:
    accepted = []
    for cls in _SINGLE_FILE_CLASSES:
        try:
            cls.from_model_on_disk(model, dict(_FIELDS))
        except (NotAMatchError, InvalidMatchError):
            continue
        accepted.append(cls.__name__)
    return accepted


def test_every_class_reads_one_recognition_per_state_dict(recognitions: list[int]) -> None:
    flux = _state_dict(flux_lora_kohya_format.state_dict_keys)
    model = _Model(flux)

    assert _probe_every_class(model) == ["LoRA_LyCORIS_FLUX_Config"]
    assert recognitions == [len(flux)]

    # The model now reads another state dict (a test swapping it, a re-read): recognized afresh.
    sd3 = _state_dict(sd3_lora_kohya_format.state_dict_keys)
    model.state_dict = sd3
    assert _probe_every_class(model) == ["LoRA_LyCORIS_SD3_Config"]
    assert recognitions == [len(flux), len(sd3)]


def test_the_recognition_does_not_keep_its_model_alive(recognitions: list[int]) -> None:
    model = _Model(_state_dict(flux_lora_kohya_format.state_dict_keys))
    LoRA_LyCORIS_FLUX_Config.from_model_on_disk(model, dict(_FIELDS))
    alive = weakref.ref(model)

    del model

    assert alive() is None


@pytest.mark.parametrize(
    ("keys", "claimed_by"),
    [
        (z_image_lora_aitoolkit_format.state_dict_keys, lora_config.LoRA_LyCORIS_ZImage_Config),
        (anima_lora_peft_format.state_dict_keys, lora_config.LoRA_LyCORIS_Anima_Config),
    ],
    ids=["z-image", "anima"],
)
def test_a_pickle_with_an_integer_key_is_still_identified_as_its_family(
    keys: dict, claimed_by: type[Config_Base], tmp_path: Path
) -> None:
    """Earlier families' fingerprints read every key as a string; one that fails on this file does not own it."""
    state_dict: dict[str | int, torch.Tensor] = dict(_state_dict(keys))
    state_dict[0] = torch.zeros(1)
    path = tmp_path / "lora.ckpt"
    torch.save(state_dict, path)

    assert type(ModelConfigFactory.from_model_on_disk(path).config) is claimed_by


def _sd3_at_width(keys: dict, width: int) -> dict:
    return {k: [width if d == 1536 else d for d in (v[0] if isinstance(v, tuple) else v)] for k, v in keys.items()}


def _sd_cross_attention(context_width: int) -> dict:
    """A kohya UNet layer whose input is the text embedding: 2048 wide for SDXL, 768 for SD 1."""
    layer = "lora_unet_down_blocks_1_attentions_0_transformer_blocks_0_attn2_to_k"
    return {f"{layer}.lora_down.weight": [4, context_width], f"{layer}.lora_up.weight": [640, 4]}


@pytest.mark.parametrize(
    ("weights", "checkpoint", "claimed_by", "fields"),
    [
        # The copy is SD 3 Large: reading it instead would show in the variant.
        (
            sd3_lora_diffusers_te_format.state_dict_keys,
            _sd3_at_width(sd3_lora_diffusers_te_format.state_dict_keys, 2432),
            "LoRA_Diffusers_SD3_Config",
            {"variant": SD3VariantType.Medium},
        ),
        (_sd_cross_attention(2048), _sd_cross_attention(768), "LoRA_Diffusers_SDXL_Config", {}),
    ],
    ids=["sd3", "sdxl"],
)
def test_a_folder_is_identified_by_its_weights_not_by_a_checkpoint_beside_them(
    weights: dict, checkpoint: dict, claimed_by: str, fields: dict[str, Any], tmp_path: Path
) -> None:
    """A diffusers training script leaves `checkpoint-N/` copies next to the final `pytorch_lora_weights.safetensors`."""
    for path, keys in ((tmp_path, weights), (tmp_path / "checkpoint-500", checkpoint)):
        path.mkdir(exist_ok=True)
        tensors = {k: t.contiguous() for k, t in _state_dict(keys).items()}
        save_file(tensors, path / "pytorch_lora_weights.safetensors")
    folder_fields = {**_FIELDS, "path": str(tmp_path), "source": str(tmp_path)}

    accepted = {}
    for cls in Config_Base.CONFIG_CLASSES:
        if cls.__module__ != lora_config.__name__:
            continue
        try:
            accepted[cls.__name__] = cls.from_model_on_disk(ModelOnDisk(tmp_path), dict(folder_fields))
        except (NotAMatchError, InvalidMatchError):
            continue

    assert list(accepted) == [claimed_by]
    assert {name: getattr(accepted[claimed_by], name) for name in fields} == fields
