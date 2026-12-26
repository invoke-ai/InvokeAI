"""Every LoRA layout in the corpus belongs to one family: one config class claims it, or one refuses it, or none
does. `Config_Base.CONFIG_CLASSES` is a set, so a second claimant would make the result depend on probe order.

A file a family claims also converts: the loader's conversion of it succeeds with at least one layer. For a family with
a key parse that is a conversion in full: no key is refused, every key of the file is a mapped layer's or ignored, and
the patch holds exactly the layers the parse maps.
"""

from collections.abc import Iterable
from pathlib import Path
from typing import Any

import pytest
import torch

from invokeai.backend.model_manager.configs import lora as lora_configs
from invokeai.backend.model_manager.configs.base import Config_Base
from invokeai.backend.model_manager.configs.identification_utils import InvalidMatchError, NotAMatchError
from invokeai.backend.model_manager.model_on_disk import ModelOnDisk
from invokeai.backend.patches.lora_conversions.lora_families import LoRALoad, lora_family_for
from invokeai.backend.patches.lora_conversions.lora_key_parse import is_bundled_embedding
from invokeai.backend.patches.lora_conversions.lycoris_flat_lora_constants import lycoris_flat_family
from invokeai.backend.patches.lora_conversions.lycoris_flat_lora_conversion_utils import (
    lora_model_from_lycoris_flat_state_dict,
)
from invokeai.backend.patches.lora_conversions.peft_adapter_utils import normalize_peft_adapter_names
from tests.backend.model_manager.configs.lora_family_corpus import CASES, Case, Claimed, Refused

LORA_CONFIGS = sorted(
    (cls for cls in Config_Base.CONFIG_CLASSES if cls.__module__ == lora_configs.__name__), key=lambda c: c.__name__
)
_DTYPES = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}


class _HeaderOnDisk(ModelOnDisk):
    """A file, or a diffusers folder holding `pytorch_lora_weights.safetensors`, as identification reads it: the
    header's shapes as `meta` tensors, PEFT adapter names stripped, and its metadata."""

    def __init__(self, path: Path, keys: dict[str, Any], metadata: dict[str, str]):
        super().__init__(path)
        tensors = {}
        for key, value in keys.items():
            shape, dtype = value if isinstance(value, tuple) else (value, "F32")
            tensors[key] = torch.empty(shape, dtype=_DTYPES[dtype], device="meta")
        self._state_dict = normalize_peft_adapter_names(tensors)
        self._metadata = metadata

    def load_state_dict(self, path: Path | None = None) -> dict[str, torch.Tensor]:
        return self._state_dict

    def metadata(self, path: Path | None = None) -> dict[str, Any]:
        return self._metadata


def _probe(cls: type[Config_Base], mod: ModelOnDisk) -> Config_Base | NotAMatchError | InvalidMatchError:
    path = str(mod.path)
    fields = {"hash": "h", "path": path, "file_size": 0, "name": "lora", "source": path, "source_type": "path"}
    try:
        return cls.from_model_on_disk(mod, fields)
    except (NotAMatchError, InvalidMatchError) as error:
        return error


@pytest.mark.parametrize("case", CASES, ids=[case.id for case in CASES])
def test_one_family_decides_a_lora(case: Case, tmp_path: Path) -> None:
    if case.folder:
        path = tmp_path / "lora"
        path.mkdir()
        (path / "pytorch_lora_weights.safetensors").touch()
    else:
        path = tmp_path / case.file_name
        path.touch()
    mod = _HeaderOnDisk(path, case.keys, case.metadata)

    outcomes = {cls: _probe(cls, mod) for cls in LORA_CONFIGS}
    claimed = {cls.__name__: config for cls, config in outcomes.items() if isinstance(config, Config_Base)}
    refusals = {cls: str(error) for cls, error in outcomes.items() if isinstance(error, InvalidMatchError)}
    seen = f"claimed by {list(claimed)}, refused by {[(cls.__name__, msg) for cls, msg in refusals.items()]}"

    if isinstance(case.expected, Claimed):
        assert len(claimed) == 1 and not refusals, seen
        (config,) = claimed.values()
        assert {name: getattr(config, name) for name in case.expected.fields} == case.expected.fields
    elif isinstance(case.expected, Refused):
        assert not claimed and len(refusals) == 1, seen
        ((cls, message),) = refusals.items()
        assert cls.model_fields["base"].default is case.expected.base, seen
        assert all(reason in message for reason in case.expected.reasons), message
    else:
        assert not claimed and not refusals, seen


# Claimed files whose conversion fails for a reason older than the family table; each is its own bug to fix.
_KNOWN_CONVERSION_FAILURES = {
    "flux1-folder": "`_convert_flux` raises for ModelFormat.Diffusers before any family-specific conversion",
    "flux2-klein-folder": "`_convert_flux` raises for ModelFormat.Diffusers before any family-specific conversion",
    "flux_lokr_bfl": "identified as FLUX.2 (Klein 4B is as wide as FLUX.1), whose fused-qkv LoKr split needs rows "
    "divisible by 3; the fixture's FLUX.1 qkv LoKr has 1024",
}
_CLAIMED_IDS = {case.id for case in CASES if isinstance(case.expected, Claimed)}
assert set(_KNOWN_CONVERSION_FAILURES) <= _CLAIMED_IDS, "a known failure names a case the corpus does not claim"
_CLAIMED = [
    pytest.param(
        case,
        id=case.id,
        marks=pytest.mark.xfail(strict=True, raises=ValueError, reason=_KNOWN_CONVERSION_FAILURES[case.id])
        if case.id in _KNOWN_CONVERSION_FAILURES
        else (),
    )
    for case in CASES
    if isinstance(case.expected, Claimed)
]


def _applied_as(layer_keys: Iterable[str]) -> set[str]:
    """The patch keys a parse's layers apply as: a fused `attention.qkv` is cut into query, key and value Linears."""
    return {
        f"{key.removesuffix('qkv')}{leaf}" if key.endswith(".attention.qkv") else key
        for key in layer_keys
        for leaf in (("to_q", "to_k", "to_v") if key.endswith(".attention.qkv") else ("",))
    }


@pytest.mark.parametrize("case", _CLAIMED)
def test_a_claimed_lora_converts(case: Case) -> None:
    """Converts as `LoRALoader._load_model` does after reading the file (it has no function to share)."""
    assert isinstance(case.expected, Claimed)
    fields = case.expected.fields
    tensors = {}
    for key, value in case.keys.items():
        shape, dtype = value if isinstance(value, tuple) else (value, "F32")
        tensors[key] = torch.zeros((), dtype=_DTYPES[dtype]).expand(shape)
    # As the loader reads it: PEFT adapter names stripped, bundled embeddings dropped.
    seen_by_identification = normalize_peft_adapter_names(tensors)
    state_dict = {key: value for key, value in seen_by_identification.items() if not is_bundled_embedding(key)}

    if lycoris_flat_family(state_dict) is not None:
        patch = lora_model_from_lycoris_flat_state_dict(state_dict, base=fields["base"])
        family = None
    else:
        family = lora_family_for(fields["type"], fields["base"])
        assert family is not None
        load = LoRALoad(name="lora", base=fields["base"], format=fields["format"], read_metadata=lambda: case.metadata)
        patch = family.convert(state_dict, load)
    assert patch.layers

    if family is not None and family.parse is not None:
        keys = family.parse(seen_by_identification)
        assert not keys.refused
        sources = [source for layer in keys.layers.values() for source in layer.values()]
        assert sorted([*sources, *keys.ignored]) == sorted(seen_by_identification), "every key exactly once"
        assert set(patch.layers) == _applied_as(keys.layers)
