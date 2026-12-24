"""Every LoRA layout in the corpus belongs to one family: one config class claims it, or one refuses it, or none
does. `Config_Base.CONFIG_CLASSES` is a set, so a second claimant would make the result depend on probe order.
"""

from pathlib import Path
from typing import Any

import pytest
import torch

from invokeai.backend.model_manager.configs import lora as lora_configs
from invokeai.backend.model_manager.configs.base import Config_Base
from invokeai.backend.model_manager.configs.identification_utils import InvalidMatchError, NotAMatchError
from invokeai.backend.model_manager.model_on_disk import ModelOnDisk
from invokeai.backend.model_manager.taxonomy import BaseModelType, ModelType
from invokeai.backend.patches.lora_conversions.lora_families import lora_family_for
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


def _probe(
    cls: type[Config_Base], mod: ModelOnDisk, base: BaseModelType | None = None
) -> Config_Base | NotAMatchError | InvalidMatchError:
    path = str(mod.path)
    fields = {"hash": "h", "path": path, "file_size": 0, "name": "lora", "source": path, "source_type": "path"}
    if base is not None:
        fields["base"] = base
    try:
        return cls.from_model_on_disk(mod, fields)
    except (NotAMatchError, InvalidMatchError) as error:
        return error


@pytest.mark.parametrize("case", CASES, ids=[case.id for case in CASES])
def test_one_family_decides_a_lora(case: Case, tmp_path: Path) -> None:
    if case.folder:
        path = tmp_path / case.file_name.removesuffix(".safetensors")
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


# Refused because of the base the file's name or content implies: another base named explicitly may take the file.
_REFUSAL_DEPENDS_ON_BASE = {
    ("ideogram46-split-lokr-without-evidence", BaseModelType.Ideogram46),
    ("ideogram46-fused-lokr-named", BaseModelType.Ideogram4),
}
_REFUSED_PER_BASE = [
    pytest.param(case, base, id=f"{case.id}-{base.value}")
    for case in CASES
    if isinstance(case.expected, Refused)
    for base in lora_family_for(ModelType.LoRA, case.expected.base).bases  # type: ignore[union-attr]
    if (case.id, base) not in _REFUSAL_DEPENDS_ON_BASE
]


@pytest.mark.parametrize(("case", "base"), _REFUSED_PER_BASE)
def test_a_refusal_survives_an_explicit_base_of_the_family(case: Case, base: BaseModelType, tmp_path: Path) -> None:
    """An install that names the base (`base: ...` in the request) leaves only that base's config as a candidate. A
    final refusal said by the family's first base would then reach nobody, and the file would install as Unknown."""
    assert isinstance(case.expected, Refused)
    if case.folder:
        path = tmp_path / case.file_name.removesuffix(".safetensors")
        path.mkdir()
        (path / "pytorch_lora_weights.safetensors").touch()
    else:
        path = tmp_path / case.file_name
        path.touch()
    mod = _HeaderOnDisk(path, case.keys, case.metadata)

    outcomes = {cls: _probe(cls, mod, base) for cls in LORA_CONFIGS}
    claimed = [cls.__name__ for cls, config in outcomes.items() if isinstance(config, Config_Base)]
    refusals = {cls: str(error) for cls, error in outcomes.items() if isinstance(error, InvalidMatchError)}

    assert not claimed
    assert [cls.model_fields["base"].default for cls in refusals] == [base], refusals


def test_a_split_lokr_installs_as_ideogram_46_when_the_request_names_it(tmp_path: Path) -> None:
    case = next(case for case in CASES if case.id == "ideogram46-split-lokr-without-evidence")
    path = tmp_path / case.file_name
    path.touch()
    mod = _HeaderOnDisk(path, case.keys, case.metadata)

    claimed = [
        cls.__name__ for cls in LORA_CONFIGS if isinstance(_probe(cls, mod, BaseModelType.Ideogram46), Config_Base)
    ]

    assert claimed == ["LoRA_LyCORIS_Ideogram46_Config"]


@pytest.mark.parametrize(
    ("case_id", "base", "subject"),
    [
        ("ideogram4-dora", BaseModelType.Ideogram46, "Ideogram 4.6 LoRA cannot be applied"),
        ("ideogram46-dora", BaseModelType.Ideogram4, "Ideogram 4 LoRA cannot be applied"),
        ("ideogram46-dora", BaseModelType.Ideogram46, "Ideogram 4.6 LoRA cannot be applied"),
    ],
)
def test_a_refusal_under_an_explicit_base_names_that_base(
    case_id: str, base: BaseModelType, subject: str, tmp_path: Path
) -> None:
    case = next(case for case in CASES if case.id == case_id)
    path = tmp_path / case.file_name
    path.touch()
    mod = _HeaderOnDisk(path, case.keys, case.metadata)

    messages = [
        str(outcome) for cls in LORA_CONFIGS if isinstance(outcome := _probe(cls, mod, base), InvalidMatchError)
    ]

    assert len(messages) == 1 and messages[0].startswith(subject), messages
