"""The walk over `LORA_FAMILIES`: the first family that owns a state dict decides it."""

import pytest

import invokeai.backend.patches.lora_conversions.lora_families as lora_families
from invokeai.backend.model_manager.taxonomy import BaseModelType, ModelType
from invokeai.backend.patches.lora_conversions.lora_families import (
    LoRAFamily,
    LoRARefusal,
    raise_if_registered_by_an_earlier_version,
    recognize_lora,
)


def _family(name: str, marker: str, judge) -> LoRAFamily:
    return LoRAFamily(
        name,
        ModelType.LoRA,
        (BaseModelType.Any,),
        owns=lambda p: any(marker in key for key in p.keys),
        judge=judge,
        convert=lambda state_dict, load: pytest.fail("identification never converts"),
    )


def test_a_state_dict_two_families_own_goes_to_the_earlier_one(monkeypatch: pytest.MonkeyPatch) -> None:
    earlier = _family("earlier", "shared", lambda p: BaseModelType.Flux)
    later = _family("later", "shared", lambda p: BaseModelType.Wan)
    monkeypatch.setattr(lora_families, "LORA_FAMILIES", (earlier, later))

    recognition = recognize_lora({"shared.lora_A.weight": None}, {})

    assert recognition is not None
    assert recognition.family is earlier
    assert recognition.verdict is BaseModelType.Flux


def test_the_owners_refusal_is_final_for_the_walk(monkeypatch: pytest.MonkeyPatch) -> None:
    refusing = _family("refusing", "shared", lambda p: LoRARefusal("not applicable"))
    accepting = _family("accepting", "shared", lambda p: BaseModelType.Wan)
    monkeypatch.setattr(lora_families, "LORA_FAMILIES", (refusing, accepting))

    recognition = recognize_lora({"shared.lora_A.weight": None}, {})

    assert recognition is not None
    assert recognition.family is refusing
    assert recognition.verdict == LoRARefusal("not applicable")


def test_a_fingerprint_that_cannot_read_the_state_dict_stops_recognition(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unreadable(p):
        raise AttributeError("'int' object has no attribute 'startswith'")

    failing = LoRAFamily(
        "failing", ModelType.LoRA, (BaseModelType.Any,), owns=unreadable, judge=pytest.fail, convert=pytest.fail
    )
    later = _family("later", "shared", lambda p: BaseModelType.Wan)
    monkeypatch.setattr(lora_families, "LORA_FAMILIES", (failing, later))

    recognition = recognize_lora({0: None, "shared.lora_A.weight": None}, {})

    assert recognition is None


def test_a_failed_legacy_registration_check_reports_the_unreadable_fingerprint(monkeypatch: pytest.MonkeyPatch) -> None:
    def unreadable(_probe):
        raise IndexError("missing tensor dimension")

    family = LoRAFamily(
        "Newer",
        ModelType.LoRA,
        (BaseModelType.Flux3,),
        owns=unreadable,
        judge=pytest.fail,
        convert=pytest.fail,
        registered_earlier_as={BaseModelType.Flux: "FLUX.1"},
    )
    monkeypatch.setattr(lora_families, "LORA_FAMILIES", (family,))

    with pytest.raises(ValueError, match="Could not check the Newer LoRA fingerprint: missing tensor dimension"):
        raise_if_registered_by_an_earlier_version({}, "lora", BaseModelType.Flux)
