"""The region LoRAs of a transformer field: metadata, weight 0 and the family check of the loaders."""

import pytest

from invokeai.app.invocations.fields import TensorField
from invokeai.app.invocations.metadata import unwrap_metadata_value
from invokeai.app.invocations.model import (
    ModelIdentifierField,
    RegionalLoRAField,
    TransformerField,
    active_regional_loras,
    check_regional_lora_family,
)
from invokeai.backend.model_manager.taxonomy import BaseModelType, ModelType


def _model(key: str, model_type: ModelType) -> ModelIdentifierField:
    return ModelIdentifierField(key=key, hash=f"hash-{key}", name=key, base=BaseModelType.Flux, type=model_type)


@pytest.mark.parametrize(
    "regional",
    [[], [RegionalLoRAField(lora=_model("lora", ModelType.LoRA), weight=1.0, mask=TensorField(tensor_name="left"))]],
)
def test_metadata_unwraps_a_transformer_field(regional: list[RegionalLoRAField]) -> None:
    value = TransformerField(transformer=_model("main", ModelType.Main), loras=[], regional_loras=regional).model_dump()

    assert unwrap_metadata_value(value, label="model")["key"] == "main"
    # A custom label keeps the wrapper when it carries LoRAs, so that a recall restores them.
    assert unwrap_metadata_value(value, label="my label") == (value if regional else value["transformer"])


@pytest.mark.parametrize("dumped", [False, True])
def test_a_custom_label_keeps_a_wrapper_for_its_region_loras_alone(dumped: bool) -> None:
    lora = RegionalLoRAField(lora=_model("lora", ModelType.LoRA), weight=1.0, mask=TensorField(tensor_name="left"))
    field = TransformerField(transformer=_model("main", ModelType.Main), loras=[], regional_loras=[lora])
    value = field.model_dump() if dumped else field

    result = unwrap_metadata_value(value, label="my label")

    assert result is value


def test_weight_zero_region_loras_are_inactive() -> None:
    loras = [
        RegionalLoRAField(lora=_model(key, ModelType.LoRA), weight=weight, mask=TensorField(tensor_name="left"))
        for key, weight in (("a", 0.0), ("b", -0.5))
    ]

    assert active_regional_loras(loras) == [loras[1]]


@pytest.mark.parametrize("wrong", ["LoRA", "model"])
def test_a_regional_loader_refuses_another_family(wrong: str) -> None:
    right = _model("right", ModelType.Main)
    other = right.model_copy(update={"base": BaseModelType.ZImage, "name": "other"})
    lora, model = (other, right) if wrong == "LoRA" else (right, other)

    with pytest.raises(ValueError, match=f"for flux models, but the {wrong} 'other' is for z-image models"):
        check_regional_lora_family(BaseModelType.Flux, lora=lora, model=model)


def test_a_regional_loader_without_a_model_checks_the_lora_only() -> None:
    check_regional_lora_family(BaseModelType.Flux, lora=_model("lora", ModelType.LoRA), model=None)
