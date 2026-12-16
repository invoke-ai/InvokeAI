"""MiniMax-H3-Image model loader: where each submodel comes from, and the errors that name the starter to install."""

from types import SimpleNamespace

import pytest

from invokeai.app.invocations.minimax_h3_image.minimax_h3_image_model_loader import MiniMaxH3ImageModelLoaderInvocation
from invokeai.app.invocations.model import ModelIdentifierField
from invokeai.backend.model_manager.taxonomy import BaseModelType, ModelFormat, ModelType, SubModelType

_FOLDER_SUBMODELS = {SubModelType.Transformer, SubModelType.VAE, SubModelType.Tokenizer, SubModelType.Processor}


def _identifier(key: str, base: BaseModelType = BaseModelType.MiniMaxH3Image, type_: ModelType = ModelType.Main):
    return ModelIdentifierField(key=key, hash=f"hash-{key}", name=key, base=base, type=type_)


def _folder(*, text_encoder: bool, components_only: bool = False, base=BaseModelType.MiniMaxH3Image):
    submodels = _FOLDER_SUBMODELS | ({SubModelType.TextEncoder} if text_encoder else set())
    return SimpleNamespace(
        name="folder",
        base=base,
        type=ModelType.Main,
        format=ModelFormat.Diffusers,
        submodels=dict.fromkeys(submodels),
        components_only=components_only,
    )


_CHECKPOINT = SimpleNamespace(
    name="int8", base=BaseModelType.MiniMaxH3Image, type=ModelType.Main, format=ModelFormat.Checkpoint
)
_ENCODER = SimpleNamespace(
    name="encoder", base=BaseModelType.MiniMaxH3, type=ModelType.Qwen3VLEncoder, format=ModelFormat.Checkpoint
)


def _load(configs: dict[str, SimpleNamespace], **fields):
    context = SimpleNamespace(
        models=SimpleNamespace(exists=lambda key: key in configs, get_config=lambda key: configs[key])
    )
    node = MiniMaxH3ImageModelLoaderInvocation(id="loader", **fields)
    return node.invoke(context)


def _sources(output) -> dict[str, tuple[str, SubModelType]]:
    text = output.text_encoder
    return {
        "transformer": (output.transformer.transformer.key, output.transformer.transformer.submodel_type),
        "vae": (output.vae.vae.key, output.vae.vae.submodel_type),
        "tokenizer": (text.tokenizer.key, text.tokenizer.submodel_type),
        "processor": (text.processor.key, text.processor.submodel_type),
        "text_encoder": (text.text_encoder.key, text.text_encoder.submodel_type),
    }


def test_a_folder_with_its_own_encoder_supplies_everything() -> None:
    output = _load({"main": _folder(text_encoder=True)}, model=_identifier("main"))

    assert _sources(output) == {
        "transformer": ("main", SubModelType.Transformer),
        "vae": ("main", SubModelType.VAE),
        "tokenizer": ("main", SubModelType.Tokenizer),
        "processor": ("main", SubModelType.Processor),
        "text_encoder": ("main", SubModelType.TextEncoder),
    }
    assert output.transformer.loras == []


def test_an_explicit_encoder_replaces_the_folders_and_a_folder_without_one_needs_it() -> None:
    configs = {"main": _folder(text_encoder=False), "enc": _ENCODER}

    output = _load(
        configs, model=_identifier("main"), qwen3_vl_encoder_model=_identifier("enc", BaseModelType.MiniMaxH3)
    )

    sources = _sources(output)
    assert sources["text_encoder"] == ("enc", SubModelType.TextEncoder)
    assert sources["tokenizer"] == ("main", SubModelType.Tokenizer)

    configs["main"] = _folder(text_encoder=True)
    output = _load(
        configs, model=_identifier("main"), qwen3_vl_encoder_model=_identifier("enc", BaseModelType.MiniMaxH3)
    )
    assert _sources(output)["text_encoder"] == ("enc", SubModelType.TextEncoder)


def test_a_single_file_transformer_takes_its_components_from_the_component_source_and_the_explicit_encoder() -> None:
    configs = {"main": _CHECKPOINT, "src": _folder(text_encoder=False, components_only=True), "enc": _ENCODER}

    output = _load(
        configs,
        model=_identifier("main"),
        component_source=_identifier("src"),
        qwen3_vl_encoder_model=_identifier("enc", BaseModelType.MiniMaxH3),
    )

    assert _sources(output) == {
        "transformer": ("main", SubModelType.Transformer),
        "vae": ("src", SubModelType.VAE),
        "tokenizer": ("src", SubModelType.Tokenizer),
        "processor": ("src", SubModelType.Processor),
        "text_encoder": ("enc", SubModelType.TextEncoder),
    }


def test_a_single_file_transformer_can_take_the_encoder_of_a_full_component_source() -> None:
    configs = {"main": _CHECKPOINT, "src": _folder(text_encoder=True)}

    output = _load(configs, model=_identifier("main"), component_source=_identifier("src"))

    assert _sources(output)["text_encoder"] == ("src", SubModelType.TextEncoder)


def test_a_single_file_transformer_without_a_component_source_names_the_components_starter() -> None:
    with pytest.raises(ValueError, match="minimax_h3_image_components"):
        _load({"main": _CHECKPOINT}, model=_identifier("main"))


def test_no_encoder_anywhere_names_the_encoder_starter() -> None:
    with pytest.raises(ValueError, match="minimax_h3_int8_text_encoder"):
        _load({"main": _folder(text_encoder=False)}, model=_identifier("main"))

    configs = {"main": _CHECKPOINT, "src": _folder(text_encoder=False, components_only=True)}
    with pytest.raises(ValueError, match="minimax_h3_int8_text_encoder"):
        _load(configs, model=_identifier("main"), component_source=_identifier("src"))


def test_a_components_only_folder_cannot_be_the_model_and_names_the_transformer_starter() -> None:
    configs = {"main": _folder(text_encoder=False, components_only=True), "enc": _ENCODER}

    with pytest.raises(ValueError, match="minimax_h3_image_int8_transformer"):
        _load(configs, model=_identifier("main"), qwen3_vl_encoder_model=_identifier("enc", BaseModelType.MiniMaxH3))


def test_a_component_source_must_be_a_minimax_h3_image_folder() -> None:
    configs = {"main": _CHECKPOINT, "enc": _ENCODER}
    wrong_base = _folder(text_encoder=True, base=BaseModelType.MiniMaxH3)
    for source in (wrong_base, _CHECKPOINT):
        with pytest.raises(ValueError, match="Component Source.*diffusers folder"):
            _load({**configs, "src": source}, model=_identifier("main"), component_source=_identifier("src"))


def test_the_model_must_be_a_minimax_h3_image_main() -> None:
    with pytest.raises(ValueError, match="not a MiniMax-H3-Image main model"):
        _load({"main": _folder(text_encoder=True, base=BaseModelType.MiniMaxH3)}, model=_identifier("main"))


def test_the_explicit_encoder_must_be_the_h3_encoder() -> None:
    other = SimpleNamespace(name="other", base=BaseModelType.QwenImage21, type=ModelType.Qwen3VLEncoder, format=None)
    configs = {"main": _folder(text_encoder=False), "enc": other}

    with pytest.raises(ValueError, match="not the MiniMax H3 Qwen3-VL-32B encoder"):
        _load(configs, model=_identifier("main"), qwen3_vl_encoder_model=_identifier("enc"))
