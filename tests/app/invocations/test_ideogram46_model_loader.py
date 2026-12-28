from types import SimpleNamespace

import pytest

from invokeai.app.invocations.ideogram46.ideogram46_model_loader import Ideogram46ModelLoaderInvocation
from invokeai.app.invocations.model import ModelIdentifierField
from invokeai.backend.model_manager.taxonomy import (
    BaseModelType,
    ModelFormat,
    ModelType,
    Qwen3VLVariantType,
    SubModelType,
)


def _model(key: str, base: BaseModelType, model_type: ModelType) -> ModelIdentifierField:
    return ModelIdentifierField(key=key, hash=f"hash-{key}", name=key, base=base, type=model_type)


def _config(base: BaseModelType, model_type: ModelType, model_format: ModelFormat, variant=None) -> SimpleNamespace:
    return SimpleNamespace(
        base=base, type=model_type, format=model_format, name=f"{base.value}-{model_type.value}", variant=variant
    )


MAIN = _model("main", BaseModelType.Ideogram46, ModelType.Main)
VAE = _model("vae", BaseModelType.Flux2, ModelType.VAE)
ENCODER = _model("encoder", BaseModelType.Any, ModelType.Qwen3VLEncoder)


def _context(main_format: ModelFormat, *, encoder_variant=Qwen3VLVariantType.Qwen3VL_8B, vae_base=BaseModelType.Flux2):
    configs = {
        "main": _config(BaseModelType.Ideogram46, ModelType.Main, main_format),
        "vae": _config(vae_base, ModelType.VAE, ModelFormat.Checkpoint),
        "encoder": _config(BaseModelType.Any, ModelType.Qwen3VLEncoder, ModelFormat.Checkpoint, encoder_variant),
    }
    return SimpleNamespace(models=SimpleNamespace(get_config=lambda identifier: configs[identifier.key]))


def test_a_diffusers_pipeline_provides_every_submodel() -> None:
    output = Ideogram46ModelLoaderInvocation(model=MAIN).invoke(_context(ModelFormat.Diffusers))

    assert output.transformer.transformer.submodel_type is SubModelType.Transformer
    assert output.qwen3_vl_encoder.text_encoder.submodel_type is SubModelType.TextEncoder
    assert output.qwen3_vl_encoder.tokenizer.submodel_type is SubModelType.Tokenizer
    assert output.vae.vae.submodel_type is SubModelType.VAE
    assert output.transformer.loras == []


def test_a_single_file_takes_the_standalone_encoder_and_vae() -> None:
    output = Ideogram46ModelLoaderInvocation(model=MAIN, vae_model=VAE, qwen3_vl_encoder_model=ENCODER).invoke(
        _context(ModelFormat.Checkpoint)
    )

    assert output.qwen3_vl_encoder.text_encoder.key == "encoder"
    assert output.qwen3_vl_encoder.tokenizer.submodel_type is SubModelType.Tokenizer
    assert output.vae.vae.key == "vae"


def test_a_single_file_without_components_names_what_is_missing() -> None:
    context = _context(ModelFormat.Checkpoint)

    with pytest.raises(ValueError, match="no text encoder"):
        Ideogram46ModelLoaderInvocation(model=MAIN, vae_model=VAE).invoke(context)
    with pytest.raises(ValueError, match="no VAE"):
        Ideogram46ModelLoaderInvocation(model=MAIN, qwen3_vl_encoder_model=ENCODER).invoke(context)


def test_the_4b_encoder_is_refused() -> None:
    """Its 33280 features would fail as a shape mismatch inside the first denoising step."""
    context = _context(ModelFormat.Checkpoint, encoder_variant=Qwen3VLVariantType.Qwen3VL_4B)

    with pytest.raises(ValueError, match="Ideogram 4.6"):
        Ideogram46ModelLoaderInvocation(model=MAIN, vae_model=VAE, qwen3_vl_encoder_model=ENCODER).invoke(context)


def test_a_vae_of_another_architecture_is_refused() -> None:
    context = _context(ModelFormat.Checkpoint, vae_base=BaseModelType.StableDiffusionXL)

    with pytest.raises(ValueError, match="not compatible with Ideogram 4.6"):
        Ideogram46ModelLoaderInvocation(model=MAIN, vae_model=VAE, qwen3_vl_encoder_model=ENCODER).invoke(context)


def test_an_ideogram_4_model_is_not_a_4_6_main_model() -> None:
    context = SimpleNamespace(
        models=SimpleNamespace(
            get_config=lambda _identifier: _config(BaseModelType.Ideogram4, ModelType.Main, ModelFormat.Diffusers)
        )
    )

    with pytest.raises(ValueError, match="not an Ideogram 4.6 main model"):
        Ideogram46ModelLoaderInvocation(model=MAIN).invoke(context)
