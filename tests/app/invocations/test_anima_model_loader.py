from pathlib import Path
from types import SimpleNamespace

import gguf
import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from invokeai.app.invocations.anima.anima_model_loader import AnimaModelLoaderInvocation, AnimaModelLoaderOutput
from invokeai.app.invocations.model import ModelIdentifierField
from invokeai.backend.model_manager.taxonomy import (
    AnimaVariantType,
    BaseModelType,
    ModelType,
    Qwen3VariantType,
    Qwen35VariantType,
    SubModelType,
)
from tests.fixtures.model_roles import node_context, text_llm_file, text_llm_qwen3_folder


def _model(key: str, base: BaseModelType, model_type: ModelType) -> ModelIdentifierField:
    return ModelIdentifierField(key=key, hash=f"hash-{key}", name=key, base=base, type=model_type)


def _write_4b_encoder(path: Path, *, stock: bool, prefix: str = "") -> Path:
    """A stand-in for a Qwen3.5 4B file: the tensor names the check reads, one value each.

    A stock 4B has an MLP in its last layer, and Anima-3.8B's own encoder does not. Both have one in the layer before.
    """
    if path.suffix == ".gguf":
        names = ["token_embd.weight", "blk.0.attn_qkv.weight", "blk.30.ffn_down.weight", "blk.31.attn_q.weight"]
        writer = gguf.GGUFWriter(str(path), "qwen35")
        for name in [*names, "blk.31.ffn_down.weight"] if stock else names:
            writer.add_tensor(name, np.zeros(1, dtype=np.float32))
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
        return path
    names = [
        "embed_tokens.weight",
        "layers.0.linear_attn.in_proj_qkv.weight",
        "layers.30.mlp.down_proj.weight",
        "layers.31.self_attn.q_proj.weight",
    ]
    if stock:
        names.append("layers.31.mlp.down_proj.weight")
    save_file({f"{prefix}{name}": torch.zeros(1) for name in names}, path)
    return path


def _load_anima_3_8b(
    encoder_variant: Qwen35VariantType | None, encoder_path: Path = Path("not-read.safetensors")
) -> AnimaModelLoaderOutput:
    configs = {
        "anima": SimpleNamespace(name="Anima-3.8B", variant=AnimaVariantType.Qwen35),
        "qwen35": SimpleNamespace(name="My Qwen3.5 encoder", variant=encoder_variant, path=encoder_path),
    }
    context = SimpleNamespace(
        models=SimpleNamespace(
            get_config=lambda identifier: configs[identifier.key], get_absolute_path=lambda config: config.path
        )
    )
    return AnimaModelLoaderInvocation(
        model=_model("anima", BaseModelType.Anima, ModelType.Main),
        vae_model=_model("vae", BaseModelType.QwenImage, ModelType.VAE),
        qwen3_encoder_model=_model("qwen3", BaseModelType.Any, ModelType.Qwen3Encoder),
        qwen3_5_encoder_model=_model("qwen35", BaseModelType.Any, ModelType.Qwen35Encoder),
    ).invoke(context)


_4B_FILES = pytest.mark.parametrize(
    ("file_name", "prefix"),
    [
        ("encoder.safetensors", ""),
        ("encoder.safetensors", "model.language_model."),
        ("encoder.gguf", ""),
    ],
)


@_4B_FILES
def test_anima_3_8b_reads_its_own_qwen3_5_4b_encoder(tmp_path: Path, file_name: str, prefix: str) -> None:
    path = _write_4b_encoder(tmp_path / file_name, stock=False, prefix=prefix)

    output = _load_anima_3_8b(Qwen35VariantType.Qwen35_4B, path)

    assert output.qwen3_5_encoder is not None
    assert output.qwen3_5_encoder.text_encoder.key == "qwen35"


@_4B_FILES
def test_anima_3_8b_refuses_a_stock_qwen3_5_4b(tmp_path: Path, file_name: str, prefix: str) -> None:
    """It has the same shape, so it would run, but the connector was trained on a fine-tune and some images break."""
    path = _write_4b_encoder(tmp_path / file_name, stock=True, prefix=prefix)

    with pytest.raises(ValueError, match="'My Qwen3.5 encoder' is a stock Qwen3.5-4B.*Anima-3.8B Qwen3.5 4B Encoder"):
        _load_anima_3_8b(Qwen35VariantType.Qwen35_4B, path)


@pytest.mark.parametrize("variant", [Qwen35VariantType.Qwen35_9B, None])
def test_anima_3_8b_refuses_a_qwen3_5_encoder_of_another_size(variant: Qwen35VariantType | None) -> None:
    """MOSS-Image's 9B installs under the same model type; the connector was trained on the 4B.

    Without this the 9B loads (~16 GB) and denoising fails on a shape mismatch that names no model.
    `None` covers a record with no variant at all.
    """
    with pytest.raises(ValueError, match="'My Qwen3.5 encoder' is not a Qwen3.5 4B encoder"):
        _load_anima_3_8b(variant)


def _load_with_text_llms(
    qwen3_5_variant: Qwen35VariantType | None, qwen3_5_path: Path | None = None
) -> AnimaModelLoaderOutput:
    configs = {
        "anima": SimpleNamespace(name="Anima-3.8B", type=ModelType.Main, variant=AnimaVariantType.Qwen35),
        "qwen3": text_llm_qwen3_folder("qwen3", Qwen3VariantType.Qwen3_06B),
        "qwen35": text_llm_file("qwen35", qwen3_5_variant),
    }
    if qwen3_5_path is not None:
        configs["qwen35"].path = str(qwen3_5_path)
    return AnimaModelLoaderInvocation(
        model=_model("anima", BaseModelType.Anima, ModelType.Main),
        vae_model=_model("vae", BaseModelType.QwenImage, ModelType.VAE),
        qwen3_encoder_model=_model("qwen3", BaseModelType.Any, ModelType.TextLLM),
        qwen3_5_encoder_model=_model("qwen35", BaseModelType.Any, ModelType.TextLLM),
    ).invoke(node_context(configs))  # type: ignore[arg-type]


def test_text_llms_serving_as_the_encoders_are_emitted_in_those_roles(tmp_path: Path) -> None:
    path = _write_4b_encoder(tmp_path / "encoder.safetensors", stock=False)
    output = _load_with_text_llms(Qwen35VariantType.Qwen35_4B, path)

    assert output.qwen3_5_encoder is not None
    qwen3 = output.qwen3_encoder
    qwen3_5 = output.qwen3_5_encoder
    assert [(f.key, f.type, f.submodel_type) for f in (qwen3.text_encoder, qwen3.tokenizer)] == [
        ("qwen3", ModelType.Qwen3Encoder, SubModelType.TextEncoder),
        ("qwen3", ModelType.Qwen3Encoder, SubModelType.Tokenizer),
    ]
    assert [(f.key, f.type, f.submodel_type) for f in (qwen3_5.text_encoder, qwen3_5.tokenizer)] == [
        ("qwen35", ModelType.Qwen35Encoder, SubModelType.TextEncoder),
        ("qwen35", ModelType.Qwen35Encoder, SubModelType.Tokenizer),
    ]


def test_a_text_llm_without_the_4b_encoder_role_is_refused_by_name() -> None:
    with pytest.raises(ValueError, match="'qwen35 llm' is not a Qwen3.5 4B encoder"):
        _load_with_text_llms(None)
