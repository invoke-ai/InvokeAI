"""Boundary tests for the MiniMax H3 diffusers loader's components-only guards.

A slim ("components-only") install carries tokenizer/processor/VAEs plus bare config JSONs, but no
transformer or text-encoder weights - those come from single-file installs selected in the model
loader node. Requesting the missing submodels must fail with an actionable message instead of a
cryptic missing-shard error from inside diffusers/transformers.
"""

from pathlib import Path

import pytest
import torch
from diffusers import AutoencoderKLMiniMaxH3

from invokeai.backend.model_manager.configs.main import Main_Diffusers_MiniMaxH3_Config
from invokeai.backend.model_manager.load.model_loaders.minimax_h3 import MiniMaxH3DiffusersModel
from invokeai.backend.model_manager.taxonomy import SubModelType
from tests.backend.model_manager.load.test_minimax_h3_int8_loading import (  # noqa: F401 (autouse fixture)
    _restore_attention_processor,
)


@pytest.fixture
def slim_model_dir(tmp_path: Path) -> Path:
    (tmp_path / "transformer").mkdir()
    (tmp_path / "transformer" / "config.json").write_text("{}")
    # No text_encoder directory at all - the slim source does not download one.
    return tmp_path


@pytest.fixture
def loader(monkeypatch) -> MiniMaxH3DiffusersModel:
    monkeypatch.setattr(
        "invokeai.backend.model_manager.load.model_loaders.minimax_h3.TorchDevice.choose_torch_device",
        lambda: torch.device("cpu"),
    )
    monkeypatch.setattr(
        "invokeai.backend.model_manager.load.model_loaders.minimax_h3.TorchDevice.choose_bfloat16_safe_dtype",
        lambda _device: torch.float32,
    )
    return object.__new__(MiniMaxH3DiffusersModel)


@pytest.mark.parametrize("submodel_type", [SubModelType.Transformer, SubModelType.TextEncoder])
def test_components_only_install_raises_actionable_error(
    loader: MiniMaxH3DiffusersModel, slim_model_dir: Path, submodel_type: SubModelType
) -> None:
    config = Main_Diffusers_MiniMaxH3_Config.model_construct(path=str(slim_model_dir), components_only=True)

    with pytest.raises(ValueError, match="components-only"):
        loader._load_model(config, submodel_type)


def test_transformer_with_weight_shards_passes_guard(
    loader: MiniMaxH3DiffusersModel, slim_model_dir: Path, monkeypatch
) -> None:
    (slim_model_dir / "transformer" / "diffusion_pytorch_model-00001-of-00002.safetensors").write_bytes(b"")

    from diffusers import MiniMaxH3Transformer3DModel

    sentinel = object()
    monkeypatch.setattr(
        MiniMaxH3Transformer3DModel,
        "from_pretrained",
        classmethod(lambda _cls, *_args, **_kwargs: sentinel),
    )

    config = Main_Diffusers_MiniMaxH3_Config.model_construct(path=str(slim_model_dir))
    assert loader._load_model(config, SubModelType.Transformer) is sentinel


def test_the_video_vae_loads_float32_whatever_the_compute_dtype(
    loader: MiniMaxH3DiffusersModel, tmp_path: Path, monkeypatch
) -> None:
    with torch.random.fork_rng(devices=[]):
        AutoencoderKLMiniMaxH3(
            latent_channels=4,
            block_out_channels=(8,) * 6,
            norm_num_groups=8,
            layers_per_block=1,
            decoder_num_layers=1,
            decoder_num_attention_heads=2,
            decoder_attention_head_dim=16,
        ).save_pretrained(tmp_path / "vae")
    monkeypatch.setattr(
        "invokeai.backend.model_manager.load.model_loaders.minimax_h3.TorchDevice.choose_bfloat16_safe_dtype",
        lambda _device: torch.bfloat16,
    )
    # On ROCm the loader patches the causal convs for the whole process; later tests compare against the stock ones.
    monkeypatch.setattr(torch.version, "hip", None)

    config = Main_Diffusers_MiniMaxH3_Config.model_construct(path=str(tmp_path))
    vae = loader._load_model(config, SubModelType.VAE)

    assert {parameter.dtype for parameter in vae.parameters()} == {torch.float32}
