"""Loading a CLIP-L or CLIP-G text encoder from one safetensors file in ComfyUI's layout.

The loader builds the variant's vendored architecture; a tiny stand-in replaces it here, so the files are written
at that size. CLIP-L's file carries the `text_model.` prefix that transformers' flattened `CLIPTextModel` no longer
has, plus the `logit_scale` and projection fine-tuned exports keep; CLIP-G's is `CLIPTextModelWithProjection`'s own
state dict. Forwards run in float32: CPU bf16 matmuls fault on part of the hosted Windows fleet.
"""

from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file
from transformers import CLIPTextConfig, CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer

import invokeai.backend.model_manager.load.model_loaders.flux as loader_module
from invokeai.backend.clip.clip_text_encoder import load_bundled_clip_tokenizer
from invokeai.backend.model_manager.configs.clip_embed import (
    CLIPEmbed_Checkpoint_G_Config,
    CLIPEmbed_Checkpoint_L_Config,
)
from invokeai.backend.model_manager.load.load_default import put_in_eval_mode
from invokeai.backend.model_manager.load.model_loaders.flux import CLIPSingleFileLoader
from invokeai.backend.model_manager.taxonomy import ClipVariantType, SubModelType
from invokeai.backend.quantization import single_file_checkpoint
from tests.fixtures.loader_seams import admission_cache
from tests.fixtures.quantized_payloads import comfy_quant_marker

TINY = CLIPTextConfig(
    vocab_size=49408,
    hidden_size=32,
    intermediate_size=64,
    num_hidden_layers=2,
    num_attention_heads=4,
    max_position_embeddings=77,
    projection_dim=32,
    hidden_act="quick_gelu",
)


@pytest.fixture
def loader(monkeypatch: pytest.MonkeyPatch) -> CLIPSingleFileLoader:
    monkeypatch.setattr(loader_module, "clip_text_config", lambda _variant: TINY)
    loader = object.__new__(CLIPSingleFileLoader)
    loader._ram_cache = admission_cache()
    loader._torch_dtype = torch.float32
    return loader


def _reference(model_class: type) -> torch.nn.Module:
    torch.manual_seed(0)
    model = model_class(TINY).eval()
    with torch.no_grad():
        for param in model.parameters():
            param.copy_(torch.randn_like(param) * 0.2)
    return model


def _input_ids() -> torch.Tensor:
    return load_bundled_clip_tokenizer(ClipVariantType.L)(
        ["a cat on a sofa"], padding="max_length", max_length=77, return_tensors="pt"
    ).input_ids


def test_clip_l_loads_from_the_prefixed_file_into_a_plain_text_model(
    loader: CLIPSingleFileLoader, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reservations: list[dict[str, object]] = []
    reserve_for_load = single_file_checkpoint.reserve_for_load

    def record_reservation(*args: object, **kwargs: object) -> None:
        reservations.append(kwargs)
        reserve_for_load(*args, **kwargs)

    monkeypatch.setattr(single_file_checkpoint, "reserve_for_load", record_reservation)

    reference = _reference(CLIPTextModel)
    file_sd = {f"text_model.{key}": value.half() for key, value in reference.state_dict().items()}
    file_sd["logit_scale"] = torch.tensor(4.6)
    file_sd["text_projection"] = torch.randn(32, 32).half()
    path = tmp_path / "clip_l.safetensors"
    save_file(file_sd, str(path))
    config = CLIPEmbed_Checkpoint_L_Config.model_construct(path=str(path), name="clip_l", cpu_only=None)

    model = put_in_eval_mode(loader._load_model(config, SubModelType.TextEncoder))

    # FLUX.1 asserts a plain CLIPTextModel and reads its pooled output.
    assert type(model) is CLIPTextModel
    expected = CLIPTextModel(TINY).eval()
    expected.load_state_dict({key: value.half().float() for key, value in reference.state_dict().items()})
    with torch.no_grad():
        torch.testing.assert_close(
            model(input_ids=_input_ids()).pooler_output, expected(input_ids=_input_ids()).pooler_output
        )
    loader._ram_cache.make_room.assert_called_once()
    assert reservations[0]["source_tensors_mapped"] is True


def test_clip_g_loads_with_its_projection(loader: CLIPSingleFileLoader, tmp_path: Path) -> None:
    reference = _reference(CLIPTextModelWithProjection)
    path = tmp_path / "clip_g.safetensors"
    save_file({key: value.half() for key, value in reference.state_dict().items()}, str(path))
    config = CLIPEmbed_Checkpoint_G_Config.model_construct(path=str(path), name="clip_g", cpu_only=None)

    model = put_in_eval_mode(loader._load_model(config, SubModelType.TextEncoder))

    # SD 3 conditions on the projected pooled output.
    assert type(model) is CLIPTextModelWithProjection
    expected = CLIPTextModelWithProjection(TINY).eval()
    expected.load_state_dict({key: value.half().float() for key, value in reference.state_dict().items()})
    with torch.no_grad():
        torch.testing.assert_close(
            model(input_ids=_input_ids()).text_embeds, expected(input_ids=_input_ids()).text_embeds
        )


@pytest.mark.parametrize(
    ("quantize", "message"),
    [
        pytest.param(
            lambda w: {".weight": w.to(torch.float8_e4m3fn), ".weight_scale": torch.tensor(0.5)},
            "quantization side channel",
            id="scaled_fp8",
        ),
        pytest.param(
            lambda w: {
                ".weight": torch.ones_like(w, dtype=torch.int8),
                ".weight_scale": torch.ones(w.shape[0], 1),
                ".comfy_quant": comfy_quant_marker({"format": "int8_tensorwise", "convrot": False}),
            },
            r"CLIP-G checkpoint has 1 int8 weight\(s\) marked 'int8_tensorwise'.*which CLIP-G does not load",
            id="int8",
        ),
        pytest.param(
            lambda _w: {".comfy_quant": comfy_quant_marker({"format": "int8_tensorwise"})},
            r"quantization side channel.*q_proj\.comfy_quant",
            id="stray_marker",
        ),
    ],
)
def test_a_file_carrying_a_quantization_side_channel_is_refused_before_room_is_reserved(
    loader: CLIPSingleFileLoader, tmp_path: Path, quantize, message: str
) -> None:
    file_sd = {key: value.half() for key, value in _reference(CLIPTextModelWithProjection).state_dict().items()}
    layer = "text_model.encoder.layers.0.self_attn.q_proj"
    file_sd.update({f"{layer}{suffix}": tensor for suffix, tensor in quantize(file_sd[f"{layer}.weight"]).items()})
    path = tmp_path / "clip_g.safetensors"
    save_file(file_sd, str(path))
    config = CLIPEmbed_Checkpoint_G_Config.model_construct(path=str(path), name="clip_g", cpu_only=None)

    with pytest.raises(ValueError, match=message):
        loader._load_model(config, SubModelType.TextEncoder)
    loader._ram_cache.make_room.assert_not_called()


def test_the_tokenizer_is_the_bundled_one_and_reserves_nothing(loader: CLIPSingleFileLoader, tmp_path: Path) -> None:
    path = tmp_path / "clip_l.safetensors"
    config = CLIPEmbed_Checkpoint_L_Config.model_construct(path=str(path), name="clip_l", cpu_only=None)

    tokenizer = loader._load_model(config, SubModelType.Tokenizer)

    assert isinstance(tokenizer, CLIPTokenizer)
    assert tokenizer.model_max_length == 77
    assert loader.get_size_fs(config, path, SubModelType.Tokenizer) == 0


def test_each_variant_tokenizes_as_sd3s_own_tokenizer_for_it_does(loader: CLIPSingleFileLoader, tmp_path: Path) -> None:
    """SD 3 conditions on all 77 positions, so the pad token is part of the prompt. The expected ids are what
    stable-diffusion-3.5-medium's `tokenizer` (CLIP-L) and `tokenizer_2` (CLIP-G) give: CLIP-G pads with "!" (id 0)
    and, holding it as a special token, never merges "!!" into CLIP-L's single token 748."""
    path = tmp_path / "clip.safetensors"
    clip_l = CLIPEmbed_Checkpoint_L_Config.model_construct(path=str(path), name="clip_l", cpu_only=None)
    clip_g = CLIPEmbed_Checkpoint_G_Config.model_construct(path=str(path), name="clip_g", cpu_only=None)

    def ids(config) -> list[int]:
        tokenizer = loader._load_model(config, SubModelType.Tokenizer)
        return tokenizer("a photo!!", padding="max_length", max_length=77).input_ids

    assert ids(clip_l) == [49406, 320, 1125, 748, 49407] + [49407] * 72
    assert ids(clip_g) == [49406, 320, 1125, 0, 0, 49407] + [0] * 71
