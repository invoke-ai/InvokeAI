"""A llama.cpp Qwen3.5 GGUF encodes what the transformers weights it was made from encode.

The files are written the way `conversion/qwen.py` in llama.cpp writes them -- `_llamacpp_tensors` restates its
renames, its `+ 1` norms, its `-exp(A_log)` and its tiled value heads -- so the loader is checked against the producer
and not against its own inverse.
"""

import logging
from pathlib import Path

import gguf
import numpy as np
import pytest
import torch
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

from invokeai.backend.model_manager.configs.qwen3_5_encoder import Qwen35Encoder_GGUF_Config
from invokeai.backend.model_manager.load.model_cache.torch_module_autocast.torch_module_autocast import (
    apply_custom_layers_to_model,
)
from invokeai.backend.model_manager.load.model_loaders import qwen3_5_encoder as loader_module
from invokeai.backend.model_manager.load.model_loaders.qwen3_5_encoder import Qwen35EncoderGGUFLoader
from invokeai.backend.model_manager.taxonomy import Qwen35VariantType, SubModelType
from invokeai.backend.quantization.gguf.ggml_tensor import GGMLTensor
from invokeai.backend.qwen3_5.llamacpp_gguf import convert_llamacpp_qwen3_5, is_encoder_gguf_key
from invokeai.backend.qwen3_5.qwen3_5_encoder import Qwen35Encoder, qwen3_5_text_config_from_config_json
from tests.fixtures.loader_seams import admission_cache
from tests.fixtures.quantized_payloads import random_q4_k

_LAYERS = 4  # three linear-attention layers, then full attention
# Unequal on purpose: with as many key heads as values per key, tiling is its own inverse and a reversed reorder passes.
_KEY_HEADS, _VALUES_PER_KEY = 4, 2
# Eight value heads make the output projection 256 wide: one K-quant super-block over all of them, as in the real files.
_HEAD_DIM = 32
_Q8 = gguf.GGMLQuantizationType.Q8_0

_NAMES = {
    "input_layernorm.weight": "attn_norm.weight",
    "post_attention_layernorm.weight": "post_attention_norm.weight",
    "mlp.gate_proj.weight": "ffn_gate.weight",
    "mlp.up_proj.weight": "ffn_up.weight",
    "mlp.down_proj.weight": "ffn_down.weight",
    "self_attn.q_proj.weight": "attn_q.weight",
    "self_attn.k_proj.weight": "attn_k.weight",
    "self_attn.v_proj.weight": "attn_v.weight",
    "self_attn.o_proj.weight": "attn_output.weight",
    "self_attn.q_norm.weight": "attn_q_norm.weight",
    "self_attn.k_norm.weight": "attn_k_norm.weight",
    "linear_attn.in_proj_qkv.weight": "attn_qkv.weight",
    "linear_attn.in_proj_z.weight": "attn_gate.weight",
    "linear_attn.A_log": "ssm_a",
    "linear_attn.dt_bias": "ssm_dt.bias",
    "linear_attn.conv1d.weight": "ssm_conv1d.weight",
    "linear_attn.in_proj_a.weight": "ssm_alpha.weight",
    "linear_attn.in_proj_b.weight": "ssm_beta.weight",
    "linear_attn.norm.weight": "ssm_norm.weight",
    "linear_attn.out_proj.weight": "ssm_out.weight",
}


def _config() -> Qwen3_5TextConfig:
    return qwen3_5_text_config_from_config_json(
        {
            "text_config": {
                "vocab_size": 64,
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": _LAYERS,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 16,
                "linear_num_key_heads": _KEY_HEADS,
                "linear_num_value_heads": _KEY_HEADS * _VALUES_PER_KEY,
                "linear_key_head_dim": _HEAD_DIM,
                "linear_value_head_dim": _HEAD_DIM,
                "rope_parameters": {
                    "rope_type": "default",
                    "rope_theta": 10000.0,
                    "partial_rotary_factor": 0.25,
                    "mrope_section": [1, 1, 0],
                    "mrope_interleaved": True,
                },
            }
        }
    )


def _reference(final_norm: bool = True) -> Qwen35Encoder:
    torch.manual_seed(0)
    reference = Qwen35Encoder(_config(), final_norm=final_norm).eval()
    for parameter in reference.parameters():
        torch.nn.init.normal_(parameter, std=0.1)
    return reference


def _tiled(tensor: torch.Tensor, dim: int, head_dim: int) -> torch.Tensor:
    """`_LinearAttentionVReorderBase._reorder_v_heads`: value heads from grouped by key head to tiled."""
    split = tensor.unflatten(dim, (_KEY_HEADS, _VALUES_PER_KEY, head_dim))
    return split.transpose(dim, dim + 1).flatten(dim, dim + 2).contiguous()


def _llamacpp_tensors(reference: Qwen35Encoder, *, merged: bool = False) -> dict[str, torch.Tensor]:
    """The reference as llama.cpp's converter names and stores it. `merged` is what newer versions of it write."""
    out: dict[str, torch.Tensor] = {}
    for key, value in reference.state_dict().items():
        value = value.detach().clone()
        if key == "embed_tokens.weight":
            out["token_embd.weight"] = value
            continue
        if key == "norm.weight":
            out["output_norm.weight"] = value + 1
            continue
        _, index, name = key.split(".", 2)
        if name.endswith("norm.weight") and name != "linear_attn.norm.weight":
            value = value + 1
        elif name in ("linear_attn.in_proj_qkv.weight", "linear_attn.conv1d.weight"):
            keys = 2 * _KEY_HEADS * _HEAD_DIM
            value = torch.cat([value[:keys], _tiled(value[keys:], 0, _HEAD_DIM)])
            value = value.squeeze(1) if name.endswith("conv1d.weight") else value
        elif name == "linear_attn.in_proj_z.weight":
            value = _tiled(value, 0, _HEAD_DIM)
        elif name in ("linear_attn.in_proj_a.weight", "linear_attn.in_proj_b.weight", "linear_attn.dt_bias"):
            value = _tiled(value, 0, 1)
        elif name == "linear_attn.A_log":
            value = _tiled(-torch.exp(value), 0, 1)
        elif name == "linear_attn.out_proj.weight":
            value = _tiled(value, 1, _HEAD_DIM)
        out[f"blk.{index}.{_NAMES[name]}"] = value
    if merged:
        for index in range(_LAYERS - 1):
            block = f"blk.{index}"
            out[f"{block}.attn_qkv_gate.weight"] = torch.cat(
                [out.pop(f"{block}.attn_qkv.weight"), out.pop(f"{block}.attn_gate.weight")]
            )
            out[f"{block}.ssm_beta_alpha.weight"] = torch.cat(
                [out.pop(f"{block}.ssm_beta.weight"), out.pop(f"{block}.ssm_alpha.weight")]
            )
    return out


def _write(path: Path, tensors: dict[str, torch.Tensor], *, q8: bool = False, q4_k: dict | None = None) -> Path:
    writer = gguf.GGUFWriter(str(path), "qwen35")
    for name, tensor in tensors.items():
        data = tensor.float().numpy()
        if q4_k and name in q4_k:
            writer.add_tensor(name, q4_k[name], raw_dtype=gguf.GGMLQuantizationType.Q4_K)
        elif q8 and data.ndim == 2 and data.shape[-1] % 32 == 0:
            writer.add_tensor(name, gguf.quants.quantize(data, _Q8), raw_dtype=_Q8)
        else:
            writer.add_tensor(name, data)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return path


@pytest.fixture
def loader(monkeypatch: pytest.MonkeyPatch) -> Qwen35EncoderGGUFLoader:
    monkeypatch.setattr(loader_module.TorchDevice, "choose_torch_device", staticmethod(lambda: torch.device("cpu")))
    monkeypatch.setattr(
        loader_module.TorchDevice, "choose_bfloat16_safe_dtype", staticmethod(lambda _device: torch.float32)
    )
    monkeypatch.setattr("invokeai.backend.qwen3_5.qwen3_5_encoder.qwen3_5_text_config", lambda _variant: _config())
    loader = object.__new__(Qwen35EncoderGGUFLoader)
    loader._ram_cache = admission_cache()
    loader._logger = logging.getLogger(__name__)
    loader._torch_device = torch.device("cpu")
    return loader


def _load(
    loader: Qwen35EncoderGGUFLoader, path: Path, variant: Qwen35VariantType = Qwen35VariantType.Qwen35_9B
) -> Qwen35Encoder:
    config = Qwen35Encoder_GGUF_Config.model_construct(path=str(path), name="encoder", variant=variant)
    model = loader._load_model(config, SubModelType.TextEncoder)
    assert isinstance(model, Qwen35Encoder)
    apply_custom_layers_to_model(model)
    return model


_INPUT_IDS = torch.arange(3, 12).unsqueeze(0)


@pytest.mark.parametrize("merged", [False, True], ids=["separate projections", "merged projections"])
def test_an_unquantized_gguf_encodes_like_the_weights_it_was_converted_from(
    tmp_path: Path, loader, merged: bool
) -> None:
    reference = _reference()

    model = _load(loader, _write(tmp_path / "f32.gguf", _llamacpp_tensors(reference, merged=merged)))

    assert model.dtype is torch.float32
    expected = reference.last_hidden_state(_INPUT_IDS)
    assert expected.abs().max() > 0.1
    torch.testing.assert_close(model.last_hidden_state(_INPUT_IDS), expected, rtol=1e-4, atol=1e-5)


def test_the_4b_loads_without_its_final_norm_and_runs_its_last_layer_attention_only(tmp_path: Path, loader) -> None:
    """How the Anima node reads it."""
    reference = _reference()

    model = _load(loader, _write(tmp_path / "4b.gguf", _llamacpp_tensors(reference)), Qwen35VariantType.Qwen35_4B)

    assert model.norm is None
    # What the Anima node refuses this stock model by.
    assert not model.lacks_last_mlp
    layers = (1, _LAYERS - 1)
    for output, expected in zip(
        model(_INPUT_IDS, layers, last_layer_attention_only=True),
        reference(_INPUT_IDS, layers, last_layer_attention_only=True),
        strict=True,
    ):
        torch.testing.assert_close(output, expected, rtol=1e-4, atol=1e-5)


def test_a_gguf_of_anima_3_8b_s_own_encoder_runs_its_last_layer_attention_only(tmp_path: Path, loader) -> None:
    """Anima's file has no MLP, and no norm for it, in the last layer; neither has a GGUF made from it."""
    reference = _reference()
    last = f"blk.{_LAYERS - 1}."
    tensors = {
        name: tensor
        for name, tensor in _llamacpp_tensors(reference).items()
        if not name.startswith((f"{last}ffn_", f"{last}post_attention_norm."))
    }

    model = _load(loader, _write(tmp_path / "anima.gguf", tensors), Qwen35VariantType.Qwen35_4B)

    assert model.lacks_last_mlp
    (output,) = model(_INPUT_IDS, (_LAYERS - 1,))
    (expected,) = reference(_INPUT_IDS, (_LAYERS - 1,), last_layer_attention_only=True)
    torch.testing.assert_close(output, expected, rtol=1e-4, atol=1e-5)


def test_a_q8_gguf_keeps_its_linears_packed_and_encodes_like_its_source(tmp_path: Path, loader) -> None:
    reference = _reference()

    model = _load(loader, _write(tmp_path / "q8.gguf", _llamacpp_tensors(reference), q8=True))

    linears = {name for name, module in model.named_modules() if isinstance(module, torch.nn.Linear)}
    packed = {name.removesuffix(".weight") for name, p in model.named_parameters() if isinstance(p, GGMLTensor)}
    # All of them: 32 columns or more, one Q8_0 block each.
    assert packed == linears
    # An embedding lookup is not dispatched to the packed tensor.
    assert model.dtype is torch.float32
    expected = reference.last_hidden_state(_INPUT_IDS)
    # Q8_0 rounds each weight by under 0.5 % of its block's largest.
    error = (model.last_hidden_state(_INPUT_IDS) - expected).norm() / expected.norm()
    assert error < 0.03


def test_value_heads_narrower_than_a_k_quant_super_block_are_reordered_without_unpacking(
    tmp_path: Path, loader
) -> None:
    reference = _reference()
    tensors = _llamacpp_tensors(reference)
    rng = np.random.default_rng(0)
    packed = {f"blk.{index}.ssm_out.weight": random_q4_k((32, 256), rng) for index in range(_LAYERS - 1)}
    for index in range(_LAYERS - 1):
        # Decoded as the model decodes it: `GGMLTensor` rounds K-quants to float16, which gguf-py does not.
        stored = GGMLTensor(
            torch.from_numpy(packed[f"blk.{index}.ssm_out.weight"].copy()),
            gguf.GGMLQuantizationType.Q4_K,
            torch.Size((32, 256)),
            torch.float32,
        ).get_dequantized_tensor()
        # Column `heads * v + k` of the file is value head `v` of key head `k`.
        heads = stored.reshape(32, _VALUES_PER_KEY, _KEY_HEADS, _HEAD_DIM)
        grouped = torch.stack([heads[:, v, k] for k in range(_KEY_HEADS) for v in range(_VALUES_PER_KEY)], dim=1)
        with torch.no_grad():
            reference.layers[index].linear_attn.out_proj.weight.copy_(grouped.reshape(32, 256))

    model = _load(loader, _write(tmp_path / "q4_k.gguf", tensors, q4_k=packed))

    for index in range(_LAYERS - 1):
        assert isinstance(model.layers[index].linear_attn.out_proj[1].weight, GGMLTensor)
    torch.testing.assert_close(
        model.last_hidden_state(_INPUT_IDS), reference.last_hidden_state(_INPUT_IDS), rtol=1e-4, atol=1e-5
    )


def test_an_mtp_block_and_an_lm_head_are_not_read(tmp_path: Path, loader, monkeypatch: pytest.MonkeyPatch) -> None:
    """Files made from the whole model carry a multi-token-prediction block after the last layer."""
    read: list[str] = []
    real_loader = loader_module.gguf_sd_loader

    def recording(*args, **kwargs):
        sd = real_loader(*args, **kwargs)
        read.extend(sd)
        return sd

    monkeypatch.setattr(loader_module, "gguf_sd_loader", recording)
    reference = _reference()
    tensors = _llamacpp_tensors(reference)
    extra = {
        "output.weight": torch.randn(64, 32),
        f"blk.{_LAYERS}.attn_norm.weight": torch.randn(32),
        f"blk.{_LAYERS}.nextn.eh_proj.weight": torch.randn(32, 64),
    }

    model = _load(loader, _write(tmp_path / "mtp.gguf", tensors | extra))

    assert set(read) == set(tensors)
    torch.testing.assert_close(
        model.last_hidden_state(_INPUT_IDS), reference.last_hidden_state(_INPUT_IDS), rtol=1e-4, atol=1e-5
    )


def test_a_gguf_missing_a_tensor_is_refused(tmp_path: Path, loader) -> None:
    tensors = _llamacpp_tensors(_reference())
    del tensors["blk.0.ssm_out.weight"]

    with pytest.raises(RuntimeError, match="out_proj"):
        _load(loader, _write(tmp_path / "broken.gguf", tensors))


def test_the_stored_values_are_undone_before_they_are_rounded_to_the_compute_dtype() -> None:
    """A norm near zero, stored as `1 + weight` in F32, has no bits left once rounded to bfloat16 first."""
    reference = _reference()
    for parameter in reference.parameters():
        parameter.data = parameter.data.to(torch.bfloat16).float()
    f32 = gguf.GGMLQuantizationType.F32
    stored = {
        key: GGMLTensor(value, f32, value.shape, torch.bfloat16) for key, value in _llamacpp_tensors(reference).items()
    }

    converted = convert_llamacpp_qwen3_5(stored, _config())

    weights = reference.state_dict()
    for name in ("layers.0.input_layernorm.weight", "layers.3.self_attn.k_norm.weight", "norm.weight"):
        assert converted[name].dtype is torch.bfloat16
        assert torch.equal(converted[name], weights[name].to(torch.bfloat16)), name
    a_log = converted["layers.0.linear_attn.A_log"]
    assert a_log.dtype is torch.bfloat16
    torch.testing.assert_close(a_log.float(), weights["layers.0.linear_attn.A_log"], rtol=2**-7, atol=1e-6)


@pytest.mark.parametrize(
    ("key", "read"),
    [
        ("blk.31.attn_norm.weight", True),
        ("blk.32.attn_norm.weight", False),
        ("token_embd.weight", True),
        ("output_norm.weight", False),
        ("output.weight", False),
        ("v.blk.0.attn_qkv.weight", False),
    ],
)
def test_only_the_encoder_s_own_tensors_are_selected(key: str, read: bool) -> None:
    assert is_encoder_gguf_key(key, 32, final_norm=False) is read
