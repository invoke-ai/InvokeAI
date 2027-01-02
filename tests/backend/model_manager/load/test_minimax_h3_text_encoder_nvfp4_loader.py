"""Unit tests for nvfp4 support in MiniMaxH3TextEncoderCheckpointModel."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import safetensors.torch
import torch
from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration

from invokeai.backend.model_manager.configs.qwen3_vl_encoder import Qwen3VLEncoder_Checkpoint_MiniMaxH3_Config
from invokeai.backend.model_manager.load.model_loaders import minimax_h3
from invokeai.backend.model_manager.load.model_loaders.minimax_h3 import MiniMaxH3TextEncoderCheckpointModel
from invokeai.backend.model_manager.load.model_loaders.minimax_h3_state_dict_utils import (
    minimax_h3_text_encoder_key_conversion,
)
from invokeai.backend.model_manager.taxonomy import SubModelType
from invokeai.backend.quantization.nvfp4 import NVFP4Linear, NVFP4Payload
from invokeai.backend.quantization.single_file_checkpoint import SingleFileCheckpoint
from tests.fixtures.quantized_payloads import comfy_quant_marker, nvfp4_codes, nvfp4_signed_tensors, nvfp4_tensors
from tests.fixtures.safetensors_files import record_reads

HIDDEN = 128
INTERMEDIATE = 256
VOCAB = 32
HEAD_DIM = 32

PROJECTIONS = {
    "model.layers.0.self_attn.q_proj": (HIDDEN, HIDDEN),
    "model.layers.0.self_attn.k_proj": (HIDDEN, HIDDEN),
    "model.layers.0.self_attn.v_proj": (HIDDEN, HIDDEN),
    "model.layers.0.self_attn.o_proj": (HIDDEN, HIDDEN),
    "model.layers.0.mlp.gate_proj": (INTERMEDIATE, HIDDEN),
    "model.layers.0.mlp.up_proj": (INTERMEDIATE, HIDDEN),
    "model.layers.0.mlp.down_proj": (HIDDEN, INTERMEDIATE),
}


def _tiny_config_dict(*, vocab_size: int = VOCAB) -> dict:
    return {
        "architectures": ["Qwen3VLForConditionalGeneration"],
        "model_type": "qwen3_vl",
        "text_config": {
            "attention_bias": False,
            "head_dim": HEAD_DIM,
            "hidden_act": "silu",
            "hidden_size": HIDDEN,
            "intermediate_size": INTERMEDIATE,
            "model_type": "qwen3_vl_text",
            "num_attention_heads": 4,
            "num_hidden_layers": 1,
            "num_key_value_heads": 4,
            "rms_norm_eps": 1e-6,
            "rope_scaling": {"rope_type": "default", "mrope_section": [8, 4, 4], "mrope_interleaved": True},
            "vocab_size": vocab_size,
        },
        "tie_word_embeddings": True,
        "vision_config": {
            "deepstack_visual_indexes": [],
            "depth": 1,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_heads": 2,
            "out_hidden_size": HIDDEN,
        },
    }


def _make_loader(
    *,
    device: torch.device = torch.device("cpu"),
    dtype: torch.dtype = torch.bfloat16,
) -> MiniMaxH3TextEncoderCheckpointModel:
    loader = object.__new__(MiniMaxH3TextEncoderCheckpointModel)
    loader._logger = MagicMock()
    loader._ram_cache = SimpleNamespace(memory_manager=SimpleNamespace(admit_construction=MagicMock()))
    loader._torch_device = device
    loader._torch_dtype = dtype
    loader._load_decision = None
    return loader


def _build_mixed_fixture(
    tmp_path: Path,
    *,
    embed_scale_value: float = 0.01,
    embed_codes_value: int | None = None,
    embed_format: str = "int8_tensorwise",
    embed_block_scale: float = 2.0,
    embed_global_scale: float = 0.25,
    input_norm_scale_value: float | None = None,
    vocab_size: int = VOCAB,
    filename: str = "qwen3vl_32b_minimax_h3_nvfp4.safetensors",
) -> tuple[Path, dict, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    torch.manual_seed(0)
    cfg_dict = _tiny_config_dict(vocab_size=vocab_size)
    te_cfg = Qwen3VLConfig.from_dict(cfg_dict)
    ref_sd = Qwen3VLForConditionalGeneration(te_cfg).state_dict()

    # Build Comfy-layout flat checkpoint: model.* for language stack, visual.* for vision tower,
    # omitting final norm and lm_head.
    ckpt_sd: dict[str, torch.Tensor] = {}
    for key, value in ref_sd.items():
        if key == "lm_head.weight" or key == "model.language_model.norm.weight":
            continue
        if key.startswith("model.language_model."):
            ckpt_key = "model." + key.removeprefix("model.language_model.")
        elif key.startswith("model.visual."):
            ckpt_key = key.removeprefix("model.")
        else:
            ckpt_key = key
        ckpt_sd[ckpt_key] = value.to(torch.bfloat16)

    if embed_format == "int8_tensorwise":
        # Quantize embed_tokens as int8_tensorwise with a 0-D scalar scale (matches Heretic repacks).
        if embed_codes_value is None:
            embed_codes = torch.randint(-100, 100, (vocab_size, HIDDEN), dtype=torch.int8)
        else:
            embed_codes = torch.full((vocab_size, HIDDEN), embed_codes_value, dtype=torch.int8)
        embed_scale = torch.tensor(embed_scale_value, dtype=torch.float32)
        ckpt_sd["model.embed_tokens.weight"] = embed_codes
        ckpt_sd["model.embed_tokens.weight_scale"] = embed_scale
        ckpt_sd["model.embed_tokens.comfy_quant"] = comfy_quant_marker({"format": "int8_tensorwise"})
    elif embed_format == "nvfp4":
        ckpt_sd.pop("model.embed_tokens.weight")
        positive = torch.ones((vocab_size, HIDDEN), dtype=torch.bool)
        codes = nvfp4_codes(positive)
        ckpt_sd.update(
            nvfp4_tensors(
                "model.embed_tokens",
                codes,
                block_scale=embed_block_scale,
                global_scale=embed_global_scale,
            )
        )
        ckpt_sd["model.embed_tokens.comfy_quant"] = comfy_quant_marker({"format": "nvfp4"})
        embed_codes = codes
        embed_scale = torch.tensor(embed_global_scale, dtype=torch.float32)
    else:
        raise ValueError(f"Unsupported embed_format: {embed_format}")

    if input_norm_scale_value is not None:
        ckpt_sd["model.layers.0.input_layernorm.weight"] = torch.full((HIDDEN,), 2, dtype=torch.int8)
        ckpt_sd["model.layers.0.input_layernorm.weight_scale"] = torch.tensor(
            input_norm_scale_value, dtype=torch.float32
        )
        ckpt_sd["model.layers.0.input_layernorm.comfy_quant"] = comfy_quant_marker({"format": "int8_tensorwise"})

    # Quantize all 7 language-layer projections as nvfp4.
    expected_weights: dict[str, torch.Tensor] = {}
    for layer_path, shape in PROJECTIONS.items():
        ckpt_sd.pop(f"{layer_path}.weight")
        positive = torch.randint(0, 2, shape, dtype=torch.bool)
        tensors, expected = nvfp4_signed_tensors(layer_path, positive)
        ckpt_sd.update(tensors)
        ckpt_sd[f"{layer_path}.comfy_quant"] = comfy_quant_marker({"format": "nvfp4"})
        expected_weights[layer_path.replace("model.", "model.language_model.", 1)] = expected

    ckpt_path = tmp_path / filename
    safetensors.torch.save_file(
        ckpt_sd, str(ckpt_path), metadata={"minimax_h3_te": "unnormalized_hidden_after_layer_1"}
    )
    return ckpt_path, cfg_dict, embed_codes, embed_scale, expected_weights


def _patch_tiny_config(monkeypatch: pytest.MonkeyPatch, cfg_dict: dict) -> None:
    monkeypatch.setattr("invokeai.backend.minimax_h3.text_conditioning.MINIMAX_H3_TEXT_ENCODER_LAYER", 1)
    orig_read_text = Path.read_text

    def fake_read_text(self: Path, *args, **kwargs) -> str:
        if self.name == "qwen3vl_32b_h3_text_encoder_config.json":
            return json.dumps(cfg_dict)
        return orig_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", fake_read_text)


def test_text_encoder_key_conversion_renames_all_channels_and_preserves_hints() -> None:
    conversion = minimax_h3_text_encoder_key_conversion()
    dummy_payload = NVFP4Payload(
        weight=torch.zeros(128, 64, dtype=torch.uint8),
        weight_scale=torch.zeros(128, 8, dtype=torch.float8_e4m3fn),
        weight_scale_2=torch.tensor([1.0], dtype=torch.float32),
    )

    sd = conversion.state_dict(
        {
            "model.embed_tokens.weight": torch.zeros(1),
            "model.embed_tokens.comfy_quant": torch.zeros(1, dtype=torch.uint8),
            "visual.blocks.0.attn.qkv.weight": torch.zeros(1),
        }
    )
    assert set(sd) == {
        "model.language_model.embed_tokens.weight",
        "model.language_model.embed_tokens.comfy_quant",
        "model.visual.blocks.0.attn.qkv.weight",
    }

    layers = conversion.layers(
        {
            "model.layers.0.mlp.down_proj": {"format": "nvfp4"},
            "visual.blocks.0.attn.proj": {"format": "int8_tensorwise", "full_precision_matrix_mult": True},
        }
    )
    assert layers == {
        "model.language_model.layers.0.mlp.down_proj": {"format": "nvfp4"},
        "model.visual.blocks.0.attn.proj": {"format": "int8_tensorwise", "full_precision_matrix_mult": True},
    }

    assert conversion.payloads is not None
    payloads = conversion.payloads({"model.layers.0.mlp.down_proj": dummy_payload})
    assert list(payloads) == ["model.language_model.layers.0.mlp.down_proj"]


def test_header_hint_survives_rename_but_cannot_authorize_unmarked_int8() -> None:
    # A header safety hint survives renaming and attaches to an in-tensor marked layer.
    marked_sd = {
        "model.layers.0.mlp.down_proj.weight": torch.ones((16, 16), dtype=torch.int8),
        "model.layers.0.mlp.down_proj.weight_scale": torch.tensor(0.1, dtype=torch.float32),
        "model.layers.0.mlp.down_proj.comfy_quant": comfy_quant_marker({"format": "int8_tensorwise"}),
    }
    recovered = SingleFileCheckpoint.recover(
        marked_sd,
        what="MiniMax H3 text encoder",
        header_layers={
            "model.layers.0.mlp.down_proj": {"format": "int8_tensorwise", "full_precision_matrix_mult": True}
        },
        int8_in_header=False,
        int8=True,
        accept_int4=False,
        nvfp4=True,
        scaled_fp8=False,
        convert=minimax_h3_text_encoder_key_conversion(),
    )
    assert recovered.int8_layers["model.language_model.layers.0.mlp.down_proj"]["full_precision_matrix_mult"] is True

    # Without an in-tensor comfy_quant marker, the header entry alone must NOT authorize int8.
    unmarked_sd = {
        "model.layers.0.mlp.down_proj.weight": torch.ones((16, 16), dtype=torch.int8),
        "model.layers.0.mlp.down_proj.weight_scale": torch.tensor(0.1, dtype=torch.float32),
    }
    with pytest.raises(ValueError, match=r"no readable int8_tensorwise marker"):
        SingleFileCheckpoint.recover(
            unmarked_sd,
            what="MiniMax H3 text encoder",
            header_layers={"model.layers.0.mlp.down_proj": {"format": "int8_tensorwise"}},
            int8_in_header=False,
            int8=True,
            accept_int4=False,
            nvfp4=True,
            scaled_fp8=False,
            convert=minimax_h3_text_encoder_key_conversion(),
        )


def test_loads_mixed_nvfp4_and_int8_embedding_checkpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ckpt_path, cfg_dict, embed_codes, embed_scale, expected_weights = _build_mixed_fixture(tmp_path)
    _patch_tiny_config(monkeypatch, cfg_dict)
    monkeypatch.setattr(minimax_h3.TorchDevice, "choose_bfloat16_safe_dtype", lambda _device: torch.bfloat16)
    reads = record_reads(monkeypatch)

    config = Qwen3VLEncoder_Checkpoint_MiniMaxH3_Config.model_construct(path=str(ckpt_path))
    loader = _make_loader(device=torch.device("cpu"), dtype=torch.bfloat16)
    model = loader._load_text_encoder_from_singlefile(config)

    assert reads.backends == ["mmap"]
    assert len(reads.tensors) > 0

    nvfp4_modules = {name: mod for name, mod in model.named_modules() if isinstance(mod, NVFP4Linear)}
    assert len(nvfp4_modules) == len(PROJECTIONS)
    for mod_path, expected in expected_weights.items():
        mod = nvfp4_modules[mod_path]
        decoded = mod._dequantized_weight(torch.device("cpu"), torch.bfloat16)
        assert torch.equal(decoded, expected.to(torch.bfloat16))

    assert not any(p.is_meta for p in model.parameters())
    assert not any(b.is_meta for b in model.buffers())

    embed = model.model.language_model.embed_tokens.weight
    assert embed.dtype == torch.bfloat16
    assert torch.allclose(embed, (embed_codes.float() * embed_scale).to(torch.bfloat16))
    assert isinstance(model.model.language_model.norm, torch.nn.Identity)
    assert model.lm_head.weight is model.model.language_model.embed_tokens.weight


@pytest.mark.parametrize(
    ("label", "scale"),
    [
        ("nan", float("nan")),
        ("overflow", 3e38),
    ],
)
def test_rejects_non_finite_int8_embedding_in_mixed_nvfp4_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, label: str, scale: float
) -> None:
    ckpt_path, cfg_dict, _, _, _ = _build_mixed_fixture(
        tmp_path,
        embed_scale_value=scale,
        embed_codes_value=2,
        filename=f"bad_embed_{label}.safetensors",
    )
    _patch_tiny_config(monkeypatch, cfg_dict)
    monkeypatch.setattr(minimax_h3.TorchDevice, "choose_bfloat16_safe_dtype", lambda _device: torch.float32)

    config = Qwen3VLEncoder_Checkpoint_MiniMaxH3_Config.model_construct(path=str(ckpt_path))
    loader = _make_loader(device=torch.device("cpu"), dtype=torch.float32)
    with pytest.raises(ValueError, match=r"embed_tokens.*(?:non-finite|does not decode to finite)"):
        loader._load_text_encoder_from_singlefile(config)


def test_rejects_overflowing_nvfp4_embedding_and_accepts_valid_control(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_tiny_config(monkeypatch, _tiny_config_dict(vocab_size=128))
    monkeypatch.setattr(minimax_h3.TorchDevice, "choose_bfloat16_safe_dtype", lambda _device: torch.bfloat16)
    loader = _make_loader(device=torch.device("cpu"), dtype=torch.bfloat16)

    bad_path, _, _, _, _ = _build_mixed_fixture(
        tmp_path,
        embed_format="nvfp4",
        embed_block_scale=2.0,
        embed_global_scale=3e38,
        vocab_size=128,
        filename="bad_nvfp4_embed.safetensors",
    )
    with pytest.raises(ValueError, match=r"embed_tokens.*(?:non-finite|does not decode to finite)"):
        loader._load_text_encoder_from_singlefile(
            Qwen3VLEncoder_Checkpoint_MiniMaxH3_Config.model_construct(path=str(bad_path))
        )

    good_path, _, _, _, _ = _build_mixed_fixture(
        tmp_path,
        embed_format="nvfp4",
        embed_block_scale=2.0,
        embed_global_scale=0.25,
        vocab_size=128,
        filename="good_nvfp4_embed.safetensors",
    )
    model = loader._load_text_encoder_from_singlefile(
        Qwen3VLEncoder_Checkpoint_MiniMaxH3_Config.model_construct(path=str(good_path))
    )
    assert torch.isfinite(model.model.language_model.embed_tokens.weight).all()
    assert sum(1 for mod in model.modules() if isinstance(mod, NVFP4Linear)) == len(PROJECTIONS)


def test_rejects_nan_int8_input_norm_and_accepts_valid_control(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_tiny_config(monkeypatch, _tiny_config_dict())
    monkeypatch.setattr(minimax_h3.TorchDevice, "choose_bfloat16_safe_dtype", lambda _device: torch.bfloat16)
    loader = _make_loader(device=torch.device("cpu"), dtype=torch.bfloat16)

    bad_path, _, _, _, _ = _build_mixed_fixture(
        tmp_path,
        input_norm_scale_value=float("nan"),
        filename="bad_int8_input_norm.safetensors",
    )
    with pytest.raises(ValueError, match=r"input_layernorm.*(?:non-finite|does not decode to finite)"):
        loader._load_text_encoder_from_singlefile(
            Qwen3VLEncoder_Checkpoint_MiniMaxH3_Config.model_construct(path=str(bad_path))
        )

    good_path, _, _, _, _ = _build_mixed_fixture(
        tmp_path,
        input_norm_scale_value=0.125,
        filename="good_int8_input_norm.safetensors",
    )
    model = loader._load_text_encoder_from_singlefile(
        Qwen3VLEncoder_Checkpoint_MiniMaxH3_Config.model_construct(path=str(good_path))
    )
    norm_weight = model.model.language_model.layers[0].input_layernorm.weight
    assert torch.isfinite(norm_weight).all()
    assert torch.allclose(norm_weight, torch.full((HIDDEN,), 0.25, dtype=torch.bfloat16))
    assert sum(1 for mod in model.modules() if isinstance(mod, NVFP4Linear)) == len(PROJECTIONS)


def test_cpu_only_honors_cpu_dtype_and_distinct_cache_keys(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ckpt_path, cfg_dict, _, _, _ = _build_mixed_fixture(tmp_path)
    _patch_tiny_config(monkeypatch, cfg_dict)

    def fake_safe_dtype(device: torch.device) -> torch.dtype:
        return torch.float32 if device.type == "cpu" else torch.bfloat16

    monkeypatch.setattr(minimax_h3.TorchDevice, "choose_bfloat16_safe_dtype", fake_safe_dtype)
    assert MiniMaxH3TextEncoderCheckpointModel._bfloat16_safe is True

    cpu_config = Qwen3VLEncoder_Checkpoint_MiniMaxH3_Config.model_construct(path=str(ckpt_path), cpu_only=True)
    gpu_config = Qwen3VLEncoder_Checkpoint_MiniMaxH3_Config.model_construct(path=str(ckpt_path), cpu_only=False)

    # Simulate an MPS/CUDA global device while the encoder itself has cpu_only=True.
    cpu_loader = _make_loader(device=torch.device("mps"), dtype=torch.bfloat16)
    gpu_loader = _make_loader(device=torch.device("mps"), dtype=torch.bfloat16)

    cpu_key = cpu_loader._cache_key_variant(cpu_config, SubModelType.TextEncoder)
    gpu_key = gpu_loader._cache_key_variant(gpu_config, SubModelType.TextEncoder)
    assert cpu_key != gpu_key
    assert "float32" in cpu_key
    assert "bfloat16" in gpu_key

    model = cpu_loader._load_text_encoder_from_singlefile(cpu_config)
    assert model.model.language_model.embed_tokens.weight.dtype == torch.float32


@pytest.mark.parametrize(
    "fp8_dtype",
    [
        torch.float8_e4m3fn,
        torch.float8_e4m3fnuz,
        torch.float8_e8m0fnu,
    ],
    ids=["e4m3fn", "e4m3fnuz", "e8m0fnu"],
)
def test_refuses_undeclared_fp8_alongside_nvfp4_without_reading_tensors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fp8_dtype: torch.dtype
) -> None:
    positive = torch.ones((HIDDEN, HIDDEN), dtype=torch.bool)
    sd, _ = nvfp4_signed_tensors("model.layers.0.self_attn.q_proj", positive)
    sd["model.layers.0.self_attn.q_proj.comfy_quant"] = comfy_quant_marker({"format": "nvfp4"})
    sd["model.layers.0.mlp.down_proj.weight"] = torch.zeros((4, 4), dtype=fp8_dtype)

    ckpt_path = tmp_path / f"mixed_nvfp4_undeclared_{fp8_dtype}.safetensors"
    safetensors.torch.save_file(sd, str(ckpt_path))

    reads = record_reads(monkeypatch)
    loader = _make_loader()
    with pytest.raises(ValueError, match=r"MiniMax H3 text encoder.*float8 weight"):
        loader._load_text_encoder_from_singlefile(SimpleNamespace(path=str(ckpt_path)))
    assert reads.events == []
