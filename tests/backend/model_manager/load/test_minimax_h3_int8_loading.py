"""MiniMax H3's int8_tensorwise single-file path, driven through the loader over a real file.

H3 is where this scheme entered the codebase, and it kept its own copy of the call site: the
marker's ``convrot_groupsize`` was never read and the scale layout was never checked. Both are
things a checkpoint can vary and neither fails loudly, so they are pinned here against the loader
rather than against the shared helper they now go through.

The fixture is a real safetensors file because the loader reads the markers twice by two different
routes -- once from the header before committing to the tensor read, once from the tensors -- and
the header route is only exercised by an actual file.
"""

import logging
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from diffusers.models.transformers.transformer_minimax_h3 import MiniMaxH3AttnProcessor
from safetensors.torch import save_file

from invokeai.backend.model_manager import memory_capacity
from invokeai.backend.model_manager.configs.main import Main_Checkpoint_MiniMaxH3_Config
from invokeai.backend.model_manager.load.model_cache import memory_manager
from invokeai.backend.model_manager.load.model_cache.model_cache import ModelCache
from invokeai.backend.model_manager.load.model_loaders.minimax_h3 import (
    MiniMaxH3CheckpointModel,
)
from invokeai.backend.model_manager.taxonomy import MiniMaxH3VariantType
from invokeai.backend.quantization import int8_convrot
from invokeai.backend.quantization.int8_convrot import (
    Int8ConvrotLinear,
    read_comfy_quant_markers,
)
from tests.fixtures.loader_seams import admission_cache
from tests.fixtures.quantized_payloads import comfy_quant_marker, quantize_convrot


@pytest.fixture(autouse=True)
def _restore_attention_processor():
    """The loader installs H3's contiguous-QKV attention patch, which rebinds
    `MiniMaxH3AttnProcessor.__call__` for the whole process.

    `test_contiguous_attention.py` compares the patched call against the *unpatched* one, so a
    worker that ran this file first would have it comparing the patch to itself -- passing, and
    checking nothing. Under `--dist loadfile` which file a worker gets is arbitrary, so restore.
    """
    original = MiniMaxH3AttnProcessor.__call__
    was_marked = "_invokeai_contiguous_qkv" in vars(MiniMaxH3AttnProcessor)
    yield
    MiniMaxH3AttnProcessor.__call__ = original
    if not was_marked and "_invokeai_contiguous_qkv" in vars(MiniMaxH3AttnProcessor):
        delattr(MiniMaxH3AttnProcessor, "_invokeai_contiguous_qkv")


# Hidden/inner/ffn all 64 so every quantized in_features is divisible by the 64-wide group the
# marker below declares. Curve grid 5 x 3, one block and one refiner block: the AdaLN-pruned
# layout, whose converted keys are known to match the model exactly.
HIDDEN = INNER = FFN = 64
HEAD_DIM = 32
CURVE_DIM = 3
GROUP_SIZE = 64

QUANTIZED_SOURCE_KEY = "blocks.0.attn.out_proj.weight"
QUANTIZED_MODULE_PATH = ("transformer_blocks", 0, "attn", "to_out", 0)


def _tiny_remote_code_state_dict() -> dict[str, torch.Tensor]:
    """A minimal AdaLN-pruned H3 checkpoint in MiniMax's remote-code key layout."""
    sd: dict[str, torch.Tensor] = {
        "video_patch_proj.weight": torch.randn(HIDDEN, 4),
        "video_patch_proj.bias": torch.randn(HIDDEN),
        "audio_patch_proj.weight": torch.randn(HIDDEN, 4),
        "audio_patch_proj.bias": torch.randn(HIDDEN),
        "condition_proj.weight": torch.randn(HIDDEN, 6),
        "condition_proj.bias": torch.randn(HIDDEN),
        "adaln_t_table": torch.randn(5, CURVE_DIM),
        "rope.inv_freq": torch.randn(2),
        "token_refiner.final_norm.weight": torch.randn(HIDDEN),
        "final_layer.norm.weight": torch.randn(HIDDEN),
        "final_layer.adaln_proj.linear.weight": torch.randn(2 * HIDDEN, CURVE_DIM),
        "final_layer.adaln_proj.linear.bias": torch.randn(2 * HIDDEN),
        "final_layer.video_out.weight": torch.randn(4, HIDDEN),
        "final_layer.video_out.bias": torch.randn(4),
        "final_layer.audio_out.weight": torch.randn(4, HIDDEN),
        "final_layer.audio_out.bias": torch.randn(4),
    }
    for prefix in ("token_refiner.blocks.0.", "blocks.0."):
        sd[prefix + "norm1.weight"] = torch.randn(HIDDEN)
        sd[prefix + "norm2.weight"] = torch.randn(HIDDEN)
        sd[prefix + "attn.qkv_proj.weight"] = torch.randn(3 * INNER, HIDDEN)
        sd[prefix + "attn.q_norm.weight"] = torch.randn(HEAD_DIM)
        sd[prefix + "attn.k_norm.weight"] = torch.randn(HEAD_DIM)
        sd[prefix + "attn.out_proj.weight"] = torch.randn(HIDDEN, INNER)
        sd[prefix + "mlp.fc1.weight"] = torch.randn(2 * FFN, HIDDEN)
        sd[prefix + "mlp.fc2.weight"] = torch.randn(HIDDEN, FFN)
    sd["blocks.0.adaln_proj.linear.weight"] = torch.randn(6 * HIDDEN * 3, CURVE_DIM)
    sd["blocks.0.adaln_proj.linear.bias"] = torch.randn(6 * HIDDEN * 3)
    return sd


def _write_checkpoint(
    tmp_path: Path, *, scale: torch.Tensor | None = None, marker: dict | None = None, pad: int = 16
) -> tuple[Path, torch.Tensor]:
    """A tiny pruned H3 checkpoint with `blocks.0.attn.out_proj` quantized; returns its true weight."""
    torch.manual_seed(0)
    sd = _tiny_remote_code_state_dict()
    original = sd[QUANTIZED_SOURCE_KEY]
    quantized, derived_scale, _restored = quantize_convrot(original, group_size=GROUP_SIZE)
    sd[QUANTIZED_SOURCE_KEY] = quantized
    sd["blocks.0.attn.out_proj.weight_scale"] = derived_scale if scale is None else scale
    sd["blocks.0.attn.out_proj.comfy_quant"] = comfy_quant_marker(
        marker or {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": GROUP_SIZE}, pad=pad
    )
    path = tmp_path / "minimax_h3_int8_convrot.safetensors"
    save_file(sd, str(path))
    return path, original


def _load(path: Path, *, ram_cache: ModelCache | None = None, pruned: bool = True) -> torch.nn.Module:
    config = Main_Checkpoint_MiniMaxH3_Config.model_construct(
        path=str(path), variant=MiniMaxH3VariantType.FL2VA, pruned=pruned, name="h3"
    )
    loader = object.__new__(MiniMaxH3CheckpointModel)
    loader._ram_cache = ram_cache if ram_cache is not None else admission_cache()
    loader._logger = MagicMock()
    return loader._load_transformer_from_singlefile(config)


def _cache_with_host_memory(monkeypatch: pytest.MonkeyPatch, available: int) -> ModelCache:
    cache = ModelCache(
        execution_device_working_mem_gb=0.0,
        enable_partial_loading=False,
        keep_ram_copy_of_weights=True,
        max_ram_cache_size_gb=1.0,
        execution_device="cpu",
        logger=logging.getLogger(__name__),
        shared_cpu_weights=None,
    )
    monkeypatch.setattr(cache.memory_manager, "host_admission_applies", lambda: True)
    monkeypatch.setattr(memory_manager, "_host_memory_available", lambda: available)
    return cache


@pytest.mark.parametrize("fits", [True, False], ids=["exact-fit", "one-byte-short"])
def test_a_rotated_head_is_admitted_with_its_rotation_matrix(tmp_path, monkeypatch, fits: bool) -> None:
    """Decoding the first rotated layer also builds the Hadamard matrix, which outweighs a small head."""
    torch.manual_seed(0)
    sd = _tiny_remote_code_state_dict()
    codes, scale, decoded = quantize_convrot(sd["final_layer.audio_out.weight"], group_size=GROUP_SIZE)
    sd["final_layer.audio_out.weight"], sd["final_layer.audio_out.weight_scale"] = codes, scale
    sd["final_layer.audio_out.comfy_quant"] = comfy_quant_marker(
        {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": GROUP_SIZE}
    )
    path = tmp_path / "minimax_h3_pruned.safetensors"
    save_file(sd, str(path))
    monkeypatch.setattr(int8_convrot, "_HADAMARD_CACHE", {})
    # The head's float32 codes and product, then the matrix: 4x4 float64 seed, two float64 copies, float32 result.
    host_bytes_needed = 2 * codes.numel() * 4 + (4 * 4 * 8 + 2 * GROUP_SIZE**2 * 8 + GROUP_SIZE**2 * 4)
    cache = _cache_with_host_memory(monkeypatch, host_bytes_needed - int(not fits))
    try:
        if fits:
            model = _load(path, ram_cache=cache)
            torch.testing.assert_close(model.audio_proj_out.weight.data, decoded)
        else:
            with pytest.raises(MemoryError, match="Insufficient host memory"):
                _load(path, ram_cache=cache)
        assert bool(int8_convrot._HADAMARD_CACHE) is fits
    finally:
        cache.shutdown()


@pytest.mark.parametrize("fits", [True, False], ids=["exact-fit", "one-byte-short"])
def test_pruned_single_file_admits_fp32_casts_before_allocation(tmp_path, monkeypatch, fits: bool) -> None:
    sd = _tiny_remote_code_state_dict()
    table = sd["adaln_t_table"] = sd["adaln_t_table"].to(torch.float16)
    head = sd["final_layer.video_out.weight"] = sd["final_layer.video_out.weight"].to(torch.bfloat16)
    path = tmp_path / "minimax_h3_pruned.safetensors"
    save_file(sd, str(path))
    # Only these two need widening. Their mmap-backed sources cannot pay for the new fp32 tensors.
    host_bytes_needed = (table.numel() + head.numel()) * torch.float32.itemsize
    cache = _cache_with_host_memory(monkeypatch, host_bytes_needed - int(not fits))

    make_room = MagicMock(wraps=cache.make_room)
    monkeypatch.setattr(cache, "make_room", make_room)
    casts = MagicMock(wraps=int8_convrot.cast_unquantized)
    monkeypatch.setattr(int8_convrot, "cast_unquantized", casts)
    try:
        if fits:
            model = _load(path, ram_cache=cache)
            assert model.adaln_t_table.dtype == torch.float32
            torch.testing.assert_close(model.adaln_t_table, table.float(), rtol=0, atol=0)
            assert model.proj_out.weight.dtype == torch.float32
            # The cache makes room for the whole widened model, not only the tensors that were cast.
            model_bytes = sum(t.nelement() * t.element_size() for t in model.state_dict().values())
            assert make_room.call_args.args[0] == model_bytes
        else:
            with pytest.raises(MemoryError, match="Insufficient host memory"):
                _load(path, ram_cache=cache)
            casts.assert_not_called()
    finally:
        cache.shutdown()


def _quantized_module(model: torch.nn.Module) -> torch.nn.Module:
    module: torch.nn.Module = model
    for step in QUANTIZED_MODULE_PATH:
        module = module[step] if isinstance(step, int) else getattr(module, step)
    return module


def test_the_marker_group_size_reaches_the_module(tmp_path) -> None:
    """The rotation width is per tensor, and H3 assumed it. A 64-wide repack derotated with a
    256-wide Hadamard is not a subtle error -- the shapes do not even divide -- but a producer
    varying it the other way (a wider group on a wide layer) would run and generate noise."""
    path, original = _write_checkpoint(tmp_path)

    model = _load(path)

    module = _quantized_module(model)
    assert isinstance(module, Int8ConvrotLinear)
    assert module.group_size == GROUP_SIZE
    # And the weight it computes is the un-rotated original, not the still-rotated one.
    dequantized = module._dequantized_weight(torch.device("cpu"), torch.float32).flatten()
    assert torch.corrcoef(torch.stack([dequantized, original.flatten()]))[0, 1] > 0.999


@pytest.mark.parametrize("stream_dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
def test_a_packed_transformer_layer_uses_the_checkpoint_stream_dtype(tmp_path, stream_dtype: torch.dtype) -> None:
    sd = _tiny_remote_code_state_dict()
    sd["condition_proj.weight"] = sd["condition_proj.weight"].to(stream_dtype)
    sd[QUANTIZED_SOURCE_KEY] = torch.zeros_like(sd[QUANTIZED_SOURCE_KEY], dtype=torch.int8)
    sd["blocks.0.attn.out_proj.weight_scale"] = torch.tensor(3.4e38)
    sd["blocks.0.attn.out_proj.comfy_quant"] = comfy_quant_marker({"format": "int8_tensorwise"})
    path = tmp_path / "minimax_h3_int8.safetensors"
    save_file(sd, path)

    if stream_dtype is torch.bfloat16:
        with pytest.raises(
            ValueError,
            match=r"MiniMax H3 INT8 layer 'transformer_blocks\.0\.attn\.to_out\.0'.*weight_scale.*bfloat16",
        ):
            _load(path)
    else:
        assert isinstance(_quantized_module(_load(path)), Int8ConvrotLinear)


def test_a_suspect_packed_transformer_rotation_obeys_host_admission(tmp_path, monkeypatch) -> None:
    sd = _tiny_remote_code_state_dict()
    sd[QUANTIZED_SOURCE_KEY] = torch.ones_like(sd[QUANTIZED_SOURCE_KEY], dtype=torch.int8)
    sd["blocks.0.attn.out_proj.weight_scale"] = torch.tensor(1.5e38)
    sd["blocks.0.attn.out_proj.comfy_quant"] = comfy_quant_marker(
        {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 4}
    )
    path = tmp_path / "minimax_h3_int8_suspect.safetensors"
    save_file(sd, path)
    cache = _cache_with_host_memory(monkeypatch, 0)
    monkeypatch.setattr(memory_capacity, "_live_host_capacity_bytes", lambda: pytest.fail("bypassed host admission"))
    decode = MagicMock(side_effect=AssertionError("rotation started before host admission"))
    monkeypatch.setattr(int8_convrot, "build_regular_hadamard", decode)

    try:
        with pytest.raises(MemoryError, match="Insufficient host memory"):
            _load(path, ram_cache=cache)
        decode.assert_not_called()
    finally:
        cache.shutdown()


def test_a_blockwise_scale_grid_is_refused_by_name(tmp_path) -> None:
    """H3 constructed its modules without the scale-layout check, so a block grid broadcast
    against the weight instead of raising: for a square weight that is silent."""
    path, _ = _write_checkpoint(tmp_path, scale=torch.ones(HIDDEN // 8, INNER // 8))

    with pytest.raises(ValueError, match=r"Blockwise scale grids"):
        _load(path)


def test_a_nul_padded_header_marker_is_read(tmp_path) -> None:
    """The header reader runs before the tensor read, so its strict parse was what a padded marker
    actually hit -- a JSONDecodeError out of the middle of a load, naming neither file nor key.
    The tolerant parser the state-dict readers use was written for exactly this."""
    path, _ = _write_checkpoint(tmp_path, pad=16)

    markers = read_comfy_quant_markers(path)

    assert markers == {
        "blocks.0.attn.out_proj": {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": GROUP_SIZE}
    }


def _write_fp8_checkpoint(tmp_path: Path, *, declared_in_header: bool) -> Path:
    """A tiny pruned H3 checkpoint in ComfyUI scaled fp8: e4m3 codes plus a per-tensor scale on the
    fused qkv and the out projection, the two layers the converter handles differently."""
    import json

    from tests.fixtures.quantized_payloads import quantize_scaled_fp8

    torch.manual_seed(0)
    sd = _tiny_remote_code_state_dict()
    layers = {}
    for path in ("blocks.0.attn.qkv_proj", "blocks.0.attn.out_proj"):
        payload = quantize_scaled_fp8(sd[f"{path}.weight"])
        sd[f"{path}.weight"], sd[f"{path}.weight_scale"] = payload.codes, payload.scale.reshape(())
        layers[path] = {"format": "float8_e4m3fn"}
    metadata = {"_quantization_metadata": json.dumps({"format_version": "1.0", "layers": layers})}
    path = tmp_path / "minimax_h3_fp8_scaled.safetensors"
    save_file(sd, str(path), metadata=metadata if declared_in_header else None)
    return path


def test_a_header_only_fp8_build_is_refused_before_the_tensor_read(tmp_path, monkeypatch) -> None:
    """The gate read per-tensor `.comfy_quant` markers and nothing else, but the producer tool decides
    the transport: FLUX.2's Comfy-Org fp8 build names every layer in `_quantization_metadata` and
    carries no marker at all. Such a file passed the gate, paid for the full tensor read, and died in
    the fused-qkv split on a per-tensor scale -- measured as a bare `IndexError: tuple index out of
    range`, which names neither fp8 nor the format. The header says what it is; read it there.
    """
    import safetensors.torch

    path = _write_fp8_checkpoint(tmp_path, declared_in_header=True)
    monkeypatch.setattr(
        safetensors.torch, "load_file", lambda _path: pytest.fail("the tensors were read for a file refused by name")
    )

    with pytest.raises(ValueError, match=r"float8_e4m3fn.*MiniMax H3 checkpoint"):
        _load(path)


def test_an_undeclared_fp8_build_is_refused_by_name(tmp_path) -> None:
    """The older ComfyUI shape: fp8 weights and a `weight_scale` beside them, declared nowhere --
    neither marker nor header. Nothing can be refused before the read, but it can be before the
    converter, which is where it failed: the qkv split on the scale, or `load_state_dict` on the
    orphaned out-projection scale as an "unexpected key"."""
    path = _write_fp8_checkpoint(tmp_path, declared_in_header=False)

    with pytest.raises(ValueError, match=r"float8 weight"):
        _load(path)


def test_the_text_encoder_reads_the_header_the_same_way(tmp_path, monkeypatch) -> None:
    """The encoder carried its own copy of the marker-only gate, so it had the same blind spot. Both
    now go through one helper; this pins that the encoder is wired to it *before* its tensor read.
    What the call buys is the ~25 GiB not spent: with it gone, a float8 file is still refused, by
    name, one step later by the dtype check. Only a declared format that is not float8 -- nvfp4,
    say -- would be misdiagnosed without it."""
    import json

    import safetensors.torch

    from invokeai.backend.model_manager.load.model_loaders.minimax_h3 import MiniMaxH3TextEncoderCheckpointModel

    layers = {"model.layers.0.mlp.down_proj": {"format": "float8_e4m3fn"}}
    path = tmp_path / "qwen3vl_32b_minimax_h3_fp8_scaled.safetensors"
    save_file(
        {"model.layers.0.mlp.down_proj.weight": torch.zeros(4, 4).to(torch.float8_e4m3fn)},
        str(path),
        metadata={"_quantization_metadata": json.dumps({"format_version": "1.0", "layers": layers})},
    )
    monkeypatch.setattr(
        safetensors.torch, "load_file", lambda _path: pytest.fail("the tensors were read for a file refused by name")
    )
    loader = object.__new__(MiniMaxH3TextEncoderCheckpointModel)
    loader._ram_cache = admission_cache()
    loader._logger = MagicMock()

    with pytest.raises(ValueError, match=r"float8_e4m3fn.*MiniMax H3 text encoder"):
        loader._load_text_encoder_from_singlefile(SimpleNamespace(path=str(path)))


def _encoder_loader():
    from invokeai.backend.model_manager.load.model_loaders.minimax_h3 import MiniMaxH3TextEncoderCheckpointModel

    loader = object.__new__(MiniMaxH3TextEncoderCheckpointModel)
    loader._ram_cache = admission_cache()
    loader._logger = MagicMock()
    return loader


@pytest.fixture
def tiny_text_encoder(monkeypatch: pytest.MonkeyPatch) -> dict[str, torch.Tensor]:
    from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration

    config = Qwen3VLConfig(
        text_config={
            "hidden_size": 8,
            "intermediate_size": 16,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 4,
            "vocab_size": 16,
        },
        vision_config={
            "hidden_size": 8,
            "intermediate_size": 16,
            "out_hidden_size": 8,
            "depth": 1,
            "num_heads": 2,
            "deepstack_visual_indexes": [0],
        },
        tie_word_embeddings=True,
    )
    build = Qwen3VLForConditionalGeneration._from_config
    with torch.device("meta"):
        model = build(config)
    monkeypatch.setattr(Qwen3VLForConditionalGeneration, "_from_config", lambda _config: build(config))
    monkeypatch.setattr("invokeai.backend.minimax_h3.text_conditioning.MINIMAX_H3_TEXT_ENCODER_LAYER", 2)
    tensors = {}
    for key, tensor in model.state_dict().items():
        if key in {"lm_head.weight", "model.language_model.norm.weight"}:
            continue
        source_key = key.replace("model.language_model.", "model.").replace("model.visual.", "visual.")
        tensors[source_key] = torch.zeros(tensor.shape, dtype=tensor.dtype)
    return tensors


@pytest.mark.parametrize(
    ("layer", "other_prefix", "converted"),
    [
        ("model.layers.0.self_attn.q_proj", "visual.", "model.language_model.layers.0.self_attn.q_proj"),
        ("visual.blocks.0.attn.qkv", "model.", "model.visual.blocks.0.attn.qkv"),
    ],
    ids=["language", "vision"],
)
def test_the_text_encoder_checks_each_packed_layer_at_its_own_stream_dtype(
    tmp_path: Path, tiny_text_encoder: dict[str, torch.Tensor], layer: str, other_prefix: str, converted: str
) -> None:
    path = tmp_path / "minimax_h3_text_int8.safetensors"
    sd = {
        key: tensor.to(torch.bfloat16) if key.startswith(other_prefix) else tensor
        for key, tensor in tiny_text_encoder.items()
    }
    sd[f"{layer}.weight"] = torch.zeros_like(sd[f"{layer}.weight"], dtype=torch.int8)
    sd[f"{layer}.weight_scale"] = torch.tensor(3.4e38)
    sd[f"{layer}.comfy_quant"] = comfy_quant_marker({"format": "int8_tensorwise"})
    save_file(sd, path)
    config = SimpleNamespace(path=str(path))
    model = _encoder_loader()._load_text_encoder_from_singlefile(config)
    assert isinstance(model.get_submodule(converted), Int8ConvrotLinear)

    own_prefix = "model." if other_prefix == "visual." else "visual."
    for key in sd:
        if key.startswith(own_prefix) and sd[key].is_floating_point() and key != f"{layer}.weight_scale":
            sd[key] = sd[key].to(torch.bfloat16)
    bf16_path = path.with_name("minimax_h3_text_int8_bf16.safetensors")
    save_file(sd, bf16_path)
    config.path = str(bf16_path)
    with pytest.raises(ValueError, match=rf"MiniMax H3 text encoder INT8 layer '{converted}'.*weight_scale.*bfloat16"):
        _encoder_loader()._load_text_encoder_from_singlefile(config)


def test_a_float32_input_rmsnorm_sets_packed_attention_precision(tmp_path, tiny_text_encoder) -> None:
    sd = tiny_text_encoder
    sd["model.embed_tokens.weight"] = sd["model.embed_tokens.weight"].to(torch.bfloat16)
    layer = "model.layers.0.self_attn.q_proj"
    sd[f"{layer}.weight"] = torch.zeros_like(sd[f"{layer}.weight"], dtype=torch.int8)
    sd[f"{layer}.weight_scale"] = torch.tensor(3.4e38)
    sd[f"{layer}.comfy_quant"] = comfy_quant_marker({"format": "int8_tensorwise"})
    path = tmp_path / "minimax_h3_text_mixed.safetensors"
    save_file(sd, path)

    model = _encoder_loader()._load_text_encoder_from_singlefile(SimpleNamespace(path=str(path)))
    seen = []
    projection = model.get_submodule("model.language_model.layers.0.self_attn.q_proj")
    handle = projection.register_forward_pre_hook(lambda _module, args: seen.append(args[0].dtype))
    with torch.no_grad(), handle:
        result = model.model(input_ids=torch.tensor([[1, 2]]), use_cache=False)
    assert seen == [torch.float32]
    assert torch.isfinite(result.last_hidden_state).all()


def test_a_post_attention_rmsnorm_promotes_the_mlp_and_following_layers(tmp_path, tiny_text_encoder) -> None:
    sd = tiny_text_encoder
    for key in sd:
        if key.startswith(("model.embed_tokens.", "model.layers.0.input_layernorm.", "model.layers.0.self_attn.")):
            sd[key] = sd[key].to(torch.bfloat16)
    # A BF16 norm weight cannot narrow the FP32 residual from the preceding layer.
    norm = "model.layers.1.input_layernorm.weight"
    sd[norm] = sd[norm].to(torch.bfloat16)
    for layer in ("model.layers.0.mlp.gate_proj", "model.layers.1.self_attn.q_proj"):
        sd[f"{layer}.weight"] = torch.zeros_like(sd[f"{layer}.weight"], dtype=torch.int8)
        sd[f"{layer}.weight_scale"] = torch.tensor(3.4e38)
        sd[f"{layer}.comfy_quant"] = comfy_quant_marker({"format": "int8_tensorwise"})
    path = tmp_path / "minimax_h3_text_promoted.safetensors"
    save_file(sd, path)

    model = _encoder_loader()._load_text_encoder_from_singlefile(SimpleNamespace(path=str(path)))

    assert isinstance(model.get_submodule("model.language_model.layers.0.mlp.gate_proj"), Int8ConvrotLinear)
    assert isinstance(model.get_submodule("model.language_model.layers.1.self_attn.q_proj"), Int8ConvrotLinear)


def test_a_suspect_packed_encoder_rotation_obeys_host_admission(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tiny_text_encoder: dict[str, torch.Tensor]
) -> None:
    layer = "model.layers.0.self_attn.q_proj"
    tiny_text_encoder[f"{layer}.weight"] = torch.ones_like(tiny_text_encoder[f"{layer}.weight"], dtype=torch.int8)
    tiny_text_encoder[f"{layer}.weight_scale"] = torch.tensor(1.5e38)
    tiny_text_encoder[f"{layer}.comfy_quant"] = comfy_quant_marker(
        {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 4}
    )
    path = tmp_path / "minimax_h3_text_int8_suspect.safetensors"
    save_file(tiny_text_encoder, path)
    loader = _encoder_loader()
    cache = _cache_with_host_memory(monkeypatch, 0)
    monkeypatch.setattr(memory_capacity, "_live_host_capacity_bytes", lambda: pytest.fail("bypassed host admission"))
    loader._ram_cache = cache
    decode = MagicMock(side_effect=AssertionError("rotation started before host admission"))
    monkeypatch.setattr(int8_convrot, "build_regular_hadamard", decode)

    try:
        with pytest.raises(MemoryError, match="Insufficient host memory"):
            loader._load_text_encoder_from_singlefile(SimpleNamespace(path=str(path)))
        decode.assert_not_called()
    finally:
        cache.shutdown()


def test_the_text_encoder_refuses_undeclared_fp8_after_the_read(tmp_path) -> None:
    """The encoder's dtype check, which the header cell above cannot see: this file declares nothing,
    so the gate lets it through and the refusal has to come from the tensors themselves."""
    path = tmp_path / "qwen3vl_32b_minimax_h3_fp8_scaled.safetensors"
    save_file(
        {
            "model.layers.0.mlp.down_proj.weight": torch.zeros(4, 4).to(torch.float8_e4m3fn),
            "model.layers.0.mlp.down_proj.weight_scale": torch.tensor(1.0),
        },
        str(path),
    )

    with pytest.raises(ValueError, match=r"MiniMax H3 text encoder .* float8 weight"):
        _encoder_loader()._load_text_encoder_from_singlefile(SimpleNamespace(path=str(path)))


def test_an_int8_header_cannot_replace_the_text_encoder_marker(tmp_path: Path) -> None:
    import json

    layer = "model.layers.0.mlp.down_proj"
    layers = {layer: {"format": "int8_tensorwise", "convrot": False, "full_precision_matrix_mult": True}}
    path = tmp_path / "encoder.safetensors"
    save_file(
        {f"{layer}.weight": torch.zeros(4, 4, dtype=torch.int8), f"{layer}.weight_scale": torch.ones(4, 1)},
        path,
        metadata={"_quantization_metadata": json.dumps({"layers": layers})},
    )

    with pytest.raises(ValueError, match="no readable int8_tensorwise marker"):
        _encoder_loader()._load_text_encoder_from_singlefile(SimpleNamespace(path=str(path)))


def test_a_raw_fp8_file_with_no_scale_is_refused_too(tmp_path) -> None:
    """The dtype check keys on the dtype, not on a scale key, and that is what this pins: a raw
    float8 file carries no side channel at all, and this loader assigns without casting, so it would
    load fp8 parameters that fail at the first matmul. e5m2 rather than e4m3fn, so a check narrowed
    to one float8 flavour would let it through."""
    torch.manual_seed(0)
    sd = _tiny_remote_code_state_dict()
    sd[QUANTIZED_SOURCE_KEY] = sd[QUANTIZED_SOURCE_KEY].to(torch.float8_e5m2)
    path = tmp_path / "minimax_h3_fp8_e5m2.safetensors"
    save_file(sd, str(path))

    with pytest.raises(ValueError, match=r"float8 weight"):
        _load(path)


def test_int8_header_hints_reach_the_split_projections(tmp_path) -> None:
    """The other half of reading the header. No published H3 int8 build writes
    `_quantization_metadata` today, so nothing else in the tree would notice a gate that refused one:
    an `int8_tensorwise` entry has to pass, and so does an entry carrying only a per-layer flag,
    which declares no scheme at all."""
    import json

    torch.manual_seed(0)
    sd = _tiny_remote_code_state_dict()
    for layer in ("blocks.0.attn.out_proj", "blocks.0.attn.qkv_proj"):
        payload = quantize_convrot(sd[f"{layer}.weight"], group_size=GROUP_SIZE)
        sd[f"{layer}.weight"] = payload.codes
        sd[f"{layer}.weight_scale"] = payload.scale
        sd[f"{layer}.comfy_quant"] = comfy_quant_marker(
            {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": GROUP_SIZE}
        )
    layers = {
        "blocks.0.attn.out_proj": {"format": "int8_tensorwise"},
        "blocks.0.attn.qkv_proj": {"full_precision_matrix_mult": True},
    }
    path = tmp_path / "minimax_h3_int8_convrot_with_header.safetensors"
    save_file(
        sd, str(path), metadata={"_quantization_metadata": json.dumps({"format_version": "1.0", "layers": layers})}
    )

    model = _load(path)

    assert isinstance(_quantized_module(model), Int8ConvrotLinear)
    assert not _quantized_module(model).full_precision_matmul
    for proj in ("to_q", "to_k", "to_v"):
        assert model.get_submodule(f"transformer_blocks.0.attn.{proj}").full_precision_matmul


def test_a_per_tensor_marker_declaring_another_format_is_refused(tmp_path) -> None:
    """The header gate's other half. Every refusal cell above goes through `_quantization_metadata`
    or the float8 dtype check; nothing pinned the per-tensor route the gate was originally written
    for, so a change loosening it -- it already skips header entries without a `format` -- would
    reopen it unnoticed."""
    path, _ = _write_checkpoint(tmp_path, marker={"format": "float8_e4m3fn"})

    with pytest.raises(ValueError, match=r"float8_e4m3fn.*MiniMax H3 checkpoint"):
        _load(path)


def test_a_marker_the_converter_cannot_parse_is_refused_rather_than_defaulted(tmp_path) -> None:
    """The two marker readers decode the same blob by different routes, and can disagree.

    `read_comfy_quant_markers` decodes raw file bytes; `parse_comfy_quant_marker` goes through
    `tensor.numpy()`, which returns `{}` for a dtype numpy has no equivalent for -- bfloat16 and the
    float8s, while int8, float16 and float32 decode the same bytes fine. A marker stored as one of
    those satisfies the header gate and reaches the swap empty -- and an empty marker is not refused
    there, it is *defaulted*: `convrot` off and a 256-wide group. A
    64-wide repack derotated with a 256-wide Hadamard loads and renders noise, measured at
    correlation 0.14 to the true weight.

    ComfyUI writes uint8, so this is hardening rather than a live defect -- which is exactly why it
    needs a cell: the check reads as redundant with the header gate, and was briefly deleted as such.
    """
    torch.manual_seed(0)
    sd = _tiny_remote_code_state_dict()
    quantized, scale, _restored = quantize_convrot(sd[QUANTIZED_SOURCE_KEY], group_size=GROUP_SIZE)
    sd[QUANTIZED_SOURCE_KEY] = quantized
    sd["blocks.0.attn.out_proj.weight_scale"] = scale
    marker = comfy_quant_marker({"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": GROUP_SIZE}, pad=16)
    if marker.numel() % 2:  # a byte view needs an even length to reinterpret as a 2-byte dtype
        marker = torch.cat([marker, torch.zeros(1, dtype=torch.uint8)])
    # Same bytes, a dtype `numpy()` refuses.
    sd["blocks.0.attn.out_proj.comfy_quant"] = marker.view(torch.bfloat16)
    path = tmp_path / "minimax_h3_int8_convrot_bf16_marker.safetensors"
    save_file(sd, str(path))

    with pytest.raises(ValueError, match="Unsupported comfy_quant format"):
        _load(path)
