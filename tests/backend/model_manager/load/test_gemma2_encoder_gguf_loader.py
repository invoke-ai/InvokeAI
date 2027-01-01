"""Tests for the native GGMLTensor Gemma-2 GGUF encoder loader.

The loader keeps the large 2D projection weights quantized (as GGMLTensor, dequantized on demand by the
model cache) and materializes only the embedding and RMSNorm weights, so a GGUF Gemma-2 encoder no longer
costs the same VRAM as the unquantized model.

The load tests run against a synthetic 2-layer Gemma-2 built from mocked GGUF tensors — small enough to
quantize, load and run a forward pass on in CI, while exercising the real code path: quantized retention,
the llama.cpp norm (+1) convention, meta-buffer repair and a forward with quantized weights in place.
Set ``INVOKEAI_TEST_GEMMA2_GGUF`` to a real Gemma-2-2b GGUF to additionally run the end-to-end comparison
against transformers' own (fully dequantizing) GGUF loader.
"""

import importlib
import logging
import os
from pathlib import Path
from typing import Any
from unittest.mock import patch

import accelerate
import gguf
import numpy as np
import pytest
import torch

import invokeai.backend.quantization.gguf.loaders
from invokeai.app.services.config.config_default import InvokeAIAppConfig
from invokeai.backend.model_manager.configs.gemma2_encoder import Gemma2Encoder_GGUF_Config
from invokeai.backend.model_manager.load.model_cache.model_cache import ModelCache
from invokeai.backend.model_manager.load.model_loaders.gemma2_encoder import (
    Gemma2EncoderGGUFLoader,
    _convert_gemma_llamacpp_to_pytorch,
    load_gemma2_model_from_gguf,
)
from invokeai.backend.model_manager.taxonomy import SubModelType
from invokeai.backend.quantization.gguf.ggml_tensor import GGMLTensor
from invokeai.backend.util.devices import TorchDevice
from tests.backend.model_manager.conftest import patch_integrated_cuda

# A real Gemma-2-2b GGUF for the opt-in end-to-end load/compare test.
_LOCAL_GGUF_ENV_VAR = "INVOKEAI_TEST_GEMMA2_GGUF"


def test_convert_maps_every_gemma_component() -> None:
    sd = {
        "token_embd.weight": "E",
        "output_norm.weight": "N",
        "blk.0.attn_q.weight": 1,
        "blk.0.attn_k.weight": 2,
        "blk.0.attn_v.weight": 3,
        "blk.0.attn_output.weight": 4,
        "blk.0.ffn_gate.weight": 5,
        "blk.0.ffn_up.weight": 6,
        "blk.0.ffn_down.weight": 7,
        "blk.0.attn_norm.weight": 8,
        "blk.0.post_attention_norm.weight": 9,
        "blk.0.ffn_norm.weight": 10,
        "blk.0.post_ffw_norm.weight": 11,
    }
    assert _convert_gemma_llamacpp_to_pytorch(sd) == {
        "embed_tokens.weight": "E",
        "norm.weight": "N",
        "layers.0.self_attn.q_proj.weight": 1,
        "layers.0.self_attn.k_proj.weight": 2,
        "layers.0.self_attn.v_proj.weight": 3,
        "layers.0.self_attn.o_proj.weight": 4,
        "layers.0.mlp.gate_proj.weight": 5,
        "layers.0.mlp.up_proj.weight": 6,
        "layers.0.mlp.down_proj.weight": 7,
        "layers.0.input_layernorm.weight": 8,
        "layers.0.post_attention_layernorm.weight": 9,
        "layers.0.pre_feedforward_layernorm.weight": 10,
        "layers.0.post_feedforward_layernorm.weight": 11,
    }


@pytest.mark.parametrize("bad_key", ["blk.0.bogus.weight", "totally.unknown", "lm_head.weight"])
def test_convert_rejects_unmapped_keys(bad_key: str) -> None:
    with pytest.raises(ValueError, match="Unmapped"):
        _convert_gemma_llamacpp_to_pytorch({bad_key: 1})


# --------------------------------------------------------------------------------------------------
# Synthetic GGUF fixture
# --------------------------------------------------------------------------------------------------

# A Gemma-2 shaped small enough to quantize and run in CI. Every dimension that ends up as a tensor's
# last axis is a multiple of Q8_0's 32-element block size.
_VOCAB = 96
_HIDDEN = 64
_INTERMEDIATE = 128
_HEADS = 4
_KV_HEADS = 2
_HEAD_DIM = 16
_LAYERS = 2

_TINY_GEMMA_CONFIG: dict[str, Any] = {
    "model_type": "gemma2",
    "vocab_size": _VOCAB,
    "hidden_size": _HIDDEN,
    "intermediate_size": _INTERMEDIATE,
    "num_hidden_layers": _LAYERS,
    "num_attention_heads": _HEADS,
    "num_key_value_heads": _KV_HEADS,
    "head_dim": _HEAD_DIM,
    "max_position_embeddings": 128,
    "query_pre_attn_scalar": _HEAD_DIM,
    "sliding_window": 32,
    "rope_theta": 10000.0,
}


def _q8(*shape: int) -> GGMLTensor:
    """A Q8_0-quantized GGMLTensor, like the 2D projection weights in a real Gemma-2 GGUF."""
    rng = np.random.default_rng(seed=sum(shape))
    data = rng.normal(scale=0.05, size=shape).astype(np.float32)
    quantized = gguf.quants.quantize(data, gguf.GGMLQuantizationType.Q8_0)
    return GGMLTensor(torch.from_numpy(quantized), gguf.GGMLQuantizationType.Q8_0, torch.Size(shape), torch.float32)


def _f32(*shape: int) -> GGMLTensor:
    """An unquantized (F32) GGMLTensor — how llama.cpp stores the RMSNorm weights."""
    rng = np.random.default_rng(seed=sum(shape) + 1)
    data = torch.from_numpy(rng.normal(loc=1.0, scale=0.05, size=shape).astype(np.float32))
    return GGMLTensor(data, gguf.GGMLQuantizationType.F32, torch.Size(shape), torch.float32)


def _tiny_gguf_state_dict() -> dict[str, GGMLTensor]:
    """llama.cpp-named tensors for the tiny Gemma-2 above, as `gguf_sd_loader` would return them."""
    sd: dict[str, GGMLTensor] = {
        "token_embd.weight": _q8(_VOCAB, _HIDDEN),
        "output_norm.weight": _f32(_HIDDEN),
    }
    for i in range(_LAYERS):
        sd |= {
            f"blk.{i}.attn_q.weight": _q8(_HEADS * _HEAD_DIM, _HIDDEN),
            f"blk.{i}.attn_k.weight": _q8(_KV_HEADS * _HEAD_DIM, _HIDDEN),
            f"blk.{i}.attn_v.weight": _q8(_KV_HEADS * _HEAD_DIM, _HIDDEN),
            f"blk.{i}.attn_output.weight": _q8(_HIDDEN, _HEADS * _HEAD_DIM),
            f"blk.{i}.ffn_gate.weight": _q8(_INTERMEDIATE, _HIDDEN),
            f"blk.{i}.ffn_up.weight": _q8(_INTERMEDIATE, _HIDDEN),
            f"blk.{i}.ffn_down.weight": _q8(_HIDDEN, _INTERMEDIATE),
            f"blk.{i}.attn_norm.weight": _f32(_HIDDEN),
            f"blk.{i}.post_attention_norm.weight": _f32(_HIDDEN),
            f"blk.{i}.ffn_norm.weight": _f32(_HIDDEN),
            f"blk.{i}.post_ffw_norm.weight": _f32(_HIDDEN),
        }
    return sd


@pytest.fixture
def tiny_gguf(monkeypatch: pytest.MonkeyPatch) -> dict[str, GGMLTensor]:
    """Mock out the two GGUF file readers so the loader runs against in-memory tensors."""
    sd = _tiny_gguf_state_dict()
    # transformers exposes its submodules lazily, so reach for the module object explicitly.
    monkeypatch.setattr(
        importlib.import_module("transformers.modeling_gguf_pytorch_utils"),
        "load_gguf_checkpoint",
        lambda path, return_tensors=True: {"config": dict(_TINY_GEMMA_CONFIG)},
    )
    monkeypatch.setattr(
        invokeai.backend.quantization.gguf.loaders, "gguf_sd_loader", lambda path, compute_dtype: dict(sd)
    )
    return sd


# --------------------------------------------------------------------------------------------------
# Loader behaviour
# --------------------------------------------------------------------------------------------------


@pytest.fixture
def ram_cache():
    cache = ModelCache(
        execution_device="cpu",
        execution_device_working_mem_gb=0,
        enable_partial_loading=False,
        keep_ram_copy_of_weights=True,
        shared_cpu_weights=None,
    )
    try:
        yield cache
    finally:
        cache.shutdown()


def test_embedding_admission_precedes_decode_and_retry_uses_bounded_slices(
    tiny_gguf: dict[str, GGMLTensor], ram_cache: ModelCache, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    path = tmp_path / "gemma.gguf"
    path.touch()
    config = Gemma2Encoder_GGUF_Config.model_construct(key="gemma", name="PiD Gemma", path=str(path))
    monkeypatch.setattr(TorchDevice, "choose_torch_device", lambda: torch.device("cpu"))
    loader = Gemma2EncoderGGUFLoader(
        InvokeAIAppConfig(use_memory_db=True, models_dir=tmp_path), logging.getLogger(__name__), ram_cache
    )
    rows = 4
    monkeypatch.setattr(invokeai.backend.quantization.gguf.loaders, "_UNPACK_CHUNK_ELEMENTS", rows * _HIDDEN)
    # One dense result plus six temporary copies of a single decoded row slice.
    headroom = (_VOCAB + 6 * rows) * _HIDDEN * torch.float32.itemsize - 1
    patch_integrated_cuda(monkeypatch, host_available=lambda: headroom)
    expected = tiny_gguf["token_embd.weight"].get_dequantized_tensor()
    decode = GGMLTensor.get_dequantized_tensor
    decoded = []

    def record_decode(weight):
        decoded.append(weight.shape.numel())
        return decode(weight)

    monkeypatch.setattr(GGMLTensor, "get_dequantized_tensor", record_decode)
    with pytest.raises(torch.OutOfMemoryError, match="PiD Gemma.*Insufficient host memory"):
        loader.load_model(config, SubModelType.TextEncoder)
    assert not decoded

    headroom += 1
    with loader.load_model(config, SubModelType.TextEncoder) as model:
        assert torch.equal(model.embed_tokens.weight, expected)
        assert not model.embed_tokens.weight.requires_grad
        assert max(decoded) == rows * _HIDDEN


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_norm_adjustment_checks_host_peak_before_first_norm(
    tiny_gguf: dict[str, GGMLTensor], ram_cache: ModelCache, monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype
) -> None:
    # A same-dtype embedding aliases its source, leaving just the norm conversion to fit.
    embedding = torch.zeros(_VOCAB, _HIDDEN, dtype=dtype)
    storage = gguf.GGMLQuantizationType.F32 if dtype == torch.float32 else gguf.GGMLQuantizationType.F16
    tiny_gguf["token_embd.weight"] = GGMLTensor(embedding, storage, embedding.shape, dtype)
    for weight in tiny_gguf.values():
        weight.compute_dtype = dtype
    # Each adjusted norm survives the load. Only a dtype change allocates the pre-subtraction vector.
    headroom = (4 * _LAYERS + 1 + int(dtype != torch.float32)) * _HIDDEN * dtype.itemsize - 1
    patch_integrated_cuda(monkeypatch, host_available=lambda: headroom)
    decode = GGMLTensor.get_dequantized_tensor
    norm_decoded = False

    def record_decode(weight):
        nonlocal norm_decoded
        norm_decoded |= weight.ndim == 1
        return decode(weight)

    monkeypatch.setattr(GGMLTensor, "get_dequantized_tensor", record_decode)
    with pytest.raises(MemoryError, match="Insufficient host memory"):
        load_gemma2_model_from_gguf(Path("unused.gguf"), dtype, ram_cache=ram_cache)
    assert not norm_decoded

    headroom += 1
    model = load_gemma2_model_from_gguf(Path("unused.gguf"), dtype, ram_cache=ram_cache)
    torch.testing.assert_close(model.norm.weight, tiny_gguf["output_norm.weight"].quantized_data.to(dtype) - 1.0)


def test_norm_reservation_includes_checkpoint_and_materialized_embedding_once(
    tiny_gguf: dict[str, GGMLTensor], ram_cache: ModelCache, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ACCELERATE_INIT_INCLUDE_BUFFERS", "0")
    with patch.object(ram_cache, "make_room", wraps=ram_cache.make_room) as make_room:
        model = load_gemma2_model_from_gguf(Path("unused.gguf"), torch.float32, ram_cache=ram_cache)

    # Projections and original norms alias the checkpoint. Only the decoded embedding and buffers add storage.
    source = sum(weight.quantized_data.nbytes for weight in tiny_gguf.values())
    held = source + _VOCAB * _HIDDEN * torch.float32.itemsize + sum(buf.nbytes for buf in model.buffers())
    peak = (4 * _LAYERS + 1) * _HIDDEN * torch.float32.itemsize
    make_room.assert_any_call(held + peak, host_bytes_needed=peak)


class TestNativeGgufLoad:
    def test_projections_stay_quantized(self, tiny_gguf: dict[str, GGMLTensor], ram_cache: ModelCache) -> None:
        """The point of the native loader: the large 2D weights are never dequantized at load time."""
        model = load_gemma2_model_from_gguf(Path("unused.gguf"), torch.float32, ram_cache=ram_cache)

        for layer in model.layers:
            for proj in (
                layer.self_attn.q_proj,
                layer.self_attn.k_proj,
                layer.self_attn.v_proj,
                layer.self_attn.o_proj,
                layer.mlp.gate_proj,
                layer.mlp.up_proj,
                layer.mlp.down_proj,
            ):
                assert isinstance(proj.weight, GGMLTensor)
                # The dequantized shape is what the module's math sees, not the packed byte count.
                assert proj.weight.shape == (proj.out_features, proj.in_features)

    def test_embedding_and_norms_are_materialized(
        self, tiny_gguf: dict[str, GGMLTensor], ram_cache: ModelCache
    ) -> None:
        model = load_gemma2_model_from_gguf(Path("unused.gguf"), torch.float32, ram_cache=ram_cache)

        # nn.Embedding needs indexed access, so the embedding cannot stay quantized.
        assert not isinstance(model.embed_tokens.weight, GGMLTensor)
        assert model.embed_tokens.weight.shape == (_VOCAB, _HIDDEN)
        torch.testing.assert_close(model.embed_tokens.weight, tiny_gguf["token_embd.weight"].get_dequantized_tensor())

        # llama.cpp folds the +1 into the stored norm weight; Gemma2RMSNorm re-adds it at runtime, so
        # the loader must subtract it back out (matching transformers' Gemma2TensorProcessor).
        for name, gguf_key in (
            ("norm", "output_norm.weight"),
            ("layers.0.input_layernorm", "blk.0.attn_norm.weight"),
            ("layers.1.post_feedforward_layernorm", "blk.1.post_ffw_norm.weight"),
        ):
            weight = model.get_submodule(name).weight
            assert not isinstance(weight, GGMLTensor)
            torch.testing.assert_close(weight, tiny_gguf[gguf_key].get_dequantized_tensor() - 1.0)

    def test_nothing_is_left_on_the_meta_device(self, tiny_gguf: dict[str, GGMLTensor], ram_cache: ModelCache) -> None:
        """The model is built with `init_empty_weights`, so a weight the GGUF does not supply would
        silently remain a meta tensor and only fail at the first forward."""
        model = load_gemma2_model_from_gguf(Path("unused.gguf"), torch.float32, ram_cache=ram_cache)

        assert not any(p.is_meta for p in model.parameters())
        assert not any(b.is_meta for b in model.buffers())

    def test_meta_buffers_are_repaired(
        self, monkeypatch: pytest.MonkeyPatch, tiny_gguf: dict[str, GGMLTensor], ram_cache: ModelCache
    ) -> None:
        """The rotary embedding's `inv_freq` is not in the GGUF. Depending on the accelerate version
        `init_empty_weights` also puts buffers on meta, and the loader has to rebuild them."""
        real_init_empty_weights = accelerate.init_empty_weights
        monkeypatch.setattr(
            accelerate, "init_empty_weights", lambda include_buffers=True: real_init_empty_weights(include_buffers=True)
        )

        model = load_gemma2_model_from_gguf(Path("unused.gguf"), torch.float32, ram_cache=ram_cache)

        inv_freq = model.rotary_emb.inv_freq
        assert not inv_freq.is_meta
        assert inv_freq.shape == (_HEAD_DIM // 2,)
        assert torch.isfinite(inv_freq).all()
        expected = 1.0 / (
            _TINY_GEMMA_CONFIG["rope_theta"] ** (torch.arange(0, _HEAD_DIM, 2, dtype=torch.float32) / _HEAD_DIM)
        )
        torch.testing.assert_close(inv_freq.float(), expected)

    def test_forward_runs_with_quantized_weights(self, tiny_gguf: dict[str, GGMLTensor], ram_cache: ModelCache) -> None:
        """End of the line: the quantized projections have to survive an actual forward pass."""
        model = load_gemma2_model_from_gguf(Path("unused.gguf"), torch.float32, ram_cache=ram_cache)

        input_ids = torch.tensor([[3, 17, 42, 8]])
        with torch.no_grad():
            hidden_states = model(input_ids, torch.ones_like(input_ids))[0]

        assert hidden_states.shape == (1, 4, _HIDDEN)
        assert torch.isfinite(hidden_states).all()
        # The projections were not dequantized in place by running the model.
        assert isinstance(model.layers[0].self_attn.q_proj.weight, GGMLTensor)

    def test_unexpected_tensor_is_ignored_and_logged_at_debug(
        self,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
        tiny_gguf: dict[str, GGMLTensor],
        ram_cache: ModelCache,
    ) -> None:
        """A tensor that maps cleanly but has no home in the configured model (here: a block beyond
        `num_hidden_layers`) is exporter noise, not a broken checkpoint: the load must succeed and
        say so only at DEBUG (issue #9437)."""
        sd = dict(tiny_gguf) | {f"blk.{_LAYERS}.attn_q.weight": _q8(_HEADS * _HEAD_DIM, _HIDDEN)}
        monkeypatch.setattr(
            invokeai.backend.quantization.gguf.loaders, "gguf_sd_loader", lambda path, compute_dtype: sd
        )

        with caplog.at_level(logging.DEBUG, logger="invokeai.backend.util.state_dict_loading"):
            model = load_gemma2_model_from_gguf(Path("unused.gguf"), torch.float32, ram_cache=ram_cache)

        assert not any(p.is_meta for p in model.parameters())
        assert f"layers.{_LAYERS}.self_attn.q_proj.weight" in caplog.text

    def test_unexpected_tensor_is_silent_above_debug(
        self,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
        tiny_gguf: dict[str, GGMLTensor],
        ram_cache: ModelCache,
    ) -> None:
        """...and nothing at all at the default log level."""
        sd = dict(tiny_gguf) | {f"blk.{_LAYERS}.attn_q.weight": _q8(_HEADS * _HEAD_DIM, _HIDDEN)}
        monkeypatch.setattr(
            invokeai.backend.quantization.gguf.loaders, "gguf_sd_loader", lambda path, compute_dtype: sd
        )

        with caplog.at_level(logging.INFO, logger="invokeai.backend.util.state_dict_loading"):
            load_gemma2_model_from_gguf(Path("unused.gguf"), torch.float32, ram_cache=ram_cache)

        assert caplog.text == ""


@pytest.mark.skipif(not os.environ.get(_LOCAL_GGUF_ENV_VAR), reason=f"set {_LOCAL_GGUF_ENV_VAR} to a Gemma-2-2b GGUF")
def test_native_gguf_load_keeps_projections_quantized_and_matches_reference(ram_cache: ModelCache) -> None:
    from transformers import AutoTokenizer, Gemma2ForCausalLM

    gguf_path = Path(os.environ[_LOCAL_GGUF_ENV_VAR])
    model = load_gemma2_model_from_gguf(gguf_path, torch.float32, ram_cache=ram_cache)

    # Projections stay quantized; embedding and norms are materialized; nothing left on meta.
    assert isinstance(model.layers[1].self_attn.q_proj.weight, GGMLTensor)
    assert not isinstance(model.embed_tokens.weight, GGMLTensor)
    assert not isinstance(model.norm.weight, GGMLTensor)
    assert not isinstance(model.layers[0].input_layernorm.weight, GGMLTensor)
    assert not any(p.is_meta for p in model.parameters())

    tok = AutoTokenizer.from_pretrained(str(gguf_path.parent), gguf_file=gguf_path.name, local_files_only=True)
    inputs = tok(["a golden retriever puppy in a sunlit meadow"], return_tensors="pt")

    with torch.no_grad():
        hs_native = model(inputs.input_ids, inputs.attention_mask)[0]

    # Reference: transformers' own GGUF loader, which fully dequantizes every weight.
    reference = Gemma2ForCausalLM.from_pretrained(
        str(gguf_path.parent), gguf_file=gguf_path.name, torch_dtype=torch.float32
    ).model
    reference.eval()
    with torch.no_grad():
        hs_ref = reference(inputs.input_ids, inputs.attention_mask)[0]

    # Both decode the same weights; the small residual is quantization-path noise.
    assert hs_native.shape == hs_ref.shape
    assert (hs_native.float() - hs_ref.float()).abs().mean().item() < 0.05
