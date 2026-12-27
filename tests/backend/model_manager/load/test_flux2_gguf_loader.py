"""`Flux2GGUFCheckpointModel` asks the cache for host room before its converter dequantizes anything."""

from unittest.mock import MagicMock

import gguf
import pytest
import torch
from gguf.quants import quantize

from invokeai.backend.model_manager.configs.main import Main_GGUF_Flux2_Config
from invokeai.backend.model_manager.load.model_loaders import flux
from invokeai.backend.model_manager.load.model_loaders.flux import Flux2GGUFCheckpointModel
from invokeai.backend.model_manager.load.model_loaders.flux2_state_dict_utils import flux2_gguf_conversion_bytes
from invokeai.backend.model_manager.taxonomy import SubModelType
from invokeai.backend.quantization.gguf.ggml_tensor import HOST_DEQUANT_PEAK_COPIES
from tests.backend.model_manager.load.test_flux2_int8_convrot_loader import DENSE, QUANTIZED
from tests.fixtures.loader_seams import admission_cache
from tests.fixtures.quantized_payloads import FUSED_COLS, FUSED_ROWS, fused_ggml

H = 256
QKV = "double_blocks.0.img_attn.qkv.weight"
ADALN = "final_layer.adaLN_modulation.1.weight"
Q8_0_ROW_BYTES = H // 32 * 34  # 32 int8 weights and an fp16 scale per block


def _write_gguf(path) -> None:
    """The Klein-shaped tiny checkpoint: fused qkv and the output adaLN in Q8_0, other matrices BF16, norms F32."""
    rng = torch.Generator().manual_seed(0)
    shapes = {f"{name}.weight": shape for name, shape in QUANTIZED.items()} | DENSE
    writer = gguf.GGUFWriter(str(path), "flux")
    for name, shape in shapes.items():
        data = torch.randn(*shape, generator=rng).numpy()
        if name.endswith("qkv.weight") or name == ADALN:
            stored_as = gguf.GGMLQuantizationType.Q8_0
        elif len(shape) == 2:
            stored_as = gguf.GGMLQuantizationType.BF16
        else:
            stored_as = gguf.GGMLQuantizationType.F32
        raw = quantize(data, stored_as)
        writer.add_tensor(name, raw, raw_shape=raw.shape, raw_dtype=stored_as)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def _expected_request() -> tuple[int, int]:
    """Spelled out from the layout above, not read off the loader."""
    shapes = {f"{name}.weight": shape for name, shape in QUANTIZED.items()} | DENSE
    bf16 = 2
    qkv = 3 * H * H * bf16  # each of img_attn and txt_attn dequantizes once, to bf16
    adaln = 2 * H * H * bf16
    results = 2 * qkv + adaln
    # Q8_0 decode temporaries of the largest tensor in flight, beside everything dequantized so far.
    host = results + HOST_DEQUANT_PEAK_COPIES * qkv
    packed = 0
    for name, shape in shapes.items():
        elements = shape[0] * (shape[1] if len(shape) == 2 else 1)
        if name.endswith("qkv.weight") or name == ADALN:
            packed += shape[0] * Q8_0_ROW_BYTES
        else:
            packed += elements * (bf16 if len(shape) == 2 else 4)
    return packed + host, host


@pytest.mark.parametrize("has_headroom", [False, True], ids=["refused", "exactly-enough"])
def test_the_dequantizing_conversion_is_admitted_before_it_allocates(monkeypatch, tmp_path, has_headroom) -> None:
    path = tmp_path / "flux2.gguf"
    _write_gguf(path)
    cache_bytes, host_bytes = _expected_request()
    available = host_bytes if has_headroom else host_bytes - 1
    requests: list[tuple[int, int]] = []

    def make_room(requested: int, *, host_bytes_needed: int) -> MagicMock:
        requests.append((requested, host_bytes_needed))
        return MagicMock(ram_headroom_satisfied=host_bytes_needed <= available)

    loader = object.__new__(Flux2GGUFCheckpointModel)
    loader._ram_cache = admission_cache(make_room)
    loader._logger = MagicMock()
    loader._torch_device = torch.device("cpu")
    converted = False
    original_convert = flux.convert_flux2_bfl_to_diffusers

    def observe_conversion(sd):
        nonlocal converted
        converted = True
        return original_convert(sd)

    monkeypatch.setattr(flux, "convert_flux2_bfl_to_diffusers", observe_conversion)
    config = Main_GGUF_Flux2_Config.model_construct(path=str(path), name="flux2")

    if has_headroom:
        assert loader._load_model(config, SubModelType.Transformer) is not None
        assert converted
    else:
        with pytest.raises(MemoryError, match="Insufficient host memory"):
            loader._load_model(config, SubModelType.Transformer)
        assert not converted
    assert requests == [(cache_bytes, host_bytes)]


_DENSE_BF16 = FUSED_ROWS * FUSED_COLS * 2


@pytest.mark.parametrize(
    ("key", "stored_as", "stored_bytes", "new_bytes"),
    [
        pytest.param(QKV, gguf.GGMLQuantizationType.BF16, _DENSE_BF16, 0, id="qkv-bf16-is-a-view"),
        pytest.param(QKV, gguf.GGMLQuantizationType.F16, _DENSE_BF16, _DENSE_BF16, id="qkv-f16-is-cast"),
        pytest.param(QKV, gguf.GGMLQuantizationType.F32, 2 * _DENSE_BF16, _DENSE_BF16, id="qkv-f32-is-cast"),
        pytest.param(ADALN, gguf.GGMLQuantizationType.BF16, _DENSE_BF16, _DENSE_BF16, id="adaln-bf16-is-copied"),
        pytest.param(ADALN, gguf.GGMLQuantizationType.F16, _DENSE_BF16, 2 * _DENSE_BF16, id="adaln-f16-cast-and-copy"),
        pytest.param(
            "img_in.weight", gguf.GGMLQuantizationType.Q8_0, FUSED_ROWS * Q8_0_ROW_BYTES, 0, id="renamed-only"
        ),
    ],
)
def test_only_what_the_conversion_allocates_is_requested(key, stored_as, stored_bytes, new_bytes) -> None:
    sd = {key: fused_ggml(stored_as, torch.bfloat16)}

    assert flux2_gguf_conversion_bytes(sd) == (stored_bytes + new_bytes, new_bytes)
