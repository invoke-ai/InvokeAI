import gc
import weakref
from collections.abc import Sequence
from types import SimpleNamespace

import gguf
import numpy as np
import pytest
import torch

from invokeai.backend.model_manager.model_on_disk import ModelOnDisk
from invokeai.backend.quantization.gguf import loaders
from invokeai.backend.quantization.gguf.ggml_tensor import HOST_DEQUANT_PEAK_COPIES, GGMLTensor
from invokeai.backend.quantization.gguf.loaders import (
    WrappedGGUFReader,
    gguf_header_state_dict,
    gguf_sd_loader,
    gguf_tensor_bytes,
    unpack_ggml_at_load,
)
from tests.fixtures.quantized_payloads import (
    q4_cr_marker,
    q8_cr_marker,
    quantize_convrot,
    quantize_convrot_int4,
    write_gguf,
)


def _write_gguf(path, *, orig_shape: Sequence[float] | None) -> None:
    """Write a tiny GGUF holding one F32 tensor stored 2-D as (256, 1536) i.e. torch (1536, 256)."""
    writer = gguf.GGUFWriter(str(path), "krea2")
    stored = np.arange(1536 * 256, dtype=np.float32).reshape(1536, 256)
    writer.add_tensor("first.weight", stored, raw_dtype=gguf.GGMLQuantizationType.F32)
    if orig_shape is not None:
        writer.add_array("comfy.gguf.orig_shape.first.weight", list(orig_shape))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def test_gguf_sd_loader_honors_comfy_orig_shape(tmp_path):
    """ComfyUI reshapes non-2-D tensors before quantizing; the recorded native shape must win."""
    path = tmp_path / "model.gguf"
    _write_gguf(path, orig_shape=(6144, 64))

    sd = gguf_sd_loader(path, compute_dtype=torch.bfloat16)

    assert tuple(sd["first.weight"].shape) == (6144, 64)
    assert tuple(sd["first.weight"].get_dequantized_tensor().shape) == (6144, 64)


def test_gguf_sd_loader_without_orig_shape(tmp_path):
    path = tmp_path / "model.gguf"
    _write_gguf(path, orig_shape=None)

    sd = gguf_sd_loader(path, compute_dtype=torch.bfloat16)

    assert tuple(sd["first.weight"].shape) == (1536, 256)


def test_gguf_sd_loader_rejects_orig_shape_with_wrong_element_count(tmp_path):
    path = tmp_path / "model.gguf"
    _write_gguf(path, orig_shape=(6144, 65))

    with pytest.raises(ValueError, match="different element count"):
        gguf_sd_loader(path, compute_dtype=torch.bfloat16)


@pytest.mark.parametrize(
    "orig_shape",
    [
        pytest.param([2.5, 157286.4], id="non-integral"),
        pytest.param([float("inf")], id="infinite"),
        pytest.param([float("nan"), 64.0], id="nan"),
        pytest.param([-6144.0, -64.0], id="negative"),
    ],
)
def test_gguf_sd_loader_ignores_malformed_orig_shape(tmp_path, orig_shape):
    """Malformed metadata must be ignored with a warning - never truncated to a wrong shape, never raised."""
    path = tmp_path / "model.gguf"
    _write_gguf(path, orig_shape=orig_shape)

    sd = gguf_sd_loader(path, compute_dtype=torch.bfloat16)

    assert tuple(sd["first.weight"].shape) == (1536, 256)


def _q8_cr_layer(name: str, out_features: int = 4, group_size: int = 256, seed: int = 0) -> dict[str, torch.Tensor]:
    """One Q8_CR layer's tensors as ComfyUI-GGUF writes them."""

    torch.manual_seed(seed)
    payload = quantize_convrot(torch.randn(out_features, group_size), group_size=group_size)
    return {f"{name}.weight": payload.codes, f"{name}.weight_scale": payload.scale}


def test_a_q8_cr_layer_loads_as_an_int8_tensorwise_export(tmp_path):
    """The codes, scale and marker come back exactly as a safetensors export holds them -- and a
    GGML-quantized neighbour in the same file, as the converter's mixed plans write one, stays the
    GGMLTensor it was. (The decode itself is driven end to end by the Krea-2 loader tests.)"""
    from invokeai.backend.quantization.int8_convrot import extract_int8_convrot_markers

    path = tmp_path / "model.gguf"
    tensors = _q8_cr_layer("blocks.0.attn.wq")
    write_gguf(
        path,
        {**tensors, "blocks.0.prenorm.scale": torch.ones(256)},
        quant={"blocks.0.attn.wq.weight": q8_cr_marker()},
        q8_0={"blocks.0.mlp.up.weight": torch.randn(4, 64)},
    )

    sd = gguf_sd_loader(path, compute_dtype=torch.float32, convrot="decode")

    weight, scale = sd["blocks.0.attn.wq.weight"], sd["blocks.0.attn.wq.weight_scale"]
    assert not isinstance(weight, GGMLTensor) and torch.equal(weight, tensors["blocks.0.attn.wq.weight"])
    assert not isinstance(scale, GGMLTensor) and torch.equal(scale, tensors["blocks.0.attn.wq.weight_scale"])
    assert extract_int8_convrot_markers(sd) == {"blocks.0.attn.wq": q8_cr_marker()}
    up = sd["blocks.0.mlp.up.weight"]
    assert isinstance(up, GGMLTensor) and up.get_dequantized_tensor().shape == (4, 64)
    assert isinstance(sd["blocks.0.prenorm.scale"], GGMLTensor)


def test_a_q8_cr_file_is_refused_unless_the_caller_decodes_int8(tmp_path):
    """Every loader but the ones wired for int8 would put the codes into a plain Linear."""

    path = tmp_path / "model.gguf"
    write_gguf(path, _q8_cr_layer("blocks.0.attn.wq"), quant={"blocks.0.attn.wq.weight": q8_cr_marker()})

    with pytest.raises(ValueError, match=r"model\.gguf holds 1 ComfyUI-GGUF convrot \(Q8_CR or Q4_CR\)"):
        gguf_sd_loader(path, compute_dtype=torch.float32)


def test_the_header_read_reports_q8_cr_codes_as_i8_without_raising(tmp_path):
    """Identification asks only for shapes, once per candidate config. A format it cannot decode must not
    raise there -- the factory refuses it from the metadata, with its reason -- and nothing is translated."""

    path = tmp_path / "model.gguf"
    write_gguf(path, _q8_cr_layer("proj"), quant={"proj.weight": {"format": "int4_cr", "backing": "w4a4"}})

    sd = gguf_header_state_dict(path, compute_dtype=torch.float32)

    assert isinstance(sd["proj.weight"], GGMLTensor)
    assert sd["proj.weight"]._ggml_quantization_type is gguf.GGMLQuantizationType.I8
    assert "proj.comfy_quant" not in sd


@pytest.mark.parametrize("weight_rotated", [pytest.param(None, id="missing"), pytest.param(False, id="false")])
def test_a_convrot_layer_not_marked_weight_rotated_is_read_unrotated(tmp_path, weight_rotated):
    """Older converters stored the codes unrotated under `convrot: true`; ComfyUI-GGUF's own loader
    runs those without the rotation, and un-rotating them would scramble the weight."""
    from invokeai.backend.quantization.int8_convrot import extract_int8_convrot_markers

    path = tmp_path / "model.gguf"
    marker = q8_cr_marker(weight_rotated=weight_rotated)
    if weight_rotated is None:
        del marker["weight_rotated"]
    write_gguf(path, _q8_cr_layer("proj"), quant={"proj.weight": marker})

    markers = extract_int8_convrot_markers(gguf_sd_loader(path, compute_dtype=torch.float32, convrot="decode"))

    assert markers["proj"]["convrot"] is False
    assert "convrot_groupsize" not in markers["proj"]


def test_an_int8_layers_bias_is_read_as_a_plain_tensor(tmp_path):
    """`Int8ConvrotLinear` casts its bias to the activation dtype, which a GGMLTensor refuses."""

    path = tmp_path / "model.gguf"
    bias = torch.arange(4, dtype=torch.float32)
    write_gguf(path, {**_q8_cr_layer("proj"), "proj.bias": bias}, quant={"proj.weight": q8_cr_marker()})

    sd = gguf_sd_loader(path, compute_dtype=torch.float32, convrot="decode")

    assert not isinstance(sd["proj.bias"], GGMLTensor)
    assert torch.equal(sd["proj.bias"], bias)


@pytest.mark.parametrize(
    ("quant", "tensors", "message"),
    [
        pytest.param(
            {"proj.weight": {"format": "int4_pytorch"}},
            {},
            "quantization 'int4_pytorch', which is not supported",
            id="retired-int4",
        ),
        pytest.param({"proj.weight": "{not json"}, {}, "is not valid quantization JSON", id="malformed-json"),
        pytest.param({"proj": q8_cr_marker()}, {}, "names 'proj', not a weight", id="not-a-weight"),
        pytest.param(
            {"proj.weight": q8_cr_marker()},
            {"proj.weight_scale": None},
            "does not hold.*'proj.weight_scale'",
            id="missing-scale",
        ),
        pytest.param(
            {"proj.weight": q8_cr_marker()},
            {"proj.weight_scale": torch.ones(4, 1, dtype=torch.float16)},
            "'proj.weight_scale' is stored as F16, expected F32",
            id="scale-not-f32",
        ),
    ],
)
def test_a_q8_cr_file_the_decode_cannot_read_is_refused(tmp_path, quant, tensors, message):
    path = tmp_path / "model.gguf"
    layer = {**_q8_cr_layer("proj"), **tensors}
    write_gguf(path, {k: v for k, v in layer.items() if v is not None}, quant=quant)

    with pytest.raises(ValueError, match=message):
        gguf_sd_loader(path, compute_dtype=torch.float32, convrot="decode")


def _q4_cr_layer(name: str, out_features: int = 4, in_features: int = 256, seed: int = 0) -> dict[str, torch.Tensor]:
    """One Q4_CR layer's tensors as ComfyUI-GGUF writes them: packed codes and an F16 scale per row."""
    torch.manual_seed(seed)
    payload = quantize_convrot_int4(torch.randn(out_features, in_features))
    return {f"{name}.weight": payload.packed, f"{name}.weight_scale": payload.scale.view(-1).half()}


def test_a_q4_cr_layer_loads_as_an_int4_tensorwise_export(tmp_path):
    """Packed codes as stored, the scale widened to the fp32 the int4 module holds, and a marker the int4 decode
    reads as rotated: the w4a4 backing has no `weight_rotated` flag and is rotated by definition."""
    from invokeai.backend.quantization.int8_convrot import extract_int8_convrot_markers, marker_layout

    path = tmp_path / "model.gguf"
    tensors = _q4_cr_layer("blocks.0.attn.wq")
    write_gguf(path, tensors, quant={"blocks.0.attn.wq.weight": q4_cr_marker(4, 256)})

    sd = gguf_sd_loader(path, compute_dtype=torch.float32, convrot="decode")

    assert torch.equal(sd["blocks.0.attn.wq.weight"], tensors["blocks.0.attn.wq.weight"])
    scale = sd["blocks.0.attn.wq.weight_scale"]
    assert scale.dtype is torch.float32 and torch.equal(scale, tensors["blocks.0.attn.wq.weight_scale"].float())
    (marker,) = extract_int8_convrot_markers(sd, accept_int4=True).values()
    assert marker_layout(marker).packed_int4 and marker_layout(marker).convrot


@pytest.mark.parametrize(
    ("marker", "tensors", "message"),
    [
        pytest.param(
            q4_cr_marker(4, 512),
            {},
            r"stored as \(4, 128\), which does not hold the packed codes of its declared \(4, 512\)",
            id="orig-shape-mismatch",
        ),
        pytest.param(q4_cr_marker(4, 256, orig_shape=None), {}, "no usable orig_shape", id="no-orig-shape"),
        pytest.param(
            q4_cr_marker(4, 256),
            {"proj.weight_scale": torch.ones(4)},
            "'proj.weight_scale' is stored as F32, expected F16",
            id="scale-not-f16",
        ),
        pytest.param(
            q4_cr_marker(4, 256, backing="w4a16"),
            {},
            "'int4_cr' with backing 'w4a16', which is not supported",
            id="retired-backing",
        ),
        pytest.param(q4_cr_marker(4, 256, sym=False), {}, "sym=False.*only symmetric", id="asymmetric"),
        pytest.param(
            q4_cr_marker(4, 256, weight_rotated=False), {}, "weight_rotated=False.*pre-rotated", id="unrotated"
        ),
        pytest.param(q4_cr_marker(4, 256, convrot_groupsize=None), {}, "no usable convrot_groupsize", id="no-group"),
        pytest.param('"int4_cr"', {}, "is not a quantization object", id="not-an-object"),
    ],
)
def test_a_q4_cr_file_the_decode_cannot_read_is_refused(tmp_path, marker, tensors, message):
    path = tmp_path / "model.gguf"
    write_gguf(path, {**_q4_cr_layer("proj"), **tensors}, quant={"proj.weight": marker})

    with pytest.raises(ValueError, match=message):
        gguf_sd_loader(path, compute_dtype=torch.float32, convrot="decode")


def test_keep_reads_only_the_tensors_it_selects(tmp_path):
    """A loader that drops part of a file -- the connectors bundled beside a transformer, a tokenizer packed
    into an encoder -- never holds it: what `keep` refuses is not in the state dict at all."""
    path = tmp_path / "model.gguf"
    write_gguf(
        path,
        {"blocks.0.proj.weight": torch.ones(4, 32), "connector.registers": torch.ones(4, 32)},
        q8_0={"connector.attn.weight": torch.randn(4, 64)},
    )

    sd = gguf_sd_loader(path, compute_dtype=torch.float32, keep=lambda name: not name.startswith("connector."))

    assert set(sd) == {"blocks.0.proj.weight"}


def _write_tagged(path, metadata: dict[str, int]) -> None:
    """One F32 tensor, plus `metadata` as uint64 entries."""
    writer = gguf.GGUFWriter(str(path), "cosmos")
    for key, value in metadata.items():
        writer.add_uint64(key, value)
    writer.add_tensor("blocks.0.proj.weight", np.ones((4, 32), dtype=np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def _write_mixed_gguf(path) -> None:
    """One tensor of each storage the releases use: F32, F16, BF16, Q8_0, a K-quant, and a tensor stored flat
    with its native shape in ``comfy.gguf.orig_shape``."""
    rng = np.random.default_rng(0)
    writer = gguf.GGUFWriter(str(path), "flux")
    writer.add_tensor("norm.weight", rng.standard_normal(64).astype(np.float32))
    writer.add_tensor("gate.weight", rng.standard_normal((8, 64)).astype(np.float16))
    bf16 = gguf.quants.quantize(rng.standard_normal((8, 64)).astype(np.float32), gguf.GGMLQuantizationType.BF16)
    writer.add_tensor("proj.bias", bf16, raw_shape=bf16.shape, raw_dtype=gguf.GGMLQuantizationType.BF16)
    q8 = gguf.quants.quantize(rng.standard_normal((16, 64)).astype(np.float32), gguf.GGMLQuantizationType.Q8_0)
    writer.add_tensor("proj.weight", q8, raw_shape=q8.shape, raw_dtype=gguf.GGMLQuantizationType.Q8_0)
    q4k = rng.integers(0, 256, size=(4, 144), dtype=np.uint8)
    writer.add_tensor("attn.weight", q4k, raw_shape=q4k.shape, raw_dtype=gguf.GGMLQuantizationType.Q4_K)
    writer.add_tensor("embedding", rng.standard_normal(96).astype(np.float32))
    writer.add_array("comfy.gguf.orig_shape.embedding", [1, 96])
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def _write_with_stale_header_copies(path) -> None:
    """Laid out as vanes430's Anima-2.9B GGUFs are: the header's values repeated as metadata, and not all of them
    right (that file's copied `GGUF.kv_count` is 3, its header's 6)."""
    _write_tagged(path, {"GGUF.version": 3, "GGUF.tensor_count": 7, "GGUF.kv_count": 99})


def test_a_file_repeating_the_header_as_metadata_is_read_by_its_header(tmp_path):
    """gguf-py refuses such a file over the name clash, which left it unidentifiable: it could be neither
    installed nor refused with a reason."""
    path = tmp_path / "model.gguf"
    _write_with_stale_header_copies(path)

    sd = gguf_sd_loader(path, compute_dtype=torch.float32)

    assert set(sd) == {"blocks.0.proj.weight"}
    assert torch.equal(sd["blocks.0.proj.weight"].get_dequantized_tensor(), torch.ones(4, 32))
    with WrappedGGUFReader(path) as reader:
        assert reader.fields["GGUF.tensor_count"].contents() == 1


class _Unreachable:
    def __init__(self, *_args, **_kwargs) -> None:
        raise AssertionError("the file fell back to the tolerant reader")


def test_any_other_file_is_read_by_gguf_py_alone(tmp_path, monkeypatch):
    """The tolerant reader overrides a private gguf-py method, so only the files it exists for may reach it: a
    gguf-py release that changes the method must not break every GGUF."""
    monkeypatch.setattr(loaders, "_HeaderTolerantGGUFReader", _Unreachable)
    path = tmp_path / "model.gguf"
    _write_tagged(path, {"general.parameter_count": 128})

    assert set(gguf_sd_loader(path, compute_dtype=torch.float32)) == {"blocks.0.proj.weight"}
    assert set(gguf_tensor_bytes(path)) == {"blocks.0.proj.weight"}


def test_another_repeated_metadata_key_is_still_refused(tmp_path, monkeypatch):
    """Only a repeated header field reaches the tolerant reader; a file that names one of its own entries twice
    is malformed, and gguf-py's refusal stands."""
    monkeypatch.setattr(loaders, "_HeaderTolerantGGUFReader", _Unreachable)
    path = tmp_path / "model.gguf"
    _write_tagged(path, {"general.aaaa": 1, "general.bbbb": 2})
    path.write_bytes(path.read_bytes().replace(b"general.bbbb", b"general.aaaa"))

    with pytest.raises(KeyError, match="Duplicate general.aaaa"):
        gguf_sd_loader(path, compute_dtype=torch.float32)


def test_tensor_sizes_come_from_the_header_and_release_the_file(tmp_path):
    """Read without a full collection, so nothing may keep the memory map: on Windows a mapped file cannot be
    deleted."""
    path = tmp_path / "model.gguf"
    _write_with_stale_header_copies(path)

    assert gguf_tensor_bytes(path) == {"blocks.0.proj.weight": 4 * 32 * 4}
    path.unlink()


def test_the_header_state_dict_is_the_full_read_without_the_data(tmp_path):
    """Identification probes the header version. Every candidate config reads names, shapes and quantization
    types off it, so each tensor has to look exactly as the full read's does -- packed and logical shape, storage
    dtype, type -- while holding nothing."""
    path = tmp_path / "model.gguf"
    _write_mixed_gguf(path)

    full = gguf_sd_loader(path, compute_dtype=torch.float32)
    header = gguf_header_state_dict(path, compute_dtype=torch.float32)

    assert header.keys() == full.keys()
    for name, read in full.items():
        probed = header[name]
        assert isinstance(probed, GGMLTensor) and isinstance(read, GGMLTensor), name
        assert probed.quantized_data.is_meta, name
        assert probed._ggml_quantization_type == read._ggml_quantization_type, name
        assert probed.tensor_shape == read.tensor_shape, name
        assert probed.quantized_data.shape == read.quantized_data.shape, name
        assert probed.quantized_data.dtype == read.quantized_data.dtype, name
        assert probed.compute_dtype == read.compute_dtype, name
    assert header["embedding"].shape == (1, 96)


def test_identification_reads_only_the_header(tmp_path):
    """The install probes every file once per candidate config; for a GGUF that must not copy its tensors."""
    path = tmp_path / "model.gguf"
    _write_mixed_gguf(path)

    sd = ModelOnDisk(path).load_state_dict()

    assert sd and all(isinstance(value, GGMLTensor) and value.quantized_data.is_meta for value in sd.values())


def _quantized_embedding(qtype: gguf.GGMLQuantizationType, rows: int = 37, width: int = 512) -> GGMLTensor:
    """Random blocks of `qtype` for a (rows, width) embedding; scales may decode to NaN, compared as such."""
    block_size, type_size = gguf.GGML_QUANT_SIZES[qtype]
    raw = np.random.default_rng(0).integers(0, 256, size=(rows, width // block_size * type_size), dtype=np.uint8)
    return GGMLTensor(
        torch.from_numpy(raw),
        ggml_quantization_type=qtype,
        tensor_shape=torch.Size((rows, width)),
        compute_dtype=torch.bfloat16,
    )


@pytest.mark.parametrize(
    ("budget", "expected_sizes"),
    [(511, [512] * 37), (3 * 512, [3 * 512] * 12 + [512]), (37 * 512, [37 * 512])],
    ids=["wide-row", "short-tail", "single-slice"],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "qtype",
    [gguf.GGMLQuantizationType.Q8_0, gguf.GGMLQuantizationType.Q6_K, gguf.GGMLQuantizationType.IQ4_NL],
    ids=lambda qtype: qtype.name,
)
def test_unpack_decodes_bounded_rows_bit_exactly(monkeypatch, qtype, dtype, budget, expected_sizes):
    # A row wider than the budget still decodes whole; 37 rows also gives a short final slice.
    monkeypatch.setattr(loaders, "_UNPACK_CHUNK_ELEMENTS", budget)
    weight = _quantized_embedding(qtype)
    weight.compute_dtype = dtype
    expected = weight.get_dequantized_tensor()
    decoded = []
    real_decode = GGMLTensor.get_dequantized_tensor

    def record_rows(tensor):
        result = real_decode(tensor)
        decoded.append((result.numel(), result.data_ptr()))
        return result

    monkeypatch.setattr(GGMLTensor, "get_dequantized_tensor", record_rows)
    result = loaders.unpack_ggml_tensor(weight)

    assert [size for size, _ in decoded] == expected_sizes
    if len(decoded) == 1:
        # A single decode already owns the whole output. A second destination doubles its live storage.
        assert result.data_ptr() == decoded[0][1]
    assert result.shape == expected.shape
    assert result.dtype == dtype
    assert result.device == weight.quantized_data.device
    # Compare bytes so NaNs, their payloads, and signed zeros must match exactly.
    assert torch.equal(result.view(torch.uint8), expected.view(torch.uint8))


@pytest.mark.parametrize(
    "qtype",
    [
        gguf.GGMLQuantizationType.Q4_0,
        gguf.GGMLQuantizationType.Q8_0,
        gguf.GGMLQuantizationType.Q4_K,
        gguf.GGMLQuantizationType.Q5_K,
        gguf.GGMLQuantizationType.Q6_K,
        # No torch kernel: decoded by gguf's numpy reader.
        gguf.GGMLQuantizationType.IQ4_NL,
    ],
    ids=lambda qtype: qtype.name,
)
def test_a_quantized_tensor_unpacked_in_row_slices_holds_what_the_whole_decodes_to(monkeypatch, qtype):
    """An embedding is read by index, so it is unpacked at load -- three rows per slice here, over 37, so the last
    slice is short. No decode is wider than a slice, which is what bounds the kernels' temporaries; and as GGML
    blocks never cross a row, the result is bit for bit the whole tensor's decode."""
    monkeypatch.setattr(loaders, "_UNPACK_CHUNK_ELEMENTS", 3 * 512)
    weight = _quantized_embedding(qtype)
    expected = weight.get_dequantized_tensor()
    decoded: list[int] = []
    real_decode = GGMLTensor.get_dequantized_tensor

    def recording(tensor: GGMLTensor) -> torch.Tensor:
        result = real_decode(tensor)
        decoded.append(result.numel())
        return result

    monkeypatch.setattr(GGMLTensor, "get_dequantized_tensor", recording)
    sd = {"embed.weight": weight}

    unpack_ggml_at_load(sd, torch.nn.Embedding(37, 512, device="meta"), (), lambda _bytes, **_kwargs: None)

    assert decoded == [3 * 512] * 12 + [512]
    assert type(sd["embed.weight"]) is torch.Tensor
    torch.testing.assert_close(sd["embed.weight"], expected, rtol=0, atol=0, equal_nan=True)


def test_unpacking_a_quantized_tensor_reserves_one_slice_of_temporaries_not_the_whole(monkeypatch):
    """The decode kernels' temporaries run to several times what they decode. Held for a whole 2 GB
    embedding that is ~8 GB beside the model; held for one slice it is bounded by the slice. The packed
    original stays alive until its result lands, so it is in flight too."""
    monkeypatch.setattr(loaders, "_UNPACK_CHUNK_ELEMENTS", 3 * 512)
    weight = _quantized_embedding(gguf.GGMLQuantizationType.Q4_K)
    packed = weight.quantized_data.nbytes
    reserved: list[tuple[int, dict[str, int]]] = []

    def reserve(bytes_needed: int, **kwargs: int) -> None:
        reserved.append((bytes_needed, kwargs))

    unpack_ggml_at_load({"embed.weight": weight}, torch.nn.Embedding(37, 512, device="meta"), (), reserve)

    result = 37 * 512 * torch.bfloat16.itemsize
    scratch = HOST_DEQUANT_PEAK_COPIES * 3 * 512 * torch.bfloat16.itemsize
    assert reserved == [(result + packed + scratch, {"host_bytes_needed": result + scratch})]


def test_bf16_view_does_not_reserve_incremental_host_bytes():
    """A BF16 GGUF tensor with BF16 compute dtype is unpacked as a view, not a host copy."""
    weight = _quantized_embedding(gguf.GGMLQuantizationType.BF16)
    reserved: list[tuple[int, dict[str, int]]] = []

    def reserve(bytes_needed: int, **kwargs: int) -> None:
        reserved.append((bytes_needed, kwargs))

    sd = {"embed.weight": weight}
    unpack_ggml_at_load(sd, torch.nn.Embedding(37, 512, device="meta"), (), reserve)

    packed = weight.quantized_data.nbytes
    result = 37 * 512 * torch.bfloat16.itemsize
    assert reserved == [(result + packed, {"host_bytes_needed": 0})]
    unpacked = sd["embed.weight"]
    assert unpacked.dtype == torch.bfloat16
    assert unpacked.shape == (37, 512)
    assert unpacked.untyped_storage().data_ptr() == weight.quantized_data.untyped_storage().data_ptr()


@pytest.mark.parametrize(
    ("qtype", "dtype"),
    [
        pytest.param(gguf.GGMLQuantizationType.F16, torch.float16, id="f16"),
        pytest.param(gguf.GGMLQuantizationType.F32, torch.float32, id="f32"),
    ],
)
def test_same_dtype_unpacked_tensor_aliases_storage_without_incremental_host_bytes(qtype, dtype):
    elements = 37 * 512
    weight = GGMLTensor(
        torch.arange(elements, dtype=dtype).reshape(37, 512),
        ggml_quantization_type=qtype,
        tensor_shape=torch.Size((37, 512)),
        compute_dtype=dtype,
    )
    reserved: list[tuple[int, dict[str, int]]] = []

    def reserve(bytes_needed: int, **kwargs: int) -> None:
        reserved.append((bytes_needed, kwargs))

    sd = {"embed.weight": weight}
    unpack_ggml_at_load(sd, torch.nn.Embedding(37, 512, device="meta"), (), reserve)

    assert sd["embed.weight"].data_ptr() == weight.quantized_data.data_ptr()
    assert reserved == [(elements * dtype.itemsize * 2, {"host_bytes_needed": 0})]


def test_dtype_conversion_reserves_the_new_output_bytes():
    elements = 37 * 512
    weight = GGMLTensor(
        torch.arange(elements, dtype=torch.float16).reshape(37, 512),
        ggml_quantization_type=gguf.GGMLQuantizationType.F16,
        tensor_shape=torch.Size((37, 512)),
        compute_dtype=torch.float32,
    )
    reserved: list[tuple[int, dict[str, int]]] = []

    def reserve(bytes_needed: int, **kwargs: int) -> None:
        reserved.append((bytes_needed, kwargs))

    sd = {"embed.weight": weight}
    unpack_ggml_at_load(sd, torch.nn.Embedding(37, 512, device="meta"), (), reserve)

    assert sd["embed.weight"].dtype is torch.float32
    assert sd["embed.weight"].data_ptr() != weight.quantized_data.data_ptr()
    assert reserved == [
        (elements * (torch.float16.itemsize + torch.float32.itemsize), {"host_bytes_needed": elements * 4})
    ]


def test_many_f16_gguf_tensors_only_need_one_bf16_output_headroom(tmp_path):
    path = tmp_path / "model.gguf"
    tensors = {f"tensor.{i}": torch.arange(8, dtype=torch.float16) + i for i in range(32)}
    write_gguf(path, tensors)
    sd = gguf_sd_loader(path, compute_dtype=torch.bfloat16)
    output_bytes = tensors["tensor.0"].numel() * torch.bfloat16.itemsize
    reserved: list[tuple[int, int]] = []

    def reserve(_reserved_bytes: int, *, host_bytes_needed: int):
        reserved.append((_reserved_bytes, host_bytes_needed))
        return SimpleNamespace(ram_headroom_satisfied=host_bytes_needed <= output_bytes)

    unpack_ggml_at_load(sd, torch.nn.Embedding(8, 1, device="meta"), (), reserve)

    assert reserved[0][1] == output_bytes
    assert all(value.dtype is torch.bfloat16 for value in sd.values())
    for name, tensor in tensors.items():
        torch.testing.assert_close(sd[name], tensor.to(torch.bfloat16))


def test_shared_gguf_source_storage_is_released_after_last_alias():
    elements = 8
    source = torch.arange(elements * 2, dtype=torch.float16)
    other_source = torch.arange(elements * 2, dtype=torch.float16)
    first = GGMLTensor(
        source[:elements],
        ggml_quantization_type=gguf.GGMLQuantizationType.F16,
        tensor_shape=torch.Size((elements,)),
        compute_dtype=torch.bfloat16,
    )
    second = GGMLTensor(
        source[:elements],
        ggml_quantization_type=gguf.GGMLQuantizationType.F16,
        tensor_shape=torch.Size((elements,)),
        compute_dtype=torch.bfloat16,
    )
    third = GGMLTensor(
        other_source[:elements],
        ggml_quantization_type=gguf.GGMLQuantizationType.F16,
        tensor_shape=torch.Size((elements,)),
        compute_dtype=torch.bfloat16,
    )
    reserved: list[tuple[int, int]] = []

    def reserve(_reserved_bytes: int, *, host_bytes_needed: int):
        reserved.append((_reserved_bytes, host_bytes_needed))
        return SimpleNamespace(ram_headroom_satisfied=True)

    sd = {"first": first, "second": second, "third": third}
    del first, second, third, source, other_source
    unpack_ggml_at_load(sd, torch.nn.Embedding(elements, 1, device="meta"), (), reserve)

    output_bytes = elements * torch.bfloat16.itemsize
    assert reserved == [(output_bytes * 3 + output_bytes, output_bytes * 2)]
    assert all(value.dtype is torch.bfloat16 for value in sd.values())


def test_a_packed_linear_that_stays_packed_requests_no_incremental_host_bytes():
    weight = _quantized_embedding(gguf.GGMLQuantizationType.Q4_K)
    reserved: list[tuple[int, dict[str, int]]] = []

    def reserve(bytes_needed: int, **kwargs: int) -> None:
        reserved.append((bytes_needed, kwargs))

    model = torch.nn.Module()
    model.add_module("lin", torch.nn.Linear(512, 37, device="meta", bias=False))
    unpack_ggml_at_load({"lin.weight": weight}, model, (), reserve)

    assert reserved == [(weight.quantized_data.nbytes, {"host_bytes_needed": 0})]


def test_failed_ram_admission_stops_before_unpacking(monkeypatch):
    weight = _quantized_embedding(gguf.GGMLQuantizationType.Q4_K)
    monkeypatch.setattr(
        GGMLTensor,
        "get_dequantized_tensor",
        lambda _weight: pytest.fail("unpacking must not start after failed RAM admission"),
    )

    with pytest.raises(MemoryError, match="host memory"):
        unpack_ggml_at_load(
            {"embed.weight": weight},
            torch.nn.Embedding(37, 512, device="meta"),
            (),
            lambda _bytes, **_kwargs: SimpleNamespace(ram_headroom_satisfied=False),
        )


def _tensor_names_through_reader(path):
    # A function of its own: like the callers of `WrappedGGUFReader`, the name `reader` ends when it returns.
    with WrappedGGUFReader(path) as reader:
        return [tensor.name for tensor in reader.tensors]


@pytest.mark.parametrize("probe", ["header_read", "metadata", "state_dict", "reader"])
def test_a_probed_gguf_is_free_to_delete_at_once(tmp_path, monkeypatch, probe):
    """Installing a model deletes or moves the file right after identification, and Windows refuses that while
    it is still mapped. The map must be released by reference count, not by a later collection.

    The map's death is asserted directly as well, since POSIX renames and deletes a mapped file without complaint."""
    path = tmp_path / "model.gguf"
    write_gguf(path, {"proj.weight": torch.ones(4, 32)}, metadata={"general.name": "probe"})

    maps: list[weakref.ref] = []
    original_init = gguf.GGUFReader.__init__

    def init_and_track_the_map(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        maps.append(weakref.ref(self.data))

    monkeypatch.setattr(gguf.GGUFReader, "__init__", init_and_track_the_map)

    gc.disable()
    try:
        if probe == "header_read":
            gguf_header_state_dict(path, compute_dtype=torch.float32)
        elif probe == "metadata":
            assert ModelOnDisk(path).metadata()["general.name"] == "probe"
        elif probe == "state_dict":
            assert "proj.weight" in ModelOnDisk(path).load_state_dict()
        else:
            _tensor_names_through_reader(path)
        assert maps
        assert all(ref() is None for ref in maps)
        path.rename(tmp_path / "moved.gguf")
        (tmp_path / "moved.gguf").unlink()
    finally:
        gc.enable()
