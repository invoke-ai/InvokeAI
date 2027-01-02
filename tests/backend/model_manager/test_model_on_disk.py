"""The header readers identification and loaders use instead of reading a model's tensors."""

import builtins
import json
from pathlib import Path
from unittest.mock import Mock

import gguf
import pytest
import torch
from safetensors import SafetensorError, safe_open
from safetensors.torch import save_file

from invokeai.backend.model_manager.model_on_disk import (
    SAFETENSORS_DTYPES,
    ModelOnDisk,
    read_safetensors_header,
    read_safetensors_index,
    read_shard_index_weight_map,
    safetensors_meta_state_dict,
    safetensors_payload_bytes,
)
from tests.backend.model_manager.load.state_dicts.utils import write_header_only_safetensors
from tests.fixtures.nested_json import JSON_NESTED_TOO_DEEP
from tests.fixtures.safetensors_files import record_reads


def test_gguf_metadata_keeps_scalar_fields_with_their_types_and_leaves_arrays_out(tmp_path: Path) -> None:
    """The Wan UMT5 config reads ``t5encoder.block_count`` and the tokenizer's ids and flags from here;
    with strings only, every real UMT5 GGUF would be refused at install as incomplete. Arrays stay out:
    a tokenizer vocabulary is hundreds of thousands of entries, cached for the whole identification."""
    path = tmp_path / "encoder.gguf"
    writer = gguf.GGUFWriter(str(path), "t5encoder")
    writer.add_uint32("t5encoder.block_count", 24)
    writer.add_bool("tokenizer.ggml.add_eos_token", True)
    writer.add_string("tokenizer.ggml.model", "t5")
    writer.add_token_list(["<pad>", "</s>", "<unk>"])
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    metadata = ModelOnDisk(path).metadata()

    assert metadata["general.architecture"] == "t5encoder"
    assert metadata["tokenizer.ggml.model"] == "t5"
    assert metadata["t5encoder.block_count"] == 24 and type(metadata["t5encoder.block_count"]) is int
    assert metadata["tokenizer.ggml.add_eos_token"] is True
    assert "tokenizer.ggml.tokens" not in metadata


def test_a_safetensors_dtype_without_a_torch_dtype_is_refused_by_name(tmp_path: Path) -> None:
    """A sub-byte format's header counts 4-bit elements, so there is no meta tensor to build for it. The refusal has to
    name the tensor and the dtype, not surface as a bare ``KeyError`` out of a loader."""
    header = json.dumps({"layer.weight": {"dtype": "F4", "shape": [4], "data_offsets": [0, 2]}}).encode()
    path = tmp_path / "packed.safetensors"
    path.write_bytes(len(header).to_bytes(8, "little") + header + bytes(2))

    with pytest.raises(ValueError, match=r"'layer\.weight' as F4"):
        safetensors_meta_state_dict(path)


def test_identification_placeholders_an_f4_tensor_instead_of_loading_the_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One F4 tensor must not send identification to `load_file`, which memory-maps the whole file and holds it for
    the whole probe. The placeholder matches what `load_file` would return: `float4_e2m1fn_x2`, last dimension
    halved from the header's 4-bit element count."""
    if not hasattr(torch, "float4_e2m1fn_x2"):
        pytest.skip("torch build has no float4_e2m1fn_x2")
    path = tmp_path / "f4.safetensors"
    save_file(
        {
            "some.block.0.weight": torch.zeros(4, 4),
            "packed.weight": torch.zeros(4, 8, dtype=torch.uint8).view(torch.float4_e2m1fn_x2),
        },
        path,
    )

    def forbidden_load_file(*args: object, **kwargs: object) -> None:
        raise AssertionError("identification loaded the whole file")

    monkeypatch.setattr("safetensors.torch.load_file", forbidden_load_file)
    state_dict = ModelOnDisk(path).load_state_dict()

    assert state_dict["some.block.0.weight"].device.type == "meta"
    packed = state_dict["packed.weight"]
    assert packed.device.type == "meta"
    assert packed.dtype == torch.float4_e2m1fn_x2
    assert packed.shape == (4, 8)


def test_identification_placeholders_an_f6_tensor_instead_of_loading_the_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F6 has no torch dtype at all, so the placeholder is a `uint8` meta tensor of the header shape: the entry
    stays present for identification probes and the file is never mapped."""
    header = json.dumps(
        {
            "some.block.0.weight": {"dtype": "F32", "shape": [4, 4], "data_offsets": [0, 64]},
            "packed.weight": {"dtype": "F6_E3M2", "shape": [4], "data_offsets": [64, 67]},
        }
    ).encode()
    path = tmp_path / "f6.safetensors"
    path.write_bytes(len(header).to_bytes(8, "little") + header + bytes(67))

    def forbidden_load_file(*args: object, **kwargs: object) -> None:
        raise AssertionError("identification loaded the whole file")

    monkeypatch.setattr("safetensors.torch.load_file", forbidden_load_file)
    state_dict = ModelOnDisk(path).load_state_dict()

    assert state_dict["some.block.0.weight"].device.type == "meta"
    packed = state_dict["packed.weight"]
    assert packed.device.type == "meta"
    assert packed.dtype == torch.uint8
    assert packed.shape == (4,)


def test_index_keeps_packed_and_empty_tensor_keys_and_string_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "packed.safetensors"
    header = json.dumps(
        {
            "packed6.weight": {"dtype": "F6_E3M2", "shape": [4], "data_offsets": [1, 4]},
            "empty": {"dtype": "F32", "shape": [0], "data_offsets": [1, 1]},
            "packed4.weight": {"dtype": "F4", "shape": [2], "data_offsets": [0, 1]},
            "packed6_alt.weight": ["F6_E2M3", [4], [4, 7]],
            "scale": {"dtype": "F8_E8M0", "shape": [], "data_offsets": [7, 8]},
            "__metadata__": {"hint": "模型"},
        }
    ).encode("utf-8")
    path.write_bytes(len(header).to_bytes(8, "little") + header + bytes(8))

    log = record_reads(monkeypatch, "invokeai.backend.model_manager.model_on_disk")
    with safe_open(path, framework="pt") as native:
        entries, metadata = read_safetensors_index(path)
        assert (
            set(entries)
            == set(native.keys())
            == {"packed6.weight", "packed6_alt.weight", "packed4.weight", "empty", "scale"}
        )
        assert metadata == native.metadata() == {"hint": "模型"}
    model = ModelOnDisk(path)
    assert model.metadata() == {"hint": "模型"}
    assert model.metadata_read_error() is None
    assert log.backends == []


@pytest.mark.parametrize(
    ("header", "metadata", "error"),
    [
        (b"{}", None, "AssertionError: "),
        (b'{"__metadata__": null}', None, "AssertionError: "),
        (b'{"__metadata__": {}}', {}, None),
        (b'{"__metadata__": {"hint": "first", "hint": "last"}}', {"hint": "last"}, None),
    ],
    ids=["missing", "null", "empty", "duplicate-metadata-entry"],
)
def test_metadata_preserves_native_map_semantics(
    tmp_path: Path, header: bytes, metadata: dict[str, str] | None, error: str | None
) -> None:
    path = tmp_path / "tensor.safetensors"
    path.write_bytes(len(header).to_bytes(8, "little") + header)

    with safe_open(path, framework="pt") as native:
        assert native.metadata() == metadata

    model = ModelOnDisk(path)
    assert model.metadata() == (metadata or {})
    assert model.metadata_read_error() == error


def test_repeated_tensor_name_uses_the_last_layout_without_losing_metadata(tmp_path: Path) -> None:
    path = tmp_path / "repeated.safetensors"
    header = (
        b'{"x":["U8",[2],[0,2]],"__metadata__":{"hint":"keep"},'
        b'"x":{"dtype":"U8","shape":[1],"data_offsets":[0,1],"extra":1,"extra":2}}'
    )
    path.write_bytes(len(header).to_bytes(8, "little") + header + b"1")

    entries, metadata = read_safetensors_index(path)
    with safe_open(path, framework="pt") as native:
        assert list(entries) == native.keys() == ["x"]
        assert entries["x"]["shape"] == native.get_slice("x").get_shape() == [1]
        assert metadata == native.metadata() == {"hint": "keep"}


@pytest.mark.parametrize(
    "header",
    [
        b'{"x":{},"x":["U8",[0],[0,0]]}',
        b'{"x":["U8",[-1],[0,0]],"x":["U8",[0],[0,0]]}',
        b'{"x":{"dtype":"F32","dtype":"U8","shape":[0],"data_offsets":[0,0]}}',
        b'{"x":{"dtype":"U8","shape":[1],"shape":[0],"data_offsets":[0,0]}}',
        b'{"x":{"dtype":"U8","shape":[0],"data_offsets":[1,2],"data_offsets":[0,0]}}',
        b'{"__metadata__":null,"__metadata__":{}}',
        b'{"__metadata__":{"hint":1,"hint":"last"}}',
        b'{"x":["U8",[-0],[0,0]]}',
        b'{"x":{"dtype":"U8","shape":[0],"data_offsets":[0,0],"extra":NaN}}',
        b'{"x":{"dtype":"U8","shape":[0],"data_offsets":[0,0],"extra":Infinity}}',
        b'{"x":{"dtype":"U8","shape":[0],"data_offsets":[0,0],"extra":1e999}}',
        rb'{"\ud800":["U8",[0],[0,0]]}',
        rb'{"x":{"dtype":"U8","shape":[0],"data_offsets":[0,0],"extra":"\ud800"}}',
        b'{"x":["U8",[0],[0,0],1]}',
        b"[]",
        b'{"x":{"dtype":"U8","shape":[0],"data_offsets":[0,0],"extra":' + b"[" * 10_000 + b"]" * 10_000 + b"}}",
        b'{"\xff":["U8",[0],[0,0]]}',
    ],
    ids=[
        "missing-fields",
        "invalid-shape",
        "dtype",
        "shape",
        "offsets",
        "metadata",
        "metadata-type",
        "negative-zero",
        "nan",
        "infinity",
        "float-overflow",
        "surrogate-key",
        "surrogate-extra",
        "long-descriptor",
        "non-object",
        "excessive-nesting",
        "invalid-utf8",
    ],
)
def test_index_rejects_malformed_headers_like_safetensors(tmp_path: Path, header: bytes) -> None:
    path = tmp_path / "invalid.safetensors"
    path.write_bytes(len(header).to_bytes(8, "little") + header)

    with pytest.raises(SafetensorError), safe_open(path, framework="pt"):
        pass
    with pytest.raises(SafetensorError):
        read_safetensors_index(path)


@pytest.mark.parametrize(
    ("metadata", "dtype", "shape", "offsets", "payload"),
    [
        ({"hint": 1}, "U8", [1], [0, 1], 1),
        ({"hint": "\ud800"}, "U8", [1], [0, 1], 1),
        ({"hint": "value"}, "unknown", [1], [0, 1], 1),
        ({"hint": "value"}, "U8", [True], [0, 1], 1),
        ({"hint": "value"}, "U8", [-1], [0, 1], 1),
        ({"hint": "value"}, "U8", [2**63, 2, 0], [0, 0], 0),
        ({"hint": "value"}, "F4", [1], [0, 0], 0),
        ({"hint": "value"}, "U8", [1], [False, 1], 1),
        ({"hint": "value"}, "U8", [1], [1, 2], 2),
        ({"hint": "value"}, "U8", [1], [0, 2], 2),
        ({"hint": "value"}, "U8", [2], [0, 2], 1),
        ({"hint": "value"}, "U8", [1], [0, 1], 2),
    ],
    ids=[
        "metadata-type",
        "metadata-surrogate",
        "unknown-dtype",
        "boolean-dimension",
        "negative-dimension",
        "shape-overflow",
        "sub-byte-misalignment",
        "boolean-offset",
        "payload-gap",
        "shape-size-mismatch",
        "truncated-payload",
        "trailing-payload",
    ],
)
def test_unreadable_safetensors_index_does_not_expose_metadata(
    tmp_path: Path, metadata: object, dtype: str, shape: list[int], offsets: list[int], payload: int
) -> None:
    path = tmp_path / "invalid.safetensors"
    header = json.dumps(
        {"x": {"dtype": dtype, "shape": shape, "data_offsets": offsets}, "__metadata__": metadata}
    ).encode("utf-8")
    path.write_bytes(len(header).to_bytes(8, "little") + header + bytes(payload))

    with pytest.raises(SafetensorError), safe_open(path, framework="pt"):
        pass
    with pytest.raises(SafetensorError):
        read_safetensors_index(path)
    model = ModelOnDisk(path)
    assert model.metadata() == {}
    assert (model.metadata_read_error() or "").startswith("SafetensorError:")


def test_single_file_sdnq_dispatch_requires_a_complete_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "paired.safetensors"
    save_file({"layer.weight": torch.zeros(2, dtype=torch.uint8), "layer.scale": torch.ones(1)}, path)
    loader = Mock(return_value={"decoded": torch.ones(1)})
    monkeypatch.setattr("invokeai.backend.model_manager.model_on_disk.sdnq_sd_loader", loader)
    log = record_reads(monkeypatch, "invokeai.backend.model_manager.model_on_disk")

    assert "decoded" in ModelOnDisk(path).load_state_dict()
    path.write_bytes(path.read_bytes()[:-1])

    assert ModelOnDisk(path).load_state_dict()["layer.weight"].is_meta
    assert log.backends == []


def test_the_index_refuses_overlapping_tensors_of_valid_individual_sizes(tmp_path: Path) -> None:
    path = tmp_path / "overlap.safetensors"
    header = b'{"a": {"dtype": "U8", "shape": [1], "data_offsets": [0, 1]}, "b": ["U8", [1], [0, 1]]}'
    path.write_bytes(len(header).to_bytes(8, "little") + header + b"\0")

    with pytest.raises(SafetensorError), safe_open(path, framework="pt"):
        pass
    with pytest.raises(SafetensorError, match="offsets"):
        read_safetensors_index(path)


def _torch_dtypes() -> list[torch.dtype]:
    return sorted({value for value in vars(torch).values() if isinstance(value, torch.dtype)}, key=str)


@pytest.mark.parametrize("dtype", _torch_dtypes(), ids=str)
def test_every_dtype_safetensors_writes_reads_back_from_the_header(tmp_path: Path, dtype: torch.dtype) -> None:
    """The single-file loaders read through the header, so a dtype `safetensors` writes but the header table lacks
    fails a checkpoint the full `load_file` reads -- at generation, after identification has installed it through its
    fallback. Asked of safetensors itself rather than a list, so a dtype it gains is covered too. The sub-byte formats
    are the one exception, refused by name: their header shapes count elements no torch dtype stores one by one."""
    path = tmp_path / "tensor.safetensors"
    try:
        save_file({"tensor": torch.zeros(2, 3, dtype=dtype)}, str(path))
    except Exception:
        # Never for a dtype the table maps: a platform that cannot write it must not turn its coverage into a skip.
        if dtype in SAFETENSORS_DTYPES.values():
            raise
        pytest.skip(f"safetensors or torch cannot write {dtype}")

    stored_as = read_safetensors_header(path)["tensor"]["dtype"]
    assert read_safetensors_index(path)[0]["tensor"]["dtype"] == stored_as
    if stored_as in ("F4", "F6_E2M3", "F6_E3M2"):
        with pytest.raises(ValueError, match=f"as {stored_as}"):
            safetensors_meta_state_dict(path)
        return
    meta = safetensors_meta_state_dict(path)["tensor"]

    assert meta.dtype is dtype and meta.shape == (2, 3) and meta.is_meta


@pytest.mark.parametrize(
    ("header", "reason"),
    [
        (b"not json", "not valid JSON"),
        (b"\xff\xfe", "not valid JSON"),
        (JSON_NESTED_TOO_DEEP.encode(), "not valid JSON"),
        (b"[1, 2]", "not a JSON object"),
        (b'{"a": 1}', "header entry 'a'"),
        (b'{"a": {"dtype": "F32", "shape": [1]}}', "header entry 'a'"),
        (b'{"a": {"dtype": "F32", "shape": [1], "data_offsets": [0]}}', "header entry 'a'"),
    ],
    ids=["text", "bytes", "nested too deep", "array", "bare number", "no offsets", "short offsets"],
)
def test_a_file_that_is_not_safetensors_is_refused_with_one_error_naming_it(
    tmp_path: Path, header: bytes, reason: str
) -> None:
    """A header that parses as JSON but is not a tensor table used to fail later as a bare `TypeError`."""
    path = tmp_path / "not_a_model.safetensors"
    path.write_bytes(len(header).to_bytes(8, "little") + header)

    with pytest.raises(ValueError, match=rf"not_a_model\.safetensors is not a safetensors file: .*{reason}"):
        read_safetensors_header(path)


def test_a_file_shorter_than_a_header_length_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "short.safetensors"
    path.write_bytes(b"\x01\x02")

    with pytest.raises(ValueError, match="is not a safetensors file"):
        read_safetensors_header(path)


def test_identification_accepts_a_header_only_file_that_a_payload_estimate_refuses(tmp_path: Path) -> None:
    """Offsets running past the end of the file identify fine: identification reads dtype and shape only, and
    header-only fixtures are written that way on purpose. Only code that sizes an allocation from `data_offsets` -
    the loaders' pre-read estimates - must refuse such a file, or a bogus header poisons the RAM reservation."""
    header = json.dumps({"layer.weight": {"dtype": "U8", "shape": [2], "data_offsets": [0, 2]}}).encode()
    path = tmp_path / "header_only.safetensors"
    path.write_bytes(len(header).to_bytes(8, "little") + header)

    assert safetensors_meta_state_dict(path)["layer.weight"].shape == (2,)

    from invokeai.backend.model_manager.load.model_loaders.ltx2 import _safetensors_payload_size

    with pytest.raises(ValueError, match="invalid data offsets"):
        _safetensors_payload_size(path, lambda key: True)


def test_header_only_safetensors_keeps_its_marker_blobs_within_the_file(tmp_path: Path) -> None:
    """The `.comfy_quant` markers identification reads are written with their bytes, first in the data section, so the
    file ends after them; every other entry's offsets run past its end and nothing but the estimate guard sees them."""
    marker = {"format": "int8_tensorwise"}
    path = write_header_only_safetensors(
        tmp_path / "header_only.safetensors", {"layer.weight": ([4], "U8")}, {"layer": marker}
    )

    header = read_safetensors_header(path)
    raw = path.read_bytes()
    header_length = int.from_bytes(raw[:8], "little")
    marker_start, marker_end = header["layer.comfy_quant"]["data_offsets"]

    assert header["layer.weight"]["shape"] == [4]
    assert raw[8 + header_length + marker_start : 8 + header_length + marker_end] == json.dumps(marker).encode()
    assert path.stat().st_size == 8 + header_length + marker_end


@pytest.mark.parametrize("short_reads", [False, True], ids=["normal", "short"])
@pytest.mark.parametrize("oversized", [False, True], ids=["valid", "oversized"])
@pytest.mark.parametrize(
    ("reader", "error"),
    [(read_safetensors_header, ValueError), (read_safetensors_index, SafetensorError)],
    ids=["shapes", "index"],
)
def test_header_reads_stop_at_the_header_or_an_oversized_prefix(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, reader, error, oversized: bool, short_reads: bool
) -> None:
    path = tmp_path / "tensor.safetensors"
    header = b'{"x":{"dtype":"U8","shape":[4],"data_offsets":[0,4]}}'
    declared = 100_000_001 if oversized else len(header)
    path.write_bytes(declared.to_bytes(8, "little") + header + b"data")
    limit = 8 if oversized else 8 + len(header)

    positions: list[int] = []
    original_open = builtins.open

    class _TrackedFile:
        def __init__(self, file):
            self.file = file

        def __enter__(self):
            self.file.__enter__()
            return self

        def __exit__(self, *args):
            return self.file.__exit__(*args)

        def __getattr__(self, name):
            return getattr(self.file, name)

        def read(self, size=-1):
            assert 0 <= size <= limit - self.file.tell()
            data = self.file.read(min(size, 3) if short_reads else size)
            # A buffered stream can report a logical position before bytes it already read from the payload.
            positions.append(getattr(self.file, "raw", self.file).tell())
            return data

    def tracked_open(*args, **kwargs):
        return _TrackedFile(original_open(*args, **kwargs))

    monkeypatch.setattr(builtins, "open", tracked_open)
    if oversized:
        with pytest.raises(error, match="header length exceeds the 100000000-byte limit"):
            reader(path)
    else:
        reader(path)
    assert max(positions) == limit


@pytest.mark.parametrize(
    "offsets",
    [
        ["0", 1],
        [-1, 1],
        [2, 1],
        [0, 3],
    ],
    ids=["noninteger", "negative", "reversed", "payload-overrun"],
)
def test_invalid_tensor_offsets_are_refused_by_a_payload_estimate(tmp_path: Path, offsets: list[object]) -> None:
    header = json.dumps({"tensor": {"dtype": "U8", "shape": [1], "data_offsets": offsets}}).encode()
    path = tmp_path / "invalid_offsets.safetensors"
    path.write_bytes(len(header).to_bytes(8, "little") + header + b"\0")

    with pytest.raises(ValueError, match="tensor entry 'tensor' has invalid data offsets"):
        safetensors_payload_bytes(path, read_safetensors_header(path))


def test_a_shard_index_returns_its_weight_map(tmp_path: Path) -> None:
    weight_map = {"a.weight": "model-00001-of-00002.safetensors", "b.weight": "sub/model-00002-of-00002.safetensors"}
    index = tmp_path / "model.safetensors.index.json"
    index.write_text(json.dumps({"metadata": {"total_size": 4}, "weight_map": weight_map}))

    assert read_shard_index_weight_map(index) == weight_map


@pytest.mark.parametrize(
    "content",
    [
        {"weight_map": {"a": "../outside.safetensors"}},
        {"weight_map": {"a": "sub/../../outside.safetensors"}},
        {"weight_map": {"a": ".."}},
        {"weight_map": {"a": "sub\\..\\..\\outside.safetensors"}},
        {"weight_map": {"a": "\\\\server\\share\\outside.safetensors"}},
        {"weight_map": {"a": "C:outside.safetensors"}},
        {"weight_map": {"a": ""}},
        {"weight_map": {"a": 7}},
        {"metadata": {}},
        {"weight_map": {}},
        {"weight_map": ["a.safetensors"]},
        ["weight_map"],
        "not json{",
        JSON_NESTED_TOO_DEEP,
    ],
    ids=[
        "parent",
        "nested-parent",
        "bare-parent",
        "backslash-parent",
        "unc",
        "drive-relative",
        "empty-name",
        "non-str",
        "missing",
        "empty",
        "not-a-dict",
        "not-an-object",
        "not-json",
        "nested-too-deep",
    ],
)
def test_a_shard_index_with_an_unusable_weight_map_is_refused(tmp_path: Path, content: object) -> None:
    index = tmp_path / "model.safetensors.index.json"
    index.write_text(content if isinstance(content, str) else json.dumps(content))

    with pytest.raises(ValueError, match="model.safetensors.index.json"):
        read_shard_index_weight_map(index)


def test_a_shard_index_naming_an_absolute_path_is_refused(tmp_path: Path) -> None:
    outside = tmp_path / "outside.safetensors"
    outside.touch()
    folder = tmp_path / "model"
    folder.mkdir()
    index = folder / "model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": {"a": str(outside)}}))

    with pytest.raises(ValueError, match="not a relative path inside the model folder"):
        read_shard_index_weight_map(index)
