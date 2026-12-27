"""The header readers identification and loaders use instead of reading a model's tensors."""

import builtins
import json
from pathlib import Path

import gguf
import pytest
import torch
from safetensors.torch import save_file

from invokeai.backend.model_manager.model_on_disk import (
    SAFETENSORS_DTYPES,
    ModelOnDisk,
    read_safetensors_header,
    read_shard_index_weight_map,
    safetensors_meta_state_dict,
    safetensors_payload_bytes,
)
from tests.backend.model_manager.load.state_dicts.utils import write_header_only_safetensors
from tests.fixtures.nested_json import JSON_NESTED_TOO_DEEP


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


def test_a_header_cannot_request_more_than_the_safetensors_limit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Reject an oversized declared header before attempting to read its bytes."""
    max_header_length = 100_000_000
    path = tmp_path / "huge.safetensors"
    path.write_bytes((max_header_length + 1).to_bytes(8, "little"))

    reads: list[int] = []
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
            reads.append(size)
            if size > 8:
                return b""
            return self.file.read(size)

    def tracked_open(*args, **kwargs):
        return _TrackedFile(original_open(*args, **kwargs))

    monkeypatch.setattr(builtins, "open", tracked_open)
    with pytest.raises(ValueError, match="header length exceeds the 100000000-byte limit"):
        read_safetensors_header(path)
    assert reads == [8]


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
