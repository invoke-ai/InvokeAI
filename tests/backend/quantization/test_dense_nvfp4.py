"""Header-first NVFP4 conversion reads only after dense-source admission."""

import weakref
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from invokeai.backend.quantization import dense_nvfp4
from invokeai.backend.quantization.nvfp4 import quantize_dense_to_nvfp4


def _add_module(model: torch.nn.Module, path: str, module: torch.nn.Module) -> None:
    parent = model
    *parents, name = path.split(".")
    for part in parents:
        if not hasattr(parent, part):
            parent.add_module(part, torch.nn.Module())
        parent = getattr(parent, part)
    parent.add_module(name, module)


def _add_linear(model: torch.nn.Module, path: str, *, rows: int = 128, cols: int = 64) -> None:
    _add_module(model, path, torch.nn.Linear(cols, rows, bias=False))


def _qkv_conversion(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    fused = sd["layers.0.attention.qkv.weight"]
    q, k, v = fused.chunk(3, dim=0)
    return {
        "transformer.layers.0.attention.to_q.weight": q,
        "transformer.layers.0.attention.to_k.weight": k,
        "transformer.layers.0.attention.to_v.weight": v,
        "transformer.norm.weight": sd["transformer.norm.weight"],
    }


def _qkv_only_conversion(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    fused = sd["layers.0.attention.qkv.weight"]
    q, k, v = fused.chunk(3, dim=0)
    return {
        "transformer.layers.0.attention.to_q.weight": q,
        "transformer.layers.0.attention.to_k.weight": k,
        "transformer.layers.0.attention.to_v.weight": v,
    }


def _read(
    path,
    model,
    reserve,
    *,
    dtype: torch.dtype = torch.bfloat16,
    device: torch.device = torch.device("cpu"),
    targets: frozenset[str] = frozenset({"attention"}),
    skip_patterns: tuple[str, ...] = (),
    select=None,
    convert=None,
):
    return dense_nvfp4.read_dense_nvfp4(
        path,
        model,
        dtype,
        device=device,
        targets=targets,
        skip_patterns=skip_patterns,
        reserve=reserve,
        select=select,
        convert=convert,
    )


def _track_reads(monkeypatch: pytest.MonkeyPatch, events: list[tuple[str, str]]):
    import safetensors

    original = safetensors.safe_open
    refs: dict[str, weakref.ReferenceType[torch.Tensor]] = {}
    backends: list[str] = []

    class Handle:
        def __init__(self, handle) -> None:
            self.handle = handle

        def get_tensor(self, key: str) -> torch.Tensor:
            tensor = self.handle.get_tensor(key)
            refs[key] = weakref.ref(tensor)
            events.append(("read", key))
            return tensor

        def __getattr__(self, name):
            return getattr(self.handle, name)

    class Open:
        def __init__(self, *args, **kwargs) -> None:
            backends.append(kwargs["backend"])
            events.append(("open", kwargs["backend"]))
            self.context = original(*args, **kwargs)

        def __enter__(self):
            return Handle(self.context.__enter__())

        def __exit__(self, *exc):
            return self.context.__exit__(*exc)

    monkeypatch.setattr("safetensors.safe_open", Open)
    return refs, backends


def _record_admissions(monkeypatch: pytest.MonkeyPatch, events: list[tuple[str, str]]):
    original = dense_nvfp4.reserve_for_load
    calls: list[dict[str, object]] = []

    def record(reserve, state_dict, dtype, **kwargs):
        calls.append({"state_dict": state_dict, **kwargs})
        return original(reserve, state_dict, dtype, **kwargs)

    monkeypatch.setattr(dense_nvfp4, "reserve_for_load", record)

    def reserve(cache_bytes, *, host_bytes_needed):
        events.append(("reserve", str(cache_bytes)))
        calls[-1]["host_bytes_needed"] = host_bytes_needed

    return calls, reserve


def test_qkv_views_are_admitted_before_one_tensor_at_a_time_pread(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "dense.safetensors"
    qkv = torch.arange(384 * 64, dtype=torch.float32).reshape(384, 64) / 1000
    norm = torch.ones(64, dtype=torch.float32)
    save_file(
        {"layers.0.attention.qkv.weight": qkv, "transformer.norm.weight": norm},
        path,
        metadata={"egg_w": "1536", "egg_format": "bf16"},
    )
    model = torch.nn.Module()
    for name in ("to_q", "to_k", "to_v"):
        _add_linear(model, f"transformer.layers.0.attention.{name}")
    _add_module(model, "transformer.norm", torch.nn.LayerNorm(64))
    events: list[tuple[str, str]] = []
    refs, backends = _track_reads(monkeypatch, events)
    admissions, reserve = _record_admissions(monkeypatch, events)

    result = _read(path, model, reserve, convert=_qkv_conversion)

    assert result is not None
    dense, packed = result
    assert backends == ["pread"]
    assert events[0] == ("open", "pread")
    assert events[1][0] == "reserve"
    assert [event[1] for event in events if event[0] == "read"] == [
        "layers.0.attention.qkv.weight",
        "transformer.norm.weight",
    ]
    assert set(packed) == {
        "transformer.layers.0.attention.to_q",
        "transformer.layers.0.attention.to_k",
        "transformer.layers.0.attention.to_v",
    }
    assert set(dense) == {"transformer.norm.weight"}
    torch.testing.assert_close(dense["transformer.norm.weight"], norm)
    for path_name, expected_weight in zip(("to_q", "to_k", "to_v"), qkv.chunk(3, dim=0), strict=True):
        expected = quantize_dense_to_nvfp4(expected_weight, path_name)
        assert torch.equal(packed[f"transformer.layers.0.attention.{path_name}"].weight, expected.weight)
    assert refs["layers.0.attention.qkv.weight"]() is None
    assert len(admissions) == 1
    largest_source_bytes = qkv.numel() * qkv.element_size()
    scratch_bytes = 128 * 64 * dense_nvfp4._SCRATCH_BYTES_PER_ELEMENT
    expected_pack_bytes = sum(payload.nbytes() for payload in packed.values())
    assert admissions[0]["extra_host_bytes"] >= largest_source_bytes + scratch_bytes + expected_pack_bytes


def test_mixed_eligible_and_protected_qkv_views_decline_before_read(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "partial.safetensors"
    qkv = torch.arange(384 * 64, dtype=torch.float32).reshape(384, 64)
    save_file({"layers.0.attention.qkv.weight": qkv}, path)
    model = torch.nn.Module()
    for name in ("to_q", "to_k", "to_v"):
        _add_linear(model, f"transformer.layers.0.attention.{name}")
    events: list[tuple[str, str]] = []
    _track_reads(monkeypatch, events)

    result = _read(
        path,
        model,
        lambda *_args, **_kwargs: pytest.fail("must decline before admission"),
        convert=_qkv_only_conversion,
        skip_patterns=("to_k", "to_v"),
    )

    assert result is None
    assert events == [("open", "pread")]


def test_overlapping_unselected_output_alias_prevents_packing(tmp_path) -> None:
    path = tmp_path / "alias.safetensors"
    weight = torch.ones(128, 64)
    save_file({"raw.weight": weight}, path)
    model = torch.nn.Module()
    _add_linear(model, "transformer.attention.q")
    _add_linear(model, "transformer.output.alias")

    def duplicate(sd):
        return {
            "transformer.attention.q.weight": sd["raw.weight"],
            "transformer.output.alias.weight": sd["raw.weight"],
        }

    result = _read(path, model, lambda *_args, **_kwargs: None, convert=duplicate)

    assert result is not None
    dense, packed = result
    assert packed == {}
    assert (
        dense["transformer.attention.q.weight"].untyped_storage().data_ptr()
        == dense["transformer.output.alias.weight"].untyped_storage().data_ptr()
    )


def test_tied_meta_model_parameters_are_left_dense(tmp_path) -> None:
    path = tmp_path / "tied.safetensors"
    q = torch.ones(128, 64)
    k = torch.zeros(128, 64)
    save_file({"attention.q.weight": q, "attention.k.weight": k}, path)
    model = torch.nn.Module()
    _add_linear(model, "attention.q")
    _add_linear(model, "attention.k")
    model.attention.k.weight = model.attention.q.weight

    result = _read(path, model, lambda *_args, **_kwargs: None, targets=frozenset({"attention"}))

    assert result is not None
    _dense, packed = result
    assert packed == {}


@pytest.mark.parametrize(
    ("tensors", "metadata"),
    [
        ({"attention.proj.weight": torch.ones(128, 64, dtype=torch.int32)}, None),
        (
            {
                "attention.proj.weight": torch.ones(128, 64),
                "attention.proj.comfy_quant": torch.tensor([1], dtype=torch.uint8),
            },
            None,
        ),
        (
            {"attention.proj.weight": torch.ones(128, 64)},
            {"_quantization_metadata": '{"layers":{"attention.proj":{"full_precision_matrix_mult":true}}}'},
        ),
    ],
)
def test_unproven_source_declines_before_read_or_admission(tmp_path, monkeypatch, tensors, metadata) -> None:
    path = tmp_path / "unsupported.safetensors"
    save_file(tensors, path, metadata=metadata)
    model = torch.nn.Module()
    _add_linear(model, "attention.proj")
    events: list[tuple[str, str]] = []
    _track_reads(monkeypatch, events)

    result = _read(path, model, lambda *_args, **_kwargs: pytest.fail("must not admit"))

    assert result is None
    assert events == [("open", "pread")]


def test_non_view_conversion_declines_before_read_or_admission(tmp_path, monkeypatch) -> None:
    path = tmp_path / "copy.safetensors"
    save_file({"attention.proj.weight": torch.ones(128, 64)}, path)
    model = torch.nn.Module()
    _add_linear(model, "attention.proj")
    events: list[tuple[str, str]] = []
    _track_reads(monkeypatch, events)

    result = _read(
        path,
        model,
        lambda *_args, **_kwargs: pytest.fail("must not admit"),
        convert=lambda sd: {"attention.proj.weight": sd["attention.proj.weight"].clone()},
    )

    assert result is None
    assert events == [("open", "pread")]


def test_admission_refusal_happens_before_tensor_read(tmp_path, monkeypatch) -> None:
    path = tmp_path / "full.safetensors"
    save_file({"attention.proj.weight": torch.ones(128, 64)}, path)
    model = torch.nn.Module()
    _add_linear(model, "attention.proj")
    events: list[tuple[str, str]] = []
    _track_reads(monkeypatch, events)

    def refuse(_cache_bytes, *, host_bytes_needed):
        return SimpleNamespace(ram_headroom_satisfied=False)

    with pytest.raises(MemoryError):
        _read(path, model, refuse)

    assert events == [("open", "pread")]


def test_no_eligible_layer_still_reserves_once_and_returns_dense_source(tmp_path, monkeypatch) -> None:
    path = tmp_path / "small.safetensors"
    weight = torch.ones(64, 64)
    save_file({"attention.proj.weight": weight}, path)
    model = torch.nn.Module()
    _add_linear(model, "attention.proj", rows=64)
    events: list[tuple[str, str]] = []
    _track_reads(monkeypatch, events)
    admissions, reserve = _record_admissions(monkeypatch, events)

    result = _read(path, model, reserve)

    assert result is not None
    dense, packed = result
    assert packed == {}
    torch.testing.assert_close(dense["attention.proj.weight"], weight)
    assert len(admissions) == 1
    assert admissions[0]["folded_keys"] == set()
    assert [event[0] for event in events].count("reserve") == 1


def test_nonfinite_source_and_oom_propagate_with_layer_name(tmp_path, monkeypatch) -> None:
    path = tmp_path / "nonfinite.safetensors"
    weight = torch.zeros(128, 64)
    weight[0, 0] = torch.inf
    save_file({"attention.proj.weight": weight}, path)
    model = torch.nn.Module()
    _add_linear(model, "attention.proj")
    with pytest.raises(ValueError, match="attention.proj.*non-finite"):
        _read(path, model, lambda *_args, **_kwargs: None)

    save_file({"attention.proj.weight": torch.ones(128, 64)}, path)
    monkeypatch.setattr(
        dense_nvfp4,
        "quantize_dense_to_nvfp4",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(torch.OutOfMemoryError("encoder OOM")),
    )
    with pytest.raises(torch.OutOfMemoryError, match="encoder OOM"):
        _read(path, model, lambda *_args, **_kwargs: None)


def test_decode_overflow_readmits_dense_fallback_before_return(tmp_path, monkeypatch) -> None:
    path = tmp_path / "overflow.safetensors"
    save_file({"attention.proj.weight": torch.full((128, 64), 65504.0)}, path)
    model = torch.nn.Module()
    _add_linear(model, "attention.proj")
    events: list[tuple[str, str]] = []
    _track_reads(monkeypatch, events)
    admissions, reserve = _record_admissions(monkeypatch, events)

    def nonfinite_decode(weight, _scale, _global_scale, dtype):
        return torch.full((weight.shape[0], weight.shape[1] * 2), torch.inf, dtype=dtype)

    monkeypatch.setattr(dense_nvfp4, "dequantize_nvfp4_weight", nonfinite_decode)
    result = _read(path, model, reserve, dtype=torch.float16)

    assert result is not None
    dense, packed = result
    assert packed == {}
    assert "attention.proj.weight" in dense
    assert len(admissions) == 2
    reserve_positions = [index for index, event in enumerate(events) if event[0] == "reserve"]
    read_positions = [index for index, event in enumerate(events) if event[0] == "read"]
    assert reserve_positions[1] > read_positions[0]


def test_nonfinite_dense_fallback_fails_with_layer_name(tmp_path, monkeypatch) -> None:
    path = tmp_path / "unsafe.safetensors"
    save_file({"attention.proj.weight": torch.full((128, 64), 70000.0)}, path)
    model = torch.nn.Module()
    _add_linear(model, "attention.proj")

    def nonfinite_decode(weight, _scale, _global_scale, dtype):
        return torch.full((weight.shape[0], weight.shape[1] * 2), torch.inf, dtype=dtype)

    monkeypatch.setattr(dense_nvfp4, "dequantize_nvfp4_weight", nonfinite_decode)

    with pytest.raises(ValueError, match="attention.proj.*dense alternative"):
        _read(path, model, lambda *_args, **_kwargs: None, dtype=torch.float16)
