"""Header-first dense storage conversions read only after dense-source admission."""

import logging
import weakref
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from invokeai.backend.quantization import dense_weights
from invokeai.backend.quantization.int8_convrot import (
    CONVROT_GROUP_SIZE,
    build_regular_hadamard,
    dequantize_convrot_weight,
    extract_int8_convrot_markers,
    parse_comfy_quant_marker,
    quantize_dense_to_int8convrot,
)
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
    storage: str = "nvfp4",
    device: torch.device = torch.device("cpu"),
    targets: frozenset[str] = frozenset({"attention"}),
    skip_patterns: tuple[str, ...] = (),
    select=None,
    convert=None,
):
    return dense_weights.read_dense_weights(
        path,
        model,
        dtype,
        storage=storage,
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
    original = dense_weights.reserve_for_load
    calls: list[dict[str, object]] = []

    def record(reserve, state_dict, dtype, **kwargs):
        calls.append({"state_dict": state_dict, **kwargs})
        return original(reserve, state_dict, dtype, **kwargs)

    monkeypatch.setattr(dense_weights, "reserve_for_load", record)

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
    dense, packed = result.state_dict, result.nvfp4_payloads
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
    scratch_bytes = 128 * 64 * dense_weights._SCRATCH_BYTES_PER_ELEMENT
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
    dense, packed = result.state_dict, result.nvfp4_payloads
    assert packed == {}
    assert (
        dense["transformer.attention.q.weight"].untyped_storage().data_ptr()
        == dense["transformer.output.alias.weight"].untyped_storage().data_ptr()
    )


@pytest.mark.parametrize("overlapping", [False, True], ids=["disjoint", "overlapping"])
def test_shared_model_storage_packs_only_disjoint_weight_views(tmp_path, overlapping: bool) -> None:
    path = tmp_path / "shared-model-storage.safetensors"
    save_file({"attention.q.weight": torch.ones(128, 64), "attention.k.weight": torch.ones(128, 64)}, path)
    model = torch.nn.Module()
    _add_linear(model, "attention.q")
    _add_linear(model, "attention.k")
    backing = torch.ones(256, 64)
    second_start = 64 if overlapping else 128
    model.attention.q.weight = torch.nn.Parameter(backing[:128], requires_grad=False)
    model.attention.k.weight = torch.nn.Parameter(backing[second_start : second_start + 128], requires_grad=False)

    result = _read(path, model, lambda *_args, **_kwargs: None)

    assert result is not None
    assert set(result.nvfp4_payloads) == (set() if overlapping else {"attention.q", "attention.k"})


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
    _dense, packed = result.state_dict, result.nvfp4_payloads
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


def test_ignored_components_do_not_block_or_get_read_by_dense_storage(tmp_path, monkeypatch) -> None:
    path = tmp_path / "bundled.safetensors"
    weight = torch.ones(4, 8, dtype=torch.bfloat16)
    save_file(
        {
            "blocks.0.to_q.weight": weight.clone(),
            "blocks.0.to_k.weight": weight.clone(),
            "blocks.0.to_v.weight": weight.clone(),
            "text_encoders.foo.weight": torch.ones((3, 5), dtype=torch.float8_e4m3fn),
            "text_encoders.foo.weight_scale": torch.tensor(1.0),
            "text_encoders.token_ids": torch.arange(6, dtype=torch.int64),
        },
        path,
        metadata={
            "_quantization_metadata": (
                '{"layers":{"text_encoders.blocks.0.to_q":'
                '{"format":"float8_e4m3fn","full_precision_matrix_mult":true}}}'
            ),
            "text_encoders.foo.full_precision_matrix_mult": "true",
        },
    )
    model = torch.nn.Module()
    for name in ("to_q", "to_k", "to_v"):
        _add_linear(model, f"blocks.0.{name}", rows=4, cols=8)
    events: list[tuple[str, str]] = []
    refs, backends = _track_reads(monkeypatch, events)

    result = _read(
        path,
        model,
        lambda *_args, **_kwargs: None,
        storage="fp8_invokeai",
        targets=frozenset({"to_q", "to_k", "to_v"}),
        select=lambda names: {key: raw for key, raw in names.items() if key.startswith("blocks.")},
    )

    assert result is not None
    assert result.generated_fp8 == frozenset({"blocks.0.to_q", "blocks.0.to_k", "blocks.0.to_v"})
    assert backends == ["pread"]
    assert {key for action, key in events if action == "read"} == {
        "blocks.0.to_q.weight",
        "blocks.0.to_k.weight",
        "blocks.0.to_v.weight",
    }
    assert all(refs[key]() is None for key in ("blocks.0.to_q.weight", "blocks.0.to_k.weight", "blocks.0.to_v.weight"))


@pytest.mark.parametrize(
    "metadata",
    [
        {"full_precision_matrix_mult": "true"},
        {"attention.proj.full_precision_matrix_mult": "true"},
        {"producer_hint": "full_precision_matrix_mult=true"},
        {"full_precision_matrix_mult": "unknown"},
        {"full_precision_matrix_mult": "  "},
        {".full_precision_matrix_mult": "true"},
    ],
    ids=[
        "unscoped",
        "selected-layer",
        "malformed-value-encoding",
        "malformed-key-value",
        "empty-value",
        "empty-layer-path",
    ],
)
def test_producer_precision_hints_decline_dense_conversion_before_read(tmp_path, monkeypatch, metadata) -> None:
    path = tmp_path / "precision-hint.safetensors"
    save_file({"attention.proj.weight": torch.ones((4, 8), dtype=torch.bfloat16)}, path, metadata=metadata)
    model = torch.nn.Module()
    _add_linear(model, "attention.proj", rows=4, cols=8)
    events: list[tuple[str, str]] = []
    _track_reads(monkeypatch, events)

    result = _read(
        path,
        model,
        lambda *_args, **_kwargs: pytest.fail("must not admit"),
        storage="fp8_invokeai",
    )

    assert result is None
    assert events == [("open", "pread")]


def test_false_unscoped_precision_hint_does_not_block_dense_conversion(tmp_path) -> None:
    path = tmp_path / "precision-hint-false.safetensors"
    save_file(
        {"attention.proj.weight": torch.ones((4, 8), dtype=torch.bfloat16)},
        path,
        metadata={"full_precision_matrix_mult": "false"},
    )
    model = torch.nn.Module()
    _add_linear(model, "attention.proj", rows=4, cols=8)

    result = _read(path, model, lambda *_args, **_kwargs: None, storage="fp8_invokeai")

    assert result is not None
    assert result.generated_fp8 == frozenset({"attention.proj"})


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


@pytest.mark.parametrize(
    ("unified", "refusals"),
    [(True, 1), (True, 2), (False, 1)],
    ids=["cpu-replan-fits", "cpu-replan-refused", "discrete-cuda-no-retry"],
)
def test_nvfp4_integrated_cuda_host_refusal_replans_cpu_before_tensor_read(
    tmp_path, monkeypatch, unified: bool, refusals: int
) -> None:
    import safetensors

    rows, cols, layers = 6144, 16384, 28
    keys = [f"attention.{index}.weight" for index in range(layers)]
    model = torch.nn.Module()
    model.attention = torch.nn.ModuleList(
        [torch.nn.Linear(cols, rows, bias=False, device="meta", dtype=torch.bfloat16) for _ in keys]
    )

    class FirstTensorRead(Exception):
        pass

    class Header:
        def get_dtype(self):
            return "BF16"

        def get_shape(self):
            return [rows, cols]

    class File:
        def keys(self):
            return keys

        def metadata(self):
            return None

        def get_slice(self, _key):
            return Header()

        def get_tensor(self, _key):
            raise FirstTensorRead

    monkeypatch.setattr(safetensors, "safe_open", lambda *_args, **_kwargs: nullcontext(File()))
    monkeypatch.setattr(dense_weights, "conversion_driver_free", lambda _device: (2400 * 2**20, unified))
    original_admit = dense_weights.reserve_for_load
    extra_host_bytes = []
    admissions = []

    def record_admission(reserve, state_dict, dtype, **kwargs):
        extra_host_bytes.append(kwargs["extra_host_bytes"])
        return original_admit(reserve, state_dict, dtype, **kwargs)

    def reserve(_cache_bytes, *, host_bytes_needed):
        admissions.append(host_bytes_needed)
        if len(admissions) <= refusals:
            raise MemoryError(f"admission {len(admissions)} refused")

    monkeypatch.setattr(dense_weights, "reserve_for_load", record_admission)
    elements = rows * cols
    packed_bytes = layers * (elements // 2 + elements // 16 + torch.float32.itemsize)
    largest_source_bytes = elements * torch.bfloat16.itemsize
    array_scratch = elements + elements // 8
    cpu_scratch = (
        array_scratch + min(dense_weights._CPU_ROW_CHUNK, rows) * cols * dense_weights._SCRATCH_BYTES_PER_ELEMENT
    )
    gpu_scratch = (
        array_scratch
        + min(dense_weights._CUDA_ROW_CHUNK, rows) * cols * dense_weights._SCRATCH_BYTES_PER_ELEMENT
        + largest_source_bytes
    )

    if unified and refusals == 1:
        with pytest.raises(FirstTensorRead):
            _read(
                tmp_path / "integrated.safetensors",
                model,
                reserve,
                storage="nvfp4",
                device=torch.device("cuda:0"),
            )
        assert len(admissions) == 2
        assert extra_host_bytes == [
            packed_bytes + largest_source_bytes + gpu_scratch,
            packed_bytes + largest_source_bytes + cpu_scratch,
        ]
        return

    expected_refusal = 2 if unified else 1
    with pytest.raises(MemoryError, match=f"admission {expected_refusal} refused"):
        _read(
            tmp_path / "integrated.safetensors",
            model,
            reserve,
            storage="nvfp4",
            device=torch.device("cuda:0"),
        )

    assert len(admissions) == expected_refusal
    expected_scratches = [gpu_scratch, cpu_scratch] if unified else [0]
    assert extra_host_bytes == [packed_bytes + largest_source_bytes + scratch for scratch in expected_scratches]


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
    dense, packed = result.state_dict, result.nvfp4_payloads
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
        dense_weights,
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
    payload_refs: list[weakref.ReferenceType] = []
    original_encode = dense_weights._encode_candidate

    def track_payload(weight, candidate, check_cancelled=None, report_progress=None):
        payload = original_encode(weight, candidate, check_cancelled, report_progress)
        payload_refs.append(weakref.ref(payload))
        return payload

    monkeypatch.setattr(dense_weights, "_encode_candidate", track_payload)
    original_admission = dense_weights.reserve_for_load
    admission_count = 0

    def assert_fallback_payload_released(reserve, state_dict, dtype, **kwargs):
        nonlocal admission_count
        admission_count += 1
        if admission_count == 2:
            assert payload_refs[0]() is None
        return original_admission(reserve, state_dict, dtype, **kwargs)

    monkeypatch.setattr(dense_weights, "reserve_for_load", assert_fallback_payload_released)
    admissions, reserve = _record_admissions(monkeypatch, events)

    def nonfinite_decode(weight, _scale, _global_scale, dtype):
        return torch.full((weight.shape[0], weight.shape[1] * 2), torch.inf, dtype=dtype)

    monkeypatch.setattr(dense_weights, "dequantize_nvfp4_weight", nonfinite_decode)
    result = _read(path, model, reserve, dtype=torch.float16)

    assert result is not None
    dense, packed = result.state_dict, result.nvfp4_payloads
    assert packed == {}
    assert "attention.proj.weight" in dense
    assert len(admissions) == 2
    assert payload_refs[0]() is None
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

    monkeypatch.setattr(dense_weights, "dequantize_nvfp4_weight", nonfinite_decode)

    with pytest.raises(ValueError, match="attention.proj.*dense alternative"):
        _read(path, model, lambda *_args, **_kwargs: None, dtype=torch.float16)


def test_fp8_invokeai_uses_one_fp32_scale_and_rne_codes_for_small_matrices(tmp_path) -> None:
    path = tmp_path / "fp8.safetensors"
    weight = torch.tensor([[-0.0, 1.0625, 1.1875, -448.0, 448.0], [0.0, 0.5, -1.5, 3.0, 6.0]], dtype=torch.bfloat16)
    save_file({"attention.proj.weight": weight}, path)
    model = torch.nn.Module()
    _add_linear(model, "attention.proj", rows=2, cols=5)

    result = _read(path, model, lambda *_args, **_kwargs: None, storage="fp8_invokeai")

    assert result is not None
    codes = result.state_dict["attention.proj.weight"]
    scale = result.state_dict["attention.proj.weight_scale"]
    assert result.generated_fp8 == frozenset({"attention.proj"})
    assert codes.dtype == torch.float8_e4m3fn
    assert scale.dtype == torch.float32 and scale.shape == ()
    assert scale.item() == 1.0
    assert torch.equal(codes.view(torch.uint8), weight.to(torch.float8_e4m3fn).view(torch.uint8))
    assert codes.view(torch.uint8)[0, 0].item() == 0x80
    torch.testing.assert_close(codes.float() * scale, weight.float().to(torch.float8_e4m3fn).float(), rtol=0, atol=0)


def test_fp8_qkv_views_get_independent_projection_scales(tmp_path) -> None:
    path = tmp_path / "qkv.safetensors"
    qkv = torch.cat((torch.full((2, 5), 2.0), torch.full((2, 5), 20.0), torch.full((2, 5), 200.0))).to(torch.bfloat16)
    save_file({"layers.attention.qkv.weight": qkv}, path)
    model = torch.nn.Module()
    for name in ("to_q", "to_k", "to_v"):
        _add_linear(model, f"transformer.attention.{name}", rows=2, cols=5)

    def split(sd):
        q, k, v = sd["layers.attention.qkv.weight"].chunk(3, dim=0)
        return {
            "transformer.attention.to_q.weight": q,
            "transformer.attention.to_k.weight": k,
            "transformer.attention.to_v.weight": v,
        }

    result = _read(path, model, lambda *_args, **_kwargs: None, storage="fp8_invokeai", convert=split)

    assert result is not None
    scales = [
        result.state_dict[f"transformer.attention.{name}.weight_scale"].item() for name in ("to_q", "to_k", "to_v")
    ]
    assert scales == pytest.approx([2 / 448, 20 / 448, 200 / 448])
    assert len(set(scales)) == 3


@pytest.mark.parametrize("source_dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("compute_dtype", [torch.float16, torch.bfloat16])
def test_fp8_invokeai_accepts_fp16_and_bf16_linears(tmp_path, source_dtype, compute_dtype) -> None:
    path = tmp_path / "half-precision.safetensors"
    save_file({"attention.proj.weight": torch.ones((4, 8), dtype=source_dtype)}, path)
    model = torch.nn.Module()
    _add_linear(model, "attention.proj", rows=4, cols=8)

    result = _read(path, model, lambda *_args, **_kwargs: None, storage="fp8_invokeai", dtype=compute_dtype)

    assert result is not None
    assert result.generated_fp8 == frozenset({"attention.proj"})


def test_fp8_invokeai_leaves_float32_and_protected_modules_dense(tmp_path, caplog) -> None:
    caplog.set_level(logging.INFO, logger=dense_weights.__name__)
    path = tmp_path / "protected.safetensors"
    tensors = {
        "attention.proj.weight": torch.ones((4, 8), dtype=torch.bfloat16),
        "attention.sensitive_proj.weight": torch.ones((4, 8), dtype=torch.bfloat16),
        "attention.float32_proj.weight": torch.ones((4, 8), dtype=torch.float32),
        "attention.t_embedder.weight": torch.ones((4, 8), dtype=torch.float32),
    }
    save_file(tensors, path)
    model = torch.nn.Module()
    for name in ("proj", "sensitive_proj", "float32_proj", "t_embedder"):
        _add_linear(model, f"attention.{name}", rows=4, cols=8)

    result = _read(
        path,
        model,
        lambda *_args, **_kwargs: None,
        storage="fp8_invokeai",
        skip_patterns=("sensitive_proj", "t_embedder"),
    )

    assert result is not None
    assert result.generated_fp8 == frozenset({"attention.proj"})
    assert "attention.sensitive_proj.weight" in result.state_dict
    assert "attention.float32_proj.weight" in result.state_dict
    assert "attention.t_embedder.weight" in result.state_dict
    assert "protected paths=2" in caplog.text
    assert "requires FP16 or BF16 source and compute dtype=1" in caplog.text

    float32_result = _read(
        path,
        model,
        lambda *_args, **_kwargs: None,
        storage="fp8_invokeai",
        dtype=torch.float32,
    )
    assert float32_result is not None
    assert float32_result.generated_fp8 == frozenset()


def test_fp8_chunk_size_does_not_change_codes_or_scale() -> None:
    weight = torch.tensor([[0.0, -0.0, 1e-6, 0.375], [1.0, -2.0, 0.125, 0.0], [7.0, -3.0, 0.25, 0.0]])

    one_row_chunks = dense_weights._encode_scaled_fp8_weight(
        weight, "attention.proj", torch.float16, 1, torch.device("cpu")
    )
    two_row_chunks = dense_weights._encode_scaled_fp8_weight(
        weight, "attention.proj", torch.float16, 2, torch.device("cpu")
    )

    assert one_row_chunks is not None and two_row_chunks is not None
    assert torch.equal(one_row_chunks[0].view(torch.uint8), two_row_chunks[0].view(torch.uint8))
    assert torch.equal(one_row_chunks[1], two_row_chunks[1])


def test_fp8_nonfinite_source_fails_and_quantization_hints_decline_before_read(tmp_path, monkeypatch) -> None:
    path = tmp_path / "nonfinite-fp8.safetensors"
    weight = torch.ones(4, 8)
    weight[0, 0] = torch.nan
    weight = weight.to(torch.bfloat16)
    save_file({"attention.proj.weight": weight}, path)
    model = torch.nn.Module()
    _add_linear(model, "attention.proj", rows=4, cols=8)
    with pytest.raises(ValueError, match="attention.proj.*non-finite source"):
        _read(path, model, lambda *_args, **_kwargs: None, storage="fp8_invokeai")

    save_file({"attention.proj.weight": torch.ones(4, 8), "attention.proj.weight_scale": torch.tensor(1.0)}, path)
    events: list[tuple[str, str]] = []
    _track_reads(monkeypatch, events)
    assert _read(path, model, lambda *_args, **_kwargs: pytest.fail("must not admit"), storage="fp8_invokeai") is None
    assert events == [("open", "pread")]


def test_fp8_unsafe_decode_re_admits_dense_candidate(tmp_path, monkeypatch, caplog) -> None:
    caplog.set_level(logging.INFO, logger=dense_weights.__name__)
    path = tmp_path / "fp8-fallback.safetensors"
    weight = torch.ones(4, 8, dtype=torch.bfloat16)
    save_file({"attention.proj.weight": weight}, path)
    model = torch.nn.Module()
    _add_linear(model, "attention.proj", rows=4, cols=8)
    events: list[tuple[str, str]] = []
    _track_reads(monkeypatch, events)
    admissions, reserve = _record_admissions(monkeypatch, events)
    monkeypatch.setattr(dense_weights, "_encode_scaled_fp8_weight", lambda *_args: None)

    result = _read(path, model, reserve, storage="fp8_invokeai")

    assert result is not None
    assert result.generated_fp8 == frozenset()
    torch.testing.assert_close(result.state_dict["attention.proj.weight"], weight)
    assert len(admissions) == 2
    reserve_positions = [index for index, event in enumerate(events) if event[0] == "reserve"]
    read_positions = [index for index, event in enumerate(events) if event[0] == "read"]
    assert reserve_positions[1] > read_positions[0]
    assert "retaining the dense source" in caplog.text
    assert "Dense storage request 'fp8_invokeai'" in caplog.text
    assert "encoded 0 linear(s)" in caplog.text
    assert "fell back 1" in caplog.text
    assert "decoded values do not fit torch.bfloat16=1" in caplog.text


def test_fp8_admission_includes_codes_scale_source_and_chunk_scratch(tmp_path, monkeypatch) -> None:
    path = tmp_path / "fp8-admission.safetensors"
    weight = torch.ones(4, 8, dtype=torch.bfloat16)
    save_file({"attention.proj.weight": weight}, path)
    model = torch.nn.Module()
    _add_linear(model, "attention.proj", rows=4, cols=8)
    events: list[tuple[str, str]] = []
    refs, backends = _track_reads(monkeypatch, events)
    admissions, reserve = _record_admissions(monkeypatch, events)

    result = _read(path, model, reserve, storage="fp8_invokeai")

    assert result is not None
    assert len(admissions) == 1
    assert backends == ["pread"]
    assert events[0] == ("open", "pread") and events[1][0] == "reserve"
    assert refs["attention.proj.weight"]() is None
    assert admissions[0]["folded_output_bytes"] == weight.numel() + torch.float32.itemsize
    expected_scratch = weight.numel() * dense_weights._SCRATCH_BYTES_PER_ELEMENT
    assert admissions[0]["extra_host_bytes"] >= weight.numel() * weight.element_size() + expected_scratch


def test_int8_reader_emits_the_existing_rotated_checkpoint_layout(tmp_path) -> None:
    path = tmp_path / "int8.safetensors"
    weight = torch.randn(4, CONVROT_GROUP_SIZE, dtype=torch.bfloat16)
    save_file({"attention.proj.weight": weight}, path)
    model = torch.nn.Module()
    _add_linear(model, "attention.proj", rows=4, cols=CONVROT_GROUP_SIZE)

    result = _read(path, model, lambda *_args, **_kwargs: None, storage="int8")

    assert result is not None
    stored_weight = result.state_dict["attention.proj.weight"]
    stored_scale = result.state_dict["attention.proj.weight_scale"]
    marker = result.state_dict["attention.proj.comfy_quant"]
    expected = quantize_dense_to_int8convrot(weight, "attention.proj", row_chunk=256)
    assert torch.equal(stored_weight, expected.weight)
    assert torch.equal(stored_scale, expected.weight_scale)
    assert stored_weight.dtype == torch.int8
    assert stored_scale.dtype == torch.float32 and stored_scale.shape == (4, 1)
    assert parse_comfy_quant_marker(marker) == {
        "format": "int8_tensorwise",
        "convrot": True,
        "convrot_groupsize": 256,
    }
    assert extract_int8_convrot_markers(result.state_dict.copy()) == {
        "attention.proj": parse_comfy_quant_marker(marker)
    }
    assert result.nvfp4_payloads == {} and result.generated_fp8 == frozenset()


def test_int8_qkv_views_receive_independent_per_projection_scales(tmp_path) -> None:
    path = tmp_path / "int8-qkv.safetensors"
    qkv = torch.cat(
        (
            torch.full((2, CONVROT_GROUP_SIZE), 2.0),
            torch.full((2, CONVROT_GROUP_SIZE), 20.0),
            torch.full((2, CONVROT_GROUP_SIZE), 200.0),
        )
    ).to(torch.bfloat16)
    save_file({"layers.attention.qkv.weight": qkv}, path)
    model = torch.nn.Module()
    for name in ("to_q", "to_k", "to_v"):
        _add_linear(model, f"transformer.attention.{name}", rows=2, cols=CONVROT_GROUP_SIZE)

    def split(sd):
        q, k, v = sd["layers.attention.qkv.weight"].chunk(3, dim=0)
        return {
            "transformer.attention.to_q.weight": q,
            "transformer.attention.to_k.weight": k,
            "transformer.attention.to_v.weight": v,
        }

    result = _read(path, model, lambda *_args, **_kwargs: None, storage="int8", convert=split)

    assert result is not None
    scales = [
        result.state_dict[f"transformer.attention.{name}.weight_scale"][0, 0].item()
        for name in ("to_q", "to_k", "to_v")
    ]
    assert scales[0] < scales[1] < scales[2]
    assert scales[1] / scales[0] == pytest.approx(10.0)
    assert scales[2] / scales[0] == pytest.approx(100.0)


def test_int8_candidate_shape_and_skip_patterns_are_checked_before_read(tmp_path, monkeypatch) -> None:
    path = tmp_path / "unsupported-int8.safetensors"
    save_file(
        {
            "attention.bad_width.weight": torch.ones((4, CONVROT_GROUP_SIZE - 1), dtype=torch.bfloat16),
            "attention.protected.weight": torch.ones((4, CONVROT_GROUP_SIZE), dtype=torch.bfloat16),
        },
        path,
    )
    model = torch.nn.Module()
    _add_linear(model, "attention.bad_width", rows=4, cols=CONVROT_GROUP_SIZE - 1)
    _add_linear(model, "attention.protected", rows=4, cols=CONVROT_GROUP_SIZE)
    events: list[tuple[str, str]] = []
    _track_reads(monkeypatch, events)

    result = _read(
        path,
        model,
        lambda *_args, **_kwargs: None,
        storage="int8",
        skip_patterns=("protected",),
    )

    assert result is not None
    assert result.state_dict["attention.bad_width.weight"].dtype == torch.bfloat16
    assert result.state_dict["attention.protected.weight"].dtype == torch.bfloat16
    assert all(not key.endswith(".comfy_quant") for key in result.state_dict)
    assert len([event for event in events if event[0] == "read"]) == 2


def test_int8_fp16_tiny_weights_decode_safely_and_fallback_readmits(tmp_path, monkeypatch) -> None:
    path = tmp_path / "int8-tiny.safetensors"
    weight = torch.full((1, CONVROT_GROUP_SIZE), 1e-6, dtype=torch.float16)
    save_file({"attention.proj.weight": weight}, path)
    model = torch.nn.Module()
    _add_linear(model, "attention.proj", rows=1, cols=CONVROT_GROUP_SIZE)

    result = _read(path, model, lambda *_args, **_kwargs: None, storage="int8", dtype=torch.float16)

    assert result is not None
    decoded = dequantize_convrot_weight(
        result.state_dict["attention.proj.weight"],
        result.state_dict["attention.proj.weight_scale"],
        True,
        torch.float16,
    )
    assert torch.equal(decoded, weight)

    events: list[tuple[str, str]] = []
    _track_reads(monkeypatch, events)
    admissions, reserve = _record_admissions(monkeypatch, events)
    monkeypatch.setattr(dense_weights, "_int8_decoded_fits_dtype", lambda *_args: False)
    fallback = _read(path, model, reserve, storage="int8", dtype=torch.float16)

    assert fallback is not None
    assert fallback.state_dict["attention.proj.weight"].dtype == torch.float16
    assert not any(key.endswith(".comfy_quant") for key in fallback.state_dict)
    assert len(admissions) == 2
    reserve_positions = [index for index, event in enumerate(events) if event[0] == "reserve"]
    read_positions = [index for index, event in enumerate(events) if event[0] == "read"]
    assert reserve_positions[1] > read_positions[0]


def test_int8_rotation_overflow_re_admits_finite_dense_weight(tmp_path, caplog) -> None:
    caplog.set_level(logging.INFO, logger=dense_weights.__name__)
    path = tmp_path / "int8-overflow.safetensors"
    weight = torch.full((1, CONVROT_GROUP_SIZE), torch.finfo(torch.bfloat16).max, dtype=torch.bfloat16)
    save_file({"attention.proj.weight": weight}, path)
    model = torch.nn.Module()
    _add_linear(model, "attention.proj", rows=1, cols=CONVROT_GROUP_SIZE)
    admissions = 0

    def reserve(_cache_bytes, *, host_bytes_needed):
        nonlocal admissions
        admissions += 1
        return None

    result = _read(path, model, reserve, storage="int8")

    assert result is not None
    assert admissions == 2
    assert result.state_dict["attention.proj.weight"].dtype == torch.bfloat16
    assert not any(key.endswith(".comfy_quant") for key in result.state_dict)
    assert "fell back 1" in caplog.text
    assert "FP32 rotation overflowed" in caplog.text


def test_int8_encoder_keeps_finite_bf16_weights_dense_when_runtime_scale_rounds_to_infinity(tmp_path) -> None:
    path = tmp_path / "int8-bf16-overflow.safetensors"
    weight = (build_regular_hadamard(CONVROT_GROUP_SIZE)[0].sign() * (torch.finfo(torch.bfloat16).max / 16)).bfloat16()[
        None
    ]
    assert torch.isfinite(weight).all()
    save_file({"attention.proj.weight": weight}, path)
    model = torch.nn.Module()
    _add_linear(model, "attention.proj", rows=1, cols=CONVROT_GROUP_SIZE)

    reference_payload = quantize_dense_to_int8convrot(weight, "attention.proj", row_chunk=256)
    runtime_scaled = reference_payload.weight.to(torch.bfloat16)
    runtime_scaled.mul_(reference_payload.weight_scale.to(torch.bfloat16))
    assert torch.isinf(runtime_scaled).any()

    admissions = 0

    def reserve(_cache_bytes, *, host_bytes_needed):
        nonlocal admissions
        admissions += 1

    result = _read(path, model, reserve, storage="int8")

    assert result is not None
    assert admissions == 2
    assert result.state_dict["attention.proj.weight"].dtype is torch.bfloat16
    assert not any(key.endswith(".comfy_quant") for key in result.state_dict)


def test_int8_nonfinite_source_is_rejected_without_dense_fallback(tmp_path) -> None:
    path = tmp_path / "int8-nonfinite.safetensors"
    weight = torch.ones((1, CONVROT_GROUP_SIZE), dtype=torch.bfloat16)
    weight[0, 0] = torch.nan
    save_file({"attention.proj.weight": weight}, path)
    model = torch.nn.Module()
    _add_linear(model, "attention.proj", rows=1, cols=CONVROT_GROUP_SIZE)
    admissions = 0

    def reserve(_cache_bytes, *, host_bytes_needed):
        nonlocal admissions
        admissions += 1
        return None

    with pytest.raises(ValueError, match="attention.proj.*non-finite"):
        _read(path, model, reserve, storage="int8")
    assert admissions == 1


def test_int8_admission_includes_row_scales_marker_and_rotation_scratch(tmp_path, monkeypatch) -> None:
    path = tmp_path / "int8-admission.safetensors"
    weight = torch.ones((4, CONVROT_GROUP_SIZE), dtype=torch.bfloat16)
    save_file({"attention.proj.weight": weight}, path)
    model = torch.nn.Module()
    _add_linear(model, "attention.proj", rows=4, cols=CONVROT_GROUP_SIZE)
    events: list[tuple[str, str]] = []
    _track_reads(monkeypatch, events)
    admissions, reserve = _record_admissions(monkeypatch, events)

    result = _read(path, model, reserve, storage="int8")

    assert result is not None
    assert len(admissions) == 1
    expected_outputs = weight.numel() + weight.shape[0] * torch.float32.itemsize + len(dense_weights._INT8_MARKER_BYTES)
    assert admissions[0]["folded_output_bytes"] == expected_outputs
    expected_scratch = (
        weight.shape[0] * weight.shape[1] * dense_weights._SCRATCH_BYTES_PER_ELEMENT
        + CONVROT_GROUP_SIZE**2 * torch.float32.itemsize
    )
    assert admissions[0]["extra_host_bytes"] >= weight.numel() * weight.element_size() + expected_scratch
