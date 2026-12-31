"""The checkpoint exporter writes the same dense conversions as the load path."""

import errno
import hashlib
import json
from types import SimpleNamespace

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from invokeai.backend.quantization.dense_weights import plan_dense_weights
from invokeai.backend.quantization.fp8_scaled import (
    INVOKEAI_GENERATED_FP8_HINT,
    dequantize_generated_fp8_weight,
    parse_quantization_metadata,
)
from invokeai.backend.quantization.int8_convrot import parse_comfy_quant_marker
from invokeai.backend.quantization.nvfp4 import find_nvfp4_layers
from invokeai.backend.quantization.quantized_export import write_quantized_checkpoint


def _add_linear(model: torch.nn.Module, path: str, rows: int, columns: int) -> None:
    parent = model
    *parts, name = path.split(".")
    for part in parts:
        if not hasattr(parent, part):
            parent.add_module(part, torch.nn.Module())
        parent = getattr(parent, part)
    parent.add_module(name, torch.nn.Linear(columns, rows, bias=False))


def _source_file(tmp_path, storage: str, *, rows: int | None = None, columns: int | None = None):
    shapes = {
        "fp8_invokeai": (8, 16),
        "int8": (8, 256),
        "nvfp4": (128, 64),
    }
    out_features, in_features = rows or shapes[storage][0], columns or shapes[storage][1]
    weight = (
        torch.linspace(-1.0, 1.0, out_features * in_features, dtype=torch.float32)
        .reshape(out_features, in_features)
        .to(torch.bfloat16)
    )
    extra = torch.arange(8, dtype=torch.bfloat16)
    path = tmp_path / "dense.safetensors"
    save_file(
        {"transformer.attention.proj.weight": weight, "transformer.zzz.extra": extra},
        path,
        metadata={"producer": "dense-fixture"},
    )
    model = torch.nn.Module()
    _add_linear(model, "transformer.attention.proj", out_features, in_features)
    return path, model, weight, extra


def _write(path, destination, model, storage, *, check_cancelled=lambda: None, report_progress=lambda _value: None):
    return write_quantized_checkpoint(
        path,
        destination,
        model,
        torch.bfloat16,
        storage=storage,
        device=torch.device("cpu"),
        targets=frozenset({"attention"}),
        skip_patterns=(),
        reserve=lambda *_args, **_kwargs: None,
        select=lambda names: names,
        convert=None,
        check_cancelled=check_cancelled,
        report_progress=report_progress,
    )


def test_planner_reads_only_headers_and_estimates_encoded_output(tmp_path, monkeypatch) -> None:
    path, model, weight, _extra = _source_file(tmp_path, "fp8_invokeai", rows=1024, columns=1024)
    import safetensors

    original_safe_open = safetensors.safe_open

    class HeaderOnly:
        def __init__(self, *args, **kwargs):
            self.context = original_safe_open(*args, **kwargs)

        def __enter__(self):
            handle = self.context.__enter__()

            class Handle:
                def get_tensor(self, _key):
                    pytest.fail("metadata planning must not read tensor payloads")

                def __getattr__(self, name):
                    return getattr(handle, name)

            return Handle()

        def __exit__(self, *exc):
            return self.context.__exit__(*exc)

    monkeypatch.setattr(safetensors, "safe_open", HeaderOnly)
    plan = plan_dense_weights(
        path,
        model,
        torch.bfloat16,
        storage="fp8_invokeai",
        device=torch.device("cpu"),
        targets=frozenset({"attention"}),
        skip_patterns=(),
        select=lambda names: names,
        convert=None,
    )

    assert plan.available
    assert plan.encoded_layers == ("transformer.attention.proj",)
    assert plan.estimated_output_bytes < weight.numel() * weight.element_size()


@pytest.mark.parametrize("storage", ["fp8_invokeai", "int8", "nvfp4"])
def test_export_writes_reloadable_storage_and_preserves_source(tmp_path, storage) -> None:
    source, model, original_weight, original_extra = _source_file(tmp_path, storage)
    destination = tmp_path / "staging" / "copy.safetensors"
    destination.parent.mkdir()
    before = hashlib.sha256(source.read_bytes()).digest()

    _write(source, destination, model, storage)

    assert hashlib.sha256(source.read_bytes()).digest() == before
    with safe_open(destination, framework="pt", device="cpu") as file:
        state_dict = {key: file.get_tensor(key) for key in file.keys()}
        metadata = file.metadata() or {}
    torch.testing.assert_close(state_dict["transformer.zzz.extra"], original_extra)
    encoded_weight = state_dict["transformer.attention.proj.weight"]
    if storage == "fp8_invokeai":
        assert encoded_weight.dtype is torch.float8_e4m3fn
        assert state_dict["transformer.attention.proj.weight_scale"].dtype is torch.float32
        hint = parse_quantization_metadata(metadata)["transformer.attention.proj"]
        assert hint == {"format": "float8_e4m3fn", INVOKEAI_GENERATED_FP8_HINT: True}
        decoded = dequantize_generated_fp8_weight(
            encoded_weight, state_dict["transformer.attention.proj.weight_scale"], torch.bfloat16
        )
        assert decoded.shape == original_weight.shape and torch.isfinite(decoded).all()
    elif storage == "int8":
        assert encoded_weight.dtype is torch.int8
        assert state_dict["transformer.attention.proj.weight_scale"].shape == (8, 1)
        marker = parse_comfy_quant_marker(state_dict["transformer.attention.proj.comfy_quant"])
        assert marker == {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256}
    else:
        assert encoded_weight.dtype is torch.uint8 and encoded_weight.shape == (128, 32)
        assert state_dict["transformer.attention.proj.weight_scale"].dtype is torch.float8_e4m3fn
        assert state_dict["transformer.attention.proj.weight_scale_2"].numel() == 1
        assert find_nvfp4_layers(state_dict, {}) == ["transformer.attention.proj"]
        assert json.loads(bytes(state_dict["transformer.attention.proj.comfy_quant"].tolist()).decode()) == {
            "format": "nvfp4"
        }


def test_nvfp4_export_writes_independent_markers_for_multiple_layers(tmp_path) -> None:
    first = torch.linspace(-1.0, 1.0, 128 * 64, dtype=torch.float32).reshape(128, 64).to(torch.bfloat16)
    second = torch.linspace(1.0, -1.0, 128 * 64, dtype=torch.float32).reshape(128, 64).to(torch.bfloat16)
    source = tmp_path / "multi-nvfp4.safetensors"
    save_file(
        {
            "transformer.attention.first.weight": first,
            "transformer.attention.second.weight": second,
        },
        source,
    )
    model = torch.nn.Module()
    _add_linear(model, "transformer.attention.first", 128, 64)
    _add_linear(model, "transformer.attention.second", 128, 64)
    destination = tmp_path / "staging" / "multi-nvfp4-copy.safetensors"
    destination.parent.mkdir()

    _write(source, destination, model, "nvfp4")

    with safe_open(destination, framework="pt", device="cpu") as file:
        state_dict = {key: file.get_tensor(key) for key in file.keys()}
    assert find_nvfp4_layers(state_dict, {}) == ["transformer.attention.first", "transformer.attention.second"]


def test_export_rejects_zero_eligible_layers_but_metadata_plan_explains_why(tmp_path) -> None:
    path, model, _weight, _extra = _source_file(tmp_path, "nvfp4", rows=64, columns=64)
    plan = plan_dense_weights(
        path,
        model,
        torch.bfloat16,
        storage="nvfp4",
        device=torch.device("cpu"),
        targets=frozenset({"attention"}),
        skip_patterns=(),
        select=lambda names: names,
        convert=None,
    )
    assert not plan.available
    assert "NVFP4 dimensions" in (plan.reason or "")
    destination = tmp_path / "staging" / "copy.safetensors"
    destination.parent.mkdir()
    with pytest.raises(ValueError, match="NVFP4 dimensions"):
        _write(path, destination, model, "nvfp4")
    assert not destination.exists()


def test_export_fails_before_read_when_disk_space_is_insufficient(tmp_path, monkeypatch) -> None:
    source, model, _weight, _extra = _source_file(tmp_path, "fp8_invokeai")
    destination = tmp_path / "staging" / "copy.safetensors"
    destination.parent.mkdir()
    monkeypatch.setattr(
        "invokeai.backend.quantization.quantized_export.shutil.disk_usage",
        lambda _path: SimpleNamespace(free=0),
    )

    with pytest.raises(OSError) as error:
        _write(source, destination, model, "fp8_invokeai")

    assert error.value.errno == errno.ENOSPC
    assert not destination.exists()


def test_export_progress_is_monotonic_across_matrices_and_retained_tensors(tmp_path) -> None:
    weight_a = torch.ones((128, 128), dtype=torch.bfloat16)
    weight_b = torch.full((128, 128), 2.0, dtype=torch.bfloat16)
    retained = torch.arange(16, dtype=torch.bfloat16)
    source = tmp_path / "progress.safetensors"
    save_file(
        {
            "transformer.attention.a.weight": weight_a,
            "transformer.feed_forward.b.weight": weight_b,
            "transformer.zzz.extra": retained,
        },
        source,
    )
    model = torch.nn.Module()
    _add_linear(model, "transformer.attention.a", 128, 128)
    _add_linear(model, "transformer.feed_forward.b", 128, 128)
    destination = tmp_path / "staging" / "copy.safetensors"
    destination.parent.mkdir()
    progress: list[float] = []

    _write(source, destination, model, "fp8_invokeai", report_progress=progress.append)

    assert progress[-1] == 1.0
    assert all(0 <= left <= right <= 1 for left, right in zip(progress, progress[1:], strict=False))


def test_export_cancellation_inside_nvfp4_encoder_removes_staged_file(tmp_path) -> None:
    source, model, _weight, _extra = _source_file(tmp_path, "nvfp4", rows=256, columns=64)
    destination = tmp_path / "staging" / "copy.safetensors"
    destination.parent.mkdir()
    progress: list[float] = []

    def cancel_after_progress() -> None:
        # This interval covers the single eligible layer's encoder before it reports completion at 0.85.
        if progress and progress[-1] >= 0.5:
            assert destination.is_file()
            raise RuntimeError("cancelled")

    with pytest.raises(RuntimeError, match="cancelled"):
        _write(
            source,
            destination,
            model,
            "nvfp4",
            check_cancelled=cancel_after_progress,
            report_progress=progress.append,
        )

    assert progress[-1] < 0.8
    assert not destination.exists()


def test_export_cancellation_during_metadata_planning_does_not_create_staging_file(tmp_path) -> None:
    source, model, _weight, _extra = _source_file(tmp_path, "fp8_invokeai")
    destination = tmp_path / "staging" / "copy.safetensors"
    destination.parent.mkdir()
    calls = 0

    def cancel_during_planning() -> None:
        nonlocal calls
        calls += 1
        if calls == 3:
            raise RuntimeError("cancelled")

    with pytest.raises(RuntimeError, match="cancelled"):
        _write(source, destination, model, "fp8_invokeai", check_cancelled=cancel_during_planning)

    assert calls == 3
    assert not destination.exists()
