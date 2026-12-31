"""A cold load reports what its packed layers may do; a cache hit does not report again."""

from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

import invokeai.backend.quantization.nvfp4_capability as caps
import invokeai.backend.quantization.nvfp4_matmul as nvfp4_matmul
from invokeai.backend.model_manager.load.load_default import ModelLoader
from invokeai.backend.model_manager.load.model_cache.model_cache import ModelCache
from invokeai.backend.quantization.nvfp4 import NVFP4Linear
from tests.fixtures.quantized_payloads import nvfp4_signed_tensors


class _PackedModel(torch.nn.Module):
    """One packed NVFP4 layer beside a plain bf16 norm: the norm's dtype is what activations will have."""

    def __init__(self) -> None:
        super().__init__()
        tensors, _ = nvfp4_signed_tensors("proj", torch.rand(128, 64) > 0.5)
        self.proj = NVFP4Linear(tensors["proj.weight"], tensors["proj.weight_scale"], tensors["proj.weight_scale_2"])
        self.norm = torch.nn.LayerNorm(64).to(torch.bfloat16)


def _loader(tmp_path: Path) -> tuple[ModelLoader, ModelCache, SimpleNamespace]:
    cache = ModelCache(
        execution_device_working_mem_gb=1,
        enable_partial_loading=False,
        keep_ram_copy_of_weights=True,
        max_ram_cache_size_gb=64,
        execution_device="cpu",
        storage_device="cpu",
        shared_cpu_weights=None,
        logger=MagicMock(),
    )
    cache._logger.logger.getEffectiveLevel.return_value = 20
    loader = ModelLoader.__new__(ModelLoader)
    loader._torch_dtype = torch.float32
    loader._torch_device = torch.device("cpu")
    loader._ram_cache = cache
    loader._app_config = SimpleNamespace(log_memory_usage=False)
    loader._logger = MagicMock()
    loader.config_check = None
    loader._get_model_path = lambda _config: tmp_path  # type: ignore[method-assign]
    loader.get_size_fs = lambda *_args: 123  # type: ignore[method-assign]
    loader._get_host_bytes_needed = lambda *_args: 0  # type: ignore[method-assign]
    loader._load_model = MagicMock(return_value=_PackedModel())  # type: ignore[method-assign]
    loader._report_inert_fp8_request = lambda *_args: None  # type: ignore[method-assign]
    config = SimpleNamespace(
        base="base", type="type", name="model", key="model", path=str(tmp_path), repo_variant=None, submodels=None
    )
    return loader, cache, config


def test_a_cold_load_reports_once_per_load(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(caps, "_probe_native_compute", lambda key: pytest.fail("a load launched the probe"))
    nvfp4_matmul.set_nvfp4_compute_enabled(True)
    loader, cache, config = _loader(tmp_path)
    claims = []
    try:
        claims.append(loader._load_and_cache(config)[1])
        claims.append(loader._load_and_cache(config)[1])  # a cache hit
    finally:
        nvfp4_matmul.set_nvfp4_compute_enabled(None)
        for claim in claims:
            if claim is not None:
                claim.release()
        cache.shutdown()

    (line,) = [call.args[0] for call in loader._logger.info.call_args_list]
    assert line.startswith("model: nvfp4_compute is on, but cpu cannot run native NVFP4 (")
    assert line.endswith("): 1 packed NVFP4 layer(s) decode per forward.")


class _DecisionFreeLoader(ModelLoader):
    """Like the T5 and GGUF loaders: its cache key never asks for a load decision, and none may be made."""

    def _cache_key_variant(self, config, submodel_type=None) -> str:
        return ""

    def _decision(self, config, submodel_type):
        pytest.fail("reporting made a load decision")


def _decision_free_loader(tmp_path: Path, model: torch.nn.Module) -> tuple[ModelLoader, ModelCache, SimpleNamespace]:
    loader, cache, config = _loader(tmp_path)
    loader.__class__ = _DecisionFreeLoader
    loader._load_model = MagicMock(return_value=model)  # type: ignore[method-assign]
    return loader, cache, config


def _load_once(loader: ModelLoader, cache: ModelCache, config: SimpleNamespace) -> list[str]:
    nvfp4_matmul.set_nvfp4_compute_enabled(False)
    claim = None
    try:
        _, claim = loader._load_and_cache(config)
    finally:
        nvfp4_matmul.set_nvfp4_compute_enabled(None)
        if claim is not None:
            claim.release()
        cache.shutdown()
    return [call.args[0] for call in loader._logger.info.call_args_list]


def test_a_loader_that_never_decides_still_gets_a_report(tmp_path: Path) -> None:
    loader, cache, config = _decision_free_loader(tmp_path, _PackedModel())

    assert _load_once(loader, cache, config) == [
        "model: nvfp4_compute is off: 1 packed NVFP4 layer(s) decode per forward."
    ]


def test_a_model_without_packed_layers_makes_no_decision_and_logs_no_report(tmp_path: Path) -> None:
    loader, cache, config = _decision_free_loader(tmp_path, torch.nn.Linear(4, 4))

    assert _load_once(loader, cache, config) == []


def test_a_packed_model_without_any_plain_weight_is_reported_all_the_same(tmp_path: Path) -> None:
    """The report names no dtype, so nothing about the model's other weights is needed for it."""
    loader, cache, config = _decision_free_loader(tmp_path, torch.nn.Sequential(_PackedModel().proj))

    assert _load_once(loader, cache, config) == [
        "model: nvfp4_compute is off: 1 packed NVFP4 layer(s) decode per forward."
    ]


def test_a_device_adopting_shared_weights_gets_its_own_report(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The device that adopts another device's CPU weights never runs the loader, but its qualification is the one
    that matters for its layers, so the report is made there too."""
    loader, cache, config = _decision_free_loader(tmp_path, _PackedModel())
    adopted = _PackedModel()
    loader._load_model = MagicMock(side_effect=AssertionError("read the model from disk"))  # type: ignore[method-assign]
    loader._try_adopt_shared_weights = lambda cache_key, adoption: adopted  # type: ignore[method-assign]
    store = SimpleNamespace(pin_for_adoption=lambda cache_key: nullcontext(object()), enable_shell_capture=False)
    monkeypatch.setattr(ModelCache, "shared_cpu_weights", property(lambda self: store))
    real_put = cache.put
    cache.put = lambda key, **kwargs: real_put(key, **{k: v for k, v in kwargs.items() if k != "adoption"})  # type: ignore[method-assign]

    assert _load_once(loader, cache, config) == [
        "model: nvfp4_compute is off: 1 packed NVFP4 layer(s) decode per forward."
    ]
