from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from transformers import AutoProcessor, LlavaOnevisionForConditionalGeneration, LlavaOnevisionProcessor

from invokeai.app.invocations import llava_onevision_vllm as llava
from invokeai.app.invocations.model import ModelIdentifierField
from invokeai.app.services.shared.invocation_context import ModelsInterface
from invokeai.backend.model_manager.configs.llava_onevision import LlavaOnevision_Diffusers_Config
from invokeai.backend.model_manager.load.load_base import LoadedModel
from invokeai.backend.model_manager.taxonomy import ModelType
from invokeai.backend.util.devices import TorchDevice
from tests.fixtures.loader_seams import admission_cache


@pytest.fixture
def node() -> llava.LlavaOnevisionVllmInvocation:
    return llava.LlavaOnevisionVllmInvocation(
        prompt="describe",
        vllm_model=ModelIdentifierField(key="llava", hash="x", name="llava", base="any", type="llava_onevision"),
    )


def test_llava_uses_the_cpu_only_handle_even_on_an_accelerator_worker(node, monkeypatch: pytest.MonkeyPatch) -> None:
    context = MagicMock()
    context.models.get_config.return_value = node.vllm_model
    handle = context.models.load.return_value
    handle.compute_device = torch.device("cpu")
    model = MagicMock(spec=LlavaOnevisionForConditionalGeneration, dtype=torch.float32)
    handle.model_on_device.return_value.__enter__.return_value = (None, model)
    monkeypatch.setattr(TorchDevice, "choose_torch_device", lambda: torch.device("meta"))
    monkeypatch.setattr(TorchDevice, "choose_torch_dtype", lambda: torch.float16)
    monkeypatch.setattr(
        AutoProcessor, "from_pretrained", lambda *args, **kwargs: MagicMock(spec=LlavaOnevisionProcessor)
    )
    pipeline = MagicMock()
    pipeline.return_value.run.return_value = "a fox"
    monkeypatch.setattr(llava, "LlavaOnevisionPipeline", pipeline)

    assert node.invoke(context).value == "a fox"
    assert pipeline.return_value.run.call_args.kwargs["device"] == torch.device("cpu")
    assert pipeline.return_value.run.call_args.kwargs["dtype"] == torch.float32


@pytest.mark.parametrize(
    ("admitted", "error", "message"),
    [(False, torch.OutOfMemoryError, "llava.*host memory"), (True, OSError, "processor read failed")],
    ids=["host-refusal", "read-failure"],
)
def test_retained_processor_failure_does_not_protect_cached_weights(
    node, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, admitted: bool, error: type[Exception], message: str
) -> None:
    cache = admission_cache()
    cache.memory_manager.host_admission_applies = lambda: True
    cache.make_room.return_value = SimpleNamespace(ram_headroom_satisfied=admitted)
    config = LlavaOnevision_Diffusers_Config.model_construct(key="llava", path=str(tmp_path), name="llava")

    def load_cached(config, *args, **kwargs):
        entry, claim = cache.get_with_first_use_claim(config.key)
        return LoadedModel(config=config, cache_record=entry, cache=cache, first_use_claim=claim)

    def read_processor(path, *, local_files_only):
        if not admitted:
            pytest.fail("processor read after admission refusal")
        raise OSError("processor read failed")

    services = MagicMock()
    services.model_manager.store.get_model.return_value = config
    services.model_manager.load.ram_cache = cache
    services.model_manager.load.load_model.side_effect = load_cached
    context = SimpleNamespace(models=ModelsInterface(services=services, data=MagicMock(), util=MagicMock()))
    monkeypatch.setattr(AutoProcessor, "from_pretrained", read_processor)
    try:
        cache.put(config.key, torch.nn.Linear(2, 2), prefetch=True)
        record = cache.get(config.key)
        with pytest.raises(error, match=message) as retained:
            node.invoke(context)

        # The queue can retain the traceback after a failure. Invalidation must still be immediate.
        assert retained.value.__traceback__ is not None
        assert record.first_use_holds == 0
        assert not record.live_handles
        assert cache.drop_model(config.key) == 1
    finally:
        cache.shutdown()


def test_a_stale_llava_identifier_cannot_read_an_external_models_path(node) -> None:
    context = MagicMock()
    context.models.get_config.return_value = SimpleNamespace(type=ModelType.ExternalImageGenerator)
    context.models.get_absolute_path.side_effect = AssertionError("external path used for a local processor")

    with pytest.raises(ValueError, match="LLaVA OneVision"):
        node.invoke(context)
