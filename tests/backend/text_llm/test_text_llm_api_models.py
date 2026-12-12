"""Tests for TextLLM API request/response models and validation."""

from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Callable
from unittest.mock import MagicMock, patch

import pytest
import torch
from PIL import Image
from pydantic import ValidationError
from transformers import (
    AutoProcessor,
    LlavaOnevisionForConditionalGeneration,
    LlavaOnevisionProcessor,
    PreTrainedTokenizerBase,
    ProcessorMixin,
)

from invokeai.app.api.dependencies import ApiDependencies
from invokeai.app.api.routers.utilities import (
    ExpandPromptRequest,
    ExpandPromptResponse,
    ImageToPromptRequest,
    _model_load_lock,
    _run_expand_prompt,
    _run_image_to_prompt,
)
from invokeai.backend.model_manager.load.model_cache.model_cache import MODEL_LOAD_LOCK
from invokeai.backend.model_manager.taxonomy import ModelType, SubModelType
from invokeai.backend.util.device_pool import GENERATION_DEVICE_POOL
from invokeai.backend.util.devices import TorchDevice
from tests.fixtures.device_pool import GPU0, GPU1, two_gpu_pool
from tests.fixtures.loader_seams import admission_cache
from tests.fixtures.model_roles import encoder_file


class TestExpandPromptRequest:
    def test_defaults(self):
        req = ExpandPromptRequest(prompt="a cat", model_key="abc-123")
        assert req.max_tokens == 300
        assert req.system_prompt is None
        assert req.seed is None

    def test_max_tokens_upper_bound(self):
        """max_tokens should be capped at 2048."""
        with pytest.raises(ValidationError):
            ExpandPromptRequest(prompt="a cat", model_key="abc-123", max_tokens=2049)

    def test_max_tokens_lower_bound(self):
        """max_tokens must be at least 1."""
        with pytest.raises(ValidationError):
            ExpandPromptRequest(prompt="a cat", model_key="abc-123", max_tokens=0)

    def test_max_tokens_valid_range(self):
        req = ExpandPromptRequest(prompt="a cat", model_key="abc-123", max_tokens=2048)
        assert req.max_tokens == 2048
        req2 = ExpandPromptRequest(prompt="a cat", model_key="abc-123", max_tokens=1)
        assert req2.max_tokens == 1

    def test_custom_system_prompt(self):
        req = ExpandPromptRequest(prompt="a cat", model_key="abc-123", system_prompt="Be brief.")
        assert req.system_prompt == "Be brief."

    def test_seed_range(self):
        assert ExpandPromptRequest(prompt="a cat", model_key="abc-123", seed=42).seed == 42
        with pytest.raises(ValidationError):
            ExpandPromptRequest(prompt="a cat", model_key="abc-123", seed=-1)


class TestImageToPromptRequest:
    def test_defaults(self):
        req = ImageToPromptRequest(image_name="img.png", model_key="abc-123")
        assert "Describe" in req.instruction

    def test_custom_instruction(self):
        req = ImageToPromptRequest(image_name="img.png", model_key="abc-123", instruction="What is this?")
        assert req.instruction == "What is this?"


class TestExpandPromptResponse:
    def test_success_response(self):
        resp = ExpandPromptResponse(expanded_prompt="A detailed scene", seed=42)
        assert resp.expanded_prompt == "A detailed scene"
        assert resp.seed == 42
        assert resp.error is None

    def test_error_response(self):
        resp = ExpandPromptResponse(expanded_prompt="", seed=42, error="Model failed")
        assert resp.error == "Model failed"


def _model() -> MagicMock:
    model = MagicMock()
    model.parameters.side_effect = lambda: iter([torch.nn.Parameter(torch.zeros(1))])
    return model


def _loaded(model: object, text_side: dict[SubModelType, object]) -> Callable[..., MagicMock]:
    """`load_model` for a TextLLM: the model itself, or the tokenizer or processor its loader serves."""

    def load_model(config: object, submodel_type: SubModelType | None = None, **kwargs: object) -> MagicMock:
        loaded = MagicMock()
        if submodel_type is None:
            loaded.compute_device = torch.device("cpu")
            loaded.model_on_device.return_value.__enter__.return_value = (None, model)
        else:
            loaded.model = text_side[submodel_type]
            loaded.model_in_ram.return_value = nullcontext(loaded.model)
        return loaded

    return load_model


def test_expand_prompt_uses_fresh_seed() -> None:
    services = MagicMock()
    services.model_manager.store.get_model.return_value = MagicMock(type=ModelType.TextLLM, path="model")
    services.model_manager.load.load_model.side_effect = _loaded(
        _model(), {SubModelType.Tokenizer: MagicMock(spec=PreTrainedTokenizerBase)}
    )

    with (
        patch.object(ApiDependencies, "invoker", MagicMock(services=services), create=True),
        patch("invokeai.app.api.routers.utilities.get_random_seed", return_value=123),
        patch("invokeai.app.api.routers.utilities.TextLLMPipeline") as pipeline_class,
    ):
        pipeline_class.return_value.run.return_value = "expanded"
        assert _run_expand_prompt("cat", "model", 10, None, None, None, "user") == ("expanded", 123)
        assert pipeline_class.return_value.run.call_args.kwargs["seed"] == 123

        pipeline_class.return_value.run.reset_mock()
        assert _run_expand_prompt("cat", "model", 10, None, 456, None, "user") == ("expanded", 456)
        assert pipeline_class.return_value.run.call_args.kwargs["seed"] == 456


def test_expand_prompt_accepts_an_encoder_record_that_serves_as_a_text_llm_and_loads_its_view() -> None:
    loaded_configs: list[object] = []
    inner = _loaded(_model(), {SubModelType.Tokenizer: MagicMock(spec=PreTrainedTokenizerBase)})

    def load_model(config: object, submodel_type: SubModelType | None = None, **kwargs: object) -> MagicMock:
        loaded_configs.append(config)
        return inner(config, submodel_type)

    services = MagicMock()
    services.model_manager.store.get_model.return_value = encoder_file("enc")
    services.model_manager.load.load_model.side_effect = load_model

    with (
        patch.object(ApiDependencies, "invoker", MagicMock(services=services), create=True),
        patch("invokeai.app.api.routers.utilities.TextLLMPipeline") as pipeline_class,
    ):
        pipeline_class.return_value.run.return_value = "expanded"
        assert _run_expand_prompt("cat", "enc", 10, None, 1, None, "user") == ("expanded", 1)

    assert loaded_configs and all(
        c.type is ModelType.TextLLM and c.role_of is ModelType.Qwen35Encoder for c in loaded_configs
    )  # type: ignore[attr-defined]


def test_expand_prompt_refuses_an_encoder_record_without_the_text_llm_role() -> None:
    services = MagicMock()
    services.model_manager.store.get_model.return_value = encoder_file("enc", serves_text_llm=False)

    with patch.object(ApiDependencies, "invoker", MagicMock(services=services), create=True):
        with pytest.raises(ValueError, match="not a TextLLM model"):
            _run_expand_prompt("cat", "enc", 10, None, 1, None, "user")
    services.model_manager.load.load_model.assert_not_called()


def test_expand_prompt_with_an_image_runs_it_through_the_processor() -> None:
    """The stored image reaches the pipeline as RGB, next to the model's processor, whose tokenizer is reused.

    Both come from the model loader, not from the model's path: a single-file Text LLM has no folder to read them
    from, and its loader serves vendored ones.
    """
    processor = MagicMock(spec=ProcessorMixin)
    processor.tokenizer = MagicMock(spec=PreTrainedTokenizerBase)
    services = MagicMock()
    services.model_manager.store.get_model.return_value = MagicMock(
        type=ModelType.TextLLM, path="upsampler.safetensors", supports_images=True
    )
    services.model_manager.load.load_model.side_effect = _loaded(_model(), {SubModelType.Processor: processor})
    services.images.get_pil_image.return_value = Image.new("RGBA", (8, 8))

    with (
        patch.object(ApiDependencies, "invoker", MagicMock(services=services), create=True),
        patch("invokeai.app.api.routers.utilities.TextLLMPipeline") as pipeline_class,
    ):
        pipeline_class.return_value.run.return_value = "expanded"
        _run_expand_prompt("she waves", "model", 10, None, 1, None, "user", image_name="frame.png")

    services.images.get_pil_image.assert_called_once_with("frame.png")
    # The processor, then the model: no tokenizer of its own.
    load_calls = services.model_manager.load.load_model.call_args_list
    assert [call.args[1] if len(call.args) > 1 else None for call in load_calls] == [SubModelType.Processor, None]
    assert pipeline_class.call_args.args[1:] == (processor.tokenizer, processor)
    assert pipeline_class.return_value.run.call_args.kwargs["image"].mode == "RGB"


def _services_recording_devices(model: object, seen: list[object]) -> MagicMock:
    """Model-manager services whose load and image read record the thread's session device."""
    loaded_model = MagicMock(compute_device=GPU1)
    loaded_model.model_on_device.return_value.__enter__.return_value = (None, model)
    loaded_model.model = MagicMock(spec=PreTrainedTokenizerBase)
    loaded_model.model_in_ram.return_value = nullcontext(loaded_model.model)
    services = MagicMock()

    def load_model(*args: object, **kwargs: object) -> MagicMock:
        submodel = args[1] if len(args) > 1 else None
        label = "load" if submodel is None else f"load {submodel.value}"
        seen.append((label, TorchDevice.get_session_device()))
        return loaded_model

    def read_image(name: str) -> Image.Image:
        seen.append(("image read", TorchDevice.get_session_device()))
        return Image.new("RGB", (8, 8))

    services.model_manager.load.load_model.side_effect = load_model
    services.images.get_pil_image.side_effect = read_image
    return services


def _recording(seen: list[object], label: str, result: object) -> Callable[..., object]:
    def record(*args: object, **kwargs: object) -> object:
        seen.append((label, TorchDevice.get_session_device()))
        return result

    return record


def _borrow_recording_load_lock(seen: list[object]) -> Callable[[str], object]:
    """The real off-queue borrow, noting whether the model-load lock was already held."""
    real = GENERATION_DEVICE_POOL.try_borrow_off_queue

    def borrow(device_type: str) -> object:
        seen.append(("borrow under load lock", _model_load_lock.locked()))
        return real(device_type)

    return borrow


def test_expand_prompt_loads_and_runs_on_the_idle_gpu() -> None:
    """With a render holding GPU 0, the LLM loads into and runs on GPU 1, and the thread is unpinned after.

    The tokenizer load comes before the borrow and the borrow after the load lock, so neither disk I/O
    nor a wait for another request's load holds a GPU a session could use.
    """
    seen: list[object] = []
    services = _services_recording_devices(_model(), seen)
    services.model_manager.store.get_model.return_value = MagicMock(type=ModelType.TextLLM, path="model")

    with (
        two_gpu_pool(busy=(GPU0,)),
        patch.object(ApiDependencies, "invoker", MagicMock(services=services), create=True),
        patch.object(GENERATION_DEVICE_POOL, "try_borrow_off_queue", side_effect=_borrow_recording_load_lock(seen)),
        patch("invokeai.app.api.routers.utilities.TextLLMPipeline") as pipeline_class,
    ):
        pipeline_class.return_value.run.side_effect = _recording(seen, "run", "expanded")
        _run_expand_prompt("cat", "model", 10, None, 1, None, "user")
        assert TorchDevice.get_session_device() is None
        assert pipeline_class.return_value.run.call_args.kwargs["device"] == GPU1

    assert seen == [
        ("load tokenizer", None),
        ("borrow under load lock", True),
        ("load", GPU1),
        ("run", GPU1),
    ]


@pytest.mark.parametrize("shared", [False, True], ids=["dedicated", "shared"])
def test_image_to_prompt_loads_and_runs_on_the_idle_gpu(tmp_path: Path, shared: bool) -> None:
    model = MagicMock(spec=LlavaOnevisionForConditionalGeneration, dtype=torch.float32)
    model.parameters.side_effect = lambda: iter([torch.nn.Parameter(torch.zeros(1))])
    seen: list[object] = []
    services = _services_recording_devices(model, seen)
    services.model_manager.store.get_model.return_value = SimpleNamespace(
        type=ModelType.LlavaOnevision, path=str(tmp_path), name="llava"
    )
    cache = admission_cache()
    cache.memory_manager.host_admission_applies = lambda: shared
    services.model_manager.load.ram_cache = cache

    def read_processor(path: Path, *, local_files_only: bool):
        assert path == tmp_path.resolve() and local_files_only
        assert MODEL_LOAD_LOCK.write_lock_held_by_current_thread() is shared
        seen.append(("processor read", TorchDevice.get_session_device()))
        return MagicMock(spec=LlavaOnevisionProcessor)

    with (
        two_gpu_pool(busy=(GPU0,)),
        patch.object(ApiDependencies, "invoker", MagicMock(services=services), create=True),
        patch.object(AutoProcessor, "from_pretrained", side_effect=read_processor),
        patch.object(GENERATION_DEVICE_POOL, "try_borrow_off_queue", side_effect=_borrow_recording_load_lock(seen)),
        patch("invokeai.app.api.routers.utilities.LlavaOnevisionPipeline") as pipeline_class,
    ):
        pipeline_class.return_value.run.side_effect = _recording(seen, "run", "a photo")
        _run_image_to_prompt("frame.png", "llava", "describe", None, "user")
        assert TorchDevice.get_session_device() is None
        assert pipeline_class.return_value.run.call_args.kwargs["device"] == GPU1

    assert pipeline_class.return_value.run.call_args.kwargs["dtype"] == torch.float32
    if not shared:
        cache.make_room.assert_not_called()
    assert seen == [
        ("image read", None),
        ("processor read", None),
        ("borrow under load lock", True),
        ("load", GPU1),
        ("run", GPU1),
    ]


def test_image_to_prompt_refuses_processor_before_disk_read_or_gpu_borrow(tmp_path: Path) -> None:
    (tmp_path / "tokenizer.json").write_bytes(b"vocab")
    (tmp_path / "preprocessor_config.json").write_bytes(b"{}")
    (tmp_path / "model.safetensors").write_bytes(b"model weights are admitted separately")
    cache = admission_cache()
    cache.memory_manager.host_admission_applies = lambda: True
    cache.make_room.return_value = SimpleNamespace(ram_headroom_satisfied=False)
    services = MagicMock()
    services.model_manager.load.ram_cache = cache
    services.model_manager.store.get_model.return_value = SimpleNamespace(
        type=ModelType.LlavaOnevision, path=str(tmp_path), name="llava"
    )
    services.images.get_pil_image.return_value = Image.new("RGB", (8, 8))

    with (
        patch.object(ApiDependencies, "invoker", MagicMock(services=services), create=True),
        patch.object(AutoProcessor, "from_pretrained", side_effect=AssertionError("processor read before admission")),
        patch("invokeai.app.api.routers.utilities.idle_device_borrowed", side_effect=AssertionError("GPU borrowed")),
        pytest.raises(torch.OutOfMemoryError, match="llava.*host memory"),
    ):
        _run_image_to_prompt("frame.png", "llava", "describe", None, "user")

    cache.make_room.assert_called_once_with(0, host_bytes_needed=130 * 2**20 + 7)
    services.model_manager.load.load_model.assert_not_called()
