"""Image helper models must wait for cache placement or bind a non-movable session to the worker."""

from types import SimpleNamespace

import pytest
import torch
from PIL import Image
from safetensors.torch import save_file
from transformers.pipelines import DepthEstimationPipeline, ZeroShotObjectDetectionPipeline

from invokeai.app.invocations.dw_openpose import DWOpenposeDetectionInvocation
from invokeai.app.invocations.fields import ImageField
from invokeai.app.invocations.pbr_maps import PBRMapsInvocation
from invokeai.app.services.config.config_default import InvokeAIAppConfig
from invokeai.app.services.model_load.model_load_default import ModelLoadService
from invokeai.app.services.shared.invocation_context import ModelsInterface
from invokeai.backend.image_util import dw_openpose, lineart_anime, mlsd, pidi
from invokeai.backend.image_util.depth_anything import depth_anything_pipeline
from invokeai.backend.image_util.grounding_dino import grounding_dino_pipeline
from invokeai.backend.image_util.object_detection.detr_object_detector import DetrObjectDetector
from invokeai.backend.image_util.pbr_maps import pbr_maps
from invokeai.backend.model_manager.load.model_cache import memory_manager
from invokeai.backend.model_manager.load.model_cache.cached_model.cached_model_only_full_load import (
    CachedModelOnlyFullLoad,
)
from invokeai.backend.model_manager.load.model_cache.model_cache import ModelCache
from invokeai.backend.util.devices import TorchDevice


def test_pbr_uses_the_cache_device_for_both_maps(monkeypatch, tmp_path):
    class TinyPBR(pbr_maps.PBR_RRDB_Net):
        def __init__(self, *_args, **_kwargs):
            torch.nn.Module.__init__(self)
            self.scale = torch.nn.Parameter(torch.zeros(1))

        def forward(self, x):
            return x * self.scale

    monkeypatch.setattr(pbr_maps, "PBR_RRDB_Net", TinyPBR)
    # An unmatched session falls back to the service's default CPU cache. A direct move to the session device
    # would lose the weights or activations. A meta label exercises this without accelerator hardware.
    monkeypatch.setattr(TorchDevice, "choose_torch_device", lambda: torch.device("meta"))
    paths = {pbr_maps.NORMAL_MAP_MODEL: tmp_path / "normal", pbr_maps.OTHER_MAP_MODEL: tmp_path / "other"}
    save_file({"scale": torch.tensor([1.0])}, paths[pbr_maps.NORMAL_MAP_MODEL])
    save_file({"scale": torch.tensor([0.5])}, paths[pbr_maps.OTHER_MAP_MODEL])
    cache = ModelCache(
        execution_device_working_mem_gb=0,
        enable_partial_loading=False,
        keep_ram_copy_of_weights=True,
        execution_device="cpu",
        shared_cpu_weights=None,
    )
    service = ModelLoadService(InvokeAIAppConfig(), cache)
    saved = []

    def save(image):
        saved.append(image)
        return ImageField(image_name=str(len(saved)))

    context = SimpleNamespace(
        images=SimpleNamespace(get_pil=lambda *a, **kw: Image.new("RGB", (4, 4), "white"), save=save),
        models=SimpleNamespace(
            load_remote_model=lambda source, loader: service.load_model_from_path(paths[source], loader)
        ),
    )
    try:
        invocation = PBRMapsInvocation(image=ImageField(image_name="input"))
        invocation.invoke(context)
        for path in paths.values():
            path.unlink()
        invocation.invoke(context)
        assert [image.getpixel((0, 0)) for image in saved] == [(255, 255, 255), (128, 128, 128), (128, 128, 128)] * 2
        assert cache.locks_held() == 0
    finally:
        cache.shutdown()


class DeviceProbe(torch.nn.Linear):
    device = torch.device("cpu")

    def to(self, device=None, dtype=None):
        if device is not None:
            self.device = torch.device(device)
        return self


def test_detr_object_detector_follows_cache_placement():
    model = DeviceProbe(2, 2)
    wrapper = DetrObjectDetector(model, SimpleNamespace())
    cache_model = CachedModelOnlyFullLoad(wrapper, torch.device("cuda:1"), wrapper.calc_size())
    cache_model.full_load_to_vram()
    assert model.device == torch.device("cuda:1")
    cache_model.full_unload_from_vram()
    assert model.device == torch.device("cpu")


@pytest.mark.parametrize(
    ("module", "load", "pipeline_type"),
    [
        (depth_anything_pipeline, depth_anything_pipeline.DepthAnythingPipeline.load_model, DepthEstimationPipeline),
        (grounding_dino_pipeline, grounding_dino_pipeline.load_grounding_dino, ZeroShotObjectDetectionPipeline),
    ],
)
def test_transformers_pipeline_waits_for_cache_placement(monkeypatch, tmp_path, module, load, pipeline_type):
    model = DeviceProbe(2, 2)
    # Exercise the real Transformers constructor's default on an accelerator host, without moving any real weights.
    monkeypatch.setattr("transformers.pipelines.base.is_torch_cuda_available", lambda: True)
    monkeypatch.setattr(module, "pipeline", lambda *, device=None, **kwargs: pipeline_type(model=model, device=device))
    if module is grounding_dino_pipeline:
        # It reads the model and processor itself, to refuse a folder with missing weights.
        processor = SimpleNamespace(tokenizer=None, image_processor=None)
        monkeypatch.setattr(module, "from_pretrained_complete", lambda *args: model)
        monkeypatch.setattr(module.AutoProcessor, "from_pretrained", lambda *args, **kwargs: processor)
    wrapper = load(tmp_path)
    assert model.device == torch.device("cpu")
    cache_model = CachedModelOnlyFullLoad(wrapper, torch.device("cuda:1"), wrapper.calc_size())
    cache_model.full_load_to_vram()
    assert model.device == torch.device("cuda:1")
    cache_model.full_unload_from_vram()
    assert model.device == torch.device("cpu")
    # Neither wrapper supports MPS, so the existing fallback must leave the model on CPU.
    CachedModelOnlyFullLoad(wrapper, torch.device("mps"), wrapper.calc_size()).full_load_to_vram()
    assert model.device == torch.device("cpu")


@pytest.mark.parametrize(
    ("device", "cuda_available", "expected_device"),
    [
        ("cuda:1", True, 1),
        ("cuda:1", False, 1),
        ("cuda", True, 2),
        ("cuda", False, 2),
        ("cpu", True, None),
        ("mps", True, None),
    ],
)
def test_openpose_selects_worker_provider_or_cpu(monkeypatch, tmp_path, device, cuda_available, expected_device):
    available = ["CPUExecutionProvider"]
    if cuda_available:
        available.append("CUDAExecutionProvider")
    monkeypatch.setattr(dw_openpose.ort, "get_available_providers", lambda: available)
    monkeypatch.setattr(dw_openpose.ort, "InferenceSession", lambda **kwargs: kwargs["providers"])
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 2)
    providers = dw_openpose.DWOpenposeDetector.create_onnx_inference_session(
        tmp_path / "model.onnx", torch.device(device)
    )
    if expected_device is not None and cuda_available:
        assert providers[0] == ("CUDAExecutionProvider", {"device_id": expected_device})
    else:
        assert providers == ["CPUExecutionProvider"]


@pytest.mark.parametrize("cache_index", [0, 1])
def test_openpose_sessions_follow_the_selected_cache_on_cold_and_warm_load(monkeypatch, tmp_path, cache_index):
    class Session:
        _model_bytes = b"onnx"

        def __init__(self, path_or_bytes, providers):
            self.provider = providers[0]

    sessions = []

    def run(detector, image, **kwargs):
        sessions.append((detector.session_det, detector.session_pose))
        return image

    monkeypatch.setattr(dw_openpose.ort, "get_available_providers", lambda: ["CUDAExecutionProvider"])
    monkeypatch.setattr(dw_openpose.ort, "InferenceSession", Session)
    monkeypatch.setattr(dw_openpose.DWOpenposeDetector, "run", run)
    # Both CUDA indices are labels. Neither needs to be present on the test host.
    monkeypatch.setattr(memory_manager, "device_is_integrated_cuda", lambda _: False)
    monkeypatch.setattr(memory_manager, "device_has_dedicated_vram", lambda _: True)
    monkeypatch.setattr(TorchDevice, "memory_available_to_process", lambda _: 2**30)
    monkeypatch.setattr(TorchDevice, "cuda_mem_get_info", lambda _: (2**30, 2**30))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _: 0)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _: 0)
    monkeypatch.setattr(torch.cuda, "memory_stats", lambda _: {})
    cache = ModelCache(
        execution_device_working_mem_gb=0,
        enable_partial_loading=False,
        keep_ram_copy_of_weights=False,
        execution_device=f"cuda:{cache_index}",
        max_ram_cache_size_gb=1,
        shared_cpu_weights=None,
    )
    service = ModelLoadService(InvokeAIAppConfig(), cache)
    installer = SimpleNamespace(download_and_cache_model=lambda source: tmp_path / source.rsplit("/", 1)[-1])
    models = ModelsInterface(
        services=SimpleNamespace(model_manager=SimpleNamespace(load=service, install=installer)),
        data=None,
        util=SimpleNamespace(signal_progress=lambda _: None),
    )
    images = SimpleNamespace(
        get_pil=lambda *args: Image.new("RGB", (4, 4)),
        save=lambda **kwargs: SimpleNamespace(image_name="result", width=4, height=4),
    )
    context = SimpleNamespace(models=models, images=images)
    invocation = DWOpenposeDetectionInvocation(image=ImageField(image_name="input"))
    try:
        # An unregistered worker falls back to the default cache. The cache's own worker then reuses both sessions.
        monkeypatch.setattr(TorchDevice, "get_session_device", lambda: torch.device("cuda:1"))
        invocation.invoke(context)
        monkeypatch.setattr(TorchDevice, "get_session_device", lambda: cache.execution_device)
        invocation.invoke(context)
        assert sessions[0] == sessions[1]
        for session in sessions[1]:
            assert session.provider == ("CUDAExecutionProvider", {"device_id": cache_index})
        assert cache.locks_held() == 0
    finally:
        cache.shutdown()


@pytest.mark.parametrize(
    ("module", "constructor", "load"),
    [
        (lineart_anime, "UnetGenerator", lineart_anime.LineartAnimeEdgeDetector.load_model),
        (mlsd, "MobileV2_MLSD_Large", mlsd.MLSDDetector.load_model),
        (pidi, "pidinet", pidi.PIDINetDetector.load_model),
    ],
)
def test_detector_restores_foreign_checkpoint_storage_on_cpu(monkeypatch, tmp_path, module, constructor, load):
    monkeypatch.setattr(module, constructor, lambda *a, **kw: torch.nn.Linear(2, 1, bias=False))
    checkpoint = tmp_path / "model.pth"
    weight = torch.tensor([[3.0, 5.0]])
    state = {"weight": weight}
    with monkeypatch.context() as save:
        # Give the storage a device tag that cannot possibly be resolved on the test host.
        save.setattr(torch.serialization, "location_tag", lambda storage: "foreign:1")
        torch.save({"state_dict": state} if module is pidi else state, checkpoint)

    model = load(checkpoint)
    torch.testing.assert_close(model.weight, weight)
