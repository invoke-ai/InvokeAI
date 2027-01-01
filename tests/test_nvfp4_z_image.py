from types import SimpleNamespace

import pytest
import torch
from diffusers.models.attention_processor import Attention
from diffusers.models.transformers.transformer_z_image import ZSingleStreamAttnProcessor
from safetensors.torch import save_file

from invokeai.app.invocations.z_image.z_image_denoise import Z_IMAGE_SHIFT_FIT, ZImageDenoiseInvocation
from invokeai.backend.model_manager.load.model_cache.model_cache import ModelCache
from invokeai.backend.model_manager.load.model_loaders import z_image
from invokeai.backend.quantization.nvfp4 import NVFP4Linear
from invokeai.backend.util.devices import TorchDevice
from invokeai.backend.z_image.nvfp4_projections import NVFP4ZSingleStreamAttnProcessor
from scripts.nvfp4_z_image import make_denoiser, resident_transformer
from tests.fixtures.quantized_payloads import comfy_quant_marker, nvfp4_tensors

CPU = torch.device("cpu")


class _TinyTransformer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.cap_embedder = torch.nn.Linear(128, 128)
        block = torch.nn.Module()
        block.attention = Attention(query_dim=128, heads=1, dim_head=128, processor=ZSingleStreamAttnProcessor())
        self.layers = torch.nn.ModuleList([block])


@pytest.fixture
def checkpoint_factory(tmp_path, monkeypatch):
    monkeypatch.setattr(z_image, "_build_z_image_transformer", _TinyTransformer)

    def write(source):
        path = tmp_path / "z_image_turbo.safetensors"
        state = _TinyTransformer().to(torch.bfloat16).state_dict()
        metadata = None
        if source == "fp8":
            state["layers.0.attention.to_q.weight"] = state["layers.0.attention.to_q.weight"].to(torch.float8_e4m3fn)
        elif source != "dense":
            if source == "modelopt":
                metadata = {"quantization": "nvfp4"}
            for name in ("to_q", "to_k", "to_v"):
                layer = f"layers.0.attention.{name}"
                codes = torch.full((128, 128), 2, dtype=torch.uint8)
                state.update(nvfp4_tensors(layer, codes, block_scale=2.0, global_scale=0.25))
                if source != "modelopt":
                    state[f"{layer}.comfy_quant"] = comfy_quant_marker({"format": "nvfp4"})
                if source != "uncalibrated" or name != "to_k":
                    state[f"{layer}.input_scale"] = torch.tensor(1.0 if source == "unit_scale" else 0.75)
        save_file(state, path, metadata=metadata)
        return path

    return write


@pytest.mark.parametrize("source, calibrated", [("dense", False), ("comfy", True)])
def test_loads_resident_packed_qkv_with_grouping(checkpoint_factory, source, calibrated):
    path = checkpoint_factory(source)
    prior_device = TorchDevice.get_session_device()
    with resident_transformer(path, CPU, size=1024) as (model, has_static_scales):
        assert TorchDevice.get_session_device() == CPU
        assert has_static_scales is calibrated
        assert not model.training
        attention = model.layers[0].attention
        assert isinstance(attention.processor, NVFP4ZSingleStreamAttnProcessor)
        for projection in (attention.to_q, attention.to_k, attention.to_v):
            assert isinstance(projection, NVFP4Linear)
            assert projection.weight.dtype == torch.uint8 and projection.weight.device == CPU
            assert hasattr(projection, "input_scale") is calibrated
            if calibrated:
                assert projection.input_scale.item() == 0.75
    assert TorchDevice.get_session_device() == prior_device


@pytest.mark.parametrize(
    "source, match", [("fp8", "dense BF16"), ("modelopt", "Comfy"), ("uncalibrated", "static input scales")]
)
def test_refuses_other_quantization_formats_before_loading(checkpoint_factory, source, match, monkeypatch):
    path = checkpoint_factory(source)

    def forbidden(*args, **kwargs):
        pytest.fail("A refused checkpoint reached the model loader")

    monkeypatch.setattr(z_image.ZImageCheckpointModel, "load_model", forbidden)
    with pytest.raises(ValueError, match=match), resident_transformer(path, CPU, size=1024):
        pytest.fail("A refused checkpoint became resident")


def test_refuses_calibrated_2048_before_constructing_the_model_cache(checkpoint_factory, monkeypatch):
    path = checkpoint_factory("comfy")

    def forbidden(*args, **kwargs):
        pytest.fail("The incompatible checkpoint reached cache or model loading")

    monkeypatch.setattr(ModelCache, "__init__", forbidden)
    monkeypatch.setattr(z_image.ZImageCheckpointModel, "load_model", forbidden)
    with pytest.raises(ValueError, match="--size 1024"), resident_transformer(path, CPU, size=2048):
        pytest.fail("The incompatible checkpoint became resident")


def test_restores_session_device_and_unlocks_on_workload_failure(checkpoint_factory, monkeypatch):
    path = checkpoint_factory("comfy")
    shutdown = ModelCache.shutdown
    shutdown_locks = []

    def observe_shutdown(cache):
        shutdown_locks.append(cache.locks_held())
        shutdown(cache)

    monkeypatch.setattr(ModelCache, "shutdown", observe_shutdown)
    monkeypatch.setattr(TorchDevice._session_device, "device", torch.device("meta"), raising=False)
    with pytest.raises(RuntimeError, match="workload failed"), resident_transformer(path, CPU, size=1024):
        raise RuntimeError("workload failed")
    assert TorchDevice.get_session_device() == torch.device("meta")
    assert shutdown_locks == [0]
    with resident_transformer(path, CPU, size=1024) as (_, calibrated):
        assert calibrated


def test_unit_input_scale_is_not_static_calibration(checkpoint_factory):
    path = checkpoint_factory("unit_scale")
    with pytest.raises(RuntimeError, match="calibration mode"), resident_transformer(path, CPU, size=1024):
        pytest.fail("The dynamic packer would have been timed as calibrated")


def test_reuses_seeded_inputs_and_returns_each_euler_prediction():
    class Transformer(torch.nn.Module):
        dtype = torch.bfloat16
        config = SimpleNamespace(in_channels=2, cap_feat_dim=4)

        def forward(self, *, x, t, cap_feats, return_dict):
            assert not return_dict
            assert len(x) == len(cap_feats) == 1
            assert x[0].shape == (2, 1, 4, 4) and t.shape == (1,)
            assert x[0].dtype == t.dtype == cap_feats[0].dtype == torch.bfloat16
            return ([(x[0].float() * 0.5 + t.float() * cap_feats[0][0, 0].float()).bfloat16()],)

    seed = 171
    model = Transformer()
    denoise = make_denoiser(model, CPU, size=32, tokens=3, seed=seed)
    actual = denoise()
    assert len(actual) == 9

    latents = ZImageDenoiseInvocation._get_noise(None, 1, 2, 32, 32, torch.bfloat16, CPU, seed)
    sigmas = ZImageDenoiseInvocation._get_sigmas(None, Z_IMAGE_SHIFT_FIT.shift(4), 8)
    caption = torch.randn((3, 4), generator=torch.Generator().manual_seed(seed), dtype=torch.bfloat16)
    for index, sigma in enumerate(sigmas[:-1]):
        time = torch.tensor(1.0 - sigma, dtype=torch.bfloat16).float()
        expected = (latents.float().squeeze(0).unsqueeze(1) / 2 + time * caption[0, 0].float()).bfloat16()
        assert torch.equal(actual[index], expected)
        latents = (latents.float() - (sigmas[index + 1] - sigma) * expected.float().squeeze(1)).bfloat16()
    assert torch.equal(actual[-1], latents)
    assert all(torch.equal(first, second) for first, second in zip(actual, denoise(), strict=True))
