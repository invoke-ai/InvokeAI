import threading
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
from diffusers.models.transformers.transformer_ltx2 import LTX2Attention, LTX2PerturbedAttnProcessor

from invokeai.backend.ltx2 import nvfp4_attention
from invokeai.backend.model_manager.load.model_cache.torch_module_autocast.torch_module_autocast import (
    apply_custom_layers_to_model,
)
from invokeai.backend.patches.layer_patcher import LayerPatcher
from invokeai.backend.patches.layers.lora_layer import LoRALayer
from invokeai.backend.patches.model_patch_raw import ModelPatchRaw
from invokeai.backend.quantization import nvfp4_matmul
from invokeai.backend.quantization.nvfp4 import NVFP4Linear
from invokeai.backend.util.triton_kernels import TritonKernelHealth
from tests.fixtures.quantized_payloads import nvfp4_signed_tensors


@pytest.fixture
def ltx_attention(monkeypatch):
    generator = torch.Generator().manual_seed(18)
    attention = LTX2Attention(
        query_dim=64, heads=2, kv_heads=2, dim_head=64, cross_attention_dim=64, processor=LTX2PerturbedAttnProcessor()
    )
    for name in ("to_q", "to_k", "to_v"):
        tensors, _ = nvfp4_signed_tensors(name, torch.rand((128, 64), generator=generator) >= 0.5)
        setattr(
            attention,
            name,
            NVFP4Linear(tensors[f"{name}.weight"], tensors[f"{name}.weight_scale"], tensors[f"{name}.weight_scale_2"]),
        )
    apply_custom_layers_to_model(attention)
    attention.eval()
    monkeypatch.setattr(nvfp4_matmul, "_nvfp4_compute_override", True)
    monkeypatch.setattr(nvfp4_matmul.health, "matmul_health", nvfp4_matmul.health.NVFP4MatmulHealth())
    return attention, generator


def _sidecar_patch(attention, target, generator):
    patch = LoRALayer(
        up=torch.randn(128, 2, generator=generator),
        down=torch.randn(2, 64, generator=generator),
        mid=None,
        alpha=None,
        bias=None,
    )
    return LayerPatcher.apply_smart_model_patches(
        attention, [(ModelPatchRaw({target: patch}), 1.0)], prefix="", dtype=torch.float32, force_sidecar_patching=True
    )


@pytest.mark.parametrize(
    ("target", "cross"),
    [("to_q", True), ("to_k", False), ("to_v", False)],
    ids=["cross-query", "self-key", "self-value"],
)
def test_ltx_attention_rechecks_sidecar_patches_after_installation(ltx_attention, monkeypatch, target, cross):
    attention, generator = ltx_attention
    original = attention.processor
    assert nvfp4_attention.install_nvfp4_attention_processors(attention) == 1
    hidden = torch.randn(1, 3, 64, generator=generator)
    encoder = torch.randn(1, 5, 64, generator=generator) if cross else None
    calls = []

    def project_group(x, modules, **_kwargs):
        calls.append(modules)
        return tuple(NVFP4Linear.forward(module, x) for module in modules)

    monkeypatch.setattr(nvfp4_attention, "_input_can_group", lambda _x: True)
    monkeypatch.setattr(nvfp4_matmul, "try_nvfp4_projections", project_group)
    expected_group = (attention.to_v, attention.to_k) if cross else (attention.to_v, attention.to_q, attention.to_k)

    with torch.no_grad():
        expected = original(attention, hidden, encoder, all_perturbed=False)
        torch.testing.assert_close(attention(hidden, encoder, all_perturbed=False), expected)
        assert calls == [expected_group]

        calls.clear()
        with _sidecar_patch(attention, target, generator):
            patched = original(attention, hidden, encoder, all_perturbed=False)
            assert not torch.allclose(patched, expected)
            torch.testing.assert_close(attention(hidden, encoder, all_perturbed=False), patched)
            assert calls == []

        torch.testing.assert_close(attention(hidden, encoder, all_perturbed=False), expected)
        assert calls == [expected_group]


@contextmanager
def _static_input_scale(module):
    module.register_buffer("input_scale", torch.tensor(0.25), persistent=False)
    try:
        yield
    finally:
        del module.input_scale


@pytest.mark.parametrize("disqualifier", ["sidecar", "input-scale"])
def test_shared_projection_declines_patched_or_calibrated_ltx_layers(ltx_attention, monkeypatch, disqualifier):
    attention, generator = ltx_attention
    modules = (attention.to_k, attention.to_v)
    x = torch.ones((3, 64), dtype=torch.bfloat16)
    device = torch.device("cuda", 0)
    caps = nvfp4_matmul.caps
    context = caps._CapabilityKey(
        build="2.14.1+cu130",
        device=device,
        dtype=x.dtype,
        concurrency_mode=caps._SERIAL,
        runtime="13.0",
        identity=("Blackwell", "test"),
        capability=(12, 0),
        driver="620.70.06",
    )
    admitted = []

    def available(key):
        admitted.append(key)
        return key == context

    def scale_guard(*_args):
        return torch.tensor(0.125), 0

    kernels = SimpleNamespace(group_global_scale_and_check=scale_guard, global_scale_and_check=scale_guard)
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(caps, "_capability_key", lambda _value: context)
    monkeypatch.setattr(caps, "_native_compute_available", available)
    monkeypatch.setattr(caps, "check_launch", lambda key: key == context)
    monkeypatch.setattr(nvfp4_matmul, "_select_fused_kernels", lambda *_args: kernels)
    monkeypatch.setattr(nvfp4_matmul, "_fused_pack_health", TritonKernelHealth())
    monkeypatch.setattr(nvfp4_matmul, "_group_guard_health", TritonKernelHealth())
    monkeypatch.setattr(nvfp4_matmul, "_fused_variant_locks", {})
    monkeypatch.setattr(nvfp4_matmul, "_fused_variant_locks_guard", threading.Lock())
    monkeypatch.setattr(nvfp4_matmul, "_pack_fused", lambda *_args: (torch.empty((3, 32)), torch.empty((128, 4))))
    monkeypatch.setattr(nvfp4_matmul, "_scaled_mm", lambda *_args: torch.zeros((3, 128), dtype=x.dtype))
    monkeypatch.setattr(nvfp4_matmul.health.matmul_health, "run", lambda _key, *, launch, validate: launch())

    def project():
        # Impersonate resident CUDA tensors only during the packing call. Math and buffers stay on the CPU.
        with monkeypatch.context() as cuda, torch.no_grad():
            cuda.setattr(torch.Tensor, "device", property(lambda _tensor: device))
            return nvfp4_matmul.try_nvfp4_projections(x, modules)

    active = project()
    assert active is not None and len(active) == 2
    assert admitted == [context]

    condition = (
        _sidecar_patch(attention, "to_k", generator)
        if disqualifier == "sidecar"
        else _static_input_scale(attention.to_k)
    )
    with condition:
        assert project() is None
        assert admitted == [context]

    recovered = project()
    assert recovered is not None and len(recovered) == 2
    assert admitted == [context, context]
