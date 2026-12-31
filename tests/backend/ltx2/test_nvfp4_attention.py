from __future__ import annotations

import pytest
import torch
from diffusers.models.transformers.transformer_ltx2 import (
    LTX2Attention,
    LTX2AudioVideoAttnProcessor,
    LTX2PerturbedAttnProcessor,
)

from invokeai.backend.ltx2 import nvfp4_attention
from invokeai.backend.model_manager.load.model_cache.torch_module_autocast.custom_modules.custom_dequantizing_linear import (
    CustomNVFP4Linear,
)
from invokeai.backend.quantization.nvfp4 import NVFP4Linear, dequantize_nvfp4_weight
from tests.fixtures.quantized_payloads import nvfp4_signed_tensors


def _attention(processor=None):
    return LTX2Attention(
        query_dim=8,
        heads=2,
        kv_heads=2,
        dim_head=4,
        cross_attention_dim=8,
        processor=processor,
    ).eval()


def _install_fake_group(monkeypatch, result=True):
    calls = []

    def project(x, modules):
        calls.append((x, tuple(modules)))
        return tuple(module(x) for module in modules) if result else None

    monkeypatch.setattr(nvfp4_attention.nvfp4_matmul, "is_nvfp4_compute_enabled", lambda: True)
    monkeypatch.setattr(nvfp4_attention, "_input_can_group", lambda _x: True)
    monkeypatch.setattr(nvfp4_attention, "_attention_is_eligible", lambda _attn: True)
    monkeypatch.setattr(nvfp4_attention.nvfp4_matmul, "try_nvfp4_projections", project)
    return calls


@pytest.mark.parametrize("cross", [False, True], ids=["self-qkv", "cross-kv"])
def test_audio_video_processor_group_matches_original(cross, monkeypatch):
    attention = _attention()
    processor = attention.processor
    calls = _install_fake_group(monkeypatch)
    hidden = torch.randn(2, 5, 8)
    encoder = torch.randn(2, 7, 8) if cross else None
    with torch.no_grad():
        expected = processor(attention, hidden, encoder)
        actual = nvfp4_attention.NVFP4LTX2AudioVideoAttnProcessor(processor)(attention, hidden, encoder)
    assert torch.equal(actual, expected)
    x, modules = calls[0]
    assert x is (encoder if cross else hidden)
    assert modules == ((attention.to_k, attention.to_v) if cross else (attention.to_q, attention.to_k, attention.to_v))


def test_perturbed_cross_attention_shares_value_then_key(monkeypatch):
    attention = _attention(LTX2PerturbedAttnProcessor())
    calls = _install_fake_group(monkeypatch)
    hidden, encoder = torch.randn(1, 3, 8), torch.randn(1, 5, 8)
    processor = attention.processor
    with torch.no_grad():
        expected = processor(attention, hidden, encoder, all_perturbed=False)
        actual = nvfp4_attention.NVFP4LTX2PerturbedAttnProcessor(processor)(
            attention, hidden, encoder, all_perturbed=False
        )
    assert torch.equal(actual, expected)
    x, modules = calls[0]
    assert x is encoder
    assert modules == (attention.to_v, attention.to_k)


def test_perturbed_self_attention_shares_value_query_key(monkeypatch):
    attention = _attention(LTX2PerturbedAttnProcessor())
    calls = _install_fake_group(monkeypatch)
    hidden = torch.randn(1, 4, 8)
    processor = attention.processor
    with torch.no_grad():
        expected = processor(attention, hidden, all_perturbed=False)
        actual = nvfp4_attention.NVFP4LTX2PerturbedAttnProcessor(processor)(attention, hidden, all_perturbed=False)
    assert torch.equal(actual, expected)
    x, modules = calls[0]
    assert x is hidden
    assert modules == (attention.to_v, attention.to_q, attention.to_k)


@pytest.mark.parametrize(
    ("all_perturbed", "mask"),
    [(True, None), (None, torch.zeros(1, 3, 1))],
    ids=["value-only", "uncertain-mask"],
)
def test_perturbed_value_only_and_uncertain_mask_do_not_group(all_perturbed, mask, monkeypatch):
    attention = _attention(LTX2PerturbedAttnProcessor())
    calls = _install_fake_group(monkeypatch)
    hidden = torch.randn(1, 3, 8)
    processor = attention.processor
    with torch.no_grad():
        expected = processor(attention, hidden, perturbation_mask=mask, all_perturbed=all_perturbed)
        actual = nvfp4_attention.NVFP4LTX2PerturbedAttnProcessor(processor)(
            attention, hidden, perturbation_mask=mask, all_perturbed=all_perturbed
        )
    assert torch.equal(actual, expected)
    assert calls == []


def test_declined_group_uses_all_original_projections(monkeypatch):
    attention = _attention()
    processor = attention.processor
    calls = _install_fake_group(monkeypatch, result=False)
    hidden = torch.randn(1, 4, 8)
    with torch.no_grad():
        expected = processor(attention, hidden)
        actual = nvfp4_attention.NVFP4LTX2AudioVideoAttnProcessor(processor)(attention, hidden)
    assert torch.equal(actual, expected)
    assert len(calls) == 1


def test_processor_subclass_preserves_backend_attributes_and_signature():
    original = LTX2AudioVideoAttnProcessor()
    original._attention_backend = "sdpa"
    original._parallel_config = object()
    wrapped = nvfp4_attention.NVFP4LTX2AudioVideoAttnProcessor(original)
    assert isinstance(wrapped, LTX2AudioVideoAttnProcessor)
    assert wrapped._attention_backend == "sdpa"
    assert wrapped._parallel_config is original._parallel_config
    assert {"query_rotary_emb", "key_rotary_emb"}.issubset(__import__("inspect").signature(wrapped.__call__).parameters)


def test_loader_installer_leaves_non_nvfp4_attention_unchanged():
    attention = _attention()
    model = torch.nn.Sequential(attention)
    processor = attention.processor
    assert nvfp4_attention.install_nvfp4_attention_processors(model) == 0
    assert attention.processor is processor


def test_training_mode_bypasses_group_proxy(monkeypatch):
    attention = _attention()
    processor = attention.processor
    calls = _install_fake_group(monkeypatch)
    attention.train()
    hidden = torch.randn(1, 4, 8)
    with torch.no_grad():
        expected = processor(attention, hidden)
        wrapped = nvfp4_attention.NVFP4LTX2AudioVideoAttnProcessor(processor)
        actual = wrapped(attention, hidden)
    assert torch.equal(actual, expected)
    assert calls == []


def test_cpu_input_skips_group_proxy(monkeypatch):
    attention = _attention()
    processor = attention.processor
    monkeypatch.setattr(nvfp4_attention.nvfp4_matmul, "is_nvfp4_compute_enabled", lambda: True)
    calls = []
    monkeypatch.setattr(
        nvfp4_attention.nvfp4_matmul,
        "try_nvfp4_projections",
        lambda *_args: calls.append("group"),
    )
    hidden = torch.randn(1, 4, 8)
    with torch.no_grad():
        expected = processor(attention, hidden)
        actual = nvfp4_attention.NVFP4LTX2AudioVideoAttnProcessor(processor)(attention, hidden)
    assert torch.equal(actual, expected)
    assert calls == []


def _packed_linear(name):
    tensors, _ = nvfp4_signed_tensors(name, torch.ones((128, 64), dtype=torch.bool))
    return NVFP4Linear(tensors[f"{name}.weight"], tensors[f"{name}.weight_scale"], tensors[f"{name}.weight_scale_2"])


def _custom_packed_linear(name):
    packed = _packed_linear(name)
    linear = CustomNVFP4Linear(packed.weight, packed.weight_scale.view(torch.float8_e4m3fn), packed.weight_scale_2)
    linear._patches_and_weights = []
    return linear


def test_installed_real_nvfp4_attention_shares_and_rechecks_late_hooks(monkeypatch):
    attention = LTX2Attention(
        query_dim=64,
        heads=2,
        kv_heads=2,
        dim_head=64,
        cross_attention_dim=64,
        processor=LTX2PerturbedAttnProcessor(),
    )
    attention.to_q = _packed_linear("q")
    attention.to_k = _packed_linear("k")
    attention.to_v = _packed_linear("v")
    attention.eval()
    original_processor = attention.processor
    model = torch.nn.Sequential(attention)
    assert nvfp4_attention.install_nvfp4_attention_processors(model) == 1
    assert isinstance(attention.processor, nvfp4_attention.NVFP4LTX2PerturbedAttnProcessor)

    calls = []

    def fake_group(x, modules):
        calls.append(tuple(modules))
        return tuple(
            torch.nn.functional.linear(
                x,
                dequantize_nvfp4_weight(
                    module.weight,
                    module.weight_scale.view(torch.float8_e4m3fn),
                    module.weight_scale_2,
                    x.dtype,
                ),
                module.bias,
            )
            for module in modules
        )

    monkeypatch.setattr(nvfp4_attention.nvfp4_matmul, "is_nvfp4_compute_enabled", lambda: True)
    monkeypatch.setattr(nvfp4_attention, "_input_can_group", lambda _x: True)
    monkeypatch.setattr(nvfp4_attention.nvfp4_matmul, "try_nvfp4_projections", fake_group)
    hidden = torch.randn(1, 3, 64)
    with torch.no_grad():
        expected = original_processor(attention, hidden, all_perturbed=False)
        actual = attention(hidden, all_perturbed=False)
    assert torch.equal(actual, expected)
    assert calls == [(attention.to_v, attention.to_q, attention.to_k)]

    calls.clear()
    hook = attention.to_q.register_forward_hook(lambda _module, _inputs, output: output + 1)
    try:
        with torch.no_grad():
            hooked_reference = original_processor(attention, hidden, all_perturbed=False)
            hooked_actual = attention(hidden, all_perturbed=False)
    finally:
        hook.remove()
    assert torch.equal(hooked_actual, hooked_reference)
    assert calls == []


def test_custom_layer_inherited_forward_patch_declines_grouping(monkeypatch):
    attention = LTX2Attention(
        query_dim=64,
        heads=2,
        kv_heads=2,
        dim_head=64,
        cross_attention_dim=64,
        processor=LTX2PerturbedAttnProcessor(),
    )
    attention.to_q = _custom_packed_linear("custom_q")
    attention.to_k = _custom_packed_linear("custom_k")
    attention.to_v = _custom_packed_linear("custom_v")
    attention.eval()
    original_processor = attention.processor
    model = torch.nn.Sequential(attention)
    assert nvfp4_attention.install_nvfp4_attention_processors(model) == 1

    nvfp4_forward = NVFP4Linear.forward
    projection_input = torch.randn(1, 2, 64)
    with torch.no_grad():
        before = nvfp4_forward(attention.to_q, projection_input)

    def patched_nvfp4_forward(module, x):
        return nvfp4_forward(module, x) + 17

    monkeypatch.setattr(NVFP4Linear, "forward", patched_nvfp4_forward)
    with torch.no_grad():
        after = attention.to_q(projection_input)
    assert torch.equal(after, before + 17)

    calls = []
    monkeypatch.setattr(nvfp4_attention.nvfp4_matmul, "is_nvfp4_compute_enabled", lambda: True)
    monkeypatch.setattr(nvfp4_attention, "_input_can_group", lambda _x: True)
    monkeypatch.setattr(
        nvfp4_attention.nvfp4_matmul,
        "try_nvfp4_projections",
        lambda *_args: calls.append("group"),
    )
    hidden = torch.randn(1, 3, 64)
    with torch.no_grad():
        expected = original_processor(attention, hidden, all_perturbed=False)
        actual = attention(hidden, all_perturbed=False)
    assert torch.equal(actual, expected)
    assert calls == []


def test_custom_layer_instance_autocast_override_and_compiled_call_decline():
    linear = _custom_packed_linear("custom")
    assert nvfp4_attention._linear_is_unmodified(linear)
    linear._autocast_forward = lambda x: x
    assert not nvfp4_attention._linear_is_unmodified(linear)
    del linear._autocast_forward
    linear._compiled_call_impl = lambda *args, **kwargs: None
    assert not nvfp4_attention._linear_is_unmodified(linear)
