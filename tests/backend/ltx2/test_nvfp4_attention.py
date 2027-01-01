from __future__ import annotations

from contextlib import contextmanager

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


def _install_fake_group(monkeypatch, *, outcome="success"):
    calls = []

    def project(x, modules, *, report_replay):
        calls.append((x, tuple(modules)))
        if outcome == "replay" and report_replay:
            return nvfp4_attention.nvfp4_matmul.NVFP4_PROJECTION_REPLAY
        return tuple(module(x) for module in modules) if outcome == "success" else None

    monkeypatch.setattr(nvfp4_attention.nvfp4_matmul, "is_nvfp4_compute_enabled", lambda: True)
    monkeypatch.setattr(nvfp4_attention.nvfp4_matmul, "has_deferred_nvfp4_cross_profiles", lambda: False)
    monkeypatch.setattr(nvfp4_attention, "_input_can_group", lambda _x: True)
    monkeypatch.setattr(nvfp4_attention, "_attention_is_eligible", lambda _attn: True)
    monkeypatch.setattr(nvfp4_attention.nvfp4_matmul, "try_nvfp4_projections", project)
    return calls


@pytest.fixture
def reference_strategy_active(monkeypatch):
    active = False

    @contextmanager
    def use_reference_strategy():
        nonlocal active
        active = True
        try:
            yield
        finally:
            active = False

    monkeypatch.setattr(nvfp4_attention.nvfp4_matmul, "use_nvfp4_reference_strategy", use_reference_strategy)
    return lambda: active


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


@pytest.mark.parametrize(
    ("processor_type", "wrapped_type", "order"),
    [
        (LTX2AudioVideoAttnProcessor, nvfp4_attention.NVFP4LTX2AudioVideoAttnProcessor, (0, 1, 2)),
        (LTX2PerturbedAttnProcessor, nvfp4_attention.NVFP4LTX2PerturbedAttnProcessor, (2, 0, 1)),
    ],
    ids=["audio-video", "perturbed"],
)
@pytest.mark.parametrize("outcome", ["success", "decline", "replay", "unprofiled"])
def test_cross_attention_preserves_inputs_outputs_and_original_projection_order(
    monkeypatch, processor_type, wrapped_type, order, outcome, reference_strategy_active
):
    processor = processor_type()
    attention = LTX2Attention(query_dim=8, heads=2, kv_heads=2, dim_head=4, cross_attention_dim=12, processor=processor)
    attention.eval()
    wrapped = wrapped_type(processor)
    hidden, encoder = torch.randn(2, 3, 8), torch.randn(2, 5, 12)
    modules = (attention.to_q, attention.to_k, attention.to_v)
    projection_inputs = (hidden, encoder, encoder)
    original_calls = []
    deferred_calls = []
    shared_calls = []

    def project(value, module):
        return torch.nn.functional.linear(value, module.weight, module.bias)

    def shared(value, group, *, report_replay):
        shared_calls.append(group)
        assert value is encoder
        return tuple(project(value, module) for module in group)

    def deferred(query, context, group, *, order):
        deferred_calls.append((group, order))
        assert query is hidden
        assert context is encoder
        if outcome == "decline":
            return None
        if outcome == "replay":
            return nvfp4_attention.nvfp4_matmul.NVFP4_PROJECTION_REPLAY
        q, k, v = group
        return project(query, q), project(context, k), project(context, v)

    def record_original(module, inputs):
        index = modules.index(module)
        assert inputs[0] is projection_inputs[index]
        original_calls.append((index, reference_strategy_active()))

    monkeypatch.setattr(nvfp4_attention.nvfp4_matmul, "is_nvfp4_compute_enabled", lambda: True)
    monkeypatch.setattr(nvfp4_attention.nvfp4_matmul, "has_deferred_nvfp4_cross_profiles", lambda: True)
    monkeypatch.setattr(
        nvfp4_attention.nvfp4_matmul,
        "has_deferred_nvfp4_cross_shape",
        lambda *_args, **_kwargs: outcome != "unprofiled",
    )
    monkeypatch.setattr(nvfp4_attention.nvfp4_matmul, "try_nvfp4_cross_projections", deferred)
    monkeypatch.setattr(nvfp4_attention.nvfp4_matmul, "try_nvfp4_projections", shared)
    monkeypatch.setattr(nvfp4_attention, "_input_can_group", lambda _x: True)
    monkeypatch.setattr(nvfp4_attention, "_attention_is_eligible", lambda _attn: True)
    for module in modules:
        module.register_forward_pre_hook(record_original)

    with torch.no_grad():
        expected = processor(attention, hidden, encoder)
        assert original_calls == [(index, False) for index in order]
        original_calls.clear()
        actual = wrapped(attention, hidden, encoder)

    assert torch.equal(actual, expected)
    assert deferred_calls == ([] if outcome == "unprofiled" else [(modules, order)])
    assert (
        original_calls
        == {
            "success": [],
            "decline": [(0, False)],
            "replay": [(index, True) for index in order],
            "unprofiled": [(0, False)],
        }[outcome]
    )
    assert shared_calls == (
        [tuple(modules[index] for index in order if index != 0)] if outcome in ("decline", "unprofiled") else []
    )
    assert not reference_strategy_active()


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
@pytest.mark.parametrize("cross", [False, True], ids=["self", "cross"])
def test_perturbed_value_only_and_uncertain_mask_do_not_group(cross, all_perturbed, mask, monkeypatch):
    attention = _attention(LTX2PerturbedAttnProcessor())
    calls = _install_fake_group(monkeypatch)
    monkeypatch.setattr(nvfp4_attention.nvfp4_matmul, "has_deferred_nvfp4_cross_profiles", lambda: True)
    monkeypatch.setattr(
        nvfp4_attention.nvfp4_matmul, "try_nvfp4_cross_projections", lambda *_args, **_kwargs: calls.append("cross")
    )
    hidden = torch.randn(1, 3, 8)
    encoder = torch.randn(1, 5, 8) if cross else None
    processor = attention.processor
    with torch.no_grad():
        expected = processor(attention, hidden, encoder, perturbation_mask=mask, all_perturbed=all_perturbed)
        actual = nvfp4_attention.NVFP4LTX2PerturbedAttnProcessor(processor)(
            attention, hidden, encoder, perturbation_mask=mask, all_perturbed=all_perturbed
        )
    assert torch.equal(actual, expected)
    assert calls == []


@pytest.mark.parametrize("outcome", ["decline", "replay"])
def test_incomplete_shared_group_uses_original_projections(monkeypatch, outcome, reference_strategy_active):
    attention = _attention()
    processor = attention.processor
    calls = _install_fake_group(monkeypatch, outcome=outcome)
    hidden = torch.randn(1, 4, 8)
    modules = (attention.to_q, attention.to_k, attention.to_v)
    original_calls = []
    for projection in modules:
        projection.register_forward_pre_hook(
            lambda module, _inputs: original_calls.append((module, reference_strategy_active()))
        )
    with torch.no_grad():
        expected = processor(attention, hidden)
        original_calls.clear()
        actual = nvfp4_attention.NVFP4LTX2AudioVideoAttnProcessor(processor)(attention, hidden)
    assert torch.equal(actual, expected)
    assert len(calls) == 1
    assert original_calls == [(module, outcome == "replay") for module in modules]
    assert not reference_strategy_active()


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


@pytest.mark.parametrize("cross", [False, True], ids=["self", "cross"])
def test_installed_real_nvfp4_attention_shares_and_rechecks_hooks_added_by_gate(monkeypatch, cross):
    attention = LTX2Attention(
        query_dim=64,
        heads=2,
        kv_heads=2,
        dim_head=64,
        cross_attention_dim=64,
        apply_gated_attention=True,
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

    def project(x, module):
        return torch.nn.functional.linear(
            x,
            dequantize_nvfp4_weight(
                module.weight,
                module.weight_scale.view(torch.float8_e4m3fn),
                module.weight_scale_2,
                x.dtype,
            ),
            module.bias,
        )

    def fake_group(x, modules, *, report_replay):
        calls.append(tuple(modules))
        return tuple(project(x, module) for module in modules)

    def fake_cross(query, context, modules, *, order):
        calls.append(tuple(modules[index] for index in order))
        q, k, v = modules
        return project(query, q), project(context, k), project(context, v)

    monkeypatch.setattr(nvfp4_attention.nvfp4_matmul, "is_nvfp4_compute_enabled", lambda: True)
    monkeypatch.setattr(nvfp4_attention.nvfp4_matmul, "has_deferred_nvfp4_cross_profiles", lambda: True)
    monkeypatch.setattr(nvfp4_attention.nvfp4_matmul, "has_deferred_nvfp4_cross_shape", lambda *_args, **_kwargs: True)
    monkeypatch.setattr(nvfp4_attention, "_input_can_group", lambda _x: True)
    monkeypatch.setattr(nvfp4_attention.nvfp4_matmul, "try_nvfp4_projections", fake_group)
    monkeypatch.setattr(nvfp4_attention.nvfp4_matmul, "try_nvfp4_cross_projections", fake_cross)
    hidden = torch.randn(1, 3, 64)
    encoder = torch.randn(1, 3, 64) if cross else None
    perturbation_mask = torch.tensor([[[0.0], [0.5], [1.0]]])
    with torch.no_grad():
        expected = original_processor(
            attention, hidden, encoder, perturbation_mask=perturbation_mask, all_perturbed=False
        )
        actual = attention(hidden, encoder, perturbation_mask=perturbation_mask, all_perturbed=False)
    assert torch.equal(actual, expected)
    assert calls == [(attention.to_v, attention.to_q, attention.to_k)]

    calls.clear()
    hook = None

    def attach_query_hook(_module, _inputs, _output):
        nonlocal hook
        if hook is None:
            hook = attention.to_q.register_forward_hook(lambda _module, _inputs, output: output + 1)

    gate_hook = attention.to_gate_logits.register_forward_hook(attach_query_hook)
    try:
        with torch.no_grad():
            hooked_actual = attention(hidden, encoder, perturbation_mask=perturbation_mask, all_perturbed=False)
            hooked_reference = original_processor(
                attention, hidden, encoder, perturbation_mask=perturbation_mask, all_perturbed=False
            )
    finally:
        gate_hook.remove()
        if hook is not None:
            hook.remove()
    assert torch.equal(hooked_actual, hooked_reference)
    assert calls == []


@pytest.mark.parametrize("cross", [False, True], ids=["self", "cross"])
def test_custom_layer_inherited_forward_patch_declines_grouping(monkeypatch, cross):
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
    monkeypatch.setattr(nvfp4_attention.nvfp4_matmul, "has_deferred_nvfp4_cross_profiles", lambda: True)
    monkeypatch.setattr(nvfp4_attention, "_input_can_group", lambda _x: True)
    monkeypatch.setattr(
        nvfp4_attention.nvfp4_matmul,
        "try_nvfp4_projections",
        lambda *_args: calls.append("group"),
    )
    monkeypatch.setattr(
        nvfp4_attention.nvfp4_matmul, "try_nvfp4_cross_projections", lambda *_args, **_kwargs: calls.append("cross")
    )
    hidden = torch.randn(1, 3, 64)
    encoder = torch.randn(1, 5, 64) if cross else None
    with torch.no_grad():
        expected = original_processor(attention, hidden, encoder, all_perturbed=False)
        actual = attention(hidden, encoder, all_perturbed=False)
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
