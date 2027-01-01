"""Model integration for NVFP4 image projection groups with a CPU stand-in for native dispatch."""

from functools import wraps
from importlib.util import module_from_spec, spec_from_file_location
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F
from diffusers.models.attention_dispatch import AttentionBackendName
from diffusers.models.transformers.transformer_krea2 import Krea2AttnProcessor, Krea2TransformerBlock
from diffusers.models.transformers.transformer_qwenimage import (
    QwenDoubleStreamAttnProcessor2_0,
    QwenImageTransformer2DModel,
)
from diffusers.models.transformers.transformer_qwenimage21 import QwenImage21Transformer2DModel
from diffusers.models.transformers.transformer_z_image import (
    FeedForward,
    ZImageTransformer2DModel,
    ZImageTransformerBlock,
)
from torch._subclasses.fake_tensor import FakeTensorMode

from invokeai.app.services.config import config_default
from invokeai.backend.krea2 import nvfp4_projections as krea2_projections
from invokeai.backend.krea2.attention import Krea2MemoryEfficientAttnProcessor, Krea2RegionalPromptingState
from invokeai.backend.krea2.reference_edit import Krea2ReferenceKVCache, Krea2ReferenceKVMode
from invokeai.backend.model_manager.load.model_cache.torch_module_autocast.torch_module_autocast import (
    apply_custom_layers_to_model,
)
from invokeai.backend.patches.layers.lora_layer import LoRALayer
from invokeai.backend.quantization import nvfp4, nvfp4_matmul, nvfp4_tuning
from invokeai.backend.quantization.model_projection_grouping import image_group_is_profiled
from invokeai.backend.qwen_image import nvfp4_projections as qwen_image_projections
from invokeai.backend.z_image import nvfp4_projections as z_image_projections
from tests.fixtures.quantized_payloads import nvfp4_signed_tensors


def _pack(module, *names, input_scale=None):
    for name in names:
        linear = getattr(module, name)
        tensors, _ = nvfp4_signed_tensors(name, linear.weight >= 0)
        setattr(
            module,
            name,
            nvfp4.NVFP4Linear(
                tensors[f"{name}.weight"],
                tensors[f"{name}.weight_scale"],
                tensors[f"{name}.weight_scale_2"],
                bias=linear.bias.detach() if linear.bias is not None else None,
                input_scale=torch.tensor(input_scale) if input_scale is not None else None,
            ),
        )


@pytest.fixture
def dispatch(monkeypatch):
    events = []

    def single(x, *_operands, fallback, module, **_kwargs):
        events.append((module, nvfp4_matmul._force_reference.get()))
        return fallback(x)

    def group(x, modules, *, report_replay):
        assert report_replay
        events.append(modules)
        return tuple(F.linear(x, module._dequantized_weight(x.device, x.dtype), module.bias) for module in modules)

    def biasless_profile(_x, _n, _count, *, calibrated=False, bias=False):
        assert not bias
        return not nvfp4_matmul._force_reference.get()

    monkeypatch.setattr(nvfp4_matmul, "has_nvfp4_image_group_profile", biasless_profile)
    monkeypatch.setattr(nvfp4_matmul, "is_nvfp4_compute_enabled", lambda: True)
    monkeypatch.setattr(nvfp4, "nvfp4_native_linear", single)
    monkeypatch.setattr(nvfp4_matmul, "try_nvfp4_projections", group)
    return events


@torch.no_grad()
def test_image_group_preflight_skips_profile_and_device_lookup_when_compute_is_off(monkeypatch):
    config = config_default.InvokeAIAppConfig(nvfp4_compute=False)
    monkeypatch.setattr(config_default, "get_config", lambda: config)
    monkeypatch.setattr(nvfp4_matmul, "_nvfp4_compute_override", None)
    monkeypatch.setattr(torch.cuda, "_lazy_init", lambda: pytest.fail("initialized CUDA"))
    ff = FeedForward(128, 128)
    _pack(ff, "w1", "w3")
    modules = (ff.w1, ff.w3)
    with FakeTensorMode():
        x = torch.empty((1, 5, 128), device="cuda:0", dtype=torch.bfloat16)

    shape = nvfp4_tuning.ProjectionShape(5, 128, 128, 5, False, False)
    stage = ("group", (shape, shape), ())
    fingerprint = nvfp4_tuning._GB10_STACK
    monkeypatch.setattr(nvfp4_tuning, "_PROFILES", {"group": {fingerprint: {stage: ((32, 64, 64, 4, 2),) * 2}}})
    device_lookup = Mock(return_value=fingerprint)
    profile_check = Mock(wraps=nvfp4_matmul.has_nvfp4_image_group_profile)
    monkeypatch.setattr(nvfp4_tuning, "_device_fingerprint", device_lookup)
    monkeypatch.setattr(nvfp4_matmul, "has_nvfp4_image_group_profile", profile_check)

    assert not image_group_is_profiled(x, modules)
    profile_check.assert_not_called()
    device_lookup.assert_not_called()

    config.nvfp4_compute = True
    assert image_group_is_profiled(x, modules)
    profile_check.assert_called_once()
    device_lookup.assert_called_once_with(x.device)

    config.nvfp4_compute = False
    assert not image_group_is_profiled(x, modules)
    profile_check.assert_called_once()
    device_lookup.assert_called_once_with(x.device)


@torch.no_grad()
def test_z_image_groups_joint_and_refiner_projections_in_forward_order(dispatch):
    model = ZImageTransformer2DModel(
        in_channels=16,
        dim=128,
        n_layers=1,
        n_refiner_layers=1,
        n_heads=4,
        n_kv_heads=4,
        cap_feat_dim=32,
        axes_dims=[8, 12, 12],
        axes_lens=[128, 32, 32],
    )
    model.x_pad_token.zero_()
    model.cap_pad_token.zero_()
    blocks = [*model.noise_refiner, *model.context_refiner, *model.layers]
    for block in blocks:
        block.feed_forward = FeedForward(128, 128)
        _pack(block.attention, "to_q", "to_k", "to_v")
        _pack(block.feed_forward, "w1", "w3")
    model.eval()
    inputs = {
        "x": [torch.randn(16, 1, 4, 8)],
        "t": torch.tensor([0.5]),
        "cap_feats": [torch.randn(7, 32)],
    }
    expected = model(**inputs)[0][0]
    keys = list(model.state_dict())
    z_image_projections.install_nvfp4_projections(model)
    apply_custom_layers_to_model(model)
    assert list(model.state_dict()) == keys
    dispatch.clear()

    actual = model(**inputs)[0][0]

    assert torch.equal(actual, expected)
    assert dispatch == [
        group
        for block in blocks
        for group in (
            (block.attention.to_q, block.attention.to_k, block.attention.to_v),
            (block.feed_forward.w1, block.feed_forward.w3),
        )
    ]


@pytest.mark.parametrize("scale", [None, 0.5], ids=["dynamic", "calibrated"])
@torch.no_grad()
def test_z_image_runs_sidecars_hooks_and_changed_linears_individually(dispatch, monkeypatch, scale):
    ff = FeedForward(128, 128)
    _pack(ff, "w1", "w3", input_scale=scale)
    ff.eval()
    z_image_projections.install_nvfp4_projections(ff)
    apply_custom_layers_to_model(ff)
    x = torch.randn(1, 5, 128)
    original = ff(x)
    assert dispatch == [(ff.w1, ff.w3)]
    dispatch.clear()

    def assert_group_recovers():
        dispatch.clear()
        assert torch.equal(ff(x), original)
        assert dispatch == [(ff.w1, ff.w3)]
        dispatch.clear()

    patch = LoRALayer(torch.ones(128, 1), None, torch.ones(1, 128), None, None)
    ff.w3.add_patch(patch, 0.1)
    actual = ff(x)
    assert not torch.equal(actual, original)
    assert dispatch == [(ff.w1, False), (ff.w3, False)]
    ff.w3.clear_patches()
    assert_group_recovers()

    seen = []
    with ff.w1.register_forward_hook(lambda _module, _args, output: seen.append(output)):
        assert torch.equal(ff(x), original)
    assert len(seen) == 1
    assert dispatch == [(ff.w1, False), (ff.w3, False)]
    assert_group_recovers()

    original_forward = type(ff.w3).forward
    with monkeypatch.context() as patch:
        patch.setattr(type(ff.w3), "forward", lambda self, x: original_forward(self, x) * 0)
        assert torch.equal(ff(x), torch.zeros_like(original))
    assert dispatch == [(ff.w1, False), (ff.w3, False)]
    assert_group_recovers()


@pytest.mark.parametrize("site", ["qkv", "w1-w3"])
@torch.no_grad()
def test_z_image_calibrated_group_dispatch_preserves_original_fallbacks(dispatch, monkeypatch, site):
    block = ZImageTransformerBlock(0, 128, 4, 4, 1e-5, True)
    block.feed_forward = FeedForward(128, 128)
    target, names = (block.attention, ("to_q", "to_k", "to_v")) if site == "qkv" else (block.feed_forward, ("w1", "w3"))
    _pack(target, *names, input_scale=0.5)
    block.eval()
    z_image_projections.install_nvfp4_projections(block)
    apply_custom_layers_to_model(block)
    modules = tuple(getattr(target, name) for name in names)
    x = torch.randn(1, 5, 128)
    short_input = x[:, :-1]
    requested_modes = []

    def profiled(value, n, count, *, calibrated=False, bias=False):
        assert not bias
        requested_modes.append(calibrated)
        return not nvfp4_matmul._force_reference.get() and value.shape == x.shape and n == 128 and count == len(modules)

    monkeypatch.setattr(nvfp4_matmul, "has_nvfp4_image_group_profile", profiled)
    with nvfp4_matmul.use_nvfp4_reference_strategy():
        expected = target(x)
        expected_short = target(short_input)
    dispatch.clear()

    def check_group():
        assert torch.equal(target(x), expected)
        assert dispatch == [modules]
        assert requested_modes[-1] is True
        dispatch.clear()

    check_group()
    for index in (0, -1):
        with monkeypatch.context() as patch:
            patch.setattr(modules[index], "input_scale", None)
            assert torch.equal(target(x), expected)
        assert dispatch == [(module, False) for module in modules]
        dispatch.clear()
        check_group()

    assert torch.equal(target(short_input), expected_short)
    assert dispatch == [(module, False) for module in modules]
    dispatch.clear()
    check_group()

    group = nvfp4_matmul.try_nvfp4_projections

    def reject_unequal(value, chosen, *, report_replay):
        # The CPU stand-in returns the production guard's outcome for unequal live scales.
        if not torch.equal(chosen[0].input_scale, chosen[-1].input_scale):
            dispatch.append(chosen)
            return None
        return group(value, chosen, report_replay=report_replay)

    monkeypatch.setattr(nvfp4_matmul, "try_nvfp4_projections", reject_unequal)
    modules[-1].input_scale.fill_(0.75)
    assert torch.equal(target(x), expected)
    assert dispatch == [modules, *((module, False) for module in modules)]
    dispatch.clear()
    modules[-1].input_scale.fill_(0.5)
    check_group()

    def replay(_x, chosen, *, report_replay):
        assert report_replay
        dispatch.append(chosen)
        return nvfp4_matmul.NVFP4_PROJECTION_REPLAY

    with monkeypatch.context() as patch:
        patch.setattr(nvfp4_matmul, "try_nvfp4_projections", replay)
        assert torch.equal(target(x), expected)
    assert dispatch == [modules, *((module, True) for module in modules)]
    dispatch.clear()
    check_group()


@pytest.mark.parametrize("processor", ["stock", "regional", "reference", "custom", "calibrated"])
@torch.no_grad()
def test_krea2_groups_only_kv_and_main_gate_up_with_identical_output(dispatch, processor):
    model = Krea2TransformerBlock(256, 256, 2, 1, 1e-5)
    scale = 0.5 if processor == "calibrated" else None
    _pack(model.attn, "to_q", "to_k", "to_v", "to_gate", input_scale=scale)
    _pack(model.ff, "gate", "up", "down", input_scale=scale)
    model.eval()
    krea2_projections.install_nvfp4_projections(model)
    if processor == "regional":
        mask = torch.ones(5, 5, dtype=torch.bool).tril()
        model.attn.set_processor(Krea2MemoryEfficientAttnProcessor(Krea2RegionalPromptingState(mask)))
    elif processor == "reference":
        cache = Krea2ReferenceKVCache()
        model.attn.set_processor(Krea2MemoryEfficientAttnProcessor(block_index=0, reference_kv_cache=cache))
    elif processor == "custom":

        class CustomProcessor(Krea2MemoryEfficientAttnProcessor):
            pass

        model.attn.set_processor(CustomProcessor())
    hidden, temb = torch.randn(1, 5, 256), torch.randn(1, 1, 6 * 256)

    def forward():
        if processor == "reference":
            cache.mode = Krea2ReferenceKVMode.CAPTURE
            model.attn(hidden[:, :3])
            cache.mode = Krea2ReferenceKVMode.APPEND
        return model(hidden, temb, None)

    with nvfp4_matmul.use_nvfp4_reference_strategy():
        expected = forward()
    assert all(isinstance(event[-1], bool) for event in dispatch)
    dispatch.clear()
    actual = forward()
    assert torch.equal(actual, expected)
    attn, ff = model.attn, model.ff
    kv = [(attn.to_k, False), (attn.to_v, False)] if processor in ("custom", "calibrated") else [(attn.to_k, attn.to_v)]
    attention = [(attn.to_q, False), *kv, (attn.to_gate, False)]
    reference = attention if processor == "reference" else []
    gate_up = [(ff.gate, False), (ff.up, False)] if processor == "calibrated" else [(ff.gate, ff.up)]
    assert dispatch == reference + attention + gate_up + [(ff.down, False)]


@torch.no_grad()
def test_krea2_grouped_stock_processor_forwards_late_plugin_keyword(dispatch, monkeypatch):
    model = Krea2TransformerBlock(256, 256, 2, 1, 1e-5)
    attn = model.attn
    _pack(attn, "to_k", "to_v")
    model.eval()
    x = torch.randn(1, 5, 256)
    mask = torch.ones(5, 5, dtype=torch.bool).tril()
    stock_call = Krea2AttnProcessor.__call__
    expected = attn(x, attention_mask=mask)
    expected_unmasked = attn(x)
    projections = (attn.to_k, attn.to_v)
    singles = [(module, False) for module in projections]
    assert dispatch == singles * 2
    krea2_projections.install_nvfp4_projections(model)
    dispatch.clear()
    assert torch.equal(attn(x, mask), expected)
    assert dispatch == [projections]

    def plugin(self, attn, hidden_states, attention_mask=None, image_rotary_emb=None, *, plugin_scale=1.0):
        return stock_call(self, attn, hidden_states, attention_mask, image_rotary_emb) * plugin_scale

    dispatch.clear()
    with monkeypatch.context() as patch:
        patch.setattr(Krea2AttnProcessor, "__call__", plugin)
        assert torch.equal(attn(x, attention_mask=mask, plugin_scale=0.7), expected * 0.7)
        assert torch.equal(attn(x), expected_unmasked)
    assert dispatch == singles * 2
    dispatch.clear()
    assert torch.equal(attn(x, mask), expected)
    assert dispatch == [projections]


@pytest.mark.parametrize("replay", [False, True], ids=["decline", "replay"])
@torch.no_grad()
def test_krea2_refused_groups_call_individual_projections_in_order(dispatch, monkeypatch, replay):
    model = Krea2TransformerBlock(256, 256, 2, 1, 1e-5)
    _pack(model.attn, "to_q", "to_k", "to_v", "to_gate")
    _pack(model.ff, "gate", "up", "down")
    model.eval()
    x, temb = torch.randn(1, 5, 256), torch.randn(1, 1, 6 * 256)
    expected = model(x, temb, None)
    krea2_projections.install_nvfp4_projections(model)

    def refuse(_x, modules, *, report_replay):
        assert report_replay
        dispatch.append(modules)
        return nvfp4_matmul.NVFP4_PROJECTION_REPLAY if replay else None

    monkeypatch.setattr(nvfp4_matmul, "try_nvfp4_projections", refuse)
    dispatch.clear()
    assert torch.equal(model(x, temb, None), expected)
    attn, ff = model.attn, model.ff
    assert dispatch == [
        (attn.to_q, False),
        (attn.to_k, attn.to_v),
        (attn.to_k, replay),
        (attn.to_v, replay),
        (attn.to_gate, False),
        (ff.gate, ff.up),
        (ff.gate, replay),
        (ff.up, replay),
        (ff.down, False),
    ]


@pytest.mark.parametrize(
    ("family", "site"),
    [
        ("z_image", "attention"),
        ("z_image", "processor"),
        ("z_image", "feed_forward"),
        ("z_image", "silu_gating"),
        ("krea2", "attention"),
        ("krea2", "processor"),
        ("krea2", "feed_forward"),
    ],
)
@pytest.mark.parametrize("decorate", [False, True], ids=["plain", "wraps"])
@torch.no_grad()
def test_integration_imported_after_diffusers_patch_keeps_original_calls(dispatch, monkeypatch, family, site, decorate):
    if family == "z_image":
        integration = z_image_projections
        model = ZImageTransformerBlock(0, 128, 4, 4, 1e-5, True)
        model.feed_forward = FeedForward(128, 128)
        attention, ff = model.attention, model.feed_forward
        attn_names, ff_names = ("to_q", "to_k", "to_v"), ("w1", "w3")
        width = 128
    else:
        integration = krea2_projections
        model = Krea2TransformerBlock(256, 256, 2, 1, 1e-5)
        attention, ff = model.attn, model.ff
        attn_names, ff_names = ("to_k", "to_v"), ("gate", "up")
        width = 256
    is_attention = site in ("attention", "processor")
    target, names = (attention, attn_names) if is_attention else (ff, ff_names)
    _pack(target, *names)
    model.eval()
    x = torch.randn(1, 5, width)

    owner, name = type(target), "forward"
    if site == "processor":
        owner, name = type(attention.processor), "__call__"
    elif site == "silu_gating":
        name = "_forward_silu_gating"
    original = getattr(owner, name)

    def changed(*args, **kwargs):
        return original(*args, **kwargs) + 1

    monkeypatch.setattr(owner, name, wraps(original)(changed) if decorate else changed)
    expected = target(x)
    dispatch.clear()

    # Execute a fresh import without changing the integration already held by other tests.
    spec = spec_from_file_location(f"{integration.__name__}_prepatched", integration.__file__)
    fresh = module_from_spec(spec)
    spec.loader.exec_module(fresh)
    fresh.install_nvfp4_projections(model)

    assert torch.equal(target(x), expected)
    assert dispatch == [(getattr(target, name), False) for name in names]


@pytest.fixture
def qwen_image_model():
    return QwenImageTransformer2DModel(
        in_channels=16,
        num_layers=1,
        num_attention_heads=4,
        attention_head_dim=32,
        joint_attention_dim=32,
        axes_dims_rope=(8, 12, 12),
    )


@torch.no_grad()
def test_qwen_image_groups_biased_calibrated_image_projections_with_stock_mask_and_text(
    dispatch, monkeypatch, qwen_image_model
):
    model = qwen_image_model
    attn = model.transformer_blocks[0].attn
    image_names = ("to_q", "to_k", "to_v")
    text_names = ("add_q_proj", "add_k_proj", "add_v_proj")
    _pack(attn, *image_names, *text_names, input_scale=0.5)
    model.eval()
    attn.processor._attention_backend = AttentionBackendName.NATIVE
    x, text = torch.randn(1, 6, 128), torch.randn(1, 5, 128)
    mask = torch.tensor([[True, True, True, False, False]])

    def forward(value=x, caption=text, caption_mask=mask):
        return attn(value, encoder_hidden_states=caption, encoder_hidden_states_mask=caption_mask)

    expected = forward()
    qwen_image_projections.install_nvfp4_projections(model)
    apply_custom_layers_to_model(model)
    assert attn.processor._attention_backend is AttentionBackendName.NATIVE
    image = tuple(getattr(attn, name) for name in image_names)
    text_calls = [(getattr(attn, name), False) for name in text_names]
    original_calls = [(module, False) for module in image] + text_calls

    def profiled(value, n, count, *, bias, calibrated):
        return (
            not nvfp4_matmul._force_reference.get()
            and value.numel() // value.shape[-1] == x.shape[1]
            and n == 128
            and count == 3
            and bias
            and calibrated
        )

    monkeypatch.setattr(nvfp4_matmul, "has_nvfp4_image_group_profile", profiled)

    def check(outputs):
        assert all(torch.equal(actual, reference) for actual, reference in zip(outputs, expected, strict=True))

    def check_group():
        dispatch.clear()
        check(forward())
        assert dispatch == [image, *text_calls]
        dispatch.clear()

    check_group()
    observed = []
    with attn.to_k.register_forward_hook(lambda *_args: observed.append(True)):
        check(forward())
    assert observed == [True] and dispatch == original_calls
    check_group()

    global_calls = []
    with torch.nn.modules.module.register_module_forward_hook(lambda module, *_args: global_calls.append(module)):
        check(forward())
    assert [module for module in global_calls if module in image] == list(image)
    assert dispatch == original_calls
    check_group()

    with monkeypatch.context() as patch:
        patch.setattr(attn.to_k, "training", True)
        check(forward())
    assert dispatch == original_calls
    check_group()

    compiled_calls = []

    def compiled(*args, **kwargs):
        compiled_calls.append(True)
        return attn.to_k._call_impl(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(attn.to_k, "_compiled_call_impl", compiled)
        check(forward())
    assert compiled_calls == [True] and dispatch == original_calls
    check_group()

    adapter = LoRALayer(torch.ones(128, 1), None, torch.ones(1, 128), None, None)
    attn.to_v.add_patch(adapter, 0.1)
    assert not torch.equal(forward()[0], expected[0])
    assert dispatch == original_calls
    attn.to_v.clear_patches()
    check_group()

    with monkeypatch.context() as patch:
        patch.setattr(attn.to_k, "input_scale", None)
        check(forward())
    assert dispatch == original_calls
    check_group()

    with monkeypatch.context() as patch:
        patch.setattr(torch, "is_autocast_enabled", lambda _device_type: True)
        check(forward())
    assert dispatch == original_calls
    check_group()

    with torch.enable_grad():
        check(forward())
    assert dispatch == original_calls
    check_group()

    def replay(_value, modules, *, report_replay):
        assert report_replay
        dispatch.append(modules)
        return nvfp4_matmul.NVFP4_PROJECTION_REPLAY

    with monkeypatch.context() as patch:
        patch.setattr(nvfp4_matmul, "try_nvfp4_projections", replay)
        check(forward())
    assert dispatch == [image, *((module, True) for module in image), *text_calls]
    check_group()

    # Keep both streams compatible while exercising an unprofiled image length.
    shorter = x[:, :-1]
    with nvfp4_matmul.use_nvfp4_reference_strategy():
        expected_short = forward(shorter)
    dispatch.clear()

    def unexpected_autocast_query(_device_type):
        pytest.fail("An unprofiled projection must not query autocast support")

    with monkeypatch.context() as patch:
        patch.setattr(torch, "is_autocast_enabled", unexpected_autocast_query)
        assert all(torch.equal(a, b) for a, b in zip(forward(shorter), expected_short, strict=True))
    assert dispatch == original_calls
    check_group()

    # Batch two has the same flattened row count as the profiled batch-one input.
    batched = x.reshape(2, 3, 128)
    batched_text = torch.cat((text, -text), dim=0)
    batched_mask = torch.cat((mask, mask.flip(1)), dim=0)
    assert profiled(batched, 128, 3, bias=True, calibrated=True)
    with nvfp4_matmul.use_nvfp4_reference_strategy():
        expected_batch = forward(batched, batched_text, batched_mask)
    dispatch.clear()
    assert all(
        torch.equal(a, b) for a, b in zip(forward(batched, batched_text, batched_mask), expected_batch, strict=True)
    )
    assert dispatch == original_calls
    check_group()


@pytest.mark.parametrize("family", ["qwen", "z_image"])
@torch.no_grad()
def test_grouped_processor_preserves_stock_keyword_calls_after_patch(dispatch, monkeypatch, qwen_image_model, family):
    x = torch.randn(1, 4, 128)
    if family == "qwen":
        model = qwen_image_model
        attn = model.transformer_blocks[0].attn
        install = qwen_image_projections.install_nvfp4_projections
        options = {
            "encoder_hidden_states": torch.randn(1, 3, 128),
            "encoder_hidden_states_mask": torch.tensor([[True, True, False]]),
        }
        expected_keys = ("encoder_hidden_states_mask",)
    else:
        model = ZImageTransformerBlock(0, 128, 4, 4, 1e-5, True)
        attn = model.attention
        install = z_image_projections.install_nvfp4_projections
        options = {}
        expected_keys = ()
    _pack(attn, "to_q", "to_k", "to_v", input_scale=0.5)
    model.eval()
    monkeypatch.setattr(
        nvfp4_matmul,
        "has_nvfp4_image_group_profile",
        lambda _x, _n, _count, *, calibrated, bias: calibrated and bias == (family == "qwen"),
    )

    def as_tuple(outputs):
        return outputs if isinstance(outputs, tuple) else (outputs,)

    def forward(call_options=options, **kwargs):
        return as_tuple(attn(x, **call_options, **kwargs))

    original = attn.processor
    original_call = type(original).__call__
    expected = forward()
    image = (attn.to_q, attn.to_k, attn.to_v)
    assert dispatch == [(module, False) for module in image]
    install(model)
    installed = attn.processor

    def check_forward(projections):
        dispatch.clear()
        assert all(torch.equal(a, b) for a, b in zip(forward(), expected, strict=True))
        assert dispatch == projections

    check_forward([image])
    unbound = type(installed).__call__
    dispatch.clear()
    actual = as_tuple(unbound(installed, attn, x, **options))
    assert all(torch.equal(a, b) for a, b in zip(actual, expected, strict=True))
    assert dispatch == [image]
    received = []

    @wraps(original_call)
    def keyword_only(self, attn, hidden_states, *, encoder_hidden_states=None, attention_mask=None, **kwargs):
        received.append(tuple(kwargs))
        return original_call(
            self,
            attn,
            hidden_states,
            encoder_hidden_states=encoder_hidden_states,
            attention_mask=attention_mask,
            **kwargs,
        )

    with monkeypatch.context() as patch:
        patch.setattr(type(original), "__call__", keyword_only)
        attn.set_processor(original)
        check_forward([(module, False) for module in image])
        attn.set_processor(installed)
        check_forward([(module, False) for module in image])
    assert received == [expected_keys, expected_keys]
    check_forward([image])

    received.clear()

    def changed_signature(
        self, attn, hidden_states, *, encoder_hidden_states=None, attention_mask=None, adapter_strength=1.0
    ):
        received.append(adapter_strength)
        outputs = original_call(
            self, attn, hidden_states, encoder_hidden_states=encoder_hidden_states, attention_mask=attention_mask
        )
        if isinstance(outputs, tuple):
            return tuple(output * adapter_strength for output in outputs)
        return outputs * adapter_strength

    removed_option = "encoder_hidden_states_mask" if family == "qwen" else "freqs_cis"
    kept_options = {key: value for key, value in options.items() if key != removed_option}
    with monkeypatch.context() as patch:
        patch.setattr(type(original), "__call__", changed_signature)
        for call_options in (kept_options, kept_options | {removed_option: options.get(removed_option)}):
            attn.set_processor(original)
            expected_patched = forward(call_options, adapter_strength=0.5)
            attn.set_processor(installed)
            dispatch.clear()
            actual = forward(call_options, adapter_strength=0.5)
            assert all(torch.equal(a, b) for a, b in zip(actual, expected_patched, strict=True))
            assert dispatch == [(module, False) for module in image]
        assert type(installed).__call__ is changed_signature
        dispatch.clear()
        actual = as_tuple(unbound(installed, attn, x, **kept_options, adapter_strength=0.5))
        assert all(torch.equal(a, b) for a, b in zip(actual, expected_patched, strict=True))
        assert dispatch == [(module, False) for module in image]
    assert received == [0.5] * 5
    assert type(installed).__call__ is unbound
    check_forward([image])

    installed.__call__ = original.__call__
    check_forward([(module, False) for module in image])
    del installed.__call__
    check_forward([image])


def test_qwen_image_nvfp4_installer_preserves_custom_and_qwen_image_21_processors(qwen_image_model):
    class CustomProcessor(QwenDoubleStreamAttnProcessor2_0):
        pass

    model = qwen_image_model
    attn = model.transformer_blocks[0].attn
    _pack(attn, "to_q", "to_k", "to_v", input_scale=0.5)
    original = CustomProcessor()
    attn.set_processor(original)
    qwen_image_projections.install_nvfp4_projections(model)
    assert attn.processor is original

    newer = QwenImage21Transformer2DModel(
        in_channels=16,
        num_layers=1,
        num_attention_heads=4,
        attention_head_dim=32,
        context_in_dim=32,
        axes_dims_rope=(8, 12, 12),
    )
    attn_21 = newer.transformer_blocks[0].attn
    _pack(attn_21, "to_q", "to_k", "to_v", input_scale=0.5)
    original_21 = attn_21.processor
    qwen_image_projections.install_nvfp4_projections(newer)
    assert attn_21.processor is original_21
