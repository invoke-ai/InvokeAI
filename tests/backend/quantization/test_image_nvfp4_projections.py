"""Model integration for dynamic image projection groups with a CPU stand-in for native dispatch."""

from functools import wraps
from importlib.util import module_from_spec, spec_from_file_location

import pytest
import torch
import torch.nn.functional as F
from diffusers.models.transformers.transformer_krea2 import Krea2TransformerBlock
from diffusers.models.transformers.transformer_z_image import (
    FeedForward,
    ZImageTransformer2DModel,
    ZImageTransformerBlock,
)

from invokeai.backend.krea2 import nvfp4_projections as krea2_projections
from invokeai.backend.krea2.attention import Krea2MemoryEfficientAttnProcessor, Krea2RegionalPromptingState
from invokeai.backend.krea2.reference_edit import Krea2ReferenceKVCache, Krea2ReferenceKVMode
from invokeai.backend.model_manager.load.model_cache.torch_module_autocast.torch_module_autocast import (
    apply_custom_layers_to_model,
)
from invokeai.backend.patches.layers.lora_layer import LoRALayer
from invokeai.backend.quantization import nvfp4, nvfp4_matmul
from invokeai.backend.z_image import nvfp4_projections as z_image_projections
from tests.fixtures.quantized_payloads import nvfp4_signed_tensors


def _pack(module, *names):
    for name in names:
        tensors, _ = nvfp4_signed_tensors(name, getattr(module, name).weight >= 0)
        setattr(
            module,
            name,
            nvfp4.NVFP4Linear(
                tensors[f"{name}.weight"], tensors[f"{name}.weight_scale"], tensors[f"{name}.weight_scale_2"]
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
        return tuple(F.linear(x, module._dequantized_weight(x.device, x.dtype)) for module in modules)

    monkeypatch.setattr(
        nvfp4_matmul, "has_nvfp4_image_group_profile", lambda _x, _n, _count: not nvfp4_matmul._force_reference.get()
    )
    monkeypatch.setattr(nvfp4_matmul, "is_nvfp4_compute_enabled", lambda: True)
    monkeypatch.setattr(nvfp4, "nvfp4_native_linear", single)
    monkeypatch.setattr(nvfp4_matmul, "try_nvfp4_projections", group)
    return events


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


@torch.no_grad()
def test_z_image_runs_sidecars_hooks_and_changed_linears_individually(dispatch, monkeypatch):
    ff = FeedForward(128, 128)
    _pack(ff, "w1", "w3")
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


@pytest.mark.parametrize("processor", ["stock", "regional", "reference", "custom"])
@torch.no_grad()
def test_krea2_groups_only_kv_and_main_gate_up_with_identical_output(dispatch, processor):
    model = Krea2TransformerBlock(256, 256, 2, 1, 1e-5)
    _pack(model.attn, "to_q", "to_k", "to_v", "to_gate")
    _pack(model.ff, "gate", "up", "down")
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
    kv = [(attn.to_k, False), (attn.to_v, False)] if processor == "custom" else [(attn.to_k, attn.to_v)]
    attention = [(attn.to_q, False), *kv, (attn.to_gate, False)]
    reference = attention if processor == "reference" else []
    assert dispatch == reference + attention + [(ff.gate, ff.up), (ff.down, False)]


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
