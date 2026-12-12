"""CPU-only integration tests for ``WanDenoiseInvocation``.

These tests substitute a synthetic transformer (no weights) for the real
``WanTransformer3DModel`` so the denoise loop's shape-handling, scheduler
integration, CFG branch, and step-callback wiring can be exercised on a CPU
runner. End-to-end tests against real Wan checkpoints are gated behind
``INVOKEAI_HEAVY_TESTS=1`` and require a working CUDA install.
"""

from __future__ import annotations

import gc
import sys
import weakref
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch

import gguf
import numpy as np
import pytest
import torch
import torch.nn as nn

from invokeai.app.invocations.fields import ImageField, LatentsField, WanConditioningField, WanRefImageConditioningField
from invokeai.app.invocations.model import ModelIdentifierField, VAEField, WanTransformerField
from invokeai.app.invocations.wan.wan_denoise import (
    WanDenoiseInvocation,
    _ExpertSwapper,
)
from invokeai.app.invocations.wan.wan_ref_image_encoder import WanRefImageEncoderInvocation
from invokeai.app.invocations.wan.wan_video_denoise import WanVideoDenoiseInvocation
from invokeai.backend.model_manager.load.load_base import LoadedModel
from invokeai.backend.model_manager.load.model_cache.cache_record import CacheRecord
from invokeai.backend.model_manager.load.model_cache.cached_model.cached_model_with_partial_load import (
    CachedModelWithPartialLoad,
)
from invokeai.backend.model_manager.load.model_cache.model_cache import ModelCache
from invokeai.backend.model_manager.taxonomy import BaseModelType, ModelFormat, ModelType, WanVariantType
from invokeai.backend.patches.layers.lora_layer import LoRALayer
from invokeai.backend.patches.model_patch_raw import ModelPatchRaw
from invokeai.backend.quantization.gguf.ggml_tensor import GGMLTensor
from invokeai.backend.stable_diffusion.diffusion.conditioning_data import (
    ConditioningFieldData,
    WanConditioningInfo,
)
from invokeai.backend.util.devices import TorchDevice
from invokeai.backend.wan.working_memory import estimate_wan_denoise_working_memory


class _ZeroTransformer(nn.Module):
    """Stand-in for ``WanTransformer3DModel``.

    Returns ``torch.zeros_like(hidden_states)`` so the flow-matching scheduler
    treats every step as a no-op velocity. After N steps the latents equal the
    initial noise — a useful invariant for shape correctness.

    ``label`` lets dual-expert tests record which expert was invoked.
    """

    def __init__(self, label: str = "single") -> None:
        super().__init__()
        self.dtype = torch.float32
        self.label = label
        self.calls: list[tuple[int, ...]] = []
        self.timesteps_seen: list[float] = []

    def forward(  # noqa: D401 — match diffusers signature
        self,
        hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        attention_kwargs=None,
        return_dict: bool = True,
    ):
        # Record the call so assertions can verify shape contracts.
        self.calls.append(
            (
                tuple(hidden_states.shape),
                tuple(timestep.shape),
                tuple(encoder_hidden_states.shape),
            )
        )
        # Record the timestep (t.expand(B) → take first element).
        self.timesteps_seen.append(float(timestep.flatten()[0].item()))
        # Real Wan I2V transformer has in_channels=36 (16 noise + 20 ref-image
        # condition) but out_channels=16. T2V is 16/16 and TI2V-5B is 48/48 —
        # both have matching in/out. Mirror that by only collapsing the I2V
        # input width back to 16 channels.
        out_shape = list(hidden_states.shape)
        if out_shape[1] == 36:
            out_shape[1] = 16
        out = torch.zeros(out_shape, dtype=hidden_states.dtype, device=hidden_states.device)
        if return_dict:
            return type("Out", (), {"sample": out})
        return (out,)


@contextmanager
def _model_on_device_ctx(model: nn.Module):
    yield (None, model)


def _make_loaded_model(model: nn.Module) -> MagicMock:
    """Mock ``LoadedModel`` exposing only the methods the denoise loop touches."""
    loaded = MagicMock()
    loaded.model_on_device = lambda working_mem_bytes=None, working_memory=None: _model_on_device_ctx(model)
    return loaded


def _record_working_memory(context: MagicMock) -> list[int | None]:
    """Collect the bytes every expert load of this context asks the cache for, as a count or an estimate."""
    asked: list[int | None] = []
    load = context.models.load.side_effect

    def _recording_load(model_id) -> MagicMock:
        loaded = load(model_id)
        on_device = loaded.model_on_device
        loaded.model_on_device = lambda working_mem_bytes=None, *, working_memory=None: (
            asked.append(working_mem_bytes if working_memory is None else working_memory.reservation_bytes)
            or on_device()
        )
        return loaded

    context.models.load.side_effect = _recording_load
    return asked


_LATENT_SHAPE = torch.Size((1, 16, 1, 8, 8))
"""A one-frame A14B latent, for the swapper tests that do not look at the activations."""


def _reserved_for(
    variant: WanVariantType,
    latent_shape: tuple[int, ...],
    *,
    token_timesteps: bool = False,
    dtype: torch.dtype | None = None,
) -> int:
    """What a dense expert without LoRAs reserves over `latent_shape` on this test's device, in `dtype` or, by
    default, the one the nodes pick there."""
    device = TorchDevice.choose_torch_device()
    return estimate_wan_denoise_working_memory(
        torch.nn.Module(),
        variant=variant,
        latent_shape=torch.Size(latent_shape),
        token_timesteps=token_timesteps,
        model_format=ModelFormat.Diffusers,
        device=device,
        dtype=dtype or TorchDevice.choose_bfloat16_safe_dtype(device),
    ).reservation_bytes


def _build_context(
    transformer: nn.Module,
    *,
    variant: WanVariantType,
    model_root: Path,
    pos_cond: WanConditioningInfo,
    neg_cond: WanConditioningInfo | None,
    transformer_low: nn.Module | None = None,
) -> MagicMock:
    """Build a MagicMock InvocationContext sufficient for ``_run_diffusion``.

    When ``transformer_low`` is provided, ``context.models.load`` routes the
    request based on the ``ModelIdentifierField.submodel_type`` so dual-expert
    code paths see two distinct loaded models.
    """
    config = MagicMock()
    config.variant = variant
    config.format = "diffusers"

    context = MagicMock()
    context.models.get_config.return_value = config
    context.models.get_absolute_path.return_value = model_root

    def _load(model_id) -> MagicMock:
        submodel_type = getattr(model_id, "submodel_type", None)
        if transformer_low is not None and str(submodel_type) == "SubModelType.Transformer2":
            return _make_loaded_model(transformer_low)
        return _make_loaded_model(transformer)

    context.models.load.side_effect = _load

    def _load_conditioning(name: str) -> ConditioningFieldData:
        if name == "pos":
            return ConditioningFieldData(conditionings=[pos_cond])
        if name == "neg" and neg_cond is not None:
            return ConditioningFieldData(conditionings=[neg_cond])
        raise KeyError(name)

    context.conditioning.load.side_effect = _load_conditioning
    context.util.signal_progress = MagicMock()
    context.util.sd_step_callback = MagicMock()
    context.logger = MagicMock()
    context.config.get.return_value.wan_memory_optimization = False
    return context


def _make_conditioning(seq_len: int = 226, hidden: int = 4096) -> WanConditioningInfo:
    return WanConditioningInfo(
        prompt_embeds=torch.zeros(seq_len, hidden),
        prompt_attention_mask=None,
    )


def _make_invocation(
    transformer_field: WanTransformerField,
    pos_field: WanConditioningField,
    neg_field: WanConditioningField | None,
    *,
    width: int,
    height: int,
    steps: int,
    guidance_scale: float,
    guidance_scale_low_noise: float | None = None,
) -> WanDenoiseInvocation:
    return WanDenoiseInvocation(
        id="test",
        transformer=transformer_field,
        positive_conditioning=pos_field,
        negative_conditioning=neg_field,
        width=width,
        height=height,
        steps=steps,
        guidance_scale=guidance_scale,
        guidance_scale_low_noise=guidance_scale_low_noise,
        seed=42,
    )


@pytest.fixture
def fake_model_root():
    """A directory layout the denoise helpers can read.

    No ``scheduler/`` subfolder, so the scheduler falls back to defaults — that
    keeps the test self-contained.
    """
    with TemporaryDirectory() as tmp:
        yield Path(tmp)


@pytest.fixture(autouse=True)
def _force_cpu(monkeypatch):
    """Pin TorchDevice to CPU + float32 for deterministic, GPU-free tests."""
    from invokeai.backend.util.devices import TorchDevice

    monkeypatch.setattr(TorchDevice, "choose_torch_device", classmethod(lambda cls: torch.device("cpu")))
    monkeypatch.setattr(TorchDevice, "choose_bfloat16_safe_dtype", classmethod(lambda cls, device=None: torch.float32))


def _wan_transformer_field(*, dual: bool = False, boundary_ratio: float = 0.875) -> WanTransformerField:
    """Build a WanTransformerField. With ``dual=True`` a low-noise expert slot
    is also populated so the denoise loop exercises the MoE swap path."""
    base_id = {
        "key": "wan-test",
        "name": "wan-test",
        "base": "wan",
        "type": "main",
        "hash": "h",
    }
    field_kwargs: dict = {
        "transformer": {**base_id, "submodel_type": "transformer"},
        "boundary_ratio": boundary_ratio,
    }
    if dual:
        field_kwargs["transformer_low_noise"] = {**base_id, "submodel_type": "transformer_2"}
    return WanTransformerField(**field_kwargs)


class TestWanDenoiseShapes:
    """Verify the denoise loop runs end-to-end on CPU for both variants."""

    @pytest.mark.parametrize(
        "variant,latent_channels,scale,height,width",
        [
            (WanVariantType.T2V_A14B, 16, 8, 64, 64),
            (WanVariantType.TI2V_5B, 48, 16, 64, 64),
        ],
    )
    def test_run_diffusion_returns_4d_finite(
        self, variant, latent_channels, scale, height, width, fake_model_root
    ) -> None:
        transformer = _ZeroTransformer()
        pos = _make_conditioning()
        ctx = _build_context(
            transformer,
            variant=variant,
            model_root=fake_model_root,
            pos_cond=pos,
            neg_cond=None,
        )

        inv = _make_invocation(
            transformer_field=_wan_transformer_field(),
            pos_field=WanConditioningField(conditioning_name="pos"),
            neg_field=None,
            width=width,
            height=height,
            steps=4,
            guidance_scale=1.0,  # disables CFG, so neg conditioning isn't required
        )
        asked = _record_working_memory(ctx)

        latents = inv._run_diffusion(ctx)

        # The expert is loaded with room for this latent's activations, not the cache's default.
        assert asked == [_reserved_for(variant, (1, latent_channels, 1, height // scale, width // scale))]

        # Output is 4D [B, C, H/scale, W/scale] — temporal dim squeezed.
        assert latents.ndim == 4
        assert latents.shape == (1, latent_channels, height // scale, width // scale)
        assert torch.isfinite(latents).all()

        # Transformer should have been called exactly steps times.
        assert len(transformer.calls) == 4
        # Hidden states are 5D with T=1.
        h_shape, t_shape, ctx_shape = transformer.calls[0]
        assert h_shape == (1, latent_channels, 1, height // scale, width // scale)
        assert t_shape == (1,)
        assert ctx_shape == (1, 226, 4096)

        # Step callback invoked once per step.
        assert ctx.util.sd_step_callback.call_count == 4

    @pytest.mark.parametrize(
        ("cap_gib", "low_headroom_gib"),
        [(None, 2), (None, 11), (12, 32)],
        ids=["forward-limited", "warm-expert", "cache-cap"],
    )
    def test_expert_swapper_prices_shared_memory_after_each_expert_and_lora_load(
        self, monkeypatch: pytest.MonkeyPatch, cap_gib: int | None, low_headroom_gib: int
    ) -> None:
        gib = 2**30
        device = torch.device("cuda:0")
        monkeypatch.setattr(TorchDevice, "choose_torch_device", lambda: device)
        monkeypatch.setattr(TorchDevice, "empty_cache", lambda: None)
        monkeypatch.setattr("invokeai.app.invocations.wan.wan_denoise.device_is_integrated_cuda", lambda _: True)
        host_free = 60 * gib
        cache = ModelCache(
            execution_device=device,
            execution_device_working_mem_gb=3,
            enable_partial_loading=True,
            keep_ram_copy_of_weights=False,
            max_ram_cache_size_gb=32,
            max_vram_cache_size_gb=cap_gib,
            reserve_vram_gb=1,
        )
        monkeypatch.setattr(
            "invokeai.backend.model_manager.load.model_cache.memory_manager.device_is_integrated_cuda", lambda _: True
        )
        monkeypatch.setattr(TorchDevice, "integrated_cuda_memory_limits", lambda _, **kwargs: (host_free, sys.maxsize))
        monkeypatch.setattr(cache.memory_manager, "_get_reclaimable_allocator_bytes", lambda: 0)

        forward_estimate = MagicMock(reservation_bytes=3 * gib)
        monkeypatch.setattr(
            "invokeai.app.invocations.wan.wan_denoise.estimate_wan_denoise_working_memory",
            lambda *args, **kwargs: forward_estimate,
        )
        cached_model = MagicMock(spec=CachedModelWithPartialLoad, compute_device=device)
        cached_model.model = _ZeroTransformer()
        loaded = LoadedModel(MagicMock(), CacheRecord("wan", cached_model), cache)
        on_device = MagicMock()
        on_device.return_value.__enter__.return_value = (None, cached_model.model)
        monkeypatch.setattr(loaded, "model_on_device", on_device)
        trim = MagicMock(return_value=0)
        monkeypatch.setattr(loaded, "hold_resident_bytes", trim)
        monkeypatch.setattr(loaded, "unload_from_vram", lambda _: None)
        monkeypatch.setattr(cache.memory_manager, "_get_vram_in_use", lambda: cached_model.cur_vram_bytes())

        loras_loaded = False

        def load(label: str):
            nonlocal host_free, loras_loaded
            loras_loaded = False
            # The high expert consumes 27 GiB during its CPU cast; the low expert has 1 GiB already on device.
            host_free = (33 if label == "high" else low_headroom_gib) * gib
            cached_model.cur_vram_bytes.return_value = (0 if label == "high" else 1) * gib
            return loaded

        def load_loras():
            nonlocal host_free, loras_loaded
            if not loras_loaded:
                host_free -= gib
                loras_loaded = True
            return []

        context = MagicMock()
        context.models.load.side_effect = load
        swapper = _ExpertSwapper(
            context=context,
            high_model="high",
            low_model="low",
            inference_dtype=torch.bfloat16,
            variant=WanVariantType.T2V_A14B,
            latent_shape=_LATENT_SHAPE,
            high_lora_factory=load_loras,
            low_lora_factory=load_loras,
            optimize_memory=True,
        )
        try:
            with patch("invokeai.app.invocations.wan.wan_denoise.LayerPatcher.apply_smart_model_patches"):
                swapper.get(_ExpertSwapper.HIGH)
                # 32 GiB remain after the cold loads. A 12 GiB cap bounds that budget, and 1 GiB is reserved.
                reserve = (9 if cap_gib else 29) * gib
                on_device.assert_called_with(working_mem_bytes=reserve)
                assert cache.memory_manager._get_vram_available(reserve) == 2 * gib
                swapper.get(_ExpertSwapper.LOW)
                if low_headroom_gib == 2:
                    # 1 GiB remains after the loads. The lock must still make room for the 3 GiB forward.
                    on_device.assert_called_with(working_memory=forward_estimate)
                else:
                    # The warm expert needs just 1 GiB more to reach 2 GiB; it already counts against the cap.
                    reserve = (9 if cap_gib else 8) * gib
                    on_device.assert_called_with(working_mem_bytes=reserve)
                    assert cache.memory_manager._get_vram_available(reserve) == gib
                assert trim.call_count == 2
        finally:
            swapper.close()
            cache.shutdown()

    def test_expert_swapper_passes_aggressive_working_memory_to_model_cache(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        emptied: list[bool] = []
        monkeypatch.setattr(TorchDevice, "empty_cache", lambda *args, **kwargs: emptied.append(True))
        transformer = _ZeroTransformer()
        loaded = MagicMock()
        loaded.supports_partial_loading = True
        # `LoadedModel` exposes residency as a property, so a MagicMock must be given a real int
        # here or the swapper's arithmetic compares against a mock.
        loaded.resident_weight_bytes = 5 * 2**30
        loaded.weight_bytes = 14 * 2**30
        loaded.hold_resident_bytes.return_value = 3 * 2**30
        device_context = MagicMock()
        device_context.__enter__.return_value = (None, transformer)
        loaded.model_on_device.return_value = device_context
        context = MagicMock()
        context.models.load.return_value = loaded
        monkeypatch.setattr(TorchDevice, "choose_torch_device", lambda: torch.device("cuda:0"))
        monkeypatch.setattr(
            torch.cuda, "get_device_properties", lambda _: MagicMock(total_memory=24 * 2**30, is_integrated=False)
        )
        swapper = _ExpertSwapper(
            context=context,
            high_model=MagicMock(),
            low_model=None,
            inference_dtype=torch.bfloat16,
            variant=WanVariantType.T2V_A14B,
            latent_shape=_LATENT_SHAPE,
            optimize_memory=True,
        )

        try:
            assert swapper.get(_ExpertSwapper.HIGH) is transformer
        finally:
            swapper.close()

        loaded.model_on_device.assert_called_once_with(working_mem_bytes=22 * 2**30)
        loaded.hold_resident_bytes.assert_called_once_with(2 * 2**30)
        # One flush when the swapper closes, one more for the weights the trim moved to RAM.
        assert len(emptied) == 2

    @pytest.mark.parametrize("packed", [True, False], ids=["gguf", "dense"])
    def test_expert_swapper_reserves_a_gguf_experts_dequant_transient(self, packed: bool) -> None:
        """Without the aggressive budget the request is the forward's estimate: for a GGUF expert, its per-forward
        dequantization copy on top of the activations a dense expert asks for."""
        transformer = _ZeroTransformer()
        linear = torch.nn.Linear(256, 512, bias=False)
        if packed:
            raw = gguf.quantize(np.zeros((512, 256), np.float32), gguf.GGMLQuantizationType.Q8_0)
            linear.weight = torch.nn.Parameter(
                GGMLTensor(torch.from_numpy(raw), gguf.GGMLQuantizationType.Q8_0, linear.weight.shape, torch.bfloat16),
                requires_grad=False,
            )
        loaded = MagicMock()
        loaded.model = torch.nn.Sequential(linear)
        loaded.supports_partial_loading = True
        loaded.resident_weight_bytes = 0
        loaded.hold_resident_bytes.return_value = 0
        loaded.weight_bytes = 0
        device_context = MagicMock()
        device_context.__enter__.return_value = (None, transformer)
        loaded.model_on_device.return_value = device_context
        context = MagicMock()
        context.models.load.return_value = loaded
        swapper = _ExpertSwapper(
            context=context,
            high_model=MagicMock(),
            low_model=None,
            inference_dtype=torch.bfloat16,
            variant=WanVariantType.T2V_A14B,
            latent_shape=_LATENT_SHAPE,
        )

        try:
            swapper.get(_ExpertSwapper.HIGH)
        finally:
            swapper.close()

        ((), kwargs) = loaded.model_on_device.call_args
        activations = _reserved_for(WanVariantType.T2V_A14B, tuple(_LATENT_SHAPE), dtype=torch.bfloat16)
        if packed:
            # At least the bfloat16 copy of the weight it dequantizes on every forward.
            assert kwargs["working_memory"].reservation_bytes >= activations + 512 * 256 * torch.bfloat16.itemsize
        else:
            assert kwargs["working_memory"].reservation_bytes == activations

    def test_expert_swapper_reserves_a_gguf_experts_lora_sidecar(self) -> None:
        """A GGUF expert runs its LoRA as a sidecar that adds a full-size output per patched Linear beside the
        activations; that output, one row per token, has to be reserved on top of them."""
        linear = torch.nn.Linear(256, 512, bias=False)
        raw = gguf.quantize(np.zeros((512, 256), np.float32), gguf.GGMLQuantizationType.Q8_0)
        linear.weight = torch.nn.Parameter(
            GGMLTensor(torch.from_numpy(raw), gguf.GGMLQuantizationType.Q8_0, linear.weight.shape, torch.bfloat16),
            requires_grad=False,
        )
        lora = ModelPatchRaw(
            layers={"lora_transformer-0": LoRALayer(torch.zeros(512, 4), None, torch.zeros(4, 256), None, None)}
        )
        loaded = MagicMock()
        loaded.model = torch.nn.Sequential(linear)
        loaded.config.format = "gguf_quantized"
        loaded.supports_partial_loading = True
        loaded.hold_resident_bytes.return_value = 0
        loaded.weight_bytes = 0
        device_context = MagicMock()
        device_context.__enter__.return_value = (None, _ZeroTransformer())
        loaded.model_on_device.return_value = device_context
        context = MagicMock()
        context.models.load.return_value = loaded

        latent_shape = torch.Size((1, 16, 5, 80, 50))  # 5 * 40 * 25 = 5000 tokens

        def requested(with_lora: bool) -> int:
            swapper = _ExpertSwapper(
                context=context,
                high_model=MagicMock(),
                low_model=None,
                inference_dtype=torch.bfloat16,
                variant=WanVariantType.T2V_A14B,
                latent_shape=latent_shape,
                high_lora_factory=(lambda: iter([(lora, 1.0, None)])) if with_lora else None,
            )
            with patch("invokeai.app.invocations.wan.wan_denoise.LayerPatcher.apply_smart_model_patches"):
                try:
                    swapper.get(_ExpertSwapper.HIGH)
                finally:
                    swapper.close()
            return loaded.model_on_device.call_args.kwargs["working_memory"].reservation_bytes

        # The LoRA's tensors and the sidecar's output update, one row of out_features + rank per token, in bf16.
        lora_elements = 512 * 4 + 4 * 256
        assert requested(True) - requested(False) == (5000 * (512 + 4) + lora_elements) * torch.bfloat16.itemsize

    def test_expert_swapper_does_not_trim_when_residency_is_already_targeted(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        emptied: list[bool] = []
        monkeypatch.setattr(TorchDevice, "empty_cache", lambda *args, **kwargs: emptied.append(True))
        transformer = _ZeroTransformer()
        loaded = MagicMock()
        loaded.supports_partial_loading = True
        loaded.resident_weight_bytes = 2 * 2**30
        loaded.hold_resident_bytes.return_value = 0  # Nothing above the limit: the cache moves nothing.
        device_context = MagicMock()
        device_context.__enter__.return_value = (None, transformer)
        loaded.model_on_device.return_value = device_context
        context = MagicMock()
        context.models.load.return_value = loaded
        monkeypatch.setattr(TorchDevice, "choose_torch_device", lambda: torch.device("cuda:0"))
        monkeypatch.setattr(
            torch.cuda, "get_device_properties", lambda _: MagicMock(total_memory=24 * 2**30, is_integrated=False)
        )
        swapper = _ExpertSwapper(
            context=context,
            high_model=MagicMock(),
            low_model=None,
            inference_dtype=torch.bfloat16,
            variant=WanVariantType.T2V_A14B,
            latent_shape=_LATENT_SHAPE,
            optimize_memory=True,
        )

        try:
            assert swapper.get(_ExpertSwapper.HIGH) is transformer
        finally:
            swapper.close()

        loaded.model_on_device.assert_called_once_with(working_mem_bytes=22 * 2**30)
        loaded.hold_resident_bytes.assert_called_once_with(2 * 2**30)
        assert len(emptied) == 1, "nothing moved to RAM: only the flush of closing the swapper"

    def test_expert_swapper_skips_residency_trim_without_partial_loading(self, monkeypatch) -> None:
        forward_estimate = MagicMock(reservation_bytes=3 * 2**30)
        monkeypatch.setattr(TorchDevice, "choose_torch_device", lambda: torch.device("cuda:0"))
        monkeypatch.setattr(
            torch.cuda, "get_device_properties", lambda _: MagicMock(total_memory=24 * 2**30, is_integrated=False)
        )
        monkeypatch.setattr(
            "invokeai.app.invocations.wan.wan_denoise.estimate_wan_denoise_working_memory",
            lambda *args, **kwargs: forward_estimate,
        )
        transformer = _ZeroTransformer()
        loaded = MagicMock()
        loaded.supports_partial_loading = False
        loaded.resident_weight_bytes = 5 * 2**30
        device_context = MagicMock()
        device_context.__enter__.return_value = (None, transformer)
        loaded.model_on_device.return_value = device_context
        context = MagicMock()
        context.models.load.return_value = loaded
        swapper = _ExpertSwapper(
            context=context,
            high_model=MagicMock(),
            low_model=None,
            inference_dtype=torch.bfloat16,
            variant=WanVariantType.T2V_A14B,
            latent_shape=_LATENT_SHAPE,
            optimize_memory=True,
        )

        try:
            assert swapper.get(_ExpertSwapper.HIGH) is transformer
        finally:
            swapper.close()

        # Not the aggressive budget: without partial loading the expert asks for its forward's own estimate.
        loaded.model_on_device.assert_called_once_with(working_memory=forward_estimate)
        loaded.hold_resident_bytes.assert_not_called()
        context.logger.warning.assert_called_once()

    def test_cfg_doubles_transformer_calls(self, fake_model_root) -> None:
        """With cfg_scale != 1.0 and a negative prompt, each step runs the model twice."""
        transformer = _ZeroTransformer()
        pos = _make_conditioning()
        neg = _make_conditioning()
        ctx = _build_context(
            transformer,
            variant=WanVariantType.T2V_A14B,
            model_root=fake_model_root,
            pos_cond=pos,
            neg_cond=neg,
        )

        inv = _make_invocation(
            transformer_field=_wan_transformer_field(),
            pos_field=WanConditioningField(conditioning_name="pos"),
            neg_field=WanConditioningField(conditioning_name="neg"),
            width=64,
            height=64,
            steps=3,
            guidance_scale=4.0,
        )

        inv._run_diffusion(ctx)
        # 3 steps × 2 (cond + uncond) = 6 forward calls.
        assert len(transformer.calls) == 6

    def test_memory_optimization_config_wraps_each_active_expert_step(self, fake_model_root, monkeypatch) -> None:
        transformer = _ZeroTransformer()
        ctx = _build_context(
            transformer,
            variant=WanVariantType.T2V_A14B,
            model_root=fake_model_root,
            pos_cond=_make_conditioning(),
            neg_cond=None,
        )
        ctx.config.get.return_value.wan_memory_optimization = True
        enabled_calls: list[bool] = []

        @contextmanager
        def record_memory_optimization(_transformer, *, enabled: bool):
            enabled_calls.append(enabled)
            yield

        monkeypatch.setattr(
            "invokeai.app.invocations.wan.wan_denoise.wan_memory_optimization", record_memory_optimization
        )
        inv = _make_invocation(
            transformer_field=_wan_transformer_field(),
            pos_field=WanConditioningField(conditioning_name="pos"),
            neg_field=None,
            width=64,
            height=64,
            steps=3,
            guidance_scale=1.0,
        )

        inv._run_diffusion(ctx)

        assert enabled_calls == [True, True, True]

    def test_ti2v_image_rejects_dimensions_not_divisible_by_32(self, fake_model_root: Path) -> None:
        context = _build_context(
            _ZeroTransformer(),
            variant=WanVariantType.TI2V_5B,
            model_root=fake_model_root,
            pos_cond=_make_conditioning(),
            neg_cond=None,
        )
        invocation = _make_invocation(
            transformer_field=_wan_transformer_field(),
            pos_field=WanConditioningField(conditioning_name="pos"),
            neg_field=None,
            width=48,
            height=64,
            steps=2,
            guidance_scale=1.0,
        )

        with pytest.raises(ValueError, match="multiples of 32"):
            invocation._run_diffusion(context)

    def test_ti2v_video_without_reference_rejects_dimensions_not_divisible_by_32(self, fake_model_root: Path) -> None:
        context = _build_context(
            _ZeroTransformer(),
            variant=WanVariantType.TI2V_5B,
            model_root=fake_model_root,
            pos_cond=_make_conditioning(),
            neg_cond=None,
        )
        invocation = WanVideoDenoiseInvocation(
            id="test",
            transformer=_wan_transformer_field(),
            positive_conditioning=WanConditioningField(conditioning_name="pos"),
            negative_conditioning=None,
            ref_image=None,
            width=48,
            height=64,
            num_frames=5,
            steps=2,
            guidance_scale=1.0,
            seed=42,
        )

        with pytest.raises(ValueError, match="multiples of 32"):
            invocation._run_diffusion(context)

    def test_zero_velocity_preserves_initial_noise(self, fake_model_root) -> None:
        """A zero-output transformer means the flow-match step never updates latents."""
        transformer = _ZeroTransformer()
        pos = _make_conditioning()
        ctx = _build_context(
            transformer,
            variant=WanVariantType.T2V_A14B,
            model_root=fake_model_root,
            pos_cond=pos,
            neg_cond=None,
        )

        inv = _make_invocation(
            transformer_field=_wan_transformer_field(),
            pos_field=WanConditioningField(conditioning_name="pos"),
            neg_field=None,
            width=64,
            height=64,
            steps=4,
            guidance_scale=1.0,
        )

        latents = inv._run_diffusion(ctx)

        # Reproduce the same noise the loop would have generated and compare.
        from invokeai.backend.wan.sampling_utils import make_noise

        expected = make_noise(
            batch_size=1,
            latent_channels=16,
            height=64,
            width=64,
            spatial_scale_factor=8,
            device=torch.device("cpu"),
            dtype=torch.float32,
            seed=42,
        ).squeeze(2)

        assert torch.allclose(latents, expected, atol=1e-5)

    @pytest.mark.parametrize(
        ("num_frames", "window"),
        [(17, slice(1, 3)), (5, slice(0, 2)), (1, slice(0, 1))],
        ids=["5-latents", "2-latents", "1-latent"],
    )
    def test_video_previews_carry_the_middle_latent_frame_after_the_one_before_it(
        self, num_frames: int, window: slice, fake_model_root
    ) -> None:
        """With a zero-velocity transformer the latents stay the initial noise, so the window is checkable.

        17 frames are 5 latent frames: the middle one is 2, and the window is frames 1 and 2. A single
        latent frame has no frame before it; the field allows no fewer than 5 frames, so that case is
        built without validation to exercise the window's clamp.
        """
        from invokeai.backend.wan.sampling_utils import make_noise

        ctx = _build_context(
            _ZeroTransformer(),
            variant=WanVariantType.T2V_A14B,
            model_root=fake_model_root,
            pos_cond=_make_conditioning(),
            neg_cond=None,
        )
        fields = {
            "id": "test",
            "transformer": _wan_transformer_field(),
            "positive_conditioning": WanConditioningField(conditioning_name="pos"),
            "negative_conditioning": None,
            "ref_image": None,
            "width": 64,
            "height": 64,
            "num_frames": 5,
            "steps": 2,
            "guidance_scale": 1.0,
            "seed": 42,
        }
        # `model_copy` does not validate, which is what lets the 1-frame case past the field's minimum.
        invocation = WanVideoDenoiseInvocation(**fields).model_copy(update={"num_frames": num_frames})

        invocation._run_diffusion(ctx)

        noise = make_noise(
            batch_size=1,
            latent_channels=16,
            height=64,
            width=64,
            spatial_scale_factor=8,
            device=torch.device("cpu"),
            dtype=torch.float32,
            seed=42,
            num_latent_frames=(num_frames - 1) // 4 + 1,
        )
        previews = [call.args[0].latents for call in ctx.util.sd_step_callback.call_args_list]
        assert [call.args[1] for call in ctx.util.sd_step_callback.call_args_list] == [BaseModelType.Wan] * 2
        assert all(p.shape == (1, 16, window.stop - window.start, 8, 8) for p in previews)
        assert all(torch.allclose(p, noise[:, :, window], atol=1e-5) for p in previews)


class TestWanDenoiseDualExpert:
    """Verify the A14B dual-expert MoE swap behaves correctly."""

    def test_swap_fires_at_boundary(self, fake_model_root) -> None:
        """High expert handles t >= boundary_timestep, low expert handles t < boundary_timestep."""
        high = _ZeroTransformer(label="high")
        low = _ZeroTransformer(label="low")
        pos = _make_conditioning()
        ctx = _build_context(
            high,
            transformer_low=low,
            variant=WanVariantType.T2V_A14B,
            model_root=fake_model_root,
            pos_cond=pos,
            neg_cond=None,
        )

        # boundary_ratio=0.5 → boundary_timestep=500 (default num_train_timesteps=1000).
        inv = _make_invocation(
            transformer_field=_wan_transformer_field(dual=True, boundary_ratio=0.5),
            pos_field=WanConditioningField(conditioning_name="pos"),
            neg_field=None,
            width=64,
            height=64,
            steps=10,
            guidance_scale=1.0,
        )

        inv._run_diffusion(ctx)

        # Both experts called.
        assert len(high.timesteps_seen) > 0, "high-noise expert never invoked"
        assert len(low.timesteps_seen) > 0, "low-noise expert never invoked"

        # Every high-noise timestep is >= 500; every low-noise timestep is < 500.
        for t in high.timesteps_seen:
            assert t >= 500.0, f"high-noise expert saw t={t}, should be >= 500"
        for t in low.timesteps_seen:
            assert t < 500.0, f"low-noise expert saw t={t}, should be < 500"

        # Total steps adds up.
        assert len(high.timesteps_seen) + len(low.timesteps_seen) == 10

    def test_no_swap_when_boundary_skipped(self, fake_model_root) -> None:
        """boundary_ratio=0.0 → boundary_timestep=0 → all timesteps go to high-noise expert."""
        high = _ZeroTransformer(label="high")
        low = _ZeroTransformer(label="low")
        pos = _make_conditioning()
        ctx = _build_context(
            high,
            transformer_low=low,
            variant=WanVariantType.T2V_A14B,
            model_root=fake_model_root,
            pos_cond=pos,
            neg_cond=None,
        )

        inv = _make_invocation(
            transformer_field=_wan_transformer_field(dual=True, boundary_ratio=0.0),
            pos_field=WanConditioningField(conditioning_name="pos"),
            neg_field=None,
            width=64,
            height=64,
            steps=4,
            guidance_scale=1.0,
        )

        inv._run_diffusion(ctx)

        # boundary_timestep=0 → t >= 0 always → high-noise expert handles every step.
        assert len(high.timesteps_seen) == 4
        assert len(low.timesteps_seen) == 0

    def test_full_low_noise_when_boundary_at_max(self, fake_model_root) -> None:
        """boundary_ratio=1.0 → boundary_timestep=1000 → every step goes to the low-noise expert.

        The UniPC flow schedule's first timestep is slightly below 1000 (flow sigmas
        don't start exactly at 1.0), so with the boundary at the maximum no timestep
        satisfies ``t >= 1000`` and the high-noise expert is never invoked.
        """
        high = _ZeroTransformer(label="high")
        low = _ZeroTransformer(label="low")
        pos = _make_conditioning()
        ctx = _build_context(
            high,
            transformer_low=low,
            variant=WanVariantType.T2V_A14B,
            model_root=fake_model_root,
            pos_cond=pos,
            neg_cond=None,
        )

        inv = _make_invocation(
            transformer_field=_wan_transformer_field(dual=True, boundary_ratio=1.0),
            pos_field=WanConditioningField(conditioning_name="pos"),
            neg_field=None,
            width=64,
            height=64,
            steps=4,
            guidance_scale=1.0,
        )

        inv._run_diffusion(ctx)

        # All steps are < 1000 → low expert handles the whole schedule.
        assert len(high.timesteps_seen) == 0
        assert len(low.timesteps_seen) == 4

    def test_cfg_with_dual_experts_doubles_calls_per_step(self, fake_model_root) -> None:
        """With negative conditioning + cfg_scale != 1, every step runs the active expert twice."""
        high = _ZeroTransformer(label="high")
        low = _ZeroTransformer(label="low")
        pos = _make_conditioning()
        neg = _make_conditioning()
        ctx = _build_context(
            high,
            transformer_low=low,
            variant=WanVariantType.T2V_A14B,
            model_root=fake_model_root,
            pos_cond=pos,
            neg_cond=neg,
        )

        inv = _make_invocation(
            transformer_field=_wan_transformer_field(dual=True, boundary_ratio=0.5),
            pos_field=WanConditioningField(conditioning_name="pos"),
            neg_field=WanConditioningField(conditioning_name="neg"),
            width=64,
            height=64,
            steps=6,
            guidance_scale=4.0,
            guidance_scale_low_noise=2.0,  # Field accepted by the invocation; effect is implicit.
        )

        inv._run_diffusion(ctx)

        # Total transformer invocations: 6 steps × 2 (cond + uncond) = 12, split across experts.
        total = len(high.timesteps_seen) + len(low.timesteps_seen)
        assert total == 12

        # Each unique timestep appears twice (cond + uncond) on the same expert.
        high_counts = Counter(high.timesteps_seen)
        low_counts = Counter(low.timesteps_seen)
        assert all(v == 2 for v in high_counts.values()), high_counts
        assert all(v == 2 for v in low_counts.values()), low_counts

        # And the swap actually happened — both experts saw work.
        assert len(high_counts) > 0 and len(low_counts) > 0

    def test_low_noise_cfg_runs_when_primary_scale_is_one(self, fake_model_root) -> None:
        high = _ZeroTransformer(label="high")
        low = _ZeroTransformer(label="low")
        ctx = _build_context(
            high,
            transformer_low=low,
            variant=WanVariantType.T2V_A14B,
            model_root=fake_model_root,
            pos_cond=_make_conditioning(),
            neg_cond=_make_conditioning(),
        )
        inv = _make_invocation(
            transformer_field=_wan_transformer_field(dual=True, boundary_ratio=0.5),
            pos_field=WanConditioningField(conditioning_name="pos"),
            neg_field=WanConditioningField(conditioning_name="neg"),
            width=64,
            height=64,
            steps=6,
            guidance_scale=1.0,
            guidance_scale_low_noise=2.0,
        )

        inv._run_diffusion(ctx)

        assert len(high.timesteps_seen) > 0
        assert len(low.timesteps_seen) > 0
        assert all(count == 1 for count in Counter(high.timesteps_seen).values())
        assert all(count == 2 for count in Counter(low.timesteps_seen).values())


class TestWanDenoiseRefImage:
    """Phase 7: VAE-latent reference-image conditioning for I2V-A14B.

    The denoise loop must concatenate the 20-channel condition tensor to the
    16-channel noise latents at every transformer call, producing 36-channel
    input. Variant gate must fast-fail when ref_image is wired to a non-I2V
    transformer."""

    def _build_ctx_with_condition(
        self,
        transformer: _ZeroTransformer,
        variant: WanVariantType,
        model_root: Path,
        condition_tensor: torch.Tensor | None,
    ) -> MagicMock:
        ctx = _build_context(
            transformer,
            variant=variant,
            model_root=model_root,
            pos_cond=_make_conditioning(),
            neg_cond=None,
        )
        if condition_tensor is not None:
            ctx.tensors.load.return_value = condition_tensor
        return ctx

    def _make_inv_with_ref(
        self,
        ref_field: "WanRefImageConditioningField | None",
        *,
        width: int = 64,
        height: int = 64,
    ) -> WanDenoiseInvocation:
        return WanDenoiseInvocation(
            id="test",
            transformer=_wan_transformer_field(dual=True),
            positive_conditioning=WanConditioningField(conditioning_name="pos"),
            negative_conditioning=None,
            ref_image=ref_field,
            width=width,
            height=height,
            steps=3,
            guidance_scale=1.0,
            seed=42,
        )

    def test_ref_image_concatenated_to_36_channels(self, fake_model_root: Path) -> None:
        """I2V_A14B + ref_image → transformer sees [B, 36, T, H/8, W/8]."""
        transformer = _ZeroTransformer()
        # Build the 20-channel condition tensor the encoder would have saved:
        # 4-ch first-frame mask + 16-ch VAE-encoded image latents.
        # At 64x64 → 8x8 latent spatial dims.
        condition = torch.zeros(1, 20, 1, 8, 8)
        ctx = self._build_ctx_with_condition(transformer, WanVariantType.I2V_A14B, fake_model_root, condition)

        ref_field = WanRefImageConditioningField(condition_tensor_name="condition", width=64, height=64)
        inv = self._make_inv_with_ref(ref_field)
        inv._run_diffusion(ctx)

        assert len(transformer.calls) == 3
        # Every call's hidden_states must have 36 channels (16 noise + 20 condition).
        for h_shape, *_ in transformer.calls:
            assert h_shape == (1, 36, 1, 8, 8), f"expected 36-channel input, got {h_shape}"

    @pytest.mark.parametrize("node", ["image", "video"])
    def test_i2v_without_ref_image_raises_before_any_work(self, node: str, fake_model_root: Path) -> None:
        """I2V_A14B with no ref_image must fail with an actionable message, not a 16-vs-36 channel error."""
        transformer = _ZeroTransformer()
        ctx = self._build_ctx_with_condition(
            transformer, WanVariantType.I2V_A14B, fake_model_root, condition_tensor=None
        )

        inv = self._make_inv_with_ref(ref_field=None) if node == "image" else _make_video_invocation()
        with pytest.raises(ValueError, match="needs a Reference Image"):
            inv._run_diffusion(ctx)

        # The check must run before any conditioning loads; the experts load lazily much later.
        ctx.conditioning.load.assert_not_called()
        assert transformer.calls == []

    def test_variant_gate_rejects_ref_image_on_t2v(self, fake_model_root: Path) -> None:
        """T2V_A14B + ref_image must raise — fast-fail before doing any work."""
        transformer = _ZeroTransformer()
        condition = torch.zeros(1, 20, 1, 8, 8)
        ctx = self._build_ctx_with_condition(transformer, WanVariantType.T2V_A14B, fake_model_root, condition)

        ref_field = WanRefImageConditioningField(condition_tensor_name="condition", width=64, height=64)
        inv = self._make_inv_with_ref(ref_field)
        with pytest.raises(ValueError, match="only supported by the Wan 2.2 I2V variant"):
            inv._run_diffusion(ctx)

    def test_variant_gate_rejects_ref_image_on_ti2v(self, fake_model_root: Path) -> None:
        """TI2V-5B + ref_image must raise — TI2V uses a different image path."""
        transformer = _ZeroTransformer()
        condition = torch.zeros(1, 20, 1, 8, 8)
        ctx = self._build_ctx_with_condition(transformer, WanVariantType.TI2V_5B, fake_model_root, condition)

        ref_field = WanRefImageConditioningField(condition_tensor_name="condition", width=64, height=64)
        inv = self._make_inv_with_ref(ref_field)
        with pytest.raises(ValueError, match="only supported by the Wan 2.2 I2V variant"):
            inv._run_diffusion(ctx)

    def test_dim_mismatch_raises(self, fake_model_root: Path) -> None:
        """If the encoder's width/height differ from denoise's, fail clearly."""
        transformer = _ZeroTransformer()
        condition = torch.zeros(1, 20, 1, 8, 8)
        ctx = self._build_ctx_with_condition(transformer, WanVariantType.I2V_A14B, fake_model_root, condition)

        ref_field = WanRefImageConditioningField(condition_tensor_name="condition", width=512, height=512)
        inv = self._make_inv_with_ref(ref_field, width=64, height=64)
        with pytest.raises(ValueError, match="must match denoise dimensions"):
            inv._run_diffusion(ctx)

    @pytest.mark.parametrize(
        ("shape", "error"),
        [
            ((1, 20, 1, 8), "5D"),
            ((2, 20, 1, 8, 8), "batch size 1"),
            ((1, 19, 1, 8, 8), "20 channels"),
            ((1, 20, 2, 8, 8), "single latent frame"),
            ((1, 20, 1, 4, 8), "8x8"),
        ],
        ids=["rank", "batch", "channels", "temporal", "spatial"],
    )
    def test_ref_condition_tensor_must_match_image_denoise_contract(
        self, shape: tuple[int, ...], error: str, fake_model_root: Path
    ) -> None:
        transformer = _ZeroTransformer()
        condition = torch.zeros(*shape)
        ctx = self._build_ctx_with_condition(transformer, WanVariantType.I2V_A14B, fake_model_root, condition)
        ref_field = WanRefImageConditioningField(condition_tensor_name="condition", width=64, height=64)
        inv = self._make_inv_with_ref(ref_field)

        with pytest.raises(ValueError, match=error):
            inv._run_diffusion(ctx)

        assert transformer.calls == []


class TestWanDenoiseInpaint:
    """Phase 8: ``denoise_mask`` (inpaint) wiring via ``RectifiedFlowInpaintExtension``.

    User-side mask convention (matches Anima / Flux): 1.0 = preserve,
    0.0 = regenerate. After ``_prep_inpaint_mask`` inverts, the extension
    sees: 0.0 = preserve, 1.0 = regenerate.

    With the synthetic zero-output transformer, the scheduler step is a
    no-op (noise_pred=0 → latents unchanged). The init latents are placed
    into the preserved regions at every step via the extension's merge
    function; the regenerated regions stay as the original noise tensor
    because the model never updates them.
    """

    def _build_inpaint_context(
        self,
        transformer: _ZeroTransformer,
        variant: WanVariantType,
        model_root: Path,
        init_latents: torch.Tensor,
        mask: torch.Tensor,
    ) -> MagicMock:
        ctx = _build_context(
            transformer,
            variant=variant,
            model_root=model_root,
            pos_cond=_make_conditioning(),
            neg_cond=None,
        )

        # tensors.load needs to return different tensors for the init-latents
        # and the mask, dispatched by the name field.
        def _load_tensor(name: str) -> torch.Tensor:
            if name == "init":
                return init_latents
            if name == "mask":
                return mask
            raise KeyError(name)

        ctx.tensors.load.side_effect = _load_tensor
        return ctx

    def test_preserved_region_matches_init_exactly(self, fake_model_root: Path) -> None:
        from invokeai.app.invocations.fields import DenoiseMaskField, LatentsField

        transformer = _ZeroTransformer()
        # 64x64 image -> 8x8 latents at scale 8 (T2V-A14B family).
        # Init latents: fixed value 0.5 so the preserved region is detectable.
        init_latents = torch.full((1, 16, 8, 8), 0.5)
        # Mask: 8x8 spatial mask, half-1 (preserve left), half-0 (regenerate right).
        # User-side convention: 1 = preserve, 0 = regenerate.
        mask = torch.zeros(1, 1, 8, 8)
        mask[..., :, :4] = 1.0  # left half preserved

        ctx = self._build_inpaint_context(
            transformer,
            variant=WanVariantType.T2V_A14B,
            model_root=fake_model_root,
            init_latents=init_latents,
            mask=mask,
        )

        inv = WanDenoiseInvocation(
            id="test",
            transformer=_wan_transformer_field(),
            positive_conditioning=WanConditioningField(conditioning_name="pos"),
            negative_conditioning=None,
            latents=LatentsField(latents_name="init"),
            denoise_mask=DenoiseMaskField(mask_name="mask", masked_latents_name=None, gradient=False),
            width=64,
            height=64,
            steps=4,
            guidance_scale=1.0,
            denoising_start=0.0,
            denoising_end=1.0,
            seed=42,
        )

        out = inv._run_diffusion(ctx)  # [B, C, H_lat, W_lat]
        assert out.shape == (1, 16, 8, 8)

        # Preserved (left) half: must exactly match the init latents at t_prev=0
        # (final step's merge produces noised_init = noise*0 + 1*init = init).
        assert torch.allclose(out[..., :, :4], torch.full_like(out[..., :, :4], 0.5)), (
            "Preserved region must equal init latents at the end of denoise"
        )

        # Regenerated (right) half: model never changed anything (zero transformer)
        # so this region stays equal to the original noise, NOT to init.
        # Assert it's *not* equal to init — concrete proof the regions are
        # being handled separately.
        assert not torch.allclose(out[..., :, 4:], torch.full_like(out[..., :, 4:], 0.5)), (
            "Regenerated region should NOT equal init — extension must route it through the model path"
        )

    def test_inpaint_requires_init_latents(self, fake_model_root: Path) -> None:
        """Providing a mask without init latents must raise — there's nothing
        to merge back into the preserved regions."""
        from invokeai.app.invocations.fields import DenoiseMaskField

        transformer = _ZeroTransformer()
        mask = torch.ones(1, 1, 8, 8)
        ctx = self._build_inpaint_context(
            transformer,
            variant=WanVariantType.T2V_A14B,
            model_root=fake_model_root,
            init_latents=torch.zeros(1, 16, 8, 8),  # unused
            mask=mask,
        )

        inv = WanDenoiseInvocation(
            id="test",
            transformer=_wan_transformer_field(),
            positive_conditioning=WanConditioningField(conditioning_name="pos"),
            negative_conditioning=None,
            latents=None,  # missing — error
            denoise_mask=DenoiseMaskField(mask_name="mask", masked_latents_name=None, gradient=False),
            width=64,
            height=64,
            steps=2,
            guidance_scale=1.0,
            seed=42,
        )

        with pytest.raises(ValueError, match="img2img inpainting"):
            inv._run_diffusion(ctx)

    def test_no_mask_path_is_unchanged(self, fake_model_root: Path) -> None:
        """Without a denoise_mask, the loop behaves as before — sanity check
        that adding the inpaint extension didn't introduce a regression on
        the non-inpaint codepath."""
        from invokeai.app.invocations.fields import LatentsField

        transformer = _ZeroTransformer()
        init_latents = torch.full((1, 16, 8, 8), 0.3)
        ctx = self._build_inpaint_context(
            transformer,
            variant=WanVariantType.T2V_A14B,
            model_root=fake_model_root,
            init_latents=init_latents,
            mask=torch.zeros(1, 1, 8, 8),  # unused — no mask wired
        )

        inv = WanDenoiseInvocation(
            id="test",
            transformer=_wan_transformer_field(),
            positive_conditioning=WanConditioningField(conditioning_name="pos"),
            negative_conditioning=None,
            latents=LatentsField(latents_name="init"),
            denoise_mask=None,  # no mask
            width=64,
            height=64,
            steps=4,
            guidance_scale=1.0,
            denoising_start=0.5,  # img2img-style partial denoise
            denoising_end=1.0,
            seed=42,
        )

        out = inv._run_diffusion(ctx)
        assert out.shape == (1, 16, 8, 8)
        assert torch.isfinite(out).all()


class TestLoRAExpertWiring:
    def test_high_only_loras_do_not_leak_to_low_expert(self, fake_model_root) -> None:
        """A LoRA routed only to the primary (high-noise) list must not be applied to
        the low-noise expert (PR #9163 review): the old ``loras_low_noise or loras``
        fallback silently reused the primary list for the low expert, so an
        expert-tagged LoRA (e.g. a Lightning high-noise distill) was misapplied and
        high-only targeting was impossible."""
        from unittest.mock import patch

        from invokeai.app.invocations.model import LoRAField
        from invokeai.app.invocations.wan.wan_denoise import _ExpertSwapper  # noqa: F401 (documents the patch target)

        captured: dict = {}

        class _RecordingSwapper:
            HIGH = "high"
            LOW = "low"

            def __init__(self, **kwargs) -> None:
                captured.update(kwargs)
                self._model = _ZeroTransformer(label="either")

            def get(self, label: str) -> nn.Module:
                return self._model

            def close(self) -> None:
                pass

        field = _wan_transformer_field(dual=True)
        field.loras.append(
            LoRAField(
                lora={"key": "l", "hash": "h", "name": "lightning-high", "base": "wan", "type": "lora"},
                weight=1.0,
            )
        )
        assert field.loras_low_noise == []

        ctx = _build_context(
            _ZeroTransformer(label="high"),
            transformer_low=_ZeroTransformer(label="low"),
            variant=WanVariantType.T2V_A14B,
            model_root=fake_model_root,
            pos_cond=_make_conditioning(),
            neg_cond=None,
        )
        inv = _make_invocation(
            transformer_field=field,
            pos_field=WanConditioningField(conditioning_name="pos"),
            neg_field=None,
            width=64,
            height=64,
            steps=2,
            guidance_scale=1.0,
        )
        with patch("invokeai.app.invocations.wan.wan_denoise._ExpertSwapper", _RecordingSwapper):
            inv._run_diffusion(ctx)

        assert captured["high_lora_factory"] is not None
        assert captured["low_lora_factory"] is None


class TestDefaultSchedulerForVariant:
    """``_default_scheduler_for_variant`` returns the right class + config when no
    on-disk ``scheduler/`` directory exists (the standalone GGUF / single-file case).
    """

    def test_ti2v_5b_returns_unipc_with_flow_config(self) -> None:
        from diffusers import UniPCMultistepScheduler

        from invokeai.app.invocations.wan.wan_denoise import _default_scheduler_for_variant

        s = _default_scheduler_for_variant(WanVariantType.TI2V_5B)
        assert isinstance(s, UniPCMultistepScheduler)
        # The combination below is what makes this a "Wan flow" UniPC rather than a
        # generic UniPC schedule — wrong values here drift on TI2V-5B samples.
        assert s.config.flow_shift == 5.0
        assert s.config.prediction_type == "flow_prediction"
        assert s.config.use_flow_sigmas is True
        assert s.config.solver_type == "bh2"

    def test_a14b_variants_return_unipc_with_flow_shift_3(self) -> None:
        """Both A14B reference repos (Wan-AI/Wan2.2-{T2V,I2V}-A14B-Diffusers) ship
        UniPCMultistepScheduler with flow_shift=3.0 — NOT FlowMatchEuler (PR #9163
        review): an unshifted Euler fallback silently degrades every A14B GGUF render
        and skews how many steps land above the MoE expert boundary."""
        from diffusers import UniPCMultistepScheduler

        from invokeai.app.invocations.wan.wan_denoise import _default_scheduler_for_variant

        for v in (WanVariantType.T2V_A14B, WanVariantType.I2V_A14B):
            s = _default_scheduler_for_variant(v)
            assert isinstance(s, UniPCMultistepScheduler)
            assert s.config.flow_shift == 3.0
            assert s.config.prediction_type == "flow_prediction"
            assert s.config.use_flow_sigmas is True
            assert s.config.solver_type == "bh2"


class _TimestepRecordingTransformer(_ZeroTransformer):
    """_ZeroTransformer that additionally keeps the full per-token timestep tensor and
    the frame-0 slice of each hidden_states input — needed to verify the TI2V-5B
    expand-timesteps blend, which _ZeroTransformer's scalar recording can't observe."""

    def __init__(self, label: str = "single") -> None:
        super().__init__(label)
        self.full_timesteps: list[torch.Tensor] = []
        self.frame0_inputs: list[torch.Tensor] = []

    def forward(self, hidden_states, timestep, encoder_hidden_states, attention_kwargs=None, return_dict=True):
        self.full_timesteps.append(timestep.detach().clone())
        self.frame0_inputs.append(hidden_states[:, :, 0].detach().clone())
        return super().forward(hidden_states, timestep, encoder_hidden_states, attention_kwargs, return_dict)


def _make_video_invocation(
    *,
    ref_field: WanRefImageConditioningField | None = None,
    width: int = 64,
    height: int = 64,
    num_frames: int = 17,
    steps: int = 3,
    guidance_scale: float = 1.0,
    transformer_field: WanTransformerField | None = None,
) -> WanVideoDenoiseInvocation:
    return WanVideoDenoiseInvocation(
        id="test",
        transformer=transformer_field or _wan_transformer_field(),
        positive_conditioning=WanConditioningField(conditioning_name="pos"),
        negative_conditioning=None,
        ref_image=ref_field,
        width=width,
        height=height,
        num_frames=num_frames,
        steps=steps,
        guidance_scale=guidance_scale,
        seed=42,
    )


@pytest.mark.parametrize("invocation_type", ["image", "video", "reference"])
@pytest.mark.parametrize(
    ("width", "height"),
    [(0, 64), (-16, 64), (64, 0), (64, -16)],
    ids=["zero-width", "negative-width", "zero-height", "negative-height"],
)
def test_spatial_dimensions_must_be_positive(invocation_type: str, width: int, height: int) -> None:
    with pytest.raises(ValueError):
        if invocation_type == "image":
            _make_invocation(
                _wan_transformer_field(),
                WanConditioningField(conditioning_name="pos"),
                None,
                width=width,
                height=height,
                steps=1,
                guidance_scale=1.0,
            )
        elif invocation_type == "video":
            _make_video_invocation(width=width, height=height)
        else:
            vae_id = ModelIdentifierField(
                key="wan-vae",
                hash="h",
                name="wan-vae",
                base=BaseModelType.Wan,
                type=ModelType.VAE,
            )
            WanRefImageEncoderInvocation(
                id="test",
                image=ImageField(image_name="image.png"),
                vae=VAEField(vae=vae_id),
                width=width,
                height=height,
            )


@pytest.mark.parametrize(
    ("shape", "error"),
    [
        ((16, 8, 8), "4D"),
        ((2, 16, 8, 8), "batch size 1"),
        ((1, 16, 2, 8, 8), "single-frame"),
        ((1, 48, 8, 8), "16 channels"),
        ((1, 16, 4, 8), "8x8"),
    ],
    ids=["rank", "batch", "temporal", "channels", "spatial"],
)
def test_initial_latents_must_match_image_denoise_contract(
    shape: tuple[int, ...], error: str, fake_model_root: Path
) -> None:
    ctx = _build_context(
        _ZeroTransformer(),
        variant=WanVariantType.T2V_A14B,
        model_root=fake_model_root,
        pos_cond=_make_conditioning(),
        neg_cond=None,
    )
    ctx.tensors.load.return_value = torch.zeros(*shape)
    invocation = _make_invocation(
        _wan_transformer_field(),
        WanConditioningField(conditioning_name="pos"),
        None,
        width=64,
        height=64,
        steps=1,
        guidance_scale=1.0,
    )
    invocation.latents = LatentsField(latents_name="init")
    invocation.add_noise = False
    invocation.denoising_start = 0.1
    invocation.denoising_end = 0.2

    with pytest.raises(ValueError, match=error):
        invocation._run_diffusion(ctx)


class TestWanVideoDenoiseMultiFrame:
    """The multi-frame (T_lat > 1) video denoise loop — the core video feature.

    Uses the same synthetic zero-velocity transformer as the single-frame tests:
    latents shapes, per-variant conditioning mechanisms (A14B channel-concat vs
    TI2V-5B expand-timesteps mask blend), and the zero-velocity noise invariant
    are all checkable on CPU without weights.
    """

    def test_low_noise_cfg_runs_when_primary_scale_is_one(self, fake_model_root: Path) -> None:
        high = _ZeroTransformer(label="high")
        low = _ZeroTransformer(label="low")
        ctx = _build_context(
            high,
            transformer_low=low,
            variant=WanVariantType.T2V_A14B,
            model_root=fake_model_root,
            pos_cond=_make_conditioning(),
            neg_cond=_make_conditioning(),
        )
        inv = WanVideoDenoiseInvocation(
            id="test",
            transformer=_wan_transformer_field(dual=True, boundary_ratio=0.5),
            positive_conditioning=WanConditioningField(conditioning_name="pos"),
            negative_conditioning=WanConditioningField(conditioning_name="neg"),
            ref_image=None,
            width=64,
            height=64,
            num_frames=5,
            steps=6,
            guidance_scale=1.0,
            guidance_scale_low_noise=2.0,
            seed=42,
        )

        inv._run_diffusion(ctx)

        assert all(count == 1 for count in Counter(high.timesteps_seen).values())
        assert all(count == 2 for count in Counter(low.timesteps_seen).values())

    @pytest.mark.parametrize(
        "variant,latent_channels,scale",
        [
            (WanVariantType.T2V_A14B, 16, 8),
            (WanVariantType.TI2V_5B, 48, 16),
        ],
    )
    def test_t2v_multi_frame_returns_5d_finite(self, variant, latent_channels, scale, fake_model_root) -> None:
        transformer = _ZeroTransformer()
        ctx = _build_context(
            transformer,
            variant=variant,
            model_root=fake_model_root,
            pos_cond=_make_conditioning(),
            neg_cond=None,
        )
        inv = _make_video_invocation(num_frames=17, steps=3)
        asked = _record_working_memory(ctx)

        latents = inv._run_diffusion(ctx)

        # 17 pixel frames -> (17 - 1) / 4 + 1 = 5 latent frames.
        h_lat, w_lat = 64 // scale, 64 // scale
        assert asked == [_reserved_for(variant, (1, latent_channels, 5, h_lat, w_lat))]
        assert latents.shape == (1, latent_channels, 5, h_lat, w_lat)
        assert torch.isfinite(latents).all()
        assert len(transformer.calls) == 3
        for h_shape, t_shape, _ctx_shape in transformer.calls:
            assert h_shape == (1, latent_channels, 5, h_lat, w_lat)
            assert t_shape == (1,)  # T2V: scalar timestep per batch item

    def test_zero_velocity_preserves_initial_noise_video(self, fake_model_root) -> None:
        transformer = _ZeroTransformer()
        ctx = _build_context(
            transformer,
            variant=WanVariantType.T2V_A14B,
            model_root=fake_model_root,
            pos_cond=_make_conditioning(),
            neg_cond=None,
        )
        inv = _make_video_invocation(num_frames=17, steps=4)
        asked = _record_working_memory(ctx)

        latents = inv._run_diffusion(ctx)

        # Room for all five latent frames' activations, not the cache's default.
        assert asked == [_reserved_for(WanVariantType.T2V_A14B, (1, 16, 5, 8, 8))]

        from invokeai.backend.wan.sampling_utils import make_noise

        expected = make_noise(
            batch_size=1,
            latent_channels=16,
            height=64,
            width=64,
            spatial_scale_factor=8,
            device=torch.device("cpu"),
            dtype=torch.float32,
            seed=42,
            num_latent_frames=5,
        )
        assert torch.allclose(latents, expected, atol=1e-5)

    def test_a14b_i2v_video_concatenates_condition_across_frames(self, fake_model_root) -> None:
        """I2V-A14B video: the [1, 20, T_lat, ...] condition concats to 36 channels at
        every step, with T_lat matching the noise latents."""
        transformer = _ZeroTransformer()
        ctx = _build_context(
            transformer,
            variant=WanVariantType.I2V_A14B,
            model_root=fake_model_root,
            pos_cond=_make_conditioning(),
            neg_cond=None,
        )
        ctx.tensors.load.return_value = torch.zeros(1, 20, 5, 8, 8)
        ref = WanRefImageConditioningField(condition_tensor_name="condition", width=64, height=64, num_frames=17)
        inv = _make_video_invocation(ref_field=ref, num_frames=17, steps=3)

        inv._run_diffusion(ctx)

        assert len(transformer.calls) == 3
        for h_shape, t_shape, _ctx_shape in transformer.calls:
            assert h_shape == (1, 36, 5, 8, 8)
            assert t_shape == (1,)  # concat path keeps the scalar timestep

    def test_a14b_i2v_video_field_frame_count_mismatch_raises(self, fake_model_root) -> None:
        ctx = _build_context(
            _ZeroTransformer(),
            variant=WanVariantType.I2V_A14B,
            model_root=fake_model_root,
            pos_cond=_make_conditioning(),
            neg_cond=None,
        )
        ctx.tensors.load.return_value = torch.zeros(1, 20, 2, 8, 8)
        ref = WanRefImageConditioningField(condition_tensor_name="condition", width=64, height=64, num_frames=5)
        inv = _make_video_invocation(ref_field=ref, num_frames=17, steps=3)

        with pytest.raises(ValueError, match="must match denoise\\s+num_frames"):
            inv._run_diffusion(ctx)

    def test_a14b_i2v_video_condition_tensor_frame_mismatch_raises(self, fake_model_root) -> None:
        """Field metadata matches but the saved tensor's T_lat doesn't — fail clearly."""
        ctx = _build_context(
            _ZeroTransformer(),
            variant=WanVariantType.I2V_A14B,
            model_root=fake_model_root,
            pos_cond=_make_conditioning(),
            neg_cond=None,
        )
        ctx.tensors.load.return_value = torch.zeros(1, 20, 2, 8, 8)
        ref = WanRefImageConditioningField(condition_tensor_name="condition", width=64, height=64, num_frames=17)
        inv = _make_video_invocation(ref_field=ref, num_frames=17, steps=3)

        with pytest.raises(ValueError, match="latent frames"):
            inv._run_diffusion(ctx)

    @pytest.mark.parametrize(
        ("variant", "shape", "field_num_frames", "error"),
        [
            (WanVariantType.I2V_A14B, (1, 20, 5, 8), 17, "5D"),
            (WanVariantType.I2V_A14B, (2, 20, 5, 8, 8), 17, "batch size 1"),
            (WanVariantType.I2V_A14B, (1, 19, 5, 8, 8), 17, "20 channels"),
            (WanVariantType.I2V_A14B, (1, 20, 5, 4, 8), 17, "8x8"),
            (WanVariantType.TI2V_5B, (1, 48, 1, 4), 1, "5D"),
            (WanVariantType.TI2V_5B, (2, 48, 1, 4, 4), 1, "batch size 1"),
            (WanVariantType.TI2V_5B, (1, 48, 1, 2, 4), 1, "4x4"),
        ],
        ids=[
            "a14b-rank",
            "a14b-batch",
            "a14b-channels",
            "a14b-spatial",
            "ti2v-rank",
            "ti2v-batch",
            "ti2v-spatial",
        ],
    )
    def test_ref_condition_tensor_must_match_video_denoise_contract(
        self,
        variant: WanVariantType,
        shape: tuple[int, ...],
        field_num_frames: int,
        error: str,
        fake_model_root: Path,
    ) -> None:
        transformer = _ZeroTransformer()
        ctx = _build_context(
            transformer,
            variant=variant,
            model_root=fake_model_root,
            pos_cond=_make_conditioning(),
            neg_cond=None,
        )
        ctx.tensors.load.return_value = torch.zeros(*shape)
        ref = WanRefImageConditioningField(
            condition_tensor_name="condition", width=64, height=64, num_frames=field_num_frames
        )
        inv = _make_video_invocation(ref_field=ref, num_frames=17, steps=3)

        with pytest.raises(ValueError, match=error):
            inv._run_diffusion(ctx)

        assert transformer.calls == []

    def test_ti2v_expand_timesteps_blend(self, fake_model_root) -> None:
        """TI2V-5B I2V: frame 0 is locked to the condition via the first-frame mask.

        Checks the three parts of the expand-timesteps mechanism:
        1. The model input's frame 0 equals the condition (blend), other frames don't.
        2. The per-token timestep tensor is 0 at frame-0 token positions and `t`
           elsewhere (shape [1, T_lat * H_lat/2 * W_lat/2] from the ::2 stride).
        3. After the loop, frame 0 is restored to the clean condition while later
           frames keep the initial noise (zero-velocity invariant).
        """
        transformer = _TimestepRecordingTransformer()
        ctx = _build_context(
            transformer,
            variant=WanVariantType.TI2V_5B,
            model_root=fake_model_root,
            pos_cond=_make_conditioning(),
            neg_cond=None,
        )
        # 64x64 at 16x spatial scale -> 4x4 latents; condition is a single latent
        # frame of 48 channels with a distinctive constant value.
        condition = torch.full((1, 48, 1, 4, 4), 0.7)
        ctx.tensors.load.return_value = condition
        ref = WanRefImageConditioningField(condition_tensor_name="condition", width=64, height=64, num_frames=1)
        inv = _make_video_invocation(ref_field=ref, num_frames=17, steps=3)
        asked = _record_working_memory(ctx)

        latents = inv._run_diffusion(ctx)

        t_lat, h_lat, w_lat = 5, 4, 4
        # Per-token timesteps keep a timestep projection per token through the forward: their own line.
        assert asked == [_reserved_for(WanVariantType.TI2V_5B, (1, 48, t_lat, h_lat, w_lat), token_timesteps=True)]
        assert asked != [_reserved_for(WanVariantType.TI2V_5B, (1, 48, t_lat, h_lat, w_lat))]
        tokens_per_frame = (h_lat // 2) * (w_lat // 2)
        assert len(transformer.calls) == 3
        for step_idx, (h_shape, t_shape, _ctx_shape) in enumerate(transformer.calls):
            assert h_shape == (1, 48, t_lat, h_lat, w_lat)
            assert t_shape == (1, t_lat * tokens_per_frame)
            full_ts = transformer.full_timesteps[step_idx]
            # Frame-0 tokens are gated to timestep 0; all others carry the step's t.
            assert torch.all(full_ts[0, :tokens_per_frame] == 0)
            assert torch.all(full_ts[0, tokens_per_frame:] != 0)
            # The blended input's frame 0 is exactly the condition.
            assert torch.allclose(transformer.frame0_inputs[step_idx], condition[:, :, 0], atol=1e-6)

        # Final restore: frame 0 == clean condition; frames 1+ == the initial noise.
        assert torch.allclose(latents[:, :, 0], condition[:, :, 0].to(latents.dtype), atol=1e-6)

        from invokeai.backend.wan.sampling_utils import make_noise

        expected_noise = make_noise(
            batch_size=1,
            latent_channels=48,
            height=64,
            width=64,
            spatial_scale_factor=16,
            device=torch.device("cpu"),
            dtype=torch.float32,
            seed=42,
            num_latent_frames=t_lat,
        )
        assert torch.allclose(latents[:, :, 1:], expected_noise[:, :, 1:], atol=1e-5)


@pytest.mark.parametrize("invocation_type", ["image", "video"])
def test_outgoing_expert_is_collectable_when_the_denoise_loop_loads_the_next(
    invocation_type: str, fake_model_root: Path
) -> None:
    """The loop's own `transformer` local would keep the high-noise expert alive through the low-noise
    load, so both experts would be resident during every swap."""
    ctx = _build_context(
        nn.Identity(),
        transformer_low=nn.Identity(),
        variant=WanVariantType.T2V_A14B,
        model_root=fake_model_root,
        pos_cond=_make_conditioning(),
        neg_cond=None,
    )
    high_ref: list[weakref.ref] = []
    outgoing_collected: list[bool] = []

    def load(model_id) -> MagicMock:
        if str(getattr(model_id, "submodel_type", None)) == "SubModelType.Transformer2":
            gc.collect()
            outgoing_collected.append(high_ref[0]() is None)
            expert = _ZeroTransformer(label="low")
        else:
            expert = _ZeroTransformer(label="high")
            high_ref.append(weakref.ref(expert))
        loaded = _make_loaded_model(expert)
        # A plain int, as on the real LoadedModel: a mock attribute would point back at `loaded`.
        loaded.weight_bytes = 0
        return loaded

    ctx.models.load.side_effect = load
    field = _wan_transformer_field(dual=True, boundary_ratio=0.5)
    if invocation_type == "image":
        inv = _make_invocation(
            field,
            WanConditioningField(conditioning_name="pos"),
            None,
            width=64,
            height=64,
            steps=6,
            guidance_scale=1.0,
        )
    else:
        inv = _make_video_invocation(transformer_field=field, num_frames=5, steps=6)

    inv._run_diffusion(ctx)

    assert outgoing_collected == [True]
