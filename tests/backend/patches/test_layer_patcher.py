import gc
import logging
import threading
import weakref
from contextlib import contextmanager
from typing import Callable, Iterable

import pytest
import torch

from invokeai.backend.model_manager.load.model_cache import memory_manager
from invokeai.backend.model_manager.load.model_cache.cached_model.cached_model_with_partial_load import (
    CachedModelWithPartialLoad,
)
from invokeai.backend.model_manager.load.model_cache.model_cache import MODEL_LOAD_LOCK, cuda_device_allocation_lock
from invokeai.backend.model_manager.load.model_cache.torch_module_autocast.torch_module_autocast import (
    apply_custom_layers_to_model,
)
from invokeai.backend.patches.layer_patcher import LayerPatcher
from invokeai.backend.patches.layers.base_layer_patch import BaseLayerPatch, patch_tensors
from invokeai.backend.patches.layers.dora_layer import DoRALayer, FactorizedDoRALayer
from invokeai.backend.patches.layers.flux_control_lora_layer import FluxControlLoRALayer
from invokeai.backend.patches.layers.full_layer import FullLayer
from invokeai.backend.patches.layers.loha_layer import LoHALayer
from invokeai.backend.patches.layers.lokr_layer import LoKRLayer
from invokeai.backend.patches.layers.lora_layer import LoRALayer
from invokeai.backend.patches.layers.merged_layer_patch import MergedLayerPatch, Range
from invokeai.backend.patches.layers.swapped_halves_layer_patch import SwappedHalvesLayerPatch
from invokeai.backend.patches.model_patch_raw import ModelPatchRaw

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA device")


class DummyModuleWithOneLayer(torch.nn.Module):
    def __init__(self, in_features: int, out_features: int, device: str, dtype: torch.dtype):
        super().__init__()
        self.linear_layer_1 = torch.nn.Linear(in_features, out_features, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear_layer_1(x)


class DummyModuleWithTwoLayers(torch.nn.Module):
    def __init__(self, in_features: int, out_features: int, device: str, dtype: torch.dtype):
        super().__init__()
        self.linear_layer_1 = torch.nn.Linear(in_features, out_features, device=device, dtype=dtype)
        self.linear_layer_2 = torch.nn.Linear(out_features, out_features, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear_layer_2(self.linear_layer_1(x))


class DummyModuleWithNestedLayer(torch.nn.Module):
    """A model with both a top-level layer (dotless key) and a nested submodule (dotted key)."""

    def __init__(self, in_features: int, out_features: int, device: str, dtype: torch.dtype):
        super().__init__()
        self.top_layer = torch.nn.Linear(in_features, in_features, device=device, dtype=dtype)
        self.block = DummyModuleWithOneLayer(in_features, out_features, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(self.top_layer(x))


def test_apply_smart_model_patches_retains_patch_cache_handle_for_context_lifetime():
    """A loaded-model handle must pin each patch's cache record until patch use is complete."""

    class CacheHandle:
        is_entered = False

        def __enter__(self):
            self.is_entered = True
            return self

        def __exit__(self, *args):
            self.is_entered = False
            return None

    handle_ref: weakref.ReferenceType[CacheHandle] | None = None

    def patch_specs():
        nonlocal handle_ref
        handle = CacheHandle()
        handle_ref = weakref.ref(handle)
        yield (ModelPatchRaw({}), 0.0, handle)
        assert handle.is_entered

    model = DummyModuleWithOneLayer(1, 1, device="cpu", dtype=torch.float32)
    with LayerPatcher.apply_smart_model_patches(model=model, patches=patch_specs(), prefix="", dtype=torch.float32):
        gc.collect()
        assert handle_ref is not None and handle_ref() is not None

    gc.collect()
    assert handle_ref is not None and handle_ref() is None


class _PinTracker:
    """A stand-in for the model_in_ram() context manager carried in a 3-tuple patch spec."""

    def __init__(self):
        self.enter_count = 0
        self.exit_count = 0

    def __enter__(self):
        self.enter_count += 1
        return self

    def __exit__(self, *args):
        self.exit_count += 1
        return None


def test_apply_smart_model_patches_exits_every_pin_on_normal_exit():
    """Each pin must be entered before patching and exited exactly once when the context closes.

    Regression guard for the `finally: cache_pins.close()` in apply_smart_model_patches: without it,
    every LoRA cache record stays locked forever and becomes permanently invisible to eviction while
    still charged to the shared RAM budget. The weakref-based retention test above cannot catch a
    dropped close() (the pins would be collected silently), so assert the __exit__ calls directly.
    """
    pins = [_PinTracker(), _PinTracker()]
    patches = [(ModelPatchRaw({}), 0.5, pins[0]), (ModelPatchRaw({}), 0.5, pins[1])]

    model = DummyModuleWithOneLayer(1, 1, device="cpu", dtype=torch.float32)
    with LayerPatcher.apply_smart_model_patches(model=model, patches=iter(patches), prefix="", dtype=torch.float32):
        assert all(pin.enter_count == 1 and pin.exit_count == 0 for pin in pins)

    assert all(pin.enter_count == 1 and pin.exit_count == 1 for pin in pins)


def test_apply_smart_model_patches_exits_every_pin_when_the_body_raises():
    pin = _PinTracker()

    model = DummyModuleWithOneLayer(1, 1, device="cpu", dtype=torch.float32)
    with pytest.raises(RuntimeError, match="boom"):
        with LayerPatcher.apply_smart_model_patches(
            model=model, patches=iter([(ModelPatchRaw({}), 0.5, pin)]), prefix="", dtype=torch.float32
        ):
            raise RuntimeError("boom")

    assert pin.enter_count == 1
    assert pin.exit_count == 1


def test_apply_smart_model_patches_exits_every_pin_when_restoration_raises(monkeypatch):
    """A failure while restoring patched weights must still release the cache pins."""
    from invokeai.backend.util.original_weights_storage import OriginalWeightsStorage

    pin = _PinTracker()

    def raising_get_changed_weights(self):
        raise RuntimeError("restore failed")

    monkeypatch.setattr(OriginalWeightsStorage, "get_changed_weights", raising_get_changed_weights)

    model = DummyModuleWithOneLayer(1, 1, device="cpu", dtype=torch.float32)
    with pytest.raises(RuntimeError, match="restore failed"):
        with LayerPatcher.apply_smart_model_patches(
            model=model, patches=iter([(ModelPatchRaw({}), 0.5, pin)]), prefix="", dtype=torch.float32
        ):
            pass

    assert pin.enter_count == 1
    assert pin.exit_count == 1


def test_apply_smart_model_patches_unwinds_entered_pins_when_a_later_load_raises():
    """A producer that fails while loading LoRA B must release LoRA A's already-entered pin."""
    pin_a = _PinTracker()

    def patch_specs():
        yield (ModelPatchRaw({}), 0.5, pin_a)
        raise RuntimeError("load of the second LoRA failed")

    model = DummyModuleWithOneLayer(1, 1, device="cpu", dtype=torch.float32)
    with pytest.raises(RuntimeError, match="load of the second LoRA failed"):
        with LayerPatcher.apply_smart_model_patches(model=model, patches=patch_specs(), prefix="", dtype=torch.float32):
            pass

    assert pin_a.enter_count == 1
    assert pin_a.exit_count == 1


@pytest.mark.parametrize("fail", [False, True], ids=["normal", "partial-application-error"])
def test_apply_smart_model_patches_undoes_direct_and_sidecar_patches_before_releasing_the_pin(fail, monkeypatch):
    unet = torch.nn.Sequential(torch.nn.Linear(4, 4, bias=False), torch.nn.Linear(4, 4, bias=False))
    # An FP8 layer needs a sidecar even when direct patching is forced.
    unet[0].weight.data = unet[0].weight.data.to(torch.float8_e4m3fn)
    apply_custom_layers_to_model(unet)
    original_weight = unet[1].weight.detach().clone()
    layers = {
        f"lora_unet_{i}": LoRALayer.from_state_dict_values(
            {"lora_up.weight": torch.ones(4, 1, dtype=torch.float16), "lora_down.weight": torch.ones(1, 4)}
        )
        for i in range(2)
    }
    patch = ModelPatchRaw(layers)
    sidecar = layers["lora_unet_0"]
    original_up = sidecar.up
    at_release = []

    @contextmanager
    def pin():
        try:
            yield patch
        finally:
            direct_change = not torch.equal(unet[1].weight, original_weight)
            at_release.append((unet[0].get_num_patches(), sidecar.up is original_up, direct_change))

    patched = LayerPatcher.apply_smart_model_patches(
        model=unet,
        prefix="lora_unet_",
        patches=[(patch, 0.5, pin())],
        dtype=torch.float32,
        force_direct_patching=True,
        admission_device=torch.device("cpu"),
    )

    if fail:

        def reject_second_layer(*args, **kwargs):
            assert unet[0].get_num_patches() == 1
            assert MODEL_LOAD_LOCK._readers and not MODEL_LOAD_LOCK._writer_active
            raise torch.OutOfMemoryError("second layer")

        monkeypatch.setattr(layers["lora_unet_1"], "get_parameters", reject_second_layer)
        with pytest.raises(torch.OutOfMemoryError, match="second layer"), patched:
            pytest.fail("the failed patch must not enter inference")
    else:
        with patched:
            assert not at_release
            assert unet[0].get_num_patches() == 1
            torch.testing.assert_close(unet[1].weight, original_weight + 0.5)
            assert not MODEL_LOAD_LOCK._readers and not MODEL_LOAD_LOCK._writer_active

    assert at_release == [(0, True, False)]
    torch.testing.assert_close(unet[1].weight, original_weight)


@torch.no_grad()
def test_apply_smart_model_patches_mixed_dotted_and_dotless_keys():
    """Regression test: a patch whose first layer key is a dotless top-level module (e.g. a Flux2 diffusers
    LoRA whose first converted layer is `context_embedder`) followed by dotted nested keys must not be
    misclassified as a flattened patch. Inspecting only the first key would set layer_keys_are_flattened=True
    and trip `assert "." not in layer_key` in _get_submodule on the subsequent dotted keys.
    """
    dtype = torch.float16
    in_features = 4
    out_features = 8
    lora_rank = 2
    model = DummyModuleWithNestedLayer(in_features, out_features, device="cpu", dtype=dtype)
    apply_custom_layers_to_model(model)

    # Insertion order matters: the dotless top-level key comes first, the dotted nested key second.
    lora_layers = {
        "top_layer": LoRALayer.from_state_dict_values(
            values={
                "lora_down.weight": torch.ones((lora_rank, in_features), device="cpu", dtype=dtype),
                "lora_up.weight": torch.ones((in_features, lora_rank), device="cpu", dtype=dtype),
            },
        ),
        "block.linear_layer_1": LoRALayer.from_state_dict_values(
            values={
                "lora_down.weight": torch.ones((lora_rank, in_features), device="cpu", dtype=dtype),
                "lora_up.weight": torch.ones((out_features, lora_rank), device="cpu", dtype=dtype),
            },
        ),
    }
    lora = ModelPatchRaw(lora_layers)
    assert next(iter(lora.layers.keys())) == "top_layer"  # the dotless key is first

    input = torch.randn(1, in_features, device="cpu", dtype=dtype)
    output_before_patch = model(input)

    # This previously raised AssertionError on the "block.linear_layer_1" key.
    with LayerPatcher.apply_smart_model_patches(
        model=model, patches=[(lora, 0.5)], prefix="", dtype=dtype, force_direct_patching=True
    ):
        output_during_patch = model(input)

    output_after_patch = model(input)

    # Both layers were actually patched (output changed), and unpatching restored the original output.
    assert not torch.allclose(output_before_patch, output_during_patch)
    assert torch.allclose(output_before_patch, output_after_patch)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA device")),
    ],
)
@pytest.mark.parametrize("num_loras", [1, 2])
@pytest.mark.parametrize(
    ["force_sidecar_patching", "force_direct_patching"], [(True, False), (False, True), (False, False)]
)
@torch.no_grad()
def test_apply_smart_model_patches(
    device: str, num_loras: int, force_sidecar_patching: bool, force_direct_patching: bool
):
    """Test the basic behavior of ModelPatcher.apply_smart_model_patches(...). Check that unpatching works correctly."""
    dtype = torch.float16
    linear_in_features = 4
    linear_out_features = 8
    lora_rank = 2
    model = DummyModuleWithOneLayer(linear_in_features, linear_out_features, device=device, dtype=dtype)
    apply_custom_layers_to_model(model)

    # Initialize num_loras LoRA models with weights of 0.5.
    lora_weight = 0.5
    lora_models: list[tuple[ModelPatchRaw, float]] = []
    for _ in range(num_loras):
        lora_layers = {
            "linear_layer_1": LoRALayer.from_state_dict_values(
                values={
                    "lora_down.weight": torch.ones((lora_rank, linear_in_features), device="cpu", dtype=torch.float16),
                    "lora_up.weight": torch.ones((linear_out_features, lora_rank), device="cpu", dtype=torch.float16),
                },
            )
        }
        lora = ModelPatchRaw(lora_layers)
        lora_models.append((lora, lora_weight))

    orig_linear_weight = model.linear_layer_1.weight.data.detach().clone()
    expected_patched_linear_weight = orig_linear_weight + (lora_rank * lora_weight * num_loras)

    # Run inference before patching the model.
    input = torch.randn(1, linear_in_features, device=device, dtype=dtype)
    output_before_patch = model(input)

    expect_sidecar_wrappers = device == "cpu"
    if force_sidecar_patching:
        expect_sidecar_wrappers = True
    elif force_direct_patching:
        expect_sidecar_wrappers = False

    # Patch the model and run inference during the patch.
    with LayerPatcher.apply_smart_model_patches(
        model=model,
        patches=lora_models,
        prefix="",
        dtype=dtype,
        force_direct_patching=force_direct_patching,
        force_sidecar_patching=force_sidecar_patching,
    ):
        if expect_sidecar_wrappers:
            # There should be sidecar patches in the model.
            assert model.linear_layer_1.get_num_patches() == num_loras
        else:
            # There should be no sidecar patches in the model.
            assert model.linear_layer_1.get_num_patches() == 0
            torch.testing.assert_close(model.linear_layer_1.weight.data, expected_patched_linear_weight)

            # After patching, the patched model should still be on its original device.
            assert model.linear_layer_1.weight.data.device.type == device

            # After patching, all LoRA layer weights should have been moved back to the cpu.
            for lora, _ in lora_models:
                assert lora.layers["linear_layer_1"].up.device.type == "cpu"
                assert lora.layers["linear_layer_1"].down.device.type == "cpu"

        output_during_patch = model(input)

    # Run inference after unpatching.
    output_after_patch = model(input)

    # Check that the output before patching is different from the output during patching.
    assert not torch.allclose(output_before_patch, output_during_patch)

    # Check that the output before patching is the same as the output after patching.
    assert torch.allclose(output_before_patch, output_after_patch)


@pytest.mark.parametrize(["num_loras"], [(1,), (2,)])
@torch.no_grad()
def test_apply_smart_lora_patches_to_partially_loaded_model(num_loras: int):
    """Test the behavior of ModelPatcher.apply_smart_lora_patches(...) when it is applied to a
    CachedModelWithPartialLoad that is partially loaded into VRAM.
    """

    if not torch.cuda.is_available():
        pytest.skip("requires CUDA device")

    # Initialize the model on the CPU.
    dtype = torch.float16
    linear_in_features = 4
    linear_out_features = 8
    lora_rank = 2
    model = DummyModuleWithTwoLayers(linear_in_features, linear_out_features, device="cpu", dtype=dtype)
    apply_custom_layers_to_model(model)
    cached_model = CachedModelWithPartialLoad(model=model, compute_device=torch.device("cuda"))
    model_total_bytes = cached_model.total_bytes()
    assert cached_model.cur_vram_bytes() == 0

    # Partially load the model into VRAM.
    target_vram_bytes = int(model_total_bytes * 0.6)
    _ = cached_model.partial_load_to_vram(target_vram_bytes)
    assert cached_model.model.linear_layer_1.weight.device.type == "cuda"
    assert cached_model.model.linear_layer_2.weight.device.type == "cpu"

    # Initialize num_loras LoRA models with weights of 0.5.
    lora_weight = 0.5
    lora_models: list[tuple[ModelPatchRaw, float]] = []
    for _ in range(num_loras):
        lora_layers = {
            "linear_layer_1": LoRALayer.from_state_dict_values(
                values={
                    "lora_down.weight": torch.ones((lora_rank, linear_in_features), device="cpu", dtype=torch.float16),
                    "lora_up.weight": torch.ones((linear_out_features, lora_rank), device="cpu", dtype=torch.float16),
                },
            ),
            "linear_layer_2": LoRALayer.from_state_dict_values(
                values={
                    "lora_down.weight": torch.ones((lora_rank, linear_out_features), device="cpu", dtype=torch.float16),
                    "lora_up.weight": torch.ones((linear_out_features, lora_rank), device="cpu", dtype=torch.float16),
                },
            ),
        }
        lora = ModelPatchRaw(lora_layers)
        lora_models.append((lora, lora_weight))

    # Run inference before patching the model.
    input = torch.randn(1, linear_in_features, device="cuda", dtype=dtype)
    output_before_patch = cached_model.model(input)

    # Patch the model and run inference during the patch.
    with LayerPatcher.apply_smart_model_patches(model=cached_model.model, patches=lora_models, prefix="", dtype=dtype):
        # Check that the second layer has sidecar patches, but the first layer does not.
        assert cached_model.model.linear_layer_1.get_num_patches() == 0
        assert cached_model.model.linear_layer_2.get_num_patches() == num_loras

        output_during_patch = cached_model.model(input)

    # Run inference after unpatching.
    output_after_patch = cached_model.model(input)

    # Check that the output before patching is different from the output during patching.
    assert not torch.allclose(output_before_patch, output_during_patch)

    # Check that the output before patching is the same as the output after patching.
    assert torch.allclose(output_before_patch, output_after_patch)


@torch.no_grad()
@pytest.mark.parametrize(["num_loras"], [(1,), (2,)])
def test_all_patching_methods_produce_same_output(num_loras: int):
    """Test that apply_lora_wrapper_patches(...) produces the same model outputs as apply_lora_patches(...)."""
    dtype = torch.float32
    linear_in_features = 4
    linear_out_features = 8
    lora_rank = 2
    model = DummyModuleWithOneLayer(linear_in_features, linear_out_features, device="cpu", dtype=dtype)
    apply_custom_layers_to_model(model)

    # Initialize num_loras LoRA models with weights of 0.5.
    lora_weight = 0.5
    lora_models: list[tuple[ModelPatchRaw, float]] = []
    for _ in range(num_loras):
        lora_layers = {
            "linear_layer_1": LoRALayer.from_state_dict_values(
                values={
                    "lora_down.weight": torch.ones((lora_rank, linear_in_features), device="cpu", dtype=torch.float16),
                    "lora_up.weight": torch.ones((linear_out_features, lora_rank), device="cpu", dtype=torch.float16),
                },
            )
        }
        lora = ModelPatchRaw(lora_layers)
        lora_models.append((lora, lora_weight))

    input = torch.randn(1, linear_in_features, device="cpu", dtype=dtype)

    with LayerPatcher.apply_smart_model_patches(
        model=model, patches=lora_models, prefix="", dtype=dtype, force_direct_patching=True
    ):
        output_force_direct = model(input)

    with LayerPatcher.apply_smart_model_patches(
        model=model, patches=lora_models, prefix="", dtype=dtype, force_sidecar_patching=True
    ):
        output_force_sidecar = model(input)

    with LayerPatcher.apply_smart_model_patches(model=model, patches=lora_models, prefix="", dtype=dtype):
        output_smart = model(input)

    # Note: We set atol=1e-5 because the test failed occasionally with the default atol=1e-8. Slight numerical
    # differences are tolerable and expected due to the difference between sidecar vs. patching.
    assert torch.allclose(output_force_direct, output_force_sidecar, atol=1e-5)
    assert torch.allclose(output_force_direct, output_smart, atol=1e-5)


@torch.no_grad()
@pytest.mark.parametrize("force_sidecar", [False, True], ids=["direct", "sidecar"])
def test_full_range_merged_patch_sums_weight_and_bias_once_at_the_patch_weight(force_sidecar: bool):
    """Sub-layers without a range each cover the whole module: their weight and bias residuals are summed, and the
    patch weight is applied once, not once per sub-layer."""
    in_features, out_features, rank = 4, 8, 2
    dtype = torch.float32
    model = DummyModuleWithOneLayer(in_features, out_features, device="cpu", dtype=dtype)
    apply_custom_layers_to_model(model)
    orig_weight = model.linear_layer_1.weight.detach().clone()
    orig_bias = model.linear_layer_1.bias.detach().clone()

    generator = torch.Generator().manual_seed(0)
    sub_layers = [
        LoRALayer(
            up=torch.randn(out_features, rank, generator=generator),
            mid=None,
            down=torch.randn(rank, in_features, generator=generator),
            alpha=alpha,
            bias=torch.randn(out_features, generator=generator),
        )
        for alpha in (1.0, 2.0)
    ]
    patch_weight = 0.5
    merged = MergedLayerPatch(sub_layers, [None, None])

    # Each sub-layer's scale is alpha / rank, for its weight residual and for its bias.
    scales = [layer._alpha / rank for layer in sub_layers]
    expected_weight = orig_weight + patch_weight * sum(
        scale * layer.up @ layer.down for scale, layer in zip(scales, sub_layers, strict=True)
    )
    expected_bias = orig_bias + patch_weight * sum(
        scale * layer.bias for scale, layer in zip(scales, sub_layers, strict=True)
    )
    input = torch.randn(3, in_features, generator=generator)

    with LayerPatcher.apply_smart_model_patches(
        model=model,
        patches=[(ModelPatchRaw({"linear_layer_1": merged}), patch_weight)],
        prefix="",
        dtype=dtype,
        force_sidecar_patching=force_sidecar,
        force_direct_patching=not force_sidecar,
    ):
        output = model(input)

    torch.testing.assert_close(
        output, torch.nn.functional.linear(input, expected_weight, expected_bias), rtol=1e-4, atol=1e-4
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA device")
@torch.no_grad()
def test_apply_smart_model_patches_change_device():
    """Test that if LoRA patching is applied on the CPU, and then the patched model is moved to the GPU, unpatching
    still behaves correctly.
    """
    linear_in_features = 4
    linear_out_features = 8
    lora_dim = 2
    # Initialize the model on the CPU.
    model = DummyModuleWithOneLayer(linear_in_features, linear_out_features, device="cpu", dtype=torch.float16)
    apply_custom_layers_to_model(model)

    lora_layers = {
        "linear_layer_1": LoRALayer.from_state_dict_values(
            values={
                "lora_down.weight": torch.ones((lora_dim, linear_in_features), device="cpu", dtype=torch.float16),
                "lora_up.weight": torch.ones((linear_out_features, lora_dim), device="cpu", dtype=torch.float16),
            },
        )
    }
    lora = ModelPatchRaw(lora_layers)

    orig_linear_weight = model.linear_layer_1.weight.data.detach().clone()

    with LayerPatcher.apply_smart_model_patches(
        model=model, patches=[(lora, 0.5)], prefix="", dtype=torch.float16, force_direct_patching=True
    ):
        # After patching, all LoRA layer weights should have been moved back to the cpu.
        assert lora_layers["linear_layer_1"].up.device.type == "cpu"
        assert lora_layers["linear_layer_1"].down.device.type == "cpu"

        # After patching, the patched model should still be on the CPU.
        assert model.linear_layer_1.weight.data.device.type == "cpu"

        # There should be no sidecar patches in the model.
        assert model.linear_layer_1.get_num_patches() == 0

        # Move the model to the GPU.
        assert model.to("cuda")

    # After unpatching, the original model weights should have been restored on the GPU.
    assert model.linear_layer_1.weight.data.device.type == "cuda"
    torch.testing.assert_close(model.linear_layer_1.weight.data, orig_linear_weight, check_device=False)


def test_apply_smart_model_patches_force_sidecar_and_direct_patching():
    """Test that ModelPatcher.apply_smart_model_patches(..., force_direct_patching=True, force_sidecar_patching=True)
    raises an error.
    """
    linear_in_features = 4
    linear_out_features = 8
    lora_rank = 2
    model = DummyModuleWithOneLayer(linear_in_features, linear_out_features, device="cpu", dtype=torch.float16)
    apply_custom_layers_to_model(model)

    lora_layers = {
        "linear_layer_1": LoRALayer.from_state_dict_values(
            values={
                "lora_down.weight": torch.ones((lora_rank, linear_in_features), device="cpu", dtype=torch.float16),
                "lora_up.weight": torch.ones((linear_out_features, lora_rank), device="cpu", dtype=torch.float16),
            },
        )
    }
    lora = ModelPatchRaw(lora_layers)
    with pytest.raises(ValueError, match="Cannot force both direct and sidecar patching."):
        with LayerPatcher.apply_smart_model_patches(
            model=model,
            patches=[(lora, 0.5)],
            prefix="",
            dtype=torch.float16,
            force_direct_patching=True,
            force_sidecar_patching=True,
        ):
            pass


@torch.no_grad()
def test_apply_smart_model_patches_fp8_weights_force_sidecar():
    """Regression test: a module whose weights are stored in float8 (e.g. from fp8_storage layerwise
    casting) must be sidecar-patched, even when direct patching is explicitly requested. Direct patching
    does an in-place add on the model weight, which has no CUDA add kernel for float8 and raises
    'ufunc_add_CUDA not implemented for Float8_e4m3fn'.
    """
    linear_in_features = 4
    linear_out_features = 8
    lora_rank = 2
    # Build the model, then cast its weights to fp8 to mimic fp8_storage layerwise casting.
    model = DummyModuleWithOneLayer(linear_in_features, linear_out_features, device="cpu", dtype=torch.bfloat16)
    model.linear_layer_1.weight.data = model.linear_layer_1.weight.data.to(torch.float8_e4m3fn)
    model.linear_layer_1.bias.data = model.linear_layer_1.bias.data.to(torch.float8_e4m3fn)
    apply_custom_layers_to_model(model)

    assert LayerPatcher._is_any_part_of_layer_fp8(model.linear_layer_1)

    lora_layers = {
        "linear_layer_1": LoRALayer.from_state_dict_values(
            values={
                "lora_down.weight": torch.ones((lora_rank, linear_in_features), device="cpu", dtype=torch.bfloat16),
                "lora_up.weight": torch.ones((linear_out_features, lora_rank), device="cpu", dtype=torch.bfloat16),
            },
        )
    }
    lora = ModelPatchRaw(lora_layers)

    # force_direct_patching=True would crash on fp8 weights if it were honored; the fp8 guard must
    # override it and route to sidecar patching instead.
    with LayerPatcher.apply_smart_model_patches(
        model=model,
        patches=[(lora, 0.5)],
        prefix="",
        dtype=torch.bfloat16,
        force_direct_patching=True,
    ):
        # A sidecar patch was added to the module rather than the weight being modified in place.
        assert model.linear_layer_1.get_num_patches() == 1

    # After exiting the context, the sidecar patch is cleared.
    assert model.linear_layer_1.get_num_patches() == 0


def test_shape_expanding_patch_excludes_concurrent_model_construction():
    """FLUX Control LoRA shape expansion registers a new nn.Parameter (setattr routes through
    nn.Module.register_parameter). Model construction on another thread monkey-patches
    register_parameter process-wide (accelerate's init_empty_weights) so that any registered
    parameter lands on the meta device. Patch application must therefore hold the
    MODEL_LOAD_LOCK read lock: it must WAIT for an in-flight construction, or the expanded
    parameter would be stranded on meta ("Cannot copy out of meta tensor")."""
    import threading

    from invokeai.backend.model_manager.load.model_cache.model_cache import MODEL_LOAD_LOCK
    from invokeai.backend.patches.layers.flux_control_lora_layer import FluxControlLoRALayer

    small_in_features = 4
    big_in_features = 8
    out_features = 16
    rank = 4

    model = DummyModuleWithOneLayer(small_in_features, out_features, "cpu", torch.float32)
    layer = FluxControlLoRALayer(
        up=torch.ones(out_features, rank),
        mid=None,
        down=torch.ones(rank, big_in_features),
        alpha=float(rank),
        bias=None,
    )
    patch = ModelPatchRaw({"linear_layer_1": layer})

    hijack_installed = threading.Event()
    release_construction = threading.Event()
    original_register_parameter = torch.nn.Module.register_parameter

    def hijacking_register_parameter(module: torch.nn.Module, name: str, param) -> None:
        # Emulate accelerate.init_empty_weights: while the construction patch is installed, ANY
        # registered parameter is rerouted to the meta device.
        if param is not None:
            param = torch.nn.Parameter(param.to("meta"), requires_grad=param.requires_grad)
        original_register_parameter(module, name, param)

    def construct_model() -> None:
        with MODEL_LOAD_LOCK.write_lock():
            torch.nn.Module.register_parameter = hijacking_register_parameter
            try:
                hijack_installed.set()
                release_construction.wait(timeout=30)
            finally:
                torch.nn.Module.register_parameter = original_register_parameter

    result: dict[str, object] = {}

    def apply_patch() -> None:
        with LayerPatcher.apply_smart_model_patches(
            model=model, patches=[(patch, 1.0)], prefix="", dtype=torch.float32, force_direct_patching=True
        ):
            result["device"] = model.linear_layer_1.weight.device.type
            result["shape"] = tuple(model.linear_layer_1.weight.shape)

    constructor = threading.Thread(target=construct_model)
    patcher = threading.Thread(target=apply_patch)
    try:
        constructor.start()
        assert hijack_installed.wait(timeout=10)
        patcher.start()
        # The patcher must block behind the construction's write lock (if it ran now, the hijack
        # would strand its expanded parameter on meta).
        patcher.join(timeout=0.5)
        assert patcher.is_alive(), "patch application must wait for an in-flight model construction"
    finally:
        release_construction.set()
        constructor.join(timeout=10)
        patcher.join(timeout=10)

    assert not patcher.is_alive()
    assert result["device"] == "cpu"
    assert result["shape"] == (out_features, big_in_features)


def test_lazy_patch_iterator_that_constructs_a_model_does_not_deadlock():
    """Regression test for a self-deadlock on cold-cache LoRA patching.

    Callers pass ``patches`` as a lazy generator that constructs each LoRA on demand
    (e.g. flux_text_encoder._t5_lora_iterator -> context.models.load()); a cold-cache
    construction takes MODEL_LOAD_LOCK.write_lock(). MODEL_LOAD_LOCK is a non-reentrant,
    write-preferring readers-writer lock, so consuming such a generator *while the patcher
    holds the read lock* would deadlock (the write acquire waits for readers==0, but the
    consuming thread is that reader). apply_smart_model_patches must therefore materialize
    the iterable before taking the read lock. This test simulates a LoRA load by acquiring
    (and releasing) the write lock during iteration; it must complete, not hang.
    """
    import threading

    from invokeai.backend.model_manager.load.model_cache.model_cache import MODEL_LOAD_LOCK

    in_features = 4
    out_features = 16
    rank = 4

    model = DummyModuleWithOneLayer(in_features, out_features, "cpu", torch.float32)
    layer = LoRALayer(
        up=torch.ones(out_features, rank),
        mid=None,
        down=torch.ones(rank, in_features),
        alpha=float(rank),
        bias=None,
    )
    patch = ModelPatchRaw({"linear_layer_1": layer})

    def lazy_patch_iterator():
        # Emulate a cold-cache model construction (context.models.load) that grabs the write lock
        # before the patch tuple is available.
        with MODEL_LOAD_LOCK.write_lock():
            pass
        yield (patch, 1.0)

    result: dict[str, object] = {}

    def apply_patch() -> None:
        with LayerPatcher.apply_smart_model_patches(
            model=model,
            patches=lazy_patch_iterator(),
            prefix="",
            dtype=torch.float32,
            force_direct_patching=True,
        ):
            result["done"] = True

    patcher = threading.Thread(target=apply_patch)
    patcher.start()
    patcher.join(timeout=10)
    assert not patcher.is_alive(), "patching a lazily-constructed LoRA must not deadlock on MODEL_LOAD_LOCK"
    assert result.get("done") is True


def test_sidecar_transfer_holds_integrated_admission_after_the_model_read_lock(monkeypatch):
    """A concurrent integrated-CUDA allocation must wait while a sidecar enters the execution device."""

    class BlockingLoRA(LoRALayer):
        def __init__(self, transfer_started: threading.Event, release_transfer: threading.Event):
            super().__init__(
                up=torch.ones(4, 2),
                mid=None,
                down=torch.ones(2, 4),
                alpha=None,
                bias=None,
            )
            self._transfer_started = transfer_started
            self._release_transfer = release_transfer
            self._transfer_calls = 0

        def to(self, device=None, dtype=None):
            if self._transfer_calls == 0:
                self._transfer_started.set()
                assert self._release_transfer.wait(timeout=5), "sidecar transfer was not released"
            self._transfer_calls += 1
            return super().to(device=device, dtype=dtype)

    model = DummyModuleWithOneLayer(4, 4, device="cpu", dtype=torch.float32)
    apply_custom_layers_to_model(model)
    transfer_started = threading.Event()
    release_transfer = threading.Event()
    admission_acquired = threading.Event()
    patch = ModelPatchRaw({"linear_layer_1": BlockingLoRA(transfer_started, release_transfer)})
    errors: list[BaseException] = []

    def apply_patch() -> None:
        try:
            with LayerPatcher.apply_smart_model_patches(
                model=model,
                patches=[(patch, 1.0)],
                prefix="",
                dtype=torch.float32,
                force_sidecar_patching=True,
                admission_device=torch.device("cuda:0"),
            ):
                pass
        except BaseException as error:
            errors.append(error)

    def allocate() -> None:
        with cuda_device_allocation_lock(torch.device("cuda:0")):
            admission_acquired.set()

    monkeypatch.setattr(memory_manager, "device_is_integrated_cuda", lambda _device: True)
    patcher = threading.Thread(target=apply_patch)
    allocator = threading.Thread(target=allocate)
    try:
        patcher.start()
        assert transfer_started.wait(timeout=5), "sidecar transfer did not start"
        allocator.start()
        assert not admission_acquired.wait(timeout=0.5), "allocation raced the sidecar transfer"
        release_transfer.set()
        patcher.join(timeout=5)
        allocator.join(timeout=5)
    finally:
        release_transfer.set()
        patcher.join(timeout=5)
        if allocator.ident is not None:
            allocator.join(timeout=5)

    assert not patcher.is_alive() and not allocator.is_alive()
    assert not errors
    assert admission_acquired.is_set()


def test_exclusive_sidecar_transfer_blocks_a_concurrent_model_move():
    """A discrete-CUDA cache move must wait while a BnB sidecar allocates on the device."""

    class BlockingLoRA(LoRALayer):
        def __init__(self, transfer_started: threading.Event, release_transfer: threading.Event):
            super().__init__(
                up=torch.ones(4, 2),
                mid=None,
                down=torch.ones(2, 4),
                alpha=None,
                bias=None,
            )
            self._transfer_started = transfer_started
            self._release_transfer = release_transfer
            self._transfer_calls = 0

        def to(self, device=None, dtype=None):
            if self._transfer_calls == 0:
                self._transfer_started.set()
                assert self._release_transfer.wait(timeout=5), "sidecar transfer was not released"
            self._transfer_calls += 1
            return super().to(device=device, dtype=dtype)

    model = DummyModuleWithOneLayer(4, 4, device="cpu", dtype=torch.float32)
    apply_custom_layers_to_model(model)
    transfer_started = threading.Event()
    release_transfer = threading.Event()
    move_acquired = threading.Event()
    patch = ModelPatchRaw({"linear_layer_1": BlockingLoRA(transfer_started, release_transfer)})
    errors: list[BaseException] = []

    def apply_patch() -> None:
        try:
            with LayerPatcher.apply_smart_model_patches(
                model=model,
                patches=[(patch, 1.0)],
                prefix="",
                dtype=torch.float32,
                force_sidecar_patching=True,
                exclusive_model_load_lock=True,
            ):
                pass
        except BaseException as error:
            errors.append(error)

    def move_cached_model() -> None:
        with MODEL_LOAD_LOCK.read_lock():
            move_acquired.set()

    patcher = threading.Thread(target=apply_patch)
    mover = threading.Thread(target=move_cached_model)
    try:
        patcher.start()
        assert transfer_started.wait(timeout=5), "sidecar transfer did not start"
        mover.start()
        assert not move_acquired.wait(timeout=0.5), "cache move raced the sidecar transfer"
        release_transfer.set()
        patcher.join(timeout=5)
        mover.join(timeout=5)
    finally:
        release_transfer.set()
        patcher.join(timeout=5)
        if mover.ident is not None:
            mover.join(timeout=5)

    assert not patcher.is_alive() and not mover.is_alive()
    assert not errors
    assert move_acquired.is_set()


def test_sidecar_restoration_holds_model_and_device_allocation_locks(monkeypatch):
    """A gated sidecar restoration holds the model-load lock and the integrated-CUDA device
    allocation lock until every sidecar tensor is back on its cache device: a cache move sharing
    the read lock and an out-of-cache allocation must both wait for it. Which devices the restore
    gate applies to at all is proven by `test_restoration_waits_on_model_construction_only_on_integrated_cuda`;
    this test pins what a gated restore holds, with the caller asking for the exclusive model lock.
    Both classifiers are pinned so the running machine's hardware cannot flip the admission lock
    underneath the test."""

    model = DummyModuleWithOneLayer(4, 4, device="cpu", dtype=torch.float32)
    apply_custom_layers_to_model(model)
    restore_started = threading.Event()
    release_restore = threading.Event()
    move_acquired = threading.Event()
    admission_acquired = threading.Event()
    pin = _PinTracker()
    patch = ModelPatchRaw(
        {"linear_layer_1": LoRALayer(up=torch.ones(4, 2), mid=None, down=torch.ones(2, 4), alpha=None, bias=None)}
    )
    errors: list[BaseException] = []

    # Restoration rebinds each sidecar's tensors (`restore_tensors`); instrument that seam. Under
    # force_sidecar_patching the direct-patch function never runs, so the wrapper fires only at the
    # outer restoration; the emptiness guard keeps it pinned there if that changes.
    real_restore = LayerPatcher.restore_tensors

    def blocking_restore(placements: dict) -> None:
        if placements:
            restore_started.set()
            assert release_restore.wait(timeout=5), "sidecar restoration was not released"
        real_restore(placements)

    monkeypatch.setattr(LayerPatcher, "restore_tensors", staticmethod(blocking_restore))

    def apply_patch() -> None:
        try:
            with LayerPatcher.apply_smart_model_patches(
                model=model,
                patches=[(patch, 1.0, pin)],
                prefix="",
                dtype=torch.float32,
                force_sidecar_patching=True,
                admission_device=torch.device("cuda:0"),
                exclusive_model_load_lock=True,
            ):
                pass
        except BaseException as error:
            errors.append(error)

    # Each waiter takes one lock only, so each proves its own: a cache move that also took the
    # allocation lock would be held up by that one even if the restore dropped the model lock.
    def move_cached_model() -> None:
        with MODEL_LOAD_LOCK.read_lock():
            move_acquired.set()

    def allocate() -> None:
        with cuda_device_allocation_lock(torch.device("cuda:0")):
            admission_acquired.set()

    # The restore gate reads layer_patcher's own import and the allocation lock reads the cache
    # module's: pin both to the integrated configuration this test exercises.
    monkeypatch.setattr(memory_manager, "device_is_integrated_cuda", lambda _device: True)
    patcher = threading.Thread(target=apply_patch)
    mover = threading.Thread(target=move_cached_model)
    allocator = threading.Thread(target=allocate)
    try:
        patcher.start()
        assert restore_started.wait(timeout=5), "sidecar restoration did not start"
        mover.start()
        allocator.start()
        assert not move_acquired.wait(timeout=0.5), "cache move raced sidecar restoration"
        assert not admission_acquired.wait(timeout=0.5), "integrated allocation raced sidecar restoration"
        release_restore.set()
        patcher.join(timeout=5)
        mover.join(timeout=5)
        allocator.join(timeout=5)
    finally:
        release_restore.set()
        patcher.join(timeout=5)
        if mover.ident is not None:
            mover.join(timeout=5)
        if allocator.ident is not None:
            allocator.join(timeout=5)

    assert not patcher.is_alive() and not mover.is_alive() and not allocator.is_alive()
    assert not errors
    assert move_acquired.is_set() and admission_acquired.is_set()
    assert pin.enter_count == pin.exit_count == 1


def test_sidecar_restoration_error_releases_locks_and_cache_pin(monkeypatch):
    model = DummyModuleWithOneLayer(4, 4, device="cpu", dtype=torch.float32)
    apply_custom_layers_to_model(model)
    pin = _PinTracker()
    patch = ModelPatchRaw(
        {"linear_layer_1": LoRALayer(up=torch.ones(4, 2), mid=None, down=torch.ones(2, 4), alpha=None, bias=None)}
    )
    monkeypatch.setattr(memory_manager, "device_is_integrated_cuda", lambda _device: True)

    real_restore = LayerPatcher.restore_tensors

    def failing_restore(placements: dict) -> None:
        if placements:
            real_restore(placements)
            raise RuntimeError("restore failed")
        real_restore(placements)

    monkeypatch.setattr(LayerPatcher, "restore_tensors", staticmethod(failing_restore))

    with pytest.raises(RuntimeError, match="restore failed"):
        with LayerPatcher.apply_smart_model_patches(
            model=model,
            patches=[(patch, 1.0, pin)],
            prefix="",
            dtype=torch.float32,
            force_sidecar_patching=True,
            admission_device=torch.device("cuda:0"),
            exclusive_model_load_lock=True,
        ):
            pass

    assert pin.enter_count == pin.exit_count == 1
    locks_acquired = threading.Event()

    def acquire_locks() -> None:
        with MODEL_LOAD_LOCK.read_lock(), cuda_device_allocation_lock(torch.device("cuda:0")):
            locks_acquired.set()

    lock_checker = threading.Thread(target=acquire_locks, daemon=True)
    lock_checker.start()
    lock_checker.join(timeout=5)
    assert not lock_checker.is_alive()
    assert locks_acquired.is_set()


@pytest.mark.parametrize("integrated_cuda", [False, True], ids=["dedicated", "integrated"])
def test_restoration_waits_on_model_construction_only_on_integrated_cuda(monkeypatch, integrated_cuda: bool):
    """An in-flight model construction (write lock) must not delay unpatching on a dedicated device —
    restoring the main weights there takes no global lock. Only integrated CUDA's shared pool keeps restore gated."""

    model = DummyModuleWithOneLayer(4, 4, device="cpu", dtype=torch.float32)
    apply_custom_layers_to_model(model)
    patch = ModelPatchRaw({"linear_layer_1": _lora_layer(4, 4)})
    patching_done = threading.Event()
    exit_body = threading.Event()
    write_held = threading.Event()
    release_write = threading.Event()
    errors: list[BaseException] = []

    def apply_patch() -> None:
        try:
            with LayerPatcher.apply_smart_model_patches(
                model=model,
                patches=[(patch, 1.0)],
                prefix="",
                dtype=torch.float32,
                admission_device=torch.device("cuda:0"),
            ):
                patching_done.set()
                assert exit_body.wait(timeout=5), "patch context did not close"
        except BaseException as error:
            errors.append(error)

    def construct_model() -> None:
        with MODEL_LOAD_LOCK.write_lock():
            write_held.set()
            assert release_write.wait(timeout=5), "construction was not released"

    monkeypatch.setattr(memory_manager, "device_is_integrated_cuda", lambda _device: integrated_cuda)
    patcher = threading.Thread(target=apply_patch)
    constructor = threading.Thread(target=construct_model)
    try:
        patcher.start()
        assert patching_done.wait(timeout=5), "patching did not complete"
        constructor.start()
        assert write_held.wait(timeout=5), "construction did not take the write lock"
        exit_body.set()
        patcher.join(timeout=0.5)
        if integrated_cuda:
            assert patcher.is_alive(), "integrated-CUDA restoration skipped the model-load lock"
        else:
            assert not patcher.is_alive(), "restoration waited behind construction on a dedicated device"
        release_write.set()
        patcher.join(timeout=5)
        constructor.join(timeout=5)
    finally:
        exit_body.set()
        release_write.set()
        patcher.join(timeout=5)
        if constructor.ident is not None:
            constructor.join(timeout=5)

    assert not patcher.is_alive() and not constructor.is_alive()
    assert not errors


def _lora_layer(in_features: int, out_features: int, rank: int = 4, dtype: torch.dtype = torch.float16) -> LoRALayer:
    # fp16 factors by default, under a bf16 compute dtype: the sidecar path then casts them even on CPU, so a
    # placement that is not put back is visible without a GPU.
    return LoRALayer(
        up=torch.ones(out_features, rank, dtype=dtype),
        mid=None,
        down=torch.ones(rank, in_features, dtype=dtype),
        alpha=None,
        bias=None,
    )


def _merged_layer(in_features: int, out_features: int) -> MergedLayerPatch:
    half = out_features // 2
    return MergedLayerPatch(
        lora_layers=[_lora_layer(in_features, half), _lora_layer(in_features, out_features - half)],
        ranges=[Range(0, half), Range(half, out_features)],
    )


def _mixed_dtype_merged_layer(in_features: int, out_features: int) -> MergedLayerPatch:
    # Q/K/V factors converted separately need not share a dtype. Under the bf16 compute dtype only the
    # fp16 half is cast by the sidecar path, so restoring both to one dtype changes the other.
    half = out_features // 2
    return MergedLayerPatch(
        lora_layers=[
            _lora_layer(in_features, half),
            _lora_layer(in_features, out_features - half, dtype=torch.bfloat16),
        ],
        ranges=[Range(0, half), Range(half, out_features)],
    )


def _swapped_halves_layer(in_features: int, out_features: int) -> SwappedHalvesLayerPatch:
    return SwappedHalvesLayerPatch(_lora_layer(in_features, out_features))


def _factorized_dora_layer(in_features: int, out_features: int) -> FactorizedDoRALayer:
    # The magnitude is a tensor of the wrapper itself, beside the LoKr sub-patch.
    lokr = LoKRLayer(
        w1=torch.ones(2, 2, dtype=torch.float16),
        w1_a=None,
        w1_b=None,
        w2=torch.ones(out_features // 2, in_features // 2, dtype=torch.float16),
        w2_a=None,
        w2_b=None,
        t2=None,
        alpha=None,
        bias=None,
    )
    return FactorizedDoRALayer(
        lokr, dora_scale=torch.ones(out_features, 1, dtype=torch.float16), magnitude_is_out_dim=True
    )


def _tensors(patch: ModelPatchRaw) -> list[torch.Tensor]:
    """Every tensor of every layer and sub-layer, in order."""
    return [tensor for layer in patch.layers.values() for _, _, tensor in patch_tensors(layer)]


def _placements(patch: ModelPatchRaw) -> list[tuple[torch.device, torch.dtype]]:
    """The (device, dtype) of each tensor, in order, so each sub-layer is checked on its own."""
    return [(tensor.device, tensor.dtype) for tensor in _tensors(patch)]


@pytest.mark.parametrize(
    "make_layer",
    [_lora_layer, _merged_layer, _mixed_dtype_merged_layer, _swapped_halves_layer, _factorized_dora_layer],
    ids=["lora", "merged", "mixed_dtype_merged", "swapped_halves", "factorized_dora"],
)
@pytest.mark.parametrize("force_sidecar", [False, True], ids=["direct", "sidecar"])
@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU"))],
)
def test_patching_leaves_the_cached_patch_where_it_found_it(
    make_layer: Callable[[int, int], BaseLayerPatch], force_sidecar: bool, device: str
) -> None:
    """A patch is the model cache's own object, not a copy, and `BaseLayerPatch.to()` rebinds its
    tensors in place. So anything patching does to a patch's device or dtype outlives the patched
    scope, inside a record the cache is still accounting for.

    Both paths used to leave a mark. Direct patching promoted the patch to float32 for the maths and
    returned only its device, permanently doubling the record while the cache went on billing the
    size it measured at `put()`. Sidecar patching moved it onto the compute device and returned
    nothing: `clear_patches()` drops the module's reference, so the tensors stayed on the GPU inside
    a RAM-pinned record -- `cur_vram_bytes()` reports zero for it and `full_unload_from_vram()`
    early-returns, so the cache could not reclaim what it could not see. At a few tens of MB that was
    invisible; at LTX-2's 8.9 GB step-distillation LoRA it is a first-order VRAM consumer.

    A wrapper's tensors can sit in sub-patches (`MergedLayerPatch`, `SwappedHalvesLayerPatch`) or beside
    them (a weight-decomposed LoKr's magnitude), so every node of the tree is restored, to the identical
    tensor objects it held.
    """
    model = DummyModuleWithOneLayer(in_features=8, out_features=16, device=device, dtype=torch.bfloat16)
    apply_custom_layers_to_model(model)
    patch = ModelPatchRaw(layers={"linear_layer_1": make_layer(8, 16)})
    before = _placements(patch)
    before_tensors = _tensors(patch)
    before_bytes = patch.calc_size()

    with LayerPatcher.apply_smart_model_patches(
        model=model,
        patches=[(patch, 1.0)],
        prefix="",
        dtype=torch.bfloat16,
        force_direct_patching=not force_sidecar,
        force_sidecar_patching=force_sidecar,
    ):
        # The sidecar path has to keep every sub-layer on the compute device and dtype while the forward needs
        # it. On CPU the cast is the only move, so this also keeps the restore check below from passing vacuously.
        if force_sidecar:
            assert {placement_device.type for placement_device, _ in _placements(patch)} == {device}
            # The magnitude of a weight-decomposed LoKr stays float32, like the norm it is divided by.
            magnitudes = {
                id(layer.dora_scale) for layer in patch.layers.values() if isinstance(layer, FactorizedDoRALayer)
            }
            assert {tensor.dtype for tensor in _tensors(patch) if id(tensor) not in magnitudes} == {torch.bfloat16}
            assert all(tensor.dtype == torch.float32 for tensor in _tensors(patch) if id(tensor) in magnitudes)

    assert _placements(patch) == before
    assert all(now is original for now, original in zip(_tensors(patch), before_tensors, strict=True))
    assert patch.calc_size() == before_bytes


@pytest.mark.parametrize(
    "input_device",
    ["meta", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU"))],
)
@pytest.mark.parametrize(
    "make_layer", [_lora_layer, _merged_layer, _swapped_halves_layer], ids=["lora", "merged", "swapped_halves"]
)
@torch.no_grad()
def test_sidecar_forward_leaves_the_cached_patch_in_place_during_the_scope(
    make_layer: Callable[[int, int], BaseLayerPatch], input_device: str
) -> None:
    """The sidecar forward moves a copy of each patch to the input's device. For wrapper patches the copy used
    to share its sub-patches with the cached patch, so the first forward moved those off the device the model
    cache accounts them on, until the scope ended."""
    model = DummyModuleWithOneLayer(in_features=8, out_features=16, device="cpu", dtype=torch.bfloat16)
    apply_custom_layers_to_model(model)
    model.linear_layer_1.set_device_autocasting_enabled(True)
    patch = ModelPatchRaw(layers={"linear_layer_1": make_layer(8, 16)})

    with LayerPatcher.apply_smart_model_patches(
        model=model, patches=[(patch, 1.0)], prefix="", dtype=torch.bfloat16, force_sidecar_patching=True
    ):
        # Whatever placement patching itself chose for the scope; only the forward must not change it.
        during_scope = _placements(patch)
        model(torch.ones(1, 8, device=input_device, dtype=torch.bfloat16))
        assert _placements(patch) == during_scope
        assert all(placement_device.type == "cpu" for placement_device, _ in _placements(patch))


@pytest.mark.parametrize("make_layer", [_lora_layer, _swapped_halves_layer], ids=["lora", "swapped_halves"])
@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU"))],
)
def test_direct_patching_that_fails_still_returns_the_cached_patch(
    make_layer: Callable[[int, int], BaseLayerPatch], device: str
) -> None:
    """Direct-patched patches are not in the sidecar restore list, so the direct path has to put the
    patch back itself on every way out. A LoRA whose factors do not multiply raises from `get_parameters`
    after the patch has already been moved and promoted to float32."""
    model = DummyModuleWithOneLayer(in_features=8, out_features=16, device=device, dtype=torch.bfloat16)
    apply_custom_layers_to_model(model)
    patch = ModelPatchRaw(layers={"linear_layer_1": make_layer(8, 16)})
    [(leaf, _)] = LayerPatcher.tensor_placements(patch.layers["linear_layer_1"])
    leaf.down = leaf.down[:3]  # rank 3 against the up factor's 4
    before = _placements(patch)
    up, down = leaf.up, leaf.down

    with pytest.raises(RuntimeError, match="shapes cannot be multiplied"):
        with LayerPatcher.apply_smart_model_patches(
            model=model, patches=[(patch, 1.0)], prefix="", dtype=torch.bfloat16, force_direct_patching=True
        ):
            pass

    assert _placements(patch) == before
    assert leaf.up is up and leaf.down is down


def _dora_layer(in_features: int, out_features: int) -> DoRALayer:
    return DoRALayer(
        up=torch.ones(out_features, 4),
        down=torch.ones(4, in_features),
        dora_scale=torch.ones(out_features, 1),
        alpha=None,
        bias=None,
        magnitude_is_out_dim=True,
    )


def _full_layer(in_features: int, out_features: int) -> FullLayer:
    return FullLayer(torch.ones(out_features, in_features), bias=None)


@pytest.mark.parametrize(
    "make_layer",
    [_lora_layer, _merged_layer, _swapped_halves_layer, _factorized_dora_layer, _dora_layer, _full_layer],
    ids=["lora", "merged", "swapped_halves", "factorized_dora", "dora", "full"],
)
@pytest.mark.parametrize("force_sidecar", [False, True], ids=["direct", "sidecar"])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=requires_cuda)])
@torch.no_grad()
def test_a_layer_made_for_another_weight_shape_is_skipped_with_a_warning(
    make_layer: Callable[[int, int], BaseLayerPatch],
    force_sidecar: bool,
    device: str,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FLUX.1 Fill has a wider `img_in` than FLUX.1 dev, and dev LoRAs that carry `img_in` are used on it. That layer
    cannot apply; the others must, exactly as if the LoRA never had it."""
    logger = logging.getLogger("test_layer_patcher")
    monkeypatch.setattr("invokeai.backend.patches.layer_patcher.InvokeAILogger.get_logger", lambda _: logger)
    # As in Fill: the first layer takes 6x the inputs the patch was made for, the second is the same.
    model = DummyModuleWithTwoLayers(in_features=48, out_features=16, device=device, dtype=torch.float32)
    apply_custom_layers_to_model(model)
    unfit, fitting = make_layer(8, 16), make_layer(16, 16)
    x = torch.randn(2, 48, device=device)
    unpatched = model(x)

    def run(layers: dict[str, BaseLayerPatch]) -> torch.Tensor:
        with LayerPatcher.apply_smart_model_patches(
            model=model,
            patches=[(ModelPatchRaw(layers), 0.5)],
            prefix="",
            dtype=torch.float32,
            force_direct_patching=not force_sidecar,
            force_sidecar_patching=force_sidecar,
        ):
            return model(x)

    expected = run({"linear_layer_2": fitting})
    assert not torch.allclose(expected, unpatched)
    assert not caplog.records

    with caplog.at_level(logging.WARNING):
        patched = run({"linear_layer_1": unfit, "linear_layer_2": fitting})

    assert torch.equal(patched, expected)
    assert torch.equal(model(x), unpatched)
    [warning] = [record.getMessage() for record in caplog.records]
    assert "'linear_layer_1'" in warning and "(16, 48)" in warning


@torch.no_grad()
def test_an_nf4_weight_is_judged_by_its_unpacked_shape() -> None:
    """bitsandbytes stores an NF4 weight as a column of packed bytes. Judged by that, every LoRA would be skipped."""
    pytest.importorskip("bitsandbytes")
    from invokeai.backend.quantization.bnb_nf4 import InvokeLinearNF4

    model = torch.nn.Module()
    model.proj = InvokeLinearNF4(64, 64, bias=False, compute_dtype=torch.float32)
    model.proj.load_state_dict({"weight": torch.randn(64, 64)})
    model.to("cpu")  # quantizes
    apply_custom_layers_to_model(model)
    assert model.proj.weight.shape != (64, 64)

    for in_features, applied in ((64, 1), (128, 0)):
        with LayerPatcher.apply_smart_model_patches(
            model=model,
            patches=[(ModelPatchRaw({"proj": _lora_layer(in_features, 64)}), 1.0)],
            prefix="",
            dtype=torch.float32,
            force_sidecar_patching=True,
        ):
            assert model.proj.get_num_patches() == applied


def _with_mismatched_ranks(layer: LoRALayer) -> LoRALayer:
    return LoRALayer(up=layer.up, mid=None, down=layer.down[:3], alpha=None, bias=None)


def _loha_with_mismatched_halves() -> LoHALayer:
    # The first half is short of rows, the second has the weight's size.
    return LoHALayer(
        w1_a=torch.ones(12, 4),
        w1_b=torch.ones(4, 8),
        w2_a=torch.ones(16, 4),
        w2_b=torch.ones(4, 8),
        t1=None,
        t2=None,
        alpha=None,
        bias=None,
    )


def _with_short_magnitude(layer: DoRALayer) -> DoRALayer:
    layer.dora_scale = layer.dora_scale[:-1]
    return layer


def _with_short_bias(layer: LoRALayer) -> LoRALayer:
    layer.bias = torch.ones(layer.up.shape[0] - 1)
    return layer


@pytest.mark.parametrize(
    "broken",
    [
        lambda: _with_mismatched_ranks(_lora_layer(8, 16, dtype=torch.float32)),
        lambda: _with_short_magnitude(_dora_layer(8, 16)),
        lambda: _with_short_bias(_lora_layer(8, 16, dtype=torch.float32)),
        _loha_with_mismatched_halves,
    ],
    ids=["ranks", "dora_magnitude", "bias", "loha_halves"],
)
@pytest.mark.parametrize("force_sidecar", [False, True], ids=["direct", "sidecar"])
@torch.no_grad()
def test_a_broken_layer_of_the_right_size_still_raises(
    broken: Callable[[], BaseLayerPatch], force_sidecar: bool
) -> None:
    """Only a layer made for another weight size is skipped. One whose parts contradict each other is a defect in the
    file or its conversion, and skipping it would hide that."""
    model = DummyModuleWithOneLayer(in_features=8, out_features=16, device="cpu", dtype=torch.float32)
    apply_custom_layers_to_model(model)
    original = {name: tensor.clone() for name, tensor in model.state_dict().items()}

    with pytest.raises(RuntimeError):
        with LayerPatcher.apply_smart_model_patches(
            model=model,
            patches=[(ModelPatchRaw({"linear_layer_1": broken()}), 1.0)],
            prefix="",
            dtype=torch.float32,
            force_direct_patching=not force_sidecar,
            force_sidecar_patching=force_sidecar,
        ):
            model(torch.ones(1, 8))

    assert model.linear_layer_1.get_num_patches() == 0
    assert all(torch.equal(tensor, original[name]) for name, tensor in model.state_dict().items())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")
def test_every_layer_of_a_multi_layer_patch_is_returned() -> None:
    """A real LoRA is many layers -- the LTX-2 accelerator is 1660 of them -- and each is moved
    onto the device separately. Restoring only the ones that happen to be reached first would
    strand the remainder, which is the same leak in a form that a single-layer test cannot see."""
    model = DummyModuleWithTwoLayers(in_features=8, out_features=8, device="cuda", dtype=torch.bfloat16)
    apply_custom_layers_to_model(model)
    patch = ModelPatchRaw(
        layers={
            name: LoRALayer(
                up=torch.ones(8, 4, dtype=torch.bfloat16),
                mid=None,
                down=torch.ones(4, 8, dtype=torch.bfloat16),
                alpha=None,
                bias=None,
            )
            for name in ("linear_layer_1", "linear_layer_2")
        }
    )

    with LayerPatcher.apply_smart_model_patches(
        model=model, patches=[(patch, 1.0)], prefix="", dtype=torch.bfloat16, force_sidecar_patching=True
    ):
        pass

    for layer in patch.layers.values():
        assert layer.up.device.type == "cpu"
        assert layer.up.dtype == torch.bfloat16


def _integer_lora(names: Iterable[str], features: int, rank: int = 4) -> ModelPatchRaw:
    """Small integer factors keep `up @ down` exact in fp32 on every device, so results compare bit for bit."""
    generator = torch.Generator().manual_seed(0)
    layers = {}
    for name in names:
        layer = _lora_layer(features, features, rank, dtype=torch.float32)
        layer.up = torch.randint(-2, 3, (features, rank), generator=generator).float()
        layer.down = torch.randint(-2, 3, (rank, features), generator=generator).float()
        layers[name] = layer
    return ModelPatchRaw(layers=layers)


@requires_cuda
@torch.no_grad()
def test_direct_patching_on_a_device_keeps_each_weights_memory_and_matches_out_of_place_math():
    """Patching and restoring in place keeps every weight's allocation, so the allocator pool is not
    left fragmented by a fresh tensor per patched weight."""
    dtype = torch.bfloat16
    model = DummyModuleWithTwoLayers(in_features=8, out_features=8, device="cuda", dtype=dtype)
    apply_custom_layers_to_model(model)
    names = ["linear_layer_1", "linear_layer_2"]
    patch = _integer_lora(names, features=8)
    patch_weight = 0.75

    originals = {name: getattr(model, name).weight.detach().clone() for name in names}
    pointers = {name: getattr(model, name).weight.data_ptr() for name in names}
    expected = {
        name: originals[name]
        + (patch.layers[name].up @ patch.layers[name].down * patch_weight).to(device="cuda", dtype=dtype)
        for name in names
    }

    with LayerPatcher.apply_smart_model_patches(
        model=model, patches=[(patch, patch_weight)], prefix="", dtype=dtype, force_direct_patching=True
    ):
        for name in names:
            weight = getattr(model, name).weight
            assert weight.data_ptr() == pointers[name]
            assert torch.equal(weight, expected[name])

    for name in names:
        weight = getattr(model, name).weight
        assert weight.data_ptr() == pointers[name]
        assert torch.equal(weight, originals[name])


@requires_cuda
@torch.no_grad()
def test_direct_patching_does_not_reach_a_parameter_over_the_same_storage():
    """The model cache binds tied weights (a text encoder's `lm_head` and `embed_tokens`) as separate parameters
    over one tensor. An in-place patch of one would change the other, so that weight is replaced instead."""
    dtype = torch.bfloat16
    model = DummyModuleWithTwoLayers(in_features=8, out_features=8, device="cuda", dtype=dtype)
    apply_custom_layers_to_model(model)
    model.linear_layer_2.weight = torch.nn.Parameter(model.linear_layer_1.weight.data)
    original = model.linear_layer_1.weight.detach().clone()

    with LayerPatcher.apply_smart_model_patches(
        model=model,
        patches=[(_integer_lora(["linear_layer_1"], features=8), 1.0)],
        prefix="",
        dtype=dtype,
        force_direct_patching=True,
    ):
        assert not torch.equal(model.linear_layer_1.weight, original)
        assert torch.equal(model.linear_layer_2.weight, original)

    assert torch.equal(model.linear_layer_1.weight, original)
    assert torch.equal(model.linear_layer_2.weight, original)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=requires_cuda)])
@torch.no_grad()
def test_flux_control_lora_expands_the_weight_for_the_scope_and_restores_its_shape(device: str):
    model = DummyModuleWithOneLayer(4, 16, device=device, dtype=torch.float32)
    apply_custom_layers_to_model(model)
    original = model.linear_layer_1.weight.detach().clone()
    patch = ModelPatchRaw(
        layers={
            "linear_layer_1": FluxControlLoRALayer(
                up=torch.ones(16, 4), mid=None, down=torch.ones(4, 8), alpha=torch.tensor(4.0), bias=None
            )
        }
    )

    with LayerPatcher.apply_smart_model_patches(
        model=model, patches=[(patch, 1.0)], prefix="", dtype=torch.float32, force_direct_patching=True
    ):
        expanded = model.linear_layer_1.weight
        assert expanded.shape == (16, 8)
        # The original columns carry the patch and the new ones only the patch.
        assert torch.equal(expanded[:, :4], original + 4.0)
        assert torch.equal(expanded[:, 4:], torch.full((16, 4), 4.0, device=device))

    assert model.linear_layer_1.weight.shape == original.shape
    assert torch.equal(model.linear_layer_1.weight, original)


@requires_cuda
@torch.no_grad()
def test_restore_follows_the_current_parameter_when_the_model_left_the_device_during_the_scope():
    """An offload with a RAM copy rebinds the weight to the canonical CPU tensor. The restore must replace it
    rather than write the original into the canonical copy."""
    dtype = torch.bfloat16
    model = DummyModuleWithOneLayer(8, 8, device="cuda", dtype=dtype)
    apply_custom_layers_to_model(model)
    original = model.linear_layer_1.weight.detach().clone()
    canonical = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    canonical_before = {k: v.clone() for k, v in canonical.items()}

    with LayerPatcher.apply_smart_model_patches(
        model=model,
        patches=[(_integer_lora(["linear_layer_1"], features=8), 1.0)],
        prefix="",
        dtype=dtype,
        force_direct_patching=True,
    ):
        model.load_state_dict(canonical, assign=True)

    assert all(torch.equal(canonical[k], canonical_before[k]) for k in canonical)
    assert torch.equal(model.linear_layer_1.weight.cpu(), original.cpu())
