from contextlib import contextmanager
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from invokeai.backend.model_manager.load.model_cache.model_cache import MODEL_LOAD_LOCK
from invokeai.backend.model_manager.load.model_cache.torch_module_autocast.torch_module_autocast import (
    apply_custom_layers_to_model,
)
from invokeai.backend.patches.layers.lora_layer import LoRALayer
from invokeai.backend.patches.model_patch_raw import ModelPatchRaw
from invokeai.backend.stable_diffusion.denoise_context import DenoiseContext
from invokeai.backend.stable_diffusion.extension_callback_type import ExtensionCallbackType
from invokeai.backend.stable_diffusion.extensions.base import ExtensionBase, callback
from invokeai.backend.stable_diffusion.extensions.lora import LoRAExt
from invokeai.backend.stable_diffusion.extensions_manager import ExtensionsManager


@pytest.mark.parametrize("fail", [False, True], ids=["normal", "partial-application-error"])
def test_lora_extension_restores_cached_sidecars_before_releasing_the_pin(fail, monkeypatch):
    unet = torch.nn.Sequential(torch.nn.Linear(4, 4, bias=False), torch.nn.Linear(4, 4, bias=False))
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
            # ExtensionsManager restores direct changes after every extension has exited.
            direct_change = not torch.equal(unet[1].weight, original_weight)
            at_release.append((unet[0].get_num_patches(), sidecar.up is original_up, direct_change))

    handle = SimpleNamespace(model=patch, model_in_ram=pin, compute_device=torch.device("cpu"))
    context = SimpleNamespace(models=SimpleNamespace(load=lambda _: handle))
    manager = ExtensionsManager()
    manager.add_extension(LoRAExt(context, mock.Mock(), 0.5))

    if fail:

        def reject_second_layer(*args, **kwargs):
            assert unet[0].get_num_patches() == 1
            assert MODEL_LOAD_LOCK._readers and not MODEL_LOAD_LOCK._writer_active
            raise torch.OutOfMemoryError("second layer")

        monkeypatch.setattr(layers["lora_unet_1"], "get_parameters", reject_second_layer)
        with pytest.raises(torch.OutOfMemoryError, match="second layer"), manager.patch_unet(unet):
            pytest.fail("the failed patch must not enter inference")
    else:
        with manager.patch_unet(unet):
            assert not at_release
            assert unet[0].get_num_patches() == 1
            torch.testing.assert_close(unet[1].weight, original_weight + 0.5)
            assert not MODEL_LOAD_LOCK._readers and not MODEL_LOAD_LOCK._writer_active

    assert at_release == [(0, True, not fail)]
    torch.testing.assert_close(unet[1].weight, original_weight)


class MockExtension(ExtensionBase):
    """A mock ExtensionBase subclass for testing purposes."""

    def __init__(self, x: int):
        super().__init__()
        self._x = x

    # Note that order is not specified. It should default to 0.
    @callback(ExtensionCallbackType.PRE_DENOISE_LOOP)
    def set_step_index(self, ctx: DenoiseContext):
        ctx.step_index = self._x


class MockExtensionLate(ExtensionBase):
    """A mock ExtensionBase subclass with a high order value on its PRE_DENOISE_LOOP callback."""

    def __init__(self, x: int):
        super().__init__()
        self._x = x

    @callback(ExtensionCallbackType.PRE_DENOISE_LOOP, order=1000)
    def set_step_index(self, ctx: DenoiseContext):
        ctx.step_index = self._x


def test_extension_manager_run_callback():
    """Test that run_callback runs all callbacks for the given callback type."""

    em = ExtensionsManager()
    mock_extension_1 = MockExtension(1)
    em.add_extension(mock_extension_1)

    mock_ctx = mock.MagicMock()
    em.run_callback(ExtensionCallbackType.PRE_DENOISE_LOOP, mock_ctx)

    assert mock_ctx.step_index == 1


def test_extension_manager_run_callback_no_callbacks():
    """Test that run_callback does not raise an error when there are no callbacks for the given callback type."""
    em = ExtensionsManager()
    mock_ctx = mock.MagicMock()
    em.run_callback(ExtensionCallbackType.PRE_DENOISE_LOOP, mock_ctx)


@pytest.mark.parametrize(
    ["extension_1", "extension_2"],
    # Regardless of initialization order, we expect MockExtensionLate to run last.
    [(MockExtension(1), MockExtensionLate(2)), (MockExtensionLate(2), MockExtension(1))],
)
def test_extension_manager_order_callbacks(extension_1: ExtensionBase, extension_2: ExtensionBase):
    """Test that run_callback runs callbacks in the correct order."""
    em = ExtensionsManager()
    em.add_extension(extension_1)
    em.add_extension(extension_2)

    mock_ctx = mock.MagicMock()
    em.run_callback(ExtensionCallbackType.PRE_DENOISE_LOOP, mock_ctx)

    assert mock_ctx.step_index == 2


class MockExtensionStableSort(ExtensionBase):
    """A mock extension with three PRE_DENOISE_LOOP callbacks, each with a different order value."""

    @callback(ExtensionCallbackType.PRE_DENOISE_LOOP, order=-1000)
    def early(self, ctx: DenoiseContext):
        pass

    @callback(ExtensionCallbackType.PRE_DENOISE_LOOP)
    def middle(self, ctx: DenoiseContext):
        pass

    @callback(ExtensionCallbackType.PRE_DENOISE_LOOP, order=1000)
    def late(self, ctx: DenoiseContext):
        pass


def test_extension_manager_stable_sort():
    """Test that when two callbacks have the same 'order' value, they are sorted based on the order they were added to
    the ExtensionsManager."""

    em = ExtensionsManager()

    mock_extension_1 = MockExtensionStableSort()
    mock_extension_2 = MockExtensionStableSort()

    em.add_extension(mock_extension_1)
    em.add_extension(mock_extension_2)

    expected_order = [
        mock_extension_1.early,
        mock_extension_2.early,
        mock_extension_1.middle,
        mock_extension_2.middle,
        mock_extension_1.late,
        mock_extension_2.late,
    ]

    # It's not ideal that we are accessing a private attribute here, but this was the most direct way to assert the
    # desired behaviour.
    assert [cb.function for cb in em._ordered_callbacks[ExtensionCallbackType.PRE_DENOISE_LOOP]] == expected_order
