from contextlib import contextmanager
from unittest.mock import MagicMock

import pytest
import torch
from torch import nn

from invokeai.backend.model_manager.load.model_cache.cached_model.cached_model_with_partial_load import (
    CachedModelWithPartialLoad,
)
from invokeai.backend.model_manager.load.model_cache.torch_module_autocast.torch_module_autocast import (
    apply_custom_layers_to_model,
)
from invokeai.backend.patches.layer_patcher import LayerPatcher
from invokeai.backend.patches.lora_conversions.sensenova_lora_conversion_utils import (
    SENSENOVA_LORA_TRANSFORMER_PREFIX,
    lora_model_from_sensenova_state_dict,
)
from invokeai.backend.sensenova.lora import apply_sensenova_loras

_PREFIX = "language_model.model.layers.0.self_attn."
_TARGETS = ("k_proj_mot_gen", "v_proj_mot_gen")


def _make_model():
    model = nn.Module()
    model.language_model = nn.Module()
    model.language_model.model = nn.Module()
    model.language_model.model.layers = nn.ModuleList([nn.Module()])

    block = model.language_model.model.layers[0]
    block.self_attn = nn.Module()

    for name in (*_TARGETS, "k_proj"):
        layer = nn.Linear(4096, 1024, bias=False)
        nn.init.constant_(layer.weight, 0.125)
        block.self_attn.add_module(name, layer)

    apply_custom_layers_to_model(model)

    return model


def _make_patch():
    state_dict = {}

    for index, name in enumerate(_TARGETS, start=1):
        target = _PREFIX + name

        state_dict[f"{target}.lora_down.weight"] = torch.ones((2, 4096))
        state_dict[f"{target}.lora_up.weight"] = torch.full((1024, 2), float(index))
        state_dict[f"{target}.alpha"] = torch.tensor(1.0)

    return lora_model_from_sensenova_state_dict(state_dict)


def _input(device):
    value = torch.zeros((1, 4096), device=device)
    value[:, :2] = 1.0
    return value


def _outputs(model, device):
    value = _input(device)

    return {name: model.get_submodule(_PREFIX + name)(value) for name in (*_TARGETS, "k_proj")}


@pytest.mark.parametrize("force_direct", [False, True])
@torch.no_grad()
def test_native_patch_is_temporary_and_generation_only(force_direct):
    model = _make_model()
    patch = _make_patch()

    baseline = _outputs(model, "cpu")

    original_weights = {name: weight.clone() for name, weight in model.state_dict().items()}

    # Repeat with different strengths to catch patch accumulation.
    for strength in (1.0, 0.5, -0.5, 0.0, 1.0):
        with LayerPatcher.apply_smart_model_patches(
            model=model,
            patches=[(patch, strength)],
            prefix=SENSENOVA_LORA_TRANSFORMER_PREFIX,
            dtype=torch.float32,
            force_direct_patching=force_direct,
        ):
            actual = _outputs(model, "cpu")

            for index, name in enumerate(_TARGETS, start=1):
                torch.testing.assert_close(
                    actual[name],
                    baseline[name] + 2.0 * index * strength,
                )

            torch.testing.assert_close(
                actual["k_proj"],
                baseline["k_proj"],
            )

        restored = _outputs(model, "cpu")

        for name, expected in baseline.items():
            assert torch.equal(restored[name], expected)

        for name, weight in model.state_dict().items():
            assert torch.equal(weight, original_weights[name])

        for name in _TARGETS:
            assert model.get_submodule(_PREFIX + name).get_num_patches() == 0


@pytest.mark.parametrize("force_direct", [False, True])
@torch.no_grad()
def test_native_patch_restores_weights_after_exception(force_direct):
    model = _make_model()
    patch = _make_patch()
    baseline = _outputs(model, "cpu")

    with pytest.raises(RuntimeError, match="generation interrupted"):
        with LayerPatcher.apply_smart_model_patches(
            model=model,
            patches=[(patch, 1.0)],
            prefix=SENSENOVA_LORA_TRANSFORMER_PREFIX,
            dtype=torch.float32,
            force_direct_patching=force_direct,
        ):
            assert not torch.equal(
                _outputs(model, "cpu")[_TARGETS[0]],
                baseline[_TARGETS[0]],
            )

            raise RuntimeError("generation interrupted")

    restored = _outputs(model, "cpu")

    for name, expected in baseline.items():
        assert torch.equal(restored[name], expected)

    for name in _TARGETS:
        assert model.get_submodule(_PREFIX + name).get_num_patches() == 0


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="requires CUDA device",
)
@torch.no_grad()
def test_native_patch_with_partial_gpu_residency():
    model = _make_model()
    patch = _make_patch()

    device = torch.device("cuda:0")

    cached = CachedModelWithPartialLoad(
        model=model,
        compute_device=device,
    )

    target_bytes = model.get_submodule(_PREFIX + _TARGETS[0]).weight.numel() * 4

    try:
        # Repeat after returning all model weights to RAM.
        for _ in range(2):
            cached.partial_load_to_vram(target_bytes)

            first = model.get_submodule(_PREFIX + _TARGETS[0])
            second = model.get_submodule(_PREFIX + _TARGETS[1])

            assert first.weight.device.type == "cuda"
            assert second.weight.device.type == "cpu"

            baseline = _outputs(model, device)

            with LayerPatcher.apply_smart_model_patches(
                model=model,
                patches=[(patch, 1.0)],
                prefix=SENSENOVA_LORA_TRANSFORMER_PREFIX,
                dtype=torch.float32,
                admission_device=device,
            ):
                # Resident layer uses direct patching.
                assert first.get_num_patches() == 0

                # Offloaded layer uses a sidecar patch.
                assert second.get_num_patches() == 1

                actual = _outputs(model, device)

                for index, name in enumerate(_TARGETS, start=1):
                    torch.testing.assert_close(
                        actual[name],
                        baseline[name] + 2.0 * index,
                    )

                assert torch.equal(
                    actual["k_proj"],
                    baseline["k_proj"],
                )

            restored = _outputs(model, device)

            for name, expected in baseline.items():
                assert torch.equal(restored[name], expected)

            assert first.get_num_patches() == 0
            assert second.get_num_patches() == 0

            for layer in patch.layers.values():
                assert layer.up.device.type == "cpu"
                assert layer.down.device.type == "cpu"

            cached.partial_unload_from_vram(None)

            assert first.weight.device.type == "cpu"
            assert second.weight.device.type == "cpu"

    finally:
        cached.partial_unload_from_vram(None)


@pytest.mark.parametrize("interrupt", [False, True])
@torch.no_grad()
def test_sensenova_helper_restores_and_releases_adapter(interrupt):
    model = _make_model()
    adapter = _make_patch()
    handle = MagicMock()
    events = []

    @contextmanager
    def pin():
        events.append("enter")
        try:
            yield adapter
        finally:
            events.append("exit")

    handle.model_in_ram.side_effect = pin

    baseline = _outputs(model, "cpu")
    original_tensors = {name: (layer.up, layer.down) for name, layer in adapter.layers.items()}

    def run():
        with apply_sensenova_loras(
            model,
            [(handle, 1.0)],
            device=torch.device("cpu"),
        ):
            assert events == ["enter"]

            actual = _outputs(model, "cpu")

            for index, name in enumerate(_TARGETS, start=1):
                torch.testing.assert_close(
                    actual[name],
                    baseline[name] + 2.0 * index,
                )

            assert torch.equal(actual["k_proj"], baseline["k_proj"])

            for name in _TARGETS:
                assert model.get_submodule(_PREFIX + name).get_num_patches() == 1

            for name, layer in adapter.layers.items():
                up, down = original_tensors[name]
                assert layer.up is up
                assert layer.down is down
                assert layer.down.dtype == torch.float32

            if interrupt:
                raise RuntimeError("generation interrupted")

    if interrupt:
        with pytest.raises(RuntimeError, match="generation interrupted"):
            run()
    else:
        run()

    assert events == ["enter", "exit"]

    restored = _outputs(model, "cpu")
    for name, expected in baseline.items():
        assert torch.equal(restored[name], expected)

    for name in _TARGETS:
        assert model.get_submodule(_PREFIX + name).get_num_patches() == 0


def test_sensenova_helper_skips_zero_strength():
    model = _make_model()
    handle = MagicMock()

    with apply_sensenova_loras(
        model,
        [(handle, 0.0)],
        device=torch.device("cpu"),
    ):
        pass

    handle.model_in_ram.assert_not_called()


def test_sensenova_helper_rejects_nonfinite_strength():
    handle = MagicMock()

    with pytest.raises(ValueError, match="finite"):
        with apply_sensenova_loras(
            _make_model(),
            [(handle, float("nan"))],
            device=torch.device("cpu"),
        ):
            pass

    handle.model_in_ram.assert_not_called()


def test_sensenova_helper_releases_pin_for_missing_target():
    model = _make_model()
    adapter = _make_patch()
    events = []
    handle = MagicMock()

    delattr(
        model.get_submodule(_PREFIX.removesuffix(".")),
        _TARGETS[1],
    )

    @contextmanager
    def pin():
        events.append("enter")
        try:
            yield adapter
        finally:
            events.append("exit")

    handle.model_in_ram.side_effect = pin

    with pytest.raises(ValueError, match="Missing SenseNova LoRA target"):
        with apply_sensenova_loras(
            model,
            [(handle, 1.0)],
            device=torch.device("cpu"),
        ):
            pass

    assert events == ["enter", "exit"]
    assert model.get_submodule(_PREFIX + _TARGETS[0]).get_num_patches() == 0


@torch.no_grad()
def test_sensenova_helper_cancellation_after_patching():
    model = _make_model()
    adapter = _make_patch()
    handle = MagicMock()
    events = []

    @contextmanager
    def pin():
        events.append("enter")
        try:
            yield adapter
        finally:
            events.append("exit")

    handle.model_in_ram.side_effect = pin

    def cancel():
        if model.get_submodule(_PREFIX + _TARGETS[0]).get_num_patches():
            raise RuntimeError("cancelled after patching")

    baseline = _outputs(model, "cpu")

    with pytest.raises(RuntimeError, match="cancelled after patching"):
        with apply_sensenova_loras(
            model,
            [(handle, 1.0)],
            device=torch.device("cpu"),
            check_cancel=cancel,
        ):
            pytest.fail("Cancelled inference must not start")

    assert events == ["enter", "exit"]

    restored = _outputs(model, "cpu")
    for name, expected in baseline.items():
        assert torch.equal(restored[name], expected)

    for name in _TARGETS:
        assert model.get_submodule(_PREFIX + name).get_num_patches() == 0
