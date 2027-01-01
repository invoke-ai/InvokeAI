"""Region masks, the masked layer wrapper, its sidecar residual and how the patcher applies it."""

import copy
import logging

import pytest
import torch

from invokeai.backend.model_manager.load.model_cache.torch_module_autocast.torch_module_autocast import (
    apply_custom_layers_to_model,
)
from invokeai.backend.patches.layer_patcher import LayerPatcher
from invokeai.backend.patches.layers.dora_layer import DoRALayer, reads_weight_values
from invokeai.backend.patches.layers.fused_input_dora_layer import FusedInputDoRALayer
from invokeai.backend.patches.layers.lora_layer import LoRALayer
from invokeai.backend.patches.layers.region_masked_layer_patch import RegionMaskedLayerPatch
from invokeai.backend.patches.model_patch_raw import ModelPatchRaw
from invokeai.backend.patches.region_mask import (
    RegionMask,
    RegionMaskSum,
    SequenceRegion,
    SequenceRegionalLoRAs,
    SequenceTokenMask,
    TokenKind,
    mask_model_patch,
    region_text_weight,
    token_grid_mask,
)
from invokeai.backend.stable_diffusion.diffusion.conditioning_data import Range


def _random(*shape: int, seed: int = 0) -> torch.Tensor:
    return torch.randn(shape, generator=torch.Generator().manual_seed(seed))


class _Mask(RegionMask):
    """One weight per token of a `(B, N, C)` output, or one weight for all of them."""

    def __init__(self, *weights: float):
        self._weights = torch.tensor(weights)

    def for_output(self, output: torch.Tensor) -> torch.Tensor:
        return self._weights.to(device=output.device, dtype=output.dtype).reshape(1, -1, 1)


def _lora_layer(out_features: int, in_features: int, seed: int = 1, *, bias: bool = False) -> LoRALayer:
    """With a bias, one that the patcher puts beside a module's stack (`LoRAStackLayer.accepts`)."""
    return LoRALayer(
        up=_random(out_features, 2, seed=seed),
        mid=None,
        down=_random(2, in_features, seed=seed + 1),
        alpha=None,
        bias=_random(out_features, seed=seed + 2) if bias else None,
    )


def test_wrapper_moves_and_sizes_its_layer_and_never_merges_into_a_weight():
    dora = DoRALayer(up=_random(4, 2), down=_random(2, 4), dora_scale=torch.ones(1, 4), alpha=None, bias=None)
    wrapper = RegionMaskedLayerPatch(dora, _Mask(0.0, 1.0))
    original_up = dora.up

    clone = copy.copy(wrapper)
    clone.to(dtype=torch.float16)

    assert clone.layer.up.dtype == torch.float16 and dora.up is original_up
    assert clone.mask is wrapper.mask
    assert wrapper.calc_size() == dora.calc_size()
    assert reads_weight_values(wrapper)
    placements = LayerPatcher.tensor_placements(wrapper)
    wrapper.to(dtype=torch.float16)
    LayerPatcher.restore_tensors(dict(enumerate(placements)))
    assert dora.up is original_up
    with pytest.raises(RuntimeError, match="only as a sidecar"):
        wrapper.get_parameters({"weight": torch.zeros(4, 4)}, weight=1.0)


class _Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            self.linear = torch.nn.Linear(4, 6)
            self.norm = torch.nn.GroupNorm(2, 4)
        apply_custom_layers_to_model(self)


def test_unmasked_and_masked_patches_add_up_on_one_module():
    model = _Model()
    shared, regional = (_lora_layer(6, 4, seed=seed, bias=True) for seed in (1, 5))
    input = _random(1, 4, 4, seed=4)
    empty, full = _Mask(0.0), _Mask(1.0)

    with torch.no_grad():
        model.linear.add_patch(shared, 1.0)
        only_shared = model.linear(input)
        model.linear.add_patch(regional, 0.5)
        both = model.linear(input)
        model.linear.clear_patches()
        model.linear.add_patch(shared, 1.0)
        model.linear.add_patch(RegionMaskedLayerPatch(regional, empty), 0.5)
        outside = model.linear(input)
        model.linear.clear_patches()
        model.linear.add_patch(shared, 1.0)
        model.linear.add_patch(RegionMaskedLayerPatch(regional, full), 0.5)
        inside = model.linear(input)

    torch.testing.assert_close(outside, only_shared)
    torch.testing.assert_close(inside, both)


@pytest.mark.parametrize("kind", ["lora", "dora"])
def test_linear_residual_matches_the_weight_update_inside_the_mask(kind):
    model = _Model()
    if kind == "lora":
        layer = _lora_layer(6, 4, bias=True)
    else:
        layer = DoRALayer(
            up=_random(6, 2, seed=1),
            down=_random(2, 4, seed=2),
            dora_scale=torch.full((1, 4), 2.0),
            alpha=None,
            bias=None,
        )
    input = _random(1, 3, 4, seed=4)

    with torch.no_grad():
        plain = model.linear(input)
        model.linear.add_patch(layer, 0.7)
        patched = model.linear(input)
        model.linear.clear_patches()
        model.linear.add_patch(RegionMaskedLayerPatch(layer, _Mask(1.0, 0.5, 0.0)), 0.7)
        regional = model.linear(input)

    weights = torch.tensor([1.0, 0.5, 0.0]).reshape(1, 3, 1)
    assert not torch.allclose(plain, patched, atol=1e-2)
    torch.testing.assert_close(regional, plain + (patched - plain) * weights, atol=1e-4, rtol=1e-4)


def test_layers_without_a_mask_are_left_out_and_the_cached_patch_is_unchanged(caplog, monkeypatch):
    keys = ["p-kept", "p-dropped", "other-prefix"]
    patch = ModelPatchRaw({key: _lora_layer(4, 4) for key in keys})
    layers = dict(patch.layers)
    mask = _Mask(1.0)

    logger = logging.getLogger("InvokeAI")
    monkeypatch.setattr(logger, "propagate", True)

    with caplog.at_level(logging.INFO):
        masked = mask_model_patch(
            patch, prefix="p-", name="x", mask_for_key=lambda key: mask if key == "kept" else None
        )

    # Keys under another prefix belong to another model and are not counted.
    assert "1 layers cannot be limited to a region" in caplog.text and "p-dropped" in caplog.text
    assert list(masked.layers) == ["p-kept"]
    assert masked.layers["p-kept"].mask is mask
    assert patch.layers == layers


@pytest.mark.parametrize(
    ("kind", "shape", "weights"),
    [
        (TokenKind.IMAGE, (1, 2, 3), [[1.0], [0.0]]),
        (TokenKind.TEXT, (1, 3, 3), [[0.5], [0.25], [0.0]]),
        (TokenKind.JOINT, (1, 5, 3), [[0.5], [0.25], [0.0], [1.0], [0.0]]),
    ],
)
def test_sequence_mask_lies_on_the_token_axis_of_its_kind(kind, shape, weights) -> None:
    region = SequenceRegion(torch.tensor([1.0, 0.0]))
    region.set_text_weights(torch.tensor([0.5, 0.25, 0.0]))

    mask = SequenceTokenMask(region, kind).for_output(torch.zeros(shape))

    torch.testing.assert_close(mask, torch.tensor(weights)[None])
    with pytest.raises(ValueError, match="token axis"):
        SequenceTokenMask(region, kind).for_output(torch.zeros(7, 7, 3))


def test_a_mask_sum_keeps_patch_weights_that_half_precision_does_not_hold() -> None:
    mask = RegionMaskSum(0.7, [(-1.3, _Mask(1.0, 0.25, 0.0)), (0.4, _Mask(0.0, 1.0, 0.5))])

    weights = mask.for_output(torch.zeros(1, 3, 2, dtype=torch.bfloat16))

    torch.testing.assert_close(weights, torch.tensor([[[-0.6], [0.775], [0.9]]]), rtol=1e-6, atol=1e-6)


def _region_patch(*keys_and_layers) -> ModelPatchRaw:
    region = _Mask(1.0)
    return ModelPatchRaw({key: RegionMaskedLayerPatch(layer, region) for key, layer in keys_and_layers})


def test_patcher_merges_global_loras_and_keeps_region_loras_as_sidecars(monkeypatch):
    # As on a GPU, where the patcher merges into the weights.
    monkeypatch.setattr(LayerPatcher, "_is_any_part_of_layer_on_cpu", staticmethod(lambda _: False))
    model = _Model()
    weight = model.linear.weight.detach().clone()
    shared, regional = _lora_layer(6, 4, seed=1), _lora_layer(6, 4, seed=5)
    up = regional.up

    with LayerPatcher.apply_smart_model_patches(
        model,
        [(ModelPatchRaw({"linear": shared}), 1.0), (_region_patch(("linear", regional)), 1.0)],
        "",
        torch.float32,
    ):
        assert not torch.equal(model.linear.weight, weight)
        assert model.linear.get_num_patches() == 1

    assert torch.equal(model.linear.weight, weight)
    assert model.linear.get_num_patches() == 0
    assert regional.up is up


def test_patcher_refuses_to_merge_a_region_lora_and_restores_the_model():
    model = _Model()
    weight = model.linear.weight.detach().clone()
    patches = [
        (ModelPatchRaw({"linear": _lora_layer(6, 4)}), 1.0),
        (_region_patch(("linear", _lora_layer(6, 4, seed=5))), 1.0),
    ]

    with pytest.raises(ValueError, match="cannot be applied with direct patching"):
        with LayerPatcher.apply_smart_model_patches(model, patches, "", torch.float32, force_direct_patching=True):
            pass

    assert torch.equal(model.linear.weight, weight)


def test_patcher_skips_modules_that_cannot_mask_with_one_warning(caplog, monkeypatch):
    model = _Model()
    model.other = torch.nn.Linear(4, 6)  # Not a custom module.
    patch = _region_patch(("norm", _lora_layer(4, 4)), ("other", _lora_layer(6, 4)), ("linear", _lora_layer(6, 4)))
    logger = logging.getLogger("InvokeAI")
    monkeypatch.setattr(logger, "propagate", True)

    with caplog.at_level(logging.WARNING):
        with LayerPatcher.apply_smart_model_patches(model, [(patch, 1.0)], "", torch.float32):
            assert model.linear.get_num_patches() == 1
            assert model.norm.get_num_patches() == 0

    warnings = [record.getMessage() for record in caplog.records if "cannot apply a mask" in record.getMessage()]
    assert len(warnings) == 1
    assert "2 region LoRA layers" in warnings[0]


def _columns(*columns: int) -> torch.Tensor:
    """A 4x4 token grid mask of whole columns."""
    mask = torch.zeros(4, 4)
    mask[:, list(columns)] = 1.0
    return mask


@pytest.mark.parametrize(
    ("region", "prompt", "expected"),
    [
        (_columns(0, 1), _columns(0, 1), 1.0),
        (_columns(0, 1), _columns(2, 3), 0.0),
        (_columns(0, 1), _columns(1, 2, 3), 1 / 3),
        # The share is of the prompt's area, not of the region's.
        (_columns(0, 1, 2), _columns(0), 1.0),
        (_columns(0, 1), None, 0.0),
        (_columns(0, 1, 2), None, 0.0),
        (_columns(0, 1, 2, 3), None, 1.0),
        (_columns(0, 1, 2, 3), _columns(2), 1.0),
        (_columns(0, 1), _columns(), 0.0),
    ],
)
def test_region_text_weight(region: torch.Tensor, prompt: torch.Tensor | None, expected: float) -> None:
    assert region_text_weight(region, prompt) == pytest.approx(expected)


def _sequence_regions(lora_mask_names: list[str], **kwargs) -> SequenceRegionalLoRAs:
    masks = {"left": _columns(0, 1)[None], "right": _columns(2, 3)[None]}
    return SequenceRegionalLoRAs(
        lora_mask_names, masks.__getitem__, grid_size=(4, 4), token_kind=lambda _key: TokenKind.IMAGE, **kwargs
    )


def test_text_weights_follow_the_prompt_ranges_of_each_region() -> None:
    regional_loras = _sequence_regions(["left", "right", "left"])
    ranges = [Range(start=0, end=2), Range(start=2, end=5), Range(start=5, end=6)]

    left, right = regional_loras.text_weights(["left", "right", None], ranges)

    assert left.tolist() == [1.0, 1.0, 0.0, 0.0, 0.0, 0.0]
    assert right.tolist() == [0.0, 0.0, 1.0, 1.0, 1.0, 0.0]


def test_loras_that_share_a_mask_share_its_region() -> None:
    regional_loras = _sequence_regions(["left", "right", "left"])
    patch = ModelPatchRaw({"p-a": _lora_layer(4, 4)})

    masks = [regional_loras.mask_patch(i, patch, prefix="p-", name="x").layers["p-a"].mask for i in range(3)]

    assert len(regional_loras.regions) == 2
    assert masks[0].region is masks[2].region is regional_loras.regions[0]
    assert masks[1].region is regional_loras.regions[1]


def test_token_grid_mask_is_soft_at_the_borders_and_keeps_its_input() -> None:
    mask = torch.zeros(1, 8, 8)
    mask[:, :, :3] = 0.9

    grid = token_grid_mask(mask, 4, 4)

    assert grid.tolist() == [[1.0, 0.5, 0.0, 0.0]] * 4
    assert mask.amax() == pytest.approx(0.9)


def test_token_grid_mask_takes_height_before_width() -> None:
    mask = torch.zeros(1, 8, 12)
    mask[:, :4, :] = 1.0

    assert token_grid_mask(mask, 2, 3).tolist() == [[1.0, 1.0, 1.0], [0.0, 0.0, 0.0]]


@pytest.mark.parametrize("form", ["conv_1x1", "conv_1x1_mid", "unequal_ranks", "sparse_bias"])
@pytest.mark.parametrize("masked", [False, True])
def test_linear_sidecar_takes_the_forms_that_merging_takes(form: str, masked: bool) -> None:
    model = _Model()
    up, down = _random(6, 2, seed=1), _random(2, 4, seed=2)
    delta = up @ down
    mid = bias = alpha = None
    if form == "conv_1x1":
        up, down = up.reshape(6, 2, 1, 1), down.reshape(2, 4, 1, 1)
    elif form == "conv_1x1_mid":
        mid = _random(2, 2, seed=3)
        delta = up @ mid @ down
        up, mid, down = up.reshape(6, 2, 1, 1), mid.reshape(2, 2, 1, 1), down.reshape(2, 4, 1, 1)
    elif form == "unequal_ranks":
        # Two down blocks that share one up matrix, with an alpha that makes the scale a half.
        down, alpha = _random(4, 4, seed=2), 2.0
        delta = up @ (down[:2] + down[2:]) * 0.5
    else:
        bias = torch.sparse_coo_tensor(torch.tensor([[0, 3]]), torch.tensor([0.5, -1.0]), (6,))
    layer = LoRALayer(up=up, mid=mid, down=down, alpha=alpha, bias=bias)
    input = _random(1, 3, 4, seed=4)

    with torch.no_grad():
        plain = model.linear(input)
        model.linear.add_patch(RegionMaskedLayerPatch(layer, _Mask(1.0)) if masked else layer, 0.7)
        patched = model.linear(input)

    expected = torch.nn.functional.linear(input, delta, None if bias is None else bias.to_dense()) * 0.7
    torch.testing.assert_close(patched - plain, expected, atol=1e-4, rtol=1e-4)


def test_a_weight_shaped_sparse_bias_is_not_added_to_the_tokens() -> None:
    model = torch.nn.ModuleDict({"linear": torch.nn.Linear(8, 8)})
    apply_custom_layers_to_model(model)
    bias = torch.sparse_coo_tensor(torch.tensor([[0], [3]]), torch.tensor([0.5]), (8, 8))
    model["linear"].add_patch(LoRALayer(up=_random(8, 2), mid=None, down=_random(2, 8), alpha=None, bias=bias), 1.0)

    # As many tokens as outputs, so that the bias would broadcast.
    with torch.no_grad(), pytest.raises(RuntimeError, match="invalid for input of size 64"):
        model["linear"](_random(1, 8, 8))


def test_a_masked_fused_dora_is_bound_in_the_sidecar_dtype_where_global_loras_merge(monkeypatch) -> None:
    # As on a GPU, where the patcher merges a global LoRA. A region LoRA stays a sidecar there.
    monkeypatch.setattr(LayerPatcher, "_is_any_part_of_layer_on_cpu", staticmethod(lambda _: False))
    model = torch.nn.ModuleDict({key: torch.nn.Linear(4, 6) for key in ("q", "k", "v")})
    apply_custom_layers_to_model(model)
    dora = DoRALayer(up=_random(18, 2), down=_random(2, 4), dora_scale=torch.full((1, 4), 2.0), alpha=None, bias=None)
    patch = ModelPatchRaw({"q": FusedInputDoRALayer(dora, ("q", "k", "v"))})
    masked = mask_model_patch(patch, prefix="", name="x", mask_for_key=lambda _key: _Mask(1.0))
    bind, bound_with = FusedInputDoRALayer.bind, []

    def record(layer, model, base_dtypes):
        bound_with.append(base_dtypes)
        return bind(layer, model, base_dtypes)

    monkeypatch.setattr(FusedInputDoRALayer, "bind", record)

    with LayerPatcher.apply_smart_model_patches(model, [(masked, 1.0)], "", torch.float32):
        pass

    assert bound_with == [(torch.float32,) * 3]


@pytest.mark.parametrize("weight_of_region", [0.0, 1.0])
def test_a_fused_input_axis_dora_is_bound_first_and_masked_per_projection(weight_of_region: float) -> None:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        model = torch.nn.ModuleDict({key: torch.nn.Linear(4, 6) for key in ("q", "k", "v")})
    apply_custom_layers_to_model(model)
    dora = DoRALayer(
        up=_random(18, 2, seed=1),
        down=_random(2, 4, seed=2),
        dora_scale=torch.full((1, 4), 2.0),
        alpha=None,
        bias=None,
    )
    patch = ModelPatchRaw({"q": FusedInputDoRALayer(dora, ("q", "k", "v"))})
    masked = mask_model_patch(patch, prefix="", name="x", mask_for_key=lambda _key: _Mask(weight_of_region))
    input = _random(1, 3, 4, seed=4)

    def outputs(patches: list[tuple[ModelPatchRaw, float]]) -> torch.Tensor:
        with torch.no_grad(), LayerPatcher.apply_smart_model_patches(model, patches, "", torch.float32):
            return torch.stack([model[key](input) for key in ("q", "k", "v")])

    plain, global_output, regional = outputs([]), outputs([(patch, 0.8)]), outputs([(masked, 0.8)])

    assert not torch.allclose(global_output, plain, atol=1e-2)
    torch.testing.assert_close(regional, global_output if weight_of_region else plain, atol=1e-4, rtol=1e-4)


def test_a_region_forward_leaves_the_tensors_of_the_cached_layer_alone() -> None:
    """A forward moves and casts its copy. Rebinding the cached layer would keep its copy on the device."""
    model = _Model()
    layer = _lora_layer(6, 4, bias=True)
    up, down, bias = layer.up, layer.down, layer.bias
    model.linear.add_patch(RegionMaskedLayerPatch(layer, _Mask(1.0)), 1.0)

    with torch.no_grad():
        model.linear.to(torch.float64)
        model.linear(_random(1, 3, 4).double())

    assert layer.up is up and layer.down is down and layer.bias is bias
