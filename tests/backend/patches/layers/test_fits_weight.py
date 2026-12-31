"""`fits_weight` reads a patch's size from its factors; it has to agree with the update the patch then computes."""

import pytest
import torch

from invokeai.backend.patches.layers.base_layer_patch import BaseLayerPatch
from invokeai.backend.patches.layers.flux_control_lora_layer import FluxControlLoRALayer
from invokeai.backend.patches.layers.full_layer import FullLayer
from invokeai.backend.patches.layers.merged_layer_patch import MergedLayerPatch, Range
from invokeai.backend.patches.layers.norm_layer import NormLayer
from invokeai.backend.patches.layers.swapped_halves_layer_patch import SwappedHalvesLayerPatch
from invokeai.backend.patches.layers.utils import any_lora_layer_from_state_dict

LINEAR = (16, 8)
CONV = (16, 8, 3, 3)


def _layer(**shapes: tuple[int, ...]) -> BaseLayerPatch:
    return any_lora_layer_from_state_dict({k.replace("__", "."): torch.ones(shape) for k, shape in shapes.items()})


def _lora(out_features: int, in_features: int) -> BaseLayerPatch:
    return _layer(lora_up__weight=(out_features, 4), lora_down__weight=(4, in_features))


CASES: dict[str, tuple[BaseLayerPatch, tuple[int, ...]]] = {
    "lora": (_lora(16, 8), LINEAR),
    "lora_fused_ranks": (_layer(lora_up__weight=(16, 4), lora_down__weight=(12, 8)), LINEAR),
    "lora_conv": (_layer(lora_up__weight=(16, 4, 1, 1), lora_down__weight=(4, 8, 3, 3)), CONV),
    "lora_conv_flattened": (_layer(lora_up__weight=(16, 4), lora_down__weight=(4, 72)), CONV),
    "lora_conv_tucker": (
        _layer(lora_up__weight=(16, 4, 1, 1), lora_down__weight=(4, 8, 1, 1), lora_mid__weight=(4, 4, 3, 3)),
        CONV,
    ),
    "loha": (_layer(hada_w1_a=(16, 4), hada_w1_b=(4, 8), hada_w2_a=(16, 4), hada_w2_b=(4, 8)), LINEAR),
    "loha_conv_flattened": (
        _layer(hada_w1_a=(16, 4), hada_w1_b=(4, 72), hada_w2_a=(16, 4), hada_w2_b=(4, 72)),
        CONV,
    ),
    "loha_conv_tucker": (
        _layer(
            hada_w1_a=(4, 16),
            hada_w1_b=(4, 8),
            hada_w2_a=(4, 16),
            hada_w2_b=(4, 8),
            hada_t1=(4, 4, 3, 3),
            hada_t2=(4, 4, 3, 3),
        ),
        CONV,
    ),
    "lokr": (_layer(lokr_w1=(2, 2), lokr_w2=(8, 4)), LINEAR),
    "lokr_factored": (_layer(lokr_w1_a=(2, 1), lokr_w1_b=(1, 2), lokr_w2_a=(8, 3), lokr_w2_b=(3, 4)), LINEAR),
    "lokr_conv": (_layer(lokr_w1=(2, 2), lokr_w2=(8, 4, 3, 3)), CONV),
    "lokr_conv_tucker": (_layer(lokr_w1=(2, 2), lokr_w2_a=(3, 8), lokr_w2_b=(3, 4), lokr_t2=(3, 3, 3, 3)), CONV),
    "dora": (_layer(lora_up__weight=(16, 4), lora_down__weight=(4, 8), dora_scale=(16, 1)), LINEAR),
    "dora_conv": (
        _layer(lora_up__weight=(16, 4, 1, 1), lora_down__weight=(4, 8, 3, 3), dora_scale=(16, 1, 1, 1)),
        CONV,
    ),
    "lokr_with_magnitude": (_layer(lokr_w1=(2, 2), lokr_w2=(8, 4), dora_scale=(16, 1)), LINEAR),
    "full": (FullLayer(torch.ones(LINEAR), bias=None), LINEAR),
    "norm": (NormLayer(torch.ones(16), bias=None), (16,)),
    "swapped_halves": (SwappedHalvesLayerPatch(_lora(16, 8)), LINEAR),
    # A LoRA without the MLP part of a fused projection leaves rows uncovered.
    "merged_ranges": (MergedLayerPatch([_lora(4, 8), _lora(6, 8)], [Range(0, 4), Range(4, 10)]), LINEAR),
    "merged_full": (MergedLayerPatch([_lora(16, 8), _layer(lokr_w1=(2, 2), lokr_w2=(8, 4))], [None, None]), LINEAR),
}


@pytest.mark.parametrize("name", CASES)
def test_fits_weight_agrees_with_the_computed_update(name: str) -> None:
    layer, shape = CASES[name]
    assert layer.fits_weight(torch.Size(shape))
    assert layer.get_parameters({"weight": torch.ones(shape)}, weight=1.0)["weight"].shape == shape

    # The last axis is the inputs of a linear weight, the only axis of a norm and the kernel of a conv.
    wider = (*shape[:-1], shape[-1] * 6)
    assert not layer.fits_weight(torch.Size(wider))
    with pytest.raises(RuntimeError):
        layer.get_parameters({"weight": torch.ones(wider)}, weight=1.0)


def test_a_merged_patch_reaching_past_the_weights_rows_does_not_fit() -> None:
    patch = MergedLayerPatch([_lora(8, 8), _lora(8, 8)], [Range(0, 8), Range(8, 16)])

    assert patch.fits_weight(torch.Size((16, 8)))
    assert not patch.fits_weight(torch.Size((12, 8)))
    assert not patch.fits_weight(torch.Size((8, 8)))


def test_a_flux_control_lora_fits_the_narrower_weight_it_expands() -> None:
    layer = FluxControlLoRALayer(up=torch.ones(16, 4), mid=None, down=torch.ones(4, 16), alpha=None, bias=None)

    assert layer.fits_weight(torch.Size((16, 8)))
