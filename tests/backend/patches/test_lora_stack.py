"""The plain LoRAs of a Linear run as a stack beside its weight (`LoRAStackLayer`): one for all of them, or on a module
in RAM one for each. Region LoRAs are in it with their masks.

Every expected residual is written out as `x @ down.T @ up.T * scale`, times the region's weight of each token, from
values the test keeps itself, and compared with what the patched module adds to its own output.
"""

import itertools
from collections.abc import Callable, Sequence
from functools import partial
from typing import NamedTuple

import gguf
import pytest
import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

from invokeai.backend.anima.regional_lora import ImageGridMask
from invokeai.backend.krea2.regional_lora import TextAsBatchMask
from invokeai.backend.model_manager.load.model_cache.torch_module_autocast.custom_modules.custom_linear import (
    add_lora_stack_,
)
from invokeai.backend.model_manager.load.model_cache.torch_module_autocast.torch_module_autocast import (
    BNB_LINEAR_TYPE_MAPPING,
    apply_custom_layers_to_model,
)
from invokeai.backend.patches.layer_patcher import LayerPatcher
from invokeai.backend.patches.layers.base_layer_patch import BaseLayerPatch
from invokeai.backend.patches.layers.dora_layer import DoRALayer
from invokeai.backend.patches.layers.flux_control_lora_layer import FluxControlLoRALayer
from invokeai.backend.patches.layers.lokr_layer import LoKRLayer
from invokeai.backend.patches.layers.lora_layer import LoRALayer
from invokeai.backend.patches.layers.lora_stack_layer import LoRAStackLayer, LoRAUse, LoRAUses
from invokeai.backend.patches.layers.region_masked_layer_patch import RegionMaskedLayerPatch
from invokeai.backend.patches.model_patch_raw import ModelPatchRaw
from invokeai.backend.patches.region_mask import (
    RegionMask,
    SequenceRegion,
    SequenceTokenMask,
    TokenKind,
    mask_model_patch,
)
from invokeai.backend.quantization.fp8_rowwise import FP8_ROWWISE_WEIGHT_DTYPE, Fp8Linear
from invokeai.backend.quantization.int8_convrot import Int4ConvrotLinear, Int8ConvrotLinear
from invokeai.backend.quantization.nvfp4 import NVFP4Linear
from invokeai.backend.z_image.regional_lora import ZImageTokenMask
from tests.fixtures.quantized_payloads import (
    fused_ggml,
    fused_sdnq,
    nvfp4_signed_tensors,
    quantize_convrot,
    quantize_convrot_int4,
)

IN, OUT = 12, 20

Spec = tuple[BaseLayerPatch, float]


class _LoRA(NamedTuple):
    """One LoRA as its file states it, and the weight the user gave it."""

    up: torch.Tensor
    down: torch.Tensor
    alpha: float | None
    weight: float

    def layer(self) -> LoRALayer:
        return LoRALayer(up=self.up, mid=None, down=self.down, alpha=self.alpha, bias=None)

    def spec(self, mask: RegionMask | None = None) -> Spec:
        return self.layer() if mask is None else RegionMaskedLayerPatch(self.layer(), mask), self.weight

    def residual(self, x: torch.Tensor) -> torch.Tensor:
        scale = self.weight * (1.0 if self.alpha is None else self.alpha / self.down.shape[0])
        return x @ self.down.to(x.dtype).T @ self.up.to(x.dtype).T * scale


def _lora(
    rank: int,
    weight: float,
    alpha: float | None = None,
    *,
    in_features: int = IN,
    out_features: int = OUT,
    dtype: torch.dtype = torch.float64,
) -> _LoRA:
    return _LoRA(
        torch.randn(out_features, rank, dtype=dtype), torch.randn(rank, in_features, dtype=dtype), alpha, weight
    )


@pytest.fixture(autouse=True)
def _seed_without_grad():
    torch.manual_seed(0)
    with torch.no_grad():
        yield


def _model(module: torch.nn.Module) -> torch.nn.Module:
    model = torch.nn.Module()
    model.proj = module
    apply_custom_layers_to_model(model)
    return model


def _linear(dtype: torch.dtype = torch.float64, device: str = "cpu") -> torch.nn.Module:
    return _model(torch.nn.Linear(IN, OUT, dtype=dtype, device=device))


def _apply(
    model: torch.nn.Module,
    specs: list[Spec],
    dtype: torch.dtype = torch.float64,
    *,
    force_sidecar_patching: bool = True,
):
    return LayerPatcher.apply_smart_model_patches(
        model=model,
        patches=[(ModelPatchRaw(layers={"p-proj": layer}), weight) for layer, weight in specs],
        prefix="p-",
        dtype=dtype,
        force_sidecar_patching=force_sidecar_patching,
    )


def _used_once(loras: Sequence[_LoRA], masks: Sequence[RegionMask | None] | None = None) -> LoRAUses:
    return {lora.layer(): [(lora.weight, mask)] for lora, mask in zip(loras, masks or [None] * len(loras), strict=True)}


def _add_one_stack(
    model: torch.nn.Module,
    loras: Sequence[_LoRA],
    dtype: torch.dtype = torch.float64,
    masks: Sequence[RegionMask | None] | None = None,
) -> None:
    """Give the module one stack of all `loras`. The patcher builds it on an accelerator; this one is in RAM, so that its
    values can be checked on any machine."""
    model.proj.add_patch(LoRAStackLayer(_used_once(loras, masks), torch.device("cpu"), dtype), 1.0)


def _stacks(model: torch.nn.Module) -> list[LoRAStackLayer]:
    return [patch for patch, _ in model.proj._patches_and_weights if isinstance(patch, LoRAStackLayer)]


def _residuals(loras: Sequence[_LoRA], x: torch.Tensor) -> torch.Tensor:
    return torch.stack([lora.residual(x) for lora in loras]).sum(dim=0)


# Ranks, weights and alphas all differ, so that no two LoRAs, ranks or scales can stand in for each other.
_DIFFERENT = [(2, 0.7, None), (5, -1.3, 10.0), (3, 0.4, 1.5)]


# --- One stack ------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("count", [1, 2, 3])
def test_loras_of_different_ranks_and_scales_add_the_sum_of_their_residuals(count: int) -> None:
    model = _linear()
    loras = [_lora(*values) for values in _DIFFERENT[:count]]
    x = torch.randn(7, IN, dtype=torch.float64)
    base = model.proj(x)

    _add_one_stack(model, loras)

    # The per-rank scales are float32.
    torch.testing.assert_close(model.proj(x), base + _residuals(loras, x), rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("weights", [(0.5, 0.5, -2.0), (0.5, -2.0, 0.5), (-2.0, 0.5, 0.5)], ids=["aab", "aba", "baa"])
def test_loras_that_share_a_scale_and_one_that_does_not_keep_their_own(weights: tuple[float, float, float]) -> None:
    model = _linear()
    loras = [_lora(rank, weight) for rank, weight in zip((2, 4, 3), weights, strict=True)]
    x = torch.randn(7, IN, dtype=torch.float64)
    base = model.proj(x)

    _add_one_stack(model, loras)

    torch.testing.assert_close(model.proj(x), base + _residuals(loras, x), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("count", [1, 2])
def test_a_scale_too_small_for_half_precision_keeps_its_own(count: int) -> None:
    """Both scales lie halfway between two multiples of fp16's smallest number, over 2% from either. Times a hidden
    state fp16 holds them to 0.2%, but not by themselves, nor multiplied into a factor."""
    linear = torch.nn.Linear(IN, OUT, bias=False, dtype=torch.float16)
    linear.weight.zero_()
    model = _model(linear)
    loras = [_lora(rank, weight * 2**-24, dtype=torch.float16) for rank, weight in [(2, 20.5), (3, 22.5)][:count]]
    x = torch.randn(300, IN, dtype=torch.float16) * 4

    _add_one_stack(model, loras, dtype=torch.float16)
    patched = model.proj(x)

    expected = _residuals(loras, x.double())
    assert patched.dtype == torch.float16
    assert (patched.double() - expected).norm() < 0.005 * expected.norm()


@pytest.mark.parametrize("transposed", [False, True])
@pytest.mark.parametrize("shape", [(), (7,), (2, 7), (2, 3, 7), (2, 3, 1, 7)], ids=lambda shape: f"{len(shape) + 1}d")
def test_an_input_of_any_number_of_dims_gets_the_residual(shape: tuple[int, ...], transposed: bool) -> None:
    model = _linear()
    loras = [_lora(*values) for values in _DIFFERENT]
    x = torch.randn(*shape, IN, dtype=torch.float64)
    if transposed:
        # The same values, with the rows laid out in another order than their dims are in.
        reverse = tuple(reversed(range(x.dim())))
        x = x.permute(reverse).contiguous().permute(reverse)
    base = model.proj(x)

    _add_one_stack(model, loras)
    patched = model.proj(x)

    assert patched.shape == (*shape, OUT)
    torch.testing.assert_close(patched, base + _residuals(loras, x), rtol=1e-6, atol=1e-6)


def test_an_input_wider_than_the_linear_is_cut_to_its_width() -> None:
    model = _linear()
    loras = [_lora(2, 0.7), _lora(3, 0.4)]
    x = torch.randn(7, IN + 5, dtype=torch.float64)
    base = model.proj(x[:, :IN])

    _add_one_stack(model, loras)

    torch.testing.assert_close(model.proj(x), base + _residuals(loras, x[:, :IN]), rtol=1e-6, atol=1e-6)


def _eighths(*shape: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Values that a cast to half precision keeps exactly."""
    return torch.randint(-8, 9, shape).to(dtype) / 8


def test_loras_of_different_dtypes_keep_their_values() -> None:
    """Neither bf16 nor fp16 holds what the other does."""
    model = _linear()
    tiny, large = 2.0**-30, 1 + 2.0**-10
    loras = [
        _LoRA(_eighths(OUT, 2, dtype=torch.bfloat16), _eighths(2, IN, dtype=torch.bfloat16) * tiny, None, 1 / tiny),
        _LoRA(_eighths(OUT, 3, dtype=torch.float16), torch.full((3, IN), large, dtype=torch.float16), None, 0.5),
    ]
    x = torch.randn(7, IN, dtype=torch.float64)
    base = model.proj(x)

    _add_one_stack(model, loras)

    torch.testing.assert_close(model.proj(x), base + _residuals(loras, x), rtol=1e-12, atol=1e-12)


def test_factors_of_a_1x1_convolution_are_read_as_matrices() -> None:
    model = _linear()
    loras = [_lora(2, 0.7), _lora(3, 0.4)]
    conv = loras[0]._replace(up=loras[0].up[:, :, None, None], down=loras[0].down[:, :, None, None])
    x = torch.randn(7, IN, dtype=torch.float64)
    base = model.proj(x)

    _add_one_stack(model, [conv, loras[1]])

    torch.testing.assert_close(model.proj(x), base + _residuals(loras, x), rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("count", [1, 2])
def test_an_output_of_another_dtype_than_the_input_gets_the_residual(count: int) -> None:
    """Under autocast a Linear returns half precision for an fp32 input."""
    model = _linear(torch.float32)
    loras = [_lora(*values, dtype=torch.float32) for values in _DIFFERENT[:count]]
    x = torch.randn(7, IN)
    base = model.proj(x)

    _add_one_stack(model, loras, dtype=torch.float32)
    with torch.autocast("cpu", dtype=torch.float16):
        patched = model.proj(x)

    assert patched.dtype == torch.float16
    torch.testing.assert_close(patched.float(), base + _residuals(loras, x), rtol=1e-2, atol=5e-2)


@pytest.mark.parametrize(
    ("output_dtype", "autocast"),
    [
        # The down matmul returns half precision, the output and the factors are fp32.
        pytest.param(torch.float32, True, id="fp32-output-under-autocast"),
        # Only the output is half precision.
        pytest.param(torch.float16, False, id="fp16-output"),
    ],
)
def test_the_residual_is_added_to_an_output_that_the_up_matmul_cannot_write_to(
    output_dtype: torch.dtype, autocast: bool
) -> None:
    loras = [_lora(*values, dtype=torch.float32) for values in _DIFFERENT]
    stack = LoRAStackLayer(_used_once(loras), torch.device("cpu"), torch.float32)
    x = torch.randn(7, IN)
    base = torch.randn(7, OUT)
    output = base.to(output_dtype, copy=True)

    with torch.autocast("cpu", dtype=torch.float16, enabled=autocast):
        add_lora_stack_(output, x, stack)

    assert output.dtype == output_dtype
    torch.testing.assert_close(output.float(), base + _residuals(loras, x), rtol=1e-2, atol=5e-2)


# --- What the patcher stacks ----------------------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32], ids=["no-cast", "cast"])
def test_loras_on_a_module_in_ram_get_a_stack_each(dtype: torch.dtype) -> None:
    """Joined they would be a second copy in RAM. By themselves they are the model cache's own tensors, unless the
    compute dtype is another one."""
    model = _linear()
    loras = [_lora(*values, dtype=dtype) for values in _DIFFERENT]
    x = torch.randn(7, IN, dtype=torch.float64)
    base = model.proj(x)

    with _apply(model, [lora.spec() for lora in loras]):
        patched = model.proj(x)
        stacks = _stacks(model)
        assert len(stacks) == model.proj.get_num_patches() == 3
        for lora, stack in zip(loras, stacks, strict=True):
            for factor, cached in ((stack.up, lora.up), (stack.down, lora.down)):
                shared = factor.untyped_storage().data_ptr() == cached.untyped_storage().data_ptr()
                assert shared == (dtype == torch.float64)

    torch.testing.assert_close(patched, base + _residuals(loras, x), rtol=1e-6, atol=1e-6)


def test_loras_on_a_module_elsewhere_get_one_stack() -> None:
    """ "meta" stands in for an accelerator: it has the devices and shapes, but no values."""
    model = _linear(torch.float32, device="meta")
    loras = [_lora(*values, dtype=torch.float16) for values in _DIFFERENT]
    mask = _LAYOUTS["image-tokens"].mask(_region(0))
    specs = [loras[0].spec(), loras[1].spec(mask), loras[2].spec()]
    cached = [_Cached(layer) for layer in (specs[0][0], specs[1][0].layer, specs[2][0])]
    lokr, _ = _lokr(0.5)

    with _apply(model, [specs[0], lokr, *specs[1:]], dtype=torch.float32):
        [stack] = _stacks(model)
        assert model.proj.get_num_patches() == 2
        assert stack.up.shape == (OUT, 10) and stack.down.shape == (10, IN) and stack.rank_scales.shape == (10,)
        for tensor in (stack.up, stack.down, stack.rank_scales):
            assert tensor.device.type == "meta" and tensor.dtype == torch.float32
        assert stack.masks == [(mask, 2, 7)]
        for layer in cached:
            layer.assert_untouched()

    assert model.proj.get_num_patches() == 0


class _MatricesOnMeta(TorchDispatchMode):
    """Records the shape of every matrix that is given memory of its own on "meta"."""

    def __init__(self) -> None:
        super().__init__()
        self.shapes: list[tuple[int, ...]] = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        # By the storage object: an address tells nothing on "meta", where every one is 0.
        given = {t.untyped_storage()._cdata for t in tree_leaves((args, kwargs)) if isinstance(t, torch.Tensor)}
        for tensor in (t for t in tree_leaves(out) if isinstance(t, torch.Tensor)):
            if tensor.device.type == "meta" and tensor.ndim == 2 and tensor.untyped_storage()._cdata not in given:
                self.shapes.append(tuple(tensor.shape))
        return out


def test_the_loras_of_one_stack_are_moved_in_one_piece() -> None:
    """A copy of each LoRA on the way would leave holes in an accelerator's memory."""
    model = _linear(torch.float32, device="meta")
    specs = [_lora(*values, dtype=torch.float32).spec() for values in _DIFFERENT]

    with _MatricesOnMeta() as created, _apply(model, specs, dtype=torch.float32):
        pass

    assert sorted(created.shapes) == [(10, IN), (OUT, 10)]


def test_a_lora_used_several_times_is_held_once() -> None:
    """In several regions and everywhere, it takes no more of an accelerator's memory than in one place."""
    model = _linear(torch.float32, device="meta")
    layer, other = (_lora(*values, dtype=torch.float32).layer() for values in _DIFFERENT[:2])

    def in_region(index: int) -> BaseLayerPatch:
        # As the denoise nodes do, from the one patch in the model cache.
        mask = _LAYOUTS["image-tokens"].mask(_region(index))
        cached = ModelPatchRaw(layers={"p-proj": layer})
        return mask_model_patch(cached, prefix="p-", name="x", mask_for_key=lambda _: mask).layers["p-proj"]

    specs = [(in_region(0), 0.7), (other, 1.0), (in_region(1), 0.4), (layer, -1.3)]
    with _MatricesOnMeta() as created, _apply(model, specs, dtype=torch.float32):
        assert model.proj.get_num_patches() == 1

    # Ranks 2 and 5.
    assert sorted(created.shapes) == [(7, IN), (OUT, 7)]


# --- Beside patches that do not go into the stack -------------------------------------------------------------------


def _lokr(weight: float) -> tuple[Spec, Callable[[torch.Tensor], torch.Tensor]]:
    w1, w2 = torch.randn(2, 2, dtype=torch.float64), torch.randn(OUT // 2, IN // 2, dtype=torch.float64)
    layer = LoKRLayer(w1=w1, w1_a=None, w1_b=None, w2=w2, w2_a=None, w2_b=None, t2=None, alpha=None, bias=None)
    return (layer, weight), lambda x: x[:, :IN] @ torch.kron(w1, w2).T * weight


def _dora(weight: float, base_weight: torch.Tensor) -> tuple[Spec, Callable[[torch.Tensor], torch.Tensor]]:
    up, down = torch.randn(OUT, 2, dtype=torch.float64), torch.randn(2, IN, dtype=torch.float64)
    magnitude = torch.rand(OUT, 1, dtype=torch.float64) + 1
    layer = DoRALayer(up=up, down=down, dora_scale=magnitude, alpha=None, bias=None, magnitude_is_out_dim=True)
    # From the paper: m * (W + dW) / ||W + dW|| - W.
    direction = base_weight + up @ down
    delta = magnitude * direction / (direction**2).sum(dim=1, keepdim=True).sqrt() - base_weight
    return (layer, weight), lambda x: x[:, :IN] @ delta.T * weight


def _control(weight: float, wide: int) -> tuple[Spec, Callable[[torch.Tensor], torch.Tensor]]:
    up, down = torch.randn(OUT, 2, dtype=torch.float64), torch.randn(2, wide, dtype=torch.float64)
    layer = FluxControlLoRALayer(up=up, mid=None, down=down, alpha=None, bias=None)
    return (layer, weight), lambda x: x @ down.T @ up.T * weight


def _low_rank_but_not_plain(kind: str, weight: float) -> tuple[Spec, Callable[[torch.Tensor], torch.Tensor]]:
    """A `LoRALayer` that is more than `up @ down`."""
    up, down = torch.randn(OUT, 2, dtype=torch.float64), torch.randn(2, IN, dtype=torch.float64)
    if kind == "bias":
        bias = torch.randn(OUT, dtype=torch.float64)
        layer = LoRALayer(up=up, mid=None, down=down, alpha=None, bias=bias)
        return (layer, weight), lambda x: (x[:, :IN] @ down.T @ up.T + bias) * weight
    if kind == "mid":
        mid = torch.randn(2, 2, dtype=torch.float64)
        layer = LoRALayer(up=up, mid=mid, down=down, alpha=None, bias=None)
        return (layer, weight), lambda x: x[:, :IN] @ down.T @ mid.T @ up.T * weight
    # Twice the rank in the down: `fuse_weights` applies the up to each half and sums.
    down = torch.randn(4, IN, dtype=torch.float64)
    layer = LoRALayer(up=up, mid=None, down=down, alpha=None, bias=None)
    return (layer, weight), lambda x: x[:, :IN] @ (down[:2] + down[2:]).T @ up.T * weight


def _unstacked(kind: str, model: torch.nn.Module) -> tuple[Spec, Callable[[torch.Tensor], torch.Tensor]]:
    """A patch that does not go into the stack, and the residual it adds."""
    if kind == "lokr":
        return _lokr(0.6)
    if kind == "dora":
        return _dora(0.6, model.proj.weight)
    if kind == "control":
        return _control(0.6, IN + 4)
    return _low_rank_but_not_plain(kind, 0.6)


@pytest.mark.parametrize("kind", ["lokr", "dora", "control", "bias", "mid", "unequal-ranks"])
def test_a_stack_and_another_patch_on_one_module_each_add_their_own_residual(kind: str) -> None:
    model = _linear()
    loras = [_lora(*values) for values in _DIFFERENT[:2]]
    # Only a Control LoRA reads past the Linear's own width.
    x = torch.randn(7, IN + 4 if kind == "control" else IN, dtype=torch.float64)
    spec, residual = _unstacked(kind, model)
    expected = model.proj(x[:, :IN]) + _residuals(loras, x[:, :IN]) + residual(x)

    with _apply(model, [loras[0].spec(), spec, loras[1].spec()]):
        patched = model.proj(x)
        assert len(_stacks(model)) == 2 and model.proj.get_num_patches() == 3

    torch.testing.assert_close(patched, expected, rtol=1e-6, atol=1e-6)


def test_the_order_of_the_patches_does_not_change_the_output() -> None:
    model = _linear()
    lokr, lokr_residual = _lokr(0.6)
    loras = [_lora(*values) for values in _DIFFERENT]
    x = torch.randn(7, IN, dtype=torch.float64)
    expected = model.proj(x) + _residuals(loras, x) + lokr_residual(x)

    for specs in itertools.permutations([lokr, *(lora.spec() for lora in loras)]):
        with _apply(model, list(specs)):
            torch.testing.assert_close(model.proj(x), expected, rtol=1e-6, atol=1e-6)


def test_loras_on_a_convolution_are_patched_one_by_one() -> None:
    model = _model(torch.nn.Conv2d(3, 5, 1, bias=False, dtype=torch.float64))
    loras = [_lora(2, 0.7, in_features=3, out_features=5), _lora(4, -0.4, in_features=3, out_features=5)]
    x = torch.randn(1, 3, 4, 6, dtype=torch.float64)
    delta = sum(lora.weight * lora.up @ lora.down for lora in loras)
    expected = F.conv2d(x, model.proj.weight + delta[:, :, None, None])

    with _apply(model, [lora.spec() for lora in loras]):
        patched = model.proj(x)
        assert _stacks(model) == [] and model.proj.get_num_patches() == 2

    torch.testing.assert_close(patched, expected)


# --- Region LoRAs ---------------------------------------------------------------------------------------------------

# Two regions that overlap and have soft borders: a weight for each token of a 2x3 grid, and for each of 3 text tokens.
_IMAGE_WEIGHTS = ([1.0, 0.25, 0.0, 1.0, 0.0, 0.5], [0.0, 1.0, 1.0, 0.0, 0.75, 0.0])
_TEXT_WEIGHTS = ([1.0, 0.0, 0.5], [0.0, 1.0, 0.25])


class _Layout(NamedTuple):
    """How a module lays out its tokens: the mask its model family gives it, the shape of its input without the
    features, and the weight of each token from those of the image and the text."""

    mask: Callable[[SequenceRegion], RegionMask]
    shape: tuple[int, ...]
    weights: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


_LAYOUTS = {
    "image-tokens": _Layout(
        lambda region: SequenceTokenMask(region, TokenKind.IMAGE), (2, 6), lambda image, text: image.reshape(1, 6, 1)
    ),
    "joint-tokens": _Layout(
        lambda region: SequenceTokenMask(region, TokenKind.JOINT),
        (2, 9),
        lambda image, text: torch.cat([text, image]).reshape(1, 9, 1),
    ),
    "anima-grid": _Layout(ImageGridMask, (2, 1, 2, 3), lambda image, text: image.reshape(1, 1, 2, 3, 1)),
    # Two samples, whose text tokens are batch rows of 4 encoder layers each.
    "krea2-text-rows": _Layout(TextAsBatchMask, (6, 4), lambda image, text: text.repeat(2).reshape(6, 1, 1)),
    # Both streams are padded to 32 tokens, and the padding is in no region that leaves out a part of the image.
    "z-image-streams": _Layout(
        partial(ZImageTokenMask, streams=(TokenKind.IMAGE, TokenKind.TEXT)),
        (2, 64),
        lambda image, text: torch.cat([image, torch.zeros(26), text, torch.zeros(29)]).reshape(1, 64, 1),
    ),
}


def _region(index: int) -> SequenceRegion:
    region = SequenceRegion(torch.tensor(_IMAGE_WEIGHTS[index]))
    region.set_text_weights(torch.tensor(_TEXT_WEIGHTS[index]))
    return region


@pytest.mark.parametrize("layout", _LAYOUTS.values(), ids=_LAYOUTS)
def test_two_region_loras_and_a_global_one_each_add_their_residual_to_their_own_tokens(layout: _Layout) -> None:
    model = _linear()
    everywhere, *regional = [_lora(*values) for values in _DIFFERENT]
    x = torch.randn(*layout.shape, IN, dtype=torch.float64)
    expected = model.proj(x) + everywhere.residual(x)
    for lora, image, text in zip(regional, _IMAGE_WEIGHTS, _TEXT_WEIGHTS, strict=True):
        expected += lora.residual(x) * layout.weights(torch.tensor(image), torch.tensor(text))
    masked = [(everywhere, None), *((lora, layout.mask(_region(i))) for i, lora in enumerate(regional))]

    # In every order, so that each of them has each place in the stack and each neighbour.
    for order in itertools.permutations(masked):
        with _apply(model, [lora.spec(mask) for lora, mask in order]):
            torch.testing.assert_close(model.proj(x), expected, rtol=1e-6, atol=1e-6)
            assert len(_stacks(model)) == model.proj.get_num_patches() == 3
        _add_one_stack(model, [lora for lora, _ in order], masks=[mask for _, mask in order])
        torch.testing.assert_close(model.proj(x), expected, rtol=1e-6, atol=1e-6)
        model.proj.clear_patches()


@pytest.mark.parametrize(
    "places",
    [(None, 0), (0, 1), (None, 0, 1), (None, None)],
    ids=["everywhere-and-region", "two-regions", "everywhere-and-two-regions", "everywhere-twice"],
)
def test_every_use_of_one_lora_adds_its_residual_to_its_own_tokens(places: tuple[int | None, ...]) -> None:
    """Everywhere (None) and in two regions that overlap, with another weight in each place. A second LoRA shares one of
    the regions."""
    layout = _LAYOUTS["joint-tokens"]
    model = _linear()
    other, lora = [_lora(*values) for values in _DIFFERENT[:2]]
    other_layer, layer = other.layer(), lora.layer()
    masks = [layout.mask(_region(index)) for index in (0, 1)]
    token_weights = [
        layout.weights(torch.tensor(image), torch.tensor(text))
        for image, text in zip(_IMAGE_WEIGHTS, _TEXT_WEIGHTS, strict=True)
    ]
    x = torch.randn(*layout.shape, IN, dtype=torch.float64)
    applied: list[tuple[LoRALayer, LoRAUse]] = [(other_layer, (other.weight, masks[0]))]
    expected = model.proj(x) + other.residual(x) * token_weights[0]
    for place, weight in zip(places, (0.7, -1.3, 0.4)[: len(places)], strict=True):
        applied.append((layer, (weight, None if place is None else masks[place])))
        expected += lora._replace(weight=weight).residual(x) * (1.0 if place is None else token_weights[place])

    for order in itertools.permutations(applied):
        specs = [
            (used if mask is None else RegionMaskedLayerPatch(used, mask), weight) for used, (weight, mask) in order
        ]
        with _apply(model, specs):
            torch.testing.assert_close(model.proj(x), expected, rtol=1e-6, atol=1e-6)
            # In RAM every LoRA has its own stack, which shares the cached tensors.
            held = [stack.up.untyped_storage().data_ptr() for stack in _stacks(model)]
            assert sorted(held) == sorted(used.up.untyped_storage().data_ptr() for used in (other_layer, layer))
            assert model.proj.get_num_patches() == 2

        joined: dict[LoRALayer, list[LoRAUse]] = {}
        for used, use in order:
            joined.setdefault(used, []).append(use)
        model.proj.add_patch(LoRAStackLayer(joined, torch.device("cpu"), torch.float64), 1.0)
        torch.testing.assert_close(model.proj(x), expected, rtol=1e-6, atol=1e-6)
        model.proj.clear_patches()


@pytest.mark.parametrize("also_everywhere", [False, True])
@pytest.mark.parametrize("name", ["joint-tokens", "krea2-text-rows", "z-image-streams"])
def test_the_text_weights_of_each_pass_reach_its_forward(name: str, also_everywhere: bool) -> None:
    """One denoise sets them before every transformer pass, while the LoRAs stay applied."""
    layout = _LAYOUTS[name]
    model = _linear()
    everywhere, regional = [_lora(*values) for values in _DIFFERENT[:2]]
    region, image = _region(0), torch.tensor(_IMAGE_WEIGHTS[0])
    x = torch.randn(*layout.shape, IN, dtype=torch.float64)
    base = model.proj(x) + everywhere.residual(x)
    uses: list[LoRAUse] = [(regional.weight, layout.mask(region))]
    if also_everywhere:
        uses.append((0.4, None))
        base += regional._replace(weight=0.4).residual(x)

    loras = {everywhere.layer(): [(everywhere.weight, None)], regional.layer(): uses}
    model.proj.add_patch(LoRAStackLayer(loras, torch.device("cpu"), torch.float64), 1.0)
    for weights in (*_TEXT_WEIGHTS, _TEXT_WEIGHTS[0]):
        text = torch.tensor(weights)
        region.set_text_weights(text)
        expected = base + regional.residual(x) * layout.weights(image, text)
        torch.testing.assert_close(model.proj(x), expected, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("in_region", [False, True], ids=["global-partner", "region-partner"])
@pytest.mark.parametrize("kind", ["lokr", "dora", "bias", "mid", "unequal-ranks"])
def test_a_region_lora_in_a_stack_and_a_patch_beside_it_keep_to_their_own_tokens(kind: str, in_region: bool) -> None:
    model = _linear()
    layout = _LAYOUTS["image-tokens"]
    everywhere, regional = [_lora(*values) for values in _DIFFERENT[:2]]
    (partner, partner_weight), partner_residual = _unstacked(kind, model)
    mine, others = (torch.tensor(weights).reshape(1, 6, 1) for weights in _IMAGE_WEIGHTS)
    x = torch.randn(*layout.shape, IN, dtype=torch.float64)
    expected = model.proj(x) + everywhere.residual(x) + regional.residual(x) * mine
    # Row by row: the residuals of these helpers are written for a matrix.
    expected += torch.stack([partner_residual(sample) for sample in x]) * (others if in_region else 1.0)
    if in_region:
        partner = RegionMaskedLayerPatch(partner, layout.mask(_region(1)))

    with _apply(model, [regional.spec(layout.mask(_region(0))), (partner, partner_weight), everywhere.spec()]):
        patched = model.proj(x)
        assert len(_stacks(model)) == 2 and model.proj.get_num_patches() == 3

    torch.testing.assert_close(patched, expected, rtol=1e-6, atol=1e-6)


def test_a_region_lora_keeps_its_tokens_where_the_stack_cannot_add_in_place() -> None:
    """Under autocast the output has another dtype than the factors."""
    model = _linear(torch.float32)
    everywhere, regional = [_lora(*values, dtype=torch.float32) for values in _DIFFERENT[:2]]
    layout = _LAYOUTS["image-tokens"]
    x = torch.randn(*layout.shape, IN)
    weights = torch.tensor(_IMAGE_WEIGHTS[0]).reshape(1, 6, 1)
    expected = model.proj(x) + everywhere.residual(x) + regional.residual(x) * weights

    _add_one_stack(model, [everywhere, regional], torch.float32, [None, layout.mask(_region(0))])
    with torch.autocast("cpu", dtype=torch.float16):
        patched = model.proj(x)

    assert patched.dtype == torch.float16
    torch.testing.assert_close(patched.float(), expected, rtol=1e-2, atol=5e-2)


@pytest.mark.parametrize("region_first", [False, True])
def test_a_global_lora_is_merged_before_a_region_lora_and_stacked_after_one(
    region_first: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On an accelerator a module with sidecar patches gets every further LoRA as one, even while the stack that the
    first ones go into is still to be built."""
    monkeypatch.setattr(LayerPatcher, "_is_any_part_of_layer_on_cpu", staticmethod(lambda _: False))
    model = _linear()
    everywhere, regional = [_lora(*values) for values in _DIFFERENT[:2]]
    layout = _LAYOUTS["image-tokens"]
    x = torch.randn(*layout.shape, IN, dtype=torch.float64)
    expected = model.proj(x) + everywhere.residual(x)
    expected += regional.residual(x) * torch.tensor(_IMAGE_WEIGHTS[0]).reshape(1, 6, 1)
    weight = model.proj.weight.clone()
    specs = [everywhere.spec(), regional.spec(layout.mask(_region(0)))]

    with _apply(model, specs[::-1] if region_first else specs, force_sidecar_patching=False):
        assert len(_stacks(model)) == (2 if region_first else 1)
        assert torch.equal(model.proj.weight, weight) == region_first
        torch.testing.assert_close(model.proj(x), expected, rtol=1e-6, atol=1e-6)

    assert torch.equal(model.proj.weight, weight)


# --- Every Linear wrapper -------------------------------------------------------------------------------------------


def _bnb(kind: str) -> torch.nn.Module:
    bnb = pytest.importorskip("bitsandbytes")
    weight = torch.randn(64, 64)
    try:
        # Moving the module is what quantizes the weight.
        if kind == "int8":
            module = bnb.nn.Linear8bitLt(64, 64, bias=False, has_fp16_weights=False)
            module.weight = bnb.nn.Int8Params(weight, requires_grad=False, has_fp16_weights=False)
        else:
            module = bnb.nn.Linear4bit(64, 64, bias=False, compute_dtype=torch.float32, quant_type="nf4")
            module.weight = bnb.nn.Params4bit(weight, requires_grad=False, quant_type="nf4")
        module = module.to("cpu")
    except (NotImplementedError, RuntimeError) as exc:
        pytest.skip(f"bitsandbytes {bnb.__version__} cannot quantize {kind} on the CPU: {exc}")
    model = torch.nn.Module()
    model.proj = module
    apply_custom_layers_to_model(model, type_mapping=BNB_LINEAR_TYPE_MAPPING)
    return model


def _tensor_subclass_linear(weight: torch.Tensor) -> torch.nn.Module:
    linear = torch.nn.Linear(weight.shape[1], weight.shape[0], bias=False, device="meta")
    linear.weight = torch.nn.Parameter(weight, requires_grad=False)
    return _model(linear)


def _fp8_stored_linear() -> torch.nn.Module:
    return _tensor_subclass_linear(torch.randn(OUT, IN).to(torch.float8_e4m3fn))


def _int8_convrot() -> torch.nn.Module:
    payload = quantize_convrot(torch.randn(OUT, 16), group_size=4)
    return _model(Int8ConvrotLinear(payload.codes, payload.scale, convrot=True, group_size=4))


def _int4_convrot() -> torch.nn.Module:
    payload = quantize_convrot_int4(torch.randn(OUT, 256))
    return _model(Int4ConvrotLinear(payload.packed, payload.scale, convrot=True))


def _nvfp4() -> torch.nn.Module:
    tensors, _ = nvfp4_signed_tensors("p", torch.rand(128, 64) > 0.5)
    return _model(NVFP4Linear(tensors["p.weight"], tensors["p.weight_scale"], tensors["p.weight_scale_2"]))


def _fp8_rowwise() -> torch.nn.Module:
    module = Fp8Linear(IN, OUT, bias=False, compute_dtype=torch.float32)
    module.weight = torch.randn(OUT, IN).to(FP8_ROWWISE_WEIGHT_DTYPE)
    module.weight_scale = torch.rand(OUT) + 0.5
    return _model(module)


_WRAPPERS: dict[str, Callable[[], torch.nn.Module]] = {
    "dense": lambda: _linear(torch.float32),
    "fp8_storage": _fp8_stored_linear,
    "gguf": lambda: _tensor_subclass_linear(fused_ggml(gguf.GGMLQuantizationType.Q8_0)),
    "sdnq": lambda: _tensor_subclass_linear(fused_sdnq("int8_sym_channel")),
    "int8_convrot": _int8_convrot,
    "int4_convrot": _int4_convrot,
    "nvfp4": _nvfp4,
    "fp8_rowwise": _fp8_rowwise,
    "bnb_int8": lambda: _bnb("int8"),
    "bnb_nf4": lambda: _bnb("nf4"),
}


@pytest.mark.parametrize("name", _WRAPPERS)
def test_every_linear_wrapper_runs_a_stack(name: str) -> None:
    model = _WRAPPERS[name]()
    size = {"in_features": model.proj.in_features, "out_features": model.proj.out_features}
    *loras, regional = [_lora(*values, **size, dtype=torch.float32) for values in _DIFFERENT]
    # Every wrapper returns its rows as one block, whatever order the input's are laid out in.
    x = torch.randn(6, 2, model.proj.in_features).transpose(0, 1)
    mask = _LAYOUTS["image-tokens"].mask(_region(0))
    base = model.proj(x)

    with _apply(model, [*(lora.spec() for lora in loras), regional.spec(mask)], dtype=torch.float32):
        one_by_one = model.proj(x)
        assert len(_stacks(model)) == model.proj.get_num_patches() == 3
    assert torch.equal(model.proj(x), base)
    _add_one_stack(model, [*loras, regional], torch.float32, [None, None, mask])
    joined = model.proj(x)

    residual = _residuals(loras, x.double())
    residual += regional.residual(x.double()) * torch.tensor(_IMAGE_WEIGHTS[0]).reshape(1, 6, 1)
    # Rounding of the sum in float32, whose size the base output sets (an SDNQ weight of the fixture reaches 100).
    for patched in (one_by_one, joined):
        error = (patched.double() - base.double() - residual).norm()
        assert error < 1e-5 * (residual.norm() + base.double().norm())
    assert residual.norm() > 1e-2 * base.double().norm()


# --- Devices and dtypes ---------------------------------------------------------------------------------------------


_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available.")
_mps = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS is not available.")


_every_device = pytest.mark.parametrize(
    ("device", "dtype", "fp16_accumulation"),
    [
        # The half precisions are left to the accelerators: a bf16 matmul on the CPU is not safe everywhere.
        pytest.param("cpu", torch.float32, False, id="cpu"),
        pytest.param("mps", torch.bfloat16, False, marks=_mps, id="mps-bf16"),
        pytest.param("cuda", torch.bfloat16, False, marks=_cuda, id="cuda-bf16"),
        pytest.param("cuda", torch.float16, False, marks=_cuda, id="cuda-fp16"),
        pytest.param("cuda", torch.float16, True, marks=_cuda, id="cuda-fp16-accumulation"),
    ],
)


@pytest.mark.parametrize("shape", [(2, 300), (1,), (1, 1)], ids=["many-rows", "one-row", "one-row-3d"])
@_every_device
def test_two_loras_add_their_residual_on_every_device(
    device: str, dtype: torch.dtype, fp16_accumulation: bool, shape: tuple[int, ...], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A single row takes another kernel than many, and a kernel may round a scale handed to it."""
    if fp16_accumulation:
        monkeypatch.setattr(torch.backends.cuda.matmul, "allow_fp16_accumulation", True)
    linear = torch.nn.Linear(IN, OUT, bias=False, dtype=dtype)
    weight = linear.weight.clone()
    model = _model(linear.to(device))
    # Scales of 0.5213 and half of it. Rounding them makes both LoRAs 0.34% weaker in bf16 and 0.035% stronger in fp16.
    loras = [_lora(4, 0.5213, dtype=dtype), _lora(3, 0.5213, 1.5, dtype=dtype)]
    x = torch.randn(*shape, IN, dtype=dtype)

    with _apply(model, [lora.spec() for lora in loras], dtype=dtype):
        patched = model.proj(x.to(device))
        assert len(_stacks(model)) == model.proj.get_num_patches() == (2 if device == "cpu" else 1)

    assert patched.device.type == device and patched.dtype == dtype and patched.shape == (*shape, OUT)
    residual = _residuals(loras, x.double())
    added = patched.cpu().double() - x.double() @ weight.double().T
    assert (added - residual).norm() < 0.01 * residual.norm()
    if shape == (2, 300):
        # How strong the LoRAs are as a whole: the rounding of single values averages out.
        strength = (added * residual).sum() / residual.square().sum()
        assert abs(strength - 1) < (1e-3 if dtype == torch.bfloat16 else 2e-4)


@_every_device
def test_the_uses_of_one_lora_add_up_to_its_strength_on_every_device(
    device: str, dtype: torch.dtype, fp16_accumulation: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """To 0.5213, everywhere and in a region that is the whole image: see above for what rounding it does."""
    if fp16_accumulation:
        monkeypatch.setattr(torch.backends.cuda.matmul, "allow_fp16_accumulation", True)
    linear = torch.nn.Linear(IN, OUT, bias=False, dtype=dtype)
    weight = linear.weight.clone()
    model = _model(linear.to(device))
    lora = _lora(4, 0.5213, dtype=dtype)
    layer = lora.layer()
    region = RegionMaskedLayerPatch(layer, SequenceTokenMask(SequenceRegion(torch.ones(300)), TokenKind.IMAGE))
    x = torch.randn(2, 300, IN, dtype=dtype)

    with _apply(model, [(layer, 0.3), (region, 0.2213)], dtype=dtype):
        patched = model.proj(x.to(device))
        assert len(_stacks(model)) == model.proj.get_num_patches() == 1

    residual = lora.residual(x.double())
    added = patched.cpu().double() - x.double() @ weight.double().T
    strength = (added * residual).sum() / residual.square().sum()
    assert abs(strength - 1) < (1e-3 if dtype == torch.bfloat16 else 2e-4)


def test_an_fp32_module_in_a_bf16_model_gets_an_fp32_residual() -> None:
    model = _linear(torch.float32)
    loras = [_LoRA(_eighths(OUT, 2), _eighths(2, IN), None, 0.7), _LoRA(_eighths(OUT, 3), _eighths(3, IN), None, -0.4)]
    x = torch.randn(7, IN)
    base = model.proj(x)

    with _apply(model, [lora.spec() for lora in loras], dtype=torch.bfloat16):
        patched = model.proj(x)
        assert {tensor.dtype for stack in _stacks(model) for tensor in (stack.up, stack.down)} == {torch.bfloat16}

    assert patched.dtype == torch.float32
    torch.testing.assert_close(patched, base + _residuals(loras, x), rtol=1e-5, atol=1e-5)


class _OneDevice(TorchDispatchMode):
    """Fails an operation that reads tensors of two devices, other than to copy from one to the other. An accelerator
    refuses it by itself, "meta" does not."""

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        devices = {leaf.device.type for leaf in tree_leaves((args, kwargs)) if isinstance(leaf, torch.Tensor)}
        assert len(devices) < 2 or func.overloadpacket in (torch.ops.aten.copy_, torch.ops.aten._to_copy), func
        return func(*args, **(kwargs or {}))


@pytest.mark.parametrize("device", ["meta", pytest.param("cuda", marks=_cuda)])
def test_a_stack_in_ram_follows_the_input_and_stays_where_it_is(device: str) -> None:
    """Partial loading leaves the module in RAM, and its stacks with it. A mask comes to the input's device too."""
    model = _linear(torch.float32)
    model.proj.set_device_autocasting_enabled(True)
    *loras, regional = [_lora(*values, dtype=torch.float32) for values in _DIFFERENT]
    x = torch.randn(1, 6, IN)
    base = model.proj(x)
    residual = _residuals(loras, x) + regional.residual(x) * torch.tensor(_IMAGE_WEIGHTS[0]).reshape(1, 6, 1)
    mask = _LAYOUTS["image-tokens"].mask(_region(0))

    with _apply(model, [*(lora.spec() for lora in loras), regional.spec(mask)], dtype=torch.float32):
        before = [(stack.up, stack.down, stack.rank_scales) for stack in _stacks(model)]
        with _OneDevice():
            patched = model.proj(x.to(device))
        after = [(stack.up, stack.down, stack.rank_scales) for stack in _stacks(model)]
        for now, then in zip(after, before, strict=True):
            assert all(a is b and a.device.type == "cpu" for a, b in zip(now, then, strict=True))

    assert patched.device.type == device and patched.shape == base.shape
    if device != "meta":
        torch.testing.assert_close(patched.cpu(), base + residual, rtol=1e-4, atol=1e-4)


# --- Scopes ---------------------------------------------------------------------------------------------------------


class _Cached:
    """A cached LoRA layer's tensors, to tell whether they were replaced or written to."""

    def __init__(self, layer: BaseLayerPatch) -> None:
        self._layer = layer
        self._tensors = {name: value for name, value in vars(layer).items() if isinstance(value, torch.Tensor)}
        self._values = {name: value.clone() for name, value in self._tensors.items()}

    def assert_untouched(self) -> None:
        for name, tensor in self._tensors.items():
            assert getattr(self._layer, name) is tensor, name
            assert torch.equal(tensor, self._values[name]), name


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32], ids=["no-cast", "cast"])
@pytest.mark.parametrize("count", [1, 2])
@pytest.mark.parametrize("fail", [False, True], ids=["ok", "error"])
@pytest.mark.parametrize("in_region", [False, True], ids=["global", "region"])
def test_a_scope_neither_replaces_nor_writes_to_the_cached_tensors(
    count: int, dtype: torch.dtype, fail: bool, in_region: bool
) -> None:
    """Without a cast, the stacks hold the LoRAs' own memory."""
    model = _linear()
    mask = _LAYOUTS["image-tokens"].mask(_region(0)) if in_region else None
    specs = [_lora(*values, dtype=dtype).spec(mask) for values in _DIFFERENT[:count]]
    lokr, _ = _lokr(0.5)
    cached = [_Cached(layer.layer if in_region else layer) for layer, _ in specs] + [_Cached(lokr[0])]
    x = torch.randn(1, 6, IN, dtype=torch.float64)
    base = model.proj(x)

    try:
        with _apply(model, [*specs, lokr]):
            for _ in range(2):
                model.proj(x)
            for lora in cached[:count]:
                lora.assert_untouched()
            if fail:
                raise InterruptedError
    except InterruptedError:
        pass

    for layer in cached:
        layer.assert_untouched()
    assert model.proj.get_num_patches() == 0
    assert torch.equal(model.proj(x), base)


@pytest.mark.parametrize(
    ("widths", "message"),
    [
        ({"in_features": IN + 1}, f"'proj' has {IN + 1} inputs and {OUT} outputs, but the module has {IN} and {OUT}"),
        ({"out_features": OUT - 1}, f"'proj' has {IN} inputs and {OUT - 1} outputs, but the module has {IN} and {OUT}"),
    ],
    ids=["inputs", "outputs"],
)
def test_a_lora_of_another_width_is_named_and_leaves_the_module_unpatched(widths: dict[str, int], message: str) -> None:
    model = _linear()
    lokr, _ = _lokr(0.5)
    specs = [lokr, _lora(2, 0.7).spec(), _lora(3, 0.4, **widths).spec()]
    cached = [_Cached(layer) for layer, _ in specs]
    x = torch.randn(7, IN, dtype=torch.float64)
    base = model.proj(x)

    with pytest.raises(ValueError, match=message), _apply(model, specs):
        pytest.fail("a LoRA of another width must not reach inference")

    for layer in cached:
        layer.assert_untouched()
    assert model.proj.get_num_patches() == 0
    assert torch.equal(model.proj(x), base)


def test_a_stack_that_cannot_be_built_leaves_the_module_unpatched() -> None:
    """The stacks come after every other patch, so all of them are on the module by then."""
    model = _linear()
    lokr, _ = _lokr(0.5)
    lora = _lora(2, 0.7)
    # No values to copy: a stand-in for a device that runs out of memory.
    without_values = lora._replace(up=lora.up.to("meta")).spec()
    specs = [lokr, lora.spec()]
    cached = [_Cached(layer) for layer, _ in specs]
    x = torch.randn(7, IN, dtype=torch.float64)
    base = model.proj(x)

    with pytest.raises(NotImplementedError), _apply(model, [*specs, without_values]):
        pytest.fail("a stack without values must not reach inference")

    for layer in cached:
        layer.assert_untouched()
    assert model.proj.get_num_patches() == 0
    assert torch.equal(model.proj(x), base)


def test_scopes_one_after_the_other_do_not_mix() -> None:
    model = _linear()
    loras = [_lora(*values) for values in _DIFFERENT]
    x = torch.randn(7, IN, dtype=torch.float64)
    base = model.proj(x)

    # The same cached layer in both scopes, as for two generations with one LoRA in common.
    specs = [lora.spec() for lora in loras]
    for used in ([0, 1], [1, 2]):
        with _apply(model, [specs[i] for i in used]):
            torch.testing.assert_close(
                model.proj(x), base + _residuals([loras[i] for i in used], x), rtol=1e-6, atol=1e-6
            )


def test_a_scope_inside_another_adds_its_loras_to_the_outer_ones() -> None:
    model = _linear()
    loras = [_lora(*values) for values in _DIFFERENT]
    specs = [lora.spec() for lora in loras]
    cached = [_Cached(layer) for layer, _ in specs]
    x = torch.randn(7, IN, dtype=torch.float64)
    base = model.proj(x)

    with _apply(model, specs[:2]):
        with _apply(model, specs[2:]):
            torch.testing.assert_close(model.proj(x), base + _residuals(loras, x), rtol=1e-6, atol=1e-6)

    for layer in cached:
        layer.assert_untouched()
    assert torch.equal(model.proj(x), base)
