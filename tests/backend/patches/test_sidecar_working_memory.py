"""`lora_sidecar_bytes` for a layer wrapped to swap its halves or merged from row ranges, and `sidecar_residual_bytes`
for a GGUF layer, measured against what its sidecar forward allocates.

FLUX's output modulation in BFL's row order is the swapped case (`SwappedHalvesLayerPatch`), a MOSS-Image LoKr on a
fused qkv cut into rows the merged one (`MergedLayerPatch`). The plain kinds are
measured through the Qwen-Image-2.1 denoise node, which prices with the same helper
(`test_qwen_image_2_1_nodes.py::test_a_sidecar_reserves_what_its_forward_allocates`).
"""

import itertools
import weakref

import gguf
import numpy as np
import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

from invokeai.backend.model_manager.load.model_cache.torch_module_autocast.torch_module_autocast import (
    apply_custom_layers_to_model,
)
from invokeai.backend.model_manager.taxonomy import ModelFormat
from invokeai.backend.patches.layer_patcher import LayerPatcher
from invokeai.backend.patches.layers.merged_layer_patch import MergedLayerPatch, Range
from invokeai.backend.patches.layers.swapped_halves_layer_patch import SwappedHalvesLayerPatch
from invokeai.backend.patches.layers.utils import any_lora_layer_from_state_dict
from invokeai.backend.patches.model_patch_raw import ModelPatchRaw
from invokeai.backend.patches.sidecar_working_memory import lora_sidecar_bytes
from invokeai.backend.quantization.dequantizing_linear import peak_dequant_transient_bytes
from invokeai.backend.quantization.gguf.ggml_tensor import GGMLTensor
from invokeai.backend.working_memory.sidecar_residual import sidecar_residual_bytes

PREFIX = "lora_transformer-"
_W = 64  # A Linear wide enough that only weight-sized tensors count against half a copy of its weight.


def _untyped_storage(tensor: torch.Tensor) -> torch.UntypedStorage:
    """`tensor`'s storage; for a `GGMLTensor`, a wrapper subclass with none of its own, its packed data's. Any other
    storage-less tensor raises rather than going uncounted."""
    if isinstance(tensor, GGMLTensor):
        tensor = tensor.quantized_data
    return tensor.untyped_storage()


def _storage(tensor: torch.Tensor) -> int:
    """The address of `tensor`'s storage."""
    return _untyped_storage(tensor).data_ptr()


class _PeakAllocation(TorchDispatchMode):
    """The most bytes that tensors made while `counting` is on -- and views of them -- hold at once."""

    def __init__(self) -> None:
        super().__init__()
        self.counting = True
        self.peak = 0
        self._made: set[int] = set()
        self._tensors: weakref.WeakValueDictionary[int, torch.Tensor] = weakref.WeakValueDictionary()
        self._ids = itertools.count()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        inputs = {_storage(t) for t in tree_leaves((args, kwargs)) if isinstance(t, torch.Tensor)}
        out = func(*args, **(kwargs or {}))
        if self.counting:
            for tensor in (t for t in tree_leaves(out) if isinstance(t, torch.Tensor)):
                storage = _storage(tensor)
                if storage not in inputs:
                    self._made.add(storage)
                # A view keeps its storage alive after the tensor it was taken from is gone.
                if storage in self._made:
                    self._tensors[next(self._ids)] = tensor
            live = {_storage(t): _untyped_storage(t).nbytes() for t in self._tensors.values()}
            self.peak = max(self.peak, sum(live.values()))
        return out


def _layer_values(kind: str) -> dict[str, torch.Tensor]:
    """The values of one layer of `kind` that update the `_W`-wide weight."""
    r = 2
    return {
        "low-rank": {"lora_down.weight": torch.randn(r, _W), "lora_up.weight": torch.randn(_W, r)},
        "full": {"diff": torch.randn(_W, _W)},
        "lokr": {
            "lokr_w1": torch.randn(4, 4),
            "lokr_w2_a": torch.randn(_W // 4, r),
            "lokr_w2_b": torch.randn(r, _W // 4),
        },
        "loha": {
            f"hada_w{i}_{s}": torch.randn(_W, r) if s == "a" else torch.randn(r, _W) for i in (1, 2) for s in "ab"
        },
        "dora": {
            "lora_down.weight": torch.randn(r, _W),
            "lora_up.weight": torch.randn(_W, r),
            "dora_magnitude": torch.rand(_W) + 1,
        },
    }[kind]


def _swapped_layer(kind: str) -> ModelPatchRaw:
    """One layer of `kind` on the modulation, wrapped to swap its halves."""
    return ModelPatchRaw(
        layers={
            PREFIX + "norm_out.linear": SwappedHalvesLayerPatch(any_lora_layer_from_state_dict(_layer_values(kind)))
        }
    )


def _merged_lokr(cuts: list[int]) -> ModelPatchRaw:
    """One LoKr piece per row range between `cuts`, merged on the modulation: a LoKr on a fused qkv cut through the
    blocks of its `lokr_w2`, as MOSS-Image's conversion makes it."""
    ranges = [Range(start, stop) for start, stop in itertools.pairwise(cuts)]
    layers = [
        any_lora_layer_from_state_dict(
            {
                "lokr_w1": torch.randn(1, 4),
                "lokr_w2_a": torch.randn(r.end - r.start, 2),
                "lokr_w2_b": torch.randn(2, _W // 4),
            }
        )
        for r in ranges
    ]
    return ModelPatchRaw(layers={PREFIX + "norm_out.linear": MergedLayerPatch(layers, ranges)})


def _measure(patches: list[ModelPatchRaw], monkeypatch: pytest.MonkeyPatch, seq_len: int = 2) -> tuple[int, int]:
    """`(bytes reserved for the LoRAs, bytes their sidecar forward on an fp8 weight peaks at)`, the layers' own tensors
    -- which exist before the forward -- and the module's own forward left out of both."""
    torch.manual_seed(0)
    transformer = torch.nn.Module()
    transformer.norm_out = torch.nn.Module()
    transformer.norm_out.linear = torch.nn.Linear(_W, _W, bias=False)
    weight = torch.randn(_W, _W).to(torch.float8_e4m3fn)
    transformer.norm_out.linear.weight = torch.nn.Parameter(weight, requires_grad=False)
    apply_custom_layers_to_model(transformer)
    linear = transformer.norm_out.linear
    mode = _PeakAllocation()
    own_forward = linear._autocast_forward

    def uncounted_forward(x: torch.Tensor) -> torch.Tensor:
        mode.counting = False
        try:
            return own_forward(x)
        finally:
            mode.counting = True

    monkeypatch.setattr(linear, "_autocast_forward", uncounted_forward)
    with (
        torch.no_grad(),
        LayerPatcher.apply_smart_model_patches(
            model=transformer, patches=[(patch, 1.0) for patch in patches], prefix=PREFIX, dtype=torch.float32
        ),
    ):
        x = torch.randn(1, seq_len, _W)
        with mode:
            linear(x)

    # fp8 weights take every layer as a sidecar, whatever the format says.
    reserved = lora_sidecar_bytes(
        patches,
        transformer,
        ModelFormat.Checkpoint,
        prefix=PREFIX,
        rows=seq_len,
        per_sample_rows={},
        dtype=torch.float32,
    ) - sum(patch.calc_size() for patch in patches)
    return reserved, mode.peak


@pytest.mark.parametrize("kind", ["full", "lokr"])
def test_a_dense_sidecar_at_high_row_counts_reserves_only_its_own_output(
    kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = 2048
    patch = ModelPatchRaw(layers={PREFIX + "norm_out.linear": any_lora_layer_from_state_dict(_layer_values(kind))})
    reserved, peak = _measure([patch], monkeypatch, seq_len=rows)

    # One sidecar output and two live weights at the residual GEMM; LoKr can reserve one more weight for its product.
    weight_copy = _W * _W * torch.float32.itemsize
    assert peak <= reserved <= peak + weight_copy, (reserved // weight_copy, peak // weight_copy)


@pytest.mark.parametrize(
    "kinds",
    [["low-rank"], ["full"], ["lokr"], ["loha"], ["dora"], ["low-rank", "low-rank"], ["low-rank", "low-rank", "lokr"]],
    ids=lambda kinds: "+".join(kinds),
)
def test_a_swapped_halves_sidecar_reserves_what_its_forward_allocates(
    kinds: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Measured: what a sidecar forward on an fp8 weight allocates for its LoRAs -- the layer's own forward aside, which
    an activation estimate covers -- is what is reserved for them, within half a weight copy. A wrapped layer forms its
    update whatever its kind and swaps the weight it reads and the update it returns; DoRA is priced a copy above the
    CPU's measure for the column norm CUDA adds."""
    reserved, peak = _measure([_swapped_layer(kind) for kind in kinds], monkeypatch)
    weight_copy = _W * _W * torch.float32.itemsize
    beyond_cpu = weight_copy if "dora" in kinds else 0
    assert abs(reserved - beyond_cpu - peak) < weight_copy / 2, (reserved / weight_copy, peak / weight_copy)


@pytest.mark.parametrize("cuts", [[0, _W // 2, _W], [0, 24, 40, _W]], ids=["halves", "uneven-thirds"])
def test_a_merged_lokr_sidecar_reserves_what_its_forward_allocates(
    cuts: list[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Measured: what a sidecar forward allocates for a LoKr merged from row ranges (MOSS-Image's on a fused qkv) is
    covered by what is reserved, at most two copies over where the rows are cut small. The merge adds each range's
    update to a zero tensor of the whole weight."""
    reserved, peak = _measure([_merged_lokr(cuts)], monkeypatch)
    weight_copy = _W * _W * torch.float32.itemsize
    excess = (reserved - peak) / weight_copy
    assert -0.1 < excess < 2, (reserved / weight_copy, peak / weight_copy)


def test_a_decomposed_lokr_holds_no_spare_copy_of_its_update() -> None:
    """The magnitude of a LoKr forms the direction in the update's own tensor, so the update the wrapped layer returned
    does not stay alive beside the direction and the residual as a third weight copy: the peak of one application is
    two copies, as it was three before."""
    layer = any_lora_layer_from_state_dict(
        {"lokr_w1": torch.randn(4, 4), "lokr_w2": torch.randn(_W // 4, _W // 4), "dora_scale": torch.rand(_W, 1) + 1}
    )
    weight = torch.randn(_W, _W)

    mode = _PeakAllocation()
    with torch.no_grad(), mode:
        layer.get_parameters({"weight": weight}, 1.0)

    assert mode.peak < 2.5 * weight.numel() * weight.element_size()


def _gguf_transformer() -> torch.nn.Module:
    """A transformer whose modulation is a `_W`-wide Q8_0 Linear computing in float32."""
    qtype = gguf.GGMLQuantizationType.Q8_0
    values = np.random.default_rng(0).standard_normal((_W, _W), dtype=np.float32)
    packed = torch.from_numpy(gguf.quantize(values, qtype))
    linear = torch.nn.Linear(_W, _W, bias=False)
    linear.weight = torch.nn.Parameter(GGMLTensor(packed, qtype, torch.Size((_W, _W)), torch.float32), False)
    transformer = torch.nn.Module()
    transformer.norm_out = torch.nn.Module()
    transformer.norm_out.linear = linear
    return transformer


def _gguf_patch(kind: str) -> ModelPatchRaw:
    """One layer of `kind` on the modulation. `merged-low-rank` is a LoRA split across a fused projection whose larger
    piece covers 7/8 of the rows."""
    if kind == "merged-low-rank":
        cuts = [0, _W * 7 // 8, _W]
        ranges = [Range(start, stop) for start, stop in itertools.pairwise(cuts)]
        pieces = [
            any_lora_layer_from_state_dict(
                {"lora_down.weight": torch.randn(2, _W), "lora_up.weight": torch.randn(r.end - r.start, 2)}
            )
            for r in ranges
        ]
        layer = MergedLayerPatch(pieces, ranges)
    else:
        layer = any_lora_layer_from_state_dict(_layer_values(kind))
    return ModelPatchRaw(layers={PREFIX + "norm_out.linear": layer})


@pytest.mark.parametrize("kind", ["full", "lokr", "loha", "merged-low-rank"])
def test_a_gguf_sidecar_forward_fits_the_dequant_transient_and_the_sidecar_residual(kind: str) -> None:
    """Measured: one forward of a Q8_0 Linear with a sidecar that is no low-rank layer, its own dequantization and the
    sidecar's included, fits the plain dequant transient plus `sidecar_residual_bytes`, the pair a denoise estimate
    charges. The sidecar dequantizes the weight a second time and builds its full-size update beside it: 2 float32
    weight copies for a full layer, 3 for LoKR, 4 for LoHA, 3.2 for the merge, against the plain forward's 1.

    Three dense layers stacked on one Linear measured 6 copies, above this float32 bound of 5.5; at the bf16 FLUX.2
    and Krea-2 compute in the bound is 8 copies and covers them. Not run here: no CPU bf16 matmul in tests."""
    transformer = _gguf_transformer()
    patch = _gguf_patch(kind)
    reserved = peak_dequant_transient_bytes(transformer, torch.float32) + sidecar_residual_bytes(
        transformer, [patch], PREFIX, torch.float32, weights_resident=True
    )

    apply_custom_layers_to_model(transformer)
    mode = _PeakAllocation()
    with (
        torch.no_grad(),
        LayerPatcher.apply_smart_model_patches(
            model=transformer, patches=[(patch, 1.0)], prefix=PREFIX, dtype=torch.float32, force_sidecar_patching=True
        ),
    ):
        x = torch.randn(1, 2, _W)
        with mode:
            transformer.norm_out.linear(x)

    weight_copy = _W * _W * torch.float32.itemsize
    assert mode.peak <= reserved, (reserved / weight_copy, mode.peak / weight_copy)
