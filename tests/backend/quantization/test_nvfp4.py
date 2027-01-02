"""nvfp4: byte layout, block-scale layout, the per-layer state-dict passes and the packed module.

No expected value here comes from `nvfp4.py` itself. Nibble order and the E2M1 table are checked
against literal bytes; the block-scale layout against the index formula measured on real checkpoints,
written out as arithmetic; and the whole decode against a slice of a real Comfy-Org checkpoint and its
bf16 build. That slice is one tile row high: it pins the layout inside a row of tiles against real data,
while the order of the tile rows rests on the formula test. The ModelOpt re-layout is held to the same
layer encoded both ways by index formulas of their own.
"""

import dataclasses
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file

from invokeai.backend.model_manager import memory_capacity
from invokeai.backend.model_manager.load.model_cache.torch_module_autocast.torch_module_autocast import (
    apply_custom_layers_to_model,
)
from invokeai.backend.model_manager.taxonomy import ModelFormat
from invokeai.backend.patches.layer_patcher import LayerPatcher
from invokeai.backend.patches.layers.full_layer import FullLayer
from invokeai.backend.patches.layers.lora_layer import LoRALayer
from invokeai.backend.patches.model_patch_raw import ModelPatchRaw
from invokeai.backend.quantization import nvfp4
from invokeai.backend.quantization.dense_decode import finite_check_scratch_bytes
from invokeai.backend.quantization.dequantizing_linear import requires_sidecar_patching
from invokeai.backend.quantization.nvfp4 import (
    NVFP4Linear,
    NVFP4Payload,
    dequantize_nvfp4_weight,
    find_nvfp4_layers,
    in_comfyui_layout,
    install_nvfp4_layers,
    pop_nvfp4_layers,
    predict_nvfp4_install_host_size,
    predict_nvfp4_install_size,
    split_nvfp4_rows,
)
from tests.fixtures.quantized_payloads import (
    comfy_quant_marker,
    nvfp4_modelopt_tensors,
    nvfp4_tensors,
    stored_layout,
)

FIXTURE = Path(__file__).parent / "data" / "z_image_turbo_nvfp4_slices.safetensors"


def _nvfp4_tensors(path: str, codes: torch.Tensor, block_scale: float, global_scale: float) -> dict[str, torch.Tensor]:
    """One layer in checkpoint layout, carrying the per-tensor marker this module's subject reads."""
    layer = nvfp4_tensors(path, codes, block_scale=block_scale, global_scale=global_scale)
    layer[f"{path}.comfy_quant"] = comfy_quant_marker({"format": "nvfp4"})
    return layer


def _zero_layer(path: str, rows: int = 128) -> dict[str, torch.Tensor]:
    return _nvfp4_tensors(path, torch.zeros(rows, 64, dtype=torch.uint8), 1.0, 1.0)


def _signed_layer(path: str, positive: torch.Tensor) -> dict[str, torch.Tensor]:
    """Codes 2 and 10 are +1.0 and -1.0; with a block scale of 2 and a global scale of 0.25 the weight is +-0.5."""
    return _nvfp4_tensors(path, torch.where(positive, 2, 10).to(torch.uint8), block_scale=2.0, global_scale=0.25)


def _layer_with_input_scale(
    path: str, scale: torch.Tensor | None, *, spelling: str = ".input_scale", rows: int = 128
) -> dict[str, torch.Tensor]:
    """One zero layer with an activation scale beside it, under either checkpoint spelling."""
    layer = _zero_layer(path, rows=rows)
    if scale is not None:
        layer[f"{path}{spelling}"] = scale
    return layer


def _packed_linear(tensors: dict[str, torch.Tensor], path: str, bias: torch.Tensor | None = None) -> NVFP4Linear:
    return NVFP4Linear(
        tensors[f"{path}.weight"], tensors[f"{path}.weight_scale"], tensors[f"{path}.weight_scale_2"], bias=bias
    )


def test_the_upper_nibble_is_the_first_element_and_both_scales_multiply() -> None:
    weight = torch.zeros(128, 32, dtype=torch.uint8)
    # Every code once: 0x7F is 7 then 15, 0x19 is 1 then 9, and so on.
    weight[0, :8] = torch.tensor([0x7F, 0x19, 0x2C, 0x35, 0x46, 0xAB, 0xDE, 0x08], dtype=torch.uint8)
    scale = torch.full((128, 4), 4.0).to(torch.float8_e4m3fn)

    decoded = dequantize_nvfp4_weight(weight, scale, torch.tensor(0.125), torch.float32)

    codes = [6.0, -6.0, 0.5, -0.5, 1.0, -2.0, 1.5, 3.0, 2.0, 4.0, -1.0, -1.5, -3.0, -4.0, 0.0, -0.0]
    assert torch.equal(decoded[0, :16], torch.tensor(codes) * 0.5)
    assert decoded.shape == (128, 64)


@pytest.mark.parametrize("layer", ["layers.0.attention.out", "layers.5.feed_forward.w2"])
def test_a_real_checkpoint_slice_decodes_to_its_bf16_build(layer: str) -> None:
    """Comfy-Org/z_image_turbo at revision 08d04455279082882deaabc8d0d09fc914c071e1 (Apache-2.0): the
    first 128 rows and input columns of `split_files/diffusion_models/z_image_turbo_nvfp4.safetensors`
    and of `z_image_turbo_bf16.safetensors` beside it. The block scales are the first 8x128 entries of
    the stored grid, which is exactly the tiled layout of that 128x8 sub-grid.

    Measured when cut: cosine 0.9953 and 0.9955 decoded, 0.9102 and 0.8801 with the grid read row by
    row. The latter loads without an error and quietly degrades the model -- the failure pinned here.
    The norm check is what catches a global scale applied the wrong way, which leaves the cosine alone.
    """
    fixture = load_file(FIXTURE)
    weight, scale = fixture[f"{layer}.weight"], fixture[f"{layer}.weight_scale"]
    scale_2 = fixture[f"{layer}.weight_scale_2"]
    reference = fixture[f"{layer}.bf16_reference"].float().flatten()

    decoded = dequantize_nvfp4_weight(weight, scale, scale_2, torch.float32).flatten()
    assert torch.cosine_similarity(decoded, reference, dim=0).item() > 0.99
    assert (decoded.norm() / reference.norm()).item() == pytest.approx(1.0, abs=0.01)

    # Laying the stored grid out once more makes the unblock hand back the raw grid: a row-major read.
    row_major = stored_layout(scale.float()).to(torch.float8_e4m3fn)
    naive = dequantize_nvfp4_weight(weight, row_major, scale_2, torch.float32).flatten()
    assert torch.cosine_similarity(naive, reference, dim=0).item() < 0.95

    # The packed module keeps the block scales as bytes and has to compute with exactly this weight.
    x = torch.randn(2, 128)
    module = NVFP4Linear(weight, scale, scale_2)
    assert torch.equal(module(x), torch.nn.functional.linear(x, decoded.view(128, 128)))


def test_a_modelopt_layer_is_re_laid_out_into_the_bytes_comfyui_stores() -> None:
    """NVIDIA ModelOpt (Black Forest Labs' FLUX.3 nvfp4 build) and ComfyUI store the same layer two ways: ModelOpt
    packs element ``2j`` into the low nibble and keeps the block-scale grid row-major, ComfyUI packs it high and tiles
    the grid. Each encoding is written by an index formula of its own (`nvfp4_modelopt_tensors`, and `nvfp4_tensors`
    over `stored_layout`), not by the code under test. Every E2M1 code appears, neighbours always differ, and the grid
    varies along rows and blocks, so a skipped nibble swap, a skipped tiling or a tiling along the wrong axes changes
    bytes."""
    rows, blocks = 128, 4
    codes = (torch.arange(rows * blocks * 16) * 5 % 16).reshape(rows, blocks * 16).to(torch.uint8)
    # Finite, positive e4m3 bit patterns (0x01-0x7E), different in neighbouring rows and blocks.
    grid_bytes = (torch.arange(rows).unsqueeze(1) * 7 + torch.arange(blocks).unsqueeze(0) * 31) % 126 + 1
    grid = grid_bytes.to(torch.uint8).view(torch.float8_e4m3fn).float()
    modelopt = nvfp4_modelopt_tensors("layer", codes, grid=grid, global_scale=0.25)
    comfy = nvfp4_tensors("layer", codes, block_scale=stored_layout(grid), global_scale=0.25)
    assert not torch.equal(modelopt["layer.weight"], comfy["layer.weight"])
    assert not torch.equal(
        modelopt["layer.weight_scale"].view(torch.uint8), comfy["layer.weight_scale"].view(torch.uint8)
    )

    stored = NVFP4Payload(
        modelopt["layer.weight"], modelopt["layer.weight_scale"], modelopt["layer.weight_scale_2"], modelopt_layout=True
    )

    relaid = in_comfyui_layout(stored)

    assert not relaid.modelopt_layout
    assert torch.equal(relaid.weight, comfy["layer.weight"])
    assert relaid.weight_scale.dtype is torch.float8_e4m3fn
    # As bytes: `torch.equal` is not implemented for float8 on the CPU.
    assert torch.equal(relaid.weight_scale.view(torch.uint8), comfy["layer.weight_scale"].view(torch.uint8))
    # And what both mean, from the E2M1 table and the row-major grid: every product here is exact in float32.
    e2m1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])
    expected = e2m1[codes.long()] * grid.repeat_interleave(16, dim=1) * 0.25
    for weight, scale, scale_2 in (
        (relaid.weight, relaid.weight_scale, relaid.weight_scale_2),
        (comfy["layer.weight"], comfy["layer.weight_scale"], comfy["layer.weight_scale_2"]),
    ):
        assert torch.equal(dequantize_nvfp4_weight(weight, scale, scale_2, torch.float32), expected)
    # Already ComfyUI's: handed back as is, not copied.
    comfy_payload = NVFP4Payload(comfy["layer.weight"], comfy["layer.weight_scale"], comfy["layer.weight_scale_2"])
    assert in_comfyui_layout(comfy_payload) is comfy_payload


def test_modelopt_install_host_peak_accumulates_relayout_of_fused_split_views() -> None:
    tensors = _zero_layer("fused", rows=384)
    payload = dataclasses.replace(pop_nvfp4_layers(tensors)["fused"], modelopt_layout=True)
    parts = split_nvfp4_rows("fused", payload, 3)
    model = torch.nn.ModuleList([torch.nn.Linear(64, 128, bias=False, device="meta") for _ in parts])
    payloads = {str(index): part for index, part in enumerate(parts)}

    predicted = predict_nvfp4_install_host_size(model, payloads, torch.bfloat16)
    part_output_bytes = parts[0].weight.nbytes + parts[0].weight_scale.nbytes

    assert predicted == part_output_bytes * 2 + 3 * parts[0].weight.nbytes


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_the_decode_lands_in_the_dtype_it_was_asked_for(dtype: torch.dtype) -> None:
    """The per-forward decode has to honour the dtype it is handed, not one of its own.

    A decode that fixes its own width is invisible to a forward run at that same width, and it breaks two
    contracts at once: `F.linear` refuses an activation whose dtype the weight does not share, and the node's
    working-memory reservation was sized from the compute dtype by `dequant_transient_bytes`. Asserted on the
    decode rather than through a forward because `torch.equal` promotes, and because a bf16 CPU GEMM faults on
    part of the hosted windows runner fleet with an illegal instruction (0xc000001d) -- see the nvfp4 loader tests,
    which run their forward at float32 for that reason, and `test_int8_convrot_linear_bf16_path_tracks_fp32_reference`,
    which skips on win32 for it. Worth revisiting when the windows lock moves off torch 2.7.x.
    """
    torch.manual_seed(5)
    positive = torch.randint(0, 2, (128, 64), dtype=torch.bool)
    module = _packed_linear(_signed_layer("proj", positive), "proj")

    weight = module._dequantized_weight(torch.device("cpu"), dtype)

    assert weight.dtype is dtype
    assert torch.equal(weight, torch.where(positive, 0.5, -0.5).to(dtype))


def test_decode_uses_tile_aligned_chunks_from_its_element_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(nvfp4, "nvfp4_decode_slab_elements", lambda _device: 1 << 15)
    rows, width = 512, 128
    weight = torch.zeros((rows, width // 2), dtype=torch.uint8)
    scale = torch.ones((rows, width // 16), dtype=torch.float8_e4m3fn)
    module = NVFP4Linear(weight, scale, torch.tensor(1.0))
    embedded_rows: list[int] = []
    embedding = nvfp4.F.embedding

    def record_weight_chunks(indices: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
        if indices.shape[1] == width // 2:
            embedded_rows.append(indices.shape[0])
        return embedding(indices, table)

    monkeypatch.setattr(nvfp4.F, "embedding", record_weight_chunks)

    decoded = module._dequantized_weight(torch.device("cpu"), torch.bfloat16)

    assert decoded.shape == (rows, width)
    assert embedded_rows == [256, 256]
    assert module.dequant_transient_bytes(torch.bfloat16) == (
        rows * width * torch.bfloat16.itemsize + rows * (width // 16) * 4 + 256 * width * (2 + 4)
    )


def test_nvfp4_decode_uses_smaller_budget_for_integrated_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    monkeypatch.setattr(memory_capacity, "device_is_integrated_cuda", lambda _device: True)

    integrated_budget = memory_capacity.nvfp4_decode_slab_elements(torch.device("cuda"))
    cpu_budget = memory_capacity.nvfp4_decode_slab_elements(torch.device("cpu"))
    unknown_budget = memory_capacity.nvfp4_decode_slab_elements(None)
    assert integrated_budget == 1 << 20
    assert cpu_budget is None
    assert unknown_budget == 1 << 22
    assert nvfp4._decode_chunk_rows(2048, 4096, cpu_budget) == 128
    assert nvfp4._decode_chunk_rows(2048, 4096, unknown_budget) == 1024

    monkeypatch.setattr(memory_capacity, "device_is_integrated_cuda", lambda _device: False)
    assert memory_capacity.nvfp4_decode_slab_elements(torch.device("cuda")) == 1 << 22


def test_rocm_keeps_nvfp4_decode_at_one_tile_band(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.version, "hip", "6.2", raising=False)
    monkeypatch.setattr(memory_capacity, "device_is_integrated_cuda", lambda _device: False)

    cuda_budget = memory_capacity.nvfp4_decode_slab_elements(torch.device("cuda"))
    assert cuda_budget is None
    assert memory_capacity.nvfp4_decode_slab_elements(None) is None
    assert nvfp4._decode_chunk_rows(2048, 4096, cuda_budget) == 128
    assert nvfp4._decode_transient_bytes(2048, 4096, torch.bfloat16) == (
        2048 * 4096 * torch.bfloat16.itemsize + 2048 * 256 * 4 + 128 * 4096 * (2 + 4)
    )


def test_nvfp4_decode_keeps_fp32_math_at_the_fp16_finite_limit() -> None:
    rows, width = 256, 64
    weight = torch.full((rows, width // 2), 0x77, dtype=torch.uint8)
    scale = torch.full((rows, width // 16), 448.0).to(torch.float8_e4m3fn)
    global_scale = torch.tensor(65504.0 / (6.0 * 448.0), dtype=torch.float32)

    decoded = dequantize_nvfp4_weight(weight, scale, global_scale, torch.float16)

    expected = torch.full((rows, width), 65504.0, dtype=torch.float16)
    assert torch.isfinite(decoded).all()
    assert torch.equal(decoded, expected)


def test_popped_layers_keep_their_tensors_as_stored_and_leave_the_rest_for_the_fp8_path() -> None:
    fp8_weight = torch.randn(32, 32).to(torch.float8_e4m3fn)
    fp8_scale = torch.tensor(0.5)
    fp8_marker = comfy_quant_marker({"format": "float8_e4m3fn"})
    tekken = torch.randint(0, 256, (64,), dtype=torch.uint8)
    sd = {
        **_zero_layer("blocks.0.mlp"),
        "blocks.0.mlp.input_scale": torch.tensor(1.0),
        "blocks.0.mlp.bias": torch.zeros(128),
        "blocks.0.attn.weight": fp8_weight,
        "blocks.0.attn.weight_scale": fp8_scale,
        "blocks.0.attn.comfy_quant": fp8_marker,
        "tekken_model": tekken,
    }
    weight, scale = sd["blocks.0.mlp.weight"], sd["blocks.0.mlp.weight_scale"]

    payloads = pop_nvfp4_layers(sd)

    assert list(payloads) == ["blocks.0.mlp"]
    assert payloads["blocks.0.mlp"].weight is weight
    assert payloads["blocks.0.mlp"].weight_scale is scale
    # The activation scale is read before the strip: 1.0 here is the producer's uncalibrated
    # placeholder, so nothing is retained -- and no header entry named a full-precision layer either.
    assert payloads["blocks.0.mlp"].input_scale is None
    assert payloads["blocks.0.mlp"].full_precision_matmul is False
    # The bias is an ordinary tensor the loader casts; everything else of the layer is gone.
    assert sorted(sd) == [
        "blocks.0.attn.comfy_quant",
        "blocks.0.attn.weight",
        "blocks.0.attn.weight_scale",
        "blocks.0.mlp.bias",
        "tekken_model",
    ]
    # The scaled-fp8 layer, its scale and its marker belong to the fp8 path.
    assert sd["blocks.0.attn.weight"] is fp8_weight
    assert sd["blocks.0.attn.weight_scale"] is fp8_scale
    assert sd["blocks.0.attn.comfy_quant"] is fp8_marker
    assert sd["tekken_model"] is tekken


@pytest.mark.parametrize("spelling", [".input_scale", ".scale_input"])
def test_a_calibrated_input_scale_is_captured_before_the_side_channel_is_stripped(spelling: str) -> None:
    """Both spellings occur: ComfyUI normalizes ``.scale_input`` to ``.input_scale`` on load (comfy/utils.py,
    convert_old_quants), so checkpoints carry either. The scale is read out of ``sd`` before the pop strips the
    layer's side channel -- the payload holds the copy, and the key is gone from ``sd`` either way."""
    sd = _layer_with_input_scale("blocks.0.mlp", torch.tensor(0.5), spelling=spelling)

    payloads = pop_nvfp4_layers(sd)

    assert torch.equal(payloads["blocks.0.mlp"].input_scale, torch.tensor(0.5))
    assert f"blocks.0.mlp{spelling}" not in sd


def test_matching_input_scale_aliases_produce_one_calibrated_scale() -> None:
    sd = _layer_with_input_scale("layer", torch.tensor(0.5))
    sd["layer.scale_input"] = torch.tensor([0.5], dtype=torch.float16)

    payload = pop_nvfp4_layers(sd)["layer"]

    assert torch.equal(payload.input_scale, torch.tensor(0.5))
    assert not sd


@pytest.mark.parametrize("scale", [None, torch.tensor(1.0)], ids=["absent", "placeholder"])
def test_an_uncalibrated_input_scale_selects_dynamic_scaling(scale: torch.Tensor | None) -> None:
    sd = _layer_with_input_scale("layer", scale)

    assert pop_nvfp4_layers(sd)["layer"].input_scale is None


def test_a_non_fp32_input_scale_is_widened_to_float32_the_way_fp8_widens_it() -> None:
    """fp8 keeps a non-fp32 scalar by widening it (``.float()``), pinned by
    ``test_admits_normalized_weight_and_input_scales_before_extraction``; nvfp4 mirrors that exactly,
    widened copy and all -- the host bytes fp8's extraction reservation counts for it."""
    sd = _layer_with_input_scale("layer", torch.tensor(0.5, dtype=torch.float16))

    payload = pop_nvfp4_layers(sd)["layer"]

    assert payload.input_scale is not None
    assert payload.input_scale.dtype is torch.float32
    assert payload.input_scale.item() == pytest.approx(0.5)


@pytest.mark.parametrize(
    "scale",
    [torch.tensor(v) for v in (0.0, -2.0, float("inf"), float("nan"), 2)] + [torch.ones(16), torch.empty(0)],
    ids=["zero", "negative", "infinite", "nan", "integer", "multiple", "empty"],
)
def test_invalid_input_scale_refuses_the_entire_extraction(scale: torch.Tensor) -> None:
    sd = {**_zero_layer("a"), **_layer_with_input_scale("b", scale, spelling=".scale_input")}
    keys = set(sd)

    with pytest.raises(ValueError, match="nvfp4 layer 'b': scale_input"):
        pop_nvfp4_layers(sd)
    assert set(sd) == keys


@pytest.mark.parametrize("alias", [0.25, 1.0])
def test_conflicting_activation_scale_aliases_are_refused_even_for_a_placeholder(alias: float) -> None:
    sd = _layer_with_input_scale("layer", torch.tensor(0.5))
    sd["layer.scale_input"] = torch.tensor(alias)

    with pytest.raises(ValueError, match="layer.*conflicting input_scale and scale_input"):
        pop_nvfp4_layers(sd)


@pytest.mark.parametrize(
    "marker,header,required",
    [
        ({"full_precision_matrix_mult": True}, {}, True),
        ({"full_precision_matrix_mult": False}, {"full_precision_matrix_mult": True}, True),
        ({"full_precision_matrix_mult": True}, {"full_precision_matrix_mult": False}, True),
        ({}, {"full_precision_matrix_mult": False}, False),
    ],
)
def test_either_full_precision_hint_requires_decoded_compute(marker: dict, header: dict, required: bool) -> None:
    sd = _zero_layer("layer")
    sd["layer.comfy_quant"] = comfy_quant_marker({"format": "nvfp4", **marker}, pad=4)

    payload = pop_nvfp4_layers(sd, header_layers={"layer": {"format": "nvfp4", **header}})["layer"]

    assert payload.full_precision_matmul is required


@pytest.mark.parametrize("blob", [b"{not json", b"[1, 2]", b'{"full_precision_matrix_mult":0}'])
def test_bad_nvfp4_marker_is_refused_even_with_a_valid_header(blob: bytes) -> None:
    sd = _zero_layer("layer")
    sd["layer.comfy_quant"] = torch.tensor(list(blob), dtype=torch.uint8)

    with pytest.raises(ValueError, match="layer.*(comfy_quant|full_precision_matrix_mult)"):
        pop_nvfp4_layers(sd, header_layers={"layer": {"format": "nvfp4"}})


@pytest.mark.parametrize(
    "header", [None, {"format": "float8_e4m3fn"}, {"format": "nvfp4", "full_precision_matrix_mult": "false"}]
)
def test_bad_nvfp4_header_is_refused_even_with_a_valid_marker(header: dict | None) -> None:
    with pytest.raises(ValueError, match="layer.*(header|marked|full_precision_matrix_mult)"):
        pop_nvfp4_layers(_zero_layer("layer"), header_layers={"layer": header})


@pytest.mark.parametrize("bad_byte", [0x7F, 0xB8, 0xFF], ids=["nan", "negative", "negative_nan"])
def test_invalid_block_scale_is_refused_before_popping_packed_bytes(bad_byte: int) -> None:
    sd = _zero_layer("proj")
    sd["proj.weight_scale"].view(torch.uint8)[-1, -1] = bad_byte

    with pytest.raises(ValueError, match="proj.*weight_scale.*nonnegative"):
        pop_nvfp4_layers(sd)
    assert "proj.weight" in sd


def test_zero_block_scale_preserves_the_published_zero_block() -> None:
    sd = _zero_layer("proj")
    sd["proj.weight_scale"].view(torch.uint8)[0, 0] = 0
    payload = pop_nvfp4_layers(sd)["proj"]

    assert payload.weight_scale.view(torch.uint8)[0, 0].item() == 0


def test_a_split_part_carries_the_layer_s_input_scale_and_flag() -> None:
    """A per-layer activation scale and the producer's full-precision flag describe the whole fused layer, so
    every part of a QKV split inherits them unchanged -- exactly as the global scale does."""
    sd = _layer_with_input_scale("fused", torch.tensor(2.0), spelling=".scale_input", rows=256)
    payload = pop_nvfp4_layers(sd, header_layers={"fused": {"format": "nvfp4", "full_precision_matrix_mult": True}})[
        "fused"
    ]

    parts = split_nvfp4_rows("fused", payload, 2)

    assert len(parts) == 2
    for part in parts:
        assert part.input_scale is payload.input_scale
        assert part.full_precision_matmul is True


def test_relaying_out_a_modelopt_layer_keeps_the_shared_input_scale_and_flag() -> None:
    """The re-layout copies bytes; the activation scale is a per-layer scalar that passes through unchanged --
    the same object, not a copy -- and the flag travels with it."""
    payload = NVFP4Payload(
        torch.zeros(128, 32, dtype=torch.uint8),
        torch.zeros(128, 4).to(torch.float8_e4m3fn),
        torch.tensor(0.25),
        modelopt_layout=True,
        input_scale=torch.tensor(2.0),
        full_precision_matmul=True,
    )

    relaid = in_comfyui_layout(payload)

    assert relaid.input_scale is payload.input_scale
    assert relaid.full_precision_matmul is True


def test_a_packed_install_registers_the_input_scale_without_persisting_it() -> None:
    """The retained scale rides on the module as a non-persistent buffer under the checkpoint's own name, on the
    weight's device -- the fp8 precedent: a re-save of a loaded model must not re-emit it, or the next load
    would scale activations twice. The flag is a plain attribute, named after int8's. Neither may reach
    ``state_dict()``, or the strict load that follows the install would look for keys the module does not hold."""
    sd = _layer_with_input_scale("proj", torch.tensor(0.5))
    payloads = pop_nvfp4_layers(sd, header_layers={"proj": {"format": "nvfp4", "full_precision_matrix_mult": True}})
    model = torch.nn.Module()
    model.proj = torch.nn.Linear(64, 128, bias=False)

    packed = install_nvfp4_layers(model, sd, payloads, torch.float32)

    assert packed == 1
    module = model.proj
    assert isinstance(module, NVFP4Linear)
    assert torch.equal(module.input_scale, torch.tensor(0.5))
    assert module.input_scale.device == module.weight.device
    assert module.full_precision_matmul is True
    assert "input_scale" not in module.state_dict()
    assert "proj.input_scale" not in model.state_dict()
    # The strict load that follows the install finds exactly what the module holds.
    model.load_state_dict(sd, strict=True)


def test_a_decoded_layer_leaves_its_input_scale_and_flag_behind() -> None:
    """A layer outside the packed path decodes to a dense weight and stays an ordinary Linear: there is no fp4
    compute to scale activations for and no packed compute to skip, so the captured scale and flag go with the
    dropped payload. Recorded reading of the decoded branch: the data is dropped, not refused."""
    sd = _layer_with_input_scale("proj", torch.tensor(0.5))
    payloads = pop_nvfp4_layers(sd, header_layers={"proj": {"format": "nvfp4", "full_precision_matrix_mult": True}})
    model = torch.nn.Module()
    model.proj = torch.nn.Linear(64, 128, bias=False)

    packed = install_nvfp4_layers(model, sd, payloads, torch.float32, skip_patterns=("proj",))

    assert packed == 0
    assert type(model.proj) is torch.nn.Linear
    assert sd["proj.weight"].shape == (128, 64)
    assert not any("input_scale" in key for key in sd)


def test_nbytes_counts_a_retained_input_scale() -> None:
    payload = pop_nvfp4_layers(_layer_with_input_scale("layer", torch.tensor(0.5)))["layer"]

    assert payload.nbytes() - dataclasses.replace(payload, input_scale=None).nbytes() == torch.float32.itemsize


def test_the_install_prediction_counts_the_retained_scale_only_where_it_is_kept() -> None:
    """A packed layer keeps the scale resident with its module, so the prediction counts it; a decoded one drops
    it, so its dense byte count is all there is."""
    sd = _layer_with_input_scale("proj", torch.tensor(0.5))
    payload = pop_nvfp4_layers(sd)["proj"]
    model = torch.nn.Module()
    model.proj = torch.nn.Linear(64, 128, bias=False)

    packed = predict_nvfp4_install_size(model, {"proj": payload}, torch.float32)
    bare = predict_nvfp4_install_size(model, {"proj": dataclasses.replace(payload, input_scale=None)}, torch.float32)
    decoded = predict_nvfp4_install_size(model, {"proj": payload}, torch.float32, skip_patterns=("proj",))

    assert packed == bare + torch.float32.itemsize
    assert decoded == 128 * 64 * torch.float32.itemsize


def test_the_host_peak_is_unchanged_by_the_shared_scale() -> None:
    """Install never copies the activation scale -- the payload and the module share one tensor, and the ModelOpt
    re-layout copies bytes only -- so a retained scale adds no host demand of its own."""
    payload = pop_nvfp4_layers(_layer_with_input_scale("lin", torch.tensor(0.5)))["lin"]
    modelopt = dataclasses.replace(payload, modelopt_layout=True)
    bare = dataclasses.replace(payload, input_scale=None)
    bare_modelopt = dataclasses.replace(modelopt, input_scale=None)
    model = torch.nn.Module()
    model.lin = torch.nn.Linear(64, 128, bias=False)

    assert predict_nvfp4_install_host_size(model, {"lin": payload}, torch.bfloat16) == predict_nvfp4_install_host_size(
        model, {"lin": bare}, torch.bfloat16
    )
    assert predict_nvfp4_install_host_size(model, {"lin": modelopt}, torch.bfloat16) == predict_nvfp4_install_host_size(
        model, {"lin": bare_modelopt}, torch.bfloat16
    )


def test_the_captured_scale_and_flag_leave_the_decode_path_unchanged() -> None:
    """The decode path ignores both captured fields: the decoded weight is identical with or without them,
    and a flagged layer's forward computes exactly what an unflagged one does on this configuration
    (compute off -- the native path never runs). The flag's honoring is b2's dispatch
    (``test_nvfp4_matmul.py::test_a_full_precision_hint_decodes_silently``); the buffer's only consumer is
    the native launch body, which this configuration does not reach."""
    torch.manual_seed(5)
    positive = torch.randint(0, 2, (128, 64), dtype=torch.bool)
    tensors = _signed_layer("proj", positive)
    plain = NVFP4Linear(tensors["proj.weight"], tensors["proj.weight_scale"], tensors["proj.weight_scale_2"])
    flagged = NVFP4Linear(
        tensors["proj.weight"],
        tensors["proj.weight_scale"],
        tensors["proj.weight_scale_2"],
        input_scale=torch.tensor(0.5),
        full_precision_matmul=True,
    )
    x = torch.randn(3, 64)
    # float32 activations: the decode fallback runs on every configuration, and a CPU bf16 GEMM faults on part
    # of the hosted windows fleet (tests/AGENTS.md).
    reference = torch.nn.functional.linear(x, plain._dequantized_weight(torch.device("cpu"), torch.float32))

    assert torch.equal(
        flagged._dequantized_weight(torch.device("cpu"), torch.float32),
        plain._dequantized_weight(torch.device("cpu"), torch.float32),
    )
    assert torch.equal(flagged(x), plain(x))
    assert torch.equal(flagged(x), reference)
    # The buffer is inert: overwriting it changes no output the forward produces.
    flagged.input_scale = torch.full_like(flagged.input_scale, 7.0)
    assert torch.equal(flagged(x), reference)


def test_a_layer_only_the_safetensors_header_names_is_read() -> None:
    """Comfy's Z-Image build names its nvfp4 layers in `_quantization_metadata` and writes no per-tensor marker."""
    sd = _zero_layer("layer")
    del sd["layer.comfy_quant"]

    assert list(pop_nvfp4_layers(sd, header_layers={"layer": {"format": "nvfp4"}})) == ["layer"]


def test_a_layer_nothing_names_as_nvfp4_is_refused_rather_than_read_by_comfy_conventions() -> None:
    """Other producers write the same key names, and nothing guarantees they share ComfyUI's nibble order or
    block-scale layout; a wrong guess loads a model that runs and generates degraded images."""
    sd = _zero_layer("layer")
    del sd["layer.comfy_quant"]

    with pytest.raises(ValueError, match="laid out like nvfp4 that no ComfyUI"):
        pop_nvfp4_layers(sd, header_layers={"other": {"format": "nvfp4"}})
    assert "layer.weight" in sd


@pytest.mark.parametrize("marker", [{}, {"full_precision_matrix_mult": False}], ids=["empty", "format_less"])
@pytest.mark.parametrize("source", ["tensor", "markers"])
def test_a_marker_naming_no_format_does_not_name_a_packed_layer(marker: dict, source: str) -> None:
    """Only a marker or header entry whose format is nvfp4 names a layer; a marker's presence alone says nothing.
    Identification passes the file's markers as `markers`, its meta marker tensors having no bytes to parse."""
    sd = _zero_layer("layer")
    if source == "tensor":
        sd["layer.comfy_quant"] = comfy_quant_marker(marker)
        kwargs = {}
    else:
        sd["layer.comfy_quant"] = torch.empty(0, dtype=torch.uint8, device="meta")
        kwargs = {"markers": {"layer": marker}}

    with pytest.raises(ValueError, match="laid out like nvfp4 that no ComfyUI"):
        find_nvfp4_layers(sd, None, **kwargs)
    assert find_nvfp4_layers(sd, {"layer": {"format": "nvfp4"}}, **kwargs) == ["layer"]


def test_markers_passed_in_stand_for_the_marker_tensors() -> None:
    sd = _zero_layer("layer")
    sd["layer.comfy_quant"] = torch.empty(0, dtype=torch.uint8, device="meta")

    assert find_nvfp4_layers(sd, None, markers={"layer": {"format": "nvfp4"}}) == ["layer"]


@pytest.mark.parametrize("scale", [0.0, -1.0, float("nan"), float("inf")])
def test_invalid_global_scale_is_refused_before_packed_payload_is_popped(scale: float) -> None:
    sd = _zero_layer("layer")
    sd["layer.weight_scale_2"] = torch.tensor(scale)

    with pytest.raises(ValueError, match=r"nvfp4 layer 'layer': weight_scale_2 must be positive and finite"):
        pop_nvfp4_layers(sd)
    assert "layer.weight" in sd and "layer.weight_scale_2" in sd


@pytest.mark.parametrize("bad_scale", [torch.ones(2), torch.tensor(0.5, dtype=torch.float16)])
def test_identification_refuses_invalid_global_scale_layout(bad_scale: torch.Tensor) -> None:
    sd = _zero_layer("layer")
    sd["layer.weight_scale_2"] = bad_scale.to("meta")

    with pytest.raises(ValueError, match="layer.*scalar weight_scale_2.*float32"):
        find_nvfp4_layers(sd, None)


def test_meta_global_scale_still_allows_structural_identification() -> None:
    sd = _zero_layer("layer")
    sd["layer.weight"] = sd["layer.weight"].to(device="meta")
    sd["layer.weight_scale"] = sd["layer.weight_scale"].to(device="meta")
    sd["layer.weight_scale_2"] = torch.empty((), device="meta")
    sd["layer.comfy_quant"] = torch.empty(0, dtype=torch.uint8, device="meta")

    assert find_nvfp4_layers(sd, None, markers={"layer": {"format": "nvfp4"}}) == ["layer"]


def test_an_awq_checkpoint_is_refused_before_anything_is_taken_out() -> None:
    sd = {**_zero_layer("layer"), "layer.pre_quant_scale": torch.ones(64)}

    with pytest.raises(ValueError, match="AWQ"):
        pop_nvfp4_layers(sd)
    assert "layer.weight" in sd


def test_a_packed_weight_without_its_global_scale_is_refused() -> None:
    sd = _zero_layer("layer")
    del sd["layer.weight_scale_2"], sd["layer.comfy_quant"]

    with pytest.raises(ValueError, match="with a weight_scale but no weight_scale_2"):
        pop_nvfp4_layers(sd)


@pytest.mark.parametrize("missing", ["weight", "weight_scale"])
def test_a_global_scale_without_its_layer_is_refused_naming_it(missing: str) -> None:
    sd = _zero_layer("layer")
    del sd[f"layer.{missing}"]

    with pytest.raises(ValueError, match=f"nvfp4 layer 'layer': has a weight_scale_2 but no {missing}$"):
        pop_nvfp4_layers(sd)


def test_a_global_scale_on_a_dense_weight_is_refused() -> None:
    sd = _zero_layer("layer")
    sd["layer.weight"] = torch.zeros(128, 64)

    with pytest.raises(ValueError, match="nvfp4 layer 'layer': expected a packed uint8"):
        pop_nvfp4_layers(sd)


def test_a_malformed_layer_is_refused_before_any_layer_is_taken_out() -> None:
    sd = {**_zero_layer("a"), **_zero_layer("b")}
    sd["b.weight_scale"] = torch.ones(128, 8).to(torch.float8_e4m3fn)

    with pytest.raises(ValueError, match="nvfp4 layer 'b': .* does not describe"):
        pop_nvfp4_layers(sd)
    assert "a.weight" in sd


@pytest.mark.parametrize(
    ("tensors", "marker", "message"),
    [
        ("dense", {"format": "nvfp4"}, "nvfp4 layer 'layer' has no weight_scale_2"),
        ("nvfp4", {"format": "float8_e4m3fn"}, "marked 'float8_e4m3fn'"),
    ],
)
def test_a_marker_that_contradicts_its_tensors_is_refused(tensors: str, marker: dict, message: str) -> None:
    sd = {"layer.weight": torch.zeros(128, 64)} if tensors == "dense" else _zero_layer("layer")
    sd["layer.comfy_quant"] = comfy_quant_marker(marker)

    with pytest.raises(ValueError, match=message):
        pop_nvfp4_layers(sd)


@pytest.mark.parametrize(
    ("module", "extra", "message"),
    [
        (None, {}, "names no module"),
        (torch.nn.Linear(64, 256, bias=False), {}, "holds a 128x64 weight"),
        (torch.nn.Linear(64, 128, bias=True), {}, "has no bias"),
        (torch.nn.Linear(64, 128, bias=False), {"proj.bias": torch.zeros(128)}, "has a bias"),
    ],
    ids=["missing_module", "other_shape", "missing_bias", "surplus_bias"],
)
def test_a_layer_the_built_model_cannot_hold_is_refused_at_load(
    module: torch.nn.Module | None, extra: dict[str, torch.Tensor], message: str
) -> None:
    """Once a packed module replaces the model's Linear, a strict load checks the new module's keys and assigns
    its buffers unchecked, so none of these mismatches would stop it; they would surface in the forward, if at
    all."""
    model = torch.nn.Module()
    if module is not None:
        model.proj = module
    sd = {**_zero_layer("proj"), **extra}
    payloads = pop_nvfp4_layers(sd)

    with pytest.raises(ValueError, match=message):
        predict_nvfp4_install_size(model, payloads, torch.float32)
        install_nvfp4_layers(model, sd, payloads, torch.float32)


@pytest.mark.parametrize(
    ("dtype", "value"),
    [
        (torch.bfloat16, float("nan")),
        (torch.float16, float("inf")),
        (torch.float32, float("-inf")),
        (torch.float8_e4m3fn, float("nan")),
    ],
)
def test_nonfinite_bias_is_refused_before_replacing_the_meta_linear(dtype: torch.dtype, value: float) -> None:
    model = torch.nn.Module()
    model.proj = torch.nn.Linear(64, 128, device="meta")
    bias = torch.zeros(128)
    bias[-1] = value
    sd = {**_zero_layer("proj"), "proj.bias": bias.to(dtype)}
    payloads = pop_nvfp4_layers(sd)

    with pytest.raises(ValueError, match="nvfp4 bias must be finite"):
        install_nvfp4_layers(model, sd, payloads, torch.bfloat16)

    assert isinstance(model.proj, torch.nn.Linear)


def test_a_fused_layer_splits_on_whole_tile_rows_and_each_part_keeps_its_own_scales() -> None:
    sd = _nvfp4_tensors("fused", torch.full((256, 64), 2, dtype=torch.uint8), block_scale=1.0, global_scale=0.5)
    # One scale per tile row reads the same tiled as row by row, so each part's scale is known without the layout.
    tile_row_scales = torch.tensor([[1.0], [4.0]]).repeat_interleave(128, dim=0).repeat(1, 4)
    sd["fused.weight_scale"] = tile_row_scales.to(torch.float8_e4m3fn)
    (payload,) = pop_nvfp4_layers(sd).values()

    first, second = split_nvfp4_rows("fused", payload, 2)

    for part, value in ((first, 0.5), (second, 2.0)):
        decoded = dequantize_nvfp4_weight(part.weight, part.weight_scale, part.weight_scale_2, torch.float32)
        assert torch.equal(decoded, torch.full((128, 64), value))
    with pytest.raises(ValueError, match="whole 128-row scale tiles"):
        split_nvfp4_rows("fused", payload, 4)
    # A part of a ModelOpt layer is still ModelOpt's, to be re-laid out at install.
    modelopt = dataclasses.replace(payload, modelopt_layout=True)
    assert all(part.modelopt_layout for part in split_nvfp4_rows("fused", modelopt, 2))


def test_a_lora_rides_as_a_sidecar_over_the_packed_weight() -> None:
    """Patches cannot be written into packed buffers, so the model has to be recognised as needing sidecars, and
    the wrapper has to hand patches that are not LoRAs the unpacked weight shape to be reshaped to."""
    torch.manual_seed(2)
    positive = torch.randint(0, 2, (128, 64), dtype=torch.bool)
    bias = torch.randn(128)
    model = torch.nn.Module()
    model.proj = _packed_linear(_signed_layer("proj", positive), "proj", bias=bias)
    apply_custom_layers_to_model(model)
    up, down, full = torch.randn(128, 4), torch.randn(4, 64), torch.randn(128, 64)
    lora = ModelPatchRaw(layers={"lora-proj": LoRALayer(up=up, mid=None, down=down, alpha=None, bias=None)})
    full_diff = ModelPatchRaw(layers={"lora-proj": FullLayer(weight=full, bias=None)})
    x = torch.randn(3, 64)

    with LayerPatcher.apply_smart_model_patches(
        model=model,
        patches=[(lora, 0.75), (full_diff, 0.5)],
        prefix="lora-",
        dtype=torch.float32,
        force_sidecar_patching=requires_sidecar_patching(model, ModelFormat.Checkpoint),
    ):
        patched = model.proj(x)

    dense = torch.where(positive, 0.5, -0.5)
    expected = torch.nn.functional.linear(x, dense + 0.75 * (up @ down) + 0.5 * full, bias)
    assert torch.allclose(patched, expected, atol=1e-4)
    assert model.proj.get_num_patches() == 0
    assert torch.equal(model.proj(x), torch.nn.functional.linear(x, dense, bias))


@pytest.mark.slow
@pytest.mark.skipif(not torch.cuda.is_available(), reason="measures CUDA allocations")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_the_transient_estimate_covers_what_the_per_forward_decode_allocates(dtype: torch.dtype) -> None:
    """The node reserves this much working memory for the decode, and the model's resident size does not include
    it, so an estimate that falls short lets the first forward compete with weights the cache just placed.

    Measured in requested bytes: peak *allocated* bytes count whole cached blocks, which blocks left over by
    earlier tests in the same process can inflate."""
    device = torch.device("cuda")
    torch.manual_seed(3)
    tensors = _nvfp4_tensors("proj", torch.randint(0, 16, (1024, 4096), dtype=torch.uint8), 2.0, 0.25)
    model = torch.nn.Module()
    model.proj = _packed_linear({k: v.to(device) for k, v in tensors.items()}, "proj")
    model.proj._dequantized_weight(device, dtype)  # Mints the shared byte tables.
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_stats()["requested_bytes.all.current"]

    weight = model.proj._dequantized_weight(device, dtype)
    torch.cuda.synchronize()

    measured = torch.cuda.memory_stats()["requested_bytes.all.peak"] - baseline
    estimate = model.proj.dequant_transient_bytes(dtype)
    assert weight.dtype is dtype
    assert 0.95 * estimate <= measured <= estimate


@pytest.mark.slow
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_buffers_left_in_ram_stream_per_call_and_a_resident_forward_never_waits_on_the_host() -> None:
    """Partial loading leaves some packed layers in RAM, and their forward has to stream them to the input's
    device. A resident forward runs 240 times per Z-Image step, so it must not synchronize with the host."""
    device = torch.device("cuda")
    torch.manual_seed(4)
    tensors = _nvfp4_tensors("proj", torch.randint(0, 16, (128, 64), dtype=torch.uint8), 2.0, 0.25)
    model = torch.nn.Module()
    model.proj = _packed_linear(tensors, "proj", bias=torch.randn(128))
    apply_custom_layers_to_model(model, device_autocasting_enabled=True)
    x = torch.randn(3, 64, device=device, dtype=torch.bfloat16)

    streamed = model.proj(x)
    model.to(device)
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        resident = model.proj(x)
    finally:
        torch.cuda.set_sync_debug_mode("default")

    assert streamed.device == x.device
    assert torch.equal(streamed, resident)


def test_widened_non_linear_nvfp4_layer_rejects_overflow_while_sibling_stays_packed() -> None:
    model = torch.nn.Module()
    model.embed = torch.nn.Embedding(128, 64, device="meta")
    model.proj = torch.nn.Linear(64, 128, bias=False, device="meta")
    codes = torch.full((128, 64), 2, dtype=torch.uint8)
    sd = {
        **_nvfp4_tensors("embed", codes, block_scale=2.0, global_scale=3e38),
        **_nvfp4_tensors("proj", codes, block_scale=2.0, global_scale=0.25),
    }
    payloads = pop_nvfp4_layers(sd)

    with pytest.raises(ValueError, match=r"does not decode to finite dense values"):
        install_nvfp4_layers(model, sd, payloads, torch.bfloat16, dense=False, architecture="TestModel")

    # Non-finite global scales are already rejected earlier during pop_nvfp4_layers.
    nan_sd = _nvfp4_tensors("embed", codes, block_scale=2.0, global_scale=float("nan"))
    with pytest.raises(ValueError, match=r"weight_scale_2 must be positive and finite"):
        pop_nvfp4_layers(nan_sd)

    # Valid control: finite non-linear weight decodes and sibling linear stays packed.
    good_model = torch.nn.Module()
    good_model.embed = torch.nn.Embedding(128, 64, device="meta")
    good_model.proj = torch.nn.Linear(64, 128, bias=False, device="meta")
    good_sd = {
        **_nvfp4_tensors("embed", codes, block_scale=2.0, global_scale=0.25),
        **_nvfp4_tensors("proj", codes, block_scale=2.0, global_scale=0.25),
    }
    good_payloads = pop_nvfp4_layers(good_sd)
    packed = install_nvfp4_layers(
        good_model, good_sd, good_payloads, torch.bfloat16, dense=False, architecture="TestModel"
    )

    assert packed == 1
    assert isinstance(good_model.proj, NVFP4Linear)
    assert torch.isfinite(good_sd["embed.weight"]).all()
    assert torch.equal(good_sd["embed.weight"], torch.full((128, 64), 0.5, dtype=torch.bfloat16))


def test_widened_skipped_nvfp4_linear_rejects_nonfinite_values_and_accepts_control() -> None:
    codes = torch.full((128, 64), 2, dtype=torch.uint8)
    model = torch.nn.Module()
    model.skip_proj = torch.nn.Linear(64, 128, bias=False, device="meta")
    sd = _nvfp4_tensors("skip_proj", codes, block_scale=2.0, global_scale=3e38)
    payloads = pop_nvfp4_layers(sd)

    with pytest.raises(ValueError, match=r"does not decode to finite dense values"):
        install_nvfp4_layers(
            model, sd, payloads, torch.bfloat16, skip_patterns=("skip_proj",), dense=False, architecture="TestModel"
        )

    good_model = torch.nn.Module()
    good_model.skip_proj = torch.nn.Linear(64, 128, bias=False, device="meta")
    good_sd = _nvfp4_tensors("skip_proj", codes, block_scale=2.0, global_scale=0.25)
    good_payloads = pop_nvfp4_layers(good_sd)
    packed = install_nvfp4_layers(
        good_model,
        good_sd,
        good_payloads,
        torch.bfloat16,
        skip_patterns=("skip_proj",),
        dense=False,
        architecture="TestModel",
    )

    assert packed == 0
    assert torch.isfinite(good_sd["skip_proj.weight"]).all()
    assert torch.equal(good_sd["skip_proj.weight"], torch.full((128, 64), 0.5, dtype=torch.bfloat16))


def test_predict_nvfp4_install_host_size_includes_finite_check_scratch_for_widened_layers() -> None:
    model = torch.nn.Module()
    model.embed = torch.nn.Embedding(128, 64, device="meta")
    codes = torch.full((128, 64), 2, dtype=torch.uint8)
    sd = _nvfp4_tensors("embed", codes, block_scale=2.0, global_scale=0.25)
    payloads = pop_nvfp4_layers(sd)

    output_bytes = 128 * 64 * torch.bfloat16.itemsize
    expected_floor = output_bytes + finite_check_scratch_bytes((128, 64))
    assert predict_nvfp4_install_host_size(model, payloads, torch.bfloat16, dense=False) >= expected_floor
