"""FLUX.1 fuses SDNQ Diffusers projections into BFL ones: packed when they share a layout, else dense."""

import json
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from invokeai.backend.model_manager.load.model_loaders import flux
from invokeai.backend.model_manager.taxonomy import FluxVariantType, SubModelType
from invokeai.backend.quantization.sdnq.sdnq_tensor import SDNQTensor
from tests.fixtures.loader_seams import admission_cache


@pytest.mark.parametrize("quantized_norm_out", [False, True])
@pytest.mark.parametrize("mlp", ["same layout", "uint4 + svd", "other layout", "plain"])
def test_sdnq_fusion_checks_the_peak_before_decode_and_retries_at_exact_fit(
    tmp_path, monkeypatch, mlp, quantized_norm_out
):
    params = replace(
        flux.get_flux_transformers_params(FluxVariantType.Dev),
        hidden_size=4,
        num_heads=1,
        axes_dim=[4],
        depth=1,
        depth_single_blocks=1,
    )
    monkeypatch.setattr(flux, "get_flux_transformers_params", lambda _: params)
    sd = flux.Flux(params).bfloat16().state_dict()
    # In SDNQ, a .scale key names a quantization sidecar. Norms arrive as Diffusers weights.
    for short, norm in (("q", "query"), ("k", "key")):
        sd[f"transformer_blocks.0.attn.norm_added_{short}.weight"] = sd.pop(
            f"double_blocks.0.txt_attn.norm.{norm}_norm.scale"
        )
        sd[f"transformer_blocks.0.attn.norm_{short}.weight"] = sd.pop(
            f"double_blocks.0.img_attn.norm.{norm}_norm.scale"
        )
        sd[f"single_transformer_blocks.0.attn.norm_{short}.weight"] = sd.pop(f"single_blocks.0.norm.{norm}_norm.scale")
    # Leave the original BFL projections as extras. The converted keys must take precedence.
    sd["norm_out.linear.bias"] = torch.arange(8, dtype=torch.bfloat16)
    if quantized_norm_out:
        sd["norm_out.linear.weight"] = (2 * torch.arange(8, dtype=torch.int8)).unsqueeze(1).repeat(1, 4)
        sd["norm_out.linear.scale"] = torch.tensor([0.5], dtype=torch.float16)
    for i, part in enumerate(("add_q_proj", "add_k_proj", "add_v_proj", "to_q", "to_k", "to_v")):
        key = f"transformer_blocks.0.attn.{part}"
        sd[f"{key}.weight"] = torch.full((4, 4), i, dtype=torch.bfloat16)
        sd[f"{key}.bias"] = torch.full((4,), i, dtype=torch.bfloat16)
    uint4_layers = []
    for i, part in enumerate(("attn.to_q", "attn.to_k", "attn.to_v", "proj_mlp"), start=1):
        key = f"single_transformer_blocks.0.{part}"
        rows = 16 if part == "proj_mlp" else 4
        sd[f"{key}.bias"] = torch.full((rows,), i, dtype=torch.bfloat16)
        if part == "proj_mlp" and mlp == "plain":
            sd[f"{key}.weight"] = torch.full((rows, 4), i, dtype=torch.float16)
        elif mlp == "uint4 + svd":
            # Two values per byte: 0.5 * (2 * i - 2) + 1 = i, plus a correction of rank i that adds i * i.
            sd[f"{key}.weight"] = torch.full((rows, 2), (2 * i - 2) * 17, dtype=torch.uint8)
            sd[f"{key}.scale"] = torch.full((rows, 1, 1), 0.5)
            sd[f"{key}.zero_point"] = torch.ones(rows, 1, 1)
            sd[f"{key}.svd_up"] = torch.full((rows, i), float(i))
            sd[f"{key}.svd_down"] = torch.ones(i, 4)
            uint4_layers.append(f"{key}.weight")
        else:
            sd[f"{key}.weight"] = torch.full((rows, 4), 2 * i, dtype=torch.int8)
            other = part == "proj_mlp" and mlp == "other layout"
            sd[f"{key}.scale"] = torch.tensor([0.5], dtype=torch.float16 if other else torch.float32)
    (tmp_path / "transformer").mkdir()
    save_file(sd, tmp_path / "transformer/model.safetensors")
    quantization = {"modules_dtype_dict": {"uint4": uint4_layers}}
    (tmp_path / "transformer/quantization_config.json").write_text(json.dumps(quantization))
    config = flux.Main_SDNQ_Diffusers_FLUX_Config.model_construct(path=str(tmp_path), variant=FluxVariantType.Dev)
    # Live BF16 outputs: swapped bias, both double-block QKVs and single-block bias. QKV decodes
    # coexist with either the six-copy MLP decode peak or a promoted FP32 concatenation. A packed
    # fusion needs only its int8 rows and one FP32 scale per row, or its uint4 rows with an FP32 scale and
    # zero point per row and every part's own SVD factors.
    prior = (8 + 6 * (4 + 16) + 28) * 2
    if quantized_norm_out:
        # Swapping its halves decodes it, so it stays live at its dense size.
        prior += 8 * 4 * 2
    extra = {
        "same layout": 28 * 4 + 28 * 4,
        "uint4 + svd": 28 * 2 + 28 * (4 + 4) + (4 * 1 + 4 * 2 + 4 * 3 + 16 * 4 + (1 + 2 + 3 + 4) * 4) * 4,
        "other layout": 3 * 16 * 2 + 6 * 16 * 4 * 2,
        "plain": 3 * 16 * 2 + 28 * 4 * 4,
    }[mlp]
    peak = prior + extra
    available = peak - 1

    def make_room(cache_bytes, *, host_bytes_needed):
        assert cache_bytes == sum(t.nbytes for t in sd.values()) + peak
        return SimpleNamespace(ram_headroom_satisfied=host_bytes_needed <= available)

    loader = object.__new__(flux.FluxSDNQDiffusersModel)
    loader._ram_cache = admission_cache(make_room)
    with monkeypatch.context() as patch:
        patch.setattr(SDNQTensor, "get_dequantized_tensor", lambda _: pytest.fail("decoded before admission"))
        with pytest.raises(MemoryError, match="Insufficient host memory"):
            loader._load_model(config, SubModelType.Transformer)

    available = peak
    loaded = loader._load_model(config, SubModelType.Transformer)
    assert loaded.final_layer.adaLN_modulation[1].bias.tolist() == [4, 5, 6, 7, 0, 1, 2, 3]
    if quantized_norm_out:
        assert loaded.final_layer.adaLN_modulation[1].weight[:, 0].tolist() == [4, 5, 6, 7, 0, 1, 2, 3]
    assert loaded.double_blocks[0].txt_attn.qkv.weight[:, 0].tolist() == [0] * 4 + [1] * 4 + [2] * 4
    assert loaded.double_blocks[0].img_attn.qkv.bias.tolist() == [3] * 4 + [4] * 4 + [5] * 4
    fused = loaded.single_blocks[0].linear1.weight
    assert isinstance(fused, SDNQTensor) == (mlp in ("same layout", "uint4 + svd"))
    if mlp == "uint4 + svd":
        assert fused._svd_blocks == ((4, 1), (4, 2), (4, 3), (16, 4))
        assert fused.compute_dtype == torch.bfloat16
        # The correction is a matmul, which must not run in bf16 on the CPU.
        fused.compute_dtype = torch.float32
        assert fused.get_dequantized_tensor()[:, 0].tolist() == [2] * 4 + [6] * 4 + [12] * 4 + [20] * 16
        return
    if mlp == "same layout":
        fused = fused.get_dequantized_tensor()
    assert fused.dtype == (torch.float32 if mlp == "plain" else torch.bfloat16)
    assert fused[:, 0].tolist() == [1] * 4 + [2] * 4 + [3] * 4 + [4] * 16
