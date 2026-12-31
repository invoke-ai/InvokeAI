"""MiniMax-H3-Image loaders over tiny real files: the single-file checkpoint path and the diffusers subfolder paths."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from safetensors.torch import save_file

from invokeai.backend.minimax_h3_image.transformer_pruned import MiniMaxH3ImagePrunedTransformer2DModel
from invokeai.backend.model_manager.configs.base import SubmodelDefinition
from invokeai.backend.model_manager.configs.main import (
    Main_Checkpoint_MiniMaxH3Image_Config,
    Main_Diffusers_MiniMaxH3Image_Config,
)
from invokeai.backend.model_manager.load.model_loaders.minimax_h3_image import (
    MiniMaxH3ImageCheckpointModel,
    MiniMaxH3ImageDiffusersModel,
)
from invokeai.backend.model_manager.taxonomy import ModelType, SubModelType
from invokeai.backend.quantization.int8_convrot import Int8ConvrotLinear
from tests.fixtures.quantized_payloads import comfy_quant_marker, quantize_convrot

# hidden 8, 2 heads x head_dim 8, ffn 16, 1 block + 1 refiner block, patch_dim 4 (in_channels 1), 6 PDD heads.
TINY = {
    "num_attention_heads": 2,
    "attention_head_dim": 8,
    "hidden_size": 8,
    "num_layers": 1,
    "num_refiner_layers": 1,
    "ffn_dim": 16,
    "in_channels": 1,
    "text_dim": 6,
    "rope_freq_dim": 1,
    "num_pdd_heads": 6,
}
GRID, CURVE_DIM, PATCH_DIM = 5, 3, 4


def _tiny_model() -> MiniMaxH3ImagePrunedTransformer2DModel:
    torch.manual_seed(0)
    model = MiniMaxH3ImagePrunedTransformer2DModel(**TINY, adaln_curve_grid=GRID, adaln_curve_dim=CURVE_DIM)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(torch.randn_like(parameter))
        model.adaln_t_table.copy_(torch.randn(GRID, CURVE_DIM))
    return model


def _remote_layout(model: MiniMaxH3ImagePrunedTransformer2DModel) -> dict[str, torch.Tensor]:
    """The model's weights as Comfy's file stores them: the inverse of the loader's key conversion, written
    independently of it (fused qkv, swapped SwiGLU halves, one PDD head bank of head 0 plus offsets)."""
    sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    out: dict[str, torch.Tensor] = {"rope.inv_freq": torch.zeros(TINY["rope_freq_dim"])}

    def rename(key: str) -> str:
        for new, old in (
            ("token_refiner.blocks.", "token_refiner.refiner_blocks."),
            ("blocks.", "transformer_blocks."),
            ("final_layer.adaln_proj.linear.", "norm_out.linear."),
            ("final_layer.norm.", "norm_out.norm."),
            ("video_patch_proj.", "proj_in."),
            ("condition_proj.", "context_embedder."),
        ):
            if key.startswith(old):
                key = new + key[len(old) :]
                break
        for new, old in (
            (".attn.q_norm.", ".attn.norm_q."),
            (".attn.k_norm.", ".attn.norm_k."),
            (".attn.out_proj.", ".attn.to_out.0."),
            (".mlp.fc2.", ".ff.net.2."),
        ):
            key = key.replace(old, new)
        return key

    heads = {k: sd.pop(k) for k in list(sd) if k.startswith("pdd_proj_out.")}
    for key, tensor in sd.items():
        if ".attn.to_k." in key or ".attn.to_v." in key:
            continue
        if ".attn.to_q." in key:
            parts = [sd[key.replace(".to_q.", f".{p}.")] for p in ("to_q", "to_k", "to_v")]
            out[rename(key.replace(".to_q.", ".qkv_proj."))] = torch.cat(parts)
        elif ".ff.net.0.proj." in key:
            half = tensor.shape[0] // 2
            out[rename(key.replace(".ff.net.0.proj.", ".mlp.fc1."))] = torch.cat([tensor[half:], tensor[:half]])
        else:
            out[rename(key)] = tensor
    for suffix in ("weight", "bias"):
        first = heads[f"pdd_proj_out.0.{suffix}"]
        out[f"final_layer.video_out.{suffix}"] = torch.cat(
            [first] + [heads[f"pdd_proj_out.{k}.{suffix}"] - first for k in range(1, TINY["num_pdd_heads"])]
        )
    # The pruned AdaLN projections are stored half precision in the real files.
    for key in out:
        if "adaln_proj.linear" in key:
            out[key] = out[key].to(torch.float16)
    return out


def _loader() -> MiniMaxH3ImageCheckpointModel:
    loader = object.__new__(MiniMaxH3ImageCheckpointModel)
    loader._ram_cache = SimpleNamespace(memory_manager=SimpleNamespace(admit_construction=MagicMock()))
    loader._logger = MagicMock()
    return loader


def test_a_pruned_file_loads_strictly_with_the_float32_islands_kept(tmp_path: Path) -> None:
    model = _tiny_model()
    path = tmp_path / "minimax_h3_image_pruned.safetensors"
    save_file(_remote_layout(model), str(path))

    loaded = _loader()._load_transformer_from_singlefile(
        Main_Checkpoint_MiniMaxH3Image_Config.model_construct(path=str(path))
    )

    # bf16 on CPU for the block stack; the table, AdaLN projections, patch projection and heads stay float32 and exact.
    block = loaded.transformer_blocks[0]
    assert loaded.adaln_t_table.dtype == torch.float32
    torch.testing.assert_close(loaded.adaln_t_table, model.adaln_t_table, rtol=0, atol=0)
    assert block.adaln_proj.linear.weight.dtype == torch.float32
    torch.testing.assert_close(
        block.adaln_proj.linear.weight,
        model.transformer_blocks[0].adaln_proj.linear.weight.half().float(),
        rtol=0,
        atol=0,
    )
    assert loaded.proj_in.weight.dtype == torch.float32
    assert block.norm1.weight.dtype != torch.float32
    # The bank decodes back to the heads it was built from.
    for head in range(TINY["num_pdd_heads"]):
        torch.testing.assert_close(loaded.pdd_proj_out[head].weight, model.pdd_proj_out[head].weight, atol=1e-5, rtol=0)
    torch.testing.assert_close(
        block.attn.to_v.weight.float(), model.transformer_blocks[0].attn.to_v.weight.bfloat16().float(), rtol=0, atol=0
    )
    torch.testing.assert_close(
        block.ff.net[0].proj.weight.float(),
        model.transformer_blocks[0].ff.net[0].proj.weight.bfloat16().float(),
        rtol=0,
        atol=0,
    )


def test_an_int8_layer_stays_int8_resident(tmp_path: Path) -> None:
    model = _tiny_model()
    layout = _remote_layout(model)
    payload = quantize_convrot(layout["blocks.0.attn.out_proj.weight"], group_size=4)
    layout["blocks.0.attn.out_proj.weight"] = payload.codes
    layout["blocks.0.attn.out_proj.weight_scale"] = payload.scale
    layout["blocks.0.attn.out_proj.comfy_quant"] = comfy_quant_marker(
        {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 4}
    )
    path = tmp_path / "minimax_h3_image_pruned_int8_convrot.safetensors"
    save_file(layout, str(path))

    loaded = _loader()._load_transformer_from_singlefile(
        Main_Checkpoint_MiniMaxH3Image_Config.model_construct(path=str(path))
    )

    assert isinstance(loaded.transformer_blocks[0].attn.to_out[0], Int8ConvrotLinear)
    assert loaded.transformer_blocks[0].norm1.weight.dtype != torch.int8


@pytest.mark.parametrize(
    "layer",
    ["blocks.0.adaln_proj.linear", "final_layer.adaln_proj.linear", "video_patch_proj", "final_layer.video_out"],
)
def test_an_int8_float32_island_is_decoded(tmp_path: Path, layer: str) -> None:
    """These layers' forwards cast their input to the weight's dtype, so one kept packed would run in int8. The same
    file with that layer stored dense, at the values its codes stand for, must give the same output on every step."""
    layout = {key: tensor.contiguous() for key, tensor in _remote_layout(_tiny_model()).items()}
    weight = layout[f"{layer}.weight"].float()
    scale = weight.abs().amax(dim=1, keepdim=True) / 127
    codes = (weight / scale).round().to(torch.int8)
    packed = layout | {
        f"{layer}.weight": codes,
        f"{layer}.weight_scale": scale,
        f"{layer}.comfy_quant": comfy_quant_marker({"format": "int8_tensorwise"}),
    }
    dense = layout | {f"{layer}.weight": codes.float() * scale}

    def load(name: str, tensors: dict[str, torch.Tensor]) -> MiniMaxH3ImagePrunedTransformer2DModel:
        path = tmp_path / f"{name}.safetensors"
        save_file(tensors, str(path))
        return _loader()._load_transformer_from_singlefile(
            Main_Checkpoint_MiniMaxH3Image_Config.model_construct(path=str(path))
        )

    loaded, reference = load("packed", packed), load("dense", dense)
    assert not any(isinstance(module, Int8ConvrotLinear) for module in loaded.modules())
    inputs = {
        "hidden_states": torch.randn(1, 4, PATCH_DIM, generator=torch.Generator().manual_seed(1)),
        "encoder_hidden_states": torch.randn(1, 2, TINY["text_dim"], generator=torch.Generator().manual_seed(2)),
        "timestep": torch.tensor([0.3]),
        "timestep_indices": torch.zeros(6, dtype=torch.long),
        "token_tags": torch.tensor([1, 1, 0, 0, 0, 0]),
        "position_ids": torch.arange(18, dtype=torch.float32).reshape(6, 3),
        "image_indices": torch.arange(2, 6),
        "text_indices": torch.arange(2),
    }
    with torch.no_grad():
        for step in range(2):
            expected = reference(**inputs, pdd_step_index=step).sample
            assert expected.abs().max() > 0
            torch.testing.assert_close(loaded(**inputs, pdd_step_index=step).sample, expected, rtol=1e-5, atol=1e-5)


def test_a_declared_foreign_format_is_refused_before_the_tensor_read(tmp_path: Path) -> None:
    path = tmp_path / "minimax_h3_image.safetensors"
    save_file(
        _remote_layout(_tiny_model()),
        str(path),
        metadata={
            "_quantization_metadata": json.dumps({"format_version": "1.0", "layers": {"x": {"format": "nvfp4"}}})
        },
    )
    with pytest.raises(ValueError, match="nvfp4"):
        _loader()._load_transformer_from_singlefile(
            Main_Checkpoint_MiniMaxH3Image_Config.model_construct(path=str(path))
        )


@pytest.mark.parametrize("submodel_type", [None, SubModelType.VAE, SubModelType.TextEncoder])
def test_the_checkpoint_loader_serves_only_the_transformer(submodel_type) -> None:
    config = Main_Checkpoint_MiniMaxH3Image_Config.model_construct(path="x")
    with pytest.raises(ValueError, match="contain only the transformer"):
        _loader()._load_model(config, submodel_type)


def _diffusers_config(root: Path) -> Main_Diffusers_MiniMaxH3Image_Config:
    return Main_Diffusers_MiniMaxH3Image_Config.model_construct(
        path=str(root),
        submodels={
            SubModelType.Transformer: SubmodelDefinition(
                path_or_prefix="transformer_diffusers", model_type=ModelType.Main
            ),
            SubModelType.Tokenizer: SubmodelDefinition(path_or_prefix="tok", model_type=ModelType.Qwen3VLEncoder),
        },
    )


def test_the_diffusers_loader_reads_the_recorded_subfolders(tmp_path: Path) -> None:
    from diffusers import MiniMaxH3ImageTransformer2DModel

    MiniMaxH3ImageTransformer2DModel(
        **TINY, freq_dim=4, time_embed_hidden_dim=8, time_embed_dim=CURVE_DIM
    ).save_pretrained(tmp_path / "transformer_diffusers")
    loader = object.__new__(MiniMaxH3ImageDiffusersModel)

    model = loader._load_model(_diffusers_config(tmp_path), SubModelType.Transformer)

    assert isinstance(model, MiniMaxH3ImageTransformer2DModel)
    # Sized from the folder it loads from, not from a `transformer/` that does not exist.
    assert loader.get_size_fs(_diffusers_config(tmp_path), tmp_path, SubModelType.Transformer) > 0


def test_the_tokenizer_is_sized_from_its_recorded_subfolder(tmp_path: Path) -> None:
    (tmp_path / "tok").mkdir()
    (tmp_path / "tok" / "tokenizer.json").write_bytes(b"x" * 100)
    loader = object.__new__(MiniMaxH3ImageDiffusersModel)

    size, host = loader._get_load_size_estimates(
        _diffusers_config(tmp_path), tmp_path, SubModelType.Tokenizer, include_host=True
    )
    assert size >= 100
    assert isinstance(host, int) and host > size


def test_a_components_only_folder_names_what_to_select_instead(tmp_path: Path) -> None:
    (tmp_path / "transformer_diffusers").mkdir()
    (tmp_path / "text_encoder").mkdir()
    loader = object.__new__(MiniMaxH3ImageDiffusersModel)
    config = Main_Diffusers_MiniMaxH3Image_Config.model_construct(path=str(tmp_path), submodels={})

    with pytest.raises(ValueError, match="select the single-file transformer"):
        loader._load_model(config, SubModelType.Transformer)
    with pytest.raises(ValueError, match="select the 32B text encoder"):
        loader._load_model(config, SubModelType.TextEncoder)
