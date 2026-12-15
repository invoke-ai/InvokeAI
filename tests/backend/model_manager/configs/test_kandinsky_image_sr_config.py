"""Identification of Kandinsky ImageSR models: each layout is claimed by its own config and by nothing else.

The stripped fixtures of the released Diffusers folder, the GGUF and the FP8 file
(`tests/model_identification/stripped_models`) pin the real layouts. The INT8 ConvRot build is identified by the
markers it carries, which a stripped file does not keep, so it is checked on tiny real files in the release's layout
(`checkpoint_fixtures.py`), as are the FP8 file's refusals. Identification reads no FP8 marker's contents.
"""

import json
from pathlib import Path

import gguf
import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from invokeai.backend.model_manager.configs.factory import ModelConfigFactory
from invokeai.backend.model_manager.configs.identification_utils import InvalidMatchError, NotAMatchError
from invokeai.backend.model_manager.configs.kandinsky_image_sr import (
    KandinskyImageSR_Checkpoint_Config,
    KandinskyImageSR_Diffusers_Config,
    KandinskyImageSR_GGUF_Config,
)
from invokeai.backend.model_manager.model_on_disk import ModelOnDisk
from invokeai.backend.model_manager.taxonomy import ModelFormat, ModelType
from tests.backend.kandinsky_image_sr.checkpoint_fixtures import (
    TABLE_LAYOUT_CONFIG,
    TINY_CONFIG,
    embedded_config,
    int8_state_dict,
    quantizable_weights,
    table_layout_state_dict,
    tiny_state_dict,
    write_gguf,
    write_int8,
    write_table_layout,
)
from tests.model_identification.stripped_model_on_disk import StrippedModelOnDisk

KANDINSKY_CONFIGS = (
    KandinskyImageSR_Diffusers_Config,
    KandinskyImageSR_GGUF_Config,
    KandinskyImageSR_Checkpoint_Config,
)
STRIPPED_MODELS = Path(__file__).parents[3] / "model_identification" / "stripped_models"
# A hash is not what is under test, and hashing reads the whole file.
OVERRIDES = {"hash": "blake3:test"}


def _stripped_fixtures() -> list[tuple[Path, dict]]:
    fixtures = []
    for directory in sorted(p for p in STRIPPED_MODELS.iterdir() if p.is_dir()):
        metadata = json.loads((directory / "__test_metadata__.json").read_text(encoding="utf-8"))
        path = directory / metadata["file_name"] if metadata.get("file_name") else directory
        fixtures.append((path, metadata))
    return fixtures


def _is_kandinsky(metadata: dict) -> bool:
    return metadata.get("expected_config_attrs", {}).get("type") == ModelType.KandinskyImageSR.value


def identify(path: Path, mod: ModelOnDisk | None = None):
    return ModelConfigFactory.from_model_on_disk(mod or ModelOnDisk(path), dict(OVERRIDES), allow_unknown=False)


@pytest.mark.parametrize(
    ("path", "expected_format"),
    [
        (path, metadata["expected_config_attrs"]["format"])
        for path, metadata in _stripped_fixtures()
        if _is_kandinsky(metadata)
    ],
)
def test_the_released_layouts_match_only_their_own_config(path: Path, expected_format: str) -> None:
    result = identify(path, StrippedModelOnDisk(path))
    assert [(m.type, m.format.value) for m in result.all_matches] == [(ModelType.KandinskyImageSR, expected_format)]


def _is_stripped(path: Path) -> bool:
    """Whether a fixture is stored stripped (JSON) rather than whole, as a model identification cannot strip is."""
    if path.is_dir():
        return True
    with open(path, "rb") as file:
        return file.read(1) == b"{"


def test_no_other_model_is_claimed_by_a_kandinsky_config() -> None:
    claimed = []
    for path, metadata in _stripped_fixtures():
        if _is_kandinsky(metadata):
            continue
        mod = StrippedModelOnDisk(path) if _is_stripped(path) else ModelOnDisk(path)
        for config_class in KANDINSKY_CONFIGS:
            try:
                config_class.from_model_on_disk(mod, dict(OVERRIDES))
            except NotAMatchError:
                continue
            except Exception as e:
                claimed.append(
                    f"{path.parent.name}/{path.name}: {config_class.__name__} raised {type(e).__name__}: {e}"
                )
            else:
                claimed.append(f"{path.parent.name}/{path.name}: {config_class.__name__}")
    assert claimed == []


def test_a_gguf_in_the_releases_layout_is_identified(tmp_path: Path) -> None:
    path = tmp_path / "tiny.gguf"
    write_gguf(path)
    result = identify(path)
    assert [type(m) for m in result.all_matches] == [KandinskyImageSR_GGUF_Config]
    assert result.config is not None and result.config.format is ModelFormat.GGUFQuantized


def test_an_int8_convrot_file_in_the_releases_layout_is_identified(tmp_path: Path) -> None:
    path = tmp_path / "tiny.safetensors"
    write_int8(path)
    result = identify(path)
    assert [type(m) for m in result.all_matches] == [KandinskyImageSR_Checkpoint_Config]


def test_an_fp8_file_in_the_builds_layout_is_identified(tmp_path: Path) -> None:
    path = tmp_path / "tiny.safetensors"
    write_table_layout(path)
    result = identify(path)
    assert [type(m) for m in result.all_matches] == [KandinskyImageSR_Checkpoint_Config]


def test_a_gguf_of_another_architecture_is_not_claimed(tmp_path: Path) -> None:
    path = tmp_path / "other.gguf"
    write_gguf(path, architecture="flux")
    with pytest.raises(NotAMatchError):
        KandinskyImageSR_GGUF_Config.from_model_on_disk(ModelOnDisk(path), dict(OVERRIDES))


def test_a_safetensors_file_without_the_embedded_config_is_not_claimed(tmp_path: Path) -> None:
    path = tmp_path / "plain.safetensors"
    write_int8(path, metadata={"format": "pt"})
    with pytest.raises(NotAMatchError):
        KandinskyImageSR_Checkpoint_Config.from_model_on_disk(ModelOnDisk(path), dict(OVERRIDES))


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        ("drop a block tensor", "missing tensor"),
        ("int4 marker", "int4_tensorwise"),
        ("unbaked config", "baked"),
        ("config not JSON", "not JSON"),
    ],
)
def test_a_damaged_kandinsky_file_is_refused_with_the_reason(tmp_path: Path, damage: str, message: str) -> None:
    """Recognized by its embedded config, so refused rather than left to another config or installed as unknown."""
    tensors = int8_state_dict()
    metadata = {"kandinsky-imagesr.transformer_config": embedded_config()}
    if damage == "drop a block tensor":
        del tensors["visual_transformer_blocks.1.self_attention.query_norm.weight"]
    elif damage == "int4 marker":
        layer = sorted(quantizable_weights())[0].removesuffix(".weight")
        marker = {"format": "int4_tensorwise", "convrot": True, "convrot_groupsize": 64}
        tensors[f"{layer}.comfy_quant"] = torch.tensor(list(json.dumps(marker).encode()), dtype=torch.uint8)
    elif damage == "unbaked config":
        metadata = {
            "kandinsky-imagesr.transformer_config": json.dumps({**TINY_CONFIG, "baked_visual_modulation": False})
        }
    else:
        metadata = {"kandinsky-imagesr.transformer_config": "{not json"}
    path = tmp_path / "damaged.safetensors"
    write_int8(path, tensors, metadata=metadata)

    result = identify(path)
    assert result.config is None
    assert [message in str(e) for e in result.invalid_matches] == [True]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"num_visual_blocks": 1_000_000}, "declares 1000000 blocks, but the file holds 2"),
        ({"model_dim": 65}, "is not a whole number of 32-wide heads"),
        ({"axes_dims": "abc"}, "axes_dims must hold 3 integers"),
        ({"patch_size": [2, 2]}, "patch_size must hold 3 integers"),
        ({"patch_size": [2, 2, 2]}, "does not patch a single frame"),
        ({"baked_timesteps": []}, "baked_timesteps must be a non-empty list"),
        ({"out_visual_dim": 4}, "in_visual_dim and out_visual_dim differ"),
        ({"baked_out_modulation": True}, r"unknown ['baked_out_modulation']"),
    ],
)
def test_an_embedded_config_is_checked_before_anything_is_built_from_it(
    tmp_path: Path, change: dict, message: str
) -> None:
    """A malformed config is refused with its reason, not left to fail inside the constructor or the forward; a
    million declared blocks are refused against the file's two before a model of that size is built."""
    path = tmp_path / "crafted.safetensors"
    write_int8(path, metadata={"kandinsky-imagesr.transformer_config": json.dumps({**TINY_CONFIG, **change})})
    result = identify(path)
    assert result.config is None
    assert [message in str(e) for e in result.invalid_matches] == [True]


def test_a_gguf_of_the_architecture_without_its_config_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "no_config.gguf"
    writer = gguf.GGUFWriter(str(path), "kandinsky-imagesr")
    writer.add_tensor("time_embed_table", np.zeros((2, 32), dtype=np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    with pytest.raises(InvalidMatchError, match="carries no kandinsky-imagesr.transformer_config"):
        KandinskyImageSR_GGUF_Config.from_model_on_disk(ModelOnDisk(path), dict(OVERRIDES))


def _pipeline_folder(root: Path, transformer_config: dict) -> Path:
    (root / "transformer").mkdir(parents=True)
    (root / "model_index.json").write_text(
        json.dumps({"_class_name": "KandinskyImageSRPipeline", "transformer": ["kandinsky_image_sr", "X"]})
    )
    (root / "transformer" / "config.json").write_text(json.dumps(transformer_config))
    return root


@pytest.mark.parametrize("sharded", [False, True])
def test_a_folder_declaring_more_blocks_than_its_weights_hold_is_refused_before_anything_builds_them(
    tmp_path: Path, sharded: bool
) -> None:
    """The folder's config is not built at identification, but the loader's `from_pretrained` would build every block
    it declares; the weights' headers (or shard index) hold the folder to the two blocks it has."""
    folder = _pipeline_folder(tmp_path, {**TINY_CONFIG, "num_visual_blocks": 1_000_000})
    weights = tiny_state_dict()
    if sharded:
        names = sorted(weights)
        shards = {"part-1.safetensors": names[::2], "part-2.safetensors": names[1::2]}
        for shard, keys in shards.items():
            save_file({key: weights[key] for key in keys}, str(folder / "transformer" / shard))
        weight_map = {key: shard for shard, keys in shards.items() for key in keys}
        index = folder / "transformer" / "diffusion_pytorch_model.safetensors.index.json"
        index.write_text(json.dumps({"metadata": {}, "weight_map": weight_map}))
    else:
        save_file(weights, str(folder / "transformer" / "diffusion_pytorch_model.safetensors"))
    with pytest.raises(InvalidMatchError, match="declares 1000000 blocks, but the file holds 2"):
        KandinskyImageSR_Diffusers_Config.from_model_on_disk(ModelOnDisk(folder), dict(OVERRIDES))


def test_a_diffusers_folder_with_an_unbaked_transformer_is_refused(tmp_path: Path) -> None:
    unbaked = {key: value for key, value in TINY_CONFIG.items() if key != "baked_visual_modulation"}
    with pytest.raises(InvalidMatchError, match="baked"):
        KandinskyImageSR_Diffusers_Config.from_model_on_disk(
            ModelOnDisk(_pipeline_folder(tmp_path, unbaked)), dict(OVERRIDES)
        )


def test_a_diffusers_folder_cannot_bake_the_output_modulation(tmp_path: Path) -> None:
    # `from_pretrained` would load such a model with a zero output table instead of failing.
    folder = _pipeline_folder(tmp_path, {**TINY_CONFIG, "baked_out_modulation": True})
    with pytest.raises(InvalidMatchError, match=r"unknown \['baked_out_modulation'\]"):
        KandinskyImageSR_Diffusers_Config.from_model_on_disk(ModelOnDisk(folder), dict(OVERRIDES))


TORCHAO = {"quantization_config": {"quant_method": "torchao", "quant_type": {"default": {"_type": "Float8"}}}}


def test_a_torchao_quantized_transformer_is_refused_by_name(tmp_path: Path) -> None:
    folder = _pipeline_folder(tmp_path / "pipeline", {**TINY_CONFIG, **TORCHAO})
    with pytest.raises(InvalidMatchError, match="torchao quantization, which is not supported"):
        KandinskyImageSR_Diffusers_Config.from_model_on_disk(ModelOnDisk(folder), dict(OVERRIDES))

    # As the TorchAO FP8 build ships: the transformer's own folder.
    transformer = tmp_path / "transformer_only"
    transformer.mkdir()
    (transformer / "config.json").write_text(
        json.dumps({"_class_name": "KandinskyImageSRBakedTransformer3DModel", **TINY_CONFIG, **TORCHAO})
    )
    with pytest.raises(InvalidMatchError, match="transformer folder, which cannot be installed: .*torchao"):
        KandinskyImageSR_Diffusers_Config.from_model_on_disk(ModelOnDisk(transformer), dict(OVERRIDES))


def _fp8_layer() -> str:
    return sorted(quantizable_weights({**TINY_CONFIG, "baked_out_modulation": True}))[0].removesuffix(".weight")


def _damage_fp8(tensors: dict[str, torch.Tensor], metadata: dict[str, str], damage: str) -> None:
    layer = _fp8_layer()
    match damage:
        case "unbaked sibling":
            unbaked = {key: value for key, value in TABLE_LAYOUT_CONFIG.items() if key != "baked_modulation"}
            metadata["kandinsky_image_sr_config"] = json.dumps(unbaked)
        case "unknown quantization":
            metadata["kandinsky_image_sr_config"] = json.dumps({**TABLE_LAYOUT_CONFIG, "weight_quantization": "int8"})
        case "both metadata keys":
            metadata["kandinsky-imagesr.transformer_config"] = embedded_config()
        case "wrong table width":
            key = "visual_transformer_blocks.0.visual_modulation.table"
            tensors[key] = tensors[key][:, : 8 * TINY_CONFIG["model_dim"]].contiguous()
        case "missing scale":
            del tensors[f"{layer}.weight_scale"]
        case "weight not float8":
            tensors[f"{layer}.weight"] = tensors[f"{layer}.weight"].to(torch.bfloat16)
        case "float8 without marker and scale":
            del tensors[f"{layer}.comfy_quant"], tensors[f"{layer}.weight_scale"]
        case "integer tensor":
            tensors["time_embed_table"] = tensors["time_embed_table"].to(torch.int32)
        case "drop a block tensor":
            del tensors["visual_transformer_blocks.1.self_attention.query_norm.weight"]
        case _:
            raise AssertionError(damage)


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        ("unbaked sibling", "computes its modulation at run time"),
        ("unknown quantization", "weight_quantization 'int8' is not supported"),
        ("both metadata keys", "carries both"),
        ("wrong table width", "not one 576-wide row"),
        ("missing scale", "lacks its"),
        ("weight not float8", "has a quantization marker but is torch.bfloat16"),
        ("float8 without marker and scale", "stored as torch.float8_e4m3fn, without a marker and a scale"),
        ("integer tensor", "stored as torch.int32"),
        ("drop a block tensor", "missing tensor"),
    ],
)
def test_a_damaged_fp8_file_is_refused_with_the_reason(tmp_path: Path, damage: str, message: str) -> None:
    """Recognized by its embedded config, so refused rather than left to another config or installed as unknown."""
    tensors = table_layout_state_dict()
    metadata = {"kandinsky_image_sr_config": json.dumps(TABLE_LAYOUT_CONFIG)}
    _damage_fp8(tensors, metadata, damage)
    path = tmp_path / "damaged.safetensors"
    write_table_layout(path, tensors, metadata=metadata)

    result = identify(path)
    assert result.config is None
    assert [message in str(e) for e in result.invalid_matches] == [True]
