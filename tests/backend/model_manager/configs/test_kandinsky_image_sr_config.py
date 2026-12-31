"""Identification of Kandinsky ImageSR models: each layout is claimed by its own config and by nothing else.

The stripped fixtures of the released Diffusers folder, the GGUF and the FP8 file
(`tests/model_identification/stripped_models`) pin the real layouts. The INT8 ConvRot build is identified by the
markers it carries, which a stripped file does not keep, so it is checked on tiny real files in the release's layout
(`checkpoint_fixtures.py`), as are the FP8 file's refusals. The FP8 fixture records its markers' contents.
"""

import json
from pathlib import Path

import gguf
import numpy as np
import pytest
import torch
from safetensors.torch import load_file, save_file

from invokeai.backend.kandinsky_image_sr.checkpoint import TABLE_LAYOUT_CONFIG_KEY, TRANSFORMER_CONFIG_KEY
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
    INT8_MARKER,
    TABLE_LAYOUT_CONFIG,
    TINY_CONFIG,
    embedded_config,
    int8_state_dict,
    mark_layer,
    quantizable_weights,
    rewrite_pipeline_weights,
    shard_pipeline,
    table_layout_state_dict,
    tiny_state_dict,
    write_gguf,
    write_int8,
    write_pipeline,
    write_shards,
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


def identify(path: Path, mod: ModelOnDisk | None = None, *, allow_unknown: bool = False):
    return ModelConfigFactory.from_model_on_disk(mod or ModelOnDisk(path), dict(OVERRIDES), allow_unknown=allow_unknown)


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
        ({"ff_dim": 2**62}, "does not build the transformer"),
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
        write_shards(folder / "transformer", weights)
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


def test_a_saved_pipeline_folder_is_identified(tmp_path: Path) -> None:
    folder = write_pipeline(tmp_path)
    result = identify(folder)
    assert [type(m) for m in result.all_matches] == [KandinskyImageSR_Diffusers_Config]


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (lambda tensors: tensors.pop("time_embed_table"), "missing tensor.*time_embed_table"),
        (
            lambda tensors: tensors.pop("visual_transformer_blocks.1.visual_modulation_table"),
            "missing tensor.*visual_modulation_table",
        ),
        (lambda tensors: tensors.update(stray=torch.zeros(1)), "1 unexpected.*stray"),
        (lambda tensors: tensors.update(time_embed_table=torch.zeros(3, 32)), r"'time_embed_table' is \(3, 32\)"),
    ],
    ids=["time table", "block modulation table", "stray tensor", "table shape"],
)
def test_a_folder_whose_weights_are_not_its_configs_state_dict_is_refused(tmp_path: Path, edit, message: str) -> None:
    """A table is a persistent buffer: `from_pretrained` leaves a missing one at zeros with a warning, so the folder's
    tensors have to be exactly the ones the config builds."""
    folder = write_pipeline(tmp_path)
    rewrite_pipeline_weights(folder, edit)
    with pytest.raises(InvalidMatchError, match=message):
        KandinskyImageSR_Diffusers_Config.from_model_on_disk(ModelOnDisk(folder), dict(OVERRIDES))


def test_a_sharded_folder_missing_a_table_is_refused(tmp_path: Path) -> None:
    folder = write_pipeline(tmp_path)
    (folder / "transformer" / "diffusion_pytorch_model.safetensors").unlink()
    weights = tiny_state_dict()
    del weights["time_embed_table"]
    write_shards(folder / "transformer", weights)
    with pytest.raises(InvalidMatchError, match="missing tensor.*time_embed_table"):
        KandinskyImageSR_Diffusers_Config.from_model_on_disk(ModelOnDisk(folder), dict(OVERRIDES))


def test_a_shard_index_that_does_not_list_what_its_shards_hold_is_refused(tmp_path: Path) -> None:
    """diffusers takes a sharded model's missing keys from the index, not from the shards."""
    folder = write_pipeline(tmp_path)
    weight_map = shard_pipeline(folder)
    del weight_map["time_embed_table"]
    index = folder / "transformer" / "diffusion_pytorch_model.safetensors.index.json"
    index.write_text(json.dumps({"metadata": {}, "weight_map": weight_map}))
    with pytest.raises(InvalidMatchError, match="does not hold exactly the tensors .* assigns to it"):
        KandinskyImageSR_Diffusers_Config.from_model_on_disk(ModelOnDisk(folder), dict(OVERRIDES))


def test_a_tensor_held_by_a_shard_the_index_does_not_assign_it_to_is_refused(tmp_path: Path) -> None:
    """Every tensor of every shard is loaded, so a second copy of the table with other values in the other shard
    could overwrite the intended one at load, while the union of the headers looks complete."""
    folder = write_pipeline(tmp_path)
    weight_map = shard_pipeline(folder)
    other = next(shard for shard in set(weight_map.values()) if shard != weight_map["time_embed_table"])
    shard = folder / "transformer" / other
    tensors = load_file(shard)
    tensors["time_embed_table"] = tiny_state_dict()["time_embed_table"] + 1
    save_file(tensors, str(shard))
    with pytest.raises(
        InvalidMatchError,
        match=f"{other} does not hold exactly the tensors.*missing \\[\\], extra \\['time_embed_table'\\]",
    ):
        KandinskyImageSR_Diffusers_Config.from_model_on_disk(ModelOnDisk(folder), dict(OVERRIDES))


@pytest.mark.parametrize("escape", ["relative", "absolute"])
def test_a_shard_index_naming_a_file_outside_the_folder_is_refused(tmp_path: Path, escape: str) -> None:
    """The file outside holds exactly the assigned tensors, so only the name can refuse it."""
    folder = write_pipeline(tmp_path / "model")
    weight_map = shard_pipeline(folder)
    transformer = folder / "transformer"
    outside = tmp_path / "outside.safetensors"
    (transformer / "part-2.safetensors").rename(outside)
    name = "../../outside.safetensors" if escape == "relative" else str(outside)
    (transformer / "diffusion_pytorch_model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {},
                "weight_map": {k: (name if v == "part-2.safetensors" else v) for k, v in weight_map.items()},
            }
        )
    )

    result = identify(folder, allow_unknown=True)
    assert result.config is None
    assert [("not a relative path inside the model folder" in str(e)) for e in result.invalid_matches] == [True]


@pytest.mark.parametrize("name", ["part-2.bin", "part-2.SAFETENSORS"])
def test_a_shard_diffusers_would_not_read_as_safetensors_is_refused(tmp_path: Path, name: str) -> None:
    """diffusers picks safetensors by the exact, case-sensitive extension and `torch.load`s anything else."""
    folder = write_pipeline(tmp_path)
    weight_map = shard_pipeline(folder)
    transformer = folder / "transformer"
    (transformer / "part-2.safetensors").rename(transformer / name)
    index = transformer / "diffusion_pytorch_model.safetensors.index.json"
    index.write_text(
        json.dumps(
            {
                "metadata": {},
                "weight_map": {k: (name if v == "part-2.safetensors" else v) for k, v in weight_map.items()},
            }
        )
    )
    with pytest.raises(InvalidMatchError, match="would not read as safetensors"):
        KandinskyImageSR_Diffusers_Config.from_model_on_disk(ModelOnDisk(folder), dict(OVERRIDES))


def test_a_config_whose_fields_diffusers_would_build_from_defaults_is_refused(tmp_path: Path) -> None:
    folder = write_pipeline(tmp_path)
    config_file = folder / "transformer" / "config.json"
    config_file.write_text(
        json.dumps({**json.loads(config_file.read_text()), "_use_default_values": ["baked_timesteps"]})
    )
    with pytest.raises(InvalidMatchError, match="_use_default_values names"):
        KandinskyImageSR_Diffusers_Config.from_model_on_disk(ModelOnDisk(folder), dict(OVERRIDES))


@pytest.mark.parametrize(
    "index",
    [{"weight_map": {}}, {"metadata": [], "weight_map": {}}, {"metadata": None, "weight_map": {}}],
    ids=["missing", "list", "null"],
)
def test_a_shard_index_without_a_metadata_object_is_refused_not_left_to_the_unknown_fallback(
    tmp_path: Path, index: dict
) -> None:
    """diffusers assigns into `index["metadata"]` and fails on anything but an object, after it was installed."""
    folder = write_pipeline(tmp_path)
    index["weight_map"] = shard_pipeline(folder)
    (folder / "transformer" / "diffusion_pytorch_model.safetensors.index.json").write_text(json.dumps(index))

    result = identify(folder, allow_unknown=True)
    assert result.config is None
    assert [("has no metadata object" in str(e)) for e in result.invalid_matches] == [True]


@pytest.mark.parametrize("shape", [[-1], ["a"]], ids=["negative", "not a number"])
def test_a_folder_header_with_an_impossible_shape_is_refused_with_its_reason(tmp_path: Path, shape: list) -> None:
    folder = write_pipeline(tmp_path)
    entry = {"dtype": "F32", "shape": shape, "data_offsets": [0, 4]}
    header = json.dumps({"time_embed_table": entry}).encode()
    weights = folder / "transformer" / "diffusion_pytorch_model.safetensors"
    weights.write_bytes(len(header).to_bytes(8, "little") + header + bytes(4))

    result = identify(folder, allow_unknown=True)

    assert result.config is None
    reason = (
        f"diffusion_pytorch_model.safetensors is not readable safetensors ('time_embed_table' has the shape {shape}"
    )
    assert [reason in str(e) for e in result.invalid_matches] == [True]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"layers_per_block": 1_000_000}, "declares 1000000 layers per block"),
        (
            {"block_out_channels": [32] * 4000, "down_block_types": ["DownEncoderBlock2D"] * 4000},
            "declares 2 layers per block in 4000 block",
        ),
        ({"layers_per_block": "x"}, "does not build an AutoencoderKL"),
        (
            {
                "layers_per_block": 0,
                "block_out_channels": [32] * 4000,
                "down_block_types": ["DownEncoderBlock2D"] * 4000,
            },
            "declares 0 layers per block in 4000 block",
        ),
    ],
    ids=["a million layers", "4000 blocks", "not a number", "no layers in 4000 blocks"],
)
def test_a_vae_config_is_checked_before_a_model_is_built_from_it(tmp_path: Path, change: dict, message: str) -> None:
    folder = write_pipeline(tmp_path)
    config = folder / "vae" / "config.json"
    config.write_text(json.dumps({**json.loads(config.read_text()), **change}))

    result = identify(folder, allow_unknown=True)

    assert result.config is None
    assert [message in str(e) for e in result.invalid_matches] == [True]


def test_only_the_file_from_pretrained_reads_counts_not_stray_safetensors_beside_it(tmp_path: Path) -> None:
    folder = write_pipeline(tmp_path)
    save_file({"stray": torch.zeros(1)}, str(folder / "transformer" / "extra.safetensors"))
    assert [type(m) for m in identify(folder).all_matches] == [KandinskyImageSR_Diffusers_Config]


def test_a_truncated_weights_header_refuses_the_folder_instead_of_falling_back_to_unknown(tmp_path: Path) -> None:
    folder = write_pipeline(tmp_path)
    weights = folder / "transformer" / "diffusion_pytorch_model.safetensors"
    weights.write_bytes(weights.read_bytes()[:40])
    result = identify(folder, allow_unknown=True)
    assert result.config is None
    assert [("not readable safetensors" in str(e)) for e in result.invalid_matches] == [True]


@pytest.mark.parametrize("target", ["transformer config", "shard index"])
def test_a_folder_whose_json_is_not_an_object_is_refused_not_left_to_the_unknown_fallback(
    tmp_path: Path, target: str
) -> None:
    folder = write_pipeline(tmp_path)
    transformer = folder / "transformer"
    if target == "transformer config":
        (transformer / "config.json").write_text("[]")
    else:
        (transformer / "diffusion_pytorch_model.safetensors.index.json").write_text("[]")

    result = identify(folder, allow_unknown=True)
    assert result.config is None
    assert [("is not a JSON object" in str(e)) for e in result.invalid_matches] == [True]


# The latent a tile has: 16 channels, 128x128. Anything else only fails once the node has encoded every tile.
INCOMPATIBLE_LATENTS = [
    pytest.param({"baked_latent_size": 64}, "baked_latent_size 64 is not the 128", id="latent size"),
    pytest.param(
        {"in_visual_dim": 4, "out_visual_dim": 4}, "in_visual_dim 4 is not the FLUX.1 VAE's 16 channels", id="channels"
    ),
]


@pytest.mark.parametrize(("change", "message"), INCOMPATIBLE_LATENTS)
@pytest.mark.parametrize("layout", ["folder", "gguf", "int8", "fp8"])
def test_a_transformer_of_another_latent_than_the_tiles_is_refused_in_every_layout(
    tmp_path: Path, layout: str, change: dict, message: str
) -> None:
    config = {**TINY_CONFIG, **change}
    with pytest.raises(InvalidMatchError, match=message):
        if layout == "folder":
            KandinskyImageSR_Diffusers_Config.from_model_on_disk(
                ModelOnDisk(write_pipeline(tmp_path, config)), dict(OVERRIDES)
            )
        elif layout == "gguf":
            path = tmp_path / "other.gguf"
            write_gguf(path, config)
            KandinskyImageSR_GGUF_Config.from_model_on_disk(ModelOnDisk(path), dict(OVERRIDES))
        elif layout == "int8":
            path = tmp_path / "other.safetensors"
            write_int8(path, int8_state_dict(config), metadata={TRANSFORMER_CONFIG_KEY: embedded_config(config)})
            KandinskyImageSR_Checkpoint_Config.from_model_on_disk(ModelOnDisk(path), dict(OVERRIDES))
        else:
            path = tmp_path / "other.safetensors"
            tensors = table_layout_state_dict({**config, "baked_out_modulation": True})
            write_table_layout(
                path, tensors, metadata={TABLE_LAYOUT_CONFIG_KEY: json.dumps({**TABLE_LAYOUT_CONFIG, **change})}
            )
            KandinskyImageSR_Checkpoint_Config.from_model_on_disk(ModelOnDisk(path), dict(OVERRIDES))


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        ("unbaked sibling", "computes its modulation at run time"),
        ("unknown quantization", "weight_quantization 'int8' is not supported"),
        ("both metadata keys", "carries both"),
        ("wrong table width", "not one 576-wide row"),
        ("missing scale", "lacks its"),
        ("weight not float8", "has a quantization marker but is torch.bfloat16"),
        ("float8 without marker and scale", "stored as torch.float8_e4m3fn, not float16, bfloat16 or float32"),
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


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        ("blockwise scale", r"has a \(2, 2\) scale for a \(64, 64\) weight"),
        ("rotation group not a power of 4", "rotated in groups of 512; a rotation is undone only in groups of a power"),
        ("rotation group wider than the layer", "rotated in groups of 256, which do not divide its input width 64"),
    ],
)
def test_an_int8_layer_the_linears_cannot_be_built_from_is_refused_at_install(
    tmp_path: Path, damage: str, message: str
) -> None:
    tensors = int8_state_dict()
    layer = "visual_transformer_blocks.0.self_attention.to_query"
    assert f"{layer}.weight" in quantizable_weights()
    if damage == "blockwise scale":
        tensors[f"{layer}.weight_scale"] = torch.ones(2, 2)
    else:
        marker = {**INT8_MARKER, "convrot_groupsize": 512 if "power" in damage else 256}
        tensors[f"{layer}.comfy_quant"] = torch.tensor(list(json.dumps(marker).encode()), dtype=torch.uint8)
    path = tmp_path / "damaged.safetensors"
    write_int8(path, tensors)

    with pytest.raises(InvalidMatchError, match=message):
        KandinskyImageSR_Checkpoint_Config.from_model_on_disk(ModelOnDisk(path), dict(OVERRIDES))
    result = identify(path, allow_unknown=True)
    assert result.config is None and len(result.invalid_matches) == 1


def test_a_one_dimensional_marked_tensor_is_identified_as_the_loader_dequantizes_it(tmp_path: Path) -> None:
    """Only a 2-D weight becomes an int8 linear; a marked norm weight is decoded at load, if it is not rotated."""
    layer = "visual_transformer_blocks.0.self_attention.query_norm"
    unrotated = {"format": "int8_tensorwise", "convrot": False}
    tensors = int8_state_dict()
    mark_layer(tensors, layer, unrotated)
    path = tmp_path / "marked_norm.safetensors"
    write_int8(path, tensors)
    assert [type(m) for m in identify(path).all_matches] == [KandinskyImageSR_Checkpoint_Config]

    mark_layer(tensors, layer)  # rotated: there is no input dimension to undo it over
    write_int8(path, tensors)
    with pytest.raises(InvalidMatchError, match="not 2-D"):
        KandinskyImageSR_Checkpoint_Config.from_model_on_disk(ModelOnDisk(path), dict(OVERRIDES))


def test_an_int8_table_outside_the_marked_weights_is_refused_at_install(tmp_path: Path) -> None:
    """A table has no scale or marker for the loader to apply, so its codes would load as raw values."""
    tensors = int8_state_dict()
    tensors["time_embed_table"] = torch.randint(-127, 128, tensors["time_embed_table"].shape, dtype=torch.int8)
    path = tmp_path / "int8_table.safetensors"
    write_int8(path, tensors)

    with pytest.raises(InvalidMatchError, match="time_embed_table.*int8"):
        KandinskyImageSR_Checkpoint_Config.from_model_on_disk(ModelOnDisk(path), dict(OVERRIDES))
    result = identify(path, allow_unknown=True)
    assert result.config is None and len(result.invalid_matches) == 1


@pytest.mark.parametrize("dtype", [torch.int32, torch.int8])
def test_a_non_floating_weight_scale_is_refused_at_install(tmp_path: Path, dtype: torch.dtype) -> None:
    """The loader would cast an integer scale silently, or an int8 one would fail later with a marker message."""
    tensors = int8_state_dict()
    scale = "visual_transformer_blocks.0.self_attention.to_query.weight_scale"
    tensors[scale] = torch.ones_like(tensors[scale], dtype=dtype)
    path = tmp_path / "integer_scale.safetensors"
    write_int8(path, tensors)

    with pytest.raises(InvalidMatchError, match=f"{scale}.*not float16, bfloat16 or float32"):
        KandinskyImageSR_Checkpoint_Config.from_model_on_disk(ModelOnDisk(path), dict(OVERRIDES))
    result = identify(path, allow_unknown=True)
    assert result.config is None and len(result.invalid_matches) == 1
