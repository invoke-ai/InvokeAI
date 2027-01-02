"""Identification of BiRefNet models: the Hugging Face folder and the single file, each claimed by its own config
and by nothing else, and refused when it is a BiRefNet that cannot be loaded."""

import json
import struct
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from invokeai.backend.birefnet.checkpoint import BACKBONES
from invokeai.backend.model_manager.configs.birefnet import BiRefNet_Checkpoint_Config, BiRefNet_Diffusers_Config
from invokeai.backend.model_manager.configs.factory import ModelConfigFactory
from invokeai.backend.model_manager.configs.identification_utils import InvalidMatchError, NotAMatchError
from invokeai.backend.model_manager.model_on_disk import ModelOnDisk
from invokeai.backend.model_manager.taxonomy import BaseModelType, ModelFormat, ModelSourceType, ModelType
from tests.backend.birefnet.checkpoint_fixtures import (
    SWIN_S,
    meta_state_dict,
    tiny_backbone,  # noqa: F401
    write_folder_config,
    write_real,
    write_stripped,
)
from tests.model_identification.stripped_model_on_disk import StrippedModelOnDisk

BIREFNET_CONFIGS = (BiRefNet_Diffusers_Config, BiRefNet_Checkpoint_Config)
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


def _is_birefnet(metadata: dict) -> bool:
    return metadata.get("expected_config_attrs", {}).get("type") == ModelType.BiRefNet.value


def _is_stripped(path: Path) -> bool:
    """Whether a fixture is stored stripped (JSON) rather than whole, as a model identification cannot strip is."""
    if path.is_dir():
        return True
    with open(path, "rb") as file:
        return file.read(1) == b"{"


def _single_file(tmp_path: Path, state_dict: dict[str, torch.Tensor], name: str = "birefnet.safetensors") -> Path:
    return write_stripped(tmp_path / name, state_dict)


def _folder(tmp_path: Path, state_dict: dict[str, torch.Tensor], name: str = "birefnet") -> Path:
    folder = tmp_path / name
    write_folder_config(folder)
    write_stripped(folder / "model.safetensors", state_dict)
    return folder


def _identify(path: Path, **overrides: object):
    return ModelConfigFactory.from_model_on_disk(
        StrippedModelOnDisk(path), {**OVERRIDES, **overrides}, allow_unknown=False
    )


def _identify_installing_unknown(mod: ModelOnDisk):
    """As the installer does by default: a model nothing claims comes back as an unknown model."""
    return ModelConfigFactory.from_model_on_disk(mod, dict(OVERRIDES), allow_unknown=True)


@pytest.mark.parametrize(
    ("path", "expected"),
    [(path, metadata["expected_config_attrs"]) for path, metadata in _stripped_fixtures() if _is_birefnet(metadata)],
)
def test_the_released_models_match_only_their_own_config(path: Path, expected: dict) -> None:
    result = ModelConfigFactory.from_model_on_disk(
        StrippedModelOnDisk(path), {"hash": "blake3:test", "source": "ZhengPeng7/" + path.name}, allow_unknown=False
    )
    assert [(m.type, m.format.value, m.base) for m in result.all_matches] == [
        (ModelType.BiRefNet, expected["format"], BaseModelType.Any)
    ]


def test_no_other_fixture_is_claimed_by_a_birefnet_config() -> None:
    claimed = []
    for path, metadata in _stripped_fixtures():
        if _is_birefnet(metadata):
            continue
        mod = StrippedModelOnDisk(path) if _is_stripped(path) else ModelOnDisk(path)
        for config_class in BIREFNET_CONFIGS:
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


@pytest.mark.parametrize("backbone", ["swin_v1_t", "swin_v1_l"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("layout", ["file", "folder"])
def test_every_supported_backbone_and_storage_dtype_is_identified_in_both_layouts(
    tmp_path: Path, backbone: str, dtype: torch.dtype, layout: str
) -> None:
    state_dict = meta_state_dict(BACKBONES[backbone], dtype)
    path = _single_file(tmp_path, state_dict) if layout == "file" else _folder(tmp_path, state_dict)

    result = _identify(path)

    assert isinstance(result.config, BiRefNet_Checkpoint_Config if layout == "file" else BiRefNet_Diffusers_Config)
    assert result.config.type is ModelType.BiRefNet and result.config.base is BaseModelType.Any
    assert result.config.format is (ModelFormat.Checkpoint if layout == "file" else ModelFormat.Diffusers)
    assert [type(m) for m in result.all_matches] == [type(result.config)]


@pytest.mark.parametrize(
    ("name", "resolution"),
    [
        ("ZhengPeng7/BiRefNet_HR", 2048),
        ("ZhengPeng7/BiRefNet_HR-matting", 2048),
        ("ZhengPeng7/BiRefNet_HR::model.safetensors", 2048),
        ("ZhengPeng7/BiRefNet_HR:fp16", 2048),
        ("BiRefNet HR", 2048),
        ("BiRefNet-HR (1).safetensors", 2048),
        ("https://huggingface.co/ZhengPeng7/BiRefNet_HR/resolve/main/model.safetensors", 2048),
        (r"D:\models\BiRefNet_HR\model.safetensors", 2048),
        (r"D:\models\HR\BiRefNet.safetensors", 1024),
        ("https://huggingface.co/ZhengPeng7/BiRefNet/resolve/main/hr/model.safetensors", 1024),
        ("birefnet_lite-2K", 2048),
        ("BiRefNet-HR.safetensors", 2048),
        ("ZhengPeng7/BiRefNet", 1024),
        ("ZhengPeng7/BiRefNet_lite", 1024),
        ("ZhengPeng7/BiRefNet-matting", 1024),
        ("ZhengPeng7/BiRefNet-dynamic", 1024),
        ("ZhengPeng7/BiRefNet-portrait", 1024),
        ("chromatic-birefnet", 1024),
        ("ZhengPeng7/BiRefNet-HRSOD", 1024),
        ("https://example.com/hr/birefnet.safetensors", 1024),
        ("https://example.com/2K/BiRefNet", 1024),
        ("HR-generic-segmenter", 1024),
        ("", 1024),
    ],
)
def test_the_default_resolution_comes_from_the_name(tmp_path: Path, name: str, resolution: int) -> None:
    path = _single_file(tmp_path / "x", meta_state_dict(BACKBONES["swin_v1_l"]))

    # A local install's source is a path, whose file and folder name count; anything else is read as one string.
    source_type = ModelSourceType.Path if "\\" in name else ModelSourceType.HFRepoID
    assert _identify(path, source=name, source_type=source_type).config.resolution == resolution  # type: ignore[union-attr]


def test_a_folder_named_for_the_hr_release_has_its_resolution(tmp_path: Path) -> None:
    folder = _folder(tmp_path, meta_state_dict(BACKBONES["swin_v1_l"]), name="BiRefNet_HR")

    assert _identify(folder).config.resolution == 2048  # type: ignore[union-attr]


def test_wrapper_prefixes_do_not_stop_a_checkpoint_from_being_identified(tmp_path: Path) -> None:
    plain = meta_state_dict(BACKBONES["swin_v1_t"])
    path = _single_file(tmp_path, {f"module.{name}": tensor for name, tensor in plain.items()})

    assert isinstance(_identify(path).config, BiRefNet_Checkpoint_Config)


def test_a_real_safetensors_file_is_read_from_its_header(tmp_path: Path, tiny_backbone) -> None:  # noqa: F811
    path = tmp_path / "tiny.safetensors"
    write_real(path, tiny_backbone, torch.float16)

    result = ModelConfigFactory.from_model_on_disk(ModelOnDisk(path), dict(OVERRIDES), allow_unknown=False)

    assert [type(m) for m in result.all_matches] == [BiRefNet_Checkpoint_Config]


# -- not a BiRefNet: not claimed, so the next config (or Unknown) gets the file ---------------------------------------


def test_a_file_that_is_only_a_swin_backbone_is_not_claimed(tmp_path: Path) -> None:
    backbone = {k: v for k, v in meta_state_dict(BACKBONES["swin_v1_l"]).items() if k.startswith("bb.")}
    path = _single_file(tmp_path, backbone)

    with pytest.raises(NotAMatchError, match="every part of a BiRefNet"):
        BiRefNet_Checkpoint_Config.from_model_on_disk(StrippedModelOnDisk(path), dict(OVERRIDES))


def test_a_file_that_is_not_safetensors_is_not_claimed(tmp_path: Path) -> None:
    path = _single_file(tmp_path, meta_state_dict(BACKBONES["swin_v1_t"]), name="birefnet.pth")

    with pytest.raises(NotAMatchError, match="not a safetensors file"):
        BiRefNet_Checkpoint_Config.from_model_on_disk(StrippedModelOnDisk(path), dict(OVERRIDES))


def test_a_folder_of_another_architecture_is_not_claimed(tmp_path: Path) -> None:
    folder = tmp_path / "other"
    write_folder_config(folder, architecture="SegformerForSemanticSegmentation")
    write_stripped(folder / "model.safetensors", meta_state_dict(BACKBONES["swin_v1_t"]))

    with pytest.raises(NotAMatchError, match="invalid class name"):
        BiRefNet_Diffusers_Config.from_model_on_disk(StrippedModelOnDisk(folder), dict(OVERRIDES))


@pytest.mark.parametrize("config_class", BIREFNET_CONFIGS)
def test_a_layout_is_not_claimed_by_the_config_of_the_other(tmp_path: Path, config_class: type) -> None:
    state_dict = meta_state_dict(BACKBONES["swin_v1_t"])
    wrong = (
        _folder(tmp_path, state_dict)
        if config_class is BiRefNet_Checkpoint_Config
        else _single_file(tmp_path, state_dict)
    )

    with pytest.raises(NotAMatchError):
        config_class.from_model_on_disk(StrippedModelOnDisk(wrong), dict(OVERRIDES))


# -- a BiRefNet that cannot be loaded: refused, not left to the next config ---------------------------------------------


def _drop(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {k: v for k, v in state_dict.items() if k != "decoder.conv_ms_spvn_4.weight"}


def _extra(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {**state_dict, "refiner.conv.weight": torch.empty(3, 3, device="meta")}


def _reshaped(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {**state_dict, "decoder.conv_out1.0.weight": torch.empty(2, 1, 1, 1, dtype=torch.float16, device="meta")}


def _integer_weight(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    weight = state_dict["decoder.conv_out1.0.weight"]
    return {**state_dict, "decoder.conv_out1.0.weight": torch.empty(weight.shape, dtype=torch.int8, device="meta")}


def _float8_weight(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    weight = state_dict["decoder.conv_out1.0.weight"]
    return {
        **state_dict,
        "decoder.conv_out1.0.weight": torch.empty(weight.shape, dtype=torch.float8_e4m3fn, device="meta"),
    }


def _float_counter(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    key = "squeeze_module.0.bn_in.num_batches_tracked"
    return {**state_dict, key: torch.empty((), dtype=torch.float32, device="meta")}


def _sparse_stage(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {**state_dict, "bb.layers.7000000.blocks.0.norm1.weight": torch.empty(1, device="meta")}


def _scalar_patch_embedding(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {**state_dict, "bb.patch_embed.proj.weight": torch.empty((), dtype=torch.float16, device="meta")}


def _flat_patch_embedding(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {**state_dict, "bb.patch_embed.proj.weight": torch.empty(96, dtype=torch.float16, device="meta")}


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        (_sparse_stage, "stage"),
        (_scalar_patch_embedding, "patch_embed"),
        (_flat_patch_embedding, "patch_embed"),
        (_drop, "missing"),
        (_extra, "unexpected"),
        (_reshaped, "decoder.conv_out1.0.weight"),
        (_integer_weight, "int8"),
        (_float8_weight, "float8"),
        (_float_counter, "num_batches_tracked"),
    ],
    ids=[
        "sparse stage",
        "scalar patch embedding",
        "flat patch embedding",
        "missing tensor",
        "extra tensor",
        "wrong shape",
        "integer weight",
        "float8 weight",
        "float counter",
    ],
)
@pytest.mark.parametrize("layout", ["file", "folder"])
def test_a_damaged_birefnet_is_refused_with_the_reason(tmp_path: Path, damage, message: str, layout: str) -> None:
    state_dict = damage(meta_state_dict(BACKBONES["swin_v1_t"]))
    path = _single_file(tmp_path, state_dict) if layout == "file" else _folder(tmp_path, state_dict)

    config_class = BiRefNet_Checkpoint_Config if layout == "file" else BiRefNet_Diffusers_Config
    with pytest.raises(InvalidMatchError, match=message):
        config_class.from_model_on_disk(StrippedModelOnDisk(path), dict(OVERRIDES))
    # Refused for good: nothing else registers it, not even as unknown.
    result = _identify(path)
    assert result.config is None and len(result.invalid_matches) == 1


def test_a_folder_whose_weights_cannot_be_read_is_refused_and_not_installed_as_unknown(
    tmp_path: Path,
    tiny_backbone,  # noqa: F811
) -> None:
    folder = tmp_path / "birefnet"
    write_folder_config(folder)
    write_real(folder / "model.safetensors", tiny_backbone, torch.float16)
    weights = folder / "model.safetensors"
    weights.write_bytes(weights.read_bytes()[:100])  # cut inside the header

    with pytest.raises(InvalidMatchError, match="damaged or incomplete"):
        BiRefNet_Diffusers_Config.from_model_on_disk(ModelOnDisk(folder), dict(OVERRIDES))
    result = _identify_installing_unknown(ModelOnDisk(folder))
    assert result.config is None and len(result.invalid_matches) == 1


def _real_bytes(path: Path, tiny_backbone) -> bytes:  # noqa: F811
    write_real(path, tiny_backbone, torch.float16)
    return path.read_bytes()


def _with_header(raw: bytes, edit) -> bytes:
    length = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8 : 8 + length])
    edit(header)
    encoded = json.dumps(header).encode()
    return struct.pack("<Q", len(encoded)) + encoded + raw[8 + length :]


def _payload_cut_in_half(raw: bytes) -> bytes:
    length = struct.unpack("<Q", raw[:8])[0]
    return raw[: 8 + length + (len(raw) - 8 - length) // 2]


def _payload_gone(raw: bytes) -> bytes:
    return raw[: 8 + struct.unpack("<Q", raw[:8])[0]]


def _offsets_past_the_end(raw: bytes) -> bytes:
    return _with_header(raw, lambda h: h["bb.patch_embed.proj.weight"].update(data_offsets=[10**15, 10**15 + 10]))


@pytest.mark.parametrize(
    "damage",
    [_payload_cut_in_half, _payload_gone, lambda raw: raw + b"trailing", _offsets_past_the_end],
    ids=["payload cut in half", "payload gone", "trailing bytes", "offsets past the end"],
)
@pytest.mark.parametrize("layout", ["file", "folder"])
def test_a_birefnet_whose_payload_is_incomplete_is_refused_and_not_installed_as_unknown(
    tmp_path: Path,
    tiny_backbone,  # noqa: F811
    damage,
    layout: str,
) -> None:
    """An interrupted download keeps its header, which is all identification reads."""
    raw = damage(_real_bytes(tmp_path / "reference.safetensors", tiny_backbone))
    if layout == "file":
        path = tmp_path / "birefnet.safetensors"
    else:
        path = tmp_path / "birefnet"
        write_folder_config(path)
    (path / "model.safetensors" if layout == "folder" else path).write_bytes(raw)

    result = _identify_installing_unknown(ModelOnDisk(path))

    assert result.config is None and len(result.invalid_matches) == 1
    assert "incomplete" in str(result.invalid_matches[0])


# What `quantization_config.json` next to the weights may hold. The generic reader parses it for a file with a `.scale`,
# and each bad one fails there with another error.
_QUANTIZATION_CONFIGS = {
    "no config": None,
    "malformed JSON": "{not json",
    "unsupported quant_type": '{"quant_type": "nf4"}',
    "not an object": "[]",
    "wrong value type": '{"group_size": "x"}',
}


@pytest.mark.parametrize("quantization_config", _QUANTIZATION_CONFIGS.values(), ids=_QUANTIZATION_CONFIGS.keys())
@pytest.mark.parametrize("wrapper", ["", "module."], ids=["plain names", "wrapped names"])
@pytest.mark.parametrize("layout", ["file", "folder"])
def test_a_stray_scale_tensor_next_to_a_float_weight_is_refused_and_not_installed_as_unknown(
    tmp_path: Path,
    tiny_backbone,  # noqa: F811
    layout: str,
    wrapper: str,
    quantization_config: str | None,
) -> None:
    """The generic reader folds the pair into one quantized tensor, so the exact-key check would not see the extra."""
    saved = write_real(tmp_path / "reference" / "model.safetensors", tiny_backbone, torch.float16)
    saved["decoder.conv_out1.0.scale"] = torch.zeros(1)
    saved = {f"{wrapper}{name}": tensor for name, tensor in saved.items()}
    folder = tmp_path / "birefnet"
    folder.mkdir()
    if layout == "folder":
        write_folder_config(folder)
    save_file(saved, folder / "model.safetensors")
    if quantization_config is not None:
        (folder / "quantization_config.json").write_text(quantization_config)

    result = _identify_installing_unknown(ModelOnDisk(folder if layout == "folder" else folder / "model.safetensors"))

    assert result.config is None and len(result.invalid_matches) == 1
    assert "quantized" in str(result.invalid_matches[0])


@pytest.mark.parametrize(
    "entry", [{"dtype": "F6_E2M3"}, {"dtype": "F512"}, {"shape": [-1]}], ids=["sub-byte", "no such dtype", "bad shape"]
)
@pytest.mark.parametrize("layout", ["file", "folder"])
def test_a_birefnet_with_a_tensor_nothing_can_read_is_refused_and_not_installed_as_unknown(
    tmp_path: Path,
    tiny_backbone,  # noqa: F811
    entry: dict,
    layout: str,
) -> None:
    """The names in the header say what the file is, also where its tensors cannot be read."""
    raw = _real_bytes(tmp_path / "reference.safetensors", tiny_backbone)
    raw = _with_header(raw, lambda header: header["decoder.conv_out1.0.weight"].update(entry))
    folder = tmp_path / "birefnet"
    folder.mkdir()
    if layout == "folder":
        write_folder_config(folder)
    (folder / "model.safetensors").write_bytes(raw)

    result = _identify_installing_unknown(ModelOnDisk(folder if layout == "folder" else folder / "model.safetensors"))

    assert result.config is None and len(result.invalid_matches) == 1
    assert "cannot be read" in str(result.invalid_matches[0])


def test_an_unreadable_file_that_does_not_name_a_birefnet_is_not_refused_as_one(tmp_path: Path) -> None:
    path = tmp_path / "other.safetensors"
    save_file({"bb.norm3.weight": torch.zeros(1), "bb.norm3.scale": torch.zeros(1)}, path)
    (tmp_path / "quantization_config.json").write_text("{not json")

    result = _identify_installing_unknown(ModelOnDisk(path))

    assert result.config is not None and result.config.type == ModelType.Unknown


@pytest.mark.parametrize("layout", ["file", "folder"])
def test_a_tensor_named_state_dict_is_an_unexpected_tensor_and_not_a_checkpoint_wrapper(
    tmp_path: Path,
    tiny_backbone,  # noqa: F811
    layout: str,
) -> None:
    saved = write_real(tmp_path / "reference.safetensors", tiny_backbone, torch.float16)
    saved["state_dict"] = torch.zeros(1)
    if layout == "file":
        path = tmp_path / "birefnet.safetensors"
        save_file(saved, path)
    else:
        path = tmp_path / "birefnet"
        write_folder_config(path)
        save_file(saved, path / "model.safetensors")

    result = _identify_installing_unknown(ModelOnDisk(path))

    assert result.config is None and "unexpected" in str(result.invalid_matches[0])


_INDEX = "bb.layers.0.blocks.0.attn.relative_position_index"
_COUNTER = "squeeze_module.0.bn_in.num_batches_tracked"


def _retyped(name: str, dtype: torch.dtype):
    def damage(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {**state_dict, name: torch.empty(state_dict[name].shape, dtype=dtype, device="meta")}

    return damage


@pytest.mark.parametrize(
    ("backbone", "dtype"),
    [
        ("swin_v1_t", torch.bool),
        ("swin_v1_t", torch.complex64),
        ("swin_v1_t", torch.int8),  # the largest index of a 7x7 window is 168
        ("swin_v1_l", torch.uint8),  # and of a 12x12 window 528
        ("swin_v1_l", torch.bool),
    ],
)
@pytest.mark.parametrize("layout", ["file", "folder"])
def test_position_indices_of_a_dtype_that_cannot_hold_the_window_are_refused(
    tmp_path: Path, backbone: str, dtype: torch.dtype, layout: str
) -> None:
    state_dict = _retyped(_INDEX, dtype)(meta_state_dict(BACKBONES[backbone]))
    path = _single_file(tmp_path, state_dict) if layout == "file" else _folder(tmp_path, state_dict)

    result = _identify_installing_unknown(StrippedModelOnDisk(path))

    assert result.config is None and "relative_position_index" in str(result.invalid_matches[0])


@pytest.mark.parametrize(
    ("backbone", "dtype"),
    [("swin_v1_t", torch.uint8), ("swin_v1_t", torch.int16), ("swin_v1_l", torch.int16), ("swin_v1_l", torch.int32)],
)
def test_position_indices_of_a_dtype_that_holds_the_window_are_accepted(
    tmp_path: Path, backbone: str, dtype: torch.dtype
) -> None:
    state_dict = _retyped(_INDEX, dtype)(meta_state_dict(BACKBONES[backbone]))

    assert isinstance(_identify(_single_file(tmp_path, state_dict)).config, BiRefNet_Checkpoint_Config)


@pytest.mark.parametrize("dtype", [torch.bool, torch.complex64])
def test_batch_norm_counters_of_a_dtype_that_cannot_count_are_refused(tmp_path: Path, dtype: torch.dtype) -> None:
    state_dict = _retyped(_COUNTER, dtype)(meta_state_dict(BACKBONES["swin_v1_t"]))

    result = _identify_installing_unknown(StrippedModelOnDisk(_single_file(tmp_path, state_dict)))

    assert result.config is None and "num_batches_tracked" in str(result.invalid_matches[0])


@pytest.mark.parametrize("layout", ["file", "folder"])
def test_a_refusal_never_repeats_a_huge_name_or_shape(tmp_path: Path, layout: str) -> None:
    state_dict = meta_state_dict(BACKBONES["swin_v1_t"])
    state_dict["y" * 500_000] = torch.empty(1, device="meta")
    state_dict["bb.patch_embed.proj.weight"] = torch.empty([1] * 5000, device="meta")
    path = _single_file(tmp_path, state_dict) if layout == "file" else _folder(tmp_path, state_dict)

    result = _identify_installing_unknown(StrippedModelOnDisk(path))

    assert result.config is None and len(str(result.invalid_matches[0])) < 1000


def test_a_long_name_twice_in_a_birefnet_is_not_repeated_in_the_refusal(tmp_path: Path) -> None:
    state_dict = meta_state_dict(BACKBONES["swin_v1_t"])
    state_dict["decoder." + "y" * 500_000] = torch.empty(1, device="meta")
    state_dict["module.decoder." + "y" * 500_000] = torch.empty(1, device="meta")
    path = _folder(tmp_path, state_dict)

    result = _identify_installing_unknown(StrippedModelOnDisk(path))

    assert result.config is None and len(str(result.invalid_matches[0])) < 1000


@pytest.mark.parametrize("damage", [_scalar_patch_embedding, _flat_patch_embedding], ids=["scalar", "flat"])
@pytest.mark.parametrize("layout", ["file", "folder"])
def test_a_birefnet_with_a_patch_embedding_of_the_wrong_rank_is_not_installed_as_unknown(
    tmp_path: Path, damage, layout: str
) -> None:
    state_dict = damage(meta_state_dict(BACKBONES["swin_v1_t"]))
    path = _single_file(tmp_path, state_dict) if layout == "file" else _folder(tmp_path, state_dict)

    result = _identify_installing_unknown(StrippedModelOnDisk(path))

    assert result.config is None and len(result.invalid_matches) == 1


def test_a_file_that_is_not_a_birefnet_is_still_installed_as_unknown_whatever_its_shapes(tmp_path: Path) -> None:
    path = _single_file(tmp_path, {"bb.patch_embed.proj.weight": torch.empty((), device="meta")})

    result = _identify_installing_unknown(StrippedModelOnDisk(path))

    assert result.config is not None and result.config.type == ModelType.Unknown


@pytest.mark.parametrize("layout", ["file", "folder"])
def test_an_unsupported_backbone_is_refused_by_name_and_not_installed_as_unknown(tmp_path: Path, layout: str) -> None:
    state_dict = meta_state_dict(SWIN_S)
    path = _single_file(tmp_path, state_dict) if layout == "file" else _folder(tmp_path, state_dict)

    with pytest.raises(InvalidMatchError, match="not supported.*swin_v1_t.*swin_v1_l"):
        BIREFNET_CONFIGS[layout == "file"].from_model_on_disk(StrippedModelOnDisk(path), dict(OVERRIDES))
    result = _identify(path)
    assert result.config is None and len(result.invalid_matches) == 1


@pytest.mark.parametrize("weight_files", [0, 2])
def test_a_folder_needs_exactly_one_safetensors_file(tmp_path: Path, weight_files: int) -> None:
    folder = tmp_path / "birefnet"
    write_folder_config(folder)
    (folder / "pytorch_model.bin").write_bytes(b"not read")
    for index in range(weight_files):
        write_stripped(folder / f"model-{index}.safetensors", meta_state_dict(BACKBONES["swin_v1_t"]))

    with pytest.raises(InvalidMatchError, match="exactly one .safetensors"):
        BiRefNet_Diffusers_Config.from_model_on_disk(StrippedModelOnDisk(folder), dict(OVERRIDES))


def test_a_folder_whose_weights_are_not_a_birefnet_is_refused(tmp_path: Path) -> None:
    folder = _folder(tmp_path, {"unrelated.weight": torch.empty(2, 2, device="meta")})

    with pytest.raises(InvalidMatchError, match="every part of a BiRefNet"):
        BiRefNet_Diffusers_Config.from_model_on_disk(StrippedModelOnDisk(folder), dict(OVERRIDES))


def test_an_override_that_names_another_type_is_not_a_match(tmp_path: Path) -> None:
    path = _single_file(tmp_path, meta_state_dict(BACKBONES["swin_v1_t"]))

    with pytest.raises(NotAMatchError):
        BiRefNet_Checkpoint_Config.from_model_on_disk(StrippedModelOnDisk(path), {**OVERRIDES, "type": ModelType.VAE})


@pytest.mark.parametrize("folder", ["2K", "HR"])
def test_a_folder_named_for_a_resolution_that_does_not_name_birefnet_counts_for_nothing(
    tmp_path: Path, folder: str
) -> None:
    path = _single_file(tmp_path / folder, meta_state_dict(BACKBONES["swin_v1_l"]), name="birefnet.safetensors")

    assert _identify(path).config.resolution == 1024  # type: ignore[union-attr]


@pytest.mark.parametrize("layout", ["file", "folder"])
def test_two_names_that_are_one_tensor_in_a_birefnet_are_refused_and_not_installed_as_unknown(
    tmp_path: Path, layout: str
) -> None:
    state_dict = meta_state_dict(BACKBONES["swin_v1_t"])
    state_dict["module.decoder.conv_out1.0.weight"] = state_dict["decoder.conv_out1.0.weight"]
    path = _single_file(tmp_path, state_dict) if layout == "file" else _folder(tmp_path, state_dict)

    with pytest.raises(InvalidMatchError, match="same tensor"):
        BIREFNET_CONFIGS[layout == "file"].from_model_on_disk(StrippedModelOnDisk(path), dict(OVERRIDES))
    result = _identify_installing_unknown(StrippedModelOnDisk(path))
    assert result.config is None and len(result.invalid_matches) == 1


def test_two_names_that_are_one_tensor_in_a_file_that_is_not_a_birefnet_are_no_match(tmp_path: Path) -> None:
    path = _single_file(tmp_path, {"decoder.x": torch.empty(1, device="meta"), "module.decoder.x": torch.empty(1)})

    with pytest.raises(NotAMatchError, match="every part of a BiRefNet|same tensor"):
        BiRefNet_Checkpoint_Config.from_model_on_disk(StrippedModelOnDisk(path), dict(OVERRIDES))
    assert _identify_installing_unknown(StrippedModelOnDisk(path)).config.type == ModelType.Unknown  # type: ignore[union-attr]


@pytest.mark.parametrize(
    ("name", "purpose"),
    [
        ("ZhengPeng7/BiRefNet", "General-purpose background removal."),
        ("ZhengPeng7/BiRefNet-matting", "Soft edges such as hair, fur and glass."),
        ("ZhengPeng7/BiRefNet_HR-matting", "Soft edges such as hair, fur and glass."),
        ("ZhengPeng7/BiRefNet-portrait", "Portraits."),
        ("ZhengPeng7/BiRefNet-dynamic", "Images of varying size."),
        ("ZhengPeng7/BiRefNet_lite", "Smaller and faster."),
        ("ZhengPeng7/BiRefNet_lite-2K", "Smaller and faster."),
        ("ZhengPeng7/BiRefNet_HR", "Large images with fine detail."),
        ("some-user/background-cutter", "General-purpose background removal."),
        ("ZhengPeng7/BiRefNet-DIS5K", "General-purpose background removal."),
    ],
)
def test_a_model_without_a_description_gets_its_purpose_from_its_name(tmp_path: Path, name: str, purpose: str) -> None:
    path = _single_file(tmp_path, meta_state_dict(BACKBONES["swin_v1_l"]))

    description = _identify(path, source=name, source_type=ModelSourceType.HFRepoID).config.description  # type: ignore[union-attr]

    assert description is not None and description.startswith(purpose + " ")


@pytest.mark.parametrize(
    ("backbone", "name", "facts"),
    [
        ("swin_v1_l", "ZhengPeng7/BiRefNet-matting", "1024 px, Swin-L."),
        ("swin_v1_l", "ZhengPeng7/BiRefNet_HR", "2048 px, Swin-L."),
        ("swin_v1_t", "ZhengPeng7/BiRefNet_lite", "1024 px, Swin-T."),
    ],
)
def test_the_description_ends_with_the_resolution_and_the_backbone(
    tmp_path: Path, backbone: str, name: str, facts: str
) -> None:
    path = _single_file(tmp_path, meta_state_dict(BACKBONES[backbone]))

    description = _identify(path, source=name, source_type=ModelSourceType.HFRepoID).config.description  # type: ignore[union-attr]

    assert description is not None and description.endswith(" " + facts)


@pytest.mark.parametrize("layout", ["file", "folder"])
def test_a_description_that_is_given_is_never_replaced(tmp_path: Path, layout: str) -> None:
    state_dict = meta_state_dict(BACKBONES["swin_v1_l"])
    path = _single_file(tmp_path, state_dict) if layout == "file" else _folder(tmp_path, state_dict)

    config = _identify(path, source="ZhengPeng7/BiRefNet-matting", description="My own words").config

    assert config is not None and config.description == "My own words"


def test_a_folder_is_described_too(tmp_path: Path) -> None:
    folder = _folder(tmp_path, meta_state_dict(BACKBONES["swin_v1_t"]), name="BiRefNet_lite")

    assert _identify(folder).config.description == "Smaller and faster. 1024 px, Swin-T."  # type: ignore[union-attr]
