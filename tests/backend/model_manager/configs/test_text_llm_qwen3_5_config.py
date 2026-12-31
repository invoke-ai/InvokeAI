"""Identifying the FLUX.3 prompt upsampler -- a Qwen3.5-9B vision-language model -- as a Text LLM.

Two containers: the release folder (`black-forest-labs/flux-3-image-klein-pup`) and ComfyUI's single files. Compact
single-file headers keep key names, dtypes and embedding width; identification never reads the weights. The int8
build's `.comfy_quant` markers are written as the only payload bytes. What separates the upsampler from a Qwen3.5
text-encoder export is its LM head alone, so both sides of that line are pinned through the whole config factory.
"""

import shutil
from pathlib import Path
from typing import Any

import pytest

import invokeai.backend.qwen3_5 as qwen3_5_package
from invokeai.backend.model_manager.configs.base import ModelRole
from invokeai.backend.model_manager.configs.factory import ModelClassificationResult, ModelConfigFactory
from invokeai.backend.model_manager.configs.identification_utils import InvalidMatchError, NotAMatchError
from invokeai.backend.model_manager.configs.qwen3_5_encoder import Qwen35Encoder_Checkpoint_Config
from invokeai.backend.model_manager.configs.qwen3_vl_encoder import Qwen3VLEncoder_Checkpoint_Config
from invokeai.backend.model_manager.configs.spandrel import Spandrel_Checkpoint_Config
from invokeai.backend.model_manager.configs.text_llm import TextLLM_Checkpoint_Config, TextLLM_Diffusers_Config
from invokeai.backend.model_manager.model_on_disk import ModelOnDisk
from invokeai.backend.model_manager.starter_models import STARTER_MODELS
from invokeai.backend.model_manager.taxonomy import ModelFormat, ModelSourceType, ModelType, Qwen35VariantType
from tests.backend.model_manager.load.state_dicts import (
    flux3_pup_bf16_keys,
    flux3_pup_int8_convrot_keys,
    flux3_pup_w4a8_keys,
    qwen3_vl_4b_comfy_keys,
)
from tests.backend.model_manager.load.state_dicts.utils import write_header_only_safetensors

Keys = dict[str, tuple[list[int], str]]

# The release's `config.json`, as vendored verbatim beside the Qwen3.5 assets.
_RELEASE_CONFIG = Path(qwen3_5_package.__file__).parent / "qwen3_5_9b_vl_config.json"

_BF16: Keys = flux3_pup_bf16_keys.state_dict_keys
_INT8: Keys = flux3_pup_int8_convrot_keys.state_dict_keys

# A layer every build quantizes or keeps as one unit; the quantized variants below are written onto it.
_LAYER = "model.language_model.layers.0.mlp.gate_proj"


def _identify(
    path: Path, override_fields: dict[str, Any] | None = None, *, allow_unknown: bool = False
) -> ModelClassificationResult:
    # Header-only fixtures cannot satisfy Spandrel's full tensor load.
    def reject_spandrel(_mod) -> None:
        raise NotAMatchError("not a Spandrel model")

    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(Spandrel_Checkpoint_Config, "_load_spandrel_model", staticmethod(reject_spandrel))
        return ModelConfigFactory.from_model_on_disk(
            path, override_fields, hash_algo="random", allow_unknown=allow_unknown
        )


def _matches(result: ModelClassificationResult) -> list[str]:
    return [type(config).__name__ for config in result.all_matches]


def _compact_checkpoint(path: Path, keys: Keys, markers: dict | None = None) -> Path:
    compact = {}
    for key, (shape, dtype) in keys.items():
        # The nvfp4 check reads the geometry of the layer the quantized variants are written onto.
        extents = shape if key.startswith(f"{_LAYER}.") else [min(extent, 4) for extent in shape]
        if key.endswith("embed_tokens.weight") and len(shape) == 2:
            extents[1] = shape[1]
        compact[key] = (extents, dtype)
    return write_header_only_safetensors(path, compact, markers)


def _release_folder(root: Path, *, processor: bool = True) -> Path:
    root.mkdir()
    shutil.copyfile(_RELEASE_CONFIG, root / "config.json")
    for name in ("tokenizer.json", "tokenizer_config.json"):
        (root / name).write_text("{}")
    if processor:
        for name in ("processor_config.json", "preprocessor_config.json"):
            (root / name).write_text("{}")
    return root


class TestTheReleaseFolder:
    def test_it_is_a_text_llm_that_reads_images_and_nothing_else(self, tmp_path: Path) -> None:
        result = _identify(_release_folder(tmp_path / "flux-3-image-klein-pup"))

        assert _matches(result) == [TextLLM_Diffusers_Config.__name__]
        assert isinstance(result.config, TextLLM_Diffusers_Config)
        assert result.config.supports_images is True

    def test_without_its_processor_files_it_reads_text_only(self, tmp_path: Path) -> None:
        result = _identify(_release_folder(tmp_path / "flux-3-image-klein-pup", processor=False))

        assert isinstance(result.config, TextLLM_Diffusers_Config)
        assert result.config.supports_images is False


def _with_layer(keys: Keys, **tensors: tuple[list[int], str]) -> Keys:
    """`keys` with `_LAYER`'s tensors replaced: `weight=...`, `weight_scale=...` and so on."""
    replaced = {key: value for key, value in keys.items() if not key.startswith(f"{_LAYER}.")}
    return replaced | {f"{_LAYER}.{name}": value for name, value in tensors.items()}


_NVFP4 = _with_layer(
    _BF16,
    weight=([12288, 2048], "U8"),
    weight_scale=([12288, 256], "F8_E4M3"),
    weight_scale_2=([], "F32"),
    input_scale=([], "F32"),
)
# What the encoder loader decodes and the Text LLM loader does not: keys, markers, and the scheme the refusal names.
_FLOAT8_BUILDS = pytest.mark.parametrize(
    ("keys", "marker", "scheme"),
    [
        (
            _with_layer(_BF16, weight=([12288, 4096], "F8_E4M3"), weight_scale=([], "F32"), input_scale=([], "F32")),
            {"format": "float8_e4m3fn"},
            "scaled fp8",
        ),
        (
            _with_layer(_BF16, weight=([12288, 4096], "F8_E4M3"), weight_scale=([12288, 128], "U8")),
            {"format": "mxfp8"},
            "mxfp8",
        ),
        (_NVFP4, {"format": "nvfp4"}, "nvfp4"),
    ],
    ids=["scaled fp8", "mxfp8", "nvfp4"],
)


class TestComfyUISingleFiles:
    @pytest.mark.parametrize(
        ("keys", "markers"),
        [(_BF16, None), (_INT8, flux3_pup_int8_convrot_keys.markers)],
        ids=["bf16", "int8_convrot"],
    )
    def test_each_build_is_a_text_llm_that_reads_images_and_nothing_else(
        self, tmp_path: Path, keys: Keys, markers: dict | None
    ) -> None:
        result = _identify(_compact_checkpoint(tmp_path / "upsampler.safetensors", keys, markers))

        assert _matches(result) == [TextLLM_Checkpoint_Config.__name__]
        assert isinstance(result.config, TextLLM_Checkpoint_Config)
        assert result.config.format is ModelFormat.Checkpoint
        assert result.config.supports_images is True
        assert result.config.roles == [ModelRole(type=ModelType.Qwen35Encoder, variant=Qwen35VariantType.Qwen35_9B)]

    @pytest.mark.parametrize(
        ("keys", "scheme"),
        [
            (flux3_pup_w4a8_keys.state_dict_keys, "asym_w4a8_int8"),
            # An int8 build whose markers are gone: nothing says how to decode it.
            (
                {key: value for key, value in _INT8.items() if not key.endswith(".comfy_quant")},
                "int8 without an int8_tensorwise marker",
            ),
        ],
        ids=["w4a8", "unmarked int8"],
    )
    def test_a_build_the_loader_cannot_decode_is_refused_naming_its_scheme(
        self, tmp_path: Path, keys: Keys, scheme: str
    ) -> None:
        result = _identify(_compact_checkpoint(tmp_path / "upsampler.safetensors", keys), allow_unknown=True)

        # Final, not "unknown": nothing is written to the database.
        assert result.config is None
        refusal = result.details[TextLLM_Checkpoint_Config.__name__]
        assert isinstance(refusal, InvalidMatchError)
        assert scheme in str(refusal)

    @_FLOAT8_BUILDS
    def test_a_build_only_the_encoder_loader_decodes_is_an_encoder_without_the_text_llm_role(
        self, tmp_path: Path, keys: Keys, marker: dict, scheme: str
    ) -> None:
        result = _identify(_compact_checkpoint(tmp_path / "upsampler.safetensors", keys, {_LAYER: marker}))

        assert _matches(result) == [Qwen35Encoder_Checkpoint_Config.__name__]
        assert isinstance(result.config, Qwen35Encoder_Checkpoint_Config)
        assert result.config.variant is Qwen35VariantType.Qwen35_9B
        assert result.config.roles == []
        refusal = result.details[TextLLM_Checkpoint_Config.__name__]
        assert isinstance(refusal, InvalidMatchError)
        assert scheme in str(refusal)

    def test_an_nvfp4_layer_nothing_names_is_refused_at_install(self, tmp_path: Path) -> None:
        """The loader would refuse it too, but only at the first generation."""
        result = _identify(_compact_checkpoint(tmp_path / "encoder.safetensors", _NVFP4), allow_unknown=True)

        assert result.config is None
        refusal = result.details[Qwen35Encoder_Checkpoint_Config.__name__]
        assert isinstance(refusal, InvalidMatchError)
        assert "nvfp4" in str(refusal)


class TestTheLineBetweenTheUpsamplerAndAQwen3_5Encoder:
    """The upsampler is a Qwen3.5 encoder export plus `lm_head.weight`; MOSS-Image's ComfyUI export is the same model
    with the vision tower and no LM head. Each config has to claim its side of that line and only its side, and the
    encoder keeps every file the Text LLM loader could not build."""

    def test_without_its_lm_head_the_upsampler_is_an_encoder_export(self, tmp_path: Path) -> None:
        keys = {key: value for key, value in _BF16.items() if key != "lm_head.weight"}

        result = _identify(_compact_checkpoint(tmp_path / "qwen35_9b.safetensors", keys))

        assert _matches(result) == [Qwen35Encoder_Checkpoint_Config.__name__]
        assert isinstance(result.config, Qwen35Encoder_Checkpoint_Config)
        assert result.config.variant is Qwen35VariantType.Qwen35_9B
        assert result.config.roles == []

    def test_an_explicit_encoder_type_still_installs_the_upsampler_as_one_serving_as_a_text_llm(
        self, tmp_path: Path
    ) -> None:
        path = _compact_checkpoint(tmp_path / "upsampler.safetensors", _BF16)

        result = _identify(path, {"type": ModelType.Qwen35Encoder})

        assert _matches(result) == [Qwen35Encoder_Checkpoint_Config.__name__]
        assert isinstance(result.config, Qwen35Encoder_Checkpoint_Config)
        assert result.config.roles == [ModelRole(type=ModelType.TextLLM)]

    def test_a_whole_model_in_a_pickle_file_is_not_an_encoder_unprompted_and_serves_no_text_llm_role(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The encoder loader reads safetensors only, and the Text LLM config takes only `.safetensors`: a `.pt` copy
        stays unidentified, and filed as an encoder by hand it does not claim a role no config would accept."""
        source = _compact_checkpoint(tmp_path / "upsampler.safetensors", _BF16)
        state_dict = ModelOnDisk(source).load_state_dict()
        pickle_file = tmp_path / "upsampler.pt"
        source.rename(pickle_file)
        monkeypatch.setattr(ModelOnDisk, "load_state_dict", lambda self, *args, **kwargs: state_dict)
        mod = ModelOnDisk(pickle_file)

        with pytest.raises(NotAMatchError):
            Qwen35Encoder_Checkpoint_Config.from_model_on_disk(mod, {})
        common = {"hash": "blake3:x", "path": "x", "file_size": 1, "name": "x", "source": "x", "source_type": "path"}
        config = Qwen35Encoder_Checkpoint_Config.from_model_on_disk(mod, {"type": ModelType.Qwen35Encoder} | common)
        assert config.roles == []

    def test_a_size_without_a_vendored_config_stays_a_qwen3_5_encoder(self, tmp_path: Path) -> None:
        """The Text LLM loader builds the 9B only, so a 4B with its tower and LM head -- the embedding width decides --
        is an encoder."""
        keys = dict(_BF16)
        keys["model.language_model.embed_tokens.weight"] = ([248320, 2560], "BF16")

        result = _identify(_compact_checkpoint(tmp_path / "qwen35_4b.safetensors", keys))

        assert _matches(result) == [Qwen35Encoder_Checkpoint_Config.__name__]
        assert isinstance(result.config, Qwen35Encoder_Checkpoint_Config)
        assert result.config.variant is Qwen35VariantType.Qwen35_4B
        assert result.config.roles == []

    def test_a_text_only_export_with_an_lm_head_stays_an_encoder(self, tmp_path: Path) -> None:
        """No vision tower, nothing the Text LLM loader builds: an LM head alone does not take a file from the
        encoder config."""
        keys = {key: value for key, value in _BF16.items() if not key.startswith("model.visual.")}

        result = _identify(_compact_checkpoint(tmp_path / "qwen35_9b_causal_lm.safetensors", keys))

        assert _matches(result) == [Qwen35Encoder_Checkpoint_Config.__name__]
        assert result.config is not None and result.config.roles == []

    def test_a_qwen3_vl_export_of_the_same_outer_layout_stays_the_qwen3_vl_encoder(self, tmp_path: Path) -> None:
        path = tmp_path / "qwen3vl_4b_bf16.safetensors"

        result = _identify(_compact_checkpoint(path, qwen3_vl_4b_comfy_keys.state_dict_keys))

        assert _matches(result) == [Qwen3VLEncoder_Checkpoint_Config.__name__]


class TestQuantizedQwen3_5Encoders:
    """ComfyUI's int8 build of the Qwen3.5-9B text encoder has the key set of the FLUX.3 upsampler's, so the file serves
    both roles and only an explicit type (the starter model's) files it as the encoder; the quantization schemes the
    encoder loader cannot build are refused at install."""

    @staticmethod
    def _starter_fields() -> dict[str, Any]:
        """What the install dialog sends for the starter model, from the starter as registered."""
        starter = next(m for m in STARTER_MODELS if m.name == "Qwen3.5 9B Encoder (int8)")
        return {
            "base": starter.base,
            "description": starter.description,
            "name": starter.name,
            "type": starter.type,
            "format": starter.format,
            "variant": starter.variant,
            "source": starter.source,
            "source_type": ModelSourceType.Url,
        }

    def _int8_file(self, tmp_path: Path) -> Path:
        return _compact_checkpoint(
            tmp_path / "qwen3.5_9b_int8_convrot.safetensors", _INT8, flux3_pup_int8_convrot_keys.markers
        )

    def test_the_starter_installs_the_int8_build_as_a_9b_encoder(self, tmp_path: Path) -> None:
        result = _identify(self._int8_file(tmp_path), self._starter_fields())

        assert _matches(result) == [Qwen35Encoder_Checkpoint_Config.__name__]
        assert isinstance(result.config, Qwen35Encoder_Checkpoint_Config)
        assert result.config.variant is Qwen35VariantType.Qwen35_9B
        assert result.config.roles == [ModelRole(type=ModelType.TextLLM)]

    @pytest.mark.parametrize(
        ("source", "source_type"),
        [
            (
                "https://huggingface.co/Comfy-Org/MOSS-Image/resolve/main/text_encoders/qwen3.5_9b_int8_convrot.safetensors",
                ModelSourceType.Url,
            ),
            ("Comfy-Org/MOSS-Image::text_encoders/qwen3.5_9b_int8_convrot.safetensors", ModelSourceType.Url),
            ("D:/models/Comfy-Org/MOSS-Image/text_encoders/qwen3.5_9b_int8_convrot.safetensors", ModelSourceType.Path),
            (
                "https://huggingface.co/black-forest-labs/flux-3-image-klein-comfy/resolve/main/text_encoders/"
                "qwen3.5_9b_flux3_prompt_upsampler_int8_convrot.safetensors",
                ModelSourceType.Url,
            ),
            (
                "https://huggingface.co/Comfy-Org/MOSS-Image/resolve/main/diffusion_models/moss.safetensors",
                ModelSourceType.Url,
            ),
        ],
        ids=["comfy url", "comfy repo id", "local path", "flux3 upsampler", "other folder of the repo"],
    )
    def test_every_source_gives_a_text_llm_serving_as_the_9b_encoder(
        self, tmp_path: Path, source: str, source_type: ModelSourceType
    ) -> None:
        result = _identify(self._int8_file(tmp_path), {"source": source, "source_type": source_type})

        assert _matches(result) == [TextLLM_Checkpoint_Config.__name__]
        assert result.config is not None
        assert result.config.roles == [ModelRole(type=ModelType.Qwen35Encoder, variant=Qwen35VariantType.Qwen35_9B)]

    def test_the_int8_build_without_an_lm_head_is_an_encoder_unprompted(self, tmp_path: Path) -> None:
        keys = {key: value for key, value in _INT8.items() if not key.startswith("lm_head.")}
        markers = {path: marker for path, marker in flux3_pup_int8_convrot_keys.markers.items() if path != "lm_head"}

        result = _identify(_compact_checkpoint(tmp_path / "encoder.safetensors", keys, markers))

        assert _matches(result) == [Qwen35Encoder_Checkpoint_Config.__name__]
        assert result.config is not None and result.config.roles == []

    def test_an_int8_build_with_a_scaled_fp8_layer_is_refused(self, tmp_path: Path) -> None:
        """The load of an int8 build recovers no fp8 scale, so that layer would run without its own."""
        keys = _with_layer(_INT8, weight=([12288, 4096], "F8_E4M3"), weight_scale=([], "F32"))
        markers = {path: marker for path, marker in flux3_pup_int8_convrot_keys.markers.items() if path != _LAYER}
        path = _compact_checkpoint(tmp_path / "encoder.safetensors", keys, markers)

        result = _identify(path, self._starter_fields(), allow_unknown=True)

        assert result.config is None
        refusal = result.details[Qwen35Encoder_Checkpoint_Config.__name__]
        assert isinstance(refusal, InvalidMatchError)
        assert "scaled fp8" in str(refusal)

    def test_a_quantized_vision_tower_does_not_get_a_file_refused(self, tmp_path: Path) -> None:
        """The encoder never reads the tower, so an nvfp4 layer there that no marker names does not matter."""
        tower = "model.visual.blocks.0.attn.qkv"
        keys = _BF16 | {
            f"{tower}.weight": ([4, 4], "U8"),
            f"{tower}.weight_scale": ([4, 1], "F8_E4M3"),
            f"{tower}.weight_scale_2": ([], "F32"),
        }

        result = _identify(_compact_checkpoint(tmp_path / "encoder.safetensors", keys))

        assert _matches(result) == [Qwen35Encoder_Checkpoint_Config.__name__]

    @_FLOAT8_BUILDS
    def test_an_explicit_encoder_type_files_a_float8_build_without_the_text_llm_role(
        self, tmp_path: Path, keys: Keys, marker: dict, scheme: str
    ) -> None:
        path = _compact_checkpoint(tmp_path / "encoder.safetensors", keys, {_LAYER: marker})

        result = _identify(path, self._starter_fields())

        assert _matches(result) == [Qwen35Encoder_Checkpoint_Config.__name__]
        assert result.config is not None and result.config.roles == []

    @pytest.mark.parametrize(
        ("keys", "scheme"),
        [
            (flux3_pup_w4a8_keys.state_dict_keys, "asym_w4a8_int8"),
            (
                {key: value for key, value in _INT8.items() if not key.endswith(".comfy_quant")},
                "int8 without an int8_tensorwise marker",
            ),
        ],
        ids=["w4a8", "unmarked int8"],
    )
    def test_a_build_the_loader_cannot_decode_is_refused_naming_its_scheme(
        self, tmp_path: Path, keys: Keys, scheme: str
    ) -> None:
        result = _identify(
            _compact_checkpoint(tmp_path / "encoder.safetensors", keys),
            self._starter_fields(),
            allow_unknown=True,
        )

        assert result.config is None
        refusal = result.details[Qwen35Encoder_Checkpoint_Config.__name__]
        assert isinstance(refusal, InvalidMatchError)
        assert scheme in str(refusal)
