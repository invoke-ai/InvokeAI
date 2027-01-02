"""Loading MOSS-Image: the transformer from a single file or a pipeline folder, the pipeline's other submodels, and
FP8 Storage on the vendored transformer.

The geometry tests run against the real key layout (`moss_image_dit_keys`) on the meta device; everything that moves
values uses a tiny transformer at float32 on the CPU.
"""

import json
import logging
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import accelerate
import pytest
import torch
from safetensors.torch import load_file, save_file

from invokeai.backend.model_manager.configs.main import (
    Main_Checkpoint_MossImage_Config,
    Main_Diffusers_MossImage_Config,
    Main_GGUF_MossImage_Config,
    MainModelDefaultSettings,
)
from invokeai.backend.model_manager.configs.textual_inversion import TI_File_MossImage_Config
from invokeai.backend.model_manager.configs.vae import VAE_Checkpoint_Flux2_Config
from invokeai.backend.model_manager.load import load_default
from invokeai.backend.model_manager.load.model_cache.torch_module_autocast.torch_module_autocast import (
    apply_custom_layers_to_model,
)
from invokeai.backend.model_manager.load.model_loaders import moss_image as loader_module
from invokeai.backend.model_manager.load.model_loaders.moss_image import (
    MOSS_IMAGE_FP8_SKIP_PATTERNS,
    MossImageCheckpointModel,
    MossImageDiffusersModel,
    MossImageEngramTableLoader,
    MossImageGGUFModel,
    moss_image_component_shards,
    moss_image_transformer_config,
)
from invokeai.backend.model_manager.load.model_util import calc_model_size_by_data
from invokeai.backend.model_manager.taxonomy import SubModelType
from invokeai.backend.moss_image.engrams import ArtistEngramTable
from invokeai.backend.moss_image.pipeline_moss_image import MOSSImageTransformer
from invokeai.backend.quantization.gguf.ggml_tensor import GGMLTensor
from invokeai.backend.quantization.int8_convrot import Int8ConvrotLinear
from invokeai.backend.qwen3_5.qwen3_5_encoder import Qwen35Encoder
from tests.backend.model_manager.load.moss_image_fixtures import (
    CONVROT_MARKER,
    TINY_GEOMETRY,
    forward,
    fuse_qkv,
    int8_convrot_state_dict,
    tiny_reference,
    with_state_dict,
    write_moss_image_gguf,
)
from tests.backend.model_manager.load.state_dicts.moss_image_dit_keys import state_dict_keys as moss_dit_keys
from tests.backend.model_manager.load.state_dicts.moss_image_vae_keys import state_dict_keys as moss_vae_keys
from tests.backend.moss_image.engram_fixtures import ARTISTS, DIM, engram_rows, vocab_json, write_engram_file
from tests.fixtures.loader_seams import admission_cache, assert_fp8_storage_declined
from tests.fixtures.quantized_payloads import comfy_quant_marker
from tests.fixtures.safetensors_files import (
    needs_mapping_that_shows_file_writes,
    record_reads,
    tensors_reading_the_file,
)

# `OpenMOSS-Team/MOSS-Image-Base`'s `transformer/config.json` at 1ceede80badddd6a7812069619edaa5633587192, verbatim
# but for `rope_base`, which no tensor records. A literal, so this fails when the detection drifts rather than agreeing
# with whatever the loader computes.
RELEASED_GEOMETRY = {
    "dim": 3072,
    "ffn_dim": 8192,
    "freq_dim": 256,
    "latent_channels": 128,
    "num_heads": 24,
    "num_layers": 42,
    "text_dim": 4096,
}

_TEXT_BLOCK_LINEARS = ("qkv", "proj", "ffn_gate", "ffn_up", "ffn_down")

_SAFETENSORS_DTYPES = {"BF16": torch.bfloat16, "F32": torch.float32, "I64": torch.int64}


def _meta_state_dict(keys: dict[str, tuple[list[int], str]]) -> dict[str, torch.Tensor]:
    return {
        key: torch.empty(shape, dtype=_SAFETENSORS_DTYPES[dtype], device="meta") for key, (shape, dtype) in keys.items()
    }


def _tiny_state_dict(reference: MOSSImageTransformer) -> dict[str, torch.Tensor]:
    return {key: value.clone().contiguous() for key, value in reference.state_dict().items()}


def _loader(cls: type, monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    monkeypatch.setattr(loader_module.TorchDevice, "choose_torch_device", staticmethod(lambda: torch.device("cpu")))
    monkeypatch.setattr(
        loader_module.TorchDevice, "choose_bfloat16_safe_dtype", staticmethod(lambda _device: torch.float32)
    )
    loader = object.__new__(cls)
    loader._ram_cache = admission_cache()
    loader._logger = logging.getLogger(__name__)
    loader._torch_device = torch.device("cpu")
    loader._torch_dtype = torch.float32
    return loader


def _assert_loaded(model: torch.nn.Module, reference: MOSSImageTransformer) -> None:
    assert [name for name, param in model.named_parameters() if param.is_meta] == []
    expected = reference.state_dict()
    for name, tensor in model.state_dict().items():
        assert torch.equal(tensor, expected[name]), name
    # Derived on load, at float32, whatever the checkpoint stored.
    assert model.rope.bands.dtype is torch.float32


def _write_index(path: Path, shards: dict[str, list[str]]) -> None:
    weight_map = {key: name for name, keys in shards.items() for key in keys}
    path.write_text(json.dumps({"metadata": {}, "weight_map": weight_map}), encoding="utf-8")


class TestRealLayout:
    def test_the_geometry_read_from_the_checkpoint_is_the_released_one(self) -> None:
        geometry = moss_image_transformer_config(_meta_state_dict(moss_dit_keys))

        assert geometry == RELEASED_GEOMETRY

    def test_a_model_built_from_it_takes_every_key_and_leaves_none_missing(self) -> None:
        sd = _meta_state_dict(moss_dit_keys)
        with accelerate.init_empty_weights():
            model = MOSSImageTransformer(**moss_image_transformer_config(sd))

        result = model.load_state_dict(sd, strict=False, assign=True)

        assert (result.missing_keys, result.unexpected_keys) == ([], [])

    def test_the_skip_patterns_hit_the_same_layers_whichever_way_a_path_matches_them(self) -> None:
        """FP8 Storage matches them with `re.search` on module names, the quantized paths with `in` on tensor keys.
        Both must pick exactly the Linears whose dtype the forward reads, on the real module and key lists."""
        with accelerate.init_empty_weights():
            model = MOSSImageTransformer(**RELEASED_GEOMETRY)
        expected = {
            "video_embedder",
            "time_embedding.0",
            "shared_block_modulation",
            "video_head_modulation",
            "final_linear_video",
            "text_embedder.proj",
        } | {f"layers.{index}.proj.q" for index in range(42)}
        linears = [name for name, module in model.named_modules() if isinstance(module, torch.nn.Linear)]

        by_regex = {name for name in linears if any(re.search(p, name) for p in MOSS_IMAGE_FP8_SKIP_PATTERNS)}
        by_substring_of_the_module = {
            name for name in linears if any(p in f"{name}.weight" for p in MOSS_IMAGE_FP8_SKIP_PATTERNS)
        }
        by_substring_of_real_keys = {
            key.removesuffix(".weight")
            for key in moss_dit_keys
            if key.endswith(".weight") and any(p in key for p in MOSS_IMAGE_FP8_SKIP_PATTERNS)
        }

        assert by_regex == by_substring_of_the_module == expected
        # The checkpoint's own key list, which also holds the norms and the biases' siblings: nothing else hits.
        assert by_substring_of_real_keys == expected
        # The near misses the patterns are written to leave quantizable.
        for name in ("time_embedding.2", "text_embedder.blocks.0.proj", "layers.0.proj.k", "layers.0.proj.ffn_down"):
            assert name in linears
            assert name not in by_regex

    def test_the_vae_loads_whole_through_the_flux2_vae_checkpoint_loader(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """MOSS-Image's VAE (and its ComfyUI export) identifies as a FLUX.2 VAE with the small decoder. The loader that
        identification hands it to must build that decoder and take every key: checked on the meta device, at the
        real shapes."""
        from invokeai.backend.model_manager.load.model_loaders import flux as flux_module

        monkeypatch.setattr(flux_module, "load_file", lambda _path: _meta_state_dict(moss_vae_keys))
        seen: dict[str, list[str]] = {}
        load = flux_module.load_state_dict_ignoring_extras

        def spy(model: torch.nn.Module, state_dict: dict[str, torch.Tensor], **kwargs: Any) -> list[str]:
            expected = set(model.state_dict())
            seen["missing"] = sorted(expected - set(state_dict))
            seen["unexpected"] = sorted(set(state_dict) - expected)
            return load(model, state_dict, **kwargs)

        monkeypatch.setattr(flux_module, "load_state_dict_ignoring_extras", spy)
        loader = object.__new__(flux_module.Flux2VAELoader)
        loader._torch_device = torch.device("cpu")
        loader._torch_dtype = torch.float32
        loader._logger = logging.getLogger(__name__)
        config = VAE_Checkpoint_Flux2_Config.model_construct(path="moss-image-vae.safetensors", name="moss-image-vae")

        vae = loader._load_model(config)

        assert seen == {"missing": [], "unexpected": []}
        assert vae.encoder.conv_in.out_channels == 128
        assert vae.decoder.conv_in.out_channels == 384


class TestTransformerGeometry:
    def test_a_gap_in_the_blocks_is_refused(self) -> None:
        sd = {key: value for key, value in _meta_state_dict(moss_dit_keys).items() if not key.startswith("layers.7.")}

        with pytest.raises(ValueError, match=r"gaps .*\[7\]"):
            moss_image_transformer_config(sd)

    def test_a_checkpoint_without_its_geometry_tensors_is_refused(self) -> None:
        sd = {key: value for key, value in _meta_state_dict(moss_dit_keys).items() if key != "video_embedder.weight"}

        with pytest.raises(ValueError, match="video_embedder.weight"):
            moss_image_transformer_config(sd)


class TestCheckpointLoader:
    @pytest.mark.parametrize("prefix", ["", "model.diffusion_model."])
    @pytest.mark.parametrize("with_rope_bands", [True, False])
    def test_a_single_file_loads_into_the_model_it_describes(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, prefix: str, with_rope_bands: bool
    ) -> None:
        reference = tiny_reference()
        sd = _tiny_state_dict(reference)
        if not with_rope_bands:
            del sd["rope.bands"]
        path = tmp_path / "moss-image-dit.safetensors"
        save_file({f"{prefix}{key}": value for key, value in sd.items()}, str(path))
        loader = _loader(MossImageCheckpointModel, monkeypatch)
        reservations: list[dict[str, object]] = []
        from invokeai.backend.quantization import single_file_checkpoint

        reserve_for_load = single_file_checkpoint.reserve_for_load

        def record_reservation(*args: object, **kwargs: object) -> None:
            reservations.append(kwargs)
            reserve_for_load(*args, **kwargs)

        monkeypatch.setattr(single_file_checkpoint, "reserve_for_load", record_reservation)
        config = Main_Checkpoint_MossImage_Config.model_construct(path=str(path), name="moss")

        model = loader._load_model(config, SubModelType.Transformer)

        # Bit for bit: every parameter and the recomputed float32 RoPE frequencies.
        _assert_loaded(model, reference)
        # The same function, to float32 rounding rather than bit for bit. `assign=True` leaves the parameters where
        # safetensors put them, at the file's data offsets: only 8-byte aligned when the header length and the
        # 16-byte `rope.bands` fall that way. Linux x86 CPU kernels take a different, equally exact accumulation order
        # for such operands, so identical weights there give results a few ULP apart from the reference's freshly
        # allocated ones.
        torch.testing.assert_close(forward(model), forward(reference))
        # Reserved once, before anything was cast or assigned.
        loader._ram_cache.make_room.assert_called_once()
        assert reservations[0]["source_tensors_mapped"] is True

    def test_a_quantization_side_channel_is_refused(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        sd = _tiny_state_dict(tiny_reference())
        sd["layers.0.proj.k.weight_scale"] = torch.ones(())
        path = tmp_path / "moss-fp8.safetensors"
        save_file(sd, str(path))
        loader = _loader(MossImageCheckpointModel, monkeypatch)
        config = Main_Checkpoint_MossImage_Config.model_construct(path=str(path), name="moss")

        with pytest.raises(ValueError, match="quantization side channel"):
            loader._load_model(config, SubModelType.Transformer)
        loader._ram_cache.make_room.assert_not_called()

    def test_the_checkpoint_refuses_submodels_it_does_not_contain(self, monkeypatch: pytest.MonkeyPatch) -> None:
        loader = _loader(MossImageCheckpointModel, monkeypatch)
        config = Main_Checkpoint_MossImage_Config.model_construct(path="moss.safetensors", name="moss")

        with pytest.raises(ValueError, match="holds only the transformer"):
            loader._load_model(config, SubModelType.VAE)


# A tiny Qwen3.5 text config in the shape of a transformers `Qwen3_5Model` `config.json`, as MOSS-Image ships it.
_TINY_TEXT_ENCODER_CONFIG = {
    "architectures": ["Qwen3_5Model"],
    "model_type": "qwen3_5",
    "text_config": {
        "vocab_size": 64,
        "hidden_size": 32,
        "intermediate_size": 48,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "linear_key_head_dim": 8,
        "linear_value_head_dim": 8,
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.25,
            "mrope_section": [1, 1, 0],
            "mrope_interleaved": True,
        },
    },
}


class TestDiffusersLoader:
    def _config(self, path: Path) -> Main_Diffusers_MossImage_Config:
        return Main_Diffusers_MossImage_Config.model_construct(path=str(path), name="MOSS-Image-Base")

    def _transformer_dir(self, root: Path) -> Path:
        transformer_dir = root / "transformer"
        transformer_dir.mkdir()
        (transformer_dir / "config.json").write_text(
            json.dumps({"_class_name": "MOSSImageTransformer", "_diffusers_version": "0.38.0", **TINY_GEOMETRY})
        )
        return transformer_dir

    def test_the_sharded_transformer_loads_what_its_index_names_at_its_declared_geometry(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        reference = tiny_reference()
        sd = _tiny_state_dict(reference)
        transformer_dir = self._transformer_dir(tmp_path)
        keys = sorted(sd)
        shards = {
            "diffusion_pytorch_model-00001-of-00002.safetensors": keys[::2],
            "diffusion_pytorch_model-00002-of-00002.safetensors": keys[1::2],
        }
        for name, shard_keys in shards.items():
            save_file({k: sd[k] for k in shard_keys}, str(transformer_dir / name))
        _write_index(transformer_dir / "diffusion_pytorch_model.safetensors.index.json", shards)
        # Left behind by an earlier, differently sharded download: it sorts between the two and overlaps both.
        save_file(
            {key: torch.zeros_like(value) for key, value in sd.items()},
            str(transformer_dir / "diffusion_pytorch_model-00001-of-00003.safetensors"),
        )
        loader = _loader(MossImageDiffusersModel, monkeypatch)

        model = loader._load_model(self._config(tmp_path), SubModelType.Transformer)

        _assert_loaded(model, reference)
        loader._ram_cache.make_room.assert_called_once()

    def test_an_unsharded_transformer_needs_no_index(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        reference = tiny_reference()
        transformer_dir = self._transformer_dir(tmp_path)
        save_file(_tiny_state_dict(reference), str(transformer_dir / "diffusion_pytorch_model.safetensors"))
        loader = _loader(MossImageDiffusersModel, monkeypatch)

        model = loader._load_model(self._config(tmp_path), SubModelType.Transformer)

        _assert_loaded(model, reference)

    def test_a_global_int8_precision_hint_follows_the_selected_shards(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        directory = self._transformer_dir(tmp_path)
        reference = tiny_reference()
        sd = _tiny_state_dict(reference)
        stored, _ = int8_convrot_state_dict(reference)
        projections = {key: t for key, t in stored.items() if key.startswith(("layers.0.proj.o.", "layers.1.proj.o."))}
        for key in projections:
            sd.pop(key, None)
        for name, tensors, hinted in (
            ("a.safetensors", sd, "layers.0.proj.o"),
            ("b.safetensors", projections, None),
            ("stale.safetensors", projections, "layers.1.proj.o"),
        ):
            layers = {hinted: {"full_precision_matrix_mult": True}} if hinted else {}
            save_file(tensors, directory / name, metadata={"_quantization_metadata": json.dumps({"layers": layers})})
        _write_index(
            directory / "model.safetensors.index.json", {"a.safetensors": list(sd), "b.safetensors": list(projections)}
        )

        loader = _loader(MossImageDiffusersModel, monkeypatch)
        model = loader._load_model(self._config(tmp_path), SubModelType.Transformer)

        assert model.layers[0].proj["o"].full_precision_matmul
        assert not model.layers[1].proj["o"].full_precision_matmul

    def test_shards_without_an_index_are_refused(self, tmp_path: Path) -> None:
        for name in ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"):
            save_file({"weight": torch.zeros(1)}, str(tmp_path / name))

        with pytest.raises(ValueError, match="no safetensors index, so its weights must be one file, but it holds 2"):
            moss_image_component_shards(tmp_path)

    @pytest.mark.parametrize(
        ("shard_name", "message"),
        [
            ("model-00002-of-00002.safetensors", "missing shard"),
            ("../model.safetensors", "not a relative path inside the model folder"),
        ],
        ids=["missing_shard", "outside_the_folder"],
    )
    def test_an_index_naming_what_the_folder_does_not_hold_is_refused(
        self, tmp_path: Path, shard_name: str, message: str
    ) -> None:
        save_file({"a": torch.zeros(1)}, str(tmp_path / "model-00001-of-00002.safetensors"))
        _write_index(
            tmp_path / "model.safetensors.index.json",
            {"model-00001-of-00002.safetensors": ["a"], shard_name: ["b"]},
        )

        with pytest.raises(ValueError, match=message):
            moss_image_component_shards(tmp_path)

    def _text_encoder_checkpoint(self, root: Path) -> tuple[Path, dict[str, torch.Tensor]]:
        from invokeai.backend.qwen3_5.qwen3_5_encoder import qwen3_5_text_config_from_config_json

        torch.manual_seed(0)
        reference = Qwen35Encoder(qwen3_5_text_config_from_config_json(_TINY_TEXT_ENCODER_CONFIG), final_norm=True)
        directory = root / "text_encoder"
        directory.mkdir()
        (directory / "config.json").write_text(json.dumps(_TINY_TEXT_ENCODER_CONFIG), encoding="utf-8")
        weights = {f"language_model.{key}": value.contiguous() for key, value in reference.state_dict().items()}
        return directory, weights

    @pytest.mark.parametrize("indexed", [True, False], ids=["indexed", "single_file"])
    def test_the_text_encoder_is_the_language_model_read_after_its_final_norm(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, indexed: bool
    ) -> None:
        directory, weights = self._text_encoder_checkpoint(tmp_path)
        checkpoint = weights | {"visual.blocks.0.attn.qkv.weight": torch.zeros(48, 16)}
        if indexed:
            # These unassigned keys would identify a second language model with a higher-priority prefix.
            checkpoint |= {
                key.removeprefix("language_model."): torch.zeros_like(weights[key])
                for key in (
                    "language_model.embed_tokens.weight",
                    "language_model.layers.0.linear_attn.in_proj_qkv.weight",
                )
            }
            # The final norm's weight is indexed, but this scale is left over from an earlier build.
            checkpoint["language_model.norm.weight_scale"] = torch.tensor(0.125)
            # An indexed scale for an unused submodule is also outside the final norm.
            unused_scale = "language_model.norm.0.weight_scale"
            checkpoint[unused_scale] = torch.tensor(0.125)
            _write_index(
                directory / "model.safetensors.index.json",
                {"model.safetensors": [*weights, "visual.blocks.0.attn.qkv.weight", unused_scale]},
            )
            # A stale shard the index does not name.
            save_file(
                {"language_model.embed_tokens.weight": torch.zeros_like(weights["language_model.embed_tokens.weight"])},
                directory / "stale.safetensors",
            )
        save_file(checkpoint, directory / "model.safetensors")
        loader = _loader(MossImageDiffusersModel, monkeypatch)

        encoder = loader._load_model(self._config(tmp_path), SubModelType.TextEncoder)

        assert isinstance(encoder, Qwen35Encoder)
        assert encoder.norm is not None
        loaded = {f"language_model.{key}": value for key, value in encoder.state_dict().items()}
        assert loaded.keys() == weights.keys()
        for key, value in weights.items():
            assert torch.equal(loaded[key], value), key

    @pytest.mark.parametrize(
        "extra",
        ["marker", "scale", "weight", None],
        ids=["marker", "scale", "weight_stale_first", "cross_shard_header_hint"],
    )
    def test_the_text_encoder_reads_int8_tensors_only_from_the_assigned_shard(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, extra: str | None
    ) -> None:
        directory, weights = self._text_encoder_checkpoint(tmp_path)
        layer = "language_model.layers.0.mlp.gate_proj"
        projection_tensors = {
            f"{layer}.weight": torch.full_like(weights.pop(f"{layer}.weight"), 2, dtype=torch.int8),
            f"{layer}.weight_scale": torch.tensor(0.125),
            f"{layer}.comfy_quant": comfy_quant_marker(
                {"format": "int8_tensorwise", "full_precision_matrix_mult": extra is not None}
            ),
        }
        # Exercise both first-copy and last-copy behavior if the assignments are ignored.
        projection_shard, other_shard = (
            ("b.safetensors", "a.safetensors") if extra == "weight" else ("a.safetensors", "b.safetensors")
        )
        assignments = {projection_shard: list(projection_tensors), other_shard: list(weights)}
        _write_index(directory / "model.safetensors.index.json", dict(sorted(assignments.items())))
        save_file(projection_tensors, directory / projection_shard)
        if extra is None:
            # The safety hint applies even though this shard owns none of the hinted projection's tensors.
            header = {"layers": {layer: {"full_precision_matrix_mult": True}}}
            save_file(weights, directory / other_shard, metadata={"_quantization_metadata": json.dumps(header)})
        else:
            key, tensor = {
                "marker": (
                    f"{layer}.comfy_quant",
                    comfy_quant_marker({"format": "int8_tensorwise", "full_precision_matrix_mult": False}),
                ),
                "scale": (f"{layer}.weight_scale", torch.tensor(0.25)),
                "weight": (f"{layer}.weight", torch.full_like(projection_tensors[f"{layer}.weight"], 4)),
            }[extra]
            save_file(weights | {key: tensor}, directory / other_shard)
        loader = _loader(MossImageDiffusersModel, monkeypatch)
        reads = record_reads(monkeypatch, "invokeai.backend.model_manager.load.model_loaders.qwen3_5_encoder")

        encoder = loader._load_model(self._config(tmp_path), SubModelType.TextEncoder)

        projection = encoder.layers[0].mlp.gate_proj
        assert isinstance(projection, Int8ConvrotLinear)
        assert projection.full_precision_matmul
        # 32 inputs of 1 times the indexed codes of 2 and the scale of 0.125.
        torch.testing.assert_close(projection(torch.ones(1, 32)), torch.full((1, 48), 8.0), rtol=0, atol=0)
        assert all(reads.events.count(("read", key)) == 1 for key in projection_tensors)

    @pytest.mark.parametrize(
        "missing",
        [
            "language_model.layers.0.mlp.gate_proj.weight",
            "language_model.layers.0.mlp.gate_proj.weight_scale",
            "language_model.layers.0.mlp.gate_proj.comfy_quant",
            "language_model.embed_tokens.weight",
            "visual.blocks.0.attn.qkv.weight",
        ],
        ids=["weight", "scale", "marker", "embedding", "unused_vision"],
    )
    def test_the_text_encoder_refuses_a_tensor_missing_from_its_assigned_shard(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, missing: str
    ) -> None:
        directory, weights = self._text_encoder_checkpoint(tmp_path)
        layer = "language_model.layers.0.mlp.gate_proj"
        embedding = weights["language_model.embed_tokens.weight"]
        weights["visual.blocks.0.attn.qkv.weight"] = torch.zeros(48, 16)
        assigned = {
            f"{layer}.weight": torch.ones_like(weights.pop(f"{layer}.weight"), dtype=torch.int8),
            f"{layer}.weight_scale": torch.tensor(0.125),
            f"{layer}.comfy_quant": comfy_quant_marker({"format": "int8_tensorwise"}),
        }
        if missing in weights:
            assigned[missing] = weights.pop(missing)
        _write_index(
            directory / "model.safetensors.index.json",
            {"a.safetensors": list(weights), "b.safetensors": list(assigned)},
        )
        weights[missing] = assigned.pop(missing)
        save_file(weights, directory / "a.safetensors")
        save_file(assigned, directory / "b.safetensors")
        loader = _loader(MossImageDiffusersModel, monkeypatch)
        reads = record_reads(monkeypatch, "invokeai.backend.model_manager.load.model_loaders.qwen3_5_encoder")

        config = self._config(tmp_path)
        with pytest.raises(ValueError, match=rf"b\.safetensors.*{re.escape(missing)}") as error:
            loader._load_model(config, SubModelType.TextEncoder)

        assert "matching index and shards" in str(error.value)
        assert reads.events == []
        loader._ram_cache.make_room.assert_not_called()

        assigned[missing] = weights.pop(missing)
        save_file(weights, directory / "a.safetensors")
        save_file(assigned, directory / "b.safetensors")
        encoder = loader._load_model(config, SubModelType.TextEncoder)
        torch.testing.assert_close(encoder.embed_tokens.weight, embedding)
        assert ("read", "visual.blocks.0.attn.qkv.weight") not in reads.events
        torch.testing.assert_close(encoder.layers[0].mlp.gate_proj(torch.ones(1, 32)), torch.full((1, 48), 4.0))
        loader._ram_cache.make_room.assert_called_once()

    def test_the_text_encoder_requires_an_index_assignment_even_if_the_tensor_is_present(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        directory, weights = self._text_encoder_checkpoint(tmp_path)
        key = "language_model.layers.0.mlp.gate_proj.weight"
        shard = "model.safetensors"
        index = directory / "model.safetensors.index.json"
        save_file(weights, directory / shard)
        _write_index(index, {shard: [name for name in weights if name != key]})
        loader = _loader(MossImageDiffusersModel, monkeypatch)
        reads = record_reads(monkeypatch, "invokeai.backend.model_manager.load.model_loaders.qwen3_5_encoder")
        config = self._config(tmp_path)

        with pytest.raises(RuntimeError, match=re.escape(key.removeprefix("language_model."))):
            loader._load_model(config, SubModelType.TextEncoder)

        assert ("read", key) not in reads.events

        _write_index(index, {shard: list(weights)})
        encoder = loader._load_model(config, SubModelType.TextEncoder)
        torch.testing.assert_close(encoder.layers[0].mlp.gate_proj.weight, weights[key])

    @pytest.mark.parametrize(
        ("scale_suffix", "norm_dtype", "with_int8_projection"),
        [
            ("weight_scale", torch.float8_e4m3fn, False),
            ("scale_weight", torch.float8_e4m3fn, True),
            ("weight_scale_inv", torch.float8_e4m3fn, False),
            ("weight_scale_2", torch.float8_e4m3fn, False),
            ("weight_scale", torch.int8, False),
        ],
        ids=["scaled_fp8", "mixed_int8_scaled_fp8", "inverse_scale", "unknown_scale", "marked_int8_norm"],
    )
    def test_the_text_encoder_refuses_a_scaled_final_norm_before_reserving(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        scale_suffix: str,
        norm_dtype: torch.dtype,
        with_int8_projection: bool,
    ) -> None:
        directory, weights = self._text_encoder_checkpoint(tmp_path)
        norm = "language_model.norm"
        unscaled_norm = torch.full((32,), 2.0)
        weights[f"{norm}.weight"] = unscaled_norm.to(norm_dtype)
        if with_int8_projection:
            layer = "language_model.layers.0.mlp.gate_proj"
            weights[f"{layer}.weight"] = torch.ones_like(weights[f"{layer}.weight"], dtype=torch.int8)
            weights[f"{layer}.weight_scale"] = torch.tensor(0.125)
            weights[f"{layer}.comfy_quant"] = comfy_quant_marker({"format": "int8_tensorwise"})
        sidecars = {f"{norm}.{scale_suffix}": torch.tensor(0.125)}
        if norm_dtype is torch.int8:
            sidecars[f"{norm}.comfy_quant"] = comfy_quant_marker({"format": "int8_tensorwise"})
        _write_index(
            directory / "model.safetensors.index.json",
            {"a.safetensors": list(weights), "b.safetensors": list(sidecars)},
        )
        save_file(weights, directory / "a.safetensors")
        save_file(sidecars, directory / "b.safetensors")
        loader = _loader(MossImageDiffusersModel, monkeypatch)

        reads = record_reads(monkeypatch, "invokeai.backend.model_manager.load.model_loaders.qwen3_5_encoder")

        config = self._config(tmp_path)
        with pytest.raises(
            ValueError, match=rf"unsupported final normalization scale.*language_model\.norm\.{scale_suffix}"
        ) as error:
            loader._load_model(config, SubModelType.TextEncoder)

        assert "with an unscaled final norm" in str(error.value)
        assert reads.events == []
        loader._ram_cache.make_room.assert_not_called()

        if norm_dtype is torch.int8:
            unscaled_norm = torch.full((32,), 0.25)
            weights[f"{norm}.weight"] = unscaled_norm
            save_file(weights, directory / "a.safetensors")
        _write_index(directory / "model.safetensors.index.json", {"a.safetensors": list(weights)})
        encoder = loader._load_model(config, SubModelType.TextEncoder)
        torch.testing.assert_close(encoder.norm.weight, unscaled_norm)
        loader._ram_cache.make_room.assert_called_once()

    def test_the_vae_never_loads_in_float16(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        from diffusers import AutoencoderKLFlux2

        AutoencoderKLFlux2(
            down_block_types=("DownEncoderBlock2D",),
            up_block_types=("UpDecoderBlock2D",),
            block_out_channels=(32,),
            layers_per_block=1,
            mid_block_add_attention=False,
        ).save_pretrained(tmp_path / "vae")
        loader = _loader(MossImageDiffusersModel, monkeypatch)
        # `precision: auto` picks float16 on CUDA and MPS, in which the FLUX autoencoders break.
        loader._torch_dtype = torch.float16

        vae = loader._load_model(self._config(tmp_path), SubModelType.VAE)

        assert isinstance(vae, AutoencoderKLFlux2)
        assert vae.dtype in (torch.bfloat16, torch.float32)

    def test_the_scheduler_is_not_a_submodel_it_loads(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        loader = _loader(MossImageDiffusersModel, monkeypatch)

        with pytest.raises(ValueError, match="not scheduler"):
            loader._load_model(self._config(tmp_path), SubModelType.Scheduler)

    def test_a_foreign_config_is_refused(self, monkeypatch: pytest.MonkeyPatch) -> None:
        loader = _loader(MossImageDiffusersModel, monkeypatch)

        with pytest.raises(ValueError, match="Main_Diffusers_MossImage_Config"):
            loader._load_model(SimpleNamespace(path="whatever"), SubModelType.Transformer)  # type: ignore[arg-type]


class TestFp8Storage:
    """FP8 Storage on the vendored transformer, through the loader's own load path.

    The vendored forward casts activations to some layers' weight dtype before calling them, so those layers must stay
    in the compute dtype. Float32 compute on the CPU: what is under test is the dtype plumbing, not bf16 numerics.
    """

    def _load_with_fp8_storage(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, skip_patterns: tuple[str, ...]
    ) -> torch.nn.Module:
        monkeypatch.setattr(loader_module, "MOSS_IMAGE_FP8_SKIP_PATTERNS", skip_patterns)
        path = tmp_path / "moss.safetensors"
        save_file(_tiny_state_dict(tiny_reference()), str(path))
        loader = _loader(MossImageCheckpointModel, monkeypatch)
        loader._should_use_fp8 = lambda _config, _submodel=None: True
        config = Main_Checkpoint_MossImage_Config.model_construct(path=str(path), name="moss")
        return loader._load_model(config, SubModelType.Transformer)

    def test_the_cast_model_runs_and_stays_close_to_the_full_precision_one(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        model = self._load_with_fp8_storage(monkeypatch, tmp_path, MOSS_IMAGE_FP8_SKIP_PATTERNS)

        stored_fp8 = {name for name, p in model.named_parameters() if p.dtype is torch.float8_e4m3fn}
        # The bulk of the blocks is stored in fp8; what the forward reads the dtype of is not.
        assert "layers.0.proj.k.weight" in stored_fp8
        assert "layers.0.proj.ffn_up_gate.weight" in stored_fp8
        assert "layers.0.proj.q.weight" not in stored_fp8
        assert "video_embedder.weight" not in stored_fp8

        output = forward(model)
        expected = forward(tiny_reference())
        assert torch.isfinite(output).all()
        # e4m3 keeps three mantissa bits: a few percent per weight, which a forward of three blocks keeps that order.
        relative_error = (output - expected).norm() / expected.norm()
        assert relative_error < 0.1

    @pytest.mark.parametrize("dropped", MOSS_IMAGE_FP8_SKIP_PATTERNS)
    def test_every_skip_pattern_is_needed(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, dropped: str) -> None:
        model = self._load_with_fp8_storage(
            monkeypatch, tmp_path, tuple(p for p in MOSS_IMAGE_FP8_SKIP_PATTERNS if p != dropped)
        )

        with pytest.raises(RuntimeError):
            forward(model)


class TestFusedAndInt8Checkpoints:
    """Comfy-Org's two single files, fused `proj.qkv` in both, on a tiny transformer."""

    def _load(self, monkeypatch: pytest.MonkeyPatch, path: Path, *, fp8_storage: bool = False) -> tuple[Any, Any]:
        loader = _loader(MossImageCheckpointModel, monkeypatch)
        config = self._config(path, fp8_storage=fp8_storage)
        return loader._load_model(config, SubModelType.Transformer), loader

    @staticmethod
    def _config(path: Path, *, fp8_storage: bool = False) -> Main_Checkpoint_MossImage_Config:
        return Main_Checkpoint_MossImage_Config.model_construct(
            path=str(path),
            name="moss",
            default_settings=MainModelDefaultSettings(fp8_storage=True) if fp8_storage else None,
        )

    @pytest.mark.parametrize("prefix", ["", "model.diffusion_model."])
    def test_a_fused_bf16_file_loads_as_the_split_model(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, prefix: str
    ) -> None:
        reference = tiny_reference()
        path = tmp_path / "moss_image_base_bf16.safetensors"
        save_file({f"{prefix}{k}": v for k, v in fuse_qkv(_tiny_state_dict(reference)).items()}, str(path))

        model, loader = self._load(monkeypatch, path)

        _assert_loaded(model, reference)
        torch.testing.assert_close(forward(model), forward(reference))
        loader._ram_cache.make_room.assert_called_once()

    def test_an_int8_convrot_file_keeps_its_projections_int8_and_each_part_its_own_scale(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        stored, meant = int8_convrot_state_dict(tiny_reference())
        path = tmp_path / "moss_image_base_int8_convrot.safetensors"
        layers = {"model.diffusion_model.layers.1.proj.qkv": {"full_precision_matrix_mult": True}}
        save_file(stored, str(path), metadata={"_quantization_metadata": json.dumps({"layers": layers})})
        seen: dict[str, bool] = {}
        from invokeai.backend.quantization import single_file_checkpoint

        original_install = single_file_checkpoint.install_int8_convrot_layers

        def install(*args, **kwargs):
            seen["source_tensors_mapped"] = kwargs.get("source_tensors_mapped", False)
            return original_install(*args, **kwargs)

        monkeypatch.setattr(single_file_checkpoint, "install_int8_convrot_layers", install)

        model, loader = self._load(monkeypatch, path)

        # The checkpoint is mapped, while the derived RoPE buffer is owned; count conservatively for the mixed source.
        assert seen["source_tensors_mapped"] is True
        block = model.layers[1].proj
        # `proj` is a ModuleDict: the swap has to land in it, not on a stray attribute.
        for name in ("k", "v", "o", "ffn_up_gate", "ffn_down"):
            assert isinstance(block[name], Int8ConvrotLinear), name
            assert block[name].full_precision_matmul == (name in ("k", "v"))
        # What the forward reads the dtype of: dense, though the file holds it int8.
        assert type(block["q"]) is torch.nn.Linear
        assert block["q"].weight.dtype is torch.float32
        # k's rows and scales are the middle third of the fused tensor, untouched.
        assert torch.equal(block["k"].weight, stored["layers.1.proj.qkv.weight"][64:128])
        assert torch.equal(block["k"].weight_scale, stored["layers.1.proj.qkv.weight_scale"][64:128])
        assert torch.equal(block["v"].weight_scale, stored["layers.1.proj.qkv.weight_scale"][128:])
        # The text refiner and the stem were never quantized.
        assert type(model.text_embedder.blocks[0].qkv) is torch.nn.Linear
        # The same function as a dense model holding the values the file decodes to.
        torch.testing.assert_close(forward(model), forward(with_state_dict(meant)), rtol=1e-4, atol=1e-5)
        loader._ram_cache.make_room.assert_called_once()

    def test_fp8_storage_leaves_an_int8_build_as_the_build_stores_it(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        stored, _ = int8_convrot_state_dict(tiny_reference())
        path = tmp_path / "moss_image_base_int8_convrot.safetensors"
        save_file(stored, str(path))
        # Only the device probe is doubled: the request, the model kind and the format go through the real gate.
        monkeypatch.setattr(load_default, "_device_supports_fp8_storage", lambda *_args, **_kwargs: True)

        with caplog.at_level(logging.INFO, logger=__name__):
            plain, _ = self._load(monkeypatch, path)
            model, loader = self._load(monkeypatch, path, fp8_storage=True)

        assert loader._should_use_fp8(self._config(path, fp8_storage=True), SubModelType.Transformer)
        assert [
            n for n, t in [*model.named_parameters(), *model.named_buffers()] if t.dtype is torch.float8_e4m3fn
        ] == []
        # Same keys, dtypes and values as the plain load, and the skip line once, for the load that asked.
        assert_fp8_storage_declined(model, plain, [record.getMessage() for record in caplog.records], "moss")
        assert torch.equal(forward(model), forward(plain))


class TestMossTardEngrams:
    """MOSS-TARD's checkpoints are the Comfy-Org layouts plus `moss_engrams.weight`, which no transformer key fits."""

    @staticmethod
    def _config(path: Path, *, has_artist_engrams: bool = True) -> Main_Checkpoint_MossImage_Config:
        return Main_Checkpoint_MossImage_Config.model_construct(
            path=str(path), name="moss-tard", has_artist_engrams=has_artist_engrams
        )

    @staticmethod
    def _write(path: Path, tensors: dict[str, torch.Tensor]) -> Path:
        save_file(
            {**tensors, "moss_engrams.weight": engram_rows()},
            str(path),
            metadata={"vocab_json": vocab_json(ARTISTS), "engram.tensor_key": "moss_engrams.weight"},
        )
        return path

    def test_a_fused_bf16_checkpoint_with_a_table_loads_the_transformer_and_never_reads_the_table(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        reference = tiny_reference()
        path = self._write(tmp_path / "MossTard_v1_bf16.safetensors", fuse_qkv(_tiny_state_dict(reference)))
        reads = record_reads(monkeypatch)
        loader = _loader(MossImageCheckpointModel, monkeypatch)

        model = loader._load_model(self._config(path), SubModelType.Transformer)

        _assert_loaded(model, reference)
        torch.testing.assert_close(forward(model), forward(reference))
        assert "moss_engrams.weight" not in reads.tensors
        assert "layers.0.proj.qkv.weight" in reads.tensors

    def test_an_int8_convrot_checkpoint_with_a_table_loads_its_transformer(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        stored, meant = int8_convrot_state_dict(tiny_reference())
        path = self._write(tmp_path / "MossTard_v1_int8_convrot.safetensors", stored)
        loader = _loader(MossImageCheckpointModel, monkeypatch)

        model = loader._load_model(self._config(path), SubModelType.Transformer)

        assert isinstance(model.layers[1].proj["k"], Int8ConvrotLinear)
        torch.testing.assert_close(forward(model), forward(with_state_dict(meant)), rtol=1e-4, atol=1e-5)

    def test_the_table_is_skipped_under_the_key_the_metadata_names(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        reference = tiny_reference()
        path = tmp_path / "MossTard_renamed.safetensors"
        save_file(
            {**fuse_qkv(_tiny_state_dict(reference)), "engrams.table": engram_rows()},
            str(path),
            metadata={"vocab_json": vocab_json(ARTISTS), "engram.tensor_key": "engrams.table"},
        )
        reads = record_reads(monkeypatch)
        loader = _loader(MossImageCheckpointModel, monkeypatch)

        model = loader._load_model(self._config(path), SubModelType.Transformer)

        _assert_loaded(model, reference)
        assert "engrams.table" not in reads.tensors

    def test_the_engrams_submodel_is_the_table_and_only_the_table_is_read(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        path = self._write(tmp_path / "MossTard_v1_bf16.safetensors", fuse_qkv(_tiny_state_dict(tiny_reference())))
        loader = _loader(MossImageCheckpointModel, monkeypatch)

        table = loader._load_model(self._config(path), SubModelType.Engrams)

        assert isinstance(table, ArtistEngramTable)
        assert table.index.names == ARTISTS
        assert torch.equal(table.weight, engram_rows())
        # The cache is told the table's size, not the checkpoint's.
        assert loader.get_size_fs(self._config(path), path, SubModelType.Engrams) == len(ARTISTS) * 2 * DIM * 2
        assert calc_model_size_by_data(logging.getLogger(__name__), table) == len(ARTISTS) * 2 * DIM * 2

    def test_a_checkpoint_without_a_table_refuses_the_engrams_submodel(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        path = tmp_path / "moss-image-dit.safetensors"
        save_file(_tiny_state_dict(tiny_reference()), str(path))
        loader = _loader(MossImageCheckpointModel, monkeypatch)

        with pytest.raises(ValueError, match="carries no artist engram table"):
            loader._load_model(self._config(path, has_artist_engrams=False), SubModelType.Engrams)

    def test_the_other_submodels_stay_refused(self, monkeypatch: pytest.MonkeyPatch) -> None:
        loader = _loader(MossImageCheckpointModel, monkeypatch)

        with pytest.raises(ValueError, match="holds only the transformer"):
            loader._load_model(self._config(Path("moss.safetensors")), SubModelType.TextEncoder)

    def test_a_standalone_table_loads_as_the_same_table_type(self, tmp_path: Path) -> None:
        path = write_engram_file(tmp_path / "MossTard_v1_engrams_only_bf16.safetensors")
        loader = object.__new__(MossImageEngramTableLoader)
        config = TI_File_MossImage_Config.model_construct(path=str(path), name="engrams")

        table = loader._load_model(config)

        assert isinstance(table, ArtistEngramTable)
        assert torch.equal(table.weight, engram_rows())
        with pytest.raises(ValueError, match="no submodels"):
            loader._load_model(config, SubModelType.Transformer)


class TestTorchaoFp8Checkpoint:
    """unsloth's fp8 build: the block projections as `<layer>._weight_qdata` (float8_e4m3fn) plus a `[out, 1]` float32
    scale, everything else dense. Real tiny tensors through the loader; compute is float32 on the CPU."""

    QUANTIZED = ("q", "k", "v", "o", "ffn_up_gate", "ffn_down")

    def _file(self, tmp_path: Path, prefix: str = "") -> tuple[Path, dict[str, torch.Tensor], dict[str, Any]]:
        """The written file, the dense weights it keeps, and what each quantized layer means: (codes, scale)."""
        dense = _tiny_state_dict(tiny_reference())
        stored = dict(dense)
        generator = torch.Generator().manual_seed(7)
        quantized: dict[str, Any] = {}
        for index in range(TINY_GEOMETRY["num_layers"]):
            for name in self.QUANTIZED:
                layer = f"layers.{index}.proj.{name}"
                weight = dense.pop(f"{layer}.weight")
                del stored[f"{layer}.weight"]
                # Per-row and far from uniform, so a scale applied to the wrong rows or dropped shows in a forward.
                scale = torch.rand(weight.shape[0], 1, generator=generator) * 3 + 0.25
                codes = (weight / scale).to(torch.float8_e4m3fn)
                stored[f"{layer}._weight_qdata"] = codes
                stored[f"{layer}._weight_scale"] = scale
                quantized[layer] = (codes, scale)
        path = tmp_path / "MOSS-Image-Base-FP8.safetensors"
        save_file({f"{prefix}{key}": value for key, value in stored.items()}, str(path))
        return path, dense, quantized

    def _load(
        self,
        monkeypatch: pytest.MonkeyPatch,
        path: Path,
        *,
        keep_fp8: bool,
        fp8_compute_only: bool = False,
        dtype: torch.dtype = torch.float32,
    ) -> tuple[Any, Any, dict[str, torch.Tensor]]:
        """The model, its loader, and the tensors the loader read from the real file.

        `keep_fp8` is FP8 Storage on. `fp8_compute_only` keeps the file's fp8 layers for the fp8 matmul with FP8
        Storage off."""
        loaded = record_reads(monkeypatch).tensors
        loader = _loader(MossImageCheckpointModel, monkeypatch)
        monkeypatch.setattr(
            loader_module.TorchDevice, "choose_bfloat16_safe_dtype", staticmethod(lambda _device: dtype)
        )
        monkeypatch.setattr(load_default, "_device_supports_fp8_storage", lambda *_args: True)
        monkeypatch.setattr(load_default, "should_keep_fp8_weights", lambda _device: fp8_compute_only)
        config = Main_Checkpoint_MossImage_Config.model_construct(
            path=str(path), name="moss", default_settings=MainModelDefaultSettings(fp8_storage=keep_fp8)
        )
        return loader._load_model(config, SubModelType.Transformer), loader, loaded

    @pytest.mark.parametrize(
        ("storage", "compute", "expected"),
        [(False, False, "full-float32"), (False, True, "fp8-float32"), (True, False, "fp8-float32-layerwise")],
    )
    def test_checkpoint_cache_identity_matches_the_loaded_fp8_format(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, storage: bool, compute: bool, expected: str
    ) -> None:
        path, _, _ = self._file(tmp_path)
        model, loader, _ = self._load(monkeypatch, path, keep_fp8=storage, fp8_compute_only=compute)
        config = loader._load_decision.config
        key = loader._get_cache_key(config, SubModelType.Transformer)
        assert key.endswith(f":transformer:storage={expected}")
        assert (model.layers[0].proj["k"].weight.dtype is torch.float8_e4m3fn) == (storage or compute)

    @pytest.mark.parametrize("prefix", ["", "model.diffusion_model."])
    def test_with_fp8_storage_the_file_keeps_its_fp8_layers_and_the_dense_remainder_stays_dense(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, prefix: str
    ) -> None:
        path, dense, quantized = self._file(tmp_path, prefix)

        model, loader, _ = self._load(monkeypatch, path, keep_fp8=True)

        for layer in ("layers.0.proj.k", "layers.2.proj.ffn_down"):
            codes, scale = quantized[layer]
            module = model.get_submodule(layer)
            assert module.weight.dtype is torch.float8_e4m3fn, layer
            assert torch.equal(module.weight.view(torch.uint8), codes.view(torch.uint8)), layer
            # Flat per-row, the form the fp8 matmul reads.
            assert module.weight_scale.shape == (codes.shape[0],), layer
            assert torch.equal(module.weight_scale, scale.reshape(-1)), layer
        # `.proj.q` is a skip pattern: the forward reads its dtype, so it is folded with its scale applied.
        for index in range(TINY_GEOMETRY["num_layers"]):
            codes, scale = quantized[f"layers.{index}.proj.q"]
            q = model.layers[index].proj["q"]
            assert torch.equal(q.weight, codes.float() * scale), index
            assert not hasattr(q, "weight_scale")
        # What the forward reads the dtype of stays dense, bit for bit: the skip patterns' layers.
        for key in (
            "video_embedder.weight",
            "text_embedder.proj.weight",
            "time_embedding.0.weight",
            "shared_block_modulation.weight",
            "video_head_modulation.weight",
            "final_linear_video.weight",
        ):
            assert torch.equal(model.state_dict()[key], dense[key]), key
        # The rest of the dense layers stay dense too, even with FP8 Storage on: re-encoded as unscaled fp8 they
        # underflow (`time_embedding.2` lost most of its weights), and the build ships them dense on purpose.
        for key in (
            "time_embedding.2.weight",
            "time_embedding.2.bias",
            *(
                f"text_embedder.blocks.{i}.{part}.{name}"
                for i in range(2)
                for part in _TEXT_BLOCK_LINEARS
                for name in ("weight", "bias")
            ),
        ):
            assert torch.equal(model.state_dict()[key], dense[key]), key
        meant = dict(dense)
        loader._ram_cache.make_room.assert_called_once()

        # The kept layers dequantize with their own per-row scale in the forward, as the cache runs them. The scales
        # are far from uniform, so a dropped one or one paired with the wrong rows moves the output.
        for layer, (codes, scale) in quantized.items():
            meant[f"{layer}.weight"] = codes.float() * scale
        apply_custom_layers_to_model(model)
        torch.testing.assert_close(forward(model), forward(with_state_dict(meant)), rtol=1e-4, atol=1e-5)

    @pytest.mark.parametrize(
        ("kwargs", "kept"),
        [
            pytest.param({"keep_fp8": True}, True, id="kept-for-fp8-storage"),
            pytest.param({"keep_fp8": False, "fp8_compute_only": True}, True, id="kept-for-fp8-compute"),
            pytest.param({"keep_fp8": False}, False, id="folded"),
        ],
    )
    def test_the_reservation_is_the_resident_size_plus_the_scales_the_load_holds(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, kwargs: dict[str, Any], kept: bool
    ) -> None:
        """The reservation the load asks for, counted from the fixture's shapes: the fp8 layers a file keeps at one byte per
        element, `.proj.q` (read by dtype, so widened) and everything dense at the compute dtype, plus the scales held
        on the side while the load runs (also on the folded path, where they are consumed afterwards)."""
        path, dense, quantized = self._file(tmp_path)
        compute = torch.bfloat16

        _, loader, _ = self._load(monkeypatch, path, dtype=compute, **kwargs)

        expected = sum(tensor.numel() * compute.itemsize for tensor in dense.values())
        for layer, (codes, scale) in quantized.items():
            stays_fp8 = kept and not layer.endswith(".proj.q")
            expected += codes.numel() * (1 if stays_fp8 else compute.itemsize) + scale.numel() * scale.element_size()
        (reserved,), _ = loader._ram_cache.make_room.call_args
        assert reserved == expected

    def test_without_anything_asking_for_fp8_every_layer_is_folded_to_the_codes_times_the_scale(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        path, dense, quantized = self._file(tmp_path)
        reservations: list[dict[str, object]] = []
        from invokeai.backend.quantization import single_file_checkpoint

        reserve_for_load = single_file_checkpoint.reserve_for_load

        def record_reservation(*args: object, **kwargs: object) -> None:
            reservations.append(kwargs)
            reserve_for_load(*args, **kwargs)

        monkeypatch.setattr(single_file_checkpoint, "reserve_for_load", record_reservation)

        model, _, _ = self._load(monkeypatch, path, keep_fp8=False)

        # FP8 files are read with safetensors' pread backend, so the source storage is owned.
        assert [name for name, p in model.named_parameters() if p.dtype is not torch.float32] == []
        for layer, (codes, scale) in quantized.items():
            assert torch.equal(model.get_submodule(layer).weight, codes.float() * scale), layer

    @needs_mapping_that_shows_file_writes
    @pytest.mark.parametrize("keep_fp8", [False, True], ids=["folded", "kept"])
    def test_no_parameter_reads_the_file_after_the_load(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, keep_fp8: bool
    ) -> None:
        """The dense tensors are stored in the compute dtype, so neither the fold nor the cast replaces them, and a kept
        load leaves the fp8 codes as read. A parameter that is still a slice of the file's mapping pins the whole file,
        which the cache's size calculation cannot see."""
        path, _, _ = self._file(tmp_path)

        model, _, _ = self._load(monkeypatch, path, keep_fp8=keep_fp8)

        assert tensors_reading_the_file(model, path) == []

    def test_a_kept_fp8_load_does_not_copy_the_codes(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        path, _, _ = self._file(tmp_path)

        model, _, loaded = self._load(monkeypatch, path, keep_fp8=True)

        codes = model.get_parameter("layers.0.proj.k.weight")
        assert codes.data_ptr() == loaded["layers.0.proj.k._weight_qdata"].data_ptr()

    def _refused(self, monkeypatch: pytest.MonkeyPatch, path: Path) -> Any:
        loader = _loader(MossImageCheckpointModel, monkeypatch)
        config = Main_Checkpoint_MossImage_Config.model_construct(path=str(path), name="moss")
        with pytest.raises(ValueError, match="mixes torchao fp8 layers with other quantization keys") as raised:
            loader._load_model(config, SubModelType.Transformer)
        loader._ram_cache.make_room.assert_not_called()
        return raised

    def test_a_file_mixing_torchao_and_int8_layers_is_refused_before_anything_is_reserved(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """The installer's twin: an I8 weight with its scale and marker beside the torchao pairs."""
        path, _, _ = self._file(tmp_path)
        stored = load_file(path)
        stored["text_embedder.blocks.0.qkv.weight"] = torch.zeros(192, 64, dtype=torch.int8)
        stored["text_embedder.blocks.0.qkv.weight_scale"] = torch.ones(192, 1)
        stored["text_embedder.blocks.0.qkv.comfy_quant"] = comfy_quant_marker(CONVROT_MARKER)
        save_file(stored, str(path))

        self._refused(monkeypatch, path)

    def test_a_stray_scale_beside_a_torchao_pair_is_refused_not_overwritten(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        path, _, _ = self._file(tmp_path)
        stored = load_file(path)
        stored["layers.0.proj.k.weight_scale"] = torch.ones(64)
        save_file(stored, str(path))

        self._refused(monkeypatch, path)

    def test_a_plain_fp8_weight_without_a_scale_inside_a_torchao_file_is_refused(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        path, _, _ = self._file(tmp_path)
        stored = load_file(path)
        stored["text_embedder.blocks.0.qkv.weight"] = torch.zeros(192, 64).to(torch.float8_e4m3fn)
        save_file(stored, str(path))

        self._refused(monkeypatch, path)

    def test_a_comfyui_scaled_fp8_layer_inside_a_torchao_file_is_refused(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        path, _, _ = self._file(tmp_path)
        stored = load_file(path)
        stored["text_embedder.blocks.0.qkv.weight"] = torch.zeros(192, 64).to(torch.float8_e4m3fn)
        stored["text_embedder.blocks.0.qkv.weight_scale"] = torch.ones(192)
        save_file(stored, str(path))

        self._refused(monkeypatch, path)


class TestGGUFLoader:
    """unsloth's split layout and leejet's fused, metadata-free one, as real tiny GGUF files."""

    def _load(self, monkeypatch: pytest.MonkeyPatch, path: Path) -> tuple[Any, Any]:
        loader = _loader(MossImageGGUFModel, monkeypatch)
        config = Main_GGUF_MossImage_Config.model_construct(path=str(path), name="moss")
        return loader._load_model(config, SubModelType.Transformer), loader

    @pytest.mark.parametrize(
        ("fused", "architecture"), [(False, "moss_image"), (True, None)], ids=["unsloth", "leejet"]
    )
    def test_the_gguf_computes_what_its_file_means(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, fused: bool, architecture: str | None
    ) -> None:
        """Not bit-exact: torch's block kernels multiply codes by their fp16 scale in fp16, the reference reader in
        float32. A wrong third of the fused rows, a dropped norm or a missing key is off by far more."""
        path = tmp_path / "moss.gguf"
        meant = write_moss_image_gguf(path, tiny_reference(), fused=fused, architecture=architecture)

        model, loader = self._load(monkeypatch, path)
        apply_custom_layers_to_model(model)

        torch.testing.assert_close(forward(model), forward(with_state_dict(meant)), atol=1e-3, rtol=1e-3)
        loader._ram_cache.make_room.assert_called_once()

    @pytest.mark.parametrize("fused", [False, True], ids=["split", "fused"])
    def test_only_the_projections_the_forward_never_reads_the_dtype_of_stay_packed(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, fused: bool
    ) -> None:
        path = tmp_path / "moss.gguf"
        write_moss_image_gguf(path, tiny_reference(), fused=fused, architecture=None if fused else "moss_image")

        model, _ = self._load(monkeypatch, path)

        block = model.layers[0].proj
        # leejet quantizes only the fused qkv and keeps the rest BF16, which unpacks at load; unsloth quantizes more.
        packed = ("k", "v") if fused else ("k", "v", "o", "ffn_up_gate", "ffn_down")
        for name in packed:
            assert isinstance(block[name].weight.data, GGMLTensor), name
        if not fused:
            assert isinstance(model.text_embedder.blocks[0].qkv.weight.data, GGMLTensor)
            # Quantized in the file, but the forward reads their dtype: the skip patterns unpack them.
            for module in (model.video_embedder, model.time_embedding[0], model.text_embedder.proj):
                assert type(module.weight.data) is torch.Tensor
        # `q` was quantized in the file (as part of the fused tensor, or on its own) and is dense here.
        assert type(block["q"].weight.data) is torch.Tensor
        assert block["q"].weight.dtype is torch.float32
        # Read outside a matmul, or BF16 in the file: nothing to keep packed.
        for module in (model.video_embedder, model.final_linear_video, model.shared_block_modulation):
            assert type(module.weight.data) is torch.Tensor
        assert type(model.layers[0].norm1.weight.data) is torch.Tensor

    def test_a_comfyui_prefixed_gguf_loads_like_an_unprefixed_one(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        path = tmp_path / "moss.gguf"
        meant = write_moss_image_gguf(
            path, tiny_reference(), fused=True, architecture=None, prefix="model.diffusion_model."
        )

        model, _ = self._load(monkeypatch, path)
        apply_custom_layers_to_model(model)

        torch.testing.assert_close(forward(model), forward(with_state_dict(meant)), atol=1e-3, rtol=1e-3)

    def test_the_gguf_refuses_submodels_it_does_not_contain(self, monkeypatch: pytest.MonkeyPatch) -> None:
        loader = _loader(MossImageGGUFModel, monkeypatch)
        config = Main_GGUF_MossImage_Config.model_construct(path="moss.gguf", name="moss")

        with pytest.raises(ValueError, match="holds only the transformer"):
            loader._load_model(config, SubModelType.VAE)


@needs_mapping_that_shows_file_writes
def test_a_float8_shard_read_by_its_index_does_not_pin_the_file(tmp_path: Path) -> None:
    """The sharded read picks keys per shard; the bf16 norms beside a float8 weight would otherwise stay views of
    the whole shard."""
    shard = tmp_path / "diffusion_pytorch_model-00001-of-00001.safetensors"
    save_file(
        {
            "blocks.0.norm.weight": torch.arange(65, dtype=torch.float32).to(torch.bfloat16),
            "blocks.0.proj.weight": torch.ones(256, 256).to(torch.float8_e4m3fn),
        },
        str(shard),
        metadata={"format": "pt"},
    )
    _write_index(tmp_path / "diffusion_pytorch_model.safetensors.index.json", {shard.name: ["blocks.0.norm.weight"]})

    sd, _, _ = loader_module._read_transformer_shards(moss_image_component_shards(tmp_path))

    assert list(sd) == ["blocks.0.norm.weight"]
    assert tensors_reading_the_file(sd, shard) == []


def _float8_file(path: Path) -> Path:
    save_file(
        {
            "blocks.0.norm.weight": torch.arange(65, dtype=torch.float32).to(torch.bfloat16),
            "blocks.0.proj.weight": torch.ones(256, 256).to(torch.float8_e4m3fn),
        },
        str(path),
        metadata={"format": "pt"},
    )
    return path


@needs_mapping_that_shows_file_writes
def test_an_unsharded_float8_component_does_not_pin_the_file(tmp_path: Path) -> None:
    path = _float8_file(tmp_path / "diffusion_pytorch_model.safetensors")

    sd, _, _ = loader_module._read_transformer_shards(moss_image_component_shards(tmp_path))

    assert tensors_reading_the_file(sd, path) == []


@needs_mapping_that_shows_file_writes
def test_a_single_file_float8_checkpoint_does_not_pin_the_file(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    path = _float8_file(tmp_path / "moss-image-dit.safetensors")
    loader = _loader(MossImageCheckpointModel, monkeypatch)
    # The read is what is under test; the transformer build one call further is covered by the loads above.
    read: dict[str, torch.Tensor] = {}
    monkeypatch.setattr(loader_module, "moss_image_transformer_config", lambda _sd: {})
    monkeypatch.setattr(loader, "_load_transformer", lambda _config, sd, _geometry, _what, **_: read.update(sd))
    config = Main_Checkpoint_MossImage_Config.model_construct(path=str(path), name="moss")

    loader._load_model(config, SubModelType.Transformer)

    assert tensors_reading_the_file(read, path) == []
