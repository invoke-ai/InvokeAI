"""Regression tests for Qwen3 Encoder config probing.

See https://github.com/invoke-ai/InvokeAI/issues/9090

`Qwen2.5-1.5B-Instruct` (a standalone causal LM) was being misidentified as a
`Qwen3Encoder` because the diffusers-style config check matched any directory with
`config.json` at the root and a Qwen* class name. A complete causal LM also bundles
tokenizer files at the root, while standalone text_encoder downloads do not — we
use that to disambiguate.
"""

import json
import struct
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch

import pytest
import torch
from safetensors.torch import load_file, save_file
from transformers import (
    Gemma3Config,
    Gemma3ForCausalLM,
    Gemma3ForConditionalGeneration,
    Gemma3TextConfig,
    Qwen3Config,
    Qwen3ForCausalLM,
    Qwen3MoeConfig,
    Qwen3MoeForCausalLM,
)

from invokeai.app.invocations.flux2.flux2_klein_model_loader import Flux2KleinModelLoaderInvocation
from invokeai.app.invocations.z_image.z_image_model_loader import ZImageModelLoaderInvocation
from invokeai.backend.model_manager.configs.factory import ModelConfigFactory
from invokeai.backend.model_manager.configs.identification_utils import InvalidMatchError, NotAMatchError
from invokeai.backend.model_manager.configs.qwen3_encoder import (
    Qwen3Encoder_Checkpoint_Config,
    Qwen3Encoder_GGUF_Config,
    Qwen3Encoder_Qwen3Encoder_Config,
    Qwen3Encoder_SDNQ_Folder_Config,
    _has_gemma2_keys,
    _has_qwen_vl_visual_tower,
)
from invokeai.backend.model_manager.load.model_loaders.z_image import Qwen3EncoderSDNQLoader
from invokeai.backend.model_manager.model_on_disk import ModelOnDisk
from invokeai.backend.model_manager.taxonomy import Flux2VariantType, Qwen3VariantType
from invokeai.backend.quantization.sdnq.loaders import (
    _parse_quantization_config,
    read_sdnq_quantization_config,
    sdnq_sd_loader,
)
from tests.fixtures.nested_json import JSON_NESTED_TOO_DEEP

_OVERRIDE_FIELDS: dict[str, object] = {
    "hash": "blake3:fakehash",
    "path": "/fake/models/test-model",
    "file_size": 1000,
    "name": "test-model",
    "description": "test",
    "source": "test",
    "source_type": "path",
    "key": "test-key",
}


def _write_config(path: Path, hidden_size: int = 2560, architecture: str = "Qwen2ForCausalLM") -> None:
    path.write_text(json.dumps({"architectures": [architecture], "hidden_size": hidden_size}))


@pytest.mark.parametrize("tokenizer_file", ["tokenizer.json", "tokenizer.model", "tokenizer_config.json"])
def test_complete_causal_lm_is_rejected(tokenizer_file: str) -> None:
    """A directory with config.json + tokenizer files at root is a TextLLM, not a Qwen3 encoder."""
    with TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        _write_config(root / "config.json")
        (root / tokenizer_file).write_text("{}")

        mod = MagicMock()
        mod.path = root

        with pytest.raises(NotAMatchError, match="complete causal LM"):
            Qwen3Encoder_Qwen3Encoder_Config.from_model_on_disk(mod, dict(_OVERRIDE_FIELDS))


def test_standalone_text_encoder_subfolder_still_matches() -> None:
    """A standalone text_encoder download (config.json at root, no tokenizer files) should still match."""
    with TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        _write_config(root / "config.json")

        mod = MagicMock()
        mod.path = root

        config = Qwen3Encoder_Qwen3Encoder_Config.from_model_on_disk(mod, dict(_OVERRIDE_FIELDS))
        assert config.type.value == "qwen3_encoder"


class TestQwen3EncoderRejectsVisualTower:
    """Regression for the single-file Qwen3-VL dual-match bug.

    A nested-layout single-file Qwen3-VL 4B encoder (``model.layers.*`` + ``model.visual.*``) previously
    matched BOTH the text-only Qwen3Encoder checkpoint config and the Qwen3VLEncoder config, because the
    reject helper only looked for bare ``visual.blocks.*``. The tie-break is nondeterministic, so the
    encoder could register as Qwen3Encoder and vanish from Krea-2's Qwen3-VL dropdown - hard-blocking the
    single-file/GGUF Krea-2 install path. The reject helper now matches the nested ``model.visual.*``
    layout too, keeping the two configs mutually exclusive.
    """

    @pytest.mark.parametrize(
        "visual_key",
        [
            "model.visual.blocks.0.attn.qkv.weight",  # ComfyUI single-file nested layout
            "visual.blocks.0.attn.qkv.weight",  # already-split (transformers) layout
            "model.visual.patch_embed.proj.weight",
        ],
    )
    def test_matches_nested_and_split_visual_layouts(self, visual_key: str) -> None:
        assert _has_qwen_vl_visual_tower({visual_key: object()}) is True

    def test_ignores_text_only_decoder(self) -> None:
        assert _has_qwen_vl_visual_tower({"model.layers.0.self_attn.q_proj.weight": object()}) is False

    @patch("invokeai.backend.model_manager.configs.qwen3_encoder.raise_if_not_file")
    @patch("invokeai.backend.model_manager.configs.qwen3_encoder.raise_for_override_fields")
    def test_checkpoint_config_rejects_nested_qwen3_vl(self, _rfo, _rif) -> None:
        mod = MagicMock()
        mod.path = Path("/fake/qwen3vl_4b.safetensors")
        mod.load_state_dict.return_value = {
            "model.layers.0.self_attn.q_proj.weight": object(),
            "model.visual.blocks.0.attn.qkv.weight": object(),
        }
        with pytest.raises(NotAMatchError, match="visual tower"):
            Qwen3Encoder_Checkpoint_Config.from_model_on_disk(mod, dict(_OVERRIDE_FIELDS))


def test_nested_text_encoder_with_root_tokenizer_still_matches() -> None:
    """A model with text_encoder/config.json should match even if tokenizer files exist at root.

    The tokenizer-at-root heuristic only applies to the standalone (root-level config.json) case.
    """
    with TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        (root / "text_encoder").mkdir()
        _write_config(root / "text_encoder" / "config.json")
        (root / "tokenizer.json").write_text("{}")

        mod = MagicMock()
        mod.path = root

        config = Qwen3Encoder_Qwen3Encoder_Config.from_model_on_disk(mod, dict(_OVERRIDE_FIELDS))
        assert config.type.value == "qwen3_encoder"


def test_has_gemma2_keys_detects_post_norms() -> None:
    """Gemma-2/3 GGUFs are identified by their post-attention / post-feedforward norms."""
    assert _has_gemma2_keys({"token_embd.weight": 0, "blk.0.post_attention_norm.weight": 0}) is True
    assert _has_gemma2_keys({"blk.5.post_ffw_norm.weight": 0}) is True
    # A Qwen3-style state dict (attn q/k norms, no post-norms) is not mistaken for Gemma.
    assert _has_gemma2_keys({"token_embd.weight": 0, "blk.0.attn_q_norm.weight": 0}) is False


def test_gguf_config_rejects_gemma_state_dict() -> None:
    """A Gemma-2 GGUF satisfies the generic Qwen3 key heuristic but must be rejected by the Qwen3 GGUF
    config so it is not re-identified as a Qwen3 encoder (it should classify as Gemma2Encoder)."""
    mod = MagicMock()
    mod.load_state_dict.return_value = {
        "token_embd.weight": 0,
        "blk.0.attn_norm.weight": 0,
        "blk.0.post_attention_norm.weight": 0,
        "blk.0.post_ffw_norm.weight": 0,
    }
    with pytest.raises(NotAMatchError, match="Gemma-2"):
        Qwen3Encoder_GGUF_Config._validate_looks_like_qwen3_model(mod)


def _write_decoder_gguf(path: Path, *, architecture: str, hidden_size: int, llamacpp_names: bool = True) -> Path:
    """A real, token-sized decoder GGUF: the embedding at the real width, which is what the variant is read from."""
    import gguf
    import numpy as np

    embed, block = (
        ("token_embd.weight", "blk.0.") if llamacpp_names else ("model.embed_tokens.weight", "model.layers.0.")
    )
    writer = gguf.GGUFWriter(str(path), architecture)
    writer.add_tensor(embed, np.zeros((8, hidden_size), dtype=np.float32))
    for name in ("attn_q.weight", "attn_q_norm.weight") if llamacpp_names else ("self_attn.q_norm.weight",):
        writer.add_tensor(block + name, np.zeros((4,), dtype=np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return path


class TestGGUFArchitecture:
    """llama.cpp names tensors by role, so a Llama or Mistral GGUF of a Qwen3 width carries every key the Qwen3 GGUF
    config looks for; only the architecture metadata tells them apart. Without it a real 4096-wide Llama-architecture
    merge (`Dark-Oddity-12B-v1.0-Q8_0.gguf`) identifies as a Qwen3 8B encoder."""

    @pytest.mark.parametrize("architecture", ["llama", "qwen2", "qwen3moe", "qwen2vl"])
    def test_a_llamacpp_decoder_of_another_architecture_is_not_a_qwen3_encoder(
        self, tmp_path: Path, architecture: str
    ) -> None:
        path = _write_decoder_gguf(tmp_path / "decoder.gguf", architecture=architecture, hidden_size=4096)

        with pytest.raises(NotAMatchError, match=f"architecture is '{architecture}'"):
            Qwen3Encoder_GGUF_Config.from_model_on_disk(ModelOnDisk(path), dict(_OVERRIDE_FIELDS))

    def test_a_qwen3_gguf_is_still_a_qwen3_encoder(self, tmp_path: Path) -> None:
        path = _write_decoder_gguf(tmp_path / "Qwen3-8B-Q4_K_M.gguf", architecture="qwen3", hidden_size=4096)

        config = Qwen3Encoder_GGUF_Config.from_model_on_disk(ModelOnDisk(path), dict(_OVERRIDE_FIELDS))

        assert config.variant.value == "qwen3_8b"

    def test_a_gguf_keeping_the_transformers_names_is_matched_by_its_keys(self, tmp_path: Path) -> None:
        """The architecture rule covers llama.cpp's role names only. Transformers names say what they are (Qwen3's
        q/k norms among them), so such a file is judged by its keys whatever its converter wrote as the architecture."""
        path = _write_decoder_gguf(
            tmp_path / "qwen3-4b.gguf", architecture="qwen3-hf", hidden_size=2560, llamacpp_names=False
        )

        config = Qwen3Encoder_GGUF_Config.from_model_on_disk(ModelOnDisk(path), dict(_OVERRIDE_FIELDS))

        assert config.variant.value == "qwen3_4b"


class TestShardedQwen3EncoderFolder:
    """A sharded text_encoder folder must still identify as a Qwen3 encoder.

    The starter-model download
    `black-forest-labs/FLUX.2-klein-{4B,9B}::text_encoder+tokenizer` lands the encoder as several
    `model-0000N-of-0000M.safetensors` shards. The SDNQ rejection guard used to call
    `mod.load_state_dict()`, which raises ValueError ("Multiple weight files found") rather than a
    NotAMatchError when a folder holds more than one weight file. That aborted this config's probe,
    so the model was stored as `unknown`.
    """

    @staticmethod
    def _make_sharded_encoder(root: Path, *, sdnq: bool = False) -> Path:
        text_encoder = root / "text_encoder"
        text_encoder.mkdir(parents=True)
        _write_config(text_encoder / "config.json", hidden_size=4096, architecture="Qwen3ForCausalLM")

        shards: list[dict[str, torch.Tensor]] = [
            {"model.embed_tokens.weight": torch.zeros(8, 4096, dtype=torch.uint8 if sdnq else torch.float32)},
            {"model.layers.0.self_attn.q_proj.weight": torch.zeros(8, 8, dtype=torch.uint8 if sdnq else torch.float32)},
        ]
        if sdnq:
            shards[1]["model.layers.0.self_attn.q_proj.scale"] = torch.zeros(8, 1, dtype=torch.float32)

        for i, shard in enumerate(shards, start=1):
            save_file(shard, str(text_encoder / f"model-0000{i}-of-00002.safetensors"))

        # Tokenizer files live in their own subfolder for the `text_encoder+tokenizer` download layout.
        tokenizer = root / "tokenizer"
        tokenizer.mkdir()
        (tokenizer / "tokenizer_config.json").write_text("{}")
        return root

    def test_sharded_encoder_matches(self, tmp_path: Path) -> None:
        root = self._make_sharded_encoder(tmp_path / "klein-9b-encoder")
        config = Qwen3Encoder_Qwen3Encoder_Config.from_model_on_disk(ModelOnDisk(root), dict(_OVERRIDE_FIELDS))

        assert config.type.value == "qwen3_encoder"
        assert config.variant.value == "qwen3_8b"

    def test_sharded_sdnq_encoder_is_still_rejected(self, tmp_path: Path) -> None:
        """The shard-safe check must keep detecting SDNQ weight+scale pairs across shards."""
        root = self._make_sharded_encoder(tmp_path / "klein-9b-encoder-sdnq", sdnq=True)
        with pytest.raises(NotAMatchError, match="SDNQ"):
            Qwen3Encoder_Qwen3Encoder_Config.from_model_on_disk(ModelOnDisk(root), dict(_OVERRIDE_FIELDS))

    def test_folder_probe_never_loads_a_state_dict(self, tmp_path: Path) -> None:
        """Identifying a folder encoder must not go through `load_state_dict()` at all.

        A folder holding more than one weight file has no single state dict to load: the call raises
        ValueError, which is not a NotAMatchError, and the probe is abandoned. Everything this config
        needs is in `config.json` and the safetensors headers, so make the absence of that call a
        property of the test suite rather than of today's implementation.
        """
        root = self._make_sharded_encoder(tmp_path / "klein-9b-encoder-nosd")

        def _explode(*args: object, **kwargs: object) -> None:
            raise AssertionError("identification must not load the state dict of a folder model")

        with patch.object(ModelOnDisk, "load_state_dict", _explode):
            config = Qwen3Encoder_Qwen3Encoder_Config.from_model_on_disk(ModelOnDisk(root), dict(_OVERRIDE_FIELDS))

        assert config.variant.value == "qwen3_8b"


def _pack_the_embedding(root: Path) -> None:
    """An embedding whose stored width names no Qwen3 size, with no scale beside it to say that it is packed."""
    save_file(
        {"model.embed_tokens.weight": torch.zeros(8, 2048, dtype=torch.uint8)},
        str(root / "text_encoder" / "model-00001-of-00002.safetensors"),
    )


def test_a_plain_encoder_folder_with_a_stray_marker_nested_too_deep_is_identified(tmp_path: Path) -> None:
    """Its weights are not SDNQ's, so no loader reads the marker."""
    text_encoder = tmp_path / "encoder" / "text_encoder"
    text_encoder.mkdir(parents=True)
    (text_encoder / "config.json").write_text(json.dumps({"architectures": ["Qwen3ForCausalLM"], "hidden_size": 4096}))
    save_file({"model.embed_tokens.weight": torch.zeros(8, 4096)}, str(text_encoder / "model.safetensors"))
    (text_encoder / "quantization_config.json").write_text(JSON_NESTED_TOO_DEEP)

    config = ModelConfigFactory.from_model_on_disk(tmp_path / "encoder", allow_unknown=False).config

    assert isinstance(config, Qwen3Encoder_Qwen3Encoder_Config)
    assert config.variant is Qwen3VariantType.Qwen3_8B


class TestSdnqQwen3EncoderFolder:
    """`Qwen3Encoder_Qwen3Encoder_Config` and `Qwen3Encoder_SDNQ_Folder_Config` must partition folders.

    The two used to ask different questions about the same directory: the unquantized config looked
    for the SDNQ marker in `text_encoder/` as well and for SDNQ keys across every shard, while the
    SDNQ config looked only at the root and only at safetensors sitting directly in it. An SDNQ
    encoder in the nested `text_encoder/` layout was therefore rejected by *both* - the exact shape
    that lands a model in `unknown`.
    """

    @staticmethod
    def _make_sdnq_encoder(root: Path, *, marker_in: str | None = None, architecture: str | None = None) -> Path:
        text_encoder = root / "text_encoder"
        text_encoder.mkdir(parents=True)

        config: dict[str, object] = {"hidden_size": 4096}
        if architecture is not None:
            config["architectures"] = [architecture]
        (text_encoder / "config.json").write_text(json.dumps(config))

        # Without a declared architecture the config goes by the tensors: q_norm/k_norm, which only Qwen3 has, and
        # those the loader builds from. They are split across shards on purpose.
        save_file(
            {"model.embed_tokens.weight": torch.zeros(8, 4096, dtype=torch.uint8)},
            str(text_encoder / "model-00001-of-00002.safetensors"),
        )
        save_file(
            {
                "model.layers.0.self_attn.q_norm.weight": torch.zeros(128, dtype=torch.uint8),
                "model.layers.0.self_attn.q_norm.scale": torch.zeros(1, dtype=torch.float32),
                "model.layers.0.self_attn.q_proj.weight": torch.zeros(8, 8),
                "model.layers.0.self_attn.k_proj.weight": torch.zeros(8, 8),
                "model.layers.0.mlp.gate_proj.weight": torch.zeros(8, 8),
            },
            str(text_encoder / "model-00002-of-00002.safetensors"),
        )

        if marker_in is not None:
            (root / marker_in / "quantization_config.json").write_text(json.dumps({"quant_method": "sdnq"}))
        return root

    def test_nested_markerless_sdnq_encoder_is_claimed(self, tmp_path: Path) -> None:
        """Detected by key shape across the shards of `text_encoder/`, with no marker file at all."""
        root = self._make_sdnq_encoder(tmp_path / "sdnq-nested", architecture="Qwen3ForCausalLM")

        config = Qwen3Encoder_SDNQ_Folder_Config.from_model_on_disk(ModelOnDisk(root), dict(_OVERRIDE_FIELDS))

        assert config.format.value == "sdnq_quantized"
        assert config.variant.value == "qwen3_8b"
        # ...and the unquantized config declines the same folder, so exactly one of them matches.
        with pytest.raises(NotAMatchError, match="SDNQ"):
            Qwen3Encoder_Qwen3Encoder_Config.from_model_on_disk(ModelOnDisk(root), dict(_OVERRIDE_FIELDS))

    def test_marker_in_text_encoder_subfolder_is_honored(self, tmp_path: Path) -> None:
        root = self._make_sdnq_encoder(
            tmp_path / "sdnq-marker-nested", marker_in="text_encoder", architecture="Qwen3ForCausalLM"
        )

        config = Qwen3Encoder_SDNQ_Folder_Config.from_model_on_disk(ModelOnDisk(root), dict(_OVERRIDE_FIELDS))
        assert config.format.value == "sdnq_quantized"

    @pytest.mark.parametrize("marker", ["{not json", JSON_NESTED_TOO_DEEP], ids=["text", "nested-too-deep"])
    def test_unreadable_marker_falls_through_to_the_key_check(self, tmp_path: Path, marker: str) -> None:
        """A corrupt `quantization_config.json` used to abort this probe with a JSONDecodeError."""
        root = self._make_sdnq_encoder(tmp_path / "sdnq-bad-marker", architecture="Qwen3ForCausalLM")
        (root / "quantization_config.json").write_text(marker)

        config = Qwen3Encoder_SDNQ_Folder_Config.from_model_on_disk(ModelOnDisk(root), dict(_OVERRIDE_FIELDS))
        assert config.format.value == "sdnq_quantized"

    @pytest.mark.parametrize("content", ["{not json", JSON_NESTED_TOO_DEEP], ids=["text", "nested-too-deep"])
    def test_unreadable_encoder_config_leaves_the_size_to_the_weights(self, tmp_path: Path, content: str) -> None:
        """The tensor names decide that it is Qwen3 and the embedding's 4096 width that it is the 8B, which both
        consumers then go by: FLUX.2 Klein 9B takes it and Z-Image, which needs the 4B, does not."""
        root = self._make_sdnq_encoder(tmp_path / "sdnq-bad-config")
        (root / "text_encoder" / "config.json").write_text(content)

        config = ModelConfigFactory.from_model_on_disk(root, allow_unknown=False).config

        assert isinstance(config, Qwen3Encoder_SDNQ_Folder_Config)
        assert config.variant is Qwen3VariantType.Qwen3_8B
        context = MagicMock()
        context.models.get_config.return_value = config
        klein_9b = MagicMock(variant=Flux2VariantType.Klein9B)
        Flux2KleinModelLoaderInvocation._validate_qwen3_encoder_variant(MagicMock(), context, klein_9b, MagicMock())
        with pytest.raises(ValueError, match="Z-Image conditions on the Qwen3 4B encoder"):
            ZImageModelLoaderInvocation._validate_qwen3_encoder_variant(MagicMock(), context, MagicMock())

    @pytest.mark.parametrize(("width", "variant"), [(2560, "qwen3_4b"), (4096, "qwen3_8b")])
    def test_the_embedding_width_outranks_the_declared_size(self, tmp_path: Path, width: int, variant: str) -> None:
        """The loader builds the encoder with the width of the weights, whatever `config.json` says."""
        root = self._make_sdnq_encoder(tmp_path / "sdnq-width", architecture="Qwen3ForCausalLM")
        (root / "text_encoder" / "config.json").write_text(json.dumps({"hidden_size": 1024}))
        save_file(
            {"model.embed_tokens.weight": torch.zeros(8, width, dtype=torch.uint8)},
            str(root / "text_encoder" / "model-00001-of-00002.safetensors"),
        )

        config = Qwen3Encoder_SDNQ_Folder_Config.from_model_on_disk(ModelOnDisk(root), dict(_OVERRIDE_FIELDS))
        assert config.variant.value == variant

    def test_a_size_given_by_the_caller_outranks_the_weights(self, tmp_path: Path) -> None:
        root = self._make_sdnq_encoder(tmp_path / "sdnq-override", architecture="Qwen3ForCausalLM")

        config = Qwen3Encoder_SDNQ_Folder_Config.from_model_on_disk(
            ModelOnDisk(root), {**_OVERRIDE_FIELDS, "variant": Qwen3VariantType.Qwen3_4B}
        )
        assert config.variant is Qwen3VariantType.Qwen3_4B

    def test_an_embedding_header_without_a_width_leaves_the_size_to_the_config(self, tmp_path: Path) -> None:
        root = self._make_sdnq_encoder(tmp_path / "sdnq-flat-embedding", architecture="Qwen3ForCausalLM")
        save_file(
            {"model.embed_tokens.weight": torch.zeros(8, dtype=torch.uint8)},
            str(root / "text_encoder" / "model-00001-of-00002.safetensors"),
        )

        config = Qwen3Encoder_SDNQ_Folder_Config.from_model_on_disk(ModelOnDisk(root), dict(_OVERRIDE_FIELDS))
        assert config.variant is Qwen3VariantType.Qwen3_8B

    def test_an_unreadable_shard_is_passed_over_for_the_embedding(self, tmp_path: Path) -> None:
        root = self._make_sdnq_encoder(tmp_path / "sdnq-bad-shard", architecture="Qwen3ForCausalLM")
        (root / "text_encoder" / "config.json").write_text(json.dumps({"architectures": ["Qwen3ForCausalLM"]}))
        (root / "text_encoder" / "model-00000.safetensors").write_bytes(b"not safetensors")

        config = Qwen3Encoder_SDNQ_Folder_Config.from_model_on_disk(ModelOnDisk(root), dict(_OVERRIDE_FIELDS))
        assert config.variant is Qwen3VariantType.Qwen3_8B

    def test_a_config_without_a_size_does_not_hide_an_unreadable_one(self, tmp_path: Path) -> None:
        root = self._make_sdnq_encoder(tmp_path / "sdnq-two-configs")
        _pack_the_embedding(root)
        (root / "config.json").write_text(json.dumps({"architectures": ["Qwen3ForCausalLM"]}))
        (root / "text_encoder" / "config.json").write_text(JSON_NESTED_TOO_DEEP)

        with pytest.raises(InvalidMatchError, match="cannot be determined"):
            Qwen3Encoder_SDNQ_Folder_Config.from_model_on_disk(ModelOnDisk(root), dict(_OVERRIDE_FIELDS))

    def test_a_single_files_settings_are_read_from_its_folder(self, tmp_path: Path) -> None:
        # Unescaped, so the file holds UTF-8 bytes that the platform's default encoding would misread on Windows.
        settings = json.dumps({"name": "M\u00fcller"}, ensure_ascii=False)
        (tmp_path / "quantization_config.json").write_text(settings, encoding="utf-8")
        (tmp_path / "model.safetensors").write_bytes(b"")

        assert read_sdnq_quantization_config(tmp_path / "model.safetensors") == {"name": "M\u00fcller"}

    def test_an_embedding_of_no_known_width_leaves_the_size_to_the_config(self, tmp_path: Path) -> None:
        root = self._make_sdnq_encoder(tmp_path / "sdnq-packed", architecture="Qwen3ForCausalLM")
        _pack_the_embedding(root)

        config = Qwen3Encoder_SDNQ_Folder_Config.from_model_on_disk(ModelOnDisk(root), dict(_OVERRIDE_FIELDS))
        assert config.variant.value == "qwen3_8b"

    @pytest.mark.parametrize("content", ["{not json", JSON_NESTED_TOO_DEEP], ids=["text", "nested-too-deep"])
    def test_an_encoder_of_undeterminable_size_is_refused(self, tmp_path: Path, content: str) -> None:
        root = self._make_sdnq_encoder(tmp_path / "sdnq-no-size")
        _pack_the_embedding(root)
        (root / "text_encoder" / "config.json").write_text(content)

        result = ModelConfigFactory.from_model_on_disk(root)

        assert result.config is None
        assert "size of this Qwen3 encoder cannot be determined" in str(result.invalid_matches[0])
        assert "config.json" in str(result.invalid_matches[0])

    def test_a_qwen3_5_folder_is_not_claimed_on_its_tensor_names(self, tmp_path: Path) -> None:
        """Qwen3.5 has Qwen3's q_norm/k_norm too, and here no config says which of the two it is."""
        root = self._make_sdnq_encoder(tmp_path / "sdnq-qwen35")
        (root / "text_encoder" / "config.json").write_text(JSON_NESTED_TOO_DEEP)
        save_file(
            {"model.layers.1.linear_attn.in_proj.weight": torch.zeros(8, 8)},
            str(root / "text_encoder" / "model-00003.safetensors"),
        )

        with pytest.raises(NotAMatchError, match="Qwen3.5"):
            Qwen3Encoder_SDNQ_Folder_Config.from_model_on_disk(ModelOnDisk(root), dict(_OVERRIDE_FIELDS))

    @pytest.mark.parametrize("marker", ["{not json", JSON_NESTED_TOO_DEEP, "[]"], ids=["text", "too-deep", "array"])
    def test_a_folder_whose_weights_cannot_be_unpacked_is_refused(self, tmp_path: Path, marker: str) -> None:
        """The marker beside the weights holds the settings the loader unpacks them with."""
        root = self._make_sdnq_encoder(tmp_path / "sdnq-bad-settings", architecture="Qwen3ForCausalLM")
        (root / "text_encoder" / "quantization_config.json").write_text(marker)
        weights_dir = Qwen3Encoder_SDNQ_Folder_Config.resolve_text_encoder_dir(root)

        with pytest.raises(ValueError, match="quantization_config.json"):
            sdnq_sd_loader(weights_dir, compute_dtype=torch.float32)
        if marker == "[]":
            return  # Detection does not survive a non-object marker yet, so identification stops before this check.
        result = ModelConfigFactory.from_model_on_disk(root)
        assert result.config is None
        assert "quantization_config.json" in str(result.invalid_matches[0])

    def test_sharded_folder_without_declared_architecture_is_claimed(self, tmp_path: Path) -> None:
        """The Qwen3-only q_norm/k_norm fallback must read shard headers, not a single state dict.

        With no `architectures` in config.json the config falls back to tensor names. Reading them
        via `load_state_dict()` yielded nothing for a sharded folder, so this shape was rejected.
        """
        root = self._make_sdnq_encoder(tmp_path / "sdnq-no-arch")

        config = Qwen3Encoder_SDNQ_Folder_Config.from_model_on_disk(ModelOnDisk(root), dict(_OVERRIDE_FIELDS))
        assert config.format.value == "sdnq_quantized"


def _tiny_causal_lm_state_dict(config_class: type, model_class: type, **settings: object) -> dict[str, torch.Tensor]:
    """A whole causal LM with a few tokens, one layer of it and 8B-wide unless `settings` say otherwise, under the
    tensor names a saved model has on disk and without the head the SDNQ Qwen3 loader does not want."""
    config = config_class(
        **{
            "vocab_size": 8,
            "hidden_size": 4096,
            "intermediate_size": 16,
            "num_hidden_layers": 1,
            "num_attention_heads": 1,
            "num_key_value_heads": 1,
            "head_dim": 128,
        }
        | settings
    )
    with TemporaryDirectory() as saved:
        model_class(config).save_pretrained(saved)
        state_dict = load_file(Path(saved) / "model.safetensors")
        # Copied out of the file, which is mapped and could not be removed otherwise.
        state_dict = {name: value.to(torch.float16) for name, value in state_dict.items() if name != "lm_head.weight"}
    return state_dict


def _packed_embedding(groups: int) -> dict[str, torch.Tensor]:
    """An 8 x 4096 embedding in SDNQ's uint4: two values to the byte, one scale and zero point per group of a row."""
    return {
        "model.embed_tokens.weight": torch.zeros(8, 2048, dtype=torch.uint8),
        "model.embed_tokens.scale": torch.ones(8, groups),
        "model.embed_tokens.zero_point": torch.zeros(8, groups),
    }


def _write_packed_encoder(folder: Path, *, groups: int) -> None:
    """The packed embedding's weight and the rest, its scale among it, in two shards."""
    folder.mkdir(parents=True, exist_ok=True)
    state_dict = _tiny_causal_lm_state_dict(Qwen3Config, Qwen3ForCausalLM) | _packed_embedding(groups)
    weight = {"model.embed_tokens.weight": state_dict.pop("model.embed_tokens.weight")}
    save_file(weight, str(folder / "model-00001-of-00002.safetensors"))
    save_file(state_dict, str(folder / "model-00002-of-00002.safetensors"))


def _write_array_form(file: Path, *names: str) -> None:
    """Rewrite the descriptors of `names` as `[dtype, shape, data_offsets]`, the other form safetensors reads."""
    content = file.read_bytes()
    (length,) = struct.unpack("<Q", content[:8])
    header = json.loads(content[8 : 8 + length])
    for name in names:
        header[name] = [header[name][key] for key in ("dtype", "shape", "data_offsets")]
    encoded = json.dumps(header).encode()
    file.write_bytes(struct.pack("<Q", len(encoded)) + encoded + content[8 + length :])


def _loaded_width(config: Qwen3Encoder_SDNQ_Folder_Config) -> int:
    loader = object.__new__(Qwen3EncoderSDNQLoader)
    loader._ram_cache = MagicMock()
    return loader._load_from_sdnq(config).config.hidden_size


def _assert_only_klein_9b_takes(config: Qwen3Encoder_SDNQ_Folder_Config) -> None:
    context = MagicMock()
    context.models.get_config.return_value = config
    klein_9b = MagicMock(variant=Flux2VariantType.Klein9B)
    Flux2KleinModelLoaderInvocation._validate_qwen3_encoder_variant(MagicMock(), context, klein_9b, MagicMock())
    with pytest.raises(ValueError, match="Z-Image conditions on the Qwen3 4B encoder"):
        ZImageModelLoaderInvocation._validate_qwen3_encoder_variant(MagicMock(), context, MagicMock())


_ARCHITECTURE_ONLY = json.dumps({"architectures": ["Qwen3ForCausalLM"]})
_UNPACKED_SHAPE_RECORDED = {"quant_method": "sdnq", "shapes": {"model.embed_tokens.weight": [8, 4096]}}
# For a row in one group, whose size is none the loader takes for packed on the shapes alone.
_PACKED_BY_THE_SETTINGS = {"quant_method": "sdnq", "weights_dtype": "uint4"}
_PACKED_BY_THE_TENSORS_OWN_DTYPE = {
    "quant_method": "sdnq",
    "modules_dtype_dict": {"uint4": ["model.embed_tokens.weight"]},
}


_PACKED_WEIGHT = ("model-00001-of-00002.safetensors", "model.embed_tokens.weight")
_PACKED_SCALE = ("model-00002-of-00002.safetensors", "model.embed_tokens.scale")
# A size only the headers can contradict: the root config names 4B, and the one beside the weights cannot be read.
_BESIDE_ANOTHER_SIZE = (JSON_NESTED_TOO_DEEP, {"hidden_size": 2560}, {"quant_method": "sdnq"}, 32)


@pytest.mark.parametrize(
    ("encoder_config", "root_config", "settings", "groups", "array_form"),
    [
        (_ARCHITECTURE_ONLY, None, None, 32, ()),
        (
            json.dumps({"architectures": ["Qwen3ForCausalLM"], "hidden_size": 2560}),
            None,
            {"quant_method": "sdnq"},
            32,
            (),
        ),
        (_ARCHITECTURE_ONLY, None, _UNPACKED_SHAPE_RECORDED, 32, ()),
        (*_BESIDE_ANOTHER_SIZE, ()),
        (_ARCHITECTURE_ONLY, None, _PACKED_BY_THE_SETTINGS, 1, ()),
        (_ARCHITECTURE_ONLY, None, _PACKED_BY_THE_TENSORS_OWN_DTYPE, 1, ()),
        (*_BESIDE_ANOTHER_SIZE, (_PACKED_SCALE,)),
        (*_BESIDE_ANOTHER_SIZE, (_PACKED_WEIGHT,)),
        (*_BESIDE_ANOTHER_SIZE, (_PACKED_WEIGHT, _PACKED_SCALE)),
    ],
    ids=[
        "no-size",
        "another-size",
        "unpacked-shape-recorded",
        "nested-too-deep-beside-another-size",
        "packed-by-the-settings",
        "packed-by-the-tensors-own-dtype",
        "array-form-scale",
        "array-form-weight",
        "array-form-both",
    ],
)
def test_a_packed_embedding_is_identified_by_the_width_the_loader_builds(
    tmp_path: Path,
    encoder_config: str,
    root_config: dict[str, object] | None,
    settings: dict[str, object] | None,
    groups: int,
    array_form: tuple[tuple[str, str], ...],
) -> None:
    root = tmp_path / "encoder"
    _write_packed_encoder(root / "text_encoder", groups=groups)
    for shard, name in array_form:
        _write_array_form(root / "text_encoder" / shard, name)
    (root / "text_encoder" / "config.json").write_text(encoder_config)
    if root_config is not None:
        (root / "config.json").write_text(json.dumps(root_config))
    if settings is not None:
        (root / "text_encoder" / "quantization_config.json").write_text(json.dumps(settings))

    config = ModelConfigFactory.from_model_on_disk(root, allow_unknown=False).config

    assert isinstance(config, Qwen3Encoder_SDNQ_Folder_Config)
    assert config.variant is Qwen3VariantType.Qwen3_8B
    assert _loaded_width(config) == 4096
    _assert_only_klein_9b_takes(config)


@pytest.mark.parametrize("encoder_config", ["readable", "nested-too-deep"])
@pytest.mark.parametrize(
    ("config_class", "model_class", "settings", "is_encoder"),
    [
        (Qwen3Config, Qwen3ForCausalLM, {}, True),
        (
            Qwen3MoeConfig,
            Qwen3MoeForCausalLM,
            {"num_experts": 2, "num_experts_per_tok": 1, "moe_intermediate_size": 16},
            False,
        ),
    ],
    ids=["dense", "mixture-of-experts"],
)
def test_only_dense_qwen3_weights_are_an_sdnq_encoder(
    tmp_path: Path,
    config_class: type,
    model_class: type,
    settings: dict[str, object],
    is_encoder: bool,
    encoder_config: str,
) -> None:
    """The loader builds the dense model, and the expert layers have none of its feed-forward weights."""
    text_encoder = tmp_path / "encoder" / "text_encoder"
    text_encoder.mkdir(parents=True)
    declared = json.dumps({"architectures": [model_class.__name__], "hidden_size": 4096})
    (text_encoder / "config.json").write_text(declared if encoder_config == "readable" else JSON_NESTED_TOO_DEEP)
    state_dict = _tiny_causal_lm_state_dict(config_class, model_class, **settings)
    state_dict["model.embed_tokens.weight"] = torch.zeros(8, 4096, dtype=torch.int8)
    state_dict["model.embed_tokens.scale"] = torch.ones(1)
    save_file(state_dict, str(text_encoder / "model.safetensors"))

    config = ModelConfigFactory.from_model_on_disk(tmp_path / "encoder", allow_unknown=False).config

    if is_encoder:
        assert isinstance(config, Qwen3Encoder_SDNQ_Folder_Config)
        assert config.variant is Qwen3VariantType.Qwen3_8B
    else:
        assert config is None


def test_expert_layers_in_array_form_are_still_seen(tmp_path: Path) -> None:
    text_encoder = tmp_path / "encoder" / "text_encoder"
    text_encoder.mkdir(parents=True)
    (text_encoder / "config.json").write_text(JSON_NESTED_TOO_DEEP)
    state_dict = _tiny_causal_lm_state_dict(
        Qwen3MoeConfig, Qwen3MoeForCausalLM, num_experts=2, num_experts_per_tok=1, moe_intermediate_size=16
    )
    state_dict["model.embed_tokens.weight"] = torch.zeros(8, 4096, dtype=torch.int8)
    state_dict["model.embed_tokens.scale"] = torch.ones(1)
    experts = {name: state_dict.pop(name) for name in list(state_dict) if ".mlp.experts." in name}
    save_file(state_dict, str(text_encoder / "model-00001-of-00002.safetensors"))
    save_file(experts, str(text_encoder / "model-00002-of-00002.safetensors"))
    _write_array_form(text_encoder / "model-00002-of-00002.safetensors", *experts)

    result = ModelConfigFactory.from_model_on_disk(tmp_path / "encoder", allow_unknown=False)

    assert result.config is None
    assert any("mixture-of-experts" in str(reason) for reason in result.details.values())


_WIDE_HEADS = {"hidden_size": 2560, "head_dim": 256}
# Gemma 3 with its vision tower, as the 4B and larger ones ship: the language model's names carry a prefix.
_MULTIMODAL_GEMMA3 = {
    "text_config": {
        "vocab_size": 8,
        "intermediate_size": 16,
        "num_hidden_layers": 1,
        "num_attention_heads": 1,
        "num_key_value_heads": 1,
        **_WIDE_HEADS,
    },
    "vision_config": {
        "hidden_size": 8,
        "intermediate_size": 8,
        "num_hidden_layers": 1,
        "num_attention_heads": 1,
        "image_size": 14,
        "patch_size": 14,
    },
    "mm_tokens_per_image": 1,
}


@pytest.mark.parametrize("encoder_config", ["readable", "nested-too-deep", "missing"])
@pytest.mark.parametrize(
    ("config_class", "model_class", "settings", "embedding"),
    [
        (Qwen3Config, Qwen3ForCausalLM, {"hidden_size": 2560}, "model.embed_tokens"),
        (Gemma3TextConfig, Gemma3ForCausalLM, _WIDE_HEADS, "model.embed_tokens"),
        (Gemma3Config, Gemma3ForConditionalGeneration, _MULTIMODAL_GEMMA3, "language_model.model.embed_tokens"),
    ],
    ids=["qwen3", "gemma3", "gemma3-multimodal"],
)
def test_weights_with_another_head_width_are_not_an_sdnq_qwen3_encoder(
    tmp_path: Path,
    config_class: type,
    model_class: type,
    settings: dict[str, object],
    embedding: str,
    encoder_config: str,
) -> None:
    """Gemma 3 has q_norm/k_norm too, over heads twice as wide as the ones the loader builds."""
    text_encoder = tmp_path / "encoder" / "text_encoder"
    text_encoder.mkdir(parents=True)
    declared = json.dumps({"architectures": [model_class.__name__], "hidden_size": 2560})
    if encoder_config != "missing":
        (text_encoder / "config.json").write_text(declared if encoder_config == "readable" else JSON_NESTED_TOO_DEEP)
    if encoder_config == "nested-too-deep":
        # Names the size where the weights under another prefix do not.
        (tmp_path / "encoder" / "config.json").write_text(json.dumps({"hidden_size": 2560}))
    state_dict = _tiny_causal_lm_state_dict(config_class, model_class, **settings)
    assert f"{embedding}.weight" in state_dict
    state_dict[f"{embedding}.weight"] = torch.zeros(8, 2560, dtype=torch.int8)
    state_dict[f"{embedding}.scale"] = torch.ones(1)
    save_file(state_dict, str(text_encoder / "model.safetensors"))

    config = ModelConfigFactory.from_model_on_disk(tmp_path / "encoder", allow_unknown=False).config

    if model_class is Qwen3ForCausalLM:
        assert isinstance(config, Qwen3Encoder_SDNQ_Folder_Config)
        assert config.variant is Qwen3VariantType.Qwen3_4B
        assert _loaded_width(config) == 2560
    else:
        assert config is None


@pytest.mark.parametrize("case", ["wide-norm-in-a-later-layer", "wide-norm-in-array-form", "packed-norm"])
def test_the_qk_norms_are_judged_as_the_loader_shapes_them(tmp_path: Path, case: str) -> None:
    text_encoder = tmp_path / "encoder" / "text_encoder"
    text_encoder.mkdir(parents=True)
    (text_encoder / "config.json").write_text(JSON_NESTED_TOO_DEEP)
    state_dict = _tiny_causal_lm_state_dict(Qwen3Config, Qwen3ForCausalLM, num_hidden_layers=2)
    state_dict["model.embed_tokens.weight"] = torch.zeros(8, 4096, dtype=torch.int8)
    state_dict["model.embed_tokens.scale"] = torch.ones(1)
    if case == "packed-norm":
        # Stored as 64 bytes; the settings record the 128 values the loader unpacks them to.
        state_dict["model.layers.1.self_attn.q_norm.weight"] = torch.zeros(64, dtype=torch.uint8)
        state_dict["model.layers.1.self_attn.q_norm.scale"] = torch.ones(1)
        settings = {"quant_method": "sdnq", "shapes": {"model.layers.1.self_attn.q_norm.weight": [128]}}
        (text_encoder / "quantization_config.json").write_text(json.dumps(settings))
    else:
        state_dict["model.layers.1.self_attn.k_norm.weight"] = torch.ones(256)
    norm = "model.layers.1.self_attn.k_norm.weight"
    # In a shard of its own, so that the embedding's shard reads the same whatever form the norm's is in.
    save_file({norm: state_dict.pop(norm)}, str(text_encoder / "model-00002-of-00002.safetensors"))
    if case == "wide-norm-in-array-form":
        _write_array_form(text_encoder / "model-00002-of-00002.safetensors", norm)
    save_file(state_dict, str(text_encoder / "model-00001-of-00002.safetensors"))

    config = ModelConfigFactory.from_model_on_disk(tmp_path / "encoder", allow_unknown=False).config

    if case == "packed-norm":
        assert isinstance(config, Qwen3Encoder_SDNQ_Folder_Config)
        assert _loaded_width(config) == 4096
    else:
        assert config is None


def test_a_shard_cut_short_still_shows_its_shapes(tmp_path: Path) -> None:
    """Shapes come from the header alone, also where the payload no longer matches it."""
    root = tmp_path / "encoder"
    _write_packed_encoder(root / "text_encoder", groups=32)
    shard = root / "text_encoder" / "model-00001-of-00002.safetensors"
    shard.write_bytes(shard.read_bytes()[:-1])
    (root / "text_encoder" / "config.json").write_text(JSON_NESTED_TOO_DEEP)
    (root / "config.json").write_text(json.dumps({"hidden_size": 2560}))
    (root / "text_encoder" / "quantization_config.json").write_text(json.dumps({"quant_method": "sdnq"}))

    config = ModelConfigFactory.from_model_on_disk(root, allow_unknown=False).config

    assert isinstance(config, Qwen3Encoder_SDNQ_Folder_Config)
    assert config.variant is Qwen3VariantType.Qwen3_8B


_LAYER0 = "model.layers.0."
_QK_NORMS = (f"{_LAYER0}self_attn.q_norm.weight", f"{_LAYER0}self_attn.k_norm.weight")
_BUILT_FROM = {
    "no-embedding": "model.embed_tokens.weight",
    "no-q-proj": f"{_LAYER0}self_attn.q_proj.weight",
    "no-k-proj": f"{_LAYER0}self_attn.k_proj.weight",
    "no-gate-proj": f"{_LAYER0}mlp.gate_proj.weight",
}


def _write_encoder_of_shape(text_encoder: Path, shape: str) -> None:
    """A dense 8B encoder, or one changed as `shape` says."""
    state_dict = _tiny_causal_lm_state_dict(Qwen3Config, Qwen3ForCausalLM)
    state_dict["model.embed_tokens.weight"] = torch.zeros(8, 4096, dtype=torch.int8)
    state_dict["model.embed_tokens.scale"] = torch.ones(1)
    if shape == "packed":
        state_dict |= _packed_embedding(32)
    elif shape == "extra-norm-the-loader-ignores":
        state_dict["draft.model.layers.0.self_attn.q_norm.weight"] = torch.ones(256)
    elif shape == "extra-norm-of-no-layer":
        state_dict["model.layers.00.self_attn.q_norm.weight"] = torch.ones(256)
    elif shape == "flat-embedding":
        state_dict["model.embed_tokens.weight"] = torch.zeros(8, dtype=torch.int8)
    elif shape in _BUILT_FROM:
        del state_dict[_BUILT_FROM[shape]]
    elif shape == "prefixed-names":
        state_dict = {f"language_model.{name}": value for name, value in state_dict.items()}
    elif shape == "unprefixed-layers":
        state_dict = {name.replace("model.layers.", "layers."): value for name, value in state_dict.items()}
    elif shape == "norm-biases-only":
        for name in _QK_NORMS:
            state_dict[name.replace("weight", "bias")] = state_dict.pop(name)
    elif shape == "norms-outside-the-loaded-folder":
        norms = {name: state_dict.pop(name) for name in _QK_NORMS}
        save_file(norms, str(text_encoder.parent / "model.safetensors"))
    save_file(state_dict, str(text_encoder / "model.safetensors"))


@pytest.mark.parametrize("encoder_config", ["nested-too-deep", "truncated", "missing"])
@pytest.mark.parametrize(
    "shape",
    [
        "dense",
        "packed",
        "extra-norm-the-loader-ignores",
        "extra-norm-of-no-layer",
        *_BUILT_FROM,
        "flat-embedding",
        "prefixed-names",
        "unprefixed-layers",
        "norm-biases-only",
        "norms-outside-the-loaded-folder",
    ],
)
def test_tensor_names_speak_for_a_folder_only_where_the_loader_can_build_from_it(
    tmp_path: Path, shape: str, encoder_config: str
) -> None:
    root = tmp_path / "encoder"
    text_encoder = root / "text_encoder"
    text_encoder.mkdir(parents=True)
    if encoder_config != "missing":
        content = JSON_NESTED_TOO_DEEP if encoder_config == "nested-too-deep" else "{not json"
        (text_encoder / "config.json").write_text(content)
        # Names the size where the weights do not, so that no refusal is for want of one.
        (root / "config.json").write_text(json.dumps({"hidden_size": 4096}))
    (text_encoder / "quantization_config.json").write_text(json.dumps({"quant_method": "sdnq"}))
    _write_encoder_of_shape(text_encoder, shape)

    result = ModelConfigFactory.from_model_on_disk(root, allow_unknown=False)

    if shape in ("dense", "packed", "extra-norm-the-loader-ignores", "extra-norm-of-no-layer"):
        assert isinstance(result.config, Qwen3Encoder_SDNQ_Folder_Config)
        assert _loaded_width(result.config) == 4096
    else:
        assert result.config is None
        assert any("SDNQ Qwen3 encoder loader" in str(reason) for reason in result.details.values())
        with pytest.raises((ValueError, RuntimeError)):
            _loaded_width(Qwen3Encoder_SDNQ_Folder_Config.model_construct(path=str(root)))


def test_a_cut_short_folder_without_a_config_is_not_claimed_on_its_headers(tmp_path: Path) -> None:
    """Only a file whose payload matches its header speaks for the folder by its tensor names."""
    text_encoder = tmp_path / "encoder" / "text_encoder"
    text_encoder.mkdir(parents=True)
    (text_encoder / "quantization_config.json").write_text(json.dumps({"quant_method": "sdnq"}))
    _write_encoder_of_shape(text_encoder, "dense")
    shard = text_encoder / "model.safetensors"
    shard.write_bytes(shard.read_bytes()[:-1])

    result = ModelConfigFactory.from_model_on_disk(tmp_path / "encoder", allow_unknown=False)

    assert result.config is None


@pytest.mark.parametrize("missing", _BUILT_FROM.values(), ids=list(_BUILT_FROM))
def test_unreadable_settings_are_named_before_a_missing_weight(tmp_path: Path, missing: str) -> None:
    text_encoder = tmp_path / "encoder" / "text_encoder"
    text_encoder.mkdir(parents=True)
    (tmp_path / "encoder" / "config.json").write_text(json.dumps({"hidden_size": 4096}))
    (text_encoder / "quantization_config.json").write_text("{not json")
    state_dict = _tiny_causal_lm_state_dict(Qwen3Config, Qwen3ForCausalLM)
    state_dict["model.embed_tokens.scale"] = torch.ones(1)
    # A second quantized weight: without a readable marker a weight/scale pair is what says SDNQ.
    state_dict["model.layers.0.self_attn.o_proj.scale"] = torch.ones(1)
    del state_dict[missing]
    save_file(state_dict, str(text_encoder / "model.safetensors"))

    result = ModelConfigFactory.from_model_on_disk(tmp_path / "encoder", allow_unknown=False)

    assert result.config is None
    assert "quantization_config.json" in str(result.invalid_matches[0])


class TestSdnqEncoderIdentificationMatchesTheLoader:
    """Identification must not accept a folder `Qwen3EncoderSDNQLoader` cannot open.

    Claiming the nested `text_encoder/` layout without teaching the loader about it would turn
    "unknown at install" into "installed, then ValueError at generation time" - the worse of the two,
    and the very failure `Main_SDNQ_Diffusers_ZImage_Config._validate_has_sdnq_transformer` exists to
    prevent. `sdnq_sd_loader` globs one directory and reads the `quantization_config.json` beside it,
    so the loader has to resolve the layout the same way the config did.
    """

    @staticmethod
    def _make_nested_bundle(root: Path, *, group_size: int = 64) -> Path:
        text_encoder = root / "text_encoder"
        text_encoder.mkdir(parents=True)
        (text_encoder / "config.json").write_text(
            json.dumps({"architectures": ["Qwen3ForCausalLM"], "hidden_size": 2560})
        )
        (text_encoder / "quantization_config.json").write_text(
            json.dumps({"quant_method": "sdnq", "group_size": group_size})
        )
        save_file(
            {
                "model.embed_tokens.weight": torch.randint(-128, 127, (64, 64), dtype=torch.int8),
                "model.embed_tokens.scale": torch.tensor([0.01], dtype=torch.float32),
            },
            str(text_encoder / "model-00001-of-00002.safetensors"),
        )
        save_file(
            {
                "model.layers.0.self_attn.q_norm.weight": torch.randint(-128, 127, (64, 64), dtype=torch.int8),
                "model.layers.0.self_attn.q_norm.scale": torch.tensor([0.02], dtype=torch.float32),
            },
            str(text_encoder / "model-00002-of-00002.safetensors"),
        )
        (root / "tokenizer").mkdir()
        (root / "tokenizer" / "tokenizer_config.json").write_text("{}")
        return root

    def test_the_loader_can_open_what_identification_accepted(self, tmp_path: Path) -> None:
        root = self._make_nested_bundle(tmp_path / "sdnq-nested-loadable")

        config = Qwen3Encoder_SDNQ_Folder_Config.from_model_on_disk(ModelOnDisk(root), dict(_OVERRIDE_FIELDS))
        assert config.format.value == "sdnq_quantized"

        # The bug: handing the loader the registered path finds no weights at all.
        with pytest.raises(ValueError, match="No safetensors files found"):
            sdnq_sd_loader(root, compute_dtype=torch.float32)

        # The fix: the same resolution identification used points at the shards *and* at the marker
        # next to them, so a real group_size is honoured instead of silently defaulting.
        resolved = Qwen3Encoder_SDNQ_Folder_Config.resolve_text_encoder_dir(root)
        assert resolved == root / "text_encoder"
        assert _parse_quantization_config(resolved / "quantization_config.json").get("group_size") == 64

        sd = sdnq_sd_loader(resolved, compute_dtype=torch.float32)
        assert "model.embed_tokens.weight" in sd
        assert "model.layers.0.self_attn.q_norm.weight" in sd

    def test_standalone_layout_still_resolves_to_the_root(self, tmp_path: Path) -> None:
        root = tmp_path / "sdnq-standalone"
        root.mkdir()
        assert Qwen3Encoder_SDNQ_Folder_Config.resolve_text_encoder_dir(root) == root


class TestSdnqPipelineBundleIsNotAQwen3Encoder:
    """A full SDNQ pipeline bundle must not also match `Qwen3Encoder_SDNQ_Folder_Config`.

    Its transformer and VAE are SDNQ-quantized too, so a recursive key scan answers "yes" at the
    bundle root. While `Main_SDNQ_Diffusers_*` matches, the factory's type sort hides that; when it
    declines - an interrupted download, a corrupt `model_index.json` - the whole bundle registers as
    a Qwen3 encoder at a path the SDNQ encoder loader cannot open.
    """

    @staticmethod
    def _make_bundle(root: Path, *, model_index: str | None = None, transformer_shards: bool = True) -> Path:
        transformer = root / "transformer"
        transformer.mkdir(parents=True)
        (transformer / "config.json").write_text(json.dumps({"_class_name": "ZImageTransformer2DModel"}))
        (transformer / "quantization_config.json").write_text(json.dumps({"quant_method": "sdnq"}))
        if transformer_shards:
            save_file(
                {
                    "transformer_blocks.0.attn.to_q.weight": torch.randint(-128, 127, (64, 64), dtype=torch.int8),
                    "transformer_blocks.0.attn.to_q.scale": torch.tensor([0.01], dtype=torch.float32),
                },
                str(transformer / "diffusion_pytorch_model.safetensors"),
            )
        if model_index is not None:
            (root / "model_index.json").write_text(model_index)
        return root

    def test_complete_bundle_is_rejected(self, tmp_path: Path) -> None:
        root = self._make_bundle(tmp_path / "bundle", model_index=json.dumps({"_class_name": "ZImagePipeline"}))
        with pytest.raises(NotAMatchError, match="full diffusers pipeline"):
            Qwen3Encoder_SDNQ_Folder_Config.from_model_on_disk(ModelOnDisk(root), dict(_OVERRIDE_FIELDS))

    def test_interrupted_download_is_rejected(self, tmp_path: Path) -> None:
        """Transformer marker and config present, shards not downloaded yet: still not an encoder."""
        root = self._make_bundle(tmp_path / "bundle-partial", transformer_shards=False)
        with pytest.raises(NotAMatchError, match="full diffusers pipeline"):
            Qwen3Encoder_SDNQ_Folder_Config.from_model_on_disk(ModelOnDisk(root), dict(_OVERRIDE_FIELDS))

    def test_corrupt_model_index_is_rejected(self, tmp_path: Path) -> None:
        root = self._make_bundle(tmp_path / "bundle-corrupt", model_index="{not json")
        with pytest.raises(NotAMatchError, match="full diffusers pipeline"):
            Qwen3Encoder_SDNQ_Folder_Config.from_model_on_disk(ModelOnDisk(root), dict(_OVERRIDE_FIELDS))

    def test_sdnq_keys_outside_the_encoder_dirs_do_not_count(self, tmp_path: Path) -> None:
        """The scan is scoped to the directories the loaders read, not an rglob over the tree.

        No `transformer/` and no `model_index.json` here, so the pipeline guard does not fire - only
        the scope keeps a folder whose sole SDNQ weights live in `vae/` from reading as an encoder.
        """
        root = tmp_path / "vae-only"
        vae = root / "vae"
        vae.mkdir(parents=True)
        save_file(
            {
                "decoder.conv_in.weight": torch.randint(-128, 127, (64, 64), dtype=torch.int8),
                "decoder.conv_in.scale": torch.tensor([0.01], dtype=torch.float32),
            },
            str(vae / "diffusion_pytorch_model.safetensors"),
        )
        with pytest.raises(NotAMatchError, match="does not look like an SDNQ-quantized Qwen3 encoder"):
            Qwen3Encoder_SDNQ_Folder_Config.from_model_on_disk(ModelOnDisk(root), dict(_OVERRIDE_FIELDS))
