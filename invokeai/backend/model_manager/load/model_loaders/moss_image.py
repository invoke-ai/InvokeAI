"""Loaders for OpenMOSS MOSS-Image: diffusers pipelines and single-file transformers.

The pipeline's `model_index.json` names `pipeline_moss_image` -- the repository's remote code -- for its transformer
and scheduler, so `GenericDiffusersLoader` cannot resolve them. The transformer class is vendored under
`invokeai.backend.moss_image`, and each submodel is dispatched here explicitly:

- `transformer`  -> vendored `MOSSImageTransformer` (bf16)
- `text_encoder` -> `Qwen35Encoder` (Qwen3.5-9B, language model only; the vision tower stays on disk)
- `tokenizer`    -> the folder's own Qwen2 tokenizer
- `vae`          -> diffusers `AutoencoderKLFlux2` (FLUX.2 encoder, small decoder)

The scheduler is never loaded: `moss_image_denoise` builds the schedule itself.

A single-file transformer is bf16, ComfyUI's `int8_tensorwise` convrot export, unsloth's torchao fp8 export, or a GGUF. Comfy-Org's export and
leejet's GGUFs fuse each block's `q`, `k` and `v` into `proj.qkv`; `split_fused_qkv` unfuses them before anything else
reads the state dict. A few Linears stay dense (`MOSS_IMAGE_FP8_SKIP_PATTERNS`), whichever quantization
the file uses, because the vendored forward reads their weight dtype.

Both transformer paths build the model under `init_empty_weights` and assign the checkpoint's tensors, reserving RAM
once first. A diffusers `from_pretrained` would load the same weights, but outside the cache's reservation, and it
installs the RoPE frequencies at the weights' bf16 for the first forward to repair.
"""

import json
import re
from collections.abc import Collection
from pathlib import Path
from typing import Any, Mapping, Optional

import accelerate
import torch

from invokeai.backend.model_manager.checkpoint_prefix import CheckpointPrefix
from invokeai.backend.model_manager.configs.factory import AnyModelConfig
from invokeai.backend.model_manager.configs.main import (
    Main_Checkpoint_MossImage_Config,
    Main_Diffusers_MossImage_Config,
    Main_GGUF_MossImage_Config,
)
from invokeai.backend.model_manager.load.load_default import ModelLoader, _model_declared_skip_patterns
from invokeai.backend.model_manager.load.model_loader_registry import ModelLoaderRegistry
from invokeai.backend.model_manager.load.model_loaders.qwen3_5_encoder import load_qwen3_5_text_encoder
from invokeai.backend.model_manager.load.model_util import TokenizerSizing
from invokeai.backend.model_manager.model_on_disk import read_shard_index_weight_map
from invokeai.backend.model_manager.taxonomy import AnyModel, BaseModelType, ModelFormat, ModelType, SubModelType
from invokeai.backend.moss_image.checkpoint_layout import drop_comfy_attention_config, split_fused_qkv
from invokeai.backend.moss_image.engrams import (
    engram_table_bytes,
    engram_table_key,
    load_artist_engram_table,
)
from invokeai.backend.moss_image.pipeline_moss_image import MOSSImageTransformer
from invokeai.backend.quantization.compute_report import packed_storage_line
from invokeai.backend.quantization.fp8_scaled import (
    COMFY_QUANT_SUFFIX,
    FP8_WEIGHT_DTYPES,
    TORCHAO_QDATA_SUFFIX,
    is_scale_metadata_key,
    load_safetensors_checkpoint,
    parse_quantization_metadata,
    strip_layer_path_prefix,
    translate_torchao_fp8_layers,
)
from invokeai.backend.quantization.gguf.loaders import gguf_sd_loader, unpack_ggml_at_load
from invokeai.backend.quantization.int8_convrot import int8_precision_hints
from invokeai.backend.quantization.single_file_checkpoint import SingleFileCheckpoint
from invokeai.backend.util.devices import TorchDevice
from invokeai.backend.util.state_dict_loading import reject_incomplete_load

# OpenMOSS-Team/MOSS-Image-Base 85975793: 316.77 MiB cold tokenizer peak over baseline,
# including 19.07 MiB of files. Reserve parser overhead separately from file bytes.
_MOSS_TOKENIZER_RUNTIME_OVERHEAD_BYTES = 330 * 2**20

MOSS_IMAGE_FP8_SKIP_PATTERNS: tuple[str, ...] = (
    "video_embedder",
    "time_embedding.0",
    "shared_block_modulation",
    "video_head_modulation",
    "final_linear_video",
    "text_embedder.proj",
    ".proj.q",
)
"""The Linears that stay in the compute dtype under FP8 Storage, int8 convrot and GGUF alike.

The vendored forward reads each of these layers' `weight.dtype` *outside* the layer and casts the activation to it
before the call. With an fp8 weight the activation becomes fp8 before the cast hook can widen the weight back, and the
matmul fails ("mat1 and mat2 must have the same dtype"); an int8 buffer or a packed GGML weight reports an integer
dtype and would turn the activations into integers. A block reads `proj.q`'s dtype for the input of all of its
projections, so `q` stays wide and `k`, `v`, `o` and the FFN are quantized. Norms are not Linears, and
`_FP8_DEFAULT_SKIP_PATTERNS` covers them anyway.

Plain substrings, not anchored regexes: FP8 Storage matches them with `re.search` on module names, and every
quantized path (`can_stay_quantized`, `_can_stay_int8`, `unpack_ggml_at_load`) tests `pattern in key` on tensor keys.
Each hits exactly its own module under both: `time_embedding.0` leaves `time_embedding.2`, `text_embedder.proj`
leaves `text_embedder.blocks.N.proj`, and `.proj.q` leaves `proj.k`, `proj.v` and `proj.o`."""

_LAYER_INDEX = re.compile(r"^layers\.(\d+)\.")


def moss_image_transformer_config(sd: dict[str, Any]) -> dict[str, Any]:
    """The `MOSSImageTransformer` constructor arguments a prefix-stripped single-file checkpoint describes.

    Read from the tensors, not assumed: a finetune at another depth or width would otherwise build the released
    geometry and fail on a shape, or -- with a deeper checkpoint -- would never be noticed by a load that drops keys.
    `rope_base` is the one hyperparameter no tensor records; the released value is the class default.
    """
    try:
        dim, latent_channels = sd["video_embedder.weight"].shape
        _, text_dim = sd["text_embedder.proj.weight"].shape
        _, freq_dim = sd["time_embedding.0.weight"].shape
        _, ffn_dim = sd["layers.0.proj.ffn_down.weight"].shape
        (head_dim,) = sd["layers.0.q_norm.weight"].shape
    except KeyError as e:
        raise ValueError(f"MOSS-Image checkpoint lacks {e.args[0]}, which its geometry is read from.") from e
    indices = {int(match.group(1)) for key in sd if (match := _LAYER_INDEX.match(key))}
    num_layers = max(indices) + 1
    if len(indices) != num_layers:
        missing = sorted(set(range(num_layers)) - indices)
        raise ValueError(f"MOSS-Image checkpoint has gaps in its blocks: {missing[:10]} missing of 0-{num_layers - 1}.")
    return {
        "dim": int(dim),
        "ffn_dim": int(ffn_dim),
        "num_heads": int(dim) // int(head_dim),
        "num_layers": num_layers,
        "text_dim": int(text_dim),
        "freq_dim": int(freq_dim),
        "latent_channels": int(latent_channels),
    }


def moss_image_component_shards(directory: Path) -> Mapping[Path, list[str] | None]:
    """The safetensors files a pipeline component's weights come from, with the keys each one holds.

    With a `*.safetensors.index.json`, its `weight_map` decides: only the shards it names are read, and each key only
    from the shard it names, so a stale shard left beside them by an interrupted re-download cannot overwrite or add
    tensors. Without an index the component must be one file, all of whose keys are read (None).
    """
    indexes = sorted(directory.glob("*.safetensors.index.json"))
    if len(indexes) > 1:
        raise ValueError(f"{directory} holds {len(indexes)} safetensors indexes; expected one.")
    if not indexes:
        files = sorted(directory.glob("*.safetensors"))
        if len(files) != 1:
            raise ValueError(
                f"{directory} has no safetensors index, so its weights must be one file, but it holds {len(files)}."
            )
        return {files[0]: None}

    keys_by_shard: dict[Path, list[str]] = {}
    for key, name in read_shard_index_weight_map(indexes[0]).items():
        keys_by_shard.setdefault(directory / name, []).append(key)
    missing = sorted(path.relative_to(directory).as_posix() for path in keys_by_shard if not path.is_file())
    if missing:
        raise ValueError(f"{directory} is missing shard(s) its index names: {', '.join(missing)}.")
    return keys_by_shard


def _read_transformer_shards(
    shards: Mapping[Path, list[str] | None],
    skip_key: str | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, Any], set[int]]:
    """Read only the selected tensors, and never `skip_key`. A shard's header may also name layers stored in other
    shards."""
    sd: dict[str, torch.Tensor] = {}
    hints: dict[str, dict[str, bool]] = {}
    mapped_storage_ids: set[int] = set()
    for path, keys in shards.items():
        metadata: dict[str, str] = {}
        sd.update(
            load_safetensors_checkpoint(
                path,
                select=lambda names, selected=keys: {
                    key: key for key in (names if selected is None else selected) if key != skip_key
                },
                mapped_storage_ids=mapped_storage_ids,
                metadata_out=metadata,
            )
        )
        hints.update(int8_precision_hints(parse_quantization_metadata(metadata)))
    return sd, strip_layer_path_prefix(hints), mapped_storage_ids


def _reject_other_quantization_beside_torchao(sd: Mapping[str, Any], what: str) -> None:
    """Refuse a torchao fp8 file that also carries any scale or `.comfy_quant` key, or a plain fp8 `.weight`.

    torchao's own `._weight_scale` is not one of them. The loader applies one quantization per file, as the installer
    enforces. Some of these files would load wrongly: a stray `X.weight_scale` beside a torchao pair is overwritten by
    the translation, and int8 markers leave the translated scales behind. A ComfyUI scaled-fp8 layer would load
    correctly, and is refused only to keep to one quantization. Runs before anything is reserved, for a record that
    predates the installer's refusal.
    """
    if not any(isinstance(key, str) and key.endswith(TORCHAO_QDATA_SUFFIX) for key in sd):
        return
    other = sorted(
        key
        for key, tensor in sd.items()
        if is_scale_metadata_key(key)
        or (key.endswith(".weight") and getattr(tensor, "dtype", None) in FP8_WEIGHT_DTYPES)
    )
    if other:
        raise ValueError(
            f"{what} mixes torchao fp8 layers with other quantization keys ({len(other)}, e.g. {other[:3]}), and only "
            "one quantization per file loads. Use another build of this model."
        )


class _MossImageTransformerLoading(ModelLoader):
    """The transformer load both MOSS-Image formats share, once each has a state dict and a geometry."""

    _bfloat16_safe = True

    def _load_transformer(
        self,
        config: AnyModelConfig,
        sd: dict[str, torch.Tensor],
        geometry: dict[str, Any],
        what: str,
        *,
        int8_hints: Mapping[str, Any],
        torchao_fp8: bool = False,
        source_tensors_mapped: bool | Collection[int] = False,
    ) -> AnyModel:
        """Build the transformer from `sd`. `torchao_fp8` says `translate_torchao_fp8_layers` renamed layers to
        `.weight` + `.weight_scale`; that is the only source of fp8 scales accepted, any other is refused."""
        drop_comfy_attention_config(sd)
        checkpoint = SingleFileCheckpoint.recover(
            sd,
            what="MOSS-Image",
            header_layers={path: hint for path, hint in int8_hints.items() if f"{path}{COMFY_QUANT_SUFFIX}" in sd},
            int8_in_header=False,
            int8=True,
            accept_int4=False,
            nvfp4=False,
            scaled_fp8=torchao_fp8,
            reserve=self._ram_cache.memory_manager.admit_construction,
        )
        dtype = self._decision(config, SubModelType.Transformer).dtype

        with accelerate.init_empty_weights():
            model = MOSSImageTransformer(**geometry)
        model._skip_layerwise_casting_patterns = list(MOSS_IMAGE_FP8_SKIP_PATTERNS)
        # The RoPE frequencies are a derived float32 constant the model recomputes on load. The key is kept only for
        # checkpoint compatibility, so an export that leaves it out is still complete.
        sd.setdefault("rope.bands", model.rope.bands)

        def load(state_dict: dict[str, Any]) -> None:
            model.load_state_dict(state_dict, strict=True, assign=True)
            reject_incomplete_load(model, what=what)

        installed = checkpoint.install(
            model,
            dtype,
            keep_fp8=torchao_fp8 and self._keep_fp8_weights(config, SubModelType.Transformer),
            reserve=self._ram_cache.memory_manager.admit_construction,
            source_tensors_mapped=source_tensors_mapped,
            load=load,
            logger=self._logger,
            # `.proj.q` among them: its scaled layers are folded with their scale applied.
            skip_patterns=_model_declared_skip_patterns(model),
        )
        if installed.int8_marked:
            self._logger.info(
                packed_storage_line(
                    what,
                    "int8",
                    kept=len(installed.int8_layers),
                    marked=installed.int8_marked,
                    dtype=dtype,
                    details=("int8_tensorwise checkpoint",),
                    decoded_reason="protected module paths",
                )
            )
        if installed.fp8_layers:
            self._logger.info(
                f"{what}: kept {installed.fp8_attached} layer(s) in fp8 (torchao fp8 checkpoint, kept for "
                f"{self._fp8_kept_reason()})"
            )
            # The remainder stays dense on purpose: the build ships those layers in bf16, and re-encoding them as
            # unscaled fp8 zeroes most of `time_embedding.2` and changed the image in a 4090 A/B. FP8 Storage on an
            # fp8 file keeps the file's fp8 layers packed, nothing more (as Qwen-Image-2.1 and FLUX.3 do).
            #
            # Memory: the file is read with pread (an fp8 file always is), so every tensor here owns its storage and
            # nothing pins the file. The folded `.proj.q` codes (~396 MB) leave `sd` once folded and are freed.
            return model.eval()
        return self._apply_fp8_layerwise_casting(model.eval(), config, SubModelType.Transformer)


@ModelLoaderRegistry.register(base=BaseModelType.MossImage, type=ModelType.Main, format=ModelFormat.Diffusers)
class MossImageDiffusersModel(_MossImageTransformerLoading):
    """Loads MOSS-Image submodels from a diffusers pipeline folder (MOSS-Image Base or SFT)."""

    _fp8_checkpoint_submodels = frozenset({SubModelType.TextEncoder})

    def _select_model_dtype(
        self, config: AnyModelConfig, submodel_type: Optional[SubModelType], device: torch.device
    ) -> torch.dtype:
        if submodel_type is SubModelType.VAE:
            return TorchDevice.dtype_avoiding_float16(self._torch_dtype, device)
        return super()._select_model_dtype(config, submodel_type, device)

    def _tokenizer_sizing(
        self, config: AnyModelConfig, model_path: Path, submodel_type: Optional[SubModelType]
    ) -> TokenizerSizing | None:
        if submodel_type is SubModelType.Tokenizer:
            return TokenizerSizing(model_path / "tokenizer", _MOSS_TOKENIZER_RUNTIME_OVERHEAD_BYTES)
        return super()._tokenizer_sizing(config, model_path, submodel_type)

    def _load_model(self, config: AnyModelConfig, submodel_type: Optional[SubModelType] = None) -> AnyModel:
        if not isinstance(config, Main_Diffusers_MossImage_Config):
            raise ValueError(f"Expected Main_Diffusers_MossImage_Config, got {type(config).__name__}.")
        model_path = Path(config.path)

        match submodel_type:
            case SubModelType.Transformer:
                transformer_dir = model_path / "transformer"
                with open(transformer_dir / "config.json", "r", encoding="utf-8") as f:
                    declared = json.load(f)
                geometry = {key: value for key, value in declared.items() if not key.startswith("_")}
                sd, hints, mapped_storage_ids = _read_transformer_shards(moss_image_component_shards(transformer_dir))
                return self._load_transformer(
                    config,
                    sd,
                    geometry,
                    f"MOSS-Image transformer in {model_path.name}",
                    int8_hints=hints,
                    source_tensors_mapped=mapped_storage_ids,
                )
            case SubModelType.TextEncoder:
                return self._load_text_encoder(config, model_path / "text_encoder")
            case SubModelType.Tokenizer:
                from transformers import AutoTokenizer

                return AutoTokenizer.from_pretrained(model_path / "tokenizer", local_files_only=True)
            case SubModelType.VAE:
                from diffusers import AutoencoderKLFlux2

                # The FLUX.2 VAE loaders' dtype: never float16, in which the FLUX autoencoders break.
                return AutoencoderKLFlux2.from_pretrained(
                    model_path / "vae", torch_dtype=self._decision(config, submodel_type).dtype, local_files_only=True
                )

        raise ValueError(
            f"MOSS-Image pipelines provide the transformer, text_encoder, tokenizer and vae submodels, not "
            f"{submodel_type.value if submodel_type else 'None'}."
        )

    def _load_text_encoder(self, config: Main_Diffusers_MossImage_Config, text_encoder_dir: Path) -> AnyModel:
        from invokeai.backend.qwen3_5.qwen3_5_encoder import qwen3_5_text_config_from_config_json

        with open(text_encoder_dir / "config.json", "r", encoding="utf-8") as f:
            text_config = qwen3_5_text_config_from_config_json(json.load(f))
        # Only the shards the index names. The loader reads every language-model key of the files it is given, so a
        # stale shard among them could replace tensors.
        shards = list(moss_image_component_shards(text_encoder_dir))
        # No FP8 Storage cast follows: text encoders never take it (`_FP8_EXCLUDED_SUBMODEL_TYPES`). `keep_fp8` only
        # keeps a raw-fp8 checkpoint packed for the fp8 matmul.
        keep_fp8, model_dtype = self._storage_format(config, SubModelType.TextEncoder)
        return load_qwen3_5_text_encoder(
            self,
            shards,
            text_config,
            # MOSS-Image reads the last hidden state, after the final norm.
            final_norm=True,
            keep_fp8=keep_fp8,
            what=f"MOSS-Image text encoder in {Path(config.path).name}",
            model_dtype=model_dtype,
        )


@ModelLoaderRegistry.register(base=BaseModelType.MossImage, type=ModelType.Main, format=ModelFormat.Checkpoint)
class MossImageCheckpointModel(_MossImageTransformerLoading):
    """Loads a MOSS-Image transformer from a single safetensors file, such as the ComfyUI export.

    The file holds the transformer under the diffusers checkpoint's keys, and a MOSS-TARD build also its artist engram
    table (`moss_engrams.weight`), which the `engrams` submodel returns on its own. Its text encoder and VAE are
    separate models, chosen on the loader node.
    """

    _default_submodel_type = SubModelType.Transformer
    _safetensors_readers = {SubModelType.Transformer: "auto"}
    _fp8_checkpoint_submodels = frozenset({SubModelType.Transformer})

    def get_size_fs(
        self, config: AnyModelConfig, model_path: Path, submodel_type: Optional[SubModelType] = None
    ) -> int:
        if submodel_type is SubModelType.Engrams:
            # Only the table is read; sizing the whole file would make room for a 10 GB transformer.
            return engram_table_bytes(model_path)
        return super().get_size_fs(config, model_path, submodel_type)

    def _load_model(self, config: AnyModelConfig, submodel_type: Optional[SubModelType] = None) -> AnyModel:
        if not isinstance(config, Main_Checkpoint_MossImage_Config):
            raise ValueError(f"Expected Main_Checkpoint_MossImage_Config, got {type(config).__name__}.")
        if submodel_type is SubModelType.Engrams:
            if not config.has_artist_engrams:
                raise ValueError(
                    f"The MOSS-Image checkpoint {config.name} carries no artist engram table (a MOSS-TARD build does)."
                )
            return load_artist_engram_table(Path(config.path))
        if submodel_type is not None and submodel_type is not SubModelType.Transformer:
            raise ValueError(
                f"A single-file MOSS-Image checkpoint holds only the transformer, not {submodel_type.value}. "
                "Select a standalone Qwen3.5 9B encoder and FLUX.2 VAE on the MOSS-Image model loader."
            )
        model_path = Path(config.path)
        # A MOSS-TARD build's engram table is no transformer weight: it is not read, and the strict load never sees it.
        # The key the file names, as identification and the `engrams` submodel find it.
        sd, hints, mapped_storage_ids = _read_transformer_shards(
            {model_path: None}, skip_key=engram_table_key(model_path)
        )
        sd = CheckpointPrefix.detect(sd).strip(sd)
        # unsloth's torchao fp8 build, renamed to the scaled-fp8 form. Before the split and the geometry read, which
        # look for `.weight`.
        _reject_other_quantization_beside_torchao(sd, f"MOSS-Image checkpoint {model_path.name}")
        torchao_fp8 = translate_torchao_fp8_layers(sd) > 0
        sd = split_fused_qkv(sd, layer_hints=hints)
        return self._load_transformer(
            config,
            sd,
            moss_image_transformer_config(sd),
            f"MOSS-Image checkpoint {model_path.name}",
            int8_hints=hints,
            torchao_fp8=torchao_fp8,
            source_tensors_mapped=bool(mapped_storage_ids),
        )


@ModelLoaderRegistry.register(base=BaseModelType.MossImage, type=ModelType.Main, format=ModelFormat.GGUFQuantized)
class MossImageGGUFModel(ModelLoader):
    """Loads a MOSS-Image transformer from a GGUF file, in unsloth's split or leejet's fused-qkv layout.

    The Linear weights stay packed and dequantize per forward; what the vendored forward reads outside a matmul
    (`MOSS_IMAGE_FP8_SKIP_PATTERNS`, the norms) and what is not actually quantized is unpacked at load (see
    `unpack_ggml_at_load`). Its text encoder and VAE are separate models, chosen on the loader node.

    No `fp8_storage` declaration: FP8 Storage is refused for every quantized format by rule.
    """

    def _load_model(self, config: AnyModelConfig, submodel_type: Optional[SubModelType] = None) -> AnyModel:
        if not isinstance(config, Main_GGUF_MossImage_Config):
            raise ValueError(f"Expected Main_GGUF_MossImage_Config, got {type(config).__name__}.")
        if submodel_type is not None and submodel_type is not SubModelType.Transformer:
            raise ValueError(
                f"A single-file MOSS-Image GGUF holds only the transformer, not {submodel_type.value}. "
                "Select a standalone Qwen3.5 9B encoder and FLUX.2 VAE on the MOSS-Image model loader."
            )
        model_path = Path(config.path)
        what = f"MOSS-Image GGUF {model_path.name}"
        compute_dtype = TorchDevice.choose_bfloat16_safe_dtype(TorchDevice.choose_torch_device())

        sd = gguf_sd_loader(model_path, compute_dtype=compute_dtype)
        # As identification does: ComfyUI-style exports may carry a `model.diffusion_model.` prefix.
        sd = CheckpointPrefix.detect(sd).strip(sd)
        sd = split_fused_qkv(sd)
        with accelerate.init_empty_weights():
            model = MOSSImageTransformer(**moss_image_transformer_config(sd))
        model._skip_layerwise_casting_patterns = list(MOSS_IMAGE_FP8_SKIP_PATTERNS)
        # The released GGUFs hold it; a re-export that leaves it out is still complete.
        sd.setdefault("rope.bands", model.rope.bands)

        unpacked = unpack_ggml_at_load(
            sd, model, _model_declared_skip_patterns(model), self._ram_cache.memory_manager.admit_construction
        )
        model.load_state_dict(sd, strict=True, assign=True)
        sd.clear()
        reject_incomplete_load(model, what=what)
        self._logger.info(
            f"{what}: {unpacked} unquantized or non-Linear tensor(s) dequantized at load, the remaining Linear "
            "weights kept packed"
        )
        return model.eval()


@ModelLoaderRegistry.register(
    base=BaseModelType.MossImage, type=ModelType.TextualInversion, format=ModelFormat.EmbeddingFile
)
class MossImageEngramTableLoader(ModelLoader):
    """Loads a standalone MOSS-TARD artist engram table; the table stays in RAM."""

    def _load_model(self, config: AnyModelConfig, submodel_type: Optional[SubModelType] = None) -> AnyModel:
        if submodel_type is not None:
            raise ValueError("An engram table has no submodels.")
        return load_artist_engram_table(Path(config.path))
