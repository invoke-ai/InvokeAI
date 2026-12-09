"""Loaders for Qwen-Image-2.1 main models: diffusers pipelines, single-file and GGUF transformers."""

import json
import math
from pathlib import Path
from typing import Any, Optional

import accelerate
import torch
from transformers import AutoTokenizer

from invokeai.backend.model_manager.checkpoint_prefix import CheckpointPrefix
from invokeai.backend.model_manager.configs.base import Checkpoint_Config_Base, Diffusers_Config_Base
from invokeai.backend.model_manager.configs.factory import AnyModelConfig
from invokeai.backend.model_manager.configs.main import (
    Main_Checkpoint_QwenImage21_Config,
    Main_GGUF_QwenImage21_Config,
)
from invokeai.backend.model_manager.load.load_default import ModelLoader, _model_declared_skip_patterns
from invokeai.backend.model_manager.load.model_loader_registry import ModelLoaderRegistry
from invokeai.backend.model_manager.load.model_loaders.generic_diffusers import GenericDiffusersLoader
from invokeai.backend.model_manager.load.model_util import (
    QWEN3VL_PROCESSOR_PARSE_OVERLAP_COPIES,
    calc_tokenizer_host_bytes_needed_by_fs,
    calc_tokenizer_size_by_fs,
    resolve_local_tokenizer_file_overrides,
)
from invokeai.backend.model_manager.taxonomy import AnyModel, BaseModelType, ModelFormat, ModelType, SubModelType
from invokeai.backend.model_manager.util.qwen3_vl import drop_qwen3vl_visual_tower
from invokeai.backend.quantization.fp8_scaled import (
    load_safetensors_checkpoint,
    parse_quantization_metadata,
    read_safetensors_metadata,
    safetensors_backend,
    strip_layer_path_prefix,
    translate_torchao_fp8_layers,
)
from invokeai.backend.quantization.gguf.loaders import gguf_sd_loader, unpack_ggml_at_load
from invokeai.backend.quantization.nvfp4 import find_nvfp4_layers
from invokeai.backend.quantization.single_file_checkpoint import KeyConversion, SingleFileCheckpoint
from invokeai.backend.qwen_image_2_1.checkpoint_layout import (
    count_transformer_blocks,
    split_fused_gate_up,
    split_fused_layer_names,
)
from invokeai.backend.util.devices import TorchDevice
from invokeai.backend.util.state_dict_loading import load_state_dict_ignoring_extras, reject_incomplete_load


def _build_transformer(sd: dict[str, Any]) -> torch.nn.Module:
    """An empty transformer as deep as the checkpoint; every other hyperparameter is the released model's."""
    from diffusers import QwenImage21Transformer2DModel

    with accelerate.init_empty_weights():
        return QwenImage21Transformer2DModel(num_layers=count_transformer_blocks(sd))


@ModelLoaderRegistry.register(base=BaseModelType.QwenImage21, type=ModelType.Main, format=ModelFormat.Diffusers)
class QwenImage21DiffusersModel(GenericDiffusersLoader):
    """Loads the submodels of a Qwen-Image-2.1 diffusers pipeline.

    The tokenizer lives in `processor/` (the pipeline declares a `Qwen3VLProcessor`); the processor itself, which
    also cuts reference images into patches, loads only for an edit. The text encoder loads as `Qwen3VLModel`
    rather than the declared `Qwen3VLForConditionalGeneration`: the LM head is ~1.2 GiB the encoder never runs,
    and `Qwen3VLModel` is what the standalone Qwen3-VL loaders return, so the text encoder node sees one class.

    `TextEncoder` drops the vision tower, as the standalone loaders do: text prompts never reach it.
    `VisionEncoder` is that tower alone (~1.1 GiB), read from the same folder for edits, which attach it to the
    cached encoder while they encode. The language model's weights are cached once for both.
    """

    _bfloat16_safe = True

    def _select_model_dtype(
        self, config: AnyModelConfig, submodel_type: Optional[SubModelType], device: torch.device
    ) -> torch.dtype:
        if submodel_type is SubModelType.VAE:
            return TorchDevice.dtype_avoiding_float16(self._torch_dtype, device)
        return super()._select_model_dtype(config, submodel_type, device)

    def get_size_fs(
        self, config: AnyModelConfig, model_path: Path, submodel_type: Optional[SubModelType] = None
    ) -> int:
        if submodel_type in (SubModelType.Tokenizer, SubModelType.Processor):
            return calc_tokenizer_size_by_fs(
                model_path,
                SubModelType.Processor.value,
                include_processor_config=submodel_type is SubModelType.Processor,
                include_model_config=True,
                allow_tokenizer_file_override=True,
                allow_vocab_file_override=True,
            )
        if submodel_type is SubModelType.VisionEncoder:
            # A few hundred tensors of the encoder's folder, not the folder: reserving its ~17 GB for the tower
            # would evict models for nothing. Sized at the dtype they load in, whatever the file stores.
            element_size = self._decision(config, submodel_type).dtype.itemsize
            return sum(
                math.prod(shape) * element_size
                for _shard, _key, shape in _vision_tower_tensors(model_path / SubModelType.TextEncoder.value)
            )
        return super().get_size_fs(config, model_path, submodel_type)

    def _get_host_bytes_needed(
        self, config: AnyModelConfig, model_path: Path, submodel_type: Optional[SubModelType] = None
    ) -> int | None:
        if submodel_type in (SubModelType.Tokenizer, SubModelType.Processor):
            host_bytes_needed = calc_tokenizer_host_bytes_needed_by_fs(
                model_path,
                SubModelType.Processor.value,
                include_chat_template_json=submodel_type is SubModelType.Processor,
                chat_template_json_parse_overlap_copies=(
                    QWEN3VL_PROCESSOR_PARSE_OVERLAP_COPIES if submodel_type is SubModelType.Processor else 0
                ),
                include_processor_config=submodel_type is SubModelType.Processor,
                include_model_config=True,
                processor_config_parse_overlap_copies=QWEN3VL_PROCESSOR_PARSE_OVERLAP_COPIES,
                allow_inline_vocabulary=True,
                allow_external_vocabulary_symlinks=True,
                require_inspectable_files=True,
                allow_tokenizer_file_override=True,
                allow_vocab_file_override=True,
            )
            return host_bytes_needed
        return super()._get_host_bytes_needed(config, model_path, submodel_type)

    def _load_model(self, config: AnyModelConfig, submodel_type: Optional[SubModelType] = None) -> AnyModel:
        if isinstance(config, Checkpoint_Config_Base):
            raise NotImplementedError(
                "CheckpointConfigBase is not implemented for the Qwen-Image-2.1 diffusers loader."
            )
        if submodel_type is None:
            raise Exception("A submodel type must be provided when loading main pipelines.")

        model_path = Path(config.path)
        tokenizer_file_override = (
            resolve_local_tokenizer_file_overrides(model_path / SubModelType.Processor.value)
            if submodel_type in (SubModelType.Tokenizer, SubModelType.Processor)
            else {}
        )
        if submodel_type is SubModelType.Tokenizer:
            return AutoTokenizer.from_pretrained(
                model_path / SubModelType.Processor.value, local_files_only=True, **tokenizer_file_override
            )
        if submodel_type is SubModelType.Processor:
            from transformers import AutoProcessor

            return AutoProcessor.from_pretrained(
                model_path / SubModelType.Processor.value, local_files_only=True, **tokenizer_file_override
            )

        dtype = self._decision(config, submodel_type).dtype

        if submodel_type is SubModelType.VisionEncoder:
            tower = _load_vision_tower(model_path / SubModelType.TextEncoder.value, dtype)
            return self._apply_fp8_layerwise_casting(tower, config, submodel_type)

        repo_variant = config.repo_variant if isinstance(config, Diffusers_Config_Base) else None
        variant = repo_variant.value if repo_variant else None
        if submodel_type is SubModelType.TextEncoder:
            from transformers import Qwen3VLModel

            load_class: Any = Qwen3VLModel
        else:
            load_class = self.get_hf_load_class(model_path, submodel_type)

        result = self._load_pretrained_variant(
            load_class, model_path / submodel_type.value, variant, torch_dtype=dtype, local_files_only=True
        )

        if submodel_type is SubModelType.TextEncoder:
            # Text prompts never reach the vision tower; edits load it as `VisionEncoder` and attach it while they
            # encode.
            drop_qwen3vl_visual_tower(result)

        return self._apply_fp8_layerwise_casting(result, config, submodel_type)


# The tower's tensors in an encoder folder: `model.visual.*` as `Qwen3VLForConditionalGeneration` saves them (the
# released pipeline), `visual.*` as `Qwen3VLModel` does.
_VISION_TOWER_PREFIXES = ("model.visual.", "visual.")


def _vision_tower_tensors(folder: Path) -> list[tuple[Path, str, list[int]]]:
    """(shard, key, shape) of every vision-tower tensor in the folder, read from the headers.

    The shard index names the shards that hold them; without an index, every safetensors file in the folder.
    """
    from safetensors import safe_open

    index = folder / "model.safetensors.index.json"
    if index.exists():
        weight_map: dict[str, str] = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
        shards = sorted({folder / shard for key, shard in weight_map.items() if key.startswith(_VISION_TOWER_PREFIXES)})
    else:
        shards = sorted(folder.glob("*.safetensors"))
    tensors = []
    for shard in shards:
        with safe_open(shard, framework="pt", device="cpu") as f:
            for key in f.keys():
                if key.startswith(_VISION_TOWER_PREFIXES):
                    tensors.append((shard, key, f.get_slice(key).get_shape()))
    if not tensors:
        raise ValueError(f"{folder} holds no Qwen3-VL vision tower ({' or '.join(_VISION_TOWER_PREFIXES)} tensors).")
    return tensors


def _load_vision_tower(folder: Path, dtype: torch.dtype) -> torch.nn.Module:
    """The encoder's vision tower alone, as `Qwen3VLModel.visual` would hold it, without reading the language model."""
    from transformers import AutoConfig
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel

    vision_config = AutoConfig.from_pretrained(folder, local_files_only=True).vision_config
    with accelerate.init_empty_weights():
        tower = Qwen3VLVisionModel._from_config(vision_config, torch_dtype=dtype)

    keys_by_shard: dict[Path, dict[str, str]] = {}
    for shard, key, _shape in _vision_tower_tensors(folder):
        prefix = next(p for p in _VISION_TOWER_PREFIXES if key.startswith(p))
        keys_by_shard.setdefault(shard, {})[key] = key[len(prefix) :]
    state_dict: dict[str, torch.Tensor] = {}
    for shard, names in keys_by_shard.items():
        # Owned storage whatever the shard holds: a bf16 tower's cast to bf16 returns the tensor itself, and a view of a
        # text-encoder shard keeps all of it mapped for as long as the tower is cached.
        tensors = load_safetensors_checkpoint(
            shard, select=lambda keys, wanted=names: {k: k for k in keys if k in wanted}, owned=True
        )
        # Popped as it is cast, so a shard's raw tensors and their casts do not coexist.
        for key in list(tensors):
            state_dict[names[key]] = tensors.pop(key).to(dtype)
        del tensors
    load_state_dict_ignoring_extras(tower, state_dict, source=f"Qwen3-VL vision tower in {folder}", assign=True)
    reject_incomplete_load(tower, what="Qwen3-VL vision tower")
    return tower.eval()


@ModelLoaderRegistry.register(base=BaseModelType.QwenImage21, type=ModelType.Main, format=ModelFormat.Checkpoint)
class QwenImage21CheckpointModel(ModelLoader):
    """Loads a Qwen-Image-2.1 transformer from a single safetensors file.

    Plain bf16/fp16 files, ComfyUI 'scaled fp8' (fp8 weights + `weight_scale`), unsloth's torchao fp8 (renamed to it)
    and ComfyUI `int8_tensorwise` (+convrot) files, with or without ComfyUI's prefix. The fused `img_mlp.gate_up` is
    split before any quantization side channel is read, so every quantized layer names a diffusers Linear.
    """

    _fp8_checkpoint_submodels = frozenset({SubModelType.Transformer})

    def _load_model(self, config: AnyModelConfig, submodel_type: Optional[SubModelType] = None) -> AnyModel:
        if not isinstance(config, Main_Checkpoint_QwenImage21_Config):
            raise TypeError(f"Expected Main_Checkpoint_QwenImage21_Config, got {type(config).__name__}.")
        if submodel_type is not SubModelType.Transformer:
            raise ValueError(f"Only the transformer is in a single file. Received: {submodel_type}")

        model_path = Path(config.path)
        model_dtype = self._storage_format(config, SubModelType.Transformer)[1]
        source_tensors_mapped = safetensors_backend(model_path) == "mmap"

        sd = load_safetensors_checkpoint(model_path)
        sd = CheckpointPrefix.detect(sd).strip(sd)
        # unsloth's torchao FP8 build, renamed to the ComfyUI scaled-fp8 form everything below reads.
        translate_torchao_fp8_layers(sd)
        header_layers = strip_layer_path_prefix(
            parse_quantization_metadata(read_safetensors_metadata(model_path, self._logger))
        )
        if find_nvfp4_layers(sd, split_fused_layer_names(header_layers)):
            raise ValueError(
                f"{model_path.name} is an nvfp4 checkpoint, which Qwen-Image-2.1 does not load yet. "
                "Use the bf16, fp8 or int8 build, or a GGUF."
            )
        # The fused `img_mlp.gate_up` is split with its sidecars, so every quantized layer names a diffusers Linear.
        checkpoint = SingleFileCheckpoint.recover(
            sd,
            reserve=self._ram_cache.make_room,
            what="Qwen-Image-2.1",
            header_layers=header_layers,
            int8_in_header=False,
            int8=True,
            accept_int4=False,
            nvfp4=False,
            scaled_fp8=True,
            convert=KeyConversion(state_dict=split_fused_gate_up, layers=split_fused_layer_names, payloads=None),
        )
        keep_fp8 = self._keep_fp8_weights(config, SubModelType.Transformer)

        model = _build_transformer(checkpoint.state_dict)

        def load(state_dict: dict[str, Any]) -> None:
            load_state_dict_ignoring_extras(
                model, state_dict, source="Qwen-Image-2.1 single-file checkpoint", assign=True, allow_missing=True
            )
            reject_incomplete_load(model, what="Qwen-Image-2.1 single-file checkpoint")

        installed = checkpoint.install(
            model,
            model_dtype,
            source_tensors_mapped=source_tensors_mapped,
            keep_fp8=keep_fp8,
            reserve=self._ram_cache.make_room,
            load=load,
            logger=self._logger,
            skip_patterns=_model_declared_skip_patterns(model),
        )

        if installed.int8_marked:
            self._logger.info(
                f"Qwen-Image-2.1: kept {len(installed.int8_layers)} of {installed.int8_marked} layer(s) in int8 "
                "(int8_tensorwise checkpoint, dequantized per forward)"
            )
        if installed.fp8_layers:
            self._logger.info(
                f"Qwen-Image-2.1: kept {installed.fp8_attached} layer(s) in fp8 (scaled fp8 checkpoint, kept for "
                f"{self._fp8_kept_reason()})"
            )
            # Already fp8: the layerwise cast would undo the scales, so it must not run.
            return model
        if installed.fp8_kept:
            self._logger.info(
                f"Qwen-Image-2.1: kept {installed.fp8_kept} raw fp8 weight(s) quantized (no weight_scale in the "
                "checkpoint)."
            )
        if installed.int8_marked:
            return model
        return self._apply_fp8_layerwise_casting(model, config, SubModelType.Transformer)


@ModelLoaderRegistry.register(base=BaseModelType.QwenImage21, type=ModelType.Main, format=ModelFormat.GGUFQuantized)
class QwenImage21GGUFCheckpointModel(ModelLoader):
    """Loads a GGUF-quantized Qwen-Image-2.1 transformer; its tensors stay GGML and dequantize per forward.

    The fused `img_mlp.gate_up` is split by its quantized rows, which GGML blocks never cross, so the split
    is exact without dequantizing.
    """

    def _load_model(self, config: AnyModelConfig, submodel_type: Optional[SubModelType] = None) -> AnyModel:
        if not isinstance(config, Main_GGUF_QwenImage21_Config):
            raise TypeError(f"Expected Main_GGUF_QwenImage21_Config, got {type(config).__name__}.")
        if submodel_type is not SubModelType.Transformer:
            raise ValueError(f"Only the transformer is in a GGUF. Received: {submodel_type}")

        compute_dtype = TorchDevice.choose_bfloat16_safe_dtype(TorchDevice.choose_torch_device())
        sd = gguf_sd_loader(Path(config.path), compute_dtype=compute_dtype)
        sd = split_fused_gate_up(CheckpointPrefix.detect(sd).strip(sd))

        model = _build_transformer(sd)
        # What the model reads outside a matmul (the norms, `txt_in.text_norm` among them) and what the GGUF stores
        # unquantized cannot, or need not, stay packed.
        unpack_ggml_at_load(sd, model, _model_declared_skip_patterns(model), self._ram_cache.make_room)

        load_state_dict_ignoring_extras(
            model, sd, source="Qwen-Image-2.1 GGUF checkpoint", assign=True, allow_missing=True
        )
        reject_incomplete_load(model, what="Qwen-Image-2.1 GGUF checkpoint")
        return model
