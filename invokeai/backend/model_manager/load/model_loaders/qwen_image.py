import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Optional

import accelerate
import torch

from invokeai.backend.model_manager.checkpoint_prefix import CheckpointPrefix
from invokeai.backend.model_manager.configs.base import Checkpoint_Config_Base, Diffusers_Config_Base
from invokeai.backend.model_manager.configs.factory import AnyModelConfig
from invokeai.backend.model_manager.configs.main import (
    Main_Checkpoint_QwenImage_Config,
    Main_GGUF_QwenImage_Config,
)
from invokeai.backend.model_manager.configs.qwen_image_variant import names_qwen_image_edit_2511
from invokeai.backend.model_manager.configs.qwen_vl_encoder import (
    QwenVLEncoder_Checkpoint_Config,
    QwenVLEncoder_Diffusers_Config,
    QwenVLEncoder_GGUF_Config,
)
from invokeai.backend.model_manager.load.load_default import (
    ModelLoader,
    _model_declared_skip_patterns,
)
from invokeai.backend.model_manager.load.model_loader_registry import ModelLoaderRegistry
from invokeai.backend.model_manager.load.model_loaders.generic_diffusers import GenericDiffusersLoader
from invokeai.backend.model_manager.load.model_util import TOKENIZER_RUNTIME_OVERHEAD_BYTES, calc_tokenizer_size_by_fs
from invokeai.backend.model_manager.qwen_image_controlnet_keys import is_qwen_image_instantx_controlnet
from invokeai.backend.model_manager.taxonomy import (
    AnyModel,
    BaseModelType,
    ModelFormat,
    ModelType,
    QwenImageVariantType,
    SubModelType,
)
from invokeai.backend.model_manager.util.llamacpp_keys import convert_llamacpp_decoder_keys
from invokeai.backend.model_manager.util.qwen3_vl import drop_qwen3vl_visual_tower
from invokeai.backend.quantization import nvfp4_tuning
from invokeai.backend.quantization.compute_report import packed_storage_line
from invokeai.backend.quantization.fp8_scaled import (
    FP8_WEIGHT_DTYPES,
    load_safetensors_checkpoint,
    parse_quantization_metadata,
    read_safetensors_metadata,
    safetensors_backend,
    strip_layer_path_prefix,
)
from invokeai.backend.quantization.gguf.ggml_tensor import GGMLTensor
from invokeai.backend.quantization.gguf.loaders import gguf_sd_loader, unpack_ggml_at_load
from invokeai.backend.quantization.single_file_checkpoint import KeyConversion, SingleFileCheckpoint
from invokeai.backend.qwen2_5_vl.qwen2_5_vl_assets import (
    load_bundled_qwen2_5_vl_config_dict,
    load_bundled_qwen2_5_vl_tokenizer,
)
from invokeai.backend.util.devices import TorchDevice
from invokeai.backend.util.state_dict_loading import (
    load_state_dict_ignoring_extras,
    log_unexpected_keys,
    reject_incomplete_load,
)


def _remap_qwen_vl_checkpoint_keys(sd: Mapping[str, Any]) -> dict:
    """Remap legacy ComfyUI Qwen2.5-VL single-file keys to the transformers layout.

    ComfyUI single-file checkpoints use the legacy Qwen2.5-VL key layout
    (`visual.X`, `model.X`); transformers ≥4.50 expects `model.visual.X` and
    `model.language_model.X`. This applies the same conversion mapping that
    `Qwen2_5_VLForConditionalGeneration.from_pretrained` would, since
    `load_state_dict` does not.

    transformers ≤4.x exposed this mapping as `_checkpoint_conversion_mapping`; 5.x
    emptied and then removed it, so we carry it ourselves. The negative lookahead keeps
    already-converted keys untouched, so the remap is safe (and idempotent) for both
    legacy and new-layout single-file checkpoints.
    """
    key_mapping = {
        r"^visual": "model.visual",
        r"^model(?!\.(language_model|visual))": "model.language_model",
    }

    remapped_sd: dict = {}
    for old_key, tensor in sd.items():
        new_key = old_key
        if isinstance(old_key, str):
            for pattern, replacement in key_mapping.items():
                new_key, n_replace = re.subn(pattern, replacement, new_key)
                if n_replace > 0:
                    break
        remapped_sd[new_key] = tensor
    return remapped_sd


def _is_lm_head_name(name: object) -> bool:
    """Whether a single-file key or module path belongs to the LM head, in either spelling, sidecars included."""
    return isinstance(name, str) and name.removeprefix("model.").split(".", 1)[0] == "lm_head"


def _is_qwen_image_edit_2511(sd: Mapping[Any, Any], config: AnyModelConfig) -> bool:
    """Whether a single file is Qwen-Image-Edit-2511, the one Edit build trained with `zero_cond_t`.

    Comfy-Org's 2511 files carry the empty `__index_timestep_zero__` buffer (ComfyUI keys its "index_timestep_zero"
    reference method on the same tensor). Many other 2511 exports drop it (lightx2v's fp8 and Lightning files,
    1038lab's fp8), so an Edit file or record named with a standalone "2511" counts too. The 2508 and 2509 Edit builds,
    which also take reference patches, were trained without it.
    """
    if "__index_timestep_zero__" in sd:
        return True
    return names_qwen_image_edit_2511(config)


class _QwenVLEncoderTokenizerSizing:
    """Size the vendored tokenizer used by the single-file Qwen-VL encoder loaders."""

    def get_size_fs(
        self, config: AnyModelConfig, model_path: Path, submodel_type: Optional[SubModelType] = None
    ) -> int:
        if submodel_type is SubModelType.Tokenizer:
            return 0
        return super().get_size_fs(config, model_path, submodel_type)

    def _get_host_bytes_needed(
        self, config: AnyModelConfig, model_path: Path, submodel_type: Optional[SubModelType] = None
    ) -> int | None:
        if submodel_type is not SubModelType.Tokenizer:
            return None
        from invokeai.backend.qwen2_5_vl.qwen2_5_vl_assets import (
            _TOKENIZER_DIR,
            load_bundled_qwen2_5_vl_tokenizer,
        )

        if load_bundled_qwen2_5_vl_tokenizer.cache_info().currsize:
            return 0
        return calc_tokenizer_size_by_fs(_TOKENIZER_DIR, runtime_overhead_bytes=TOKENIZER_RUNTIME_OVERHEAD_BYTES)


def _build_qwen_image_transformer_config(sd: dict, zero_cond_t: bool) -> dict:
    """Auto-detect Qwen Image transformer architecture parameters from the state dict.

    Works for both GGUF (GGMLTensor) and plain safetensors (torch.Tensor) state dicts.
    Mutates nothing. `zero_cond_t` switches on the second, timestep-0 modulation of the reference patches.
    """

    def _shape(t):
        return t.tensor_shape if isinstance(t, GGMLTensor) else t.shape

    num_layers = 0
    for key in sd.keys():
        if isinstance(key, str) and key.startswith("transformer_blocks."):
            parts = key.split(".")
            if len(parts) >= 2:
                try:
                    num_layers = max(num_layers, int(parts[1]) + 1)
                except ValueError:
                    pass

    num_attention_heads = 24
    attention_head_dim = 128
    in_channels = 64

    if "img_in.weight" in sd:
        shape = _shape(sd["img_in.weight"])
        hidden_dim = shape[0]
        in_channels = shape[1]
        num_attention_heads = hidden_dim // attention_head_dim

    joint_attention_dim = 3584
    if "txt_in.weight" in sd:
        joint_attention_dim = _shape(sd["txt_in.weight"])[1]

    model_config: dict = {
        "patch_size": 2,
        "in_channels": in_channels,
        "out_channels": 16,
        "num_layers": num_layers if num_layers > 0 else 60,
        "attention_head_dim": attention_head_dim,
        "num_attention_heads": num_attention_heads,
        "joint_attention_dim": joint_attention_dim,
        "guidance_embeds": False,
        "axes_dims_rope": (16, 56, 56),
        "zero_cond_t": zero_cond_t,
    }

    return model_config


def _log_edit_without_zero_cond_t(logger, config: AnyModelConfig, model_config: dict) -> None:
    """Say why an Edit file runs without zero_cond_t: a 2511 file with neither signal would otherwise look like a
    silent downgrade."""
    if getattr(config, "variant", None) == QwenImageVariantType.Edit and not model_config["zero_cond_t"]:
        logger.info(
            f"Qwen Image: '{config.name}' is an Edit model with neither the __index_timestep_zero__ marker nor "
            "'2511' in its file or model name, so it runs as Qwen-Image-Edit 2508/2509 (no zero_cond_t). Rename a "
            "Qwen-Image-Edit-2511 model to include '2511'."
        )


@ModelLoaderRegistry.register(base=BaseModelType.QwenImage, type=ModelType.Main, format=ModelFormat.Diffusers)
class QwenImageDiffusersModel(GenericDiffusersLoader):
    """Class to load Qwen Image Edit main models."""

    _fixed_dtype = torch.bfloat16

    def _load_model(
        self,
        config: AnyModelConfig,
        submodel_type: Optional[SubModelType] = None,
    ) -> AnyModel:
        if isinstance(config, Checkpoint_Config_Base):
            raise NotImplementedError("CheckpointConfigBase is not implemented for Qwen Image Edit models.")

        if submodel_type is None:
            raise Exception("A submodel type must be provided when loading main pipelines.")

        model_path = Path(config.path)
        load_class = self.get_hf_load_class(model_path, submodel_type)
        if submodel_type is SubModelType.TextEncoder:
            from transformers import Qwen2_5_VLForConditionalGeneration

            from invokeai.backend.qwen2_5_vl.headless import HeadlessQwen2_5_VLForConditionalGeneration

            if load_class is Qwen2_5_VLForConditionalGeneration:
                load_class = HeadlessQwen2_5_VLForConditionalGeneration
        repo_variant = config.repo_variant if isinstance(config, Diffusers_Config_Base) else None
        variant = repo_variant.value if repo_variant else None
        model_path = model_path / submodel_type.value

        # We force bfloat16 for Qwen Image Edit models.
        # Use `dtype` (newer) with fallback to `torch_dtype` (older diffusers).
        dtype = self._decision(config, submodel_type).dtype
        try:
            result = self._load_pretrained_variant(load_class, model_path, variant, dtype=dtype, local_files_only=True)
        except TypeError:
            result = self._load_pretrained_variant(
                load_class, model_path, variant, torch_dtype=dtype, local_files_only=True
            )

        result = self._apply_fp8_layerwise_casting(result, config, submodel_type)
        return result


@ModelLoaderRegistry.register(base=BaseModelType.QwenImage, type=ModelType.Main, format=ModelFormat.GGUFQuantized)
class QwenImageGGUFCheckpointModel(ModelLoader):
    """Class to load GGUF-quantized Qwen Image Edit transformer models."""

    def _load_model(
        self,
        config: AnyModelConfig,
        submodel_type: Optional[SubModelType] = None,
    ) -> AnyModel:
        if not isinstance(config, Checkpoint_Config_Base):
            raise ValueError("Only CheckpointConfigBase models are currently supported here.")

        match submodel_type:
            case SubModelType.Transformer:
                return self._load_from_singlefile(config)

        raise ValueError(
            f"Only Transformer submodels are currently supported. Received: {submodel_type.value if submodel_type else 'None'}"
        )

    def _load_from_singlefile(self, config: AnyModelConfig) -> AnyModel:
        from diffusers import QwenImageTransformer2DModel

        if not isinstance(config, Main_GGUF_QwenImage_Config):
            raise TypeError(f"Expected Main_GGUF_QwenImage_Config, got {type(config).__name__}.")
        model_path = Path(config.path)

        target_device = TorchDevice.choose_torch_device()
        compute_dtype = TorchDevice.choose_bfloat16_safe_dtype(target_device)

        sd = gguf_sd_loader(model_path, compute_dtype=compute_dtype)
        sd = CheckpointPrefix.detect(sd).strip(sd)

        model_config = _build_qwen_image_transformer_config(sd, _is_qwen_image_edit_2511(sd, config))
        _log_edit_without_zero_cond_t(self._logger, config, model_config)

        with accelerate.init_empty_weights():
            model = QwenImageTransformer2DModel(**model_config)

        load_state_dict_ignoring_extras(
            model, sd, source="Qwen-Image transformer checkpoint", assign=True, allow_missing=True
        )
        return model


@ModelLoaderRegistry.register(base=BaseModelType.QwenImage, type=ModelType.Main, format=ModelFormat.Checkpoint)
class QwenImageCheckpointModel(ModelLoader):
    """Loads Qwen Image transformer models from single-file safetensors checkpoints
    (e.g. ComfyUI fp8_scaled, nvfp4 or int8_tensorwise, plain bf16/fp16). nvfp4 layers stay packed and
    int8_tensorwise(+convrot) layers stay int8 (`Int8ConvrotLinear`); the global compute switches decide whether
    they run natively. Scaled
    fp8 layers keep their fp8 weight and scale when fp8 compute is available or the model's
    FP8 storage choice is active (which then also casts the eligible dense remainder to fp8);
    otherwise they are dequantized to bf16 at load time. A file carries int8 or scaled fp8, not both."""

    _safetensors_readers = {SubModelType.Transformer: "auto"}
    _fp8_checkpoint_submodels = frozenset({SubModelType.Transformer})

    def _load_model(
        self,
        config: AnyModelConfig,
        submodel_type: Optional[SubModelType] = None,
    ) -> AnyModel:
        if not isinstance(config, Checkpoint_Config_Base):
            raise ValueError("Only CheckpointConfigBase models are currently supported here.")

        match submodel_type:
            case SubModelType.Transformer:
                model = self._load_from_singlefile(config)
                return self._apply_fp8_layerwise_casting(model, config, submodel_type)

        raise ValueError(
            f"Only Transformer submodels are currently supported. Received: {submodel_type.value if submodel_type else 'None'}"
        )

    def _load_from_singlefile(self, config: AnyModelConfig) -> AnyModel:
        from diffusers import QwenImageTransformer2DModel

        from invokeai.backend.util.logging import InvokeAILogger

        logger = InvokeAILogger.get_logger(self.__class__.__name__)

        if not isinstance(config, Main_Checkpoint_QwenImage_Config):
            raise TypeError(f"Expected Main_Checkpoint_QwenImage_Config, got {type(config).__name__}.")
        model_path = Path(config.path)
        source_tensors_mapped = safetensors_backend(model_path) == "mmap"

        keep_checkpoint_fp8, model_dtype = self._storage_format(config, SubModelType.Transformer)

        sd = load_safetensors_checkpoint(str(model_path))
        sd = CheckpointPrefix.detect(sd).strip(sd)
        # Earlier versions identified InstantX's Qwen-Image ControlNet, a trimmed copy of this transformer, as a main
        # model. Such a record still exists; the file only needs identifying again.
        if is_qwen_image_instantx_controlnet(sd):
            raise ValueError(
                f"'{config.name}' is a Qwen Image ControlNet, not a main model: an earlier version of Invoke "
                "installed it as one. Run Re-identify model on it in the Model Manager to fix the record, then pick "
                "it in a control layer."
            )

        # Comfy's nvfp4 build keeps the image stream's attention and MLP in nvfp4, beside scaled fp8. No key
        # conversion: the checkpoint's keys already match diffusers' module tree.
        header_layers = strip_layer_path_prefix(
            parse_quantization_metadata(read_safetensors_metadata(model_path, logger))
        )
        checkpoint = SingleFileCheckpoint.recover(
            sd,
            reserve=self._ram_cache.memory_manager.admit_construction,
            what="Qwen Image",
            header_layers=header_layers,
            int8_in_header=True,
            int8=True,
            accept_int4=False,
            nvfp4=True,
            scaled_fp8=True,
        )
        is_int8 = bool(checkpoint.int8_layers)
        # Kept fp8 only when something uses them: the fp8 matmul, or fp8 storage the user asked of this model. For
        # storage the checkpoint's own scale is exact, where the layerwise cast of a folded weight has none. Without
        # either, a dequantize per forward would cost speed for memory nobody asked to save, so they are folded. An
        # int8 build has nothing scaled, and its int8 layers make the outer `_apply_fp8_layerwise_casting` decline it.
        use_fp8_storage = bool(checkpoint.fp8_layers) and self._should_use_fp8(config, SubModelType.Transformer)
        keep_fp8 = bool(checkpoint.fp8_layers) and keep_checkpoint_fp8
        folded = 0 if keep_fp8 else len(checkpoint.fp8_layers)

        model_config = _build_qwen_image_transformer_config(
            checkpoint.state_dict, _is_qwen_image_edit_2511(checkpoint.state_dict, config)
        )
        _log_edit_without_zero_cond_t(self._logger, config, model_config)

        with accelerate.init_empty_weights():
            model = QwenImageTransformer2DModel(**model_config)
        skip_patterns = _model_declared_skip_patterns(model)

        def load(state_dict: dict[str, Any]) -> None:
            load_state_dict_ignoring_extras(
                model, state_dict, source="Qwen-Image transformer checkpoint", assign=True, allow_missing=True
            )
            if is_int8:
                # `allow_missing` lets a partial file through; a quantized layer that lost a tensor would otherwise
                # fail on the first forward with a meta-tensor error.
                reject_incomplete_load(model, what="Qwen Image int8 transformer checkpoint")

        installed = checkpoint.install(
            model,
            model_dtype,
            source_tensors_mapped=source_tensors_mapped,
            keep_fp8=keep_fp8,
            reserve=self._ram_cache.memory_manager.admit_construction,
            load=load,
            logger=logger,
            skip_patterns=skip_patterns,
        )

        if installed.int8_marked:
            logger.info(
                packed_storage_line(
                    "Qwen Image",
                    "int8",
                    kept=len(installed.int8_layers),
                    marked=installed.int8_marked,
                    dtype=model_dtype,
                    details=("int8_tensorwise checkpoint",),
                    decoded_reason="protected module paths",
                )
            )
        if folded:
            logger.info(f"Qwen Image: folded {folded} scaled fp8 layer(s) into {model_dtype}.")
        if installed.nvfp4_marked:
            logger.info(
                packed_storage_line(
                    "Qwen Image",
                    "nvfp4",
                    kept=installed.nvfp4_packed,
                    marked=installed.nvfp4_marked,
                    dtype=model_dtype,
                    decoded_reason="protected module paths",
                )
            )

        if installed.fp8_layers:
            attached = installed.fp8_attached
            if not use_fp8_storage:
                logger.info(f"Qwen Image: kept {attached} scaled fp8 layer(s) fp8 for fp8 compute.")
            else:
                # The rest of the dense weights go to fp8 storage too. The scaled layers are left alone: the cast
                # hooks would upcast them without their scale. Marking the model cast keeps
                # `_apply_fp8_layerwise_casting` from doing exactly that afterwards.
                self._apply_fp8_to_nn_module(
                    model,
                    storage_dtype=torch.float8_e4m3fn,
                    compute_dtype=model_dtype,
                    extra_skip_patterns=skip_patterns,
                    skip=lambda _name, module: getattr(module, "weight_scale", None) is not None,
                )
                logger.info(
                    f"FP8 layerwise casting enabled for {config.name} (storage=float8_e4m3fn, compute={model_dtype}); "
                    f"kept {attached} scaled fp8 layer(s) with their own scale."
                )
        if installed.nvfp4_packed and nvfp4_tuning.has_calibrated_qwen_group():
            from invokeai.backend.qwen_image.nvfp4_projections import install_nvfp4_projections

            install_nvfp4_projections(model)
        return model


@ModelLoaderRegistry.register(base=BaseModelType.Any, type=ModelType.QwenVLEncoder, format=ModelFormat.QwenVLEncoder)
class QwenVLEncoderLoader(ModelLoader):
    """Loads a standalone Qwen2.5-VL encoder (text_encoder/ + tokenizer/ + processor/)."""

    def _load_model(
        self,
        config: AnyModelConfig,
        submodel_type: Optional[SubModelType] = None,
    ) -> AnyModel:
        if not isinstance(config, QwenVLEncoder_Diffusers_Config):
            raise TypeError(f"Expected QwenVLEncoder_Diffusers_Config, got {type(config).__name__}.")

        from transformers import AutoTokenizer

        from invokeai.backend.qwen2_5_vl.headless import HeadlessQwen2_5_VLForConditionalGeneration

        model_path = Path(config.path)

        target_device = TorchDevice.choose_torch_device()
        model_dtype = TorchDevice.choose_bfloat16_safe_dtype(target_device)

        match submodel_type:
            case SubModelType.Tokenizer:
                tokenizer_path = model_path / "tokenizer"
                return AutoTokenizer.from_pretrained(str(tokenizer_path), local_files_only=True)
            case SubModelType.TextEncoder:
                encoder_path = model_path / "text_encoder"
                return HeadlessQwen2_5_VLForConditionalGeneration.from_pretrained(
                    str(encoder_path),
                    torch_dtype=model_dtype,
                    low_cpu_mem_usage=True,
                    local_files_only=True,
                )

        raise ValueError(
            f"Only Tokenizer and TextEncoder submodels are supported. "
            f"Received: {submodel_type.value if submodel_type else 'None'}"
        )


@ModelLoaderRegistry.register(base=BaseModelType.Any, type=ModelType.QwenVLEncoder, format=ModelFormat.Checkpoint)
class QwenVLEncoderCheckpointLoader(_QwenVLEncoderTokenizerSizing, ModelLoader):
    """Loads a single-file Qwen2.5-VL encoder checkpoint (e.g. ComfyUI fp8_scaled).

    The checkpoint bundles the language model and the visual tower into one safetensors file, so
    it carries neither the architecture config nor the tokenizer. Both are vendored in
    `invokeai.backend.qwen2_5_vl`, so this encoder loads with no network access.
    """

    _safetensors_readers = {SubModelType.TextEncoder: "auto"}
    _fp8_checkpoint_submodels = frozenset({SubModelType.TextEncoder})
    _encoder_fp8_storage = True

    def _load_model(
        self,
        config: AnyModelConfig,
        submodel_type: Optional[SubModelType] = None,
    ) -> AnyModel:
        if not isinstance(config, QwenVLEncoder_Checkpoint_Config):
            raise TypeError(f"Expected QwenVLEncoder_Checkpoint_Config, got {type(config).__name__}.")

        match submodel_type:
            case SubModelType.Tokenizer:
                return load_bundled_qwen2_5_vl_tokenizer()
            case SubModelType.TextEncoder:
                return self._load_text_encoder_from_singlefile(config)

        raise ValueError(
            f"Only Tokenizer and TextEncoder submodels are supported. "
            f"Received: {submodel_type.value if submodel_type else 'None'}"
        )

    def _load_text_encoder_from_singlefile(self, config: QwenVLEncoder_Checkpoint_Config) -> AnyModel:
        from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration

        from invokeai.backend.qwen2_5_vl.headless import OmittedLMHead
        from invokeai.backend.util.logging import InvokeAILogger

        logger = InvokeAILogger.get_logger(self.__class__.__name__)

        model_path = Path(config.path)
        source_tensors_mapped = safetensors_backend(model_path) == "mmap"

        device_keeps_fp8, model_dtype = self._storage_format(config, SubModelType.TextEncoder)

        sd = load_safetensors_checkpoint(str(model_path))
        header_layers = parse_quantization_metadata(read_safetensors_metadata(model_path, logger))
        # The LM head is not loaded. Its weight, quantization sidecars and header entry go first, so that nothing below
        # folds, installs or reserves room for them.
        sd = {key: value for key, value in sd.items() if not _is_lm_head_name(key)}
        header_layers = {path: hint for path, hint in header_layers.items() if not _is_lm_head_name(path)}

        # Comfy's nvfp4 build keeps the language model's projections in nvfp4, beside scaled fp8 embeddings. ComfyUI
        # single-file checkpoints use the legacy Qwen2.5-VL key layout (`visual.X`, `model.X`); the remap renames whole
        # keys, so every sidecar and header entry follows its weight to the layout transformers expects.
        checkpoint = SingleFileCheckpoint.recover(
            sd,
            reserve=self._ram_cache.memory_manager.admit_construction,
            what="Qwen2.5-VL encoder",
            header_layers=header_layers,
            int8_in_header=True,
            int8=True,
            accept_int4=False,
            nvfp4=True,
            scaled_fp8=True,
            convert=KeyConversion(
                state_dict=_remap_qwen_vl_checkpoint_keys,
                layers=_remap_qwen_vl_checkpoint_keys,
                payloads=_remap_qwen_vl_checkpoint_keys,
            ),
        )
        # Text encoders have no FP8 Storage setting, so the device decides (`_storage_format`), as for the other
        # encoders: float8 where the device can hold it or multiply in it, folded into the compute dtype elsewhere.
        source_is_fp8 = bool(checkpoint.fp8_layers) or any(
            getattr(tensor, "dtype", None) in FP8_WEIGHT_DTYPES for tensor in checkpoint.state_dict.values()
        )
        keep_fp8 = source_is_fp8 and device_keeps_fp8
        folded = 0 if keep_fp8 else len(checkpoint.fp8_layers)

        # The architecture config is vendored rather than fetched: these constants decide the
        # module tree that the weights below are folded into, and a re-upload changing one of them
        # would silently change conditioning against unchanged weights.
        qwen_config = Qwen2_5_VLConfig.from_dict(load_bundled_qwen2_5_vl_config_dict())
        qwen_config.torch_dtype = model_dtype

        with accelerate.init_empty_weights():
            model = Qwen2_5_VLForConditionalGeneration(qwen_config)
        model.lm_head = OmittedLMHead()

        def load(state_dict: dict[str, Any]) -> None:
            # Missing keys are allowed for re-initialised buffers.
            load_result = model.load_state_dict(state_dict, strict=False, assign=True)
            log_unexpected_keys("Qwen2.5-VL text encoder checkpoint", load_result.unexpected_keys)

            # Re-initialise any leftover meta buffers (RoPE inv_freq etc.)
            for name, buffer in list(model.named_buffers()):
                if not buffer.is_meta:
                    continue
                parts = name.rsplit(".", 1)
                if len(parts) == 2:
                    parent = model.get_submodule(parts[0])
                    buffer_name = parts[1]
                else:
                    parent = model
                    buffer_name = name
                # Replace meta buffer with a real (zero) tensor of the same shape; the model
                # will recompute or refill these as needed at first forward pass.
                try:
                    shape = buffer.shape
                    parent.register_buffer(buffer_name, torch.zeros(shape, dtype=model_dtype), persistent=False)
                except Exception:
                    logger.warning(f"Could not re-initialise meta buffer {name}")

            meta_params = [name for name, p in model.named_parameters() if p.is_meta]
            if meta_params:
                raise RuntimeError(
                    f"Failed to load all parameters from checkpoint. Meta tensors remain: {meta_params[:5]}"
                )

        installed = checkpoint.install(
            model,
            model_dtype,
            source_tensors_mapped=source_tensors_mapped,
            keep_fp8=keep_fp8,
            reserve=self._ram_cache.memory_manager.admit_construction,
            load=load,
            logger=logger,
            skip_patterns=_model_declared_skip_patterns(model),
        )

        if installed.int8_marked:
            logger.info(
                packed_storage_line(
                    "Qwen VL encoder",
                    "int8",
                    kept=len(installed.int8_layers),
                    marked=installed.int8_marked,
                    dtype=model_dtype,
                    details=("int8_tensorwise checkpoint",),
                    decoded_reason="protected module paths",
                )
            )
        if folded:
            logger.info(f"Qwen VL encoder: folded {folded} scaled fp8 layer(s) into {model_dtype}.")
        if installed.nvfp4_marked:
            logger.info(
                packed_storage_line(
                    "Qwen VL encoder",
                    "nvfp4",
                    kept=installed.nvfp4_packed,
                    marked=installed.nvfp4_marked,
                    dtype=model_dtype,
                    decoded_reason="protected module paths",
                )
            )
        # Storage only, as for T5: the fp8 matmul quantizes the activations too, and one encoder pass per prompt gains
        # nothing from it while outliers in the activations cost conditioning accuracy. Raw fp8 weights included.
        kept = 0
        for module in model.modules():
            if isinstance(module, torch.nn.Linear) and module.weight.dtype in FP8_WEIGHT_DTYPES:
                module._fp8_full_precision_matmul = True
                kept += 1
        if kept:
            logger.info(f"Qwen VL encoder: kept {kept} Linear weight(s) in float8, dequantized per forward")

        model.eval()
        return model


# llama.cpp's name for the LM head. Conditioning reads hidden states and never runs it, so it is not read.
_GGUF_LM_HEAD_KEY = "output.weight"


@ModelLoaderRegistry.register(base=BaseModelType.Any, type=ModelType.QwenVLEncoder, format=ModelFormat.GGUFQuantized)
class QwenVLEncoderGGUFLoader(_QwenVLEncoderTokenizerSizing, ModelLoader):
    """Loads a llama.cpp GGUF of the Qwen2.5-VL-7B language model as a text-only Qwen-Image encoder.

    Built as the same `Qwen2_5_VLForConditionalGeneration` the checkpoint loader builds, from the vendored config,
    so the prompt node runs one class for every format. The vision tower is dropped (llama.cpp keeps its weights in
    a separate mmproj file) and the LM head is never read. Linear weights stay packed and dequantize per forward;
    what a module reads outside a matmul, and what the file stores unquantized, is unpacked at load.
    """

    def _load_model(
        self,
        config: AnyModelConfig,
        submodel_type: Optional[SubModelType] = None,
    ) -> AnyModel:
        if not isinstance(config, QwenVLEncoder_GGUF_Config):
            raise TypeError(f"Expected QwenVLEncoder_GGUF_Config, got {type(config).__name__}.")

        match submodel_type:
            case SubModelType.Tokenizer:
                return load_bundled_qwen2_5_vl_tokenizer()
            case SubModelType.TextEncoder:
                return self._load_text_encoder(config)

        raise ValueError(
            f"Only Tokenizer and TextEncoder submodels are supported. "
            f"Received: {submodel_type.value if submodel_type else 'None'}"
        )

    def _load_text_encoder(self, config: QwenVLEncoder_GGUF_Config) -> AnyModel:
        from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration

        from invokeai.backend.qwen2_5_vl.headless import OmittedLMHead

        compute_dtype = TorchDevice.choose_bfloat16_safe_dtype(TorchDevice.choose_torch_device())
        qwen_config = Qwen2_5_VLConfig.from_dict(load_bundled_qwen2_5_vl_config_dict())

        sd = gguf_sd_loader(Path(config.path), compute_dtype=compute_dtype, keep=lambda name: name != _GGUF_LM_HEAD_KEY)
        # llama.cpp names to the transformers 4 layout, then on to the one transformers 5 builds. llama.cpp does not
        # permute Q/K for Qwen2-VL (it does for Llama), so the projections map as they are.
        sd = _remap_qwen_vl_checkpoint_keys(convert_llamacpp_decoder_keys(sd))

        with accelerate.init_empty_weights():
            model = Qwen2_5_VLForConditionalGeneration(qwen_config)
        drop_qwen3vl_visual_tower(model.model)
        model.lm_head = OmittedLMHead()

        unpacked = unpack_ggml_at_load(
            sd, model, _model_declared_skip_patterns(model), self._ram_cache.memory_manager.admit_construction
        )

        # Strict: with the vision tower and the LM head gone, every remaining parameter comes from the file, so a
        # missing one means an incomplete file and is named here rather than left on the meta device.
        load_state_dict_ignoring_extras(model, sd, source="Qwen2.5-VL encoder GGUF", assign=True)
        sd.clear()

        self._logger.info(
            f"Qwen2.5-VL encoder '{config.name}': loaded from GGUF, {unpacked} unquantized or non-Linear tensor(s) "
            f"unpacked, Linear weights kept packed (compute={compute_dtype}); vision tower and LM head omitted."
        )
        model.eval()
        return model
