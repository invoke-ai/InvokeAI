"""Loaders for TextLLM models: transformers folders, and single-file Qwen3.5 vision-language models.

Both serve the model, its tokenizer and its processor as submodels, so a caller reaches the text side of either
container the same way, through the model cache (`load_text_llm_tokenizer_and_processor`).
"""

import json
from logging import Logger
from pathlib import Path
from typing import TYPE_CHECKING, Optional

import accelerate
import torch
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoProcessor,
    AutoTokenizer,
)
from transformers.utils import GENERATION_CONFIG_NAME

from invokeai.backend.model_manager.configs.factory import AnyModelConfig
from invokeai.backend.model_manager.configs.qwen3_5_encoder import get_qwen3_5_variant
from invokeai.backend.model_manager.configs.text_llm import (
    IMAGE_TEXT_TO_TEXT_LLMS,
    TextLLM_Checkpoint_Config,
    TextLLM_Diffusers_Config,
)
from invokeai.backend.model_manager.load.load_default import ModelLoader, _model_declared_skip_patterns
from invokeai.backend.model_manager.load.model_loader_registry import ModelLoaderRegistry
from invokeai.backend.model_manager.load.model_util import (
    _TOKENIZER_CONFIG_MAX_BYTES,
    QWEN3VL_PROCESSOR_PARSE_OVERLAP_COPIES,
    QWEN35_TOKENIZER_RUNTIME_OVERHEAD_BYTES,
    TOKENIZER_RUNTIME_OVERHEAD_BYTES,
    calc_tokenizer_host_bytes_needed_by_fs,
    calc_tokenizer_size_by_fs,
    local_text_llm_tokenizer_file_overrides,
)
from invokeai.backend.model_manager.taxonomy import AnyModel, BaseModelType, ModelFormat, ModelType, SubModelType
from invokeai.backend.quantization.fp8_scaled import load_safetensors_checkpoint, safetensors_backend
from invokeai.backend.quantization.single_file_checkpoint import SingleFileCheckpoint
from invokeai.backend.qwen3_5.qwen3_5_vl import (
    QWEN3_5_VL_LANGUAGE_MODEL_PREFIX,
    build_qwen3_5_vl_processor,
    qwen3_5_vl_config,
    qwen3_5_vl_generation_config,
)
from invokeai.backend.util.ram import HostMemoryReserver
from invokeai.backend.util.state_dict_loading import load_state_dict_ignoring_extras, reject_incomplete_load

if TYPE_CHECKING:
    from transformers import Qwen3_5ForConditionalGeneration

# The model types with Gated DeltaNet layers, which do not run in float16: these load in bfloat16 -- float32 on a
# device without it -- whatever precision is configured. Qwen3.5's MoE and Qwen3-Next folders load here as causal LMs.
_GATED_DELTANET_MODEL_TYPES = frozenset({"qwen3_5", "qwen3_5_text", "qwen3_5_moe", "qwen3_5_moe_text", "qwen3_next"})

# Qwen3.5's model types. A stock Qwen3.5 release ships no generation config: one derived from its `config.json` stops
# only at `<|endoftext|>`, while the chat template ends the assistant's turn with `<|im_end|>`. Such a folder takes the
# end-of-turn and padding ids of the vendored generation config, written for this tokenizer.
_QWEN3_5_MODEL_TYPES = frozenset({"qwen3_5", "qwen3_5_text"})
_QWEN3_5_TOKENIZER_MODEL_TYPES = _QWEN3_5_MODEL_TYPES | frozenset({"qwen3_5_moe", "qwen3_5_moe_text"})

# Widened on load although the int8 build stores it quantized. The LM head is 248320 x 4096: as an
# `Int8ConvrotLinear` it would materialize two bf16 copies on every forward -- 3.8 GiB, more than the default working
# memory -- and every generated token would dequantize all of it for a one-row matmul. Dense, it costs 0.95 GiB more.
_DEQUANTIZED_ON_LOAD = ("lm_head",)


def _tokenizer_model_config(model_path: Path, *, reject_oversized_config: bool = True) -> dict[str, object] | None:
    try:
        with (model_path / "config.json").open("rb") as config_file:
            config_bytes = config_file.read(_TOKENIZER_CONFIG_MAX_BYTES + 1)
    except OSError:
        return None
    if len(config_bytes) > _TOKENIZER_CONFIG_MAX_BYTES:
        if reject_oversized_config:
            raise ValueError(
                f"Cannot estimate tokenizer host memory: config.json in '{model_path}' exceeds "
                f"the {_TOKENIZER_CONFIG_MAX_BYTES:,}-byte inspection limit."
            )
        return None
    try:
        config = json.loads(config_bytes.decode("utf-8"))
    except (UnicodeDecodeError, ValueError, RecursionError):
        return None
    return config if isinstance(config, dict) else None


def _tokenizer_model_type(config: dict[str, object] | None) -> str | None:
    model_type = config.get("model_type") if config is not None else None
    return model_type if isinstance(model_type, str) else None


class _TextLLMLoader(ModelLoader):
    """What both TextLLM containers share: tokenizer and processor sizes, and the compute dtype."""

    def get_size_fs(
        self, config: AnyModelConfig, model_path: Path, submodel_type: Optional[SubModelType] = None
    ) -> int:
        # The text side is loaded from the model folder but must not reserve its weight files.
        if submodel_type in (SubModelType.Tokenizer, SubModelType.Processor):
            model_metadata = _tokenizer_model_config(model_path, reject_oversized_config=False)
            model_type = _tokenizer_model_type(model_metadata)
            return calc_tokenizer_size_by_fs(
                model_path,
                include_processor_config=submodel_type is SubModelType.Processor,
                include_model_config=True,
                model_type=model_type,
                infer_auto_tokenizer_vocabulary=True,
                auto_tokenizer_model_config=model_metadata,
                allow_tokenizer_file_override=True,
                allow_vocab_file_override=True,
            )
        return super().get_size_fs(config, model_path, submodel_type)

    def _get_host_bytes_needed(
        self, config: AnyModelConfig, model_path: Path, submodel_type: Optional[SubModelType] = None
    ) -> int | None:
        if submodel_type in (SubModelType.Tokenizer, SubModelType.Processor):
            model_metadata = _tokenizer_model_config(model_path)
            model_type = _tokenizer_model_type(model_metadata)
            runtime_overhead = (
                QWEN35_TOKENIZER_RUNTIME_OVERHEAD_BYTES
                if model_type in _QWEN3_5_TOKENIZER_MODEL_TYPES
                else TOKENIZER_RUNTIME_OVERHEAD_BYTES
            )
            return calc_tokenizer_host_bytes_needed_by_fs(
                model_path,
                runtime_overhead_bytes=runtime_overhead,
                infer_auto_tokenizer_vocabulary=True,
                auto_tokenizer_model_config=model_metadata,
                include_chat_template_json=submodel_type is SubModelType.Processor,
                chat_template_json_parse_overlap_copies=(
                    QWEN3VL_PROCESSOR_PARSE_OVERLAP_COPIES if submodel_type is SubModelType.Processor else 0
                ),
                include_processor_config=submodel_type is SubModelType.Processor,
                include_model_config=True,
                processor_config_parse_overlap_copies=None,
                model_type=model_type,
                allow_inline_vocabulary=True,
                allow_external_vocabulary_symlinks=True,
                require_inspectable_files=True,
                allow_tokenizer_file_override=True,
                allow_vocab_file_override=True,
            )
        return super()._get_host_bytes_needed(config, model_path, submodel_type)

    def _without_mtp_head(self, names: dict[str, str], what: str) -> dict[str, str]:
        """What of a single file is worth reading: not the multi-token-prediction head, which is never read at all."""
        kept = {key: value for key, value in names.items() if not is_multi_token_prediction_key(key)}
        _log_dropped_mtp(self._logger, what, len(names) - len(kept))
        return kept

    def _compute_dtype(self, cpu_only: bool | None, *, avoid_float16: bool) -> torch.dtype:
        # float32 for CPU-only models: CPU float16 is emulated and slow.
        if cpu_only is True:
            return torch.float32
        return self._torch_dtype_avoiding_float16() if avoid_float16 else self._torch_dtype


@ModelLoaderRegistry.register(base=BaseModelType.Any, type=ModelType.TextLLM, format=ModelFormat.Diffusers)
class TextLLMModelLoader(_TextLLMLoader):
    """Loads a transformers language model folder (Llama, Phi, Qwen, Gemma-4, Qwen3.5, ...), its tokenizer and its
    processor."""

    def _load_model(
        self,
        config: AnyModelConfig,
        submodel_type: Optional[SubModelType] = None,
    ) -> AnyModel:
        if not isinstance(config, TextLLM_Diffusers_Config):
            raise ValueError(f"Expected a TextLLM_Diffusers_Config, got {type(config).__name__}.")

        model_path = Path(config.path)
        match submodel_type:
            case None:
                hf_config = AutoConfig.from_pretrained(model_path, local_files_only=True)
                architecture = (hf_config.architectures or [""])[0]
                auto_class = (
                    AutoModelForImageTextToText if architecture in IMAGE_TEXT_TO_TEXT_LLMS else AutoModelForCausalLM
                )
                dtype = self._compute_dtype(
                    config.cpu_only, avoid_float16=hf_config.model_type in _GATED_DELTANET_MODEL_TYPES
                )
                model = auto_class.from_pretrained(model_path, config=hf_config, local_files_only=True, dtype=dtype)
                if hf_config.model_type in _QWEN3_5_MODEL_TYPES and not (model_path / GENERATION_CONFIG_NAME).is_file():
                    vendored = qwen3_5_vl_generation_config()
                    model.generation_config.eos_token_id = vendored.eos_token_id
                    model.generation_config.pad_token_id = vendored.pad_token_id
                return model
            case SubModelType.Tokenizer | SubModelType.Processor:
                model_metadata = _tokenizer_model_config(model_path, reject_oversized_config=False)
                model_type = _tokenizer_model_type(model_metadata)
                is_processor = submodel_type is SubModelType.Processor
                parser = AutoProcessor if is_processor else AutoTokenizer
                return parser.from_pretrained(
                    model_path,
                    local_files_only=True,
                    **local_text_llm_tokenizer_file_overrides(
                        model_path,
                        infer_auto_tokenizer_vocabulary=True,
                        auto_tokenizer_model_config=model_metadata,
                        model_type=model_type,
                        include_processor_config=is_processor,
                    ),
                )

        raise ValueError(
            "Only the model, its Tokenizer and its Processor can be loaded from a TextLLM. "
            f"Received: {submodel_type.value if submodel_type else 'None'}"
        )


@ModelLoaderRegistry.register(base=BaseModelType.Any, type=ModelType.TextLLM, format=ModelFormat.Checkpoint)
class TextLLMCheckpointLoader(_TextLLMLoader):
    """Loads a single-file Qwen3.5 vision-language model, and serves its own instances of the vendored Qwen3.5
    tokenizer and processor."""

    def get_size_fs(
        self, config: AnyModelConfig, model_path: Path, submodel_type: Optional[SubModelType] = None
    ) -> int:
        if submodel_type in (SubModelType.Tokenizer, SubModelType.Processor):
            from invokeai.backend.qwen3_5.qwen3_5_encoder import _TOKENIZER_DIR

            return calc_tokenizer_size_by_fs(_TOKENIZER_DIR)
        return super().get_size_fs(config, model_path, submodel_type)

    def _get_host_bytes_needed(
        self, config: AnyModelConfig, model_path: Path, submodel_type: Optional[SubModelType] = None
    ) -> int | None:
        if submodel_type in (SubModelType.Tokenizer, SubModelType.Processor):
            from invokeai.backend.qwen3_5.qwen3_5_encoder import _TOKENIZER_DIR

            return calc_tokenizer_size_by_fs(
                _TOKENIZER_DIR,
                include_runtime_overhead=True,
                runtime_overhead_bytes=QWEN35_TOKENIZER_RUNTIME_OVERHEAD_BYTES,
                include_compressed_json=True,
            )
        return super()._get_host_bytes_needed(config, model_path, submodel_type)

    def _load_model(
        self,
        config: AnyModelConfig,
        submodel_type: Optional[SubModelType] = None,
    ) -> AnyModel:
        if not isinstance(config, TextLLM_Checkpoint_Config):
            raise ValueError(f"Expected a TextLLM_Checkpoint_Config, got {type(config).__name__}.")

        match submodel_type:
            case None:
                path = Path(config.path)
                what = f"Qwen3.5 checkpoint {path.name}"
                model = qwen3_5_vl_from_state_dict(
                    load_safetensors_checkpoint(path, select=lambda names: self._without_mtp_head(names, what)),
                    self._compute_dtype(config.cpu_only, avoid_float16=True),
                    reserve=self._ram_cache.make_room,
                    what=what,
                    logger=self._logger,
                    source_tensors_mapped=safetensors_backend(path) == "mmap",
                )
                reject_incomplete_load(model, what=what)
                return model
            case SubModelType.Tokenizer:
                from invokeai.backend.qwen3_5.qwen3_5_encoder import load_qwen3_5_tokenizer

                # Its own instance, cached by the model cache: the process-wide one is shared with the Qwen3.5
                # encoders, whose truncating encodes would race Expand Prompt's on the same object.
                return load_qwen3_5_tokenizer()
            case SubModelType.Processor:
                return build_qwen3_5_vl_processor()

        raise ValueError(
            "Only the model, its Tokenizer and its Processor can be loaded from a TextLLM. "
            f"Received: {submodel_type.value if submodel_type else 'None'}"
        )


def is_multi_token_prediction_key(key: str) -> bool:
    """The `mtp.*` head the int8 build ships: generation never runs it."""
    return key.startswith("mtp.")


def _log_dropped_mtp(logger: Logger, what: str, count: int) -> None:
    if count:
        logger.info(f"{what}: dropped {count} multi-token-prediction tensor(s) (mtp.*), which generation never runs.")


def qwen3_5_vl_from_state_dict(
    sd: dict[str, torch.Tensor],
    dtype: torch.dtype,
    *,
    reserve: HostMemoryReserver,
    what: str,
    logger: Logger,
    source_tensors_mapped: bool = False,
) -> "Qwen3_5ForConditionalGeneration":
    """Build a `Qwen3_5ForConditionalGeneration` from a single file's state dict, bf16 or `int8_tensorwise`.

    The keys are transformers' own, so nothing is renamed; the architecture is the vendored config of the
    checkpoint's width. The multi-token-prediction head (`mtp.*`) the int8 build ships is dropped: generation never
    runs it. Marked Linears stay int8 and dequantize per forward. The embedding, which is not a Linear, and the LM
    head (see `_DEQUANTIZED_ON_LOAD`) are widened to `dtype` on load, after `reserve` has been asked for room.

    Args:
        sd: The file's tensors. Consumed: the model takes them over.
        dtype: The compute dtype for every tensor that does not stay int8.
        reserve: The cache's `make_room`, asked once before anything is widened.
        what: Names the checkpoint in errors and log lines.
        logger: For the dropped and kept counts.
        source_tensors_mapped: Whether the state dict came from a file-backed safetensors mapping. The production
            checkpoint path passes this; callers with owned or meta tensors retain the conservative default.
    """
    from transformers import Qwen3_5ForConditionalGeneration

    dropped = [key for key in sd if is_multi_token_prediction_key(key)]
    for key in dropped:
        del sd[key]
    _log_dropped_mtp(logger, what, len(dropped))

    # A scaled fp8 or nvfp4 build would load its codes without their scales here, so its side channel is refused.
    checkpoint = SingleFileCheckpoint.recover(
        sd,
        what="Qwen3.5",
        header_layers={},
        int8_in_header=False,
        int8=True,
        accept_int4=False,
        nvfp4=False,
        scaled_fp8=False,
    )

    variant = get_qwen3_5_variant(checkpoint.state_dict, QWEN3_5_VL_LANGUAGE_MODEL_PREFIX)
    if variant is None:
        raise ValueError(f"{what} holds no Qwen3.5 language model of a known width under model.language_model.")
    with accelerate.init_empty_weights():
        model = Qwen3_5ForConditionalGeneration(qwen3_5_vl_config(variant))
    # The config alone knows one end-of-turn token; the release stops at both.
    model.generation_config = qwen3_5_vl_generation_config()

    installed = checkpoint.install(
        model,
        dtype,
        source_tensors_mapped=source_tensors_mapped,
        keep_fp8=False,
        reserve=reserve,
        load=lambda state_dict: load_state_dict_ignoring_extras(model, state_dict, source=what, assign=True),
        logger=logger,
        skip_patterns=(*_model_declared_skip_patterns(model), *_DEQUANTIZED_ON_LOAD),
    )
    if installed.int8_marked:
        logger.info(
            f"{what}: kept {len(installed.int8_layers)} of {installed.int8_marked} layer(s) in int8 (int8_tensorwise "
            "checkpoint, dequantized per forward); the embedding and the LM head are widened on load."
        )
    return model
