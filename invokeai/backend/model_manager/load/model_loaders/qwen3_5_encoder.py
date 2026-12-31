"""Loading of Qwen3.5 text encoders.

`load_qwen3_5_text_encoder` builds the encoder from the language-model tensors of one safetensors
file or of a model's shards; the single-file loader below and a model folder's loader both call it.
`Qwen35EncoderGGUFLoader` builds the same encoder from a llama.cpp GGUF.
"""

from collections.abc import Iterable, Sequence
from logging import Logger
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

import accelerate
import torch
from safetensors import safe_open
from torch import nn

from invokeai.backend.model_manager.configs.factory import AnyModelConfig
from invokeai.backend.model_manager.configs.qwen3_5_encoder import (
    QWEN3_5_FINAL_NORM_VARIANTS,
    Qwen35Encoder_Checkpoint_Config,
    Qwen35Encoder_GGUF_Config,
    qwen3_5_key_prefix,
)
from invokeai.backend.model_manager.load.load_default import ModelLoader, _model_declared_skip_patterns
from invokeai.backend.model_manager.load.model_loader_registry import ModelLoaderRegistry
from invokeai.backend.model_manager.load.model_util import (
    QWEN35_TOKENIZER_RUNTIME_OVERHEAD_BYTES,
    TokenizerSizing,
)
from invokeai.backend.model_manager.model_on_disk import read_safetensors_index
from invokeai.backend.model_manager.taxonomy import AnyModel, BaseModelType, ModelFormat, ModelType, SubModelType
from invokeai.backend.quantization.compute_report import packed_storage_line
from invokeai.backend.quantization.fp8_scaled import (
    FP8_WEIGHT_DTYPES,
    merge_layer_quantization_hints,
    parse_quantization_metadata,
    safetensors_backend,
    strip_layer_path_prefix,
)
from invokeai.backend.quantization.gguf.loaders import gguf_sd_loader, unpack_ggml_at_load
from invokeai.backend.quantization.single_file_checkpoint import SingleFileCheckpoint
from invokeai.backend.util.devices import TorchDevice
from invokeai.backend.util.state_dict_loading import log_unexpected_keys, reject_incomplete_load

if TYPE_CHECKING:
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

    from invokeai.backend.qwen3_5.qwen3_5_encoder import Qwen35Encoder


class _ZeroMLP(nn.Module):
    """Stands in for an MLP sub-block the checkpoint does not ship, so the layer adds nothing there."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(x)


def _run_layers_without_mlp_attention_only(model: "Qwen35Encoder", sd: dict[str, torch.Tensor], logger: Logger) -> None:
    """Let a file that ships a layer without its MLP sub-block load, for a caller that reads intermediate layers.

    Anima-3.8B's encoder ships its last layer that way (without the MLP's norm too), because nothing it was used for
    reads past that layer's attention. Such a layer gets an MLP that adds nothing, so it computes exactly what the file
    encodes instead of loading half-empty. A caller of the final norm runs every layer whole, so there a missing MLP
    stays a missing tensor.
    """
    for index, layer in enumerate(model.layers):
        if not any(key.startswith(f"layers.{index}.mlp.") for key in sd):
            layer.mlp = _ZeroMLP()
            layer.post_attention_layernorm = nn.Identity()
            logger.info(f"Qwen3.5 encoder: layer {index} ships without an MLP; running it attention-only.")


def _encoder_names(keys: Iterable[str], prefix: str, *, final_norm: bool) -> dict[str, str]:
    """The checkpoint keys `Qwen35Encoder` holds, mapped to its names for them.

    Everything else stays on disk: a multimodal export's vision tower, the LM head, the MTP head and,
    unless the final norm is read, whatever sits under `norm.*` -- in Anima-3.8B's
    `qwen35_4b.safetensors`, a 2560->1024 projection head that no encoder of it runs.
    """
    names: dict[str, str] = {}
    for key in keys:
        name = key[len(prefix) :]
        if key.startswith(prefix) and (
            name.startswith(("embed_tokens.", "layers.")) or (final_norm and name == "norm.weight")
        ):
            names[key] = name
    return names


def load_qwen3_5_text_encoder(
    loader: ModelLoader,
    files: Sequence[Path],
    text_config: "Qwen3_5TextConfig",
    *,
    final_norm: bool,
    keep_fp8: bool,
    what: str,
    model_dtype: Optional[torch.dtype] = None,
) -> "Qwen35Encoder":
    """Build a `Qwen35Encoder` from the language-model tensors of a safetensors file or of a model's shards.

    Nothing else is read, so a multimodal export's vision tower, an LM head and a multi-token-prediction
    head never reach RAM. A ComfyUI `int8_tensorwise` or nvfp4 build keeps its marked Linears packed,
    decoding per forward unless `int8_compute` or `nvfp4_compute` covers them. An fp8 build with `keep_fp8`
    keeps its Linears in fp8, always decoding per forward. The embedding, which is not a Linear, is widened
    on load.

    Args:
        loader: The calling loader; the load reserves room in its RAM cache.
        files: The safetensors file, or every shard of the model.
        text_config: The architecture to build.
        final_norm: Build and load the final norm, for a caller that reads the last hidden state. The
            checkpoint must then ship `norm.weight` and every layer whole.
        keep_fp8: Whether an fp8 checkpoint's Linear weights, raw or scaled, stay packed rather than
            widened: the calling loader's snapshotted storage decision. Kept for storage only: they are
            dequantized per forward, not multiplied in fp8.
        what: Names the checkpoint in errors and log lines.
        model_dtype: The calling loader's snapshotted dtype; direct callers may use the session default.
    """
    from invokeai.backend.qwen3_5.qwen3_5_encoder import Qwen35Encoder

    keys_by_file: dict[Path, list[str]] = {}
    metadata_by_file: list[dict[str, dict[str, object]]] = []
    for path in files:
        # Opening a shard for names and quantization entries would map it without the Windows commit check.
        header, metadata = read_safetensors_index(path)
        keys_by_file[path] = list(header)
        metadata_by_file.append(parse_quantization_metadata(metadata))
    all_keys = dict.fromkeys(key for keys in keys_by_file.values() for key in keys)
    prefix = qwen3_5_key_prefix(all_keys)
    if prefix is None:
        raise ValueError(f"{what} is not a Qwen3.5 language model checkpoint.")
    names = _encoder_names(all_keys, prefix, final_norm=final_norm)
    encoder_paths = {name.removesuffix(".weight") for name in names.values() if name.endswith(".weight")}
    header_layers: dict[str, dict[str, Any]] = {}
    for entries in metadata_by_file:
        # A header also names the layers of the parts that stay on disk.
        relevant_entries = {
            path: entry
            for path, entry in entries.items()
            if (path[len(prefix) :] if path.startswith(prefix) else path) in encoder_paths
        }
        for path, entry in strip_layer_path_prefix(relevant_entries, prefixes=(prefix,)).items():
            # Merged, so a shard without a precision hint cannot clear the one another shard gives.
            header_layers[path] = merge_layer_quantization_hints(path, header_layers.get(path, {}), entry)

    sd: dict[str, torch.Tensor] = {}
    mapped_storage_ids: set[int] = set()
    for path, keys in keys_by_file.items():
        backend = safetensors_backend(path)
        with safe_open(path, framework="pt", device="cpu", backend=backend) as f:
            for key in keys:
                if key in names:
                    sd[names[key]] = f.get_tensor(key)
                    if backend == "mmap":
                        mapped_storage_ids.add(sd[names[key]].untyped_storage().data_ptr())

    with accelerate.init_empty_weights():
        model = Qwen35Encoder(text_config, final_norm=final_norm)

    if not final_norm:
        _run_layers_without_mlp_attention_only(model, sd, loader._logger)

    if model_dtype is None:
        model_dtype = TorchDevice.choose_bfloat16_safe_dtype(TorchDevice.choose_torch_device())
    reserve = loader.ram_cache.memory_manager.admit_construction
    checkpoint = SingleFileCheckpoint.recover(
        sd,
        what="Qwen3.5",
        header_layers=header_layers,
        int8_in_header=False,
        int8=True,
        accept_int4=False,
        nvfp4=True,
        scaled_fp8=True,
        consumed_by=model,
        reserve=reserve,
    )

    def load(state_dict: dict[str, torch.Tensor]) -> None:
        result = model.load_state_dict(state_dict, strict=False, assign=True)
        log_unexpected_keys(what, result.unexpected_keys)
        reject_incomplete_load(model, what=what)

    installed = checkpoint.install(
        model,
        model_dtype,
        source_tensors_mapped=mapped_storage_ids,
        keep_fp8=keep_fp8,
        reserve=reserve,
        load=load,
        logger=loader._logger,
        skip_patterns=_model_declared_skip_patterns(model),
    )
    if installed.int8_marked:
        loader._logger.info(
            packed_storage_line(
                what,
                "int8",
                kept=len(installed.int8_layers),
                marked=installed.int8_marked,
                dtype=model_dtype,
                details=("int8_tensorwise checkpoint", "the embedding is widened on load"),
                decoded_reason="protected module paths",
            )
        )
    if installed.nvfp4_marked:
        loader._logger.info(f"{what}: kept {installed.nvfp4_packed} of {installed.nvfp4_marked} nvfp4 layer(s) packed.")
    # Storage only, as for the other encoders: the fp8 matmul quantizes the activations too, and one encoder pass per
    # prompt gains nothing from it while outliers in the activations cost conditioning accuracy.
    kept_fp8 = 0
    for module in model.modules():
        if isinstance(module, nn.Linear) and module.weight.dtype in FP8_WEIGHT_DTYPES:
            module._fp8_full_precision_matmul = True
            kept_fp8 += 1
    if kept_fp8:
        loader._logger.info(f"{what}: kept {kept_fp8} Linear weight(s) in float8, dequantized per forward.")
    return model.eval()


class _Qwen35SingleFileLoader(ModelLoader):
    """A single-file Qwen3.5 text encoder, with the vendored Qwen3.5 tokenizer."""

    CONFIG_CLASS: type[Qwen35Encoder_Checkpoint_Config] | type[Qwen35Encoder_GGUF_Config]

    def _tokenizer_sizing(
        self, config: AnyModelConfig, model_path: Path, submodel_type: Optional[SubModelType]
    ) -> TokenizerSizing | None:
        if submodel_type is SubModelType.Tokenizer:
            from invokeai.backend.qwen3_5.qwen3_5_encoder import (
                _TOKENIZER_DIR,
                load_bundled_qwen3_5_tokenizer,
            )

            if load_bundled_qwen3_5_tokenizer.cache_info().currsize:
                return TokenizerSizing(None, 0)
            return TokenizerSizing(_TOKENIZER_DIR, QWEN35_TOKENIZER_RUNTIME_OVERHEAD_BYTES)
        return super()._tokenizer_sizing(config, model_path, submodel_type)

    def _load_model(self, config: AnyModelConfig, submodel_type: Optional[SubModelType] = None) -> AnyModel:
        if not isinstance(config, self.CONFIG_CLASS):
            raise ValueError(f"Only {self.CONFIG_CLASS.__name__} models are supported here.")

        match submodel_type:
            case SubModelType.TextEncoder:
                return self._load_text_encoder(config)
            case SubModelType.Tokenizer:
                from invokeai.backend.qwen3_5.qwen3_5_encoder import load_bundled_qwen3_5_tokenizer

                # Single-file checkpoints ship no tokenizer. The vendored one serves the 4B and the 9B.
                return load_bundled_qwen3_5_tokenizer()

        raise ValueError(
            f"Only TextEncoder and Tokenizer submodels are supported. Received: {submodel_type.value if submodel_type else 'None'}"
        )

    def _load_text_encoder(self, config: Any) -> AnyModel:
        raise NotImplementedError


@ModelLoaderRegistry.register(base=BaseModelType.Any, type=ModelType.Qwen35Encoder, format=ModelFormat.Checkpoint)
class Qwen35EncoderCheckpointLoader(_Qwen35SingleFileLoader):
    """Loads a Qwen3.5 text encoder from a safetensors file."""

    CONFIG_CLASS = Qwen35Encoder_Checkpoint_Config
    _safetensors_readers = {SubModelType.TextEncoder: "auto"}
    _fp8_checkpoint_submodels = frozenset({SubModelType.TextEncoder})
    _encoder_fp8_storage = True

    def _load_text_encoder(self, config: Qwen35Encoder_Checkpoint_Config) -> AnyModel:
        from invokeai.backend.qwen3_5.qwen3_5_encoder import qwen3_5_text_config

        model_path = Path(config.path)
        keep_fp8, model_dtype = self._storage_format(config, SubModelType.TextEncoder)
        model = load_qwen3_5_text_encoder(
            self,
            [model_path],
            qwen3_5_text_config(config.variant),
            # MOSS-Image reads the 9B after its final norm. Anima-3.8B reads intermediate layers of the 4B,
            # and its checkpoint keeps a projection head under `norm.*` instead.
            final_norm=config.variant in QWEN3_5_FINAL_NORM_VARIANTS,
            keep_fp8=keep_fp8,
            what=f"Qwen3.5 encoder checkpoint {model_path.name}",
            model_dtype=model_dtype,
        )
        return self._apply_fp8_layerwise_casting(model, config, SubModelType.TextEncoder)


@ModelLoaderRegistry.register(base=BaseModelType.Any, type=ModelType.Qwen35Encoder, format=ModelFormat.GGUFQuantized)
class Qwen35EncoderGGUFLoader(_Qwen35SingleFileLoader):
    """Loads a Qwen3.5 text encoder from a llama.cpp GGUF. Its Linears stay packed, dequantizing per forward."""

    CONFIG_CLASS = Qwen35Encoder_GGUF_Config
    _bfloat16_safe = True

    def _load_text_encoder(self, config: Qwen35Encoder_GGUF_Config) -> AnyModel:
        from invokeai.backend.qwen3_5.llamacpp_gguf import (
            convert_llamacpp_qwen3_5,
            is_encoder_gguf_key,
            restore_output_head_order,
        )
        from invokeai.backend.qwen3_5.qwen3_5_encoder import Qwen35Encoder, qwen3_5_text_config

        model_path = Path(config.path)
        what = f"Qwen3.5 encoder GGUF {model_path.name}"
        text_config = qwen3_5_text_config(config.variant)
        final_norm = config.variant in QWEN3_5_FINAL_NORM_VARIANTS
        _, model_dtype = self._storage_format(config, SubModelType.TextEncoder)

        sd = gguf_sd_loader(
            model_path,
            compute_dtype=model_dtype,
            keep=lambda key: is_encoder_gguf_key(key, text_config.num_hidden_layers, final_norm=final_norm),
        )
        sd = convert_llamacpp_qwen3_5(sd, text_config)

        with accelerate.init_empty_weights():
            model = Qwen35Encoder(text_config, final_norm=final_norm)
        restore_output_head_order(model)
        if not final_norm:
            _run_layers_without_mlp_attention_only(model, sd, self._logger)

        unpack_ggml_at_load(
            sd, model, _model_declared_skip_patterns(model), self._ram_cache.memory_manager.admit_construction
        )
        result = model.load_state_dict(sd, strict=False, assign=True)
        log_unexpected_keys(what, result.unexpected_keys)
        reject_incomplete_load(model, what=what)
        return model.eval()
