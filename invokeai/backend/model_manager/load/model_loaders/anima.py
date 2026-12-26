"""Class for Anima model loading in InvokeAI."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Optional

import accelerate
import torch

from invokeai.backend.anima.checkpoint_layout import (
    ANIMA_KEY_PREFIXES,
    anima_transformer_config,
    filter_non_model_keys,
    strip_anima_bundle_prefix,
)
from invokeai.backend.model_manager.checkpoint_prefix import CheckpointPrefix
from invokeai.backend.model_manager.configs.base import Checkpoint_Config_Base
from invokeai.backend.model_manager.configs.controlnet import ControlNet_Checkpoint_Anima_Config
from invokeai.backend.model_manager.configs.factory import AnyModelConfig
from invokeai.backend.model_manager.configs.ip_adapter import IPAdapter_Checkpoint_Anima_Config
from invokeai.backend.model_manager.configs.main import (
    ANIMA_V2_CONNECTOR_KEY_PREFIX,
    Main_Checkpoint_Anima_Config,
    Main_GGUF_Anima_Config,
)
from invokeai.backend.model_manager.load.fp8_capability import NotApplicable
from invokeai.backend.model_manager.load.load_default import ModelLoader, _model_declared_skip_patterns
from invokeai.backend.model_manager.load.model_loader_registry import ModelLoaderRegistry
from invokeai.backend.model_manager.model_on_disk import read_safetensors_header, safetensors_payload_bytes
from invokeai.backend.model_manager.taxonomy import (
    AnyModel,
    BaseModelType,
    ModelFormat,
    ModelType,
    SubModelType,
)
from invokeai.backend.quantization.compute_report import packed_storage_line
from invokeai.backend.quantization.fp8_scaled import (
    full_precision_hints_respected,
    load_safetensors_checkpoint,
    parse_quantization_metadata,
    read_safetensors_metadata,
    reject_quantized_side_channel,
    safetensors_backend,
    strip_layer_path_prefix,
)
from invokeai.backend.quantization.gguf.loaders import gguf_sd_loader, gguf_tensor_bytes, unpack_ggml_at_load
from invokeai.backend.quantization.single_file_checkpoint import SingleFileCheckpoint
from invokeai.backend.util.devices import TorchDevice
from invokeai.backend.util.logging import InvokeAILogger
from invokeai.backend.util.state_dict_loading import (
    load_state_dict_ignoring_extras,
    log_unexpected_keys,
    reject_incomplete_load,
)

logger = InvokeAILogger.get_logger(__name__)


def _transformer_entries(entries: dict) -> dict:
    return filter_non_model_keys(strip_anima_bundle_prefix(entries))


@ModelLoaderRegistry.register(base=BaseModelType.Anima, type=ModelType.Main, format=ModelFormat.Checkpoint)
class AnimaCheckpointModel(ModelLoader):
    """Class to load Anima transformer models from single-file checkpoints.

    The Anima checkpoint contains both the MiniTrainDIT backbone and the LLM Adapter
    under a shared `net.` prefix. The loader strips this prefix and instantiates
    the AnimaTransformer model with the correct architecture parameters.
    """

    _safetensors_readers = {SubModelType.Transformer: "auto"}

    def get_size_fs(
        self, config: AnyModelConfig, model_path: Path, submodel_type: Optional[SubModelType] = None
    ) -> int:
        if submodel_type is SubModelType.Transformer and model_path.suffix.lower() != ".gguf":
            return safetensors_payload_bytes(model_path, _transformer_entries(read_safetensors_header(model_path)))
        return super().get_size_fs(config, model_path, submodel_type)

    _fp8_checkpoint_submodels = frozenset({SubModelType.Transformer})

    def _select_model_dtype(
        self, config: AnyModelConfig, submodel_type: Optional[SubModelType], device: torch.device
    ) -> torch.dtype:
        return TorchDevice.choose_anima_inference_dtype(device)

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

    def _load_from_singlefile(
        self,
        config: AnyModelConfig,
    ) -> AnyModel:
        from invokeai.backend.anima.anima_transformer import AnimaTransformer
        from invokeai.backend.anima.semantic_connector import AnimaSemanticConnectorConfig

        if not isinstance(config, Main_Checkpoint_Anima_Config):
            raise TypeError(
                f"Expected Main_Checkpoint_Anima_Config, got {type(config).__name__}. "
                "Model configuration type mismatch."
            )
        model_path = Path(config.path)
        # Releases before `Main_GGUF_Anima_Config` identified GGUF builds as checkpoints, and their records
        # still say so. Read as safetensors, such a file fails on a header error that names neither cause.
        if model_path.suffix.lower() == ".gguf":
            raise ValueError(
                f"{model_path.name} is a GGUF file recorded as an Anima checkpoint by an earlier release. "
                "Use 'Re-identify model' in the Model Manager to load it as a GGUF model."
            )
        source_tensors_mapped = safetensors_backend(model_path) == "mmap"

        # Only the transformer's tensors are read: an all-in-one's bundled VAE and text encoder, and the runtime-derived
        # buffers and exporter metadata that aren't model weights, are dropped by name before any payload is read.
        sd = load_safetensors_checkpoint(
            model_path,
            select=_transformer_entries,
        )

        # Strip the transformer-key prefix (`net.` or bundled `model.diffusion_model.`).
        sd = strip_anima_bundle_prefix(sd)

        _keep, model_dtype = self._storage_format(config, SubModelType.Transformer)

        metadata = read_safetensors_metadata(model_path, logger)
        # Anima-2.9B ships an `int8_tensorwise` build beside its bf16 one, its markers per tensor. The header names
        # layers in the checkpoint's own scheme -- `net.`-prefixed on every Anima redistribution measured -- while the
        # scales are read after `strip_anima_bundle_prefix`; unstripped, its per-layer flags would match nothing. No key
        # conversion: Anima keeps `q_proj`/`k_proj`/`v_proj` separate, so a sibling scale travels with its weight.
        checkpoint = SingleFileCheckpoint.recover(
            sd,
            what="Anima",
            header_layers=strip_layer_path_prefix(parse_quantization_metadata(metadata)),
            int8_in_header=False,
            int8=True,
            accept_int4=False,
            nvfp4=False,
            scaled_fp8=True,
            reserve=self._ram_cache.memory_manager.admit_construction,
        )
        keep_fp8 = self._keep_fp8_weights(config, SubModelType.Transformer)

        # Anima-3.8B bundles a semantic connector whose hyperparameters live in the header. Without
        # it in the model the connector's tensors would fall to `strict=False` and the 52-block DiT
        # would generate from the native adapter alone, which its new blocks were not trained on.
        semantic_connector = None
        if any(key.startswith(ANIMA_V2_CONNECTOR_KEY_PREFIX) for key in checkpoint.state_dict):
            semantic_connector = AnimaSemanticConnectorConfig.from_metadata(metadata)

        # Build at the checkpoint's own depth: 28 blocks for the official release, more for the
        # depth-expanded finetunes (Anima-2.9B: 40, Anima-3.8B: 52).
        with accelerate.init_empty_weights():
            model = AnimaTransformer(
                **anima_transformer_config(checkpoint.state_dict), semantic_connector=semantic_connector
            )
        if semantic_connector is not None:
            logger.info(f"Anima: {len(model.blocks)}-block transformer with a bundled Qwen3.5 semantic connector")

        def load(state_dict: dict[str, Any]) -> None:
            load_result = model.load_state_dict(state_dict, assign=True, strict=False)
            log_unexpected_keys("Anima transformer checkpoint", load_result.unexpected_keys)
            # AnimaTransformer's only buffers are non-persistent, so `missing_keys` cannot see an unfilled tensor.
            reject_incomplete_load(model, what="Anima transformer checkpoint")

        installed = checkpoint.install(
            model,
            model_dtype,
            keep_fp8=keep_fp8,
            reserve=self._ram_cache.memory_manager.admit_construction,
            load=load,
            logger=logger,
            skip_patterns=_model_declared_skip_patterns(model),
            source_tensors_mapped=source_tensors_mapped,
        )

        if installed.int8_marked:
            logger.info(
                packed_storage_line(
                    "Anima",
                    "int8",
                    kept=len(installed.int8_layers),
                    marked=installed.int8_marked,
                    dtype=model_dtype,
                    details=("int8_tensorwise checkpoint",),
                    decoded_reason="protected module paths",
                )
            )
        fp8_layers = installed.fp8_layers
        if fp8_layers:
            logger.info(
                f"Anima: kept {installed.fp8_attached} layer(s) in fp8 (scaled fp8 checkpoint, kept for "
                f"{self._fp8_kept_reason()})"
            )
            marked = sum(1 for layer in fp8_layers.values() if layer.full_precision_matmul)
            if marked and full_precision_hints_respected():
                logger.info(
                    f"Anima: {marked} of {len(fp8_layers)} layer(s) are marked full_precision_matrix_mult "
                    "and will dequantize per forward."
                )
        elif installed.fp8_kept:
            logger.info(f"Anima: kept {installed.fp8_kept} raw fp8 weight(s) quantized ({self._fp8_kept_reason()}).")

        # Without this the `fp8_storage` toggle is shown for Anima models but does nothing. The cast bails out on its
        # own where something stayed quantized; AnimaTransformer is a plain nn.Module, so it takes the hook-based path.
        model = self._apply_fp8_layerwise_casting(model, config, SubModelType.Transformer)
        return model


@ModelLoaderRegistry.register(base=BaseModelType.Anima, type=ModelType.Main, format=ModelFormat.GGUFQuantized)
class AnimaGGUFModel(ModelLoader):
    """Loads an Anima transformer from a GGUF file.

    The community builds use the checkpoints' wrappers -- bare keys (ComfyUI-GGUF), `net.`, and
    stable-diffusion.cpp's all-in-one `model.diffusion_model.`, which bundles a Qwen3 text encoder and a VAE
    beside the transformer. Those two are skipped before their data is read: the model loader node supplies
    both, as for a checkpoint. The Linear weights stay packed and dequantize per forward; what the model reads
    outside a matmul (the norms, the LLM adapter's token embedding), the modules it declares precision-sensitive
    and what is not quantized at all are unpacked here (see `unpack_ggml_at_load`).

    No `fp8_storage` declaration: FP8 Storage is refused for every quantized format by rule.
    """

    def get_size_fs(
        self, config: AnyModelConfig, model_path: Path, submodel_type: Optional[SubModelType] = None
    ) -> int:
        """The bytes of the transformer's tensors: an all-in-one's encoder and VAE are never read."""
        sizes = gguf_tensor_bytes(model_path)
        prefix = _transformer_prefix(sizes)
        return sum(size for name, size in sizes.items() if name.startswith(prefix.prefix))

    def _load_model(
        self,
        config: AnyModelConfig,
        submodel_type: Optional[SubModelType] = None,
    ) -> AnyModel:
        from invokeai.backend.anima.anima_transformer import AnimaTransformer

        if not isinstance(config, Main_GGUF_Anima_Config):
            raise TypeError(f"Expected Main_GGUF_Anima_Config, got {type(config).__name__}.")
        if submodel_type is not SubModelType.Transformer:
            raise ValueError(
                "An Anima GGUF holds only the transformer. "
                f"Received: {submodel_type.value if submodel_type else 'None'}"
            )

        path = Path(config.path)
        compute_dtype = TorchDevice.choose_anima_inference_dtype(TorchDevice.choose_torch_device())

        # The wrapper is read off the header before any data, so that only the transformer's tensors are copied
        # out of the file: an all-in-one's encoder and VAE would cost their size in RAM to be dropped.
        prefix = _transformer_prefix(gguf_tensor_bytes(path))
        keep = (lambda name: name.startswith(prefix.prefix)) if prefix.prefix else None
        sd = filter_non_model_keys(prefix.strip(gguf_sd_loader(path, compute_dtype, keep=keep)))

        with accelerate.init_empty_weights():
            model = AnimaTransformer(**anima_transformer_config(sd))

        unpacked = unpack_ggml_at_load(
            sd, model, _model_declared_skip_patterns(model), self._ram_cache.memory_manager.admit_construction
        )
        load_state_dict_ignoring_extras(model, sd, source="Anima GGUF transformer", assign=True, allow_missing=True)
        # The model's only buffers are non-persistent, so `missing_keys` cannot see an unfilled tensor; this can.
        reject_incomplete_load(model, what="Anima GGUF transformer")

        self._logger.info(
            f"Anima: loaded a {len(model.blocks)}-block GGUF transformer, {unpacked} unquantized or non-Linear "
            "tensor(s) unpacked at load, the remaining Linear weights kept packed"
        )
        return model


def _transformer_prefix(tensor_names: Mapping[str, Any]) -> CheckpointPrefix:
    """The wrapper an Anima GGUF's transformer tensors sit under, read off the names alone."""
    return CheckpointPrefix.detect(tensor_names, ANIMA_KEY_PREFIXES)


@ModelLoaderRegistry.register(
    base=BaseModelType.Anima,
    type=ModelType.ControlNet,
    format=ModelFormat.Checkpoint,
    fp8_storage=NotApplicable(
        "an LLLite adapter is 8-66 MB (every one in the starter catalog), so the saving is tens of "
        "megabytes bought with an upcast on each of its per-Linear modules, every forward"
    ),
)
class AnimaControlNetLLLiteModel(ModelLoader):
    """Class to load Anima ControlNet-LLLite adapter models from safetensors checkpoints.

    LLLite adapters are standalone files holding a shared conditioning trunk
    (lllite_conditioning1) plus tiny per-Linear modules (lllite_dit_blocks_*).
    Hyperparameters are stored in the safetensors metadata (`lllite.*` keys) with
    state-dict-shape fallbacks.
    """

    def _load_model(
        self,
        config: AnyModelConfig,
        submodel_type: Optional[SubModelType] = None,
    ) -> AnyModel:
        from safetensors import safe_open
        from safetensors.torch import load_file

        from invokeai.backend.anima.control_net_lllite import AnimaControlNetLLLite

        if not isinstance(config, ControlNet_Checkpoint_Anima_Config):
            raise ValueError("Only ControlNet_Checkpoint_Anima_Config models are supported here.")

        # ControlNet type models don't use submodel_type - load the adapter directly
        model_path = Path(config.path)

        sd = load_file(model_path)
        reject_quantized_side_channel(sd, f"Anima ControlNet checkpoint {model_path.name}")
        with safe_open(model_path, framework="pt", device="cpu") as f:
            metadata = f.metadata()

        model = AnimaControlNetLLLite.from_state_dict(sd, metadata)

        target_device = TorchDevice.choose_torch_device()
        model_dtype = TorchDevice.choose_anima_inference_dtype(target_device)
        model.to(dtype=model_dtype)

        return model


@ModelLoaderRegistry.register(base=BaseModelType.Anima, type=ModelType.IPAdapter, format=ModelFormat.Checkpoint)
class AnimaIPAdapterModelLoader(ModelLoader):
    """Loads the SigLIP2 Anima IP-Adapter's per-block image K/V projections and gates; denoise loads its bundled LoRA
    with `load_anima_ip_adapter_lora`."""

    def _load_model(
        self,
        config: AnyModelConfig,
        submodel_type: Optional[SubModelType] = None,
    ) -> AnyModel:
        from safetensors import safe_open
        from safetensors.torch import load_file

        from invokeai.backend.anima.ip_adapter import AnimaIPAdapter

        if not isinstance(config, IPAdapter_Checkpoint_Anima_Config):
            raise ValueError("Only IPAdapter_Checkpoint_Anima_Config models are supported here.")

        model_path = Path(config.path)
        sd = load_file(model_path)
        reject_quantized_side_channel(sd, f"Anima IP-Adapter checkpoint {model_path.name}")
        with safe_open(model_path, framework="pt", device="cpu") as f:
            metadata = f.metadata()

        model = AnimaIPAdapter.from_state_dict(sd, metadata)
        model.to(dtype=TorchDevice.choose_anima_inference_dtype(TorchDevice.choose_torch_device()))
        return model
