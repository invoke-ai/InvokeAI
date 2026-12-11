"""Loader registrations for MiniMax-H3-Image (``MiniMaxAI/MiniMax-H3-Image``), the still-image model of the H3 family.

Two formats, both keyed on ``BaseModelType.MiniMaxH3Image``:

- The Modular Diffusers folder. Its components live in subfolders the modular index names (``transformer_diffusers``,
  ``vae_diffusers``) rather than in folders named after the submodel slot, so every path is resolved through the
  config's recorded ``submodels``. The transformer and VAE are diffusers' own classes (diffusers >= 0.43); the
  Qwen3-VL-32B conditioner, tokenizer and processor are the same as MiniMax H3 video's and share its loading code.
- Comfy-Org's AdaLN-pruned single-file transformer (bf16 or int8-convrot): transformer only.

The scheduler is a stateless config the denoise node constructs; it is never loaded.
"""

from pathlib import Path
from typing import Any, Optional

import torch

from invokeai.backend.model_manager.configs.factory import AnyModelConfig
from invokeai.backend.model_manager.configs.main import (
    Main_Checkpoint_MiniMaxH3Image_Config,
    Main_Diffusers_MiniMaxH3Image_Config,
)
from invokeai.backend.model_manager.load.fp8_capability import Unimplemented
from invokeai.backend.model_manager.load.load_default import ModelLoader, resolve_submodel_path
from invokeai.backend.model_manager.load.model_loader_registry import ModelLoaderRegistry
from invokeai.backend.model_manager.load.model_loaders._single_file_guards import (
    reject_float8_weights,
    reject_formats_declared_in_the_header,
)
from invokeai.backend.model_manager.load.model_loaders.minimax_h3 import (
    load_minimax_h3_text_submodel,
    raise_if_no_weight_shards,
)
from invokeai.backend.model_manager.load.model_loaders.minimax_h3_state_dict_utils import (
    minimax_h3_image_key_conversion,
)
from invokeai.backend.model_manager.load.model_util import (
    TOKENIZER_RUNTIME_OVERHEAD_BYTES,
    calc_tokenizer_size_by_fs,
)
from invokeai.backend.model_manager.taxonomy import (
    AnyModel,
    BaseModelType,
    ModelFormat,
    ModelType,
    SubModelType,
)
from invokeai.backend.quantization.fp8_scaled import load_safetensors_checkpoint, safetensors_backend
from invokeai.backend.util.devices import TorchDevice

_SUPPORTED_NOTE = "Only unquantized and Comfy 'int8_tensorwise' (int8/int8-convrot) single files are supported."

_NO_WEIGHTS_REMEDY = {
    "transformer": "In the MiniMax H3-Image model loader, select the single-file transformer to use with it.",
    "text encoder": "In the MiniMax H3-Image model loader, select the 32B text encoder to use with it.",
}


@ModelLoaderRegistry.register(
    base=BaseModelType.MiniMaxH3Image,
    type=ModelType.Main,
    format=ModelFormat.Diffusers,
    fp8_storage=Unimplemented(
        "the transformer aligns its inputs with the dtype of `proj_in`, `context_embedder` and the time embedder "
        "(`get_parameter_dtype`), so an fp8 weight would turn those inputs into fp8 before the cast hook widens it"
    ),
)
class MiniMaxH3ImageDiffusersModel(ModelLoader):
    """Loader for the MiniMax-H3-Image Modular Diffusers folder."""

    @staticmethod
    def _component_folder(config: AnyModelConfig, model_path: Path, submodel_type: SubModelType) -> Path:
        return resolve_submodel_path(config, submodel_type, model_path / submodel_type.value)

    def get_size_fs(
        self, config: AnyModelConfig, model_path: Path, submodel_type: Optional[SubModelType] = None
    ) -> int:
        if submodel_type in (SubModelType.Tokenizer, SubModelType.Processor):
            folder = self._component_folder(config, model_path, submodel_type)
            return calc_tokenizer_size_by_fs(model_path, folder.relative_to(model_path).as_posix())
        return super().get_size_fs(config, model_path, submodel_type)

    def _get_host_bytes_needed(
        self, config: AnyModelConfig, model_path: Path, submodel_type: Optional[SubModelType] = None
    ) -> int | None:
        if submodel_type in (SubModelType.Tokenizer, SubModelType.Processor):
            folder = self._component_folder(config, model_path, submodel_type)
            return calc_tokenizer_size_by_fs(
                model_path,
                folder.relative_to(model_path).as_posix(),
                runtime_overhead_bytes=TOKENIZER_RUNTIME_OVERHEAD_BYTES,
            )
        return super()._get_host_bytes_needed(config, model_path, submodel_type)

    def _load_model(
        self,
        config: AnyModelConfig,
        submodel_type: Optional[SubModelType] = None,
    ) -> AnyModel:
        if not isinstance(config, Main_Diffusers_MiniMaxH3Image_Config):
            raise ValueError(f"Unexpected config type {type(config).__name__} for a MiniMax-H3-Image loader.")
        if submodel_type is None:
            raise Exception("A submodel type must be provided when loading MiniMax-H3-Image main models.")

        submodel_path = self._component_folder(config, Path(config.path), submodel_type)

        target_device = TorchDevice.choose_torch_device()
        dtype = TorchDevice.choose_bfloat16_safe_dtype(target_device)

        text_submodel = load_minimax_h3_text_submodel(
            submodel_type, submodel_path, dtype, no_weights_remedy=_NO_WEIGHTS_REMEDY["text encoder"]
        )
        if text_submodel is not None:
            return text_submodel

        match submodel_type:
            case SubModelType.Transformer:
                raise_if_no_weight_shards(submodel_path, "transformer", _NO_WEIGHTS_REMEDY["transformer"])

                from diffusers import MiniMaxH3ImageTransformer2DModel

                return MiniMaxH3ImageTransformer2DModel.from_pretrained(
                    submodel_path, torch_dtype=dtype, local_files_only=True
                )
            case SubModelType.VAE:
                from diffusers import AutoencoderKLMiniMaxH3Image

                from invokeai.backend.minimax_h3.rocm_causal_conv3d import patch_minimax_h3_causal_conv3d_for_rocm

                # The convolutional encoder hits MIOpen's conv3d fallback on ROCm like the video VAE does.
                patch_minimax_h3_causal_conv3d_for_rocm()
                # `_keep_in_fp32_modules` (the encoder, norms and `quant_conv`) survives `torch_dtype`.
                return AutoencoderKLMiniMaxH3Image.from_pretrained(
                    submodel_path, torch_dtype=dtype, local_files_only=True
                )
            case _:
                raise ValueError(f"Unsupported submodel type {submodel_type} for MiniMax-H3-Image models.")


@ModelLoaderRegistry.register(
    base=BaseModelType.MiniMaxH3Image,
    type=ModelType.Main,
    format=ModelFormat.Checkpoint,
    fp8_storage=Unimplemented(
        "the same mixed-precision islands as the diffusers path, and the int8-convrot build additionally "
        "keeps packed int8 linears resident"
    ),
)
class MiniMaxH3ImageCheckpointModel(ModelLoader):
    """Loader for MiniMax-H3-Image single-file transformers (Comfy-Org's AdaLN-pruned bf16 / int8-convrot files).

    The file holds ONLY the transformer. Quantized linears keep their int8 weights and per-channel scales resident
    (``Int8ConvrotLinear`` dequantizes and derotates per forward call).
    """

    def _load_model(
        self,
        config: AnyModelConfig,
        submodel_type: Optional[SubModelType] = None,
    ) -> AnyModel:
        if not isinstance(config, Main_Checkpoint_MiniMaxH3Image_Config):
            raise ValueError(
                f"Unexpected config type {type(config).__name__} for a MiniMax-H3-Image checkpoint loader."
            )
        if submodel_type is not SubModelType.Transformer:
            raise ValueError(
                "MiniMax-H3-Image single-file checkpoints contain only the transformer. Select the text encoder, "
                "tokenizer, processor and VAE from an installed MiniMax-H3-Image folder in the model loader. "
                f"Received: {submodel_type.value if submodel_type else 'None'}"
            )
        return self._load_transformer_from_singlefile(config)

    def _load_transformer_from_singlefile(self, config: Main_Checkpoint_MiniMaxH3Image_Config) -> AnyModel:
        import accelerate

        from invokeai.backend.minimax_h3.adaln_curves import set_curve_modulation_dtype
        from invokeai.backend.minimax_h3_image.transformer_pruned import (
            MiniMaxH3ImagePrunedTransformer2DModel,
            minimax_h3_image_pruned_params,
        )
        from invokeai.backend.quantization.fp8_scaled import parse_quantization_metadata, read_safetensors_metadata
        from invokeai.backend.quantization.int8_convrot import INT8_TENSORWISE_FORMAT
        from invokeai.backend.quantization.single_file_checkpoint import SingleFileCheckpoint

        model_path = Path(config.path)
        model_dtype = TorchDevice.choose_bfloat16_safe_dtype(TorchDevice.choose_torch_device())

        reject_formats_declared_in_the_header(
            model_path, "MiniMax-H3-Image checkpoint", self._logger, {INT8_TENSORWISE_FORMAT}, _SUPPORTED_NOTE
        )
        source_tensors_mapped = safetensors_backend(model_path) == "mmap"
        sd = load_safetensors_checkpoint(model_path)
        reject_float8_weights(sd, "MiniMax-H3-Image checkpoint", model_path, _SUPPORTED_NOTE)
        # The conversion drops the rope table, whose length is the only trace of `rope_freq_dim`.
        rope_freq_dim = sd["rope.inv_freq"].shape[0] if "rope.inv_freq" in sd else 16

        checkpoint = SingleFileCheckpoint.recover(
            sd,
            what="MiniMax-H3-Image",
            header_layers=parse_quantization_metadata(read_safetensors_metadata(model_path, self._logger)),
            int8_in_header=False,
            int8=True,
            accept_int4=False,
            nvfp4=False,
            scaled_fp8=False,
            convert=minimax_h3_image_key_conversion(),
            reserve=self._ram_cache.make_room,
        )

        with accelerate.init_empty_weights():
            model = MiniMaxH3ImagePrunedTransformer2DModel(
                **minimax_h3_image_pruned_params(checkpoint.state_dict, rope_freq_dim)
            )

        # The class keeps these in float32 (the AdaLN projections are stored f16 but run float32, and `torch.lerp`
        # refuses a bf16 curve table against a float32 weight). A cast to the compute dtype would round them, so
        # they are set aside before the install and put back, widened, just before the load.
        fp32_islands = {
            key: tensor
            for key, tensor in checkpoint.state_dict.items()
            if tensor.is_floating_point()
            and key.rsplit(".", 1)[0] not in checkpoint.int8_layers
            and any(pattern in key for pattern in model._keep_in_fp32_modules)
        }
        for key in fp32_islands:
            del checkpoint.state_dict[key]

        def load(state_dict: dict[str, Any]) -> None:
            state_dict.update({key: tensor.to(torch.float32) for key, tensor in fp32_islands.items()})
            model.load_state_dict(state_dict, strict=True, assign=True)

        installed = checkpoint.install(
            model,
            model_dtype,
            keep_fp8=False,
            reserve=self._ram_cache.make_room,
            load=load,
            logger=self._logger,
            skip_patterns=(),
            source_tensors_mapped=source_tensors_mapped,
        )
        if installed.int8_marked:
            self._logger.info(
                f"MiniMax-H3-Image: kept {len(installed.int8_layers)} layer(s) in int8 (dequantized per forward)"
            )

        # Match the modulation dtype to the LOADED block stack, read off a norm weight: a linear may be an
        # `Int8ConvrotLinear`, whose `weight` is int8.
        set_curve_modulation_dtype(model, model.transformer_blocks[0].norm1.weight.dtype)
        return model
