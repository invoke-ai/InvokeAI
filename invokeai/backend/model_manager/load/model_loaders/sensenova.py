"""Load native SenseNova models through InvokeAI's model cache."""

from pathlib import Path
from typing import Optional

import torch

from invokeai.backend.model_manager.configs.factory import AnyModelConfig
from invokeai.backend.model_manager.configs.main import Main_Diffusers_SenseNova_Config
from invokeai.backend.model_manager.load.fp8_capability import Unimplemented
from invokeai.backend.model_manager.load.load_default import ModelLoader
from invokeai.backend.model_manager.load.model_loader_registry import ModelLoaderRegistry
from invokeai.backend.model_manager.load.model_util import (
    TOKENIZER_RUNTIME_OVERHEAD_BYTES,
    TokenizerSizing,
)
from invokeai.backend.model_manager.taxonomy import AnyModel, BaseModelType, ModelFormat, ModelType, SubModelType


@ModelLoaderRegistry.register(
    base=BaseModelType.SenseNova,
    type=ModelType.Main,
    format=ModelFormat.Diffusers,
    fp8_storage=Unimplemented("SenseNova FP8 Storage has not been validated."),
)
class SenseNovaModelLoader(ModelLoader):
    """Load the unified model, tokenizer, vision tower and language head."""

    _fixed_dtype = torch.bfloat16

    def _tokenizer_sizing(
        self, config: AnyModelConfig, model_path: Path, submodel_type: Optional[SubModelType]
    ) -> TokenizerSizing | None:
        if submodel_type == SubModelType.Tokenizer:
            return TokenizerSizing(model_path, TOKENIZER_RUNTIME_OVERHEAD_BYTES)

        return super()._tokenizer_sizing(config, model_path, submodel_type)

    def get_size_fs(
        self, config: AnyModelConfig, model_path: Path, submodel_type: Optional[SubModelType] = None
    ) -> int:
        if submodel_type is SubModelType.VisionEncoder:
            from invokeai.backend.sensenova.checkpoint import get_sensenova_vision_encoder_size

            return get_sensenova_vision_encoder_size(model_path)

        if submodel_type is SubModelType.LanguageModelHead:
            from invokeai.backend.sensenova.checkpoint import get_sensenova_language_head_size

            return get_sensenova_language_head_size(model_path)

        if submodel_type in (SubModelType.SenseNovaUnderstanding, SubModelType.SenseNovaGeneration):
            from invokeai.backend.sensenova.checkpoint import get_sensenova_expert_size

            expert = "understanding" if submodel_type is SubModelType.SenseNovaUnderstanding else "generation"
            return get_sensenova_expert_size(model_path, expert)

        return super().get_size_fs(config, model_path, submodel_type)

    def _load_model(self, config: AnyModelConfig, submodel_type: Optional[SubModelType] = None) -> AnyModel:
        if not isinstance(config, Main_Diffusers_SenseNova_Config):
            raise ValueError("Expected a SenseNova model configuration.")

        path = Path(config.path)

        match submodel_type:
            case None:
                from invokeai.backend.sensenova.checkpoint import load_sensenova_checkpoint

                return load_sensenova_checkpoint(path)

            case SubModelType.SenseNovaUnderstanding | SubModelType.SenseNovaGeneration:
                from invokeai.backend.sensenova.checkpoint import load_sensenova_checkpoint

                expert = "understanding" if submodel_type is SubModelType.SenseNovaUnderstanding else "generation"
                return load_sensenova_checkpoint(path, expert=expert)

            case SubModelType.VisionEncoder:
                from invokeai.backend.sensenova.checkpoint import load_sensenova_vision_encoder

                return load_sensenova_vision_encoder(path)

            case SubModelType.LanguageModelHead:
                from invokeai.backend.sensenova.checkpoint import load_sensenova_language_head

                return load_sensenova_language_head(path)

            case SubModelType.Tokenizer:
                from transformers import AutoTokenizer

                from invokeai.backend.sensenova._vendor.configuration_neo_chat import NEOChatConfig

                hf_config = NEOChatConfig.from_pretrained(path, local_files_only=True)

                tokenizer = AutoTokenizer.from_pretrained(
                    path,
                    config=hf_config,
                    trust_remote_code=False,
                    local_files_only=True,
                )

                template = hf_config.template
                if not isinstance(template, str) or not template:
                    raise ValueError("SenseNova configuration requires a conversation template.")

                # Keep the checkpoint's template with its cached tokenizer so
                # prompt preparation does not need to load the model weights.
                tokenizer.init_kwargs["sensenova_template"] = template

                return tokenizer

        raise ValueError(f"Unsupported SenseNova submodel: {submodel_type}")
