from collections.abc import Callable
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Optional

from transformers import AutoProcessor, LlavaOnevisionForConditionalGeneration, ProcessorMixin

from invokeai.backend.model_manager.configs.factory import AnyModelConfig
from invokeai.backend.model_manager.load.load_default import ModelLoader
from invokeai.backend.model_manager.load.model_loader_registry import ModelLoaderRegistry
from invokeai.backend.model_manager.load.model_util import TOKENIZER_RUNTIME_OVERHEAD_BYTES, calc_tokenizer_size_by_fs
from invokeai.backend.model_manager.taxonomy import AnyModel, BaseModelType, ModelFormat, ModelType, SubModelType
from invokeai.backend.util.ram import model_load_oom_boundary


def load_llava_processor(
    path: Path,
    *,
    model_name: str,
    temporary_host_allocation: Callable[[Callable[[], int]], AbstractContextManager[None]],
) -> ProcessorMixin:
    """Build a request-local processor before placing the model on its execution device."""

    def estimate() -> int:
        # Use the standard tokenizer allowance as an estimate for OneVision's processor.
        # Its assets share the model folder, but the weights have their own load admission.
        return calc_tokenizer_size_by_fs(path, runtime_overhead_bytes=TOKENIZER_RUNTIME_OVERHEAD_BYTES)

    with model_load_oom_boundary(model_name), temporary_host_allocation(estimate):
        return AutoProcessor.from_pretrained(path, local_files_only=True)


@ModelLoaderRegistry.register(base=BaseModelType.Any, type=ModelType.LlavaOnevision, format=ModelFormat.Diffusers)
class LlavaOnevisionModelLoader(ModelLoader):
    """Class for loading LLaVA Onevision VLLM models."""

    def _load_model(
        self,
        config: AnyModelConfig,
        submodel_type: Optional[SubModelType] = None,
    ) -> AnyModel:
        if submodel_type is not None:
            raise ValueError("Unexpected submodel requested for LLaVA OneVision model.")

        model_path = Path(config.path)
        model = LlavaOnevisionForConditionalGeneration.from_pretrained(
            model_path, local_files_only=True, torch_dtype=self._torch_dtype
        )
        assert isinstance(model, LlavaOnevisionForConditionalGeneration)
        return model
