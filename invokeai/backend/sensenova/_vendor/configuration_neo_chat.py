import copy

# Modified by InvokeAI: retain only the dense Qwen3 configuration.
from transformers import Qwen3Config
from transformers.configuration_utils import PretrainedConfig
from transformers.utils import logging

from invokeai.backend.sensenova._vendor.configuration_neo_vit import NEOVisionConfig

logger = logging.get_logger(__name__)


def _restore_legacy_rope_theta(config) -> None:
    """Expose the v4 rope attribute expected by the vendored model code."""
    if hasattr(config, "rope_theta"):
        return
    rope_parameters = getattr(config, "rope_parameters", None) or {}
    config.rope_theta = float(rope_parameters.get("rope_theta", 10000.0))


class NEOLLMConfig(Qwen3Config):
    """Config for the dense Qwen3 backbone used by NEO-Unify.

    Extends ``Qwen3Config`` with two extra rope knobs used by the spatial
    (height/width) rotary axes that are layered on top of the temporal one.
    """

    def __init__(self, rope_theta_hw=10000.0, max_position_embeddings_hw=10000, **kwargs):
        super().__init__(**kwargs)
        _restore_legacy_rope_theta(self)
        self.rope_theta_hw = rope_theta_hw
        self.max_position_embeddings_hw = max_position_embeddings_hw


def _is_moe_llm_config(llm_config) -> bool:
    """Detect whether an ``llm_config`` (dict or object) targets a MoE backbone.

    Order of checks: explicit ``model_type``, ``architectures`` entry that
    contains ``MoE/MoeForCausalLM``, or presence of MoE-specific keys
    (``num_experts``).
    """
    if isinstance(llm_config, dict):
        model_type = llm_config.get("model_type", "")
        archs = llm_config.get("architectures") or []
        num_experts = llm_config.get("num_experts", 0)
    else:
        model_type = getattr(llm_config, "model_type", "")
        archs = getattr(llm_config, "architectures", None) or []
        num_experts = getattr(llm_config, "num_experts", 0)

    if isinstance(model_type, str) and "moe" in model_type.lower():
        return True
    for arch in archs:
        arch_str = str(arch)
        if "Moe" in arch_str or "MoE" in arch_str:
            return True
    return bool(num_experts) and int(num_experts) > 1


def _build_llm_config(llm_config):
    """Build the supported dense Qwen3 configuration."""
    if _is_moe_llm_config(llm_config):
        raise ValueError("SenseNova requires a dense Qwen3 backbone.")

    if isinstance(llm_config, dict):
        return NEOLLMConfig(**llm_config)
    return llm_config


class NEOChatConfig(PretrainedConfig):
    model_type = 'neo_chat'
    is_composition = True

    def __init__(
        self,
        vision_config=None,
        llm_config=None,
        use_backbone_lora=0,
        use_llm_lora=0,
        downsample_ratio=0.5,
        template=None,
        **kwargs,
    ):
        super().__init__(**kwargs)

        if vision_config is None:
            vision_config = {'architectures': ['NEOVisionModel']}
            logger.info('vision_config is None. Initializing the NEOVisionConfig with default values.')

        if llm_config is None:
            llm_config = {'architectures': ['Qwen3ForCausalLM']}
            logger.info('llm_config is None. Initializing the LlamaConfig config with default values (`LlamaConfig`).')
        assert 'architectures' in llm_config, "Should specify architecture in llm_config"

        if isinstance(vision_config, dict):
            self.vision_config = NEOVisionConfig(**vision_config)
        else:
            self.vision_config = vision_config

        self.llm_config = _build_llm_config(llm_config)

        self.use_backbone_lora = use_backbone_lora
        self.use_llm_lora = use_llm_lora
        self.downsample_ratio = downsample_ratio
        self.template = template
        self.tie_word_embeddings = self.llm_config.tie_word_embeddings

    def to_dict(self):
        """
        Serializes this instance to a Python dictionary. Override the default [`~PretrainedConfig.to_dict`].

        Returns:
            `Dict[str, any]`: Dictionary of all the attributes that make up this configuration instance,
        """
        output = copy.deepcopy(self.__dict__)
        output['vision_config'] = self.vision_config.to_dict()
        output['llm_config'] = self.llm_config.to_dict()
        output['model_type'] = self.__class__.model_type
        output['use_backbone_lora'] = self.use_backbone_lora
        output['use_llm_lora'] = self.use_llm_lora
        output['downsample_ratio'] = self.downsample_ratio
        output['template'] = self.template

        return output
