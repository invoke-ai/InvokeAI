# Modified by InvokeAI: adapt package imports and exports and omit unused auto-registration.
# See ../NOTICE.md for upstream provenance and local modifications.

from __future__ import annotations

from invokeai.backend.sensenova._vendor.configuration_neo_chat import NEOChatConfig, NEOLLMConfig
from invokeai.backend.sensenova._vendor.configuration_neo_vit import NEOVisionConfig
from invokeai.backend.sensenova._vendor.modeling_neo_chat import NEOChatModel
from invokeai.backend.sensenova._vendor.modeling_neo_vit import NEOVisionModel
from invokeai.backend.sensenova._vendor.modeling_qwen3 import (
    _HAS_FLASH_ATTN as has_flash_attn,
)
from invokeai.backend.sensenova._vendor.modeling_qwen3 import (
    Qwen3ForCausalLM,
    effective_attn_backend,
    get_attn_backend,
    set_attn_backend,
)

__all__ = [
    "NEOChatConfig",
    "NEOLLMConfig",
    "NEOVisionConfig",
    "NEOChatModel",
    "NEOVisionModel",
    "Qwen3ForCausalLM",
    "set_attn_backend",
    "get_attn_backend",
    "effective_attn_backend",
    "has_flash_attn",
]
