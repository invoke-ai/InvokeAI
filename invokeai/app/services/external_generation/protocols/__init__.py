from invokeai.app.services.external_generation.protocols.atlas_predictions import AtlasPredictionsProtocol
from invokeai.app.services.external_generation.protocols.base import ExternalProtocol, ExternalProtocolProfile
from invokeai.app.services.external_generation.protocols.dashscope import DashScopeProtocol
from invokeai.app.services.external_generation.protocols.gemini_generate_content import GeminiGenerateContentProtocol
from invokeai.app.services.external_generation.protocols.minimax import MiniMaxImagesProtocol
from invokeai.app.services.external_generation.protocols.openai_images import OpenAIImagesProtocol
from invokeai.app.services.external_generation.protocols.seedream import SeedreamProtocol

PROTOCOLS: dict[str, type[ExternalProtocol]] = {
    protocol.protocol_id: protocol
    for protocol in (
        AtlasPredictionsProtocol,
        DashScopeProtocol,
        GeminiGenerateContentProtocol,
        MiniMaxImagesProtocol,
        OpenAIImagesProtocol,
        SeedreamProtocol,
    )
}

__all__ = [
    "PROTOCOLS",
    "AtlasPredictionsProtocol",
    "DashScopeProtocol",
    "ExternalProtocol",
    "ExternalProtocolProfile",
    "GeminiGenerateContentProtocol",
    "MiniMaxImagesProtocol",
    "OpenAIImagesProtocol",
    "SeedreamProtocol",
]
