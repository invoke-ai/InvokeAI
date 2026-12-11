"""External starter models must not advertise capabilities the generic external node can't accept.

The frontend wires graph edges from model capabilities (e.g. a `negative_prompt` edge when
`supports_negative_prompt` is true). If the node has no such field, every generation fails graph validation.
"""

import pytest

from invokeai.app.invocations.external_image_generation import ExternalImageGenerationInvocation
from tests.fixtures.external_catalog import CATALOG_STARTERS

EXTERNAL_STARTERS = [m for m in CATALOG_STARTERS if m.source.startswith("external://") and m.capabilities is not None]


@pytest.mark.parametrize("starter", EXTERNAL_STARTERS, ids=lambda m: m.source)
def test_negative_prompt_capability_matches_invocation_fields(starter) -> None:
    if starter.capabilities.supports_negative_prompt:
        assert "negative_prompt" in ExternalImageGenerationInvocation.model_fields, (
            f"{starter.source} advertises negative prompts but the external node has no negative_prompt field"
        )
