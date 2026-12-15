from unittest.mock import MagicMock

import pytest

from invokeai.app.invocations.fields import StylePresetField
from invokeai.app.invocations.prompt_template import PromptTemplateInvocation
from invokeai.app.services.style_preset_records.style_preset_records_common import PresetData


def _render(template: str, prompt: str) -> tuple[str, str]:
    context = MagicMock()
    context._services.style_preset_records.get.return_value.preset_data = PresetData(
        positive_prompt=template, negative_prompt=template
    )
    output = PromptTemplateInvocation(
        style_preset=StylePresetField(style_preset_id="preset"),
        positive_prompt=prompt,
        negative_prompt=prompt,
    ).invoke(context)
    return output.positive_prompt, output.negative_prompt


@pytest.mark.parametrize(
    ("template", "prompt", "expected"),
    [
        ("{prompt}, cinematic", "a fox", "a fox, cinematic"),
        # Like Generate: a template without {prompt} follows the prompt instead of replacing it.
        ("cinematic photo, film grain", "a fox", "a fox cinematic photo, film grain"),
        # Like Generate: only the first {prompt} is replaced.
        ("{prompt}, detailed. Close-up of {prompt}", "a fox", "a fox, detailed. Close-up of {prompt}"),
        # An empty side adds no stray space.
        ("cinematic", "", "cinematic"),
        ("", "a fox", "a fox"),
        # The prompt is inserted literally.
        ("{prompt}", r"C:\new \1 {prompt} $1", r"C:\new \1 {prompt} $1"),
    ],
)
def test_prompt_template_keeps_the_prompt_like_generate(template: str, prompt: str, expected: str) -> None:
    assert _render(template, prompt) == (expected, expected)
