"""When a name, folder or header value says "Ideogram 4.6", and when it only has the same digits."""

import pytest

from invokeai.backend.patches.lora_conversions.ideogram46_lora_constants import names_ideogram46


@pytest.mark.parametrize(
    "name",
    [
        "Ideogram-4.6-dev",
        "ideogram_4.6",
        "my_style_ideogram_4.6_dev.safetensors",
        "ideogram4_6_dev",
        "ideogram-4-6",
        "Ideogram46",
        "Ideogram46-lora",
        "ideogram 4.6 style",
        "ideogram4.6dev",
        "ideogram-ai/Ideogram-4.6-dev",
    ],
)
def test_the_names_that_say_4_6(name: str) -> None:
    assert names_ideogram46(name)


@pytest.mark.parametrize(
    "name",
    [
        "ideogram4_6steps_turbo",
        "ideogram4-6step-lightning",
        "Ideogram 4 6x upscale",
        "ideogram4_6_steps",
        "ideogram-4-6-step",
        "Ideogram 4 6 steps",
        "ideogram4_6px",
        "ideogram4_60",
        "ideogram4.60",
        "ideogram4_v6",
        "ideogram4",
        "ideogram-4-style",
        "ideogram 4 6xl",
    ],
)
def test_the_names_that_only_have_the_digits(name: str) -> None:
    assert not names_ideogram46(name)
