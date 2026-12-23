"""Identification of alibaba-pai's Z-Image Fun-ControlNet-Union, through the config factory.

The loader builds only the published layouts and refuses anything else, so install has to refuse the same files:
otherwise the model is registered and every generation that uses it fails to load. Every case is a header written
back without its data: identification reads nothing else, and each config sees the real key names, shapes and dtypes.
"""

from pathlib import Path

import pytest

from invokeai.backend.model_manager.configs.controlnet import ControlNet_Checkpoint_ZImage_Config
from invokeai.backend.model_manager.configs.factory import ModelConfigFactory
from invokeai.backend.model_manager.configs.identification_utils import InvalidMatchError
from tests.backend.model_manager.load.state_dicts.utils import write_header_only_safetensors
from tests.backend.model_manager.load.state_dicts.z_image_fun_controlnet_1_0_keys import (
    state_dict_keys as keys_1_0,
)
from tests.backend.model_manager.load.state_dicts.z_image_fun_controlnet_2_1_keys import (
    state_dict_keys as keys_2_1,
)
from tests.backend.model_manager.load.state_dicts.z_image_fun_controlnet_2_1_lite_keys import (
    state_dict_keys as keys_2_1_lite,
)

Keys = dict[str, tuple[list[int], str]]


def _without(keys: Keys, prefix: str) -> Keys:
    return {name: value for name, value in keys.items() if not name.startswith(prefix)}


# The 2.0 file has the 2.1 keys and shapes; only its refiner projections' values differ.
@pytest.mark.parametrize("keys", [keys_1_0, keys_2_1, keys_2_1_lite], ids=["1.0", "2.0 and 2.1", "2.1 Lite"])
def test_each_published_layout_is_a_z_image_controlnet(tmp_path: Path, keys: Keys) -> None:
    path = write_header_only_safetensors(tmp_path / "z_image_control.safetensors", keys)

    result = ModelConfigFactory.from_model_on_disk(path, hash_algo="random", allow_unknown=False)

    assert type(result.config) is ControlNet_Checkpoint_ZImage_Config, result.details
    assert result.match_count == 1, result.details


@pytest.mark.parametrize(
    ("keys", "reason"),
    [
        (_without(keys_2_1, "control_noise_refiner."), "15 control blocks and absent refiner projections"),
        (_without(keys_2_1_lite, "control_layers.2."), "2 control blocks"),
        (
            {**keys_2_1_lite, "control_layers.0.attention.to_q.lora_down.weight": ([16, 3840], "BF16")},
            "2.1 Lite layout: missing [], unexpected ['control_layers.0.attention.to_q.lora_down.weight']",
        ),
        (
            {**keys_2_1_lite, "control_layers.0.attention.to_q.weight": ([1920, 3840], "BF16")},
            "size mismatch for control_layers.0.attention.to_q.weight",
        ),
    ],
    ids=["2.0 repack without its refiner", "fewer control blocks", "an extra key", "a reshaped weight"],
)
def test_a_layout_the_loader_refuses_is_refused_at_install(tmp_path: Path, keys: Keys, reason: str) -> None:
    path = write_header_only_safetensors(tmp_path / "z_image_control.safetensors", keys)

    result = ModelConfigFactory.from_model_on_disk(path, hash_algo="random", allow_unknown=True)

    # Final, not "unknown": nothing is written to the database.
    assert result.config is None, result.details
    refusal = result.details[ControlNet_Checkpoint_ZImage_Config.__name__]
    assert isinstance(refusal, InvalidMatchError)
    assert reason in str(refusal)
