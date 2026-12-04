"""A mixed fp8 FLUX.2 checkpoint must lose its scale bookkeeping and nothing else.

`flux2_dev_fp8mixed` quantizes only some Linears; the rest stay bf16 in the same file. It also
carries a calibrated `.input_scale` beside every `.weight_scale`, and — the reason this fixture
earns its place — real learned parameters whose names end in `.scale`
(`img_attn.norm.query_norm.scale`). A metadata filter that matches on "scale" anywhere, or on a
bare `.scale` suffix, deletes those weights. An all-fp8 fixture cannot catch either mistake.
"""

import pytest
import torch

from invokeai.backend.quantization.fp8_scaled import FP8_DTYPE, is_scale_metadata_key
from invokeai.backend.quantization.single_file_checkpoint import SingleFileCheckpoint
from tests.backend.model_manager.load.state_dicts.flux2_transformer_fp8mixed_keys import (
    state_dict_keys as mixed_keys,
)
from tests.backend.model_manager.load.state_dicts.utils import token_extents

_DTYPES = {"F8_E4M3": FP8_DTYPE, "F32": torch.float32, "BF16": torch.bfloat16}

SCALE_VALUE = 0.25


def _mock_state_dict() -> dict[str, torch.Tensor]:
    """Builds the captured layout at a token size.

    The assertions below read key names, dtypes, values and -- in one case -- rank; none reads an
    extent. Materializing the real extents means 2.3 billion elements: ~5GB for one call, and a
    ~15GB peak across this file, which cannot be afforded once CI runs several test processes at
    once. Every dimension is capped while rank and dtype are kept exactly as captured.
    """
    sd: dict[str, torch.Tensor] = {}
    for key, (shape, dtype) in mixed_keys.items():
        if key.endswith((".weight_scale", ".input_scale")):
            sd[key] = torch.tensor(SCALE_VALUE, dtype=torch.float32)
        else:
            sd[key] = torch.ones(token_extents(shape), dtype=_DTYPES[dtype])
    return sd


def _quantized_weights() -> set[str]:
    return {k[: -len(".weight_scale")] + ".weight" for k in mixed_keys if k.endswith(".weight_scale")}


def test_the_fixture_is_really_mixed_and_carries_input_scales() -> None:
    """Guard the fixture: an all-fp8 or scale-free recapture makes the tests below vacuous."""
    dtypes = {dtype for _, dtype in mixed_keys.values()}
    assert "F8_E4M3" in dtypes and "BF16" in dtypes, "fixture is no longer mixed"
    assert any(k.endswith(".weight_scale") for k in mixed_keys)
    assert any(k.endswith(".input_scale") for k in mixed_keys)
    assert any(k.endswith(".scale") for k in mixed_keys), "no learned `.scale` parameter left to protect"


def test_learned_scale_parameters_are_not_treated_as_metadata() -> None:
    learned = [k for k in mixed_keys if k.endswith(".scale")]

    assert learned
    for key in learned:
        assert not is_scale_metadata_key(key), f"{key} is a weight, not quantization bookkeeping"


def _recovered(sd: dict[str, torch.Tensor]) -> SingleFileCheckpoint:
    return SingleFileCheckpoint.recover(
        sd,
        what="FLUX.2",
        header_layers={},
        int8_in_header=True,
        int8=True,
        accept_int4=False,
        nvfp4=False,
        scaled_fp8=True,
    )


@pytest.mark.parametrize("spelling", [".weight_scale", ".scale_weight"])
def test_recovery_takes_the_bookkeeping_and_leaves_every_other_tensor_untouched(spelling: str) -> None:
    """In either scale spelling: reading only `.weight_scale` while stripping both left each quantized weight at its raw
    fp8 codes -- measured at a relative error of ~4700 on the real checkpoint, with nothing logged."""
    before = {
        (k[: -len(".weight_scale")] + spelling if k.endswith(".weight_scale") else k): v
        for k, v in _mock_state_dict().items()
    }
    quantized = _quantized_weights()

    checkpoint = _recovered(dict(before))

    assert not [k for k in checkpoint.state_dict if is_scale_metadata_key(k)]
    assert set(checkpoint.fp8_layers) == {key[: -len(".weight")] for key in quantized}
    assert all(float(layer.weight_scale) == SCALE_VALUE for layer in checkpoint.fp8_layers.values())
    for key, value in before.items():
        if key.endswith((spelling, ".input_scale")):
            continue
        assert checkpoint.state_dict[key] is value, f"{key} was deleted or replaced"


def test_a_per_channel_input_scale_is_stripped_by_name_not_by_rank() -> None:
    sd = _mock_state_dict()
    per_channel = [k for k in sd if k.endswith(".input_scale")]
    assert per_channel
    for key in per_channel:
        sd[key] = torch.full((8,), SCALE_VALUE, dtype=torch.float32)

    checkpoint = _recovered(sd)

    assert not [k for k in checkpoint.state_dict if k.endswith(".input_scale")]
