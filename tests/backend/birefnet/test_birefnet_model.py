"""The vendored BiRefNet network and the checkpoint reader that builds it."""

import json
import time
import tracemalloc
from pathlib import Path

import pytest
import torch
from torchvision.ops import deform_conv2d

from invokeai.backend.birefnet import checkpoint
from invokeai.backend.birefnet.checkpoint import (
    BACKBONES,
    MalformedCheckpointError,
    UnsupportedBackboneError,
    backbone_from_state_dict,
    build_birefnet,
    normalize_keys,
)
from invokeai.backend.birefnet.modeling_birefnet import DeformableConv2d
from tests.backend.birefnet.checkpoint_fixtures import meta_state_dict, tiny_backbone  # noqa: F401
from tests.model_identification.stripped_model_on_disk import StrippedModelOnDisk

STRIPPED_MODELS = Path(__file__).parents[2] / "model_identification" / "stripped_models"


def _real_header(backbone: str) -> dict[str, torch.Tensor]:
    """The state dict of the stripped fixture of a released BiRefNet: Matting (Swin-L) or Lite (Swin-T)."""
    marker = {"swin_v1_l": "birefnet-matting", "swin_v1_t": "birefnet-lite"}[backbone]
    for directory in STRIPPED_MODELS.iterdir():
        metadata_path = directory / "__test_metadata__.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("file_name") == f"{marker}.safetensors":
            return StrippedModelOnDisk(directory / metadata["file_name"]).load_state_dict()
    raise AssertionError(f"no stripped fixture of {marker}")


@pytest.mark.parametrize("backbone", ["swin_v1_t", "swin_v1_l"])
def test_the_network_built_for_a_backbone_has_exactly_the_tensors_of_the_released_checkpoint(backbone: str) -> None:
    released = _real_header(backbone)
    expected = checkpoint.expected_tensors(BACKBONES[backbone])

    assert {name: tuple(tensor.shape) for name, tensor in released.items()} == {
        name: shape for name, (shape, _) in expected.items()
    }
    assert {name: tensor.is_floating_point() for name, tensor in released.items()} == {
        name: is_float for name, (_, is_float) in expected.items()
    }


@pytest.mark.parametrize("backbone", ["swin_v1_t", "swin_v1_l"])
def test_the_backbone_is_read_from_the_tensors(backbone: str) -> None:
    assert backbone_from_state_dict(_real_header(backbone)).name == backbone


def test_wrapper_prefixes_are_stripped_from_every_name() -> None:
    plain = meta_state_dict(BACKBONES["swin_v1_t"])
    wrapped = {f"module._orig_mod.{name}": tensor for name, tensor in plain.items()}

    assert list(normalize_keys(wrapped)) == list(plain)
    assert backbone_from_state_dict(normalize_keys(wrapped)).name == "swin_v1_t"


@pytest.mark.parametrize("stage", ["4", "7000000", "9" * 5000], ids=["next", "sparse", "five thousand digits"])
def test_a_block_of_a_stage_a_swin_backbone_does_not_have_is_refused_without_work_in_proportion_to_its_id(
    stage: str,
) -> None:
    state_dict = {**meta_state_dict(BACKBONES["swin_v1_t"]), f"bb.layers.{stage}.blocks.0.norm1.weight": torch.empty(1)}

    tracemalloc.start()
    try:
        with pytest.raises(UnsupportedBackboneError, match="stage"):
            backbone_from_state_dict(state_dict)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    # One entry per stage up to the id would be tens of megabytes for the sparse one.
    assert peak < 1_000_000


def test_a_huge_block_number_counts_as_one_block_and_is_not_converted() -> None:
    state_dict = {
        **meta_state_dict(BACKBONES["swin_v1_t"]),
        f"bb.layers.0.blocks.{'9' * 5000}.norm1.weight": torch.empty(1),
    }

    with pytest.raises(UnsupportedBackboneError, match="stage depths \\[3, 2, 6, 2\\]"):
        backbone_from_state_dict(state_dict)


@pytest.mark.parametrize("shape", [(), (96,), (96, 3, 4)], ids=["scalar", "flat", "three dimensions"])
def test_a_patch_embedding_that_is_not_a_convolution_kernel_is_refused_by_name(shape: tuple[int, ...]) -> None:
    state_dict = {**meta_state_dict(BACKBONES["swin_v1_t"]), "bb.patch_embed.proj.weight": torch.empty(shape)}

    with pytest.raises(MalformedCheckpointError, match="patch_embed"):
        backbone_from_state_dict(state_dict)


def test_a_name_of_many_wrapper_prefixes_is_stripped_without_copying_it_once_per_prefix() -> None:
    name = "module." * 150_000 + "decoder.x"

    started = time.process_time()
    stripped = normalize_keys({name: torch.empty(1)})
    elapsed = time.process_time() - started

    assert list(stripped) == ["decoder.x"]
    # Slicing per prefix copies about 50 GB here, which takes far longer. CPU time, so a busy machine does not fail it.
    assert elapsed < 5.0


def test_two_names_that_become_one_are_refused() -> None:
    with pytest.raises(ValueError, match="same tensor"):
        normalize_keys({"decoder.x": torch.empty(1), "module.decoder.x": torch.empty(1)})


def test_a_swin_tiny_backbone_runs_a_forward_on_the_cpu_and_returns_the_logits_last() -> None:
    torch.manual_seed(0)
    model = build_birefnet(BACKBONES["swin_v1_t"]).eval()

    with torch.no_grad():
        outputs = model(torch.randn(1, 3, 64, 64))

    assert isinstance(outputs, list)
    assert outputs[-1].shape == (1, 1, 64, 64)
    assert torch.isfinite(outputs[-1]).all()


def test_the_tiny_network_loads_its_own_state_dict_strictly_and_reproduces_its_forward(
    tiny_backbone,  # noqa: F811
) -> None:
    torch.manual_seed(1)
    source = build_birefnet(tiny_backbone).eval()
    with torch.device("meta"):
        target = build_birefnet(tiny_backbone)
    target.load_state_dict(source.state_dict(), strict=True, assign=True)
    x = torch.randn(1, 3, 64, 96)

    with torch.no_grad():
        torch.testing.assert_close(target.eval()(x)[-1], source(x)[-1], rtol=0, atol=0)


def test_the_deformable_convolution_runs_in_a_dtype_other_than_its_weights() -> None:
    """Partial loading leaves the weights of a module the forward only reads in a functional call where they were; the
    convolution moves them to the input's device and dtype itself."""
    input_dtype = torch.float16
    torch.manual_seed(0)
    conv = DeformableConv2d(4, 5, kernel_size=3, padding=1)
    torch.nn.init.normal_(conv.regular_conv.weight)
    torch.nn.init.normal_(conv.offset_conv.weight, std=0.1)
    x = torch.randn(1, 4, 8, 8)
    with torch.no_grad():
        reference = conv(x)
        half_conv = DeformableConv2d(4, 5, kernel_size=3, padding=1)
        half_conv.load_state_dict(conv.state_dict())
        half_conv.offset_conv.to(input_dtype)
        half_conv.modulator_conv.to(input_dtype)  # regular_conv keeps float32: it is the functional call's weight
        result = half_conv(x.to(input_dtype))

    assert result.dtype == input_dtype
    torch.testing.assert_close(result.float(), reference, rtol=0.05, atol=0.1)


def test_the_deformable_convolution_equals_torchvisions_for_a_float32_input() -> None:
    torch.manual_seed(0)
    conv = DeformableConv2d(3, 4, kernel_size=3, padding=1)
    torch.nn.init.normal_(conv.offset_conv.weight, std=0.1)
    torch.nn.init.normal_(conv.modulator_conv.weight, std=0.1)
    x = torch.randn(1, 3, 6, 6)

    with torch.no_grad():
        expected = deform_conv2d(
            x,
            conv.offset_conv(x),
            conv.regular_conv.weight,
            conv.regular_conv.bias,
            padding=1,
            mask=2.0 * torch.sigmoid(conv.modulator_conv(x)),
        )
        torch.testing.assert_close(conv(x), expected, rtol=0, atol=0)
