"""Loading a BiRefNet: strictly, from the weights' own backbone, in the dtype the device computes in."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from invokeai.backend.birefnet.checkpoint import build_birefnet
from invokeai.backend.birefnet.frozen_batch_norm import FrozenBatchNorm2d
from invokeai.backend.model_manager.configs.birefnet import BiRefNet_Checkpoint_Config, BiRefNet_Diffusers_Config
from invokeai.backend.model_manager.load.model_loaders.birefnet import BiRefNetLoader
from tests.backend.birefnet.checkpoint_fixtures import tiny_backbone, write_folder_config, write_real  # noqa: F401
from tests.backend.birefnet.seeded_weights import seeded_tensor


def _loader(device: str = "cpu", dtype: torch.dtype = torch.float16) -> BiRefNetLoader:
    loader = object.__new__(BiRefNetLoader)
    loader._torch_dtype = dtype
    loader._torch_device = torch.device(device)
    loader._load_decision = None
    loader._logger = SimpleNamespace(info=lambda *_a, **_k: None, warning=lambda *_a, **_k: None)
    return loader


def _config(path: Path, config_class: type = BiRefNet_Checkpoint_Config):
    return config_class.model_construct(path=str(path), name=path.name)


def test_a_single_file_loads_strictly_into_an_inference_ready_module(tmp_path: Path, tiny_backbone) -> None:  # noqa: F811
    saved = write_real(tmp_path / "birefnet.safetensors", tiny_backbone, torch.float32)

    model = _loader()._load_model(_config(tmp_path / "birefnet.safetensors"))

    assert isinstance(model, torch.nn.Module) and not model.training
    assert not any(p.requires_grad for p in model.parameters())
    loaded = model.state_dict()
    # The batch-norm counters are dropped with the frozen batch norms; every other tensor is the file's.
    assert saved.keys() - loaded.keys() == {k for k in saved if k.endswith("num_batches_tracked")}
    assert loaded.keys() - saved.keys() == set()
    for name, tensor in loaded.items():
        torch.testing.assert_close(tensor, saved[name], rtol=0, atol=0)


def test_no_batch_norm_is_left_for_a_backend_kernel_to_run(tmp_path: Path, tiny_backbone) -> None:  # noqa: F811
    """MIOpen's batch-norm kernel fails in float32 on some ROCm builds; the loaded model runs elementwise instead."""
    write_real(tmp_path / "birefnet.safetensors", tiny_backbone, torch.float32)

    model = _loader()._load_model(_config(tmp_path / "birefnet.safetensors"))

    assert not [m for m in model.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    assert any(isinstance(m, FrozenBatchNorm2d) for m in model.modules())


def test_the_frozen_model_computes_what_the_batch_norm_model_does(tmp_path: Path, tiny_backbone) -> None:  # noqa: F811
    path = tmp_path / "birefnet.safetensors"
    state_dict = write_real(path, tiny_backbone, torch.float32)
    # Statistics that are not the identity, so that a wrong formula shows.
    for name in state_dict:
        if name.endswith("running_mean"):
            state_dict[name] = seeded_tensor(name, tuple(state_dict[name].shape))
        elif name.endswith("running_var"):
            state_dict[name] = seeded_tensor(name, tuple(state_dict[name].shape))
        elif ".bn" in name or "gdt_convs" in name:
            if name.endswith(("weight", "bias")) and state_dict[name].ndim == 1:
                state_dict[name] = seeded_tensor(name, tuple(state_dict[name].shape))
    from safetensors.torch import save_file

    save_file(state_dict, path)
    with torch.device("meta"):
        reference = build_birefnet(tiny_backbone)
    reference.load_state_dict(state_dict, strict=True, assign=True)
    x = torch.randn(1, 3, 64, 96, generator=torch.Generator().manual_seed(0))

    frozen = _loader()._load_model(_config(path))
    with torch.no_grad():
        torch.testing.assert_close(frozen(x)[-1], reference.eval()(x)[-1], rtol=1e-4, atol=1e-4)


def test_a_folder_loads_its_one_safetensors_file(tmp_path: Path, tiny_backbone) -> None:  # noqa: F811
    folder = tmp_path / "BiRefNet"
    write_folder_config(folder)
    write_real(folder / "model.safetensors", tiny_backbone, torch.float16)

    model = _loader()._load_model(_config(folder, BiRefNet_Diffusers_Config))

    assert isinstance(model, torch.nn.Module)


def test_a_cpu_runs_float32_whatever_the_file_and_the_configured_precision_say(tmp_path: Path, tiny_backbone) -> None:  # noqa: F811
    write_real(tmp_path / "birefnet.safetensors", tiny_backbone, torch.float16)

    model = _loader("cpu", torch.float16)._load_model(_config(tmp_path / "birefnet.safetensors"))

    floats = [t.dtype for t in model.state_dict().values() if t.is_floating_point()]
    assert set(floats) == {torch.float32}
    # The integer buffers (Swin's relative-position indices, batch-norm counters) keep their dtype.
    assert model.state_dict()["bb.layers.0.blocks.0.attn.relative_position_index"].dtype == torch.int64


@pytest.mark.parametrize(
    ("configured", "expected"),
    [
        (torch.float16, torch.float16),
        # bfloat16 measured unstable on ambiguous inputs at 2048 px: an accelerator runs float16 instead.
        (torch.bfloat16, torch.float16),
        (torch.float32, torch.float32),
    ],
)
def test_an_accelerator_runs_float16_unless_float32_is_configured(
    tmp_path: Path,
    tiny_backbone,  # noqa: F811
    configured: torch.dtype,
    expected: torch.dtype,
) -> None:
    """`cuda` is only the loader's idea of its device here: nothing is moved to it."""
    write_real(tmp_path / "birefnet.safetensors", tiny_backbone, torch.float32)
    loader = _loader("cuda", configured)
    config = _config(tmp_path / "birefnet.safetensors")

    model = loader._load_model(config)

    assert {t.dtype for t in model.state_dict().values() if t.is_floating_point()} == {expected}
    assert loader._cache_key_variant(config) == str(expected).removeprefix("torch.")


def test_mps_runs_the_model_on_the_cpu_in_float32(tmp_path: Path, tiny_backbone) -> None:  # noqa: F811
    write_real(tmp_path / "birefnet.safetensors", tiny_backbone, torch.float16)
    loader = _loader("mps", torch.float16)
    config = _config(tmp_path / "birefnet.safetensors")

    assert loader._get_execution_device(config) == torch.device("cpu")
    assert loader._cache_key_variant(config) == "float32"
    assert {t.dtype for t in loader._load_model(config).state_dict().values() if t.is_floating_point()} == {
        torch.float32
    }


def test_a_file_missing_a_tensor_fails_to_load_instead_of_loading_partly(tmp_path: Path, tiny_backbone) -> None:  # noqa: F811
    from safetensors.torch import save_file

    path = tmp_path / "birefnet.safetensors"
    saved = write_real(path, tiny_backbone, torch.float32)
    saved.pop("decoder.conv_out1.0.bias")
    save_file(saved, path)

    with pytest.raises(RuntimeError, match="conv_out1"):
        _loader()._load_model(_config(path))


def test_a_submodel_is_refused(tmp_path: Path) -> None:
    from invokeai.backend.model_manager.taxonomy import SubModelType

    with pytest.raises(ValueError, match="submodel"):
        _loader()._load_model(_config(tmp_path / "x.safetensors"), SubModelType.VAE)


def test_a_corrupt_relative_position_index_is_refused_before_it_can_index_out_of_bounds(
    tmp_path: Path,
    tiny_backbone,  # noqa: F811
) -> None:
    from safetensors.torch import save_file

    path = tmp_path / "birefnet.safetensors"
    saved = write_real(path, tiny_backbone, torch.float32)
    key = "bb.layers.0.blocks.0.attn.relative_position_index"
    saved[key] = saved[key] + 1000
    save_file(saved, path)

    with pytest.raises(ValueError, match="relative-position index"):
        _loader()._load_model(_config(path))


@pytest.mark.parametrize("index_dtype", [torch.int16, torch.int32, torch.uint8], ids=["int16", "int32", "uint8"])
@pytest.mark.parametrize("layout", ["file", "folder"])
def test_correct_position_indices_stored_in_a_narrower_integer_type_load_as_int64_and_run(
    tmp_path: Path,
    tiny_backbone,  # noqa: F811
    index_dtype: torch.dtype,
    layout: str,
) -> None:
    from safetensors.torch import save_file

    reference_path = tmp_path / "reference.safetensors"
    saved = write_real(reference_path, tiny_backbone, torch.float32)
    narrow = {
        name: tensor.to(index_dtype) if name.endswith("relative_position_index") else tensor
        for name, tensor in saved.items()
    }
    if layout == "file":
        path = tmp_path / "narrow.safetensors"
        config = _config(path)
    else:
        path = tmp_path / "narrow" / "model.safetensors"
        write_folder_config(path.parent)
        config = _config(path.parent, BiRefNet_Diffusers_Config)
    save_file(narrow, path)
    x = torch.randn(1, 3, 64, 96, generator=torch.Generator().manual_seed(0))

    model = _loader()._load_model(config)
    reference = _loader()._load_model(_config(reference_path))

    indices = {n: t.dtype for n, t in model.state_dict().items() if n.endswith("relative_position_index")}
    assert indices and set(indices.values()) == {torch.int64}
    with torch.no_grad():
        # Two loads of the same weights may differ by rounding (2e-8 seen on Linux); flipped indices differ by 3.5e-5.
        torch.testing.assert_close(model(x)[-1], reference(x)[-1], rtol=0, atol=1e-6)


def test_a_position_index_stored_as_floats_is_refused(tmp_path: Path, tiny_backbone) -> None:  # noqa: F811
    from safetensors.torch import save_file

    path = tmp_path / "birefnet.safetensors"
    saved = write_real(path, tiny_backbone, torch.float32)
    key = "bb.layers.0.blocks.0.attn.relative_position_index"
    saved[key] = saved[key].float()
    save_file(saved, path)

    with pytest.raises(ValueError, match="not as integers"):
        _loader()._load_model(_config(path))
