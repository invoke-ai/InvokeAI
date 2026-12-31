"""Loading a BiRefNet: strictly, from the weights' own backbone, in the dtype the device computes in."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from invokeai.backend.birefnet.checkpoint import build_birefnet
from invokeai.backend.birefnet.frozen_batch_norm import FrozenBatchNorm2d
from invokeai.backend.model_manager.configs.birefnet import BiRefNet_Checkpoint_Config, BiRefNet_Diffusers_Config
from invokeai.backend.model_manager.load.model_cache import memory_manager
from invokeai.backend.model_manager.load.model_loaders import birefnet
from invokeai.backend.model_manager.load.model_loaders.birefnet import BiRefNetLoader
from invokeai.backend.model_manager.taxonomy import ModelRepoVariant
from invokeai.backend.util import devices
from tests.backend.birefnet.checkpoint_fixtures import tiny_backbone, write_folder_config, write_real  # noqa: F401
from tests.backend.birefnet.seeded_weights import seeded_tensor
from tests.backend.model_manager.load.test_loader_makes_room_before_reading import cold_loader  # noqa: F401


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


def _install(tmp_path: Path, spec, layout: str) -> tuple:
    """An install in `layout`: its record and the weights file the loader reads."""
    fields = {}
    if layout == "file":
        weights = model_path = tmp_path / "birefnet.safetensors"
        config_class = BiRefNet_Checkpoint_Config
    else:
        model_path, config_class = tmp_path / "BiRefNet", BiRefNet_Diffusers_Config
        write_folder_config(model_path)
        weights = model_path / ("model.8bit.safetensors" if layout == "folder-8bit-name" else "model.safetensors")
    if layout == "folder-nested-fp16":
        # Identification looks for ".fp16" in subfolders too, so the record of such a folder says fp16.
        (model_path / "old").mkdir()
        (model_path / "old" / "model.fp16.safetensors").write_bytes(b"leftover")
        fields["repo_variant"] = ModelRepoVariant.FP16
    write_real(weights, spec, torch.float16)
    return config_class.model_construct(key="key", name="model", path=str(model_path), **fields), weights


@pytest.mark.parametrize("layout", ["file", "folder", "folder-8bit-name", "folder-nested-fp16"])
def test_the_size_asked_for_is_that_of_the_weights_file_read(
    tmp_path: Path,
    tiny_backbone,  # noqa: F811
    layout: str,
) -> None:
    config, weights = _install(tmp_path, tiny_backbone, layout)

    assert _loader().get_size_fs(config, Path(config.path)) == weights.stat().st_size


@pytest.mark.parametrize("names", [[], ["a.safetensors", "b.safetensors"]], ids=["none", "two"])
def test_a_folder_without_exactly_one_weights_file_fails_to_load_saying_so(
    cold_loader,  # noqa: F811
    tmp_path: Path,
    names: list[str],
) -> None:
    write_folder_config(tmp_path / "BiRefNet")
    for name in names:
        (tmp_path / "BiRefNet" / name).write_bytes(b"weights")
    config = BiRefNet_Diffusers_Config.model_construct(key="key", name="model", path=str(tmp_path / "BiRefNet"))

    with pytest.raises(ValueError, match=f"exactly one .safetensors file; .* has {len(names)}"):
        cold_loader(BiRefNetLoader, 2**30).load_model(config)


# "model.8bit.safetensors": a name the size of a folder leaves out unless the record says 8bit.
@pytest.mark.parametrize("layout", ["file", "folder", "folder-8bit-name"])
def test_windows_without_commit_headroom_refuses_the_load_before_the_weights_are_read(
    cold_loader,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    tiny_backbone,  # noqa: F811
    layout: str,
) -> None:
    config, weights = _install(tmp_path, tiny_backbone, layout)
    size = weights.stat().st_size
    loader = cold_loader(BiRefNetLoader, 4 * size)
    # A Windows machine without integrated CUDA, where the commit probe guards the mapped read.
    monkeypatch.setattr(loader.ram_cache.memory_manager, "host_admission_applies", lambda: False)
    simulated_sys = SimpleNamespace(platform="win32", maxsize=sys.maxsize)
    monkeypatch.setattr(devices, "sys", simulated_sys)
    monkeypatch.setattr(memory_manager, "sys", simulated_sys)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    headroom = [int(1.5 * size)]
    monkeypatch.setattr(devices, "_windows_commit_available", lambda: headroom[0])
    monkeypatch.setattr(devices, "windows_can_commit", lambda nbytes: nbytes <= headroom[0])
    reads: list[Path] = []
    real_load_file = birefnet.load_file
    monkeypatch.setattr(birefnet, "load_file", lambda path, **kw: reads.append(path) or real_load_file(path, **kw))

    with pytest.raises(torch.OutOfMemoryError, match="Windows cannot provide enough virtual memory"):
        loader.load_model(config)
    assert reads == []

    headroom[0] = 4 * size
    loader.load_model(config)
    assert reads == [weights]
