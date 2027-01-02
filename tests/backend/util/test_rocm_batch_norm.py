"""The Windows + ROCm BatchNorm workaround.

The platform is simulated, and a CPU tensor that reports a CUDA device takes the GPU route through real kernels. Only a
real AMD GPU on Windows exercises MIOpen.
"""

import sys

import pytest
import torch
import torch.nn.functional as F

from invokeai.backend.util import rocm_batch_norm
from invokeai.backend.util.rocm_batch_norm import install_rocm_batch_norm_workaround, miopen_batch_norm_is_broken

TORCH_BATCH_NORM = F.batch_norm
TORCH_INSTANCE_NORM = F.instance_norm


class _ReportsCuda(torch.Tensor):
    """A CPU tensor that claims to be on the GPU."""

    @property
    def device(self) -> torch.device:
        return torch.device("cuda")


@pytest.fixture(autouse=True)
def restore_norms(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(F, "batch_norm", TORCH_BATCH_NORM)
    monkeypatch.setattr(F, "instance_norm", TORCH_INSTANCE_NORM)


def _pretend(monkeypatch: pytest.MonkeyPatch, platform: str, hip: str | None) -> None:
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(torch.version, "hip", hip)


def _install(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rocm_batch_norm, "miopen_batch_norm_is_broken", lambda: True)
    install_rocm_batch_norm_workaround()


def _record(monkeypatch: pytest.MonkeyPatch, name: str) -> list[tuple]:
    """Record the positional arguments of every call to `torch.<name>`, which still runs."""
    calls: list[tuple] = []
    real = getattr(torch, name)

    def recorder(*args):
        calls.append(args)
        return real(*args)

    monkeypatch.setattr(torch, name, recorder)
    return calls


def _input(shape: tuple[int, ...] = (2, 3, 4, 4)) -> torch.Tensor:
    return torch.randn(shape, generator=torch.Generator().manual_seed(0))


WEIGHT, BIAS = torch.tensor([0.5, 1.0, 2.0]), torch.tensor([0.0, 1.0, -1.0])
MEAN, VAR = torch.tensor([0.1, -0.2, 0.3]), torch.tensor([1.0, 2.0, 0.5])


@pytest.mark.parametrize(
    ("platform", "hip", "broken"),
    [("win32", "7.16", True), ("win32", None, False), ("linux", "7.16", False), ("linux", None, False)],
)
def test_only_windows_with_rocm_is_patched(
    monkeypatch: pytest.MonkeyPatch, platform: str, hip: str | None, broken: bool
) -> None:
    _pretend(monkeypatch, platform, hip)

    install_rocm_batch_norm_workaround()

    assert miopen_batch_norm_is_broken() is broken
    assert (F.batch_norm is not TORCH_BATCH_NORM) is broken
    assert (F.instance_norm is not TORCH_INSTANCE_NORM) is broken


def test_installing_twice_wraps_once(monkeypatch: pytest.MonkeyPatch) -> None:
    _install(monkeypatch)
    installed = F.batch_norm, F.instance_norm

    install_rocm_batch_norm_workaround()

    assert (F.batch_norm, F.instance_norm) == installed


def test_apply_monkeypatches_installs_the_workaround(
    monkeypatch: pytest.MonkeyPatch, preserve_sdpa_priority_order: None
) -> None:
    from invokeai.app.util.startup_utils import apply_monkeypatches

    # Pin the other entry points apply_monkeypatches rebinds so monkeypatch restores them afterwards.
    monkeypatch.setattr(F, "scaled_dot_product_attention", F.scaled_dot_product_attention)
    monkeypatch.setattr(torch.cuda, "empty_cache", torch.cuda.empty_cache)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", torch.cuda.is_current_stream_capturing)
    monkeypatch.setattr(rocm_batch_norm, "miopen_batch_norm_is_broken", lambda: True)

    apply_monkeypatches()

    assert F.batch_norm is not TORCH_BATCH_NORM
    assert F.instance_norm is not TORCH_INSTANCE_NORM


def test_gpu_inference_takes_the_native_kernel(monkeypatch: pytest.MonkeyPatch) -> None:
    x = _input()
    expected = F.batch_norm(x, MEAN, VAR, WEIGHT, BIAS, momentum=0.3, eps=0.5)
    _install(monkeypatch)
    native = _record(monkeypatch, "native_batch_norm")

    result = F.batch_norm(x.as_subclass(_ReportsCuda), MEAN, VAR, WEIGHT, BIAS, momentum=0.3, eps=0.5)

    assert len(native) == 1
    assert torch.allclose(result.as_subclass(torch.Tensor), expected)


def test_gpu_training_keeps_torch_and_updates_the_statistics(monkeypatch: pytest.MonkeyPatch) -> None:
    x = _input()
    expected_mean, expected_var = MEAN.clone(), VAR.clone()
    expected = F.batch_norm(x, expected_mean, expected_var, WEIGHT, BIAS, training=True)
    _install(monkeypatch)
    native = _record(monkeypatch, "native_batch_norm")
    mean, var = MEAN.clone(), VAR.clone()

    result = F.batch_norm(x.as_subclass(_ReportsCuda), mean, var, WEIGHT, BIAS, training=True)

    assert native == []
    assert torch.equal(result.as_subclass(torch.Tensor), expected)
    assert not torch.equal(mean, MEAN)
    assert torch.equal(mean, expected_mean)
    assert torch.equal(var, expected_var)


@pytest.mark.parametrize(("shape", "on_gpu"), [((0, 3, 4, 4), True), ((2, 3, 4, 4), False)])
def test_empty_gpu_input_and_cpu_input_keep_torch(
    monkeypatch: pytest.MonkeyPatch, shape: tuple[int, ...], on_gpu: bool
) -> None:
    x = _input(shape)
    _install(monkeypatch)
    native = _record(monkeypatch, "native_batch_norm")

    result = F.batch_norm(x.as_subclass(_ReportsCuda) if on_gpu else x, MEAN, VAR, WEIGHT, BIAS)

    assert native == []
    assert result.shape == x.shape


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_gpu_instance_norm_applies_the_weights_outside_torch(
    monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype
) -> None:
    x = _input()
    expected = F.instance_norm(x, weight=WEIGHT, bias=BIAS, eps=0.5)
    _install(monkeypatch)
    calls = _record(monkeypatch, "instance_norm")

    result = F.instance_norm(x.to(dtype).as_subclass(_ReportsCuda), weight=WEIGHT, bias=BIAS, eps=0.5)

    assert [args[1:3] for args in calls] == [(None, None)]
    assert result.dtype == dtype
    assert torch.allclose(
        result.as_subclass(torch.Tensor).float(), expected, atol=1e-2 if dtype.itemsize == 2 else 1e-6
    )


def test_cpu_instance_norm_passes_through(monkeypatch: pytest.MonkeyPatch) -> None:
    x = _input()
    expected = F.instance_norm(x, weight=WEIGHT, bias=BIAS)
    _install(monkeypatch)
    calls = _record(monkeypatch, "instance_norm")

    result = F.instance_norm(x, weight=WEIGHT, bias=BIAS)

    assert len(calls) == 1
    assert calls[0][1] is WEIGHT and calls[0][2] is BIAS
    assert torch.equal(result, expected)


@pytest.mark.slow
@pytest.mark.skipif(
    not (miopen_batch_norm_is_broken() and torch.cuda.is_available()), reason="needs an AMD GPU on Windows"
)
@pytest.mark.parametrize("norm", [torch.nn.BatchNorm2d, torch.nn.InstanceNorm2d])
def test_gpu_inference_matches_the_cpu_on_windows_rocm(norm: type[torch.nn.Module]) -> None:
    layer = norm(3, affine=True).eval()
    with torch.no_grad():
        layer.weight.copy_(WEIGHT)
        layer.bias.copy_(BIAS)
    x = _input((2, 3, 16, 16))
    expected = layer(x)
    install_rocm_batch_norm_workaround()

    result = layer.to("cuda")(x.to("cuda")).cpu()

    assert torch.allclose(result, expected, atol=1e-5)
