"""The Windows + ROCm BatchNorm workaround. The platform is simulated; only a real AMD GPU on Windows exercises MIOpen."""

import sys

import pytest
import torch
import torch.nn.functional as F

from invokeai.backend.util.rocm_batch_norm import install_rocm_batch_norm_workaround, miopen_batch_norm_is_broken

TORCH_BATCH_NORM = F.batch_norm


@pytest.fixture(autouse=True)
def restore_batch_norm(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(F, "batch_norm", TORCH_BATCH_NORM)


def _pretend(monkeypatch: pytest.MonkeyPatch, platform: str, hip: str | None) -> None:
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(torch.version, "hip", hip)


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


def test_installing_twice_wraps_once(monkeypatch: pytest.MonkeyPatch) -> None:
    _pretend(monkeypatch, "win32", "7.16")
    install_rocm_batch_norm_workaround()
    installed = F.batch_norm

    install_rocm_batch_norm_workaround()

    assert F.batch_norm is installed


class _GpuTensor:
    """Stands in for a GPU tensor: the wrapper reads only its device and size before dispatching."""

    device = torch.device("cuda")

    def numel(self) -> int:
        return 1


def test_gpu_inference_calls_the_native_kernel_by_name(monkeypatch: pytest.MonkeyPatch) -> None:
    _pretend(monkeypatch, "win32", "7.16")
    calls: list[tuple] = []
    monkeypatch.setattr(torch, "native_batch_norm", lambda *args: calls.append(args) or ("output", "mean", "std"))
    install_rocm_batch_norm_workaround()
    x = _GpuTensor()

    result = F.batch_norm(x, "mean", "var", "weight", "bias", momentum=0.3, eps=1e-3)  # type: ignore[arg-type]

    # The native order: input, weight, bias, mean, var, training, momentum, eps.
    assert calls == [(x, "weight", "bias", "mean", "var", False, 0.3, 1e-3)]
    assert result == "output"


def test_native_kernel_matches_torch_batch_norm() -> None:
    x = torch.randn(2, 3, 4, 4, generator=torch.Generator().manual_seed(0))
    weight, bias = torch.tensor([0.5, 1.0, 2.0]), torch.tensor([0.0, 1.0, -1.0])
    mean, var = torch.tensor([0.1, -0.2, 0.3]), torch.tensor([1.0, 2.0, 0.5])

    native = torch.native_batch_norm(x, weight, bias, mean, var, False, 0.1, 1e-5)[0]

    assert torch.equal(native, F.batch_norm(x, mean, var, weight, bias))


@pytest.mark.parametrize("training", [False, True])
def test_cpu_results_and_training_statistics_match_torch(monkeypatch: pytest.MonkeyPatch, training: bool) -> None:
    layer = torch.nn.BatchNorm2d(3).train(training)
    with torch.no_grad():
        layer.weight.copy_(torch.tensor([0.5, 1.0, 2.0]))
        layer.running_mean.copy_(torch.tensor([0.1, -0.2, 0.3]))
    patched = torch.nn.BatchNorm2d(3).train(training)
    patched.load_state_dict(layer.state_dict())
    x = torch.randn(2, 3, 4, 4, generator=torch.Generator().manual_seed(0))
    expected = layer(x)

    _pretend(monkeypatch, "win32", "7.16")
    install_rocm_batch_norm_workaround()

    assert torch.equal(patched(x), expected)
    assert torch.equal(patched.running_mean, layer.running_mean)


@pytest.mark.slow
@pytest.mark.skipif(
    not (miopen_batch_norm_is_broken() and torch.cuda.is_available()), reason="needs an AMD GPU on Windows"
)
def test_gpu_inference_matches_the_cpu_on_windows_rocm() -> None:
    layer = torch.nn.BatchNorm2d(3).eval()
    layer.running_mean.copy_(torch.tensor([0.1, -0.2, 0.3]))
    x = torch.randn(2, 3, 16, 16, generator=torch.Generator().manual_seed(0))
    expected = layer(x)
    install_rocm_batch_norm_workaround()

    result = layer.to("cuda")(x.to("cuda")).cpu()

    assert torch.allclose(result, expected, atol=1e-5)
