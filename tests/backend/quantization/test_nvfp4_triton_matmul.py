import ast
from concurrent.futures import CancelledError
from contextlib import nullcontext

import pytest
import torch


@pytest.fixture
def launch_matmul(monkeypatch):
    pytest.importorskip("triton")
    from invokeai.backend.quantization import nvfp4_triton_matmul as matmul

    monkeypatch.setattr(torch.cuda, "device", lambda _device: nullcontext())
    data = torch.zeros((16, 32), dtype=torch.uint8)
    grid = torch.zeros((128, 4), dtype=torch.uint8)
    scale = torch.ones(())

    def launch(warmup, **kwargs):
        monkeypatch.setattr(matmul._matmul_kernel, "warmup", warmup)
        return matmul.triton_matmul(
            data, grid, scale, data, grid, scale, None, None, rows=16, tile=(16, 64, 64, 4, 2), **kwargs
        )

    return launch


@pytest.mark.parametrize("phase", ("compile", "launch"))
@pytest.mark.parametrize("resources_exceeded", (True, False), ids=("out-of-resources", "unknown-cuda-error"))
def test_triton_matmul_classifies_only_known_resource_rejections(launch_matmul, phase, resources_exceeded):
    from triton.runtime.errors import OutOfResources

    from invokeai.backend.quantization import nvfp4_triton_matmul as matmul

    error = (
        OutOfResources(131072, 98304, "shared memory")
        if resources_exceeded
        else RuntimeError("CUDA error: an illegal memory access was encountered")
    )

    class Compiled:
        asm = {"ptx": "mma.sync.aligned.kind::mxf4nvf4.ue4m3"}

        def __getitem__(self, _grid):
            raise error

    def warmup(*_args, **_kwargs):
        if phase == "compile":
            raise error
        return Compiled()

    with pytest.raises(RuntimeError, match="shared memory" if resources_exceeded else "illegal memory") as raised:
        launch_matmul(warmup)

    if resources_exceeded:
        assert isinstance(raised.value, matmul.UnsupportedTritonNVFP4Error)
        assert raised.value.__cause__ is error
    else:
        assert raised.value is error


def test_binary_only_specialization_is_declined_before_launch(launch_matmul):
    from invokeai.backend.quantization.nvfp4_triton_matmul import UnsupportedTritonNVFP4Error

    class BinaryOnlyKernel:
        asm = {"cubin": b"binary"}

        def __getitem__(self, _grid):
            pytest.fail("unverified binary must not launch")

    with pytest.raises(UnsupportedTritonNVFP4Error, match="cannot verify"):
        launch_matmul(lambda *_args, **_kwargs: BinaryOnlyKernel(), inspect_kernel=pytest.fail)


def test_compilation_error_marks_tile_unsupported(launch_matmul):
    from triton.compiler.errors import CompilationError

    from invokeai.backend.quantization.nvfp4_triton_matmul import UnsupportedTritonNVFP4Error

    error = CompilationError(None, ast.Pass(), "unsupported dot layout")

    def warmup(*_args, **_kwargs):
        raise error

    with pytest.raises(UnsupportedTritonNVFP4Error, match="cannot compile") as caught:
        launch_matmul(warmup)

    assert caught.value.__cause__ is error


@pytest.mark.parametrize(
    "foreign_error",
    (
        torch.OutOfMemoryError("CUDA out of memory"),
        CancelledError(),
        RuntimeError("CUDA error: an illegal memory access was encountered"),
        ValueError("unexpected compiler hook failure"),
    ),
    ids=("oom", "cancellation", "fatal-device", "unknown"),
)
@pytest.mark.parametrize("suppress_context", (False, True), ids=("explicit-cause", "suppressed-context"))
def test_compilation_error_preserves_nested_foreign_failure(launch_matmul, foreign_error, suppress_context):
    from triton.compiler.errors import CompilationError

    def warmup(*_args, **_kwargs):
        try:
            try:
                raise foreign_error
            except Exception as error:
                raise CompilationError(None, ast.Pass(), "lowering failed") from (None if suppress_context else error)
        except CompilationError as error:
            raise CompilationError(None, ast.Pass(), "JIT call failed") from error

    with pytest.raises(type(foreign_error)) as caught:
        launch_matmul(warmup)

    assert caught.value is foreign_error
