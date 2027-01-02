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

    def launch(warmup, *, rows=16, packed_rows=16, bias=None, **kwargs):
        monkeypatch.setattr(matmul._matmul_kernel, "warmup", warmup)
        packed = data if packed_rows == len(data) else torch.zeros((packed_rows, 32), dtype=torch.uint8)
        activation_grid = torch.zeros(((packed_rows + 127) // 128 * 128, 4), dtype=torch.uint8)
        return matmul.triton_matmul(
            packed, activation_grid, scale, data, grid, scale, bias, None, rows=rows, tile=(16, 64, 64, 4, 2), **kwargs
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


@pytest.mark.parametrize(
    "rows,padded_rows,separate",
    ((912, 912, False), (112, 112, True), (34, 48, True)),
    ids=("fused-full-chunk", "separate-tail", "separate-padded-audio"),
)
def test_bias_rounding_uses_padded_chunk_rows(launch_matmul, monkeypatch, rows, padded_rows, separate):
    from invokeai.backend.quantization import nvfp4_tuning

    def choose(m, n, k):
        assert (m, n, k) == (padded_rows, 16, 64)
        return separate

    class Compiled:
        asm = {"ptx": "mma.sync.aligned.kind::mxf4nvf4.ue4m3"}

        def __getitem__(self, grid):
            assert grid == ((rows + 15) // 16, 1, 1)
            return lambda *_args: None

    def warmup(*args, **options):
        assert args[-1] is separate
        assert options["num_warps"] == 4 and options["num_stages"] == 2
        if separate:
            assert options["enable_fp_fusion"] is False
        else:
            assert "enable_fp_fusion" not in options
        return Compiled()

    monkeypatch.setattr(nvfp4_tuning, "separate_bias_rounding", choose)
    output = launch_matmul(warmup, rows=rows, packed_rows=padded_rows, bias=torch.zeros(16, dtype=torch.bfloat16))
    assert output.shape == (rows, 16)


def test_unmeasured_bias_rounding_declines_before_compilation(launch_matmul, monkeypatch):
    from invokeai.backend.quantization import nvfp4_tuning
    from invokeai.backend.quantization.nvfp4_triton_matmul import UnsupportedTritonNVFP4Error

    monkeypatch.setattr(nvfp4_tuning, "separate_bias_rounding", lambda *_shape: None)
    with pytest.raises(UnsupportedTritonNVFP4Error, match="unmeasured NVFP4 bias rounding"):
        launch_matmul(
            lambda *_args, **_kwargs: pytest.fail("unmeasured tile compiled"),
            bias=torch.zeros(16, dtype=torch.bfloat16),
        )


def test_biasless_multiply_bypasses_rounding_table(launch_matmul, monkeypatch):
    from invokeai.backend.quantization import nvfp4_tuning
    from invokeai.backend.quantization.nvfp4_triton_matmul import UnsupportedTritonNVFP4Error

    monkeypatch.setattr(nvfp4_tuning, "separate_bias_rounding", lambda *_shape: pytest.fail("biasless lookup"))

    def warmup(*args, **kwargs):
        assert args[-1] is False and "enable_fp_fusion" not in kwargs
        raise UnsupportedTritonNVFP4Error("warmup reached without bias")

    with pytest.raises(UnsupportedTritonNVFP4Error, match="warmup reached"):
        launch_matmul(warmup)


@pytest.mark.slow
@pytest.mark.parametrize("separate", (True, False), ids=("separate", "fused"))
def test_bias_epilogue_matches_expected_fp32_cancellation(monkeypatch, separate):
    pytest.importorskip("triton")
    if not torch.cuda.is_available() or torch.version.hip is not None:
        pytest.skip("requires an NVIDIA CUDA device")
    device = torch.device("cuda", torch.cuda.current_device())
    if torch.cuda.get_device_capability(device) not in ((12, 0), (12, 1)):
        pytest.skip("requires SM 12.0 or SM 12.1 NVFP4 instructions")

    from invokeai.backend.quantization import nvfp4_tuning
    from invokeai.backend.quantization.nvfp4_triton_matmul import triton_matmul

    monkeypatch.setattr(nvfp4_tuning, "separate_bias_rounding", lambda *_shape: separate)
    packed = torch.zeros((16, 32), dtype=torch.uint8, device=device)
    weight = torch.zeros((128, 32), dtype=torch.uint8, device=device)
    packed[:, 0] = 0x50
    weight[:, 0] = 0x20
    grid = torch.full((128, 4), 0x38, dtype=torch.uint8, device=device)
    g = torch.tensor(1.0, dtype=torch.float32, device=device)
    factor = torch.tensor(1 / 3, dtype=torch.float32, device=device)
    bias = torch.full((128,), -1.0, dtype=torch.bfloat16, device=device)
    status = torch.zeros((), dtype=torch.int32, device=device)
    emitted = []

    result = triton_matmul(
        packed,
        grid,
        g,
        weight,
        grid,
        factor,
        bias,
        status,
        rows=9,
        tile=(16, 64, 64, 4, 2),
        inspect_kernel=emitted.append,
    )

    # The dot is exactly 3. Its product with FP32(1/3) rounds to 1 before a separate add.
    expected = torch.full_like(result, 0.0 if separate else 2**-25)
    assert torch.equal(result.view(torch.uint8), expected.view(torch.uint8))
    assert ("fma.rn.f32" in emitted[0]) is not separate
    if separate:
        assert "mul.rn.f32" in emitted[0] and "add.rn.f32" in emitted[0]
