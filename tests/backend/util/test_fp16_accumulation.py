"""`fp16_accumulation_scope` owns torch's process-global `allow_fp16_accumulation` flag.

The flag can be set on a CPU-only torch build (it only records the choice for the cuBLAS matmul), so the scope's
behavior is checked on the real flag; whether a GPU matmul then accumulates in float16 is not testable here.
"""

import threading

import pytest
import torch

from invokeai.backend.model_manager.taxonomy import BaseModelType
from invokeai.backend.util import fp16_accumulation
from invokeai.backend.util.fp16_accumulation import fp16_accumulation_scope

CUDA = torch.device("cuda", 0)
SDXL = BaseModelType.StableDiffusionXL
matmul = torch.backends.cuda.matmul


@pytest.fixture(autouse=True)
def flag_restored(monkeypatch: pytest.MonkeyPatch):
    """The flag and the scope's process-wide state, as a fresh process has them, restored after the test."""
    before = matmul.allow_fp16_accumulation
    matmul.allow_fp16_accumulation = False
    monkeypatch.setattr(fp16_accumulation, "_open_windows", 0)
    monkeypatch.setattr(fp16_accumulation, "_saved_value", False)
    monkeypatch.setattr(torch.version, "hip", None)
    yield
    matmul.allow_fp16_accumulation = before


def test_the_flag_is_on_inside_the_scope_and_restored_after_it() -> None:
    with fp16_accumulation_scope(True, SDXL, torch.float16, CUDA):
        assert matmul.allow_fp16_accumulation
    assert not matmul.allow_fp16_accumulation


def test_a_flag_that_was_already_on_stays_on_after_the_scope() -> None:
    matmul.allow_fp16_accumulation = True

    with fp16_accumulation_scope(True, SDXL, torch.float16, CUDA):
        with fp16_accumulation_scope(True, SDXL, torch.float16, CUDA):
            pass
        assert matmul.allow_fp16_accumulation
    assert matmul.allow_fp16_accumulation


@pytest.mark.parametrize(
    "enabled, base, dtype, device",
    [
        (False, SDXL, torch.float16, CUDA),
        (True, SDXL, torch.bfloat16, CUDA),
        (True, SDXL, torch.float32, CUDA),
        (True, SDXL, torch.float16, torch.device("cpu")),
        (True, SDXL, torch.float16, torch.device("mps")),
        (True, BaseModelType.StableDiffusion2, torch.float16, CUDA),
        (True, BaseModelType.Flux, torch.float16, CUDA),
    ],
    ids=["setting-off", "bf16-model", "fp32-model", "cpu", "mps", "sd2", "flux"],
)
def test_the_scope_leaves_the_flag_alone_unless_a_float16_sd_model_runs_on_cuda(enabled, base, dtype, device) -> None:
    with fp16_accumulation_scope(enabled, base, dtype, device):
        assert not matmul.allow_fp16_accumulation


@pytest.mark.parametrize("base", [BaseModelType.StableDiffusion1, SDXL, BaseModelType.StableDiffusionXLRefiner])
def test_sd1_sdxl_and_the_refiner_get_the_flag(base) -> None:
    with fp16_accumulation_scope(True, base, torch.float16, CUDA):
        assert matmul.allow_fp16_accumulation


def test_a_rocm_build_leaves_the_flag_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    """ROCm reports its devices as cuda; measured on an RX 9060 XT, the flag changes nothing there."""
    monkeypatch.setattr(torch.version, "hip", "7.2.0")

    with fp16_accumulation_scope(True, SDXL, torch.float16, CUDA):
        assert not matmul.allow_fp16_accumulation


def test_the_flag_is_restored_when_the_block_raises() -> None:
    with pytest.raises(RuntimeError, match="denoise failed"):
        with fp16_accumulation_scope(True, SDXL, torch.float16, CUDA):
            raise RuntimeError("denoise failed")

    assert not matmul.allow_fp16_accumulation


def test_overlapping_scopes_of_two_threads_keep_the_flag_on_until_the_last_exits() -> None:
    """A enters, B enters, A exits, B exits: with a plain save/restore B would restore the True it saw inside A's
    window and leave the flag on for good."""
    a_inside, b_inside, a_done = threading.Event(), threading.Event(), threading.Event()
    seen_by_b_after_a_left: list[bool] = []

    def thread_a() -> None:
        with fp16_accumulation_scope(True, SDXL, torch.float16, CUDA):
            a_inside.set()
            assert b_inside.wait(timeout=30)
        a_done.set()

    def thread_b() -> None:
        assert a_inside.wait(timeout=30)
        with fp16_accumulation_scope(True, SDXL, torch.float16, CUDA):
            b_inside.set()
            assert a_done.wait(timeout=30)
            seen_by_b_after_a_left.append(matmul.allow_fp16_accumulation)

    threads = [threading.Thread(target=thread_a), threading.Thread(target=thread_b)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)

    assert seen_by_b_after_a_left == [True]
    assert not matmul.allow_fp16_accumulation
