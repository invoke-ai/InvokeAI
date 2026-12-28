from pathlib import Path

import pytest
import torch

from invokeai.backend.quantization.dense_weights import FP8_DTYPE, read_dense_weights
from scripts.benchmark_dense_weight_conversion import (
    check_bytes,
    installed_checkpoint_digest,
    require_checkpoint_plan,
    write_fixture,
)


def test_benchmark_parity_checks_fp8_codes_bit_for_bit(tmp_path: Path) -> None:
    path = tmp_path / "weight.safetensors"
    write_fixture(path, (16, 256), "outliers")
    model = torch.nn.Module()
    model.proj = torch.nn.Linear(256, 16, bias=False, device="meta")

    def read():
        return read_dense_weights(
            path,
            model,
            torch.bfloat16,
            storage="fp8_invokeai",
            device=torch.device("cpu"),
            targets=frozenset({"proj"}),
            skip_patterns=(),
            reserve=lambda *_args, **_kwargs: None,
            select=None,
            convert=None,
        )

    reference, candidate = read(), read()
    assert reference is not None and candidate is not None
    check_bytes(reference, candidate, "fp8_invokeai")

    # A sign-bit change in a zero code is invisible after decoding to a float.
    candidate.state_dict["proj.weight"][0, 0] = torch.tensor(-0.0).to(FP8_DTYPE)
    with pytest.raises(AssertionError, match="Result bytes differ for proj.weight"):
        check_bytes(reference, candidate, "fp8_invokeai")


def test_checkpoint_plan_accepts_mixed_fp8_and_requires_all_cuda_int8() -> None:
    gpu, cpu = torch.device("cuda:1"), torch.device("cpu")
    mixed = {"large": gpu, "small": cpu}
    require_checkpoint_plan(mixed, "cuda", "fp8_invokeai", gpu, None)
    require_checkpoint_plan({"small": cpu}, "cpu", "fp8_invokeai", gpu, None)
    with pytest.raises(RuntimeError, match="int8 checkpoint cannot qualify on cuda"):
        require_checkpoint_plan(mixed, "cuda", "int8", gpu, None)
    with pytest.raises(RuntimeError, match="fp8_invokeai checkpoint cannot qualify on cuda"):
        require_checkpoint_plan({"small": cpu}, "cuda", "fp8_invokeai", gpu, None)


def test_checkpoint_digest_counts_installed_layers_and_tracks_scale_bytes() -> None:
    model = torch.nn.Module()
    model.proj = torch.nn.Module()
    model.proj.register_buffer("weight", torch.tensor([[1.0, -0.0]]).to(FP8_DTYPE))
    model.proj.register_buffer("weight_scale", torch.tensor(0.5, dtype=torch.float32))

    digest = installed_checkpoint_digest(model, "fp8_invokeai", {"proj"}, hash_payloads=True)
    assert digest and installed_checkpoint_digest(model, "fp8_invokeai", {"proj"}, hash_payloads=True) == digest
    model.proj.weight_scale.fill_(1.0)
    assert installed_checkpoint_digest(model, "fp8_invokeai", {"proj"}, hash_payloads=True) != digest

    with pytest.raises(RuntimeError, match="Installed fp8_invokeai layers differ"):
        installed_checkpoint_digest(model, "fp8_invokeai", {"proj", "missing"}, hash_payloads=False)
