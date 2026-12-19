"""`SingleFileCheckpoint` owns the quantized single-file load sequence, so the order is proven here once.

Every cell loads a real state dict into a tiny CPU module -- three Linears (one under a skip pattern), a norm and an
embedding -- and checks the end state against references computed from the payload builders, not from the helpers
under test: each layer's storage and decoded weight, the one reservation (made before anything widened, sized to what
the load holds plus the recovered scales), `load` seeing the cast dict before any scale is attached, and the dict
cleared afterwards. The compute dtype is bf16, but nothing here multiplies in it: decoded weights are read at float32.
"""

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import pytest
import torch

from invokeai.backend.quantization import fp8_scaled
from invokeai.backend.quantization.dequantizing_linear import DequantizingLinear
from invokeai.backend.quantization.int8_convrot import Int4ConvrotLinear, Int8ConvrotLinear
from invokeai.backend.quantization.nvfp4 import NVFP4Linear, split_nvfp4_rows
from invokeai.backend.quantization.single_file_checkpoint import (
    InstalledCheckpoint,
    KeyConversion,
    SingleFileCheckpoint,
)
from invokeai.backend.util.state_dict_loading import load_state_dict_ignoring_extras
from tests.fixtures.quantized_payloads import (
    comfy_quant_marker,
    convrot_w4a4_marker,
    mxfp8_marker,
    mxfp8_tensors,
    nvfp4_signed_tensors,
    quantize_convrot,
    quantize_convrot_int4,
    quantize_per_row_fp8,
    quantize_scaled_fp8,
)

IN, OUT = 256, 128  # one convrot group wide, one nvfp4 / MXFP8 tile tall
DTYPE = torch.bfloat16
SKIP = ("guard",)
LINEARS = ("proj", "aux", "guard")
CONVROT = {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": IN}


class _Tiny(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        for name in LINEARS:
            self.add_module(name, torch.nn.Linear(IN, OUT))
        self.norm = torch.nn.LayerNorm(OUT)
        self.embed = torch.nn.Embedding(16, IN)


def _dense(prefix: Callable[[str], str] = lambda name: name) -> dict[str, torch.Tensor]:
    """Every tensor of `_Tiny`, stored float32 so the cast to the compute dtype is observable."""
    generator = torch.Generator().manual_seed(0)
    with torch.device("meta"):
        shapes = {key: tensor.shape for key, tensor in _Tiny().state_dict().items()}
    return {
        f"{prefix(key.rsplit('.', 1)[0])}.{key.rsplit('.', 1)[1]}": torch.randn(shape, generator=generator)
        for key, shape in shapes.items()
    }


@dataclass
class Expect:
    module: type
    dtype: torch.dtype
    weight: torch.Tensor  # the float32 weight the layer must decode to
    exact: bool = True


@dataclass
class Built:
    sd: dict[str, torch.Tensor]
    expect: dict[str, Expect]
    scale_bytes: int = 0  # recovered scales the reservation must cover beyond the dict
    attached: frozenset[str] = frozenset()
    fp8_kept: int = 0
    int8_kept: frozenset[str] = frozenset()
    int8_marked: int = 0
    nvfp4_packed: int = 0
    nvfp4_marked: int = 0
    nvfp4_input_scales: dict[str, torch.Tensor] = field(default_factory=dict)
    nvfp4_full_precision: frozenset[str] = frozenset()
    header: dict[str, Any] = field(default_factory=dict)


def _bf16(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.to(DTYPE).float()


def _plain_expect(sd: dict[str, torch.Tensor]) -> dict[str, Expect]:
    """What each layer becomes when nothing about it is quantized."""
    expect = {name: Expect(torch.nn.Linear, DTYPE, _bf16(sd[f"{name}.weight"])) for name in LINEARS}
    expect["norm"] = Expect(torch.nn.LayerNorm, DTYPE, _bf16(sd["norm.weight"]))
    expect["embed"] = Expect(torch.nn.Embedding, DTYPE, _bf16(sd["embed.weight"]))
    return expect


def _dense_case(keep: bool) -> Built:
    sd = _dense()
    return Built(sd, _plain_expect(sd))


def _raw_fp8(keep: bool) -> Built:
    sd = _dense()
    expect = _plain_expect(sd)
    for name in ("proj", "guard", "embed"):
        sd[f"{name}.weight"] = sd[f"{name}.weight"].to(torch.float8_e4m3fn)
        expect[name].weight = sd[f"{name}.weight"].float()  # e4m3 widens to bf16 exactly
    if keep:  # only a Linear's weight outside the skip patterns stays fp8
        expect["proj"].dtype = torch.float8_e4m3fn
    return Built(sd, expect, fp8_kept=int(keep))


def _scaled_fp8(keep: bool) -> Built:
    sd = _dense()
    expect = _plain_expect(sd)
    for name in ("proj", "guard", "embed"):
        payload = quantize_scaled_fp8(sd[f"{name}.weight"])
        sd[f"{name}.weight"], sd[f"{name}.weight_scale"] = payload.codes, payload.scale
        expect[name].weight = payload.dequantized if keep and name == "proj" else _bf16(payload.dequantized)
    if keep:  # the skip-patterned Linear and the embedding are folded with their scales either way
        expect["proj"].dtype = torch.float8_e4m3fn
    return Built(sd, expect, scale_bytes=3 * 4, attached=frozenset({"proj"} if keep else ()), fp8_kept=int(keep))


def _block_scaled_fp8(keep: bool) -> Built:
    """A [2, 2] block grid: `scaled_mm` cannot apply it, so the layer is folded even where fp8 is kept."""
    sd = _dense()
    expect = _plain_expect(sd)
    grid = torch.tensor([[0.5, 0.25], [0.125, 1.0]])
    expanded = grid.repeat_interleave(OUT // 2, dim=0).repeat_interleave(IN // 2, dim=1)
    for name in ("proj", "guard"):
        codes = (sd[f"{name}.weight"] / expanded).to(torch.float8_e4m3fn)
        sd[f"{name}.weight"], sd[f"{name}.weight_scale"] = codes, grid.clone()
        expect[name].weight = _bf16(codes.float() * expanded)
    return Built(sd, expect, scale_bytes=2 * grid.numel() * 4)


def _mxfp8(keep: bool) -> Built:
    sd = _dense()
    expect = _plain_expect(sd)
    exponents = 124 + torch.arange(OUT * IN // 32).reshape(OUT, IN // 32) % 7
    for name in ("proj", "guard"):
        tensors, scale = mxfp8_tensors(name, exponents)
        sd.update(tensors)
        sd[f"{name}.comfy_quant"] = comfy_quant_marker(mxfp8_marker())
        expect[name].weight = scale.repeat_interleave(32, dim=1)  # all-ones weight; powers of two survive bf16
    return Built(sd, expect, scale_bytes=2 * exponents.numel() * 4)


def _per_row_int8(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    scale = weight.abs().amax(dim=1, keepdim=True) / 127.0
    codes = torch.clamp(torch.round(weight / scale), -128, 127).to(torch.int8)
    return codes, scale, codes.float() * scale


def _int8(convrot: bool) -> Callable[[bool], Built]:
    def build(keep: bool) -> Built:
        sd = _dense()
        expect = _plain_expect(sd)
        for name in ("proj", "guard"):
            if convrot:
                codes, scale, decoded = quantize_convrot(sd[f"{name}.weight"])
            else:
                codes, scale, decoded = _per_row_int8(sd[f"{name}.weight"])
            sd[f"{name}.weight"], sd[f"{name}.weight_scale"] = codes, scale
            sd[f"{name}.comfy_quant"] = comfy_quant_marker(CONVROT if convrot else {"format": "int8_tensorwise"})
            expect[name].weight = decoded
        # A W8A8 activation scale: nothing on this path consumes it, so it must not reach the load.
        sd["proj.input_scale"] = torch.tensor(0.5)
        expect["proj"] = Expect(Int8ConvrotLinear, torch.int8, expect["proj"].weight, exact=False)
        expect["guard"] = Expect(torch.nn.Linear, DTYPE, _bf16(expect["guard"].weight), exact=False)
        return Built(sd, expect, int8_kept=frozenset({"proj"}), int8_marked=2)

    return build


def _int4(keep: bool) -> Built:
    sd = _dense()
    expect = _plain_expect(sd)
    for name in ("proj", "guard"):
        packed, scale, decoded = quantize_convrot_int4(sd[f"{name}.weight"])
        sd[f"{name}.weight"], sd[f"{name}.weight_scale"] = packed, scale
        sd[f"{name}.comfy_quant"] = comfy_quant_marker(convrot_w4a4_marker(group_size=IN))
        expect[name].weight = decoded
    expect["proj"] = Expect(Int4ConvrotLinear, torch.int8, expect["proj"].weight, exact=False)
    expect["guard"] = Expect(torch.nn.Linear, DTYPE, _bf16(expect["guard"].weight), exact=False)
    return Built(sd, expect, int8_kept=frozenset({"proj"}), int8_marked=2)


def _signs(seed: int) -> torch.Tensor:
    return torch.rand(OUT, IN, generator=torch.Generator().manual_seed(seed)) > 0.5


def _nvfp4(keep: bool) -> Built:
    sd = _dense()
    expect = _plain_expect(sd)
    for seed, name in enumerate(("proj", "guard")):
        tensors, weight = nvfp4_signed_tensors(name, _signs(seed))
        sd.update(tensors)
        sd[f"{name}.comfy_quant"] = comfy_quant_marker({"format": "nvfp4"})
        expect[name].weight = weight
    # A calibrated activation scale and the producer's full-precision flag on the layer that stays packed:
    # both must ride the pipeline through to the module, and the scale's four bytes are part of what the
    # reservation covers beyond the dict. The guard layer is decoded, so it carries neither.
    sd["proj.input_scale"] = torch.tensor(0.25)
    expect["proj"].module, expect["proj"].dtype = NVFP4Linear, torch.uint8
    return Built(
        sd,
        expect,
        scale_bytes=torch.float32.itemsize,
        nvfp4_packed=1,
        nvfp4_marked=2,
        nvfp4_input_scales={"proj": torch.tensor(0.25)},
        nvfp4_full_precision=frozenset({"proj"}),
        header={"proj": {"format": "nvfp4", "full_precision_matrix_mult": True}},
    )


def _int8_and_nvfp4(keep: bool) -> Built:
    sd = _dense()
    expect = _plain_expect(sd)
    codes, scale, decoded = quantize_convrot(sd["proj.weight"])
    sd["proj.weight"], sd["proj.weight_scale"] = codes, scale
    sd["proj.comfy_quant"] = comfy_quant_marker(CONVROT)
    expect["proj"] = Expect(Int8ConvrotLinear, torch.int8, decoded, exact=False)
    tensors, weight = nvfp4_signed_tensors("aux", _signs(1))
    sd.update(tensors)
    sd["aux.comfy_quant"] = comfy_quant_marker({"format": "nvfp4"})
    expect["aux"] = Expect(NVFP4Linear, torch.uint8, weight)
    return Built(sd, expect, int8_kept=frozenset({"proj"}), int8_marked=1, nvfp4_packed=1, nvfp4_marked=1)


FORMATS: dict[str, Callable[[bool], Built]] = {
    "dense": _dense_case,
    "raw_fp8": _raw_fp8,
    "scaled_fp8_per_tensor": _scaled_fp8,
    "scaled_fp8_block_grid": _block_scaled_fp8,
    "mxfp8": _mxfp8,
    "int8_tensorwise": _int8(convrot=False),
    "int8_tensorwise_convrot": _int8(convrot=True),
    "int4_packed": _int4,
    "nvfp4": _nvfp4,
    "int8_and_nvfp4": _int8_and_nvfp4,
}


def _dtypes(sd: dict[str, Any]) -> dict[str, torch.dtype]:
    return {key: tensor.dtype for key, tensor in sd.items()}


@dataclass
class Run:
    model: torch.nn.Module
    installed: InstalledCheckpoint
    checkpoint: SingleFileCheckpoint
    reserved: list[int]
    dtypes_before_install: dict[str, torch.dtype]
    dtypes_at_reserve: list[dict[str, torch.dtype]]
    load_bytes: int
    load_dtypes: dict[str, torch.dtype]
    channels_during_install: list[tuple[int, int, int]]


def _attached(model: torch.nn.Module) -> list[str]:
    return [name for name, module in model.named_modules() if hasattr(module, "_fp8_full_precision_matmul")]


def _recover(sd: dict[str, Any], *, header: dict[str, Any] | None = None, **kwargs: Any) -> SingleFileCheckpoint:
    header = header or {}
    options: dict[str, Any] = {
        "int8_in_header": True,
        "int8": True,
        "accept_int4": True,
        "nvfp4": True,
        "scaled_fp8": True,
        **kwargs,
    }
    return SingleFileCheckpoint.recover(sd, what="Tiny", header_layers=header, **options)


def _install(checkpoint: SingleFileCheckpoint, *, keep: bool, dense: bool = False) -> Run:
    with torch.device("meta"):
        model = _Tiny()
    sd = checkpoint.state_dict
    reserved: list[int] = []
    at_reserve: list[dict[str, torch.dtype]] = []
    seen: dict[str, Any] = {}
    channels: list[tuple[int, int, int]] = []
    # Views a family could have taken before `install`: they must not keep the side channels reachable either.
    views = (checkpoint.int8_layers, checkpoint.fp8_layers, checkpoint.nvfp4_payloads)

    def held() -> tuple[int, int, int]:
        current = (checkpoint.int8_layers, checkpoint.fp8_layers, checkpoint.nvfp4_payloads)
        return tuple(sum(len(channel) for channel in pair) for pair in zip(views, current, strict=True))

    def reserve(amount: int, *, host_bytes_needed: int) -> None:
        reserved.append(amount)
        at_reserve.append(_dtypes(sd))
        channels.append(held())

    def load(state_dict: dict[str, Any]) -> None:
        seen["bytes"] = sum(tensor.nelement() * tensor.element_size() for tensor in state_dict.values())
        seen["dtypes"] = _dtypes(state_dict)
        channels.append(held())
        load_state_dict_ignoring_extras(model, state_dict, source="tiny", assign=True)

    before = _dtypes(sd)
    installed = checkpoint.install(
        model,
        DTYPE,
        keep_fp8=keep,
        reserve=reserve,
        load=load,
        logger=logging.getLogger(__name__),
        skip_patterns=SKIP,
        dense=dense,
    )
    channels.append(held())
    return Run(model, installed, checkpoint, reserved, before, at_reserve, seen["bytes"], seen["dtypes"], channels)


def _decoded(module: torch.nn.Module) -> torch.Tensor:
    if isinstance(module, DequantizingLinear):
        return module._dequantized_weight(torch.device("cpu"), torch.float32)
    scale = getattr(module, "weight_scale", None)
    if scale is None:
        return module.weight.float()
    # A per-tensor scale or one per output row; the row scale runs down the first axis.
    return module.weight.float() * (scale.reshape(-1, 1) if scale.numel() > 1 else scale)


# A family that decodes no scaled fp8 still loads every format without a scale: dense, raw fp8 and int8.
CASES = [(fmt, True) for fmt in FORMATS] + [(fmt, False) for fmt in ("dense", "raw_fp8", "int8_tensorwise_convrot")]


@pytest.mark.parametrize("keep", [True, False], ids=["keep", "fold"])
@pytest.mark.parametrize(
    ("fmt", "scaled_fp8"), CASES, ids=[fmt if scaled else f"{fmt}-no_scaled_fp8" for fmt, scaled in CASES]
)
def test_each_format_loads_to_its_reference_with_one_reservation(
    fmt: str, scaled_fp8: bool, keep: bool, caplog
) -> None:
    built = FORMATS[fmt](keep)
    stored = built.sd

    run = _install(_recover(stored, header=built.header, scaled_fp8=scaled_fp8), keep=keep)

    for name, expect in built.expect.items():
        module = run.model.get_submodule(name)
        assert type(module) is expect.module, name
        assert module.weight.dtype is expect.dtype, name
        if expect.exact:
            assert torch.equal(_decoded(module), expect.weight), name
        else:
            torch.testing.assert_close(_decoded(module), expect.weight, rtol=1.6e-2, atol=1e-5, msg=name)
    assert set(_attached(run.model)) == built.attached
    # A packed layer's captured activation scale rides as a non-persistent buffer beside its weight, and the
    # producer's full-precision flag as a plain attribute -- neither re-emitted by a state_dict.
    for name, scale in built.nvfp4_input_scales.items():
        module = run.model.get_submodule(name)
        assert torch.equal(module.input_scale, scale), name
        assert module.input_scale.device == module.weight.device, name
        assert "input_scale" not in module.state_dict(), name
    for name in built.nvfp4_full_precision:
        assert run.model.get_submodule(name).full_precision_matmul is True, name

    assert len(run.reserved) == 1
    assert run.dtypes_at_reserve == [run.dtypes_before_install], "the dict was widened before room was reserved"
    assert run.reserved[0] == run.load_bytes + built.scale_bytes

    # `load` saw the dict exactly as the module holds it: cast, nothing extra.
    assert run.load_dtypes == {key: tensor.dtype for key, tensor in run.model.state_dict().items()}
    assert stored == {}
    # The object gave up its side channels before the fold, so nothing it holds pins a scale grid or a payload.
    assert run.channels_during_install == [(0, 0, 0)] * 3

    installed = run.installed
    assert set(installed.int8_layers) == built.int8_kept
    assert installed.int8_marked == built.int8_marked
    assert set(installed.fp8_layers) == built.attached
    assert installed.fp8_attached == len(built.attached)
    assert installed.fp8_kept == built.fp8_kept
    assert (installed.nvfp4_packed, installed.nvfp4_marked) == (built.nvfp4_packed, built.nvfp4_marked)
    assert "did not receive" not in caplog.text


def test_install_is_single_use_and_leaves_nothing_behind() -> None:
    checkpoint = _recover(_scaled_fp8(True).sd)
    _install(checkpoint, keep=True)

    assert (checkpoint.state_dict, checkpoint.fp8_layers, checkpoint.int8_layers, checkpoint.nvfp4_payloads) == (
        {},
        {},
        {},
        {},
    )
    with pytest.raises(RuntimeError, match="already been installed"):
        _install(checkpoint, keep=True)
    with pytest.raises(TypeError, match="recover"):
        SingleFileCheckpoint()


@pytest.mark.parametrize(
    "fmt",
    [
        "raw_fp8",
        "scaled_fp8_per_tensor",
        "scaled_fp8_block_grid",
        "int8_tensorwise_convrot",
        "nvfp4",
        "int8_and_nvfp4",
    ],
)
def test_dense_decodes_published_payloads_once_and_reserves_dense_weights(fmt: str) -> None:
    built = FORMATS[fmt](True)
    run = _install(_recover(built.sd, header=built.header), keep=True, dense=True)

    for name, expect in built.expect.items():
        module = run.model.get_submodule(name)
        assert isinstance(module, torch.nn.Linear) if name in LINEARS else type(module) is expect.module
        assert not isinstance(module, DequantizingLinear), name
        torch.testing.assert_close(_decoded(module), _bf16(expect.weight), rtol=1.6e-2, atol=1e-5, msg=name)
    assert not run.installed.fp8_layers
    assert run.installed.fp8_attached == run.installed.fp8_kept == run.installed.nvfp4_packed == 0
    assert not run.installed.int8_layers
    assert run.reserved == [run.load_bytes + (built.scale_bytes if fmt.startswith("scaled_fp8") else 0)]
    assert run.load_dtypes == {key: tensor.dtype for key, tensor in run.model.state_dict().items()}
    assert run.checkpoint.state_dict == {}


def test_dense_decodes_a_fused_fp8_weight_after_splitting_its_scale() -> None:
    sd = _dense()
    payload = quantize_per_row_fp8(_fused(sd))
    sd["fused.weight"], sd["fused.weight_scale"] = payload.codes, payload.scale
    checkpoint = _recover(sd, convert=_SplitFused().conversion())

    run = _install(checkpoint, keep=True, dense=True)

    for name, rows in (("proj", slice(0, OUT)), ("aux", slice(OUT, None))):
        assert type(run.model.get_submodule(name)) is torch.nn.Linear
        torch.testing.assert_close(run.model.get_submodule(name).weight, payload.dequantized[rows].to(DTYPE))
    assert not run.installed.fp8_layers
    assert run.installed.fp8_kept == run.installed.fp8_attached == 0


def test_dense_folds_scaled_fp8_before_casting_plain_fp8_in_admitted_order(monkeypatch) -> None:
    import invokeai.backend.quantization.single_file_checkpoint as checkpoint_module

    width = 1024
    sd: dict[str, torch.Tensor] = {
        f"{name}.weight": torch.ones(width, width, dtype=torch.float8_e4m3fn) for name in ("a", "b", "c", "z")
    }
    sd["z.weight_scale"] = torch.tensor(2.0, dtype=torch.float32)
    checkpoint = SingleFileCheckpoint.recover(
        sd,
        what="Dense order test",
        header_layers={},
        int8_in_header=False,
        int8=False,
        accept_int4=False,
        nvfp4=False,
        scaled_fp8=True,
    )
    model = torch.nn.Module()
    with torch.device("meta"):
        for name in ("a", "b", "c", "z"):
            model.add_module(name, torch.nn.Linear(width, width, bias=False))

    original_cast = checkpoint_module.cast_dense_aliases
    observed: list[tuple[torch.dtype, ...]] = []

    def check_order(state_dict, dtype, aliases, **kwargs):
        observed.append(tuple(state_dict[f"{name}.weight"].dtype for name in ("a", "b", "c", "z")))
        original_cast(state_dict, dtype, aliases, **kwargs)

    monkeypatch.setattr(checkpoint_module, "cast_dense_aliases", check_order)
    asked: list[tuple[int, dict[str, int]]] = []

    def reserve(bytes_needed: int, **kwargs: int) -> None:
        asked.append((bytes_needed, kwargs))

    checkpoint.install(
        model,
        torch.bfloat16,
        keep_fp8=True,
        reserve=reserve,
        load=lambda state_dict: load_state_dict_ignoring_extras(model, state_dict, source="Dense order", assign=True),
        logger=logging.getLogger(__name__),
        skip_patterns=(),
        dense=True,
    )

    elements = width * width
    fold_output_bytes = elements * torch.bfloat16.itemsize
    fold_transient_bytes = elements * torch.float32.itemsize * 2
    assert observed == [
        (
            torch.float8_e4m3fn,
            torch.float8_e4m3fn,
            torch.float8_e4m3fn,
            torch.bfloat16,
        )
    ]
    assert asked[0][1]["host_bytes_needed"] >= fold_output_bytes + fold_transient_bytes
    assert all(module.weight.dtype is torch.bfloat16 for module in model.children())


def test_dense_scaled_fp8_alias_representative_can_follow_state_dict_order(monkeypatch) -> None:
    import invokeai.backend.quantization.single_file_checkpoint as checkpoint_module

    sd = _dense()
    payload = quantize_scaled_fp8(sd["proj.weight"])
    sd["proj.weight"], sd["aux.weight"] = payload.codes, payload.codes
    sd["proj.weight_scale"], sd["aux.weight_scale"] = payload.scale, payload.scale
    # Weight paths stay in model order while recovered scale entries pick `aux` as the decode representative.
    ordered = {
        key: value
        for key, value in sd.items()
        if key not in {"proj.weight", "aux.weight", "proj.weight_scale", "aux.weight_scale"}
    }
    ordered = {
        **{"proj.weight": sd["proj.weight"], "aux.weight": sd["aux.weight"]},
        **ordered,
        "aux.weight_scale": sd["aux.weight_scale"],
        "proj.weight_scale": sd["proj.weight_scale"],
    }
    calls = 0
    original_decoder = checkpoint_module.dequantize_fp8_scaled

    def decode(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original_decoder(*args, **kwargs)

    monkeypatch.setattr(checkpoint_module, "dequantize_fp8_scaled", decode)
    run = _install(_recover(ordered), keep=True, dense=True)

    assert calls == 1
    assert run.model.proj.weight.untyped_storage().data_ptr() == run.model.aux.weight.untyped_storage().data_ptr()


def test_dense_alias_cast_propagates_allocation_failures() -> None:
    from invokeai.backend.quantization.dense_decode import cast_dense_aliases

    class CastFailure:
        def is_floating_point(self) -> bool:
            return True

        def to(self, _dtype: torch.dtype) -> torch.Tensor:
            raise RuntimeError("out of memory")

    with pytest.raises(RuntimeError, match="out of memory"):
        cast_dense_aliases({"plain.weight": CastFailure()}, torch.bfloat16, {})


@pytest.mark.parametrize("scheme", ["fp8", "int8", "nvfp4"])
def test_dense_decodes_shared_quantized_weight_views_once_and_preserves_ties(scheme: str, monkeypatch) -> None:
    import invokeai.backend.quantization.int8_convrot as int8_module
    import invokeai.backend.quantization.nvfp4 as nvfp4_module
    import invokeai.backend.quantization.single_file_checkpoint as checkpoint_module

    sd = _dense()
    decoder_calls = 0

    if scheme == "fp8":
        payload = quantize_scaled_fp8(sd["proj.weight"])
        for path in ("proj", "aux"):
            sd[f"{path}.weight"], sd[f"{path}.weight_scale"] = payload.codes, payload.scale
        original_decoder = checkpoint_module.dequantize_fp8_scaled

        def decode_fp8(*args, **kwargs):
            nonlocal decoder_calls
            decoder_calls += 1
            return original_decoder(*args, **kwargs)

        monkeypatch.setattr(checkpoint_module, "dequantize_fp8_scaled", decode_fp8)
    elif scheme == "int8":
        codes, scale, _decoded = quantize_convrot(sd["proj.weight"])
        for path in ("proj", "aux"):
            sd[f"{path}.weight"], sd[f"{path}.weight_scale"] = codes, scale
            sd[f"{path}.comfy_quant"] = comfy_quant_marker(CONVROT)
        original_decoder = int8_module.dequantize_convrot_weight

        def decode_int8(*args, **kwargs):
            nonlocal decoder_calls
            decoder_calls += 1
            return original_decoder(*args, **kwargs)

        monkeypatch.setattr(int8_module, "dequantize_convrot_weight", decode_int8)
    else:
        tensors, _decoded = nvfp4_signed_tensors("proj", _signs(42))
        sd.update(tensors)
        for suffix in ("weight", "weight_scale", "weight_scale_2"):
            sd[f"aux.{suffix}"] = sd[f"proj.{suffix}"]
        for path in ("proj", "aux"):
            sd[f"{path}.comfy_quant"] = comfy_quant_marker({"format": "nvfp4"})
        original_decoder = nvfp4_module.dequantize_nvfp4_weight

        def decode_nvfp4(*args, **kwargs):
            nonlocal decoder_calls
            decoder_calls += 1
            return original_decoder(*args, **kwargs)

        monkeypatch.setattr(nvfp4_module, "dequantize_nvfp4_weight", decode_nvfp4)

    run = _install(_recover(sd), keep=True, dense=True)

    assert decoder_calls == 1
    assert run.model.proj.weight.untyped_storage().data_ptr() == run.model.aux.weight.untyped_storage().data_ptr()


def test_dense_rejects_nonfinite_fp8_cast_before_loading() -> None:
    sd = _dense()
    sd["proj.weight"] = sd["proj.weight"].to(torch.float8_e4m3fn)
    sd["proj.weight"][0, 0] = float("nan")
    loaded = False
    checkpoint = _recover(sd)
    with torch.device("meta"):
        model = _Tiny()

    def load(_state_dict: dict[str, Any]) -> None:
        nonlocal loaded
        loaded = True

    with pytest.raises(ValueError, match="fp8 layer 'proj'.*finite dense values"):
        checkpoint.install(
            model,
            DTYPE,
            keep_fp8=True,
            reserve=lambda _amount, *, host_bytes_needed: None,
            load=load,
            logger=logging.getLogger(__name__),
            skip_patterns=SKIP,
            dense=True,
        )
    assert not loaded


def test_dense_rejects_unsupported_int8_before_reserving() -> None:
    sd = _int8(convrot=True)(False).sd
    sd["proj.comfy_quant"] = comfy_quant_marker({"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 2})
    checkpoint = _recover(sd)
    with torch.device("meta"):
        model = _Tiny()
    reserved: list[int] = []

    with pytest.raises(ValueError, match="power of 4"):
        checkpoint.install(
            model,
            DTYPE,
            keep_fp8=True,
            reserve=lambda amount, *, host_bytes_needed: reserved.append(amount),
            load=lambda _state_dict: None,
            logger=logging.getLogger(__name__),
            skip_patterns=SKIP,
            dense=True,
        )
    assert reserved == []


def test_generated_fp8_scale_is_attached_as_a_nonpersistent_buffer_and_marked() -> None:
    # Exercise the explicit generated contract on an ordinary scaled payload from the reader.
    checkpoint = _recover(_scaled_fp8(True).sd)
    run = _install_generated(checkpoint, {"proj"})
    layer = run.model.proj

    assert layer._fp8_generated is True
    assert layer.weight_scale.dtype is torch.float32 and layer.weight_scale.numel() == 1
    assert "weight_scale" not in layer.state_dict()
    assert not hasattr(layer, "input_scale")
    assert run.reserved[0] >= run.load_bytes + layer.weight_scale.nelement() * layer.weight_scale.element_size()


def _install_generated(checkpoint: SingleFileCheckpoint, paths: set[str]) -> Run:
    with torch.device("meta"):
        model = _Tiny()
    reserved: list[int] = []
    seen: dict[str, Any] = {}

    def load(state_dict: dict[str, Any]) -> None:
        seen["bytes"] = sum(tensor.nelement() * tensor.element_size() for tensor in state_dict.values())
        seen["dtypes"] = _dtypes(state_dict)
        load_state_dict_ignoring_extras(model, state_dict, source="tiny", assign=True)

    installed = checkpoint.install(
        model,
        DTYPE,
        keep_fp8=True,
        reserve=lambda amount, *, host_bytes_needed: reserved.append(amount),
        load=load,
        logger=logging.getLogger(__name__),
        skip_patterns=SKIP,
        generated_fp8=frozenset(paths),
    )
    return Run(model, installed, checkpoint, reserved, {}, [], seen["bytes"], seen["dtypes"], [])


@pytest.mark.parametrize("invalid", ["missing", "protected", "zero_scale", "not_kept", "dense"])
def test_generated_fp8_rejects_paths_or_metadata_that_cannot_be_retained(invalid: str) -> None:
    sd = _scaled_fp8(True).sd
    options: dict[str, Any] = {"generated_fp8": frozenset({"proj"})}
    if invalid == "missing":
        sd = _dense()
    elif invalid == "protected":
        options["skip_patterns"] = ("proj",)
    elif invalid == "zero_scale":
        sd["proj.weight_scale"] = torch.zeros(())
    elif invalid == "not_kept":
        options["keep_fp8"] = False
    elif invalid == "dense":
        options["dense"] = True
    checkpoint = _recover(sd)
    with torch.device("meta"):
        model = _Tiny()
    reserved: list[int] = []

    with pytest.raises(ValueError):
        checkpoint.install(
            model,
            DTYPE,
            keep_fp8=options.pop("keep_fp8", True),
            reserve=lambda amount, *, host_bytes_needed: reserved.append(amount),
            load=lambda _state_dict: None,
            logger=logging.getLogger(__name__),
            skip_patterns=options.pop("skip_patterns", SKIP),
            dense=options.pop("dense", False),
            **options,
        )
    assert reserved == []


class _SplitFused:
    """A carrying conversion like a fused-qkv split: `fused` becomes `proj` (top rows) and `aux` (bottom rows), its
    per-row scales split with it and its markers and per-tensor scales copied to both."""

    def __init__(self) -> None:
        self.seen: set[str] = set()

    def state_dict(self, sd: dict[str, Any]) -> dict[str, Any]:
        self.seen = set(sd)
        converted = {}
        for key, value in sd.items():
            module, _, leaf = key.rpartition(".")
            if module != "fused":
                converted[key] = value
                continue
            rows = leaf in ("weight", "bias") or (leaf == "weight_scale" and value.numel() > 1)
            converted[f"proj.{leaf}"], converted[f"aux.{leaf}"] = (value[:OUT], value[OUT:]) if rows else (value, value)
        return converted

    def conversion(self) -> KeyConversion:
        return KeyConversion(
            state_dict=self.state_dict,
            layers=lambda entries: {
                new: entry
                for name, entry in entries.items()
                for new in (("proj", "aux") if name == "fused" else (name,))
            },
            payloads=lambda popped: {
                new: part
                for path, payload in popped.items()
                for new, part in (
                    zip(("proj", "aux"), split_nvfp4_rows(path, payload, 2), strict=True)
                    if path == "fused"
                    else ((path, payload),)
                )
            },
        )


def _fused(sd: dict[str, torch.Tensor]) -> torch.Tensor:
    """Replace `proj` and `aux` with the one fused layer they are split from; returns its float weight."""
    weight = torch.cat([sd.pop("proj.weight"), sd.pop("aux.weight")])
    sd["fused.bias"] = torch.cat([sd.pop("proj.bias"), sd.pop("aux.bias")])
    return weight


def test_a_carrying_conversion_splits_scales_and_hints_onto_the_model_layers(monkeypatch) -> None:
    monkeypatch.setattr(fp8_scaled, "_full_precision_hints_override", True)
    sd = _dense()
    payload = quantize_per_row_fp8(_fused(sd))
    sd["fused.weight"], sd["fused.weight_scale"] = payload.codes, payload.scale
    sd["fused.input_scale"] = torch.tensor(2.0)
    header = {"fused": {"format": "float8_e4m3fn", "full_precision_matrix_mult": True}}

    run = _install(_recover(sd, header=header, convert=_SplitFused().conversion()), keep=True)

    for name, rows in (("proj", slice(0, OUT)), ("aux", slice(OUT, None))):
        layer = run.model.get_submodule(name)
        assert layer.weight.dtype is torch.float8_e4m3fn, name
        assert torch.equal(_decoded(layer), payload.dequantized[rows]), name
        assert layer._fp8_full_precision_matmul is True, name
        assert torch.equal(layer.input_scale, torch.tensor(2.0)), name


@pytest.mark.parametrize(
    ("hint_source", "header_override", "declared_hint"),
    [
        ("header", None, True),
        ("per_tensor_marker", None, True),
        ("per_tensor_marker", {"format": "float8_e4m3fn"}, True),
        (
            "per_tensor_marker",
            {"format": "float8_e4m3fn", "full_precision_matrix_mult": False},
            False,
        ),
    ],
    ids=["header", "marker", "marker-plus-format-header", "header-false-overrides-marker-true"],
)
@pytest.mark.parametrize("respect_hint", [False, True], ids=["hints-off", "hints-on"])
def test_plain_fp8_precision_hint_survives_mixed_int8_recovery(
    monkeypatch, hint_source: str, header_override: dict[str, Any] | None, declared_hint: bool, respect_hint: bool
) -> None:
    from invokeai.backend.model_manager.load.model_cache.torch_module_autocast.custom_modules import custom_linear
    from invokeai.backend.model_manager.load.model_cache.torch_module_autocast.torch_module_autocast import (
        apply_custom_layers_to_model,
    )

    monkeypatch.setattr(fp8_scaled, "_full_precision_hints_override", respect_hint)
    monkeypatch.setattr(custom_linear, "is_fp8_matmul_enabled", lambda: True)
    monkeypatch.setattr(custom_linear, "device_supports_fp8_matmul", lambda _device: True)
    sd: dict[str, Any] = {
        "k.weight": quantize_convrot(torch.randn(OUT, IN)).codes,
        "k.weight_scale": torch.ones(OUT, 1, dtype=torch.float32),
        "k.comfy_quant": comfy_quant_marker(CONVROT),
        "q.weight": torch.ones(OUT, IN, dtype=torch.float8_e4m3fn),
    }
    header = {}
    hint = {"format": "float8_e4m3fn", "full_precision_matrix_mult": True}
    if hint_source == "header":
        header["q"] = hint
    else:
        sd["q.comfy_quant"] = comfy_quant_marker(hint)
    if header_override is not None:
        header["q"] = header_override

    with torch.device("meta"):
        model = torch.nn.Module()
        model.k = torch.nn.Linear(IN, OUT, bias=False)
        model.q = torch.nn.Linear(IN, OUT, bias=False)
    apply_custom_layers_to_model(model)
    checkpoint = _recover(sd, header=header)

    checkpoint.install(
        model,
        DTYPE,
        keep_fp8=True,
        reserve=lambda _amount, *, host_bytes_needed: None,
        load=lambda state_dict: load_state_dict_ignoring_extras(model, state_dict, source="mixed", assign=True),
        logger=logging.getLogger(__name__),
        skip_patterns=(),
    )

    assert isinstance(model.k, Int8ConvrotLinear)
    assert model.q.weight.dtype is torch.float8_e4m3fn
    expected_hint = declared_hint and respect_hint
    assert model.q._fp8_full_precision_matmul is expected_hint
    assert model.q._can_use_fp8_matmul(torch.ones(2, IN, dtype=DTYPE)) is (not expected_hint)


@pytest.mark.parametrize("declared", ["per_tensor_marker", "header"])
def test_int8_markers_are_read_after_the_conversion(declared: str) -> None:
    sd = _dense()
    codes, scale, decoded = quantize_convrot(_fused(sd))
    sd["fused.weight"], sd["fused.weight_scale"] = codes, scale
    header = {"fused": CONVROT} if declared == "header" else {}
    if declared == "per_tensor_marker":
        sd["fused.comfy_quant"] = comfy_quant_marker(CONVROT)

    run = _install(_recover(sd, header=header, convert=_SplitFused().conversion()), keep=False)

    for name, rows in (("proj", slice(0, OUT)), ("aux", slice(OUT, None))):
        layer = run.model.get_submodule(name)
        assert isinstance(layer, Int8ConvrotLinear) and layer.convrot is True, name
        torch.testing.assert_close(_decoded(layer), decoded[rows], rtol=1e-5, atol=1e-5, msg=name)


@pytest.mark.parametrize("int8_in_header", [True, False])
@pytest.mark.parametrize("marker_hint,header_hint", [(False, True), (True, False)])
def test_either_int8_precision_hint_disables_native_compute_after_splitting(
    monkeypatch, int8_in_header: bool, marker_hint: bool, header_hint: bool
) -> None:
    monkeypatch.setattr(fp8_scaled, "_full_precision_hints_override", False)
    sd = _dense()
    codes, scale, _ = quantize_convrot(_fused(sd))
    sd["fused.weight"], sd["fused.weight_scale"] = codes, scale
    sd["fused.comfy_quant"] = comfy_quant_marker({**CONVROT, "full_precision_matrix_mult": marker_hint})
    header = {"fused": {"full_precision_matrix_mult": header_hint}}

    checkpoint = _recover(sd, header=header, int8_in_header=int8_in_header, convert=_SplitFused().conversion())
    model = _install(checkpoint, keep=False).model

    for layer in (model.proj, model.aux):
        assert isinstance(layer, Int8ConvrotLinear) and layer.convrot
        assert layer.full_precision_matmul and not layer.int8_matmul_eligible


def test_nvfp4_payloads_are_popped_before_the_conversion_and_split_by_it() -> None:
    sd = _dense()
    _fused(sd)
    tensors, weight = nvfp4_signed_tensors(
        "fused", torch.rand(2 * OUT, IN, generator=torch.Generator().manual_seed(3)) > 0.5
    )
    sd.update(tensors)
    split = _SplitFused()

    run = _install(_recover(sd, header={"fused": {"format": "nvfp4"}}, convert=split.conversion()), keep=False)

    assert not {key for key in split.seen if key.startswith("fused.weight")}, "the conversion saw the packed layer"
    for name, rows in (("proj", slice(0, OUT)), ("aux", slice(OUT, None))):
        layer = run.model.get_submodule(name)
        assert isinstance(layer, NVFP4Linear), name
        assert torch.equal(_decoded(layer), weight[rows]), name


def test_a_conversion_that_returns_its_input_keeps_the_state_dict() -> None:
    sd = {(f"old_{key}" if key.startswith("proj.") else key): value for key, value in _dense().items()}
    expected = _bf16(sd["old_proj.weight"])

    def rename_in_place(state_dict: dict[str, Any]) -> dict[str, Any]:
        for key in [key for key in state_dict if key.startswith("old_")]:
            state_dict[key[len("old_") :]] = state_dict.pop(key)
        return state_dict

    conversion = KeyConversion(state_dict=rename_in_place, layers=dict, payloads=dict)
    run = _install(_recover(sd, convert=conversion), keep=False)

    assert torch.equal(run.model.proj.weight.float(), expected)


@pytest.mark.parametrize("evidence", ["complete", "missing_global_scale", "header_only", "marker_only"])
def test_a_family_without_nvfp4_support_refuses_packed_layers_before_conversion(evidence: str) -> None:
    sd = _dense()
    tensors, _ = nvfp4_signed_tensors("proj", _signs(0))
    header = {}
    sd["proj.weight"] = tensors["proj.weight"]
    if evidence in {"complete", "missing_global_scale"}:
        sd["proj.weight_scale"] = tensors["proj.weight_scale"]
    if evidence == "complete":
        sd["proj.weight_scale_2"] = tensors["proj.weight_scale_2"]
    if evidence == "header_only":
        header["proj"] = {"format": "nvfp4"}
    if evidence == "marker_only":
        sd["proj.comfy_quant"] = comfy_quant_marker({"format": "nvfp4"})
    keys = set(sd)

    def convert(_sd: dict[str, Any]) -> dict[str, Any]:
        pytest.fail("Conversion ran before the packed layout was validated")

    with pytest.raises(ValueError, match="Tiny.*proj.*does not support nvfp4"):
        _recover(sd, header=header, nvfp4=False, convert=KeyConversion(convert, dict, None))

    assert sd.keys() == keys


def test_a_packed_layer_marked_with_another_format_is_refused_under_that_format() -> None:
    sd = _dense()
    sd["proj.weight"] = torch.zeros(4, 8, dtype=torch.uint8)
    sd["proj.weight_scale"] = torch.ones(4, 1)
    sd["proj.comfy_quant"] = comfy_quant_marker({"format": "int4_tensorwise", "convrot": False})

    with pytest.raises(ValueError, match="Tiny checkpoint carries 1 int4_tensorwise layer.*does not support int4"):
        _recover(sd, accept_int4=False, nvfp4=False)


def test_a_family_without_nvfp4_still_decodes_int4() -> None:
    run = _install(_recover(_int4(True).sd, nvfp4=False), keep=True)

    assert type(run.model.proj) is Int4ConvrotLinear
    assert set(run.installed.int8_layers) == {"proj"}


def test_the_recovered_layers_are_read_only() -> None:
    checkpoint = _recover(_scaled_fp8(True).sd)

    with pytest.raises(TypeError):
        del checkpoint.fp8_layers["proj"]  # type: ignore[attr-defined]
    with pytest.raises(AttributeError):
        checkpoint.fp8_layers = {}  # type: ignore[misc]


def test_the_header_wins_over_a_per_layer_fp8_hint(monkeypatch) -> None:
    monkeypatch.setattr(fp8_scaled, "_full_precision_hints_override", True)
    sd = _dense()
    payload = quantize_scaled_fp8(sd["proj.weight"])
    sd["proj.weight"], sd["proj.weight_scale"] = payload.codes, payload.scale
    sd["proj.comfy_quant"] = comfy_quant_marker({"format": "float8_e4m3fn", "full_precision_matrix_mult": False})
    header = {"proj": {"format": "float8_e4m3fn", "full_precision_matrix_mult": True}}

    run = _install(_recover(sd, header=header), keep=True)

    assert run.model.proj._fp8_full_precision_matmul is True


def test_format_only_header_preserves_a_scaled_fp8_marker_hint(monkeypatch) -> None:
    monkeypatch.setattr(fp8_scaled, "_full_precision_hints_override", True)
    sd = _dense()
    payload = quantize_scaled_fp8(sd["proj.weight"])
    sd["proj.weight"], sd["proj.weight_scale"] = payload.codes, payload.scale
    sd["proj.comfy_quant"] = comfy_quant_marker({"format": "float8_e4m3fn", "full_precision_matrix_mult": True})

    run = _install(_recover(sd, header={"proj": {"format": "float8_e4m3fn"}}), keep=True)

    assert run.model.proj._fp8_full_precision_matmul is True


def test_a_layer_named_int8_only_in_the_header_is_decoded_with_its_rotation() -> None:
    sd = _dense()
    codes, scale, decoded = quantize_convrot(sd["proj.weight"])
    sd["proj.weight"], sd["proj.weight_scale"] = codes, scale

    run = _install(_recover(sd, header={"proj": CONVROT}), keep=False)

    assert isinstance(run.model.proj, Int8ConvrotLinear) and run.model.proj.convrot is True
    torch.testing.assert_close(_decoded(run.model.proj), decoded, rtol=1e-5, atol=1e-5)


def test_a_header_int8_entry_is_refused_where_the_family_does_not_read_int8_there() -> None:
    sd = _dense()
    sd["proj.weight"], sd["proj.weight_scale"], _ = _per_row_int8(sd["proj.weight"])

    with pytest.raises(ValueError, match="only in the safetensors header is not supported for Tiny"):
        _recover(sd, header={"proj": {"format": "int8_tensorwise"}}, int8_in_header=False)


NO_INT8 = {"int8": False, "accept_int4": False}


def _unmarked_int8() -> dict[str, Any]:
    sd = _dense()
    sd["proj.weight"], sd["proj.weight_scale"], _ = _per_row_int8(sd["proj.weight"])
    return sd


def _int8_beside_scaled_fp8() -> dict[str, Any]:
    sd = _int8(convrot=True)(False).sd
    payload = quantize_scaled_fp8(sd["aux.weight"])
    sd["aux.weight"], sd["aux.weight_scale"] = payload.codes, payload.scale
    return sd


@pytest.mark.parametrize(
    ("build", "options", "refusal"),
    [
        (_unmarked_int8, {}, "no readable int8_tensorwise marker"),
        (_int8_beside_scaled_fp8, {}, "mixing convrot layers with scaled fp8"),
        (lambda: _int4(False).sd, {"accept_int4": False}, "marked 'convrot_w4a4'"),
        (lambda: _scaled_fp8(False).sd, {"scaled_fp8": False}, "Tiny checkpoint carries a quantization side channel"),
        (
            lambda: _scaled_fp8(False).sd,
            {"scaled_fp8": False, "drop_stray_fp8_sidecars": True},
            "Tiny checkpoint carries a quantization side channel",
        ),
        (lambda: _int8(convrot=True)(False).sd, NO_INT8, "2 int8 weight\\(s\\) marked 'int8_tensorwise'"),
        (_unmarked_int8, NO_INT8, "no readable int8_tensorwise marker"),
    ],
    ids=[
        "unmarked_int8",
        "int8_with_scaled_fp8",
        "int4_not_accepted",
        "scaled_fp8_not_decoded",
        "scaled_fp8_cannot_drop_live_scales",
        "marked_int8_not_decoded",
        "unmarked_int8_not_decoded",
    ],
)
def test_a_checkpoint_it_cannot_decode_is_refused_before_any_room_is_reserved(build, options, refusal) -> None:
    reserved: list[int] = []
    with torch.device("meta"):
        model = _Tiny()

    with pytest.raises(ValueError, match=refusal):
        _recover(build(), **options).install(
            model,
            DTYPE,
            keep_fp8=False,
            reserve=lambda amount, *, host_bytes_needed: reserved.append(amount),
            load=lambda state_dict: None,
            logger=logging.getLogger(__name__),
            skip_patterns=SKIP,
        )
    assert reserved == []


@pytest.mark.parametrize("build", [_dense_case, _scaled_fp8], ids=["dense", "scaled_fp8"])
def test_a_stray_int8_marker_is_ignored_where_the_family_decodes_no_int8(build) -> None:
    """Beside a weight that is not int8 the marker decodes nothing; it must not switch the int8 scheme on."""
    plain, marked = build(True).sd, build(True).sd
    marked["proj.comfy_quant"] = comfy_quant_marker({"format": "int8_tensorwise"})

    runs = [_install(_recover(sd, **NO_INT8), keep=True) for sd in (plain, marked)]

    assert runs[0].reserved == runs[1].reserved
    expected, actual = runs[0].model.state_dict(), runs[1].model.state_dict()
    assert expected.keys() == actual.keys()
    for key, tensor in expected.items():
        assert actual[key].dtype is tensor.dtype and torch.equal(actual[key].float(), tensor.float()), key
    assert torch.equal(_decoded(runs[1].model.proj), _decoded(runs[0].model.proj))


def test_int8_without_the_int8_capability_cannot_accept_int4() -> None:
    with pytest.raises(ValueError, match="accept_int4 needs int8"):
        _recover(_dense(), int8=False, accept_int4=True)


def test_a_scale_beside_a_weight_that_is_not_float8_is_dropped_unapplied() -> None:
    sd = _dense()
    dense_bytes = sum(tensor.nelement() * DTYPE.itemsize for tensor in sd.values())
    expected = _bf16(sd["proj.weight"])
    sd["proj.weight_scale"] = torch.tensor(0.5)
    sd["proj.comfy_quant"] = comfy_quant_marker({"format": "float8_e4m3fn"})

    checkpoint = _recover(sd)
    assert checkpoint.fp8_layers == {}
    run = _install(checkpoint, keep=True)

    assert torch.equal(run.model.proj.weight.float(), expected)
    assert run.reserved == [dense_bytes]


def test_a_stale_nvfp4_hint_and_global_scale_do_not_claim_a_dense_weight() -> None:
    sd = _dense()
    original = sd["proj.weight"]
    sd["proj.weight_scale_2"] = torch.tensor(1.0)
    sd["proj.comfy_quant"] = comfy_quant_marker({"format": "nvfp4"})

    checkpoint = _recover(sd, header={"proj": {"format": "nvfp4"}}, nvfp4=False)

    assert checkpoint.state_dict["proj.weight"] is original
