"""Qwen-Image denoise working memory: the estimate as `denoise.qwen_image` declares it, against the formula it replaced.

The terms are evaluated with coefficients of the tests' own where they test the estimator's structure, so those hold
whatever `backend/working_memory/data/denoise.json` ships; `tests/backend/working_memory/` holds the shipped values to
their points. ROCm with the native allocator off Windows is not measured and prices with the hand-set formula the node
reserved before the line was measured, which `TestLegacyReservation` holds byte for byte to that formula, frozen below;
every other platform nothing measures reserves that formula at least (`TestUnmeasuredPlatforms`). What the node hands
the estimate and `model_on_device()` is pinned in `tests/app/invocations/test_qwen_image_control.py` and
`test_qwen_image_packed_models.py`.
"""

import dataclasses
import itertools
import json
from pathlib import Path
from types import SimpleNamespace
from typing import get_args
from unittest.mock import patch

import pytest
import torch
from diffusers.models.controlnets.controlnet_qwenimage import QwenImageControlNetModel
from diffusers.models.transformers.transformer_qwenimage import QwenImageTransformer2DModel
from torch.profiler import ProfilerActivity, profile

from invokeai.backend.fun_controlnet.qwen_image import QwenImageFunControlBranch
from invokeai.backend.model_manager.load.load_default import ModelLoader
from invokeai.backend.model_manager.load.model_cache.torch_module_autocast.torch_module_autocast import (
    apply_custom_layers_to_model,
)
from invokeai.backend.patches.layer_patcher import LayerPatcher
from invokeai.backend.patches.layers.dora_layer import DoRALayer
from invokeai.backend.patches.layers.full_layer import FullLayer
from invokeai.backend.patches.layers.lora_layer import LoRALayer
from invokeai.backend.patches.lora_conversions.qwen_image_lora_constants import (
    QWEN_IMAGE_EDIT_LORA_TRANSFORMER_PREFIX,
)
from invokeai.backend.patches.lora_conversions.qwen_image_lora_conversion_utils import (
    lora_model_from_qwen_image_state_dict,
)
from invokeai.backend.patches.model_patch_raw import ModelPatchRaw
from invokeai.backend.quantization.dequantizing_linear import peak_dequant_transient_bytes
from invokeai.backend.quantization.int8_convrot import CONVROT_GROUP_SIZE, Int8ConvrotLinear
from invokeai.backend.quantization.nvfp4 import NVFP4Linear
from invokeai.backend.qwen_image.denoise_working_memory import (
    QWEN_IMAGE_DENOISE_SPEC,
    estimate_qwen_image_denoise_working_memory,
)
from invokeai.backend.util.attention import SDPA_MATH_BYTES_PER_SCORE_ELEMENT, sdpa_score_matrix_bytes
from invokeai.backend.util.calc_tensor_size import module_bytes
from invokeai.backend.util.fp8 import peak_fp8_cast_transient_bytes
from invokeai.backend.working_memory import spec as spec_module
from invokeai.backend.working_memory.coefficients import ResolvedCoefficients
from invokeai.backend.working_memory.platform import Allocator, ConvBackend, OperatingSystem, Platform, is_measured
from tests.app.invocations.test_z_image_denoise_working_memory import ATTENTION as _ATTENTION

ATTENTION = {
    **_ATTENTION,
    # A build whose fused kernel takes the padding mask: nothing is materialized, masked or not.
    "cuda-mask-fused": dataclasses.replace(_ATTENTION["cuda"], materializes=lambda has_mask: False),
}
MB = 1024**2
GB = 1024**3
K = 100_000
"""The tests' bytes per attended token."""
B = 64 * MB
"""The tests' base."""
CONFIG = SimpleNamespace(num_attention_heads=24, attention_head_dim=128)
"""The Qwen-Image transformer's attention geometry."""


def _coefficients(k: float = K, b: float = B) -> ResolvedCoefficients:
    return ResolvedCoefficients(values={"k_denoise_bf16": k, "b_denoise_bf16": b}, source="test")


def _transformer(*layers: torch.nn.Module) -> torch.nn.Module:
    """A stand-in with the transformer's attention geometry and the given layers."""
    model = torch.nn.Module()
    model.config = CONFIG
    model.transformer_blocks = torch.nn.ModuleList(layers)
    return model


def _int8(out_features: int) -> Int8ConvrotLinear:
    """An int8_tensorwise linear on the meta device: it materializes two weight-sized compute-dtype copies per forward."""
    return Int8ConvrotLinear(
        torch.zeros(out_features, CONVROT_GROUP_SIZE, dtype=torch.int8, device="meta"),
        torch.ones(out_features, 1, device="meta"),
        convrot=False,
    )


def _fp8(out_features: int) -> torch.nn.Module:
    """A linear under FP8 Storage: float8 weights widened to bf16 for its forward."""
    model = torch.nn.Module()
    model.proj = torch.nn.Linear(CONVROT_GROUP_SIZE, out_features)
    ModelLoader._apply_fp8_to_nn_module(model, storage_dtype=torch.float8_e4m3fn, compute_dtype=torch.bfloat16)
    return model.proj


def _fun_branch(blocks: int = 5, hidden: int = 16) -> QwenImageFunControlBranch:
    return QwenImageFunControlBranch(
        hidden_size=hidden,
        num_attention_heads=2,
        attention_head_dim=hidden // 2,
        control_layers=range(0, 2 * blocks, 2),
    )


def _instantx(blocks: int = 3) -> QwenImageControlNetModel:
    return QwenImageControlNetModel(
        patch_size=2,
        in_channels=64,
        num_layers=blocks,
        attention_head_dim=8,
        num_attention_heads=2,
        joint_attention_dim=8,
        axes_dims_rope=(2, 4, 2),
    )


def _estimate(
    transformer=None,
    *,
    image=4096,
    text=256,
    mask=False,
    attention="cuda-mask-fused",
    resident=True,
    dtype=torch.bfloat16,
    **kw,
):
    with ATTENTION[attention].answers():
        return estimate_qwen_image_denoise_working_memory(
            transformer if transformer is not None else _transformer(),
            image_seq_len=image,
            text_seq_len=text,
            has_attention_mask=mask,
            weights_resident=resident,
            device=ATTENTION[attention].device,
            dtype=dtype,
            **kw,
        )


def _terms(estimate, k: float = K, b: float = B) -> dict[str, float]:
    return {
        term.name: term.bytes for term in QWEN_IMAGE_DENOISE_SPEC.evaluate(estimate.features, _coefficients(k, b)).terms
    }


def _reservation(estimate, k: float = K, b: float = B) -> int:
    return QWEN_IMAGE_DENOISE_SPEC.evaluate(estimate.features, _coefficients(k, b)).reservation_bytes


class TestEstimate:
    def test_the_plain_forward_prices_image_and_caption_tokens_on_the_line(self) -> None:
        """Noisy and reference tokens are image tokens to every block: one slope for every attended token."""
        for image in (4096, 4096 + 4096, 13778):
            estimate = _estimate(image=image, text=77)
            line = QWEN_IMAGE_DENOISE_SPEC.line(estimate.features)

            assert (line.suffix, line.size, line.fits) == ("denoise_bf16", image + 77, True)
            assert _reservation(estimate) == K * (image + 77) + B

    def test_a_forward_with_a_padding_mask_is_off_the_line_whatever_the_kernel(self) -> None:
        """The node's encoder drops an all-valid mask, so a masked forward is the unusual one: it narrows the kernels
        SDPA can pick, and the line is the unmasked forward's."""
        estimate = _estimate(mask=True)
        line = QWEN_IMAGE_DENOISE_SPEC.line(estimate.features)

        assert _terms(estimate)["attention_scores"] == 0
        assert not line.fits and "attention_mask" in line.label

    def test_the_mask_reaches_the_score_matrix_probe(self) -> None:
        """Where a masked call materializes the score matrix and an unmasked one is fused, the mask decides whether
        the term is priced, and a priced term takes the forward off the line."""
        masked, unmasked = _estimate(mask=True, attention="cuda"), _estimate(mask=False, attention="cuda")

        assert _terms(unmasked)["attention_scores"] == 0
        assert _terms(masked)["attention_scores"] == 24 * (4096 + 256) ** 2 * SDPA_MATH_BYTES_PER_SCORE_ELEMENT
        assert not QWEN_IMAGE_DENOISE_SPEC.line(masked.features).fits
        assert "attention_scores=" in QWEN_IMAGE_DENOISE_SPEC.line(masked.features).label
        assert QWEN_IMAGE_DENOISE_SPEC.line(unmasked.features).fits

    def test_a_build_that_materializes_the_scores_prices_them_off_the_line(self) -> None:
        estimate = _estimate(attention="hip")
        line = QWEN_IMAGE_DENOISE_SPEC.line(estimate.features)

        # 24 heads over the 4096 + 256 token joint sequence, the math kernel's bytes per score (ROCm chunks it).
        assert _terms(estimate)["attention_scores"] > 0
        assert not line.fits and "attention_scores=" in line.label

    def test_a_module_without_heads_prices_no_score_matrix(self) -> None:
        transformer = _transformer()
        transformer.config = SimpleNamespace()

        assert _terms(_estimate(transformer, attention="hip"))["attention_scores"] == 0

    def test_a_fun_control_branch_keeps_a_hint_per_block_and_four_more_alive(self) -> None:
        branch = _fun_branch(blocks=5, hidden=16)
        estimate = _estimate(image=4096, control_model=branch)

        assert _terms(estimate)["control_hints"] == (5 + 4) * 4096 * 16 * 2
        assert not QWEN_IMAGE_DENOISE_SPEC.line(estimate.features).fits

    def test_an_instantx_control_net_keeps_one_scaled_residual_per_block(self) -> None:
        control_net = _instantx(blocks=3)
        estimate = _estimate(image=4096, control_model=control_net)

        assert _terms(estimate)["control_hints"] == 3 * 4096 * (2 * 8) * 2
        assert _terms(_estimate(image=4096))["control_hints"] == 0

    @pytest.mark.parametrize(
        ("quantized", "term", "transient"),
        [
            (_int8, "dequant_transient", lambda layer: peak_dequant_transient_bytes(layer, torch.bfloat16)),
            (_fp8, "fp8_cast_transient", lambda layer: peak_fp8_cast_transient_bytes(layer, torch.bfloat16)),
        ],
        ids=["int8-dequant", "fp8-cast"],
    )
    def test_a_quantized_build_adds_its_largest_per_forward_transient(self, quantized, term, transient) -> None:
        small, large = quantized(256), quantized(768)
        assert transient(large) == 3 * transient(small) > 0
        estimate = _estimate(_transformer(small, large))

        assert _terms(estimate)[term] == transient(large)
        assert _reservation(estimate) == K * (4096 + 256) + B + transient(large)
        assert not QWEN_IMAGE_DENOISE_SPEC.line(estimate.features).fits

    def test_a_transformer_that_may_load_partially_reserves_its_largest_block_layer(self) -> None:
        """A streamed layer is copied to the device for its forward; a resident model streams nothing."""
        block = torch.nn.Sequential(
            torch.nn.Linear(64, 32, dtype=torch.bfloat16, device="meta"),
            torch.nn.Linear(64, 256, dtype=torch.bfloat16, device="meta"),
        )
        transformer = _transformer(block)

        streaming, resident = _estimate(transformer, resident=False), _estimate(transformer, resident=True)

        assert _terms(streaming)["streamed_layer"] == (64 * 256 + 256) * 2
        assert _terms(resident)["streamed_layer"] == 0
        assert not QWEN_IMAGE_DENOISE_SPEC.line(streaming.features).fits

    @pytest.mark.parametrize("lora_bytes", [30 * MB, 2 * GB])
    def test_loras_add_their_file_size(self, lora_bytes) -> None:
        plain = _estimate()
        patched = _estimate(loras=[(ModelPatchRaw(layers={}), lora_bytes)])

        assert _reservation(patched) - _reservation(plain) == lora_bytes
        assert not QWEN_IMAGE_DENOISE_SPEC.line(patched.features).fits

    def test_the_sidecar_residual_counts_the_largest_patched_layer_once_and_only_for_non_lora_patches(self) -> None:
        """A patch that is no `LoRALayer` costs a full residual weight per forward on a sidecar-patched layer, beside
        the re-dequantized base weight; a plain LoRA layer adds only its file."""
        small, large = _int8(256), _int8(768)
        full = [
            ModelPatchRaw(
                layers={
                    f"{QWEN_IMAGE_EDIT_LORA_TRANSFORMER_PREFIX}transformer_blocks.{index}": FullLayer(
                        torch.zeros(1, 1), None
                    )
                }
            )
            for index in (0, 1)
        ]
        plain = ModelPatchRaw(
            layers={
                f"{QWEN_IMAGE_EDIT_LORA_TRANSFORMER_PREFIX}transformer_blocks.1": LoRALayer(
                    up=torch.zeros(768, 1), mid=None, down=torch.zeros(1, CONVROT_GROUP_SIZE), alpha=None, bias=None
                )
            }
        )
        transformer = _transformer(small, large)
        residual = peak_dequant_transient_bytes(large, torch.bfloat16) + 768 * CONVROT_GROUP_SIZE * (4 + 2)

        assert (
            _terms(_estimate(transformer, loras=[(patch, MB) for patch in full]))["sidecar_patch_residual"] == residual
        )
        assert _terms(_estimate(transformer, loras=[(plain, MB)]))["sidecar_patch_residual"] == 0
        assert _terms(_estimate(transformer))["sidecar_patch_residual"] == 0

    def test_a_long_caption_is_priced_on_the_line_like_any_other_token(self) -> None:
        """The caption checks (up to 1536 tokens) demanded less than the line gives, so a long Edit caption has no term of
        its own."""
        estimate = _estimate(image=4096, text=1536)

        assert QWEN_IMAGE_DENOISE_SPEC.line(estimate.features).fits
        assert _reservation(estimate) == K * (4096 + 1536) + B

    @pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.float64])
    def test_a_dtype_without_a_line_is_refused(self, dtype) -> None:
        """The node runs the transformer in bfloat16 alone, which is all that is measured."""
        with pytest.raises(ValueError, match=f"'denoise.qwen_image' has no {dtype} line"):
            estimate_qwen_image_denoise_working_memory(
                _transformer(),
                image_seq_len=4096,
                text_seq_len=256,
                has_attention_mask=False,
                device=torch.device("cpu"),
                dtype=dtype,
            )


def _nvfp4(in_features: int, out_features: int, device: str) -> NVFP4Linear:
    return NVFP4Linear(
        torch.zeros(out_features, in_features // 2, dtype=torch.uint8, device=device),
        torch.ones(out_features, in_features // 16, device=device).to(torch.float8_e4m3fn),
        torch.ones(1, device=device),
    )


@pytest.mark.parametrize(
    ("path", "edit", "rows"),
    [
        pytest.param("transformer_blocks.0.img_mlp.net.0.proj", True, 12288, id="image-with-reference"),
        pytest.param("transformer_blocks.0.attn.to_out.0", False, 12288, id="image-attention-output"),
        pytest.param("transformer_blocks.0.attn.to_add_out", False, 768, id="text-attention-output"),
        pytest.param("transformer_blocks.0.txt_mlp.net.0.proj", False, 768, id="text"),
        pytest.param("transformer_blocks.0.img_mod.1", False, 1, id="image-timestep"),
        pytest.param("transformer_blocks.0.img_mod.1", True, 2, id="image-timestep-with-reference"),
        pytest.param("transformer_blocks.0.txt_mod.1", True, 1, id="text-timestep-with-reference"),
        pytest.param("time_text_embed.timestep_embedder.linear_2", True, 2, id="timestep-embedder"),
        pytest.param("norm_out.linear", True, 1, id="output-timestep"),
        pytest.param("img_in", True, 12288, id="image-input"),
        pytest.param("txt_in", False, 768, id="text-input"),
    ],
)
def test_packed_dora_reserves_its_logical_weight_and_stream_output(path: str, edit: bool, rows: int) -> None:
    rank = 32
    with torch.device("meta"):
        transformer = QwenImageTransformer2DModel(num_layers=1, zero_cond_t=edit)
        dense = transformer.get_submodule(path)
        out_features, in_features = dense.weight.shape
        packed = _nvfp4(in_features, out_features, "meta")
        dora = DoRALayer(
            up=torch.empty(out_features, rank, dtype=torch.bfloat16),
            down=torch.empty(rank, in_features, dtype=torch.bfloat16),
            dora_scale=torch.empty(out_features, 1),
            alpha=None,
            bias=None,
            magnitude_is_out_dim=True,
        )
    patch = ModelPatchRaw(layers={QWEN_IMAGE_EDIT_LORA_TRANSFORMER_PREFIX + path: dora})
    kwargs = {"image": 12288, "text": 768, "loras": [(patch, dora.calc_size())]}

    # Without streaming, the original dense linear can be patched directly.
    assert _terms(_estimate(transformer, **kwargs))["sidecar_patch_residual"] == 0

    transformer.set_submodule(path, packed)
    residual = _terms(_estimate(transformer, resident=False, **kwargs))["sidecar_patch_residual"]
    # Logical BF16 base, five FP32 copies, promoted factors and one output in BF16.
    assert residual == (
        module_bytes(packed)
        + out_features * in_features * 22
        + rank * (out_features + in_features) * 4
        + rows * out_features * 2
    )


@pytest.mark.parametrize("factorized", [False, True], ids=["low-rank", "lokr"])
def test_packed_dora_reservation_covers_cpu_sidecar_peak(
    factorized: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = "transformer_blocks.0.img_mlp.net.0.proj"
    image_tokens, text_tokens = 300, 32
    model = QwenImageTransformer2DModel(
        num_layers=1, num_attention_heads=1, attention_head_dim=64, axes_dims_rope=(16, 24, 24)
    )
    model.set_submodule(path, _nvfp4(64, 256, "cpu"))
    apply_custom_layers_to_model(model)
    linear = model.get_submodule(path)
    factors = (
        {"lokr_w1": torch.ones(4, 4), "lokr_w2": torch.ones(64, 16)}
        if factorized
        else {"lora_A.weight": torch.ones(4, 64), "lora_B.weight": torch.ones(256, 4)}
    )
    patch = lora_model_from_qwen_image_state_dict(
        {f"{path}.{name}": value for name, value in {**factors, "dora_scale": torch.ones(256, 1)}.items()}
    )
    reserved = _terms(_estimate(model, image=image_tokens, text=text_tokens, loras=[(patch, patch.calc_size())]))[
        "sidecar_patch_residual"
    ]

    # The test uses FP32 CPU GEMMs. Match their output width in the otherwise BF16 reserve.
    reserved += image_tokens * linear.out_features * (torch.float32.itemsize - torch.bfloat16.itemsize)
    with torch.inference_mode():
        x = torch.ones(1, image_tokens, 64)
        base = linear(x)
        base_output = base.clone()
        # Exclude the ordinary forward and its output, which have their own terms.
        monkeypatch.setattr(linear, "_autocast_forward", lambda _input: base_output)
        with LayerPatcher.apply_smart_model_patches(
            model,
            [(patch, 1.0)],
            QWEN_IMAGE_EDIT_LORA_TRANSFORMER_PREFIX,
            torch.float32,
            force_sidecar_patching=True,
        ):
            with profile(activities=[ProfilerActivity.CPU], profile_memory=True) as profiler:
                output = linear(x)

    trace = tmp_path / "sidecar.json"
    profiler.export_chrome_trace(str(trace))
    events = json.loads(trace.read_text(encoding="utf-8"))["traceEvents"]
    allocations = sorted(
        (event for event in events if event.get("name") == "[memory]" and event["args"]["Device Type"] == 0),
        key=lambda event: event["ts"],
    )
    peak = max(itertools.accumulate(event["args"]["Bytes"] for event in allocations), default=0)
    assert torch.isfinite(output).all() and not torch.equal(output, base)
    assert output.nbytes <= peak <= reserved, f"CPU sidecar peak {peak:,} bytes, adjusted reserve {reserved:,} bytes"


def _legacy_estimate_working_memory(image_seq_len: int, text_seq_len: int, element_size: int) -> int:
    """`QwenImageDenoiseInvocation._estimate_working_memory`'s activations as the node priced them by hand, frozen."""
    return int((image_seq_len + text_seq_len) * 0.25 * MB * (element_size / 2)) + GB


LEGACY_PLATFORMS = [Platform("miopen", "native", os) for os in get_args(OperatingSystem) if os != "windows"]
TRANSFORMERS = [
    _transformer(torch.nn.Identity(), torch.nn.Identity()),
    _transformer(_int8(256), _int8(768)),
]
# Image tokens (noisy plus reference), caption: the sizes the probe measured, an odd one and a very long one.
SHAPES = [(4608, 256), (4096, 77), (8192, 256), (6889, 512), (13778, 256), (65536, 1024)]
CONTROLS = [None, _fun_branch(), _instantx()]


def _cases():
    yield from itertools.product(SHAPES, TRANSFORMERS, CONTROLS, (False, True))


def _reserved(platform, attention, shape, transformer, control, mask) -> int:
    image, text = shape
    with patch.object(spec_module, "platform_for", return_value=platform):
        return _estimate(
            transformer, image=image, text=text, mask=mask, control_model=control, attention=attention
        ).reservation_bytes


def _legacy(attention, shape, transformer, control, mask) -> int:
    """The frozen formula plus what the node added to it: the control tensors, the score matrix for the configured
    heads over the joint sequence, and the whole model's largest dequantization."""
    image, text = shape
    if control is None:
        hints = 0
    elif isinstance(control, QwenImageFunControlBranch):
        hints = (len(control.control_blocks) + 4) * image * control.hidden_size * 2
    else:
        hints = len(control.controlnet_blocks) * image * control.inner_dim * 2
    with ATTENTION[attention].answers():
        score = sdpa_score_matrix_bytes(
            device=ATTENTION[attention].device, dtype=torch.bfloat16, num_heads=24, head_dim=128,
            seq_len=image + text, has_attn_mask=mask, via_diffusers_dispatch=True,
        )  # fmt: skip
    return (
        _legacy_estimate_working_memory(image, text, 2)
        + hints
        + score
        + peak_dequant_transient_bytes(transformer, torch.bfloat16)
    )


class TestLegacyReservation:
    @pytest.mark.parametrize("attention", ["cuda", "hip"], ids=["fused", "materializing"])
    def test_the_reservation_is_the_legacy_formula_byte_for_byte(self, attention) -> None:
        """On the platforms still `legacy`, for transformers that hold no float8 weight: the case where the reservation
        adds none of the terms the formula lacked."""
        mismatches = []
        for shape, transformer, control, mask in _cases():
            expected = _legacy(attention, shape, transformer, control, mask)
            reserved = [
                _reserved(platform, attention, shape, transformer, control, mask) for platform in LEGACY_PLATFORMS
            ]
            if any(value != expected for value in reserved):
                mismatches.append((shape, mask, expected, reserved))
        assert not mismatches, f"{len(mismatches)} cases differ, e.g. (shape, mask, legacy, reserved): {mismatches[:3]}"

    def test_a_float8_build_adds_its_cast_transient_to_the_formula(self) -> None:
        """The formula lacked the compute-dtype copies of a layer's float8 weights; they go on top."""
        transformer = _transformer(_fp8(768))
        with patch.object(spec_module, "platform_for", return_value=LEGACY_PLATFORMS[0]):
            reserved = _estimate(transformer, mask=False).reservation_bytes

        assert reserved == _legacy_estimate_working_memory(4096, 256, 2) + peak_fp8_cast_transient_bytes(
            transformer, torch.bfloat16
        )


EVERY_PLATFORM = [
    Platform(*keys) for keys in itertools.product(get_args(ConvBackend), get_args(Allocator), get_args(OperatingSystem))
]


class TestUnmeasuredPlatforms:
    """`priced_as` prices a platform nothing is measured on with a measured platform's line, whose entry floors its
    values at the legacy constants there, and with them the formula they replaced."""

    @pytest.mark.parametrize(
        "platform",
        [p for p in EVERY_PLATFORM if not is_measured(p)],
        ids=lambda p: f"{p.conv_backend}-{p.allocator}-{p.os}",
    )
    def test_an_unmeasured_platform_reserves_the_legacy_formula_at_least(self, platform) -> None:
        short = []
        for shape, transformer, control, mask in itertools.islice(_cases(), 0, None, 5):
            expected = _legacy("cuda", shape, transformer, control, mask)
            reserved = _reserved(platform, "cuda", shape, transformer, control, mask)
            if reserved < expected:
                short.append((shape, mask, expected, reserved))
        assert not short, f"{len(short)} cases short, e.g. (shape, mask, legacy, reserved): {short[:3]}"
