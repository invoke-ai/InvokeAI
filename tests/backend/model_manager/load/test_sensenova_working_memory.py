from types import SimpleNamespace

import pytest
import torch

from invokeai.backend.sensenova import working_memory
from invokeai.backend.working_memory.platform import Platform


@pytest.fixture
def model():
    return SimpleNamespace(
        patch_size=16,
        downsample_ratio=0.5,
        concat_time_token_num=0,
        use_pixel_head=True,
        config=SimpleNamespace(
            llm_config=SimpleNamespace(
                hidden_size=4096,
                intermediate_size=12288,
                num_hidden_layers=42,
                num_attention_heads=32,
                num_key_value_heads=8,
                head_dim=128,
            ),
        ),
    )


@pytest.mark.parametrize(
    ("unconditional_tokens", "slope", "intercept"),
    [
        (0, 431156, 270532608),
        (9, 693863, 190840832),
    ],
)
def test_calibrated_reservation(model, monkeypatch, unconditional_tokens, slope, intercept):
    monkeypatch.setattr(
        working_memory,
        "sdpa_score_matrix_bytes",
        lambda **kwargs: 0,
    )

    estimate = working_memory.estimate_sensenova_working_memory(
        model,
        width=1024,
        height=1024,
        positive_tokens=261,
        unconditional_tokens=unconditional_tokens,
        device=torch.device("cpu"),
    )

    assert estimate.reservation_bytes == (slope * (1024 + 261 + unconditional_tokens) + intercept)


def test_attention_allowance_is_added(model, monkeypatch):
    monkeypatch.setattr(
        working_memory,
        "sdpa_score_matrix_bytes",
        lambda **kwargs: kwargs["seq_len"] ** 2,
    )

    estimate = working_memory.estimate_sensenova_working_memory(
        model,
        width=1024,
        height=1024,
        positive_tokens=261,
        unconditional_tokens=9,
        device=torch.device("cpu"),
    )

    baseline = 693863 * (1024 + 261 + 9) + 190840832

    assert estimate.reservation_bytes == baseline + 1285**2


@pytest.mark.parametrize(
    ("backend", "allocator", "width", "tokens", "expected"),
    [
        ("cudnn", "native", 1024, 261, True),
        ("cudnn", "native", 2048, 571, True),
        ("cudnn", "native", 4096, 261, False),
        ("cudnn", "native", 1024, 1024, False),
        ("cudnn", "cudaMallocAsync", 1024, 261, False),
        ("miopen", "native", 1024, 261, False),
        ("cpu", "native", 1024, 261, False),
    ],
)
def test_calibrated_regime(model, monkeypatch, backend, allocator, width, tokens, expected):
    monkeypatch.setattr(
        working_memory,
        "platform_for",
        lambda device: Platform(backend, allocator, "windows"),
    )

    assert (
        working_memory.supports_calibrated_working_memory(
            model,
            width=width,
            height=1024,
            positive_tokens=tokens,
            unconditional_tokens=9,
            device=torch.device("cuda:0"),
        )
        is expected
    )


def test_unmeasured_model_geometry_uses_fallback(model, monkeypatch):
    monkeypatch.setattr(
        working_memory,
        "platform_for",
        lambda device: Platform("cudnn", "native", "windows"),
    )

    model.config.llm_config.num_hidden_layers = 48

    assert not working_memory.supports_calibrated_working_memory(
        model,
        width=1024,
        height=1024,
        positive_tokens=261,
        unconditional_tokens=9,
        device=torch.device("cuda:0"),
    )


@pytest.mark.parametrize(
    ("width", "height", "expected_bytes"),
    [
        (1024, 1024, 4 * 2**30),
        (1536, 2720, 4837498144),
        (4096, 4096, 15521701152),
    ],
)
def test_fallback_fused_attention(model, monkeypatch, width, height, expected_bytes):
    monkeypatch.setattr(
        working_memory,
        "sdpa_score_matrix_bytes",
        lambda **kwargs: 0,
    )

    reservation = working_memory.estimate_working_memory_bytes(
        model,
        width=width,
        height=height,
        positive_tokens=261,
        unconditional_tokens=9,
        device=torch.device("cuda:0"),
    )

    assert reservation == expected_bytes


@pytest.mark.parametrize("image_factor", [0, 512])
def test_fallback_reserves_peak_attention_phase(model, monkeypatch, image_factor):
    def score_bytes(**kwargs):
        assert not kwargs["has_attn_mask"]
        assert kwargs["seq_len"] == 4341
        return image_factor * kwargs["seq_len"] ** 2

    monkeypatch.setattr(
        working_memory,
        "sdpa_score_matrix_bytes",
        score_bytes,
    )

    reservation = working_memory.estimate_working_memory_bytes(
        model,
        width=1536,
        height=2720,
        positive_tokens=261,
        unconditional_tokens=9,
        device=torch.device("cuda:0"),
    )

    expected_attention = max(
        32 * 261**2 * 17,
        image_factor * 4341**2,
    )

    assert reservation == 4800440320 + expected_attention


def test_fallback_reserves_eager_attention_for_long_prompts(model, monkeypatch):
    monkeypatch.setattr(
        working_memory,
        "sdpa_score_matrix_bytes",
        lambda **kwargs: 0,
    )

    reservation = working_memory.estimate_working_memory_bytes(
        model,
        width=1024,
        height=1024,
        positive_tokens=8000,
        unconditional_tokens=9,
        device=torch.device("cuda:0"),
    )

    # Fused generation attention does not remove the eager prefix scores.
    assert reservation == 42367426560


@pytest.mark.parametrize(
    ("image_conditioned_tokens", "expected_bytes"),
    [(0, 51473278976), (9000, 53021566976), (12000, 89382526976)],
)
def test_editing_fallback_accounts_for_active_prefixes(model, monkeypatch, image_conditioned_tokens, expected_bytes):
    monkeypatch.setattr(working_memory, "sdpa_score_matrix_bytes", lambda **kwargs: 0)
    positive_tokens = 9000
    unconditional_tokens = 9
    reference_tokens = 8192
    reservation = working_memory.estimate_working_memory_bytes(
        model,
        width=1024,
        height=1024,
        positive_tokens=positive_tokens,
        unconditional_tokens=unconditional_tokens,
        image_conditioned_tokens=image_conditioned_tokens,
        reference_tokens=reference_tokens,
        device=torch.device("cuda:0"),
    )
    # Frozen phase-separated conservative fallback byte counts.
    assert reservation == expected_bytes


def test_editing_fallback_prices_longest_image_conditioned_prefix(model, monkeypatch):
    def score_bytes(**kwargs):
        assert kwargs["seq_len"] == 13024
        assert not kwargs["has_attn_mask"]
        return 32 * kwargs["seq_len"] ** 2 * 17

    monkeypatch.setattr(working_memory, "sdpa_score_matrix_bytes", score_bytes)
    args = {
        "width": 1024,
        "height": 1024,
        "positive_tokens": 9000,
        "unconditional_tokens": 0,
        "image_conditioned_tokens": 12000,
        "reference_tokens": 8192,
        "device": torch.device("cuda:0"),
    }
    math_attention = working_memory.estimate_working_memory_bytes(model, **args)
    monkeypatch.setattr(working_memory, "sdpa_score_matrix_bytes", lambda **kwargs: 0)
    fused_attention = working_memory.estimate_working_memory_bytes(model, **args)
    assert math_attention == 104234516480
    assert fused_attention == 89380978688


def test_reference_conditioning_is_outside_calibrated_regime(model, monkeypatch):
    monkeypatch.setattr(working_memory, "platform_for", lambda device: Platform("cudnn", "native", "windows"))
    # A small reference prefix can still fall within the text-only token bounds.
    assert not working_memory.supports_calibrated_working_memory(
        model,
        width=1024,
        height=1024,
        positive_tokens=300,
        unconditional_tokens=9,
        reference_tokens=256,
        device=torch.device("cuda:0"),
    )


# Real BF16 checkpoint, RTX 5090 Laptop, Windows native CUDA allocator,
# torch 2.14.1+cu130, 8 steps, Jan 2 2027. R4C used an 8 GiB
# residency target; R6A used normal cache admission.
# Demand is the maximum of driver/reserved/allocated cold and warm peaks
# above the loaded-model baseline (windows-d3dkmt). These are independent
# measured observations, not a reproduction of the reservation formula.
@pytest.mark.parametrize(
    ("size", "positive", "image", "unconditional", "references", "trial", "demand", "fallback"),
    [
        (1024, 4360, 4107, 0, 4096, 10006450176, 8835301376, 15191009280),
        (2048, 4385, 4113, 9, 4096, 10111275456, 8919187456, 15329929760),
        (1024, 4360, 0, 0, 4096, 9299914752, 7755268096, 14484473856),
        (1536, 4325, 0, 9, 4050, 9158884288, 7616856064, 14295911712),
        (1536, 2323, 2061, 9, 2048, 4294967296, 2661285888, 5999779616),
        (1024, 4552, 4107, 0, 4096, 10806054912, 8420065280, 16255543296),
        (2048, 1288, 1035, 9, 1024, 4673617920, 4032823296, 6422642688),
        (2048, 2982, 2715, 9, 2700, 5271252992, 4164943872, 8478325888),
    ],
    ids=[
        "two-branch",
        "three-branch",
        "single",
        "equal-cfg",
        "medium",
        "long-prompt",
        "generation-dominated",
        "phase-transition",
    ],
)
def test_editing_reservation_covers_measured_points(
    model, monkeypatch, size, positive, image, unconditional, references, trial, demand, fallback
):
    monkeypatch.setattr(working_memory, "sdpa_score_matrix_bytes", lambda **kwargs: 0)
    monkeypatch.setattr(working_memory, "platform_for", lambda device: Platform("cudnn", "native", "windows"))
    monkeypatch.setattr(working_memory, "_matches_measured_editing_runtime", lambda device: True)
    estimate = working_memory.estimate_sensenova_editing_working_memory(
        model,
        width=size,
        height=size,
        positive_tokens=positive,
        image_conditioned_tokens=image,
        unconditional_tokens=unconditional,
        reference_tokens=references,
        device=torch.device("cuda:0"),
    )
    assert estimate is not None
    assert estimate.estimator == "denoise.sensenova_editing"
    reservation = estimate.reservation_bytes
    assert reservation == trial
    assert reservation >= demand
    # The shared 1.3x gate applies when the measured score coefficient decides;
    # the analytic generation phase and the minimum floor are exempt by design.
    if any(term.name == "prefix_scores" and term.included for term in estimate.terms):
        assert reservation <= 1.3 * demand
    assert reservation <= fallback
    assert (
        working_memory.estimate_working_memory_bytes(
            model,
            width=size,
            height=size,
            positive_tokens=positive,
            image_conditioned_tokens=image,
            unconditional_tokens=unconditional,
            reference_tokens=references,
            device=torch.device("cuda:0"),
        )
        == fallback
    )


@pytest.mark.parametrize(
    "change",
    ["rocm", "async", "expandable", "cpu", "geometry", "large-output", "long-prompt", "math"],
)
def test_editing_unmeasured_regime_uses_fallback(model, monkeypatch, change):
    args = {
        "width": 1024,
        "height": 1024,
        "positive_tokens": 4360,
        "image_conditioned_tokens": 4107,
        "unconditional_tokens": 0,
        "reference_tokens": 4096,
        "device": torch.device("cuda:0"),
    }
    platform = Platform("cudnn", "native", "windows")
    if change == "rocm":
        platform = Platform("miopen", "native", "windows")
    elif change == "async":
        platform = Platform("cudnn", "cudaMallocAsync", "windows")
    elif change == "expandable":
        platform = Platform("cudnn", "expandable", "windows")
    elif change == "cpu":
        args["device"] = torch.device("cpu")
    elif change == "geometry":
        model.config.llm_config.num_hidden_layers = 48
    elif change == "large-output":
        args["width"] = args["height"] = 2080
    elif change == "long-prompt":
        args["positive_tokens"] = 4609
    monkeypatch.setattr(working_memory, "sdpa_score_matrix_bytes", lambda **kwargs: 2**30 if change == "math" else 0)
    _mock_measured_runtime(monkeypatch)
    monkeypatch.setattr(working_memory, "platform_for", lambda device: platform)
    assert working_memory.estimate_sensenova_editing_working_memory(model, **args) is None


def _mock_measured_runtime(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (12, 0))


@pytest.mark.parametrize(
    ("change", "eligible"),
    [
        (None, True),
        ("ampere", True),
        ("ada", True),
        ("older", False),
        ("torch", True),
        ("cuda", True),
        ("cudnn", True),
        ("disabled", True),
        ("exclusive", True),
        ("query", False),
        ("hip", False),
    ],
)
def test_editing_runtime_qualification(monkeypatch, change, eligible):
    _mock_measured_runtime(monkeypatch)
    monkeypatch.setattr(working_memory, "platform_for", lambda device: Platform("cudnn", "native", "windows"))
    capability = {"ampere": (8, 0), "ada": (8, 9), "older": (7, 5)}.get(change, (12, 0))
    if change == "torch":
        monkeypatch.setattr(torch, "__version__", "2.14.2+cu130")
    elif change == "cuda":
        monkeypatch.setattr(torch.version, "cuda", "13.1")
    elif change == "cudnn":
        monkeypatch.setattr(torch.backends.cudnn, "version", lambda: 92401)
    elif change == "disabled":
        monkeypatch.setattr(torch.backends.cuda, "cudnn_sdp_enabled", lambda: False)
    elif change == "exclusive":
        monkeypatch.setattr(torch.backends.cuda, "math_sdp_enabled", lambda: False)
    elif change == "hip":
        monkeypatch.setattr(torch.version, "hip", "test")

    def device_capability(device):
        assert device == torch.device("cuda:2")
        if change == "query":
            raise RuntimeError("cannot query device")
        return capability

    def unexpected_device_properties(device):
        raise AssertionError("Device identity must not be part of eligibility")

    monkeypatch.setattr(torch.cuda, "get_device_capability", device_capability)
    monkeypatch.setattr(torch.cuda, "get_device_properties", unexpected_device_properties)
    assert working_memory._matches_measured_editing_runtime(torch.device("cuda:2")) is eligible


@pytest.mark.parametrize(
    ("changes", "eligible"),
    [
        ({}, True),
        ({"width": 992, "height": 992}, True),
        ({"width": 1024, "height": 1024}, True),
        ({"width": 1056, "height": 1056}, True),
        ({"width": 2080, "height": 2080}, False),
        ({"width": 1216, "height": 832}, True),
        ({"width": 512, "height": 2048}, True),
        ({"width": 480}, False),
        ({"height": 1025}, False),
        ({"reference_tokens": 1023}, False),
        ({"reference_tokens": 4097, "positive_tokens": 4200, "image_conditioned_tokens": 4110}, False),
        ({"reference_tokens": 4096, "positive_tokens": 4552, "image_conditioned_tokens": 4113}, True),
        ({"positive_tokens": 4553}, False),
        ({"positive_tokens": 1480}, True),
        ({"positive_tokens": 1481}, False),
        ({"image_conditioned_tokens": 1041}, True),
        ({"image_conditioned_tokens": 1042}, False),
        ({"positive_tokens": 1023}, False),
        ({"image_conditioned_tokens": 4114}, False),
        ({"image_conditioned_tokens": 1023}, False),
        ({"image_conditioned_tokens": 0, "unconditional_tokens": 0}, True),
        ({"unconditional_tokens": 10}, False),
        ({"unconditional_tokens": 1}, False),
    ],
)
def test_editing_shape_qualification_boundaries(model, monkeypatch, changes, eligible):
    monkeypatch.setattr(working_memory, "_matches_measured_editing_runtime", lambda device: True)
    monkeypatch.setattr(working_memory, "sdpa_score_matrix_bytes", lambda **kwargs: 0)
    monkeypatch.setattr(working_memory, "platform_for", lambda device: Platform("cudnn", "native", "windows"))
    args = {
        "width": 2048,
        "height": 2048,
        "positive_tokens": 1288,
        "image_conditioned_tokens": 1035,
        "unconditional_tokens": 9,
        "reference_tokens": 1024,
        "device": torch.device("cuda:2"),
    }
    args.update(changes)
    assert (working_memory.estimate_sensenova_editing_working_memory(model, **args) is not None) is eligible


def test_generation_phase_is_required_for_measured_boundary(model, monkeypatch):
    monkeypatch.setattr(working_memory, "_matches_measured_editing_runtime", lambda device: True)
    monkeypatch.setattr(working_memory, "sdpa_score_matrix_bytes", lambda **kwargs: 0)
    monkeypatch.setattr(working_memory, "platform_for", lambda device: Platform("cudnn", "native", "windows"))
    estimate = working_memory.estimate_sensenova_editing_working_memory(
        model,
        width=2048,
        height=2048,
        positive_tokens=1288,
        image_conditioned_tokens=1035,
        unconditional_tokens=9,
        reference_tokens=1024,
        device=torch.device("cuda:2"),
    )
    assert estimate is not None
    # R6A actual full-checkpoint demand, 17434417536 resident parameter bytes.
    assert estimate.reservation_bytes == 4673617920
    assert estimate.reservation_bytes >= 4032823296
    assert any(term.name == "generation_phase" and term.included for term in estimate.terms)
    assert not any(term.name == "prefix_scores" and term.included for term in estimate.terms)


@pytest.mark.parametrize("os_name", ["windows", "linux"])
def test_editing_aligned_rectangular_output_uses_calibration(model, monkeypatch, os_name):
    _mock_measured_runtime(monkeypatch)
    monkeypatch.setattr(working_memory, "platform_for", lambda device: Platform("cudnn", "native", os_name))
    monkeypatch.setattr(working_memory, "sdpa_score_matrix_bytes", lambda **kwargs: 0)
    estimate = working_memory.estimate_sensenova_editing_working_memory(
        model,
        width=1216,
        height=832,
        positive_tokens=4360,
        image_conditioned_tokens=4107,
        unconditional_tokens=0,
        reference_tokens=4096,
        device=torch.device("cuda:0"),
    )
    assert estimate is not None
    assert estimate.reservation_bytes == 10006450176
