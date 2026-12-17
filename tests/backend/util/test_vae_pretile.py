"""The decode nodes' up-front tiling rule: tile when an untiled decode would claim more than the VAE's device can give.

Waiting for an out-of-memory error does not work where the driver pages into system memory instead of failing
(Windows ROCm always, NVIDIA's sysmem fallback by default), so the rule has to hold on the estimate alone. The model
cache answers for the loaded VAE (`LoadedModelWithoutConfig.untiled_pass_limit_bytes`): its device, its records and
its own `reserve_vram_gb`.
"""

import math
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from invokeai.app.services.config import get_config
from invokeai.backend.model_manager.load.load_base import LoadedModelWithoutConfig
from invokeai.backend.model_manager.load.model_cache import memory_manager
from invokeai.backend.util import devices as devices_module
from invokeai.backend.util.vae_working_memory import VAE_PRETILE_VRAM_FRACTION, should_pretile_vae_decode
from tests.fixtures.vae_handles import add_record

GIB = 2**30
TOTAL = 16 * GIB


@pytest.fixture(autouse=True)
def _no_allocator_figures_unless_stated(monkeypatch):
    """The decisions below read the allocator of the cache's device; with no card here they start empty."""
    for name in ("memory_reserved", "memory_allocated"):
        monkeypatch.setattr(f"torch.cuda.{name}", lambda device=None: 0)
    monkeypatch.setattr("torch.cuda.memory_stats", lambda device=None: {})
    monkeypatch.setattr(memory_manager, "expandable_segments_enabled", lambda: False)


@pytest.mark.parametrize("fraction", [0.7, VAE_PRETILE_VRAM_FRACTION], ids=["anima", "image-and-video-vaes"])
def test_a_gpu_decode_flips_at_the_share_of_its_devices_memory(fraction, vae_on, monkeypatch):
    vae = vae_on("cuda:1")
    boundary = fraction * TOTAL
    asked: list[torch.device] = []

    def properties(device):
        asked.append(device)
        return MagicMock(total_memory=TOTAL, is_integrated=False)

    monkeypatch.setattr("torch.cuda.get_device_properties", properties)
    assert should_pretile_vae_decode(vae, math.floor(boundary), fraction) is False
    assert should_pretile_vae_decode(vae, math.ceil(boundary) + 1, fraction) is True
    assert torch.device("cuda:1") in asked  # the VAE's own device, not whichever is current


@pytest.mark.parametrize("device_type", ["cpu", "mps"])
def test_a_decode_off_the_gpu_is_never_tiled_on_these_grounds(device_type, vae_on):
    """A cpu_only VAE runs in system RAM, and MPS shares it: device totals are not the constraint there."""
    assert should_pretile_vae_decode(vae_on(device_type), 10**15, VAE_PRETILE_VRAM_FRACTION) is False


def test_a_cpu_only_vae_is_not_limited_by_the_gpu_its_cache_executes_on(caches, monkeypatch):
    """The cache's execution device is a GPU, the VAE's own compute device the CPU."""
    monkeypatch.setattr(
        "torch.cuda.get_device_properties", lambda device: MagicMock(total_memory=TOTAL, is_integrated=False)
    )
    cache = caches("cuda:0")
    vae = LoadedModelWithoutConfig(add_record(cache, "vae", device="cpu"), cache)

    assert should_pretile_vae_decode(vae, 10**15, VAE_PRETILE_VRAM_FRACTION) is False


def test_1024px_stays_untiled_on_an_8gb_card_and_1536px_tiles_on_16gb(vae_on, monkeypatch):
    """The share is chosen so common sizes keep the exact single-pass decode: a Qwen-Image VAE decode at 1024px
    (~5.7 GiB) on an 8 GiB card stays untiled; a FLUX VAE decode at 1536px on ROCm (~15.8 GiB) tiles on 16 GiB."""
    vae = vae_on("cuda")
    monkeypatch.setattr(
        "torch.cuda.get_device_properties", lambda device: MagicMock(total_memory=8 * GIB, is_integrated=False)
    )
    assert not should_pretile_vae_decode(vae, 1024 * 1024 * 2 * 2900, VAE_PRETILE_VRAM_FRACTION)
    monkeypatch.setattr(
        "torch.cuda.get_device_properties", lambda device: MagicMock(total_memory=TOTAL, is_integrated=False)
    )
    assert should_pretile_vae_decode(vae, 1536 * 1536 * 2 * 3600, VAE_PRETILE_VRAM_FRACTION)


def test_an_integrated_cuda_decode_uses_current_host_headroom(vae_on, monkeypatch: pytest.MonkeyPatch) -> None:
    headroom = 8 * GIB
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: MagicMock(is_integrated=True))
    monkeypatch.setattr(memory_manager.MemoryManager, "integrated_cuda_free", staticmethod(lambda _: headroom))
    vae = vae_on("cuda:1")

    assert should_pretile_vae_decode(vae, math.floor(0.9 * headroom)) is False
    assert should_pretile_vae_decode(vae, math.ceil(0.9 * headroom) + 1) is True


def test_a_full_decode_is_limited_by_the_xpu_total_even_on_a_shared_pool(
    vae_on, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("invokeai.backend.util.devices.xpu_device_is_integrated", lambda _: True)
    monkeypatch.setattr(torch.xpu, "get_device_properties", lambda _: MagicMock(total_memory=TOTAL))
    assert should_pretile_vae_decode(vae_on("xpu:1"), TOTAL)


def test_the_pretile_gate_uses_the_memory_the_device_will_keep_resident(vae_on, monkeypatch):
    """The gate must measure against what the device keeps resident, not the card's nameplate total.

    This is the platform the feature was written for: the docstring justifies up-front tiling with
    "on Windows, drivers page an allocation that does not fit into system memory instead of failing
    it (always for ROCm)". Windows pages once the process passes its WDDM budget, so the gate has to
    compare against that budget rather than `total_memory`.

    A 16 GiB card whose budget is down to 12.5 GiB pages a 13.3 GiB decode (FLUX.1 at 1408px on
    MIOpen). No out-of-memory error is raised there, so the nodes' tiled retry never fires and the
    generation just crawls. Measured against the card total the decode looks fine (13.3 < 14.4 GiB),
    so it is not tiled.
    """
    total_bytes = 16 * GIB
    budget_bytes = int(12.5 * GIB)
    estimate = 1408 * 1408 * 2 * 3600  # 13.3 GiB: under 90% of the card, over the budget

    monkeypatch.setattr(
        "torch.cuda.get_device_properties", lambda device: MagicMock(total_memory=total_bytes, is_integrated=False)
    )
    # This process has allocated nothing yet, so its residency cannot lift the ceiling above the budget.
    monkeypatch.setattr("invokeai.backend.util.wddm.local_video_memory", lambda device: (budget_bytes, 0))
    monkeypatch.setattr("invokeai.backend.util.wddm.paged_bytes", lambda device: 0)

    assert estimate < VAE_PRETILE_VRAM_FRACTION * total_bytes, "test shape must look fine against the card total"
    assert estimate > budget_bytes, "test shape must exceed what Windows would keep resident"

    assert should_pretile_vae_decode(vae_on("cuda:0"), estimate) is True


def test_a_budget_below_our_own_residency_does_not_tile_a_decode_that_fits(vae_on, monkeypatch):
    """Windows trims the budget as the process itself grows -- measured on an RX 9060 XT, 15.09 GiB until it passes
    about 12 of 16 GiB, then 7.62, i.e. below what it already holds. That is an instruction to trim itself, which the
    cache does for the reservation, so the ceiling is what it holds: comparing against the bare budget tiled a 7.0 GiB
    Z-Image decode against a 6.9 GiB line mid-session and changed output that had been pixel-identical."""
    total_bytes = 16 * GIB
    estimate = 7 * GIB

    monkeypatch.setattr(
        "torch.cuda.get_device_properties", lambda device: MagicMock(total_memory=total_bytes, is_integrated=False)
    )
    monkeypatch.setattr("invokeai.backend.util.wddm.local_video_memory", lambda device: (int(7.6 * GIB), 12 * GIB))
    monkeypatch.setattr("invokeai.backend.util.wddm.paged_bytes", lambda device: 0)  # alone: nothing paged out

    assert should_pretile_vae_decode(vae_on("cuda:0"), estimate) is False


def test_a_decode_beyond_both_the_budget_and_our_residency_is_tiled(vae_on, monkeypatch):
    """The combined state -- something else holds part of the card and Invoke holds the rest -- is the one where the
    budget does carry the foreign pressure: evicting everything of ours reaches our own usage, not the whole card."""
    total_bytes = 16 * GIB
    estimate = int(8.93 * GIB)  # a Qwen-Image 1024px decode peak

    monkeypatch.setattr(
        "torch.cuda.get_device_properties", lambda device: MagicMock(total_memory=total_bytes, is_integrated=False)
    )
    monkeypatch.setattr(
        "invokeai.backend.util.wddm.local_video_memory", lambda device: (int(7.55 * GIB), int(8.2 * GIB))
    )
    monkeypatch.setattr("invokeai.backend.util.wddm.paged_bytes", lambda device: 0)

    assert estimate < VAE_PRETILE_VRAM_FRACTION * total_bytes, "the card total alone would let this through"
    assert should_pretile_vae_decode(vae_on("cuda:0"), estimate) is True


QWEN_1024_DECODE = int(8.93 * GIB)


@pytest.fixture
def windows_rocm(monkeypatch):
    """Sets the WDDM budget, usage and paged bytes (GiB; None: unknown) of a 16 GiB card."""

    def set_state(budget: float, usage: float | None, paged: float | None) -> None:
        monkeypatch.setattr(
            "torch.cuda.get_device_properties", lambda device: MagicMock(total_memory=16 * GIB, is_integrated=False)
        )
        usage_bytes = None if usage is None else int(usage * GIB)
        monkeypatch.setattr(
            "invokeai.backend.util.wddm.local_video_memory", lambda device: (int(budget * GIB), usage_bytes)
        )
        paged_bytes = None if paged is None else int(paged * GIB)
        monkeypatch.setattr("invokeai.backend.util.wddm.paged_bytes", lambda device: paged_bytes)

    return set_state


def test_usage_windows_has_paged_out_does_not_lift_the_ceiling(vae_on, windows_rocm):
    """Next to an 8 GiB holder the budget steps down to its share of the card while `CurrentUsage` keeps counting what
    Windows paged out (measured: budget 7.58 GiB, usage 9.65 GiB, 7.70 GiB actually in VRAM). Only the resident part
    may override the budget; taking the whole usage priced this decode against a 12 GiB ceiling and let it page."""
    windows_rocm(budget=7.6, usage=12.0, paged=4.3)

    assert should_pretile_vae_decode(vae_on("cuda:0"), QWEN_1024_DECODE) is True


def test_usage_beyond_the_card_leaves_the_budget_in_charge(vae_on, windows_rocm):
    """An over-committed process reports more usage than the card has; that says nothing about residency, and
    clamping it to the card size switched the correction off exactly while Windows was paging."""
    windows_rocm(budget=7.6, usage=None, paged=4.3)

    assert should_pretile_vae_decode(vae_on("cuda:0"), QWEN_1024_DECODE) is True


def test_residency_unknown_leaves_the_budget_in_charge(vae_on, windows_rocm):
    """Without a paged-bytes reading the resident part is unknown, so a budget below our usage is taken as it is."""
    windows_rocm(budget=7.6, usage=12.0, paged=None)

    assert should_pretile_vae_decode(vae_on("cuda:0"), 7 * GIB) is True


def test_the_card_total_stands_when_windows_does_not_answer(vae_on, monkeypatch):
    """Off Windows ROCm, and whenever the driver cannot answer, the rule is the card's own size."""
    monkeypatch.setattr(
        "torch.cuda.get_device_properties", lambda device: MagicMock(total_memory=TOTAL, is_integrated=False)
    )
    monkeypatch.setattr("invokeai.backend.util.wddm.local_video_memory", lambda device: None)
    vae = vae_on("cuda:0")

    assert should_pretile_vae_decode(vae, 7 * GIB) is False
    assert should_pretile_vae_decode(vae, 15 * GIB) is True


FLUX2_2048_DECODE = int(17.4 * GIB)


def test_a_decode_that_fits_beside_another_program_stays_untiled_and_tiles_when_it_does_not(
    windows_nvidia_card, vae_on
):
    """FLUX.2 Klein at 2048px (17.4 GiB decode) on a 24 GiB RTX 4090: alone, NVML reads 22.2 GiB free and it stays
    untiled; next to a program holding 7 GiB, NVML reads
    14.85 GiB and the decode would page."""
    vae = vae_on("cuda:0")

    windows_nvidia_card["free"] = int(22.2 * GIB)
    assert should_pretile_vae_decode(vae, FLUX2_2048_DECODE) is False

    windows_nvidia_card["free"] = int(14.85 * GIB)
    assert should_pretile_vae_decode(vae, FLUX2_2048_DECODE) is True


@pytest.mark.parametrize(
    ("holder", "expected_room_gib"),
    [("unlocked transformer", 19), ("locked transformer", 13), ("inactive splits", 10)],
)
def test_only_what_the_cache_can_give_back_counts_as_room(windows_nvidia_card, caches, holder, expected_room_gib):
    """Beside a 3 GiB program 10 GiB are free and the allocator holds 9 GiB more than NVML counts as used; the same
    totals but different holders. An unlocked transformer's 6 GiB leave when the cache offloads it, and the allocator
    returns its 3 unused GiB: 19 GiB of room. A locked one stays: 13. Bytes in inactive splits (free space inside
    partly used segments) cannot serve a decode and `empty_cache()` cannot return them: 10 GiB."""
    cache = caches("cuda:0")
    vae = LoadedModelWithoutConfig(add_record(cache, "vae"), cache)
    windows_nvidia_card["free"] = 10 * GIB
    windows_nvidia_card["reserved"] = 9 * GIB
    if holder == "inactive splits":
        windows_nvidia_card.update(allocated=3 * GIB, inactive=6 * GIB)
    else:
        windows_nvidia_card.update(allocated=6 * GIB)
        add_record(
            cache,
            "transformer",
            size=6 * GIB,
            resident=6 * GIB,
            locked=holder == "locked transformer",
        )

    assert vae.untiled_pass_limit_bytes(0.9) == expected_room_gib * GIB
    assert should_pretile_vae_decode(vae, FLUX2_2048_DECODE) is (expected_room_gib * GIB < FLUX2_2048_DECODE)


@pytest.mark.parametrize("backend", ["expandable segments", "cudaMallocAsync"])
def test_where_the_offload_trims_the_pool_all_its_unused_bytes_count(windows_nvidia_card, caches, monkeypatch, backend):
    """With expandable segments or cudaMallocAsync the allocator reports no usable inactive splits, but the offload
    trims after each move, so reserved minus allocated is what comes back. Crediting nothing would tile a decode that
    fits next to a warm pool: 4 GiB free + 5 unused = 9 GiB."""
    cache = caches("cuda:0")
    vae = LoadedModelWithoutConfig(add_record(cache, "vae"), cache)
    if backend == "expandable segments":
        monkeypatch.setattr(memory_manager, "expandable_segments_enabled", lambda: True)
    else:
        cache.memory_manager._uses_cuda_async_pool = lambda: True  # type: ignore[method-assign]
    windows_nvidia_card.update(free=4 * GIB, allocated=2 * GIB, reserved=7 * GIB, inactive=0)

    assert vae.untiled_pass_limit_bytes(0.9) == 9 * GIB


def test_a_vae_that_cannot_stream_gets_no_room_from_its_own_resident_weights(windows_nvidia_card, vae_on):
    """15.5 GiB are free and the VAE's 1.26 GiB of weights are resident. A 16.23 GiB pass needs them in place: without
    partial loading they are no room (15.5 GiB, and what is not resident yet is still to be loaded), and the pass is
    tiled. A VAE that streams moves them out for the pass: 16.76 GiB."""
    decode = int(16.23 * GIB)
    weights = int(1.26 * GIB)
    windows_nvidia_card["free"] = int(15.5 * GIB)

    whole = vae_on("cuda:0", size=weights, resident=weights, partial=False)
    assert whole.untiled_pass_limit_bytes(0.9) == int(15.5 * GIB)
    assert should_pretile_vae_decode(whole, decode) is True

    streaming = vae_on("cuda:0", size=weights, resident=weights)
    assert streaming.untiled_pass_limit_bytes(0.9) == int(15.5 * GIB) + weights
    assert should_pretile_vae_decode(streaming, decode) is False

    missing = vae_on("cuda:0", size=weights, resident=0, partial=False)
    assert missing.untiled_pass_limit_bytes(0.9) == int(15.5 * GIB) - weights


def test_the_fraction_still_binds_when_there_is_more_room_than_the_fraction_allows(windows_nvidia_card, vae_on):
    """23 GiB of room, but 0.9 x the 24 GiB card is 21.6: a 21.7 GiB decode tiles as it did before."""
    windows_nvidia_card["free"] = 23 * GIB
    vae = vae_on("cuda:0")

    assert should_pretile_vae_decode(vae, int(21.7 * GIB)) is True
    assert should_pretile_vae_decode(vae, int(21.5 * GIB)) is False


def test_unknown_nvml_keeps_the_rule_of_the_cards_size(windows_nvidia_card, vae_on):
    windows_nvidia_card["free"] = None

    assert should_pretile_vae_decode(vae_on("cuda:0"), FLUX2_2048_DECODE) is False


def test_reserve_vram_is_kept_out_of_an_untiled_decode(windows_nvidia_card, vae_on):
    """With 22.2 GiB of room, a 17.4 GiB decode leaves 4.8 GiB: a 6 GiB reserve is not met, so it tiles."""
    windows_nvidia_card["free"] = int(22.2 * GIB)

    assert should_pretile_vae_decode(vae_on("cuda:0", reserve_vram_gb=4), FLUX2_2048_DECODE) is False
    assert should_pretile_vae_decode(vae_on("cuda:0", reserve_vram_gb=6), FLUX2_2048_DECODE) is True


@pytest.fixture
def linux_card(monkeypatch):
    """A 24 GiB NVIDIA card under Linux with nothing else on it."""
    monkeypatch.setattr(devices_module, "sys", SimpleNamespace(platform="linux", maxsize=sys.maxsize))
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(
        "torch.cuda.get_device_properties", lambda device: MagicMock(total_memory=24 * GIB, is_integrated=False)
    )
    monkeypatch.setattr("invokeai.backend.util.wddm.local_video_memory", lambda device: None)


def test_reserve_vram_applies_on_linux_too(linux_card, vae_on):
    """A 24 GiB card with nothing else on it: 0.9 x 24 = 21.6 GiB without a reserve; with 8 GiB reserved only 16 GiB
    remain for the 17.4 GiB decode."""
    assert should_pretile_vae_decode(vae_on("cuda:0", reserve_vram_gb=0), FLUX2_2048_DECODE) is False
    assert should_pretile_vae_decode(vae_on("cuda:0", reserve_vram_gb=8), FLUX2_2048_DECODE) is True


def test_the_reserve_is_the_one_of_the_cache_not_the_global_configuration(linux_card, vae_on, monkeypatch):
    """An embedder gives the model cache its own `reserve_vram_gb`. The cache keeps 8 GiB free of a 24 GiB card
    whatever the global configuration says, so a 17.4 GiB decode tiles with the global reserve at 0; and a global
    reserve of 8 does not tile it where the cache keeps nothing."""
    monkeypatch.setattr(get_config(), "reserve_vram_gb", 0)
    assert should_pretile_vae_decode(vae_on("cuda:0", reserve_vram_gb=8), FLUX2_2048_DECODE) is True

    monkeypatch.setattr(get_config(), "reserve_vram_gb", 8)
    assert should_pretile_vae_decode(vae_on("cuda:0", reserve_vram_gb=0), FLUX2_2048_DECODE) is False


def test_a_small_reserve_leaves_the_decision_alone_where_the_fraction_binds(linux_card, vae_on):
    """24 GiB card, nothing else on it, 2 GiB reserved: 22 GiB remain, more than the 21.6 GiB the fraction allows, so a
    21.5 GiB decode stays untiled. Subtracting the reserve from the fraction's figure would tile it."""
    assert should_pretile_vae_decode(vae_on("cuda:0", reserve_vram_gb=2), int(21.5 * GIB)) is False


def test_the_room_is_read_for_the_device_the_decode_runs_on(windows_nvidia_card, vae_on, monkeypatch):
    """Two cards: device 0 has 5 GiB free and holds 1 GiB, device 1 has 22 GiB free. Each decode is judged on its own."""
    free = {0: 5 * GIB, 1: 22 * GIB}
    held = {0: 1 * GIB, 1: 0}
    monkeypatch.setattr(devices_module.nvml, "free_memory", lambda device: free[device.index])
    monkeypatch.setattr("torch.cuda.memory_reserved", lambda device=None: held[device.index])

    assert should_pretile_vae_decode(vae_on("cuda:1"), FLUX2_2048_DECODE) is False
    assert should_pretile_vae_decode(vae_on("cuda:0"), FLUX2_2048_DECODE) is True


def test_a_1536px_flux2_decode_stays_untiled_on_a_12_gib_card_with_no_other_program(
    windows_nvidia_card, vae_on, monkeypatch
):
    """Measured on a simulated 12 GiB card: the decode reserves 10.02 GiB and peaks at 9.5, so it fits without paging
    when NVML reads 10.25 GiB free; with 9.5 GiB free it does not."""
    monkeypatch.setattr(
        "torch.cuda.get_device_properties", lambda device: MagicMock(total_memory=12 * GIB, is_integrated=False)
    )
    decode = int(10.02 * GIB)
    vae = vae_on("cuda:0")

    windows_nvidia_card["free"] = int(10.25 * GIB)
    assert should_pretile_vae_decode(vae, decode) is False

    windows_nvidia_card["free"] = int(9.5 * GIB)
    assert should_pretile_vae_decode(vae, decode) is True
