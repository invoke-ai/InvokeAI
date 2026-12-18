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
from invokeai.backend.model_manager.load.model_cache.model_cache import VRAM_MOVE_PASS_BYTES
from invokeai.backend.qwen_image_2_1 import vae as qwen_image_2_1_vae
from invokeai.backend.util import devices as devices_module
from invokeai.backend.util.devices import TorchDevice
from invokeai.backend.util.vae_working_memory import (
    VAE_PRETILE_VRAM_FRACTION,
    VaeDecodeTiling,
    plan_vae_decode_tiling,
    should_pretile_vae_decode,
)
from invokeai.backend.working_memory.estimate import WorkingMemoryEstimate, WorkingMemoryTerm
from tests.fixtures.vae_handles import add_record

GIB = 2**30
TOTAL = 16 * GIB


def _tiled_up_front(
    vae: LoadedModelWithoutConfig, needed: int, vram_fraction: float = VAE_PRETILE_VRAM_FRACTION
) -> bool:
    """The decision on an untiled decode of `needed` bytes by the limit the model cache gives for `vae`."""
    return should_pretile_vae_decode(vae.untiled_pass_limit_bytes(needed, vram_fraction), needed)


def _room(vae: LoadedModelWithoutConfig) -> int | None:
    """The limit for a pass that does not fit: all the room there is on a 24 GiB card, what a trim returns included."""
    return vae.untiled_pass_limit_bytes(24 * GIB, 0.9)


@pytest.fixture(autouse=True)
def _no_allocator_figures_unless_stated(monkeypatch):
    """The decisions below read the allocator of the cache's device; with no card here they start empty."""
    for name in ("memory_reserved", "memory_allocated"):
        monkeypatch.setattr(f"torch.cuda.{name}", lambda device=None: 0)
    monkeypatch.setattr("torch.cuda.memory_stats", lambda device=None: {})


@pytest.mark.parametrize("fraction", [0.7, VAE_PRETILE_VRAM_FRACTION], ids=["anima", "image-and-video-vaes"])
def test_a_gpu_decode_flips_at_the_share_of_its_devices_memory(fraction, vae_on, monkeypatch):
    vae = vae_on("cuda:1")
    boundary = fraction * TOTAL
    asked: list[torch.device] = []

    def properties(device):
        asked.append(device)
        return MagicMock(total_memory=TOTAL, is_integrated=False)

    monkeypatch.setattr("torch.cuda.get_device_properties", properties)
    assert _tiled_up_front(vae, math.floor(boundary), fraction) is False
    assert _tiled_up_front(vae, math.ceil(boundary) + 1, fraction) is True
    assert torch.device("cuda:1") in asked  # the VAE's own device, not whichever is current


@pytest.mark.parametrize("device_type", ["cpu", "mps"])
def test_a_decode_off_the_gpu_is_never_tiled_on_these_grounds(device_type, vae_on):
    """A cpu_only VAE runs in system RAM, and MPS shares it: device totals are not the constraint there."""
    assert _tiled_up_front(vae_on(device_type), 10**15, VAE_PRETILE_VRAM_FRACTION) is False


def test_a_cpu_only_vae_is_not_limited_by_the_gpu_its_cache_executes_on(caches, monkeypatch):
    """The cache's execution device is a GPU, the VAE's own compute device the CPU."""
    monkeypatch.setattr(
        "torch.cuda.get_device_properties", lambda device: MagicMock(total_memory=TOTAL, is_integrated=False)
    )
    cache = caches("cuda:0")
    vae = LoadedModelWithoutConfig(add_record(cache, "vae", device="cpu"), cache)

    assert _tiled_up_front(vae, 10**15, VAE_PRETILE_VRAM_FRACTION) is False


def test_1024px_stays_untiled_on_an_8gb_card_and_1536px_tiles_on_16gb(vae_on, monkeypatch):
    """The share is chosen so common sizes keep the exact single-pass decode: a Qwen-Image VAE decode at 1024px
    (~5.7 GiB) on an 8 GiB card stays untiled; a FLUX VAE decode at 1536px on ROCm (~15.8 GiB) tiles on 16 GiB."""
    vae = vae_on("cuda")
    monkeypatch.setattr(
        "torch.cuda.get_device_properties", lambda device: MagicMock(total_memory=8 * GIB, is_integrated=False)
    )
    assert not _tiled_up_front(vae, 1024 * 1024 * 2 * 2900, VAE_PRETILE_VRAM_FRACTION)
    monkeypatch.setattr(
        "torch.cuda.get_device_properties", lambda device: MagicMock(total_memory=TOTAL, is_integrated=False)
    )
    assert _tiled_up_front(vae, 1536 * 1536 * 2 * 3600, VAE_PRETILE_VRAM_FRACTION)


def test_an_integrated_cuda_decode_uses_current_host_headroom(vae_on, monkeypatch: pytest.MonkeyPatch) -> None:
    headroom = 8 * GIB
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: MagicMock(is_integrated=True))
    monkeypatch.setattr(memory_manager.MemoryManager, "integrated_cuda_free", staticmethod(lambda _: headroom))
    vae = vae_on("cuda:1")

    assert _tiled_up_front(vae, math.floor(0.9 * headroom)) is False
    assert _tiled_up_front(vae, math.ceil(0.9 * headroom) + 1) is True


def test_a_full_decode_is_limited_by_the_xpu_total_even_on_a_shared_pool(
    vae_on, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("invokeai.backend.util.devices.xpu_device_is_integrated", lambda _: True)
    monkeypatch.setattr(torch.xpu, "get_device_properties", lambda _: MagicMock(total_memory=TOTAL))
    assert _tiled_up_front(vae_on("xpu:1"), TOTAL)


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

    assert _tiled_up_front(vae_on("cuda:0"), estimate) is True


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

    assert _tiled_up_front(vae_on("cuda:0"), estimate) is False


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
    assert _tiled_up_front(vae_on("cuda:0"), estimate) is True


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

    assert _tiled_up_front(vae_on("cuda:0"), QWEN_1024_DECODE) is True


def test_usage_beyond_the_card_leaves_the_budget_in_charge(vae_on, windows_rocm):
    """An over-committed process reports more usage than the card has; that says nothing about residency, and
    clamping it to the card size switched the correction off exactly while Windows was paging."""
    windows_rocm(budget=7.6, usage=None, paged=4.3)

    assert _tiled_up_front(vae_on("cuda:0"), QWEN_1024_DECODE) is True


def test_residency_unknown_leaves_the_budget_in_charge(vae_on, windows_rocm):
    """Without a paged-bytes reading the resident part is unknown, so a budget below our usage is taken as it is."""
    windows_rocm(budget=7.6, usage=12.0, paged=None)

    assert _tiled_up_front(vae_on("cuda:0"), 7 * GIB) is True


def test_the_card_total_stands_when_windows_does_not_answer(vae_on, monkeypatch):
    """Off Windows ROCm, and whenever the driver cannot answer, the rule is the card's own size."""
    monkeypatch.setattr(
        "torch.cuda.get_device_properties", lambda device: MagicMock(total_memory=TOTAL, is_integrated=False)
    )
    monkeypatch.setattr("invokeai.backend.util.wddm.local_video_memory", lambda device: None)
    vae = vae_on("cuda:0")

    assert _tiled_up_front(vae, 7 * GIB) is False
    assert _tiled_up_front(vae, 15 * GIB) is True


FLUX2_2048_DECODE = int(17.4 * GIB)


def test_a_decode_that_fits_beside_another_program_stays_untiled_and_tiles_when_it_does_not(
    windows_nvidia_card, vae_on
):
    """FLUX.2 Klein at 2048px (17.4 GiB decode) on a 24 GiB RTX 4090: alone, NVML reads 22.2 GiB free and it stays
    untiled; next to a program holding 7 GiB, NVML reads
    14.85 GiB and the decode would page."""
    vae = vae_on("cuda:0")

    windows_nvidia_card["free"] = int(22.2 * GIB)
    assert _tiled_up_front(vae, FLUX2_2048_DECODE) is False

    windows_nvidia_card["free"] = int(14.85 * GIB)
    assert _tiled_up_front(vae, FLUX2_2048_DECODE) is True


@pytest.mark.parametrize(
    ("allocated", "inactive", "transformer", "expected_room_gib"),
    [
        # The cache offloads an unlocked transformer, and the allocator returns the 3 GiB it does not use.
        (6, 0, {}, 19),
        (6, 0, {"locked": True}, 13),
        # Free space inside partly used segments cannot serve a decode, and stays with the live tensors around it,
        (3, 6, None, 10),
        (6, 2, {"locked": True}, 11),
        # whoever they belong to: the cache cannot tell whether an idle transformer's splits leave with it.
        (8, 1, {}, 16),
    ],
    ids=[
        "unlocked-transformer",
        "locked-transformer",
        "splits-between-live-tensors",
        "splits-in-a-locked-transformer",
        "splits-beside-an-unlocked-transformer",
    ],
)
def test_only_what_the_cache_can_give_back_counts_as_room(
    windows_nvidia_card, caches, allocated, inactive, transformer, expected_room_gib
):
    """Beside a 3 GiB program 10 GiB are free, and the allocator holds 9 GiB in every case. What of it makes room for a
    decode depends on who uses it."""
    cache = caches("cuda:0")
    vae = LoadedModelWithoutConfig(add_record(cache, "vae"), cache)
    windows_nvidia_card.update(free=10 * GIB, reserved=9 * GIB, allocated=allocated * GIB, inactive=inactive * GIB)
    if transformer is not None:
        add_record(cache, "transformer", size=6 * GIB, resident=6 * GIB, **transformer)

    assert _room(vae) == expected_room_gib * GIB
    assert _tiled_up_front(vae, FLUX2_2048_DECODE) is (expected_room_gib * GIB < FLUX2_2048_DECODE)


def test_the_weights_of_a_model_on_the_cpu_are_no_room(windows_nvidia_card, caches):
    """A text encoder set to the CPU sits in the cache of the GPU and runs there. None of it is on the card, so none of
    it can leave."""
    windows_nvidia_card["free"] = 10 * GIB
    cache = caches("cuda:0")
    vae = LoadedModelWithoutConfig(add_record(cache, "vae"), cache)
    cache.put("text_encoder", torch.nn.Linear(64, 64), execution_device=torch.device("cpu"))
    text_encoder = cache.get("text_encoder")

    cache.lock(text_encoder, None)
    cache.unlock(text_encoder)

    assert _room(vae) == 10 * GIB


def _round_three_layout(
    card: dict,
    caches,
    monkeypatch,
    locked: int,
    idle: int,
    fragmenting: int = 0,
    *,
    vae_bytes: int = 160 * 2**20,
    vae_resident: int | None = None,
    max_cache_vram_gb: float | None = None,
):
    """Qwen-Image-2.1's VAE of `vae_bytes` (all of it required in place), `vae_resident` of them on the card (default:
    all), beside a locked model of `locked` GiB and `idle` GiB of weights that can leave (`fragmenting` bytes of them
    in segments that live tensors share), locked as a session thread on Windows locks it. Returns the cache, its record
    and its handle."""
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device=None: (card["free"], 24 * GIB))
    monkeypatch.setattr(memory_manager, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(TorchDevice, "runs_session_on", classmethod(lambda cls, device: True))
    cache = caches("cuda:0", max_vram_cache_size_gb=max_cache_vram_gb)
    resident = vae_bytes if vae_resident is None else vae_resident
    record = add_record(cache, "vae", size=vae_bytes, resident=resident, required=vae_bytes)
    add_record(cache, "locked", size=locked * GIB, resident=locked * GIB, locked=True)
    if idle:
        _offloadable(cache, card, monkeypatch, "idle", idle * GIB, fragmenting)
    monkeypatch.setattr(cache.memory_manager, "_move_model_to_vram", lambda *args, **kwargs: (0, False))
    return cache, record, LoadedModelWithoutConfig(record, cache)


def _lock_as_a_node_does(vae: LoadedModelWithoutConfig, working_mem_bytes: int, monkeypatch) -> None:
    """Enter and leave `model_on_device`, the path a decode node locks its VAE by. The VAE here has no tensors, so the
    repair of the required ones on the card, which needs one, is skipped."""
    monkeypatch.setattr(LoadedModelWithoutConfig, "repair_required_tensors_on_device", lambda self: 0)
    with vae.model_on_device(working_mem_bytes=working_mem_bytes):
        pass


def _offloadable(cache, card: dict, monkeypatch, key: str, size: int, fragmenting: int = 0) -> None:
    """An unlocked record of `size` bytes, all of them on the card: offloaded, they are unused memory the allocator can
    return, except `fragmenting` bytes of them, which leave gaps between live tensors that share their segments
    (`card["inactive"]`). The offload moves nothing else; required weights stay where they are."""
    on_device = {key: size}
    add_record(cache, key, size=size, resident=size).cached_model.cur_vram_bytes = lambda: on_device[key]

    def move_to_ram(entry, bytes_to_free, keep_required_weights_in_vram=None):
        freed = on_device.get(entry.key, 0)
        on_device[entry.key] = 0
        card["allocated"] -= freed
        card["inactive"] += min(freed, fragmenting)
        return freed

    monkeypatch.setattr(cache.memory_manager, "_move_model_to_ram", move_to_ram)


@pytest.mark.parametrize("conf", ["backend:native", "backend:cudaMallocAsync", "expandable_segments:True"])
@pytest.mark.parametrize(
    ("between", "locked", "idle", "fragmenting", "expected_room", "tile", "tile_after_lock"),
    [
        # A trim returns 1 of the 10 GiB the allocator does not use.
        (9, 12, 0, 0, 2 + 1, 512, 512),
        # It returns all of them.
        (0, 12, 0, 0, 2 + 10, None, None),
        # 4 GiB of idle weights leave, but the 9 GiB between live tensors stay: a locked model's tensors hold them.
        (9, 8, 4, 0, 2 + 1 + 4, 768, 768),
        # 3 GiB of idle weights leave, in segments of their own: the driver gets all of them.
        (9, 9, 3, 0, 2 + 1 + 3, 768, 768),
        # The same, with 0.75 GiB of them in segments that live tensors share: those leave gaps, and the driver has
        # 5.25 GiB free, less than the 768px tiles reserve.
        (9, 9, 3, 0.75, 2 + 1 + 3, 768, 512),
    ],
    ids=[
        "fragmented-around-a-locked-model",
        "all-in-free-blocks",
        "fragmented-around-the-model-that-stays",
        "weights-that-leave-whole-segments",
        "weights-that-leave-gaps",
    ],
)
def test_unused_memory_is_room_as_far_as_a_trim_returns_it(
    windows_nvidia_card,
    allocator,
    caches,
    monkeypatch,
    conf,
    between,
    locked,
    idle,
    fragmenting,
    expected_room,
    tile,
    tile_after_lock,
):
    """The allocator holds 22 GiB of a 24 GiB card, 12 of them in use. A cudaMallocAsync pool reports 10 GiB unused
    whether they are free blocks or gaps between live tensors, which no decode can use. A 1024x1024 bf16 decode of
    Qwen-Image-2.1's VAE, whose weights are on the card already, runs in the tiles the room allows, and the cache's lock
    for it gets the driver that much free; where the weights it offloaded leave gaps, the room the tiles were chosen by
    was too much, and the check after the lock picks smaller tiles."""
    trims = allocator(conf)
    windows_nvidia_card.update(free=2 * GIB, reserved=22 * GIB, allocated=12 * GIB, inactive=between * GIB)
    cache, record, vae = _round_three_layout(
        windows_nvidia_card, caches, monkeypatch, locked, idle, int(fragmenting * GIB)
    )

    assert _room(vae) == expected_room * GIB
    assert trims == ([] if conf == "backend:native" else [(10 - between) * GIB])
    chosen = qwen_image_2_1_vae.choose_tile_size("decode", 1024, 1024, 2, vae, tiled=False, tile_size=0, auto_tile=True)
    assert chosen == tile
    needed = qwen_image_2_1_vae.estimate_working_memory("decode", 1024, 1024, chosen, 2, vae.compute_device)
    # The smallest tile is the fallback where none fits: it has to fit here for the lock to show anything.
    assert needed.reservation_bytes <= expected_room * GIB

    _lock_as_a_node_does(vae, needed.reservation_bytes, monkeypatch)

    after_lock = qwen_image_2_1_vae.tile_size_for_the_room_left(
        "decode", 1024, 1024, 2, vae, chosen, tiled=False, tile_size=0, auto_tile=True
    )
    assert after_lock == tile_after_lock
    runs = qwen_image_2_1_vae.estimate_working_memory("decode", 1024, 1024, after_lock, 2, vae.compute_device)
    assert runs.reservation_bytes <= windows_nvidia_card["free"]


ASYNC_POOL = "backend:cudaMallocAsync"
EXPANDABLE = "expandable_segments:True"


@pytest.mark.parametrize(
    ("conf", "locked", "freed", "idle", "tile", "expected_trims"),
    [
        (ASYNC_POOL, 8, 0, 4, 768, [1, 4]),
        (ASYNC_POOL, 5, 3, 4, 768, [1, 3]),
        (ASYNC_POOL, 12, 0, 0, 512, [1]),
        (EXPANDABLE, 12, 0, 0, 512, [1]),
        (ASYNC_POOL, 9, 3, 0, 512, [1, 3]),
        (EXPANDABLE, 9, 3, 0, 512, [1, 3]),
    ],
    ids=[
        "nothing-freed-since-the-check",
        "a-node-freed-3-gib-since-the-check",
        "nothing-to-offload-or-free",
        "nothing-to-offload-or-free-expandable",
        "a-node-freed-3-gib-and-nothing-to-offload",
        "a-node-freed-3-gib-and-nothing-to-offload-expandable",
    ],
)
def test_the_lock_trims_past_a_busy_gpu_again_only_for_what_was_freed_since_the_check(
    windows_nvidia_card, allocator, caches, monkeypatch, conf, locked, freed, idle, tile, expected_trims
):
    """The layout above next to a GPU that runs another session, with 9 of the 10 unused GiB between live tensors. The
    tiling check trims past that GPU and gets 1 GiB back. Another trim would not return the 9 GiB that one left, so the
    lock (its reserve release, and under cudaMallocAsync its offload of idle weights) trims past the GPU for what is
    freed after the check only: the weights it offloads, or the 3 GiB of tensors a node let go of, which spare those.
    With neither, the check's trim was the one trim, and the lock does not stall the GPU for the same gaps again. The
    cases with idle weights are cudaMallocAsync only: expandable segments have no trim before the offload, and the idle
    weights leave with 3 GiB freed as well."""
    trims = allocator(conf)
    windows_nvidia_card.update(free=2 * GIB, reserved=22 * GIB, allocated=12 * GIB, inactive=9 * GIB)
    monkeypatch.setattr(TorchDevice, "_another_generation_device_busy", classmethod(lambda cls: True))
    cache, record, vae = _round_three_layout(windows_nvidia_card, caches, monkeypatch, locked=locked, idle=idle)

    chosen = qwen_image_2_1_vae.choose_tile_size("decode", 1024, 1024, 2, vae, tiled=False, tile_size=0, auto_tile=True)
    assert (chosen, trims) == (tile, [1 * GIB])
    windows_nvidia_card["allocated"] -= freed * GIB
    needed = qwen_image_2_1_vae.estimate_working_memory("decode", 1024, 1024, chosen, 2, vae.compute_device)
    _lock_as_a_node_does(vae, needed.reservation_bytes, monkeypatch)

    assert trims == [trim * GIB for trim in expected_trims]
    assert windows_nvidia_card["free"] >= needed.reservation_bytes


@pytest.mark.parametrize("conf", ["backend:cudaMallocAsync", "expandable_segments:True"])
@pytest.mark.parametrize(
    ("other_gpu_busy", "in_a_session", "pass_gib", "between", "expected_room", "trims"),
    [
        (False, True, 2, 0, 2, 0),
        (False, True, 13, 0, 12, 1),
        (True, True, 8, 0, 12, 1),
        (True, True, 8, 9, 3, 1),
        (True, True, 13, 0, 2, 0),
        (True, False, 8, 0, 2, 0),
    ],
    ids=[
        "the-pass-fits-without-a-trim",
        "the-tiles-get-what-a-trim-returns",
        "past-a-busy-gpu-for-a-pass-that-may-fit",
        "past-a-busy-gpu-for-a-pass-that-then-does-not-fit",
        "not-past-a-busy-gpu-for-a-pass-that-cannot-fit",
        "not-past-a-busy-gpu-from-outside-a-session",
    ],
)
def test_the_allocator_is_trimmed_where_the_answer_depends_on_it(
    windows_nvidia_card,
    allocator,
    vae_on,
    monkeypatch,
    conf,
    other_gpu_busy,
    in_a_session,
    pass_gib,
    between,
    expected_room,
    trims,
):
    """2 GiB are free, and the allocator holds 10 unused ones next to 12 that stay. A trim stalls a GPU that runs another
    session, so it runs past one only for a pass that all of the unused memory would make fit."""
    ran = allocator(conf)
    windows_nvidia_card.update(free=2 * GIB, reserved=22 * GIB, allocated=12 * GIB, inactive=between * GIB)
    monkeypatch.setattr(TorchDevice, "_another_generation_device_busy", classmethod(lambda cls: other_gpu_busy))
    monkeypatch.setattr(TorchDevice, "runs_session_on", classmethod(lambda cls, device: in_a_session))

    assert vae_on("cuda:0").untiled_pass_limit_bytes(pass_gib * GIB, 0.9) == expected_room * GIB
    assert len(ran) == trims


@pytest.mark.parametrize(
    ("reserved", "busy_answers", "in_a_session", "expected_room", "trims", "nvml_reads"),
    [
        (12, (False,), True, 7, [], 1),
        (13, (True,), True, 7, [], 1),
        (14, (True,), False, 7, [], 1),
        (13, (False,), True, 12, [1], 2),
        (13, (False, True), True, 7, [], 1),
    ],
    ids=[
        "nothing-to-trim",
        "a-trim-past-a-busy-gpu-that-would-not-help",
        "no-trim-from-outside-a-session",
        "a-trim-ran",
        "a-trim-a-peer-defers-right-before-it-runs",
    ],
)
def test_the_driver_is_asked_again_only_after_a_trim_ran(
    windows_nvidia_card,
    allocator,
    vae_on,
    monkeypatch,
    reserved,
    busy_answers,
    in_a_session,
    expected_room,
    trims,
    nvml_reads,
):
    """NVML reads 7 GiB free, and 12 GiB when asked again, more than any trim here returns. The allocator holds
    12 GiB in use. Without a trim the first reading decides the pass: with nothing unused, with too little unused for a
    trim past a busy GPU to make the pass fit, and from outside a session, which does not trim past one. A trim that a
    peer which turned busy after the first check defers right before it runs (`TorchDevice.empty_cache`) is no trim
    either: nothing was released, so the pass is decided by the first reading."""
    ran = allocator("backend:cudaMallocAsync")
    devices_module.install_peer_aware_empty_cache()
    windows_nvidia_card.update(free=7 * GIB, reserved=reserved * GIB, allocated=12 * GIB)
    readings = iter([7 * GIB, 12 * GIB])
    asked: list[object] = []

    def free_memory(device):
        asked.append(device)
        return next(readings, None)

    answers = iter(busy_answers)
    last = busy_answers[-1]
    monkeypatch.setattr(devices_module.nvml, "free_memory", free_memory)
    monkeypatch.setattr(TorchDevice, "_another_generation_device_busy", classmethod(lambda cls: next(answers, last)))
    monkeypatch.setattr(TorchDevice, "runs_session_on", classmethod(lambda cls, device: in_a_session))

    # A 1024x1024 bf16 decode of Qwen-Image-2.1's VAE.
    assert vae_on("cuda:0").untiled_pass_limit_bytes(int(8.38 * GIB), 0.9) == expected_room * GIB
    assert ran == [trim * GIB for trim in trims]
    assert len(asked) == nvml_reads


@pytest.mark.parametrize("other_gpu_busy", [False, True], ids=["alone", "past-a-busy-gpu"])
def test_no_trim_runs_for_less_unused_memory_than_the_lock_trims_for(
    windows_nvidia_card, allocator, vae_on, monkeypatch, other_gpu_busy
):
    """7 GiB are free, and the allocator holds 128 MiB unused. They would make a pass of 64 MiB more fit, but a trim is
    not worth so little: the lock does not trim for less than `_MIN_RELEASABLE_FOR_RESERVE` either."""
    ran = allocator("backend:cudaMallocAsync")
    windows_nvidia_card.update(free=7 * GIB, reserved=12 * GIB + 128 * 2**20, allocated=12 * GIB)
    monkeypatch.setattr(TorchDevice, "_another_generation_device_busy", classmethod(lambda cls: other_gpu_busy))
    monkeypatch.setattr(TorchDevice, "runs_session_on", classmethod(lambda cls, device: True))

    assert vae_on("cuda:0").untiled_pass_limit_bytes(7 * GIB + 64 * 2**20, 0.9) == 7 * GIB
    assert ran == []


def test_without_a_reading_after_the_trim_the_one_before_it_stands(windows_nvidia_card, allocator, vae_on, monkeypatch):
    allocator("backend:cudaMallocAsync")
    windows_nvidia_card.update(free=2 * GIB, reserved=22 * GIB, allocated=12 * GIB)
    readings = iter([2 * GIB])
    monkeypatch.setattr(devices_module.nvml, "free_memory", lambda device: next(readings, None))

    assert _room(vae_on("cuda:0")) == 2 * GIB


def test_the_models_own_streamed_weights_are_room(windows_nvidia_card, vae_on):
    """The allocator holds 10 GiB: 6 of tensors, 2 unused and 2 of splits. Half the tensors are the streamed weights of
    the model the pass belongs to: they leave for it, the splits beside them do not count."""
    windows_nvidia_card.update(free=4 * GIB, reserved=10 * GIB, allocated=6 * GIB, inactive=2 * GIB)
    vae = vae_on("cuda:0", size=3 * GIB, resident=3 * GIB)

    assert _room(vae) == (4 + 2 + 3) * GIB


def test_the_allocator_is_asked_about_the_device_of_the_cache(windows_nvidia_card, caches, monkeypatch):
    """The process-current device is card 0, which is empty. Card 1 has 4 GiB free; its allocator holds 12: 8 of
    tensors, 6 of them an idle transformer's, 2 unused and 2 of splits, which do not count."""
    figures = {0: (0, 0, 0), 1: (12 * GIB, 8 * GIB, 2 * GIB)}

    def held(device: torch.device | None) -> tuple[int, int, int]:
        return figures[0 if device is None else device.index]

    windows_nvidia_card["free"] = 4 * GIB
    monkeypatch.setattr("torch.cuda.memory_reserved", lambda device=None: held(device)[0])
    monkeypatch.setattr("torch.cuda.memory_allocated", lambda device=None: held(device)[1])
    monkeypatch.setattr(
        "torch.cuda.memory_stats", lambda device=None: {"inactive_split_bytes.all.current": held(device)[2]}
    )
    cache = caches("cuda:1")
    vae = LoadedModelWithoutConfig(add_record(cache, "vae"), cache)
    add_record(cache, "transformer", size=6 * GIB, resident=6 * GIB)

    assert _room(vae) == (4 + 2 + 6) * GIB


@pytest.mark.parametrize(
    ("partial", "required", "resident", "expected_room", "tiled"),
    [
        # FLUX's VAE: the cache streams all of it, so its weights make room for the pass.
        (True, 0.0, 1.26, 16.76, False),
        # Qwen-Image-2.1's: 1.1 GiB sit in 3D convolutions, which have to be in place.
        (True, 1.1, 1.26, 15.66, True),
        (True, 1.1, 0.0, 14.4, True),
        # Without partial loading all of it has to be.
        (False, 0.0, 1.26, 15.5, True),
        (False, 0.0, 0.0, 14.24, True),
    ],
    ids=["streams", "must-keep-most", "must-load-most", "whole", "whole-and-not-resident"],
)
def test_the_weights_a_pass_needs_in_place_are_no_room_for_it(
    windows_nvidia_card, vae_on, partial, required, resident, expected_room, tiled
):
    """15.5 GiB are free next to a VAE of 1.26 GiB, for an untiled decode of 16.23 GiB. Resident weights the pass needs
    are no room, and those still missing take some."""
    windows_nvidia_card["free"] = int(15.5 * GIB)
    vae = vae_on(
        "cuda:0",
        size=int(1.26 * GIB),
        resident=int(resident * GIB),
        required=int(required * GIB),
        partial=partial,
    )

    assert _room(vae) == pytest.approx(expected_room * GIB, abs=4)
    assert _tiled_up_front(vae, int(16.23 * GIB)) is tiled


def test_the_fraction_still_binds_when_there_is_more_room_than_the_fraction_allows(windows_nvidia_card, vae_on):
    """23 GiB of room, but 0.9 x the 24 GiB card is 21.6: a 21.7 GiB decode tiles as it did before."""
    windows_nvidia_card["free"] = 23 * GIB
    vae = vae_on("cuda:0")

    assert _tiled_up_front(vae, int(21.7 * GIB)) is True
    assert _tiled_up_front(vae, int(21.5 * GIB)) is False


def test_unknown_nvml_keeps_the_rule_of_the_cards_size(windows_nvidia_card, vae_on):
    windows_nvidia_card["free"] = None

    assert _tiled_up_front(vae_on("cuda:0"), FLUX2_2048_DECODE) is False


def test_reserve_vram_is_kept_out_of_an_untiled_decode(windows_nvidia_card, vae_on):
    """With 22.2 GiB of room, a 17.4 GiB decode leaves 4.8 GiB: a 6 GiB reserve is not met, so it tiles."""
    windows_nvidia_card["free"] = int(22.2 * GIB)

    assert _tiled_up_front(vae_on("cuda:0", reserve_vram_gb=4), FLUX2_2048_DECODE) is False
    assert _tiled_up_front(vae_on("cuda:0", reserve_vram_gb=6), FLUX2_2048_DECODE) is True


@pytest.fixture
def linux_card(monkeypatch):
    """A 24 GiB NVIDIA card under Linux with nothing else on it."""
    monkeypatch.setattr(devices_module, "sys", SimpleNamespace(platform="linux", maxsize=sys.maxsize))
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(
        "torch.cuda.get_device_properties", lambda device: MagicMock(total_memory=24 * GIB, is_integrated=False)
    )
    monkeypatch.setattr("invokeai.backend.util.wddm.local_video_memory", lambda device: None)


def test_the_reserve_is_the_one_of_the_cache_not_the_global_configuration(linux_card, vae_on, monkeypatch):
    """An embedder gives the model cache its own `reserve_vram_gb`. Here the cache keeps 8 GiB of a 24 GiB card under
    Linux free whatever the global configuration says, so a 17.4 GiB decode tiles with the global reserve at 0; and a
    global reserve of 8 does not tile it where the cache keeps nothing."""
    monkeypatch.setattr(get_config(), "reserve_vram_gb", 0)
    assert _tiled_up_front(vae_on("cuda:0", reserve_vram_gb=8), FLUX2_2048_DECODE) is True

    monkeypatch.setattr(get_config(), "reserve_vram_gb", 8)
    assert _tiled_up_front(vae_on("cuda:0", reserve_vram_gb=0), FLUX2_2048_DECODE) is False


def test_a_small_reserve_leaves_the_decision_alone_where_the_fraction_binds(linux_card, vae_on):
    """24 GiB card, nothing else on it, 2 GiB reserved: 22 GiB remain, more than the 21.6 GiB the fraction allows, so a
    21.5 GiB decode stays untiled. Subtracting the reserve from the fraction's figure would tile it."""
    assert _tiled_up_front(vae_on("cuda:0", reserve_vram_gb=2), int(21.5 * GIB)) is False


def test_the_room_is_read_for_the_device_the_decode_runs_on(windows_nvidia_card, vae_on, monkeypatch):
    """Two cards: device 0 has 5 GiB free and holds 1 GiB, device 1 has 22 GiB free. Each decode is judged on its own."""
    free = {0: 5 * GIB, 1: 22 * GIB}
    held = {0: 1 * GIB, 1: 0}
    monkeypatch.setattr(devices_module.nvml, "free_memory", lambda device: free[device.index])
    monkeypatch.setattr("torch.cuda.memory_reserved", lambda device=None: held[device.index])

    assert _tiled_up_front(vae_on("cuda:1"), FLUX2_2048_DECODE) is False
    assert _tiled_up_front(vae_on("cuda:0"), FLUX2_2048_DECODE) is True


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
    assert _tiled_up_front(vae, decode) is False

    windows_nvidia_card["free"] = int(9.5 * GIB)
    assert _tiled_up_front(vae, decode) is True


# What a 1024x1024 decode reserves in GiB by the requested tile (None: one pass, 0: the default, 512px). A 1024px tile
# covers the frame, so it is the pass.
SQUARE = {None: 8.0, 0: 2.0, 256: 1.0, 768: 5.0, 1024: 8.0}
# A 528x784 frame's 512px tiles cost more to assemble than they save.
SMALL = {None: 3.5, 0: 4.04, 1024: 3.5}
# One pass fits the 24 GiB card, but not the 90% of it that a decode may take.
LARGE = {None: 22.0, 0: 5.0}


@pytest.mark.parametrize(
    ("frame", "requested", "auto", "field", "limit_gib", "expected", "retried"),
    [
        (SQUARE, False, True, 0, 8, None, True),
        (SQUARE, False, False, 0, 1, None, True),
        (SQUARE, False, True, 0, 7, 0, False),
        (SQUARE, False, True, 768, 7, 768, True),
        (SQUARE, False, True, 256, 7, 256, False),
        (SQUARE, False, True, 768, 4, 0, False),
        (SQUARE, False, True, 1024, 7, 0, False),
        (SQUARE, False, True, 768, 1, 0, False),
        (SQUARE, False, True, 768, 0, 0, False),
        (SMALL, False, True, 0, 3, None, True),
        (SMALL, False, True, 1024, 3, None, True),
        (LARGE, False, True, 0, 24, 0, False),
        (SQUARE, True, False, 768, 1, 768, False),
        (SQUARE, True, False, 1024, 1, None, True),
        (SQUARE, True, True, 1024, 7, 0, False),
        (SQUARE, True, True, 1024, 8, None, True),
    ],
    ids=[
        "the-pass-fits",
        "automatic-tiling-off",
        "the-pass-does-not-fit",
        "a-saved-field-whose-tiles-fit",
        "a-saved-field-below-the-default",
        "a-saved-field-whose-tiles-do-not-fit",
        "a-saved-field-that-covers-the-frame",
        "nothing-fits",
        "other-programs-fill-the-card",
        "tiles-cost-more",
        "tiles-cost-more-and-the-field-covers-the-frame",
        "the-pass-takes-more-than-its-share-of-the-card",
        "requested",
        "requested-tiles-that-cover-the-frame",
        "requested-tiles-that-cover-a-frame-too-large-for-one-pass",
        "requested-tiles-that-cover-a-frame-that-fits",
    ],
)
def test_the_tile_size_a_decode_gets(
    windows_nvidia_card, vae_on, frame, requested, auto, field, limit_gib, expected, retried
):
    """None is one pass, and the estimate is the one of what runs. One pass that runs out of memory is retried in default
    tiles, automatic tiles only where default ones need less, requested ones never."""

    def estimate(tile: int | None) -> WorkingMemoryEstimate:
        reserved = WorkingMemoryTerm("pass", frame[tile] * GIB, True)
        features = {"tile": None if frame[tile] == frame[None] else tile or 512}
        return WorkingMemoryEstimate("test", 1, features, (reserved,), "test")

    windows_nvidia_card["free"] = limit_gib * GIB
    plan = plan_vae_decode_tiling(
        vae_on("cuda:0"), estimate, tile_size=field, tiling_requested=requested, auto_tiled_decode=auto
    )

    assert plan.tile_size == expected
    assert plan.estimate == estimate(expected)
    assert plan.retry_in_default_tiles is retried


@pytest.mark.parametrize(
    ("frame", "room_decided", "free_gib", "field", "switches_to", "retried"),
    [
        (SQUARE, False, 7, 0, None, False),
        (SQUARE, True, 9, 0, None, False),
        (SQUARE, True, 7, 0, 0, False),
        (SQUARE, True, 7, 768, 768, True),
        (SQUARE, True, 4, 768, 0, False),
        (SMALL, True, 3, 0, None, False),
        (SQUARE, True, None, 0, None, False),
    ],
    ids=[
        "the-room-did-not-decide",
        "the-pass-fits-what-the-lock-left",
        "the-pass-does-not-fit-what-the-lock-left",
        "the-saved-field-whose-tiles-fit-what-the-lock-left",
        "the-saved-field-whose-tiles-do-not-fit-what-the-lock-left",
        "default-tiles-need-no-less",
        "no-reading-after-the-lock",
    ],
)
def test_a_pass_the_lock_left_less_room_for_than_it_needs_runs_in_the_tiles_the_plan_picks_at_that_limit(
    windows_nvidia_card, vae_on, frame, room_decided, free_gib, field, switches_to, retried
):
    """A decode planned as one pass on the room before the lock keeps its plan unless the room decided it, the lock
    left less than the pass needs, and tiles need less than the pass: the saved field's where they fit the limit, else
    the default size's."""

    def estimate(tile: int | None) -> WorkingMemoryEstimate:
        reserved = WorkingMemoryTerm("pass", frame[tile] * GIB, True)
        return WorkingMemoryEstimate("test", 1, {"tile": tile}, (reserved,), "test")

    plan = VaeDecodeTiling(None, estimate(None), retry_in_default_tiles=True, room_decided=room_decided)
    windows_nvidia_card["free"] = None if free_gib is None else free_gib * GIB

    after = plan.for_the_room_left(vae_on("cuda:0"), estimate, field)

    assert after == (
        plan if switches_to is None else VaeDecodeTiling(switches_to, estimate(switches_to), retried, True)
    )


def test_the_tiles_fit_the_limit_the_pass_was_refused_by(windows_nvidia_card, vae_on, monkeypatch):
    """NVML answers once, with 4 GiB, and then fails. Judged without it, by the card's size, the saved 768px tiles and
    their 5 GiB would do."""
    readings = iter([4 * GIB])
    monkeypatch.setattr(devices_module.nvml, "free_memory", lambda device: next(readings, None))

    def estimate(tile: int | None) -> WorkingMemoryEstimate:
        reserved = WorkingMemoryTerm("pass", SQUARE[tile] * GIB, True)
        return WorkingMemoryEstimate("test", 1, {"tile": tile}, (reserved,), "test")

    plan = plan_vae_decode_tiling(
        vae_on("cuda:0"), estimate, tile_size=768, tiling_requested=False, auto_tiled_decode=True
    )

    assert (plan.tile_size, plan.estimate) == (0, estimate(0))


def test_another_records_lock_between_the_check_and_the_lock_does_not_take_the_baseline(
    windows_nvidia_card, allocator, caches, monkeypatch
):
    """The first case above, with the lock of another record (an image-index encoder on the same cache, on another
    thread) between the VAE's tiling check and its own lock. The check's baseline belongs to the VAE's request: its lock
    still trims past the busy GPU only for what the offload frees, as without the other lock."""
    trims = allocator(ASYNC_POOL)
    windows_nvidia_card.update(free=2 * GIB, reserved=22 * GIB, allocated=12 * GIB, inactive=9 * GIB)
    monkeypatch.setattr(TorchDevice, "_another_generation_device_busy", classmethod(lambda cls: True))
    cache, record, vae = _round_three_layout(windows_nvidia_card, caches, monkeypatch, locked=8, idle=4)
    encoder = LoadedModelWithoutConfig(add_record(cache, "encoder", size=64 * 2**20), cache)

    chosen = qwen_image_2_1_vae.choose_tile_size("decode", 1024, 1024, 2, vae, tiled=False, tile_size=0, auto_tile=True)
    assert (chosen, trims) == (768, [1 * GIB])
    _lock_as_a_node_does(encoder, 0, monkeypatch)
    needed = qwen_image_2_1_vae.estimate_working_memory("decode", 1024, 1024, chosen, 2, vae.compute_device)
    _lock_as_a_node_does(vae, needed.reservation_bytes, monkeypatch)

    assert trims == [1 * GIB, 4 * GIB]


def test_a_check_whose_node_never_locks_leaves_no_baseline_for_a_later_lock(
    windows_nvidia_card, allocator, caches, monkeypatch
):
    """Next to a busy GPU, the tiling check trims and leaves 9 GiB of gaps, then its node fails before it locks. The
    next decode of that VAE (a new handle of the same record) finds the pool in another state: the gaps are reused, and
    0.5 GiB were freed in chunks of their own. Its lock trims for them, which it would not if the gaps of the dead
    request were kept on the cache or the record and counted as its own."""
    trims = allocator(ASYNC_POOL)
    windows_nvidia_card.update(free=2 * GIB, reserved=22 * GIB, allocated=12 * GIB, inactive=9 * GIB)
    monkeypatch.setattr(TorchDevice, "_another_generation_device_busy", classmethod(lambda cls: True))
    cache, record, vae = _round_three_layout(windows_nvidia_card, caches, monkeypatch, locked=12, idle=0)
    qwen_image_2_1_vae.choose_tile_size("decode", 1024, 1024, 2, vae, tiled=False, tile_size=0, auto_tile=True)
    assert trims == [1 * GIB]
    windows_nvidia_card.update(allocated=20 * GIB, inactive=GIB // 2)

    _lock_as_a_node_does(LoadedModelWithoutConfig(record, cache), int(2.8 * GIB), monkeypatch)

    assert trims == [1 * GIB, GIB // 2]


def _after_the_check(
    card: dict,
    caches,
    monkeypatch,
    *,
    busy: bool,
    state: tuple[float, float, float],
    offloaded: float,
    freed: float,
    loaded: float,
    into_gaps: bool,
    opened: bool,
    cap: float | None,
    pass_gib: float = 8,
):
    """A session thread beside a GPU that is `busy` or not, on the first layout above in `state` (GiB reserved,
    allocated and in splits). The VAE's tiling check trims (its baseline is what the pool then holds unused), then
    `freed` GiB of tensors in segments of their own are let go of, and `opened` lets the tensors between the gaps go as
    well. The lock offloads `offloaded` GiB of idle weights, whose trim a busy GPU defers, and loads `loaded` GiB of the
    VAE's required weights, into the gaps or (not `into_gaps`) into the pool's free blocks, and what neither holds grows
    the pool. A VAE over `VRAM_MOVE_PASS_BYTES` moves in passes. `cap` is `max_cache_vram_gb`, and the check is for a
    pass of `pass_gib`. Returns the VAE's handle and the bytes each pass moved."""
    reserved, allocated, inactive = (int(gib * GIB) for gib in state)
    card.update(free=2 * GIB, reserved=reserved, allocated=allocated, inactive=inactive)
    monkeypatch.setattr(TorchDevice, "_another_generation_device_busy", classmethod(lambda cls: busy))
    size = int(loaded * GIB)
    cache, record, vae = _round_three_layout(
        card, caches, monkeypatch, locked=12, idle=0, vae_bytes=size, vae_resident=0, max_cache_vram_gb=cap
    )
    if offloaded:
        _offloadable(cache, card, monkeypatch, "idle", int(offloaded * GIB))
    on_card, moved_in = {"vae": 0}, []
    record.cached_model.cur_vram_bytes = lambda: on_card["vae"]

    def move(entry, budget, max_move_bytes=None, **kwargs):
        moved = min(size - on_card["vae"], size if max_move_bytes is None else max_move_bytes)
        on_card["vae"] += moved
        # The weights go into the gaps (`into_gaps`) or into the pool's free blocks; what neither holds grows the pool.
        taken = (
            min(moved, card["inactive"])
            if into_gaps
            else min(moved, card["reserved"] - card["allocated"] - card["inactive"])
        )
        card["inactive"] -= taken if into_gaps else 0
        card["allocated"] += moved
        card["reserved"] += moved - taken
        card["free"] -= moved - taken
        assert card["allocated"] + card["inactive"] <= card["reserved"]
        moved_in.append(moved)
        return moved, on_card["vae"] < size

    monkeypatch.setattr(cache.memory_manager, "_move_model_to_vram", move)
    vae.untiled_pass_limit_bytes(int(pass_gib * GIB), 0.9)
    card["allocated"] -= int(freed * GIB)
    if opened:
        card["inactive"] = 0
    return vae, moved_in


def _row(
    conf, id_, busy, state, offloaded, freed, loaded, into_gaps, opened, cap, working_memory, trims, fits, pass_gib=8
):
    return pytest.param(
        conf,
        busy,
        state,
        offloaded,
        freed,
        loaded,
        into_gaps,
        opened,
        cap,
        working_memory,
        trims,
        fits,
        pass_gib,
        id=id_ if conf == ASYNC_POOL else f"{id_}-expandable",
    )


@pytest.mark.parametrize(
    (
        "conf",
        "busy",
        "state",
        "offloaded",
        "freed",
        "loaded",
        "into_gaps",
        "opened",
        "cap",
        "working_memory",
        "trims",
        "fits",
        "pass_gib",
    ),
    [
        # The weights the lock loads go into the gaps the check's trim left, so the pool holds 0.4 GiB less unused than
        # the baseline says. The 0.6 GiB it offloaded still get their trim: under cudaMallocAsync the offload's own
        # (`trim_deferred_offload`), under expandable segments the reserve release's.
        *(
            _row(
                c,
                "offload-and-loads-into-the-gaps",
                True,
                (22, 12, 9),
                0.6,
                0,
                0.4,
                True,
                False,
                None,
                3.0,
                [1, 0.6],
                True,
            )
            for c in (ASYNC_POOL, EXPANDABLE)
        ),
        # With `max_cache_vram_gb` the offload credits no deferral: under cudaMallocAsync the baseline decides alone.
        _row(
            ASYNC_POOL,
            "the-same-with-a-cache-cap",
            True,
            (22, 12, 9),
            0.6,
            0,
            0.4,
            True,
            False,
            12.5,
            3.0,
            [1, 0.6],
            True,
        ),
        # Memory others freed since the check, in segments of their own, while the loads fill the gaps.
        *(
            _row(
                c,
                "freed-elsewhere-past-a-busy-gpu",
                True,
                (22, 12, 9),
                0,
                0.5,
                0.4,
                True,
                False,
                None,
                2.9,
                [1, 0.5],
                True,
            )
            for c in (ASYNC_POOL, EXPANDABLE)
        ),
        # The same with a VAE of 2.5 GiB that moves in three passes, each into the gaps: the reuse of all of them comes
        # off the baseline (7.0 GiB unused against 9 - 2.5).
        *(
            _row(
                c,
                "freed-elsewhere-and-three-passes-into-the-gaps",
                True,
                (22, 12, 9),
                0,
                0.5,
                2.5,
                True,
                False,
                None,
                2.9,
                [1, 0.5],
                True,
            )
            for c in (ASYNC_POOL, EXPANDABLE)
        ),
        # The baseline is 0.1 GiB, and the loads take the blocks the offload freed: the pool holds 0.2 GiB unused, less
        # than a trim is worth, so the reserve release does not trim. No cap: with one nothing is credited, and a floor
        # at the credit would be 0.
        _row(
            EXPANDABLE,
            "loads-into-the-blocks-the-offload-freed",
            True,
            (13, 12, 0.1),
            0.6,
            0,
            0.5,
            False,
            False,
            None,
            2.8,
            [0.9],
            True,
            3,
        ),
        # The tensors between the gaps are let go of: a GPU that nobody waits for gets a trim for all of the unused
        # memory, one that a peer waits for does not, since the baseline may be gaps still.
        *(
            _row(
                c,
                "gaps-opened-since-the-check-past-a-busy-gpu",
                True,
                (22, 12, 9),
                0,
                0.1,
                0,
                True,
                True,
                None,
                3.2,
                [1],
                False,
            )
            for c in (ASYNC_POOL, EXPANDABLE)
        ),
        *(
            _row(
                c,
                "gaps-opened-since-the-check-alone",
                False,
                (22, 12, 9),
                0,
                0.1,
                0,
                True,
                True,
                None,
                3.2,
                [1, 9.1],
                True,
            )
            for c in (ASYNC_POOL, EXPANDABLE)
        ),
    ],
)
def test_what_is_freed_after_the_check_still_gets_a_trim_where_the_locks_loads_fill_the_baselines_gaps(
    windows_nvidia_card,
    allocator,
    caches,
    monkeypatch,
    conf,
    busy,
    state,
    offloaded,
    freed,
    loaded,
    into_gaps,
    opened,
    cap,
    working_memory,
    trims,
    fits,
    pass_gib,
):
    """The lock trims for what the check's trim did not leave: past a busy GPU, the unused memory above the baseline,
    which shrinks by what the lock's own loads took of the gaps it counted; alone, all of it. What the lock takes from
    the baseline's gaps is not counted twice, and what is freed elsewhere is not hidden by it."""
    ran = allocator(conf)
    card = windows_nvidia_card
    vae, moved_in = _after_the_check(
        card,
        caches,
        monkeypatch,
        busy=busy,
        state=state,
        offloaded=offloaded,
        freed=freed,
        loaded=loaded,
        into_gaps=into_gaps,
        opened=opened,
        cap=cap,
        pass_gib=pass_gib,
    )
    assert len(ran) == 1

    _lock_as_a_node_does(vae, int(working_memory * GIB), monkeypatch)

    assert len(moved_in) == max(1, -(-int(loaded * GIB) // VRAM_MOVE_PASS_BYTES))
    assert ran == pytest.approx([int(gib * GIB) for gib in trims], abs=2)
    assert (card["free"] >= int(working_memory * GIB)) is fits


def test_gaps_the_locks_own_offload_leaves_do_not_get_a_second_trim_past_the_busy_gpu(
    windows_nvidia_card, allocator, caches, monkeypatch
):
    """The last layout of `test_unused_memory_is_room_as_far_as_a_trim_returns_it` next to a busy GPU: the lock offloads
    3 GiB of idle weights, 0.75 GiB of them in segments that live tensors share. Its trim past the GPU returns the 2.25
    GiB that are free blocks and leaves those gaps unused, which a second trim would not return: the reserve release
    that follows takes them as the new baseline and does not stall the GPU for them. The VAE of 2.5 GiB moves in three
    passes of at most `VRAM_MOVE_PASS_BYTES` (as `model_on_device` paces it), the last of which runs that release, and
    its weights grow the pool (reserved and allocated, less free) instead of filling the gaps: the baseline stays."""
    trims = allocator(ASYNC_POOL)
    card = windows_nvidia_card
    card.update(free=2 * GIB, reserved=22 * GIB, allocated=12 * GIB, inactive=9 * GIB)
    monkeypatch.setattr(TorchDevice, "_another_generation_device_busy", classmethod(lambda cls: True))
    size = 5 * VRAM_MOVE_PASS_BYTES // 2
    cache, record, vae = _round_three_layout(
        card, caches, monkeypatch, locked=9, idle=3, fragmenting=int(0.75 * GIB), vae_bytes=size, vae_resident=0
    )
    on_card, moved_in = {"bytes": 0}, []
    record.cached_model.cur_vram_bytes = lambda: on_card["bytes"]

    def move_in_passes(entry, budget, max_move_bytes=None, **kwargs):
        moved = min(size - on_card["bytes"], size if max_move_bytes is None else max_move_bytes)
        on_card["bytes"] += moved
        card["reserved"] += moved
        card["allocated"] += moved
        card["free"] -= moved
        moved_in.append(moved)
        return moved, on_card["bytes"] < size

    monkeypatch.setattr(cache.memory_manager, "_move_model_to_vram", move_in_passes)
    chosen = qwen_image_2_1_vae.choose_tile_size("decode", 1024, 1024, 2, vae, tiled=False, tile_size=0, auto_tile=True)
    needed = qwen_image_2_1_vae.estimate_working_memory("decode", 1024, 1024, chosen, 2, vae.compute_device)

    _lock_as_a_node_does(vae, needed.reservation_bytes, monkeypatch)

    assert moved_in == [VRAM_MOVE_PASS_BYTES, VRAM_MOVE_PASS_BYTES, VRAM_MOVE_PASS_BYTES // 2]
    assert (chosen, trims) == (512, [1 * GIB, int(2.25 * GIB)])


def test_a_trim_between_the_passes_starts_the_count_of_reused_gaps_afresh(
    windows_nvidia_card, allocator, caches, monkeypatch
):
    """A VAE of 2.5 GiB, locked in three passes next to a busy GPU. The tiling check trims past it (1 GiB back, 9 GiB of
    gaps left), and the first pass loads into those gaps. Then another program takes 3 GiB, so the second pass offloads
    the idle 1 GiB and trims past the GPU for it, which renews the baseline: the gaps the first pass filled are not in
    it any more. The later passes grow the pool, and the reserve release, short with nothing left to offload, finds no
    unused memory above the new baseline and does not stall the GPU for nothing."""
    trims = allocator(ASYNC_POOL)
    card = windows_nvidia_card
    card.update(free=8 * GIB, reserved=22 * GIB, allocated=12 * GIB, inactive=9 * GIB)
    monkeypatch.setattr(TorchDevice, "_another_generation_device_busy", classmethod(lambda cls: True))
    size = 5 * VRAM_MOVE_PASS_BYTES // 2
    cache, record, vae = _round_three_layout(
        card, caches, monkeypatch, locked=11, idle=1, vae_bytes=size, vae_resident=0
    )
    on_card, moved_in = {"bytes": 0}, []
    record.cached_model.cur_vram_bytes = lambda: on_card["bytes"]

    def move_in_passes(entry, budget, max_move_bytes=None, **kwargs):
        moved = min(size - on_card["bytes"], size if max_move_bytes is None else max_move_bytes)
        card["allocated"] += moved
        if moved_in:
            card["reserved"] += moved
            card["free"] -= moved
        else:
            card["inactive"] -= moved
            card["free"] -= 3 * GIB  # the other program, before the next pass
        on_card["bytes"] += moved
        moved_in.append(moved)
        return moved, on_card["bytes"] < size

    monkeypatch.setattr(cache.memory_manager, "_move_model_to_vram", move_in_passes)
    vae.untiled_pass_limit_bytes(8 * GIB, 0.9)

    _lock_as_a_node_does(vae, int(5.5 * GIB), monkeypatch)

    assert moved_in == [VRAM_MOVE_PASS_BYTES, VRAM_MOVE_PASS_BYTES, VRAM_MOVE_PASS_BYTES // 2]
    assert trims == [1 * GIB, 1 * GIB]


def test_a_second_lock_of_the_handle_starts_without_the_baseline(windows_nvidia_card, allocator, caches, monkeypatch):
    """The tiling check's baseline belongs to the first lock of the handle. A second one (the retry of a decode that ran
    out of memory) trims past the busy GPU for the 0.5 GiB freed in between, which it would not if it still had the 9
    GiB of gaps of the check: they stay unused, and 0.5 GiB of them would not make it past the baseline."""
    trims = allocator(ASYNC_POOL)
    card = windows_nvidia_card
    vae, _ = _after_the_check(
        card,
        caches,
        monkeypatch,
        busy=True,
        state=(22, 12, 9),
        offloaded=0,
        freed=0,
        loaded=0.4,
        into_gaps=True,
        opened=False,
        cap=None,
    )
    _lock_as_a_node_does(vae, int(2.9 * GIB), monkeypatch)
    assert trims == [1 * GIB]
    card["allocated"] -= GIB // 2

    _lock_as_a_node_does(vae, int(2.9 * GIB), monkeypatch)

    assert trims == [1 * GIB, GIB // 2]


@pytest.mark.parametrize(
    ("conf", "free", "expected"),
    [
        ("backend:native", 8, 8 + 6 - 2),
        (ASYNC_POOL, 8, 8 - 2),
        ("backend:native", 20, 0.9 * 24),
        ("backend:native", None, None),
    ],
    ids=["native-allocator", "async-pool-returns-nothing-it-can-count", "capped-by-the-fraction", "no-reading"],
)
def test_the_room_after_the_lock_is_what_the_driver_has_free_and_the_allocator_is_known_to_return(
    windows_nvidia_card, allocator, vae_on, conf, free, expected
):
    """NVML reads `free` GiB. The allocator holds 10 GiB, 3 in use and 1 in splits between live tensors: 6 GiB it
    returns that the cache knows of under the native allocator, none that it can count under cudaMallocAsync. The
    cache keeps 2 GiB free, and the share of the card caps the figure. Reading it neither trims nor offloads
    anything."""
    trims = allocator(conf)
    windows_nvidia_card.update(free=None if free is None else free * GIB, reserved=10 * GIB, allocated=3 * GIB)
    windows_nvidia_card["inactive"] = 1 * GIB
    vae = vae_on("cuda:0", reserve_vram_gb=2, resident=160 * 2**20)

    assert vae.pass_limit_after_lock_bytes(0.9) == (None if expected is None else int(expected * GIB))
    assert trims == []
