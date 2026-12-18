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
from invokeai.backend.qwen_image_2_1 import vae as qwen_image_2_1_vae
from invokeai.backend.util import devices as devices_module
from invokeai.backend.util.devices import TorchDevice
from invokeai.backend.util.vae_working_memory import (
    VAE_PRETILE_VRAM_FRACTION,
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


def _round_three_layout(card: dict, caches, monkeypatch, locked: int, idle: int):
    """Qwen-Image-2.1's VAE, its weights on the card, beside a locked model of `locked` GiB and `idle` GiB of weights
    that can leave, locked as a session thread on Windows locks it. Returns the cache, its record and its handle."""
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device=None: (card["free"], 24 * GIB))
    monkeypatch.setattr(memory_manager, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(TorchDevice, "runs_session_on", classmethod(lambda cls, device: True))
    cache = caches("cuda:0")
    record = add_record(cache, "vae", resident=160 * 2**20, required=160 * 2**20)
    add_record(cache, "locked", size=locked * GIB, resident=locked * GIB, locked=True)
    _offloadable(cache, card, monkeypatch, "idle", idle * GIB)
    monkeypatch.setattr(cache.memory_manager, "_move_model_to_vram", lambda *args, **kwargs: (0, False))
    return cache, record, LoadedModelWithoutConfig(record, cache)


def _offloadable(cache, card: dict, monkeypatch, key: str, size: int) -> None:
    """An unlocked record of `size` bytes, all of them on the card in blocks of their own: offloaded, they are unused
    memory the allocator can return. The offload moves nothing else; required weights stay where they are."""
    on_device = {key: size}
    add_record(cache, key, size=size, resident=size).cached_model.cur_vram_bytes = lambda: on_device[key]

    def move_to_ram(entry, bytes_to_free, keep_required_weights_in_vram=None):
        freed = on_device.get(entry.key, 0)
        on_device[entry.key] = 0
        card["allocated"] -= freed
        return freed

    monkeypatch.setattr(cache.memory_manager, "_move_model_to_ram", move_to_ram)


@pytest.mark.parametrize("conf", ["backend:native", "backend:cudaMallocAsync", "expandable_segments:True"])
@pytest.mark.parametrize(
    ("between", "locked", "idle", "expected_room", "tile"),
    [
        # A trim returns 1 of the 10 GiB the allocator does not use.
        (9, 12, 0, 2 + 1, 512),
        # It returns all of them.
        (0, 12, 0, 2 + 10, None),
        # 4 GiB of idle weights leave, but the 9 GiB between live tensors stay: a locked model's tensors hold them.
        (9, 8, 4, 2 + 1 + 4, 768),
    ],
    ids=["fragmented-around-a-locked-model", "all-in-free-blocks", "fragmented-around-the-model-that-stays"],
)
def test_unused_memory_is_room_as_far_as_a_trim_returns_it(
    windows_nvidia_card, allocator, caches, monkeypatch, conf, between, locked, idle, expected_room, tile
):
    """The allocator holds 22 GiB of a 24 GiB card, 12 of them in use. A cudaMallocAsync pool reports 10 GiB unused
    whether they are free blocks or gaps between live tensors, which no decode can use. A 1024x1024 bf16 decode of
    Qwen-Image-2.1's VAE, whose weights are on the card already, runs in the tiles the room allows, and the cache's lock
    for it gets the driver that much free."""
    trims = allocator(conf)
    windows_nvidia_card.update(free=2 * GIB, reserved=22 * GIB, allocated=12 * GIB, inactive=between * GIB)
    cache, record, vae = _round_three_layout(windows_nvidia_card, caches, monkeypatch, locked, idle)

    assert _room(vae) == expected_room * GIB
    assert trims == ([] if conf == "backend:native" else [(10 - between) * GIB])
    chosen = qwen_image_2_1_vae.choose_tile_size("decode", 1024, 1024, 2, vae, tiled=False, tile_size=0, auto_tile=True)
    assert chosen == tile
    needed = qwen_image_2_1_vae.estimate_working_memory("decode", 1024, 1024, chosen, 2, vae.compute_device)
    # The smallest tile is the fallback where none fits: it has to fit here for the lock to show anything.
    assert needed.reservation_bytes <= expected_room * GIB

    record._device_locks = 1
    cache.memory_manager.load_locked_model(record, working_mem_bytes=needed.reservation_bytes)

    assert windows_nvidia_card["free"] >= needed.reservation_bytes


@pytest.mark.parametrize(
    ("locked", "freed", "expected_trims"),
    [(8, 0, [1, 4]), (5, 3, [1, 3])],
    ids=["nothing-freed-since-the-check", "a-node-freed-3-gib-since-the-check"],
)
def test_the_lock_trims_past_a_busy_gpu_again_only_for_what_was_freed_since_the_check(
    windows_nvidia_card, allocator, caches, monkeypatch, locked, freed, expected_trims
):
    """The layout above under cudaMallocAsync, with 9 of the 10 unused GiB between live tensors and 4 GiB of idle
    weights, next to a GPU that runs another session. The tiling check trims past that GPU and gets 1 GiB back. Another
    trim would not return the 9 GiB that one left, so the lock for the 768px tiles trims past the GPU for what is freed
    after the check only: the weights it offloads, or the 3 GiB of tensors a node let go of, which spare those."""
    trims = allocator("backend:cudaMallocAsync")
    windows_nvidia_card.update(free=2 * GIB, reserved=22 * GIB, allocated=12 * GIB, inactive=9 * GIB)
    monkeypatch.setattr(TorchDevice, "_another_generation_device_busy", classmethod(lambda cls: True))
    cache, record, vae = _round_three_layout(windows_nvidia_card, caches, monkeypatch, locked=locked, idle=4)

    chosen = qwen_image_2_1_vae.choose_tile_size("decode", 1024, 1024, 2, vae, tiled=False, tile_size=0, auto_tile=True)
    assert (chosen, trims) == (768, [1 * GIB])
    windows_nvidia_card["allocated"] -= freed * GIB
    needed = qwen_image_2_1_vae.estimate_working_memory("decode", 1024, 1024, chosen, 2, vae.compute_device)
    record._device_locks = 1
    cache.memory_manager.load_locked_model(record, working_mem_bytes=needed.reservation_bytes)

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
    ("reserved", "other_gpu_busy", "in_a_session", "expected_room", "trims"),
    [
        (12, False, True, 7, []),
        (13, True, True, 7, []),
        (14, True, False, 7, []),
        (13, False, True, 12, [1]),
    ],
    ids=[
        "nothing-to-trim",
        "a-trim-past-a-busy-gpu-that-would-not-help",
        "no-trim-from-outside-a-session",
        "a-trim-ran",
    ],
)
def test_the_driver_is_asked_again_only_after_a_trim_ran(
    windows_nvidia_card, allocator, vae_on, monkeypatch, reserved, other_gpu_busy, in_a_session, expected_room, trims
):
    """NVML reads 7 GiB free, and 12 GiB when asked again, more than any trim here returns. The allocator holds
    12 GiB in use. Without a trim the first reading decides the pass: with nothing unused, with too little unused for a
    trim past a busy GPU to make the pass fit, and from outside a session, which does not trim past one."""
    ran = allocator("backend:cudaMallocAsync")
    windows_nvidia_card.update(free=7 * GIB, reserved=reserved * GIB, allocated=12 * GIB)
    readings = iter([7 * GIB, 12 * GIB])
    monkeypatch.setattr(devices_module.nvml, "free_memory", lambda device: next(readings, None))
    monkeypatch.setattr(TorchDevice, "_another_generation_device_busy", classmethod(lambda cls: other_gpu_busy))
    monkeypatch.setattr(TorchDevice, "runs_session_on", classmethod(lambda cls, device: in_a_session))

    # A 1024x1024 bf16 decode of Qwen-Image-2.1's VAE.
    assert vae_on("cuda:0").untiled_pass_limit_bytes(int(8.38 * GIB), 0.9) == expected_room * GIB
    assert ran == [trim * GIB for trim in trims]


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
