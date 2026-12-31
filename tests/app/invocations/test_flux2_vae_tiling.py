"""Tiling on the FLUX.2 image-to-latents and latents-to-image nodes, the OOM fallbacks, and the decode node's pixels.

The VAE is a real, tiny `AutoencoderKLFlux2` on the CPU: four blocks, so the same 8x compression
`scoped_vae_tiling` derives its geometry from, and the genuine `_tiled_encode`/`tiled_decode`. The
assertions are about tiles that were actually encoded and assembled, not about recorded flags.

**The images are 528x784 on purpose.** Diffusers tiles only when a side is strictly greater than the
tile, so the default 512px tile has to be smaller than the image for a "tiled" cell to take the
tiled path; neither side is a multiple of any tile used here, so the assembly has partial edge tiles.
"""

from contextlib import contextmanager
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
from diffusers.image_processor import VaeImageProcessor
from diffusers.models.autoencoders.autoencoder_kl_flux2 import AutoencoderKLFlux2

from invokeai.app.invocations.vae.flux2_vae_decode import Flux2VaeDecodeInvocation
from invokeai.app.invocations.vae.flux2_vae_encode import Flux2VaeEncodeInvocation
from invokeai.backend.util.vae_strips import decode_in_strips, encode_in_strips
from invokeai.backend.util.vae_tiling_scope import DEFAULT_TILE_SAMPLE_MIN_SIZE, MIN_TILE_SAMPLE_SIZE
from invokeai.backend.util.vae_working_memory import VAE_PRETILE_VRAM_FRACTION, estimate_vae_working_memory_flux2
from invokeai.backend.working_memory import counters, probe
from invokeai.backend.working_memory.counters import CounterReading
from invokeai.backend.working_memory.estimate import WorkingMemoryEstimate

ENCODE_MODULE = "invokeai.app.invocations.vae.flux2_vae_encode"
DECODE_MODULE = "invokeai.app.invocations.vae.flux2_vae_decode"
CPU = torch.device("cpu")
IMAGE_SHAPE = (1, 3, 528, 784)
LATENT_SHAPE = (1, 32, 66, 98)
# A 1024x1024 frame: the saved tile size below covers it, and tiles of the default size reserve less than one pass.
LARGE_LATENT_SHAPE = (1, 32, 128, 128)
PRETILE = "invokeai.backend.util.vae_working_memory.should_pretile_vae_decode"


class _SteadyCounters:
    """Device counters that read the same memory throughout: the window's demand is not what these tests look at."""

    def __init__(self, device: torch.device):
        pass

    def read(self) -> CounterReading:
        return CounterReading(1, 1, 1, 1, 0, 0, 1, None, 0, None, "torch-only")

    def reset_peaks(self) -> None:
        pass

    def synchronize(self) -> None:
        pass

    def close(self) -> None:
        pass


def _decode_in_calibration_scope(context, vae: AutoencoderKLFlux2) -> probe.ProbeScope:
    """Run the decode node with its VAE lock opening a real calibration window, as `model_on_device` does for a
    calibration run; the scope holds the windows that closed."""
    vae_info = context.models.load.return_value
    record = MagicMock()
    record.key = "vae"
    record.cached_model.compute_device = CPU
    record.cached_model.total_bytes.return_value = record.cached_model.cur_vram_bytes.return_value = 1
    record.cached_model.get_cpu_state_dict.return_value = None
    record.cached_model.model = vae
    cache = MagicMock()
    cache.locks_held.return_value = 0

    @contextmanager
    def model_on_device(*, working_memory):
        window = probe.current_scope().open_window(cache, record, working_memory, working_memory.reservation_bytes)
        try:
            yield None, vae
        finally:
            window.close(None)

    vae_info.model_on_device.side_effect = model_on_device
    with patch.object(counters, "DeviceCounters", _SteadyCounters):
        with probe.calibration_scope(run_id="run", queue_item_id=1, node_id="l2i", node_type="l2i") as scope:
            _decode(context)
    return scope


def _tiling_state(vae: AutoencoderKLFlux2) -> tuple:
    return (vae.use_tiling, vae.tile_sample_min_size, vae.tile_latent_min_size, vae.tile_overlap_factor)


@pytest.fixture
def vae() -> AutoencoderKLFlux2:
    """~15k parameters. `sample_size=64` makes the VAE's own idle tile geometry differ from every tile the
    nodes ask for, so a leaked tile shows up as a changed attribute."""
    with torch.random.fork_rng():
        torch.manual_seed(0)
        vae = AutoencoderKLFlux2(
            block_out_channels=(4, 4, 4, 4),
            layers_per_block=1,
            latent_channels=32,
            norm_num_groups=2,
            sample_size=64,
        ).eval()
    # Spies on the tiled paths, and a record of the tiling state each top-level call ran under.
    vae._tiled_encode = MagicMock(wraps=vae._tiled_encode)
    vae.tiled_decode = MagicMock(wraps=vae.tiled_decode)
    vae.seen_tiling = []
    for name in ("encode", "decode"):
        real = getattr(vae, name)

        def record(*args, _real=real, **kwargs):
            vae.seen_tiling.append(_tiling_state(vae))
            return _real(*args, **kwargs)

        setattr(vae, name, MagicMock(side_effect=record))
    return vae


def _fail_first_call_with_oom(vae: AutoencoderKLFlux2, name: str) -> None:
    passthrough = getattr(vae, name).side_effect
    calls = []

    def fail_then_pass(*args, **kwargs):
        calls.append(None)
        result = passthrough(*args, **kwargs)
        if len(calls) == 1:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")
        return result

    getattr(vae, name).side_effect = fail_then_pass


def _context(
    vae: AutoencoderKLFlux2, *, force_tiled_decode: bool = False, auto_tiled_decode: bool = True, latents=None
):
    vae_info = MagicMock()
    vae_info.model = vae
    vae_info.compute_device = CPU
    vae_info.untiled_pass_limit_bytes.return_value = None  # a CPU VAE has no device limit
    vae_info.pass_limit_after_lock_bytes.return_value = None
    vae_info.model_on_device.return_value.__enter__.return_value = (None, vae)

    context = MagicMock()
    context.models.load.return_value = vae_info
    # Explicit: a bare MagicMock attribute reads as truthy and would tile everything.
    context.config.get.return_value.force_tiled_decode = force_tiled_decode
    context.config.get.return_value.auto_tiled_decode = auto_tiled_decode
    context.tensors.save.return_value = "latents"
    context.tensors.load.return_value = latents
    context.images.save.side_effect = lambda image: MagicMock(
        image_name="out.png", width=image.width, height=image.height
    )
    return context


def _encode(context, image: torch.Tensor, **fields) -> torch.Tensor:
    invocation = Flux2VaeEncodeInvocation.model_construct(
        image=MagicMock(image_name="in.png"), vae=MagicMock(vae=MagicMock()), **fields
    )
    with patch(f"{ENCODE_MODULE}.image_resized_to_grid_as_tensor", return_value=image[0]):
        invocation.invoke(context)
    return context.tensors.save.call_args.kwargs["tensor"]


def _decode(context, **fields) -> np.ndarray:
    invocation = Flux2VaeDecodeInvocation.model_construct(
        latents=MagicMock(latents_name="latents"), vae=MagicMock(vae=MagicMock()), **fields
    )
    invocation.invoke(context)
    return np.asarray(context.images.save.call_args.kwargs["image"])


@pytest.fixture
def image() -> torch.Tensor:
    return torch.rand(IMAGE_SHAPE, generator=torch.Generator().manual_seed(1)) * 2 - 1


@pytest.fixture
def latents() -> torch.Tensor:
    return torch.randn(LATENT_SHAPE, generator=torch.Generator().manual_seed(2))


@pytest.fixture
def large_latents() -> torch.Tensor:
    return torch.randn(LARGE_LATENT_SHAPE, generator=torch.Generator().manual_seed(3))


def _reservations(context) -> list[WorkingMemoryEstimate]:
    vae_info = context.models.load.return_value
    return [c.kwargs["working_memory"] for c in vae_info.model_on_device.call_args_list]


def _expected_reservation(operation: str, tensor: torch.Tensor, vae, tile_size: int | None) -> WorkingMemoryEstimate:
    return estimate_vae_working_memory_flux2(
        operation=operation, image_tensor=tensor, vae=vae, tile_size=tile_size, device=CPU
    )


class TestEncodeTiling:
    def test_a_tiled_encode_assembles_the_untiled_latent_shape(self, vae, image):
        untiled = _encode(_context(vae), image)
        assert vae._tiled_encode.call_count == 0

        tiled = _encode(_context(vae), image, tiled=True, tile_size=128)

        assert vae._tiled_encode.call_count == 1
        assert tiled.shape == untiled.shape == LATENT_SHAPE
        # The encoder's normalisation and attention are global, so a tiled encode cannot match.
        assert not torch.allclose(tiled, untiled)

    def test_force_tiled_decode_tiles_the_encode_without_the_field(self, vae, image):
        _encode(_context(vae, force_tiled_decode=True), image)

        assert vae._tiled_encode.call_count == 1
        assert vae.seen_tiling[0][1] == DEFAULT_TILE_SAMPLE_MIN_SIZE

    def test_the_shared_vae_keeps_its_tiling_state_after_a_tiled_encode(self, vae, image):
        before = _tiling_state(vae)
        _encode(_context(vae), image, tiled=True, tile_size=256)
        assert _tiling_state(vae) == before

    def test_an_oom_while_already_tiled_is_raised_once_and_the_tiling_state_restored(self, vae, image):
        before = _tiling_state(vae)
        vae._tiled_encode.side_effect = torch.cuda.OutOfMemoryError("CUDA out of memory")
        context = _context(vae)

        with pytest.raises(torch.cuda.OutOfMemoryError):
            _encode(context, image, tiled=True)

        assert vae.encode.call_count == 1
        assert _tiling_state(vae) == before

    def test_an_untiled_oom_retries_once_tiled_and_returns_the_tiled_latent(self, vae, image):
        directly_tiled = _encode(_context(vae), image, tiled=True)
        vae.seen_tiling.clear()
        _fail_first_call_with_oom(vae, "encode")
        context = _context(vae)

        after_retry = _encode(context, image, tiled=False, tile_size=256)

        # The retry takes the default tile, not the field's leftover 256.
        assert [state[0] for state in vae.seen_tiling] == [False, True]
        assert vae.seen_tiling[1][1] == DEFAULT_TILE_SAMPLE_MIN_SIZE
        assert torch.equal(after_retry, directly_tiled)
        assert _reservations(context) == [
            _expected_reservation("encode", image, vae, None),
            _expected_reservation("encode", image, vae, DEFAULT_TILE_SAMPLE_MIN_SIZE),
        ]
        context.util.signal_progress.assert_any_call("VAE encode ran out of memory, retrying tiled")
        assert "not identical to an untiled encode" in context.logger.warning.call_args[0][0]

    @pytest.mark.parametrize(
        "fields,expected_tile",
        [
            ({}, None),
            ({"tiled": True}, DEFAULT_TILE_SAMPLE_MIN_SIZE),
            ({"tiled": True, "tile_size": 256}, 256),
            ({"tiled": True, "tile_size": 64}, MIN_TILE_SAMPLE_SIZE),
        ],
        ids=["untiled", "default-tile", "explicit-tile", "below-minimum-tile"],
    )
    def test_the_reservation_prices_the_encode_that_runs(self, vae, image, fields, expected_tile):
        context = _context(vae)
        _encode(context, image, **fields)
        assert _reservations(context) == [_expected_reservation("encode", image, vae, expected_tile)]


class TestDecodeTiling:
    def test_a_tiled_decode_assembles_the_untiled_image_size(self, vae, latents):
        untiled = _decode(_context(vae, latents=latents))
        assert vae.tiled_decode.call_count == 0

        tiled = _decode(_context(vae, latents=latents), tiled=True, tile_size=128)

        assert vae.tiled_decode.call_count == 1
        assert tiled.shape == untiled.shape == (IMAGE_SHAPE[2], IMAGE_SHAPE[3], 3)
        assert not np.array_equal(tiled, untiled)

    def test_force_tiled_decode_tiles_without_the_field(self, vae, latents):
        _decode(_context(vae, force_tiled_decode=True, latents=latents))

        assert vae.tiled_decode.call_count == 1
        assert vae.seen_tiling[0][1] == DEFAULT_TILE_SAMPLE_MIN_SIZE

    def test_the_shared_vae_keeps_its_tiling_state_after_a_tiled_decode(self, vae, latents):
        before = _tiling_state(vae)
        _decode(_context(vae, latents=latents), tiled=True, tile_size=256)
        assert _tiling_state(vae) == before

    def test_an_oom_while_already_tiled_is_raised_once_and_the_tiling_state_restored(self, vae, latents):
        before = _tiling_state(vae)
        vae.tiled_decode.side_effect = torch.cuda.OutOfMemoryError("CUDA out of memory")

        with pytest.raises(torch.cuda.OutOfMemoryError):
            _decode(_context(vae, latents=latents), tiled=True)

        assert vae.decode.call_count == 1
        assert _tiling_state(vae) == before

    def test_an_untiled_oom_retries_once_tiled_and_returns_the_tiled_image(self, vae, latents):
        directly_tiled = _decode(_context(vae, latents=latents), tiled=True)
        vae.seen_tiling.clear()
        _fail_first_call_with_oom(vae, "decode")
        context = _context(vae, latents=latents)

        after_retry = _decode(context, tiled=False, tile_size=256)

        # The retry takes the default tile, not the field's leftover 256.
        assert [state[0] for state in vae.seen_tiling] == [False, True]
        assert vae.seen_tiling[1][1] == DEFAULT_TILE_SAMPLE_MIN_SIZE
        assert np.array_equal(after_retry, directly_tiled)
        context.util.signal_progress.assert_any_call("VAE decode ran out of memory, retrying tiled")
        assert "not identical to an untiled decode" in context.logger.warning.call_args[0][0]

    @pytest.mark.parametrize(
        "fields,force,expected_tile",
        [
            ({}, False, None),
            ({"tiled": True, "tile_size": 256}, False, 256),
            ({"tile_size": 256}, True, 256),
            ({}, True, DEFAULT_TILE_SAMPLE_MIN_SIZE),
            ({"tiled": True, "tile_size": 64}, False, MIN_TILE_SAMPLE_SIZE),
        ],
        ids=["untiled", "field", "forced-with-tile-size", "forced-default-tile", "below-minimum-tile"],
    )
    def test_the_reservation_prices_the_decode_that_runs(self, vae, latents, fields, force, expected_tile):
        context = _context(vae, force_tiled_decode=force, latents=latents)
        _decode(context, **fields)
        assert _reservations(context) == [_expected_reservation("decode", latents, vae, expected_tile)]

    @pytest.mark.parametrize("auto", [True, False], ids=["auto-tiled-decode-on", "auto-tiled-decode-off"])
    def test_a_decode_too_large_for_its_gpu_is_tiled_up_front_unless_switched_off(self, vae, large_latents, auto):
        """On Windows an allocation that does not fit is paged rather than refused, so the OOM retry never fires
        and the decision has to be made from the estimate alone."""
        context = _context(vae, auto_tiled_decode=auto, latents=large_latents)
        untiled_estimate = _expected_reservation("decode", large_latents, vae, None)
        vae_info = context.models.load.return_value
        vae_info.untiled_pass_limit_bytes.return_value = untiled_estimate.reservation_bytes - 1
        _decode(context)

        if auto:
            vae_info.untiled_pass_limit_bytes.assert_called_once_with(
                untiled_estimate.reservation_bytes, VAE_PRETILE_VRAM_FRACTION
            )
            assert vae.tiled_decode.call_count == 1
            assert _reservations(context) == [
                _expected_reservation("decode", large_latents, vae, DEFAULT_TILE_SAMPLE_MIN_SIZE)
            ]
        else:
            assert vae.tiled_decode.call_count == 0
            assert _reservations(context) == [untiled_estimate]

    def test_a_decode_the_lock_left_less_room_for_than_it_needs_runs_in_default_tiles(self, vae, large_latents):
        """The pass fits the room the plan counted, which the lock then leaves less of: the weights it offloaded left
        gaps between live tensors. The lock is asked for the planned pass, and the decode runs in the default tiles."""
        context = _context(vae, latents=large_latents)
        untiled = _expected_reservation("decode", large_latents, vae, None)
        vae_info = context.models.load.return_value
        vae_info.untiled_pass_limit_bytes.return_value = untiled.reservation_bytes
        vae_info.pass_limit_after_lock_bytes.return_value = untiled.reservation_bytes - 1

        _decode(context)

        vae_info.pass_limit_after_lock_bytes.assert_called_once_with(VAE_PRETILE_VRAM_FRACTION)
        assert _reservations(context) == [untiled]
        assert vae.tiled_decode.call_count == 1
        assert vae.seen_tiling[0][1] == DEFAULT_TILE_SAMPLE_MIN_SIZE

    def test_an_out_of_memory_retry_in_tiles_is_not_an_untiled_calibration_point(self, vae, latents):
        """An out-of-memory error that torch's allocator never counted (cuDNN's workspace, matched by its message)
        leaves the allocator's counters alone, so only the node's own report voids the window of the failed pass."""
        passthrough = vae.decode.side_effect
        calls = []

        def fail_first_without_a_counted_oom(*args, **kwargs):
            calls.append(None)
            result = passthrough(*args, **kwargs)
            if len(calls) == 1:
                raise RuntimeError("CUDNN_STATUS_ALLOC_FAILED")
            return result

        vae.decode.side_effect = fail_first_without_a_counted_oom
        context = _context(vae, latents=latents)

        scope = _decode_in_calibration_scope(context, vae)

        (window,) = scope.windows
        assert [state[0] for state in vae.seen_tiling] == [False, True]
        assert window.features["tile"] is None
        assert (window.valid, window.reasons) == (False, ["plan_changed"])

    @pytest.mark.parametrize("room_after_lock", [None, "short"], ids=["room-kept", "room-dropped"])
    def test_a_decode_that_went_to_tiles_after_the_lock_is_not_an_untiled_calibration_point(
        self, vae, large_latents, room_after_lock
    ):
        """The calibration window opens at the lock with the estimate of the planned pass. Where the room left by the
        lock moves the decode to tiles, that window measured a pass its estimate (`tile=None`) does not describe, and
        fitted to the untiled line it would lower later untiled reservations."""
        context = _context(vae, latents=large_latents)
        untiled = _expected_reservation("decode", large_latents, vae, None)
        vae_info = context.models.load.return_value
        vae_info.untiled_pass_limit_bytes.return_value = untiled.reservation_bytes
        vae_info.pass_limit_after_lock_bytes.return_value = (
            untiled.reservation_bytes - 1 if room_after_lock else untiled.reservation_bytes
        )
        scope = _decode_in_calibration_scope(context, vae)

        (window,) = scope.windows
        assert window.features["tile"] is None
        assert vae.tiled_decode.call_count == (1 if room_after_lock else 0)
        assert (window.valid, window.reasons) == ((False, ["plan_changed"]) if room_after_lock else (True, []))

    def test_a_saved_tile_size_that_covers_the_frame_does_not_stop_the_up_front_tiling(self, vae, large_latents):
        """`tiled` off and a saved field of 1024 on a 1024x1024 image: tiles of that size are the whole frame, one
        pass that reserves the same. The auto-tiled decode runs and reserves the default size instead."""
        untiled = _expected_reservation("decode", large_latents, vae, None)
        context = _context(vae, latents=large_latents)
        with patch(PRETILE, return_value=True):
            _decode(context, tile_size=1024)

        assert vae.tiled_decode.call_count == 1
        assert vae.seen_tiling[0][1] == DEFAULT_TILE_SAMPLE_MIN_SIZE
        [reservation] = _reservations(context)
        assert reservation == _expected_reservation("decode", large_latents, vae, DEFAULT_TILE_SAMPLE_MIN_SIZE)
        assert reservation.reservation_bytes < untiled.reservation_bytes

    @pytest.mark.parametrize("tiled", [False, True], ids=["saved-field", "requested"])
    def test_an_oom_in_a_pass_whose_tile_covers_the_frame_is_retried_tiled(self, vae, latents, tiled):
        """1024px tiles on a 528x784 image are one pass. It stays one where the up-front check refused it, as 512px
        tiles reserve more (4.04 GiB against 3.50); its out-of-memory error is still retried in them."""
        directly_tiled = _decode(_context(vae, latents=latents), tiled=True)
        vae.seen_tiling.clear()
        _fail_first_call_with_oom(vae, "decode")
        context = _context(vae, latents=latents)
        with patch(PRETILE, return_value=True):
            after_retry = _decode(context, tiled=tiled, tile_size=1024)

        assert _reservations(context) == [_expected_reservation("decode", latents, vae, None)]
        assert [state[0] for state in vae.seen_tiling] == [False, True]
        assert np.array_equal(after_retry, directly_tiled)

    def test_an_oom_in_up_front_tiles_of_a_saved_size_is_retried_in_default_tiles(self, vae, large_latents):
        """`tiled` is off, so nobody asked for the 768px tiles the up-front check took from the field: an out-of-memory
        error in them is not final while 512px tiles need less."""
        _fail_first_call_with_oom(vae, "decode")
        context = _context(vae, latents=large_latents)
        with patch(PRETILE, return_value=True):
            _decode(context, tile_size=768)

        assert _reservations(context) == [_expected_reservation("decode", large_latents, vae, 768)]
        assert [state[:2] for state in vae.seen_tiling] == [(True, 768), (True, DEFAULT_TILE_SAMPLE_MIN_SIZE)]


@pytest.fixture
def strips_run():
    """Strips where the node's device would run them: the CPU stands in for the GPU, with the same arithmetic. The
    dispatch and the estimator it is priced on both read `runs_in_strips`."""
    with (
        patch("invokeai.backend.util.vae_strips.runs_in_strips", return_value=True),
        patch("invokeai.backend.util.vae_working_memory.runs_in_strips", return_value=True),
    ):
        yield


class TestStripsDispatch:
    """Where strips run, the nodes' untiled pass is the strips' and is reserved on `vae.strips`; a tiled pass,
    the OOM retry's included, and a pass where strips do not run are diffusers' own, reserved on `vae.flux2`."""

    def test_an_untiled_decode_runs_in_strips_to_the_whole_passs_image(self, vae, latents, strips_run):
        context = _context(vae, latents=latents)
        with patch("invokeai.backend.util.vae_strips.decode_in_strips", wraps=decode_in_strips) as strips:
            image = _decode(context)

        strips.assert_called_once()
        assert vae.decode.call_count == 0
        assert [reservation.estimator for reservation in _reservations(context)] == ["vae.strips"]
        with patch("invokeai.backend.util.vae_strips.runs_in_strips", return_value=False):
            whole = _decode(_context(vae, latents=latents))
        assert np.abs(image.astype(int) - whole.astype(int)).max() <= 1

    def test_an_untiled_encode_runs_in_strips_to_the_whole_passs_latent(self, vae, image, strips_run):
        context = _context(vae)
        with patch("invokeai.backend.util.vae_strips.encode_in_strips", wraps=encode_in_strips) as strips:
            latent = _encode(context, image)

        strips.assert_called_once()
        assert vae.encode.call_count == 0
        assert [reservation.estimator for reservation in _reservations(context)] == ["vae.strips"]
        with patch("invokeai.backend.util.vae_strips.runs_in_strips", return_value=False):
            whole = _encode(_context(vae), image)
        torch.testing.assert_close(latent, whole, rtol=1e-4, atol=1e-4)

    def test_a_tiled_decode_and_encode_run_diffusers_tiles_and_reserve_the_whole_pass_lines(
        self, vae, image, latents, strips_run
    ):
        decode_context, encode_context = _context(vae, latents=latents), _context(vae)
        with patch("invokeai.backend.util.vae_strips.decode_in_strips") as decode_strips:
            _decode(decode_context, tiled=True, tile_size=128)
        with patch("invokeai.backend.util.vae_strips.encode_in_strips") as encode_strips:
            _encode(encode_context, image, tiled=True, tile_size=128)

        decode_strips.assert_not_called()
        encode_strips.assert_not_called()
        assert vae.tiled_decode.call_count == 1 and vae._tiled_encode.call_count == 1
        for context in (decode_context, encode_context):
            assert [reservation.estimator for reservation in _reservations(context)] == ["vae.flux2"]

    def test_the_oom_retry_of_a_strips_decode_is_a_tiled_decode(self, vae, latents, strips_run):
        context = _context(vae, latents=latents)
        with patch(
            "invokeai.backend.util.vae_strips.decode_in_strips",
            side_effect=torch.cuda.OutOfMemoryError("out of memory"),
        ):
            _decode(context)

        assert vae.tiled_decode.call_count == 1
        assert [reservation.estimator for reservation in _reservations(context)] == ["vae.strips"]

    def test_the_oom_retry_of_an_image_one_tile_covers_stays_in_strips(self, vae, strips_run):
        """At 512x512 the retry's default tile is the image: the whole pass would take four times what the strips did."""
        context = _context(vae, latents=torch.zeros(1, 32, 64, 64))
        with patch(
            "invokeai.backend.util.vae_strips.decode_in_strips",
            side_effect=[torch.cuda.OutOfMemoryError("out of memory"), torch.zeros(1, 3, 512, 512)],
        ) as strips:
            _decode(context)

        assert strips.call_count == 2
        assert vae.decode.call_count == 0

    def test_the_oom_retry_of_a_strips_encode_is_a_tiled_encode(self, vae, image, strips_run):
        context = _context(vae)
        with patch(
            "invokeai.backend.util.vae_strips.encode_in_strips",
            side_effect=torch.cuda.OutOfMemoryError("out of memory"),
        ):
            _encode(context, image)

        assert vae._tiled_encode.call_count == 1
        assert [reservation.estimator for reservation in _reservations(context)] == [
            "vae.strips",
            "vae.flux2",
        ]

    def test_a_pass_where_strips_do_not_run_reserves_the_whole_pass_lines(self, vae, image, latents):
        decode_context, encode_context = _context(vae, latents=latents), _context(vae)
        _decode(decode_context)
        _encode(encode_context, image)

        for context in (decode_context, encode_context):
            assert [reservation.estimator for reservation in _reservations(context)] == ["vae.flux2"]
        assert vae.decode.call_count == 1 and vae.encode.call_count == 1


class TestDecodeRounding:
    """The decoder's [-1, 1] output becomes 8-bit pixels by rounding to the nearest level. `.byte()` alone truncates:
    roughly 40% of a random bf16 decode's values came out one level dark, none brighter.

    The oracle is exact float32 rounding, taken from diffusers' image processor run on the decoder output already
    widened to float32. The node does not copy diffusers' own bf16 pipeline, which denormalizes in bf16 before widening.
    """

    @staticmethod
    def _decoder_output(dtype: torch.dtype) -> torch.Tensor:
        """Spread over and past [-1, 1], so most values fall between two levels and some are clamped."""
        generator = torch.Generator().manual_seed(0)
        return (torch.rand(1, 3, 16, 24, generator=generator) * 2.4 - 1.2).to(dtype)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16], ids=["fp32", "bf16", "fp16"])
    def test_decoded_values_round_to_the_nearest_level(self, vae, latents, dtype):
        decoded = self._decoder_output(dtype)
        expected = np.asarray(VaeImageProcessor().postprocess(decoded.float(), output_type="pil")[0])
        vae.decode = MagicMock(side_effect=lambda *_args, **_kwargs: (decoded.clone(),))

        saved = _decode(_context(vae, latents=latents))

        assert saved.shape == (16, 24, 3)
        np.testing.assert_array_equal(saved, expected)

    def test_a_value_between_two_levels_goes_to_the_nearer_one(self, vae, latents):
        # 0.6 / 2 + 0.5 = 0.8, which is level 204 exactly; 0.4 of a level either side must still be 204.
        offset = 0.4 * 2 / 255
        decoded = torch.tensor([[[[0.6 + offset, 0.6 - offset]]]]).expand(1, 3, 1, 2).contiguous()
        vae.decode = MagicMock(side_effect=lambda *_args, **_kwargs: (decoded.clone(),))

        saved = _decode(_context(vae, latents=latents))

        np.testing.assert_array_equal(saved, np.full((1, 2, 3), 204, dtype=np.uint8))
