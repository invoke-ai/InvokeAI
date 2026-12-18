"""Tiling on the FLUX.1 latents-to-image node: the two ways to ask for it, and the OOM fallback.

The node gained `tiled`/`tile_size` when the FLUX.1 VAE became a diffusers `AutoencoderKL`; before
that the app config switch was the only way to reach a tiled decode here, because the node had no
fields and adding them to the hand-rolled class would not have bought the encode side anything.
Both routes are covered, because they are wired separately and either can rot on its own.

The VAE is a real, tiny `AutoencoderKL` (see `conftest.flux_shaped_vae`) rather than a mock, so
`scoped_vae_tiling` runs its genuine state machine and the assertions are about tiling state that
actually existed rather than about calls that were recorded.
"""

from unittest.mock import MagicMock, patch

import pytest
import torch

from invokeai.app.invocations.vae.flux_vae_decode import FluxVaeDecodeInvocation
from invokeai.backend.util.vae_tiling_scope import DEFAULT_TILE_SAMPLE_MIN_SIZE
from invokeai.backend.util.vae_working_memory import VAE_PRETILE_VRAM_FRACTION, estimate_vae_working_memory_flux

PRETILE = "invokeai.backend.util.vae_working_memory.should_pretile_vae_decode"


def _build_decode_mocks(vae, latents: torch.Tensor, decoded: torch.Tensor, force_tiled_decode: bool = False):
    """Wire FluxVaeDecodeInvocation.invoke to run end-to-end on CPU against a real tiny VAE.

    `decode` is replaced so the test controls the result and can raise, and so the tiling state at
    the moment of the call can be recorded -- that is the thing under test, and it is restored by
    the time `invoke` returns.
    """
    tiling_state: list[dict] = []

    def record_and_return(latents_arg, return_dict=True):
        tiling_state.append(
            {
                "use_tiling": vae.use_tiling,
                "tile_sample_min_size": vae.tile_sample_min_size,
                "tile_latent_min_size": vae.tile_latent_min_size,
            }
        )
        return (decoded,) if return_dict is False else MagicMock(sample=decoded)

    vae.decode = MagicMock(side_effect=record_and_return)

    vae_info = MagicMock()
    vae_info.model = vae
    vae_info.compute_device = torch.device("cpu")
    vae_info.untiled_pass_limit_bytes.return_value = None  # a CPU VAE has no device limit
    cm = MagicMock()
    cm.__enter__ = MagicMock(return_value=(None, vae))
    cm.__exit__ = MagicMock(return_value=None)
    vae_info.model_on_device.return_value = cm

    context = MagicMock()
    context.models.load.return_value = vae_info
    context.tensors.load.return_value = latents
    # A bare MagicMock config would read as truthy and silently tile everything.
    context.config.get.return_value.force_tiled_decode = force_tiled_decode
    image_dto = MagicMock()
    image_dto.image_name = "test.png"
    image_dto.width = decoded.shape[-1]
    image_dto.height = decoded.shape[-2]
    context.images.save.return_value = image_dto
    return vae_info, context, tiling_state


def _build_invocation(tiled: bool = False, tile_size: int = 0) -> FluxVaeDecodeInvocation:
    return FluxVaeDecodeInvocation.model_construct(
        latents=MagicMock(latents_name="test_latents"),
        vae=MagicMock(vae=MagicMock()),
        tiled=tiled,
        tile_size=tile_size,
    )


class TestAskingForTiling:
    def test_the_default_decodes_untiled(self, flux_shaped_vae):
        vae = flux_shaped_vae()
        _, context, state = _build_decode_mocks(vae, torch.zeros(1, 16, 64, 64), torch.zeros(1, 3, 512, 512))
        _build_invocation().invoke(context)
        assert state == [{"use_tiling": False, "tile_sample_min_size": 64, "tile_latent_min_size": 8}]

    def test_the_node_field_reaches_the_tiled_path(self, flux_shaped_vae):
        vae = flux_shaped_vae()
        _, context, state = _build_decode_mocks(vae, torch.zeros(1, 16, 64, 64), torch.zeros(1, 3, 512, 512))
        _build_invocation(tiled=True, tile_size=256).invoke(context)
        assert state[0]["use_tiling"] is True
        assert state[0]["tile_sample_min_size"] == 256

    def test_a_batch_of_latents_decodes_and_is_priced_as_its_first_sample(self, flux_shaped_vae):
        """The node returns the first image only, so the VAE and the estimate see one sample, not the whole batch."""
        path = "invokeai.app.invocations.vae.flux_vae_decode.estimate_vae_working_memory_flux"
        vae = flux_shaped_vae()
        batch = torch.cat([torch.zeros(1, 16, 64, 64), torch.ones(1, 16, 64, 64)])
        _, context, _ = _build_decode_mocks(vae, batch, torch.zeros(1, 3, 512, 512))
        with patch(path, wraps=estimate_vae_working_memory_flux) as estimate:
            _build_invocation(tiled=True, tile_size=256).invoke(context)

        assert estimate.call_args.kwargs["image_tensor"].shape[0] == 1
        decoded_input = vae.decode.call_args.args[0]
        assert decoded_input.shape[0] == 1
        assert torch.allclose(decoded_input, (batch[:1] / vae.config.scaling_factor) + (vae.config.shift_factor or 0.0))

    def test_the_config_flag_reaches_the_tiled_path(self, flux_shaped_vae):
        vae = flux_shaped_vae()
        _, context, state = _build_decode_mocks(
            vae, torch.zeros(1, 16, 66, 98), torch.zeros(1, 3, 528, 784), force_tiled_decode=True
        )
        _build_invocation().invoke(context)
        assert state[0]["use_tiling"] is True
        # 0 is the "model default" sentinel, which resolves to the shipped tile.
        assert state[0]["tile_sample_min_size"] == DEFAULT_TILE_SAMPLE_MIN_SIZE

    def test_the_tiling_state_is_restored_afterwards(self, flux_shaped_vae):
        """The VAE belongs to the model cache; a tiled decode must not leave the next one tiled."""
        vae = flux_shaped_vae()
        _, context, _ = _build_decode_mocks(vae, torch.zeros(1, 16, 64, 64), torch.zeros(1, 3, 512, 512))
        before = (vae.use_tiling, vae.tile_sample_min_size, vae.tile_latent_min_size)
        _build_invocation(tiled=True, tile_size=256).invoke(context)
        assert (vae.use_tiling, vae.tile_sample_min_size, vae.tile_latent_min_size) == before

    @pytest.mark.parametrize(
        "tiled,force_tiled_decode,expected_tile_size",
        [(False, False, None), (True, False, 256), (False, True, 0)],
    )
    def test_the_reservation_matches_the_decode_that_will_run(
        self, flux_shaped_vae, fixed_working_memory, tiled, force_tiled_decode, expected_tile_size
    ):
        """A tiled decode reserved for a single pass is the OOM the retry exists to avoid, and an
        untiled decode reserved for a tile evicts models it did not need to."""
        path = "invokeai.app.invocations.vae.flux_vae_decode.estimate_vae_working_memory_flux"
        vae = flux_shaped_vae()
        vae_info, context, _ = _build_decode_mocks(
            vae, torch.zeros(1, 16, 64, 64), torch.zeros(1, 3, 512, 512), force_tiled_decode=force_tiled_decode
        )
        estimated = fixed_working_memory(1024)
        with patch(path, return_value=estimated) as estimate:
            _build_invocation(tiled=tiled, tile_size=256 if tiled else 0).invoke(context)
        assert estimate.call_args.kwargs["tile_size"] == expected_tile_size
        vae_info.model_on_device.assert_called_once_with(working_memory=estimated)

    @pytest.mark.parametrize("auto", [True, False], ids=["auto-tiled-decode-on", "auto-tiled-decode-off"])
    def test_a_decode_too_large_for_its_gpu_is_tiled_up_front_unless_switched_off(
        self, auto, flux_shaped_vae, fixed_working_memory
    ):
        """On Windows an allocation that does not fit is paged rather than refused, so the OOM retry never fires and
        the decision has to be made from the estimate alone."""
        module = "invokeai.app.invocations.vae.flux_vae_decode"
        vae_info, context, tiling_state = _build_decode_mocks(
            flux_shaped_vae(), torch.zeros(1, 16, 64, 64), torch.zeros(1, 3, 512, 512)
        )
        context.config.get.return_value.auto_tiled_decode = auto
        vae_info.untiled_pass_limit_bytes.return_value = 10 * 2**30
        vae_info.pass_limit_after_lock_bytes.return_value = None
        untiled, tiled = fixed_working_memory(20 * 2**30), fixed_working_memory(2 * 2**30)
        with patch(f"{module}.estimate_vae_working_memory_flux", side_effect=[untiled, tiled]) as estimate:
            _build_invocation().invoke(context)

        if auto:
            vae_info.untiled_pass_limit_bytes.assert_called_once_with(
                untiled.reservation_bytes, VAE_PRETILE_VRAM_FRACTION
            )
            assert estimate.call_args.kwargs["tile_size"] == 0
            vae_info.model_on_device.assert_called_once_with(working_memory=tiled)
            assert tiling_state[0]["use_tiling"] is True
            assert tiling_state[0]["tile_sample_min_size"] == DEFAULT_TILE_SAMPLE_MIN_SIZE
        else:
            vae_info.model_on_device.assert_called_once_with(working_memory=untiled)
            assert tiling_state[0]["use_tiling"] is False

    @pytest.mark.parametrize(
        ("after_lock_gib", "tile_sample_min_size"),
        [(7, 384), (4, DEFAULT_TILE_SAMPLE_MIN_SIZE)],
        ids=["the-saved-field-first", "the-default-size"],
    )
    def test_a_decode_the_lock_left_less_room_for_than_it_needs_runs_in_the_tiles_the_plan_picks_at_that_limit(
        self, after_lock_gib, tile_sample_min_size, flux_shaped_vae, fixed_working_memory
    ):
        """One pass fits the room the plan counted (25 GiB for 20), and the lock reserves it. After the lock the pass
        runs as the plan would have chosen at that room: in the saved field's tiles (6 GiB) where they fit, else in the
        default size (2 GiB). Where it still fits, or there is no reading, it stays: see the plan's unit tests."""
        module = "invokeai.app.invocations.vae.flux_vae_decode"
        vae_info, context, tiling_state = _build_decode_mocks(
            flux_shaped_vae(), torch.zeros(1, 16, 64, 64), torch.zeros(1, 3, 512, 512)
        )
        context.config.get.return_value.auto_tiled_decode = True
        vae_info.untiled_pass_limit_bytes.return_value = 25 * 2**30
        vae_info.pass_limit_after_lock_bytes.return_value = after_lock_gib * 2**30
        estimates = {size: fixed_working_memory(gib * 2**30) for size, gib in {None: 20, 384: 6, 0: 2}.items()}
        with patch(f"{module}.estimate_vae_working_memory_flux", side_effect=lambda **kw: estimates[kw["tile_size"]]):
            _build_invocation(tile_size=384).invoke(context)

        vae_info.pass_limit_after_lock_bytes.assert_called_once_with(VAE_PRETILE_VRAM_FRACTION)
        vae_info.model_on_device.assert_called_once_with(working_memory=estimates[None])
        assert tiling_state[0]["use_tiling"] is True
        assert tiling_state[0]["tile_sample_min_size"] == tile_sample_min_size

    def test_a_saved_tile_size_that_covers_the_frame_does_not_stop_the_up_front_tiling(self, flux_shaped_vae):
        """`tiled` off, a saved field of 1024 and a 1024x1024 image: tiles of that size are the whole frame, one pass
        that reserves the same. The auto-tiled decode runs at the default tile size instead and reserves less."""
        vae = flux_shaped_vae()
        latents = torch.zeros(1, 16, 128, 128)
        vae_info, context, tiling_state = _build_decode_mocks(vae, latents, torch.zeros(1, 3, 1024, 1024))
        context.config.get.return_value.auto_tiled_decode = True
        with patch(PRETILE, return_value=True):
            _build_invocation(tile_size=1024).invoke(context)

        def reservation(tile_size):
            return estimate_vae_working_memory_flux(
                operation="decode", image_tensor=latents, vae=vae, tile_size=tile_size, device=torch.device("cpu")
            )

        assert tiling_state[0]["use_tiling"] is True
        assert tiling_state[0]["tile_sample_min_size"] == DEFAULT_TILE_SAMPLE_MIN_SIZE
        vae_info.model_on_device.assert_called_once_with(working_memory=reservation(0))
        assert reservation(0).reservation_bytes < reservation(None).reservation_bytes

    @pytest.mark.parametrize("tiled", [False, True], ids=["saved-field", "requested"])
    def test_an_oom_in_a_pass_whose_tile_covers_the_frame_is_retried_tiled(
        self, flux_shaped_vae, fail_first_decode, tiled
    ):
        """1024px tiles on a 528x784 image are one pass. It stays one where the up-front check refused it, as 512px
        tiles reserve more (4.61 GiB against 3.50); its out-of-memory error is still retried in them."""
        vae = flux_shaped_vae()
        latents = torch.zeros(1, 16, 66, 98)
        vae_info, context, tiling_state = _build_decode_mocks(vae, latents, torch.zeros(1, 3, 528, 784))
        context.config.get.return_value.auto_tiled_decode = True
        fail_first_decode(vae)
        with patch(PRETILE, return_value=True):
            _build_invocation(tiled=tiled, tile_size=1024).invoke(context)

        untiled = estimate_vae_working_memory_flux(
            operation="decode", image_tensor=latents, vae=vae, tile_size=None, device=torch.device("cpu")
        )
        vae_info.model_on_device.assert_called_once_with(working_memory=untiled)
        assert [call["use_tiling"] for call in tiling_state] == [False, True]
        assert tiling_state[1]["tile_sample_min_size"] == DEFAULT_TILE_SAMPLE_MIN_SIZE

    def test_an_oom_in_up_front_tiles_of_a_saved_size_is_retried_in_default_tiles(
        self, flux_shaped_vae, fail_first_decode
    ):
        """`tiled` is off, so nobody asked for the 768px tiles the up-front check took from the field: an out-of-memory
        error in them is not final while 512px tiles need less."""
        vae = flux_shaped_vae()
        latents = torch.zeros(1, 16, 128, 128)
        _, context, tiling_state = _build_decode_mocks(vae, latents, torch.zeros(1, 3, 1024, 1024))
        context.config.get.return_value.auto_tiled_decode = True
        fail_first_decode(vae)
        with patch(PRETILE, return_value=True):
            _build_invocation(tile_size=768).invoke(context)

        assert [(call["use_tiling"], call["tile_sample_min_size"]) for call in tiling_state] == [
            (True, 768),
            (True, DEFAULT_TILE_SAMPLE_MIN_SIZE),
        ]


class TestOomFallback:
    def test_an_untiled_oom_retries_once_tiled_and_says_so(self, flux_shaped_vae, fail_first_decode):
        vae = flux_shaped_vae()
        decoded = torch.zeros(1, 3, 512, 512)
        _, context, state = _build_decode_mocks(vae, torch.zeros(1, 16, 64, 64), decoded)
        fail_first_decode(vae)

        result = _build_invocation().invoke(context)

        assert vae.decode.call_count == 2
        assert state[0]["use_tiling"] is False
        assert state[1]["use_tiling"] is True
        # The retry takes noticeably longer than the failed attempt; the user is told why.
        context.util.signal_progress.assert_any_call("VAE decode ran out of memory, retrying tiled")
        assert result.width == 512

    def test_an_oom_while_already_tiled_reraises(self, flux_shaped_vae):
        vae = flux_shaped_vae()
        _, context, _ = _build_decode_mocks(
            vae, torch.zeros(1, 16, 66, 98), torch.zeros(1, 3, 528, 784), force_tiled_decode=True
        )
        vae.decode = MagicMock(side_effect=torch.cuda.OutOfMemoryError("CUDA out of memory"))

        with pytest.raises(torch.cuda.OutOfMemoryError):
            _build_invocation().invoke(context)

        assert vae.decode.call_count == 1
