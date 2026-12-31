"""Shared fixtures for invocation tests."""

from collections.abc import Callable, Iterator
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from diffusers.models.autoencoders.autoencoder_kl import AutoencoderKL

from invokeai.app.services.shared.invocation_context import ModelsInterface
from invokeai.backend.model_manager.load.model_cache.model_cache import ModelCache
from invokeai.backend.working_memory.estimate import WorkingMemoryEstimate, WorkingMemoryTerm
from tests.fixtures.vae_handles import caches, vae_on, windows_nvidia_card  # noqa: F401  (fixtures)


def _build_flux_shaped_vae() -> AutoencoderKL:
    """A real `AutoencoderKL` with the FLUX.1 VAE's *shape* and almost none of its weight.

    8059 parameters against 84 million, built in ~6 ms, and it decodes an 8x8 latent in ~7 ms —
    but it is the genuine class, so the properties these tests are about are the real ones rather
    than a mock's:

    * four blocks, hence the same 8x spatial compression, which is what `diffusers_latent_tile`
      computes its geometry from;
    * `tile_overlap_factor`, `tile_sample_min_size`, `tile_latent_min_size` and `use_tiling` as
      instance attributes the tiling scope actually reads and restores;
    * `latent_channels`, `scaling_factor` and `shift_factor`, which is what `is_flux_family_vae`
      reads -- the class alone no longer says which latent space a VAE encodes into;
    * a working `tiled_decode`/`tiled_encode`, so a cell can assert the assembled shape rather
      than only that a flag was set.

    A `MagicMock(spec=AutoencoderKL)` cannot stand in for it: `tile_overlap_factor` is set in
    `__init__`, so it is not on the class and a spec'd mock does not have it at all — the tiling
    scope would raise `AttributeError` on a double that looked correct.
    """
    return AutoencoderKL(
        in_channels=3,
        out_channels=3,
        down_block_types=("DownEncoderBlock2D",) * 4,
        up_block_types=("UpDecoderBlock2D",) * 4,
        block_out_channels=(4, 4, 4, 4),
        layers_per_block=1,
        latent_channels=16,
        norm_num_groups=2,
        sample_size=64,
        scaling_factor=0.3611,
        shift_factor=0.1159,
        use_quant_conv=False,
        use_post_quant_conv=False,
    )


@pytest.fixture
def flux_shaped_vae() -> Callable[[], AutoencoderKL]:
    """Factory, not an instance: a test that needs two independent VAEs should not share one."""
    return _build_flux_shaped_vae


def _fail_first_decode(vae: AutoencoderKL, error: Exception | None = None) -> None:
    decode = vae.decode.side_effect
    calls: list[None] = []

    def fail_then_succeed(*args, **kwargs):
        calls.append(None)
        result = decode(*args, **kwargs)
        if len(calls) == 1:
            raise error or torch.cuda.OutOfMemoryError("CUDA out of memory")
        return result

    vae.decode.side_effect = fail_then_succeed


@pytest.fixture
def fail_first_decode() -> Callable[..., None]:
    """Makes the first call of a VAE's mocked `decode` run out of memory (or raise the given error) after it did what
    the mock does; later calls return as before."""
    return _fail_first_decode


def _fixed_working_memory(reservation_bytes: int) -> WorkingMemoryEstimate:
    return WorkingMemoryEstimate(
        estimator="test.fixed",
        version=1,
        features={},
        terms=(WorkingMemoryTerm("fixed", reservation_bytes, included=True),),
        source="test",
    )


@pytest.fixture
def fixed_working_memory() -> Callable[[int], WorkingMemoryEstimate]:
    """An estimate that reserves exactly the given bytes, for a node whose estimator a test patches out."""
    return _fixed_working_memory


@pytest.fixture
def uncached_model_context() -> Iterator[MagicMock]:
    """Exercise uncached construction through the real worker cache, with model records and files supplied by tests."""
    cache = ModelCache(
        execution_device_working_mem_gb=0,
        enable_partial_loading=False,
        keep_ram_copy_of_weights=True,
        execution_device="cpu",
        storage_device="cpu",
    )
    context = MagicMock()
    context.cache = cache
    services = SimpleNamespace(
        model_manager=SimpleNamespace(load=SimpleNamespace(ram_cache=cache)), logger=context.logger
    )
    models = ModelsInterface(services=services, data=None, util=context.util)
    context.models = models
    context.models.get_absolute_path = MagicMock()
    context.models.get_config = MagicMock()
    context.models.load = MagicMock()
    try:
        yield context
    finally:
        cache.shutdown()
