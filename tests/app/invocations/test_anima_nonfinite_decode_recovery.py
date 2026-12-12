"""Tests for AnimaLatentsToImageInvocation._recover_nonfinite_decode's gating and retry logic.

The method is exercised directly (it reads nothing from ``self``), with a scripted stub VAE
and a plain-logger context, so the tests cover exactly the shipped decision tree: the
short-circuits for upstream/weight corruption, the retry ordering, which tensor is returned,
and the never-raise backstop.
"""

import logging
import math
from types import SimpleNamespace

import pytest
import torch

import invokeai.app.invocations.vae.anima_latents_to_image as anima_l2i
from invokeai.app.invocations.vae.anima_latents_to_image import AnimaLatentsToImageInvocation
from invokeai.backend.util.device_pool import GENERATION_DEVICE_POOL
from invokeai.backend.util.devices import EmptyCacheOutcome, TorchDevice, install_peer_aware_empty_cache


class _StubWanVae(torch.nn.Module):
    """A minimal module whose decode() returns scripted outputs in order."""

    def __init__(self, outputs: list[torch.Tensor]):
        super().__init__()
        self.linear = torch.nn.Linear(2, 2)  # gives the weight scanner something finite to scan
        self._outputs = list(outputs)
        self.decode_calls = 0

    def decode(self, latents: torch.Tensor, return_dict: bool = True):
        self.decode_calls += 1
        return (self._outputs.pop(0),)


def _ctx():
    return SimpleNamespace(logger=logging.getLogger("test_anima_nonfinite_decode_recovery"))


def _nan_image() -> torch.Tensor:
    t = torch.zeros(1, 3, 1, 4, 4)
    t[0, 0, 0, 0, 0] = math.nan
    return t


_LATENTS = torch.zeros(1, 16, 1, 2, 2)


def _recover(vae, decoded, latents_finite):
    # model_construct() skips pydantic validation; the method reads none of the input fields.
    invocation = AnimaLatentsToImageInvocation.model_construct()
    return invocation._recover_nonfinite_decode(_ctx(), vae, _LATENTS, decoded, latents_finite)


def test_nonfinite_latents_short_circuit_no_retry():
    vae = _StubWanVae([])
    decoded = _nan_image()
    out = _recover(vae, decoded, latents_finite=False)
    assert out is decoded
    assert vae.decode_calls == 0


def test_corrupt_weights_short_circuit_no_retry():
    vae = _StubWanVae([])
    vae.linear.weight.data[0, 0] = math.nan
    decoded = _nan_image()
    out = _recover(vae, decoded, latents_finite=True)
    assert out is decoded
    assert vae.decode_calls == 0


@pytest.fixture
def cuda_releases(monkeypatch):
    releases = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: releases.append("released"))
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    monkeypatch.setattr("invokeai.backend.util.devices._xpu_is_available", lambda: False)
    return releases


def test_plain_retry_heals(cuda_releases):
    good = torch.zeros(1, 3, 1, 4, 4)
    vae = _StubWanVae([good])
    out = _recover(vae, _nan_image(), latents_finite=True)
    assert out is good
    assert vae.decode_calls == 1
    assert not cuda_releases


@pytest.mark.parametrize("wrapped", [False, True])
def test_forced_empty_cache_retry_heals(cuda_releases, wrapped):
    if wrapped:
        install_peer_aware_empty_cache()
    good = torch.zeros(1, 3, 1, 4, 4)
    vae = _StubWanVae([_nan_image(), good])
    before = TorchDevice.release_epoch()
    peer = torch.device("cuda:1")
    GENERATION_DEVICE_POOL.reset()
    GENERATION_DEVICE_POOL.set_generation_devices([torch.device("cuda:0"), peer])
    GENERATION_DEVICE_POOL.acquire_session(peer)
    try:
        if wrapped:
            torch.cuda.empty_cache()
            assert not cuda_releases
        out = _recover(vae, _nan_image(), latents_finite=True)
    finally:
        GENERATION_DEVICE_POOL.release_session(peer)
        GENERATION_DEVICE_POOL.reset()
    TorchDevice.flush_deferred_empty_cache()
    assert out is good
    assert vae.decode_calls == 2
    assert cuda_releases == ["released"]
    assert TorchDevice.release_epoch() == before + 1


def test_unrecoverable_returns_last_retry(cuda_releases):
    still_bad = _nan_image()
    vae = _StubWanVae([_nan_image(), still_bad])
    out = _recover(vae, _nan_image(), latents_finite=True)
    assert out is still_bad
    assert vae.decode_calls == 2


def test_refused_recovery_flush_preserves_a_peers_deferred_release(monkeypatch, cuda_releases):
    busy = True
    releases = []

    def release():
        releases.append("attempt")
        if busy:
            raise RuntimeError("device refused to release allocator blocks")

    monkeypatch.setattr(torch.cuda, "empty_cache", release)
    monkeypatch.setattr(TorchDevice, "_another_generation_device_busy", lambda: busy)
    assert TorchDevice.empty_cache() is EmptyCacheOutcome.DEFERRED
    before = TorchDevice.release_epoch()
    vae = _StubWanVae([_nan_image()])
    decoded = _nan_image()
    assert _recover(vae, decoded, latents_finite=True) is decoded
    assert vae.decode_calls == 1
    assert releases == ["attempt"]
    assert TorchDevice.release_epoch() == before

    busy = False
    TorchDevice.flush_deferred_empty_cache()
    assert releases == ["attempt", "attempt"]
    assert TorchDevice.release_epoch() == before + 1


def test_retry_runtime_error_returns_original_decode(cuda_releases):
    class _RaisingVae(_StubWanVae):
        def decode(self, latents, return_dict=True):
            self.decode_calls += 1
            raise RuntimeError("HIP error: out of memory")

    vae = _RaisingVae([])
    decoded = _nan_image()
    out = _recover(vae, decoded, latents_finite=True)
    assert out is decoded


def test_triage_failure_backstop_returns_original_decode(monkeypatch):
    """The never-raise contract: even the triage machinery blowing up (any exception type)
    must fall back to returning the corrupt decode, not fail the generation."""

    def boom(*args, **kwargs):
        raise TypeError("wrapper subclass without isfinite")

    monkeypatch.setattr(anima_l2i, "scan_module_for_nonfinite_weights", boom)
    vae = _StubWanVae([])
    decoded = _nan_image()
    out = _recover(vae, decoded, latents_finite=True)
    assert out is decoded
    assert vae.decode_calls == 0
