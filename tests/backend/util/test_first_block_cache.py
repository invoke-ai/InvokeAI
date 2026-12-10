import threading
from typing import Any

import pytest
import torch

from invokeai.backend.flux.custom_block_processor import (
    CustomDoubleStreamBlockProcessor,
    CustomSingleStreamBlockProcessor,
)
from invokeai.backend.flux.extensions.regional_prompting_extension import RegionalPromptingExtension
from invokeai.backend.flux.model import Flux, FluxParams
from invokeai.backend.flux.text_conditioning import FluxTextConditioning
from invokeai.backend.util.first_block_cache import (
    FirstBlockCacheState,
    first_block_cache_branch,
    first_block_cache_scope,
    get_active_first_block_cache,
    get_first_block_cache_threshold,
    set_first_block_cache_threshold,
)


def _make_tiny_flux() -> Flux:
    torch.manual_seed(0)
    model = Flux(
        FluxParams(
            in_channels=8,
            out_channels=8,
            vec_in_dim=8,
            context_in_dim=8,
            hidden_size=12,
            mlp_ratio=1.0,
            num_heads=2,
            depth=3,
            depth_single_blocks=2,
            axes_dim=[2, 2, 2],
            theta=10000,
            qkv_bias=True,
            guidance_embed=True,
        )
    )
    model.eval()
    return model


def _make_flux_inputs(
    seed: int = 1,
    img_seq_len: int = 4,
    txt_seq_len: int = 3,
    timestep: float = 0.5,
) -> dict[str, Any]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    img = torch.randn((1, img_seq_len, 8), generator=gen, dtype=torch.float32)
    img_ids = torch.zeros((1, img_seq_len, 3), dtype=torch.float32)
    txt = torch.randn((1, txt_seq_len, 8), generator=gen, dtype=torch.float32)
    txt_ids = torch.zeros((1, txt_seq_len, 3), dtype=torch.float32)
    y = torch.randn((1, 8), generator=gen, dtype=torch.float32)
    timesteps = torch.tensor([timestep], dtype=torch.float32)
    guidance = torch.tensor([3.5], dtype=torch.float32)
    regional = RegionalPromptingExtension.from_text_conditioning(
        text_conditioning=[FluxTextConditioning(t5_embeddings=txt, clip_embeddings=y, mask=None)],
        redux_conditioning=[],
        img_seq_len=img_seq_len,
    )
    return {
        "img": img,
        "img_ids": img_ids,
        "txt": txt,
        "txt_ids": txt_ids,
        "timesteps": timesteps,
        "y": y,
        "guidance": guidance,
        "controlnet_double_block_residuals": None,
        "controlnet_single_block_residuals": None,
        "ip_adapter_extensions": [],
        "regional_prompting_extension": regional,
    }


def _spy_block_calls(monkeypatch: pytest.MonkeyPatch) -> tuple[list[int], list[int]]:
    double_calls: list[int] = []
    single_calls: list[int] = []

    orig_double = CustomDoubleStreamBlockProcessor.custom_double_block_forward
    orig_single = CustomSingleStreamBlockProcessor.custom_single_block_forward

    def spy_double(*args: Any, **kwargs: Any) -> Any:
        double_calls.append(kwargs["block_index"])
        return orig_double(*args, **kwargs)

    def spy_single(*args: Any, **kwargs: Any) -> Any:
        single_calls.append(kwargs["block_index"])
        return orig_single(*args, **kwargs)

    monkeypatch.setattr(CustomDoubleStreamBlockProcessor, "custom_double_block_forward", staticmethod(spy_double))
    monkeypatch.setattr(CustomSingleStreamBlockProcessor, "custom_single_block_forward", staticmethod(spy_single))
    return double_calls, single_calls


def test_disabled_scope_yields_none_and_flux_output_is_bitwise_identical() -> None:
    model = _make_tiny_flux()
    inputs = _make_flux_inputs(seed=7)

    with torch.no_grad():
        uncached = model(**inputs, timestep_index=1, total_num_timesteps=4)
        with first_block_cache_scope(threshold=0.0) as fbcache:
            assert fbcache is None
            assert get_active_first_block_cache() is None
            disabled_out = model(**inputs, timestep_index=1, total_num_timesteps=4)

    assert torch.equal(uncached, disabled_out)


def test_threshold_override_roundtrip() -> None:
    set_first_block_cache_threshold(0.15)
    try:
        assert get_first_block_cache_threshold() == pytest.approx(0.15)
        with first_block_cache_scope() as fbcache:
            assert fbcache is not None
            assert fbcache.threshold == pytest.approx(0.15)
    finally:
        set_first_block_cache_threshold(None)

    assert get_active_first_block_cache() is None


def test_first_and_final_step_never_skip_even_with_identical_residuals(monkeypatch: pytest.MonkeyPatch) -> None:
    # Unit check on FirstBlockCacheState directly
    state = FirstBlockCacheState(threshold=0.5, max_consecutive_skips=2)
    residual = torch.ones((1, 4, 12), dtype=torch.float32)
    remaining = torch.full((1, 4, 12), 2.0, dtype=torch.float32)
    state.update(residual, remaining)

    assert state.can_use_cache(step_index=0, total_steps=4, first_block_residual=residual) is None
    assert state.can_use_cache(step_index=3, total_steps=4, first_block_residual=residual) is None
    assert state.steps_skipped == 0

    # End-to-end check on Flux.forward with identical inputs across steps 0, 1, 2 (total=3)
    model = _make_tiny_flux()
    inputs = _make_flux_inputs(seed=11)
    double_calls, single_calls = _spy_block_calls(monkeypatch)

    with torch.no_grad(), first_block_cache_scope(threshold=0.5, max_consecutive_skips=2) as fbcache:
        assert fbcache is not None
        model(**inputs, timestep_index=0, total_num_timesteps=3)
        model(**inputs, timestep_index=1, total_num_timesteps=3)
        model(**inputs, timestep_index=2, total_num_timesteps=3)

    assert fbcache.steps_computed == 2
    assert fbcache.steps_skipped == 1
    # Block 0 runs on all 3 steps; blocks 1 & 2 and single blocks run only on steps 0 and 2.
    assert double_calls.count(0) == 3
    assert double_calls.count(1) == 2
    assert double_calls.count(2) == 2
    assert single_calls.count(0) == 2
    assert single_calls.count(1) == 2


def test_intermediate_step_hits_cache_and_skips_remaining_blocks(monkeypatch: pytest.MonkeyPatch) -> None:
    model = _make_tiny_flux()
    inputs_step0 = _make_flux_inputs(seed=21, timestep=0.8)
    # Tiny perturbation so first-block residual stays well within threshold.
    inputs_step1 = {
        **inputs_step0,
        "img": inputs_step0["img"] + 1e-4,
        "timesteps": torch.tensor([0.799], dtype=torch.float32),
    }
    double_calls, single_calls = _spy_block_calls(monkeypatch)

    with torch.no_grad(), first_block_cache_scope(threshold=0.1, max_consecutive_skips=2) as fbcache:
        assert fbcache is not None
        out0 = model(**inputs_step0, timestep_index=0, total_num_timesteps=4)
        out1 = model(**inputs_step1, timestep_index=1, total_num_timesteps=4)

    assert out0.shape == inputs_step0["img"].shape
    assert out1.shape == inputs_step1["img"].shape
    assert torch.isfinite(out1).all()
    assert fbcache.steps_computed == 1
    assert fbcache.steps_skipped == 1
    assert double_calls == [0, 1, 2, 0]
    assert single_calls == [0, 1]


def test_intermediate_step_above_threshold_recomputes_and_updates_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    model = _make_tiny_flux()
    inputs_step0 = _make_flux_inputs(seed=31, timestep=0.9)
    inputs_step1 = _make_flux_inputs(seed=99, timestep=0.5)
    double_calls, single_calls = _spy_block_calls(monkeypatch)

    with torch.no_grad(), first_block_cache_scope(threshold=0.05, max_consecutive_skips=2) as fbcache:
        assert fbcache is not None
        model(**inputs_step0, timestep_index=0, total_num_timesteps=5)
        model(**inputs_step1, timestep_index=1, total_num_timesteps=5)
        assert fbcache.steps_computed == 2
        assert fbcache.steps_skipped == 0
        # Step 2 matches step 1, so it should hit the refreshed cache.
        model(**inputs_step1, timestep_index=2, total_num_timesteps=5)

    assert fbcache.steps_computed == 2
    assert fbcache.steps_skipped == 1
    assert double_calls == [0, 1, 2, 0, 1, 2, 0]
    assert single_calls == [0, 1, 0, 1]


def test_max_consecutive_skips_forces_recomputation(monkeypatch: pytest.MonkeyPatch) -> None:
    model = _make_tiny_flux()
    inputs = _make_flux_inputs(seed=41)
    double_calls, single_calls = _spy_block_calls(monkeypatch)

    with torch.no_grad(), first_block_cache_scope(threshold=0.5, max_consecutive_skips=2) as fbcache:
        assert fbcache is not None
        # 6 steps: 0=compute, 1=skip, 2=skip, 3=compute(forced), 4=skip, 5=compute(final)
        for step in range(6):
            model(**inputs, timestep_index=step, total_num_timesteps=6)

    assert fbcache.steps_computed == 3
    assert fbcache.steps_skipped == 3
    assert double_calls.count(0) == 6
    assert double_calls.count(1) == 3
    assert double_calls.count(2) == 3
    assert single_calls.count(0) == 3
    assert single_calls.count(1) == 3


def test_shape_and_dtype_mismatch_safely_falls_back_to_recomputation(monkeypatch: pytest.MonkeyPatch) -> None:
    state = FirstBlockCacheState(threshold=0.5, max_consecutive_skips=2)
    res_a = torch.ones((1, 4, 12), dtype=torch.float32)
    rem_a = torch.ones((1, 4, 12), dtype=torch.float32)
    state.update(res_a, rem_a)

    # Shape mismatch
    res_diff_shape = torch.ones((1, 6, 12), dtype=torch.float32)
    assert state.can_use_cache(step_index=1, total_steps=4, first_block_residual=res_diff_shape) is None

    # Dtype mismatch
    res_diff_dtype = torch.ones((1, 4, 12), dtype=torch.float64)
    assert state.can_use_cache(step_index=1, total_steps=4, first_block_residual=res_diff_dtype) is None

    # End-to-end Flux.forward with changing sequence length
    model = _make_tiny_flux()
    inputs_len4 = _make_flux_inputs(seed=51, img_seq_len=4)
    inputs_len6 = _make_flux_inputs(seed=51, img_seq_len=6)
    double_calls, single_calls = _spy_block_calls(monkeypatch)

    with torch.no_grad(), first_block_cache_scope(threshold=0.5, max_consecutive_skips=2) as fbcache:
        assert fbcache is not None
        out0 = model(**inputs_len4, timestep_index=0, total_num_timesteps=4)
        out1 = model(**inputs_len6, timestep_index=1, total_num_timesteps=4)

    assert out0.shape == (1, 4, 8)
    assert out1.shape == (1, 6, 8)
    assert fbcache.steps_computed == 2
    assert fbcache.steps_skipped == 0
    assert double_calls == [0, 1, 2, 0, 1, 2]
    assert single_calls == [0, 1, 0, 1]


def test_exception_inside_scope_restores_contextvar_and_clears_cached_tensors() -> None:
    captured_state: FirstBlockCacheState | None = None

    with pytest.raises(RuntimeError, match="simulated cancellation"):
        with first_block_cache_scope(threshold=0.2) as fbcache:
            assert fbcache is not None
            captured_state = fbcache
            assert get_active_first_block_cache() is fbcache
            fbcache.update(
                torch.ones((1, 4, 12), dtype=torch.float32),
                torch.ones((1, 4, 12), dtype=torch.float32),
                step_index=0,
            )
            assert "default" in fbcache._branches
            assert fbcache._branches["default"].prev_first_residual is not None
            assert fbcache._branches["default"].cached_remaining_residual is not None
            raise RuntimeError("simulated cancellation")

    assert captured_state is not None
    assert get_active_first_block_cache() is None
    assert captured_state._branches == {}


def test_flux_bypasses_fbcache_when_controlnet_or_ip_adapter_active(monkeypatch: pytest.MonkeyPatch) -> None:
    model = _make_tiny_flux()

    # 1. controlnet_double_block_residuals
    inputs_cn_double = _make_flux_inputs(seed=61)
    inputs_cn_double["controlnet_double_block_residuals"] = [
        torch.zeros((1, 4, 12), dtype=torch.float32) for _ in range(3)
    ]
    double_calls, single_calls = _spy_block_calls(monkeypatch)
    with torch.no_grad(), first_block_cache_scope(threshold=0.5) as fbcache:
        assert fbcache is not None
        model(**inputs_cn_double, timestep_index=0, total_num_timesteps=4)
        model(**inputs_cn_double, timestep_index=1, total_num_timesteps=4)
    assert fbcache.steps_computed == 0
    assert fbcache.steps_skipped == 0
    assert double_calls == [0, 1, 2, 0, 1, 2]
    assert single_calls == [0, 1, 0, 1]

    # 2. controlnet_single_block_residuals
    inputs_cn_single = _make_flux_inputs(seed=62)
    inputs_cn_single["controlnet_single_block_residuals"] = [
        torch.zeros((1, 4, 12), dtype=torch.float32) for _ in range(2)
    ]
    double_calls, single_calls = _spy_block_calls(monkeypatch)
    with torch.no_grad(), first_block_cache_scope(threshold=0.5) as fbcache:
        assert fbcache is not None
        model(**inputs_cn_single, timestep_index=0, total_num_timesteps=4)
        model(**inputs_cn_single, timestep_index=1, total_num_timesteps=4)
    assert fbcache.steps_computed == 0
    assert fbcache.steps_skipped == 0
    assert double_calls == [0, 1, 2, 0, 1, 2]
    assert single_calls == [0, 1, 0, 1]

    # 3. ip_adapter_extensions (minimal stub returning img unchanged)
    class _StubIPAdapter:
        def run_ip_adapter(self, *, img: torch.Tensor, **kwargs: Any) -> torch.Tensor:
            return img

    inputs_ipa = _make_flux_inputs(seed=63)
    inputs_ipa["ip_adapter_extensions"] = [_StubIPAdapter()]
    double_calls, single_calls = _spy_block_calls(monkeypatch)
    with torch.no_grad(), first_block_cache_scope(threshold=0.5) as fbcache:
        assert fbcache is not None
        model(**inputs_ipa, timestep_index=0, total_num_timesteps=4)
        model(**inputs_ipa, timestep_index=1, total_num_timesteps=4)
    assert fbcache.steps_computed == 0
    assert fbcache.steps_skipped == 0
    assert double_calls == [0, 1, 2, 0, 1, 2]
    assert single_calls == [0, 1, 0, 1]


def test_cfg_branches_cache_independently_without_cross_contamination(monkeypatch: pytest.MonkeyPatch) -> None:
    model = _make_tiny_flux()
    pos_inputs = _make_flux_inputs(seed=71, timestep=0.8)
    neg_inputs = _make_flux_inputs(seed=72, timestep=0.8)
    double_calls, single_calls = _spy_block_calls(monkeypatch)

    with torch.no_grad(), first_block_cache_scope(threshold=0.5, max_consecutive_skips=2) as fbcache:
        assert fbcache is not None
        # Step 0: both pos and neg compute and populate their respective branches.
        with first_block_cache_branch("pos"):
            pos_out0 = model(**pos_inputs, timestep_index=0, total_num_timesteps=4)
        with first_block_cache_branch("neg"):
            neg_out0 = model(**neg_inputs, timestep_index=0, total_num_timesteps=4)

        assert not torch.allclose(pos_out0, neg_out0)

        # Step 1: identical pos and neg inputs hit their own branch caches independently.
        with first_block_cache_branch("pos"):
            pos_out1 = model(**pos_inputs, timestep_index=1, total_num_timesteps=4)
        with first_block_cache_branch("neg"):
            neg_out1 = model(**neg_inputs, timestep_index=1, total_num_timesteps=4)

    assert torch.allclose(pos_out1, pos_out0, atol=1e-5)
    assert torch.allclose(neg_out1, neg_out0, atol=1e-5)
    assert fbcache.steps_computed == 2
    assert fbcache.steps_skipped == 2
    # Step 0 ran all blocks twice (pos + neg); step 1 ran only double_blocks[0] twice.
    assert double_calls.count(0) == 4
    assert double_calls.count(1) == 2
    assert double_calls.count(2) == 2
    assert single_calls.count(0) == 2
    assert single_calls.count(1) == 2


def test_same_branch_duplicate_timestep_index_bypasses_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    model = _make_tiny_flux()
    inputs = _make_flux_inputs(seed=81)
    double_calls, single_calls = _spy_block_calls(monkeypatch)

    with torch.no_grad(), first_block_cache_scope(threshold=0.5, max_consecutive_skips=2) as fbcache:
        assert fbcache is not None
        # Step 0 populates default branch; step 1 first eval hits cache; step 1 duplicate eval must bypass.
        model(**inputs, timestep_index=0, total_num_timesteps=4)
        model(**inputs, timestep_index=1, total_num_timesteps=4)
        model(**inputs, timestep_index=1, total_num_timesteps=4)

    assert fbcache.steps_computed == 2
    assert fbcache.steps_skipped == 1
    assert double_calls.count(0) == 3
    assert double_calls.count(1) == 2
    assert single_calls.count(0) == 2


def test_nested_zero_threshold_scope_disables_outer_scope_and_restores_on_exit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _make_tiny_flux()
    inputs = _make_flux_inputs(seed=91)
    double_calls, single_calls = _spy_block_calls(monkeypatch)

    with torch.no_grad(), first_block_cache_scope(threshold=0.5, max_consecutive_skips=2) as outer:
        assert outer is not None
        model(**inputs, timestep_index=0, total_num_timesteps=5)
        assert outer.steps_computed == 1

        with first_block_cache_scope(threshold=0.0) as inner:
            assert inner is None
            assert get_active_first_block_cache() is None
            # Step 1 inside disabled nested scope must run all blocks and not touch outer counters.
            model(**inputs, timestep_index=1, total_num_timesteps=5)

        # Outer scope is restored; step 2 hits the outer cache.
        assert get_active_first_block_cache() is outer
        model(**inputs, timestep_index=2, total_num_timesteps=5)

    assert outer.steps_computed == 1
    assert outer.steps_skipped == 1
    assert double_calls.count(0) == 3
    assert double_calls.count(1) == 2
    assert single_calls.count(0) == 2


def test_concurrent_threads_have_isolated_fbcache_scopes() -> None:
    barrier = threading.Barrier(2)
    results: dict[str, tuple[int, int]] = {}
    errors: list[BaseException] = []

    def worker(name: str, threshold: float) -> None:
        try:
            with first_block_cache_scope(threshold=threshold, max_consecutive_skips=2) as state:
                barrier.wait(timeout=5.0)
                active = get_active_first_block_cache()
                if threshold <= 0.0:
                    assert state is None
                    assert active is None
                    barrier.wait(timeout=5.0)
                    assert get_active_first_block_cache() is None
                    results[name] = (0, 0)
                else:
                    assert state is not None
                    assert active is state
                    res = torch.ones((1, 4, 12), dtype=torch.float32)
                    rem = torch.ones((1, 4, 12), dtype=torch.float32)
                    state.update(res, rem, step_index=0)
                    barrier.wait(timeout=5.0)
                    hit = state.can_use_cache(step_index=1, total_steps=4, first_block_residual=res)
                    assert hit is not None
                    results[name] = (state.steps_computed, state.steps_skipped)
            assert get_active_first_block_cache() is None
        except BaseException as exc:
            errors.append(exc)

    t1 = threading.Thread(target=worker, args=("enabled", 0.5))
    t2 = threading.Thread(target=worker, args=("disabled", 0.0))
    t1.start()
    t2.start()
    t1.join(timeout=10.0)
    t2.join(timeout=10.0)

    assert not errors
    assert results == {"enabled": (1, 1), "disabled": (0, 0)}
