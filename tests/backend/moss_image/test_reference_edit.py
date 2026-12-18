"""MOSS-Image edit-LoRA reference conditioning on a tiny float32 transformer of the real architecture."""

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

from invokeai.backend.model_manager.load.model_cache.torch_module_autocast.torch_module_autocast import (
    apply_custom_layers_to_model,
)
from invokeai.backend.moss_image import reference_edit
from invokeai.backend.moss_image.denoise import MossImageEdit, denoise, edit_step_range
from invokeai.backend.moss_image.pipeline_moss_image import MOSSImageTransformer
from invokeai.backend.moss_image.reference_edit import (
    _block_forward,
    _time_modulation,
    forward_with_references,
    precompute_reference_kv,
    reference_rope,
)
from invokeai.backend.moss_image.sampling import get_moss_sigmas
from invokeai.backend.patches.layer_patcher import LayerPatcher
from invokeai.backend.patches.layers.lora_layer import LoRALayer
from invokeai.backend.patches.model_patch_raw import ModelPatchRaw

NUM_STEPS = 4
LATENT_SHAPE = (1, 128, 4, 6)


def _transformer(num_layers: int) -> MOSSImageTransformer:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        model = MOSSImageTransformer(
            dim=64, ffn_dim=128, num_heads=2, num_layers=num_layers, text_dim=16, freq_dim=16, latent_channels=128
        )
    return model.eval()


@pytest.fixture(scope="module")
def transformer() -> MOSSImageTransformer:
    return _transformer(3)


@pytest.fixture(scope="module")
def inputs() -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(1)
    return {
        "latents": torch.randn(LATENT_SHAPE, generator=generator),
        "positive": torch.randn(1, 5, 16, generator=generator),
        "negative": torch.randn(1, 3, 16, generator=generator),
        "edit_positive": torch.randn(1, 7, 16, generator=generator),
        "edit_negative": torch.randn(1, 6, 16, generator=generator),
        "references": [torch.randn(1, 128, 2, 4, generator=generator), torch.randn(1, 128, 4, 2, generator=generator)],
    }


@torch.no_grad()
def test_restated_block_without_references_is_the_vendored_block(transformer, inputs) -> None:
    x = torch.randn(1, 24 + 5, 64, generator=torch.Generator().manual_seed(3))
    rope = transformer.rope(4, 6, 5, x.device)
    mod, _ = _time_modulation(transformer, torch.tensor(700.0), 1, x.device)

    restated, _ = _block_forward(transformer.layers[0], x, rope, mod)

    assert torch.equal(restated, transformer.layers[0](x, rope, mod))


@torch.no_grad()
def test_shifted_rope_keeps_image_and_text_relative_positions(transformer) -> None:
    height, width, text_length = 4, 6, 5
    stock = transformer.rope(height, width, text_length, torch.device("cpu"))
    shifted = reference_rope(transformer, height, width, text_length, [(2, 4)], torch.device("cpu"))
    n = height * width + text_length
    q = torch.randn(1, n, 1, 32, generator=torch.Generator().manual_seed(4))
    k = torch.randn(1, n, 1, 32, generator=torch.Generator().manual_seed(5))

    def logits(rope: torch.Tensor) -> torch.Tensor:
        from invokeai.backend.moss_image.pipeline_moss_image import _rotate

        return _rotate(q, rope[:, :n]).squeeze(2) @ _rotate(k, rope[:, :n]).squeeze(2).transpose(1, 2)

    torch.testing.assert_close(logits(shifted), logits(stock), rtol=1e-4, atol=1e-4)


def test_reference_rope_does_not_depend_on_the_image_or_the_text(transformer) -> None:
    # The cached reference keys are computed once and reused at every text length (both guidance branches).
    shapes = [(2, 4), (4, 2)]
    alone = reference_rope(transformer, 0, 0, 0, shapes, torch.device("cpu"))
    in_sequence = reference_rope(transformer, 4, 6, 7, shapes, torch.device("cpu"))
    assert torch.equal(in_sequence[:, 24 + 7 :], alone)


@torch.no_grad()
def test_cached_references_equal_joint_references_when_one_block_cannot_tell_them_apart(inputs) -> None:
    # With a single block, the reference keys/values come from the block input in both modes; only the
    # references' own (discarded) outputs differ. Deeper models diverge by design.
    model = _transformer(1)
    timestep = torch.tensor(650.0)

    joint = forward_with_references(
        model, inputs["latents"], timestep, inputs["positive"], reference_latents=inputs["references"]
    )
    cached = forward_with_references(
        model,
        inputs["latents"],
        timestep,
        inputs["positive"],
        reference_kv=precompute_reference_kv(model, inputs["references"]),
    )

    torch.testing.assert_close(cached, joint, rtol=1e-4, atol=1e-5)
    plain = model(inputs["latents"], timestep, inputs["positive"]).sample
    assert not torch.allclose(joint, plain, atol=1e-3)


@torch.no_grad()
@pytest.mark.parametrize("skip_layers", [[], [1]], ids=["all_blocks", "skipping"])
def test_cached_references_are_the_isolated_joint_pass(transformer, inputs, monkeypatch, skip_layers) -> None:
    # Isolated attention, as ai-toolkit trains it: reference queries attend only to reference keys.
    reference_tokens = sum(r.shape[-2] * r.shape[-1] for r in inputs["references"])
    sdpa = torch.nn.functional.scaled_dot_product_attention

    def isolated_attention(q, k, v):
        mask = torch.ones(q.shape[2], k.shape[2], dtype=torch.bool)
        mask[-reference_tokens:, :-reference_tokens] = False
        return sdpa(q, k, v, attn_mask=mask)

    timestep = torch.tensor(500.0)
    with monkeypatch.context() as patch:
        patch.setattr(reference_edit, "F", SimpleNamespace(scaled_dot_product_attention=isolated_attention))
        joint = forward_with_references(
            transformer,
            inputs["latents"],
            timestep,
            inputs["negative"],
            reference_latents=inputs["references"],
            skip_layers=skip_layers,
        )
    kv = precompute_reference_kv(transformer, inputs["references"], skip_layers=skip_layers)
    cached = forward_with_references(
        transformer, inputs["latents"], timestep, inputs["negative"], reference_kv=kv, skip_layers=skip_layers
    )

    torch.testing.assert_close(cached, joint, rtol=1e-4, atol=1e-5)


@torch.no_grad()
def test_a_cache_without_a_block_refuses_a_pass_that_runs_it(transformer, inputs) -> None:
    kv = precompute_reference_kv(transformer, inputs["references"], skip_layers=[1])
    with pytest.raises(ValueError, match="skipped block 1"):
        forward_with_references(
            transformer, inputs["latents"], torch.tensor(500.0), inputs["positive"], reference_kv=kv
        )


@pytest.mark.parametrize(
    ("begin", "end", "steps", "expected"),
    [
        (0.0, 1.0, 30, (0, 30)),
        (0.0, 0.5, 30, (0, 15)),
        (0.2, 0.8, 30, (6, 24)),
        (0.51, 0.52, 30, (15, 16)),
        # Percentages that land on a step boundary only up to float error.
        (0.0, 0.56, 25, (0, 14)),
        (0.58, 1.0, 50, (29, 50)),
        (0.56, 0.56, 25, (14, 14)),
    ],
)
def test_edit_step_range_covers_the_requested_share_of_steps(begin, end, steps, expected) -> None:
    assert edit_step_range(begin, end, steps) == expected


def _lora(transformer: MOSSImageTransformer, seed: int) -> ModelPatchRaw:
    generator = torch.Generator().manual_seed(seed)
    layers = {
        f"layers.{index}.proj.{name}": LoRALayer(
            up=torch.randn(64, 4, generator=generator) * 0.2,
            mid=None,
            down=torch.randn(4, 64, generator=generator) * 0.2,
            alpha=None,
            bias=None,
        )
        for index in range(len(transformer.layers))
        for name in ("q", "k", "v")
    }
    return ModelPatchRaw(layers)


def _run(transformer, inputs, sigmas, latents, edit=None, states=None):
    return denoise(
        transformer=transformer,
        latents=latents,
        sigmas=sigmas,
        positive=inputs["positive"],
        negative=inputs["negative"],
        cfg_scale=3.0,
        uncond_skip_layers=[1],
        step_callback=(states.append if states is not None else lambda _: None),
        edit=edit,
    )


@torch.no_grad()
@pytest.mark.parametrize("use_kv_cache", [True, False], ids=["kv_cache", "joint"])
def test_edit_lora_and_references_apply_only_on_active_steps_and_keep_other_loras(inputs, use_kv_cache) -> None:
    model = _transformer(3)
    apply_custom_layers_to_model(model)
    other_lora, edit_lora = _lora(model, 10), _lora(model, 11)
    probe = model.layers[0].proj["q"]
    events: list[str] = []
    patch_counts: list[int] = []

    @contextmanager
    def apply_edit_lora():
        events.append("enter")
        with LayerPatcher.apply_smart_model_patches(
            model=model, patches=[(edit_lora, 0.8)], prefix="", dtype=torch.float32, force_sidecar_patching=True
        ):
            yield
        events.append("exit")

    first, end = 1, 3
    edit = MossImageEdit(
        inputs["references"],
        inputs["edit_positive"],
        inputs["edit_negative"],
        first,
        end,
        use_kv_cache,
        apply_edit_lora,
    )
    # Each prompt has its own length: the text embedder's input names the prompt each pass read.
    text_lengths: list[int] = []
    hook = model.text_embedder.register_forward_pre_hook(lambda _, args: text_lengths.append(args[0].shape[1]))
    sigmas = get_moss_sigmas(NUM_STEPS)
    with LayerPatcher.apply_smart_model_patches(
        model=model, patches=[(other_lora, 1.0)], prefix="", dtype=torch.float32, force_sidecar_patching=True
    ):
        states = []

        def record(state) -> None:
            states.append(state)
            patch_counts.append(probe.get_num_patches())

        out = denoise(
            transformer=model,
            latents=inputs["latents"],
            sigmas=sigmas,
            positive=inputs["positive"],
            negative=inputs["negative"],
            cfg_scale=3.0,
            uncond_skip_layers=[1],
            step_callback=record,
            edit=edit,
        )
        hook.remove()
        assert probe.get_num_patches() == 1
        # The prompts with references condition the edit's active steps only.
        passes = [sorted(text_lengths[i : i + 2]) for i in range(0, len(text_lengths), 2)]
        assert passes == [[3, 5], [6, 7], [6, 7], [3, 5]]

        # Steps before the interval are the plain run's.
        plain_states: list = []
        _run(model, inputs, sigmas, inputs["latents"], states=plain_states)
        torch.testing.assert_close(states[0].latents, plain_states[0].latents, rtol=0, atol=0)
        assert not torch.allclose(states[1].latents, plain_states[1].latents)

        # The run continues one trajectory: the same as running the edited span, then the rest plainly from there.
        head = _run(model, inputs, sigmas[: end + 1], inputs["latents"], edit=edit)
        expected = _run(model, inputs, sigmas[end:], head)
        torch.testing.assert_close(out, expected, rtol=0, atol=0)

    assert events[:2] == ["enter", "exit"]
    # The other LoRA stays applied throughout; the edit LoRA joins it only on the active steps.
    assert patch_counts == [1, 2, 2, 1]
    assert probe.get_num_patches() == 0


@torch.no_grad()
def test_edit_scope_is_closed_when_a_step_raises(inputs) -> None:
    model = _transformer(2)
    events: list[str] = []

    @contextmanager
    def apply_edit_lora():
        events.append("enter")
        try:
            yield
        finally:
            events.append("exit")

    def cancel(_state) -> None:
        raise RuntimeError("cancelled")

    edit = MossImageEdit(inputs["references"], inputs["edit_positive"], None, 0, NUM_STEPS, True, apply_edit_lora)
    with pytest.raises(RuntimeError, match="cancelled"):
        denoise(
            transformer=model,
            latents=inputs["latents"],
            sigmas=get_moss_sigmas(NUM_STEPS),
            positive=inputs["positive"],
            negative=None,
            cfg_scale=1.0,
            uncond_skip_layers=[],
            step_callback=cancel,
            edit=edit,
        )
    assert events == ["enter", "exit"]
