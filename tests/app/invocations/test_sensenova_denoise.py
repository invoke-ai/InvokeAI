"""SenseNova denoising reserves memory for the active conditioning branches."""

from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock, sentinel

import pytest
import torch
from pydantic import ValidationError

from invokeai.app.invocations.fields import MetadataField
from invokeai.app.invocations.model import LoRAField, ModelIdentifierField
from invokeai.app.invocations.sensenova import sensenova
from invokeai.app.services.session_processor.session_processor_common import CanceledException
from invokeai.backend.model_manager.taxonomy import BaseModelType, ModelType, SubModelType
from invokeai.backend.sensenova._vendor.modeling_neo_chat import NEOChatModel
from invokeai.backend.stable_diffusion.diffusion.conditioning_data import (
    ConditioningFieldData,
    SenseNovaConditioningInfo,
)


@pytest.fixture
def denoise_context(monkeypatch):
    identifier = ModelIdentifierField(
        key="sensenova",
        hash="test-hash",
        name="SenseNova",
        base=BaseModelType.SenseNova,
        type=ModelType.Main,
    )
    context = MagicMock()
    context.models.get_config.return_value = identifier
    context.util.is_canceled.return_value = False
    context.tensors.save.return_value = "saved-pixels"
    model = MagicMock(spec=NEOChatModel)
    model.patch_size = 16
    model.config = SimpleNamespace(vision_config=SimpleNamespace(max_position_embeddings_vision=256))
    handle = context.models.load.return_value
    handle.model = model
    handle.compute_device = torch.device("cpu")
    handle.model_on_device.return_value.__enter__.return_value = (None, model)
    pixels = torch.zeros((1, 3, 64, 96))
    sampler = MagicMock(return_value=pixels)
    monkeypatch.setattr(sensenova, "denoise", sampler)
    conditioning = SenseNovaConditioningInfo(
        torch.ones((1, 300), dtype=torch.long), torch.ones((1, 9), dtype=torch.long)
    )
    context.conditioning.load.return_value = ConditioningFieldData(conditionings=[conditioning])
    invocation = sensenova.SenseNovaDenoiseInvocation(
        id="denoise",
        model=identifier,
        conditioning=sensenova.SenseNovaConditioningField(
            conditioning_name="saved-conditioning", model=identifier, prompt="Edit the reference"
        ),
        width=96,
        height=64,
        steps=2,
        seed=42,
    )
    return invocation, context, model, handle, conditioning, sampler, pixels


@pytest.mark.parametrize(
    ("editing", "cfg", "img_cfg", "image_tokens", "unconditional_tokens"),
    [
        (False, 1.0, 1.0, 0, 0),
        (False, 4.0, 2.0, 0, 9),
        (True, 1.0, 1.0, 0, 0),
        (True, 4.0, 1.0, 270, 0),
        (True, 4.0, 4.0, 0, 9),
        (True, 4.0, 2.0, 270, 9),
        (True, 1.0, 2.0, 270, 9),
    ],
)
def test_denoise_reserves_active_prefixes(
    denoise_context, monkeypatch, editing, cfg, img_cfg, image_tokens, unconditional_tokens
):
    invocation, context, model, handle, conditioning, sampler, pixels = denoise_context
    invocation.cfg_scale = cfg
    invocation.img_cfg_scale = img_cfg
    if editing:
        conditioning.image_input_ids = torch.ones((1, 270), dtype=torch.long)
        conditioning.reference_embeds = torch.zeros((256, 64), dtype=torch.bfloat16)
        conditioning.reference_grid_hw = torch.tensor([[32, 32]])
        conditioning.image_context_token_id = 13
        conditioning.image_start_token_id = 11
    reference_tokens = 256 if editing else 0
    supports = MagicMock(return_value=False)
    estimate = MagicMock(return_value=123456)
    monkeypatch.setattr(sensenova, "supports_calibrated_working_memory", supports)
    monkeypatch.setattr(sensenova, "estimate_working_memory_bytes", estimate)

    result = invocation.invoke(context)

    assert result.metadata.root["generation_mode"] == ("sensenova_img2img" if editing else "sensenova_txt2img")
    assert result.metadata.root["sensenova_img_cfg_scale"] == img_cfg
    assert result.metadata.root["sensenova_self_correction"] is False
    assert result.metadata.root["sensenova_max_revisions"] == 1
    assert result.metadata.root["sensenova_critique_token_limit"] == 2048
    assert result.metadata.root["sensenova_timestep_shift"] == invocation.timestep_shift

    common = {
        "width": 96,
        "height": 64,
        "positive_tokens": 300,
        "unconditional_tokens": unconditional_tokens,
        "device": torch.device("cpu"),
        "reference_tokens": reference_tokens,
    }
    supports.assert_called_once_with(model, **common)
    estimate.assert_called_once_with(model, **common, image_conditioned_tokens=image_tokens)
    handle.model_on_device.assert_called_once_with(working_mem_bytes=123456, working_memory=None)
    sampler.assert_called_once()
    assert sampler.call_args.args == (model, conditioning)
    assert sampler.call_args.kwargs["cfg_scale"] == cfg
    assert sampler.call_args.kwargs["img_cfg_scale"] == img_cfg
    assert sampler.call_args.kwargs["seed"] == 42
    handle.model_on_device.return_value.__exit__.assert_called_once()
    torch.testing.assert_close(context.tensors.save.call_args.kwargs["tensor"], pixels)


def test_editing_metadata_preserves_graph_mode_and_records_executed_guidance(denoise_context, monkeypatch):
    invocation, context, _, _, conditioning, _, _ = denoise_context
    invocation.img_cfg_scale = 2.0
    conditioning.image_input_ids = torch.ones((1, 270), dtype=torch.long)
    conditioning.reference_embeds = torch.zeros((256, 64), dtype=torch.bfloat16)
    conditioning.reference_grid_hw = torch.tensor([[32, 32]])
    conditioning.image_context_token_id = 13
    conditioning.image_start_token_id = 11
    original = {"generation_mode": "sensenova_txt2img", "sensenova_img_cfg_scale": 1.0}
    invocation.metadata = MetadataField.model_validate(original)
    monkeypatch.setattr(sensenova, "supports_calibrated_working_memory", MagicMock(return_value=False))
    monkeypatch.setattr(sensenova, "estimate_working_memory_bytes", MagicMock(return_value=123456))

    result = invocation.invoke(context)

    assert result.metadata.root["generation_mode"] == "sensenova_txt2img"
    assert result.metadata.root["sensenova_img_cfg_scale"] == 2.0
    assert invocation.metadata.root == original


def test_text_only_denoise_retains_calibrated_reservation(denoise_context, monkeypatch):
    invocation, context, model, handle, _, sampler, _ = denoise_context
    assert invocation.img_cfg_scale == 1.0
    monkeypatch.setattr(sensenova, "supports_calibrated_working_memory", MagicMock(return_value=True))
    calibrated = MagicMock(return_value=sentinel.calibrated)
    fallback = MagicMock()
    monkeypatch.setattr(sensenova, "estimate_sensenova_working_memory", calibrated)
    monkeypatch.setattr(sensenova, "estimate_working_memory_bytes", fallback)

    invocation.invoke(context)

    calibrated.assert_called_once_with(
        model, width=96, height=64, positive_tokens=300, unconditional_tokens=9, device=torch.device("cpu")
    )
    fallback.assert_not_called()
    handle.model_on_device.assert_called_once_with(working_mem_bytes=None, working_memory=sentinel.calibrated)
    assert sampler.call_args.kwargs["img_cfg_scale"] == 1.0


def test_denoise_rejects_editing_without_reference_features(denoise_context):
    invocation, context, _, handle, conditioning, sampler, _ = denoise_context
    conditioning.image_input_ids = torch.ones((1, 270), dtype=torch.long)
    with pytest.raises(ValueError, match="requires reference features"):
        invocation.invoke(context)
    handle.model_on_device.assert_not_called()
    sampler.assert_not_called()
    context.tensors.save.assert_not_called()


def test_denoise_cancellation_releases_device_lock(denoise_context, monkeypatch):
    invocation, context, _, handle, _, sampler, _ = denoise_context
    monkeypatch.setattr(sensenova, "supports_calibrated_working_memory", MagicMock(return_value=False))
    monkeypatch.setattr(sensenova, "estimate_working_memory_bytes", MagicMock(return_value=123456))

    def cancel(*args, **kwargs):
        context.util.is_canceled.return_value = True
        kwargs["check_cancel"]()

    sampler.side_effect = cancel
    with pytest.raises(CanceledException):
        invocation.invoke(context)
    sampler.assert_called_once()
    handle.model_on_device.return_value.__exit__.assert_called_once()
    context.tensors.save.assert_not_called()


@pytest.mark.parametrize("value", [0.9, float("inf"), float("nan")])
def test_denoise_rejects_invalid_image_guidance(denoise_context, value):
    invocation, *_ = denoise_context
    with pytest.raises(ValidationError, match="img_cfg_scale"):
        sensenova.SenseNovaDenoiseInvocation(
            id="denoise", model=invocation.model, conditioning=invocation.conditioning, img_cfg_scale=value
        )


@pytest.mark.parametrize("self_correction", [False, True])
def test_prompt_output_supplies_conditioning_for_both_generation_modes(denoise_context, monkeypatch, self_correction):
    invocation, context, model, handle, conditioning, sampler, pixels = denoise_context
    prompt = "A mountain lake.\nPreserve the reflected clouds."
    tokenizer = MagicMock()
    tokenizer.init_kwargs = {"sensenova_template": "neo1_0"}
    handle.model_in_ram.return_value.__enter__.return_value = tokenizer
    tokenize = MagicMock(return_value=conditioning)
    monkeypatch.setattr(sensenova, "tokenize_prompt", tokenize)
    context.conditioning.save.return_value = "prompt-conditioning"

    output = sensenova.SenseNovaPromptInvocation(id="prompt", model=invocation.model, prompt=prompt).invoke(context)
    tokenize.assert_called_once_with(tokenizer, prompt, "neo1_0")
    context.models.load.assert_called_once_with(invocation.model, SubModelType.Tokenizer)
    assert output.conditioning.prompt == prompt
    assert output.conditioning.model == invocation.model
    saved = context.conditioning.save.call_args.args[0]
    assert saved.conditionings[0] is conditioning
    context.conditioning.load.return_value = saved
    context.models.load.reset_mock()

    invocation.conditioning = output.conditioning
    invocation.self_correction = self_correction
    runner = MagicMock(return_value=pixels)
    monkeypatch.setattr(sensenova, "run_self_correction", runner)
    monkeypatch.setattr(sensenova, "supports_calibrated_working_memory", MagicMock(return_value=False))
    monkeypatch.setattr(sensenova, "estimate_working_memory_bytes", MagicMock(return_value=123456))

    result = invocation.invoke(context)

    context.conditioning.load.assert_called_once_with("prompt-conditioning")
    assert result.metadata.root["positive_prompt"] == prompt
    assert result.metadata.root["sensenova_self_correction"] is self_correction
    if self_correction:
        runner.assert_called_once()
        assert runner.call_args.args == (context, invocation.model, prompt)
        sampler.assert_not_called()
        context.models.load.assert_not_called()
    else:
        runner.assert_not_called()
        sampler.assert_called_once()
        assert sampler.call_args.args == (model, conditioning)


@pytest.mark.parametrize(
    ("max_revisions", "token_limit", "image_count"),
    [(1, 2048, 1), (1, 2048, 2), (4, 8192, 3), (4, 8192, 5), (9, 32768, 10), (1, 512, 1)],
)
def test_self_correction_saves_only_final_pixels_and_reports_progress(
    denoise_context, monkeypatch, max_revisions, token_limit, image_count
):
    invocation, context, _, _, _, sampler, pixels = denoise_context
    invocation.self_correction = True
    invocation.timestep_shift = 4.5
    invocation.max_revisions = max_revisions
    invocation.critique_token_limit = token_limit
    original = {
        "sensenova_self_correction": False,
        "sensenova_max_revisions": 2,
        "sensenova_critique_token_limit": 4096,
    }
    invocation.metadata = MetadataField.model_validate(original)
    final_pixels = torch.ones_like(pixels)

    def run(context_arg, identifier, prompt, **kwargs):
        assert context_arg is context
        assert identifier == invocation.model
        assert prompt == invocation.conditioning.prompt
        assert kwargs["width"] == 96
        assert kwargs["height"] == 64
        assert kwargs["steps"] == 2
        assert kwargs["cfg_scale"] == invocation.cfg_scale
        assert kwargs["seed"] == 42
        assert kwargs["timestep_shift"] == 4.5
        assert kwargs["max_images"] == max_revisions + 1
        assert kwargs["max_new_tokens"] == token_limit
        for number in range(1, image_count + 1):
            for step in (1, 2):
                kwargs["step_callback"](number, step, pixels)
        context.tensors.save.assert_not_called()
        return final_pixels

    monkeypatch.setattr(sensenova, "run_self_correction", run)

    result = invocation.invoke(context)

    context.models.load.assert_not_called()
    sampler.assert_not_called()
    context.tensors.save.assert_called_once()
    torch.testing.assert_close(context.tensors.save.call_args.kwargs["tensor"], final_pixels)
    assert result.metadata.root["sensenova_self_correction"] is True
    assert result.metadata.root["generation_mode"] == "sensenova_txt2img"
    assert result.metadata.root["sensenova_max_revisions"] == max_revisions
    assert result.metadata.root["sensenova_critique_token_limit"] == token_limit
    assert invocation.metadata.root == original
    total_steps = (max_revisions + 1) * invocation.steps + 1
    states = [call.args[0] for call in context.util.sd_step_callback.call_args_list]
    assert [state.step for state in states] == [*range(1, image_count * 2 + 1), total_steps]
    assert all(state.total_steps == total_steps for state in states)
    assert [call.args for call in context.util.signal_progress.call_args_list] == [
        ("Preparing SenseNova self-correction", 0.0),
        *[
            ("Checking SenseNova image", number * invocation.steps / total_steps)
            for number in range(1, min(image_count, max_revisions) + 1)
        ],
    ]
    torch.testing.assert_close(states[-1].latents, final_pixels)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("max_revisions", 0),
        ("max_revisions", 10),
        ("max_revisions", 1.5),
        ("critique_token_limit", 511),
        ("critique_token_limit", 32769),
        ("critique_token_limit", 512.5),
    ],
)
def test_self_correction_rejects_invalid_limits(denoise_context, field, value):
    invocation, *_ = denoise_context
    with pytest.raises(ValidationError, match=field):
        sensenova.SenseNovaDenoiseInvocation(
            id="denoise", model=invocation.model, conditioning=invocation.conditioning, **{field: value}
        )


def test_self_correction_disabled_ignores_configured_limits(denoise_context, monkeypatch):
    invocation, context, _, _, _, sampler, _ = denoise_context
    assert invocation.self_correction is False
    assert invocation.max_revisions == 1
    assert invocation.critique_token_limit == 2048
    invocation.max_revisions = 9
    invocation.critique_token_limit = 32768
    runner = MagicMock()
    monkeypatch.setattr(sensenova, "run_self_correction", runner)
    monkeypatch.setattr(sensenova, "supports_calibrated_working_memory", MagicMock(return_value=False))
    monkeypatch.setattr(sensenova, "estimate_working_memory_bytes", MagicMock(return_value=123456))

    result = invocation.invoke(context)

    runner.assert_not_called()
    sampler.assert_called_once()
    assert result.metadata.root["sensenova_self_correction"] is False
    assert result.metadata.root["sensenova_max_revisions"] == 9
    assert result.metadata.root["sensenova_critique_token_limit"] == 32768


def test_self_correction_rejects_reference_conditioning(denoise_context, monkeypatch):
    invocation, context, _, _, conditioning, sampler, _ = denoise_context
    invocation.self_correction = True
    conditioning.image_input_ids = torch.ones((1, 270), dtype=torch.long)
    runner = MagicMock()
    monkeypatch.setattr(sensenova, "run_self_correction", runner)

    with pytest.raises(ValueError, match="does not support reference images"):
        invocation.invoke(context)

    context.models.load.assert_not_called()
    runner.assert_not_called()
    sampler.assert_not_called()
    context.tensors.save.assert_not_called()


@pytest.mark.parametrize("failure", ["cancel", "error", "late_cancel"])
def test_self_correction_does_not_save_after_failure(denoise_context, monkeypatch, failure):
    invocation, context, _, _, _, _, pixels = denoise_context
    invocation.self_correction = True

    def run(*args, **kwargs):
        kwargs["step_callback"](1, 1, pixels)
        if failure == "error":
            raise RuntimeError("Inference failed")
        context.util.is_canceled.return_value = True
        if failure == "cancel":
            kwargs["check_cancel"]()
        return pixels

    monkeypatch.setattr(sensenova, "run_self_correction", run)
    expected = RuntimeError if failure == "error" else CanceledException

    with pytest.raises(expected):
        invocation.invoke(context)

    context.tensors.save.assert_not_called()
    assert all(call.args[0].step < call.args[0].total_steps for call in context.util.sd_step_callback.call_args_list)


def _native_lora(invocation, weight=1.0):
    return LoRAField(
        lora=invocation.model.model_copy(
            update={
                "key": "sensenova-lora",
                "name": "SenseNova acceleration LoRA",
                "type": ModelType.LoRA,
            }
        ),
        weight=weight,
    )


def test_denoise_without_loras_clears_stale_metadata(denoise_context, monkeypatch):
    invocation, context, _, _, _, _, _ = denoise_context
    original = {"loras": [{"model": "stale", "weight": 1.0}]}
    invocation.metadata = MetadataField.model_validate(original)

    monkeypatch.setattr(sensenova, "supports_calibrated_working_memory", MagicMock(return_value=False))
    monkeypatch.setattr(sensenova, "estimate_working_memory_bytes", MagicMock(return_value=123456))

    patcher = MagicMock()
    monkeypatch.setattr(sensenova, "apply_sensenova_loras", patcher)

    result = invocation.invoke(context)

    patcher.assert_not_called()
    assert result.metadata.root["loras"] == []
    assert invocation.metadata.root == original


@pytest.mark.parametrize("editing", [False, True])
@pytest.mark.parametrize("interrupted", [False, True])
def test_denoise_lora_scope_covers_sampling(denoise_context, monkeypatch, interrupted, editing):
    invocation, context, model, handle, conditioning, sampler, pixels = denoise_context

    if editing:
        conditioning.image_input_ids = torch.ones((1, 270), dtype=torch.long)
        conditioning.reference_embeds = torch.zeros((256, 64), dtype=torch.bfloat16)
        conditioning.reference_grid_hw = torch.tensor([[32, 32]])
        conditioning.image_context_token_id = 13
        conditioning.image_start_token_id = 11
        invocation.img_cfg_scale = 2.0
    lora = _native_lora(invocation)
    invocation.loras = [lora]
    adapter_handle = MagicMock()

    context.models.get_config.side_effect = lambda identifier: identifier
    context.models.load.side_effect = lambda identifier: adapter_handle if identifier.type == ModelType.LoRA else handle

    monkeypatch.setattr(sensenova, "estimate_working_memory_bytes", MagicMock(return_value=123456))

    events = []

    @contextmanager
    def patch_scope(model_arg, adapters, **kwargs):
        assert model_arg is model
        assert list(adapters) == [(adapter_handle, 1.0)]
        assert kwargs["device"] == torch.device("cpu")

        handle.model_on_device.return_value.__enter__.assert_called_once()
        handle.model_on_device.return_value.__exit__.assert_not_called()

        events.append("patched")
        try:
            yield
        finally:
            events.append("restored")
            handle.model_on_device.return_value.__exit__.assert_not_called()

    monkeypatch.setattr(sensenova, "apply_sensenova_loras", patch_scope)

    def sample(*args, **kwargs):
        assert events == ["patched"]
        if interrupted:
            context.util.is_canceled.return_value = True
            kwargs["check_cancel"]()
        return pixels

    sampler.side_effect = sample

    if interrupted:
        with pytest.raises(CanceledException):
            invocation.invoke(context)
        context.tensors.save.assert_not_called()
    else:
        result = invocation.invoke(context)
        assert result.metadata.root["loras"] == sensenova.serialize_lora_metadata([lora])
        assert result.metadata.root["generation_mode"] == ("sensenova_img2img" if editing else "sensenova_txt2img")
        assert result.metadata.root["sensenova_img_cfg_scale"] == invocation.img_cfg_scale

    assert events == ["patched", "restored"]
    handle.model_on_device.return_value.__exit__.assert_called_once()


def test_denoise_rejects_incompatible_lora(denoise_context):
    invocation, context, _, _, _, sampler, _ = denoise_context

    lora = _native_lora(invocation)
    lora.lora = lora.lora.model_copy(update={"base": BaseModelType.Flux})
    invocation.loras = [lora]

    context.models.get_config.side_effect = lambda identifier: identifier

    with pytest.raises(ValueError, match="native SenseNova LoRA"):
        invocation.invoke(context)

    context.models.load.assert_not_called()
    sampler.assert_not_called()


def test_denoise_rejects_duplicate_lora(denoise_context):
    invocation, context, _, _, _, sampler, _ = denoise_context

    lora = _native_lora(invocation)
    invocation.loras = [lora, lora]

    context.models.get_config.side_effect = lambda identifier: identifier

    with pytest.raises(ValueError, match="Duplicate SenseNova LoRA"):
        invocation.invoke(context)

    context.models.load.assert_not_called()
    sampler.assert_not_called()


@pytest.mark.parametrize("weight", [float("nan"), float("inf")])
def test_denoise_rejects_nonfinite_lora_strength(denoise_context, weight):
    invocation, context, _, _, _, sampler, _ = denoise_context

    invocation.loras = [_native_lora(invocation, weight)]

    with pytest.raises(ValueError, match="strength must be finite"):
        invocation.invoke(context)

    context.models.load.assert_not_called()
    sampler.assert_not_called()


def test_denoise_passes_native_loras_to_self_correction(denoise_context, monkeypatch):
    invocation, context, _, _, _, sampler, pixels = denoise_context

    lora = _native_lora(invocation)
    invocation.loras = [lora]
    invocation.self_correction = True

    context.models.get_config.side_effect = lambda identifier: identifier

    runner = MagicMock(return_value=pixels)
    monkeypatch.setattr(sensenova, "run_self_correction", runner)

    result = invocation.invoke(context)

    runner.assert_called_once()
    assert runner.call_args.kwargs["loras"] == [lora]
    assert result.metadata.root["loras"] == sensenova.serialize_lora_metadata([lora])
    assert result.metadata.root["sensenova_self_correction"] is True
    assert result.metadata.root["generation_mode"] == "sensenova_txt2img"

    context.models.load.assert_not_called()
    sampler.assert_not_called()
    context.tensors.save.assert_called_once()
