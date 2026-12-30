from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

from invokeai.app.invocations.fields import MetadataField
from invokeai.app.invocations.metadata_linked import (
    MetadataToLorasCollectionInvocation,
    MetadataToLorasInvocation,
    MetadataToSDXLLorasInvocation,
    MetadataToWanLorasInvocation,
)
from invokeai.app.invocations.model import CLIPField, LoRAField, ModelIdentifierField, UNetField, WanTransformerField
from invokeai.backend.model_manager.taxonomy import BaseModelType, ModelType, WanLoRAVariantType, WanVariantType


def _make_lora_model(key: str, base: BaseModelType = BaseModelType.StableDiffusion1) -> ModelIdentifierField:
    return ModelIdentifierField(
        key=key,
        hash=f"hash-{key}",
        name=f"LoRA {key}",
        base=base,
        type=ModelType.LoRA,
    )


def _make_mock_context(models: dict[str, ModelIdentifierField]) -> MagicMock:
    ctx = MagicMock()
    ctx.logger = MagicMock()
    ctx.models.exists = MagicMock(side_effect=lambda k: k in models)
    ctx.models.get_config = MagicMock(side_effect=lambda k: models[k])
    return ctx


def _entry(
    model: ModelIdentifierField,
    weight: float,
    target: str | None = None,
    branch: str | None = None,
    scope: str | None = None,
) -> dict[str, Any]:
    data: dict[str, Any] = {"model": model.model_dump(exclude_none=True), "weight": weight}
    if target is not None:
        data["target"] = target
    if branch is not None:
        data["branch"] = branch
    if scope is not None:
        data["scope"] = scope
    return data


def test_metadata_to_loras_routes_component_targets_and_skips_wan() -> None:
    enc_only = _make_lora_model("enc-only")
    unet_only = _make_lora_model("unet-only")
    tf_only = _make_lora_model("tf-only")
    shared = _make_lora_model("shared")
    split = _make_lora_model("split")
    wan_high = _make_lora_model("wan-high")
    wan_low = _make_lora_model("wan-low")
    wan_both = _make_lora_model("wan-both")
    models = {m.key: m for m in (enc_only, unet_only, tf_only, shared, split, wan_high, wan_low, wan_both)}
    ctx = _make_mock_context(models)

    base_model = ModelIdentifierField(
        key="sd1-base", hash="h", name="SD1", base=BaseModelType.StableDiffusion1, type=ModelType.Main
    )
    md = MetadataField.model_validate(
        {
            "loras": [
                _entry(enc_only, 0.8, "text_encoder"),
                _entry(unet_only, 0.4, "unet"),
                _entry(tf_only, 0.5, "transformer"),
                _entry(shared, 0.6),
                _entry(shared, 0.6),  # exact duplicate deduplicated silently
                _entry(split, 0.4, "unet"),
                _entry(split, 0.8, "text_encoder"),
                _entry(split, 0.9, "unet"),  # conflicts on unet; clip keeps 0.8
                _entry(wan_high, 1.0, "high"),
                _entry(wan_low, 1.0, "low"),
                _entry(wan_both, 1.0, "both"),
            ]
        }
    )

    result = MetadataToLorasInvocation(
        metadata=md,
        unet=UNetField(unet=base_model, scheduler=base_model, loras=[]),
        clip=CLIPField(tokenizer=base_model, text_encoder=base_model, skipped_layers=0, loras=[]),
    ).invoke(ctx)

    assert result.unet is not None
    assert result.clip is not None
    assert [(item.lora.key, item.weight) for item in result.unet.loras] == [
        ("unet-only", 0.4),
        ("tf-only", 0.5),
        ("shared", 0.6),
    ]
    assert [(item.lora.key, item.weight) for item in result.clip.loras] == [
        ("enc-only", 0.8),
        ("shared", 0.6),
        ("split", 0.8),
    ]
    warnings = [call.args[0] for call in ctx.logger.warning.call_args_list]
    assert len(warnings) == 4
    assert sum("Wan-targeted" in msg for msg in warnings) == 3
    assert sum("conflicting weights" in msg and "unet" in msg and "split" in msg for msg in warnings) == 1


def test_metadata_to_sdxl_loras_routes_component_targets_and_skips_wan() -> None:
    enc_only = _make_lora_model("enc-only", BaseModelType.StableDiffusionXL)
    unet_only = _make_lora_model("unet-only", BaseModelType.StableDiffusionXL)
    tf_only = _make_lora_model("tf-only", BaseModelType.StableDiffusionXL)
    shared = _make_lora_model("shared", BaseModelType.StableDiffusionXL)
    split = _make_lora_model("split", BaseModelType.StableDiffusionXL)
    wan_high = _make_lora_model("wan-high", BaseModelType.StableDiffusionXL)
    wan_low = _make_lora_model("wan-low", BaseModelType.StableDiffusionXL)
    wan_both = _make_lora_model("wan-both", BaseModelType.StableDiffusionXL)
    models = {m.key: m for m in (enc_only, unet_only, tf_only, shared, split, wan_high, wan_low, wan_both)}
    ctx = _make_mock_context(models)

    base_model = ModelIdentifierField(
        key="sdxl-base", hash="h", name="SDXL", base=BaseModelType.StableDiffusionXL, type=ModelType.Main
    )
    md = MetadataField.model_validate(
        {
            "loras": [
                _entry(enc_only, 0.8, "text_encoder"),
                _entry(unet_only, 0.4, "unet"),
                _entry(tf_only, 0.5, "transformer"),
                _entry(shared, 0.6),
                _entry(shared, 0.6),  # exact duplicate deduplicated silently
                _entry(split, 0.4, "unet"),
                _entry(split, 0.8, "text_encoder"),
                _entry(split, 0.9, "text_encoder"),  # conflicts on clip/clip2; unet keeps 0.4
                _entry(wan_high, 1.0, "high"),
                _entry(wan_low, 1.0, "low"),
                _entry(wan_both, 1.0, "both"),
            ]
        }
    )

    result = MetadataToSDXLLorasInvocation(
        metadata=md,
        unet=UNetField(unet=base_model, scheduler=base_model, loras=[]),
        clip=CLIPField(tokenizer=base_model, text_encoder=base_model, skipped_layers=0, loras=[]),
        clip2=CLIPField(tokenizer=base_model, text_encoder=base_model, skipped_layers=0, loras=[]),
    ).invoke(ctx)

    assert result.unet is not None
    assert result.clip is not None
    assert result.clip2 is not None
    assert [(item.lora.key, item.weight) for item in result.unet.loras] == [
        ("unet-only", 0.4),
        ("tf-only", 0.5),
        ("shared", 0.6),
        ("split", 0.4),
    ]
    expected_clip = [
        ("enc-only", 0.8),
        ("shared", 0.6),
    ]
    assert [(item.lora.key, item.weight) for item in result.clip.loras] == expected_clip
    assert [(item.lora.key, item.weight) for item in result.clip2.loras] == expected_clip
    warnings = [call.args[0] for call in ctx.logger.warning.call_args_list]
    assert len(warnings) == 5
    assert sum("Wan-targeted" in msg for msg in warnings) == 3
    assert sum("conflicting weights" in msg and "on clip " in msg and "split" in msg for msg in warnings) == 1
    assert sum("conflicting weights" in msg and "on clip2 " in msg and "split" in msg for msg in warnings) == 1


def test_metadata_to_lora_collection_skips_targeted_wan_and_conflicting_weights() -> None:
    wired = _make_lora_model("wired")
    shared = _make_lora_model("shared")
    enc_only = _make_lora_model("enc-only")
    unet_only = _make_lora_model("unet-only")
    tf_only = _make_lora_model("tf-only")
    split = _make_lora_model("split")
    conflict = _make_lora_model("conflict")
    wan_high = _make_lora_model("wan-high")
    wan_low = _make_lora_model("wan-low")
    wan_both = _make_lora_model("wan-both")
    models = {
        m.key: m for m in (wired, shared, enc_only, unet_only, tf_only, split, conflict, wan_high, wan_low, wan_both)
    }
    ctx = _make_mock_context(models)

    md = MetadataField.model_validate(
        {
            "loras": [
                _entry(shared, 0.6),
                _entry(shared, 0.6),  # exact duplicate deduplicated
                _entry(wired, 0.9),  # shadowed by wired input
                _entry(enc_only, 0.8, "text_encoder"),
                _entry(unet_only, 0.4, "unet"),
                _entry(tf_only, 0.5, "transformer"),
                _entry(split, 0.4, "unet"),
                _entry(split, 0.8, "text_encoder"),
                _entry(conflict, 0.4),
                _entry(conflict, 0.8),
                _entry(wan_high, 1.0, "high"),
                _entry(wan_low, 1.0, "low"),
                _entry(wan_both, 1.0, "both"),
            ]
        }
    )

    result = MetadataToLorasCollectionInvocation(
        metadata=md,
        loras=LoRAField(lora=wired, weight=0.25),
    ).invoke(ctx)

    assert [(item.lora.key, item.weight) for item in result.lora] == [
        ("wired", 0.25),
        ("shared", 0.6),
    ]
    assert ctx.logger.warning.call_count == 9
    # Verify None input does not raise AssertionError (was previously `assert lora is LoRAField`).
    none_result = MetadataToLorasCollectionInvocation(metadata=md, loras=None).invoke(ctx)
    assert [(item.lora.key, item.weight) for item in none_result.lora] == [
        ("shared", 0.6),
        ("wired", 0.9),
    ]


@pytest.mark.parametrize(
    "node_cls",
    [MetadataToLorasInvocation, MetadataToSDXLLorasInvocation, MetadataToLorasCollectionInvocation],
)
def test_metadata_to_lora_readers_handle_empty_metadata(node_cls: type[Any]) -> None:
    ctx = _make_mock_context({})
    output = node_cls(metadata=None).invoke(ctx)
    assert output is not None
    ctx.logger.warning.assert_not_called()


def test_metadata_to_lora_collection_skipped_targeted_entry_does_not_poison_untargeted_key() -> None:
    shared = _make_lora_model("shared-x")
    ctx = _make_mock_context({shared.key: shared})
    md = MetadataField.model_validate(
        {
            "loras": [
                _entry(shared, 0.6),
                _entry(shared, 0.8, "text_encoder"),
                _entry(shared, 0.4, "high"),
            ]
        }
    )

    result = MetadataToLorasCollectionInvocation(metadata=md, loras=[]).invoke(ctx)

    assert [(item.lora.key, item.weight) for item in result.lora] == [("shared-x", 0.6)]
    warnings = [call.args[0] for call in ctx.logger.warning.call_args_list]
    assert len(warnings) == 2
    assert any("component-targeted" in msg for msg in warnings)
    assert any("Wan-targeted" in msg for msg in warnings)
    assert not any("conflicting weights" in msg for msg in warnings)


def test_metadata_to_lora_collection_wired_input_shadows_conflicting_metadata_without_warning() -> None:
    shadowed = _make_lora_model("shadowed-x")
    ctx = _make_mock_context({shadowed.key: shadowed})
    md = MetadataField.model_validate(
        {
            "loras": [
                _entry(shadowed, 0.4),
                _entry(shadowed, 0.8),
            ]
        }
    )

    result = MetadataToLorasCollectionInvocation(
        metadata=md,
        loras=[LoRAField(lora=shadowed, weight=0.25)],
    ).invoke(ctx)

    assert [(item.lora.key, item.weight) for item in result.lora] == [("shadowed-x", 0.25)]
    ctx.logger.warning.assert_not_called()


def test_metadata_to_lora_collection_handles_missing_invalid_weights_and_unknown_target() -> None:
    skipped_bad = _make_lora_model("skipped-bad")
    missing_w = _make_lora_model("missing-w")
    invalid_w = _make_lora_model("invalid-w")
    bool_w = _make_lora_model("bool-w")
    unknown_t = _make_lora_model("unknown-t")
    valid = _make_lora_model("valid")
    models = {m.key: m for m in (skipped_bad, missing_w, invalid_w, bool_w, unknown_t, valid)}
    ctx = _make_mock_context(models)
    md = MetadataField.model_validate(
        {
            "loras": [
                {"model": skipped_bad.model_dump(exclude_none=True), "target": "text_encoder", "weight": "bad"},
                {"model": missing_w.model_dump(exclude_none=True)},
                {"model": invalid_w.model_dump(exclude_none=True), "weight": "not-a-float"},
                {"model": bool_w.model_dump(exclude_none=True), "weight": True},
                _entry(unknown_t, 0.5, "vae"),
                _entry(valid, 0.7),
            ]
        }
    )

    result = MetadataToLorasCollectionInvocation(metadata=md, loras=[]).invoke(ctx)

    assert [(item.lora.key, item.weight) for item in result.lora] == [("valid", 0.7)]
    warnings = [call.args[0] for call in ctx.logger.warning.call_args_list]
    assert len(warnings) == 5
    assert any("unsupported target" in msg and "'vae'" in msg for msg in warnings)
    assert any("component-targeted" in msg for msg in warnings)
    assert any("missing weight" in msg for msg in warnings)
    assert any("invalid weight" in msg for msg in warnings)


def _make_wan_context(lora_keys: list[str]) -> tuple[WanTransformerField, MagicMock]:
    high_tf = ModelIdentifierField(
        key="wan-high", hash="h-high", name="Wan High", base=BaseModelType.Wan, type=ModelType.Main
    )
    low_tf = ModelIdentifierField(
        key="wan-low", hash="h-low", name="Wan Low", base=BaseModelType.Wan, type=ModelType.Main
    )
    configs: dict[str, Any] = {
        "wan-high": SimpleNamespace(
            key="wan-high",
            hash=high_tf.hash,
            name=high_tf.name,
            base=BaseModelType.Wan,
            type=ModelType.Main,
            variant=WanVariantType.T2V_A14B,
        ),
    }
    for key in lora_keys:
        configs[key] = SimpleNamespace(
            key=key,
            hash=f"hash-{key}",
            name=f"LoRA {key}",
            base=BaseModelType.Wan,
            type=ModelType.LoRA,
            expert=None,
            variant=WanLoRAVariantType.A14B,
        )
    ctx = MagicMock()
    ctx.logger = MagicMock()
    ctx.models.exists = MagicMock(side_effect=lambda k: k in configs)
    ctx.models.get_config = MagicMock(side_effect=lambda ident: configs[ident.key if hasattr(ident, "key") else ident])
    ctx.models.search_by_attrs = MagicMock(return_value=[])
    tf = WanTransformerField(transformer=high_tf, transformer_low_noise=low_tf, loras=[], loras_low_noise=[])
    return tf, ctx


def _wan_entry(key: str, weight: Any = 0.5, target: str | None = None, **extra: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "model": {
            "key": key,
            "hash": f"hash-{key}",
            "name": f"LoRA {key}",
            "base": BaseModelType.Wan.value,
            "type": ModelType.LoRA.value,
        },
        "weight": weight,
    }
    if target is not None:
        data["target"] = target
    data.update(extra)
    return data


@pytest.mark.parametrize("raw_value", [None, "bad", {}])
@pytest.mark.parametrize(
    "node_cls",
    [
        MetadataToLorasCollectionInvocation,
        MetadataToLorasInvocation,
        MetadataToSDXLLorasInvocation,
        MetadataToWanLorasInvocation,
    ],
)
def test_all_lora_readers_handle_null_and_non_list_loras(node_cls: type[Any], raw_value: Any) -> None:
    md = MetadataField.model_validate({"loras": raw_value})
    if node_cls is MetadataToWanLorasInvocation:
        tf, ctx = _make_wan_context([])
        out = node_cls(metadata=md, transformer=tf).invoke(ctx)
        assert out.transformer is not None
        assert out.transformer.loras == []
        assert out.transformer.loras_low_noise == []
    elif node_cls is MetadataToLorasCollectionInvocation:
        ctx = _make_mock_context({})
        out = node_cls(metadata=md, loras=[]).invoke(ctx)
        assert out.lora == []
    else:
        base_model = ModelIdentifierField(
            key="base", hash="h", name="Base", base=BaseModelType.StableDiffusion1, type=ModelType.Main
        )
        ctx = _make_mock_context({})
        kwargs: dict[str, Any] = {
            "metadata": md,
            "unet": UNetField(unet=base_model, scheduler=base_model, loras=[]),
            "clip": CLIPField(tokenizer=base_model, text_encoder=base_model, skipped_layers=0, loras=[]),
        }
        if node_cls is MetadataToSDXLLorasInvocation:
            kwargs["clip2"] = CLIPField(tokenizer=base_model, text_encoder=base_model, skipped_layers=0, loras=[])
        out = node_cls(**kwargs).invoke(ctx)
        assert out.unet is not None and out.unet.loras == []
        assert out.clip is not None and out.clip.loras == []

    if raw_value is None:
        ctx.logger.warning.assert_not_called()
    else:
        ctx.logger.warning.assert_called_once()
        assert "Expected list" in ctx.logger.warning.call_args[0][0]


def test_metadata_to_wan_loras_skips_non_wan_targets_and_non_finite_weights() -> None:
    keys = [
        "comp-te",
        "comp-tf",
        "comp-unet",
        "bogus-t",
        "w-nan",
        "w-inf",
        "w-ninf",
        "w-bool",
        "valid-low",
        "valid-both",
    ]
    tf, ctx = _make_wan_context(keys)
    # Add a non-Wan model with component target to ensure target filtering happens before _assert_is_wan_lora.
    sd_te = _make_lora_model("sd-te")
    orig_exists = ctx.models.exists.side_effect
    orig_get_config = ctx.models.get_config.side_effect
    ctx.models.exists.side_effect = lambda k: k == sd_te.key or orig_exists(k)
    ctx.models.get_config.side_effect = (
        lambda ident: sd_te if (ident.key if hasattr(ident, "key") else ident) == sd_te.key else orig_get_config(ident)
    )

    md = MetadataField.model_validate(
        {
            "loras": [
                _wan_entry("comp-te", 0.5, "text_encoder"),
                _wan_entry("comp-tf", 0.5, "transformer"),
                _wan_entry("comp-unet", 0.5, "unet"),
                _entry(sd_te, 0.5, "text_encoder"),
                _wan_entry("bogus-t", 0.5, "bogus"),
                _wan_entry("w-nan", float("nan"), "high"),
                _wan_entry("w-inf", float("inf"), "high"),
                _wan_entry("w-ninf", float("-inf"), "low"),
                _wan_entry("w-bool", True, "low"),
                _wan_entry("valid-low", 0.4, "low"),
                _wan_entry("valid-both", 0.8, "both", low_noise_weight=0.3),
            ]
        }
    )

    out = MetadataToWanLorasInvocation(metadata=md, transformer=tf).invoke(ctx).transformer
    assert out is not None
    assert [(x.lora.key, x.weight) for x in out.loras] == [("valid-both", 0.8)]
    assert [(x.lora.key, x.weight) for x in out.loras_low_noise] == [("valid-low", 0.4), ("valid-both", 0.3)]

    warnings = [call.args[0] for call in ctx.logger.warning.call_args_list]
    assert len(warnings) == 9
    assert sum("component-targeted" in msg for msg in warnings) == 4
    assert sum("unsupported target" in msg and "'bogus'" in msg for msg in warnings) == 1
    assert sum("non-finite weight" in msg for msg in warnings) == 3
    assert sum("invalid weight" in msg for msg in warnings) == 1


def test_metadata_to_wan_loras_warns_on_conflicting_duplicate_weights_and_bad_low_noise_weight() -> None:
    tf, ctx = _make_wan_context(
        ["dup-high", "dup-low", "dup-both", "same-high", "bad-low-nan", "bad-low-inf", "bad-low-bool"]
    )
    md = MetadataField.model_validate(
        {
            "loras": [
                _wan_entry("dup-high", 0.5, "high"),
                _wan_entry("dup-high", 0.9, "high"),
                _wan_entry("dup-low", 0.4, "low"),
                _wan_entry("dup-low", 0.7, "low"),
                _wan_entry("dup-both", 0.6, "both", low_noise_weight=0.2),
                _wan_entry("dup-both", 0.9, "both", low_noise_weight=0.8),
                _wan_entry("same-high", 0.5, "high"),
                _wan_entry("same-high", 0.5, "high"),
                _wan_entry("bad-low-nan", 0.7, "both", low_noise_weight=float("nan")),
                _wan_entry("bad-low-inf", 0.6, "both", low_noise_weight=float("inf")),
                _wan_entry("bad-low-bool", 0.5, "both", low_noise_weight=False),
            ]
        }
    )

    out = MetadataToWanLorasInvocation(metadata=md, transformer=tf).invoke(ctx).transformer
    assert out is not None
    assert [(x.lora.key, x.weight) for x in out.loras] == [
        ("dup-high", 0.5),
        ("dup-both", 0.6),
        ("same-high", 0.5),
        ("bad-low-nan", 0.7),
        ("bad-low-inf", 0.6),
        ("bad-low-bool", 0.5),
    ]
    assert [(x.lora.key, x.weight) for x in out.loras_low_noise] == [
        ("dup-low", 0.4),
        ("dup-both", 0.2),
        ("bad-low-nan", 0.7),
        ("bad-low-inf", 0.6),
        ("bad-low-bool", 0.5),
    ]

    warnings = [call.args[0] for call in ctx.logger.warning.call_args_list]
    assert len(warnings) == 7
    assert sum("high-noise expert with conflicting weight" in msg for msg in warnings) == 2
    assert sum("low-noise expert with conflicting weight" in msg for msg in warnings) == 2
    assert sum("non-finite low_noise_weight" in msg for msg in warnings) == 2
    assert sum("invalid low_noise_weight" in msg for msg in warnings) == 1


@pytest.mark.parametrize("node_cls", [MetadataToLorasInvocation, MetadataToSDXLLorasInvocation])
def test_metadata_to_sd_loras_guards_weights_and_supports_legacy_lora_key(node_cls: type[Any]) -> None:
    base_type = (
        BaseModelType.StableDiffusionXL if node_cls is MetadataToSDXLLorasInvocation else BaseModelType.StableDiffusion1
    )
    missing_w = _make_lora_model("missing-w", base_type)
    none_w = _make_lora_model("none-w", base_type)
    bool_w = _make_lora_model("bool-w", base_type)
    nan_w = _make_lora_model("nan-w", base_type)
    inf_w = _make_lora_model("inf-w", base_type)
    ninf_w = _make_lora_model("ninf-w", base_type)
    str_w = _make_lora_model("str-w", base_type)
    legacy = _make_lora_model("legacy", base_type)
    models = {m.key: m for m in (missing_w, none_w, bool_w, nan_w, inf_w, ninf_w, str_w, legacy)}
    ctx = _make_mock_context(models)

    base_model = ModelIdentifierField(key="base", hash="h", name="Base", base=base_type, type=ModelType.Main)
    md = MetadataField.model_validate(
        {
            "loras": [
                {"model": missing_w.model_dump(exclude_none=True)},
                {"model": none_w.model_dump(exclude_none=True), "weight": None},
                {"model": bool_w.model_dump(exclude_none=True), "weight": True},
                _entry(nan_w, float("nan")),
                _entry(inf_w, float("inf")),
                _entry(ninf_w, float("-inf")),
                {"model": str_w.model_dump(exclude_none=True), "weight": "bad"},
                {"lora": legacy.model_dump(exclude_none=True), "weight": 0.65},
            ]
        }
    )

    kwargs: dict[str, Any] = {
        "metadata": md,
        "unet": UNetField(unet=base_model, scheduler=base_model, loras=[]),
        "clip": CLIPField(tokenizer=base_model, text_encoder=base_model, skipped_layers=0, loras=[]),
    }
    if node_cls is MetadataToSDXLLorasInvocation:
        kwargs["clip2"] = CLIPField(tokenizer=base_model, text_encoder=base_model, skipped_layers=0, loras=[])
    result = node_cls(**kwargs).invoke(ctx)

    assert result.unet is not None
    assert result.clip is not None
    assert [(item.lora.key, item.weight) for item in result.unet.loras] == [("legacy", 0.65)]
    assert [(item.lora.key, item.weight) for item in result.clip.loras] == [("legacy", 0.65)]
    if node_cls is MetadataToSDXLLorasInvocation:
        assert result.clip2 is not None
        assert [(item.lora.key, item.weight) for item in result.clip2.loras] == [("legacy", 0.65)]

    warnings = [call.args[0] for call in ctx.logger.warning.call_args_list]
    assert len(warnings) == 7
    assert sum("missing weight" in msg for msg in warnings) == 2
    assert sum("invalid weight" in msg for msg in warnings) == 2
    assert sum("non-finite weight" in msg for msg in warnings) == 3


def test_metadata_to_lora_collection_rejects_non_finite_and_bool_weights_without_false_conflict() -> None:
    nan_w = _make_lora_model("nan-w")
    inf_w = _make_lora_model("inf-w")
    ninf_w = _make_lora_model("ninf-w")
    bool_w = _make_lora_model("bool-w")
    valid = _make_lora_model("valid")
    models = {m.key: m for m in (nan_w, inf_w, ninf_w, bool_w, valid)}
    ctx = _make_mock_context(models)
    md = MetadataField.model_validate(
        {
            "loras": [
                _entry(nan_w, float("nan")),
                _entry(nan_w, float("nan")),
                _entry(inf_w, float("inf")),
                _entry(ninf_w, float("-inf")),
                {"model": bool_w.model_dump(exclude_none=True), "weight": True},
                _entry(valid, 0.7),
            ]
        }
    )

    result = MetadataToLorasCollectionInvocation(metadata=md, loras=[]).invoke(ctx)

    assert [(item.lora.key, item.weight) for item in result.lora] == [("valid", 0.7)]
    warnings = [call.args[0] for call in ctx.logger.warning.call_args_list]
    assert len(warnings) == 5
    assert sum("non-finite weight" in msg for msg in warnings) == 4
    assert sum("invalid weight" in msg and "True" in msg for msg in warnings) == 1
    assert not any("missing weight" in msg for msg in warnings)
    assert not any("conflicting weights" in msg for msg in warnings)


def test_lora_weight_edge_cases_and_invalid_then_valid_duplicates() -> None:
    zero_int = _make_lora_model("zero-int")
    zero_float = _make_lora_model("zero-float")
    neg_half = _make_lora_model("neg-half")
    str_nan = _make_lora_model("str-nan")
    str_inf = _make_lora_model("str-inf")
    list_w = _make_lora_model("list-w")
    dict_w = _make_lora_model("dict-w")
    huge_int = _make_lora_model("huge-int")
    inv_then_val = _make_lora_model("inv-then-val")
    models = {
        m.key: m for m in (zero_int, zero_float, neg_half, str_nan, str_inf, list_w, dict_w, huge_int, inv_then_val)
    }
    ctx = _make_mock_context(models)
    md = MetadataField.model_validate(
        {
            "loras": [
                _entry(zero_int, 0),
                _entry(zero_float, 0.0),
                _entry(neg_half, -0.5),
                {"model": str_nan.model_dump(exclude_none=True), "weight": "nan"},
                {"model": str_inf.model_dump(exclude_none=True), "weight": "inf"},
                {"model": list_w.model_dump(exclude_none=True), "weight": []},
                {"model": dict_w.model_dump(exclude_none=True), "weight": {}},
                {"model": huge_int.model_dump(exclude_none=True), "weight": 10**400},
                {"model": inv_then_val.model_dump(exclude_none=True), "weight": "bad"},
                _entry(inv_then_val, 0.4),
            ]
        }
    )

    result = MetadataToLorasCollectionInvocation(metadata=md, loras=[]).invoke(ctx)
    assert [(item.lora.key, item.weight) for item in result.lora] == [
        ("zero-int", 0.0),
        ("zero-float", 0.0),
        ("neg-half", -0.5),
        ("inv-then-val", 0.4),
    ]
    warnings = [call.args[0] for call in ctx.logger.warning.call_args_list]
    assert len(warnings) == 6
    assert sum("non-finite weight" in msg for msg in warnings) == 2
    assert sum("invalid weight" in msg for msg in warnings) == 4
    assert not any("conflicting weights" in msg for msg in warnings)


def test_metadata_to_wan_loras_single_expert_conflict_and_invalid_then_valid_duplicate() -> None:
    tf, ctx = _make_wan_context(["high-only-conflict", "low-only-conflict", "inv-then-val"])
    md = MetadataField.model_validate(
        {
            "loras": [
                _wan_entry("high-only-conflict", 0.6, "both", low_noise_weight=0.2),
                _wan_entry("high-only-conflict", 0.9, "both", low_noise_weight=0.2),
                _wan_entry("low-only-conflict", 0.6, "both", low_noise_weight=0.2),
                _wan_entry("low-only-conflict", 0.6, "both", low_noise_weight=0.8),
                _wan_entry("inv-then-val", 10**400, "high"),
                _wan_entry("inv-then-val", 0.35, "high"),
            ]
        }
    )

    out = MetadataToWanLorasInvocation(metadata=md, transformer=tf).invoke(ctx).transformer
    assert out is not None
    assert [(x.lora.key, x.weight) for x in out.loras] == [
        ("high-only-conflict", 0.6),
        ("low-only-conflict", 0.6),
        ("inv-then-val", 0.35),
    ]
    assert [(x.lora.key, x.weight) for x in out.loras_low_noise] == [
        ("high-only-conflict", 0.2),
        ("low-only-conflict", 0.2),
    ]
    warnings = [call.args[0] for call in ctx.logger.warning.call_args_list]
    assert len(warnings) == 3
    assert sum("high-noise expert with conflicting weight" in msg for msg in warnings) == 1
    assert sum("low-noise expert with conflicting weight" in msg for msg in warnings) == 1
    assert sum("invalid weight" in msg for msg in warnings) == 1


def test_metadata_to_sdxl_loras_routes_split_and_shared_text_encoder_targets() -> None:
    split = _make_lora_model("split-te", BaseModelType.StableDiffusionXL)
    te1_only = _make_lora_model("te1-only", BaseModelType.StableDiffusionXL)
    te2_only = _make_lora_model("te2-only", BaseModelType.StableDiffusionXL)
    legacy_te = _make_lora_model("legacy-te", BaseModelType.StableDiffusionXL)
    models = {m.key: m for m in (split, te1_only, te2_only, legacy_te)}
    ctx = _make_mock_context(models)
    base_model = ModelIdentifierField(
        key="sdxl-base", hash="h", name="SDXL", base=BaseModelType.StableDiffusionXL, type=ModelType.Main
    )
    md = MetadataField.model_validate(
        {
            "loras": [
                _entry(split, 0.4, "text_encoder_1"),
                _entry(split, 0.8, "text_encoder_2"),
                _entry(te1_only, 0.5, "text_encoder_1"),
                _entry(te2_only, 0.7, "text_encoder_2"),
                _entry(legacy_te, 0.6, "text_encoder"),
            ]
        }
    )

    result = MetadataToSDXLLorasInvocation(
        metadata=md,
        unet=UNetField(unet=base_model, scheduler=base_model, loras=[]),
        clip=CLIPField(tokenizer=base_model, text_encoder=base_model, skipped_layers=0, loras=[]),
        clip2=CLIPField(tokenizer=base_model, text_encoder=base_model, skipped_layers=0, loras=[]),
    ).invoke(ctx)

    assert result.unet is not None and result.unet.loras == []
    assert result.clip is not None
    assert result.clip2 is not None
    assert [(x.lora.key, x.weight) for x in result.clip.loras] == [
        ("split-te", 0.4),
        ("te1-only", 0.5),
        ("legacy-te", 0.6),
    ]
    assert [(x.lora.key, x.weight) for x in result.clip2.loras] == [
        ("split-te", 0.8),
        ("te2-only", 0.7),
        ("legacy-te", 0.6),
    ]
    ctx.logger.warning.assert_not_called()

    # Unconnected matching port skips silently without touching the other CLIP port.
    only_clip2 = MetadataToSDXLLorasInvocation(
        metadata=MetadataField.model_validate({"loras": [_entry(te1_only, 0.5, "text_encoder_1")]}),
        clip2=CLIPField(tokenizer=base_model, text_encoder=base_model, skipped_layers=0, loras=[]),
    ).invoke(ctx)
    assert only_clip2.clip is None
    assert only_clip2.clip2 is not None and only_clip2.clip2.loras == []
    ctx.logger.warning.assert_not_called()


@pytest.mark.parametrize("target", ["text_encoder_1", "text_encoder_2"])
def test_non_sdxl_lora_readers_warn_and_skip_split_text_encoder_targets(target: str) -> None:
    lora = _make_lora_model("split-te")
    base_model = ModelIdentifierField(
        key="sd1-base", hash="h", name="SD1", base=BaseModelType.StableDiffusion1, type=ModelType.Main
    )
    md = MetadataField.model_validate({"loras": [_entry(lora, 0.5, target)]})

    ctx_single = _make_mock_context({lora.key: lora})
    out_single = MetadataToLorasInvocation(
        metadata=md,
        unet=UNetField(unet=base_model, scheduler=base_model, loras=[]),
        clip=CLIPField(tokenizer=base_model, text_encoder=base_model, skipped_layers=0, loras=[]),
    ).invoke(ctx_single)
    assert out_single.unet is not None and out_single.unet.loras == []
    assert out_single.clip is not None and out_single.clip.loras == []
    ctx_single.logger.warning.assert_called_once()
    single_msg = ctx_single.logger.warning.call_args[0][0]
    assert target in single_msg and "Metadata To LoRAs" in single_msg

    ctx_col = _make_mock_context({lora.key: lora})
    out_col = MetadataToLorasCollectionInvocation(metadata=md, loras=[]).invoke(ctx_col)
    assert out_col.lora == []
    ctx_col.logger.warning.assert_called_once()
    col_msg = ctx_col.logger.warning.call_args[0][0]
    assert "component-targeted" in col_msg and target in col_msg

    tf, ctx_wan = _make_wan_context(["wan-te"])
    wan_md = MetadataField.model_validate({"loras": [_wan_entry("wan-te", 0.5, target)]})
    out_wan = MetadataToWanLorasInvocation(metadata=wan_md, transformer=tf).invoke(ctx_wan)
    assert out_wan.transformer is not None
    assert out_wan.transformer.loras == []
    assert out_wan.transformer.loras_low_noise == []
    ctx_wan.logger.warning.assert_called_once()
    wan_msg = ctx_wan.logger.warning.call_args[0][0]
    assert "component-targeted" in wan_msg and target in wan_msg


def test_metadata_to_sdxl_loras_separates_base_and_refiner_loras() -> None:
    base_lora = _make_lora_model("base-lora", BaseModelType.StableDiffusionXL)
    base_te1_lora = _make_lora_model("base-te1-lora", BaseModelType.StableDiffusionXL)
    refiner_lora = _make_lora_model("refiner-lora", BaseModelType.StableDiffusionXLRefiner)
    refiner_te2_lora = _make_lora_model("refiner-te2-lora", BaseModelType.StableDiffusionXLRefiner)
    models = {m.key: m for m in (base_lora, base_te1_lora, refiner_lora, refiner_te2_lora)}
    ctx = _make_mock_context(models)

    base_model = ModelIdentifierField(
        key="sdxl-base", hash="h-b", name="SDXL Base", base=BaseModelType.StableDiffusionXL, type=ModelType.Main
    )
    refiner_model = ModelIdentifierField(
        key="sdxl-refiner",
        hash="h-r",
        name="SDXL Refiner",
        base=BaseModelType.StableDiffusionXLRefiner,
        type=ModelType.Main,
    )
    md = MetadataField.model_validate(
        {
            "loras": [
                _entry(base_lora, 0.7, "unet"),
                _entry(base_te1_lora, 0.4, "text_encoder_1"),
            ],
            "refiner_loras": [
                _entry(refiner_lora, 0.5, "unet"),
                _entry(refiner_te2_lora, 0.6, "text_encoder_2"),
            ],
        }
    )

    base_out = MetadataToSDXLLorasInvocation(
        metadata=md,
        unet=UNetField(unet=base_model, scheduler=base_model, loras=[]),
        clip=CLIPField(tokenizer=base_model, text_encoder=base_model, skipped_layers=0, loras=[]),
        clip2=CLIPField(tokenizer=base_model, text_encoder=base_model, skipped_layers=0, loras=[]),
    ).invoke(ctx)
    assert base_out.unet is not None
    assert base_out.clip is not None
    assert base_out.clip2 is not None
    assert [(x.lora.key, x.weight) for x in base_out.unet.loras] == [("base-lora", 0.7)]
    assert [(x.lora.key, x.weight) for x in base_out.clip.loras] == [("base-te1-lora", 0.4)]
    assert base_out.clip2.loras == []

    refiner_out = MetadataToSDXLLorasInvocation(
        metadata=md,
        unet=UNetField(unet=refiner_model, scheduler=refiner_model, loras=[]),
        clip=CLIPField(tokenizer=refiner_model, text_encoder=refiner_model, skipped_layers=0, loras=[]),
        clip2=CLIPField(tokenizer=refiner_model, text_encoder=refiner_model, skipped_layers=0, loras=[]),
    ).invoke(ctx)
    assert refiner_out.unet is not None
    assert refiner_out.clip is not None
    assert refiner_out.clip2 is not None
    assert [(x.lora.key, x.weight) for x in refiner_out.unet.loras] == [("refiner-lora", 0.5)]
    assert refiner_out.clip.loras == []
    assert [(x.lora.key, x.weight) for x in refiner_out.clip2.loras] == [("refiner-te2-lora", 0.6)]

    # Without a UNet port wired, default to reading base "loras".
    no_unet_out = MetadataToSDXLLorasInvocation(
        metadata=md,
        clip=CLIPField(tokenizer=base_model, text_encoder=base_model, skipped_layers=0, loras=[]),
        clip2=CLIPField(tokenizer=base_model, text_encoder=base_model, skipped_layers=0, loras=[]),
    ).invoke(ctx)
    assert no_unet_out.unet is None
    assert no_unet_out.clip is not None
    assert no_unet_out.clip2 is not None
    assert [(x.lora.key, x.weight) for x in no_unet_out.clip.loras] == [("base-te1-lora", 0.4)]
    assert no_unet_out.clip2.loras == []
    ctx.logger.warning.assert_not_called()

    # With only the refiner's CLIP 2 wired (no UNet or CLIP 1), select refiner adapters.
    refiner_clip2_only = MetadataToSDXLLorasInvocation(
        metadata=md,
        clip2=CLIPField(tokenizer=refiner_model, text_encoder=refiner_model, skipped_layers=0, loras=[]),
    ).invoke(ctx)
    assert refiner_clip2_only.unet is None
    assert refiner_clip2_only.clip is None
    assert refiner_clip2_only.clip2 is not None
    assert [(x.lora.key, x.weight) for x in refiner_clip2_only.clip2.loras] == [("refiner-te2-lora", 0.6)]
    ctx.logger.warning.assert_not_called()

    # Explicit empty refiner_loras with only refiner CLIP 2 must stay empty (never fall back to base "loras").
    md_empty_refiner = MetadataField.model_validate(
        {
            "model": base_model.model_dump(exclude_none=True),
            "loras": [
                _entry(base_lora, 0.7, "unet"),
                _entry(base_te1_lora, 0.4, "text_encoder_1"),
                _entry(refiner_te2_lora, 0.8, "text_encoder_2"),
            ],
            "refiner_loras": [],
        }
    )
    refiner_clip2_empty = MetadataToSDXLLorasInvocation(
        metadata=md_empty_refiner,
        clip2=CLIPField(tokenizer=refiner_model, text_encoder=refiner_model, skipped_layers=0, loras=[]),
    ).invoke(ctx)
    assert refiner_clip2_empty.clip2 is not None
    assert refiner_clip2_empty.clip2.loras == []
    ctx.logger.warning.assert_not_called()

    # Omitted refiner_loras with a base main model must stay empty for refiner CLIP 2.
    md_no_refiner_key = MetadataField.model_validate(
        {
            "model": base_model.model_dump(exclude_none=True),
            "loras": [_entry(base_lora, 0.7, "unet"), _entry(refiner_te2_lora, 0.8, "text_encoder_2")],
        }
    )
    refiner_clip2_omitted = MetadataToSDXLLorasInvocation(
        metadata=md_no_refiner_key,
        clip2=CLIPField(tokenizer=refiner_model, text_encoder=refiner_model, skipped_layers=0, loras=[]),
    ).invoke(ctx)
    assert refiner_clip2_omitted.clip2 is not None
    assert refiner_clip2_omitted.clip2.loras == []
    ctx.logger.warning.assert_not_called()

    # Legacy standalone refiner record (metadata <= 1.5.0: refiner "model", no refiner_loras) falls back to "loras".
    md_legacy_refiner = MetadataField.model_validate(
        {
            "model": refiner_model.model_dump(exclude_none=True),
            "loras": [_entry(refiner_lora, 0.5, "unet"), _entry(refiner_te2_lora, 0.6, "text_encoder_2")],
        }
    )
    refiner_clip2_legacy = MetadataToSDXLLorasInvocation(
        metadata=md_legacy_refiner,
        clip2=CLIPField(tokenizer=refiner_model, text_encoder=refiner_model, skipped_layers=0, loras=[]),
    ).invoke(ctx)
    assert refiner_clip2_legacy.clip2 is not None
    assert [(x.lora.key, x.weight) for x in refiner_clip2_legacy.clip2.loras] == [("refiner-te2-lora", 0.6)]
    ctx.logger.warning.assert_not_called()

    # Mixed ports without UNet (base CLIP 1 + refiner CLIP 2) select loras vs refiner_loras independently.
    mixed_no_unet = MetadataToSDXLLorasInvocation(
        metadata=md,
        clip=CLIPField(tokenizer=base_model, text_encoder=base_model, skipped_layers=0, loras=[]),
        clip2=CLIPField(tokenizer=refiner_model, text_encoder=refiner_model, skipped_layers=0, loras=[]),
    ).invoke(ctx)
    assert mixed_no_unet.unet is None
    assert mixed_no_unet.clip is not None
    assert mixed_no_unet.clip2 is not None
    assert [(x.lora.key, x.weight) for x in mixed_no_unet.clip.loras] == [("base-te1-lora", 0.4)]
    assert [(x.lora.key, x.weight) for x in mixed_no_unet.clip2.loras] == [("refiner-te2-lora", 0.6)]
    ctx.logger.warning.assert_not_called()

    # Shared untargeted base adapter with refiner_loras: [] must only reach base CLIP 1, not refiner CLIP 2.
    shared_base_lora = _make_lora_model("shared-base-lora", BaseModelType.StableDiffusionXL)
    shared_ctx = _make_mock_context({**models, shared_base_lora.key: shared_base_lora})
    md_shared_empty_refiner = MetadataField.model_validate(
        {
            "model": base_model.model_dump(exclude_none=True),
            "loras": [_entry(shared_base_lora, 0.5)],
            "refiner_loras": [],
        }
    )
    mixed_shared_empty = MetadataToSDXLLorasInvocation(
        metadata=md_shared_empty_refiner,
        clip=CLIPField(tokenizer=base_model, text_encoder=base_model, skipped_layers=0, loras=[]),
        clip2=CLIPField(tokenizer=refiner_model, text_encoder=refiner_model, skipped_layers=0, loras=[]),
    ).invoke(shared_ctx)
    assert mixed_shared_empty.clip is not None
    assert mixed_shared_empty.clip2 is not None
    assert [(x.lora.key, x.weight) for x in mixed_shared_empty.clip.loras] == [("shared-base-lora", 0.5)]
    assert mixed_shared_empty.clip2.loras == []
    shared_ctx.logger.warning.assert_not_called()


def test_metadata_to_sdxl_loras_per_port_matrix_all_27_combinations() -> None:
    """Every (unet, clip, clip2) in {None, base, refiner}^3 selects loras vs refiner_loras per port,
    and legacy standalone refiner fallback merges both groups into one pass without double warnings."""
    from itertools import product

    shared_base = _make_lora_model("m-base", BaseModelType.StableDiffusionXL)
    shared_refiner = _make_lora_model("m-refiner", BaseModelType.StableDiffusionXLRefiner)
    ctx_models = {shared_base.key: shared_base, shared_refiner.key: shared_refiner}

    base_model = ModelIdentifierField(
        key="sdxl-base", hash="h-b", name="SDXL Base", base=BaseModelType.StableDiffusionXL, type=ModelType.Main
    )
    refiner_model = ModelIdentifierField(
        key="sdxl-refiner",
        hash="h-r",
        name="SDXL Refiner",
        base=BaseModelType.StableDiffusionXLRefiner,
        type=ModelType.Main,
    )
    model_by_kind = {"none": None, "base": base_model, "refiner": refiner_model}

    md_populated = MetadataField.model_validate(
        {
            "model": base_model.model_dump(exclude_none=True),
            "loras": [_entry(shared_base, 0.4)],
            "refiner_loras": [_entry(shared_refiner, 0.6)],
        }
    )
    md_empty_refiner = MetadataField.model_validate(
        {
            "model": base_model.model_dump(exclude_none=True),
            "loras": [_entry(shared_base, 0.4)],
            "refiner_loras": [],
        }
    )
    md_omitted_base = MetadataField.model_validate(
        {
            "model": base_model.model_dump(exclude_none=True),
            "loras": [_entry(shared_base, 0.4)],
        }
    )
    md_legacy_with_warn = MetadataField.model_validate(
        {
            "model": refiner_model.model_dump(exclude_none=True),
            "loras": [
                _entry(shared_refiner, 0.7),
                _entry(shared_refiner, 0.5, branch="positive"),
            ],
        }
    )

    for u_kind, c1_kind, c2_kind in product(("none", "base", "refiner"), repeat=3):
        u_model = model_by_kind[u_kind]
        c1_model = model_by_kind[c1_kind]
        c2_model = model_by_kind[c2_kind]
        kwargs: dict[str, Any] = {}
        if u_model is not None:
            kwargs["unet"] = UNetField(unet=u_model, scheduler=u_model, loras=[])
        if c1_model is not None:
            kwargs["clip"] = CLIPField(tokenizer=c1_model, text_encoder=c1_model, skipped_layers=0, loras=[])
        if c2_model is not None:
            kwargs["clip2"] = CLIPField(tokenizer=c2_model, text_encoder=c2_model, skipped_layers=0, loras=[])

        for label, md, exp_base, exp_ref, exp_warns in (
            ("populated", md_populated, [("m-base", 0.4)], [("m-refiner", 0.6)], 0),
            ("empty-refiner", md_empty_refiner, [("m-base", 0.4)], [], 0),
            ("omitted-base", md_omitted_base, [("m-base", 0.4)], [], 0),
            (
                "legacy-refiner",
                md_legacy_with_warn,
                [("m-refiner", 0.7)],
                [("m-refiner", 0.7)],
                1 if (u_kind != "none" or c1_kind != "none" or c2_kind != "none") else 0,
            ),
        ):
            ctx = _make_mock_context(ctx_models)
            out = MetadataToSDXLLorasInvocation(metadata=md, **kwargs).invoke(ctx)
            for port_name, kind, field in (
                ("unet", u_kind, out.unet),
                ("clip", c1_kind, out.clip),
                ("clip2", c2_kind, out.clip2),
            ):
                if kind == "none":
                    assert field is None, (label, u_kind, c1_kind, c2_kind, port_name)
                else:
                    assert field is not None, (label, u_kind, c1_kind, c2_kind, port_name)
                    expected = exp_ref if kind == "refiner" else exp_base
                    assert [(x.lora.key, x.weight) for x in field.loras] == expected, (
                        label,
                        u_kind,
                        c1_kind,
                        c2_kind,
                        port_name,
                    )
            assert ctx.logger.warning.call_count == exp_warns, (label, u_kind, c1_kind, c2_kind)


def test_metadata_to_sdxl_loras_skips_branch_scoped_entries_and_restores_unbranched() -> None:
    pos_lora = _make_lora_model("pos-lora", BaseModelType.StableDiffusionXL)
    neg_lora = _make_lora_model("neg-lora", BaseModelType.StableDiffusionXL)
    unbranched = _make_lora_model("unbranched", BaseModelType.StableDiffusionXL)
    models = {m.key: m for m in (pos_lora, neg_lora, unbranched)}
    ctx = _make_mock_context(models)
    base_model = ModelIdentifierField(
        key="sdxl-base", hash="h", name="SDXL", base=BaseModelType.StableDiffusionXL, type=ModelType.Main
    )
    md = MetadataField.model_validate(
        {
            "loras": [
                _entry(pos_lora, 0.5, "text_encoder_1", branch="positive"),
                _entry(neg_lora, 0.6, "text_encoder_2", branch="negative"),
                _entry(unbranched, 0.7, "text_encoder_1", branch=None),
            ]
        }
    )

    out = MetadataToSDXLLorasInvocation(
        metadata=md,
        unet=UNetField(unet=base_model, scheduler=base_model, loras=[]),
        clip=CLIPField(tokenizer=base_model, text_encoder=base_model, skipped_layers=0, loras=[]),
        clip2=CLIPField(tokenizer=base_model, text_encoder=base_model, skipped_layers=0, loras=[]),
    ).invoke(ctx)

    assert out.unet is not None and out.unet.loras == []
    assert out.clip is not None and [(x.lora.key, x.weight) for x in out.clip.loras] == [("unbranched", 0.7)]
    assert out.clip2 is not None and out.clip2.loras == []
    warnings = [call.args[0] for call in ctx.logger.warning.call_args_list]
    assert len(warnings) == 2
    assert any("branch-scoped" in msg and "pos-lora" in msg and "'positive'" in msg for msg in warnings)
    assert any("branch-scoped" in msg and "neg-lora" in msg and "'negative'" in msg for msg in warnings)


@pytest.mark.parametrize(
    ("pos_target", "neg_target"),
    [
        ("text_encoder_1", "text_encoder_2"),
        ("text_encoder_2", "text_encoder_1"),
    ],
)
def test_metadata_to_sdxl_loras_skips_swapped_branch_scoped_entries_without_guessing(
    pos_target: str, neg_target: str
) -> None:
    shared_lora = _make_lora_model("shared-lora", BaseModelType.StableDiffusionXL)
    ctx = _make_mock_context({shared_lora.key: shared_lora})
    base_model = ModelIdentifierField(
        key="sdxl-base", hash="h", name="SDXL", base=BaseModelType.StableDiffusionXL, type=ModelType.Main
    )
    md = MetadataField.model_validate(
        {
            "loras": [
                _entry(shared_lora, 0.4, pos_target, branch="positive"),
                _entry(shared_lora, 0.4, neg_target, branch="negative"),
            ]
        }
    )

    out = MetadataToSDXLLorasInvocation(
        metadata=md,
        unet=UNetField(unet=base_model, scheduler=base_model, loras=[]),
        clip=CLIPField(tokenizer=base_model, text_encoder=base_model, skipped_layers=0, loras=[]),
        clip2=CLIPField(tokenizer=base_model, text_encoder=base_model, skipped_layers=0, loras=[]),
    ).invoke(ctx)

    assert out.unet is not None and out.unet.loras == []
    assert out.clip is not None and out.clip.loras == []
    assert out.clip2 is not None and out.clip2.loras == []
    warnings = [call.args[0] for call in ctx.logger.warning.call_args_list]
    assert len(warnings) == 2
    assert all("branch-scoped" in msg for msg in warnings)
    assert not any("conflicting weights" in msg for msg in warnings)


def test_metadata_to_sdxl_loras_skips_conflicting_component_weights_and_keeps_non_conflicting() -> None:
    conflict = _make_lora_model("conflict-lora", BaseModelType.StableDiffusionXL)
    shadowed = _make_lora_model("shadowed-lora", BaseModelType.StableDiffusionXL)
    unwired_ok = _make_lora_model("unwired-ok", BaseModelType.StableDiffusionXL)
    models = {m.key: m for m in (conflict, shadowed, unwired_ok)}
    ctx = _make_mock_context(models)
    base_model = ModelIdentifierField(
        key="sdxl-base", hash="h", name="SDXL", base=BaseModelType.StableDiffusionXL, type=ModelType.Main
    )
    md = MetadataField.model_validate(
        {
            "loras": [
                _entry(conflict, 0.5, "unet"),
                _entry(conflict, 0.4, "text_encoder_1"),
                _entry(conflict, 0.8, "text_encoder_1"),
                _entry(shadowed, 0.2, "text_encoder_1"),
                _entry(shadowed, 0.9, "text_encoder_1"),
            ]
        }
    )

    out = MetadataToSDXLLorasInvocation(
        metadata=md,
        unet=UNetField(unet=base_model, scheduler=base_model, loras=[]),
        clip=CLIPField(
            tokenizer=base_model,
            text_encoder=base_model,
            skipped_layers=0,
            loras=[LoRAField(lora=shadowed, weight=0.33)],
        ),
        clip2=CLIPField(tokenizer=base_model, text_encoder=base_model, skipped_layers=0, loras=[]),
    ).invoke(ctx)

    assert out.unet is not None and [(x.lora.key, x.weight) for x in out.unet.loras] == [("conflict-lora", 0.5)]
    assert out.clip is not None and [(x.lora.key, x.weight) for x in out.clip.loras] == [("shadowed-lora", 0.33)]
    assert out.clip2 is not None and out.clip2.loras == []
    warnings = [call.args[0] for call in ctx.logger.warning.call_args_list]
    assert len(warnings) == 1
    assert "conflict-lora" in warnings[0] and "clip" in warnings[0] and "conflicting weights" in warnings[0]
    assert "[0.4, 0.8]" in warnings[0]

    # Entry targeting an unwired component must not poison conflict detection on wired components.
    ctx_unwired = _make_mock_context(models)
    md_unwired = MetadataField.model_validate(
        {
            "loras": [
                _entry(unwired_ok, 0.4, "text_encoder_1"),
                _entry(unwired_ok, 0.8, "text_encoder"),
            ]
        }
    )
    out_unwired = MetadataToSDXLLorasInvocation(
        metadata=md_unwired,
        clip2=CLIPField(tokenizer=base_model, text_encoder=base_model, skipped_layers=0, loras=[]),
    ).invoke(ctx_unwired)
    assert out_unwired.clip is None
    assert out_unwired.clip2 is not None
    assert [(x.lora.key, x.weight) for x in out_unwired.clip2.loras] == [("unwired-ok", 0.8)]
    ctx_unwired.logger.warning.assert_not_called()


def test_metadata_to_sdxl_loras_preserves_adapter_order() -> None:
    lora_a = _make_lora_model("lora-a", BaseModelType.StableDiffusionXL)
    lora_b = _make_lora_model("lora-b", BaseModelType.StableDiffusionXL)
    models = {m.key: m for m in (lora_a, lora_b)}
    ctx = _make_mock_context(models)
    base_model = ModelIdentifierField(
        key="sdxl-base", hash="h", name="SDXL", base=BaseModelType.StableDiffusionXL, type=ModelType.Main
    )
    md = MetadataField.model_validate(
        {
            "loras": [
                _entry(lora_a, 0.3, "unet"),
                _entry(lora_a, 0.4, "text_encoder_1"),
                _entry(lora_b, 0.6, "unet"),
                _entry(lora_b, 0.8, "text_encoder_1"),
            ]
        }
    )

    out = MetadataToSDXLLorasInvocation(
        metadata=md,
        unet=UNetField(unet=base_model, scheduler=base_model, loras=[]),
        clip=CLIPField(tokenizer=base_model, text_encoder=base_model, skipped_layers=0, loras=[]),
        clip2=CLIPField(tokenizer=base_model, text_encoder=base_model, skipped_layers=0, loras=[]),
    ).invoke(ctx)

    assert out.unet is not None and [(x.lora.key, x.weight) for x in out.unet.loras] == [
        ("lora-a", 0.3),
        ("lora-b", 0.6),
    ]
    assert out.clip is not None and [(x.lora.key, x.weight) for x in out.clip.loras] == [
        ("lora-a", 0.4),
        ("lora-b", 0.8),
    ]
    assert out.clip2 is not None and out.clip2.loras == []
    ctx.logger.warning.assert_not_called()


def test_metadata_to_sdxl_loras_legacy_standalone_refiner_fallback_rules() -> None:
    refiner_lora = _make_lora_model("ref-lora", BaseModelType.StableDiffusionXLRefiner)
    ctx = _make_mock_context({refiner_lora.key: refiner_lora})
    refiner_model = ModelIdentifierField(
        key="sdxl-refiner",
        hash="h-r",
        name="SDXL Refiner",
        base=BaseModelType.StableDiffusionXLRefiner,
        type=ModelType.Main,
    )
    base_model = ModelIdentifierField(
        key="sdxl-base",
        hash="h-b",
        name="SDXL Base",
        base=BaseModelType.StableDiffusionXL,
        type=ModelType.Main,
    )

    def _run_on_refiner(md: MetadataField) -> Any:
        return MetadataToSDXLLorasInvocation(
            metadata=md,
            unet=UNetField(unet=refiner_model, scheduler=refiner_model, loras=[]),
            clip=CLIPField(tokenizer=refiner_model, text_encoder=refiner_model, skipped_layers=0, loras=[]),
            clip2=CLIPField(tokenizer=refiner_model, text_encoder=refiner_model, skipped_layers=0, loras=[]),
        ).invoke(ctx)

    # Legacy standalone refiner record (metadata 1.5.0, no refiner_loras key): falls back to "loras".
    legacy_md = MetadataField.model_validate(
        {
            "model": refiner_model.model_dump(exclude_none=True),
            "loras": [_entry(refiner_lora, 0.7)],
            "_metadata_version": "1.5.0",
        }
    )
    legacy_out = _run_on_refiner(legacy_md)
    assert [(x.lora.key, x.weight) for x in legacy_out.unet.loras] == [("ref-lora", 0.7)]
    assert [(x.lora.key, x.weight) for x in legacy_out.clip.loras] == [("ref-lora", 0.7)]
    assert [(x.lora.key, x.weight) for x in legacy_out.clip2.loras] == [("ref-lora", 0.7)]

    # Explicit empty refiner_loras overrides fallback even for a refiner model record.
    explicit_empty_md = MetadataField.model_validate(
        {
            "model": refiner_model.model_dump(exclude_none=True),
            "loras": [_entry(refiner_lora, 0.7)],
            "refiner_loras": [],
        }
    )
    explicit_empty_out = _run_on_refiner(explicit_empty_md)
    assert explicit_empty_out.unet.loras == []
    assert explicit_empty_out.clip.loras == []
    assert explicit_empty_out.clip2.loras == []

    # Base-only SDXL record lacking refiner_loras must never supply refiner adapters.
    base_only_md = MetadataField.model_validate(
        {
            "model": base_model.model_dump(exclude_none=True),
            "loras": [_entry(refiner_lora, 0.7)],
        }
    )
    base_only_out = _run_on_refiner(base_only_md)
    assert base_only_out.unet.loras == []
    assert base_only_out.clip.loras == []
    assert base_only_out.clip2.loras == []
    ctx.logger.warning.assert_not_called()


def test_sibling_lora_readers_skip_branch_scoped_entries_and_handle_conflicts() -> None:
    branch_lora = _make_lora_model("branch-lora")
    conflict = _make_lora_model("conflict")
    shadowed = _make_lora_model("shadowed")
    valid = _make_lora_model("valid")
    models = {m.key: m for m in (branch_lora, conflict, shadowed, valid)}
    base_model = ModelIdentifierField(
        key="sd1-base", hash="h", name="SD1", base=BaseModelType.StableDiffusion1, type=ModelType.Main
    )

    # MetadataToLorasInvocation: branch skipped, conflict skips clip while keeping unet, shadowed wins silently.
    ctx_single = _make_mock_context(models)
    md_single = MetadataField.model_validate(
        {
            "loras": [
                _entry(branch_lora, 0.5, branch="positive"),
                _entry(conflict, 0.5, "unet"),
                _entry(conflict, 0.4, "text_encoder"),
                _entry(conflict, 0.8, "text_encoder"),
                _entry(shadowed, 0.2, "text_encoder"),
                _entry(shadowed, 0.9, "text_encoder"),
                _entry(valid, 0.6),
            ]
        }
    )
    out_single = MetadataToLorasInvocation(
        metadata=md_single,
        unet=UNetField(unet=base_model, scheduler=base_model, loras=[]),
        clip=CLIPField(
            tokenizer=base_model,
            text_encoder=base_model,
            skipped_layers=0,
            loras=[LoRAField(lora=shadowed, weight=0.33)],
        ),
    ).invoke(ctx_single)
    assert out_single.unet is not None
    assert [(x.lora.key, x.weight) for x in out_single.unet.loras] == [("conflict", 0.5), ("valid", 0.6)]
    assert out_single.clip is not None
    assert [(x.lora.key, x.weight) for x in out_single.clip.loras] == [("shadowed", 0.33), ("valid", 0.6)]
    single_warnings = [call.args[0] for call in ctx_single.logger.warning.call_args_list]
    assert len(single_warnings) == 2
    assert any("branch-scoped" in msg and "branch-lora" in msg for msg in single_warnings)
    assert any("conflicting weights" in msg and "clip" in msg and "conflict" in msg for msg in single_warnings)

    # MetadataToLorasCollectionInvocation: branch skipped without poisoning unbranched entry.
    ctx_col = _make_mock_context(models)
    md_col = MetadataField.model_validate(
        {
            "loras": [
                _entry(branch_lora, 0.5, branch="negative"),
                _entry(valid, 0.6),
                _entry(valid, 0.9, branch="positive"),
            ]
        }
    )
    out_col = MetadataToLorasCollectionInvocation(metadata=md_col, loras=[]).invoke(ctx_col)
    assert [(x.lora.key, x.weight) for x in out_col.lora] == [("valid", 0.6)]
    col_warnings = [call.args[0] for call in ctx_col.logger.warning.call_args_list]
    assert len(col_warnings) == 2
    assert all("branch-scoped" in msg for msg in col_warnings)

    # MetadataToWanLorasInvocation: branch skipped.
    tf, ctx_wan = _make_wan_context(["wan-branch", "wan-ok"])
    md_wan = MetadataField.model_validate(
        {
            "loras": [
                _wan_entry("wan-branch", 0.5, "high", branch="positive"),
                _wan_entry("wan-ok", 0.7, "low"),
            ]
        }
    )
    out_wan = MetadataToWanLorasInvocation(metadata=md_wan, transformer=tf).invoke(ctx_wan)
    assert out_wan.transformer is not None
    assert out_wan.transformer.loras == []
    assert [(x.lora.key, x.weight) for x in out_wan.transformer.loras_low_noise] == [("wan-ok", 0.7)]
    wan_warnings = [call.args[0] for call in ctx_wan.logger.warning.call_args_list]
    assert len(wan_warnings) == 1
    assert "branch-scoped" in wan_warnings[0] and "wan-branch" in wan_warnings[0]


def test_all_lora_readers_skip_global_and_regional_scoped_entries_without_conflict() -> None:
    regional_lora = _make_lora_model("regional-lora")
    global_lora = _make_lora_model("global-lora")
    unscoped_lora = _make_lora_model("unscoped-lora")
    models = {m.key: m for m in (regional_lora, global_lora, unscoped_lora)}
    base_model = ModelIdentifierField(
        key="sd1-base", hash="h", name="SD1", base=BaseModelType.StableDiffusion1, type=ModelType.Main
    )
    sdxl_base = ModelIdentifierField(
        key="sdxl-base", hash="h-xl", name="SDXL", base=BaseModelType.StableDiffusionXL, type=ModelType.Main
    )

    md_common = MetadataField.model_validate(
        {
            "loras": [
                _entry(regional_lora, 0.4, scope="regional"),
                _entry(global_lora, 0.5, scope="global"),
                _entry(unscoped_lora, 0.6, scope=None),
                # Scoped entry with a different weight for the same model_key must not trigger a conflict.
                _entry(unscoped_lora, 0.9, scope="regional"),
                _entry(unscoped_lora, 0.2, scope="global"),
            ]
        }
    )

    # MetadataToSDXLLorasInvocation
    ctx_sdxl = _make_mock_context(models)
    out_sdxl = MetadataToSDXLLorasInvocation(
        metadata=md_common,
        unet=UNetField(unet=sdxl_base, scheduler=sdxl_base, loras=[]),
        clip=CLIPField(tokenizer=sdxl_base, text_encoder=sdxl_base, skipped_layers=0, loras=[]),
        clip2=CLIPField(tokenizer=sdxl_base, text_encoder=sdxl_base, skipped_layers=0, loras=[]),
    ).invoke(ctx_sdxl)
    assert out_sdxl.unet is not None and [(x.lora.key, x.weight) for x in out_sdxl.unet.loras] == [
        ("unscoped-lora", 0.6)
    ]
    assert out_sdxl.clip is not None and [(x.lora.key, x.weight) for x in out_sdxl.clip.loras] == [
        ("unscoped-lora", 0.6)
    ]
    assert out_sdxl.clip2 is not None and [(x.lora.key, x.weight) for x in out_sdxl.clip2.loras] == [
        ("unscoped-lora", 0.6)
    ]
    sdxl_warnings = [call.args[0] for call in ctx_sdxl.logger.warning.call_args_list]
    assert len(sdxl_warnings) == 4
    assert sum("Skipping scoped LoRA" in msg and "scope='regional'" in msg for msg in sdxl_warnings) == 2
    assert sum("Skipping scoped LoRA" in msg and "scope='global'" in msg for msg in sdxl_warnings) == 2
    assert all("Metadata To SDXL LoRAs" in msg for msg in sdxl_warnings)
    assert not any("conflicting weights" in msg for msg in sdxl_warnings)

    # MetadataToLorasInvocation
    ctx_single = _make_mock_context(models)
    out_single = MetadataToLorasInvocation(
        metadata=md_common,
        unet=UNetField(unet=base_model, scheduler=base_model, loras=[]),
        clip=CLIPField(tokenizer=base_model, text_encoder=base_model, skipped_layers=0, loras=[]),
    ).invoke(ctx_single)
    assert out_single.unet is not None and [(x.lora.key, x.weight) for x in out_single.unet.loras] == [
        ("unscoped-lora", 0.6)
    ]
    assert out_single.clip is not None and [(x.lora.key, x.weight) for x in out_single.clip.loras] == [
        ("unscoped-lora", 0.6)
    ]
    single_warnings = [call.args[0] for call in ctx_single.logger.warning.call_args_list]
    assert len(single_warnings) == 4
    assert sum("Skipping scoped LoRA" in msg and "scope='regional'" in msg for msg in single_warnings) == 2
    assert sum("Skipping scoped LoRA" in msg and "scope='global'" in msg for msg in single_warnings) == 2
    assert all("Metadata To LoRAs" in msg for msg in single_warnings)
    assert not any("conflicting weights" in msg for msg in single_warnings)

    # MetadataToLorasCollectionInvocation
    ctx_col = _make_mock_context(models)
    out_col = MetadataToLorasCollectionInvocation(metadata=md_common, loras=[]).invoke(ctx_col)
    assert [(x.lora.key, x.weight) for x in out_col.lora] == [("unscoped-lora", 0.6)]
    col_warnings = [call.args[0] for call in ctx_col.logger.warning.call_args_list]
    assert len(col_warnings) == 4
    assert sum("Skipping scoped LoRA" in msg and "scope='regional'" in msg for msg in col_warnings) == 2
    assert sum("Skipping scoped LoRA" in msg and "scope='global'" in msg for msg in col_warnings) == 2
    assert all("Metadata To LoRA Collection" in msg for msg in col_warnings)
    assert not any("conflicting weights" in msg for msg in col_warnings)

    # MetadataToWanLorasInvocation
    tf, ctx_wan = _make_wan_context(["wan-regional", "wan-global", "wan-ok"])
    md_wan = MetadataField.model_validate(
        {
            "loras": [
                _wan_entry("wan-regional", 0.4, "high", scope="regional"),
                _wan_entry("wan-global", 0.5, "low", scope="global"),
                _wan_entry("wan-ok", 0.7, "low"),
                _wan_entry("wan-ok", 0.9, "low", scope="regional"),
                _wan_entry("wan-ok", 0.2, "low", scope="global"),
            ]
        }
    )
    out_wan = MetadataToWanLorasInvocation(metadata=md_wan, transformer=tf).invoke(ctx_wan)
    assert out_wan.transformer is not None
    assert out_wan.transformer.loras == []
    assert [(x.lora.key, x.weight) for x in out_wan.transformer.loras_low_noise] == [("wan-ok", 0.7)]
    wan_warnings = [call.args[0] for call in ctx_wan.logger.warning.call_args_list]
    assert len(wan_warnings) == 4
    assert sum("Skipping scoped LoRA" in msg and "scope='regional'" in msg for msg in wan_warnings) == 2
    assert sum("Skipping scoped LoRA" in msg and "scope='global'" in msg for msg in wan_warnings) == 2
    assert all("Metadata To Wan LoRAs" in msg for msg in wan_warnings)
    assert not any("conflicting weight" in msg for msg in wan_warnings)


@pytest.mark.parametrize("scope", ["regional", "global"])
def test_metadata_to_sdxl_loras_round8_scoped_text_encoder_round_trip(scope: str) -> None:
    lora_a = _make_lora_model("lora-a", BaseModelType.StableDiffusionXL)
    ctx = _make_mock_context({lora_a.key: lora_a})
    base_model = ModelIdentifierField(
        key="sdxl-base", hash="h", name="SDXL", base=BaseModelType.StableDiffusionXL, type=ModelType.Main
    )
    md = MetadataField.model_validate(
        {
            "loras": [
                _entry(lora_a, 0.4, "unet"),
                _entry(lora_a, 0.4, "text_encoder", scope=scope),
            ]
        }
    )

    out = MetadataToSDXLLorasInvocation(
        metadata=md,
        unet=UNetField(unet=base_model, scheduler=base_model, loras=[]),
        clip=CLIPField(tokenizer=base_model, text_encoder=base_model, skipped_layers=0, loras=[]),
        clip2=CLIPField(tokenizer=base_model, text_encoder=base_model, skipped_layers=0, loras=[]),
    ).invoke(ctx)

    assert out.unet is not None and [(x.lora.key, x.weight) for x in out.unet.loras] == [("lora-a", 0.4)]
    assert out.clip is not None and out.clip.loras == []
    assert out.clip2 is not None and out.clip2.loras == []
    warnings = [call.args[0] for call in ctx.logger.warning.call_args_list]
    assert len(warnings) == 1
    assert "Skipping scoped LoRA" in warnings[0]
    assert f"scope={scope!r}" in warnings[0]
    assert "lora-a" in warnings[0]


def test_metadata_to_sdxl_loras_round8_uniform_untargeted_round_trip() -> None:
    lora_a = _make_lora_model("lora-a", BaseModelType.StableDiffusionXL)
    ctx = _make_mock_context({lora_a.key: lora_a})
    base_model = ModelIdentifierField(
        key="sdxl-base", hash="h", name="SDXL", base=BaseModelType.StableDiffusionXL, type=ModelType.Main
    )
    md = MetadataField.model_validate(
        {
            "loras": [
                _entry(lora_a, 0.4, scope=None),
            ]
        }
    )

    out = MetadataToSDXLLorasInvocation(
        metadata=md,
        unet=UNetField(unet=base_model, scheduler=base_model, loras=[]),
        clip=CLIPField(tokenizer=base_model, text_encoder=base_model, skipped_layers=0, loras=[]),
        clip2=CLIPField(tokenizer=base_model, text_encoder=base_model, skipped_layers=0, loras=[]),
    ).invoke(ctx)

    assert out.unet is not None and [(x.lora.key, x.weight) for x in out.unet.loras] == [("lora-a", 0.4)]
    assert out.clip is not None and [(x.lora.key, x.weight) for x in out.clip.loras] == [("lora-a", 0.4)]
    assert out.clip2 is not None and [(x.lora.key, x.weight) for x in out.clip2.loras] == [("lora-a", 0.4)]
    ctx.logger.warning.assert_not_called()
