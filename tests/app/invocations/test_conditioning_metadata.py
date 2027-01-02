from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from transformers import CLIPTextModel, CLIPTokenizer

from invokeai.app.invocations.fields import (
    AnimaConditioningField,
    CogView4ConditioningField,
    ConditioningField,
    ErnieImageConditioningField,
    Flux3ConditioningField,
    FluxConditioningField,
    Ideogram4ConditioningField,
    Krea2ConditioningField,
    LatentsField,
    LoRAMetadataField,
    LTX2ConditioningField,
    MetadataField,
    MiniMaxH3ConditioningField,
    ModelIdentifierField,
    MossImageConditioningField,
    QwenImage21ConditioningField,
    QwenImageConditioningField,
    SD3ConditioningField,
    TensorField,
    WanConditioningField,
    ZImageConditioningField,
)
from invokeai.app.invocations.krea2.krea2_conditioning_rebalance import (
    _NUM_TEXT_LAYERS,
    Krea2ConditioningRebalanceInvocation,
)
from invokeai.app.invocations.krea2.krea2_denoise import Krea2DenoiseInvocation
from invokeai.app.invocations.krea2.krea2_seed_variance import Krea2SeedVarianceInvocation
from invokeai.app.invocations.ltx2.ltx2_denoise import LTX2DenoiseInvocation
from invokeai.app.invocations.metadata import (
    build_denoise_metadata,
    extract_conditioning_metadata,
    extract_encoder_model,
    extract_loras_metadata,
    merge_denoise_and_conditioning_loras,
    serialize_lora_metadata,
)
from invokeai.app.invocations.metadata_linked import MetadataToStringCollectionInvocation
from invokeai.app.invocations.model import (
    CLIPField,
    GlmEncoderField,
    LoRAField,
    LTX2TextEncoderField,
    LTX2TransformerField,
    MiniMaxH3TextEncoderField,
    Mistral3EncoderField,
    MistralEncoderField,
    Qwen3EncoderField,
    Qwen3VLEncoderField,
    Qwen35EncoderField,
    QwenVLEncoderField,
    T5EncoderField,
    TransformerField,
    UNetField,
    WanT5EncoderField,
)
from invokeai.app.invocations.sd.denoise_latents import DenoiseLatentsInvocation
from invokeai.app.invocations.text_encoder.anima_text_encoder import AnimaTextEncoderInvocation
from invokeai.app.invocations.text_encoder.cogview4_text_encoder import CogView4TextEncoderInvocation
from invokeai.app.invocations.text_encoder.compel import (
    CompelInvocation,
    SDXLCompelPromptInvocation,
    SDXLPromptInvocationBase,
    SDXLRefinerCompelPromptInvocation,
)
from invokeai.app.invocations.text_encoder.ernie_image_text_encoder import ErnieImageTextEncoderInvocation
from invokeai.app.invocations.text_encoder.flux2_dev_text_encoder import Flux2DevTextEncoderInvocation
from invokeai.app.invocations.text_encoder.flux2_klein_text_encoder import Flux2KleinTextEncoderInvocation
from invokeai.app.invocations.text_encoder.flux3_text_encoder import Flux3TextEncoderInvocation
from invokeai.app.invocations.text_encoder.flux_text_encoder import FluxTextEncoderInvocation
from invokeai.app.invocations.text_encoder.ideogram4_text_encoder import Ideogram4TextEncoderInvocation
from invokeai.app.invocations.text_encoder.krea2_text_encoder import Krea2TextEncoderInvocation
from invokeai.app.invocations.text_encoder.lora_tracking import record_candidate_lora, track_patch_candidates
from invokeai.app.invocations.text_encoder.ltx2_text_encoder import LTX2TextEncoderInvocation
from invokeai.app.invocations.text_encoder.minimax_h3_text_encoder import MiniMaxH3TextEncoderInvocation
from invokeai.app.invocations.text_encoder.moss_image_text_encoder import MossImageTextEncoderInvocation
from invokeai.app.invocations.text_encoder.qwen_image_2_1_text_encoder import QwenImage21TextEncoderInvocation
from invokeai.app.invocations.text_encoder.qwen_image_text_encoder import QwenImageTextEncoderInvocation
from invokeai.app.invocations.text_encoder.sd3_text_encoder import Sd3TextEncoderInvocation
from invokeai.app.invocations.text_encoder.wan_text_encoder import WanTextEncoderInvocation
from invokeai.app.invocations.text_encoder.z_image_text_encoder import ZImageTextEncoderInvocation
from invokeai.app.invocations.z_image.z_image_denoise import ZImageDenoiseInvocation
from invokeai.app.invocations.z_image.z_image_seed_variance_enhancer import ZImageSeedVarianceEnhancerInvocation
from invokeai.backend.model_manager.taxonomy import BaseModelType, ModelType, SubModelType
from invokeai.backend.patches.model_patch_raw import ModelPatchRaw
from invokeai.backend.stable_diffusion.diffusion.conditioning_data import (
    ConditioningFieldData,
    Krea2ConditioningInfo,
    ZImageConditioningInfo,
)


def _record_stub_loras(loras) -> None:
    """Simulate LayerPatcher applying all yielded LoRAs inside a monkeypatched encoder helper."""
    if not loras:
        return
    with track_patch_candidates() as on_patch_applied:
        for idx, lora in enumerate(loras):
            record_candidate_lora(lora)
            if on_patch_applied is not None:
                on_patch_applied(idx)


def _make_model_id(
    key: str = "model-key-1",
    name: str = "test-model",
    base: BaseModelType = BaseModelType.Flux,
    model_type: ModelType = ModelType.Main,
    submodel_type: SubModelType | None = SubModelType.Transformer,
) -> ModelIdentifierField:
    return ModelIdentifierField(
        key=key,
        hash="blake3:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
        name=name,
        base=base,
        type=model_type,
        submodel_type=submodel_type,
    )


def _mock_context(saved_names: list[str] | None = None) -> SimpleNamespace:
    storage: dict[str, ConditioningFieldData] = {}
    names = saved_names if saved_names is not None else []

    def _save(data: ConditioningFieldData) -> str:
        name = f"cond_{len(names)}"
        names.append(name)
        storage[name] = data
        return name

    def _load(name: str) -> ConditioningFieldData:
        return storage[name]

    @contextmanager
    def _model_on_device(*args, **kwargs):
        mock_text_encoder = MagicMock(spec=CLIPTextModel)
        mock_text_encoder.dtype = torch.float32
        yield ({}, mock_text_encoder)

    def _load_model(model_id):
        mock_loaded = MagicMock()
        mock_loaded.config = SimpleNamespace(base=BaseModelType.StableDiffusion1)
        mock_loaded.model = MagicMock(spec=ModelPatchRaw)
        mock_loaded.compute_device = torch.device("cpu")
        mock_loaded.model_in_ram.return_value = False
        mock_loaded.model_on_device = _model_on_device
        mock_loaded.__enter__.return_value = MagicMock(spec=CLIPTokenizer)
        return mock_loaded

    return SimpleNamespace(
        conditioning=SimpleNamespace(save=_save, load=_load, _storage=storage),
        util=SimpleNamespace(signal_progress=lambda *_: None),
        models=SimpleNamespace(load=_load_model),
        config=SimpleNamespace(get=lambda: SimpleNamespace(log_tokenization=False)),
    )


# -------------------------------------------------------------------------------------------------
# 1. Text Encoder Output Metadata
# -------------------------------------------------------------------------------------------------


def test_compel_output_metadata(monkeypatch) -> None:
    clip_id = _make_model_id(
        key="clip-sd1", name="CLIP SD1", base=BaseModelType.StableDiffusion1, model_type=ModelType.CLIPEmbed
    )
    lora_id = _make_model_id(key="lora-1", name="LoRA 1", model_type=ModelType.LoRA, submodel_type=None)
    lora_field = LoRAField(lora=lora_id, weight=0.85)

    node = CompelInvocation(
        prompt="a mystical forest at dusk",
        clip=CLIPField(
            tokenizer=_make_model_id(key="tok", model_type=ModelType.Main),
            text_encoder=clip_id,
            skipped_layers=2,
            loras=[lora_field],
        ),
    )

    mock_compel_instance = MagicMock()
    mock_compel_instance.build_conditioning_tensor_for_conjunction.return_value = (torch.zeros(1, 77, 768), None)
    mock_compel_cls = MagicMock(return_value=mock_compel_instance)
    mock_compel_cls.parse_prompt_string.return_value = MagicMock()
    monkeypatch.setattr("invokeai.app.invocations.text_encoder.compel.Compel", mock_compel_cls)

    @contextmanager
    def _dummy_load_ti(*args, **kwargs):
        yield []

    monkeypatch.setattr("invokeai.app.invocations.text_encoder.compel.load_textual_inversions", _dummy_load_ti)

    @contextmanager
    def _dummy_ctx(*args, **kwargs):
        yield

    @contextmanager
    def _consume_patches(model, patches, *args, **kwargs):
        on_patch_applied = kwargs.get("on_patch_applied")
        for idx, _patch_spec in enumerate(patches):
            if on_patch_applied is not None:
                on_patch_applied(idx)
        yield

    @contextmanager
    def _dummy_ti(*args, **kwargs):
        yield (MagicMock(), MagicMock())

    monkeypatch.setattr(
        "invokeai.app.invocations.text_encoder.compel.LayerPatcher.apply_smart_model_patches", _consume_patches
    )
    monkeypatch.setattr("invokeai.app.invocations.text_encoder.compel.ModelPatcher.apply_clip_skip", _dummy_ctx)
    monkeypatch.setattr("invokeai.app.invocations.text_encoder.compel.ModelPatcher.apply_ti", _dummy_ti)

    ctx = _mock_context()
    output = node.invoke(ctx)

    cond = output.conditioning
    assert isinstance(cond, ConditioningField)
    assert cond.prompt == "a mystical forest at dusk"
    assert cond.skipped_layers == 2
    assert cond.loras is not None
    assert len(cond.loras) == 1
    assert cond.loras[0].model.key == "lora-1"
    assert cond.loras[0].weight == 0.85


def test_sdxl_compel_prompt_output_metadata(monkeypatch) -> None:
    clip1_id = _make_model_id(
        key="clip-l", name="CLIP-L", base=BaseModelType.StableDiffusionXL, model_type=ModelType.CLIPEmbed
    )
    clip2_id = _make_model_id(
        key="clip-g", name="CLIP-G", base=BaseModelType.StableDiffusionXL, model_type=ModelType.CLIPEmbed
    )
    lora1 = LoRAField(lora=_make_model_id(key="lora-sdxl-1", model_type=ModelType.LoRA, submodel_type=None), weight=0.6)
    lora2 = LoRAField(lora=_make_model_id(key="lora-sdxl-2", model_type=ModelType.LoRA, submodel_type=None), weight=0.4)

    node = SDXLCompelPromptInvocation(
        prompt="snowy mountain peak",
        style="cinematic photograph, sharp focus",
        clip=CLIPField(
            tokenizer=_make_model_id(key="tok1", model_type=ModelType.Main),
            text_encoder=clip1_id,
            skipped_layers=1,
            loras=[lora1],
        ),
        clip2=CLIPField(
            tokenizer=_make_model_id(key="tok2", model_type=ModelType.Main),
            text_encoder=clip2_id,
            skipped_layers=0,
            loras=[lora2],
        ),
    )

    def _fake_sdxl_compel(_self, _ctx, _clip, _prompt, _is_style, _empty_style, zero_on_empty=False):
        _record_stub_loras(_clip.loras)
        return (torch.zeros(1, 77, 768), torch.zeros(1, 1280))

    monkeypatch.setattr(SDXLPromptInvocationBase, "run_clip_compel", _fake_sdxl_compel)

    ctx = _mock_context()
    output = node.invoke(ctx)

    cond = output.conditioning
    assert isinstance(cond, ConditioningField)
    assert cond.prompt == "snowy mountain peak"
    assert cond.style_prompt == "cinematic photograph, sharp focus"
    assert cond.skipped_layers == 1
    assert cond.loras is not None
    assert len(cond.loras) == 2
    assert cond.loras[0].model.key == "lora-sdxl-1"
    assert cond.loras[0].weight == 0.6
    assert cond.loras[1].model.key == "lora-sdxl-2"
    assert cond.loras[1].weight == 0.4


def test_sdxl_refiner_compel_prompt_output_metadata(monkeypatch) -> None:
    clip2_id = _make_model_id(
        key="clip-g-refiner",
        name="CLIP-G Refiner",
        base=BaseModelType.StableDiffusionXLRefiner,
        model_type=ModelType.CLIPEmbed,
    )
    lora1 = LoRAField(
        lora=_make_model_id(key="lora-refiner", model_type=ModelType.LoRA, submodel_type=None), weight=0.7
    )

    node = SDXLRefinerCompelPromptInvocation(
        style="hyperrealistic portrait",
        aesthetic_score=7.8,
        clip2=CLIPField(
            tokenizer=_make_model_id(key="tok-ref", model_type=ModelType.Main),
            text_encoder=clip2_id,
            skipped_layers=0,
            loras=[lora1],
        ),
    )

    def _fake_refiner_compel(_self, _ctx, _clip, _prompt, _is_style, _empty_style, zero_on_empty=False):
        _record_stub_loras(_clip.loras)
        return (torch.zeros(1, 77, 1280), torch.zeros(1, 1280))

    monkeypatch.setattr(SDXLPromptInvocationBase, "run_clip_compel", _fake_refiner_compel)

    ctx = _mock_context()
    output = node.invoke(ctx)

    cond = output.conditioning
    assert isinstance(cond, ConditioningField)
    assert cond.style_prompt == "hyperrealistic portrait"
    assert cond.aesthetic_score == 7.8
    assert cond.loras is not None
    assert len(cond.loras) == 1
    assert cond.loras[0].model.key == "lora-refiner"
    assert cond.loras[0].weight == 0.7


def test_ideogram4_text_encoder_output_metadata(monkeypatch) -> None:
    encoder_id = _make_model_id(
        key="ideo-qwen", name="Qwen3 4B", base=BaseModelType.Ideogram4, model_type=ModelType.CLIPEmbed
    )
    lora1 = LoRAField(lora=_make_model_id(key="lora-ideo", model_type=ModelType.LoRA, submodel_type=None), weight=0.9)

    node = Ideogram4TextEncoderInvocation(
        prompt="sunset beach with neon clouds",
        qwen3_encoder=Qwen3EncoderField(
            tokenizer=_make_model_id(key="tok", model_type=ModelType.Main),
            text_encoder=encoder_id,
            loras=[lora1],
        ),
    )

    monkeypatch.setattr(
        "invokeai.app.invocations.text_encoder.ideogram4_text_encoder.peak_dequant_transient_bytes",
        lambda *args, **kwargs: 0,
    )
    monkeypatch.setattr(
        "invokeai.app.invocations.text_encoder.ideogram4_text_encoder.encode_qwen3vl_prompt",
        lambda *args, **kwargs: torch.zeros(1, 128, 4096),
    )

    ctx = _mock_context()
    output = node.invoke(ctx)

    cond = output.conditioning
    assert isinstance(cond, Ideogram4ConditioningField)
    assert cond.prompt == "sunset beach with neon clouds"
    assert cond.qwen3_vl_encoder == encoder_id
    assert cond.loras is None

    # Verify color_palette attribute preservation and extraction (list[str])
    cond_with_palette = cond.model_copy(update={"color_palette": ["#ff7f50", "#008080", "#ffbf00"]})
    extracted = extract_conditioning_metadata(cond_with_palette)
    assert extracted["positive_prompt"] == "sunset beach with neon clouds"
    assert extracted["ideogram4_color_palette"] == ["#ff7f50", "#008080", "#ffbf00"]


def test_flux3_text_encoder_output_metadata(monkeypatch) -> None:
    encoder_id = _make_model_id(
        key="flux3-qwen-vl", name="Qwen3-VL 4B", base=BaseModelType.Flux3, model_type=ModelType.CLIPVision
    )
    lora1 = LoRAField(lora=_make_model_id(key="lora-flux3", model_type=ModelType.LoRA, submodel_type=None), weight=0.5)

    node = Flux3TextEncoderInvocation(
        prompt="isometric room filled with plants",
        qwen3_vl_encoder=Qwen3VLEncoderField(
            tokenizer=_make_model_id(key="tok", model_type=ModelType.Main),
            text_encoder=encoder_id,
            loras=[lora1],
        ),
    )

    monkeypatch.setattr(
        "invokeai.app.invocations.text_encoder.flux3_text_encoder.peak_dequant_transient_bytes",
        lambda *args, **kwargs: 0,
    )
    monkeypatch.setattr(
        "invokeai.app.invocations.text_encoder.flux3_text_encoder.encode_flux3_prompt",
        lambda *args, **kwargs: torch.zeros(1, 256, 4096),
    )

    ctx = _mock_context()
    output = node.invoke(ctx)

    cond = output.conditioning
    assert isinstance(cond, Flux3ConditioningField)
    assert cond.prompt == "isometric room filled with plants"
    assert cond.qwen3_vl_encoder == encoder_id
    assert cond.loras is None

    # Verify flux3_caption attribute preservation and extraction
    cond_with_caption = cond.model_copy(update={"flux3_caption": "Detailed spatial layout of plants"})
    extracted = extract_conditioning_metadata(cond_with_caption)
    assert extracted["positive_prompt"] == "isometric room filled with plants"
    assert extracted["flux3_caption"] == "Detailed spatial layout of plants"


def test_moss_image_text_encoder_output_metadata(monkeypatch) -> None:
    encoder_id = _make_model_id(
        key="moss-qwen-35", name="Qwen3.5 9B", base=BaseModelType.MossImage, model_type=ModelType.CLIPEmbed
    )
    lora1 = LoRAField(lora=_make_model_id(key="lora-moss", model_type=ModelType.LoRA, submodel_type=None), weight=0.65)

    node = MossImageTextEncoderInvocation(
        prompt="cyberpunk alleyway",
        qwen3_5_encoder=Qwen35EncoderField(
            tokenizer=_make_model_id(key="tok", model_type=ModelType.Main),
            text_encoder=encoder_id,
            loras=[lora1],
        ),
    )

    monkeypatch.setattr(MossImageTextEncoderInvocation, "_encode", lambda *args, **kwargs: torch.zeros(1, 128, 4096))

    ctx = _mock_context()
    output = node.invoke(ctx)

    cond = output.conditioning
    assert isinstance(cond, MossImageConditioningField)
    assert cond.prompt == "cyberpunk alleyway"
    assert cond.qwen3_5_encoder == encoder_id
    assert cond.loras is None

    # Verify layout_prompt and loras attribute preservation and extraction
    lora_meta = LoRAMetadataField(
        model=_make_model_id(key="lora-moss", model_type=ModelType.LoRA, submodel_type=None), weight=0.65
    )
    cond_with_layout = cond.model_copy(
        update={
            "layout_prompt": "left: neon ramen sign, right: vending machine",
            "loras": [lora_meta],
        }
    )
    extracted = extract_conditioning_metadata(cond_with_layout)
    assert extracted["positive_prompt"] == "cyberpunk alleyway"
    assert extracted["moss_image_layout_prompt"] == "left: neon ramen sign, right: vending machine"
    assert extracted["loras"] is not None
    assert extracted["loras"][0]["weight"] == 0.65
    assert extracted["loras"][0]["model"]["key"] == "lora-moss"


def test_qwen_image_text_encoder_output_metadata(monkeypatch) -> None:
    encoder_id = _make_model_id(
        key="qwen-vl", name="Qwen-VL", base=BaseModelType.QwenImage, model_type=ModelType.QwenVLEncoder
    )
    source_id = _make_model_id(
        key="qwen-src", name="Qwen Base", base=BaseModelType.QwenImage, model_type=ModelType.Main
    )

    node = QwenImageTextEncoderInvocation(
        prompt="origami bird taking flight",
        quantization="int8",
        qwen_vl_encoder=QwenVLEncoderField(
            tokenizer=encoder_id,
            text_encoder=encoder_id,
        ),
    )

    monkeypatch.setattr(
        QwenImageTextEncoderInvocation,
        "_encode",
        lambda *args, **kwargs: (torch.zeros(1, 100, 3584), torch.ones(1, 100)),
    )

    ctx = _mock_context()
    output = node.invoke(ctx)

    cond = output.conditioning
    assert isinstance(cond, QwenImageConditioningField)
    assert cond.prompt == "origami bird taking flight"
    assert cond.quantization == "int8"
    assert cond.qwen_image_qwen_vl_encoder == encoder_id
    assert cond.qwen_image_component_source is None

    # Verify qwen_image_component_source preservation and extraction (never bare keys)
    cond_with_src = cond.model_copy(update={"qwen_image_component_source": source_id})
    assert cond_with_src.qwen_image_component_source == source_id
    extracted = extract_conditioning_metadata(cond_with_src)
    assert extracted["positive_prompt"] == "origami bird taking flight"
    assert extracted["qwen_image_quantization"] == "int8"
    assert extracted["qwen_image_qwen_vl_encoder"].key == "qwen-vl"
    assert extracted["qwen_image_component_source"].key == "qwen-src"
    assert "qwen_vl_encoder" not in extracted
    assert "component_source" not in extracted


def test_all_text_encoder_invocations_output_metadata(monkeypatch) -> None:
    """Verify each remaining standalone text encoder populates prompt, encoders, and LoRAs."""
    ctx = _mock_context()

    # 1. AnimaTextEncoderInvocation
    qwen3_id = _make_model_id(key="anima-qwen3", base=BaseModelType.Anima, model_type=ModelType.CLIPEmbed)
    qwen35_id = _make_model_id(key="anima-qwen35", base=BaseModelType.Anima, model_type=ModelType.CLIPEmbed)
    lora_a = LoRAField(lora=_make_model_id(key="lora-a", model_type=ModelType.LoRA, submodel_type=None), weight=0.5)
    anima_node = AnimaTextEncoderInvocation(
        prompt="anima character",
        qwen3_encoder=Qwen3EncoderField(
            tokenizer=_make_model_id(key="tok1", model_type=ModelType.Main),
            text_encoder=qwen3_id,
            loras=[lora_a],
        ),
        qwen3_5_encoder=Qwen35EncoderField(
            tokenizer=_make_model_id(key="tok2", model_type=ModelType.Main),
            text_encoder=qwen35_id,
        ),
    )

    def _fake_anima_encode(*args, **kwargs):
        _record_stub_loras(anima_node.qwen3_encoder.loras)
        return (torch.zeros(1, 64, 4096), torch.zeros(1, 10, dtype=torch.long), None)

    monkeypatch.setattr(AnimaTextEncoderInvocation, "_encode_prompt", _fake_anima_encode)
    monkeypatch.setattr(AnimaTextEncoderInvocation, "_encode_qwen3_5", lambda *args, **kwargs: (None, None))
    anima_out = anima_node.invoke(ctx)
    assert isinstance(anima_out.conditioning, AnimaConditioningField)
    assert anima_out.conditioning.prompt == "anima character"
    assert anima_out.conditioning.qwen3_encoder == qwen3_id
    assert anima_out.conditioning.qwen3_5_encoder == qwen35_id
    assert anima_out.conditioning.loras is not None

    # 2. CogView4TextEncoderInvocation
    glm_id = _make_model_id(key="cog-glm", base=BaseModelType.CogView4, model_type=ModelType.CLIPEmbed)
    cog_node = CogView4TextEncoderInvocation(
        prompt="cogview landscape",
        glm_encoder=GlmEncoderField(
            tokenizer=_make_model_id(key="tok", model_type=ModelType.Main),
            text_encoder=glm_id,
        ),
    )
    monkeypatch.setattr(CogView4TextEncoderInvocation, "_glm_encode", lambda *args, **kwargs: torch.zeros(1, 64, 4096))
    cog_out = cog_node.invoke(ctx)
    assert isinstance(cog_out.conditioning, CogView4ConditioningField)
    assert cog_out.conditioning.prompt == "cogview landscape"
    assert cog_out.conditioning.glm_encoder == glm_id

    # 3. ErnieImageTextEncoderInvocation
    mistral_id = _make_model_id(key="ernie-mistral", base=BaseModelType.ErnieImage, model_type=ModelType.CLIPEmbed)
    ernie_node = ErnieImageTextEncoderInvocation(
        prompt="ernie ancient pagoda",
        text_encoder=Mistral3EncoderField(
            tokenizer=_make_model_id(key="tok", model_type=ModelType.Main),
            text_encoder=mistral_id,
        ),
    )
    monkeypatch.setattr(
        ErnieImageTextEncoderInvocation, "_encode_prompt", lambda *args, **kwargs: torch.zeros(1, 64, 4096)
    )
    ernie_out = ernie_node.invoke(ctx)
    assert isinstance(ernie_out.conditioning, ErnieImageConditioningField)
    assert ernie_out.conditioning.prompt == "ernie ancient pagoda"
    assert ernie_out.conditioning.mistral_encoder == mistral_id

    # 4. FluxTextEncoderInvocation
    t5_id = _make_model_id(key="flux-t5", base=BaseModelType.Flux, model_type=ModelType.T5Encoder)
    clip_id = _make_model_id(key="flux-clip", base=BaseModelType.Flux, model_type=ModelType.CLIPEmbed)
    lora_flux = LoRAField(
        lora=_make_model_id(key="lora-flux", model_type=ModelType.LoRA, submodel_type=None), weight=0.8
    )
    flux_node = FluxTextEncoderInvocation(
        prompt="flux futuristic car",
        t5_encoder=T5EncoderField(
            tokenizer=_make_model_id(key="tok1", model_type=ModelType.Main),
            text_encoder=t5_id,
            loras=[lora_flux],
        ),
        clip=CLIPField(
            tokenizer=_make_model_id(key="tok2", model_type=ModelType.Main),
            text_encoder=clip_id,
            skipped_layers=0,
            loras=[],
        ),
    )

    def _fake_flux_t5_encode(*args, **kwargs):
        _record_stub_loras(flux_node.t5_encoder.loras)
        return torch.zeros(1, 256, 4096)

    monkeypatch.setattr(FluxTextEncoderInvocation, "_clip_encode", lambda *args, **kwargs: torch.zeros(1, 768))
    monkeypatch.setattr(FluxTextEncoderInvocation, "_t5_encode", _fake_flux_t5_encode)
    flux_out = flux_node.invoke(ctx)
    assert isinstance(flux_out.conditioning, FluxConditioningField)
    assert flux_out.conditioning.prompt == "flux futuristic car"
    assert flux_out.conditioning.t5_encoder == t5_id
    assert flux_out.conditioning.clip_embed_model == clip_id
    assert flux_out.conditioning.loras is not None

    # 5. Flux2DevTextEncoderInvocation
    f2_dev_id = _make_model_id(key="f2-dev-mistral", base=BaseModelType.Flux2, model_type=ModelType.CLIPEmbed)
    f2_dev_node = Flux2DevTextEncoderInvocation(
        prompt="flux2 dev portrait",
        mistral_encoder=MistralEncoderField(
            tokenizer=_make_model_id(key="tok", model_type=ModelType.Main),
            text_encoder=f2_dev_id,
            loras=[lora_flux],
        ),
    )

    def _fake_f2_dev_encode(*args, **kwargs):
        _record_stub_loras(f2_dev_node.mistral_encoder.loras)
        return torch.zeros(1, 128, 4096)

    monkeypatch.setattr(Flux2DevTextEncoderInvocation, "_encode_prompt", _fake_f2_dev_encode)
    f2_dev_out = f2_dev_node.invoke(ctx)
    assert isinstance(f2_dev_out.conditioning, FluxConditioningField)
    assert f2_dev_out.conditioning.prompt == "flux2 dev portrait"
    assert f2_dev_out.conditioning.mistral_encoder == f2_dev_id
    assert f2_dev_out.conditioning.loras is not None

    # 6. Flux2KleinTextEncoderInvocation
    f2_klein_id = _make_model_id(key="f2-klein-qwen", base=BaseModelType.Flux2, model_type=ModelType.CLIPEmbed)
    f2_klein_node = Flux2KleinTextEncoderInvocation(
        prompt="flux2 klein scene",
        qwen3_encoder=Qwen3EncoderField(
            tokenizer=_make_model_id(key="tok", model_type=ModelType.Main),
            text_encoder=f2_klein_id,
            loras=[lora_flux],
        ),
    )

    def _fake_f2_klein_encode(*args, **kwargs):
        _record_stub_loras(f2_klein_node.qwen3_encoder.loras)
        return (torch.zeros(1, 128, 4096), torch.ones(1, 128, dtype=torch.bool))

    monkeypatch.setattr(Flux2KleinTextEncoderInvocation, "_encode_prompt", _fake_f2_klein_encode)
    f2_klein_out = f2_klein_node.invoke(ctx)
    assert isinstance(f2_klein_out.conditioning, FluxConditioningField)
    assert f2_klein_out.conditioning.prompt == "flux2 klein scene"
    assert f2_klein_out.conditioning.qwen3_encoder == f2_klein_id

    # 7. LTX2TextEncoderInvocation
    ltx2_enc_id = _make_model_id(key="ltx2-enc", base=BaseModelType.LTX2, model_type=ModelType.T5Encoder)
    ltx2_conn_id = _make_model_id(key="ltx2-conn", base=BaseModelType.LTX2, model_type=ModelType.Main)
    ltx2_src_id = _make_model_id(key="ltx2-src", base=BaseModelType.LTX2, model_type=ModelType.Main)
    ltx2_node = LTX2TextEncoderInvocation(
        prompt="ltx2 cinematic river",
        negative_prompt="blurry",
        text_encoder=LTX2TextEncoderField(
            tokenizer=_make_model_id(key="tok", model_type=ModelType.Main),
            text_encoder=ltx2_enc_id,
            connectors=ltx2_conn_id,
        ),
        ltx2_component_source=ltx2_src_id,
    )
    monkeypatch.setattr(
        LTX2TextEncoderInvocation,
        "_encode_with_tower",
        lambda *args, **kwargs: [torch.zeros(1, 128, 2048), torch.zeros(1, 32, 2048)],
    )
    monkeypatch.setattr(
        "invokeai.app.invocations.text_encoder.ltx2_text_encoder.estimate_connector_working_memory",
        lambda *args, **kwargs: 0,
    )
    monkeypatch.setattr(
        "invokeai.app.invocations.text_encoder.ltx2_text_encoder.apply_connectors",
        lambda *args, **kwargs: MagicMock(),
    )
    ltx2_out = ltx2_node.invoke(ctx)
    assert isinstance(ltx2_out.conditioning, LTX2ConditioningField)
    assert ltx2_out.conditioning.prompt == "ltx2 cinematic river"
    assert ltx2_out.conditioning.ltx2_text_encoder_model == ltx2_enc_id
    ltx2_with_src = ltx2_out.conditioning.model_copy(update={"ltx2_component_source": ltx2_src_id})
    assert ltx2_with_src.ltx2_component_source == ltx2_src_id
    assert ltx2_out.negative_conditioning is not None
    assert ltx2_out.negative_conditioning.prompt == "blurry"

    # 8. MiniMaxH3TextEncoderInvocation
    h3_enc_id = _make_model_id(key="h3-enc", base=BaseModelType.MiniMaxH3, model_type=ModelType.T5Encoder)
    h3_proc_id = _make_model_id(key="h3-proc", base=BaseModelType.MiniMaxH3, model_type=ModelType.Main)
    h3_src_id = _make_model_id(key="h3-src", base=BaseModelType.MiniMaxH3, model_type=ModelType.Main)
    h3_node = MiniMaxH3TextEncoderInvocation(
        prompt="minimax animated dragon",
        text_encoder=MiniMaxH3TextEncoderField(
            tokenizer=_make_model_id(key="tok", model_type=ModelType.Main),
            processor=h3_proc_id,
            text_encoder=h3_enc_id,
        ),
        minimax_h3_component_source=h3_src_id,
    )
    monkeypatch.setattr(
        "invokeai.app.invocations.text_encoder.minimax_h3_text_encoder.encode_prompt",
        lambda *args, **kwargs: (torch.zeros(1, 128, 4096), torch.zeros(1, 128, dtype=torch.long)),
    )
    h3_out = h3_node.invoke(ctx)
    assert isinstance(h3_out.conditioning, MiniMaxH3ConditioningField)
    assert h3_out.conditioning.prompt == "minimax animated dragon"
    assert h3_out.conditioning.minimax_h3_text_encoder_model == h3_enc_id
    h3_with_src = h3_out.conditioning.model_copy(update={"minimax_h3_component_source": h3_src_id})
    assert h3_with_src.minimax_h3_component_source == h3_src_id

    # 9. QwenImage21TextEncoderInvocation
    qwen21_id = _make_model_id(key="qwen21-enc", base=BaseModelType.QwenImage21, model_type=ModelType.CLIPVision)
    qwen21_node = QwenImage21TextEncoderInvocation(
        prompt="qwen 2.1 high tech city",
        qwen3_vl_encoder=Qwen3VLEncoderField(
            tokenizer=_make_model_id(key="tok", model_type=ModelType.Main),
            text_encoder=qwen21_id,
        ),
    )
    monkeypatch.setattr(
        "invokeai.app.invocations.text_encoder.qwen_image_2_1_text_encoder.sequence_length",
        lambda *args, **kwargs: 10,
    )
    monkeypatch.setattr(
        "invokeai.app.invocations.text_encoder.qwen_image_2_1_text_encoder.peak_dequant_transient_bytes",
        lambda *args, **kwargs: 0,
    )
    monkeypatch.setattr(
        "invokeai.app.invocations.text_encoder.qwen_image_2_1_text_encoder.working_memory_bytes",
        lambda *args, **kwargs: 0,
    )
    monkeypatch.setattr(
        "invokeai.app.invocations.text_encoder.qwen_image_2_1_text_encoder.encode_prompt",
        lambda *args, **kwargs: SimpleNamespace(
            embeds=torch.zeros(1, 64, 2048), image_pad_mask=None, reference_grids=[]
        ),
    )
    qwen21_out = qwen21_node.invoke(ctx)
    assert isinstance(qwen21_out.conditioning, QwenImage21ConditioningField)
    assert qwen21_out.conditioning.prompt == "qwen 2.1 high tech city"
    assert qwen21_out.conditioning.qwen3_vl_encoder == qwen21_id

    # 10. Sd3TextEncoderInvocation
    sd3_t5_id = _make_model_id(key="sd3-t5", base=BaseModelType.StableDiffusion3, model_type=ModelType.T5Encoder)
    sd3_l_id = _make_model_id(key="sd3-l", base=BaseModelType.StableDiffusion3, model_type=ModelType.CLIPEmbed)
    sd3_g_id = _make_model_id(key="sd3-g", base=BaseModelType.StableDiffusion3, model_type=ModelType.CLIPEmbed)
    sd3_node = Sd3TextEncoderInvocation(
        prompt="sd3 crystal palace",
        clip_l=CLIPField(
            tokenizer=_make_model_id(key="tok1", model_type=ModelType.Main),
            text_encoder=sd3_l_id,
            skipped_layers=0,
            loras=[],
        ),
        clip_g=CLIPField(
            tokenizer=_make_model_id(key="tok2", model_type=ModelType.Main),
            text_encoder=sd3_g_id,
            skipped_layers=0,
            loras=[],
        ),
        t5_encoder=T5EncoderField(
            tokenizer=_make_model_id(key="tok3", model_type=ModelType.Main),
            text_encoder=sd3_t5_id,
            loras=[lora_flux],
        ),
    )
    monkeypatch.setattr(
        Sd3TextEncoderInvocation, "_clip_encode", lambda *args, **kwargs: (torch.zeros(1, 77, 768), torch.zeros(1, 768))
    )
    monkeypatch.setattr(Sd3TextEncoderInvocation, "_t5_encode", lambda *args, **kwargs: torch.zeros(1, 256, 4096))
    sd3_out = sd3_node.invoke(ctx)
    assert isinstance(sd3_out.conditioning, SD3ConditioningField)
    assert sd3_out.conditioning.prompt == "sd3 crystal palace"
    assert sd3_out.conditioning.t5_encoder == sd3_t5_id
    assert sd3_out.conditioning.clip_l_model == sd3_l_id
    assert sd3_out.conditioning.clip_g_model == sd3_g_id
    assert sd3_out.conditioning.loras is None

    # 11. WanTextEncoderInvocation
    wan_t5_id = _make_model_id(key="wan-t5", base=BaseModelType.Wan, model_type=ModelType.WanT5Encoder)
    wan_src_id = _make_model_id(key="wan-src", base=BaseModelType.Wan, model_type=ModelType.Main)
    wan_node = WanTextEncoderInvocation(
        prompt="wan flowing river",
        wan_t5_encoder=WanT5EncoderField(
            tokenizer=_make_model_id(key="tok", model_type=ModelType.Main),
            text_encoder=wan_t5_id,
        ),
        wan_component_source=wan_src_id,
    )
    monkeypatch.setattr(WanTextEncoderInvocation, "_encode", lambda *args, **kwargs: (torch.zeros(1, 128, 4096), None))
    wan_out = wan_node.invoke(ctx)
    assert isinstance(wan_out.conditioning, WanConditioningField)
    assert wan_out.conditioning.prompt == "wan flowing river"
    assert wan_out.conditioning.wan_t5_encoder_model == wan_t5_id
    wan_with_src = wan_out.conditioning.model_copy(update={"wan_component_source": wan_src_id})
    assert wan_with_src.wan_component_source == wan_src_id

    # 12. ZImageTextEncoderInvocation
    z_qwen_id = _make_model_id(key="z-qwen", base=BaseModelType.ZImage, model_type=ModelType.CLIPEmbed)
    z_node = ZImageTextEncoderInvocation(
        prompt="z-image celestial warrior",
        qwen3_encoder=Qwen3EncoderField(
            tokenizer=_make_model_id(key="tok", model_type=ModelType.Main),
            text_encoder=z_qwen_id,
            loras=[lora_a],
        ),
    )

    def _fake_z_all_encode(*args, **kwargs):
        _record_stub_loras(z_node.qwen3_encoder.loras)
        return torch.zeros(1, 128, 2560)

    monkeypatch.setattr(ZImageTextEncoderInvocation, "_encode_prompt", _fake_z_all_encode)
    z_out = z_node.invoke(ctx)
    assert isinstance(z_out.conditioning, ZImageConditioningField)
    assert z_out.conditioning.prompt == "z-image celestial warrior"
    assert z_out.conditioning.qwen3_encoder == z_qwen_id
    assert z_out.conditioning.loras is not None


# -------------------------------------------------------------------------------------------------
# 2. Modifier Chaining & Preservation
# -------------------------------------------------------------------------------------------------


def test_krea2_conditioning_rebalance_active_and_bypass() -> None:
    from invokeai.app.invocations.metadata_linked import MetadataToStringInvocation

    encoder_id = _make_model_id(key="krea-vlm", base=BaseModelType.Krea2, model_type=ModelType.Qwen3VLEncoder)
    tf_id = _make_model_id(key="krea-tf", base=BaseModelType.Krea2, model_type=ModelType.Main)
    lora_meta = LoRAMetadataField(
        model=_make_model_id(key="lora-krea", model_type=ModelType.LoRA, submodel_type=None), weight=0.75
    )
    regional_mask = TensorField(tensor_name="test_mask")

    ctx = _mock_context()
    base_embeds = torch.arange(1, 1 + 4 * _NUM_TEXT_LAYERS * 8, dtype=torch.float32).reshape(1, 4, _NUM_TEXT_LAYERS, 8)
    dummy_data = ConditioningFieldData(
        conditionings=[
            Krea2ConditioningInfo(
                prompt_embeds=base_embeds.clone(),
                prompt_embeds_mask=torch.ones(1, 4, dtype=torch.bool),
            )
        ]
    )
    initial_name = ctx.conditioning.save(dummy_data)

    upstream_cond = Krea2ConditioningField(
        conditioning_name=initial_name,
        mask=regional_mask,
        prompt="cyberpunk street scene",
        qwen3_vl_encoder=encoder_id,
        loras=[lora_meta],
    )

    weights = [1.0, 1.2, 0.8, 1.5, 0.5, 2.0, 1.0, 2.5, 5.0, 1.1, 4.0, 0.75]
    assert len(weights) == _NUM_TEXT_LAYERS
    per_layer = ",".join(str(w) for w in weights)
    gains = torch.tensor(weights, dtype=torch.float32).view(1, 1, _NUM_TEXT_LAYERS, 1)

    for multiplier in (0.0, -1.0, 4.0):
        out = (
            Krea2ConditioningRebalanceInvocation(
                conditioning=upstream_cond,
                multiplier=multiplier,
                per_layer_weights=per_layer,
            )
            .invoke(ctx)
            .conditioning
        )

        assert out.conditioning_name != initial_name
        assert out.prompt == "cyberpunk street scene"
        assert out.qwen3_vl_encoder == encoder_id
        assert out.loras == [lora_meta]
        assert out.mask == regional_mask
        assert out.rebalance_enabled is True
        assert out.rebalance_multiplier == multiplier
        assert isinstance(out.rebalance_weights, str)
        assert out.rebalance_weights == per_layer

        saved_info = ctx.conditioning.load(out.conditioning_name).conditionings[0]
        expected_embeds = base_embeds * gains * multiplier
        assert torch.allclose(saved_info.prompt_embeds, expected_embeds)
        if multiplier == 0.0:
            assert torch.equal(saved_info.prompt_embeds, torch.zeros_like(base_embeds))

        # Masked regional conditioning must not leak rebalance modifiers into global denoise metadata.
        masked_md = Krea2DenoiseInvocation.model_construct(
            transformer=TransformerField(transformer=tf_id, loras=[]),
            positive_conditioning=out,
            steps=8,
            cfg_scale=1.0,
        )._build_metadata()
        assert "krea2_rebalance_enabled" not in masked_md.root

        # Verify MetadataToStringInvocation round-trips the full comma-separated weights string for global conditioning.
        md = Krea2DenoiseInvocation.model_construct(
            transformer=TransformerField(transformer=tf_id, loras=[]),
            positive_conditioning=out.model_copy(update={"mask": None}),
            steps=8,
            cfg_scale=1.0,
        )._build_metadata()
        assert md.root["krea2_rebalance_enabled"] is True
        assert md.root["krea2_rebalance_multiplier"] == multiplier
        assert md.root["krea2_rebalance_weights"] == per_layer
        restored = MetadataToStringInvocation(
            id=f"restore-krea2-{multiplier}",
            label="krea2_rebalance_weights",
            default_value="",
            metadata=md,
        ).invoke(ctx)
        assert restored.value == per_layer


def test_krea2_seed_variance_active_and_bypass() -> None:
    encoder_id = _make_model_id(key="krea-vlm", base=BaseModelType.Krea2, model_type=ModelType.Qwen3VLEncoder)
    tf_id = _make_model_id(key="krea-tf", base=BaseModelType.Krea2, model_type=ModelType.Main)
    ctx = _mock_context()
    dummy_data = ConditioningFieldData(
        conditionings=[
            Krea2ConditioningInfo(
                prompt_embeds=torch.randn(1, 10, _NUM_TEXT_LAYERS, 64),
                prompt_embeds_mask=torch.ones(1, 10, dtype=torch.bool),
            )
        ]
    )
    initial_name = ctx.conditioning.save(dummy_data)

    upstream_cond = Krea2ConditioningField(
        conditioning_name=initial_name,
        prompt="steampunk mechanical owl",
        qwen3_vl_encoder=encoder_id,
        rebalance_enabled=True,
        rebalance_multiplier=1.1,
    )

    # Active variance with fractional randomize_percent
    active_node = Krea2SeedVarianceInvocation(
        conditioning=upstream_cond,
        seed=42,
        strength=0.35,
        randomize_percent=0.5,
    )
    active_out = active_node.invoke(ctx).conditioning
    assert active_out.conditioning_name != initial_name
    assert active_out.prompt == "steampunk mechanical owl"
    assert active_out.qwen3_vl_encoder == encoder_id
    assert active_out.rebalance_enabled is True
    assert active_out.rebalance_multiplier == 1.1
    assert active_out.seed_variance_enabled is True
    assert active_out.seed_variance_strength == 0.35
    assert isinstance(active_out.seed_variance_randomize_percent, float)
    assert active_out.seed_variance_randomize_percent == 0.5

    active_md = (
        Krea2DenoiseInvocation.model_construct(
            transformer=TransformerField(transformer=tf_id, loras=[]),
            positive_conditioning=active_out,
            steps=8,
            cfg_scale=1.0,
        )
        ._build_metadata()
        .root
    )
    assert isinstance(active_md["krea2_seed_variance_randomize_percent"], float)
    assert active_md["krea2_seed_variance_randomize_percent"] == 0.5

    # Bypass (strength = 0.0) preserves fractional randomize_percent
    bypass_node = Krea2SeedVarianceInvocation(
        conditioning=upstream_cond,
        seed=42,
        strength=0.0,
        randomize_percent=0.5,
    )
    bypass_out = bypass_node.invoke(ctx).conditioning
    assert bypass_out.conditioning_name == initial_name  # preserved without re-saving
    assert bypass_out.prompt == "steampunk mechanical owl"
    assert bypass_out.qwen3_vl_encoder == encoder_id
    assert bypass_out.seed_variance_enabled is False
    assert bypass_out.seed_variance_strength == 0.0
    assert isinstance(bypass_out.seed_variance_randomize_percent, float)
    assert bypass_out.seed_variance_randomize_percent == 0.5

    bypass_md = (
        Krea2DenoiseInvocation.model_construct(
            transformer=TransformerField(transformer=tf_id, loras=[]),
            positive_conditioning=bypass_out,
            steps=8,
            cfg_scale=1.0,
        )
        ._build_metadata()
        .root
    )
    assert isinstance(bypass_md["krea2_seed_variance_randomize_percent"], float)
    assert bypass_md["krea2_seed_variance_randomize_percent"] == 0.5


def test_z_image_seed_variance_enhancer_active_and_bypass() -> None:
    encoder_id = _make_model_id(key="z-qwen", base=BaseModelType.ZImage, model_type=ModelType.Qwen3Encoder)
    tf_id = _make_model_id(key="z-tf", base=BaseModelType.ZImage, model_type=ModelType.Main)
    ctx = _mock_context()
    dummy_data = ConditioningFieldData(conditionings=[ZImageConditioningInfo(prompt_embeds=torch.randn(1, 20, 2560))])
    initial_name = ctx.conditioning.save(dummy_data)

    upstream_cond = ZImageConditioningField(
        conditioning_name=initial_name,
        prompt="glowing crystals inside cavern",
        qwen3_encoder=encoder_id,
    )

    # Active enhancer with fractional randomize_percent
    active_node = ZImageSeedVarianceEnhancerInvocation(
        conditioning=upstream_cond,
        seed=99,
        strength=0.45,
        randomize_percent=12.5,
    )
    active_out = active_node.invoke(ctx).conditioning
    assert active_out.conditioning_name != initial_name
    assert active_out.prompt == "glowing crystals inside cavern"
    assert active_out.qwen3_encoder == encoder_id
    assert active_out.seed_variance_enabled is True
    assert active_out.seed_variance_strength == 0.45
    assert isinstance(active_out.seed_variance_randomize_percent, float)
    assert active_out.seed_variance_randomize_percent == 12.5

    active_md = (
        ZImageDenoiseInvocation.model_construct(
            transformer=TransformerField(transformer=tf_id, loras=[]),
            positive_conditioning=active_out,
            steps=8,
            guidance=1.0,
        )
        ._build_metadata()
        .root
    )
    assert isinstance(active_md["z_image_seed_variance_randomize_percent"], float)
    assert active_md["z_image_seed_variance_randomize_percent"] == 12.5

    # Bypass (strength = 0.0) preserves fractional randomize_percent
    bypass_node = ZImageSeedVarianceEnhancerInvocation(
        conditioning=upstream_cond,
        seed=99,
        strength=0.0,
        randomize_percent=12.5,
    )
    bypass_out = bypass_node.invoke(ctx).conditioning
    assert bypass_out.conditioning_name == initial_name
    assert bypass_out.prompt == "glowing crystals inside cavern"
    assert bypass_out.qwen3_encoder == encoder_id
    assert bypass_out.seed_variance_enabled is False
    assert bypass_out.seed_variance_strength == 0.0
    assert isinstance(bypass_out.seed_variance_randomize_percent, float)
    assert bypass_out.seed_variance_randomize_percent == 12.5

    bypass_md = (
        ZImageDenoiseInvocation.model_construct(
            transformer=TransformerField(transformer=tf_id, loras=[]),
            positive_conditioning=bypass_out,
            steps=8,
            guidance=1.0,
        )
        ._build_metadata()
        .root
    )
    assert isinstance(bypass_md["z_image_seed_variance_randomize_percent"], float)
    assert bypass_md["z_image_seed_variance_randomize_percent"] == 12.5


def test_krea2_end_to_end_chain(monkeypatch) -> None:
    """End-to-End Chain: Krea2TextEncoder -> Rebalance -> Seed Variance -> Krea2DenoiseInvocation._build_metadata()"""
    encoder_id = _make_model_id(key="krea-vlm", base=BaseModelType.Krea2, model_type=ModelType.CLIPVision)
    lora1 = LoRAField(lora=_make_model_id(key="lora-krea-1", model_type=ModelType.LoRA, submodel_type=None), weight=0.8)
    tf_id = _make_model_id(key="krea-transformer", base=BaseModelType.Krea2, model_type=ModelType.Main)

    ctx = _mock_context()

    # Step 1: Text Encoder
    text_encoder_node = Krea2TextEncoderInvocation(
        prompt="majestic cyber phoenix rising",
        qwen3_vl_encoder=Qwen3VLEncoderField(
            tokenizer=_make_model_id(key="tok", model_type=ModelType.Main),
            text_encoder=encoder_id,
            loras=[lora1],
        ),
    )

    def _fake_krea2_encode(*args, **kwargs):
        _record_stub_loras(text_encoder_node.qwen3_vl_encoder.loras)
        return (torch.randn(1, 16, _NUM_TEXT_LAYERS, 64), torch.ones(1, 16, dtype=torch.bool))

    monkeypatch.setattr(Krea2TextEncoderInvocation, "_encode", _fake_krea2_encode)
    encoded_cond = text_encoder_node.invoke(ctx).conditioning

    # Step 2: Rebalance
    per_layer = ",".join("1.0" for _ in range(_NUM_TEXT_LAYERS))
    rebalance_node = Krea2ConditioningRebalanceInvocation(
        conditioning=encoded_cond,
        multiplier=1.15,
        per_layer_weights=per_layer,
    )
    rebalanced_cond = rebalance_node.invoke(ctx).conditioning

    # Step 3: Seed Variance
    variance_node = Krea2SeedVarianceInvocation(
        conditioning=rebalanced_cond,
        seed=1234,
        strength=0.2,
        randomize_percent=15.0,
    )
    final_cond = variance_node.invoke(ctx).conditioning

    # Step 4: Denoise _build_metadata()
    denoise_node = Krea2DenoiseInvocation.model_construct(
        transformer=TransformerField(transformer=tf_id, loras=[]),
        positive_conditioning=final_cond,
        steps=25,
        cfg_scale=4.5,
    )

    md = denoise_node._build_metadata().root
    assert md["positive_prompt"] == "majestic cyber phoenix rising"
    assert md["qwen3_vl_encoder"] == encoder_id
    assert len(md["loras"]) == 1
    assert md["loras"][0]["model"]["key"] == "lora-krea-1"
    assert md["krea2_rebalance_enabled"] is True
    assert md["krea2_rebalance_multiplier"] == 1.15
    assert md["krea2_rebalance_weights"] == per_layer
    assert md["krea2_seed_variance_enabled"] is True
    assert md["krea2_seed_variance_strength"] == 0.2
    assert isinstance(md["krea2_seed_variance_randomize_percent"], float)
    assert md["krea2_seed_variance_randomize_percent"] == 15.0


def test_z_image_end_to_end_chain(monkeypatch) -> None:
    """End-to-End Chain for Z-Image: ZImageTextEncoder -> Seed Variance -> ZImageDenoiseInvocation._build_metadata()"""
    encoder_id = _make_model_id(key="z-qwen", base=BaseModelType.ZImage, model_type=ModelType.CLIPEmbed)
    lora1 = LoRAField(lora=_make_model_id(key="lora-z-1", model_type=ModelType.LoRA, submodel_type=None), weight=0.7)
    tf_id = _make_model_id(key="z-transformer", base=BaseModelType.ZImage, model_type=ModelType.Main)

    ctx = _mock_context()

    # Step 1: Text Encoder
    text_encoder_node = ZImageTextEncoderInvocation(
        prompt="mythical water spirit in lotus pond",
        qwen3_encoder=Qwen3EncoderField(
            tokenizer=_make_model_id(key="tok", model_type=ModelType.Main),
            text_encoder=encoder_id,
            loras=[lora1],
        ),
    )

    def _fake_z_encode(*args, **kwargs):
        _record_stub_loras(text_encoder_node.qwen3_encoder.loras)
        return torch.randn(1, 24, 2560)

    monkeypatch.setattr(ZImageTextEncoderInvocation, "_encode_prompt", _fake_z_encode)
    encoded_cond = text_encoder_node.invoke(ctx).conditioning

    # Step 2: Seed Variance Enhancer
    variance_node = ZImageSeedVarianceEnhancerInvocation(
        conditioning=encoded_cond,
        seed=5678,
        strength=0.3,
        randomize_percent=20.0,
    )
    final_cond = variance_node.invoke(ctx).conditioning

    # Step 3: Denoise _build_metadata()
    denoise_node = ZImageDenoiseInvocation.model_construct(
        transformer=TransformerField(transformer=tf_id, loras=[]),
        positive_conditioning=final_cond,
        steps=30,
        guidance=3.5,
    )

    md = denoise_node._build_metadata().root
    assert md["positive_prompt"] == "mythical water spirit in lotus pond"
    assert md["qwen3_encoder"] == encoder_id
    assert len(md["loras"]) == 1
    assert md["loras"][0]["model"]["key"] == "lora-z-1"
    assert md["z_image_seed_variance_enabled"] is True
    assert md["z_image_seed_variance_strength"] == 0.3
    assert md["z_image_seed_variance_randomize_percent"] == 20


# -------------------------------------------------------------------------------------------------
# 3. Conditioning Collections & Multi-Prompt Handling
# -------------------------------------------------------------------------------------------------


def test_single_conditioning_positive_and_negative() -> None:
    pos = ConditioningField(conditioning_name="c1", prompt="a solitary lighthouse")
    neg = ConditioningField(conditioning_name="c2", prompt="foggy, blurry")

    extracted = extract_conditioning_metadata(positive_conditioning=pos, negative_conditioning=neg)

    assert extracted["positive_prompt"] == "a solitary lighthouse"
    assert extracted["negative_prompt"] == "foggy, blurry"
    assert "positive_prompts" not in extracted
    assert "negative_prompts" not in extracted
    assert "regions" not in extracted


def test_conditioning_collection_unmasked_primary_and_raw_lists() -> None:
    mask1 = TensorField(tensor_name="m1")
    mask2 = TensorField(tensor_name="m2")

    pos1 = ConditioningField(conditioning_name="c1", prompt="left side: cherry blossoms", mask=mask1)
    pos2 = ConditioningField(conditioning_name="c2", prompt="central park panorama", mask=None)  # unmasked primary!
    pos3 = ConditioningField(conditioning_name="c3", prompt="right side: pond with koi", mask=mask2)

    neg1 = ConditioningField(conditioning_name="n1", prompt="overexposed")
    neg2 = ConditioningField(conditioning_name="n2", prompt="watermark, text")

    extracted = extract_conditioning_metadata(
        positive_conditioning=[pos1, pos2, pos3], negative_conditioning=[neg1, neg2]
    )

    # Primary unmasked prompt
    assert extracted["positive_prompt"] == "central park panorama"
    # Exact raw lists
    assert extracted["positive_prompts"] == [
        "left side: cherry blossoms",
        "central park panorama",
        "right side: pond with koi",
    ]
    assert extracted["negative_prompt"] == "overexposed, watermark, text"
    assert extracted["negative_prompts"] == ["overexposed", "watermark, text"]
    # v7 structured regions (masked items only)
    assert extracted["regions"] == [
        {"positive_prompt": "left side: cherry blossoms"},
        {"positive_prompt": "right side: pond with koi"},
    ]


def test_conditioning_collection_all_masked_joins_non_empty_prompts() -> None:
    mask1 = TensorField(tensor_name="m1")
    mask2 = TensorField(tensor_name="m2")

    pos1 = ConditioningField(conditioning_name="c1", prompt="upper region: aurora borealis", mask=mask1)
    pos2 = ConditioningField(conditioning_name="c2", prompt="lower region: snowy cabin", mask=mask2)

    extracted = extract_conditioning_metadata(positive_conditioning=[pos1, pos2])

    assert extracted["positive_prompt"] == "upper region: aurora borealis, lower region: snowy cabin"
    assert extracted["positive_prompts"] == [
        "upper region: aurora borealis",
        "lower region: snowy cabin",
    ]
    assert len(extracted["regions"]) == 2


def test_conditioning_collection_unmasked_concatenates_without_regions() -> None:
    pos1 = ConditioningField(conditioning_name="c1", prompt="a medieval castle", mask=None)
    pos2 = ConditioningField(conditioning_name="c2", prompt="dramatic sunset", mask=None)
    neg1 = ConditioningField(conditioning_name="n1", prompt="blurry", mask=None)
    neg2 = ConditioningField(conditioning_name="n2", prompt="low quality", mask=None)

    extracted = extract_conditioning_metadata(
        positive_conditioning=[pos1, pos2],
        negative_conditioning=[neg1, neg2],
    )

    assert extracted["positive_prompt"] == "a medieval castle, dramatic sunset"
    assert extracted["negative_prompt"] == "blurry, low quality"
    assert extracted["positive_prompts"] == ["a medieval castle", "dramatic sunset"]
    assert extracted["negative_prompts"] == ["blurry", "low quality"]
    assert "regions" not in extracted


def test_conditioning_collection_mixed_unmasked_and_masked_prompts() -> None:
    mask1 = TensorField(tensor_name="m1")
    mask2 = TensorField(tensor_name="m2")

    # 2 unmasked + 1 masked: joins only unmasked prompts and emits regions
    two_unmasked = extract_conditioning_metadata(
        positive_conditioning=[
            ConditioningField(conditioning_name="c1", prompt="stormy sky", mask=None),
            ConditioningField(conditioning_name="c2", prompt="red lighthouse", mask=mask1),
            ConditioningField(conditioning_name="c3", prompt="crashing waves", mask=None),
        ]
    )
    assert two_unmasked["positive_prompt"] == "stormy sky, crashing waves"
    assert two_unmasked["positive_prompts"] == ["stormy sky", "red lighthouse", "crashing waves"]
    assert two_unmasked["regions"] == [
        {"positive_prompt": "red lighthouse"},
    ]

    # 1 unmasked + 2 masked: preserves single unmasked prompt without leaking masked ones
    one_unmasked = extract_conditioning_metadata(
        positive_conditioning=[
            ConditioningField(conditioning_name="c1", prompt="left flower", mask=mask1),
            ConditioningField(conditioning_name="c2", prompt="sunny garden", mask=None),
            ConditioningField(conditioning_name="c3", prompt="right fountain", mask=mask2),
        ]
    )
    assert one_unmasked["positive_prompt"] == "sunny garden"
    assert one_unmasked["positive_prompts"] == ["left flower", "sunny garden", "right fountain"]
    assert one_unmasked["regions"] == [
        {"positive_prompt": "left flower"},
        {"positive_prompt": "right fountain"},
    ]


def test_conditioning_collection_skips_empty_and_whitespace_unmasked_prompts() -> None:
    extracted = extract_conditioning_metadata(
        positive_conditioning=[
            ConditioningField(conditioning_name="c1", prompt="", mask=None),
            ConditioningField(conditioning_name="c2", prompt="   ", mask=None),
            ConditioningField(conditioning_name="c3", prompt="majestic lion", mask=None),
        ]
    )

    assert extracted["positive_prompt"] == "majestic lion"
    assert extracted["positive_prompts"] == ["", "   ", "majestic lion"]
    assert "regions" not in extracted

    all_blank = extract_conditioning_metadata(
        positive_conditioning=[
            ConditioningField(conditioning_name="c1", prompt="", mask=None),
            ConditioningField(conditioning_name="c2", prompt="   ", mask=None),
        ]
    )
    assert all_blank["positive_prompt"] == ""
    assert "regions" not in all_blank


def test_conditioning_collection_unmasked_none_prompt_does_not_promote_masked_prompt() -> None:
    extracted = extract_conditioning_metadata(
        positive_conditioning=[
            ConditioningField(conditioning_name="c1", prompt=None, mask=None),
            ConditioningField(conditioning_name="c2", prompt="masked sky", mask=TensorField(tensor_name="m2")),
        ]
    )

    assert "positive_prompt" not in extracted
    assert extracted["positive_prompts"] == ["masked sky"]
    assert extracted["regions"] == [{"positive_prompt": "masked sky"}]


def test_prompts_containing_pipe_delimiter_are_not_mangled() -> None:
    pipe_prompt = "portrait of an astronaut | hyperrealistic | 35mm lens, f/1.8 | octane render"
    pos = ConditioningField(conditioning_name="c1", prompt=pipe_prompt)

    extracted = extract_conditioning_metadata(positive_conditioning=pos)
    assert extracted["positive_prompt"] == pipe_prompt

    # In a collection
    pos2 = ConditioningField(conditioning_name="c2", prompt="background: deep space nebula | stars | dark void")
    extracted_col = extract_conditioning_metadata(positive_conditioning=[pos, pos2])
    assert extracted_col["positive_prompt"] == (f"{pipe_prompt}, background: deep space nebula | stars | dark void")
    assert extracted_col["positive_prompts"] == [
        pipe_prompt,
        "background: deep space nebula | stars | dark void",
    ]
    assert "regions" not in extracted_col


# -------------------------------------------------------------------------------------------------
# 4. LoRA Merging & Deduplication
# -------------------------------------------------------------------------------------------------


def test_lora_merging_text_encoder_and_transformer() -> None:
    lora_a = _make_model_id(key="lora-a", name="LoRA A", model_type=ModelType.LoRA, submodel_type=None)
    lora_b = _make_model_id(key="lora-b", name="LoRA B", model_type=ModelType.LoRA, submodel_type=None)
    tf_id = _make_model_id(key="transformer", base=BaseModelType.Flux, model_type=ModelType.Main)

    pos_cond = FluxConditioningField(
        conditioning_name="c1",
        prompt="a futuristic hovercar",
        loras=[LoRAMetadataField(model=lora_a, weight=0.75)],
    )

    denoise_node = Krea2DenoiseInvocation.model_construct(
        transformer=TransformerField(transformer=tf_id, loras=[LoRAField(lora=lora_b, weight=0.5)]),
        positive_conditioning=pos_cond,
    )

    md = denoise_node._build_metadata().root
    assert "loras" in md
    assert len(md["loras"]) == 2
    keys = [item["model"]["key"] for item in md["loras"]]
    weights = [item["weight"] for item in md["loras"]]
    assert "lora-a" in keys
    assert "lora-b" in keys
    assert 0.75 in weights
    assert 0.5 in weights


def test_lora_deduplication_identical_text_encoder_and_transformer() -> None:
    lora_a = _make_model_id(key="lora-shared", name="Shared LoRA", model_type=ModelType.LoRA, submodel_type=None)
    tf_id = _make_model_id(key="transformer", base=BaseModelType.Flux, model_type=ModelType.Main)

    pos_cond = FluxConditioningField(
        conditioning_name="c1",
        prompt="a beautiful landscape",
        loras=[LoRAMetadataField(model=lora_a, weight=0.8, target="text_encoder")],
    )

    denoise_node = Krea2DenoiseInvocation.model_construct(
        transformer=TransformerField(transformer=tf_id, loras=[LoRAField(lora=lora_a, weight=0.8)]),
        positive_conditioning=pos_cond,
    )

    md = denoise_node._build_metadata().root
    assert "loras" in md
    assert len(md["loras"]) == 1
    assert md["loras"][0]["model"]["key"] == "lora-shared"
    assert md["loras"][0]["weight"] == 0.8
    assert "target" not in md["loras"][0]


def test_lora_same_key_different_weight_preserved() -> None:
    lora_a = _make_model_id(key="lora-scaled", name="Scaled LoRA", model_type=ModelType.LoRA, submodel_type=None)

    list1 = [LoRAField(lora=lora_a, weight=0.8)]
    list2 = [LoRAMetadataField(model=lora_a, weight=0.4)]

    merged = serialize_lora_metadata(list1, list2)
    assert len(merged) == 2
    assert merged[0]["weight"] == 0.8
    assert merged[1]["weight"] == 0.4


# -------------------------------------------------------------------------------------------------
# 5. Workflow Extraction Invocations (MetadataToStringCollectionInvocation)
# -------------------------------------------------------------------------------------------------


def test_metadata_to_string_collection_positive_prompts() -> None:
    ctx = MagicMock()
    md = MetadataField.model_validate(
        {
            "positive_prompts": ["a medieval castle", "dragon in background", "dramatic sunset"],
        }
    )

    node = MetadataToStringCollectionInvocation(
        metadata=md,
        label="positive_prompts",
    )
    output = node.invoke(ctx)
    assert output.collection == ["a medieval castle", "dragon in background", "dramatic sunset"]


def test_metadata_to_string_collection_fallback_single_prompt() -> None:
    ctx = MagicMock()
    md = MetadataField.model_validate(
        {
            "positive_prompt": "a solitary wanderer",
        }
    )

    # When querying positive_prompts but only positive_prompt is present:
    node = MetadataToStringCollectionInvocation(
        metadata=md,
        label="positive_prompt",
    )
    output = node.invoke(ctx)
    # String automatically wrapped in single-element list
    assert output.collection == ["a solitary wanderer"]


def test_metadata_to_string_collection_default_fallback_when_absent() -> None:
    ctx = MagicMock()
    md = MetadataField.model_validate({})

    node = MetadataToStringCollectionInvocation(
        metadata=md,
        label="positive_prompts",
        default_value=["default fallback prompt"],
    )
    output = node.invoke(ctx)
    assert output.collection == ["default fallback prompt"]


# -------------------------------------------------------------------------------------------------
# 6. Multi-Pass Denoise Metadata
# -------------------------------------------------------------------------------------------------


def test_sdxl_refiner_multi_pass_denoise_metadata() -> None:
    base_model = _make_model_id(
        key="sdxl-base", name="SDXL Base", base=BaseModelType.StableDiffusionXL, model_type=ModelType.Main
    )
    refiner_model = _make_model_id(
        key="sdxl-refiner",
        name="SDXL Refiner",
        base=BaseModelType.StableDiffusionXLRefiner,
        model_type=ModelType.Main,
    )
    scheduler_model = _make_model_id(key="euler", model_type=ModelType.Main)

    base_md = MetadataField.model_validate(
        {
            "model": base_model.model_dump(),
            "cfg_scale": 7.5,
            "steps": 40,
            "scheduler": "euler",
            "denoising_start": 0.0,
            "denoising_end": 0.8,
            "positive_prompt": "an ancient Greek temple on cliff",
            "negative_prompt": "modern buildings",
            "positive_style_prompt": "cinematic, dramatic lighting",
            "negative_style_prompt": "oversaturated, ugly",
        }
    )

    refiner_pos_cond = ConditioningField(
        conditioning_name="ref_pos",
        prompt="refiner specific prompt override",
        style_prompt="painterly oil style",
        aesthetic_score=7.0,
    )
    refiner_neg_cond = ConditioningField(
        conditioning_name="ref_neg",
        prompt="refiner negative override",
        style_prompt="flat lighting",
        aesthetic_score=2.5,
    )

    refiner_node = DenoiseLatentsInvocation.model_construct(
        unet=UNetField(unet=refiner_model, scheduler=scheduler_model, scheduler_options=None, loras=[]),
        positive_conditioning=refiner_pos_cond,
        negative_conditioning=refiner_neg_cond,
        steps=20,
        cfg_scale=6.0,
        scheduler="dpmpp_2m",
        denoising_start=0.7,
        denoising_end=1.0,
        metadata=base_md,
    )

    md = refiner_node._build_metadata(width=1024, height=1024).root

    # Base values must be strictly preserved
    assert md["model"] == base_model.model_dump()
    assert md["cfg_scale"] == 7.5
    assert md["steps"] == 40
    assert md["scheduler"] == "euler"
    assert md["denoising_start"] == 0.0
    assert md["denoising_end"] == 0.8
    assert md["positive_prompt"] == "an ancient Greek temple on cliff"
    assert md["negative_prompt"] == "modern buildings"
    assert md["positive_style_prompt"] == "cinematic, dramatic lighting"
    assert md["negative_style_prompt"] == "oversaturated, ugly"

    # Refiner pass recorded without collision
    assert md["refiner_model"] == refiner_model
    assert md["refiner_cfg_scale"] == 6.0
    assert md["refiner_steps"] == 20
    assert md["refiner_scheduler"] == "dpmpp_2m"
    assert md["refiner_start"] == 0.7
    assert md["refiner_positive_aesthetic_score"] == 7.0
    assert md["refiner_negative_aesthetic_score"] == 2.5
    assert md["refiner_positive_style_prompt"] == "painterly oil style"
    assert md["refiner_negative_style_prompt"] == "flat lighting"


def test_ltx2_two_stage_multi_pass_metadata() -> None:
    ltx_tf = _make_model_id(key="ltx2-tf", base=BaseModelType.LTX2)
    stage1_md = MetadataField.model_validate(
        {
            "width": 768,
            "height": 512,
            "num_frames": 97,
            "fps": 24,
            "positive_prompt": "a stormy ocean with giant waves",
        }
    )

    pos_cond = SimpleNamespace(prompt="a stormy ocean with giant waves")

    # Second pass with larger dimensions and input latents connected -> two-stage
    two_stage_node = LTX2DenoiseInvocation.model_construct(
        transformer=LTX2TransformerField(transformer=ltx_tf, loras=[]),
        positive_conditioning=pos_cond,
        width=1280,
        height=768,
        num_frames=97,
        fps=24.0,
        steps=30,
        cfg_scale=3.0,
        latents=LatentsField(latents_name="stage1_latents"),
        metadata=stage1_md,
    )

    md = two_stage_node._build_metadata().root
    assert md["width"] == 1280
    assert md["height"] == 768
    assert md["ltx2_two_stage"] is True
    assert md["ltx2_base_width"] == 768
    assert md["ltx2_base_height"] == 512
    assert md["positive_prompt"] == "a stormy ocean with giant waves"

    # Single pass (same dimensions) -> ltx2_two_stage not set
    single_pass_node = LTX2DenoiseInvocation.model_construct(
        transformer=LTX2TransformerField(transformer=ltx_tf, loras=[]),
        positive_conditioning=pos_cond,
        width=768,
        height=512,
        num_frames=97,
        fps=24.0,
        steps=30,
        cfg_scale=3.0,
        latents=LatentsField(latents_name="stage1_latents"),
        metadata=stage1_md,
    )

    single_md = single_pass_node._build_metadata().root
    assert "ltx2_two_stage" not in single_md


def test_text_encoders_tolerate_mock_inputs_without_pydantic_validation_error(monkeypatch) -> None:
    """Construct text encoders with MagicMock() inputs and verify invoke() outputs fields with None
    rather than raising ValidationError."""
    context = MagicMock()
    context.conditioning.save.return_value = "cond-id"

    # 1. WanTextEncoderInvocation
    wan_node = WanTextEncoderInvocation.model_construct(prompt="test", wan_t5_encoder=MagicMock())
    monkeypatch.setattr(wan_node, "_encode", lambda *args, **kwargs: (torch.zeros(1, 2, 4), None))
    out = wan_node.invoke(context)
    assert out.conditioning.wan_t5_encoder_model is None

    # 2. Sd3TextEncoderInvocation
    sd3_node = Sd3TextEncoderInvocation.model_construct(
        prompt="test", clip_l=MagicMock(), clip_g=MagicMock(), t5_encoder=MagicMock()
    )
    monkeypatch.setattr(sd3_node, "_clip_encode", lambda *args, **kwargs: (torch.zeros(1, 2, 4), torch.zeros(1, 4)))
    monkeypatch.setattr(sd3_node, "_t5_encode", lambda *args, **kwargs: torch.zeros(1, 2, 4))
    out = sd3_node.invoke(context)
    assert out.conditioning.clip_l_model is None
    assert out.conditioning.clip_g_model is None
    assert out.conditioning.t5_encoder is None
    assert out.conditioning.loras is None

    # 3. FluxTextEncoderInvocation
    flux_node = FluxTextEncoderInvocation.model_construct(prompt="test", clip=MagicMock(), t5_encoder=MagicMock())
    monkeypatch.setattr(flux_node, "_clip_encode", lambda *args, **kwargs: torch.zeros(1, 4))
    monkeypatch.setattr(flux_node, "_t5_encode", lambda *args, **kwargs: torch.zeros(1, 2, 4))
    out = flux_node.invoke(context)
    assert out.conditioning.clip_embed_model is None
    assert out.conditioning.t5_encoder is None
    assert out.conditioning.loras is None

    # 4. Flux2KleinTextEncoderInvocation
    klein_node = Flux2KleinTextEncoderInvocation.model_construct(prompt="test", qwen3_encoder=MagicMock())
    monkeypatch.setattr(klein_node, "_encode_prompt", lambda *args, **kwargs: (torch.zeros(1, 2, 4), torch.zeros(1, 4)))
    out = klein_node.invoke(context)
    assert out.conditioning.qwen3_encoder is None
    assert out.conditioning.loras is None

    # 5. Flux2DevTextEncoderInvocation
    dev_node = Flux2DevTextEncoderInvocation.model_construct(prompt="test", mistral_encoder=MagicMock())
    monkeypatch.setattr(dev_node, "_encode_prompt", lambda *args, **kwargs: torch.zeros(1, 2, 4))
    out = dev_node.invoke(context)
    assert out.conditioning.mistral_encoder is None
    assert out.conditioning.loras is None

    # 6. ZImageTextEncoderInvocation
    z_node = ZImageTextEncoderInvocation.model_construct(prompt="test", qwen3_encoder=MagicMock())
    monkeypatch.setattr(z_node, "_encode_prompt", lambda *args, **kwargs: torch.zeros(1, 2, 4))
    out = z_node.invoke(context)
    assert out.conditioning.qwen3_encoder is None
    assert out.conditioning.loras is None

    # 7. Krea2TextEncoderInvocation
    krea_node = Krea2TextEncoderInvocation.model_construct(
        prompt="test", qwen3_vl_encoder=MagicMock(), reference_images=[]
    )
    monkeypatch.setattr(krea_node, "_encode", lambda *args, **kwargs: (torch.zeros(1, 2, 4), None))
    out = krea_node.invoke(context)
    assert out.conditioning.qwen3_vl_encoder is None
    assert out.conditioning.loras is None

    # 8. Ideogram4TextEncoderInvocation
    import invokeai.app.invocations.text_encoder.ideogram4_text_encoder as ideogram4_module

    ideo_node = Ideogram4TextEncoderInvocation.model_construct(prompt="test", qwen3_encoder=MagicMock())
    context.models.load.return_value.model_on_device.return_value.__enter__.return_value = (None, MagicMock())
    monkeypatch.setattr(ideogram4_module, "encode_qwen3vl_prompt", lambda *args, **kwargs: torch.zeros(1, 2, 4))
    out = ideo_node.invoke(context)
    assert out.conditioning.qwen3_vl_encoder is None
    assert out.conditioning.loras is None

    # 9. ErnieImageTextEncoderInvocation
    ernie_node = ErnieImageTextEncoderInvocation.model_construct(prompt="test", text_encoder=MagicMock())
    monkeypatch.setattr(ernie_node, "_encode_prompt", lambda *args, **kwargs: torch.zeros(1, 2, 4))
    out = ernie_node.invoke(context)
    assert out.conditioning.mistral_encoder is None

    # 10. MossImageTextEncoderInvocation
    moss_node = MossImageTextEncoderInvocation.model_construct(prompt="test", qwen3_5_encoder=MagicMock())
    monkeypatch.setattr(moss_node, "_encode", lambda *args, **kwargs: torch.zeros(1, 2, 4))
    out = moss_node.invoke(context)
    assert out.conditioning.qwen3_5_encoder is None
    assert out.conditioning.loras is None


def test_text_encoders_tolerate_mock_lora_strings() -> None:
    """Verify mock LoRA objects with string models don't crash."""
    # 1. extract_loras_metadata ignores string lora models and mock objects without ModelIdentifierField
    mock_strings = [
        SimpleNamespace(lora="mock-lora-string", weight=0.75),
        MagicMock(lora=MagicMock(), weight=1.0),
    ]
    assert extract_loras_metadata(mock_strings) is None

    # 2. Valid ModelIdentifierField and dict-based keys are preserved
    valid_id = _make_model_id(key="lora-valid-1")
    valid_dict = _make_model_id(key="lora-valid-2").model_dump()
    mixed = [
        SimpleNamespace(lora=valid_id, weight=0.6),
        SimpleNamespace(lora="skip-me-string", weight=1.0),
        SimpleNamespace(lora=valid_dict, weight=0.9),
        MagicMock(lora="another-string", weight=0.5),
    ]
    extracted = extract_loras_metadata(mixed)
    assert extracted is not None
    assert len(extracted) == 2
    assert extracted[0].model == valid_id
    assert extracted[0].weight == 0.6
    assert extracted[1].model.key == "lora-valid-2"
    assert extracted[1].weight == 0.9

    # 3. Invocation level test with mock string LoRA
    context = MagicMock()
    context.conditioning.save.return_value = "cond-id"
    flux_node = FluxTextEncoderInvocation.model_construct(
        prompt="test",
        clip=MagicMock(loras=[SimpleNamespace(lora="mock-lora-string", weight=1.0)]),
        t5_encoder=MagicMock(loras=[]),
    )
    flux_node._clip_encode = MagicMock(return_value=torch.zeros(1, 4))
    flux_node._t5_encode = MagicMock(return_value=torch.zeros(1, 2, 4))
    out = flux_node.invoke(context)
    assert out.conditioning.loras is None

    # 4. extract_encoder_model tolerates mocks/strings and rejects ModelType.Main by default
    standalone_id = _make_model_id(key="t5-enc", model_type=ModelType.T5Encoder)
    assert extract_encoder_model(None) is None
    assert extract_encoder_model("string-not-model") is None
    assert extract_encoder_model(MagicMock()) is None
    assert extract_encoder_model(SimpleNamespace(text_encoder=MagicMock())) is None
    assert extract_encoder_model(valid_id) is None  # ModelType.Main rejected by default
    assert extract_encoder_model(SimpleNamespace(text_encoder=valid_id)) is None
    assert extract_encoder_model(valid_id, expected_types=frozenset({ModelType.Main})) == valid_id
    assert extract_encoder_model(standalone_id) == standalone_id
    assert extract_encoder_model(SimpleNamespace(text_encoder=standalone_id)) == standalone_id
    assert extract_encoder_model({"key": "invalid-incomplete-dict"}) is None
    dict_model = extract_encoder_model(_make_model_id(key="test-key", model_type=ModelType.T5Encoder).model_dump())
    assert dict_model is not None
    assert dict_model.key == "test-key"


def test_build_denoise_metadata_clears_stale_prompt_collections_and_regions() -> None:
    """Verify build_denoise_metadata clears stale multi-prompt and regional metadata
    when transitioning to single-prompt / non-regional workflows."""
    from invokeai.app.invocations.metadata import build_denoise_metadata

    existing = MetadataField.model_validate(
        {
            "positive_prompt": "old single",
            "positive_prompts": ["old 1", "old 2"],
            "negative_prompts": ["neg 1"],
            "regions": [{"positive_prompt": "old 1"}],
        }
    )
    updates = {"positive_prompt": "new single", "negative_prompt": "new neg"}
    result = build_denoise_metadata(existing, updates)

    assert result.root["positive_prompt"] == "new single"
    assert result.root["negative_prompt"] == "new neg"
    assert "positive_prompts" not in result.root
    assert "negative_prompts" not in result.root
    assert "regions" not in result.root

    # When updates explicitly provides positive_prompts, it is preserved
    updates_with_prompts = {
        "positive_prompt": "new single",
        "positive_prompts": ["new 1", "new 2"],
    }
    result_multi = build_denoise_metadata(existing, updates_with_prompts)
    assert result_multi.root["positive_prompts"] == ["new 1", "new 2"]
    assert "regions" not in result_multi.root


def test_unwrap_metadata_value_stage2_core_model_labels() -> None:
    """Finding A: Verify unwrap_metadata_value unwraps submodel wrappers with LoRAs
    when passed labels in CORE_MODEL_LABELS, returning the inner ModelIdentifierField."""
    from invokeai.app.invocations.metadata import CORE_MODEL_LABELS, CUSTOM_LABEL, unwrap_metadata_value

    model_id = _make_model_id(key="encoder-submodel-key")
    lora_id = _make_model_id(key="lora-test-key", model_type=ModelType.LoRA)
    lora_entry = LoRAField(lora=lora_id, weight=0.75)

    test_labels = (
        "wan_t5_encoder_model",
        "qwen_vl_encoder",
        "qwen_image_qwen_vl_encoder",
        "ltx2_text_encoder_model",
        "minimax_h3_text_encoder_model",
        "glm_encoder",
    )

    for label in test_labels:
        assert label in CORE_MODEL_LABELS

    # 1. WanT5EncoderField with LoRAs
    wan_field = WanT5EncoderField.model_construct(
        tokenizer=model_id,
        text_encoder=model_id,
        loras=[lora_entry],
    )
    unwrapped_wan = unwrap_metadata_value(wan_field, label="wan_t5_encoder_model")
    assert isinstance(unwrapped_wan, ModelIdentifierField)
    assert unwrapped_wan.key == "encoder-submodel-key"

    custom_wan = unwrap_metadata_value(wan_field, label=CUSTOM_LABEL)
    assert isinstance(custom_wan, WanT5EncoderField)
    assert len(custom_wan.loras) == 1

    # 2. QwenVLEncoderField with LoRAs
    qwen_field = QwenVLEncoderField.model_construct(
        tokenizer=model_id,
        text_encoder=model_id,
        loras=[lora_entry],
    )
    for q_label in ("qwen_vl_encoder", "qwen_image_qwen_vl_encoder"):
        unwrapped_qwen = unwrap_metadata_value(qwen_field, label=q_label)
        assert isinstance(unwrapped_qwen, ModelIdentifierField)
        assert unwrapped_qwen.key == "encoder-submodel-key"

    custom_qwen = unwrap_metadata_value(qwen_field, label="custom_qwen_label")
    assert isinstance(custom_qwen, QwenVLEncoderField)
    assert len(custom_qwen.loras) == 1

    # 3. LTX2TextEncoderField (or dict with loras)
    ltx2_dict = {
        "text_encoder": model_id.model_dump(),
        "tokenizer": model_id.model_dump(),
        "loras": [{"lora": lora_id.model_dump(), "weight": 0.5}],
    }
    unwrapped_ltx2 = unwrap_metadata_value(ltx2_dict, label="ltx2_text_encoder_model")
    assert isinstance(unwrapped_ltx2, dict)
    assert unwrapped_ltx2["key"] == "encoder-submodel-key"

    custom_ltx2 = unwrap_metadata_value(ltx2_dict, label=CUSTOM_LABEL)
    assert "loras" in custom_ltx2

    # 4. MiniMaxH3TextEncoderField and GlmEncoderField
    minimax_field = MiniMaxH3TextEncoderField.model_construct(
        tokenizer=model_id,
        processor=model_id,
        text_encoder=model_id,
    )
    unwrapped_minimax = unwrap_metadata_value(minimax_field, label="minimax_h3_text_encoder_model")
    assert isinstance(unwrapped_minimax, ModelIdentifierField)
    assert unwrapped_minimax.key == "encoder-submodel-key"

    glm_field = GlmEncoderField.model_construct(
        tokenizer=model_id,
        text_encoder=model_id,
    )
    unwrapped_glm = unwrap_metadata_value(glm_field, label="glm_encoder")
    assert isinstance(unwrapped_glm, ModelIdentifierField)
    assert unwrapped_glm.key == "encoder-submodel-key"


def test_qwen_image_encoder_lora_applied_and_deduplicated(monkeypatch) -> None:
    """Item 3: Real _lora_iterator tracks applied encoder LoRAs into QwenImageDenoiseInvocation._build_metadata(),
    deduplicates shared encoder+transformer LoRAs, and emits only qwen_image_-prefixed encoder/source keys."""
    from invokeai.app.invocations.qwen_image.qwen_image_denoise import QwenImageDenoiseInvocation

    standalone_enc = _make_model_id(key="qwen-vl-enc", base=BaseModelType.QwenImage, model_type=ModelType.QwenVLEncoder)
    main_src = _make_model_id(key="qwen-main-src", base=BaseModelType.QwenImage, model_type=ModelType.Main)
    tf_id = _make_model_id(key="qwen-tf", base=BaseModelType.QwenImage, model_type=ModelType.Main)
    enc_lora = LoRAField(
        lora=_make_model_id(key="lora-enc-only", base=BaseModelType.QwenImage, model_type=ModelType.LoRA),
        weight=0.65,
    )
    shared_lora = LoRAField(
        lora=_make_model_id(key="lora-shared", base=BaseModelType.QwenImage, model_type=ModelType.LoRA),
        weight=0.8,
    )

    storage: dict[str, ConditioningFieldData] = {}

    def _save(data: ConditioningFieldData) -> str:
        name = f"cond_{len(storage)}"
        storage[name] = data
        return name

    def _load_model(model_id: ModelIdentifierField):
        if model_id.type == ModelType.LoRA:
            info = MagicMock()
            info.model = MagicMock(spec=ModelPatchRaw)
            info.model_in_ram.return_value = False
            return info
        loaded = MagicMock()
        loaded.compute_device = torch.device("cpu")
        loaded.model = MagicMock()

        @contextmanager
        def _on_device(*args, **kwargs):
            yield ({}, loaded.model)

        loaded.model_on_device = _on_device
        return loaded

    @contextmanager
    def _consume_patches(model, patches, *args, **kwargs):
        # Exhaust the real _lora_iterator generator and notify on_patch_applied like LayerPatcher does.
        on_patch_applied = kwargs.get("on_patch_applied")
        for idx, _patch_spec in enumerate(patches):
            if on_patch_applied is not None:
                on_patch_applied(idx)
        yield

    monkeypatch.setattr(
        "transformers.Qwen2_5_VLForConditionalGeneration",
        object,
    )
    monkeypatch.setattr(
        "invokeai.app.invocations.text_encoder.qwen_image_text_encoder.LayerPatcher.apply_smart_model_patches",
        _consume_patches,
    )
    monkeypatch.setattr(
        "invokeai.app.invocations.text_encoder.qwen_image_text_encoder.peak_dequant_transient_bytes",
        lambda *args, **kwargs: 0,
    )
    monkeypatch.setattr(
        "invokeai.app.invocations.text_encoder.qwen_image_text_encoder.requires_sidecar_patching",
        lambda *args, **kwargs: False,
    )
    monkeypatch.setattr(
        QwenImageTextEncoderInvocation,
        "_build_processor",
        lambda *args, **kwargs: lambda **kw: SimpleNamespace(to=lambda **tk: {}),
    )
    monkeypatch.setattr(
        QwenImageTextEncoderInvocation,
        "_run_encoder",
        lambda *args, **kwargs: (torch.zeros(1, 8, 3584), torch.ones(1, 8, dtype=torch.bool)),
    )

    ctx = SimpleNamespace(
        conditioning=SimpleNamespace(save=_save, load=lambda n: storage[n]),
        util=SimpleNamespace(signal_progress=lambda *_: None),
        models=SimpleNamespace(
            load=_load_model,
            get_config=lambda _id: SimpleNamespace(format=None),
            get_absolute_path=lambda _cfg: "/fake/path",
        ),
    )

    # (a) Encoder-only LoRA with standalone encoder
    enc_only_cond = (
        QwenImageTextEncoderInvocation(
            prompt="a ceramic teacup",
            qwen_vl_encoder=QwenVLEncoderField(
                tokenizer=standalone_enc,
                text_encoder=standalone_enc,
                loras=[enc_lora],
            ),
        )
        .invoke(ctx)
        .conditioning
    )
    md_enc_only = (
        QwenImageDenoiseInvocation.model_construct(
            transformer=TransformerField(transformer=tf_id, loras=[]),
            positive_conditioning=enc_only_cond,
            width=1024,
            height=1024,
            steps=20,
            cfg_scale=4.0,
            denoising_start=0.0,
            denoising_end=1.0,
            seed=1,
            shift=None,
            vae=None,
            control=None,
            metadata=None,
        )
        ._build_metadata()
        .root
    )
    assert len(md_enc_only["loras"]) == 1
    assert md_enc_only["loras"][0]["model"]["key"] == "lora-enc-only"
    assert md_enc_only["loras"][0]["weight"] == 0.65
    assert md_enc_only["qwen_image_qwen_vl_encoder"] == standalone_enc
    assert "qwen_image_component_source" not in md_enc_only
    assert "qwen_vl_encoder" not in md_enc_only
    assert "component_source" not in md_enc_only

    # (b) Shared encoder + transformer LoRA deduplicates to 1 entry; Main routes to qwen_image_component_source
    shared_cond = (
        QwenImageTextEncoderInvocation(
            prompt="a brass compass",
            qwen_vl_encoder=QwenVLEncoderField(
                tokenizer=main_src,
                text_encoder=main_src,
                loras=[shared_lora],
            ),
        )
        .invoke(ctx)
        .conditioning
    )
    md_shared = (
        QwenImageDenoiseInvocation.model_construct(
            transformer=TransformerField(transformer=tf_id, loras=[shared_lora]),
            positive_conditioning=shared_cond,
            width=1024,
            height=1024,
            steps=20,
            cfg_scale=4.0,
            denoising_start=0.0,
            denoising_end=1.0,
            seed=2,
            shift=None,
            vae=None,
            control=None,
            metadata=None,
        )
        ._build_metadata()
        .root
    )
    assert len(md_shared["loras"]) == 1
    assert md_shared["loras"][0]["model"]["key"] == "lora-shared"
    assert md_shared["loras"][0]["weight"] == 0.8
    assert md_shared["qwen_image_component_source"] == main_src
    assert "qwen_image_qwen_vl_encoder" not in md_shared
    assert "qwen_vl_encoder" not in md_shared
    assert "component_source" not in md_shared


def test_standalone_encoder_vs_component_source_routing(monkeypatch) -> None:
    """Item 4: Standalone encoders route to their encoder key and ModelType.Main NEVER lands in an encoder key."""
    from invokeai.app.invocations.flux2.flux2_denoise import Flux2DenoiseInvocation
    from invokeai.app.invocations.metadata import extract_standalone_encoder_and_source
    from invokeai.app.invocations.minimax_h3.minimax_h3_denoise import MiniMaxH3DenoiseInvocation
    from invokeai.app.invocations.minimax_h3_image.minimax_h3_image_denoise import MiniMaxH3ImageDenoiseInvocation
    from invokeai.app.invocations.qwen_image.qwen_image_denoise import QwenImageDenoiseInvocation
    from invokeai.app.invocations.text_encoder.minimax_h3_image_text_encoder import MiniMaxH3ImageTextEncoderInvocation
    from invokeai.app.invocations.wan.wan_denoise import WanDenoiseInvocation
    from invokeai.backend.model_manager.taxonomy import ModelType

    tok = _make_model_id(key="tok-enc", model_type=ModelType.Qwen3VLEncoder)
    proc = _make_model_id(key="proc-enc", model_type=ModelType.Qwen3VLEncoder)
    conn = _make_model_id(key="conn-enc", model_type=ModelType.Gemma4Encoder)

    # Direct helper checks across every standalone encoder model type
    standalone_types = (
        ModelType.T5Encoder,
        ModelType.WanT5Encoder,
        ModelType.Qwen3Encoder,
        ModelType.Qwen3VLEncoder,
        ModelType.MistralEncoder,
        ModelType.QwenVLEncoder,
    )
    for mtype in standalone_types:
        enc_id = _make_model_id(key=f"enc-{mtype.value}", base=BaseModelType.Any, model_type=mtype)
        got_enc, got_src = extract_standalone_encoder_and_source(SimpleNamespace(text_encoder=enc_id))
        assert got_enc == enc_id
        assert got_src is None

    main_id = _make_model_id(key="diffusers-main", base=BaseModelType.Any, model_type=ModelType.Main)
    got_enc, got_src = extract_standalone_encoder_and_source(SimpleNamespace(text_encoder=main_id))
    assert got_enc is None
    assert got_src == main_id

    # End-to-end encoder -> denoise checks for all 8 families
    ctx = _mock_context()
    monkeypatch.setattr(WanTextEncoderInvocation, "_encode", lambda *a, **k: (torch.zeros(1, 4, 8), None))
    monkeypatch.setattr(ZImageTextEncoderInvocation, "_encode_prompt", lambda *a, **k: torch.zeros(1, 4, 8))
    monkeypatch.setattr(Flux2DevTextEncoderInvocation, "_encode_prompt", lambda *a, **k: torch.zeros(1, 4, 8))
    monkeypatch.setattr(
        Flux2KleinTextEncoderInvocation, "_encode_prompt", lambda *a, **k: (torch.zeros(1, 4, 8), torch.ones(1, 4))
    )
    monkeypatch.setattr(
        QwenImageTextEncoderInvocation, "_encode", lambda *a, **k: (torch.zeros(1, 4, 8), torch.ones(1, 4))
    )
    monkeypatch.setattr(LTX2TextEncoderInvocation, "_encode_with_tower", lambda *a, **k: [torch.zeros(1, 4, 8)])
    monkeypatch.setattr(
        "invokeai.app.invocations.text_encoder.ltx2_text_encoder.estimate_connector_working_memory",
        lambda *a, **k: 0,
    )
    monkeypatch.setattr(
        "invokeai.app.invocations.text_encoder.ltx2_text_encoder.apply_connectors",
        lambda *a, **k: MagicMock(),
    )
    monkeypatch.setattr(
        "invokeai.app.invocations.text_encoder.minimax_h3_text_encoder.encode_prompt",
        lambda *a, **k: (torch.zeros(1, 4, 8), torch.zeros(1, 4, dtype=torch.long)),
    )
    monkeypatch.setattr(
        "invokeai.app.invocations.text_encoder.minimax_h3_image_text_encoder.peak_dequant_transient_bytes",
        lambda *a, **k: 0,
    )
    monkeypatch.setattr(
        "invokeai.app.invocations.text_encoder.minimax_h3_image_text_encoder.estimate_conditioner_working_memory",
        lambda *a, **k: 0,
    )
    monkeypatch.setattr(
        "invokeai.app.invocations.text_encoder.minimax_h3_image_text_encoder.build_request_presentation",
        lambda *a, **k: SimpleNamespace(token_ids=[1, 2], num_vision_patches=0),
    )
    monkeypatch.setattr(
        "invokeai.app.invocations.text_encoder.minimax_h3_image_text_encoder.encode_presentation",
        lambda *a, **k: (torch.zeros(1, 4, 8), torch.zeros(1, 4, dtype=torch.long)),
    )

    from invokeai.app.invocations.model import MiniMaxH3TransformerField, WanTransformerField

    families = [
        (
            "wan",
            BaseModelType.Wan,
            ModelType.WanT5Encoder,
            "wan_t5_encoder_model",
            "wan_component_source",
            lambda mid: WanTextEncoderInvocation(
                prompt="wan", wan_t5_encoder=WanT5EncoderField(tokenizer=mid, text_encoder=mid)
            )
            .invoke(ctx)
            .conditioning,
            lambda cond: WanDenoiseInvocation.model_construct(
                transformer=WanTransformerField(
                    transformer=_make_model_id(key="wan-tf", base=BaseModelType.Wan), loras=[]
                ),
                positive_conditioning=cond,
                width=512,
                height=512,
                num_frames=1,
                steps=4,
                cfg_scale=1.0,
                seed=1,
            )
            ._build_metadata()
            .root,
        ),
        (
            "z_image",
            BaseModelType.ZImage,
            ModelType.Qwen3Encoder,
            "qwen3_encoder",
            "qwen3_source",
            lambda mid: ZImageTextEncoderInvocation(
                prompt="z", qwen3_encoder=Qwen3EncoderField(tokenizer=mid, text_encoder=mid)
            )
            .invoke(ctx)
            .conditioning,
            lambda cond: ZImageDenoiseInvocation.model_construct(
                transformer=TransformerField(
                    transformer=_make_model_id(key="z-tf", base=BaseModelType.ZImage), loras=[]
                ),
                positive_conditioning=cond,
                width=512,
                height=512,
                steps=4,
                guidance_scale=1.0,
                seed=1,
            )
            ._build_metadata()
            .root,
        ),
        (
            "flux2_dev",
            BaseModelType.Flux2,
            ModelType.MistralEncoder,
            "mistral_encoder",
            "mistral_source",
            lambda mid: Flux2DevTextEncoderInvocation(
                prompt="f2d", mistral_encoder=MistralEncoderField(tokenizer=mid, text_encoder=mid)
            )
            .invoke(ctx)
            .conditioning,
            lambda cond: Flux2DenoiseInvocation.model_construct(
                transformer=TransformerField(
                    transformer=_make_model_id(key="f2d-tf", base=BaseModelType.Flux2), loras=[]
                ),
                positive_text_conditioning=cond,
                width=512,
                height=512,
                num_steps=4,
                guidance=1.0,
                cfg_scale=1.0,
                seed=1,
            )
            ._build_metadata()
            .root,
        ),
        (
            "flux2_klein",
            BaseModelType.Flux2,
            ModelType.Qwen3Encoder,
            "qwen3_encoder",
            "qwen3_source",
            lambda mid: Flux2KleinTextEncoderInvocation(
                prompt="f2k", qwen3_encoder=Qwen3EncoderField(tokenizer=mid, text_encoder=mid)
            )
            .invoke(ctx)
            .conditioning,
            lambda cond: Flux2DenoiseInvocation.model_construct(
                transformer=TransformerField(
                    transformer=_make_model_id(key="f2k-tf", base=BaseModelType.Flux2), loras=[]
                ),
                positive_text_conditioning=cond,
                width=512,
                height=512,
                num_steps=4,
                guidance=1.0,
                cfg_scale=1.0,
                seed=1,
            )
            ._build_metadata()
            .root,
        ),
        (
            "qwen_image",
            BaseModelType.QwenImage,
            ModelType.QwenVLEncoder,
            "qwen_image_qwen_vl_encoder",
            "qwen_image_component_source",
            lambda mid: QwenImageTextEncoderInvocation(
                prompt="qi", qwen_vl_encoder=QwenVLEncoderField(tokenizer=mid, text_encoder=mid)
            )
            .invoke(ctx)
            .conditioning,
            lambda cond: QwenImageDenoiseInvocation.model_construct(
                transformer=TransformerField(
                    transformer=_make_model_id(key="qi-tf", base=BaseModelType.QwenImage), loras=[]
                ),
                positive_conditioning=cond,
                width=512,
                height=512,
                steps=4,
                cfg_scale=1.0,
                denoising_start=0.0,
                denoising_end=1.0,
                seed=1,
                shift=None,
                vae=None,
                control=None,
                metadata=None,
            )
            ._build_metadata()
            .root,
        ),
        (
            "ltx2",
            BaseModelType.LTX2,
            ModelType.Gemma4Encoder,
            "ltx2_text_encoder_model",
            "ltx2_component_source",
            lambda mid: LTX2TextEncoderInvocation(
                prompt="ltx", text_encoder=LTX2TextEncoderField(tokenizer=tok, text_encoder=mid, connectors=conn)
            )
            .invoke(ctx)
            .conditioning,
            lambda cond: LTX2DenoiseInvocation.model_construct(
                transformer=LTX2TransformerField(
                    transformer=_make_model_id(key="ltx-tf", base=BaseModelType.LTX2), loras=[]
                ),
                positive_conditioning=cond,
                width=512,
                height=512,
                num_frames=9,
                fps=24.0,
                steps=4,
                cfg_scale=3.0,
                seed=1,
            )
            ._build_metadata()
            .root,
        ),
        (
            "minimax_h3",
            BaseModelType.MiniMaxH3,
            ModelType.Qwen3VLEncoder,
            "minimax_h3_text_encoder_model",
            "minimax_h3_component_source",
            lambda mid: MiniMaxH3TextEncoderInvocation(
                prompt="h3",
                text_encoder=MiniMaxH3TextEncoderField(tokenizer=tok, processor=proc, text_encoder=mid),
            )
            .invoke(ctx)
            .conditioning,
            lambda cond: MiniMaxH3DenoiseInvocation.model_construct(
                transformer=MiniMaxH3TransformerField(
                    transformer=_make_model_id(key="h3-tf", base=BaseModelType.MiniMaxH3), loras=[]
                ),
                positive_conditioning=cond,
                width=512,
                height=512,
                num_frames=9,
                steps=4,
                seed=1,
            )
            ._build_metadata()
            .root,
        ),
        (
            "minimax_h3_image",
            BaseModelType.MiniMaxH3,
            ModelType.Qwen3VLEncoder,
            "qwen3_vl_encoder",
            "minimax_h3_image_component_source",
            lambda mid: MiniMaxH3ImageTextEncoderInvocation(
                prompt="h3img",
                text_encoder=MiniMaxH3TextEncoderField(tokenizer=tok, processor=proc, text_encoder=mid),
            )
            .invoke(ctx)
            .conditioning,
            lambda cond: MiniMaxH3ImageDenoiseInvocation.model_construct(
                transformer=TransformerField(
                    transformer=_make_model_id(key="h3i-tf", base=BaseModelType.MiniMaxH3), loras=[]
                ),
                positive_conditioning=cond,
                width=512,
                height=512,
                denoising_start=0.0,
                denoising_end=1.0,
                latents=None,
                denoise_mask=None,
                seed=1,
            )
            ._build_metadata()
            .root,
        ),
    ]

    for family, base, enc_type, enc_key, src_key, encode_fn, denoise_fn in families:
        standalone_id = _make_model_id(key=f"{family}-standalone", base=base, model_type=enc_type)
        main_src_id = _make_model_id(key=f"{family}-main-source", base=base, model_type=ModelType.Main)

        standalone_md = denoise_fn(encode_fn(standalone_id))
        assert standalone_md[enc_key] == standalone_id, f"{family}: expected {enc_key}"
        assert src_key not in standalone_md, f"{family}: unexpected {src_key} for standalone encoder"

        if family == "ltx2":
            # LTX-2 text_encoder is always standalone Gemma4Encoder; Diffusers component source rides on connectors.
            ext_src = _make_model_id(key="ltx-ext-src", base=base, model_type=ModelType.Main)
            bundled_src = _make_model_id(key="ltx-tf", base=base, model_type=ModelType.Main)
            ext_cond = (
                LTX2TextEncoderInvocation(
                    prompt="ltx",
                    text_encoder=LTX2TextEncoderField(tokenizer=tok, text_encoder=standalone_id, connectors=ext_src),
                )
                .invoke(ctx)
                .conditioning
            )
            ext_md = denoise_fn(ext_cond)
            assert ext_md[enc_key] == standalone_id
            assert ext_md[src_key] == ext_src

            bundled_cond = (
                LTX2TextEncoderInvocation(
                    prompt="ltx",
                    text_encoder=LTX2TextEncoderField(
                        tokenizer=tok, text_encoder=standalone_id, connectors=bundled_src
                    ),
                )
                .invoke(ctx)
                .conditioning
            )
            bundled_md = denoise_fn(bundled_cond)
            assert bundled_md[enc_key] == standalone_id
            assert src_key not in bundled_md
            continue

        source_md = denoise_fn(encode_fn(main_src_id))
        assert source_md[src_key] == main_src_id, f"{family}: expected {src_key}"
        assert enc_key not in source_md, f"{family}: ModelType.Main leaked into {enc_key}"

        if family in ("minimax_h3", "minimax_h3_image"):
            # Composite H3 wrappers with standalone Qwen3VLEncoder carry Diffusers source on tokenizer/processor.
            tf_key = "h3-tf" if family == "minimax_h3" else "h3i-tf"
            ext_src = _make_model_id(key=f"{family}-ext-src", base=base, model_type=ModelType.Main)
            bundled_src = _make_model_id(key=tf_key, base=base, model_type=ModelType.Main)
            inv_cls = MiniMaxH3TextEncoderInvocation if family == "minimax_h3" else MiniMaxH3ImageTextEncoderInvocation
            ext_cond = (
                inv_cls(
                    prompt="h3",
                    text_encoder=MiniMaxH3TextEncoderField(
                        tokenizer=ext_src, processor=ext_src, text_encoder=standalone_id
                    ),
                )
                .invoke(ctx)
                .conditioning
            )
            ext_md = denoise_fn(ext_cond)
            assert ext_md[enc_key] == standalone_id
            assert ext_md[src_key] == ext_src

            bundled_cond = (
                inv_cls(
                    prompt="h3",
                    text_encoder=MiniMaxH3TextEncoderField(
                        tokenizer=bundled_src, processor=bundled_src, text_encoder=standalone_id
                    ),
                )
                .invoke(ctx)
                .conditioning
            )
            bundled_md = denoise_fn(bundled_cond)
            assert bundled_md[enc_key] == standalone_id
            assert src_key not in bundled_md


def test_layout_and_caption_builders_to_denoise_metadata(monkeypatch) -> None:
    """Item 5: Real Flux3/MossImage/Ideogram4 layout & caption builders -> encoders -> denoise metadata."""
    from invokeai.app.invocations.flux3.flux3_denoise import Flux3DenoiseInvocation
    from invokeai.app.invocations.flux3.flux3_layout_prompt import Flux3LayoutPromptInvocation
    from invokeai.app.invocations.ideogram4.ideogram4_caption import Ideogram4CaptionBuilderInvocation, Ideogram4Region
    from invokeai.app.invocations.ideogram4.ideogram4_denoise import Ideogram4DenoiseInvocation
    from invokeai.app.invocations.moss_image.moss_image_denoise import MossImageDenoiseInvocation
    from invokeai.app.invocations.moss_image.moss_image_layout_prompt import MossImageLayoutPromptInvocation
    from invokeai.backend.flux3.layout import Flux3LayoutRegion
    from invokeai.backend.moss_image.layout import MossImageLayoutRegion

    ctx = _mock_context()
    tok = _make_model_id(key="tok", model_type=ModelType.Main)
    monkeypatch.setattr(
        "invokeai.app.invocations.text_encoder.flux3_text_encoder.peak_dequant_transient_bytes",
        lambda *a, **k: 0,
    )
    monkeypatch.setattr(
        "invokeai.app.invocations.text_encoder.flux3_text_encoder.encode_flux3_prompt",
        lambda *a, **k: torch.zeros(1, 4, 8),
    )
    monkeypatch.setattr(MossImageTextEncoderInvocation, "_encode", lambda *a, **k: torch.zeros(1, 4, 8))
    monkeypatch.setattr(
        "invokeai.app.invocations.text_encoder.ideogram4_text_encoder.peak_dequant_transient_bytes",
        lambda *a, **k: 0,
    )
    monkeypatch.setattr(
        "invokeai.app.invocations.text_encoder.ideogram4_text_encoder.encode_qwen3vl_prompt",
        lambda *a, **k: torch.zeros(1, 4, 8),
    )

    # 1. FLUX.3
    flux3_prompt = (
        Flux3LayoutPromptInvocation(
            prompt="a sunlit studio",
            regions=[Flux3LayoutRegion(desc="wooden easel", bbox=[100, 100, 800, 500])],
        )
        .invoke(ctx)
        .value
    )
    flux3_cond = (
        Flux3TextEncoderInvocation(
            prompt=flux3_prompt,
            qwen3_vl_encoder=Qwen3VLEncoderField(
                tokenizer=tok,
                text_encoder=_make_model_id(
                    key="f3-enc", base=BaseModelType.Flux3, model_type=ModelType.Qwen3VLEncoder
                ),
            ),
        )
        .invoke(ctx)
        .conditioning
    )
    from invokeai.app.invocations.model import VAEField

    flux3_md = (
        Flux3DenoiseInvocation.model_construct(
            transformer=TransformerField(transformer=_make_model_id(key="f3-tf", base=BaseModelType.Flux3), loras=[]),
            vae=VAEField(vae=_make_model_id(key="f3-vae", base=BaseModelType.Flux3, model_type=ModelType.VAE)),
            positive_conditioning=flux3_cond,
            width=1024,
            height=1024,
            steps=16,
            cfg_scale=3.5,
            denoising_start=0.0,
            denoising_end=1.0,
            add_noise=True,
            seed=1,
            metadata=MetadataField.model_validate({"positive_prompt": "a sunlit studio"}),
        )
        ._build_metadata()
        .root
    )
    assert flux3_md["flux3_caption"] == flux3_prompt
    assert flux3_md["positive_prompt"] == "a sunlit studio"  # existing typed prompt NOT overwritten

    # 2. MOSS-Image
    moss_prompt = (
        MossImageLayoutPromptInvocation(
            prompt="a bookshop interior",
            regions=[MossImageLayoutRegion(kind="object", caption="oak bookshelf", bbox=[0, 0, 500, 800])],
            width=1024,
            height=1024,
        )
        .invoke(ctx)
        .value
    )
    moss_cond = (
        MossImageTextEncoderInvocation(
            prompt=moss_prompt,
            qwen3_5_encoder=Qwen35EncoderField(
                tokenizer=tok,
                text_encoder=_make_model_id(
                    key="moss-enc", base=BaseModelType.MossImage, model_type=ModelType.Qwen35Encoder
                ),
            ),
        )
        .invoke(ctx)
        .conditioning
    )
    moss_md = (
        MossImageDenoiseInvocation.model_construct(
            transformer=TransformerField(
                transformer=_make_model_id(key="moss-tf", base=BaseModelType.MossImage), loras=[]
            ),
            positive_conditioning=moss_cond,
            width=1024,
            height=1024,
            steps=16,
            cfg_scale=1.5,
            denoising_start=0.0,
            denoising_end=1.0,
            uncond_skip_layers=[22],
            seed=2,
            metadata=MetadataField.model_validate({"positive_prompt": "a bookshop interior"}),
        )
        ._build_metadata()
        .root
    )
    assert moss_md["moss_image_layout_prompt"] == moss_prompt
    assert moss_md["positive_prompt"] == "a bookshop interior"  # existing typed prompt NOT overwritten

    # 3. Ideogram 4 (both with existing typed positive_prompt AND direct Denoise->Decode)
    ideo_caption = (
        Ideogram4CaptionBuilderInvocation(
            prompt="a vibrant coral reef",
            regions=[Ideogram4Region(prompt="clownfish", bbox=[200, 300, 600, 700])],
            color_palette=["#FF7F50", "#008080"],
        )
        .invoke(ctx)
        .value
    )
    ideo_cond = (
        Ideogram4TextEncoderInvocation(
            prompt=ideo_caption,
            qwen3_encoder=Qwen3EncoderField(
                tokenizer=tok,
                text_encoder=_make_model_id(
                    key="ideo-enc", base=BaseModelType.Ideogram4, model_type=ModelType.Qwen3VLEncoder
                ),
            ),
        )
        .invoke(ctx)
        .conditioning
    )

    ideo_with_existing = (
        Ideogram4DenoiseInvocation.model_construct(
            transformer=TransformerField(
                transformer=_make_model_id(key="ideo-tf", base=BaseModelType.Ideogram4), loras=[]
            ),
            positive_conditioning=ideo_cond,
            sampler_preset="V4_DEFAULT_20",
            steps=None,
            guidance_scale=None,
            mu=None,
            width=1024,
            height=1024,
            seed=3,
            metadata=MetadataField.model_validate({"positive_prompt": "user typed reef prompt"}),
        )
        ._build_metadata()
        .root
    )
    assert ideo_with_existing["ideogram4_caption"] == ideo_caption
    assert ideo_with_existing["positive_prompt"] == "user typed reef prompt"
    assert isinstance(ideo_with_existing["ideogram4_color_palette"], list)
    assert len(ideo_with_existing["ideogram4_color_palette"]) == 2
    assert all(c.startswith("#") for c in ideo_with_existing["ideogram4_color_palette"])

    # Direct Denoise->Decode (no incoming positive_prompt)
    ideo_direct = (
        Ideogram4DenoiseInvocation.model_construct(
            transformer=TransformerField(
                transformer=_make_model_id(key="ideo-tf", base=BaseModelType.Ideogram4), loras=[]
            ),
            positive_conditioning=ideo_cond,
            sampler_preset="V4_DEFAULT_20",
            steps=None,
            guidance_scale=None,
            mu=None,
            width=1024,
            height=1024,
            seed=4,
            metadata=None,
        )
        ._build_metadata()
        .root
    )
    assert ideo_direct["positive_prompt"] == "a vibrant coral reef"
    assert ideo_direct["ideogram4_caption"] == ideo_caption
    assert ideo_direct["ideogram4_color_palette"] == ideo_with_existing["ideogram4_color_palette"]


def test_regional_prompts_polarity_order_and_sdxl_primary() -> None:
    """Item 6: SDXL style/clip_skip/aesthetic come from first unmasked item in both orders,
    and negative-only regions survive build_denoise_metadata()."""
    from invokeai.app.invocations.metadata import build_denoise_metadata

    m1 = TensorField(tensor_name="m1")
    m2 = TensorField(tensor_name="m2")
    pos_masked = ConditioningField(
        conditioning_name="pm",
        prompt="left lantern",
        style_prompt="MASKED STYLE",
        skipped_layers=9,
        aesthetic_score=1.0,
        mask=m1,
    )
    pos_global = ConditioningField(
        conditioning_name="pg",
        prompt="night market",
        style_prompt="GLOBAL STYLE",
        skipped_layers=2,
        aesthetic_score=6.8,
        mask=None,
    )
    neg_masked = ConditioningField(
        conditioning_name="nm",
        prompt="blurry crowd",
        style_prompt="MASKED NEG STYLE",
        aesthetic_score=9.0,
        mask=m2,
    )
    neg_global = ConditioningField(
        conditioning_name="ng",
        prompt="watermark",
        style_prompt="GLOBAL NEG STYLE",
        aesthetic_score=2.2,
        mask=None,
    )

    for pos_order, neg_order in (
        ([pos_masked, pos_global], [neg_masked, neg_global]),
        ([pos_global, pos_masked], [neg_global, neg_masked]),
    ):
        extracted = extract_conditioning_metadata(pos_order, neg_order)
        assert extracted["positive_prompt"] == "night market"
        assert extracted["negative_prompt"] == "watermark"
        assert extracted["positive_style_prompt"] == "GLOBAL STYLE"
        assert extracted["clip_skip"] == 2
        assert extracted["positive_aesthetic_score"] == 6.8
        assert extracted["negative_style_prompt"] == "GLOBAL NEG STYLE"
        assert extracted["negative_aesthetic_score"] == 2.2
        assert extracted["regions"] == [
            {"positive_prompt": "left lantern"},
            {"negative_prompt": "blurry crowd"},
        ]

    # Negative-only regions must NOT be wiped by build_denoise_metadata()
    neg_only_updates = extract_conditioning_metadata(
        positive_conditioning=pos_global,
        negative_conditioning=[neg_masked],
    )
    md = build_denoise_metadata(MetadataField.model_validate({}), neg_only_updates).root
    assert md["positive_prompt"] == "night market"
    assert md["negative_prompt"] == "blurry crowd"
    assert md["regions"] == [{"negative_prompt": "blurry crowd"}]


def test_minimax_h3_image_and_gguf_vision_tower_metadata(monkeypatch) -> None:
    """Item 9: MiniMax-H3-Image direct metadata and Krea-2/Qwen-Image-2.1 GGUF vision_tower preservation."""
    from invokeai.app.invocations.minimax_h3_image.minimax_h3_image_denoise import MiniMaxH3ImageDenoiseInvocation
    from invokeai.app.invocations.qwen_image_2_1.qwen_image_2_1_denoise import QwenImage21DenoiseInvocation
    from invokeai.app.invocations.text_encoder.minimax_h3_image_text_encoder import MiniMaxH3ImageTextEncoderInvocation

    ctx = _mock_context()
    tok = _make_model_id(key="tok", model_type=ModelType.Main)
    tower_id = _make_model_id(
        key="qwen3-vl-mmproj", base=BaseModelType.Any, model_type=ModelType.Qwen3VLVisionTower, submodel_type=None
    )

    # 1. MiniMax-H3-Image direct Denoise->Decode
    monkeypatch.setattr(
        "invokeai.app.invocations.text_encoder.minimax_h3_image_text_encoder.peak_dequant_transient_bytes",
        lambda *a, **k: 0,
    )
    monkeypatch.setattr(
        "invokeai.app.invocations.text_encoder.minimax_h3_image_text_encoder.estimate_conditioner_working_memory",
        lambda *a, **k: 0,
    )
    monkeypatch.setattr(
        "invokeai.app.invocations.text_encoder.minimax_h3_image_text_encoder.build_request_presentation",
        lambda *a, **k: SimpleNamespace(token_ids=[1, 2], num_vision_patches=0),
    )
    monkeypatch.setattr(
        "invokeai.app.invocations.text_encoder.minimax_h3_image_text_encoder.encode_presentation",
        lambda *a, **k: (torch.zeros(1, 4, 8), torch.zeros(1, 4, dtype=torch.long)),
    )
    h3_enc = _make_model_id(key="h3-qwen3vl", base=BaseModelType.MiniMaxH3, model_type=ModelType.Qwen3VLEncoder)
    h3_src = _make_model_id(key="h3-main", base=BaseModelType.MiniMaxH3, model_type=ModelType.Main)
    for model_in, expected_enc, expected_src in ((h3_enc, h3_enc, None), (h3_src, None, h3_src)):
        cond = (
            MiniMaxH3ImageTextEncoderInvocation(
                prompt="minimax h3 image prompt",
                text_encoder=MiniMaxH3TextEncoderField(tokenizer=model_in, processor=model_in, text_encoder=model_in),
            )
            .invoke(ctx)
            .conditioning
        )
        md = (
            MiniMaxH3ImageDenoiseInvocation.model_construct(
                transformer=TransformerField(
                    transformer=_make_model_id(key="h3i-tf", base=BaseModelType.MiniMaxH3), loras=[]
                ),
                positive_conditioning=cond,
                width=1024,
                height=1024,
                denoising_start=0.0,
                denoising_end=1.0,
                latents=None,
                denoise_mask=None,
                seed=7,
            )
            ._build_metadata()
            .root
        )
        assert md["positive_prompt"] == "minimax h3 image prompt"
        assert md.get("qwen3_vl_encoder") == expected_enc
        assert md.get("minimax_h3_image_component_source") == expected_src

    # 2. Krea-2 GGUF encoder + separate vision_tower
    krea_gguf = _make_model_id(key="krea-gguf-enc", base=BaseModelType.Krea2, model_type=ModelType.Qwen3VLEncoder)
    monkeypatch.setattr(
        Krea2TextEncoderInvocation,
        "_encode",
        lambda *a, **k: (torch.zeros(1, 4, _NUM_TEXT_LAYERS, 8), torch.ones(1, 4, dtype=torch.bool)),
    )
    krea_cond = (
        Krea2TextEncoderInvocation(
            prompt="krea gguf edit",
            qwen3_vl_encoder=Qwen3VLEncoderField(tokenizer=tok, text_encoder=krea_gguf, vision_tower=tower_id),
        )
        .invoke(ctx)
        .conditioning
    )
    krea_md = (
        Krea2DenoiseInvocation.model_construct(
            transformer=TransformerField(transformer=_make_model_id(key="krea-tf", base=BaseModelType.Krea2), loras=[]),
            positive_conditioning=krea_cond,
            steps=8,
            cfg_scale=1.0,
        )
        ._build_metadata()
        .root
    )
    assert krea_md["qwen3_vl_encoder"] == krea_gguf
    assert krea_md["qwen3_vl_vision_tower"] == tower_id

    # 3. Qwen-Image-2.1 GGUF encoder + separate vision_tower
    q21_gguf = _make_model_id(key="q21-gguf-enc", base=BaseModelType.QwenImage21, model_type=ModelType.Qwen3VLEncoder)
    monkeypatch.setattr(
        "invokeai.app.invocations.text_encoder.qwen_image_2_1_text_encoder.sequence_length", lambda *a, **k: 4
    )
    monkeypatch.setattr(
        "invokeai.app.invocations.text_encoder.qwen_image_2_1_text_encoder.peak_dequant_transient_bytes",
        lambda *a, **k: 0,
    )
    monkeypatch.setattr(
        "invokeai.app.invocations.text_encoder.qwen_image_2_1_text_encoder.working_memory_bytes", lambda *a, **k: 0
    )
    monkeypatch.setattr(
        "invokeai.app.invocations.text_encoder.qwen_image_2_1_text_encoder.encode_prompt",
        lambda *a, **k: SimpleNamespace(embeds=torch.zeros(1, 4, 8), image_pad_mask=None, reference_grids=[]),
    )
    q21_cond = (
        QwenImage21TextEncoderInvocation(
            prompt="qwen21 gguf edit",
            qwen3_vl_encoder=Qwen3VLEncoderField(tokenizer=tok, text_encoder=q21_gguf, vision_tower=tower_id),
        )
        .invoke(ctx)
        .conditioning
    )
    q21_md = (
        QwenImage21DenoiseInvocation.model_construct(
            transformer=TransformerField(
                transformer=_make_model_id(key="q21-tf", base=BaseModelType.QwenImage21), loras=[]
            ),
            positive_conditioning=q21_cond,
            width=1024,
            height=1024,
            steps=8,
            cfg_scale=1.0,
            denoising_start=0.0,
            denoising_end=1.0,
            seed=9,
        )
        ._build_metadata()
        .root
    )
    assert q21_md["qwen3_vl_encoder"] == q21_gguf
    assert q21_md["qwen3_vl_vision_tower"] == tower_id


def test_sd3_records_only_applied_clip_loras(monkeypatch) -> None:
    """Item 13: Sd3TextEncoderInvocation records applied clip_l/clip_g LoRAs and excludes unapplied T5 LoRAs."""
    tok = _make_model_id(key="tok", model_type=ModelType.Main)
    clip_l_lora = LoRAField(lora=_make_model_id(key="lora-clip-l", model_type=ModelType.LoRA), weight=0.6)
    clip_g_lora = LoRAField(lora=_make_model_id(key="lora-clip-g", model_type=ModelType.LoRA), weight=0.4)
    t5_lora = LoRAField(lora=_make_model_id(key="lora-t5-unapplied", model_type=ModelType.LoRA), weight=0.9)

    def _fake_sd3_clip_encode(_self, _ctx, clip, _prefix):
        _record_stub_loras(clip.loras)
        return (torch.zeros(1, 77, 768), torch.zeros(1, 768))

    monkeypatch.setattr(Sd3TextEncoderInvocation, "_clip_encode", _fake_sd3_clip_encode)
    monkeypatch.setattr(Sd3TextEncoderInvocation, "_t5_encode", lambda *a, **k: torch.zeros(1, 64, 4096))

    out = (
        Sd3TextEncoderInvocation(
            prompt="sd3 clockwork tower",
            clip_l=CLIPField(
                tokenizer=tok,
                text_encoder=_make_model_id(
                    key="sd3-l", base=BaseModelType.StableDiffusion3, model_type=ModelType.CLIPEmbed
                ),
                skipped_layers=0,
                loras=[clip_l_lora],
            ),
            clip_g=CLIPField(
                tokenizer=tok,
                text_encoder=_make_model_id(
                    key="sd3-g", base=BaseModelType.StableDiffusion3, model_type=ModelType.CLIPEmbed
                ),
                skipped_layers=0,
                loras=[clip_g_lora],
            ),
            t5_encoder=T5EncoderField(
                tokenizer=tok,
                text_encoder=_make_model_id(
                    key="sd3-t5", base=BaseModelType.StableDiffusion3, model_type=ModelType.T5Encoder
                ),
                loras=[t5_lora],
            ),
        )
        .invoke(_mock_context())
        .conditioning
    )

    assert out.loras is not None
    assert [(item.model.key, item.weight, item.target) for item in out.loras] == [
        ("lora-clip-l", 0.6, "text_encoder_1"),
        ("lora-clip-g", 0.4, "text_encoder_2"),
    ]


def test_extract_encoder_model_rejects_main_and_routes_to_component_source(monkeypatch) -> None:
    """Bundled ModelType.Main checkpoints must not populate standalone encoder slots."""
    from invokeai.app.invocations.metadata import build_denoise_metadata, extract_standalone_encoder_and_source

    main_id = _make_model_id(key="qwen21-main", base=BaseModelType.QwenImage21, model_type=ModelType.Main)
    tok_id = _make_model_id(key="tok", base=BaseModelType.QwenImage21, model_type=ModelType.Main)
    wrapper = Qwen3VLEncoderField(tokenizer=tok_id, text_encoder=main_id)

    assert extract_encoder_model(main_id) is None
    assert extract_encoder_model(wrapper) is None
    assert extract_standalone_encoder_and_source(wrapper) == (None, main_id)

    monkeypatch.setattr(
        "invokeai.app.invocations.text_encoder.qwen_image_2_1_text_encoder.sequence_length", lambda *a, **k: 4
    )
    monkeypatch.setattr(
        "invokeai.app.invocations.text_encoder.qwen_image_2_1_text_encoder.peak_dequant_transient_bytes",
        lambda *a, **k: 0,
    )
    monkeypatch.setattr(
        "invokeai.app.invocations.text_encoder.qwen_image_2_1_text_encoder.working_memory_bytes", lambda *a, **k: 0
    )
    monkeypatch.setattr(
        "invokeai.app.invocations.text_encoder.qwen_image_2_1_text_encoder.encode_prompt",
        lambda *a, **k: SimpleNamespace(embeds=torch.zeros(1, 4, 8), image_pad_mask=None, reference_grids=[]),
    )
    cond = (
        QwenImage21TextEncoderInvocation(prompt="bundled qwen21", qwen3_vl_encoder=wrapper)
        .invoke(_mock_context())
        .conditioning
    )
    assert cond.qwen3_vl_encoder is None
    md = build_denoise_metadata(None, {}, positive_conditioning=cond).root
    assert "qwen3_vl_encoder" not in md


@pytest.mark.parametrize(
    ("attr", "metadata_key", "caption_value"),
    [
        ("flux3_caption", "flux3_caption", "negative flux3 layout"),
        ("layout_prompt", "moss_image_layout_prompt", "negative moss layout"),
        ("ideogram4_caption", "ideogram4_caption", "negative ideogram caption"),
    ],
)
def test_negative_layout_caption_does_not_leak_or_preserve_stale_positive_prompt(
    attr: str, metadata_key: str, caption_value: str
) -> None:
    """Compiled caption/layout fields come strictly from pos_list so negative conditioning cannot keep stale prompts."""
    from invokeai.app.invocations.metadata import build_denoise_metadata, extract_conditioning_metadata

    existing = MetadataField.model_validate({"positive_prompt": "stale upstream prompt"})
    pos = SimpleNamespace(prompt="fresh positive prompt")
    neg = SimpleNamespace(prompt="negative prompt", **{attr: caption_value})

    updates = extract_conditioning_metadata(positive_conditioning=pos, negative_conditioning=neg)
    assert metadata_key not in updates

    md = build_denoise_metadata(existing, {}, positive_conditioning=pos, negative_conditioning=neg).root
    assert metadata_key not in md
    assert md["positive_prompt"] == "fresh positive prompt"


def test_bypassed_second_seed_variance_modifier_preserves_upstream_active_state() -> None:
    """A zero-strength downstream seed variance modifier must keep upstream active metadata intact."""
    ctx = _mock_context()

    # Krea-2
    krea_initial = ctx.conditioning.save(
        ConditioningFieldData(
            conditionings=[
                Krea2ConditioningInfo(
                    prompt_embeds=torch.randn(1, 8, _NUM_TEXT_LAYERS, 16),
                    prompt_embeds_mask=torch.ones(1, 8, dtype=torch.bool),
                )
            ]
        )
    )
    krea_base = Krea2ConditioningField(conditioning_name=krea_initial, prompt="owl")
    krea_active = (
        Krea2SeedVarianceInvocation(conditioning=krea_base, variance_seed=7, strength=0.5, randomize_percent=12.5)
        .invoke(ctx)
        .conditioning
    )
    krea_bypassed = (
        Krea2SeedVarianceInvocation(conditioning=krea_active, variance_seed=9, strength=0.0, randomize_percent=0.0)
        .invoke(ctx)
        .conditioning
    )
    assert krea_bypassed.conditioning_name == krea_active.conditioning_name
    assert krea_bypassed.seed_variance_enabled is True
    assert krea_bypassed.seed_variance_strength == 0.5
    assert krea_bypassed.seed_variance_randomize_percent == 12.5
    assert krea_bypassed.seed_variance_seed == 7

    # Z-Image
    z_initial = ctx.conditioning.save(
        ConditioningFieldData(conditionings=[ZImageConditioningInfo(prompt_embeds=torch.randn(1, 8, 64))])
    )
    z_base = ZImageConditioningField(conditioning_name=z_initial, prompt="cavern")
    z_active = (
        ZImageSeedVarianceEnhancerInvocation(conditioning=z_base, seed=7, strength=0.5, randomize_percent=12.5)
        .invoke(ctx)
        .conditioning
    )
    z_bypassed = (
        ZImageSeedVarianceEnhancerInvocation(conditioning=z_active, seed=9, strength=0.0, randomize_percent=50.0)
        .invoke(ctx)
        .conditioning
    )
    assert z_bypassed.conditioning_name == z_active.conditioning_name
    assert z_bypassed.seed_variance_enabled is True
    assert z_bypassed.seed_variance_strength == 0.5
    assert z_bypassed.seed_variance_randomize_percent == 12.5
    assert z_bypassed.seed_variance_seed == 7


@pytest.mark.parametrize("masked_first", [False, True])
def test_regional_modifiers_do_not_leak_into_global_settings(masked_first: bool) -> None:
    """Masked regional conditionings must never leak modifier parameters into global metadata in either order."""
    region_mask = TensorField(tensor_name="region-mask-1")
    global_unmodified = Krea2ConditioningField(conditioning_name="k-global", prompt="global scene")
    masked_region = Krea2ConditioningField(
        conditioning_name="k-region",
        prompt="masked detail",
        mask=region_mask,
        rebalance_enabled=True,
        rebalance_multiplier=-1.0,
        rebalance_weights="1.0,0.0",
        seed_variance_enabled=True,
        seed_variance_strength=0.9,
        seed_variance_randomize_percent=30.0,
        seed_variance_seed=77,
    )
    pos_list = [masked_region, global_unmodified] if masked_first else [global_unmodified, masked_region]
    extracted = extract_conditioning_metadata(positive_conditioning=pos_list)
    assert extracted["positive_prompt"] == "global scene"
    assert extracted["regions"] == [{"positive_prompt": "masked detail"}]
    for leaked in (
        "krea2_rebalance_enabled",
        "krea2_rebalance_multiplier",
        "krea2_rebalance_weights",
        "krea2_seed_variance_enabled",
        "krea2_seed_variance_strength",
        "krea2_seed_variance_randomize_percent",
        "krea2_seed_variance_seed",
    ):
        assert leaked not in extracted

    # Verify non-Krea modifiers (Z-Image, Ideogram 4, Qwen Image) on masked dicts also stay isolated.
    other_masked = {
        "prompt": "masked other",
        "mask": region_mask,
        "qwen3_source": None,
        "seed_variance_enabled": True,
        "seed_variance_strength": 0.5,
        "seed_variance_randomize_percent": 20.0,
        "seed_variance_seed": 99,
        "color_palette": ["#ff0000"],
        "quantization": "int8",
    }
    other_global = {"prompt": "global other"}
    other_list = [other_masked, other_global] if masked_first else [other_global, other_masked]
    other_extracted = extract_conditioning_metadata(positive_conditioning=other_list)
    assert other_extracted["positive_prompt"] == "global other"
    for leaked in (
        "z_image_seed_variance_enabled",
        "z_image_seed_variance_strength",
        "z_image_seed_variance_randomize_percent",
        "z_image_seed_variance_seed",
        "ideogram4_color_palette",
        "qwen_image_quantization",
    ):
        assert leaked not in other_extracted


def test_independent_seed_variance_seed_recorded_when_differing_from_denoise_seed() -> None:
    """Variance seed is kept when it differs from the denoise seed and omitted when it matches (including 0)."""
    ctx = _mock_context()
    krea_tf = _make_model_id(key="krea-tf", base=BaseModelType.Krea2, model_type=ModelType.Main)
    z_tf = _make_model_id(key="z-tf", base=BaseModelType.ZImage, model_type=ModelType.Main)

    krea_initial = ctx.conditioning.save(
        ConditioningFieldData(
            conditionings=[
                Krea2ConditioningInfo(
                    prompt_embeds=torch.randn(1, 8, _NUM_TEXT_LAYERS, 16),
                    prompt_embeds_mask=torch.ones(1, 8, dtype=torch.bool),
                )
            ]
        )
    )
    krea_base = Krea2ConditioningField(conditioning_name=krea_initial, prompt="owl")

    def _krea_md(var_seed: int, denoise_seed: int, existing: MetadataField | None = None) -> dict:
        cond = (
            Krea2SeedVarianceInvocation(conditioning=krea_base, variance_seed=var_seed, strength=0.4)
            .invoke(ctx)
            .conditioning
        )
        return (
            Krea2DenoiseInvocation.model_construct(
                transformer=TransformerField(transformer=krea_tf, loras=[]),
                positive_conditioning=cond,
                width=512,
                height=512,
                steps=8,
                cfg_scale=1.0,
                denoising_start=0.0,
                denoising_end=1.0,
                seed=denoise_seed,
                metadata=existing,
            )
            ._build_metadata()
            .root
        )

    k7 = _krea_md(7, 123)
    k9 = _krea_md(9, 123)
    assert k7["krea2_seed_variance_seed"] == 7
    assert k9["krea2_seed_variance_seed"] == 9
    assert k7 != k9
    assert "krea2_seed_variance_seed" not in _krea_md(
        123, 123, existing=MetadataField.model_validate({"krea2_seed_variance_seed": 7})
    )
    assert _krea_md(0, 123)["krea2_seed_variance_seed"] == 0
    assert "krea2_seed_variance_seed" not in _krea_md(0, 0)

    z_initial = ctx.conditioning.save(
        ConditioningFieldData(conditionings=[ZImageConditioningInfo(prompt_embeds=torch.randn(1, 8, 64))])
    )
    z_base = ZImageConditioningField(conditioning_name=z_initial, prompt="cavern")

    def _z_md(var_seed: int, denoise_seed: int) -> dict:
        cond = (
            ZImageSeedVarianceEnhancerInvocation(conditioning=z_base, seed=var_seed, strength=0.4)
            .invoke(ctx)
            .conditioning
        )
        return (
            ZImageDenoiseInvocation.model_construct(
                transformer=TransformerField(transformer=z_tf, loras=[]),
                positive_conditioning=cond,
                vae=None,
                control=None,
                noise=None,
                latents=None,
                width=512,
                height=512,
                steps=8,
                guidance_scale=1.0,
                shift=None,
                scheduler="euler",
                denoising_start=0.0,
                denoising_end=1.0,
                add_noise=True,
                seed=denoise_seed,
            )
            ._build_metadata()
            .root
        )

    z7 = _z_md(7, 123)
    z9 = _z_md(9, 123)
    assert z7["z_image_seed_variance_seed"] == 7
    assert z9["z_image_seed_variance_seed"] == 9
    assert z7 != z9
    assert "z_image_seed_variance_seed" not in _z_md(123, 123)
    assert _z_md(0, 123)["z_image_seed_variance_seed"] == 0
    assert "z_image_seed_variance_seed" not in _z_md(0, 0)


def test_serialize_lora_metadata_keyword_target_does_not_mutate_or_override() -> None:
    lora_id = _make_model_id(key="lora-kw", name="LoRA KW", model_type=ModelType.LoRA, submodel_type=None)
    raw_dict = {"model": lora_id.model_dump(exclude_none=True), "weight": 0.6}
    explicit_enc = {"model": lora_id.model_dump(exclude_none=True), "weight": 0.6, "target": "text_encoder"}
    wan_high = {"model": lora_id.model_dump(exclude_none=True), "weight": 0.6, "target": "high"}

    # Untargeted dict and LoRAField receive keyword target without mutating caller dict.
    out_from_dict = serialize_lora_metadata([raw_dict], target="transformer")
    assert out_from_dict == [{"model": lora_id.model_dump(exclude_none=True), "weight": 0.6, "target": "transformer"}]
    assert "target" not in raw_dict

    out_from_field = serialize_lora_metadata([LoRAField(lora=lora_id, weight=0.6)], target="unet")
    assert out_from_field == [{"model": lora_id.model_dump(exclude_none=True), "weight": 0.6, "target": "unet"}]

    # Explicit item target is preserved and collapses with keyword denoiser target when matching (key, weight).
    assert serialize_lora_metadata([explicit_enc], target="transformer") == [explicit_enc]
    assert serialize_lora_metadata([wan_high], target="transformer") == [wan_high]
    assert serialize_lora_metadata([raw_dict], [explicit_enc], target="transformer") == [
        {"model": lora_id.model_dump(exclude_none=True), "weight": 0.6}
    ]
    assert "target" not in raw_dict
    assert explicit_enc["target"] == "text_encoder"


@pytest.mark.parametrize("masked_first", [False, True])
def test_regional_standalone_encoder_does_not_override_or_fill_global_encoder(masked_first: bool) -> None:
    """Global standalone encoder selection must ignore masked regions in either collection order."""
    region_mask = TensorField(tensor_name="region-enc-mask")
    global_enc = _make_model_id(key="global-enc", name="Global Enc", model_type=ModelType.T5Encoder)
    regional_enc = _make_model_id(key="regional-enc", name="Regional Enc", model_type=ModelType.T5Encoder)

    # Case 1: Different encoders on unmasked global vs masked regional — always record global.
    unmasked_global = Krea2ConditioningField(conditioning_name="c-global", prompt="global", qwen3_vl_encoder=global_enc)
    masked_regional = Krea2ConditioningField(
        conditioning_name="c-region", prompt="region", mask=region_mask, qwen3_vl_encoder=regional_enc
    )
    pos_list = [masked_regional, unmasked_global] if masked_first else [unmasked_global, masked_regional]
    extracted = extract_conditioning_metadata(positive_conditioning=pos_list)
    assert extracted["qwen3_vl_encoder"].key == "global-enc"

    # Case 2: Bundled global (encoder=None) + standalone masked regional — global slot stays omitted.
    bundled_global = Krea2ConditioningField(conditioning_name="c-bundled", prompt="global", qwen3_vl_encoder=None)
    pos_list_bundled = [masked_regional, bundled_global] if masked_first else [bundled_global, masked_regional]
    extracted_bundled = extract_conditioning_metadata(positive_conditioning=pos_list_bundled)
    assert "qwen3_vl_encoder" not in extracted_bundled


@pytest.mark.parametrize(
    ("is_compiled_caption", "existing_pos_prompt", "expected_prompt", "expected_caption"),
    [
        (False, None, "plain upsampled text", None),
        (False, "original prompt", "plain upsampled text", None),
        (True, None, "plain upsampled text", "plain upsampled text"),
        (True, "original prompt", "original prompt", "plain upsampled text"),
    ],
)
def test_flux3_plain_upsampler_caption_preservation_matrix(
    monkeypatch,
    is_compiled_caption: bool,
    existing_pos_prompt: str | None,
    expected_prompt: str,
    expected_caption: str | None,
) -> None:
    """Preserving both original positive_prompt and plain-text upsampler output requires both settings."""
    ctx = _mock_context()
    fake_encoder_model = MagicMock()
    monkeypatch.setattr(
        "invokeai.app.invocations.text_encoder.flux3_text_encoder.encode_flux3_prompt",
        lambda prompt, tokenizer, text_encoder, device: torch.zeros(1, 4, 8),
    )
    monkeypatch.setattr(
        "invokeai.app.invocations.text_encoder.flux3_text_encoder.peak_dequant_transient_bytes",
        lambda model, dtype: 0,
    )
    ctx.models.load = MagicMock(
        return_value=MagicMock(
            __enter__=MagicMock(return_value=fake_encoder_model),
            __exit__=MagicMock(return_value=False),
            model=fake_encoder_model,
            compute_device=torch.device("cpu"),
            model_on_device=MagicMock(
                return_value=MagicMock(
                    __enter__=MagicMock(return_value=(None, fake_encoder_model)),
                    __exit__=MagicMock(return_value=False),
                )
            ),
        )
    )
    enc_id = _make_model_id(key="flux3-enc", base=BaseModelType.Any, model_type=ModelType.Qwen3VLEncoder)
    node = Flux3TextEncoderInvocation(
        prompt="plain upsampled text",
        qwen3_vl_encoder=Qwen3VLEncoderField(tokenizer=enc_id, text_encoder=enc_id),
        is_compiled_caption=is_compiled_caption,
    )
    cond = node.invoke(ctx).conditioning
    existing = MetadataField.model_validate({"positive_prompt": existing_pos_prompt}) if existing_pos_prompt else None
    md = build_denoise_metadata(existing, {}, positive_conditioning=cond).root
    assert md["positive_prompt"] == expected_prompt
    assert md.get("flux3_caption") == expected_caption


def test_build_denoise_metadata_clears_stale_self_matching_source_and_conditioning_keys() -> None:
    """Audit Bug #3: Self-matching *_source keys are popped from both merged_updates and md,
    and fresh conditioning replacement clears stale conditioning-derived keys."""
    diffusers_a = _make_model_id(key="diffusers-a", name="Diffusers A", model_type=ModelType.Main)
    diffusers_b = _make_model_id(key="diffusers-b", name="Diffusers B", model_type=ModelType.Main)
    old_t5 = _make_model_id(key="old-t5", name="Old T5", model_type=ModelType.T5Encoder)

    # 3a-1: existing has qwen3_source=DiffusersA; Pass 2 runs model=DiffusersB with qwen3_source=DiffusersB.
    # Popping from both merged_updates and md prevents stale DiffusersA from surviving.
    existing_a = MetadataField.model_validate(
        {"model": diffusers_a.model_dump(), "qwen3_source": diffusers_a.model_dump()}
    )
    md_b = build_denoise_metadata(
        existing_a,
        {"model": diffusers_b, "qwen3_source": diffusers_b},
        positive_conditioning=None,
    ).root
    assert md_b["model"] == diffusers_b
    assert "qwen3_source" not in md_b

    # 3a-2: existing already has qwen3_source=DiffusersB; Pass 2 runs model=DiffusersB with no conditioning.
    existing_b = MetadataField.model_validate({"qwen3_source": diffusers_b.model_dump()})
    md_b2 = build_denoise_metadata(existing_b, {"model": diffusers_b}).root
    assert "qwen3_source" not in md_b2

    # 3a-3: existing has qwen3_source=DiffusersB; Pass 2 runs model=DiffusersB with new qwen3_source=DiffusersC.
    # Stale md[qwen3_source] matching main_keys must NOT pop the valid new merged_updates[qwen3_source]=DiffusersC.
    diffusers_c = _make_model_id(key="diffusers-c", name="Diffusers C", model_type=ModelType.Main)
    md_bc = build_denoise_metadata(
        existing_b,
        {"model": diffusers_b, "qwen3_source": diffusers_c},
    ).root
    assert md_bc["model"] == diffusers_b
    assert md_bc["qwen3_source"] == diffusers_c

    # 3b-1: Fresh positive conditioning replacement (CFG=1, negative_conditioning=None) clears stale keys.
    stale_full = MetadataField.model_validate(
        {
            "seed": 42,
            "positive_prompt": "old pos",
            "negative_prompt": "old neg",
            "negative_prompts": ["old neg 1", "old neg 2"],
            "negative_style_prompt": "old neg style",
            "negative_aesthetic_score": 2.0,
            "positive_style_prompt": "old pos style",
            "clip_skip": 2,
            "positive_aesthetic_score": 7.5,
            "krea2_rebalance_enabled": True,
            "krea2_rebalance_multiplier": 1.5,
            "krea2_rebalance_weights": "1.0,2.0",
            "krea2_seed_variance_enabled": True,
            "krea2_seed_variance_strength": 0.4,
            "krea2_seed_variance_randomize_percent": 15.0,
            "krea2_seed_variance_seed": 99,
            "z_image_seed_variance_enabled": True,
            "z_image_seed_variance_strength": 0.3,
            "z_image_seed_variance_randomize_percent": 10.0,
            "z_image_seed_variance_seed": 88,
            "ideogram4_color_palette": ["#ff0000"],
            "qwen_image_quantization": "int8",
            "t5_encoder": old_t5.model_dump(),
            "qwen3_source": diffusers_a.model_dump(),
            "flux3_caption": "old flux3 caption",
            "moss_image_layout_prompt": "old layout",
            "ideogram4_caption": "old ideo caption",
            "regions": [{"positive_prompt": "old region"}],
        }
    )
    fresh_md = build_denoise_metadata(
        stale_full,
        {"model": diffusers_b, "seed": 42},
        positive_conditioning=SimpleNamespace(prompt="fresh plain"),
        negative_conditioning=None,
    ).root
    assert fresh_md["positive_prompt"] == "fresh plain"
    assert fresh_md["qwen3_source"] == diffusers_a.model_dump()
    for cleared_key in (
        "negative_prompt",
        "negative_prompts",
        "negative_style_prompt",
        "negative_aesthetic_score",
        "positive_style_prompt",
        "clip_skip",
        "positive_aesthetic_score",
        "krea2_rebalance_enabled",
        "krea2_rebalance_multiplier",
        "krea2_rebalance_weights",
        "krea2_seed_variance_enabled",
        "krea2_seed_variance_strength",
        "krea2_seed_variance_randomize_percent",
        "krea2_seed_variance_seed",
        "z_image_seed_variance_enabled",
        "z_image_seed_variance_strength",
        "z_image_seed_variance_randomize_percent",
        "z_image_seed_variance_seed",
        "ideogram4_color_palette",
        "qwen_image_quantization",
        "t5_encoder",
        "flux3_caption",
        "moss_image_layout_prompt",
        "ideogram4_caption",
        "regions",
    ):
        assert cleared_key not in fresh_md, f"Expected stale key {cleared_key} to be cleared"

    # 3b-2: Negative-only replacement preserves positive regions and seed variance seeds,
    # removes negative-only regions, and clears stale negative prompt/style/aesthetic keys.
    neg_only_md = build_denoise_metadata(
        MetadataField.model_validate(
            {
                "positive_prompt": "keep pos",
                "negative_prompt": "old neg",
                "negative_prompts": ["old neg 1", "old neg 2"],
                "negative_style_prompt": "old neg style",
                "negative_aesthetic_score": 1.5,
                "krea2_seed_variance_seed": 77,
                "z_image_seed_variance_seed": 88,
                "regions": [
                    {"positive_prompt": "keep pos region"},
                    {"negative_prompt": "old neg region"},
                ],
            }
        ),
        {},
        positive_conditioning=None,
        negative_conditioning=SimpleNamespace(prompt="fresh neg"),
    ).root
    assert neg_only_md["positive_prompt"] == "keep pos"
    assert neg_only_md["negative_prompt"] == "fresh neg"
    assert "negative_prompts" not in neg_only_md
    assert neg_only_md["regions"] == [{"positive_prompt": "keep pos region"}]
    assert neg_only_md["krea2_seed_variance_seed"] == 77
    assert neg_only_md["z_image_seed_variance_seed"] == 88
    assert "negative_style_prompt" not in neg_only_md
    assert "negative_aesthetic_score" not in neg_only_md

    # Negative-only partial provenance (style_prompt with prompt=None) updates style without clearing prompts/regions.
    neg_promptless_md = build_denoise_metadata(
        MetadataField.model_validate(
            {
                "positive_prompt": "keep pos",
                "negative_prompt": "old neg",
                "negative_prompts": ["old neg 1"],
                "regions": [{"negative_prompt": "old neg region"}],
            }
        ),
        {},
        positive_conditioning=None,
        negative_conditioning=SimpleNamespace(prompt=None, style_prompt="new neg style"),
    ).root
    assert neg_promptless_md["negative_prompt"] == "old neg"
    assert neg_promptless_md["negative_prompts"] == ["old neg 1"]
    assert neg_promptless_md["regions"] == [{"negative_prompt": "old neg region"}]
    assert neg_promptless_md["negative_style_prompt"] == "new neg style"

    # 3b-4: seed=0 vs seed_variance_seed=0 (omitted) and seed=0 vs seed_variance_seed=7 (preserved).
    same_zero_md = build_denoise_metadata(
        None,
        {"seed": 0, "krea2_seed_variance_seed": 0, "z_image_seed_variance_seed": 0},
        positive_conditioning=SimpleNamespace(prompt="zero"),
    ).root
    assert same_zero_md["seed"] == 0
    assert "krea2_seed_variance_seed" not in same_zero_md
    assert "z_image_seed_variance_seed" not in same_zero_md

    diff_zero_md = build_denoise_metadata(
        None,
        {"seed": 0, "krea2_seed_variance_seed": 7, "z_image_seed_variance_seed": 7},
        positive_conditioning=SimpleNamespace(prompt="zero diff"),
    ).root
    assert diff_zero_md["seed"] == 0
    assert diff_zero_md["krea2_seed_variance_seed"] == 7
    assert diff_zero_md["z_image_seed_variance_seed"] == 7

    # 3b-3: Partial updates without conditioning (e.g. anima_denoise_meta) and cond_updates preserve existing keys.
    partial_md = build_denoise_metadata(stale_full, {"steps": 12}).root
    assert partial_md["t5_encoder"] == old_t5.model_dump()
    assert partial_md["krea2_seed_variance_seed"] == 99
    assert partial_md["regions"] == [{"positive_prompt": "old region"}]

    cond_updates_md = build_denoise_metadata(stale_full, {}, cond_updates={"refiner_steps": 10}).root
    assert cond_updates_md["t5_encoder"] == old_t5.model_dump()
    assert cond_updates_md["krea2_seed_variance_seed"] == 99
    assert cond_updates_md["regions"] == [{"positive_prompt": "old region"}]


def test_all_masked_positive_does_not_leak_encoder_or_sdxl_attrs() -> None:
    """Audit Bug #4: _strict_first_unmasked prevents masked regional conditionings from supplying
    global standalone encoders, style_prompt, clip_skip, or aesthetic_score."""
    m1 = TensorField(tensor_name="m1")
    m2 = TensorField(tensor_name="m2")
    regional_t5 = _make_model_id(key="regional-t5", name="Regional T5", model_type=ModelType.T5Encoder)

    # All-masked pos_list + unmasked bundled neg_list must pick the unmasked neg_list item, not masked pos.
    masked_pos = SimpleNamespace(
        prompt="masked region",
        mask=m1,
        t5_encoder=regional_t5,
        style_prompt="MASKED STYLE",
        skipped_layers=4,
        aesthetic_score=9.0,
    )
    unmasked_neg = SimpleNamespace(
        prompt="global neg",
        mask=None,
        t5_encoder=None,
        style_prompt="GLOBAL NEG STYLE",
        aesthetic_score=2.0,
    )
    extracted = extract_conditioning_metadata(positive_conditioning=[masked_pos], negative_conditioning=[unmasked_neg])
    assert extracted["positive_prompt"] == "masked region"
    assert extracted["negative_prompt"] == "global neg"
    assert extracted["negative_style_prompt"] == "GLOBAL NEG STYLE"
    assert extracted["negative_aesthetic_score"] == 2.0
    assert "t5_encoder" not in extracted
    assert "positive_style_prompt" not in extracted
    assert "clip_skip" not in extracted
    assert "positive_aesthetic_score" not in extracted

    # Reversing an all-masked pos_list must yield identical omitted SDXL/encoder metadata (no order flip).
    pos_a = ConditioningField(
        conditioning_name="pa",
        prompt="region a",
        mask=m1,
        style_prompt="STYLE A",
        skipped_layers=1,
        aesthetic_score=5.0,
    )
    pos_b = ConditioningField(
        conditioning_name="pb",
        prompt="region b",
        mask=m2,
        style_prompt="STYLE B",
        skipped_layers=3,
        aesthetic_score=8.0,
    )
    ext_ab = extract_conditioning_metadata(positive_conditioning=[pos_a, pos_b])
    ext_ba = extract_conditioning_metadata(positive_conditioning=[pos_b, pos_a])
    for key in ("positive_style_prompt", "clip_skip", "positive_aesthetic_score"):
        assert key not in ext_ab
        assert key not in ext_ba


def test_legacy_conditioning_edges_preserve_explicit_metadata() -> None:
    """ConditioningField instances with no Stage 2 metadata must not clear upstream metadata."""
    existing = MetadataField.model_validate(
        {
            "positive_prompt": "wired pos",
            "negative_prompt": "wired neg",
            "positive_style_prompt": "pos style",
            "negative_style_prompt": "neg style",
            "negative_aesthetic_score": 2.5,
            "clip_skip": 2,
            "regions": [
                {"positive_prompt": "pos region"},
                {"negative_prompt": "neg region"},
            ],
        }
    )

    # Legacy positive + legacy negative with CFG active preserves all explicitly wired fields.
    legacy_pair_md = build_denoise_metadata(
        existing,
        {"cfg_scale": 7.5},
        positive_conditioning=ConditioningField(conditioning_name="p1"),
        negative_conditioning=ConditioningField(conditioning_name="n1"),
    ).root
    assert legacy_pair_md["positive_prompt"] == "wired pos"
    assert legacy_pair_md["negative_prompt"] == "wired neg"
    assert legacy_pair_md["positive_style_prompt"] == "pos style"
    assert legacy_pair_md["negative_style_prompt"] == "neg style"
    assert legacy_pair_md["negative_aesthetic_score"] == 2.5
    assert legacy_pair_md["clip_skip"] == 2
    assert legacy_pair_md["regions"] == [
        {"positive_prompt": "pos region"},
        {"negative_prompt": "neg region"},
    ]

    # Native positive + legacy negative updates positive side while preserving negative metadata and negative regions.
    mixed_md = build_denoise_metadata(
        existing,
        {"cfg_scale": 7.5},
        positive_conditioning=SimpleNamespace(prompt="new"),
        negative_conditioning=ConditioningField(conditioning_name="n1"),
    ).root
    assert mixed_md["positive_prompt"] == "new"
    assert "positive_style_prompt" not in mixed_md
    assert "clip_skip" not in mixed_md
    assert mixed_md["negative_prompt"] == "wired neg"
    assert mixed_md["negative_style_prompt"] == "neg style"
    assert mixed_md["negative_aesthetic_score"] == 2.5
    assert mixed_md["regions"] == [{"negative_prompt": "neg region"}]


def test_qwen_image_distinct_component_source_survives_standalone_encoder() -> None:
    """Distinct Diffusers qwen_image_component_source survives alongside standalone qwen_image_qwen_vl_encoder,
    while a self-matching source equal to the active main model is still dropped."""
    from invokeai.app.invocations.qwen_image.qwen_image_denoise import QwenImageDenoiseInvocation

    single_file_tf = _make_model_id(
        key="qwen-gguf", name="Qwen GGUF", base=BaseModelType.QwenImage, model_type=ModelType.Main
    )
    diffusers_vae_src = _make_model_id(
        key="qwen-diffusers-vae", name="Qwen Diffusers", base=BaseModelType.QwenImage, model_type=ModelType.Main
    )
    standalone_vl = _make_model_id(
        key="qwen-vl-standalone", name="Qwen VL", base=BaseModelType.QwenImage, model_type=ModelType.QwenVLEncoder
    )

    existing = MetadataField.model_validate(
        {
            "qwen_image_component_source": diffusers_vae_src.model_dump(),
        }
    )
    pos_cond = QwenImageConditioningField(
        conditioning_name="qwen-pos",
        prompt="a ceramic teacup",
        qwen_image_qwen_vl_encoder=standalone_vl,
    )

    node_distinct = QwenImageDenoiseInvocation.model_construct(
        transformer=TransformerField(transformer=single_file_tf, loras=[]),
        positive_conditioning=pos_cond,
        vae=None,
        control=None,
        width=1024,
        height=1024,
        steps=20,
        cfg_scale=4.0,
        shift=None,
        denoising_start=0.0,
        denoising_end=1.0,
        seed=1,
        metadata=existing,
    )
    md_distinct = node_distinct._build_metadata().root
    assert md_distinct["qwen_image_qwen_vl_encoder"] == standalone_vl
    assert md_distinct["qwen_image_component_source"] == diffusers_vae_src.model_dump()

    # Self-matching source equal to the active model is still dropped.
    node_self = node_distinct.model_copy(
        update={"transformer": TransformerField(transformer=diffusers_vae_src, loras=[])}
    )
    md_self = node_self._build_metadata().root
    assert md_self["qwen_image_qwen_vl_encoder"] == standalone_vl
    assert "qwen_image_component_source" not in md_self


def test_serialize_lora_metadata_text_encoder_slot_collapsing() -> None:
    """Order-independent collapsing for text_encoder_1, text_encoder_2, text_encoder, and denoiser targets."""
    from itertools import permutations

    lora_id = _make_model_id(key="dual-te-lora", name="Dual TE LoRA", model_type=ModelType.LoRA, submodel_type=None)
    lora_dict = lora_id.model_dump(exclude_none=True)

    def _entry(weight: float, target: str | None) -> dict:
        d = {"model": lora_dict, "weight": weight}
        if target is not None:
            d["target"] = target
        return d

    te1_04 = _entry(0.4, "text_encoder_1")
    te2_04 = _entry(0.4, "text_encoder_2")
    te2_08 = _entry(0.8, "text_encoder_2")
    te_04 = _entry(0.4, "text_encoder")
    unet_04 = _entry(0.4, "unet")

    # Individual slots remain targeted
    assert serialize_lora_metadata([te1_04]) == [te1_04]
    assert serialize_lora_metadata([te2_04]) == [te2_04]

    # Different weights remain distinct
    assert serialize_lora_metadata([te1_04, te2_08]) == [te1_04, te2_08]

    # te1(0.4) + te2(0.4) collapses to text_encoder in both orders
    for order in permutations([te1_04, te2_04]):
        assert serialize_lora_metadata(list(order)) == [{"model": lora_dict, "weight": 0.4, "target": "text_encoder"}]

    # unet(0.4) + te1(0.4) stays distinct in both orders
    for order in permutations([unet_04, te1_04]):
        res = serialize_lora_metadata(list(order))
        assert len(res) == 2
        assert {e["target"] for e in res} == {"unet", "text_encoder_1"}

    # unet(0.4) + te1(0.4) + te2(0.4) collapses to a single untargeted entry in all 6 orders
    for order in permutations([unet_04, te1_04, te2_04]):
        assert serialize_lora_metadata(list(order)) == [{"model": lora_dict, "weight": 0.4}]

    # te + te1 collapses to te in both orders without duplicating
    for order in permutations([te_04, te1_04]):
        assert serialize_lora_metadata(list(order)) == [{"model": lora_dict, "weight": 0.4, "target": "text_encoder"}]

    # Caller dicts are never mutated
    assert te1_04["target"] == "text_encoder_1"
    assert te2_04["target"] == "text_encoder_2"
    assert unet_04["target"] == "unet"


def test_partial_provenance_conditioning_preserves_unrelated_metadata() -> None:
    """Partial conditioning nodes with prompt=None update their own keys without wiping unrelated
    encoders, prompts, clip_skip, regions, or negative metadata; prompt='' still establishes provenance."""
    vl_enc = _make_model_id(key="qwen3-vl", name="Qwen3 VL", model_type=ModelType.QwenVLEncoder)
    qwen3_enc = _make_model_id(key="qwen3", name="Qwen3", model_type=ModelType.Qwen3Encoder)
    lora_denoise = _make_model_id(key="denoise-lora", name="Denoise LoRA", model_type=ModelType.LoRA)
    lora_cond = _make_model_id(key="cond-lora", name="Cond LoRA", model_type=ModelType.LoRA)

    existing = MetadataField.model_validate(
        {
            "positive_prompt": "legacy pos",
            "negative_prompt": "legacy neg",
            "qwen3_vl_encoder": vl_enc.model_dump(),
            "qwen3_encoder": qwen3_enc.model_dump(),
            "clip_skip": 2,
            "positive_style_prompt": "old pos style",
            "regions": [
                {"positive_prompt": "pos region"},
                {"negative_prompt": "neg region"},
            ],
        }
    )

    # Krea-2 modifier over legacy conditioning
    krea_md = build_denoise_metadata(
        existing,
        {},
        positive_conditioning=SimpleNamespace(prompt=None, rebalance_enabled=True),
    ).root
    assert krea_md["krea2_rebalance_enabled"] is True
    assert krea_md["qwen3_vl_encoder"] == vl_enc.model_dump()
    assert krea_md["qwen3_encoder"] == qwen3_enc.model_dump()
    assert krea_md["positive_prompt"] == "legacy pos"
    assert krea_md["regions"] == existing.root["regions"]
    assert krea_md["negative_prompt"] == "legacy neg"

    # Z-Image seed variance modifier over legacy conditioning
    z_md = build_denoise_metadata(
        existing,
        {},
        positive_conditioning=SimpleNamespace(prompt=None, seed_variance_enabled=False, seed_variance_strength=0.0),
    ).root
    assert z_md["z_image_seed_variance_enabled"] is False
    assert z_md["z_image_seed_variance_strength"] == 0.0
    assert z_md["qwen3_vl_encoder"] == vl_enc.model_dump()
    assert z_md["qwen3_encoder"] == qwen3_enc.model_dump()
    assert z_md["positive_prompt"] == "legacy pos"
    assert z_md["regions"] == existing.root["regions"]
    assert z_md["negative_prompt"] == "legacy neg"

    # sdxl_refiner_compel_prompt-style conditioning on a non-refiner pass
    refiner_style_md = build_denoise_metadata(
        existing,
        {},
        positive_conditioning=SimpleNamespace(prompt=None, style_prompt="s", aesthetic_score=7.0),
    ).root
    assert refiner_style_md["positive_style_prompt"] == "s"
    assert refiner_style_md["positive_aesthetic_score"] == 7.0
    assert refiner_style_md["clip_skip"] == 2
    assert refiner_style_md["regions"] == existing.root["regions"]

    # LoRA-only conditioning merges loras while preserving prompt, encoders, regions, and negative prompt
    lora_md = build_denoise_metadata(
        existing,
        {"loras": [{"model": lora_denoise.model_dump(exclude_none=True), "weight": 0.5}]},
        positive_conditioning=SimpleNamespace(
            prompt=None,
            loras=[{"model": lora_cond.model_dump(exclude_none=True), "weight": 0.8}],
        ),
    ).root
    assert len(lora_md["loras"]) == 2
    assert {entry["model"]["key"] for entry in lora_md["loras"]} == {"denoise-lora", "cond-lora"}
    assert lora_md["positive_prompt"] == "legacy pos"
    assert lora_md["qwen3_vl_encoder"] == vl_enc.model_dump()
    assert lora_md["qwen3_encoder"] == qwen3_enc.model_dump()
    assert lora_md["regions"] == existing.root["regions"]
    assert lora_md["negative_prompt"] == "legacy neg"

    # Empty string prompt="" still establishes provenance and clears stale keys
    empty_prompt_md = build_denoise_metadata(
        existing,
        {},
        positive_conditioning=SimpleNamespace(prompt=""),
        negative_conditioning=None,
    ).root
    assert empty_prompt_md["positive_prompt"] == ""
    for cleared_key in (
        "qwen3_vl_encoder",
        "qwen3_encoder",
        "clip_skip",
        "positive_style_prompt",
        "regions",
        "negative_prompt",
    ):
        assert cleared_key not in empty_prompt_md, f"Expected stale key {cleared_key} to be cleared"


def test_serialize_lora_metadata_handles_none_and_zero_weight(caplog) -> None:
    """serialize_lora_metadata warns and skips malformed entries (including explicit weight=None,
    non-numeric/non-finite/bool weights, non-string targets, invalid low_noise_weight, missing model,
    and primitives) while keeping all valid neighbor entries and explicit 0.0 weights."""
    import logging

    lora_id = _make_model_id(key="weight-test-lora", name="Weight LoRA", model_type=ModelType.LoRA)
    neighbor_id = _make_model_id(key="neighbor-lora", name="Neighbor LoRA", model_type=ModelType.LoRA)
    lora_dict = lora_id.model_dump(exclude_none=True)
    neighbor_dict = neighbor_id.model_dump(exclude_none=True)

    none_dict = {"model": lora_dict, "weight": None, "target": "unet"}
    none_untargeted = {"model": lora_dict, "weight": None}
    zero_dict = {"model": lora_dict, "weight": 0.0, "target": "unet"}
    default_weight_dict = {"model": neighbor_dict, "target": "unet"}

    malformed_entries = [
        "not-a-dict",
        123,
        True,
        None,
        ["bad"],
        {"weight": 0.5, "target": "unet"},  # missing model
        none_dict,
        none_untargeted,
        {"model": lora_dict, "weight": "bad", "target": "unet"},
        {"model": lora_dict, "weight": True, "target": "unet"},
        {"model": lora_dict, "weight": float("nan"), "target": "unet"},
        {"model": lora_dict, "weight": float("inf"), "target": "unet"},
        {"model": lora_dict, "weight": 0.5, "target": ["bad"]},
        {"model": lora_dict, "weight": 0.5, "target": "both", "low_noise_weight": ["bad"]},
        {"model": lora_dict, "weight": 0.5, "target": "both", "low_noise_weight": True},
        {"model": lora_dict, "weight": 0.5, "target": "both", "low_noise_weight": float("nan")},
        SimpleNamespace(model=lora_id, weight=None, target="unet"),
    ]

    with caplog.at_level(logging.WARNING, logger="invokeai.app.invocations.metadata"):
        res = serialize_lora_metadata([*malformed_entries, zero_dict, default_weight_dict], target="transformer")

    assert res == [zero_dict, default_weight_dict]
    assert len(caplog.records) == len(malformed_entries)
    assert none_dict["weight"] is None
    assert "target" not in none_untargeted

    # Unhashable dict key inside model must not crash deduplication.
    unhashable_key_entry = {"model": {"key": ["bad"]}, "weight": 0.5, "target": "unet"}
    assert serialize_lora_metadata([unhashable_key_entry]) == [unhashable_key_entry]


def test_global_vs_regional_independence_and_polarity_region_merging() -> None:
    """Global and regional provenance are independent, and regions merge by polarity without
    mutating existing.root or wiping surviving opposite-polarity regions."""
    m1 = TensorField(tensor_name="m1")
    m2 = TensorField(tensor_name="m2")
    old_t5 = _make_model_id(key="old-t5", name="Old T5", model_type=ModelType.T5Encoder)

    tensor_only = SimpleNamespace(prompt=None, mask=None)
    pos_global = SimpleNamespace(prompt="forest", mask=None)
    pos_masked_cat = SimpleNamespace(prompt="cat", mask=m1)
    neg_global = SimpleNamespace(prompt="ugly", mask=None)
    neg_masked_sky = SimpleNamespace(prompt="sky", mask=m2)
    neg_masked_fog = SimpleNamespace(prompt="fog", mask=m2)

    # Case 1 (JPPhoto): neg = [tensor_only_global, masked("sky")] in both orders preserves
    # wired global negative_prompt and negative_style_prompt.
    existing_neg_global = MetadataField.model_validate(
        {
            "positive_prompt": "old pos",
            "negative_prompt": "blurry",
            "negative_style_prompt": "sharp",
            "regions": [{"positive_prompt": "old pos region"}, {"negative_prompt": "old neg region"}],
        }
    )
    orig_regions_snapshot = list(existing_neg_global.root["regions"])
    for neg_order in ([tensor_only, neg_masked_sky], [neg_masked_sky, tensor_only]):
        md = build_denoise_metadata(
            existing_neg_global,
            {},
            positive_conditioning=pos_global,
            negative_conditioning=neg_order,
        ).root
        assert md["positive_prompt"] == "forest"
        assert md["negative_prompt"] == "blurry"
        assert md["negative_style_prompt"] == "sharp"
        assert md["regions"] == [{"negative_prompt": "sky"}]
    assert existing_neg_global.root["regions"] == orig_regions_snapshot

    # Case 2 (JPPhoto): adding positive region "cat" while negative is tensor-only preserves "fog"
    # (regional-only and mixed global+regional in both collection orders).
    existing_neg_region = MetadataField.model_validate(
        {
            "positive_prompt": "old pos",
            "positive_style_prompt": "old style",
            "clip_skip": 2,
            "t5_encoder": old_t5.model_dump(),
            "krea2_seed_variance_seed": 77,
            "z_image_seed_variance_seed": 88,
            "regions": [{"negative_prompt": "fog"}],
        }
    )
    # Regional-only positive preserves global positive keys AND surviving negative region.
    md_reg_only_pos = build_denoise_metadata(
        existing_neg_region,
        {},
        positive_conditioning=[pos_masked_cat],
        negative_conditioning=[tensor_only],
    ).root
    assert md_reg_only_pos["regions"] == [{"positive_prompt": "cat"}, {"negative_prompt": "fog"}]
    assert md_reg_only_pos["positive_style_prompt"] == "old style"
    assert md_reg_only_pos["clip_skip"] == 2
    assert md_reg_only_pos["t5_encoder"] == old_t5.model_dump()
    assert md_reg_only_pos["krea2_seed_variance_seed"] == 77
    assert md_reg_only_pos["z_image_seed_variance_seed"] == 88

    # Mixed global+regional positive in both orders replaces global pos keys and keeps negative region.
    for pos_order in ([pos_global, pos_masked_cat], [pos_masked_cat, pos_global]):
        md = build_denoise_metadata(
            existing_neg_region,
            {},
            positive_conditioning=pos_order,
            negative_conditioning=[tensor_only],
        ).root
        assert md["positive_prompt"] == "forest"
        assert md["regions"] == [{"positive_prompt": "cat"}, {"negative_prompt": "fog"}]
        assert "positive_style_prompt" not in md
        assert "clip_skip" not in md
        assert "t5_encoder" not in md
        assert "krea2_seed_variance_seed" not in md
        assert "z_image_seed_variance_seed" not in md

    # Global positive replacement with NO incoming positive regions and tensor-only negative must
    # still preserve surviving negative region (post-merge positive_prompt guard).
    md_plain_pos_keeps_neg = build_denoise_metadata(
        existing_neg_region,
        {},
        positive_conditioning=[pos_global],
        negative_conditioning=[tensor_only],
    ).root
    assert md_plain_pos_keeps_neg["positive_prompt"] == "forest"
    assert md_plain_pos_keeps_neg["regions"] == [{"negative_prompt": "fog"}]

    # Reversed polarity: adding negative region "fog" while positive is tensor-only preserves "cat".
    existing_pos_region = MetadataField.model_validate(
        {
            "positive_prompt": "old pos",
            "negative_prompt": "old neg",
            "negative_style_prompt": "old neg style",
            "regions": [{"positive_prompt": "cat"}],
        }
    )
    md_reg_only_neg = build_denoise_metadata(
        existing_pos_region,
        {},
        positive_conditioning=[tensor_only],
        negative_conditioning=[neg_masked_fog],
    ).root
    assert md_reg_only_neg["regions"] == [{"positive_prompt": "cat"}, {"negative_prompt": "fog"}]
    assert md_reg_only_neg["negative_style_prompt"] == "old neg style"

    for neg_order in ([neg_global, neg_masked_fog], [neg_masked_fog, neg_global]):
        md = build_denoise_metadata(
            existing_pos_region,
            {},
            positive_conditioning=[tensor_only],
            negative_conditioning=neg_order,
        ).root
        assert md["negative_prompt"] == "ugly"
        assert md["regions"] == [{"positive_prompt": "cat"}, {"negative_prompt": "fog"}]
        assert "negative_style_prompt" not in md

    # Combined region dicts slice out only the replaced polarity without mutating existing.root.
    existing_combined = MetadataField.model_validate({"regions": [{"positive_prompt": "a", "negative_prompt": "b"}]})
    combined_snapshot = [dict(r) for r in existing_combined.root["regions"]]
    md_untouched = build_denoise_metadata(
        existing_combined,
        {},
        positive_conditioning=[tensor_only],
        negative_conditioning=[tensor_only],
    ).root
    assert md_untouched["regions"] == [{"positive_prompt": "a", "negative_prompt": "b"}]

    md_pos_replaces = build_denoise_metadata(
        existing_combined,
        {},
        positive_conditioning=[pos_masked_cat],
        negative_conditioning=[tensor_only],
    ).root
    assert md_pos_replaces["regions"] == [{"positive_prompt": "cat"}, {"negative_prompt": "b"}]
    assert existing_combined.root["regions"] == combined_snapshot

    md_neg_replaces = build_denoise_metadata(
        existing_combined,
        {},
        positive_conditioning=[tensor_only],
        negative_conditioning=[neg_masked_fog],
    ).root
    assert md_neg_replaces["regions"] == [{"positive_prompt": "a"}, {"negative_prompt": "fog"}]
    assert existing_combined.root["regions"] == combined_snapshot

    # Canvas-format combined region dicts preserve the surviving polarity slice and extra keys.
    existing_canvas = MetadataField.model_validate(
        {"regions": [{"id": "r1", "positivePrompt": "canvas a", "negativePrompt": "canvas b"}]}
    )
    canvas_snapshot = [dict(r) for r in existing_canvas.root["regions"]]
    md_canvas_pos = build_denoise_metadata(
        existing_canvas,
        {},
        positive_conditioning=[pos_masked_cat],
        negative_conditioning=[tensor_only],
    ).root
    assert md_canvas_pos["regions"] == [{"positive_prompt": "cat"}, {"id": "r1", "negativePrompt": "canvas b"}]
    md_canvas_neg = build_denoise_metadata(
        existing_canvas,
        {},
        positive_conditioning=[tensor_only],
        negative_conditioning=[neg_masked_fog],
    ).root
    assert md_canvas_neg["regions"] == [{"id": "r1", "positivePrompt": "canvas a"}, {"negative_prompt": "fog"}]
    assert existing_canvas.root["regions"] == canvas_snapshot

    # Tensor-only masked conditioning paired with a global prompt in either order does NOT erase wired regions.
    masked_tensor_only = SimpleNamespace(prompt=None, mask=m1)
    for pos_order in ([pos_global, masked_tensor_only], [masked_tensor_only, pos_global]):
        md_keep_pos_wired = build_denoise_metadata(
            existing_combined,
            {},
            positive_conditioning=pos_order,
            negative_conditioning=[tensor_only],
        ).root
        assert md_keep_pos_wired["positive_prompt"] == "forest"
        assert md_keep_pos_wired["regions"] == [{"positive_prompt": "a", "negative_prompt": "b"}]

    for neg_order in ([neg_global, masked_tensor_only], [masked_tensor_only, neg_global]):
        md_keep_neg_wired = build_denoise_metadata(
            existing_combined,
            {},
            positive_conditioning=[tensor_only],
            negative_conditioning=neg_order,
        ).root
        assert md_keep_neg_wired["negative_prompt"] == "ugly"
        assert md_keep_neg_wired["regions"] == [{"positive_prompt": "a", "negative_prompt": "b"}]

    # Replacing global positive (no mask) while negative has a masked tensor-only item keeps only neg slice.
    md_pos_global_neg_masked = build_denoise_metadata(
        existing_combined,
        {},
        positive_conditioning=[pos_global],
        negative_conditioning=[masked_tensor_only],
    ).root
    assert md_pos_global_neg_masked["regions"] == [{"negative_prompt": "b"}]

    # Masked opaque positive tensor paired with global positive and negative_conditioning=None
    # must NOT erase existing negative regions.
    existing_with_neg_regions = MetadataField.model_validate(
        {"regions": [{"positive_prompt": "old pos", "negative_prompt": "old neg"}, {"negative_prompt": "old neg only"}]}
    )
    md_pos_masked_neg_none = build_denoise_metadata(
        existing_with_neg_regions,
        {},
        positive_conditioning=[pos_global, masked_tensor_only],
        negative_conditioning=None,
    ).root
    assert md_pos_masked_neg_none["regions"] == [
        {"positive_prompt": "old pos", "negative_prompt": "old neg"},
        {"negative_prompt": "old neg only"},
    ]

    # Canvas regions with null or empty-string non-surviving keys must NOT leak ghost slices.
    existing_canvas_ghost = MetadataField.model_validate(
        {
            "regions": [
                {"id": "rg-1", "positivePrompt": "a cat", "negativePrompt": None},
                {"id": "r1", "positivePrompt": "", "negativePrompt": "old neg"},
            ]
        }
    )
    md_ghost_pos_replaces = build_denoise_metadata(
        existing_canvas_ghost,
        {},
        positive_conditioning=[pos_masked_cat],
        negative_conditioning=[tensor_only],
    ).root
    assert md_ghost_pos_replaces["regions"] == [
        {"positive_prompt": "cat"},
        {"id": "r1", "negativePrompt": "old neg"},
    ]
    md_ghost_neg_replaces = build_denoise_metadata(
        existing_canvas_ghost,
        {},
        positive_conditioning=[tensor_only],
        negative_conditioning=[neg_masked_fog],
    ).root
    assert md_ghost_neg_replaces["regions"] == [
        {"id": "rg-1", "positivePrompt": "a cat"},
        {"negative_prompt": "fog"},
    ]


def test_conditioning_lora_branches_keep_split_text_encoders_distinct() -> None:
    """Split SDXL/multi-encoder LoRA targets preserve branch identity across positive and negative
    branches unless both branches cover both text_encoder_1 and text_encoder_2."""
    lora_id = _make_model_id(key="sdxl-branch-lora", name="Branch LoRA", model_type=ModelType.LoRA)
    lora_dict = lora_id.model_dump(exclude_none=True)
    unet_04 = {"model": lora_dict, "weight": 0.4, "target": "unet"}
    te1_04 = {"model": lora_dict, "weight": 0.4, "target": "text_encoder_1"}
    te2_04 = {"model": lora_dict, "weight": 0.4, "target": "text_encoder_2"}
    te_04 = {"model": lora_dict, "weight": 0.4, "target": "text_encoder"}
    te1_04_pos = {**te1_04, "branch": "positive"}
    te2_04_neg = {**te2_04, "branch": "negative"}
    te2_04_pos = {**te2_04, "branch": "positive"}
    te1_04_neg = {**te1_04, "branch": "negative"}
    te_04_pos = {**te_04, "branch": "positive"}

    # Graph A: pos has te1@0.4, neg has te2@0.4 -> distinct branch-tagged entries; swapped order differs.
    pos_a = SimpleNamespace(prompt="p", loras=[te1_04])
    neg_a = SimpleNamespace(prompt="n", loras=[te2_04])
    ext_a = extract_conditioning_metadata(positive_conditioning=pos_a, negative_conditioning=neg_a)
    assert ext_a["loras"] == [te1_04_pos, te2_04_neg]
    md_a = build_denoise_metadata(
        None,
        {"loras": [unet_04]},
        positive_conditioning=pos_a,
        negative_conditioning=neg_a,
    ).root
    assert md_a["loras"] == [unet_04, te1_04_pos, te2_04_neg]

    ext_a_swapped = extract_conditioning_metadata(positive_conditioning=neg_a, negative_conditioning=pos_a)
    assert ext_a_swapped["loras"] == [te2_04_pos, te1_04_neg]
    assert ext_a_swapped["loras"] != ext_a["loras"]

    # Same encoder with different weights across branches gets distinct branch tags.
    te1_08 = {"model": lora_dict, "weight": 0.8, "target": "text_encoder_1"}
    ext_diff_w = extract_conditioning_metadata(
        positive_conditioning=SimpleNamespace(prompt="p", loras=[te1_04]),
        negative_conditioning=SimpleNamespace(prompt="n", loras=[te1_08]),
    )
    assert ext_diff_w["loras"] == [te1_04_pos, {**te1_08, "branch": "negative"}]

    # Graph B: pos has te1+te2@0.4, neg has te1+te2@0.4 -> collapses to text_encoder, then untargeted with unet.
    pos_b = SimpleNamespace(prompt="p", loras=[te1_04, te2_04])
    neg_b = SimpleNamespace(prompt="n", loras=[te1_04, te2_04])
    ext_b = extract_conditioning_metadata(positive_conditioning=pos_b, negative_conditioning=neg_b)
    assert ext_b["loras"] == [te_04]
    md_b = build_denoise_metadata(
        None,
        {"loras": [unet_04]},
        positive_conditioning=pos_b,
        negative_conditioning=neg_b,
    ).root
    assert md_b["loras"] == [{"model": lora_dict, "weight": 0.4}]

    # Non-empty negative branch without LoRAs keeps pos te@0.4 branch-tagged and distinct from unet@0.4.
    neg_empty = SimpleNamespace(prompt=None, loras=[])
    ext_asym = extract_conditioning_metadata(positive_conditioning=pos_b, negative_conditioning=neg_empty)
    assert ext_asym["loras"] == [te_04_pos]
    md_asym = build_denoise_metadata(
        None,
        {"loras": [unet_04]},
        positive_conditioning=pos_b,
        negative_conditioning=neg_empty,
    ).root
    assert md_asym["loras"] == [unet_04, te_04_pos]

    # Asymmetric te vs te1 preserves branch identity; non-encoder entries survive without duplicates.
    other_lora = {
        "model": _make_model_id(key="other-lora", model_type=ModelType.LoRA).model_dump(exclude_none=True),
        "weight": 0.6,
        "target": "unet",
    }
    wan_high = {
        "model": _make_model_id(key="wan-lora", model_type=ModelType.LoRA).model_dump(exclude_none=True),
        "weight": 0.5,
        "target": "high",
    }
    ext_mixed = extract_conditioning_metadata(
        positive_conditioning=SimpleNamespace(prompt="p", loras=[te_04, other_lora, wan_high]),
        negative_conditioning=SimpleNamespace(prompt="n", loras=[te1_04, other_lora, wan_high]),
    )
    assert ext_mixed["loras"] == [te_04_pos, te1_04_neg, other_lora, wan_high]

    # Caller dicts remain unmutated.
    assert te1_04["target"] == "text_encoder_1"
    assert "branch" not in te1_04
    assert te2_04["target"] == "text_encoder_2"
    assert "branch" not in te2_04
    assert te_04["target"] == "text_encoder"
    assert "branch" not in te_04


def test_single_encoder_asymmetric_branches_and_string_weights_stay_distinct(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Single-encoder asymmetric pos/neg branches must not collapse with the denoiser, numeric-string
    weights must normalize to float without mutating callers, and deeply unhashable/circular dicts
    plus empty models/targets/branches must not crash serialize_lora_metadata."""
    lora_id = _make_model_id(key="asym-lora", model_type=ModelType.LoRA)
    lora_dict = lora_id.model_dump(exclude_none=True)

    # Single-encoder asymmetric: pos has text_encoder@0.4, neg has no LoRAs, transformer has 0.4.
    te_04 = {"model": lora_dict, "weight": 0.4, "target": "text_encoder"}
    tf_04 = {"model": lora_dict, "weight": 0.4, "target": "transformer"}
    md_single_asym = build_denoise_metadata(
        None,
        {"loras": [tf_04]},
        positive_conditioning=SimpleNamespace(prompt="p", loras=[te_04]),
        negative_conditioning=SimpleNamespace(prompt="n", loras=[]),
    ).root
    assert md_single_asym["loras"] == [tf_04, {**te_04, "branch": "positive"}]

    # Single-encoder symmetric: both pos and neg have text_encoder@0.4 -> collapses with transformer@0.4.
    md_single_sym = build_denoise_metadata(
        None,
        {"loras": [tf_04]},
        positive_conditioning=SimpleNamespace(prompt="p", loras=[te_04]),
        negative_conditioning=SimpleNamespace(prompt="n", loras=[te_04]),
    ).root
    assert md_single_sym["loras"] == [{"model": lora_dict, "weight": 0.4}]

    # Numeric-string weights normalize to float (no caller mutation) and keep branch-distinct entries.
    str_te1 = {"model": lora_dict, "weight": "0.5", "target": "text_encoder_1"}
    str_te2 = {"model": lora_dict, "weight": "0.5", "target": "text_encoder_2"}
    str_wan = {"model": lora_dict, "weight": "0.5", "target": "both", "low_noise_weight": "0.2"}
    norm_wan = serialize_lora_metadata([str_wan])
    assert norm_wan == [{"model": lora_dict, "weight": 0.5, "target": "both", "low_noise_weight": 0.2}]
    assert str_wan["weight"] == "0.5"
    assert str_wan["low_noise_weight"] == "0.2"
    ext_str = extract_conditioning_metadata(
        positive_conditioning=SimpleNamespace(prompt="p", loras=[str_te1]),
        negative_conditioning=SimpleNamespace(prompt="n", loras=[str_te2]),
    )
    assert ext_str["loras"] == [
        {"model": lora_dict, "weight": 0.5, "target": "text_encoder_1", "branch": "positive"},
        {"model": lora_dict, "weight": 0.5, "target": "text_encoder_2", "branch": "negative"},
    ]

    # Deeply unhashable tuple-of-list key, circular dict, empty model, and empty target/branch do not crash.
    circular: dict[str, object] = {}
    circular["self"] = circular
    bad_entries = [
        {"model": {"key": ([],)}, "weight": 0.5, "target": "unet"},
        {"model": circular, "weight": 0.5, "target": "unet"},
        {"model": {}, "weight": 0.5, "target": "unet"},
        {"model": "", "weight": 0.5, "target": "unet"},
        {"model": lora_dict, "weight": 0.5, "target": ""},
        {"model": lora_dict, "weight": 0.5, "target": "unet", "branch": ""},
        {"model": lora_dict, "weight": 0.5, "target": "unet", "branch": 123},
        {"model": lora_dict, "weight": 10**400, "target": "unet"},
        {"model": lora_dict, "weight": 0.5, "target": {"a": 1}},
        {"model": lora_dict, "weight": 0.5, "target": 123},
        {"model": lora_dict, "weight": 0.5, "target": "both", "low_noise_weight": 10**400},
    ]
    cleaned = serialize_lora_metadata([*bad_entries, te_04])
    assert te_04 in cleaned
    assert not any(e.get("model") in ({}, "") or e.get("target") == "" or e.get("branch") == "" for e in cleaned)

    # Distinct branch values never collapse with each other or with unbranched denoiser entries.
    pos_branch_te1 = {"model": lora_dict, "weight": 0.4, "target": "text_encoder_1", "branch": "positive"}
    neg_branch_te2 = {"model": lora_dict, "weight": 0.4, "target": "text_encoder_2", "branch": "negative"}
    assert serialize_lora_metadata([tf_04, pos_branch_te1, neg_branch_te2]) == [
        tf_04,
        pos_branch_te1,
        neg_branch_te2,
    ]

    # Invalid branch values (dict and object) warn and are skipped without raising ValidationError.
    import logging

    invalid_branch_entries = [
        {"model": lora_dict, "weight": 0.8, "target": "unet", "branch": "unknown"},
        {"model": lora_dict, "weight": 0.8, "target": "unet", "branch": "   "},
        SimpleNamespace(model=lora_id, weight=0.8, target="unet", branch="unknown"),
    ]
    with caplog.at_level(logging.WARNING, logger="invokeai.app.invocations.metadata"):
        caplog.clear()
        assert serialize_lora_metadata([*invalid_branch_entries, te_04]) == [te_04]
    assert len(caplog.records) == len(invalid_branch_entries)


def test_regional_only_lora_does_not_collapse_to_untargeted() -> None:
    """Text-encoder LoRAs applied to only a masked regional conditioning (or missing from a region)
    must emit scope='regional'/'global' and must not collapse with the denoiser LoRA into an
    untargeted entry, regardless of collection order."""
    lora_dict = _make_model_id(key="flux-reg-lora", name="FLUX Reg LoRA", model_type=ModelType.LoRA).model_dump(
        exclude_none=True
    )
    tf_08 = {"model": lora_dict, "weight": 0.8, "target": "transformer"}
    clip_08 = {"model": lora_dict, "weight": 0.8, "target": "text_encoder_1"}
    t5_08 = {"model": lora_dict, "weight": 0.8, "target": "text_encoder_2"}
    te_08 = {"model": lora_dict, "weight": 0.8, "target": "text_encoder"}
    m1 = TensorField(tensor_name="reg-mask-1")

    global_no_lora = SimpleNamespace(prompt="forest", mask=None, loras=None)
    regional_with_lora = SimpleNamespace(prompt="cat", mask=m1, loras=[clip_08, t5_08])

    for pos_order in ([global_no_lora, regional_with_lora], [regional_with_lora, global_no_lora]):
        md = build_denoise_metadata(
            None,
            {"loras": [tf_08]},
            positive_conditioning=pos_order,
            negative_conditioning=None,
        ).root
        assert md["loras"] == [tf_08, {**te_08, "scope": "regional"}]

    # When both global and regional conditionings carry both encoders at the same weight, collapse.
    global_with_lora = SimpleNamespace(prompt="forest", mask=None, loras=[clip_08, t5_08])
    for pos_order in ([global_with_lora, regional_with_lora], [regional_with_lora, global_with_lora]):
        md = build_denoise_metadata(
            None,
            {"loras": [tf_08]},
            positive_conditioning=pos_order,
            negative_conditioning=None,
        ).root
        assert md["loras"] == [{"model": lora_dict, "weight": 0.8}]

    # Global has both encoders while regional has none -> must stay separate with scope='global'.
    regional_no_lora = SimpleNamespace(prompt="cat", mask=m1, loras=None)
    for pos_order in ([global_with_lora, regional_no_lora], [regional_no_lora, global_with_lora]):
        md = build_denoise_metadata(
            None,
            {"loras": [tf_08]},
            positive_conditioning=pos_order,
            negative_conditioning=None,
        ).root
        assert md["loras"] == [tf_08, {**te_08, "scope": "global"}]

    # Split across items in the same polarity (te1 on global, te2 on masked) must NEVER collapse
    # into "text_encoder" or untargeted, and preserves each item's scope.
    split_pos = [
        SimpleNamespace(prompt="forest", mask=None, loras=[clip_08]),
        SimpleNamespace(prompt="cat", mask=m1, loras=[t5_08]),
    ]
    md_cross_item = build_denoise_metadata(
        None,
        {"loras": [tf_08]},
        positive_conditioning=split_pos,
        negative_conditioning=None,
    ).root
    assert md_cross_item["loras"] == [
        tf_08,
        {**clip_08, "scope": "global"},
        {**t5_08, "scope": "regional"},
    ]

    # Counterexample 3B: mirrored pos and neg each splitting te1/te2 across two items stay split (branch=None).
    split_neg = [
        SimpleNamespace(prompt="ng", mask=None, loras=[clip_08]),
        SimpleNamespace(prompt="nreg", mask=m1, loras=[t5_08]),
    ]
    md_cross_item_mirrored = build_denoise_metadata(
        None,
        {"loras": [tf_08]},
        positive_conditioning=split_pos,
        negative_conditioning=split_neg,
    ).root
    assert md_cross_item_mirrored["loras"] == [
        tf_08,
        {**clip_08, "scope": "global"},
        {**t5_08, "scope": "regional"},
    ]

    # Counterexample 3C: split pos with active empty neg stays split with branch="positive" and item scopes.
    md_cross_item_active_neg = build_denoise_metadata(
        None,
        {"loras": [tf_08]},
        positive_conditioning=split_pos,
        negative_conditioning=[SimpleNamespace(prompt="ng", mask=None, loras=[])],
    ).root
    assert md_cross_item_active_neg["loras"] == [
        tf_08,
        {**clip_08, "branch": "positive", "scope": "global"},
        {**t5_08, "branch": "positive", "scope": "regional"},
    ]

    # Caller dicts remain unmutated.
    assert "scope" not in clip_08
    assert "scope" not in t5_08
    assert "scope" not in te_08

    # Uniform regression: when every active item across both branches covers both encoders, collapse to untargeted.
    both_enc = [clip_08, t5_08]
    md_uniform_both_branches = build_denoise_metadata(
        None,
        {"loras": [tf_08]},
        positive_conditioning=[
            SimpleNamespace(prompt="forest", mask=None, loras=both_enc),
            SimpleNamespace(prompt="cat", mask=m1, loras=both_enc),
        ],
        negative_conditioning=[SimpleNamespace(prompt="ng", mask=None, loras=both_enc)],
    ).root
    assert md_uniform_both_branches["loras"] == [{"model": lora_dict, "weight": 0.8}]


def test_merge_denoise_and_conditioning_loras_preserves_first_occurrence_order() -> None:
    """Loading A on all SDXL components then B on unet + te1 emits A before B so UNet and CLIP-L
    both preserve [A, B] adapter order."""
    lora_a = _make_model_id(key="lora-a", name="LoRA A", model_type=ModelType.LoRA).model_dump(exclude_none=True)
    lora_b = _make_model_id(key="lora-b", name="LoRA B", model_type=ModelType.LoRA).model_dump(exclude_none=True)
    a_unet = {"model": lora_a, "weight": 0.5, "target": "unet"}
    a_te1 = {"model": lora_a, "weight": 0.5, "target": "text_encoder_1"}
    a_te2 = {"model": lora_a, "weight": 0.5, "target": "text_encoder_2"}
    b_unet = {"model": lora_b, "weight": 0.7, "target": "unet"}
    b_te1 = {"model": lora_b, "weight": 0.7, "target": "text_encoder_1"}

    md = build_denoise_metadata(
        None,
        {"loras": [a_unet, b_unet]},
        positive_conditioning=SimpleNamespace(prompt="p", style_prompt="", loras=[a_te1, a_te2, b_te1]),
        negative_conditioning=SimpleNamespace(prompt="", style_prompt="", loras=None),
    ).root
    assert md["loras"] == [
        {"model": lora_a, "weight": 0.5},
        b_unet,
        b_te1,
    ]

    # Same ordering guarantee with an active negative branch carrying A (both encoders) without B.
    md_with_neg = build_denoise_metadata(
        None,
        {"loras": [a_unet, b_unet]},
        positive_conditioning=SimpleNamespace(prompt="p", style_prompt="", loras=[a_te1, a_te2, b_te1]),
        negative_conditioning=SimpleNamespace(prompt="bad", style_prompt="", loras=[a_te1, a_te2]),
    ).root
    assert md_with_neg["loras"] == [
        {"model": lora_a, "weight": 0.5},
        b_unet,
        {**b_te1, "branch": "positive"},
    ]

    # Reversed [B, A] order on both UNet and conditioning keeps B before A on both components.
    md_b_before_a = build_denoise_metadata(
        None,
        {"loras": [b_unet, a_unet]},
        positive_conditioning=SimpleNamespace(prompt="p", style_prompt="", loras=[b_te1, a_te1, a_te2]),
        negative_conditioning=SimpleNamespace(prompt="", style_prompt="", loras=None),
    ).root
    assert md_b_before_a["loras"] == [
        b_unet,
        b_te1,
        {"model": lora_a, "weight": 0.5},
    ]

    # Conditioning-only protected B before A with A on UNet keeps [B@te1, A] (UNet=[A], CLIP-L=[B, A]).
    md_b_cond_only = build_denoise_metadata(
        None,
        {"loras": [a_unet]},
        positive_conditioning=SimpleNamespace(prompt="p", style_prompt="", loras=[b_te1, a_te1, a_te2]),
        negative_conditioning=SimpleNamespace(prompt="", style_prompt="", loras=None),
    ).root
    assert md_b_cond_only["loras"] == [
        b_te1,
        {"model": lora_a, "weight": 0.5},
    ]


def test_zeroed_empty_sdxl_negative_collapses_positive_lora() -> None:
    """An SDXL negative prompt with prompt='' and whitespace-only style_prompt zeroed before
    patching, so positive's [te1, te2] collapses with unet to a single untargeted entry.
    A non-empty SDXL negative or a non-SDXL empty prompt (style_prompt=None) stays asymmetric."""
    lora_dict = _make_model_id(key="sdxl-empty-neg-lora", name="SDXL LoRA", model_type=ModelType.LoRA).model_dump(
        exclude_none=True
    )
    unet_07 = {"model": lora_dict, "weight": 0.7, "target": "unet"}
    te1_07 = {"model": lora_dict, "weight": 0.7, "target": "text_encoder_1"}
    te2_07 = {"model": lora_dict, "weight": 0.7, "target": "text_encoder_2"}
    te_07_pos = {"model": lora_dict, "weight": 0.7, "target": "text_encoder", "branch": "positive"}

    pos_sdxl = SimpleNamespace(prompt="cat", style_prompt="", loras=[te1_07, te2_07])

    # Empty SDXL negative -> collapses cleanly to 1 untargeted entry.
    md_empty = build_denoise_metadata(
        None,
        {"loras": [unet_07]},
        positive_conditioning=pos_sdxl,
        negative_conditioning=SimpleNamespace(prompt="", style_prompt="   ", loras=None),
    ).root
    assert md_empty["loras"] == [{"model": lora_dict, "weight": 0.7}]

    # Non-empty SDXL negative -> stays asymmetric with branch="positive".
    md_non_empty = build_denoise_metadata(
        None,
        {"loras": [unet_07]},
        positive_conditioning=pos_sdxl,
        negative_conditioning=SimpleNamespace(prompt="ugly", style_prompt="", loras=None),
    ).root
    assert md_non_empty["loras"] == [unet_07, te_07_pos]

    # Non-SDXL empty negative (style_prompt=None) -> NOT treated as zeroed SDXL, stays asymmetric.
    md_non_sdxl = build_denoise_metadata(
        None,
        {"loras": [unet_07]},
        positive_conditioning=pos_sdxl,
        negative_conditioning=SimpleNamespace(prompt="", style_prompt=None, loras=None),
    ).root
    assert md_non_sdxl["loras"] == [unet_07, te_07_pos]


def test_lora_scope_sdxl_graphs_validation_and_dedup(caplog: pytest.LogCaptureFixture) -> None:
    """LoRAMetadataField.scope distinguishes global-only, regional-only, partial-item, and uniform
    SDXL conditionings, validates invalid scope values with warnings, and prevents cross-scope
    collapse or deduplication."""
    import logging

    lora_id = _make_model_id(key="sdxl-scope-lora", name="SDXL Scope LoRA", model_type=ModelType.LoRA)
    lora_dict = lora_id.model_dump(exclude_none=True)
    unet_04 = {"model": lora_dict, "weight": 0.4, "target": "unet"}
    te1_04 = {"model": lora_dict, "weight": 0.4, "target": "text_encoder_1"}
    te2_04 = {"model": lora_dict, "weight": 0.4, "target": "text_encoder_2"}
    te_04 = {"model": lora_dict, "weight": 0.4, "target": "text_encoder"}
    empty_sdxl_neg = SimpleNamespace(prompt="", style_prompt="   ", loras=None)
    m1 = TensorField(tensor_name="scope-mask-1")
    m2 = TensorField(tensor_name="scope-mask-2")

    # Graph 1 (regional-only): global pos has no LoRAs, masked pos has A(te1@0.4, te2@0.4), empty SDXL neg.
    g1_md = build_denoise_metadata(
        None,
        {"loras": [unet_04]},
        positive_conditioning=[
            SimpleNamespace(prompt="scene", style_prompt="", mask=None, loras=None),
            SimpleNamespace(prompt="subject", style_prompt="", mask=m1, loras=[te1_04, te2_04]),
        ],
        negative_conditioning=empty_sdxl_neg,
    ).root
    assert g1_md["loras"] == [unet_04, {**te_04, "scope": "regional"}]

    # Graph 2 (global-only): global pos has A(te1@0.4, te2@0.4), masked pos has no LoRAs, empty SDXL neg.
    g2_md = build_denoise_metadata(
        None,
        {"loras": [unet_04]},
        positive_conditioning=[
            SimpleNamespace(prompt="scene", style_prompt="", mask=None, loras=[te1_04, te2_04]),
            SimpleNamespace(prompt="subject", style_prompt="", mask=m1, loras=None),
        ],
        negative_conditioning=empty_sdxl_neg,
    ).root
    assert g2_md["loras"] == [unet_04, {**te_04, "scope": "global"}]

    # Uniform (both global and masked pos have A(te1@0.4, te2@0.4), empty SDXL neg) -> scope=None, untargeted.
    u_md = build_denoise_metadata(
        None,
        {"loras": [unet_04]},
        positive_conditioning=[
            SimpleNamespace(prompt="scene", style_prompt="", mask=None, loras=[te1_04, te2_04]),
            SimpleNamespace(prompt="subject", style_prompt="", mask=m1, loras=[te1_04, te2_04]),
        ],
        negative_conditioning=empty_sdxl_neg,
    ).root
    assert u_md["loras"] == [{"model": lora_dict, "weight": 0.4}]

    # Two unmasked global items where only one has A -> scope='global' (never uniform/untargeted).
    two_global_md = build_denoise_metadata(
        None,
        {"loras": [unet_04]},
        positive_conditioning=[
            SimpleNamespace(prompt="a", style_prompt="", mask=None, loras=[te1_04, te2_04]),
            SimpleNamespace(prompt="b", style_prompt="", mask=None, loras=None),
        ],
        negative_conditioning=empty_sdxl_neg,
    ).root
    assert two_global_md["loras"] == [unet_04, {**te_04, "scope": "global"}]

    # Two masked regional items where only one has A -> scope='regional'.
    two_regional_md = build_denoise_metadata(
        None,
        {"loras": [unet_04]},
        positive_conditioning=[
            SimpleNamespace(prompt="a", style_prompt="", mask=m1, loras=[te1_04, te2_04]),
            SimpleNamespace(prompt="b", style_prompt="", mask=m2, loras=None),
        ],
        negative_conditioning=empty_sdxl_neg,
    ).root
    assert two_regional_md["loras"] == [unet_04, {**te_04, "scope": "regional"}]

    # Two unmasked global items splitting te1 and te2 across items stay split with scope='global' even when mirrored.
    split_two_global = [
        SimpleNamespace(prompt="a", style_prompt="", mask=None, loras=[te1_04]),
        SimpleNamespace(prompt="b", style_prompt="", mask=None, loras=[te2_04]),
    ]
    split_two_global_md = build_denoise_metadata(
        None,
        {"loras": [unet_04]},
        positive_conditioning=split_two_global,
        negative_conditioning=split_two_global,
    ).root
    assert split_two_global_md["loras"] == [
        unet_04,
        {**te1_04, "scope": "global"},
        {**te2_04, "scope": "global"},
    ]

    # LoRAMetadataField round-trip with scope.
    scoped_obj = LoRAMetadataField(model=lora_id, weight=0.4, target="text_encoder", scope="regional")
    assert serialize_lora_metadata([scoped_obj]) == [{**te_04, "scope": "regional"}]

    # Distinct scope values never collapse with each other or with unscoped entries.
    global_te1 = {**te1_04, "scope": "global"}
    regional_te2 = {**te2_04, "scope": "regional"}
    global_te = {**te_04, "scope": "global"}
    regional_te = {**te_04, "scope": "regional"}
    assert serialize_lora_metadata([unet_04, global_te1, regional_te2]) == [unet_04, global_te1, regional_te2]
    assert serialize_lora_metadata([global_te, regional_te, te_04]) == [global_te, regional_te, te_04]
    assert serialize_lora_metadata([global_te, dict(global_te)]) == [global_te]

    # Pre-scoped target="text_encoder" mirrored across pos/neg stays a single text_encoder entry.
    prescoped_md = extract_conditioning_metadata(
        positive_conditioning=SimpleNamespace(prompt="p", style_prompt="", mask=m1, loras=[regional_te]),
        negative_conditioning=SimpleNamespace(prompt="n", style_prompt="", mask=m1, loras=[regional_te]),
    )
    assert prescoped_md["loras"] == [regional_te]

    # Invalid scope values (dict and object) warn and are skipped without mutating neighbors.
    invalid_scope_entries = [
        {"model": lora_dict, "weight": 0.4, "target": "text_encoder", "scope": "both"},
        {"model": lora_dict, "weight": 0.4, "target": "text_encoder", "scope": ""},
        {"model": lora_dict, "weight": 0.4, "target": "text_encoder", "scope": 123},
        SimpleNamespace(model=lora_id, weight=0.4, target="text_encoder", scope="invalid"),
    ]
    with caplog.at_level(logging.WARNING, logger="invokeai.app.invocations.metadata"):
        caplog.clear()
        assert serialize_lora_metadata([*invalid_scope_entries, global_te]) == [global_te]
    assert len(caplog.records) == len(invalid_scope_entries)


def test_opaque_mask_alongside_named_mask_preserves_existing_region_text() -> None:
    """When a polarity has both an opaque (tensor-only) mask and a named mask, existing regions
    of that polarity survive alongside incoming named regions in both orders, both polarities,
    and both backend and Canvas dict formats (deduping exact duplicates)."""
    m1 = TensorField(tensor_name="opaque-mask")
    m2 = TensorField(tensor_name="named-mask")
    tensor_only = SimpleNamespace(prompt=None, mask=None)
    opaque_masked = SimpleNamespace(prompt=None, mask=m1)
    pos_global = SimpleNamespace(prompt="forest", mask=None)
    neg_global = SimpleNamespace(prompt="ugly", mask=None)
    pos_sky = SimpleNamespace(prompt="sky", mask=m2)
    neg_sky = SimpleNamespace(prompt="sky", mask=m2)

    # Backend single-polarity: existing "fog" + incoming "sky" with opaque mask (both orders, both polarities).
    existing_pos_fog = MetadataField.model_validate({"regions": [{"positive_prompt": "fog"}]})
    for pos_order in ([pos_global, opaque_masked, pos_sky], [pos_global, pos_sky, opaque_masked]):
        md = build_denoise_metadata(
            existing_pos_fog,
            {},
            positive_conditioning=pos_order,
            negative_conditioning=[tensor_only],
        ).root
        assert md["positive_prompt"] == "forest"
        assert md["regions"] == [{"positive_prompt": "fog"}, {"positive_prompt": "sky"}]

    existing_neg_fog = MetadataField.model_validate({"regions": [{"negative_prompt": "fog"}]})
    for neg_order in ([neg_global, opaque_masked, neg_sky], [neg_global, neg_sky, opaque_masked]):
        md = build_denoise_metadata(
            existing_neg_fog,
            {},
            positive_conditioning=[tensor_only],
            negative_conditioning=neg_order,
        ).root
        assert md["negative_prompt"] == "ugly"
        assert md["regions"] == [{"negative_prompt": "fog"}, {"negative_prompt": "sky"}]

    # Exact duplicate region is deduplicated.
    existing_pos_sky = MetadataField.model_validate({"regions": [{"positive_prompt": "sky"}]})
    md_dedup = build_denoise_metadata(
        existing_pos_sky,
        {},
        positive_conditioning=[pos_global, opaque_masked, pos_sky],
        negative_conditioning=[tensor_only],
    ).root
    assert md_dedup["regions"] == [{"positive_prompt": "sky"}]

    # Combined backend dict: keeping opaque pos + untouched neg keeps combined dict intact + appends "sky".
    existing_combined = MetadataField.model_validate(
        {"regions": [{"positive_prompt": "fog", "negative_prompt": "blur"}]}
    )
    combined_snapshot = [dict(r) for r in existing_combined.root["regions"]]
    md_combined_pos = build_denoise_metadata(
        existing_combined,
        {},
        positive_conditioning=[pos_global, opaque_masked, pos_sky],
        negative_conditioning=[tensor_only],
    ).root
    assert md_combined_pos["regions"] == [
        {"positive_prompt": "fog", "negative_prompt": "blur"},
        {"positive_prompt": "sky"},
    ]

    # Combined backend dict: opaque pos + replaced global neg keeps "fog" only (strips "blur") + appends "sky".
    md_combined_pos_neg_replaced = build_denoise_metadata(
        existing_combined,
        {},
        positive_conditioning=[pos_global, opaque_masked, pos_sky],
        negative_conditioning=[neg_global],
    ).root
    assert md_combined_pos_neg_replaced["regions"] == [
        {"positive_prompt": "fog"},
        {"positive_prompt": "sky"},
    ]

    # Combined backend dict: opaque neg + replaced global pos keeps "blur" only (strips "fog") + appends neg "sky".
    md_combined_neg_pos_replaced = build_denoise_metadata(
        existing_combined,
        {},
        positive_conditioning=[pos_global],
        negative_conditioning=[neg_global, opaque_masked, neg_sky],
    ).root
    assert md_combined_neg_pos_replaced["regions"] == [
        {"negative_prompt": "blur"},
        {"negative_prompt": "sky"},
    ]
    assert existing_combined.root["regions"] == combined_snapshot

    # Canvas-format combined dict in both polarities (preserving extra keys and not mutating existing.root).
    existing_canvas = MetadataField.model_validate(
        {"regions": [{"id": "r1", "positivePrompt": "fog", "negativePrompt": "blur"}]}
    )
    canvas_snapshot = [dict(r) for r in existing_canvas.root["regions"]]
    md_canvas_pos = build_denoise_metadata(
        existing_canvas,
        {},
        positive_conditioning=[pos_global, opaque_masked, pos_sky],
        negative_conditioning=[tensor_only],
    ).root
    assert md_canvas_pos["regions"] == [
        {"id": "r1", "positivePrompt": "fog", "negativePrompt": "blur"},
        {"positive_prompt": "sky"},
    ]
    md_canvas_neg = build_denoise_metadata(
        existing_canvas,
        {},
        positive_conditioning=[tensor_only],
        negative_conditioning=[neg_global, opaque_masked, neg_sky],
    ).root
    assert md_canvas_neg["regions"] == [
        {"id": "r1", "positivePrompt": "fog", "negativePrompt": "blur"},
        {"negative_prompt": "sky"},
    ]
    md_canvas_pos_strip_neg = build_denoise_metadata(
        existing_canvas,
        {},
        positive_conditioning=[pos_global, opaque_masked, pos_sky],
        negative_conditioning=[neg_global],
    ).root
    assert md_canvas_pos_strip_neg["regions"] == [
        {"id": "r1", "positivePrompt": "fog"},
        {"positive_prompt": "sky"},
    ]
    assert existing_canvas.root["regions"] == canvas_snapshot


def test_duplicate_mask_prompt_text_preserves_distinct_regions() -> None:
    """Distinct masks that share identical prompt text are all preserved; incoming regions
    deduplicate only against overlap with kept_existing slices."""
    m1 = TensorField(tensor_name="dup-mask-1")
    m2 = TensorField(tensor_name="dup-mask-2")
    m_opaque = TensorField(tensor_name="dup-opaque-mask")
    tensor_only = SimpleNamespace(prompt=None, mask=None)
    opaque_masked = SimpleNamespace(prompt=None, mask=m_opaque)
    pos_global = SimpleNamespace(prompt="forest", mask=None)
    neg_global = SimpleNamespace(prompt="ugly", mask=None)
    pos_sky_1 = SimpleNamespace(prompt="sky", mask=m1)
    pos_sky_2 = SimpleNamespace(prompt="sky", mask=m2)
    neg_sky_1 = SimpleNamespace(prompt="sky", mask=m1)
    neg_sky_2 = SimpleNamespace(prompt="sky", mask=m2)

    # existing=None, two distinct masks both "sky", both polarities, with and without a global prompt.
    for pos_items in ([pos_sky_1, pos_sky_2], [pos_global, pos_sky_1, pos_sky_2]):
        md = build_denoise_metadata(
            None,
            {},
            positive_conditioning=pos_items,
            negative_conditioning=[tensor_only],
        ).root
        assert md["regions"] == [{"positive_prompt": "sky"}, {"positive_prompt": "sky"}]

    for neg_items in ([neg_sky_1, neg_sky_2], [neg_global, neg_sky_1, neg_sky_2]):
        md = build_denoise_metadata(
            None,
            {},
            positive_conditioning=[tensor_only],
            negative_conditioning=neg_items,
        ).root
        assert md["regions"] == [{"negative_prompt": "sky"}, {"negative_prompt": "sky"}]

    # existing=[pos:sky, neg:blur] (backend and Canvas) + two incoming positive "sky" masks (no opaque mask).
    existing_backend = MetadataField.model_validate(
        {"regions": [{"positive_prompt": "sky"}, {"negative_prompt": "blur"}]}
    )
    md_backend = build_denoise_metadata(
        existing_backend,
        {},
        positive_conditioning=[pos_global, pos_sky_1, pos_sky_2],
        negative_conditioning=[tensor_only],
    ).root
    assert md_backend["regions"] == [
        {"positive_prompt": "sky"},
        {"positive_prompt": "sky"},
        {"negative_prompt": "blur"},
    ]

    existing_canvas = MetadataField.model_validate(
        {"regions": [{"id": "r1", "positivePrompt": "sky", "negativePrompt": "blur"}]}
    )
    md_canvas = build_denoise_metadata(
        existing_canvas,
        {},
        positive_conditioning=[pos_global, pos_sky_1, pos_sky_2],
        negative_conditioning=[tensor_only],
    ).root
    assert md_canvas["regions"] == [
        {"positive_prompt": "sky"},
        {"positive_prompt": "sky"},
        {"id": "r1", "negativePrompt": "blur"},
    ]

    # existing=[pos:sky] + opaque + two incoming "sky" masks -> 1 consumed by overlap, 1 kept.
    existing_one_sky = MetadataField.model_validate({"regions": [{"positive_prompt": "sky"}]})
    md_one_overlap = build_denoise_metadata(
        existing_one_sky,
        {},
        positive_conditioning=[pos_global, opaque_masked, pos_sky_1, pos_sky_2],
        negative_conditioning=[tensor_only],
    ).root
    assert md_one_overlap["regions"] == [{"positive_prompt": "sky"}, {"positive_prompt": "sky"}]

    # existing=[pos:fog, pos:fog] + opaque -> both pre-existing duplicates preserved.
    existing_two_fog = MetadataField.model_validate(
        {"regions": [{"positive_prompt": "fog"}, {"positive_prompt": "fog"}]}
    )
    md_two_fog = build_denoise_metadata(
        existing_two_fog,
        {},
        positive_conditioning=[pos_global, opaque_masked],
        negative_conditioning=[tensor_only],
    ).root
    assert md_two_fog["regions"] == [{"positive_prompt": "fog"}, {"positive_prompt": "fog"}]


def test_merge_denoise_and_conditioning_loras_exhaustive_two_adapter_orders() -> None:
    """Every combination of two adapters (A, B) across (UNet, CLIP1, CLIP2) replays in its exact
    input order on all three components without cycle-induced inversions."""
    from itertools import product

    models = {
        "A": _make_model_id(key="lora-a", name="LoRA A", model_type=ModelType.LoRA).model_dump(exclude_none=True),
        "B": _make_model_id(key="lora-b", name="LoRA B", model_type=ModelType.LoRA).model_dump(exclude_none=True),
    }
    weights = {"A": 0.5, "B": 0.7}
    seqs: tuple[tuple[str, ...], ...] = ((), ("A",), ("B",), ("A", "B"), ("B", "A"))

    def _replay(merged: list[dict[str, object]]) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
        d_out: list[str] = []
        e1_out: list[str] = []
        e2_out: list[str] = []
        for entry in merged:
            key = entry["model"]["key"]  # type: ignore[index]
            name = "A" if key == "lora-a" else "B"
            tgt = entry.get("target")
            if tgt in (None, "unet", "transformer"):
                d_out.append(name)
            if tgt in (None, "text_encoder", "text_encoder_1"):
                e1_out.append(name)
            if tgt in (None, "text_encoder", "text_encoder_2"):
                e2_out.append(name)
        return (tuple(d_out), tuple(e1_out), tuple(e2_out))

    # All 5^3 = 125 combinations (strictly covers all 64 non-empty/ordered subsets and cycles).
    for d_seq, e1_seq, e2_seq in product(seqs, repeat=3):
        denoise = [{"model": models[n], "weight": weights[n], "target": "unet"} for n in d_seq]
        # Build conditioning list matching exact e1_seq / e2_seq (collapsing to text_encoder when equal).
        if e1_seq == e2_seq:
            cond = [{"model": models[n], "weight": weights[n], "target": "text_encoder"} for n in e1_seq]
        else:
            cond = [
                *[{"model": models[n], "weight": weights[n], "target": "text_encoder_1"} for n in e1_seq],
                *[{"model": models[n], "weight": weights[n], "target": "text_encoder_2"} for n in e2_seq],
            ]
        merged = merge_denoise_and_conditioning_loras(denoise, cond)
        assert _replay(merged) == (d_seq, e1_seq, e2_seq), (
            f"Order mismatch for {(d_seq, e1_seq, e2_seq)}: got {_replay(merged)} from {merged}"
        )

    # Explicit JPPhoto Item 4 repro: encoder-only A before shared B (unet + text_encoder).
    a_te = {"model": models["A"], "weight": weights["A"], "target": "text_encoder"}
    b_unet = {"model": models["B"], "weight": weights["B"], "target": "unet"}
    b_te = {"model": models["B"], "weight": weights["B"], "target": "text_encoder"}
    assert merge_denoise_and_conditioning_loras([b_unet], [a_te, b_te]) == [
        a_te,
        {"model": models["B"], "weight": weights["B"]},
    ]

    # Explicit cycle case: UNet=[A, B], CLIP1=[B, A], CLIP2=[B, A] breaks cycle cleanly.
    a_unet = {"model": models["A"], "weight": weights["A"], "target": "unet"}
    cycle_merged = merge_denoise_and_conditioning_loras([a_unet, b_unet], [b_te, a_te])
    assert _replay(cycle_merged) == (("A", "B"), ("B", "A"), ("B", "A"))
    assert cycle_merged == [b_te, {"model": models["A"], "weight": weights["A"]}, b_unet]

    # Contradictory reversed non-TE entries across denoise and cond fall back cleanly without AssertionError.
    a_unet_04 = {"model": models["A"], "weight": 0.4, "target": "unet"}
    b_unet_04 = {"model": models["B"], "weight": 0.4, "target": "unet"}
    a_te_04 = {"model": models["A"], "weight": 0.4, "target": "text_encoder"}
    b_te_04 = {"model": models["B"], "weight": 0.4, "target": "text_encoder"}
    reversed_non_te = merge_denoise_and_conditioning_loras(
        [a_unet_04, b_unet_04],
        [b_unet_04, a_unet_04, b_te_04, a_te_04],
    )
    assert reversed_non_te == [a_unet_04, b_unet_04, b_te_04, a_te_04]


def test_build_denoise_metadata_sdxl_round_trip_preserves_all_two_adapter_orders() -> None:
    """All 5^3 = 125 (UNet, CLIP1, CLIP2) two-adapter sequences round-trip through
    build_denoise_metadata() and MetadataToSDXLLorasInvocation in exact input order,
    including TE2-first (FLUX-style), standalone swapped-encoder, and single-branch split pairs."""
    from itertools import product

    from invokeai.app.invocations.metadata_linked import MetadataToSDXLLorasInvocation
    from invokeai.app.invocations.model import CLIPField, UNetField
    from invokeai.backend.model_manager.taxonomy import BaseModelType

    model_objs = {
        "A": _make_model_id(key="lora-a", name="LoRA A", model_type=ModelType.LoRA),
        "B": _make_model_id(key="lora-b", name="LoRA B", model_type=ModelType.LoRA),
    }
    models = {k: v.model_dump(exclude_none=True) for k, v in model_objs.items()}
    weights = {"A": 0.5, "B": 0.7}
    seqs: tuple[tuple[str, ...], ...] = ((), ("A",), ("B",), ("A", "B"), ("B", "A"))
    base_model = ModelIdentifierField(
        key="sdxl-base", hash="h", name="SDXL", base=BaseModelType.StableDiffusionXL, type=ModelType.Main
    )
    key_to_name = {"lora-a": "A", "lora-b": "B"}

    ctx = MagicMock()
    ctx.logger = MagicMock()
    model_map = {m.key: m for m in model_objs.values()}
    ctx.models.exists = MagicMock(side_effect=lambda k: k in model_map)
    ctx.models.get_config = MagicMock(side_effect=lambda k: model_map[k])

    def _replay_reader(md: MetadataField) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
        out = MetadataToSDXLLorasInvocation(
            metadata=md,
            unet=UNetField(unet=base_model, scheduler=base_model, loras=[]),
            clip=CLIPField(tokenizer=base_model, text_encoder=base_model, skipped_layers=0, loras=[]),
            clip2=CLIPField(tokenizer=base_model, text_encoder=base_model, skipped_layers=0, loras=[]),
        ).invoke(ctx)
        assert out.unet is not None and out.clip is not None and out.clip2 is not None
        return (
            tuple(key_to_name[i.lora.key] for i in out.unet.loras),
            tuple(key_to_name[i.lora.key] for i in out.clip.loras),
            tuple(key_to_name[i.lora.key] for i in out.clip2.loras),
        )

    def _replay_entries(entries: list[dict[str, object]]) -> tuple[tuple[str, ...], tuple[str, ...]]:
        e1_out: list[str] = []
        e2_out: list[str] = []
        for entry in entries:
            name = key_to_name[entry["model"]["key"]]  # type: ignore[index]
            tgt = entry.get("target")
            if tgt in (None, "text_encoder", "text_encoder_1"):
                e1_out.append(name)
            if tgt in (None, "text_encoder", "text_encoder_2"):
                e2_out.append(name)
        return (tuple(e1_out), tuple(e2_out))

    # Full 5^3 = 125 matrix through real SDXL-style [...clip1_loras, ...clip2_loras] -> reader round-trip.
    for d_seq, e1_seq, e2_seq in product(seqs, repeat=3):
        denoise = [{"model": models[n], "weight": weights[n], "target": "unet"} for n in d_seq]
        cond_loras = [
            *[{"model": models[n], "weight": weights[n], "target": "text_encoder_1"} for n in e1_seq],
            *[{"model": models[n], "weight": weights[n], "target": "text_encoder_2"} for n in e2_seq],
        ]
        pos_cond = SimpleNamespace(prompt="scene", style_prompt="", mask=None, loras=cond_loras)
        empty_neg = SimpleNamespace(prompt="", style_prompt="", mask=None, loras=None)
        md = build_denoise_metadata(
            None,
            {"loras": denoise},
            positive_conditioning=pos_cond,
            negative_conditioning=empty_neg,
        )
        got = _replay_reader(md)
        assert got == (d_seq, e1_seq, e2_seq), (
            f"SDXL round-trip mismatch for {(d_seq, e1_seq, e2_seq)}: got {got} from {md.root.get('loras')}"
        )

    # Explicit TE2-first (FLUX-style [...t5_loras, ...clip_loras]): UNet=[B], TE1=[B], TE2=[A, B].
    a_te2 = {"model": models["A"], "weight": weights["A"], "target": "text_encoder_2"}
    b_te1 = {"model": models["B"], "weight": weights["B"], "target": "text_encoder_1"}
    b_te2 = {"model": models["B"], "weight": weights["B"], "target": "text_encoder_2"}
    b_unet = {"model": models["B"], "weight": weights["B"], "target": "unet"}
    te2_first_md = build_denoise_metadata(
        None,
        {"loras": [b_unet]},
        positive_conditioning=SimpleNamespace(prompt="p", style_prompt="", mask=None, loras=[a_te2, b_te2, b_te1]),
        negative_conditioning=SimpleNamespace(prompt="", style_prompt="", mask=None, loras=None),
    )
    assert _replay_reader(te2_first_md) == (("B",), ("B",), ("A", "B"))
    assert te2_first_md.root["loras"] == [a_te2, {"model": models["B"], "weight": weights["B"]}]

    # Standalone extract_conditioning_metadata() with swapped CLIP1=[B, A], CLIP2=[A, B].
    a_te1 = {"model": models["A"], "weight": weights["A"], "target": "text_encoder_1"}
    standalone = extract_conditioning_metadata(
        positive_conditioning=SimpleNamespace(
            prompt="p", style_prompt="", mask=None, loras=[b_te1, a_te1, a_te2, b_te2]
        ),
        negative_conditioning=None,
    )
    assert _replay_entries(standalone["loras"]) == (("B", "A"), ("A", "B"))

    # Single-branch pos=[item1:[A@te1], item2:[A@te2]], neg=None must not falsely collapse A to text_encoder.
    single_branch_split = extract_conditioning_metadata(
        positive_conditioning=[
            SimpleNamespace(prompt="a", style_prompt="", mask=None, loras=[a_te1]),
            SimpleNamespace(prompt="b", style_prompt="", mask=None, loras=[a_te2]),
        ],
        negative_conditioning=None,
    )
    assert all(entry.get("target") != "text_encoder" for entry in single_branch_split["loras"])
    assert _replay_entries(single_branch_split["loras"]) == (("A",), ("A",))


def test_prompt_order_inversion_preserves_branch_and_scope_isolation() -> None:
    """Order inversions between positive/negative prompts or across masked/global items are never
    collapsed into untargeted metadata; readers warn and skip them while restoring UNet LoRAs."""
    from invokeai.app.invocations.metadata_linked import (
        MetadataToLorasInvocation,
        MetadataToSDXLLorasInvocation,
    )
    from invokeai.app.invocations.model import CLIPField, UNetField
    from invokeai.backend.model_manager.taxonomy import BaseModelType

    model_objs = {
        "A": _make_model_id(key="inv-a", name="Inv A", model_type=ModelType.LoRA),
        "B": _make_model_id(key="inv-b", name="Inv B", model_type=ModelType.LoRA),
        "C": _make_model_id(key="inv-c", name="Inv C", model_type=ModelType.LoRA),
    }
    models = {k: v.model_dump(exclude_none=True) for k, v in model_objs.items()}
    w = {"A": 0.5, "B": 0.6, "C": 0.7}
    key_to_name = {"inv-a": "A", "inv-b": "B", "inv-c": "C"}

    def _entry(name: str, target: str) -> dict[str, object]:
        return {"model": models[name], "weight": w[name], "target": target}

    def _dual(names: list[str]) -> list[dict[str, object]]:
        return [*(_entry(n, "text_encoder_1") for n in names), *(_entry(n, "text_encoder_2") for n in names)]

    def _make_ctx() -> MagicMock:
        ctx = MagicMock()
        ctx.logger = MagicMock()
        model_map = {m.key: m for m in model_objs.values()}
        ctx.models.exists = MagicMock(side_effect=lambda k: k in model_map)
        ctx.models.get_config = MagicMock(side_effect=lambda k: model_map[k])
        return ctx

    sd1_base = ModelIdentifierField(
        key="sd1-base", hash="h", name="SD1", base=BaseModelType.StableDiffusion1, type=ModelType.Main
    )
    sdxl_base = ModelIdentifierField(
        key="sdxl-base", hash="h", name="SDXL", base=BaseModelType.StableDiffusionXL, type=ModelType.Main
    )

    # SD1.5: pos=[A, B], neg=[B, A], UNet=[A, B].
    sd1_md = build_denoise_metadata(
        None,
        {"loras": [_entry("A", "unet"), _entry("B", "unet")]},
        positive_conditioning=SimpleNamespace(
            prompt="pos", mask=None, loras=[_entry("A", "text_encoder"), _entry("B", "text_encoder")]
        ),
        negative_conditioning=SimpleNamespace(
            prompt="neg", mask=None, loras=[_entry("B", "text_encoder"), _entry("A", "text_encoder")]
        ),
    )
    assert [(key_to_name[e["model"]["key"]], e.get("target"), e.get("branch")) for e in sd1_md.root["loras"]] == [
        ("A", "unet", None),
        ("B", "unet", None),
        ("A", "text_encoder", "positive"),
        ("B", "text_encoder", "positive"),
        ("B", "text_encoder", "negative"),
        ("A", "text_encoder", "negative"),
    ]
    ctx_sd1 = _make_ctx()
    sd1_out = MetadataToLorasInvocation(
        metadata=sd1_md,
        unet=UNetField(unet=sd1_base, scheduler=sd1_base, loras=[]),
        clip=CLIPField(tokenizer=sd1_base, text_encoder=sd1_base, skipped_layers=0, loras=[]),
    ).invoke(ctx_sd1)
    assert sd1_out.unet is not None and sd1_out.clip is not None
    assert [key_to_name[i.lora.key] for i in sd1_out.unet.loras] == ["A", "B"]
    assert sd1_out.clip.loras == []
    assert len(ctx_sd1.logger.warning.call_args_list) == 4

    # SDXL: pos=[A, B], neg=[B, A], UNet=[A, B].
    sdxl_md = build_denoise_metadata(
        None,
        {"loras": [_entry("A", "unet"), _entry("B", "unet")]},
        positive_conditioning=SimpleNamespace(prompt="pos", style_prompt="", mask=None, loras=_dual(["A", "B"])),
        negative_conditioning=SimpleNamespace(prompt="neg", style_prompt="", mask=None, loras=_dual(["B", "A"])),
    )
    assert [(key_to_name[e["model"]["key"]], e.get("target"), e.get("branch")) for e in sdxl_md.root["loras"]] == [
        ("A", "unet", None),
        ("B", "unet", None),
        ("A", "text_encoder", "positive"),
        ("B", "text_encoder", "positive"),
        ("B", "text_encoder", "negative"),
        ("A", "text_encoder", "negative"),
    ]
    ctx_sdxl = _make_ctx()
    sdxl_out = MetadataToSDXLLorasInvocation(
        metadata=sdxl_md,
        unet=UNetField(unet=sdxl_base, scheduler=sdxl_base, loras=[]),
        clip=CLIPField(tokenizer=sdxl_base, text_encoder=sdxl_base, skipped_layers=0, loras=[]),
        clip2=CLIPField(tokenizer=sdxl_base, text_encoder=sdxl_base, skipped_layers=0, loras=[]),
    ).invoke(ctx_sdxl)
    assert sdxl_out.unet is not None and sdxl_out.clip is not None and sdxl_out.clip2 is not None
    assert [key_to_name[i.lora.key] for i in sdxl_out.unet.loras] == ["A", "B"]
    assert sdxl_out.clip.loras == []
    assert sdxl_out.clip2.loras == []
    assert len(ctx_sdxl.logger.warning.call_args_list) == 4

    # Partial 3-adapter inversion: pos=[A, B, C], neg=[A, C, B], UNet=[A, B, C] -> A untargeted, B/C branched.
    partial_md = build_denoise_metadata(
        None,
        {"loras": [_entry("A", "unet"), _entry("B", "unet"), _entry("C", "unet")]},
        positive_conditioning=SimpleNamespace(prompt="pos", style_prompt="", mask=None, loras=_dual(["A", "B", "C"])),
        negative_conditioning=SimpleNamespace(prompt="neg", style_prompt="", mask=None, loras=_dual(["A", "C", "B"])),
    )
    partial_summary = [
        (key_to_name[e["model"]["key"]], e.get("target"), e.get("branch")) for e in partial_md.root["loras"]
    ]
    assert ("A", None, None) in partial_summary
    assert ("B", "text_encoder", "positive") in partial_summary
    assert ("C", "text_encoder", "positive") in partial_summary
    assert ("C", "text_encoder", "negative") in partial_summary
    assert ("B", "text_encoder", "negative") in partial_summary
    assert ("B", None, None) not in partial_summary
    assert ("C", None, None) not in partial_summary

    # Regional/masked stack reversals:
    m1 = TensorField(tensor_name="inv-mask-1")
    m2 = TensorField(tensor_name="inv-mask-2")
    pos_global_ab = SimpleNamespace(prompt="g", style_prompt="", mask=None, loras=_dual(["A", "B"]))
    pos_masked_ba = SimpleNamespace(prompt="m", style_prompt="", mask=m1, loras=_dual(["B", "A"]))
    neg_global_ab = SimpleNamespace(prompt="ng", style_prompt="", mask=None, loras=_dual(["A", "B"]))
    neg_global_ba = SimpleNamespace(prompt="ng", style_prompt="", mask=None, loras=_dual(["B", "A"]))
    pos_m1_ab = SimpleNamespace(prompt="m1", style_prompt="", mask=m1, loras=_dual(["A", "B"]))
    pos_m2_ba = SimpleNamespace(prompt="m2", style_prompt="", mask=m2, loras=_dual(["B", "A"]))

    for label, pos_cond, neg_cond in (
        ("two-branch-matching-global", [pos_global_ab, pos_masked_ba], neg_global_ab),
        ("single-branch-global-vs-masked", [pos_global_ab, pos_masked_ba], None),
        ("two-branch-inverted-global", [pos_global_ab, pos_masked_ba], neg_global_ba),
        ("same-scope-mask-reversal", [pos_m1_ab, pos_m2_ba], None),
    ):
        md = build_denoise_metadata(
            None,
            {"loras": [_entry("A", "unet"), _entry("B", "unet")]},
            positive_conditioning=pos_cond,
            negative_conditioning=neg_cond,
        )
        ctx = _make_ctx()
        out = MetadataToSDXLLorasInvocation(
            metadata=md,
            unet=UNetField(unet=sdxl_base, scheduler=sdxl_base, loras=[]),
            clip=CLIPField(tokenizer=sdxl_base, text_encoder=sdxl_base, skipped_layers=0, loras=[]),
            clip2=CLIPField(tokenizer=sdxl_base, text_encoder=sdxl_base, skipped_layers=0, loras=[]),
        ).invoke(ctx)
        assert out.unet is not None and out.clip is not None and out.clip2 is not None
        assert [key_to_name[i.lora.key] for i in out.unet.loras] == ["A", "B"], label
        assert out.clip.loras == [] and out.clip2.loras == [], label
        assert ctx.logger.warning.call_count >= 1, label

    # Zeroed-empty SDXL neg is still excluded, so pos=[A, B] collapses untargeted with UNet=[A, B].
    empty_sdxl_neg = SimpleNamespace(prompt="", style_prompt="  ", loras=None)
    collapsed_md = build_denoise_metadata(
        None,
        {"loras": [_entry("A", "unet"), _entry("B", "unet")]},
        positive_conditioning=pos_global_ab,
        negative_conditioning=empty_sdxl_neg,
    )
    assert collapsed_md.root["loras"] == [
        {"model": models["A"], "weight": w["A"]},
        {"model": models["B"], "weight": w["B"]},
    ]


def test_shared_lora_preserves_second_prompt_lane_order() -> None:
    """Shared (deduplicated) LoRAs must preserve every prompt/item's exact lane order across
    branches, scopes, and 3-adapter permutations without inventing false cross-branch edges."""
    from itertools import permutations

    models = {
        "A": _make_model_id(key="r10-a", name="R10 A", model_type=ModelType.LoRA).model_dump(exclude_none=True),
        "B": _make_model_id(key="r10-b", name="R10 B", model_type=ModelType.LoRA).model_dump(exclude_none=True),
        "C": _make_model_id(key="r10-c", name="R10 C", model_type=ModelType.LoRA).model_dump(exclude_none=True),
    }
    w = {"A": 0.5, "B": 0.6, "C": 0.7}
    key_to_name = {"r10-a": "A", "r10-b": "B", "r10-c": "C"}

    def _entry(name: str, target: str) -> dict[str, object]:
        return {"model": models[name], "weight": w[name], "target": target}

    def _dual(names: list[str] | tuple[str, ...]) -> list[dict[str, object]]:
        return [*(_entry(n, "text_encoder_1") for n in names), *(_entry(n, "text_encoder_2") for n in names)]

    def _single(names: list[str] | tuple[str, ...]) -> list[dict[str, object]]:
        return [_entry(n, "text_encoder") for n in names]

    def _reconstruct_unet(merged: list[dict[str, object]]) -> tuple[str, ...]:
        return tuple(
            key_to_name[e["model"]["key"]]  # type: ignore[index]
            for e in merged
            if e.get("target") in (None, "unet", "transformer")
        )

    def _reconstruct_lane(
        merged: list[dict[str, object]],
        *,
        encoder: str = "te1",
        branch: str = "positive",
        scope: str = "global",
    ) -> tuple[str, ...]:
        te_targets = (None, "text_encoder", "text_encoder_1" if encoder == "te1" else "text_encoder_2")
        return tuple(
            key_to_name[e["model"]["key"]]  # type: ignore[index]
            for e in merged
            if e.get("target") in te_targets
            and (e.get("branch") is None or e.get("branch") == branch)
            and (e.get("scope") is None or e.get("scope") == scope)
        )

    # 1. SD1.5 and SDXL: UNet=[A, B], pos=[B], neg=[A, B] vs neg=[B, A].
    for mode, enc_fn in (("sd15", _single), ("sdxl", _dual)):
        md_ab = build_denoise_metadata(
            None,
            {"loras": [_entry("A", "unet"), _entry("B", "unet")]},
            positive_conditioning=SimpleNamespace(prompt="p", style_prompt="", mask=None, loras=enc_fn(["B"])),
            negative_conditioning=SimpleNamespace(prompt="n", style_prompt="", mask=None, loras=enc_fn(["A", "B"])),
        ).root["loras"]
        md_ba = build_denoise_metadata(
            None,
            {"loras": [_entry("A", "unet"), _entry("B", "unet")]},
            positive_conditioning=SimpleNamespace(prompt="p", style_prompt="", mask=None, loras=enc_fn(["B"])),
            negative_conditioning=SimpleNamespace(prompt="n", style_prompt="", mask=None, loras=enc_fn(["B", "A"])),
        ).root["loras"]
        assert md_ab != md_ba, mode
        assert _reconstruct_unet(md_ab) == ("A", "B"), mode
        assert _reconstruct_unet(md_ba) == ("A", "B"), mode
        for enc in ("te1", "te2"):
            assert _reconstruct_lane(md_ab, encoder=enc, branch="positive") == ("B",), (mode, enc)
            assert _reconstruct_lane(md_ab, encoder=enc, branch="negative") == ("A", "B"), (mode, enc)
            assert _reconstruct_lane(md_ba, encoder=enc, branch="positive") == ("B",), (mode, enc)
            assert _reconstruct_lane(md_ba, encoder=enc, branch="negative") == ("B", "A"), (mode, enc)

    # 2. All 36 pairs of 3-adapter permutations with UNet=p and UNet=n (72 cases).
    perms = list(permutations(("A", "B", "C")))
    for p in perms:
        for n in perms:
            for unet_seq in (p, n):
                merged = build_denoise_metadata(
                    None,
                    {"loras": [_entry(x, "unet") for x in unet_seq]},
                    positive_conditioning=SimpleNamespace(prompt="p", style_prompt="", mask=None, loras=_dual(p)),
                    negative_conditioning=SimpleNamespace(prompt="n", style_prompt="", mask=None, loras=_dual(n)),
                ).root["loras"]
                assert _reconstruct_unet(merged) == unet_seq, (p, n, unet_seq, merged)
                for enc in ("te1", "te2"):
                    assert _reconstruct_lane(merged, encoder=enc, branch="positive") == p, (p, n, unet_seq, enc)
                    assert _reconstruct_lane(merged, encoder=enc, branch="negative") == n, (p, n, unet_seq, enc)

    # 3. Regional equivalents.
    m1 = TensorField(tensor_name="r10-mask-1")
    reg_ab = build_denoise_metadata(
        None,
        {"loras": [_entry("A", "unet"), _entry("B", "unet")]},
        positive_conditioning=[
            SimpleNamespace(prompt="g", style_prompt="", mask=None, loras=_dual(["B"])),
            SimpleNamespace(prompt="m", style_prompt="", mask=m1, loras=_dual(["A", "B"])),
        ],
        negative_conditioning=None,
    ).root["loras"]
    reg_ba = build_denoise_metadata(
        None,
        {"loras": [_entry("A", "unet"), _entry("B", "unet")]},
        positive_conditioning=[
            SimpleNamespace(prompt="g", style_prompt="", mask=None, loras=_dual(["B"])),
            SimpleNamespace(prompt="m", style_prompt="", mask=m1, loras=_dual(["B", "A"])),
        ],
        negative_conditioning=None,
    ).root["loras"]
    assert reg_ab != reg_ba
    assert _reconstruct_unet(reg_ab) == ("A", "B")
    assert _reconstruct_unet(reg_ba) == ("A", "B")
    for enc in ("te1", "te2"):
        assert _reconstruct_lane(reg_ab, encoder=enc, scope="global") == ("B",)
        assert _reconstruct_lane(reg_ab, encoder=enc, scope="regional") == ("A", "B")
        assert _reconstruct_lane(reg_ba, encoder=enc, scope="global") == ("B",)
        assert _reconstruct_lane(reg_ba, encoder=enc, scope="regional") == ("B", "A")

    reg_abc = build_denoise_metadata(
        None,
        {"loras": [_entry("A", "unet"), _entry("B", "unet"), _entry("C", "unet")]},
        positive_conditioning=[
            SimpleNamespace(prompt="g", style_prompt="", mask=None, loras=_dual(["A", "B", "C"])),
            SimpleNamespace(prompt="m", style_prompt="", mask=m1, loras=_dual(["B", "A", "C"])),
        ],
        negative_conditioning=None,
    ).root["loras"]
    assert _reconstruct_unet(reg_abc) == ("A", "B", "C")
    for enc in ("te1", "te2"):
        assert _reconstruct_lane(reg_abc, encoder=enc, scope="global") == ("A", "B", "C")
        assert _reconstruct_lane(reg_abc, encoder=enc, scope="regional") == ("B", "A", "C")

    # Mixed global/regional + two-branch: pos=[global:[B], masked:[A, B]], neg=[global:[A, B]].
    mixed_md = build_denoise_metadata(
        None,
        {"loras": [_entry("A", "unet"), _entry("B", "unet")]},
        positive_conditioning=[
            SimpleNamespace(prompt="g", style_prompt="", mask=None, loras=_dual(["B"])),
            SimpleNamespace(prompt="m", style_prompt="", mask=m1, loras=_dual(["A", "B"])),
        ],
        negative_conditioning=SimpleNamespace(prompt="ng", style_prompt="", mask=None, loras=_dual(["A", "B"])),
    ).root["loras"]
    assert _reconstruct_unet(mixed_md) == ("A", "B")
    for enc in ("te1", "te2"):
        assert _reconstruct_lane(mixed_md, encoder=enc, branch="positive", scope="global") == ("B",)
        assert _reconstruct_lane(mixed_md, encoder=enc, branch="positive", scope="regional") == ("A", "B")
        assert _reconstruct_lane(mixed_md, encoder=enc, branch="negative", scope="global") == ("A", "B")

    # 4. pos=[A, B], neg=[C, A] with UNet=[A, B, C] (shared A first in pos, last in neg): no cycle.
    cross_md = build_denoise_metadata(
        None,
        {"loras": [_entry("A", "unet"), _entry("B", "unet"), _entry("C", "unet")]},
        positive_conditioning=SimpleNamespace(prompt="p", style_prompt="", mask=None, loras=_dual(["A", "B"])),
        negative_conditioning=SimpleNamespace(prompt="n", style_prompt="", mask=None, loras=_dual(["C", "A"])),
    ).root["loras"]
    assert _reconstruct_unet(cross_md) == ("A", "B", "C")
    for enc in ("te1", "te2"):
        assert _reconstruct_lane(cross_md, encoder=enc, branch="positive") == ("A", "B")
        assert _reconstruct_lane(cross_md, encoder=enc, branch="negative") == ("C", "A")


def test_round10_review_edge_cases_cross_scope_same_scope_target_distinct_and_pretagged() -> None:
    """Covers all Round 10 review and fuzz edge cases: cross-scope/cross-polarity inversions,
    Probe 3 #1847, same-scope reversals without poisoning unrelated adapters, target-distinct
    same-base entries (R1 & R3 Case 3d), pre-existing scope/branch tags (Cases 2a & 2b), and
    direct _merge_conditioning_branch_loras() mixed-scope fallback (Cases 1a & 1b)."""
    from invokeai.app.invocations.metadata import _merge_conditioning_branch_loras

    models = {
        k: _make_model_id(key=f"r10e-{k.lower()}", name=f"R10E {k}", model_type=ModelType.LoRA).model_dump(
            exclude_none=True
        )
        for k in ("A", "B", "C", "D", "E", "X")
    }
    w = {"A": 0.5, "B": 0.6, "C": 0.7, "D": 0.4, "E": 0.8, "X": 0.3}
    key_to_name = {f"r10e-{k.lower()}": k for k in models}

    def _entry(
        name: str,
        target: str,
        *,
        branch: str | None = None,
        scope: str | None = None,
    ) -> dict[str, object]:
        d: dict[str, object] = {"model": models[name], "weight": w[name], "target": target}
        if branch is not None:
            d["branch"] = branch
        if scope is not None:
            d["scope"] = scope
        return d

    def _dual(names: list[str], *, scope: str | None = None) -> list[dict[str, object]]:
        return [
            *(_entry(n, "text_encoder_1", scope=scope) for n in names),
            *(_entry(n, "text_encoder_2", scope=scope) for n in names),
        ]

    def _reconstruct_unet(merged: list[dict[str, object]]) -> tuple[str, ...]:
        return tuple(
            key_to_name[e["model"]["key"]]  # type: ignore[index]
            for e in merged
            if e.get("target") in (None, "unet", "transformer")
        )

    def _reconstruct_lane(
        merged: list[dict[str, object]],
        *,
        encoder: str = "te1",
        branch: str = "positive",
        scope: str = "global",
    ) -> tuple[str, ...]:
        te_targets = (None, "text_encoder", "text_encoder_1" if encoder == "te1" else "text_encoder_2")
        return tuple(
            key_to_name[e["model"]["key"]]  # type: ignore[index]
            for e in merged
            if e.get("target") in te_targets
            and (e.get("branch") is None or e.get("branch") == branch)
            and (e.get("scope") is None or e.get("scope") == scope)
        )

    m1 = TensorField(tensor_name="r10e-mask-1")
    m2 = TensorField(tensor_name="r10e-mask-2")

    # 1a. Cross-scope inversion: pos=[g:[A, B], m:[B]], neg=[g:[B, A]], UNet=[A, B].
    cs_md = build_denoise_metadata(
        None,
        {"loras": [_entry("A", "unet"), _entry("B", "unet")]},
        positive_conditioning=[
            SimpleNamespace(prompt="g", style_prompt="", mask=None, loras=_dual(["A", "B"])),
            SimpleNamespace(prompt="m", style_prompt="", mask=m1, loras=_dual(["B"])),
        ],
        negative_conditioning=SimpleNamespace(prompt="ng", style_prompt="", mask=None, loras=_dual(["B", "A"])),
    ).root["loras"]
    assert _reconstruct_unet(cs_md) == ("A", "B")
    for enc in ("te1", "te2"):
        assert _reconstruct_lane(cs_md, encoder=enc, branch="positive", scope="global") == ("A", "B")
        assert _reconstruct_lane(cs_md, encoder=enc, branch="positive", scope="regional") == ("B",)
        assert _reconstruct_lane(cs_md, encoder=enc, branch="negative", scope="global") == ("B", "A")

    # 1b. Cross-scope + cross-polarity: pos=[g1:[A, C], g2:[B, C]], neg=[C, A, B], UNet=[C, B, A].
    cs2_md = build_denoise_metadata(
        None,
        {"loras": [_entry("C", "unet"), _entry("B", "unet"), _entry("A", "unet")]},
        positive_conditioning=[
            SimpleNamespace(prompt="g1", style_prompt="", mask=None, loras=_dual(["A", "C"])),
            SimpleNamespace(prompt="g2", style_prompt="", mask=None, loras=_dual(["B", "C"])),
        ],
        negative_conditioning=SimpleNamespace(prompt="n", style_prompt="", mask=None, loras=_dual(["C", "A", "B"])),
    ).root["loras"]
    assert _reconstruct_unet(cs2_md) == ("C", "B", "A")
    for enc in ("te1", "te2"):
        assert _reconstruct_lane(cs2_md, encoder=enc, branch="negative", scope="global") == ("C", "A", "B")

    # 2. Probe 3 #1847: pg2=[A, C, B], pr2=[C, A, B], ng2=[B, A], nr2=[B, A, C].
    p3_md = build_denoise_metadata(
        None,
        {"loras": [_entry("A", "unet"), _entry("B", "unet"), _entry("C", "unet")]},
        positive_conditioning=[
            SimpleNamespace(prompt="pg", style_prompt="", mask=None, loras=_dual(["A", "C", "B"])),
            SimpleNamespace(prompt="pr", style_prompt="", mask=m1, loras=_dual(["C", "A", "B"])),
        ],
        negative_conditioning=[
            SimpleNamespace(prompt="ng", style_prompt="", mask=None, loras=_dual(["B", "A"])),
            SimpleNamespace(prompt="nr", style_prompt="", mask=m1, loras=_dual(["B", "A", "C"])),
        ],
    ).root["loras"]
    assert _reconstruct_unet(p3_md) == ("A", "B", "C")
    for enc in ("te1", "te2"):
        assert _reconstruct_lane(p3_md, encoder=enc, branch="positive", scope="global") == ("A", "C", "B")
        assert _reconstruct_lane(p3_md, encoder=enc, branch="positive", scope="regional") == ("C", "A", "B")
        assert _reconstruct_lane(p3_md, encoder=enc, branch="negative", scope="global") == ("B", "A")
        assert _reconstruct_lane(p3_md, encoder=enc, branch="negative", scope="regional") == ("B", "A", "C")

    # 3. Same-scope reversal must not poison unrelated adapters with a hard cycle.
    ss_c_md = build_denoise_metadata(
        None,
        {"loras": [_entry("A", "unet"), _entry("B", "unet"), _entry("C", "unet")]},
        positive_conditioning=[
            SimpleNamespace(prompt="m1", style_prompt="", mask=m1, loras=_dual(["A", "B", "C"])),
            SimpleNamespace(prompt="m2", style_prompt="", mask=m2, loras=_dual(["B", "A", "C"])),
        ],
        negative_conditioning=None,
    ).root["loras"]
    assert _reconstruct_unet(ss_c_md) == ("A", "B", "C")
    assert {"model": models["C"], "weight": w["C"]} in ss_c_md

    ss_de_md = build_denoise_metadata(
        None,
        {"loras": [_entry("D", "unet"), _entry("E", "unet")]},
        positive_conditioning=[
            SimpleNamespace(prompt="m1", style_prompt="", mask=m1, loras=_dual(["A", "B"])),
            SimpleNamespace(prompt="m2", style_prompt="", mask=m2, loras=_dual(["B", "A"])),
        ],
        negative_conditioning=SimpleNamespace(prompt="n", style_prompt="", mask=None, loras=_dual(["D", "E"])),
    ).root["loras"]
    assert _reconstruct_unet(ss_de_md) == ("D", "E")
    assert any(
        e["model"]["key"] == "r10e-d" and e.get("target") == "text_encoder"  # type: ignore[index]
        for e in ss_de_md
    )
    assert any(
        e["model"]["key"] == "r10e-e" and e.get("target") == "text_encoder"  # type: ignore[index]
        for e in ss_de_md
    )

    ss_neg_md = build_denoise_metadata(
        None,
        {"loras": [_entry("C", "unet"), _entry("B", "unet"), _entry("A", "unet")]},
        positive_conditioning=[
            SimpleNamespace(prompt="g1", style_prompt="", mask=None, loras=_dual(["A", "B", "C"])),
            SimpleNamespace(prompt="g2", style_prompt="", mask=None, loras=_dual(["B", "A", "C"])),
        ],
        negative_conditioning=SimpleNamespace(prompt="n", style_prompt="", mask=None, loras=_dual(["C", "A", "B"])),
    ).root["loras"]
    assert _reconstruct_unet(ss_neg_md) == ("C", "B", "A")
    for enc in ("te1", "te2"):
        assert _reconstruct_lane(ss_neg_md, encoder=enc, branch="negative", scope="global") == ("C", "A", "B")

    # 4a. R1 target-distinct same-base: pos=[X(te), B(te), A(te)], neg=[n1:[X, B, A(te1)], n2:[X, B, A(te2)]].
    r1_md = build_denoise_metadata(
        None,
        {"loras": [_entry("X", "unet"), _entry("B", "unet")]},
        positive_conditioning=SimpleNamespace(
            prompt="p",
            style_prompt="",
            mask=None,
            loras=[_entry("X", "text_encoder"), _entry("B", "text_encoder"), _entry("A", "text_encoder")],
        ),
        negative_conditioning=[
            SimpleNamespace(
                prompt="n1",
                style_prompt="",
                mask=None,
                loras=[_entry("X", "text_encoder"), _entry("B", "text_encoder"), _entry("A", "text_encoder_1")],
            ),
            SimpleNamespace(
                prompt="n2",
                style_prompt="",
                mask=None,
                loras=[_entry("X", "text_encoder"), _entry("B", "text_encoder"), _entry("A", "text_encoder_2")],
            ),
        ],
    ).root["loras"]
    b_idx = next(i for i, e in enumerate(r1_md) if e["model"]["key"] == "r10e-b")  # type: ignore[index]
    a_te_idx = next(
        i
        for i, e in enumerate(r1_md)
        if e["model"]["key"] == "r10e-a" and e.get("target") == "text_encoder"  # type: ignore[index]
    )
    assert a_te_idx > b_idx

    # 4b. R3 Case 3d: item1=[B@te1, A@te1, C@te1, C@te2], item2=[A@te, B@te1, C@te1, C@te2], UNet=[C].
    c3d_md = build_denoise_metadata(
        None,
        {"loras": [_entry("C", "unet")]},
        positive_conditioning=[
            SimpleNamespace(
                prompt="i1",
                style_prompt="",
                mask=None,
                loras=[
                    _entry("B", "text_encoder_1"),
                    _entry("A", "text_encoder_1"),
                    _entry("C", "text_encoder_1"),
                    _entry("C", "text_encoder_2"),
                ],
            ),
            SimpleNamespace(
                prompt="i2",
                style_prompt="",
                mask=None,
                loras=[
                    _entry("A", "text_encoder"),
                    _entry("B", "text_encoder_1"),
                    _entry("C", "text_encoder_1"),
                    _entry("C", "text_encoder_2"),
                ],
            ),
        ],
        negative_conditioning=None,
    ).root["loras"]
    assert {"model": models["C"], "weight": w["C"]} in c3d_md

    # 5a. Pre-existing scope tag (Case 2a): C still collapses untargeted.
    c2a_md = build_denoise_metadata(
        None,
        {"loras": [_entry("C", "unet")]},
        positive_conditioning=[
            SimpleNamespace(prompt="i1", style_prompt="", mask=None, loras=_dual(["A", "B", "C"])),
            SimpleNamespace(
                prompt="i2",
                style_prompt="",
                mask=m1,
                loras=[*_dual(["B"], scope="global"), *_dual(["A", "C"])],
            ),
        ],
        negative_conditioning=None,
    ).root["loras"]
    assert {"model": models["C"], "weight": w["C"]} in c2a_md

    # 5b. Pre-existing branch tag (Case 2b): C still collapses untargeted.
    c2b_md = build_denoise_metadata(
        None,
        {"loras": [_entry("C", "unet")]},
        positive_conditioning=SimpleNamespace(
            prompt="p",
            style_prompt="",
            mask=None,
            loras=[
                _entry("A", "text_encoder_1", branch="positive"),
                _entry("B", "text_encoder_1"),
                _entry("C", "text_encoder_1"),
                _entry("C", "text_encoder_2"),
            ],
        ),
        negative_conditioning=SimpleNamespace(
            prompt="n",
            style_prompt="",
            mask=None,
            loras=[
                _entry("B", "text_encoder_1"),
                _entry("A", "text_encoder_1", branch="positive"),
                _entry("C", "text_encoder_1"),
                _entry("C", "text_encoder_2"),
            ],
        ),
    ).root["loras"]
    assert {"model": models["C"], "weight": w["C"]} in c2b_md

    # 6. Direct _merge_conditioning_branch_loras(pos, neg) with mixed scopes (Cases 1a/1b).
    from invokeai.app.invocations.metadata import _all_te_lane_pairs, _build_lane_chains, _inverted_pairs

    direct_pos = [
        _entry("A", "text_encoder", scope="global"),
        _entry("B", "text_encoder", scope="global"),
        _entry("B", "text_encoder", scope="regional"),
        _entry("A", "text_encoder", scope="regional"),
        _entry("C", "text_encoder"),
    ]
    direct_neg = [_entry("C", "text_encoder")]
    direct_pos_chains = [
        *_build_lane_chains(direct_pos[:2]),
        *_build_lane_chains(direct_pos[2:4]),
        *_build_lane_chains(direct_pos[4:]),
    ]
    direct_neg_chains = _build_lane_chains(direct_neg)
    direct_cross_inv = _inverted_pairs(
        (_all_te_lane_pairs(direct_pos, is_te1=True), _all_te_lane_pairs(direct_neg, is_te1=True))
    ) | _inverted_pairs((_all_te_lane_pairs(direct_pos, is_te1=False), _all_te_lane_pairs(direct_neg, is_te1=False)))
    direct_merged, direct_asym, direct_chains = _merge_conditioning_branch_loras(
        direct_pos,
        direct_neg,
        pos_chains=direct_pos_chains,
        neg_chains=direct_neg_chains,
        cross_inverted=direct_cross_inv,
    )
    assert (models["C"]["key"], w["C"]) not in direct_asym
    assert any(
        len(keys) == 1 and keys[0][0] == models["C"]["key"]  # type: ignore[index]
        for _, keys in direct_chains
    )
    final_direct = merge_denoise_and_conditioning_loras(
        [_entry("C", "unet")],
        direct_merged,
        asymmetric_te_pairs=direct_asym,
        extra_lane_chains=direct_chains,
    )
    assert {"model": models["C"], "weight": w["C"]} in final_direct

    # 7. Bug A: 3-item transitive cycle within the same scope must not prevent D from collapsing untargeted.
    bug_a_md = build_denoise_metadata(
        None,
        {"loras": [_entry("A", "unet"), _entry("B", "unet"), _entry("C", "unet"), _entry("D", "unet")]},
        positive_conditioning=[
            SimpleNamespace(prompt="m1", style_prompt="", mask=m1, loras=_dual(["A", "B", "D"])),
            SimpleNamespace(prompt="m2", style_prompt="", mask=m2, loras=_dual(["B", "C", "D"])),
            SimpleNamespace(prompt="m3", style_prompt="", mask=m1, loras=_dual(["C", "A", "D"])),
        ],
        negative_conditioning=None,
    ).root["loras"]
    assert any(
        (key_to_name[e["model"]["key"]], e.get("target"), e.get("branch"), e.get("scope")) == ("D", None, None, None)  # type: ignore[index]
        for e in bug_a_md
    )

    # 8. Bug G: pre-existing scope="global" reversed across unmasked and masked items must not block C collapse.
    bug_g_md = build_denoise_metadata(
        None,
        {"loras": [_entry("A", "unet"), _entry("B", "unet"), _entry("C", "unet")]},
        positive_conditioning=[
            SimpleNamespace(
                prompt="i1",
                style_prompt="",
                mask=None,
                loras=[*_dual(["A", "B"], scope="global"), *_dual(["C"])],
            ),
            SimpleNamespace(
                prompt="i2",
                style_prompt="",
                mask=m1,
                loras=[*_dual(["B", "A"], scope="global"), *_dual(["C"])],
            ),
        ],
        negative_conditioning=None,
    ).root["loras"]
    assert any(
        (key_to_name[e["model"]["key"]], e.get("target"), e.get("branch"), e.get("scope")) == ("C", None, None, None)  # type: ignore[index]
        for e in bug_g_md
    )


def test_single_encoder_standalone_and_refiner_preserve_order() -> None:
    """When only a single encoder (CLIP 1 or CLIP 2) carries LoRAs, standalone extraction helpers
    and the supplied-metadata SDXL refiner path still topologically sort shared and prompt-specific
    entries so every prompt replays in its exact input order."""
    from invokeai.app.invocations.metadata import extract_conditioning_metadata_with_branch_info

    models = {
        k: _make_model_id(key=f"se-{k.lower()}", name=k, model_type=ModelType.LoRA).model_dump(exclude_none=True)
        for k in ("A", "B", "C")
    }
    weights = {"A": 0.4, "B": 0.6, "C": 0.8}
    key_to_name = {f"se-{k.lower()}": k for k in ("A", "B", "C")}

    def _enc_list(seq: tuple[str, ...], tgt: str) -> list[dict[str, object]]:
        return [{"model": models[n], "weight": weights[n], "target": tgt} for n in seq]

    def _reconstruct(merged: list[dict[str, object]], *, branch: str, scope: str, tgt: str) -> tuple[str, ...]:
        out: list[str] = []
        for e in merged:
            et = e.get("target")
            if et not in (None, "text_encoder", tgt):
                continue
            eb = e.get("branch")
            es = e.get("scope")
            if (eb is None or eb == branch) and (es is None or es == scope):
                out.append(key_to_name[e["model"]["key"]])  # type: ignore[index]
        return tuple(out)

    def _reconstruct_unet(merged: list[dict[str, object]]) -> tuple[str, ...]:
        return tuple(
            key_to_name[e["model"]["key"]]  # type: ignore[index]
            for e in merged
            if e.get("target") in (None, "unet", "transformer")
        )

    seqs3: tuple[tuple[str, ...], ...] = (
        (),
        ("A",),
        ("B",),
        ("C",),
        ("A", "B"),
        ("B", "A"),
        ("A", "C"),
        ("C", "A"),
        ("B", "C"),
        ("C", "B"),
        ("A", "B", "C"),
        ("A", "C", "B"),
        ("B", "A", "C"),
        ("B", "C", "A"),
        ("C", "A", "B"),
        ("C", "B", "A"),
    )

    for tgt in ("text_encoder_1", "text_encoder_2"):
        # Explicit Round 11 repro on both standalone extraction helpers.
        pos_b = SimpleNamespace(prompt="p", style_prompt="", mask=None, loras=_enc_list(("B",), tgt))
        neg_ab = SimpleNamespace(prompt="n", style_prompt="", mask=None, loras=_enc_list(("A", "B"), tgt))
        neg_ba = SimpleNamespace(prompt="n", style_prompt="", mask=None, loras=_enc_list(("B", "A"), tgt))

        ext_ab = extract_conditioning_metadata(pos_b, neg_ab)["loras"]
        ext_ba = extract_conditioning_metadata(pos_b, neg_ba)["loras"]
        assert ext_ab != ext_ba, tgt
        assert _reconstruct(ext_ab, branch="positive", scope="global", tgt=tgt) == ("B",)
        assert _reconstruct(ext_ab, branch="negative", scope="global", tgt=tgt) == ("A", "B")
        assert _reconstruct(ext_ba, branch="positive", scope="global", tgt=tgt) == ("B",)
        assert _reconstruct(ext_ba, branch="negative", scope="global", tgt=tgt) == ("B", "A")

        # Exhaustive 256 3-adapter prompt pairs through both extraction helpers.
        for pg in seqs3:
            for ng in seqs3:
                pos_c = SimpleNamespace(prompt="p", style_prompt="", mask=None, loras=_enc_list(pg, tgt))
                neg_c = SimpleNamespace(prompt="n", style_prompt="", mask=None, loras=_enc_list(ng, tgt))
                out_plain = extract_conditioning_metadata(pos_c, neg_c).get("loras", [])
                out_branch, _ = extract_conditioning_metadata_with_branch_info(pos_c, neg_c)
                out_b_loras = out_branch.get("loras", [])
                assert _reconstruct(out_plain, branch="positive", scope="global", tgt=tgt) == pg, (tgt, pg, ng)
                assert _reconstruct(out_plain, branch="negative", scope="global", tgt=tgt) == ng, (tgt, pg, ng)
                assert _reconstruct(out_b_loras, branch="positive", scope="global", tgt=tgt) == pg, (tgt, pg, ng)
                assert _reconstruct(out_b_loras, branch="negative", scope="global", tgt=tgt) == ng, (tgt, pg, ng)

        # Supplied-metadata SDXL refiner path (denoise_latents.py:887-923).
        unet_ab = [
            {"model": models["A"], "weight": weights["A"], "target": "unet"},
            {"model": models["B"], "weight": weights["B"], "target": "unet"},
        ]
        cond_ab, asym_ab = extract_conditioning_metadata_with_branch_info(pos_b, neg_ab)
        cond_ba, asym_ba = extract_conditioning_metadata_with_branch_info(pos_b, neg_ba)
        ref_ab = merge_denoise_and_conditioning_loras(unet_ab, cond_ab["loras"], asymmetric_te_pairs=asym_ab)
        ref_ba = merge_denoise_and_conditioning_loras(unet_ab, cond_ba["loras"], asymmetric_te_pairs=asym_ba)
        assert ref_ab != ref_ba, tgt
        assert _reconstruct_unet(ref_ab) == ("A", "B")
        assert _reconstruct(ref_ab, branch="positive", scope="global", tgt=tgt) == ("B",)
        assert _reconstruct(ref_ab, branch="negative", scope="global", tgt=tgt) == ("A", "B")
        assert _reconstruct_unet(ref_ba) == ("A", "B")
        assert _reconstruct(ref_ba, branch="positive", scope="global", tgt=tgt) == ("B",)
        assert _reconstruct(ref_ba, branch="negative", scope="global", tgt=tgt) == ("B", "A")
