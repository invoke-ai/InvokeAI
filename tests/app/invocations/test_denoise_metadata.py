from types import SimpleNamespace
from unittest.mock import patch

import pytest

from invokeai.app.invocations.anima.anima_denoise import AnimaDenoiseInvocation
from invokeai.app.invocations.anima.anima_ip_adapter import AnimaIPAdapterField
from invokeai.app.invocations.anima.anima_lllite import AnimaLLLiteField
from invokeai.app.invocations.baseinvocation import (
    BaseInvocation,
    Classification,
    InvocationRegistry,
    MissingInputException,
)
from invokeai.app.invocations.cogview4.cogview4_denoise import CogView4DenoiseInvocation
from invokeai.app.invocations.ernie_image.ernie_image_denoise import ErnieImageDenoiseInvocation
from invokeai.app.invocations.fields import (
    DenoiseMaskField,
    ImageField,
    LatentsField,
    MetadataField,
    MiniMaxH3FrameConditioningField,
    TensorField,
    WithBoard,
    WithMetadata,
)
from invokeai.app.invocations.flux.flux_controlnet import FluxControlNetField
from invokeai.app.invocations.flux.flux_denoise import FluxDenoiseInvocation
from invokeai.app.invocations.flux2.flux2_control import Flux2ControlField
from invokeai.app.invocations.flux2.flux2_denoise import Flux2DenoiseInvocation
from invokeai.app.invocations.flux3.flux3_denoise import Flux3DenoiseInvocation
from invokeai.app.invocations.ideogram4.ideogram4_denoise import Ideogram4DenoiseInvocation
from invokeai.app.invocations.krea2.krea2_denoise import Krea2DenoiseInvocation
from invokeai.app.invocations.ltx2.ltx2_denoise import LTX2DenoiseInvocation, LTX2DenoiseOutput
from invokeai.app.invocations.metadata import (
    CORE_METADATA_VERSION,
    LatentsMetaOutput,
    MetadataInvocation,
    MetadataItemField,
    MetadataItemInvocation,
    MetadataOutput,
    build_denoise_metadata,
    extract_conditioning_metadata,
    serialize_adapter_metadata,
    serialize_ip_adapter_ref_images,
    serialize_lora_metadata,
)
from invokeai.app.invocations.metadata_linked import (
    CORE_LABELS,
    CORE_LABELS_BOOL,
    CORE_LABELS_FLOAT,
    CORE_LABELS_INTEGER,
    CORE_LABELS_MODEL,
    CORE_LABELS_SCHEDULER,
    CORE_LABELS_STRING,
    CORE_LABELS_VAE,
    CUSTOM_LABEL,
    AnimaDenoiseMetaInvocation,
    DenoiseLatentsMetaInvocation,
    FluxDenoiseLatentsMetaInvocation,
    MetadataItemLinkedInvocation,
    MetadataToControlnetsInvocation,
    MetadataToIPAdaptersInvocation,
    MetadataToStringCollectionInvocation,
    MetadataToT2IAdaptersInvocation,
    ZImageDenoiseMetaInvocation,
)
from invokeai.app.invocations.minimax_h3.minimax_h3_denoise import MiniMaxH3DenoiseInvocation, MiniMaxH3DenoiseOutput
from invokeai.app.invocations.model import (
    ControlLoRAField,
    FreeUConfig,
    LoRAField,
    LTX2TransformerField,
    MiniMaxH3AdaLNOverlayField,
    MiniMaxH3TransformerField,
    ModelIdentifierField,
    Qwen3EncoderField,
    TransformerField,
    UNetField,
    VAEField,
    WanTransformerField,
)
from invokeai.app.invocations.moss_image.moss_image_denoise import MossImageDenoiseInvocation
from invokeai.app.invocations.primitives import LatentsOutput
from invokeai.app.invocations.qwen_image.qwen_image_control import QwenImageControlField
from invokeai.app.invocations.qwen_image.qwen_image_denoise import QwenImageDenoiseInvocation
from invokeai.app.invocations.qwen_image_2_1.qwen_image_2_1_denoise import QwenImage21DenoiseInvocation
from invokeai.app.invocations.sd.controlnet import ControlField
from invokeai.app.invocations.sd.denoise_latents import DenoiseLatentsInvocation
from invokeai.app.invocations.sd.ip_adapter import IPAdapterField
from invokeai.app.invocations.sd.t2i_adapter import T2IAdapterField
from invokeai.app.invocations.sd.tiled_multi_diffusion_denoise_latents import TiledMultiDiffusionDenoiseLatents
from invokeai.app.invocations.sd3.sd3_denoise import SD3DenoiseInvocation
from invokeai.app.invocations.wan.wan_denoise import WanDenoiseInvocation
from invokeai.app.invocations.wan.wan_video_denoise import WanVideoDenoiseInvocation
from invokeai.app.invocations.z_image.z_image_control import ZImageControlField
from invokeai.app.invocations.z_image.z_image_denoise import ZImageDenoiseInvocation
from invokeai.backend.model_manager.taxonomy import BaseModelType, ModelType, SubModelType
from invokeai.version.invokeai_version import __version__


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


def _discover_denoise_invocations() -> list[type[BaseInvocation]]:
    return [
        cls
        for cls in InvocationRegistry.get_invocation_classes()
        if "denoise" in cls.get_type() and not cls.get_type().endswith("_mask")
    ]


def test_all_denoise_invocations_conform_to_metadata_contract() -> None:
    denoise_classes = _discover_denoise_invocations()
    assert len(denoise_classes) >= 23  # 19 active denoise nodes + 4 deprecated *_meta wrappers

    for cls in denoise_classes:
        node_type = cls.get_type()
        assert issubclass(cls, WithMetadata), f"{node_type} must inherit WithMetadata"
        assert "metadata" in cls.model_fields, f"{node_type} must expose a 'metadata' input field"
        assert not issubclass(cls, WithBoard), f"{node_type} must not inherit WithBoard"
        assert "board" not in cls.model_fields, f"{node_type} must not expose a 'board' input field"

        output_cls = cls.get_output_annotation()
        assert issubclass(output_cls, MetadataOutput), (
            f"{node_type} output {output_cls.__name__} must subclass MetadataOutput"
        )
        assert "metadata" in output_cls.model_fields, (
            f"{node_type} output {output_cls.__name__} must expose a 'metadata' output field"
        )

        if node_type.endswith(("_denoise_meta", "_latents_meta")):
            assert cls.UIConfig.classification == Classification.Deprecated, (
                f"{node_type} wrapper must be marked Classification.Deprecated"
            )


def test_build_denoise_metadata_does_not_mutate_existing_metadata() -> None:
    original_dict = {"positive_prompt": "a scenic mountain", "steps": 10, "custom_tag": "keep-me"}
    existing = MetadataField.model_validate(original_dict.copy())

    result = build_denoise_metadata(existing, {"steps": 30, "width": 1024, "height": 768})

    # Input MetadataField.root must remain untouched
    assert existing.root == original_dict
    assert existing.root["steps"] == 10
    assert "width" not in existing.root

    # Output MetadataField has merged values + version stamps
    assert result.root["positive_prompt"] == "a scenic mountain"
    assert result.root["custom_tag"] == "keep-me"
    assert result.root["steps"] == 30
    assert result.root["width"] == 1024
    assert result.root["height"] == 768
    assert result.root["app_version"] == __version__
    assert result.root["metadata_version"] == CORE_METADATA_VERSION


def test_serialize_lora_metadata_deduplicates_across_lists() -> None:
    lora_a = _make_model_id(key="lora-a", name="LoRA A", model_type=ModelType.LoRA, submodel_type=None)
    lora_b = _make_model_id(key="lora-b", name="LoRA B", model_type=ModelType.LoRA, submodel_type=None)

    list_1 = [LoRAField(lora=lora_a, weight=0.75), LoRAField(lora=lora_b, weight=0.5)]
    # lora_a with same weight is deduplicated; lora_a with different weight is kept
    list_2 = [LoRAField(lora=lora_a, weight=0.75), LoRAField(lora=lora_a, weight=1.0)]

    serialized = serialize_lora_metadata(list_1, None, list_2)
    assert len(serialized) == 3
    assert serialized[0]["model"]["key"] == "lora-a"
    assert serialized[0]["weight"] == 0.75
    assert serialized[1]["model"]["key"] == "lora-b"
    assert serialized[1]["weight"] == 0.5
    assert serialized[2]["model"]["key"] == "lora-a"
    assert serialized[2]["weight"] == 1.0


def test_serialize_adapter_metadata_normalizes_single_and_list() -> None:
    assert serialize_adapter_metadata(None) == []

    ctrl_model = _make_model_id(key="ctrl-1", model_type=ModelType.ControlNet, submodel_type=None)
    field = ZImageControlField(
        image_name="ctrl.png",
        control_model=ctrl_model,
        control_context_scale=0.8,
        begin_step_percent=0.0,
        end_step_percent=1.0,
    )
    single = serialize_adapter_metadata(field)
    many = serialize_adapter_metadata([field])
    assert len(single) == 1
    assert single == many
    assert single[0]["image_name"] == "ctrl.png"
    assert single[0]["control_model"]["key"] == "ctrl-1"


def test_sd_and_tiled_denoise_build_metadata() -> None:
    unet_id = _make_model_id(key="sdxl-unet", base=BaseModelType.StableDiffusionXL, submodel_type=SubModelType.UNet)
    sched_id = _make_model_id(
        key="sdxl-sched", base=BaseModelType.StableDiffusionXL, submodel_type=SubModelType.Scheduler
    )
    lora_id = _make_model_id(key="sdxl-lora", base=BaseModelType.StableDiffusionXL, model_type=ModelType.LoRA)
    ctrl_id = _make_model_id(key="sdxl-ctrl", base=BaseModelType.StableDiffusionXL, model_type=ModelType.ControlNet)
    ipa_id = _make_model_id(key="sdxl-ipa", base=BaseModelType.StableDiffusionXL, model_type=ModelType.IPAdapter)
    t2i_id = _make_model_id(key="sdxl-t2i", base=BaseModelType.StableDiffusionXL, model_type=ModelType.T2IAdapter)

    unet_field = UNetField(
        unet=unet_id,
        scheduler=sched_id,
        loras=[LoRAField(lora=lora_id, weight=0.8)],
        seamless_axes=["x"],
        freeu_config=FreeUConfig(s1=0.9, s2=0.2, b1=1.2, b2=1.4),
    )
    control = ControlField(
        image=ImageField(image_name="cn.png"),
        control_model=ctrl_id,
        control_weight=0.75,
        begin_step_percent=0.0,
        end_step_percent=1.0,
        control_mode="balanced",
        resize_mode="just_resize",
    )
    ipa = IPAdapterField(
        image=ImageField(image_name="ipa.png"),
        ip_adapter_model=ipa_id,
        image_encoder_model=ipa_id,
        weight=0.6,
        method="full",
        begin_step_percent=0.0,
        end_step_percent=1.0,
    )
    t2i = T2IAdapterField(
        image=ImageField(image_name="t2i.png"),
        t2i_adapter_model=t2i_id,
        weight=0.5,
        begin_step_percent=0.0,
        end_step_percent=1.0,
        resize_mode="just_resize",
    )
    upstream = MetadataField.model_validate({"positive_prompt": "castle"})

    sd_node = DenoiseLatentsInvocation.model_construct(
        unet=unet_field,
        cfg_scale=7.5,
        cfg_rescale_multiplier=0.1,
        steps=25,
        scheduler="dpmpp_2m_k",
        denoising_start=0.1,
        denoising_end=0.9,
        control=control,
        ip_adapter=ipa,
        t2i_adapter=t2i,
        noise=LatentsField(latents_name="n", seed=4242),
        latents=None,
        metadata=upstream,
    )
    md = sd_node._build_metadata(1024, 768).root
    assert upstream.root == {"positive_prompt": "castle"}
    assert md["positive_prompt"] == "castle"
    assert md["width"] == 1024
    assert md["height"] == 768
    assert md["cfg_scale"] == 7.5
    assert md["cfg_rescale_multiplier"] == 0.1
    assert md["steps"] == 25
    assert md["scheduler"] == "dpmpp_2m_k"
    assert md["denoising_start"] == 0.1
    assert md["denoising_end"] == 0.9
    assert md["model"] == unet_id
    assert md["seamless_x"] is True
    assert md["seamless_y"] is False
    assert (md["freeu_s1"], md["freeu_s2"], md["freeu_b1"], md["freeu_b2"]) == (0.9, 0.2, 1.2, 1.4)
    assert len(md["loras"]) == 1 and md["loras"][0]["weight"] == 0.8
    assert md["loras"][0]["target"] == "unet"
    assert len(md["controlnets"]) == 1
    assert len(md["ref_images"]) == 1
    assert "ipAdapters" not in md
    assert len(md["t2iAdapters"]) == 1
    assert md["seed"] == 4242

    tiled_node = TiledMultiDiffusionDenoiseLatents.model_construct(
        unet=unet_field,
        cfg_scale=6.0,
        cfg_rescale_multiplier=0.0,
        steps=18,
        scheduler="euler",
        denoising_start=0.0,
        denoising_end=1.0,
        tile_width=1024,
        tile_height=1024,
        tile_overlap=64,
        control=control,
        noise=None,
        latents=LatentsField(latents_name="l", seed=777),
        metadata=None,
    )
    tiled_md = tiled_node._build_metadata(2048, 2048).root
    assert tiled_md["tile_width"] == 1024
    assert tiled_md["tile_height"] == 1024
    assert tiled_md["tile_overlap"] == 64
    assert tiled_md["seed"] == 777
    assert len(tiled_md["controlnets"]) == 1


def test_flux_and_flux2_denoise_build_metadata() -> None:
    tf_id = _make_model_id(key="flux-tf", base=BaseModelType.Flux)
    lora_id = _make_model_id(key="flux-lora", base=BaseModelType.Flux, model_type=ModelType.LoRA)
    ctrl_lora_id = _make_model_id(key="flux-ctrl-lora", base=BaseModelType.Flux, model_type=ModelType.ControlLoRa)
    ctrl_id = _make_model_id(key="flux-cn", base=BaseModelType.Flux, model_type=ModelType.ControlNet)
    ipa_id = _make_model_id(key="flux-ipa", base=BaseModelType.Flux, model_type=ModelType.IPAdapter)
    flux_cn_vae_id = _make_model_id(key="flux-cn-vae", base=BaseModelType.Flux, model_type=ModelType.VAE)
    vae_id = _make_model_id(key="flux2-vae", base=BaseModelType.Flux2, model_type=ModelType.VAE)

    flux_node = FluxDenoiseInvocation.model_construct(
        latents=None,
        noise=None,
        add_noise=True,
        denoising_start=0.0,
        denoising_end=1.0,
        width=1024,
        height=768,
        num_steps=20,
        scheduler="euler",
        guidance=3.5,
        cfg_scale=1.5,
        cfg_scale_start_step=1,
        cfg_scale_end_step=15,
        seed=101,
        dype_preset="area",
        dype_scale=2.5,
        dype_exponent=1.8,
        transformer=TransformerField(transformer=tf_id, loras=[LoRAField(lora=lora_id, weight=0.9)]),
        control_lora=ControlLoRAField(lora=ctrl_lora_id, weight=0.7, img=ImageField(image_name="cl.png")),
        control=FluxControlNetField(
            image=ImageField(image_name="fc.png"),
            control_model=ctrl_id,
            control_weight=0.8,
            begin_step_percent=0.0,
            end_step_percent=1.0,
            resize_mode="just_resize",
        ),
        controlnet_vae=VAEField(vae=flux_cn_vae_id),
        ip_adapter=IPAdapterField(
            image=ImageField(image_name="fipa.png"),
            ip_adapter_model=ipa_id,
            image_encoder_model=ipa_id,
            weight=0.5,
            method="full",
            begin_step_percent=0.0,
            end_step_percent=1.0,
        ),
        metadata=None,
    )
    flux_md = flux_node._build_metadata().root
    assert flux_md["width"] == 1024
    assert flux_md["height"] == 768
    assert flux_md["steps"] == 20
    assert flux_md["scheduler"] == "euler"
    assert flux_md["guidance"] == 3.5
    assert flux_md["cfg_scale"] == 1.5
    assert flux_md["cfg_scale_start_step"] == 1
    assert flux_md["cfg_scale_end_step"] == 15
    assert flux_md["dype_preset"] == "area"
    assert flux_md["dype_scale"] == 2.5
    assert flux_md["dype_exponent"] == 1.8
    assert flux_md["vae"] == flux_cn_vae_id
    assert len(flux_md["loras"]) == 1
    assert flux_md["loras"][0]["model"]["key"] == "flux-lora"
    assert flux_md["loras"][0]["target"] == "transformer"
    assert len(flux_md["controlnets"]) == 1
    assert len(flux_md["ref_images"]) == 1
    assert "ipAdapters" not in flux_md
    assert flux_md["seed"] == 101

    # When upstream metadata already contains "vae", controlnet_vae does not overwrite it
    upstream_vae_id = _make_model_id(key="flux-upstream-vae", base=BaseModelType.Flux, model_type=ModelType.VAE)
    flux_with_upstream_vae = flux_node.model_copy(
        update={"metadata": MetadataField.model_validate({"vae": upstream_vae_id})}
    )
    assert flux_with_upstream_vae._build_metadata().root["vae"] == upstream_vae_id

    flux2_node = Flux2DenoiseInvocation.model_construct(
        latents=None,
        noise=None,
        add_noise=True,
        denoising_start=0.0,
        denoising_end=1.0,
        width=1024,
        height=768,
        num_steps=8,
        scheduler="heun",
        guidance=4.0,
        cfg_scale=2.0,
        seed=202,
        transformer=TransformerField(transformer=tf_id, loras=[LoRAField(lora=lora_id, weight=0.6)]),
        vae=VAEField(vae=vae_id),
        control=Flux2ControlField(
            control_model=ctrl_id,
            control_image=ImageField(image_name="f2c.png"),
            control_context_scale=0.75,
            begin_step_percent=0.0,
            end_step_percent=1.0,
        ),
        metadata=None,
    )
    flux2_md = flux2_node._build_metadata().root
    assert flux2_md["width"] == 1024
    assert flux2_md["height"] == 768
    assert flux2_md["steps"] == 8
    assert flux2_md["scheduler"] == "heun"
    assert flux2_md["guidance"] == 4.0
    assert flux2_md["cfg_scale"] == 2.0
    assert flux2_md["vae"] == vae_id
    assert len(flux2_md["loras"]) == 1
    assert len(flux2_md["controlnets"]) == 1
    assert flux2_md["seed"] == 202

    flux3_tf_id = _make_model_id(key="flux3-tf", base=BaseModelType.Flux3)
    flux3_lora_id = _make_model_id(key="flux3-lora", base=BaseModelType.Flux3, model_type=ModelType.LoRA)
    flux3_node = Flux3DenoiseInvocation.model_construct(
        latents=None,
        denoise_mask=None,
        denoising_start=0.0,
        denoising_end=1.0,
        add_noise=True,
        transformer=TransformerField(transformer=flux3_tf_id, loras=[LoRAField(lora=flux3_lora_id, weight=0.75)]),
        cfg_scale=3.5,
        width=1024,
        height=768,
        steps=16,
        seed=303,
        vae=VAEField(vae=vae_id),
        metadata=None,
    )
    flux3_md = flux3_node._build_metadata().root
    assert flux3_md["generation_mode"] == "flux3_txt2img"
    assert flux3_md["width"] == 1024
    assert flux3_md["height"] == 768
    assert flux3_md["steps"] == 16
    assert flux3_md["cfg_scale"] == 3.5
    assert flux3_md["scheduler"] == "euler"
    assert flux3_md["denoising_start"] == 0.0
    assert flux3_md["denoising_end"] == 1.0
    assert flux3_md["add_noise"] is True
    assert flux3_md["seed"] == 303
    assert flux3_md["model"] == flux3_tf_id
    assert flux3_md["vae"] == vae_id
    assert len(flux3_md["loras"]) == 1
    assert (
        flux3_node.model_copy(update={"latents": LatentsField(latents_name="f3-lat")})
        ._build_metadata()
        .root["generation_mode"]
        == "flux3_img2img"
    )
    assert (
        flux3_node.model_copy(
            update={
                "latents": LatentsField(latents_name="f3-lat"),
                "denoise_mask": DenoiseMaskField(mask_name="f3-mask"),
            }
        )
        ._build_metadata()
        .root["generation_mode"]
        == "flux3_inpaint"
    )


def test_sd3_cogview4_zimage_anima_denoise_build_metadata() -> None:
    tf_id = _make_model_id(key="tf-1")
    lora_id = _make_model_id(key="lora-1", model_type=ModelType.LoRA)
    vae_id = _make_model_id(key="vae-1", model_type=ModelType.VAE)
    ctrl_id = _make_model_id(key="ctrl-1", model_type=ModelType.ControlNet)
    tf_field = TransformerField(transformer=tf_id, loras=[LoRAField(lora=lora_id, weight=0.5)])

    sd3_md = (
        SD3DenoiseInvocation.model_construct(
            latents=None,
            noise=None,
            denoising_start=0.0,
            denoising_end=1.0,
            width=1024,
            height=768,
            transformer=tf_field,
            cfg_scale=3.5,
            steps=28,
            seed=11,
            metadata=None,
        )
        ._build_metadata()
        .root
    )
    assert sd3_md["width"] == 1024
    assert sd3_md["height"] == 768
    assert sd3_md["steps"] == 28
    assert sd3_md["cfg_scale"] == 3.5
    assert sd3_md["seed"] == 11
    assert len(sd3_md["loras"]) == 1

    cog_md = (
        CogView4DenoiseInvocation.model_construct(
            latents=None,
            noise=None,
            denoising_start=0.0,
            denoising_end=1.0,
            width=1024,
            height=768,
            transformer=tf_field,
            cfg_scale=4.0,
            steps=25,
            seed=22,
            metadata=None,
        )
        ._build_metadata()
        .root
    )
    assert cog_md["width"] == 1024
    assert cog_md["height"] == 768
    assert cog_md["steps"] == 25
    assert cog_md["cfg_scale"] == 4.0
    assert cog_md["seed"] == 22

    z_node = ZImageDenoiseInvocation.model_construct(
        latents=None,
        noise=None,
        add_noise=True,
        denoising_start=0.0,
        denoising_end=1.0,
        width=1024,
        height=768,
        transformer=tf_field,
        guidance_scale=1.5,
        steps=8,
        seed=33,
        shift=2.5,
        scheduler="euler",
        vae=VAEField(vae=vae_id),
        control=ZImageControlField(
            image_name="zc.png",
            control_model=ctrl_id,
            control_context_scale=0.9,
            begin_step_percent=0.0,
            end_step_percent=1.0,
        ),
        metadata=None,
    )
    z_md = z_node._build_metadata().root
    assert z_md["width"] == 1024
    assert z_md["height"] == 768
    assert z_md["cfg_scale"] == 1.5
    assert z_md["guidance"] == 1.5
    assert z_md["z_image_shift"] == 2.5
    assert z_md["vae"] == vae_id
    assert len(z_md["controlnets"]) == 1
    assert z_md["seed"] == 33
    assert z_node.model_copy(update={"shift": None})._build_metadata().root["z_image_shift"] == "auto"
    # A shift of 0 runs the automatic schedule, so it is recorded as automatic, not as an override to recall.
    assert z_node.model_copy(update={"shift": 0.0})._build_metadata().root["z_image_shift"] == "auto"

    ipa_id = _make_model_id(key="anima-ipa", base=BaseModelType.Anima, model_type=ModelType.IPAdapter)
    anima_md = (
        AnimaDenoiseInvocation.model_construct(
            latents=None,
            noise=None,
            add_noise=True,
            denoising_start=0.0,
            denoising_end=1.0,
            width=1024,
            height=768,
            transformer=tf_field,
            guidance_scale=4.5,
            steps=30,
            seed=44,
            scheduler="euler",
            control_lllite=AnimaLLLiteField(
                control_model=ctrl_id,
                image_name="ac.png",
                weight=0.8,
                begin_step_percent=0.0,
                end_step_percent=1.0,
            ),
            ip_adapter=[
                AnimaIPAdapterField(
                    tokens_name="tok-1",
                    ip_adapter_model=ipa_id,
                    image_name="anima-ref.png",
                    strength=0.8,
                    begin_step_percent=0.0,
                    end_step_percent=1.0,
                ),
                AnimaIPAdapterField(
                    tokens_name="tok-2",
                    ip_adapter_model=ipa_id,
                    image_name="anima-zero.png",
                    strength=0.0,
                    begin_step_percent=0.0,
                    end_step_percent=1.0,
                ),
            ],
            metadata=None,
        )
        ._build_metadata()
        .root
    )
    assert anima_md["width"] == 1024
    assert anima_md["height"] == 768
    assert anima_md["cfg_scale"] == 4.5
    assert anima_md["steps"] == 30
    assert len(anima_md["controlnets"]) == 1
    assert len(anima_md["ref_images"]) == 1
    assert anima_md["ref_images"][0]["config"]["image"]["original"]["image"]["image_name"] == "anima-ref.png"
    assert anima_md["ref_images"][0]["config"]["weight"] == 0.8
    assert anima_md["seed"] == 44


def test_ernie_ideogram4_krea2_qwen_denoise_build_metadata() -> None:
    tf_id = _make_model_id(key="tf-main")
    uncond_tf_id = _make_model_id(key="tf-uncond")
    lora_1 = _make_model_id(key="lora-1", model_type=ModelType.LoRA)
    lora_2 = _make_model_id(key="lora-2", model_type=ModelType.LoRA)
    vae_id = _make_model_id(key="vae-1", model_type=ModelType.VAE)
    ctrl_id = _make_model_id(key="ctrl-1", model_type=ModelType.ControlNet)

    ernie_md = (
        ErnieImageDenoiseInvocation.model_construct(
            transformer=TransformerField(transformer=tf_id, loras=[LoRAField(lora=lora_1, weight=0.7)]),
            latents=None,
            add_noise=True,
            width=1024,
            height=768,
            steps=8,
            guidance_scale=1.0,
            denoising_start=0.0,
            denoising_end=1.0,
            seed=55,
            scheduler="euler",
            metadata=None,
        )
        ._build_metadata()
        .root
    )
    assert ernie_md["width"] == 1024
    assert ernie_md["height"] == 768
    assert ernie_md["steps"] == 8
    assert ernie_md["cfg_scale"] == 1.0
    assert ernie_md["seed"] == 55
    assert len(ernie_md["loras"]) == 1

    # Ideogram 4: preset fallback + explicit overrides + dual-branch LoRA deduplication
    ideo_node = Ideogram4DenoiseInvocation.model_construct(
        transformer=TransformerField(
            transformer=tf_id,
            loras=[LoRAField(lora=lora_1, weight=0.5), LoRAField(lora=lora_2, weight=0.4)],
        ),
        unconditional_transformer=TransformerField(
            transformer=uncond_tf_id,
            loras=[LoRAField(lora=lora_1, weight=0.5)],
        ),
        sampler_preset="V4_DEFAULT_20",
        steps=None,
        guidance_scale=None,
        mu=None,
        width=1024,
        height=768,
        seed=66,
        metadata=None,
    )
    ideo_md = ideo_node._build_metadata().root
    assert ideo_md["width"] == 1024
    assert ideo_md["height"] == 768
    assert ideo_md["steps"] == 20
    assert ideo_md["cfg_scale"] == 7.0
    assert ideo_md["guidance"] == 7.0
    assert ideo_md["ideogram4_sampler_preset"] == "V4_DEFAULT_20"
    assert "ideogram4_steps" not in ideo_md
    assert "ideogram4_guidance_scale" not in ideo_md
    assert "ideogram4_mu" not in ideo_md
    assert ideo_md["ideogram4_unconditional_model"] == uncond_tf_id
    assert len(ideo_md["loras"]) == 2

    ideo_overrides_md = (
        ideo_node.model_copy(update={"steps": 14, "guidance_scale": 5.5, "mu": 0.25})._build_metadata().root
    )
    assert ideo_overrides_md["steps"] == 14
    assert ideo_overrides_md["cfg_scale"] == 5.5
    assert ideo_overrides_md["guidance"] == 5.5
    assert ideo_overrides_md["ideogram4_steps"] == 14
    assert ideo_overrides_md["ideogram4_guidance_scale"] == 5.5
    assert ideo_overrides_md["ideogram4_mu"] == 0.25
    # A mu of 0 uses the preset's, so it is not recorded as an override. A negative mu is a real override.
    assert "ideogram4_mu" not in ideo_node.model_copy(update={"mu": 0.0})._build_metadata().root
    assert ideo_node.model_copy(update={"mu": -0.5})._build_metadata().root["ideogram4_mu"] == -0.5

    # A mu inherited from upstream metadata describes the upstream image, not a node that runs the preset's mu.
    inherited = MetadataField.model_validate({"ideogram4_mu": 2.0, "positive_prompt": "kept"})
    for unset_mu in (None, 0.0):
        unset_md = ideo_node.model_copy(update={"mu": unset_mu, "metadata": inherited})._build_metadata().root
        assert "ideogram4_mu" not in unset_md
        assert unset_md["positive_prompt"] == "kept"
    assert ideo_node.model_copy(update={"mu": 1.0, "metadata": inherited})._build_metadata().root["ideogram4_mu"] == 1.0
    assert inherited.root["ideogram4_mu"] == 2.0

    krea_node = Krea2DenoiseInvocation.model_construct(
        transformer=TransformerField(transformer=tf_id, loras=[LoRAField(lora=lora_1, weight=1.0)]),
        cfg_scale=1.0,
        width=1280,
        height=720,
        steps=8,
        denoising_start=0.0,
        denoising_end=1.0,
        seed=77,
        shift=1.15,
        reference_latents=LatentsField(latents_name="ref-lat"),
        reference_kv_cache=True,
        style_reference=SimpleNamespace(style_strength=0.65),
        metadata=None,
    )
    krea_md = krea_node._build_metadata().root
    assert krea_md["width"] == 1280
    assert krea_md["height"] == 720
    assert krea_md["shift"] == 1.15
    assert krea_md["krea2_style_strength"] == 0.65
    assert krea_md["krea2_reference_kv_cache"] is True
    assert krea_md["seed"] == 77
    assert len(krea_md["loras"]) == 1
    assert (
        "krea2_reference_kv_cache"
        not in krea_node.model_copy(update={"reference_latents": None})._build_metadata().root
    )

    qwen_node = QwenImageDenoiseInvocation.model_construct(
        transformer=TransformerField(transformer=tf_id, loras=[LoRAField(lora=lora_1, weight=0.9)]),
        cfg_scale=4.0,
        width=1360,
        height=768,
        steps=40,
        denoising_start=0.0,
        denoising_end=1.0,
        seed=88,
        shift=3.0,
        vae=VAEField(vae=vae_id),
        control=QwenImageControlField(
            control_model=ctrl_id,
            control_image=ImageField(image_name="qc.png"),
            control_context_scale=0.8,
            begin_step_percent=0.0,
            end_step_percent=1.0,
        ),
        metadata=None,
    )
    qwen_md = qwen_node._build_metadata().root
    assert qwen_md["width"] == 1360
    assert qwen_md["height"] == 768
    assert qwen_md["qwen_image_shift"] == 3.0
    assert qwen_md["vae"] == vae_id
    assert qwen_md["qwen_image_vae"] == vae_id
    assert len(qwen_md["controlnets"]) == 1
    assert qwen_md["seed"] == 88
    assert qwen_node.model_copy(update={"shift": None})._build_metadata().root["qwen_image_shift"] == "auto"
    # Zero and negative shifts run the default schedule, so they are recorded as automatic.
    for unset_shift in (0.0, -1.0):
        unset_md = qwen_node.model_copy(update={"shift": unset_shift})._build_metadata().root
        assert unset_md["qwen_image_shift"] == "auto"
    assert qwen_md["qwen_image_cfg_normalize"] is False
    assert (
        qwen_node.model_copy(update={"cfg_normalize": True})._build_metadata().root["qwen_image_cfg_normalize"] is True
    )
    # Fresh records carry the current record schema whichever way the Boolean is set; an upstream stamp is kept.
    for normalize in (False, True):
        fresh = qwen_node.model_copy(update={"cfg_normalize": normalize})._build_metadata().root
        assert fresh["metadata_version"] == CORE_METADATA_VERSION
        upstream = MetadataField.model_validate({"metadata_version": "1.5.0"})
        kept = qwen_node.model_copy(update={"cfg_normalize": normalize, "metadata": upstream})._build_metadata().root
        assert kept["metadata_version"] == "1.5.0"

    qwen21_node = QwenImage21DenoiseInvocation.model_construct(
        transformer=TransformerField(transformer=tf_id, loras=[LoRAField(lora=lora_1, weight=0.9)]),
        cfg_scale=1.0,
        width=1024,
        height=768,
        steps=8,
        denoising_start=0.0,
        denoising_end=1.0,
        seed=99,
        metadata=None,
    )
    qwen21_md = qwen21_node._build_metadata(used_prefix_cache=True).root
    assert qwen21_md["width"] == 1024
    assert qwen21_md["height"] == 768
    assert qwen21_md["steps"] == 8
    assert qwen21_md["seed"] == 99
    assert qwen21_md["qwen_image_2_1_prefix_kv_cache"] is True
    assert "qwen_image_2_1_prefix_kv_cache" not in qwen21_node._build_metadata().root
    assert len(qwen21_md["loras"]) == 1
    assert "target" not in qwen21_md["loras"][0]

    moss_node = MossImageDenoiseInvocation.model_construct(
        transformer=TransformerField(transformer=tf_id, loras=[LoRAField(lora=lora_1, weight=0.85)]),
        vae=VAEField(vae=vae_id),
        cfg_scale=1.5,
        width=1024,
        height=1024,
        steps=32,
        denoising_start=0.0,
        denoising_end=1.0,
        seed=101,
        uncond_skip_layers=[22],
        latents=None,
        denoise_mask=None,
        metadata=None,
    )
    moss_md = moss_node._build_metadata().root
    assert moss_md["generation_mode"] == "moss_image_txt2img"
    assert moss_md["width"] == 1024
    assert moss_md["height"] == 1024
    assert moss_md["steps"] == 32
    assert moss_md["cfg_scale"] == 1.5
    assert moss_md["seed"] == 101
    assert moss_md["model"] == tf_id
    assert moss_md["vae"] == vae_id
    assert moss_md["moss_image_uncond_skip_layers"] == [22]
    assert len(moss_md["loras"]) == 1
    assert (
        moss_node.model_copy(update={"latents": LatentsField(latents_name="m-lat")})
        ._build_metadata()
        .root["generation_mode"]
        == "moss_image_img2img"
    )
    assert (
        moss_node.model_copy(
            update={"latents": LatentsField(latents_name="m-lat"), "denoise_mask": DenoiseMaskField(mask_name="m-mask")}
        )
        ._build_metadata()
        .root["generation_mode"]
        == "moss_image_inpaint"
    )


def test_wan_ltx2_minimax_h3_denoise_build_metadata() -> None:
    high_tf = _make_model_id(key="wan-high", base=BaseModelType.Wan)
    low_tf = _make_model_id(key="wan-low", base=BaseModelType.Wan)
    lora_shared = _make_model_id(key="wan-lora-1", base=BaseModelType.Wan, model_type=ModelType.LoRA)
    lora_low = _make_model_id(key="wan-lora-2", base=BaseModelType.Wan, model_type=ModelType.LoRA)

    wan_tf_field = WanTransformerField(
        transformer=high_tf,
        transformer_low_noise=low_tf,
        loras=[LoRAField(lora=lora_shared, weight=0.8)],
        loras_low_noise=[LoRAField(lora=lora_shared, weight=0.8), LoRAField(lora=lora_low, weight=0.6)],
    )

    wan_md = (
        WanDenoiseInvocation.model_construct(
            transformer=wan_tf_field,
            guidance_scale=4.0,
            guidance_scale_low_noise=3.0,
            denoising_start=0.0,
            denoising_end=1.0,
            add_noise=True,
            width=1024,
            height=768,
            steps=40,
            seed=111,
            metadata=None,
        )
        ._build_metadata()
        .root
    )
    assert wan_md["width"] == 1024
    assert wan_md["height"] == 768
    assert wan_md["cfg_scale"] == 4.0
    assert wan_md["guidance"] == 4.0
    assert wan_md["wan_guidance_scale_low_noise"] == 3.0
    assert wan_md["wan_transformer_low_noise"] == low_tf
    assert len(wan_md["loras"]) == 2

    # guidance_scale_low_noise < 1.0 falls back to guidance_scale and is omitted from metadata
    wan_fallback_md = (
        WanDenoiseInvocation.model_construct(
            transformer=wan_tf_field,
            guidance_scale=4.0,
            guidance_scale_low_noise=0.0,
            denoising_start=0.0,
            denoising_end=1.0,
            add_noise=True,
            width=1024,
            height=768,
            steps=40,
            seed=111,
            metadata=None,
        )
        ._build_metadata()
        .root
    )
    assert "wan_guidance_scale_low_noise" not in wan_fallback_md

    wan_video_md = (
        WanVideoDenoiseInvocation.model_construct(
            transformer=wan_tf_field,
            guidance_scale=5.0,
            guidance_scale_low_noise=4.0,
            width=832,
            height=480,
            num_frames=81,
            steps=40,
            seed=222,
            metadata=None,
        )
        ._build_metadata()
        .root
    )
    assert wan_video_md["width"] == 832
    assert wan_video_md["height"] == 480
    assert wan_video_md["num_frames"] == 81
    assert wan_video_md["cfg_scale"] == 5.0
    assert wan_video_md["wan_guidance_scale_low_noise"] == 4.0
    assert len(wan_video_md["loras"]) == 2

    # LTX-2: base pass (no latents -> no ltx2_noise_scale) vs refine pass (with latents -> includes ltx2_noise_scale)
    ltx_tf = _make_model_id(key="ltx2-tf", base=BaseModelType.LTX2)
    ltx_base = LTX2DenoiseInvocation.model_construct(
        transformer=LTX2TransformerField(transformer=ltx_tf, loras=[LoRAField(lora=lora_shared, weight=0.5)]),
        width=1248,
        height=704,
        num_frames=121,
        fps=23.976,
        steps=30,
        cfg_scale=3.0,
        audio_cfg_scale=7.0,
        stg_scale=1.0,
        modality_scale=3.0,
        guidance_rescale=0.7,
        schedule="dev",
        seed=333,
        latents=None,
        noise_scale=0.5,
        metadata=None,
    )
    ltx_base_md = ltx_base._build_metadata().root
    assert ltx_base_md["width"] == 1248
    assert ltx_base_md["height"] == 704
    assert ltx_base_md["num_frames"] == 121
    assert ltx_base_md["fps"] == 24
    assert isinstance(ltx_base_md["fps"], int)
    assert ltx_base_md["ltx2_audio_cfg_scale"] == 7.0
    assert ltx_base_md["ltx2_stg_scale"] == 1.0
    assert ltx_base_md["ltx2_modality_scale"] == 3.0
    assert ltx_base_md["ltx2_guidance_rescale"] == 0.7
    assert ltx_base_md["ltx2_schedule"] == "dev"
    assert "ltx2_noise_scale" not in ltx_base_md

    ltx_refine = ltx_base.model_copy(update={"latents": LatentsField(latents_name="stage1")})
    ltx_refine_md = ltx_refine._build_metadata().root
    assert ltx_refine_md["ltx2_noise_scale"] == 0.5
    assert issubclass(LTX2DenoiseOutput, MetadataOutput)

    # MiniMax H3: includes fixed 24 fps, int num_frames, and hybrid vs non-hybrid model swap
    h3_fl2va = _make_model_id(key="h3-fl2va-base", base=BaseModelType.MiniMaxH3)
    h3_ref2va = _make_model_id(key="h3-ref2va-main", base=BaseModelType.MiniMaxH3)
    h3_hybrid_node = MiniMaxH3DenoiseInvocation.model_construct(
        transformer=MiniMaxH3TransformerField(
            transformer=h3_fl2va,
            loras=[LoRAField(lora=lora_shared, weight=0.75)],
            adaln_overlay=MiniMaxH3AdaLNOverlayField(
                overlay=h3_ref2va,
                start_block=20,
                end_block=30,
                include_final_layer=True,
            ),
        ),
        width=1344,
        height=768,
        num_frames="124",
        steps=50,
        seed=444,
        metadata=None,
    )
    h3_hybrid_md = h3_hybrid_node._build_metadata().root
    assert h3_hybrid_md["width"] == 1344
    assert h3_hybrid_md["height"] == 768
    assert h3_hybrid_md["num_frames"] == 124
    assert h3_hybrid_md["fps"] == 24
    assert h3_hybrid_md["model"] == h3_ref2va
    assert h3_hybrid_md["minimax_h3_hybrid_base_model"] == h3_fl2va
    assert h3_hybrid_md["minimax_h3_hybrid_start_block"] == 20
    assert len(h3_hybrid_md["loras"]) == 1
    assert issubclass(MiniMaxH3DenoiseOutput, MetadataOutput)

    h3_plain_node = MiniMaxH3DenoiseInvocation.model_construct(
        transformer=MiniMaxH3TransformerField(
            transformer=h3_fl2va,
            loras=[LoRAField(lora=lora_shared, weight=0.75)],
            adaln_overlay=None,
        ),
        width=1344,
        height=768,
        num_frames="124",
        steps=50,
        seed=444,
        metadata=None,
    )
    h3_plain_md = h3_plain_node._build_metadata().root
    assert h3_plain_md["model"] == h3_fl2va
    assert "minimax_h3_hybrid_base_model" not in h3_plain_md


@pytest.mark.parametrize(
    ("wrapper_cls", "parent_cls"),
    [
        (DenoiseLatentsMetaInvocation, DenoiseLatentsInvocation),
        (FluxDenoiseLatentsMetaInvocation, FluxDenoiseInvocation),
        (ZImageDenoiseMetaInvocation, ZImageDenoiseInvocation),
        (AnimaDenoiseMetaInvocation, AnimaDenoiseInvocation),
    ],
)
def test_deprecated_meta_wrappers_delegate_to_parent(
    wrapper_cls: type[BaseInvocation],
    parent_cls: type[BaseInvocation],
) -> None:
    assert wrapper_cls.UIConfig.classification == Classification.Deprecated
    assert issubclass(wrapper_cls, parent_cls)

    parent_metadata = MetadataField.model_validate({"steps": 12, "seed": 999, "app_version": __version__})
    parent_output = LatentsMetaOutput(
        latents=LatentsField(latents_name="latents-1", seed=999),
        width=512,
        height=512,
        metadata=parent_metadata,
    )
    node = wrapper_cls.model_construct(vae=None, qwen3_encoder=None, metadata=None)
    with patch.object(parent_cls, "invoke", return_value=parent_output) as mock_super:
        result = node.invoke(SimpleNamespace())
        mock_super.assert_called_once()

    assert isinstance(result, LatentsMetaOutput)
    assert result.metadata.root["steps"] == 12
    assert result.metadata.root["seed"] == 999


def test_anima_denoise_meta_merges_optional_vae_and_encoder() -> None:
    vae_id = _make_model_id(key="anima-vae", base=BaseModelType.Anima, model_type=ModelType.VAE)
    enc_id = _make_model_id(
        key="anima-qwen3",
        base=BaseModelType.Any,
        model_type=ModelType.Qwen3Encoder,
        submodel_type=SubModelType.TextEncoder,
    )
    tok_id = _make_model_id(
        key="anima-qwen3-tok",
        base=BaseModelType.Any,
        model_type=ModelType.Qwen3Encoder,
        submodel_type=SubModelType.Tokenizer,
    )
    parent_output = LatentsOutput(
        latents=LatentsField(latents_name="anima-lat", seed=None),
        width=1024,
        height=1024,
    )
    node = AnimaDenoiseMetaInvocation.model_construct(
        latents=None,
        noise=None,
        denoise_mask=None,
        add_noise=True,
        denoising_start=0.0,
        denoising_end=1.0,
        width=1024,
        height=1024,
        steps=25,
        guidance_scale=4.5,
        scheduler="euler",
        transformer=SimpleNamespace(transformer="anima-tf", loras=[]),
        control_lllite=None,
        metadata=MetadataField.model_validate({"positive_prompt": "anime hero"}),
        seed=555,
        vae=VAEField(vae=vae_id),
        qwen3_encoder=Qwen3EncoderField(tokenizer=tok_id, text_encoder=enc_id, loras=[]),
    )
    with patch.object(AnimaDenoiseInvocation, "invoke", return_value=parent_output):
        result = node.invoke(SimpleNamespace())

    assert result.metadata.root["positive_prompt"] == "anime hero"
    assert result.metadata.root["vae"] == vae_id
    assert result.metadata.root["qwen3_encoder"] == enc_id
    assert result.metadata.root["seed"] == 555


def test_denoise_invoke_preserves_width_height_for_5d_and_16x_latents() -> None:
    import torch

    tf_id = _make_model_id(key="tf-1")
    ctx = SimpleNamespace(tensors=SimpleNamespace(save=lambda tensor: "saved-latents"))

    # 1. QwenImageDenoiseInvocation returns 5D latents (B, C, 1, H // 8, W // 8)
    qwen_node = QwenImageDenoiseInvocation.model_construct(
        transformer=TransformerField(transformer=tf_id, loras=[]),
        cfg_scale=4.0,
        width=1360,
        height=768,
        steps=20,
        denoising_start=0.0,
        denoising_end=1.0,
        seed=88,
        shift=None,
        vae=None,
        control=None,
        metadata=None,
    )
    with patch.object(QwenImageDenoiseInvocation, "_run_diffusion", return_value=torch.zeros(1, 16, 1, 96, 170)):
        qwen_out = qwen_node.invoke(ctx)
    assert qwen_out.width == 1360
    assert qwen_out.height == 768
    assert qwen_out.metadata.root["width"] == 1360
    assert qwen_out.metadata.root["height"] == 768

    # 2. Krea2DenoiseInvocation returns 5D latents (B, C, 1, H // 8, W // 8)
    krea_node = Krea2DenoiseInvocation.model_construct(
        transformer=TransformerField(transformer=tf_id, loras=[]),
        cfg_scale=1.0,
        width=1280,
        height=720,
        steps=8,
        denoising_start=0.0,
        denoising_end=1.0,
        seed=77,
        shift=None,
        style_reference=None,
        metadata=None,
    )
    with patch.object(Krea2DenoiseInvocation, "_run_diffusion", return_value=torch.zeros(1, 16, 1, 90, 160)):
        krea_out = krea_node.invoke(ctx)
    assert krea_out.width == 1280
    assert krea_out.height == 720
    assert krea_out.metadata.root["width"] == 1280
    assert krea_out.metadata.root["height"] == 720

    # 3. WanDenoiseInvocation with TI2V-5B 16x spatial compression (1, 48, H // 16, W // 16)
    wan_node = WanDenoiseInvocation.model_construct(
        transformer=WanTransformerField(transformer=tf_id, transformer_low_noise=None, loras=[], loras_low_noise=[]),
        guidance_scale=4.0,
        guidance_scale_low_noise=0.0,
        denoising_start=0.0,
        denoising_end=1.0,
        add_noise=True,
        width=1280,
        height=704,
        steps=40,
        seed=111,
        metadata=None,
    )
    with patch.object(WanDenoiseInvocation, "_run_diffusion", return_value=torch.zeros(1, 48, 44, 80)):
        wan_out = wan_node.invoke(ctx)
    assert wan_out.width == 1280
    assert wan_out.height == 704
    assert wan_out.metadata.root["width"] == 1280
    assert wan_out.metadata.root["height"] == 704

    # 4. LatentsMetaOutput.build fallback without explicit width/height uses shape[-1] and shape[-2]
    fallback_out = LatentsMetaOutput.build(
        latents_name="lat-5d",
        latents=torch.zeros(1, 16, 1, 96, 170),
    )
    assert fallback_out.width == 1360
    assert fallback_out.height == 768


def test_core_labels_order_and_alignment_with_typed_literals() -> None:
    from typing import get_args

    all_labels = get_args(CORE_LABELS)
    typed_literals = (
        CORE_LABELS_STRING,
        CORE_LABELS_INTEGER,
        CORE_LABELS_FLOAT,
        CORE_LABELS_BOOL,
        CORE_LABELS_SCHEDULER,
        CORE_LABELS_MODEL,
        CORE_LABELS_VAE,
    )
    assert all_labels[0] == CUSTOM_LABEL
    typed_union: set[str] = set()
    for lit in typed_literals:
        args = get_args(lit)
        assert args[0] == CUSTOM_LABEL
        typed_union.update(args)

    # Every label in CORE_LABELS must be backed by at least one typed CORE_LABELS_* literal, and vice versa
    assert set(all_labels) == typed_union


def test_metadata_invocation_stamps_metadata_version() -> None:
    node = MetadataInvocation(items=MetadataItemField(label="positive_prompt", value="a castle"))
    out = node.invoke(SimpleNamespace())
    assert out.metadata.root["positive_prompt"] == "a castle"
    assert out.metadata.root["app_version"] == __version__
    assert out.metadata.root["metadata_version"] == CORE_METADATA_VERSION


def test_generation_mode_inference_and_upstream_preservation() -> None:
    tf_id = _make_model_id(key="tf-1")
    tf_field = TransformerField(transformer=tf_id, loras=[])
    lat = LatentsField(latents_name="lat-1")
    mask = DenoiseMaskField(mask_name="mask-1")

    # 1. SD1/SD2 vs SDXL on DenoiseLatentsInvocation and TiledMultiDiffusionDenoiseLatents
    sd1_unet = UNetField(
        unet=_make_model_id(key="sd1", base=BaseModelType.StableDiffusion1, submodel_type=SubModelType.UNet),
        scheduler=_make_model_id(
            key="sd1-s", base=BaseModelType.StableDiffusion1, submodel_type=SubModelType.Scheduler
        ),
        loras=[],
    )
    sdxl_unet = UNetField(
        unet=_make_model_id(key="sdxl", base=BaseModelType.StableDiffusionXL, submodel_type=SubModelType.UNet),
        scheduler=_make_model_id(
            key="sdxl-s", base=BaseModelType.StableDiffusionXL, submodel_type=SubModelType.Scheduler
        ),
        loras=[],
    )
    sd_node = DenoiseLatentsInvocation.model_construct(
        unet=sd1_unet,
        latents=None,
        denoise_mask=None,
        noise=None,
        cfg_scale=7.5,
        steps=20,
        scheduler="euler",
        denoising_start=0.0,
        denoising_end=1.0,
        cfg_rescale_multiplier=0.0,
        control=None,
        ip_adapter=None,
        t2i_adapter=None,
        hidiffusion=False,
        hidiffusion_raunet=True,
        hidiffusion_window_attn=True,
        hidiffusion_t1_ratio=0.4,
        hidiffusion_t2_ratio=0.8,
        metadata=None,
    )
    assert sd_node._build_metadata(512, 512).root["generation_mode"] == "txt2img"
    assert sd_node.model_copy(update={"latents": lat})._build_metadata(512, 512).root["generation_mode"] == "img2img"
    assert (
        sd_node.model_copy(update={"latents": lat, "denoise_mask": mask})
        ._build_metadata(512, 512)
        .root["generation_mode"]
        == "inpaint"
    )
    assert (
        sd_node.model_copy(update={"unet": sdxl_unet})._build_metadata(1024, 1024).root["generation_mode"]
        == "sdxl_txt2img"
    )
    assert (
        sd_node.model_copy(update={"unet": sdxl_unet, "latents": lat})
        ._build_metadata(1024, 1024)
        .root["generation_mode"]
        == "sdxl_img2img"
    )
    assert (
        sd_node.model_copy(update={"unet": sdxl_unet, "latents": lat, "denoise_mask": mask})
        ._build_metadata(1024, 1024)
        .root["generation_mode"]
        == "sdxl_inpaint"
    )

    tiled_node = TiledMultiDiffusionDenoiseLatents.model_construct(
        unet=sdxl_unet,
        latents=lat,
        noise=None,
        cfg_scale=7.0,
        steps=20,
        scheduler="euler",
        denoising_start=0.2,
        denoising_end=1.0,
        cfg_rescale_multiplier=0.0,
        tile_width=1024,
        tile_height=1024,
        tile_overlap=128,
        control=None,
        metadata=None,
    )
    assert tiled_node._build_metadata(2048, 2048).root["generation_mode"] == "sdxl_img2img"

    # 2. Upstream generation_mode (e.g. outpaint) is preserved when already set
    upstream_outpaint = MetadataField.model_validate({"generation_mode": "flux_outpaint"})
    flux_node = FluxDenoiseInvocation.model_construct(
        latents=lat,
        denoise_mask=mask,
        noise=None,
        add_noise=True,
        denoising_start=0.0,
        denoising_end=1.0,
        width=1024,
        height=1024,
        num_steps=20,
        scheduler="euler",
        guidance=4.0,
        cfg_scale=1.0,
        cfg_scale_start_step=0,
        cfg_scale_end_step=-1,
        transformer=tf_field,
        control_lora=None,
        control=None,
        controlnet_vae=None,
        ip_adapter=None,
        seed=1,
        dype_preset="off",
        dype_scale=None,
        dype_exponent=None,
        metadata=None,
    )
    assert flux_node._build_metadata().root["generation_mode"] == "flux_inpaint"
    assert (
        flux_node.model_copy(update={"metadata": upstream_outpaint})._build_metadata().root["generation_mode"]
        == "flux_outpaint"
    )

    # 3. Video & specialized generation_mode inference (Wan Video, LTX-2, MiniMax H3)
    wan_tf = WanTransformerField(transformer=tf_id, transformer_low_noise=None, loras=[], loras_low_noise=[])
    wan_vid = WanVideoDenoiseInvocation.model_construct(
        transformer=wan_tf,
        ref_image=None,
        guidance_scale=5.0,
        guidance_scale_low_noise=0.0,
        width=832,
        height=480,
        num_frames=81,
        steps=40,
        seed=1,
        metadata=None,
    )
    assert wan_vid._build_metadata().root["generation_mode"] == "wan_t2v"
    assert (
        wan_vid.model_copy(update={"ref_image": SimpleNamespace()})._build_metadata().root["generation_mode"]
        == "wan_i2v"
    )

    ltx_node = LTX2DenoiseInvocation.model_construct(
        transformer=LTX2TransformerField(transformer=tf_id, loras=[]),
        width=1248,
        height=704,
        num_frames=121,
        fps=24.0,
        steps=30,
        cfg_scale=3.0,
        audio_cfg_scale=7.0,
        stg_scale=1.0,
        modality_scale=3.0,
        guidance_rescale=0.7,
        schedule="dev",
        seed=1,
        latents=None,
        noise_scale=0.5,
        video_conditioning=None,
        keyframe_conditioning=None,
        audio_conditioning=None,
        full_video_conditioning=None,
        metadata=None,
    )
    assert ltx_node._build_metadata().root["generation_mode"] == "ltx2_t2v"
    assert (
        ltx_node.model_copy(update={"video_conditioning": SimpleNamespace()})._build_metadata().root["generation_mode"]
        == "ltx2_i2v"
    )
    assert (
        ltx_node.model_copy(update={"keyframe_conditioning": SimpleNamespace()})
        ._build_metadata()
        .root["generation_mode"]
        == "ltx2_lf2v"
    )
    assert (
        ltx_node.model_copy(
            update={"video_conditioning": SimpleNamespace(), "keyframe_conditioning": SimpleNamespace()}
        )
        ._build_metadata()
        .root["generation_mode"]
        == "ltx2_flf2v"
    )
    assert (
        ltx_node.model_copy(update={"audio_conditioning": SimpleNamespace()})._build_metadata().root["generation_mode"]
        == "ltx2_a2v"
    )
    assert (
        ltx_node.model_copy(update={"full_video_conditioning": SimpleNamespace()})
        ._build_metadata()
        .root["generation_mode"]
        == "ltx2_v2a"
    )

    h3_node = MiniMaxH3DenoiseInvocation.model_construct(
        transformer=MiniMaxH3TransformerField(transformer=tf_id, loras=[], adaln_overlay=None),
        width=1344,
        height=768,
        num_frames="124",
        steps=50,
        seed=1,
        frame_conditioning=None,
        reference_conditioning=None,
        metadata=None,
    )
    assert h3_node._build_metadata().root["generation_mode"] == "minimax_h3_t2v"
    assert (
        h3_node.model_copy(update={"frame_conditioning": SimpleNamespace()})._build_metadata().root["generation_mode"]
        == "minimax_h3_i2v"
    )
    assert (
        h3_node.model_copy(update={"reference_conditioning": SimpleNamespace()})
        ._build_metadata()
        .root["generation_mode"]
        == "minimax_h3_ref2v"
    )
    assert (
        h3_node.model_copy(
            update={"reference_conditioning": SimpleNamespace(), "frame_conditioning": SimpleNamespace()}
        )
        ._build_metadata()
        .root["generation_mode"]
        == "minimax_h3_ref2v_frames"
    )
    assert (
        h3_node.model_copy(update={"num_frames": "5"})._build_metadata().root["generation_mode"] == "minimax_h3_txt2img"
    )


def test_ref_images_serialization_and_metadata_to_adapters_multi_format() -> None:
    ipa_model = _make_model_id(
        key="ipa-key-1", name="ipa-sdxl", base=BaseModelType.StableDiffusionXL, model_type=ModelType.IPAdapter
    )
    enc_model = _make_model_id(
        key="enc-key-1",
        name="clip-vit-large-patch14",
        base=BaseModelType.Any,
        model_type=ModelType.CLIPVision,
    )
    ctrl_model = _make_model_id(
        key="ctrl-key-1",
        name="cn-canny",
        base=BaseModelType.StableDiffusion1,
        model_type=ModelType.ControlNet,
    )
    t2i_model = _make_model_id(
        key="t2i-key-1",
        name="t2i-canny",
        base=BaseModelType.StableDiffusion1,
        model_type=ModelType.T2IAdapter,
    )
    ipa_field = IPAdapterField(
        image=ImageField(image_name="ref-1.png"),
        ip_adapter_model=ipa_model,
        image_encoder_model=enc_model,
        weight=0.75,
        method="style_precise",
        begin_step_percent=0.1,
        end_step_percent=0.9,
    )

    from pydantic import ConfigDict

    from invokeai.backend.model_manager.configs.ip_adapter import IPAdapter_Checkpoint_Config_Base

    class _MockIPAConfig(IPAdapter_Checkpoint_Config_Base):
        model_config = ConfigDict(extra="allow")

    mock_ctx = SimpleNamespace(
        images=SimpleNamespace(get_dto=lambda name: SimpleNamespace(width=640, height=480)),
        models=SimpleNamespace(
            exists=lambda key: key in {"ipa-key-1", "enc-key-1", "ctrl-key-1", "t2i-key-1"},
            get_config=lambda key: {
                "ipa-key-1": _MockIPAConfig.model_validate(
                    {
                        "key": "ipa-key-1",
                        "hash": ipa_model.hash,
                        "name": ipa_model.name,
                        "base": ipa_model.base,
                        "type": ModelType.IPAdapter,
                    }
                ),
                "ctrl-key-1": SimpleNamespace(
                    key="ctrl-key-1",
                    hash=ctrl_model.hash,
                    name=ctrl_model.name,
                    base=ctrl_model.base,
                    type=ModelType.ControlNet,
                ),
                "t2i-key-1": SimpleNamespace(
                    key="t2i-key-1",
                    hash=t2i_model.hash,
                    name=t2i_model.name,
                    base=t2i_model.base,
                    type=ModelType.T2IAdapter,
                ),
            }[key],
            search_by_attrs=lambda **kwargs: [
                SimpleNamespace(
                    key="enc-key-1",
                    hash=enc_model.hash,
                    name=kwargs.get("name", enc_model.name),
                    base=BaseModelType.Any,
                    type=ModelType.CLIPVision,
                )
            ],
        ),
    )

    refs = serialize_ip_adapter_ref_images(ipa_field, context=mock_ctx, default_width=1024, default_height=1024)
    assert len(refs) == 1
    assert refs[0]["id"] == "ip_adapter_1"
    assert refs[0]["isEnabled"] is True
    cfg = refs[0]["config"]
    assert cfg["type"] == "ip_adapter"
    assert cfg["image"]["original"]["image"] == {"image_name": "ref-1.png", "width": 640, "height": 480}
    assert cfg["model"]["key"] == "ipa-key-1"
    assert cfg["model"]["type"] == "ip_adapter"
    assert cfg["clipVisionModel"] == "ViT-L"
    assert cfg["method"] == "style_precise"
    assert cfg["weight"] == 0.75
    assert cfg["beginEndStepPct"] == [0.1, 0.9]

    # Authoritative replace: executing denoise ref_images replaces upstream ref_images
    flux_ref = {
        "id": "kontext_1",
        "isEnabled": True,
        "config": {
            "type": "flux_kontext",
            "image": {"original": {"image": {"image_name": "kontext.png", "width": 1024, "height": 1024}}},
            "model": {"key": "flux-kontext", "type": "main"},
        },
    }
    existing_md = MetadataField.model_validate({"ref_images": [flux_ref, refs[0]]})
    merged_md = build_denoise_metadata(existing_md, {"ref_images": refs})
    assert len(merged_md.root["ref_images"]) == 1
    assert merged_md.root["ref_images"] == refs

    # MetadataToIPAdaptersInvocation: Format 1 (v7 ref_images)
    md_to_ipa_v7 = MetadataToIPAdaptersInvocation.model_construct(
        metadata=MetadataField.model_validate({"ref_images": refs}),
        ip_adapter_list=None,
    )
    out_v7 = md_to_ipa_v7.invoke(mock_ctx)
    assert isinstance(out_v7.ip_adapter_list, list)
    assert len(out_v7.ip_adapter_list) == 1
    assert out_v7.ip_adapter_list[0].image.image_name == "ref-1.png"
    assert out_v7.ip_adapter_list[0].weight == 0.75
    assert out_v7.ip_adapter_list[0].method == "style_precise"
    assert out_v7.ip_adapter_list[0].begin_step_percent == 0.1
    assert out_v7.ip_adapter_list[0].end_step_percent == 0.9

    # MetadataToIPAdaptersInvocation: Format 2 (v5 canvas_v2_metadata.referenceImages.entities)
    v5_md = MetadataField.model_validate(
        {
            "canvas_v2_metadata": {
                "referenceImages": {
                    "entities": [
                        {
                            "id": "ref-v5",
                            "isEnabled": True,
                            "ipAdapter": {
                                "image": {"original": {"image": {"image_name": "v5-ref.png"}}},
                                "model": {"key": "ipa-key-1"},
                                "clipVisionModel": "ViT-L",
                                "method": "composition",
                                "weight": 0.6,
                                "beginEndStepPct": [0.2, 0.8],
                            },
                        }
                    ]
                }
            }
        }
    )
    out_v5 = MetadataToIPAdaptersInvocation.model_construct(metadata=v5_md, ip_adapter_list=None).invoke(mock_ctx)
    assert len(out_v5.ip_adapter_list) == 1
    assert out_v5.ip_adapter_list[0].image.image_name == "v5-ref.png"
    assert out_v5.ip_adapter_list[0].method == "composition"
    assert out_v5.ip_adapter_list[0].weight == 0.6

    # MetadataToIPAdaptersInvocation: Format 2b (v5 canvas_v2_metadata.referenceImages as direct list)
    v5_list_md = MetadataField.model_validate(
        {
            "canvas_v2_metadata": {
                "referenceImages": [
                    {
                        "id": "ref-v5-list",
                        "isEnabled": True,
                        "ipAdapter": {
                            "image": {"original": {"image": {"image_name": "v5-list-ref.png"}}},
                            "model": {"key": "ipa-key-1"},
                            "clipVisionModel": "ViT-L",
                            "method": "style",
                            "weight": 0.45,
                            "beginEndStepPct": [0.1, 0.9],
                        },
                    }
                ]
            }
        }
    )
    out_v5_list = MetadataToIPAdaptersInvocation.model_construct(metadata=v5_list_md, ip_adapter_list=None).invoke(
        mock_ctx
    )
    assert len(out_v5_list.ip_adapter_list) == 1
    assert out_v5_list.ip_adapter_list[0].image.image_name == "v5-list-ref.png"
    assert out_v5_list.ip_adapter_list[0].method == "style"
    assert out_v5_list.ip_adapter_list[0].weight == 0.45

    # MetadataToControlnetsInvocation & MetadataToT2IAdaptersInvocation: safe defaults, control_layers & v5 fallback
    cn_md = MetadataField.model_validate(
        {
            "controlnets": [
                {"control_model": {"key": "ctrl-key-1"}, "weight": 0.8},  # skipped (no image)
                {"image_name": "z-ctrl.png", "control_model": {"key": "ctrl-key-1"}, "weight": 0.55},
            ]
        }
    )
    out_cn = MetadataToControlnetsInvocation.model_construct(metadata=cn_md, control_list=None).invoke(mock_ctx)
    assert len(out_cn.control_list) == 1
    assert out_cn.control_list[0].image.image_name == "z-ctrl.png"
    assert out_cn.control_list[0].control_weight == 0.55
    assert out_cn.control_list[0].control_mode == "balanced"
    assert out_cn.control_list[0].resize_mode == "just_resize"

    # control_layers fallback for both controlnet and t2i_adapter (PR #10127 compatibility)
    control_layers_md = MetadataField.model_validate(
        {
            "control_layers": [
                {
                    "type": "controlnet",
                    "processed_image": {"image_name": "cl-cn-proc.png"},
                    "control_model": {"key": "ctrl-key-1"},
                    "weight": 0.65,
                    "begin_step_percent": 0.05,
                    "end_step_percent": 0.95,
                    "control_mode": "more_prompt",
                    "resize_mode": "crop_resize",
                },
                {
                    "type": "t2i_adapter",
                    "image": {"image_name": "cl-t2i.png"},
                    "t2i_adapter_model": {"key": "t2i-key-1"},
                    "weight": 0.7,
                    "begin_step_percent": 0.1,
                    "end_step_percent": 0.8,
                    "resize_mode": "fill_resize",
                },
            ]
        }
    )
    out_cl_cn = MetadataToControlnetsInvocation.model_construct(metadata=control_layers_md, control_list=None).invoke(
        mock_ctx
    )
    assert len(out_cl_cn.control_list) == 1
    assert out_cl_cn.control_list[0].image.image_name == "cl-cn-proc.png"
    assert out_cl_cn.control_list[0].control_weight == 0.65
    assert out_cl_cn.control_list[0].begin_step_percent == 0.05
    assert out_cl_cn.control_list[0].end_step_percent == 0.95
    assert out_cl_cn.control_list[0].control_mode == "more_prompt"
    assert out_cl_cn.control_list[0].resize_mode == "crop_resize"

    out_cl_t2i = MetadataToT2IAdaptersInvocation.model_construct(
        metadata=control_layers_md, t2i_adapter_list=None
    ).invoke(mock_ctx)
    assert len(out_cl_t2i.t2i_adapter_list) == 1
    assert out_cl_t2i.t2i_adapter_list[0].image.image_name == "cl-t2i.png"
    assert out_cl_t2i.t2i_adapter_list[0].weight == 0.7
    assert out_cl_t2i.t2i_adapter_list[0].begin_step_percent == 0.1
    assert out_cl_t2i.t2i_adapter_list[0].end_step_percent == 0.8
    assert out_cl_t2i.t2i_adapter_list[0].resize_mode == "fill_resize"

    t2i_v5_md = MetadataField.model_validate(
        {
            "canvas_v2_metadata": {
                "controlLayers": {
                    "entities": [
                        {
                            "id": "cl-1",
                            "isEnabled": True,
                            "controlAdapter": {
                                "type": "t2i_adapter",
                                "model": {"key": "t2i-key-1"},
                                "weight": 0.85,
                                "beginEndStepPct": [0.0, 0.75],
                            },
                            "objects": [{"type": "image", "image": {"image_name": "t2i-v5.png"}}],
                        }
                    ]
                }
            }
        }
    )
    out_t2i = MetadataToT2IAdaptersInvocation.model_construct(metadata=t2i_v5_md, t2i_adapter_list=None).invoke(
        mock_ctx
    )
    assert len(out_t2i.t2i_adapter_list) == 1
    assert out_t2i.t2i_adapter_list[0].image.image_name == "t2i-v5.png"
    assert out_t2i.t2i_adapter_list[0].weight == 0.85
    assert out_t2i.t2i_adapter_list[0].end_step_percent == 0.75

    # Missing/uninstalled models and non-SD models (e.g. FLUX ControlNet / FLUX IP-Adapter) are safely skipped
    flux_ipa_model = _make_model_id(
        key="flux-ipa-1", name="flux-ipa", base=BaseModelType.Flux, model_type=ModelType.IPAdapter
    )
    flux_ctrl_model = _make_model_id(
        key="flux-ctrl-1", name="flux-cn", base=BaseModelType.Flux, model_type=ModelType.ControlNet
    )
    flux_t2i_model = _make_model_id(
        key="flux-t2i-1", name="flux-t2i", base=BaseModelType.Flux, model_type=ModelType.T2IAdapter
    )
    mixed_ctx = SimpleNamespace(
        images=mock_ctx.images,
        models=SimpleNamespace(
            exists=lambda key: key
            in {"ipa-key-1", "enc-key-1", "ctrl-key-1", "t2i-key-1", "flux-ipa-1", "flux-ctrl-1", "flux-t2i-1"},
            get_config=lambda key: {
                "ipa-key-1": mock_ctx.models.get_config("ipa-key-1"),
                "ctrl-key-1": mock_ctx.models.get_config("ctrl-key-1"),
                "t2i-key-1": mock_ctx.models.get_config("t2i-key-1"),
                "flux-ipa-1": _MockIPAConfig.model_validate(
                    {
                        "key": "flux-ipa-1",
                        "hash": flux_ipa_model.hash,
                        "name": flux_ipa_model.name,
                        "base": BaseModelType.Flux,
                        "type": ModelType.IPAdapter,
                    }
                ),
                "flux-ctrl-1": SimpleNamespace(
                    key="flux-ctrl-1",
                    hash=flux_ctrl_model.hash,
                    name=flux_ctrl_model.name,
                    base=BaseModelType.Flux,
                    type=ModelType.ControlNet,
                ),
                "flux-t2i-1": SimpleNamespace(
                    key="flux-t2i-1",
                    hash=flux_t2i_model.hash,
                    name=flux_t2i_model.name,
                    base=BaseModelType.Flux,
                    type=ModelType.T2IAdapter,
                ),
            }[key],
            search_by_attrs=lambda **kwargs: (
                mock_ctx.models.search_by_attrs(**kwargs) if kwargs.get("type") == ModelType.CLIPVision else []
            ),
        ),
    )

    mixed_cn_md = MetadataField.model_validate(
        {
            "controlnets": [
                {"image": {"image_name": "missing.png"}, "control_model": {"key": "uninstalled-ctrl"}},
                {"image": {"image_name": "flux-cn.png"}, "control_model": {"key": "flux-ctrl-1"}},
                {"image": {"image_name": "sd-cn.png"}, "control_model": {"key": "ctrl-key-1"}},
            ]
        }
    )
    out_mixed_cn = MetadataToControlnetsInvocation.model_construct(metadata=mixed_cn_md, control_list=None).invoke(
        mixed_ctx
    )
    assert len(out_mixed_cn.control_list) == 1
    assert out_mixed_cn.control_list[0].image.image_name == "sd-cn.png"

    mixed_ipa_md = MetadataField.model_validate(
        {
            "ipAdapters": [
                {"image": {"image_name": "missing-ipa.png"}, "ip_adapter_model": {"key": "uninstalled-ipa"}},
                {"image": {"image_name": "flux-ipa.png"}, "ip_adapter_model": {"key": "flux-ipa-1"}},
                {"image": {"image_name": "sdxl-ipa.png"}, "ip_adapter_model": {"key": "ipa-key-1"}},
            ]
        }
    )
    out_mixed_ipa = MetadataToIPAdaptersInvocation.model_construct(metadata=mixed_ipa_md, ip_adapter_list=None).invoke(
        mixed_ctx
    )
    assert len(out_mixed_ipa.ip_adapter_list) == 1
    assert out_mixed_ipa.ip_adapter_list[0].image.image_name == "sdxl-ipa.png"

    mixed_t2i_md = MetadataField.model_validate(
        {
            "t2iAdapters": [
                {"image": {"image_name": "missing-t2i.png"}, "t2i_adapter_model": {"key": "uninstalled-t2i"}},
                {"image": {"image_name": "flux-t2i.png"}, "t2i_adapter_model": {"key": "flux-t2i-1"}},
                {"image": {"image_name": "sd-t2i.png"}, "t2i_adapter_model": {"key": "t2i-key-1"}},
            ]
        }
    )
    out_mixed_t2i = MetadataToT2IAdaptersInvocation.model_construct(
        metadata=mixed_t2i_md, t2i_adapter_list=None
    ).invoke(mixed_ctx)
    assert len(out_mixed_t2i.t2i_adapter_list) == 1
    assert out_mixed_t2i.t2i_adapter_list[0].image.image_name == "sd-t2i.png"


def test_metadata_item_linked_unwraps_submodel_fields_and_does_not_mutate_input() -> None:
    from invokeai.app.invocations.metadata import MetadataItemInvocation, unwrap_metadata_value
    from invokeai.app.invocations.metadata_linked import MetadataItemLinkedInvocation
    from invokeai.app.invocations.model import CLIPField, Qwen3VLEncoderField

    ctx = SimpleNamespace()
    tok_id = _make_model_id(
        key="qwen3-vl-tok",
        name="Qwen3-VL-Tokenizer",
        base=BaseModelType.Any,
        model_type=ModelType.Qwen3Encoder,
        submodel_type=SubModelType.Tokenizer,
    )
    enc_id = _make_model_id(
        key="qwen3-vl-key",
        name="Qwen3-VL-4B",
        base=BaseModelType.Any,
        model_type=ModelType.Qwen3Encoder,
        submodel_type=SubModelType.TextEncoder,
    )
    vae_id = _make_model_id(
        key="vae-key",
        name="FLUX.2-VAE",
        base=BaseModelType.Flux2,
        model_type=ModelType.VAE,
        submodel_type=SubModelType.VAE,
    )
    clip_id = _make_model_id(
        key="clip-key",
        name="CLIP-L",
        base=BaseModelType.Any,
        model_type=ModelType.CLIPEmbed,
        submodel_type=SubModelType.TextEncoder,
    )

    # 1. Qwen3VLEncoderField instance & deserialized dict
    qwen_field = Qwen3VLEncoderField(tokenizer=tok_id, text_encoder=enc_id, loras=[])
    qwen_dict = qwen_field.model_dump()

    upstream = MetadataField.model_validate({"positive_prompt": "astronaut"})
    node_from_dict = MetadataItemLinkedInvocation.model_validate(
        {
            "id": "meta-qwen-dict",
            "type": "metadata_item_linked",
            "metadata": upstream.model_dump(),
            "label": "qwen3_vl_encoder",
            "value": qwen_dict,
        }
    )
    out_from_dict = node_from_dict.invoke(ctx)
    assert out_from_dict.metadata.root["qwen3_vl_encoder"]["key"] == "qwen3-vl-key"
    assert "tokenizer" not in out_from_dict.metadata.root["qwen3_vl_encoder"]

    # Input MetadataField.root must not be mutated in place
    original_root = {"positive_prompt": "astronaut"}
    in_meta = MetadataField.model_validate(dict(original_root))
    node_from_instance = MetadataItemLinkedInvocation.model_construct(
        metadata=in_meta,
        label="qwen3_vl_encoder",
        custom_label=None,
        value=qwen_field,
    )
    out_from_instance = node_from_instance.invoke(ctx)
    assert in_meta.root == original_root
    assert "qwen3_vl_encoder" not in in_meta.root
    assert out_from_instance.metadata.root["qwen3_vl_encoder"] == enc_id

    # 2. VAEField instance & deserialized dict
    vae_field = VAEField(vae=vae_id)
    vae_dict = vae_field.model_dump()
    out_vae_dict = MetadataItemLinkedInvocation.model_validate(
        {
            "id": "meta-vae-dict",
            "type": "metadata_item_linked",
            "label": "vae",
            "value": vae_dict,
        }
    ).invoke(ctx)
    assert out_vae_dict.metadata.root["vae"]["key"] == "vae-key"
    assert "seamless_axes" not in out_vae_dict.metadata.root["vae"]

    out_vae_inst = MetadataItemLinkedInvocation.model_construct(
        metadata=None,
        label="vae",
        custom_label=None,
        value=vae_field,
    ).invoke(ctx)
    assert out_vae_inst.metadata.root["vae"] == vae_id

    # 3. CLIPField deserialized dict & MetadataItemInvocation unwrapping
    clip_field = CLIPField(tokenizer=tok_id, text_encoder=clip_id, loras=[], skipped_layers=0)
    clip_dict = clip_field.model_dump()
    out_clip_dict = MetadataItemLinkedInvocation.model_validate(
        {
            "id": "meta-clip-dict",
            "type": "metadata_item_linked",
            "label": "clip_embed_model",
            "value": clip_dict,
        }
    ).invoke(ctx)
    assert out_clip_dict.metadata.root["clip_embed_model"]["key"] == "clip-key"
    assert "tokenizer" not in out_clip_dict.metadata.root["clip_embed_model"]

    item_out = MetadataItemInvocation(label="qwen3_vl_encoder", value=qwen_dict).invoke(ctx)
    assert item_out.item.value["key"] == "qwen3-vl-key"
    assert unwrap_metadata_value({"image_name": "img.png"}) == {"image_name": "img.png"}

    # 4. Optional upstream output port resolving to None (e.g. anima_model_loader.qwen3_5_encoder on Anima 2B)
    none_node = MetadataItemLinkedInvocation.model_validate(
        {
            "id": "meta-optional-none",
            "type": "metadata_item_linked",
            "metadata": {"positive_prompt": "astronaut", "qwen3_encoder": enc_id.model_dump()},
            "label": "qwen3_5_encoder",
            "value": None,
        }
    )
    none_node._validate_invoke_fields()
    none_out = none_node.invoke(ctx)
    assert none_out.metadata.root["positive_prompt"] == "astronaut"
    assert none_out.metadata.root["qwen3_encoder"]["key"] == "qwen3-vl-key"
    assert "qwen3_5_encoder" not in none_out.metadata.root


def test_ip_adapter_weight_schedules_and_mask_roundtrip() -> None:
    """Task 1 & 2: IP-Adapter list weights [0.8, 0.4, 0.2] and mask=ImageField round-trip."""
    ipa_model = _make_model_id(key="ipa-sdxl-1", base=BaseModelType.StableDiffusionXL, model_type=ModelType.IPAdapter)
    enc_model = _make_model_id(key="enc-sdxl-1", base=BaseModelType.StableDiffusionXL, model_type=ModelType.CLIPVision)

    from pydantic import ConfigDict

    from invokeai.backend.model_manager.configs.ip_adapter import IPAdapter_Checkpoint_Config_Base

    class _MockIPAConfig(IPAdapter_Checkpoint_Config_Base):
        model_config = ConfigDict(extra="allow")

    def _get_config(key: str):
        if key == "ipa-sdxl-1":
            return _MockIPAConfig.model_validate(
                {
                    "key": ipa_model.key,
                    "hash": ipa_model.hash,
                    "name": ipa_model.name,
                    "base": ipa_model.base,
                    "type": ipa_model.type,
                    "image_encoder_model_id": "enc-sdxl-1",
                }
            )
        return SimpleNamespace(
            key=enc_model.key,
            hash=enc_model.hash,
            name=enc_model.name,
            base=enc_model.base,
            type=enc_model.type,
            image_encoder_model_id="",
        )

    mock_ctx = SimpleNamespace(
        models=SimpleNamespace(
            get_config=_get_config,
            exists=lambda key: True,
            search_by_attrs=lambda **kwargs: [
                SimpleNamespace(
                    key=enc_model.key,
                    hash=enc_model.hash,
                    name=kwargs.get("name", enc_model.name),
                    base=BaseModelType.Any,
                    type=ModelType.CLIPVision,
                )
            ],
        ),
        images=SimpleNamespace(get_dto=lambda name: SimpleNamespace(width=1024, height=768)),
    )

    weight_schedule = [0.8, 0.4, 0.2]
    mask_field = TensorField(tensor_name="test_mask_tensor")
    ipa_field = IPAdapterField(
        image=ImageField(image_name="test_ref.png"),
        ip_adapter_model=ipa_model,
        image_encoder_model=enc_model,
        weight=weight_schedule,
        method="style",
        begin_step_percent=0.15,
        end_step_percent=0.85,
        mask=mask_field,
    )

    refs = serialize_ip_adapter_ref_images(ipa_field, context=mock_ctx, default_width=1024, default_height=768)
    assert len(refs) == 1
    cfg = refs[0]["config"]
    assert cfg["weight"] == weight_schedule
    # Ephemeral tensor masks must not be serialized into metadata
    assert "mask" not in cfg
    assert cfg["image"]["original"]["image"]["width"] == 1024
    assert cfg["image"]["original"]["image"]["height"] == 768

    md = MetadataField.model_validate({"ref_images": refs})
    out = MetadataToIPAdaptersInvocation.model_construct(metadata=md, ip_adapter_list=None).invoke(mock_ctx)
    assert isinstance(out.ip_adapter_list, list)
    assert len(out.ip_adapter_list) == 1
    rec = out.ip_adapter_list[0]
    assert rec.weight == weight_schedule
    assert rec.mask is None
    assert rec.method == "style"
    assert rec.begin_step_percent == 0.15
    assert rec.end_step_percent == 0.85


def test_flux_control_lora_excluded_from_loras() -> None:
    """Task 4: Flux control_lora is excluded from updates['loras']."""
    tf_id = _make_model_id(key="flux-tf", base=BaseModelType.Flux)
    ctrl_lora_id = _make_model_id(key="flux-ctrl-lora", base=BaseModelType.Flux, model_type=ModelType.ControlLoRa)

    flux_node = FluxDenoiseInvocation.model_construct(
        transformer=TransformerField(transformer=tf_id, loras=[]),
        control_lora=ControlLoRAField(lora=ctrl_lora_id, weight=0.85, img=ImageField(image_name="ctrl.png")),
        control=None,
        controlnet_vae=None,
        ip_adapter=None,
        latents=None,
        noise=None,
        add_noise=True,
        denoising_start=0.0,
        denoising_end=1.0,
        width=1024,
        height=1024,
        num_steps=20,
        guidance=3.5,
        cfg_scale=1.0,
        cfg_scale_start_step=0,
        cfg_scale_end_step=20,
        seed=42,
        dype_preset="none",
        dype_scale=None,
        dype_exponent=None,
        metadata=None,
    )
    md = flux_node._build_metadata().root
    assert md["loras"] == []


def test_chained_denoise_parameter_isolation() -> None:
    """Task 5: Chained denoise pass where upstream has LoRAs and downstream has no LoRAs clears LoRAs."""
    lora_id = _make_model_id(key="sdxl-lora", base=BaseModelType.StableDiffusionXL, model_type=ModelType.LoRA)
    unet_id = _make_model_id(key="sdxl-unet", base=BaseModelType.StableDiffusionXL, model_type=ModelType.Main)

    upstream_pass = DenoiseLatentsInvocation.model_construct(
        unet=UNetField.model_construct(unet=unet_id, loras=[LoRAField(lora=lora_id, weight=0.75)]),
        control=None,
        ip_adapter=None,
        t2i_adapter=None,
        steps=20,
        cfg_scale=7.5,
        denoising_start=0.0,
        denoising_end=1.0,
        scheduler="euler",
        cfg_rescale_multiplier=0.0,
        hidiffusion=False,
        hidiffusion_raunet=True,
        hidiffusion_window_attn=True,
        hidiffusion_auto_ratios=True,
        hidiffusion_t1_ratio=0.0,
        hidiffusion_t2_ratio=0.0,
        noise=None,
        latents=None,
        denoise_mask=None,
        metadata=None,
    )
    upstream_md = upstream_pass._build_metadata(width=1024, height=1024)
    assert len(upstream_md.root["loras"]) == 1

    downstream_pass = DenoiseLatentsInvocation.model_construct(
        unet=UNetField.model_construct(unet=unet_id, loras=[]),
        control=None,
        ip_adapter=None,
        t2i_adapter=None,
        steps=10,
        cfg_scale=5.0,
        denoising_start=0.5,
        denoising_end=1.0,
        scheduler="euler",
        cfg_rescale_multiplier=0.0,
        hidiffusion=False,
        hidiffusion_raunet=True,
        hidiffusion_window_attn=True,
        hidiffusion_auto_ratios=True,
        hidiffusion_t1_ratio=0.0,
        hidiffusion_t2_ratio=0.0,
        noise=None,
        latents=None,
        denoise_mask=None,
        metadata=upstream_md,
    )
    downstream_md = downstream_pass._build_metadata(width=1024, height=1024)
    assert downstream_md.root["loras"] == []
    assert downstream_md.root["controlnets"] == []
    assert downstream_md.root["ref_images"] == []
    assert downstream_md.root["t2iAdapters"] == []


def test_chained_reference_images_authoritative_replace() -> None:
    """Task 6: Chained denoise passes replace upstream reference images without collisions."""
    mock_ctx = SimpleNamespace(
        models=SimpleNamespace(get_config=lambda key: SimpleNamespace(base="sdxl", image_encoder_model_id="sdxl_enc")),
        images=SimpleNamespace(get_dto=lambda name: SimpleNamespace(width=1024, height=1024)),
    )
    ipa_id = _make_model_id(key="ipa-1", base=BaseModelType.StableDiffusionXL, model_type=ModelType.IPAdapter)
    ipa_1 = IPAdapterField(
        image=ImageField(image_name="ref_1.png"),
        ip_adapter_model=ipa_id,
        image_encoder_model=ipa_id,
        weight=0.9,
    )
    ipa_2 = IPAdapterField(
        image=ImageField(image_name="ref_2.png"),
        ip_adapter_model=ipa_id,
        image_encoder_model=ipa_id,
        weight=0.4,
    )

    refs_1 = serialize_ip_adapter_ref_images(ipa_1, context=mock_ctx, default_width=1024, default_height=1024)
    assert refs_1[0]["id"] == "ip_adapter_1"
    md_pass_1 = build_denoise_metadata(None, {"ref_images": refs_1})
    assert len(md_pass_1.root["ref_images"]) == 1
    assert md_pass_1.root["ref_images"][0]["config"]["image"]["original"]["image"]["image_name"] == "ref_1.png"

    refs_2 = serialize_ip_adapter_ref_images(ipa_2, context=mock_ctx, default_width=1024, default_height=1024)
    assert refs_2[0]["id"] == "ip_adapter_1"
    md_pass_2 = build_denoise_metadata(md_pass_1, {"ref_images": refs_2})
    assert len(md_pass_2.root["ref_images"]) == 1
    assert md_pass_2.root["ref_images"][0]["id"] == "ip_adapter_1"
    assert md_pass_2.root["ref_images"][0]["config"]["image"]["original"]["image"]["image_name"] == "ref_2.png"

    md_pass_3 = build_denoise_metadata(md_pass_2, {"ref_images": []})
    assert md_pass_3.root["ref_images"] == []


def test_anima_inpaint_adapter_stamped_in_metadata() -> None:
    """Task 7: Anima inpaint denoise stamps anima_inpaint_adapter and anima_inpaint_adapter_weight."""
    tf_id = _make_model_id(key="anima-tf", base=BaseModelType.Anima)
    adapter_id = _make_model_id(key="anima-inpaint-adapter", base=BaseModelType.Anima, model_type=ModelType.ControlLoRa)

    lllite_field = AnimaLLLiteField(
        image_name="init.png",
        mask_name="mask.png",
        control_model=adapter_id,
        weight=0.75,
    )

    anima_inpaint = AnimaDenoiseInvocation.model_construct(
        transformer=TransformerField(transformer=tf_id, loras=[]),
        control_lllite=lllite_field,
        ip_adapter=None,
        denoise_mask=DenoiseMaskField(mask_name="mask.png"),
        latents=LatentsField(latents_name="init_lat"),
        noise=None,
        add_noise=False,
        width=1024,
        height=1024,
        steps=25,
        guidance_scale=4.0,
        scheduler="euler",
        denoising_start=0.0,
        denoising_end=1.0,
        seed=123,
        metadata=None,
    )
    md = anima_inpaint._build_metadata().root
    assert md["generation_mode"] == "anima_inpaint"
    assert md["anima_inpaint_adapter"] == adapter_id
    assert md["anima_inpaint_adapter_weight"] == 0.75


def test_metadata_item_unconnected_validation_and_metadata_version_defense() -> None:
    """Task 8: MetadataItemInvocation rejects truly unconnected inputs, and metadata_version is preserved."""
    # 1. Truly unconnected MetadataItemInvocation raises MissingInputException
    unconnected_item = MetadataItemInvocation.model_validate({"id": "item-unconnected", "label": "test_label"})
    with pytest.raises(MissingInputException):
        unconnected_item._validate_invoke_fields()

    # Connected but evaluating to None passes validation
    connected_none_item = MetadataItemInvocation.model_validate(
        {"id": "item-connected-none", "label": "test_label", "value": None}
    )
    connected_none_item._validate_invoke_fields()

    # 2. Truly unconnected MetadataItemLinkedInvocation raises MissingInputException
    unconnected_linked = MetadataItemLinkedInvocation.model_validate(
        {"id": "linked-unconnected", "label": "positive_prompt"}
    )
    with pytest.raises(MissingInputException):
        unconnected_linked._validate_invoke_fields()

    # 3. Existing metadata_version is preserved in build_denoise_metadata
    upstream_md = MetadataField.model_validate({"metadata_version": "0.9.0", "steps": 20})
    merged = build_denoise_metadata(upstream_md, {"steps": 30})
    assert merged.root["metadata_version"] == "0.9.0"
    assert merged.root["steps"] == 30


def test_minimax_h3_generation_mode_inspection() -> None:
    """Task 8: MiniMax H3 denoise inspects keyframe_anchors for flf2v, lf2v, i2v, and extend_video."""
    tf_id = _make_model_id(key="minimax-tf")
    cond_id = SimpleNamespace(conditioning_name="pos_cond")

    def _make_mm(anchors: list[str], existing_md: MetadataField | None = None) -> str:
        mm = MiniMaxH3DenoiseInvocation.model_construct(
            transformer=MiniMaxH3TransformerField(transformer=tf_id, loras=[]),
            positive_conditioning=cond_id,
            frame_conditioning=MiniMaxH3FrameConditioningField(
                condition_rows_name="rows",
                keyframe_anchors=anchors,
                width=1344,
                height=768,
            ),
            reference_conditioning=None,
            width=1344,
            height=768,
            num_frames="124",
            steps=50,
            seed=42,
            metadata=existing_md,
        )
        return mm._build_metadata().root["generation_mode"]

    assert _make_mm(["first", "last"]) == "minimax_h3_flf2v"
    assert _make_mm(["last"]) == "minimax_h3_lf2v"
    assert _make_mm(["first"]) == "minimax_h3_i2v"

    extend_md = MetadataField.model_validate({"generation_mode": "minimax_h3_extend_video"})
    assert _make_mm(["first"], existing_md=extend_md) == "minimax_h3_extend_video"


# ---------------------------------------------------------------------------
# PR #10083 Review Feedback Regression Tests
# ---------------------------------------------------------------------------


def test_build_denoise_metadata_empty_lists_override_upstream_legacy() -> None:
    """Finding 1: build_denoise_metadata retains explicit empty lists and pops legacy fields."""
    legacy_md = MetadataField.model_validate(
        {
            "control_layers": [{"type": "controlnet", "model": {"key": "cn-1"}}],
            "ipAdapters": [{"image": {"image_name": "ipa.png"}, "weight": 0.5}],
            "loras": [{"model": {"key": "lora-1"}, "weight": 0.7}],
            "t2iAdapters": [{"model": {"key": "t2i-1"}, "weight": 0.8}],
        }
    )

    # Empty lists in updates must override upstream and pop legacy keys
    updates = {
        "controlnets": [],
        "ref_images": [],
        "loras": [],
        "t2iAdapters": [],
    }
    merged = build_denoise_metadata(legacy_md, updates)
    assert merged.root["controlnets"] == []
    assert merged.root["ref_images"] == []
    assert merged.root["loras"] == []
    assert merged.root["t2iAdapters"] == []
    assert "control_layers" not in merged.root
    assert "ipAdapters" not in merged.root


def test_all_denoise_nodes_overwrite_upstream_lists() -> None:
    """Finding 2: All 13 denoise nodes unconditionally overwrite upstream loras/controlnets with [] when empty."""
    lora_id = _make_model_id(key="up-lora", base=BaseModelType.Flux, model_type=ModelType.LoRA)
    cn_id = _make_model_id(key="up-cn", base=BaseModelType.Flux, model_type=ModelType.ControlNet)
    upstream_md = MetadataField.model_validate(
        {
            "loras": [{"model": lora_id.model_dump(), "weight": 0.9}],
            "controlnets": [{"model": cn_id.model_dump(), "weight": 0.8}],
        }
    )

    tf_id = _make_model_id(key="test-tf", base=BaseModelType.Flux)
    tf_no_loras = TransformerField(transformer=tf_id, loras=[])

    # 1. CogView4
    from invokeai.app.invocations.cogview4.cogview4_denoise import CogView4DenoiseInvocation

    node = CogView4DenoiseInvocation.model_construct(
        transformer=tf_no_loras,
        width=512,
        height=512,
        steps=10,
        cfg_scale=3.0,
        denoising_start=0.0,
        denoising_end=1.0,
        noise=None,
        latents=None,
        seed=1,
        metadata=upstream_md,
    )
    assert node._build_metadata().root["loras"] == []

    # 2. ErnieImage
    from invokeai.app.invocations.ernie_image.ernie_image_denoise import ErnieImageDenoiseInvocation

    node = ErnieImageDenoiseInvocation.model_construct(
        transformer=tf_no_loras,
        width=512,
        height=512,
        steps=10,
        guidance_scale=3.0,
        scheduler="euler",
        denoising_start=0.0,
        denoising_end=1.0,
        add_noise=False,
        seed=1,
        latents=None,
        metadata=upstream_md,
    )
    assert node._build_metadata().root["loras"] == []

    # 3. Flux2
    from invokeai.app.invocations.flux2.flux2_denoise import Flux2DenoiseInvocation

    node = Flux2DenoiseInvocation.model_construct(
        transformer=tf_no_loras,
        control=None,
        width=512,
        height=512,
        steps=10,
        guidance=3.0,
        cfg_scale=1.0,
        denoising_start=0.0,
        denoising_end=1.0,
        add_noise=False,
        noise=None,
        latents=None,
        seed=1,
        vae=None,
        metadata=upstream_md,
    )
    assert node._build_metadata().root["loras"] == []
    assert node._build_metadata().root["controlnets"] == []

    # 4. Ideogram4
    from invokeai.app.invocations.ideogram4.ideogram4_denoise import Ideogram4DenoiseInvocation

    node = Ideogram4DenoiseInvocation.model_construct(
        transformer=tf_no_loras,
        unconditional_transformer=None,
        sampler_preset="V4_DEFAULT_20",
        width=512,
        height=512,
        steps=None,
        guidance_scale=None,
        mu=None,
        seed=1,
        metadata=upstream_md,
    )
    assert node._build_metadata().root["loras"] == []

    # 5. LTX2
    from invokeai.app.invocations.ltx2.ltx2_denoise import LTX2DenoiseInvocation

    node = LTX2DenoiseInvocation.model_construct(
        transformer=tf_no_loras,
        width=512,
        height=512,
        num_frames=9,
        fps=24.0,
        steps=10,
        cfg_scale=3.0,
        audio_cfg_scale=1.0,
        stg_scale=1.0,
        modality_scale=1.0,
        guidance_rescale=0.0,
        schedule="linear",
        seed=1,
        latents=None,
        noise_scale=1.0,
        metadata=upstream_md,
    )
    assert node._build_metadata().root["loras"] == []

    # 6. MiniMaxH3
    from invokeai.app.invocations.minimax_h3.minimax_h3_denoise import MiniMaxH3DenoiseInvocation

    node = MiniMaxH3DenoiseInvocation.model_construct(
        transformer=MiniMaxH3TransformerField(transformer=tf_id, loras=[], adaln_overlay=None),
        width=512,
        height=512,
        num_frames="9",
        steps=10,
        seed=1,
        metadata=upstream_md,
    )
    assert node._build_metadata().root["loras"] == []

    # 7. MossImage
    from invokeai.app.invocations.moss_image.moss_image_denoise import MossImageDenoiseInvocation

    node = MossImageDenoiseInvocation.model_construct(
        transformer=tf_no_loras,
        width=512,
        height=512,
        steps=10,
        cfg_scale=3.0,
        denoising_start=0.0,
        denoising_end=1.0,
        uncond_skip_layers=[],
        seed=1,
        latents=None,
        metadata=upstream_md,
    )
    assert node._build_metadata().root["loras"] == []

    # 8. QwenImage
    from invokeai.app.invocations.qwen_image.qwen_image_denoise import QwenImageDenoiseInvocation

    node = QwenImageDenoiseInvocation.model_construct(
        transformer=tf_no_loras,
        control=None,
        width=512,
        height=512,
        steps=10,
        cfg_scale=3.0,
        denoising_start=0.0,
        denoising_end=1.0,
        shift=None,
        seed=1,
        vae=None,
        metadata=upstream_md,
    )
    assert node._build_metadata().root["loras"] == []
    assert node._build_metadata().root["controlnets"] == []

    # 9. QwenImage 2.1
    from invokeai.app.invocations.qwen_image_2_1.qwen_image_2_1_denoise import QwenImage21DenoiseInvocation

    node = QwenImage21DenoiseInvocation.model_construct(
        transformer=tf_no_loras,
        width=512,
        height=512,
        steps=10,
        cfg_scale=3.0,
        denoising_start=0.0,
        denoising_end=1.0,
        seed=1,
        latents=None,
        metadata=upstream_md,
    )
    assert node._build_metadata().root["loras"] == []

    # 10. SD3
    from invokeai.app.invocations.sd3.sd3_denoise import SD3DenoiseInvocation

    node = SD3DenoiseInvocation.model_construct(
        transformer=tf_no_loras,
        width=512,
        height=512,
        steps=10,
        cfg_scale=3.0,
        denoising_start=0.0,
        denoising_end=1.0,
        noise=None,
        latents=None,
        seed=1,
        metadata=upstream_md,
    )
    assert node._build_metadata().root["loras"] == []

    # 11. WanDenoise
    from invokeai.app.invocations.wan.wan_denoise import WanDenoiseInvocation

    node = WanDenoiseInvocation.model_construct(
        transformer=WanTransformerField(transformer=tf_id, loras=[]),
        width=512,
        height=512,
        steps=10,
        guidance_scale=3.0,
        guidance_scale_low_noise=None,
        denoising_start=0.0,
        denoising_end=1.0,
        add_noise=False,
        seed=1,
        metadata=upstream_md,
    )
    assert node._build_metadata().root["loras"] == []

    # 12. WanVideoDenoise
    from invokeai.app.invocations.wan.wan_video_denoise import WanVideoDenoiseInvocation

    node = WanVideoDenoiseInvocation.model_construct(
        transformer=WanTransformerField(transformer=tf_id, loras=[]),
        width=512,
        height=512,
        num_frames=9,
        steps=10,
        guidance_scale=3.0,
        guidance_scale_low_noise=None,
        seed=1,
        metadata=upstream_md,
    )
    assert node._build_metadata().root["loras"] == []

    # 13. ZImage
    from invokeai.app.invocations.z_image.z_image_denoise import ZImageDenoiseInvocation

    node = ZImageDenoiseInvocation.model_construct(
        transformer=tf_no_loras,
        control=None,
        width=512,
        height=512,
        steps=10,
        guidance=3.0,
        cfg_scale=1.0,
        denoising_start=0.0,
        denoising_end=1.0,
        noise=None,
        latents=None,
        seed=1,
        vae=None,
        metadata=upstream_md,
    )
    assert node._build_metadata().root["loras"] == []
    assert node._build_metadata().root["controlnets"] == []


def test_ip_adapter_mask_field_schema() -> None:
    """Finding 3: IPAdapterField and IPAdapterInvocation mask field annotation is Optional[TensorField]."""
    from typing import get_args

    from invokeai.app.invocations.sd.ip_adapter import IPAdapterField, IPAdapterInvocation

    field_ann = IPAdapterField.model_fields["mask"].annotation
    inv_ann = IPAdapterInvocation.model_fields["mask"].annotation

    # Verify neither has ImageField
    assert ImageField not in get_args(field_ann)
    assert ImageField not in get_args(inv_ann)
    assert TensorField in get_args(field_ann)
    assert TensorField in get_args(inv_ann)


def test_anima_denoise_inpaint_adapter_selection_with_multiple_lllite() -> None:
    """Finding 4: Anima denoise filters control_lllite for adapter with mask_name."""
    m1 = _make_model_id(key="lllite-style", base=BaseModelType.Anima, model_type=ModelType.ControlLoRa)
    m2 = _make_model_id(key="lllite-inpaint", base=BaseModelType.Anima, model_type=ModelType.ControlLoRa)

    a1 = AnimaLLLiteField(image_name="style.png", control_model=m1, weight=0.6, mask_name=None)
    a2 = AnimaLLLiteField(image_name="inpaint.png", control_model=m2, weight=0.95, mask_name="inpaint_mask.png")

    tf_id = _make_model_id(key="anima-tf", base=BaseModelType.Anima)
    node = AnimaDenoiseInvocation.model_construct(
        transformer=TransformerField(transformer=tf_id, loras=[]),
        control_lllite=[a1, a2],
        denoise_mask=DenoiseMaskField(mask_name="inpaint_mask.png"),
        width=512,
        height=512,
        steps=10,
        guidance_scale=3.0,
        scheduler="euler",
        denoising_start=0.0,
        denoising_end=1.0,
        add_noise=False,
        seed=1,
        latents=None,
        ip_adapter=None,
        metadata=None,
    )
    md = node._build_metadata().root
    assert md["anima_inpaint_adapter"] == m2
    assert md["anima_inpaint_adapter_weight"] == 0.95


def test_unwrap_metadata_value_core_vs_custom_label() -> None:
    """Finding 5: unwrap_metadata_value unwraps to ModelIdentifierField for core labels even with LoRAs,
    while custom labels (user strings or CUSTOM_LABEL) preserve wrapper fields with LoRAs."""
    from invokeai.app.invocations.metadata import CORE_MODEL_LABELS, CUSTOM_LABEL, unwrap_metadata_value
    from invokeai.app.invocations.metadata_linked import MetadataItemLinkedInvocation

    unet_id = _make_model_id(key="unet-core", base=BaseModelType.StableDiffusionXL, model_type=ModelType.Main)
    lora_id = _make_model_id(key="lora-core", base=BaseModelType.StableDiffusionXL, model_type=ModelType.LoRA)

    unet_with_loras = UNetField.model_construct(unet=unet_id, loras=[LoRAField(lora=lora_id, weight=0.8)])
    unet_clean = UNetField.model_construct(unet=unet_id, loras=[])

    # Core labels: always unwrap to inner ModelIdentifierField for gallery recall
    for core_label in ("model", "clip_l_model", "vae", "t5_encoder", "refiner_model"):
        assert core_label in CORE_MODEL_LABELS
        unwrapped = unwrap_metadata_value(unet_with_loras, label=core_label)
        assert isinstance(unwrapped, ModelIdentifierField)
        assert unwrapped.key == "unet-core"

    # Custom labels (CUSTOM_LABEL or arbitrary user-supplied string): preserve outer UNetField with LoRAs
    for custom_lbl in (CUSTOM_LABEL, "my_custom_unet", "user_lora_model", None):
        kept_custom = unwrap_metadata_value(unet_with_loras, label=custom_lbl)
        assert isinstance(kept_custom, UNetField)
        assert len(kept_custom.loras) == 1

    # Custom label without LoRAs cleanly unwraps to ModelIdentifierField
    unwrapped_clean_custom = unwrap_metadata_value(unet_clean, label="my_clean_unet")
    assert isinstance(unwrapped_clean_custom, ModelIdentifierField)
    assert unwrapped_clean_custom.key == "unet-core"

    # Dict representation: core label unwraps to inner dict with "key", custom retains "loras"
    raw_dict = {"unet": unet_id.model_dump(), "loras": [{"lora": lora_id.model_dump(), "weight": 0.8}]}
    unwrapped_dict = unwrap_metadata_value(raw_dict, label="model")
    assert unwrapped_dict["key"] == "unet-core"

    kept_dict = unwrap_metadata_value(raw_dict, label="my_custom_unet")
    assert "loras" in kept_dict

    # Integration test with MetadataItemLinkedInvocation
    from types import SimpleNamespace

    ctx = SimpleNamespace()
    # 1. Core label "model" -> unwrapped ModelIdentifierField in metadata
    link_core = MetadataItemLinkedInvocation(label="model", value=unet_with_loras)
    out_core = link_core.invoke(ctx)
    assert isinstance(out_core.metadata.root["model"], ModelIdentifierField)

    # 2. Custom label via custom_label -> preserves UNetField with LoRAs in metadata
    link_custom = MetadataItemLinkedInvocation(label=CUSTOM_LABEL, custom_label="my_custom_unet", value=unet_with_loras)
    out_custom = link_custom.invoke(ctx)
    assert isinstance(out_custom.metadata.root["my_custom_unet"], UNetField)
    assert len(out_custom.metadata.root["my_custom_unet"].loras) == 1


def test_ernie_image_denoise_txt2img_only_generation_mode() -> None:
    """JP-R5-1: ErnieImage is txt2img-only (even if latents are passed via Python/workflow)."""
    from invokeai.app.invocations.metadata import GENERATION_MODES

    assert "ernie_image_txt2img" in GENERATION_MODES.__args__
    assert "ernie_image_img2img" not in GENERATION_MODES.__args__

    tf_id = _make_model_id(key="ernie-tf", base=BaseModelType.ErnieImage)
    txt_node = ErnieImageDenoiseInvocation.model_construct(
        transformer=TransformerField(transformer=tf_id, loras=[]),
        width=512,
        height=512,
        steps=10,
        guidance_scale=3.0,
        scheduler="euler",
        denoising_start=0.0,
        denoising_end=1.0,
        add_noise=False,
        seed=1,
        latents=None,
        metadata=None,
    )
    assert txt_node._build_metadata().root["generation_mode"] == "ernie_image_txt2img"

    img_node = ErnieImageDenoiseInvocation.model_construct(
        transformer=TransformerField(transformer=tf_id, loras=[]),
        width=512,
        height=512,
        steps=10,
        guidance_scale=3.0,
        scheduler="euler",
        denoising_start=0.5,
        denoising_end=1.0,
        add_noise=False,
        seed=1,
        latents=LatentsField(latents_name="init_latents"),
        metadata=None,
    )
    assert img_node._build_metadata().root["generation_mode"] == "ernie_image_txt2img"


def test_metadata_to_adapters_warning_on_unresolvable_model() -> None:
    """Finding 7: MetadataTo* nodes log warning when an adapter cannot be loaded."""
    from unittest.mock import MagicMock

    mock_logger = MagicMock()
    mock_ctx = SimpleNamespace(
        logger=mock_logger,
        models=SimpleNamespace(
            exists=lambda key: False,
            search_by_attrs=lambda **kwargs: [],
        ),
        images=SimpleNamespace(get_dto=lambda name: SimpleNamespace(width=512, height=512)),
    )

    # 1. ControlNet
    cn_md = MetadataField.model_validate(
        {"controlnets": [{"image": {"image_name": "c.png"}, "control_model": {"key": "missing-cn"}}]}
    )
    MetadataToControlnetsInvocation.model_construct(metadata=cn_md, control_list=None).invoke(mock_ctx)
    assert mock_logger.warning.called
    warning_calls = [c.args[0] for c in mock_logger.warning.call_args_list]
    assert any("Could not resolve ControlNet model" in str(msg) for msg in warning_calls)

    mock_logger.reset_mock()

    # 2. IP-Adapter
    ipa_md = MetadataField.model_validate(
        {
            "ref_images": [
                {"config": {"type": "ip_adapter", "image": {"image_name": "i.png"}, "model": {"key": "missing-ipa"}}}
            ]
        }
    )
    MetadataToIPAdaptersInvocation.model_construct(metadata=ipa_md, ip_adapter_list=None).invoke(mock_ctx)
    assert mock_logger.warning.called
    warning_calls = [c.args[0] for c in mock_logger.warning.call_args_list]
    assert any("Could not resolve IP-Adapter model" in str(msg) for msg in warning_calls)

    mock_logger.reset_mock()

    # 3. T2I-Adapter
    t2i_md = MetadataField.model_validate(
        {"t2iAdapters": [{"image": {"image_name": "t.png"}, "t2i_adapter_model": {"key": "missing-t2i"}}]}
    )
    MetadataToT2IAdaptersInvocation.model_construct(metadata=t2i_md, t2i_adapter_list=None).invoke(mock_ctx)
    assert mock_logger.warning.called
    warning_calls = [c.args[0] for c in mock_logger.warning.call_args_list]
    assert any("Could not resolve T2I-Adapter model" in str(msg) for msg in warning_calls)


def test_extract_adapters_respects_explicit_empty_list() -> None:
    """Additional Issue 1: _extract_* functions return [] immediately when modern key is explicit [] without falling back."""
    from invokeai.app.invocations.metadata_linked import (
        _extract_controlnets_from_metadata,
        _extract_ip_adapters_from_metadata,
        _extract_t2i_adapters_from_metadata,
    )

    data_with_empty_cn = {
        "controlnets": [],
        "control_layers": [
            {
                "type": "controlnet",
                "image": {"image_name": "fallback.png"},
                "model": {"key": "legacy-cn"},
            }
        ],
    }
    # Must return [] without falling back to control_layers
    assert _extract_controlnets_from_metadata(data_with_empty_cn) == []

    data_with_empty_ref = {
        "ref_images": [],
        "ipAdapters": [
            {
                "image": {"image_name": "fallback-ipa.png"},
                "ip_adapter_model": {"key": "legacy-ipa"},
            }
        ],
    }
    # Must return [] without falling back to ipAdapters
    assert _extract_ip_adapters_from_metadata(data_with_empty_ref) == []

    data_with_empty_t2i = {
        "t2iAdapters": [],
        "control_layers": [
            {
                "type": "t2i_adapter",
                "image": {"image_name": "fallback-t2i.png"},
                "model": {"key": "legacy-t2i"},
            }
        ],
        "canvas_v2_metadata": {
            "controlLayers": [
                {
                    "isEnabled": True,
                    "controlAdapter": {
                        "type": "t2i_adapter",
                        "model": {"key": "canvas-v2-t2i"},
                    },
                }
            ]
        },
    }
    # Must return [] without falling back to control_layers or canvas_v2_metadata
    assert _extract_t2i_adapters_from_metadata(data_with_empty_t2i) == []


def test_core_model_labels_unwrapping_and_wan_low_noise() -> None:
    """Finding 8: CORE_MODEL_LABELS includes all 13 model/VAE labels and unwraps WanTransformerField properly."""
    from invokeai.app.invocations.metadata import unwrap_metadata_value
    from invokeai.app.invocations.metadata_constants import CORE_MODEL_LABELS
    from invokeai.app.invocations.model import LoRAField, ModelIdentifierField, WanTransformerField

    # All 13 labels reported by @lstein must be present in CORE_MODEL_LABELS
    expected_13 = {
        "ideogram4_unconditional_model",
        "ltx2_component_source",
        "ltx2_text_encoder_model",
        "minimax_h3_component_source",
        "minimax_h3_hybrid_base_model",
        "minimax_h3_text_encoder_model",
        "minimax_h3_transformer_model",
        "qwen_image_component_source",
        "qwen_image_qwen_vl_encoder",
        "qwen_image_vae",
        "wan_component_source",
        "wan_t5_encoder_model",
        "wan_transformer_low_noise",
    }
    assert expected_13.issubset(CORE_MODEL_LABELS)

    # Test WanTransformerField unwrapping:
    high_model = ModelIdentifierField(
        key="wan-high", hash="h1", name="high", base=BaseModelType.Wan, type=ModelType.Main
    )
    low_model = ModelIdentifierField(key="wan-low", hash="h2", name="low", base=BaseModelType.Wan, type=ModelType.Main)
    lora_model = ModelIdentifierField(key="lora1", hash="l1", name="lora", base=BaseModelType.Wan, type=ModelType.LoRA)
    lora = LoRAField(lora=lora_model, weight=1.0)

    wan_field = WanTransformerField(
        transformer=high_model,
        transformer_low_noise=low_model,
        loras=[lora],
        loras_low_noise=[lora],
    )

    # Under core label 'model', unwraps to high_model
    unwrapped_model = unwrap_metadata_value(wan_field, label="model")
    assert isinstance(unwrapped_model, ModelIdentifierField)
    assert unwrapped_model.key == "wan-high"

    # Under core label 'wan_transformer_low_noise', unwraps to low_model
    unwrapped_low = unwrap_metadata_value(wan_field, label="wan_transformer_low_noise")
    assert isinstance(unwrapped_low, ModelIdentifierField)
    assert unwrapped_low.key == "wan-low"

    # Under custom label, remains wrapped so LoRAs are preserved
    custom_val = unwrap_metadata_value(wan_field, label="my_custom_label")
    assert isinstance(custom_val, WanTransformerField)
    assert len(custom_val.loras) == 1


def test_metadata_to_ip_adapters_tensor_mask() -> None:
    """Additional Issue 2: MetadataToIPAdaptersInvocation parses TensorField masks and passes to IPAdapterInvocation."""
    from pydantic import ConfigDict

    from invokeai.backend.model_manager.configs.ip_adapter import IPAdapter_Checkpoint_Config_Base

    class _MockIPAConfig(IPAdapter_Checkpoint_Config_Base):
        model_config = ConfigDict(extra="allow")

    ipa_model = _make_model_id(key="ipa-sd15", base=BaseModelType.StableDiffusion1, model_type=ModelType.IPAdapter)
    mock_ctx = SimpleNamespace(
        models=SimpleNamespace(
            exists=lambda key: key == "ipa-sd15",
            get_config=lambda key: _MockIPAConfig.model_validate(
                {
                    "key": ipa_model.key,
                    "hash": ipa_model.hash,
                    "name": ipa_model.name,
                    "base": ipa_model.base,
                    "type": ipa_model.type,
                }
            ),
            search_by_attrs=lambda **kwargs: [
                SimpleNamespace(
                    key="enc-1",
                    hash="h",
                    name="enc",
                    base=BaseModelType.Any,
                    type=ModelType.CLIPVision,
                )
            ],
        ),
        images=SimpleNamespace(get_dto=lambda name: SimpleNamespace(width=512, height=512)),
    )

    # Metadata record with a serialized TensorField mask
    md = MetadataField.model_validate(
        {
            "ipAdapters": [
                {
                    "image": {"image_name": "ref.png"},
                    "ip_adapter_model": {"key": "ipa-sd15"},
                    "mask": {"tensor_name": "transient_tensor_mask_1"},
                }
            ]
        }
    )

    out = MetadataToIPAdaptersInvocation.model_construct(metadata=md, ip_adapter_list=None).invoke(mock_ctx)
    assert len(out.ip_adapter_list) == 1
    adapter = out.ip_adapter_list[0]
    assert isinstance(adapter.mask, TensorField)
    assert adapter.mask.tensor_name == "transient_tensor_mask_1"


def test_denoise_latents_cfg_scale_schedule_roundtrip_via_extractors() -> None:
    """JP-2: denoise_latents cfg_scale schedule extracts cleanly via FloatCollection and Float."""
    from invokeai.app.invocations.metadata_linked import (
        MetadataToFloatCollectionInvocation,
        MetadataToFloatInvocation,
    )

    unet_id = _make_model_id(key="sd1-unet", base=BaseModelType.StableDiffusion1, submodel_type=SubModelType.UNet)
    sched_id = _make_model_id(
        key="sd1-sched", base=BaseModelType.StableDiffusion1, submodel_type=SubModelType.Scheduler
    )
    schedule = [8.0, 6.0, 4.0]
    denoise = DenoiseLatentsInvocation.model_construct(
        unet=UNetField(unet=unet_id, scheduler=sched_id, loras=[]),
        cfg_scale=schedule,
        steps=3,
        scheduler="euler",
        denoising_start=0.0,
        denoising_end=1.0,
        cfg_rescale_multiplier=0.0,
        hidiffusion=False,
        hidiffusion_raunet=True,
        hidiffusion_window_attn=True,
        hidiffusion_auto_ratios=True,
        hidiffusion_t1_ratio=0.4,
        hidiffusion_t2_ratio=0.8,
        control=None,
        ip_adapter=None,
        t2i_adapter=None,
        noise=None,
        latents=None,
        denoise_mask=None,
        metadata=None,
    )
    md = denoise._build_metadata(512, 512)
    assert md.root["cfg_scale"] == schedule
    assert md.root["hidiffusion_auto_ratios"] is True

    ctx = SimpleNamespace()
    assert (
        MetadataToFloatCollectionInvocation(id="extract-cfg-coll", label="cfg_scale", default_value=[1.0], metadata=md)
        .invoke(ctx)
        .collection
        == schedule
    )
    assert (
        MetadataToFloatInvocation(id="extract-cfg-scalar", label="cfg_scale", default_value=1.0, metadata=md)
        .invoke(ctx)
        .value
        == 8.0
    )


def test_wan_lora_serialization_and_metadata_to_wan_loras_roundtrip() -> None:
    """JP-3: Wan LoRA target + differing weight serialization and MetadataToWanLorasInvocation recall."""
    from unittest.mock import MagicMock

    from invokeai.app.invocations.metadata import serialize_wan_lora_metadata
    from invokeai.app.invocations.metadata_linked import MetadataToWanLorasInvocation
    from invokeai.backend.model_manager.taxonomy import WanLoRAVariantType, WanVariantType

    high_tf = _make_model_id(key="wan-high", base=BaseModelType.Wan)
    low_tf = _make_model_id(key="wan-low", base=BaseModelType.Wan)
    lora_high = _make_model_id(key="lora-high", name="High LoRA", base=BaseModelType.Wan, model_type=ModelType.LoRA)
    lora_low = _make_model_id(key="lora-low", name="Low LoRA", base=BaseModelType.Wan, model_type=ModelType.LoRA)
    lora_same = _make_model_id(key="lora-same", name="Same LoRA", base=BaseModelType.Wan, model_type=ModelType.LoRA)
    lora_diff = _make_model_id(key="lora-diff", name="Diff LoRA", base=BaseModelType.Wan, model_type=ModelType.LoRA)

    wan_tf_field = WanTransformerField(
        transformer=high_tf,
        transformer_low_noise=low_tf,
        loras=[
            LoRAField(lora=lora_high, weight=0.9),
            LoRAField(lora=lora_same, weight=0.8),
            LoRAField(lora=lora_diff, weight=0.7),
        ],
        loras_low_noise=[
            LoRAField(lora=lora_same, weight=0.8),
            LoRAField(lora=lora_diff, weight=0.3),
            LoRAField(lora=lora_low, weight=0.6),
        ],
    )

    serialized = serialize_wan_lora_metadata(wan_tf_field.loras, wan_tf_field.loras_low_noise)
    assert [e["model"]["key"] for e in serialized] == ["lora-high", "lora-same", "lora-diff", "lora-low"]
    assert serialized[0]["target"] == "high" and serialized[0]["weight"] == 0.9
    assert "low_noise_weight" not in serialized[0]
    assert serialized[1]["target"] == "both" and serialized[1]["weight"] == 0.8
    assert "low_noise_weight" not in serialized[1]
    assert serialized[2]["target"] == "both"
    assert serialized[2]["weight"] == 0.7
    assert serialized[2]["low_noise_weight"] == 0.3
    assert serialized[3]["target"] == "low" and serialized[3]["weight"] == 0.6
    assert "low_noise_weight" not in serialized[3]

    for denoise_md in (
        WanDenoiseInvocation.model_construct(
            transformer=wan_tf_field,
            guidance_scale=4.0,
            guidance_scale_low_noise=3.5,
            denoising_start=0.0,
            denoising_end=1.0,
            add_noise=True,
            width=1024,
            height=1024,
            steps=20,
            seed=1,
            metadata=None,
        )._build_metadata(),
        WanVideoDenoiseInvocation.model_construct(
            transformer=wan_tf_field,
            guidance_scale=5.0,
            guidance_scale_low_noise=4.0,
            width=832,
            height=480,
            num_frames=81,
            steps=40,
            seed=2,
            metadata=None,
        )._build_metadata(),
    ):
        assert denoise_md.root["loras"] == serialized

    def _lora_cfg(model_id: ModelIdentifierField, expert: str | None = None, variant=WanLoRAVariantType.A14B):
        return SimpleNamespace(
            key=model_id.key,
            hash=model_id.hash,
            name=model_id.name,
            base=BaseModelType.Wan,
            type=ModelType.LoRA,
            expert=expert,
            variant=variant,
        )

    configs = {
        "wan-high": SimpleNamespace(
            key="wan-high",
            hash=high_tf.hash,
            name=high_tf.name,
            base=BaseModelType.Wan,
            type=ModelType.Main,
            variant=WanVariantType.T2V_A14B,
        ),
        "lora-high": _lora_cfg(lora_high, expert="high"),
        "lora-low": _lora_cfg(lora_low, expert="low"),
        "lora-same": _lora_cfg(lora_same, expert=None),
        "lora-diff": _lora_cfg(lora_diff, expert=None),
    }

    def _get_config(ident):
        key = ident.key if hasattr(ident, "key") else ident
        return configs[key]

    mock_logger = MagicMock()
    mock_ctx = SimpleNamespace(
        logger=mock_logger,
        models=SimpleNamespace(
            exists=lambda k: k in configs,
            get_config=_get_config,
            search_by_attrs=lambda **kw: [],
        ),
    )

    clean_tf = WanTransformerField(transformer=high_tf, transformer_low_noise=low_tf, loras=[], loras_low_noise=[])

    # 1. Exact roundtrip from denoise metadata
    restored = (
        MetadataToWanLorasInvocation.model_construct(
            transformer=clean_tf,
            custom_label="loras",
            metadata=MetadataField.model_validate({"loras": serialized}),
        )
        .invoke(mock_ctx)
        .transformer
    )
    assert restored is not None
    assert [(x.lora.key, x.weight) for x in restored.loras] == [
        ("lora-high", 0.9),
        ("lora-same", 0.8),
        ("lora-diff", 0.7),
    ]
    assert [(x.lora.key, x.weight) for x in restored.loras_low_noise] == [
        ("lora-same", 0.8),
        ("lora-diff", 0.3),
        ("lora-low", 0.6),
    ]

    # 2. Legacy metadata without `target` falls back to config.expert ("auto")
    legacy_md = MetadataField.model_validate(
        {
            "loras": [
                {"model": lora_high.model_dump(), "weight": 0.5},
                {"model": lora_low.model_dump(), "weight": 0.4},
                {"model": lora_same.model_dump(), "weight": 0.75},
            ]
        }
    )
    legacy_out = (
        MetadataToWanLorasInvocation.model_construct(transformer=clean_tf, custom_label="loras", metadata=legacy_md)
        .invoke(mock_ctx)
        .transformer
    )
    assert [(x.lora.key, x.weight) for x in legacy_out.loras] == [("lora-high", 0.5), ("lora-same", 0.75)]
    assert [(x.lora.key, x.weight) for x in legacy_out.loras_low_noise] == [("lora-low", 0.4), ("lora-same", 0.75)]

    # 3. Dual entries + already-applied LoRA + missing LoRA warning
    dual_and_missing_md = MetadataField.model_validate(
        {
            "loras": [
                {"model": {"key": "missing-wan-lora"}, "weight": 0.5},
                {"model": lora_diff.model_dump(), "weight": 0.65, "target": "high"},
                {"model": lora_diff.model_dump(), "weight": 0.25, "target": "low"},
                {"model": lora_high.model_dump(), "weight": 0.99, "target": "high"},
            ]
        }
    )
    prefilled_tf = WanTransformerField(
        transformer=high_tf,
        transformer_low_noise=low_tf,
        loras=[LoRAField(lora=lora_high, weight=0.1)],
        loras_low_noise=[],
    )
    dual_out = (
        MetadataToWanLorasInvocation.model_construct(
            transformer=prefilled_tf, custom_label="loras", metadata=dual_and_missing_md
        )
        .invoke(mock_ctx)
        .transformer
    )
    assert [(x.lora.key, x.weight) for x in dual_out.loras] == [("lora-high", 0.1), ("lora-diff", 0.65)]
    assert [(x.lora.key, x.weight) for x in dual_out.loras_low_noise] == [("lora-diff", 0.25)]
    assert mock_logger.warning.called

    # 4. None transformer returns empty output
    assert (
        MetadataToWanLorasInvocation.model_construct(transformer=None, custom_label="loras", metadata=legacy_md)
        .invoke(mock_ctx)
        .transformer
        is None
    )


def test_unwrap_metadata_value_wan_none_and_wrapper_dicts() -> None:
    """JP-4 & JP-5: Wan TI2V-5B transformer_low_noise=None and wrapper model_dump() dicts unwrap cleanly."""
    from invokeai.app.invocations.metadata import unwrap_metadata_value
    from invokeai.app.invocations.metadata_linked import MetadataItemLinkedInvocation
    from invokeai.app.invocations.model import MiniMaxH3AdaLNOverlayField, MiniMaxH3TextEncoderField

    high_tf = _make_model_id(key="wan-ti2v-5b", base=BaseModelType.Wan)
    low_tf = _make_model_id(key="wan-low-tf", base=BaseModelType.Wan)
    lora_id = _make_model_id(key="wan-lora", base=BaseModelType.Wan, model_type=ModelType.LoRA)

    # JP-4: TI2V-5B instance & dict with transformer_low_noise=None must return None (never fallback to high_tf)
    ti2v_field = WanTransformerField(transformer=high_tf, transformer_low_noise=None, loras=[], loras_low_noise=[])
    assert unwrap_metadata_value(ti2v_field, label="wan_transformer_low_noise") is None
    assert unwrap_metadata_value(ti2v_field.model_dump(), label="wan_transformer_low_noise") is None

    linked_none = MetadataItemLinkedInvocation(
        id="link-wan-low-none", label="wan_transformer_low_noise", value=ti2v_field
    ).invoke(SimpleNamespace())
    assert "wan_transformer_low_noise" not in linked_none.metadata.root

    # JP-5: WanTransformerField.model_dump() with high, low, and custom+loras_low_noise
    a14b_dict = WanTransformerField(
        transformer=high_tf,
        transformer_low_noise=low_tf,
        loras=[],
        loras_low_noise=[LoRAField(lora=lora_id, weight=0.5)],
    ).model_dump()
    assert unwrap_metadata_value(a14b_dict, label="model")["key"] == "wan-ti2v-5b"
    assert unwrap_metadata_value(a14b_dict, label="wan_transformer_low_noise")["key"] == "wan-low-tf"
    kept_wan = unwrap_metadata_value(a14b_dict, label="custom_wan_tf")
    assert isinstance(kept_wan, dict) and len(kept_wan["loras_low_noise"]) == 1

    # Sibling wrapper dicts: MiniMaxH3TextEncoderField, MiniMaxH3TransformerField, LTX2TransformerField
    h3_enc_id = _make_model_id(key="h3-enc", base=BaseModelType.MiniMaxH3, submodel_type=SubModelType.TextEncoder)
    h3_tok_id = _make_model_id(key="h3-tok", base=BaseModelType.MiniMaxH3, submodel_type=SubModelType.Tokenizer)
    h3_proc_id = _make_model_id(key="h3-proc", base=BaseModelType.MiniMaxH3, submodel_type=SubModelType.Tokenizer)
    h3_enc_dict = MiniMaxH3TextEncoderField(
        tokenizer=h3_tok_id, processor=h3_proc_id, text_encoder=h3_enc_id
    ).model_dump()
    assert unwrap_metadata_value(h3_enc_dict, label="minimax_h3_text_encoder_model")["key"] == "h3-enc"

    h3_tf_id = _make_model_id(key="h3-tf", base=BaseModelType.MiniMaxH3)
    h3_overlay_id = _make_model_id(key="h3-overlay", base=BaseModelType.MiniMaxH3)
    h3_tf_dict = MiniMaxH3TransformerField(
        transformer=h3_tf_id,
        loras=[LoRAField(lora=lora_id, weight=0.6)],
        variant="fl2va",
        adaln_overlay=MiniMaxH3AdaLNOverlayField(
            overlay=h3_overlay_id, start_block=20, end_block=30, include_final_layer=True
        ),
    ).model_dump()
    assert unwrap_metadata_value(h3_tf_dict, label="minimax_h3_transformer_model")["key"] == "h3-tf"
    assert len(unwrap_metadata_value(h3_tf_dict, label="custom_h3_tf")["loras"]) == 1

    ltx_tf_id = _make_model_id(key="ltx2-tf", base=BaseModelType.LTX2)
    ltx_tf_dict = LTX2TransformerField(
        transformer=ltx_tf_id,
        loras=[LoRAField(lora=lora_id, weight=0.4)],
        variant="ltx2_dev",
    ).model_dump()
    assert unwrap_metadata_value(ltx_tf_dict, label="model")["key"] == "ltx2-tf"
    assert len(unwrap_metadata_value(ltx_tf_dict, label="custom_ltx_tf")["loras"]) == 1

    from invokeai.app.invocations.model import LTX2LatentUpsamplerField, LTX2VocoderField

    vocoder_id = _make_model_id(key="ltx2-vocoder", base=BaseModelType.LTX2)
    vocoder_field = LTX2VocoderField(vocoder=vocoder_id)
    assert unwrap_metadata_value(vocoder_field, label="model") == vocoder_id
    assert unwrap_metadata_value(vocoder_field.model_dump(), label="model")["key"] == "ltx2-vocoder"

    upsampler_id = _make_model_id(key="ltx2-upsampler", base=BaseModelType.LTX2)
    upsampler_field = LTX2LatentUpsamplerField(latent_upsampler=upsampler_id)
    assert unwrap_metadata_value(upsampler_field, label="model") == upsampler_id
    assert unwrap_metadata_value(upsampler_field.model_dump(), label="model")["key"] == "ltx2-upsampler"


def test_unwrap_metadata_value_preserves_non_lora_wrapper_fields_on_custom_labels() -> None:
    """JP-R5-2: LoRA-free wrappers carrying non-LoRA submodel/routing/config fields preserve both
    model instances and dicts on custom labels, while unwrapping cleanly on core labels."""
    from invokeai.app.invocations.metadata import unwrap_metadata_value
    from invokeai.app.invocations.model import (
        CLIPField,
        LTX2TextEncoderField,
        MiniMaxH3TextEncoderField,
        Qwen3VLEncoderField,
    )

    tok_id = _make_model_id(key="tok-key", submodel_type=SubModelType.Tokenizer)
    sched_id = _make_model_id(key="sched-key", submodel_type=SubModelType.Scheduler)

    # 1. WanTransformerField (transformer_low_noise + boundary_ratio, no LoRAs)
    wan_high = _make_model_id(key="wan-high-r5", base=BaseModelType.Wan)
    wan_low = _make_model_id(key="wan-low-r5", base=BaseModelType.Wan)
    wan_wrap = WanTransformerField(
        transformer=wan_high,
        transformer_low_noise=wan_low,
        loras=[],
        loras_low_noise=[],
        boundary_ratio=0.75,
    )
    assert unwrap_metadata_value(wan_wrap, label="model") == wan_high
    assert unwrap_metadata_value(wan_wrap, label="wan_transformer_low_noise") == wan_low
    assert unwrap_metadata_value(wan_wrap.model_dump(), label="model")["key"] == "wan-high-r5"
    assert unwrap_metadata_value(wan_wrap.model_dump(), label="wan_transformer_low_noise")["key"] == "wan-low-r5"
    kept_wan = unwrap_metadata_value(wan_wrap, label="my_wan_custom")
    assert isinstance(kept_wan, WanTransformerField) and kept_wan.boundary_ratio == 0.75
    kept_wan_dict = unwrap_metadata_value(wan_wrap.model_dump(), label="my_wan_custom")
    assert isinstance(kept_wan_dict, dict) and kept_wan_dict["transformer_low_noise"]["key"] == "wan-low-r5"

    # 2. MiniMaxH3TransformerField (variant + adaln_overlay, no LoRAs)
    h3_tf = _make_model_id(key="h3-tf-r5", base=BaseModelType.MiniMaxH3)
    h3_ov = _make_model_id(key="h3-ov-r5", base=BaseModelType.MiniMaxH3)
    h3_tf_wrap = MiniMaxH3TransformerField(
        transformer=h3_tf,
        loras=[],
        variant="fl2va",
        adaln_overlay=MiniMaxH3AdaLNOverlayField(overlay=h3_ov, start_block=20, end_block=30, include_final_layer=True),
    )
    assert unwrap_metadata_value(h3_tf_wrap, label="minimax_h3_transformer_model") == h3_tf
    assert unwrap_metadata_value(h3_tf_wrap.model_dump(), label="minimax_h3_transformer_model")["key"] == "h3-tf-r5"
    assert isinstance(unwrap_metadata_value(h3_tf_wrap, label="my_h3_tf"), MiniMaxH3TransformerField)
    assert unwrap_metadata_value(h3_tf_wrap.model_dump(), label="my_h3_tf")["variant"] == "fl2va"

    # 3. LTX2TransformerField (variant, no LoRAs)
    ltx_tf = _make_model_id(key="ltx-tf-r5", base=BaseModelType.LTX2)
    ltx_tf_wrap = LTX2TransformerField(transformer=ltx_tf, loras=[], variant="ltx2_distilled")
    assert unwrap_metadata_value(ltx_tf_wrap, label="model") == ltx_tf
    assert unwrap_metadata_value(ltx_tf_wrap.model_dump(), label="model")["key"] == "ltx-tf-r5"
    assert isinstance(unwrap_metadata_value(ltx_tf_wrap, label="my_ltx_tf"), LTX2TransformerField)
    assert unwrap_metadata_value(ltx_tf_wrap.model_dump(), label="my_ltx_tf")["variant"] == "ltx2_distilled"

    # 4. MiniMaxH3TextEncoderField (processor, no LoRAs)
    h3_enc = _make_model_id(key="h3-enc-r5", base=BaseModelType.MiniMaxH3, submodel_type=SubModelType.TextEncoder)
    h3_proc = _make_model_id(key="h3-proc-r5", base=BaseModelType.MiniMaxH3)
    h3_enc_wrap = MiniMaxH3TextEncoderField(tokenizer=tok_id, processor=h3_proc, text_encoder=h3_enc)
    assert unwrap_metadata_value(h3_enc_wrap, label="minimax_h3_text_encoder_model") == h3_enc
    assert unwrap_metadata_value(h3_enc_wrap.model_dump(), label="minimax_h3_text_encoder_model")["key"] == "h3-enc-r5"
    assert isinstance(unwrap_metadata_value(h3_enc_wrap, label="my_h3_enc"), MiniMaxH3TextEncoderField)
    assert unwrap_metadata_value(h3_enc_wrap.model_dump(), label="my_h3_enc")["processor"]["key"] == "h3-proc-r5"

    # 5. LTX2TextEncoderField (connectors, no LoRAs)
    ltx_enc = _make_model_id(key="ltx-enc-r5", base=BaseModelType.LTX2, submodel_type=SubModelType.TextEncoder)
    ltx_conn = _make_model_id(key="ltx-conn-r5", base=BaseModelType.LTX2)
    ltx_enc_wrap = LTX2TextEncoderField(tokenizer=tok_id, text_encoder=ltx_enc, connectors=ltx_conn)
    assert unwrap_metadata_value(ltx_enc_wrap, label="ltx2_text_encoder_model") == ltx_enc
    assert unwrap_metadata_value(ltx_enc_wrap.model_dump(), label="ltx2_text_encoder_model")["key"] == "ltx-enc-r5"
    assert isinstance(unwrap_metadata_value(ltx_enc_wrap, label="my_ltx_enc"), LTX2TextEncoderField)
    assert unwrap_metadata_value(ltx_enc_wrap.model_dump(), label="my_ltx_enc")["connectors"]["key"] == "ltx-conn-r5"

    # 6. Qwen3VLEncoderField (vision_tower, no LoRAs)
    qvl_enc = _make_model_id(key="qvl-enc-r5", base=BaseModelType.Any, submodel_type=SubModelType.TextEncoder)
    qvl_vt = _make_model_id(key="qvl-vt-r5", base=BaseModelType.Any, model_type=ModelType.Qwen3VLVisionTower)
    qvl_wrap = Qwen3VLEncoderField(tokenizer=tok_id, text_encoder=qvl_enc, vision_tower=qvl_vt, loras=[])
    assert unwrap_metadata_value(qvl_wrap, label="qwen3_vl_encoder") == qvl_enc
    assert unwrap_metadata_value(qvl_wrap.model_dump(), label="qwen3_vl_encoder")["key"] == "qvl-enc-r5"
    assert isinstance(unwrap_metadata_value(qvl_wrap, label="my_qvl"), Qwen3VLEncoderField)
    assert unwrap_metadata_value(qvl_wrap.model_dump(), label="my_qvl")["vision_tower"]["key"] == "qvl-vt-r5"

    # 7. UNetField (freeu_config, no LoRAs/seamless) vs plain UNetField
    unet_id = _make_model_id(key="unet-r5", base=BaseModelType.StableDiffusionXL, submodel_type=SubModelType.UNet)
    unet_freeu = UNetField(
        unet=unet_id,
        scheduler=sched_id,
        loras=[],
        seamless_axes=[],
        freeu_config=FreeUConfig(s1=0.9, s2=0.2, b1=1.2, b2=1.4),
    )
    assert unwrap_metadata_value(unet_freeu, label="model") == unet_id
    assert unwrap_metadata_value(unet_freeu.model_dump(), label="model")["key"] == "unet-r5"
    assert isinstance(unwrap_metadata_value(unet_freeu, label="my_freeu_unet"), UNetField)
    assert unwrap_metadata_value(unet_freeu.model_dump(), label="my_freeu_unet")["freeu_config"]["s1"] == 0.9

    plain_unet = UNetField(unet=unet_id, scheduler=sched_id, loras=[], seamless_axes=[], freeu_config=None)
    assert unwrap_metadata_value(plain_unet, label="my_clean_unet") == unet_id
    assert unwrap_metadata_value(plain_unet.model_dump(), label="my_clean_unet")["key"] == "unet-r5"

    # 8. VAEField (seamless_axes) vs plain VAEField
    vae_id = _make_model_id(key="vae-r5", base=BaseModelType.StableDiffusionXL, model_type=ModelType.VAE)
    vae_seamless = VAEField(vae=vae_id, seamless_axes=["x"])
    assert unwrap_metadata_value(vae_seamless, label="vae") == vae_id
    assert unwrap_metadata_value(vae_seamless.model_dump(), label="vae")["key"] == "vae-r5"
    assert isinstance(unwrap_metadata_value(vae_seamless, label="my_seamless_vae"), VAEField)
    assert unwrap_metadata_value(vae_seamless.model_dump(), label="my_seamless_vae")["seamless_axes"] == ["x"]

    plain_vae = VAEField(vae=vae_id, seamless_axes=[])
    assert unwrap_metadata_value(plain_vae, label="my_clean_vae") == vae_id
    assert unwrap_metadata_value(plain_vae.model_dump(), label="my_clean_vae")["key"] == "vae-r5"

    # 9. CLIPField (skipped_layers != 0, no LoRAs) vs skipped_layers == 0
    clip_id = _make_model_id(key="clip-r5", base=BaseModelType.Any, model_type=ModelType.CLIPEmbed)
    clip_skip = CLIPField(tokenizer=tok_id, text_encoder=clip_id, skipped_layers=2, loras=[])
    assert unwrap_metadata_value(clip_skip, label="clip_embed_model") == clip_id
    assert unwrap_metadata_value(clip_skip.model_dump(), label="clip_embed_model")["key"] == "clip-r5"
    assert isinstance(unwrap_metadata_value(clip_skip, label="my_clip_skip"), CLIPField)
    assert unwrap_metadata_value(clip_skip.model_dump(), label="my_clip_skip")["skipped_layers"] == 2

    plain_clip = CLIPField(tokenizer=tok_id, text_encoder=clip_id, skipped_layers=0, loras=[])
    assert unwrap_metadata_value(plain_clip, label="my_clean_clip") == clip_id
    assert unwrap_metadata_value(plain_clip.model_dump(), label="my_clean_clip")["key"] == "clip-r5"


def test_serialize_wan_lora_metadata_handles_raw_dict_lora_fields() -> None:
    """Non-ModelIdentifierField dict item.lora inputs via model_construct() must not raise TypeError."""
    from invokeai.app.invocations.metadata import serialize_wan_lora_metadata

    dict_with_key_a = {"key": "raw-a", "name": "Raw A"}
    dict_with_key_b = {"key": "raw-b", "name": "Raw B"}
    dict_without_key = {"name": "Keyless LoRA"}

    high = [
        SimpleNamespace(lora=dict_with_key_a, weight=0.8),
        SimpleNamespace(lora=dict_without_key, weight=0.6),
    ]
    low = [
        SimpleNamespace(lora=dict_with_key_a, weight=0.4),
        SimpleNamespace(lora=dict(dict_without_key), weight=0.6),
        SimpleNamespace(lora=dict_with_key_b, weight=0.5),
    ]
    serialized = serialize_wan_lora_metadata(high, low)
    assert len(serialized) == 3
    assert serialized[0] == {"model": dict_with_key_a, "weight": 0.8, "target": "both", "low_noise_weight": 0.4}
    assert serialized[1] == {"model": dict_without_key, "weight": 0.6, "target": "both"}
    assert serialized[2] == {"model": dict_with_key_b, "weight": 0.5, "target": "low"}


def test_metadata_to_wan_loras_guards_malformed_weights() -> None:
    """MetadataToWanLorasInvocation warns and skips/falls back cleanly on None, bool, or non-numeric weights."""
    from unittest.mock import MagicMock

    from invokeai.app.invocations.metadata_linked import MetadataToWanLorasInvocation
    from invokeai.backend.model_manager.taxonomy import WanLoRAVariantType, WanVariantType

    high_tf = _make_model_id(key="wan-high", base=BaseModelType.Wan)
    low_tf = _make_model_id(key="wan-low", base=BaseModelType.Wan)
    lora_bad_none = _make_model_id(key="lora-none", base=BaseModelType.Wan, model_type=ModelType.LoRA)
    lora_bad_bool = _make_model_id(key="lora-bool", base=BaseModelType.Wan, model_type=ModelType.LoRA)
    lora_bad_str = _make_model_id(key="lora-str", base=BaseModelType.Wan, model_type=ModelType.LoRA)
    lora_bad_low_w = _make_model_id(key="lora-bad-low", base=BaseModelType.Wan, model_type=ModelType.LoRA)

    configs = {
        "wan-high": SimpleNamespace(
            key="wan-high",
            hash=high_tf.hash,
            name=high_tf.name,
            base=BaseModelType.Wan,
            type=ModelType.Main,
            variant=WanVariantType.T2V_A14B,
        ),
        **{
            m.key: SimpleNamespace(
                key=m.key,
                hash=m.hash,
                name=m.name,
                base=BaseModelType.Wan,
                type=ModelType.LoRA,
                expert=None,
                variant=WanLoRAVariantType.A14B,
            )
            for m in (lora_bad_none, lora_bad_bool, lora_bad_str, lora_bad_low_w)
        },
    }

    mock_logger = MagicMock()
    mock_ctx = SimpleNamespace(
        logger=mock_logger,
        models=SimpleNamespace(
            exists=lambda k: k in configs,
            get_config=lambda ident: configs[ident.key if hasattr(ident, "key") else ident],
            search_by_attrs=lambda **kw: [],
        ),
    )

    md = MetadataField.model_validate(
        {
            "loras": [
                {"model": lora_bad_none.model_dump(), "weight": None, "target": "high"},
                {"model": lora_bad_bool.model_dump(), "weight": True, "target": "high"},
                {"model": lora_bad_str.model_dump(), "weight": "not-a-number", "target": "low"},
                {
                    "model": lora_bad_low_w.model_dump(),
                    "weight": 0.75,
                    "target": "both",
                    "low_noise_weight": "bad",
                },
            ]
        }
    )
    clean_tf = WanTransformerField(transformer=high_tf, transformer_low_noise=low_tf, loras=[], loras_low_noise=[])
    out = (
        MetadataToWanLorasInvocation.model_construct(transformer=clean_tf, custom_label="loras", metadata=md)
        .invoke(mock_ctx)
        .transformer
    )
    assert out is not None
    assert [(x.lora.key, x.weight) for x in out.loras] == [("lora-bad-low", 0.75)]
    assert [(x.lora.key, x.weight) for x in out.loras_low_noise] == [("lora-bad-low", 0.75)]
    assert mock_logger.warning.call_count == 4


def test_all_denoise_build_metadata_keys_registered_in_core_registry() -> None:
    """JP-6: Every scalar/model key emitted by all 21 active denoise nodes
    must be registered in CORE_METADATA_REGISTRY."""
    import ast
    import inspect
    import textwrap

    from invokeai.app.invocations import load_all_modules
    from invokeai.app.invocations.metadata_constants import CORE_METADATA_REGISTRY

    load_all_modules()
    registry_keys = {label for label, _ in CORE_METADATA_REGISTRY}
    non_registry_collection_keys = {
        "loras",
        "refiner_loras",
        "controlnets",
        "t2iAdapters",
        "ref_images",
        "minimax_h3_references",
    }

    active_denoise = [
        cls
        for cls in _discover_denoise_invocations()
        if not cls.get_type().endswith(("_denoise_meta", "_latents_meta"))
    ]
    assert len(active_denoise) == 21

    for cls in active_denoise:
        metadata_builder = getattr(cls, "_build_metadata", cls.invoke)
        src = textwrap.dedent(inspect.getsource(inspect.unwrap(metadata_builder)))
        tree = ast.parse(src)
        emitted_keys: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Dict):
                for k in node.keys:
                    if isinstance(k, ast.Constant) and isinstance(k.value, str):
                        emitted_keys.add(k.value)
            elif isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id == "updates":
                if isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str):
                    emitted_keys.add(node.slice.value)
        unregistered = emitted_keys - registry_keys - non_registry_collection_keys
        assert not unregistered, (
            f"{cls.get_type()}.{metadata_builder.__name__} emits unregistered keys: {sorted(unregistered)}"
        )


def test_wan_lora_loader_ti2v_5b_single_vs_chained_target() -> None:
    """JP-R6-1: On TI2V-5B, chaining target='high' + target='low' for the same LoRA key raises ValueError,
    while a single WanLoRALoaderInvocation succeeds and populates output.transformer.loras."""
    from unittest.mock import MagicMock

    from invokeai.app.invocations.wan.wan_lora_loader import WanLoRALoaderInvocation
    from invokeai.backend.model_manager.taxonomy import WanLoRAVariantType, WanVariantType

    main_id = _make_model_id(key="wan-5b-main", base=BaseModelType.Wan)
    lora_id = _make_model_id(key="wan-5b-lora", base=BaseModelType.Wan, model_type=ModelType.LoRA)
    configs = {
        main_id.key: SimpleNamespace(
            key=main_id.key,
            hash=main_id.hash,
            name=main_id.name,
            base=BaseModelType.Wan,
            type=ModelType.Main,
            variant=WanVariantType.TI2V_5B,
        ),
        lora_id.key: SimpleNamespace(
            key=lora_id.key,
            hash=lora_id.hash,
            name=lora_id.name,
            base=BaseModelType.Wan,
            type=ModelType.LoRA,
            expert=None,
            variant=WanLoRAVariantType.Wan5B,
        ),
    }
    ctx = SimpleNamespace(
        logger=MagicMock(),
        models=SimpleNamespace(
            exists=lambda k: k in configs,
            get_config=lambda ident: configs[ident.key if hasattr(ident, "key") else ident],
        ),
    )

    transformer = WanTransformerField(transformer=main_id, transformer_low_noise=None, loras=[], loras_low_noise=[])

    # Single invocation (e.g. target="both" or "high") succeeds and populates output.transformer.loras
    single_out = WanLoRALoaderInvocation(
        id="wan-lora-single",
        lora=lora_id,
        weight=0.75,
        target="both",
        transformer=transformer,
    ).invoke(ctx)
    assert single_out.transformer is not None
    assert [(item.lora.key, item.weight) for item in single_out.transformer.loras] == [("wan-5b-lora", 0.75)]

    # Chaining target="high" followed by target="low" for the same key on TI2V-5B raises ValueError
    high_out = WanLoRALoaderInvocation(
        id="wan-lora-high",
        lora=lora_id,
        weight=0.8,
        target="high",
        transformer=transformer,
    ).invoke(ctx)
    assert high_out.transformer is not None
    with pytest.raises(ValueError, match="already applied to primary"):
        WanLoRALoaderInvocation(
            id="wan-lora-low",
            lora=lora_id,
            weight=0.4,
            target="low",
            transformer=high_out.transformer,
        ).invoke(ctx)


def test_extract_conditioning_metadata() -> None:
    enc_id = _make_model_id(key="enc-1", base=BaseModelType.Any)
    lora_id = _make_model_id(key="lora-cond-1", base=BaseModelType.Any, model_type=ModelType.LoRA)

    # 1. Single positive and negative prompts
    pos_single = SimpleNamespace(
        prompt="a golden retriever", style_prompt="cyberpunk", skipped_layers=1, aesthetic_score=6.5
    )
    neg_single = SimpleNamespace(prompt="blurry, low quality", style_prompt="worst quality", aesthetic_score=2.0)
    res = extract_conditioning_metadata(pos_single, neg_single)
    assert res["positive_prompt"] == "a golden retriever"
    assert res["positive_style_prompt"] == "cyberpunk"
    assert res["clip_skip"] == 1
    assert res["positive_aesthetic_score"] == 6.5
    assert res["negative_prompt"] == "blurry, low quality"
    assert res["negative_style_prompt"] == "worst quality"
    assert res["negative_aesthetic_score"] == 2.0
    assert "regions" not in res
    assert "positive_prompts" not in res
    assert "negative_prompts" not in res

    # 2. Multi-prompt with regional masks and unmasked base prompt
    pos_multi = [
        SimpleNamespace(prompt="red sports car", mask=SimpleNamespace(tensor_name="mask1")),
        SimpleNamespace(prompt="lush mountain backdrop", mask=None),
        SimpleNamespace(prompt="clear blue sky", mask=SimpleNamespace(tensor_name="mask2")),
    ]
    neg_multi = [
        SimpleNamespace(prompt="lowres"),
        SimpleNamespace(prompt="overexposed"),
    ]
    res_multi = extract_conditioning_metadata(pos_multi, neg_multi)
    assert res_multi["positive_prompt"] == "lush mountain backdrop"
    assert res_multi["positive_prompts"] == ["red sports car", "lush mountain backdrop", "clear blue sky"]
    assert res_multi["regions"] == [
        {"positive_prompt": "red sports car"},
        {"positive_prompt": "clear blue sky"},
    ]
    assert res_multi["negative_prompt"] == "lowres, overexposed"
    assert res_multi["negative_prompts"] == ["lowres", "overexposed"]

    # 3. All masked items fallback to joining non-empty prompts
    pos_all_masked = [
        SimpleNamespace(prompt="masked one", mask=SimpleNamespace(tensor_name="m1")),
        SimpleNamespace(prompt="masked two", mask=SimpleNamespace(tensor_name="m2")),
    ]
    res_all_masked = extract_conditioning_metadata(pos_all_masked)
    assert res_all_masked["positive_prompt"] == "masked one, masked two"
    assert res_all_masked["positive_prompts"] == ["masked one", "masked two"]

    # 4. Standalone submodel attributes and modifier parameters
    pos_special = SimpleNamespace(
        prompt="special test",
        t5_encoder=enc_id,
        qwen3_vl_encoder=enc_id,
        loras=[LoRAField(lora=lora_id, weight=0.75)],
        rebalance_enabled=True,
        rebalance_multiplier=1.2,
        rebalance_weights="1.0,1.0,1.0,1.0,1.0,1.0,1.0,2.5,5.0,1.1,4.0,1.0",
        seed_variance_enabled=True,
        seed_variance_strength=0.8,
        seed_variance_randomize_percent=0.5,
        color_palette=["#aabbcc", "#112233"],
        quantization="int8",
        flux3_caption="detailed flux3 caption",
        layout_prompt="moss layout json",
    )
    res_special = extract_conditioning_metadata(pos_special)
    assert res_special["positive_prompt"] == "special test"
    assert res_special["t5_encoder"] == enc_id
    assert res_special["qwen3_vl_encoder"] == enc_id
    assert len(res_special["loras"]) == 1
    assert res_special["loras"][0]["model"]["key"] == "lora-cond-1"
    assert res_special["loras"][0]["weight"] == 0.75
    assert res_special["krea2_rebalance_enabled"] is True
    assert res_special["krea2_rebalance_multiplier"] == 1.2
    assert res_special["krea2_rebalance_weights"] == "1.0,1.0,1.0,1.0,1.0,1.0,1.0,2.5,5.0,1.1,4.0,1.0"
    assert res_special["krea2_seed_variance_enabled"] is True
    assert res_special["krea2_seed_variance_strength"] == 0.8
    assert isinstance(res_special["krea2_seed_variance_randomize_percent"], float)
    assert res_special["krea2_seed_variance_randomize_percent"] == 0.5
    assert res_special["ideogram4_color_palette"] == ["#aabbcc", "#112233"]
    assert res_special["qwen_image_quantization"] == "int8"
    assert res_special["flux3_caption"] == "detailed flux3 caption"
    assert res_special["moss_image_layout_prompt"] == "moss layout json"

    # 5. Z-Image seed variance modifier parameters
    pos_zimage = SimpleNamespace(
        prompt="z-image prompt",
        qwen3_source=enc_id,
        seed_variance_enabled=True,
        seed_variance_strength=0.6,
        seed_variance_randomize_percent=12.5,
    )
    res_z = extract_conditioning_metadata(pos_zimage)
    assert res_z["z_image_seed_variance_enabled"] is True
    assert res_z["z_image_seed_variance_strength"] == 0.6
    assert isinstance(res_z["z_image_seed_variance_randomize_percent"], float)
    assert res_z["z_image_seed_variance_randomize_percent"] == 12.5


def test_metadata_to_string_collection() -> None:
    ctx = SimpleNamespace()

    # 1. List value from metadata
    meta_list = MetadataField.model_validate({"positive_prompts": ["prompt A", "prompt B"]})
    node_list = MetadataToStringCollectionInvocation.model_validate(
        {
            "id": "node-sc-1",
            "type": "metadata_to_string_collection",
            "label": "positive_prompts",
            "metadata": meta_list.model_dump(),
            "default_value": ["default"],
        }
    )
    out_list = node_list.invoke(ctx)
    assert out_list.collection == ["prompt A", "prompt B"]

    # 2. String value from metadata
    meta_str = MetadataField.model_validate({"positive_prompt": "single prompt"})
    node_str = MetadataToStringCollectionInvocation.model_validate(
        {
            "id": "node-sc-2",
            "type": "metadata_to_string_collection",
            "label": "positive_prompt",
            "metadata": meta_str.model_dump(),
            "default_value": ["default"],
        }
    )
    out_str = node_str.invoke(ctx)
    assert out_str.collection == ["single prompt"]

    # 3. None value -> default_value
    node_none = MetadataToStringCollectionInvocation.model_validate(
        {
            "id": "node-sc-3",
            "type": "metadata_to_string_collection",
            "label": "negative_prompts",
            "metadata": meta_str.model_dump(),
            "default_value": ["fallback"],
        }
    )
    out_none = node_none.invoke(ctx)
    assert out_none.collection == ["fallback"]


def test_denoise_sdxl_refiner_metadata() -> None:
    base_model = _make_model_id(key="sdxl-base", base=BaseModelType.StableDiffusionXL)
    refiner_model = _make_model_id(key="sdxl-refiner", base=BaseModelType.StableDiffusionXLRefiner)

    base_md = MetadataField.model_validate(
        {
            "model": base_model.model_dump(),
            "cfg_scale": 7.5,
            "steps": 40,
            "scheduler": "euler",
            "denoising_start": 0.0,
            "denoising_end": 0.8,
            "positive_prompt": "majestic lion",
            "positive_style_prompt": "cinematic, dramatic lighting",
            "negative_style_prompt": "oversaturated, ugly",
        }
    )

    pos_cond = SimpleNamespace(
        prompt="majestic lion close up",
        style_prompt="photorealistic",
        aesthetic_score=7.0,
    )
    neg_cond = SimpleNamespace(
        prompt="blur",
        style_prompt="lowres, noisy",
        aesthetic_score=2.5,
    )

    refiner_node = DenoiseLatentsInvocation.model_construct(
        unet=UNetField(unet=refiner_model, scheduler=base_model, loras=[]),
        positive_conditioning=pos_cond,
        negative_conditioning=neg_cond,
        steps=20,
        cfg_scale=6.0,
        scheduler="dpmpp_2m",
        denoising_start=0.7,
        denoising_end=1.0,
        cfg_rescale_multiplier=0.0,
        hidiffusion=False,
        hidiffusion_raunet=False,
        hidiffusion_window_attn=False,
        hidiffusion_t1_ratio=0.8,
        hidiffusion_t2_ratio=0.4,
        control=None,
        metadata=base_md,
    )

    md = refiner_node._build_metadata(width=1024, height=1024).root
    # Base pass values preserved
    assert md["model"] == base_model.model_dump()
    assert md["cfg_scale"] == 7.5
    assert md["steps"] == 40
    assert md["scheduler"] == "euler"
    assert md["denoising_start"] == 0.0
    assert md["denoising_end"] == 0.8
    assert md["positive_prompt"] == "majestic lion"
    assert md["positive_style_prompt"] == "cinematic, dramatic lighting"
    assert md["negative_style_prompt"] == "oversaturated, ugly"
    # Refiner values recorded
    assert md["refiner_model"] == refiner_model
    assert md["refiner_cfg_scale"] == 6.0
    assert md["refiner_steps"] == 20
    assert md["refiner_scheduler"] == "dpmpp_2m"
    assert md["refiner_start"] == 0.7
    assert md["refiner_positive_aesthetic_score"] == 7.0
    assert md["refiner_negative_aesthetic_score"] == 2.5
    assert md["refiner_positive_style_prompt"] == "photorealistic"
    assert md["refiner_negative_style_prompt"] == "lowres, noisy"


def test_denoise_ltx2_two_stage_metadata() -> None:
    ltx_tf = _make_model_id(key="ltx2-tf", base=BaseModelType.LTX2)
    stage1_md = MetadataField.model_validate(
        {
            "width": 768,
            "height": 512,
            "num_frames": 97,
            "fps": 24,
        }
    )

    pos_cond = SimpleNamespace(prompt="a waterfall in autumn forest")
    neg_cond = SimpleNamespace(prompt="ugly")

    # Stage 2 with different dimensions and input latents
    ltx2_node = LTX2DenoiseInvocation.model_construct(
        transformer=LTX2TransformerField(transformer=ltx_tf, loras=[]),
        positive_conditioning=pos_cond,
        negative_conditioning=neg_cond,
        width=1280,
        height=768,
        num_frames=97,
        fps=24.0,
        steps=30,
        cfg_scale=3.0,
        audio_cfg_scale=7.0,
        stg_scale=1.0,
        modality_scale=3.0,
        guidance_rescale=0.7,
        schedule="dev",
        seed=123,
        latents=LatentsField(latents_name="stage1_latents"),
        noise_scale=0.5,
        metadata=stage1_md,
    )

    md = ltx2_node._build_metadata().root
    assert md["width"] == 1280
    assert md["height"] == 768
    assert md["ltx2_two_stage"] is True
    assert md["ltx2_base_width"] == 768
    assert md["ltx2_base_height"] == 512
    assert md["positive_prompt"] == "a waterfall in autumn forest"
    assert md["negative_prompt"] == "ugly"


def test_denoise_ltx2_two_stage_refine_cfg1_preserves_stage1_negative_prompt() -> None:
    """Two-stage LTX-2 refine pass at CFG=1.0 preserves guided Stage 1 negative_prompt."""
    ltx_tf = _make_model_id(key="ltx2-tf", base=BaseModelType.LTX2)
    pos_cond = SimpleNamespace(prompt="a waterfall in autumn forest")
    neg_cond = SimpleNamespace(prompt="blurry")

    stage1_node = LTX2DenoiseInvocation.model_construct(
        transformer=LTX2TransformerField(transformer=ltx_tf, loras=[]),
        positive_conditioning=pos_cond,
        negative_conditioning=neg_cond,
        width=768,
        height=512,
        num_frames=97,
        fps=24.0,
        steps=30,
        cfg_scale=3.0,
        audio_cfg_scale=7.0,
        stg_scale=1.0,
        modality_scale=3.0,
        guidance_rescale=0.7,
        schedule="dev",
        seed=123,
        latents=None,
        metadata=None,
    )
    stage1_md = stage1_node._build_metadata()
    assert stage1_md.root["negative_prompt"] == "blurry"

    stage2_node = LTX2DenoiseInvocation.model_construct(
        transformer=LTX2TransformerField(transformer=ltx_tf, loras=[]),
        positive_conditioning=pos_cond,
        negative_conditioning=neg_cond,
        width=1280,
        height=768,
        num_frames=97,
        fps=24.0,
        steps=8,
        cfg_scale=1.0,
        audio_cfg_scale=1.0,
        stg_scale=0.0,
        modality_scale=1.0,
        guidance_rescale=0.0,
        schedule="distilled",
        seed=456,
        latents=LatentsField(latents_name="stage1_latents"),
        noise_scale=0.5,
        metadata=stage1_md,
    )
    md = stage2_node._build_metadata().root
    assert md["negative_prompt"] == "blurry"
    assert md["ltx2_two_stage"] is True
    assert md["ltx2_base_width"] == 768
    assert md["ltx2_base_height"] == 512
    assert md["positive_prompt"] == "a waterfall in autumn forest"


def test_denoise_qwen_image_preserves_distinct_component_source_with_standalone_encoder() -> None:
    """QwenImageDenoiseInvocation preserves a distinct Diffusers component source (for VAE)
    alongside a standalone qwen_vl_encoder."""
    from invokeai.app.invocations.fields import QwenImageConditioningField

    single_file_tf = _make_model_id(key="qwen-tf-single", base=BaseModelType.QwenImage, model_type=ModelType.Main)
    diffusers_src = _make_model_id(key="qwen-diffusers-src", base=BaseModelType.QwenImage, model_type=ModelType.Main)
    standalone_vl = _make_model_id(key="qwen-vl-enc", base=BaseModelType.QwenImage, model_type=ModelType.QwenVLEncoder)

    pos_cond = QwenImageConditioningField(
        conditioning_name="qwen-pos",
        prompt="mountain lake at sunrise",
        qwen_image_qwen_vl_encoder=standalone_vl,
        qwen_image_component_source=diffusers_src,
    )
    node = QwenImageDenoiseInvocation.model_construct(
        transformer=TransformerField(transformer=single_file_tf, loras=[]),
        positive_conditioning=pos_cond,
        vae=None,
        control=None,
        width=1024,
        height=768,
        steps=20,
        cfg_scale=4.0,
        shift=None,
        denoising_start=0.0,
        denoising_end=1.0,
        seed=42,
        metadata=MetadataField.model_validate({"qwen_image_component_source": diffusers_src.model_dump()}),
    )
    md = node._build_metadata().root
    assert md["qwen_image_qwen_vl_encoder"] == standalone_vl
    assert md["qwen_image_component_source"] == diffusers_src


def test_serialize_lora_metadata_preserves_wan_dual_expert_fields_with_conditioning_loras() -> None:
    """Combining Wan dual-expert LoRA dicts with conditioning.loras preserves target/low_noise_weight and deduplicates."""
    from invokeai.app.invocations.metadata import serialize_wan_lora_metadata

    lora_both = _make_model_id(
        key="wan-lora-both", name="Both Expert", base=BaseModelType.Wan, model_type=ModelType.LoRA
    )
    lora_high = _make_model_id(
        key="wan-lora-high", name="High Expert", base=BaseModelType.Wan, model_type=ModelType.LoRA
    )
    lora_cond = _make_model_id(key="wan-lora-cond", name="Cond LoRA", base=BaseModelType.Wan, model_type=ModelType.LoRA)

    wan_loras = serialize_wan_lora_metadata(
        [LoRAField(lora=lora_both, weight=0.8), LoRAField(lora=lora_high, weight=0.6)],
        [LoRAField(lora=lora_both, weight=0.4)],
    )
    cond_updates = extract_conditioning_metadata(
        SimpleNamespace(
            prompt="a cat",
            loras=[
                # Duplicate of wan_loras[0] as a dict with matching target/low_noise_weight -> deduplicated
                {
                    "model": lora_both.model_dump(exclude_none=True),
                    "weight": 0.8,
                    "target": "both",
                    "low_noise_weight": 0.4,
                },
                # Distinct conditioning-only LoRA
                LoRAField(lora=lora_cond, weight=0.5),
            ],
        ),
        None,
    )

    merged = serialize_lora_metadata(wan_loras, cond_updates["loras"])
    assert len(merged) == 3
    assert merged[0]["model"]["key"] == "wan-lora-both"
    assert merged[0]["weight"] == 0.8
    assert merged[0]["target"] == "both"
    assert merged[0]["low_noise_weight"] == 0.4

    assert merged[1]["model"]["key"] == "wan-lora-high"
    assert merged[1]["weight"] == 0.6
    assert merged[1]["target"] == "high"
    assert "low_noise_weight" not in merged[1]

    assert merged[2]["model"]["key"] == "wan-lora-cond"
    assert merged[2]["weight"] == 0.5
    assert "target" not in merged[2]

    # Also verify end-to-end via WanDenoiseInvocation._build_metadata()
    wan_tf = _make_model_id(key="wan-tf", base=BaseModelType.Wan)
    wan_node = WanDenoiseInvocation.model_construct(
        transformer=WanTransformerField(
            transformer=wan_tf,
            loras=[LoRAField(lora=lora_both, weight=0.8)],
            loras_low_noise=[LoRAField(lora=lora_both, weight=0.4)],
        ),
        positive_conditioning=SimpleNamespace(
            prompt="a cat",
            loras=[LoRAField(lora=lora_cond, weight=0.5)],
        ),
        negative_conditioning=SimpleNamespace(prompt="blurry"),
        width=832,
        height=480,
        num_frames=1,
        steps=20,
        cfg_scale=5.0,
        seed=42,
    )
    md = wan_node._build_metadata().root
    assert len(md["loras"]) == 2
    assert md["loras"][0]["target"] == "both"
    assert md["loras"][0]["low_noise_weight"] == 0.4
    assert md["loras"][1]["model"]["key"] == "wan-lora-cond"
    assert md["loras"][1]["weight"] == 0.5


def test_build_denoise_metadata_preserves_single_masked_region_and_pops_stale_lists() -> None:
    """Single masked conditioning keeps both positive_prompt and regions while popping stale positive_prompts."""
    existing = MetadataField.model_validate(
        {
            "positive_prompts": ["old prompt 1", "old prompt 2"],
            "regions": [{"positive_prompt": "old region"}],
        }
    )

    masked_updates = extract_conditioning_metadata(
        SimpleNamespace(prompt="masked hero", mask=TensorField(tensor_name="region_mask")),
        None,
    )
    masked_md = build_denoise_metadata(existing, masked_updates).root
    assert masked_md["positive_prompt"] == "masked hero"
    assert masked_md["regions"] == [{"positive_prompt": "masked hero"}]
    assert "positive_prompts" not in masked_md

    # Unmasked single conditioning still clears stale positive_prompts and regions
    unmasked_updates = extract_conditioning_metadata(SimpleNamespace(prompt="plain prompt"), None)
    unmasked_md = build_denoise_metadata(existing, unmasked_updates).root
    assert unmasked_md["positive_prompt"] == "plain prompt"
    assert "positive_prompts" not in unmasked_md
    assert "regions" not in unmasked_md


def test_denoise_sdxl_refiner_preserves_base_collections_and_prefixes_without_base_model() -> None:
    base_model = _make_model_id(key="sdxl-base", base=BaseModelType.StableDiffusionXL)
    refiner_model = _make_model_id(key="sdxl-refiner", base=BaseModelType.StableDiffusionXLRefiner)
    mask = TensorField(tensor_name="ref-mask")

    # 1. With incoming base model, prompts, collections, and regions: base stays coherent (no refiner mixing)
    base_md = MetadataField.model_validate(
        {
            "model": base_model.model_dump(),
            "positive_prompt": "base hero",
            "positive_prompts": ["base hero", "base sky"],
            "negative_prompt": "base blur",
            "negative_prompts": ["base blur"],
            "regions": [{"positive_prompt": "base sky"}],
            "positive_style_prompt": "base style",
            "negative_style_prompt": "base neg style",
            "cfg_scale": 7.5,
            "steps": 30,
            "scheduler": "euler",
        }
    )
    refiner_pos = [
        SimpleNamespace(prompt="refiner global", style_prompt="refiner style", aesthetic_score=7.2, mask=None),
        SimpleNamespace(prompt="refiner masked", style_prompt="ignored", aesthetic_score=1.0, mask=mask),
    ]
    refiner_neg = [
        SimpleNamespace(prompt="refiner neg", style_prompt="refiner neg style", aesthetic_score=2.1, mask=None),
        SimpleNamespace(prompt="refiner neg masked", mask=mask),
    ]
    refiner_with_base = (
        DenoiseLatentsInvocation.model_construct(
            unet=UNetField(unet=refiner_model, scheduler=base_model, loras=[]),
            positive_conditioning=refiner_pos,
            negative_conditioning=refiner_neg,
            steps=12,
            cfg_scale=5.5,
            scheduler="dpmpp_2m",
            denoising_start=0.8,
            denoising_end=1.0,
            cfg_rescale_multiplier=0.0,
            hidiffusion=False,
            hidiffusion_raunet=False,
            hidiffusion_window_attn=False,
            hidiffusion_t1_ratio=0.4,
            hidiffusion_t2_ratio=0.0,
            control=None,
            metadata=base_md,
        )
        ._build_metadata(width=1024, height=1024)
        .root
    )

    assert refiner_with_base["model"] == base_model.model_dump()
    assert refiner_with_base["positive_prompt"] == "base hero"
    assert refiner_with_base["positive_prompts"] == ["base hero", "base sky"]
    assert refiner_with_base["negative_prompt"] == "base blur"
    assert refiner_with_base["negative_prompts"] == ["base blur"]
    assert refiner_with_base["regions"] == [{"positive_prompt": "base sky"}]
    assert refiner_with_base["positive_style_prompt"] == "base style"
    assert refiner_with_base["negative_style_prompt"] == "base neg style"
    assert refiner_with_base["refiner_model"] == refiner_model
    assert refiner_with_base["refiner_cfg_scale"] == 5.5
    assert refiner_with_base["refiner_steps"] == 12
    assert refiner_with_base["refiner_scheduler"] == "dpmpp_2m"
    assert refiner_with_base["refiner_start"] == 0.8
    assert refiner_with_base["refiner_positive_style_prompt"] == "refiner style"
    assert refiner_with_base["refiner_negative_style_prompt"] == "refiner neg style"
    assert refiner_with_base["refiner_positive_aesthetic_score"] == 7.2
    assert refiner_with_base["refiner_negative_aesthetic_score"] == 2.1

    # 2. Without incoming model (empty dict AND None): refiner fields still land under refiner_* only
    for empty_md in (MetadataField.model_validate({}), None):
        md = (
            DenoiseLatentsInvocation.model_construct(
                unet=UNetField(unet=refiner_model, scheduler=base_model, loras=[]),
                positive_conditioning=refiner_pos[0],
                negative_conditioning=refiner_neg[0],
                steps=10,
                cfg_scale=4.5,
                scheduler="heun",
                denoising_start=0.75,
                denoising_end=1.0,
                cfg_rescale_multiplier=0.0,
                hidiffusion=False,
                hidiffusion_raunet=False,
                hidiffusion_window_attn=False,
                hidiffusion_t1_ratio=0.4,
                hidiffusion_t2_ratio=0.0,
                control=None,
                metadata=empty_md,
            )
            ._build_metadata(width=1024, height=1024)
            .root
        )

        assert md["refiner_model"] == refiner_model
        assert md["refiner_cfg_scale"] == 4.5
        assert md["refiner_steps"] == 10
        assert md["refiner_scheduler"] == "heun"
        assert md["refiner_start"] == 0.75
        assert md["refiner_positive_style_prompt"] == "refiner style"
        assert md["refiner_negative_style_prompt"] == "refiner neg style"
        assert md["refiner_positive_aesthetic_score"] == 7.2
        assert md["refiner_negative_aesthetic_score"] == 2.1
        for forbidden in (
            "model",
            "cfg_scale",
            "steps",
            "scheduler",
            "denoising_start",
            "denoising_end",
            "positive_style_prompt",
            "negative_style_prompt",
            "positive_aesthetic_score",
            "negative_aesthetic_score",
        ):
            assert forbidden not in md, f"Unexpected unprefixed key {forbidden} on refiner metadata"

    # 3. Regions-only base metadata (no prompt keys, no model) must not have its regions wiped by refiner
    regions_only_md = MetadataField.model_validate({"regions": [{"positive_prompt": "base sky"}]})
    regions_result = (
        DenoiseLatentsInvocation.model_construct(
            unet=UNetField(unet=refiner_model, scheduler=base_model, loras=[]),
            positive_conditioning=refiner_pos[0],
            negative_conditioning=refiner_neg[0],
            steps=10,
            cfg_scale=4.5,
            scheduler="heun",
            denoising_start=0.75,
            denoising_end=1.0,
            cfg_rescale_multiplier=0.0,
            hidiffusion=False,
            hidiffusion_raunet=False,
            hidiffusion_window_attn=False,
            hidiffusion_t1_ratio=0.4,
            hidiffusion_t2_ratio=0.0,
            control=None,
            metadata=regions_only_md,
        )
        ._build_metadata(width=1024, height=1024)
        .root
    )
    assert regions_result["regions"] == [{"positive_prompt": "base sky"}]
    assert "positive_prompt" not in regions_result
    assert regions_result["refiner_model"] == refiner_model

    # 4. positive_prompt without incoming model: base prompt stays intact, refiner fields stay prefixed
    prompt_only_md = MetadataField.model_validate({"positive_prompt": "base hero"})
    prompt_only_result = (
        DenoiseLatentsInvocation.model_construct(
            unet=UNetField(unet=refiner_model, scheduler=base_model, loras=[]),
            positive_conditioning=refiner_pos,
            negative_conditioning=refiner_neg[0],
            steps=10,
            cfg_scale=4.5,
            scheduler="heun",
            denoising_start=0.75,
            denoising_end=1.0,
            cfg_rescale_multiplier=0.0,
            hidiffusion=False,
            hidiffusion_raunet=False,
            hidiffusion_window_attn=False,
            hidiffusion_t1_ratio=0.4,
            hidiffusion_t2_ratio=0.0,
            control=None,
            metadata=prompt_only_md,
        )
        ._build_metadata(width=1024, height=1024)
        .root
    )
    assert prompt_only_result["positive_prompt"] == "base hero"
    assert "positive_prompts" not in prompt_only_result
    assert "regions" not in prompt_only_result
    assert prompt_only_result["refiner_model"] == refiner_model
    assert prompt_only_result["refiner_positive_style_prompt"] == "refiner style"


def test_lora_component_targeting_preserves_encoder_only_and_collapses_both() -> None:
    """Encoder-only LoRAs keep target='text_encoder'; encoder+denoiser collapses to untargeted."""
    from invokeai.app.invocations.fields import QwenImageConditioningField
    from invokeai.app.invocations.metadata import extract_loras_metadata

    tf_model = ModelIdentifierField(
        key="qwen-tf", hash="h-tf", name="Qwen TF", base=BaseModelType.QwenImage, type=ModelType.Main
    )
    lora_id = ModelIdentifierField(
        key="qwen-lora", hash="h-l", name="Qwen LoRA", base=BaseModelType.QwenImage, type=ModelType.LoRA
    )
    encoder_loras = extract_loras_metadata([LoRAField(lora=lora_id, weight=0.8)], target="text_encoder")
    assert encoder_loras is not None
    assert encoder_loras[0].target == "text_encoder"

    pos = QwenImageConditioningField(conditioning_name="q-pos", prompt="cat", loras=encoder_loras)
    plain_pos = QwenImageConditioningField(conditioning_name="q-pos-plain", prompt="cat")

    tf_only_md = (
        QwenImageDenoiseInvocation.model_construct(
            transformer=TransformerField(transformer=tf_model, loras=[LoRAField(lora=lora_id, weight=0.8)]),
            positive_conditioning=plain_pos,
            vae=None,
            control=None,
            width=512,
            height=512,
            steps=8,
            cfg_scale=4.0,
            shift=None,
            denoising_start=0.0,
            denoising_end=1.0,
            seed=1,
        )
        ._build_metadata()
        .root
    )
    assert tf_only_md["loras"] == [
        {"model": lora_id.model_dump(exclude_none=True), "weight": 0.8, "target": "transformer"}
    ]

    enc_only_md = (
        QwenImageDenoiseInvocation.model_construct(
            transformer=TransformerField(transformer=tf_model, loras=[]),
            positive_conditioning=pos,
            vae=None,
            control=None,
            width=512,
            height=512,
            steps=8,
            cfg_scale=4.0,
            shift=None,
            denoising_start=0.0,
            denoising_end=1.0,
            seed=1,
        )
        ._build_metadata()
        .root
    )
    assert enc_only_md["loras"] == [
        {"model": lora_id.model_dump(exclude_none=True), "weight": 0.8, "target": "text_encoder"}
    ]

    both_md = (
        QwenImageDenoiseInvocation.model_construct(
            transformer=TransformerField(transformer=tf_model, loras=[LoRAField(lora=lora_id, weight=0.8)]),
            positive_conditioning=pos,
            vae=None,
            control=None,
            width=512,
            height=512,
            steps=8,
            cfg_scale=4.0,
            shift=None,
            denoising_start=0.0,
            denoising_end=1.0,
            seed=1,
        )
        ._build_metadata()
        .root
    )
    assert both_md["loras"] == [{"model": lora_id.model_dump(exclude_none=True), "weight": 0.8}]
    assert "target" not in both_md["loras"][0]
    assert enc_only_md["loras"] != both_md["loras"]
    assert tf_only_md["loras"] != both_md["loras"]

    # Explicit transformer/unet target collapses with text_encoder without mutating caller dicts.
    enc_dict = {"model": lora_id.model_dump(exclude_none=True), "weight": 0.8, "target": "text_encoder"}
    tf_dict = {"model": lora_id.model_dump(exclude_none=True), "weight": 0.8, "target": "transformer"}
    unet_dict = {"model": lora_id.model_dump(exclude_none=True), "weight": 0.8, "target": "unet"}
    assert serialize_lora_metadata([tf_dict], [enc_dict]) == [
        {"model": lora_id.model_dump(exclude_none=True), "weight": 0.8}
    ]
    assert serialize_lora_metadata([enc_dict], [unet_dict]) == [
        {"model": lora_id.model_dump(exclude_none=True), "weight": 0.8}
    ]
    assert enc_dict["target"] == "text_encoder"
    assert tf_dict["target"] == "transformer"
    assert unet_dict["target"] == "unet"

    # Denoiser-only explicit target and duplicate encoder entries are preserved.
    assert serialize_lora_metadata([tf_dict], []) == [tf_dict]
    assert serialize_lora_metadata([enc_dict], [dict(enc_dict)]) == [enc_dict]

    # Wan dual-expert entries remain untouched alongside text_encoder entries.
    wan_high = {"model": lora_id.model_dump(exclude_none=True), "weight": 0.8, "target": "high"}
    wan_merged = serialize_lora_metadata([wan_high], [enc_dict])
    assert len(wan_merged) == 2
    assert wan_merged[0]["target"] == "high"
    assert wan_merged[1]["target"] == "text_encoder"


def test_cfg_1_omits_negative_conditioning_metadata() -> None:
    """At CFG 1.0, negative conditioning prompt/LoRA/variance must not be recorded on CFG-gated denoisers."""
    from invokeai.app.invocations.fields import (
        AnimaConditioningField,
        ErnieImageConditioningField,
        Flux3ConditioningField,
        Krea2ConditioningField,
        LoRAMetadataField,
        LTX2ConditioningField,
        MossImageConditioningField,
        QwenImageConditioningField,
        SD3ConditioningField,
        WanConditioningField,
        ZImageConditioningField,
    )

    lora_id = ModelIdentifierField(
        key="neg-lora", hash="h-neg", name="Neg LoRA", base=BaseModelType.QwenImage, type=ModelType.LoRA
    )
    neg_lora = LoRAMetadataField(model=lora_id, weight=0.7, target="text_encoder")
    tf_id = ModelIdentifierField(key="tf", hash="h-tf", name="TF", base=BaseModelType.QwenImage, type=ModelType.Main)

    # Qwen Image: CFG 1.0 vs 4.0 with negative-only LoRA
    q_pos = QwenImageConditioningField(conditioning_name="q-p", prompt="pos qwen")
    q_neg = QwenImageConditioningField(conditioning_name="q-n", prompt="neg qwen", loras=[neg_lora])
    q_cfg1 = (
        QwenImageDenoiseInvocation.model_construct(
            transformer=TransformerField(transformer=tf_id, loras=[]),
            positive_conditioning=q_pos,
            negative_conditioning=q_neg,
            vae=None,
            control=None,
            width=512,
            height=512,
            steps=8,
            cfg_scale=1.0,
            shift=None,
            denoising_start=0.0,
            denoising_end=1.0,
            seed=1,
        )
        ._build_metadata()
        .root
    )
    q_cfg4 = (
        QwenImageDenoiseInvocation.model_construct(
            transformer=TransformerField(transformer=tf_id, loras=[]),
            positive_conditioning=q_pos,
            negative_conditioning=q_neg,
            vae=None,
            control=None,
            width=512,
            height=512,
            steps=8,
            cfg_scale=4.0,
            shift=None,
            denoising_start=0.0,
            denoising_end=1.0,
            seed=1,
        )
        ._build_metadata()
        .root
    )
    assert "negative_prompt" not in q_cfg1
    assert q_cfg1["loras"] == []
    assert q_cfg4["negative_prompt"] == "neg qwen"
    assert q_cfg4["loras"] == [
        {"model": lora_id.model_dump(exclude_none=True), "weight": 0.7, "target": "text_encoder", "branch": "negative"}
    ]

    # Z-Image: CFG 1.0 vs 4.0 with negative-only seed variance
    z_pos = ZImageConditioningField(conditioning_name="z-p", prompt="pos z")
    z_neg = ZImageConditioningField(
        conditioning_name="z-n",
        prompt="neg z",
        seed_variance_enabled=True,
        seed_variance_strength=0.5,
        seed_variance_randomize_percent=25.0,
        seed_variance_seed=19,
    )
    z_cfg1 = (
        ZImageDenoiseInvocation.model_construct(
            transformer=TransformerField(transformer=tf_id, loras=[]),
            positive_conditioning=z_pos,
            negative_conditioning=z_neg,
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
            seed=1,
        )
        ._build_metadata()
        .root
    )
    z_cfg4 = (
        ZImageDenoiseInvocation.model_construct(
            transformer=TransformerField(transformer=tf_id, loras=[]),
            positive_conditioning=z_pos,
            negative_conditioning=z_neg,
            vae=None,
            control=None,
            noise=None,
            latents=None,
            width=512,
            height=512,
            steps=8,
            guidance_scale=4.0,
            shift=None,
            scheduler="euler",
            denoising_start=0.0,
            denoising_end=1.0,
            add_noise=True,
            seed=1,
        )
        ._build_metadata()
        .root
    )
    assert "negative_prompt" not in z_cfg1
    assert "z_image_seed_variance_enabled" not in z_cfg1
    assert z_cfg4["negative_prompt"] == "neg z"
    assert "z_image_seed_variance_enabled" not in z_cfg4

    # Other CFG-gated denoisers at CFG 1.0 vs active CFG
    other_cases = [
        (
            AnimaDenoiseInvocation.model_construct(
                transformer=TransformerField(transformer=tf_id, loras=[]),
                positive_conditioning=AnimaConditioningField(conditioning_name="p", prompt="pos"),
                negative_conditioning=AnimaConditioningField(conditioning_name="n", prompt="neg", loras=[neg_lora]),
                control_lllite=None,
                noise=None,
                latents=None,
                width=512,
                height=512,
                steps=8,
                guidance_scale=1.0,
                scheduler="euler",
                denoising_start=0.0,
                denoising_end=1.0,
                add_noise=True,
                seed=1,
            ),
            False,
        ),
        (
            ErnieImageDenoiseInvocation.model_construct(
                transformer=TransformerField(transformer=tf_id, loras=[]),
                positive_conditioning=ErnieImageConditioningField(conditioning_name="p", prompt="pos"),
                negative_conditioning=ErnieImageConditioningField(conditioning_name="n", prompt="neg"),
                latents=None,
                width=512,
                height=512,
                steps=8,
                guidance_scale=1.0,
                scheduler="euler",
                denoising_start=0.0,
                denoising_end=1.0,
                add_noise=True,
                seed=1,
            ),
            False,
        ),
        (
            Flux3DenoiseInvocation.model_construct(
                transformer=TransformerField(transformer=tf_id, loras=[]),
                vae=VAEField(vae=tf_id),
                positive_conditioning=Flux3ConditioningField(conditioning_name="p", prompt="pos"),
                negative_conditioning=Flux3ConditioningField(conditioning_name="n", prompt="neg", loras=[neg_lora]),
                width=512,
                height=512,
                steps=8,
                cfg_scale=1.0,
                denoising_start=0.0,
                denoising_end=1.0,
                add_noise=True,
                seed=1,
            ),
            False,
        ),
        (
            Krea2DenoiseInvocation.model_construct(
                transformer=TransformerField(transformer=tf_id, loras=[]),
                positive_conditioning=Krea2ConditioningField(conditioning_name="p", prompt="pos"),
                negative_conditioning=Krea2ConditioningField(conditioning_name="n", prompt="neg", loras=[neg_lora]),
                width=512,
                height=512,
                steps=4,
                cfg_scale=[1.0, 1.0, 4.0, 4.0],
                denoising_start=0.0,
                denoising_end=0.5,
                seed=1,
            ),
            False,
        ),
        (
            MossImageDenoiseInvocation.model_construct(
                transformer=TransformerField(transformer=tf_id, loras=[]),
                positive_conditioning=MossImageConditioningField(conditioning_name="p", prompt="pos"),
                negative_conditioning=MossImageConditioningField(conditioning_name="n", prompt="neg"),
                width=512,
                height=512,
                steps=8,
                cfg_scale=1.0,
                denoising_start=0.0,
                denoising_end=1.0,
                seed=1,
                uncond_skip_layers=[],
            ),
            False,
        ),
        (
            SD3DenoiseInvocation.model_construct(
                transformer=TransformerField(transformer=tf_id, loras=[]),
                positive_conditioning=SD3ConditioningField(conditioning_name="p", prompt="pos"),
                negative_conditioning=SD3ConditioningField(conditioning_name="n", prompt="neg", loras=[neg_lora]),
                noise=None,
                latents=None,
                width=512,
                height=512,
                steps=8,
                cfg_scale=1.0,
                denoising_start=0.0,
                denoising_end=1.0,
                seed=1,
            ),
            False,
        ),
        (
            WanDenoiseInvocation.model_construct(
                transformer=WanTransformerField(transformer=tf_id, loras=[]),
                positive_conditioning=WanConditioningField(conditioning_name="p", prompt="pos"),
                negative_conditioning=WanConditioningField(conditioning_name="n", prompt="neg"),
                width=512,
                height=512,
                steps=8,
                guidance_scale=1.0,
                guidance_scale_low_noise=None,
                denoising_start=0.0,
                denoising_end=1.0,
                add_noise=True,
                seed=1,
            ),
            False,
        ),
        (
            WanVideoDenoiseInvocation.model_construct(
                transformer=WanTransformerField(transformer=tf_id, loras=[]),
                positive_conditioning=WanConditioningField(conditioning_name="p", prompt="pos"),
                negative_conditioning=WanConditioningField(conditioning_name="n", prompt="neg"),
                width=512,
                height=512,
                num_frames=5,
                steps=8,
                guidance_scale=1.0,
                guidance_scale_low_noise=None,
                seed=1,
            ),
            False,
        ),
    ]
    for node, expect_neg in other_cases:
        md = node._build_metadata().root
        assert ("negative_prompt" in md) is expect_neg, f"Unexpected negative_prompt on {type(node).__name__}: {md}"
        if "loras" in md:
            assert md["loras"] == [], f"Unexpected negative LoRA on {type(node).__name__}: {md}"

    # LTX-2: distilled override (used_negative_conditioning=False) drops negative even when cfg_scale > 1.0
    ltx_node = LTX2DenoiseInvocation.model_construct(
        transformer=LTX2TransformerField(transformer=tf_id, loras=[]),
        positive_conditioning=LTX2ConditioningField(conditioning_name="p", prompt="pos"),
        negative_conditioning=LTX2ConditioningField(conditioning_name="n", prompt="neg"),
        latents=None,
        width=512,
        height=512,
        num_frames=9,
        fps=24.0,
        steps=8,
        cfg_scale=3.0,
        audio_cfg_scale=3.0,
        stg_scale=0.0,
        modality_scale=1.0,
        guidance_rescale=0.0,
        schedule="distilled",
        seed=1,
    )
    assert "negative_prompt" not in ltx_node._build_metadata(used_negative_conditioning=False).root
    assert ltx_node._build_metadata(used_negative_conditioning=True).root["negative_prompt"] == "neg"

    # LTX-2 direct call with both video & audio CFG at 1.0 also drops negative
    ltx_cfg1 = LTX2DenoiseInvocation.model_construct(
        transformer=LTX2TransformerField(transformer=tf_id, loras=[]),
        positive_conditioning=LTX2ConditioningField(conditioning_name="p", prompt="pos"),
        negative_conditioning=LTX2ConditioningField(conditioning_name="n", prompt="neg"),
        latents=None,
        width=512,
        height=512,
        num_frames=9,
        fps=24.0,
        steps=8,
        cfg_scale=1.0,
        audio_cfg_scale=1.0,
        stg_scale=0.0,
        modality_scale=1.0,
        guidance_rescale=0.0,
        schedule="dev",
        seed=1,
    )
    assert "negative_prompt" not in ltx_cfg1._build_metadata().root

    # Qwen-Image-2.1, FLUX, and FLUX.2: CFG 1.0 omits negative conditioning, CFG 4.0 keeps it.
    from invokeai.app.invocations.fields import FluxConditioningField, QwenImage21ConditioningField

    q21_pos = QwenImage21ConditioningField(conditioning_name="q21-p", prompt="pos q21")
    q21_neg = QwenImage21ConditioningField(conditioning_name="q21-n", prompt="neg q21")
    for cfg, expect_neg in ((1.0, False), (4.0, True)):
        md = (
            QwenImage21DenoiseInvocation.model_construct(
                transformer=TransformerField(transformer=tf_id, loras=[]),
                positive_conditioning=q21_pos,
                negative_conditioning=q21_neg,
                width=512,
                height=512,
                steps=8,
                cfg_scale=cfg,
                denoising_start=0.0,
                denoising_end=1.0,
                seed=1,
            )
            ._build_metadata()
            .root
        )
        assert ("negative_prompt" in md) is expect_neg
        if expect_neg:
            assert md["negative_prompt"] == "neg q21"

    flux_pos = FluxConditioningField(conditioning_name="f-p", prompt="pos flux")
    flux_neg = FluxConditioningField(conditioning_name="f-n", prompt="neg flux", loras=[neg_lora])
    for cfg, expect_neg in ((1.0, False), (4.0, True)):
        f_md = (
            FluxDenoiseInvocation.model_construct(
                transformer=TransformerField(transformer=tf_id, loras=[]),
                positive_text_conditioning=flux_pos,
                negative_text_conditioning=flux_neg,
                control=None,
                ip_adapter=None,
                noise=None,
                latents=None,
                width=512,
                height=512,
                num_steps=8,
                scheduler="euler",
                guidance=3.5,
                cfg_scale=cfg,
                cfg_scale_start_step=0,
                cfg_scale_end_step=-1,
                denoising_start=0.0,
                denoising_end=1.0,
                add_noise=True,
                seed=1,
                dype_preset="off",
                dype_scale=None,
                dype_exponent=None,
            )
            ._build_metadata()
            .root
        )
        assert ("negative_prompt" in f_md) is expect_neg
        assert len(f_md["loras"]) == (1 if expect_neg else 0)

        f2_md = (
            Flux2DenoiseInvocation.model_construct(
                transformer=TransformerField(transformer=tf_id, loras=[]),
                positive_text_conditioning=flux_pos,
                negative_text_conditioning=flux_neg,
                vae=None,
                control=None,
                noise=None,
                latents=None,
                width=512,
                height=512,
                num_steps=8,
                scheduler="euler",
                guidance=3.5,
                cfg_scale=cfg,
                denoising_start=0.0,
                denoising_end=1.0,
                add_noise=True,
                seed=1,
            )
            ._build_metadata()
            .root
        )
        assert ("negative_prompt" in f2_md) is expect_neg
        assert len(f2_md["loras"]) == (1 if expect_neg else 0)

    # FLUX list cfg_scale clipped outside [cfg_scale_start_step, cfg_scale_end_step] omits negative conditioning.
    f_clipped_md = (
        FluxDenoiseInvocation.model_construct(
            transformer=TransformerField(transformer=tf_id, loras=[]),
            positive_text_conditioning=flux_pos,
            negative_text_conditioning=flux_neg,
            control=None,
            ip_adapter=None,
            noise=None,
            latents=None,
            width=512,
            height=512,
            num_steps=4,
            scheduler="euler",
            guidance=3.5,
            cfg_scale=[1.0, 1.0, 4.0, 4.0],
            cfg_scale_start_step=0,
            cfg_scale_end_step=1,
            denoising_start=0.0,
            denoising_end=1.0,
            add_noise=True,
            seed=1,
            dype_preset="off",
            dype_scale=None,
            dype_exponent=None,
        )
        ._build_metadata()
        .root
    )
    assert "negative_prompt" not in f_clipped_md
    assert f_clipped_md["loras"] == []

    # Qwen-Image-2.1 and SD3: clipped per-step lists obey runtime used_negative_conditioning override.
    q21_clipped = QwenImage21DenoiseInvocation.model_construct(
        transformer=TransformerField(transformer=tf_id, loras=[]),
        positive_conditioning=q21_pos,
        negative_conditioning=q21_neg,
        width=512,
        height=512,
        steps=4,
        cfg_scale=[1.0, 1.0, 4.0, 4.0],
        denoising_start=0.0,
        denoising_end=0.5,
        seed=1,
    )
    assert "negative_prompt" not in q21_clipped._build_metadata(used_negative_conditioning=False).root
    assert q21_clipped._build_metadata(used_negative_conditioning=True).root["negative_prompt"] == "neg q21"

    sd3_clipped = SD3DenoiseInvocation.model_construct(
        transformer=TransformerField(transformer=tf_id, loras=[]),
        positive_conditioning=SD3ConditioningField(conditioning_name="p", prompt="pos"),
        negative_conditioning=SD3ConditioningField(conditioning_name="n", prompt="neg", loras=[neg_lora]),
        noise=None,
        latents=None,
        width=512,
        height=512,
        steps=4,
        cfg_scale=[1.0, 1.0, 4.0, 4.0],
        denoising_start=0.0,
        denoising_end=0.5,
        seed=1,
    )
    sd3_off = sd3_clipped._build_metadata(used_negative_conditioning=False).root
    sd3_on = sd3_clipped._build_metadata(used_negative_conditioning=True).root
    assert "negative_prompt" not in sd3_off
    assert sd3_off["loras"] == []
    assert sd3_on["negative_prompt"] == "neg"
    assert len(sd3_on["loras"]) == 1


def test_build_denoise_metadata_clears_stale_compiled_captions() -> None:
    """Switching from compiled caption metadata to plain conditioning must drop stale captions."""
    existing = MetadataField.model_validate(
        {
            "positive_prompt": "old prompt",
            "flux3_caption": "compiled flux3 caption",
            "moss_image_layout_prompt": '{"layout": true}',
            "ideogram4_caption": '{"caption": "old"}',
        }
    )
    plain_md = build_denoise_metadata(existing, {"positive_prompt": "fresh plain prompt"}).root
    assert plain_md["positive_prompt"] == "fresh plain prompt"
    for key in ("flux3_caption", "moss_image_layout_prompt", "ideogram4_caption"):
        assert key not in plain_md

    # When a new compiled caption is emitted, only the other stale captions are cleared.
    new_flux3_md = build_denoise_metadata(
        existing, {"positive_prompt": "new prompt", "flux3_caption": "new flux3 caption"}
    ).root
    assert new_flux3_md["flux3_caption"] == "new flux3 caption"
    assert "moss_image_layout_prompt" not in new_flux3_md
    assert "ideogram4_caption" not in new_flux3_md


def test_krea2_build_metadata_matches_negative_prompt_runs() -> None:
    """Krea2 _build_metadata() reuses _negative_prompt_runs(steps) while staying safe under model_construct()."""
    from invokeai.app.invocations.fields import Krea2ConditioningField

    tf_id = _make_model_id(key="krea2-tf")
    pos = Krea2ConditioningField(conditioning_name="kp", prompt="pos krea2")
    neg = Krea2ConditioningField(conditioning_name="kn", prompt="neg krea2")
    steps = 4
    cfg_schedule = [1.0, 1.0, 4.0, 4.0]

    for (start, end), expected in (((0.0, 0.5), False), ((0.5, 1.0), True), ((0.0, 1.0), True)):
        node = Krea2DenoiseInvocation.model_construct(
            transformer=TransformerField(transformer=tf_id, loras=[]),
            positive_conditioning=pos,
            negative_conditioning=neg,
            cfg_scale=cfg_schedule,
            width=512,
            height=512,
            steps=steps,
            denoising_start=start,
            denoising_end=end,
            seed=7,
            shift=None,
            metadata=None,
        )
        md = node._build_metadata().root
        assert node._negative_prompt_runs(steps) is expected
        assert ("negative_prompt" in md) is expected

    # Partial model_construct() nodes with steps=None or mismatched list length still build metadata safely.
    missing_steps_md = (
        Krea2DenoiseInvocation.model_construct(
            transformer=TransformerField(transformer=tf_id, loras=[]),
            positive_conditioning=pos,
            negative_conditioning=neg,
            cfg_scale=cfg_schedule,
            width=512,
            height=512,
            steps=None,
            denoising_start=0.0,
            denoising_end=1.0,
            seed=7,
            shift=None,
            metadata=None,
        )
        ._build_metadata()
        .root
    )
    assert missing_steps_md["negative_prompt"] == "neg krea2"

    mismatched_md = (
        Krea2DenoiseInvocation.model_construct(
            transformer=TransformerField(transformer=tf_id, loras=[]),
            positive_conditioning=pos,
            negative_conditioning=neg,
            cfg_scale=[1.0, 1.0],
            width=512,
            height=512,
            steps=steps,
            denoising_start=0.0,
            denoising_end=0.5,
            seed=7,
            shift=None,
            metadata=None,
        )
        ._build_metadata()
        .root
    )
    assert "negative_prompt" not in mismatched_md


def test_transformer_only_denoisers_emit_untargeted_loras() -> None:
    """Transformer-only families whose encoders accept no LoRAs emit untargeted LoRA entries for recall."""
    from invokeai.app.invocations.fields import MiniMaxH3ImageConditioningField
    from invokeai.app.invocations.minimax_h3_image.minimax_h3_image_denoise import MiniMaxH3ImageDenoiseInvocation

    tf_id = _make_model_id(key="h3-img-tf", base=BaseModelType.MiniMaxH3)
    lora_id = _make_model_id(key="h3-img-lora", base=BaseModelType.MiniMaxH3, model_type=ModelType.LoRA)
    h3_img_md = (
        MiniMaxH3ImageDenoiseInvocation.model_construct(
            transformer=TransformerField(transformer=tf_id, loras=[LoRAField(lora=lora_id, weight=0.75)]),
            positive_conditioning=MiniMaxH3ImageConditioningField(conditioning_name="h3p", prompt="a lighthouse"),
            vae=None,
            latents=None,
            denoise_mask=None,
            denoising_start=0.0,
            denoising_end=1.0,
            width=2048,
            height=2048,
            seed=11,
            metadata=None,
        )
        ._build_metadata()
        .root
    )
    assert h3_img_md["loras"] == [{"model": lora_id.model_dump(exclude_none=True), "weight": 0.75}]
    assert "target" not in h3_img_md["loras"][0]


def test_sdxl_refiner_preserves_base_adapters_and_non_refiner_clears_stale_refiner_keys() -> None:
    """Audit Bug #5: Chained SDXL refiner with empty lists preserves base LoRAs/ControlNets/T2I/ref_images,
    and a subsequent non-refiner pass with fresh conditioning clears stale refiner_* keys."""
    base_model = _make_model_id(key="sdxl-base", base=BaseModelType.StableDiffusionXL)
    refiner_model = _make_model_id(key="sdxl-refiner", base=BaseModelType.StableDiffusionXLRefiner)
    base_lora = _make_model_id(key="base-lora", base=BaseModelType.StableDiffusionXL, model_type=ModelType.LoRA)
    base_cn = _make_model_id(key="base-cn", base=BaseModelType.StableDiffusionXL, model_type=ModelType.ControlNet)
    base_t2i = _make_model_id(key="base-t2i", base=BaseModelType.StableDiffusionXL, model_type=ModelType.T2IAdapter)
    base_ipa = _make_model_id(key="base-ipa", base=BaseModelType.StableDiffusionXL, model_type=ModelType.IPAdapter)

    base_loras = serialize_lora_metadata([LoRAField(lora=base_lora, weight=0.7)], target="unet")
    base_cns = serialize_adapter_metadata(
        ControlField(
            image=ImageField(image_name="cn.png"),
            control_model=base_cn,
            control_weight=0.8,
            begin_step_percent=0.0,
            end_step_percent=1.0,
            control_mode="balanced",
            resize_mode="just_resize",
        )
    )
    base_t2is = serialize_adapter_metadata(
        T2IAdapterField(
            image=ImageField(image_name="t2i.png"),
            t2i_adapter_model=base_t2i,
            weight=0.5,
            begin_step_percent=0.0,
            end_step_percent=1.0,
            resize_mode="just_resize",
        )
    )
    base_refs = serialize_ip_adapter_ref_images(
        IPAdapterField(
            image=ImageField(image_name="ipa.png"),
            ip_adapter_model=base_ipa,
            image_encoder_model=base_ipa,
            weight=0.6,
            method="full",
            begin_step_percent=0.0,
            end_step_percent=1.0,
        ),
        default_width=1024,
        default_height=1024,
    )

    base_md = MetadataField.model_validate(
        {
            "model": base_model.model_dump(),
            "positive_prompt": "alpine lake",
            "loras": base_loras,
            "controlnets": base_cns,
            "t2iAdapters": base_t2is,
            "ref_images": base_refs,
        }
    )

    refiner_md = DenoiseLatentsInvocation.model_construct(
        unet=UNetField(unet=refiner_model, scheduler=base_model, loras=[]),
        positive_conditioning=SimpleNamespace(
            prompt="refiner prompt", style_prompt="refiner style", aesthetic_score=7.0
        ),
        negative_conditioning=SimpleNamespace(
            prompt="refiner neg", style_prompt="refiner neg style", aesthetic_score=2.0
        ),
        steps=10,
        cfg_scale=5.0,
        scheduler="euler",
        denoising_start=0.8,
        denoising_end=1.0,
        cfg_rescale_multiplier=0.0,
        hidiffusion=False,
        hidiffusion_raunet=False,
        hidiffusion_window_attn=False,
        hidiffusion_auto_ratios=True,
        hidiffusion_t1_ratio=0.0,
        hidiffusion_t2_ratio=0.0,
        control=None,
        ip_adapter=None,
        t2i_adapter=None,
        metadata=base_md,
    )._build_metadata(width=1024, height=1024)
    assert refiner_md.root["loras"] == base_loras
    assert refiner_md.root["refiner_loras"] == []
    assert refiner_md.root["controlnets"] == base_cns
    assert refiner_md.root["t2iAdapters"] == base_t2is
    assert refiner_md.root["ref_images"] == base_refs
    assert refiner_md.root["refiner_model"] == refiner_model

    # Non-refiner pass running with fresh conditioning after a refiner metadata record clears stale refiner_* keys.
    non_refiner_md = (
        DenoiseLatentsInvocation.model_construct(
            unet=UNetField(unet=base_model, scheduler=base_model, loras=[]),
            positive_conditioning=SimpleNamespace(prompt="fresh base prompt"),
            negative_conditioning=SimpleNamespace(prompt="fresh base neg"),
            steps=20,
            cfg_scale=7.0,
            scheduler="euler",
            denoising_start=0.0,
            denoising_end=1.0,
            cfg_rescale_multiplier=0.0,
            hidiffusion=False,
            hidiffusion_raunet=False,
            hidiffusion_window_attn=False,
            hidiffusion_auto_ratios=True,
            hidiffusion_t1_ratio=0.0,
            hidiffusion_t2_ratio=0.0,
            control=None,
            ip_adapter=None,
            t2i_adapter=None,
            metadata=refiner_md,
        )
        ._build_metadata(width=1024, height=1024)
        .root
    )
    assert non_refiner_md["positive_prompt"] == "fresh base prompt"
    for stale_refiner_key in (
        "refiner_model",
        "refiner_cfg_scale",
        "refiner_steps",
        "refiner_scheduler",
        "refiner_start",
        "refiner_loras",
        "refiner_positive_aesthetic_score",
        "refiner_negative_aesthetic_score",
        "refiner_positive_style_prompt",
        "refiner_negative_style_prompt",
    ):
        assert stale_refiner_key not in non_refiner_md
    # Non-refiner pass also keeps authoritative empty lists.
    assert non_refiner_md["loras"] == []
    assert non_refiner_md["controlnets"] == []
    assert non_refiner_md["t2iAdapters"] == []
    assert non_refiner_md["ref_images"] == []

    # Chained refiner with empty unet.loras and non-empty refiner conditioning loras merges both
    # without mutating existing_md.root.
    from invokeai.app.invocations.fields import LoRAMetadataField

    enc_lora = _make_model_id(
        key="ref-enc-lora", base=BaseModelType.StableDiffusionXLRefiner, model_type=ModelType.LoRA
    )
    enc_lora_entry = LoRAMetadataField(model=enc_lora, weight=0.45, target="text_encoder")
    base_md_snapshot = base_md.root.copy()
    merged_refiner_md = (
        DenoiseLatentsInvocation.model_construct(
            unet=UNetField(unet=refiner_model, scheduler=base_model, loras=[]),
            positive_conditioning=SimpleNamespace(prompt="refiner prompt", loras=[enc_lora_entry]),
            negative_conditioning=None,
            steps=10,
            cfg_scale=5.0,
            scheduler="euler",
            denoising_start=0.8,
            denoising_end=1.0,
            cfg_rescale_multiplier=0.0,
            hidiffusion=False,
            hidiffusion_raunet=False,
            hidiffusion_window_attn=False,
            hidiffusion_auto_ratios=True,
            hidiffusion_t1_ratio=0.0,
            hidiffusion_t2_ratio=0.0,
            control=None,
            ip_adapter=None,
            t2i_adapter=None,
            metadata=base_md,
        )
        ._build_metadata(width=1024, height=1024)
        .root
    )
    assert base_md.root == base_md_snapshot
    assert merged_refiner_md["loras"] == base_loras
    assert [
        (item["model"]["key"], item["weight"], item.get("target")) for item in merged_refiner_md["refiner_loras"]
    ] == [("ref-enc-lora", 0.45, "text_encoder")]
    assert merged_refiner_md["controlnets"] == base_cns
    assert merged_refiner_md["t2iAdapters"] == base_t2is
    assert merged_refiner_md["ref_images"] == base_refs

    # Chained refiner with both refiner UNet LoRA and refiner conditioning LoRA keeps base-pass LoRAs
    # untouched in loras and puts refiner LoRAs in refiner_loras without mutating existing_md.root.
    ref_lora = _make_model_id(key="rl", base=BaseModelType.StableDiffusionXLRefiner, model_type=ModelType.LoRA)
    ref_enc_lora_entry = LoRAMetadataField(model=ref_lora, weight=0.5, target="text_encoder_2")
    base_md_before_unet_refiner = base_md.root.copy()
    unet_merged_refiner_md = (
        DenoiseLatentsInvocation.model_construct(
            unet=UNetField(unet=refiner_model, scheduler=base_model, loras=[LoRAField(lora=ref_lora, weight=0.5)]),
            positive_conditioning=SimpleNamespace(prompt="refiner prompt", loras=[ref_enc_lora_entry]),
            negative_conditioning=None,
            steps=10,
            cfg_scale=5.0,
            scheduler="euler",
            denoising_start=0.8,
            denoising_end=1.0,
            cfg_rescale_multiplier=0.0,
            hidiffusion=False,
            hidiffusion_raunet=False,
            hidiffusion_window_attn=False,
            hidiffusion_auto_ratios=True,
            hidiffusion_t1_ratio=0.0,
            hidiffusion_t2_ratio=0.0,
            control=None,
            ip_adapter=None,
            t2i_adapter=None,
            metadata=base_md,
        )
        ._build_metadata(width=1024, height=1024)
        .root
    )
    assert base_md.root == base_md_before_unet_refiner
    assert unet_merged_refiner_md["loras"] == base_loras
    assert [
        (item["model"]["key"], item["weight"], item.get("target")) for item in unet_merged_refiner_md["refiner_loras"]
    ] == [
        ("rl", 0.5, "unet"),
        ("rl", 0.5, "text_encoder_2"),
    ]

    # Standalone refiner (existing_md=None) keeps authoritative empty lists and omits base loras.
    standalone_refiner_md = (
        DenoiseLatentsInvocation.model_construct(
            unet=UNetField(unet=refiner_model, scheduler=base_model, loras=[]),
            positive_conditioning=SimpleNamespace(prompt="standalone refiner"),
            negative_conditioning=None,
            steps=10,
            cfg_scale=5.0,
            scheduler="euler",
            denoising_start=0.8,
            denoising_end=1.0,
            cfg_rescale_multiplier=0.0,
            hidiffusion=False,
            hidiffusion_raunet=False,
            hidiffusion_window_attn=False,
            hidiffusion_auto_ratios=True,
            hidiffusion_t1_ratio=0.0,
            hidiffusion_t2_ratio=0.0,
            control=None,
            ip_adapter=None,
            t2i_adapter=None,
            metadata=None,
        )
        ._build_metadata(width=1024, height=1024)
        .root
    )
    assert "loras" not in standalone_refiner_md
    assert standalone_refiner_md["refiner_loras"] == []
    assert standalone_refiner_md["controlnets"] == []
    assert standalone_refiner_md["t2iAdapters"] == []
    assert standalone_refiner_md["ref_images"] == []


def test_sdxl_refiner_survives_malformed_imported_base_loras() -> None:
    """Chained SDXL refiner must not crash on malformed imported base loras and preserves valid neighbors."""
    from invokeai.app.invocations.fields import LoRAMetadataField

    base_model = _make_model_id(key="sdxl-base", base=BaseModelType.StableDiffusionXL)
    refiner_model = _make_model_id(key="sdxl-refiner", base=BaseModelType.StableDiffusionXLRefiner)
    valid_lora = _make_model_id(key="valid-base-lora", base=BaseModelType.StableDiffusionXL, model_type=ModelType.LoRA)
    bad_weight_lora = _make_model_id(key="bad-w", base=BaseModelType.StableDiffusionXL, model_type=ModelType.LoRA)
    bad_target_lora = _make_model_id(key="bad-t", base=BaseModelType.StableDiffusionXL, model_type=ModelType.LoRA)
    ref_lora = _make_model_id(
        key="ref-unet-lora", base=BaseModelType.StableDiffusionXLRefiner, model_type=ModelType.LoRA
    )
    ref_enc_lora = _make_model_id(
        key="ref-enc-lora", base=BaseModelType.StableDiffusionXLRefiner, model_type=ModelType.LoRA
    )

    imported_loras = [
        {"model": bad_weight_lora.model_dump(exclude_none=True), "weight": "bad"},
        {"model": bad_target_lora.model_dump(exclude_none=True), "weight": 0.5, "target": ["bad"]},
        {"model": valid_lora.model_dump(exclude_none=True), "weight": 0.7, "target": "unet"},
    ]
    base_md = MetadataField.model_validate(
        {
            "model": base_model.model_dump(),
            "positive_prompt": "imported prompt",
            "loras": imported_loras,
        }
    )
    snapshot = base_md.root.copy()

    out = (
        DenoiseLatentsInvocation.model_construct(
            unet=UNetField(unet=refiner_model, scheduler=base_model, loras=[LoRAField(lora=ref_lora, weight=0.5)]),
            positive_conditioning=SimpleNamespace(
                prompt="refiner prompt",
                loras=[LoRAMetadataField(model=ref_enc_lora, weight=0.4, target="text_encoder_2")],
            ),
            negative_conditioning=None,
            steps=10,
            cfg_scale=5.0,
            scheduler="euler",
            denoising_start=0.8,
            denoising_end=1.0,
            cfg_rescale_multiplier=0.0,
            hidiffusion=False,
            hidiffusion_raunet=False,
            hidiffusion_window_attn=False,
            hidiffusion_auto_ratios=True,
            hidiffusion_t1_ratio=0.0,
            hidiffusion_t2_ratio=0.0,
            control=None,
            ip_adapter=None,
            t2i_adapter=None,
            metadata=base_md,
        )
        ._build_metadata(width=1024, height=1024)
        .root
    )

    assert base_md.root == snapshot
    assert out["loras"] == imported_loras
    assert any(item["model"]["key"] == "valid-base-lora" and item["weight"] == 0.7 for item in out["loras"])
    assert [(item["model"]["key"], item["weight"], item.get("target")) for item in out["refiner_loras"]] == [
        ("ref-unet-lora", 0.5, "unet"),
        ("ref-enc-lora", 0.4, "text_encoder_2"),
    ]


def test_sdxl_refiner_preserves_split_text_encoder_loras_in_refiner_loras() -> None:
    """Chained SDXL refiner must reuse split-preserving LoRA merge so asymmetric pos/neg
    encoder LoRAs do not re-collapse into untargeted entries inside refiner_loras."""
    base_model = _make_model_id(key="sdxl-base", base=BaseModelType.StableDiffusionXL)
    refiner_model = _make_model_id(key="sdxl-refiner", base=BaseModelType.StableDiffusionXLRefiner)
    base_lora = _make_model_id(key="base-only", base=BaseModelType.StableDiffusionXL, model_type=ModelType.LoRA)
    ref_lora = _make_model_id(key="rl", base=BaseModelType.StableDiffusionXL, model_type=ModelType.LoRA)
    ref_lora_dict = ref_lora.model_dump(exclude_none=True)

    base_loras = [{"model": base_lora.model_dump(exclude_none=True), "weight": 0.9, "target": "unet"}]
    base_md = MetadataField.model_validate(
        {
            "model": base_model.model_dump(exclude_none=True),
            "positive_prompt": "base hero",
            "loras": base_loras,
        }
    )

    refiner_md = (
        DenoiseLatentsInvocation.model_construct(
            unet=UNetField(unet=refiner_model, scheduler=base_model, loras=[LoRAField(lora=ref_lora, weight=0.5)]),
            positive_conditioning=SimpleNamespace(
                prompt="refiner prompt",
                loras=[
                    {"model": ref_lora_dict, "weight": 0.5, "target": "text_encoder_1"},
                    {"model": ref_lora_dict, "weight": 0.5, "target": "text_encoder_2"},
                ],
            ),
            negative_conditioning=SimpleNamespace(prompt=None, loras=[]),
            steps=10,
            cfg_scale=5.0,
            scheduler="euler",
            denoising_start=0.8,
            denoising_end=1.0,
            cfg_rescale_multiplier=0.0,
            hidiffusion=False,
            hidiffusion_raunet=False,
            hidiffusion_window_attn=False,
            hidiffusion_auto_ratios=True,
            hidiffusion_t1_ratio=0.0,
            hidiffusion_t2_ratio=0.0,
            control=None,
            ip_adapter=None,
            t2i_adapter=None,
            metadata=base_md,
        )
        ._build_metadata(width=1024, height=1024)
        .root
    )
    assert refiner_md["loras"] == base_loras
    assert [
        (e["model"]["key"], e["weight"], e.get("target"), e.get("branch")) for e in refiner_md["refiner_loras"]
    ] == [
        ("rl", 0.5, "unet", None),
        ("rl", 0.5, "text_encoder", "positive"),
    ]
