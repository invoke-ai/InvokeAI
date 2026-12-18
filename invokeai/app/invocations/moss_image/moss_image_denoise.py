import copy
from collections.abc import Iterator
from contextlib import AbstractContextManager, ExitStack
from typing import Any, Optional

import torch
import torchvision.transforms as tv_transforms
from torchvision.transforms.functional import resize as tv_resize

from invokeai.app.invocations.baseinvocation import BaseInvocation, Classification, invocation
from invokeai.app.invocations.fields import (
    DenoiseMaskField,
    FieldDescriptions,
    Input,
    InputField,
    LatentsField,
    MetadataField,
    MossImageConditioningField,
    WithMetadata,
)
from invokeai.app.invocations.metadata import (
    LatentsMetaOutput,
    build_denoise_metadata,
    serialize_lora_metadata,
)
from invokeai.app.invocations.model import TransformerField, VAEField
from invokeai.app.invocations.moss_image.moss_image_edit_lora import MossImageEditLoRAField
from invokeai.app.invocations.moss_image.moss_image_lora_loader import require_moss_image_lora
from invokeai.app.services.shared.invocation_context import InvocationContext
from invokeai.backend.ernie_image.sampling_utils import patchify_latents
from invokeai.backend.model_manager.load.load_base import LoadedModel
from invokeai.backend.model_manager.taxonomy import BaseModelType
from invokeai.backend.moss_image.denoise import (
    MossImageEdit,
    denoise,
    edit_step_range,
    reference_kv_cache_blocks,
)
from invokeai.backend.moss_image.reference_edit import reference_token_count
from invokeai.backend.moss_image.sampling import get_moss_noise, get_moss_sigmas, to_model_space, to_raw_latent
from invokeai.backend.moss_image.working_memory import estimate_moss_image_denoise_working_memory
from invokeai.backend.patches.layer_patcher import LayerPatcher, PatchSpec
from invokeai.backend.patches.lora_conversions.moss_image_lora_constants import MOSS_IMAGE_LORA_TRANSFORMER_PREFIX
from invokeai.backend.patches.model_patch_raw import ModelPatchRaw
from invokeai.backend.quantization.dequantizing_linear import requires_sidecar_patching
from invokeai.backend.rectified_flow.rectified_flow_inpaint_extension import RectifiedFlowInpaintExtension
from invokeai.backend.stable_diffusion.diffusers_pipeline import PipelineIntermediateState
from invokeai.backend.stable_diffusion.diffusion.conditioning_data import MossImageConditioningInfo
from invokeai.backend.util.devices import TorchDevice

# The FLUX.2 VAE's raw latent, which this node takes and returns: 32 channels at 1/8 of the image size.
MOSS_IMAGE_RAW_LATENT_CHANNELS = 32
MOSS_IMAGE_RAW_LATENT_SCALE = 8


@invocation(
    "moss_image_denoise",
    title="Denoise - MOSS-Image",
    tags=["image", "moss_image", "moss-image"],
    category="image",
    version="1.3.0",
    classification=Classification.Prototype,
)
class MossImageDenoiseInvocation(BaseInvocation, WithMetadata):
    """Run the MOSS-Image denoising loop.

    Takes and returns latents in the FLUX.2 VAE's raw layout, so the FLUX.2 VAE encode and decode nodes work on either
    side. The schedule is the model's own shifted Euler schedule; with CFG the negative branch skips the transformer
    blocks in `uncond_skip_layers`, as the reference pipeline does. The transformer's LoRAs apply to both branches: merged
    into the weights where the build allows it, beside them as sidecars on GGUF, int8 and FP8 Storage builds.

    An edit LoRA conditions both branches on its references, and applies as a sidecar beside the other LoRAs, only on
    the steps between its begin and end percentages; the prompts must be encoded with the same references. Every
    other step runs without the edit LoRA, on the prompts encoded without the references. The schedule runs on
    unchanged across those boundaries. At weight 0 the edit is off.
    """

    latents: Optional[LatentsField] = InputField(
        default=None,
        description="Starting latents for img2img or inpainting: a FLUX.2 VAE encode of the source image.",
        input=Input.Connection,
    )
    denoise_mask: Optional[DenoiseMaskField] = InputField(
        default=None,
        description=FieldDescriptions.denoise_mask,
        input=Input.Connection,
    )
    denoising_start: float = InputField(default=0.0, ge=0, le=1, description=FieldDescriptions.denoising_start)
    denoising_end: float = InputField(default=1.0, ge=0, le=1, description=FieldDescriptions.denoising_end)
    transformer: TransformerField = InputField(
        description=FieldDescriptions.transformer, input=Input.Connection, title="Transformer"
    )
    positive_conditioning: MossImageConditioningField = InputField(
        description=FieldDescriptions.positive_cond, input=Input.Connection
    )
    negative_conditioning: Optional[MossImageConditioningField] = InputField(
        default=None,
        description="Negative conditioning tensor. Required when cfg_scale > 1; an empty prompt is the reference default.",
        input=Input.Connection,
    )
    cfg_scale: float = InputField(default=3.0, ge=1.0, description=FieldDescriptions.cfg_scale, title="CFG Scale")
    # `multiple_of` must equal FeaturesFacet.dimension_grid.
    width: int = InputField(default=1024, gt=0, multiple_of=16, description="Width of the generated image.")
    height: int = InputField(default=1024, gt=0, multiple_of=16, description="Height of the generated image.")
    steps: int = InputField(default=50, gt=0, description=FieldDescriptions.steps)
    seed: int = InputField(default=0, description="Randomness seed for reproducibility.")
    vae: VAEField = InputField(
        description="The FLUX.2 VAE whose BatchNorm statistics define the latent space the transformer denoises in.",
        input=Input.Connection,
    )
    uncond_skip_layers: list[int] = InputField(
        default=[22], description=FieldDescriptions.moss_image_uncond_skip_layers, title="Uncond Skip Layers"
    )
    edit_lora: Optional[MossImageEditLoRAField] = InputField(
        default=None,
        description="An edit LoRA and the references it conditions on, from 'Edit LoRA - MOSS-Image'.",
        input=Input.Connection,
        title="Edit LoRA",
    )

    def _build_metadata(self) -> MetadataField:
        updates: dict[str, Any] = {
            "generation_mode": (
                "moss_image_inpaint"
                if getattr(self, "denoise_mask", None) is not None
                else ("moss_image_img2img" if getattr(self, "latents", None) is not None else "moss_image_txt2img")
            ),
            "width": self.width,
            "height": self.height,
            "steps": self.steps,
            "cfg_scale": self.cfg_scale,
            "denoising_start": self.denoising_start,
            "denoising_end": self.denoising_end,
            "seed": self.seed,
            "model": self.transformer.transformer,
            "moss_image_uncond_skip_layers": list(self.uncond_skip_layers),
        }
        if getattr(self, "vae", None) is not None:
            updates["vae"] = self.vae.vae
        updates["loras"] = serialize_lora_metadata(getattr(self.transformer, "loras", None))

        return build_denoise_metadata(getattr(self, "metadata", None), updates)

    @torch.no_grad()
    def invoke(self, context: InvocationContext) -> LatentsMetaOutput:
        latents = self._run_diffusion(context)
        name = context.tensors.save(tensor=latents)
        return LatentsMetaOutput.build(
            latents_name=name,
            latents=latents,
            seed=None,
            metadata=self._build_metadata(),
            width=self.width,
            height=self.height,
        )

    def _run_diffusion(self, context: InvocationContext) -> torch.Tensor:
        use_cfg = self.cfg_scale > 1.0
        if use_cfg and self.negative_conditioning is None:
            raise ValueError(
                "MOSS-Image needs negative conditioning when cfg_scale > 1. Connect a negative prompt (an empty one is "
                "the reference default), or set cfg_scale to 1."
            )

        self._require_moss_image_loras(context)
        reference_raw = self._load_reference_latents(context)
        positive_info = self._load_conditioning_info(context, self.positive_conditioning)
        negative_info = None
        if use_cfg:
            assert self.negative_conditioning is not None
            negative_info = self._load_conditioning_info(context, self.negative_conditioning)
        self._validate_reference_counts(positive_info, negative_info)
        edit_on = bool(reference_raw)
        init_latents = self._load_init_latents(context)
        if init_latents is None:
            if self.denoise_mask is not None:
                raise ValueError("A denoise mask needs the starting latents it inpaints. Connect latents.")
            if self.denoising_start > 0.0:
                raise ValueError("denoising_start must be 0 when no starting latents are connected.")

        # Nothing to step: hand the starting latents back as they came. The schedule refuses an empty window.
        if self.denoising_start >= self.denoising_end:
            if init_latents is None:
                raise ValueError(
                    f"The denoising window [{self.denoising_start}, {self.denoising_end}] is empty and there are no "
                    "starting latents to return."
                )
            return init_latents

        transformer_info = context.models.load(self.transformer.transformer)
        transformer_config = transformer_info.model.config
        record = context.models.get_config(self.transformer.transformer)
        loras = self._active_loras(context)
        edit_lora_info = None
        edit_patch = None
        if edit_on:
            assert self.edit_lora is not None
            edit_lora_info = context.models.load(self.edit_lora.lora)
            if not isinstance(edit_lora_info.model, ModelPatchRaw):
                raise TypeError(f"Expected ModelPatchRaw for the edit LoRA, got {type(edit_lora_info.model).__name__}.")
            edit_patch = edit_lora_info.model
        skip_layers = self._validated_skip_layers(int(transformer_config.num_layers)) if use_cfg else []

        device = transformer_info.compute_device
        dtype = TorchDevice.choose_bfloat16_safe_dtype(device)

        bn = self._load_vae_bn(context)
        sigmas = get_moss_sigmas(self.steps, self.denoising_start, self.denoising_end)
        references = [to_model_space(raw, bn).to(device) for raw in reference_raw]

        # Drawn on the CPU and already in model space: the reference's noise, the same for a seed on every device.
        noise = get_moss_noise(self.seed, self.height, self.width).to(device)
        inpaint_extension: Optional[RectifiedFlowInpaintExtension] = None
        if init_latents is None:
            x = noise
        else:
            init_model_space = to_model_space(init_latents, bn).to(device)
            x = sigmas[0] * noise + (1.0 - sigmas[0]) * init_model_space
            inpaint_mask = self._prep_inpaint_mask(context, device)
            if inpaint_mask is not None:
                inpaint_extension = RectifiedFlowInpaintExtension(
                    init_latents=init_model_space, inpaint_mask=inpaint_mask, noise=noise
                )

        # Off the edit's active steps the prompts condition without their references; on them, with.
        positive = self._embeds(positive_info, False, device, dtype)
        negative = None if negative_info is None else self._embeds(negative_info, False, device, dtype)
        edit_positive = self._embeds(positive_info, True, device, dtype) if edit_on else None
        edit_negative = None
        if edit_on and negative_info is not None:
            edit_negative = self._embeds(negative_info, True, device, dtype)
        text_dim = int(transformer_config.text_dim)
        named_embeds = (
            ("positive", positive),
            ("negative", negative),
            ("positive", edit_positive),
            ("negative", edit_negative),
        )
        for name, embeds in named_embeds:
            if embeds is not None and embeds.shape[-1] != text_dim:
                raise ValueError(
                    f"The {name} conditioning is {embeds.shape[-1]} wide, but this MOSS-Image transformer reads "
                    f"{text_dim}-wide text: encode the prompt with the Qwen3.5 9B encoder."
                )

        # Read from the unlocked model, before the lock the reservation applies to.
        working_memory = estimate_moss_image_denoise_working_memory(
            transformer_info.model,
            height=self.height,
            width=self.width,
            text_tokens=max(embeds.shape[1] for _, embeds in named_embeds if embeds is not None),
            loras=loras,
            model_format=record.format,
            device=device,
            dtype=dtype,
            edit_lora=edit_patch,
            reference_tokens=reference_token_count(references),
            reference_kv_blocks=(
                reference_kv_cache_blocks(int(transformer_config.num_layers), skip_layers)
                if edit_on and self.edit_lora is not None and self.edit_lora.reference_kv_cache
                else 0
            ),
        )

        def step_callback(state: PipelineIntermediateState) -> None:
            context.util.sd_step_callback(state, BaseModelType.MossImage)

        with ExitStack() as exit_stack:
            (cached_weights, transformer) = exit_stack.enter_context(
                transformer_info.model_on_device(working_memory=working_memory)
            )
            # GGUF, int8 and fp8 weights cannot take an update in place: those LoRAs run as sidecars.
            exit_stack.enter_context(
                LayerPatcher.apply_smart_model_patches(
                    model=transformer,
                    patches=self._lora_iterator(context),
                    prefix=MOSS_IMAGE_LORA_TRANSFORMER_PREFIX,
                    dtype=dtype,
                    cached_weights=cached_weights,
                    force_sidecar_patching=requires_sidecar_patching(transformer, record.format),
                )
            )
            edit = None
            if edit_on:
                assert edit_lora_info is not None and edit_positive is not None
                edit = self._edit(
                    edit_lora_info, references, edit_positive, edit_negative, transformer, len(sigmas) - 1, dtype
                )
            result = denoise(
                transformer=transformer,
                latents=x,
                sigmas=sigmas,
                positive=positive,
                negative=negative,
                cfg_scale=self.cfg_scale,
                uncond_skip_layers=skip_layers,
                step_callback=step_callback,
                inpaint_extension=inpaint_extension,
                edit=edit,
            )

        return to_raw_latent(result, bn).cpu()

    def _edit(
        self,
        edit_lora_info: LoadedModel,
        references: list[torch.Tensor],
        positive: torch.Tensor,
        negative: torch.Tensor | None,
        transformer: torch.nn.Module,
        total_steps: int,
        dtype: torch.dtype,
    ) -> MossImageEdit:
        assert self.edit_lora is not None
        edit_lora = self.edit_lora
        patch = edit_lora_info.model
        assert isinstance(patch, ModelPatchRaw)

        def apply_lora() -> AbstractContextManager[object]:
            # Always a sidecar, in its own scope: leaving the active steps then removes it alone, without
            # restoring weights, and every other LoRA stays applied.
            return LayerPatcher.apply_smart_model_patches(
                model=transformer,
                patches=[(patch, edit_lora.weight, edit_lora_info.model_in_ram())],
                prefix=MOSS_IMAGE_LORA_TRANSFORMER_PREFIX,
                dtype=dtype,
                force_sidecar_patching=True,
            )

        first_step, end_step = edit_step_range(edit_lora.begin_step_percent, edit_lora.end_step_percent, total_steps)
        return MossImageEdit(
            reference_latents=references,
            positive=positive,
            negative=negative,
            first_step=first_step,
            end_step=end_step,
            use_kv_cache=edit_lora.reference_kv_cache,
            apply_lora=apply_lora,
        )

    def _load_reference_latents(self, context: InvocationContext) -> list[torch.Tensor]:
        """The edit LoRA's references in the FLUX.2 raw layout, float32 on the CPU, checked before anything loads.

        Empty without an edit LoRA, or at weight 0, which turns the edit off.
        """
        if self.edit_lora is None:
            return []
        require_moss_image_lora(context, self.edit_lora.lora)
        if any(lora.lora.key == self.edit_lora.lora.key for lora in self.transformer.loras):
            raise ValueError(
                "The edit LoRA is also applied to the transformer as an ordinary LoRA: remove it from the LoRA "
                "loaders, so it applies only with its references."
            )
        if self.edit_lora.weight == 0:
            return []
        references = []
        for index, field in enumerate(self.edit_lora.reference_latents, start=1):
            latents = context.tensors.load(field.latents_name)
            shape = tuple(latents.shape)
            if len(shape) != 4 or shape[:2] != (1, MOSS_IMAGE_RAW_LATENT_CHANNELS) or shape[2] % 2 or shape[3] % 2:
                raise ValueError(
                    f"Edit reference {index} has latent shape {shape}; MOSS-Image takes FLUX.2 VAE latents of shape "
                    f"(1, {MOSS_IMAGE_RAW_LATENT_CHANNELS}, h, w) with even h and w. Encode it with "
                    "'Edit LoRA - MOSS-Image'."
                )
            references.append(latents.to(device="cpu", dtype=torch.float32))
        return references

    def _require_moss_image_loras(self, context: InvocationContext) -> None:
        """Refuse, before anything loads, a LoRA that is not a MOSS-Image one: one applied by another family's loader
        node would be converted for that family's transformer, whose layers this one does not have."""
        for lora in self.transformer.loras:
            require_moss_image_lora(context, lora.lora)

    def _active_loras(self, context: InvocationContext) -> list[ModelPatchRaw]:
        """The patch of each LoRA the patcher applies: those at a weight other than 0. Loaded before the transformer's
        device lock, so the reservation can price them."""
        return [context.models.load(lora.lora).model for lora in self.transformer.loras if lora.weight != 0]

    def _lora_iterator(self, context: InvocationContext) -> Iterator[PatchSpec]:
        for lora in self.transformer.loras:
            lora_info = context.models.load(lora.lora)
            if not isinstance(lora_info.model, ModelPatchRaw):
                raise TypeError(
                    f"Expected ModelPatchRaw for LoRA '{lora.lora.key}', got {type(lora_info.model).__name__}."
                )
            yield (lora_info.model, lora.weight, lora_info.model_in_ram())

    def _load_init_latents(self, context: InvocationContext) -> Optional[torch.Tensor]:
        """The starting latents in the FLUX.2 raw layout, float32 on the CPU, checked against the requested size."""
        if self.latents is None:
            return None
        latents = context.tensors.load(self.latents.latents_name)
        expected = (
            1,
            MOSS_IMAGE_RAW_LATENT_CHANNELS,
            self.height // MOSS_IMAGE_RAW_LATENT_SCALE,
            self.width // MOSS_IMAGE_RAW_LATENT_SCALE,
        )
        if tuple(latents.shape) != expected:
            raise ValueError(
                f"The starting latents have shape {tuple(latents.shape)}, but a {self.width}x{self.height} MOSS-Image "
                f"generation takes FLUX.2 VAE latents of shape {expected}. Encode the image with the FLUX.2 VAE at "
                "the generation size."
            )
        return latents.to(device="cpu", dtype=torch.float32)

    def _validated_skip_layers(self, num_layers: int) -> list[int]:
        """`uncond_skip_layers`, refused with the transformer's real depth before any weight moves to the device."""
        out_of_range = sorted({index for index in self.uncond_skip_layers if not 0 <= index < num_layers})
        if out_of_range:
            raise ValueError(
                f"uncond_skip_layers {out_of_range} out of range: this MOSS-Image transformer has {num_layers} blocks, "
                f"numbered 0 to {num_layers - 1}."
            )
        return list(self.uncond_skip_layers)

    def _load_vae_bn(self, context: InvocationContext) -> torch.nn.BatchNorm2d:
        """A float32 CPU copy of the VAE's BatchNorm, whose running statistics map the raw latent to model space."""
        with context.models.load(self.vae.vae).model_in_ram() as vae:
            bn = getattr(vae, "bn", None)
            if not isinstance(bn, torch.nn.BatchNorm2d) or bn.running_mean is None or bn.running_var is None:
                raise ValueError(
                    f"MOSS-Image needs a FLUX.2 VAE, whose BatchNorm statistics define its latent space; got a "
                    f"{type(vae).__name__} without them."
                )
            return copy.deepcopy(bn).to(device="cpu", dtype=torch.float32)

    def _prep_inpaint_mask(self, context: InvocationContext, device: torch.device) -> Optional[torch.Tensor]:
        """The inpaint mask in model space, 1 where the image is regenerated.

        Resized at the raw latent's resolution and packed like a latent, as FLUX.2 does, so each of a patch's 128
        channels follows the pixel it came from. Not normalized: it is a weight, not a latent.
        """
        if self.denoise_mask is None:
            return None
        mask = 1.0 - context.tensors.load(self.denoise_mask.mask_name).float()
        mask = tv_resize(
            img=mask,
            size=[self.height // MOSS_IMAGE_RAW_LATENT_SCALE, self.width // MOSS_IMAGE_RAW_LATENT_SCALE],
            interpolation=tv_transforms.InterpolationMode.BILINEAR,
            antialias=False,
        )
        mask = mask.expand(1, MOSS_IMAGE_RAW_LATENT_CHANNELS, *mask.shape[-2:])
        return patchify_latents(mask.contiguous()).to(device)

    def _load_conditioning_info(
        self, context: InvocationContext, field: MossImageConditioningField
    ) -> MossImageConditioningInfo:
        conditioning = context.conditioning.load(field.conditioning_name)
        info = conditioning.conditionings[0]
        if not isinstance(info, MossImageConditioningInfo):
            raise TypeError(f"Expected MossImageConditioningInfo, got {type(info).__name__}.")
        return info

    @staticmethod
    def _embeds(
        info: MossImageConditioningInfo, with_references: bool, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        """One prompt's embeddings as a batch of one, (1, L, text_dim): with or without its reference images."""
        embeds = info.prompt_embeds
        if not with_references and info.text_only_embeds is not None:
            embeds = info.text_only_embeds
        return embeds.to(device=device, dtype=dtype).unsqueeze(0)

    def _validate_reference_counts(
        self, positive: MossImageConditioningInfo, negative: Optional[MossImageConditioningInfo]
    ) -> None:
        """Refuse prompts encoded with other reference images than the edit LoRA conditions on: the LoRA reads each
        reference both from the prompt and as latents, in the same order."""
        expected = 0 if self.edit_lora is None else len(self.edit_lora.reference_latents)
        for name, info in (("positive", positive), ("negative", negative)):
            if info is None or info.num_reference_images == expected:
                continue
            if self.edit_lora is None:
                raise ValueError(
                    f"The {name} prompt was encoded with {info.num_reference_images} reference image(s), which only "
                    "an edit LoRA reads: connect 'Edit LoRA - MOSS-Image', or remove the images from the prompt."
                )
            raise ValueError(
                f"The {name} prompt was encoded with {info.num_reference_images} reference image(s), but the edit "
                f"LoRA has {expected}: connect the same images, in the same order, to both prompts and to "
                "'Edit LoRA - MOSS-Image'."
            )
