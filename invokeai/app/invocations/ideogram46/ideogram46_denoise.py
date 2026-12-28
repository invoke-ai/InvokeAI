import copy
import re
from contextlib import ExitStack
from typing import Any, Optional

import torch
import torchvision.transforms as tv_transforms
from torchvision.transforms.functional import resize as tv_resize

from invokeai.app.invocations.baseinvocation import BaseInvocation, Classification, invocation
from invokeai.app.invocations.fields import (
    DenoiseMaskField,
    FieldDescriptions,
    FluxKontextConditioningField,
    Ideogram46ConditioningField,
    Input,
    InputField,
    LatentsField,
    MetadataField,
    WithMetadata,
)
from invokeai.app.invocations.metadata import (
    LatentsMetaOutput,
    build_denoise_metadata,
    serialize_lora_metadata,
)
from invokeai.app.invocations.model import TransformerField, VAEField
from invokeai.app.services.shared.invocation_context import InvocationContext
from invokeai.backend.flux2.ref_image_extension import encode_reference_image
from invokeai.backend.ideogram46.denoise import run_ideogram46_denoise, transformer_compute_dtype
from invokeai.backend.ideogram46.layout import (
    LATENT_DIM,
    PIXELS_PER_IMAGE_TOKEN,
    check_image_size,
    check_reference_token_count,
    denormalize_packed,
    normalize_packed,
    pack_latents,
    pack_reference_latents,
    prepare_reference_image,
    unpack_latents,
)
from invokeai.backend.ideogram46.schedule import DEFAULT_STEPS, ideogram46_sigmas
from invokeai.backend.ideogram46.working_memory import attended_tokens, estimate_ideogram46_denoise_working_memory
from invokeai.backend.model_manager.taxonomy import BaseModelType, ModelType
from invokeai.backend.patches.layer_patcher import LayerPatcher, PatchSpec
from invokeai.backend.patches.lora_conversions.ideogram46_lora_constants import IDEOGRAM46_LORA_TRANSFORMER_PREFIX
from invokeai.backend.patches.model_patch_raw import ModelPatchRaw
from invokeai.backend.patches.sidecar_working_memory import lora_sidecar_bytes
from invokeai.backend.quantization.dequantizing_linear import requires_sidecar_patching
from invokeai.backend.rectified_flow.rectified_flow_inpaint_extension import RectifiedFlowInpaintExtension
from invokeai.backend.stable_diffusion.diffusers_pipeline import PipelineIntermediateState
from invokeai.backend.stable_diffusion.diffusion.conditioning_data import Ideogram46ConditioningInfo
from invokeai.backend.util.devices import TorchDevice
from invokeai.backend.util.fp8 import FP8_STORAGE_DTYPES

# The Linears that read the timestep embedding: it has one row per sample, however long the sequence.
_PER_SAMPLE_LINEAR = re.compile(r"t_embedding\.mlp_(in|out)|adaln_proj|(layers\.\d+|final_layer)\.adaln_modulation")


@invocation(
    "ideogram46_denoise",
    title="Denoise - Ideogram 4.6",
    tags=["image", "ideogram46", "ideogram-4-6"],
    category="latents",
    version="1.0.0",
    classification=Classification.Prototype,
)
class Ideogram46DenoiseInvocation(BaseInvocation, WithMetadata):
    """Runs the Ideogram 4.6 flow-matching denoising loop.

    Text-to-image by default; reference images make it an edit; `latents` (with an optional `denoise_mask`) start it
    from an existing image. Latents travel between nodes as the FLUX.2 VAE's plain ``(1, 32, H/8, W/8)`` tensors, so
    `flux2_vae_encode` and `flux2_vae_decode` are its image-to-latents and latents-to-image nodes.
    """

    latents: Optional[LatentsField] = InputField(
        default=None, description=FieldDescriptions.latents, input=Input.Connection
    )
    denoise_mask: Optional[DenoiseMaskField] = InputField(
        default=None, description=FieldDescriptions.denoise_mask, input=Input.Connection
    )
    denoising_start: float = InputField(default=0.0, ge=0, le=1, description=FieldDescriptions.denoising_start)
    denoising_end: float = InputField(default=1.0, ge=0, le=1, description=FieldDescriptions.denoising_end)
    transformer: TransformerField = InputField(
        description=FieldDescriptions.transformer, input=Input.Connection, title="Transformer"
    )
    positive_conditioning: Ideogram46ConditioningField = InputField(
        description=FieldDescriptions.positive_cond, input=Input.Connection
    )
    negative_conditioning: Optional[Ideogram46ConditioningField] = InputField(
        default=None,
        description="Negative conditioning, used only when the guidance scale is above 1.",
        input=Input.Connection,
    )
    guidance_scale: float = InputField(
        default=1.0,
        ge=1.0,
        le=20.0,
        description="Classifier-free guidance scale. At 1 each step is one transformer pass. Above 1 each step adds a "
        "pass on the negative conditioning, for weights (a LoRA trained with caption dropout) that were trained for it; "
        "the released model was not.",
    )
    width: int = InputField(default=1024, ge=256, le=4096, multiple_of=16, description="Width of the generated image.")
    height: int = InputField(
        default=1024, ge=256, le=4096, multiple_of=16, description="Height of the generated image."
    )
    add_noise: bool = InputField(
        default=True,
        description="Add noise to the init latents for the first sigma. Off continues a partly denoised run, as the "
        "second of two chained passes does; with an inpaint mask the noise is still used to re-noise the kept region.",
    )
    steps: int = InputField(default=DEFAULT_STEPS, gt=0, description=FieldDescriptions.steps)
    seed: int = InputField(default=0, description="Randomness seed for reproducibility.")
    vae: Optional[VAEField] = InputField(
        default=None,
        description="The VAE the reference images are encoded with. Required when reference images are connected.",
        input=Input.Connection,
    )
    reference_images: FluxKontextConditioningField | list[FluxKontextConditioningField] | None = InputField(
        default=None,
        description="Reference images the model edits from. Their latents join the packed sequence between the text "
        "and the image.",
        input=Input.Connection,
        title="Reference Images",
    )

    def _reference_fields(self) -> list[FluxKontextConditioningField]:
        if self.reference_images is None:
            return []
        return self.reference_images if isinstance(self.reference_images, list) else [self.reference_images]

    def _build_metadata(self) -> MetadataField:
        updates: dict[str, Any] = {
            "generation_mode": (
                "ideogram46_inpaint"
                if getattr(self, "denoise_mask", None) is not None
                else ("ideogram46_img2img" if getattr(self, "latents", None) is not None else "ideogram46_txt2img")
            ),
            "width": self.width,
            "height": self.height,
            "steps": self.steps,
            "cfg_scale": self.guidance_scale,
            "denoising_start": self.denoising_start,
            "denoising_end": self.denoising_end,
            "add_noise": self.add_noise,
            "seed": self.seed,
            "model": self.transformer.transformer,
        }
        updates["loras"] = serialize_lora_metadata(getattr(self.transformer, "loras", None))
        return build_denoise_metadata(getattr(self, "metadata", None), updates)

    @torch.no_grad()
    def invoke(self, context: InvocationContext) -> LatentsMetaOutput:
        latents = self._run_diffusion(context).detach().to("cpu")
        name = context.tensors.save(tensor=latents)
        return LatentsMetaOutput.build(
            latents_name=name,
            latents=latents,
            seed=None,
            metadata=self._build_metadata(),
            width=self.width,
            height=self.height,
        )

    def _load_conditioning(
        self, context: InvocationContext, field: Ideogram46ConditioningField
    ) -> Ideogram46ConditioningInfo:
        data = context.conditioning.load(field.conditioning_name)
        assert len(data.conditionings) == 1
        info = data.conditionings[0]
        assert isinstance(info, Ideogram46ConditioningInfo)
        return info

    def _encode_references(
        self, context: InvocationContext, device: torch.device
    ) -> tuple[Optional[torch.Tensor], list[tuple[int, int]]]:
        """The reference images as packed latent tokens ``(tokens, 512)`` and their token grids, encoded before the
        transformer is locked so the VAE does not have to fit beside it."""
        fields = self._reference_fields()
        if not fields:
            return None, []
        if self.vae is None:
            raise ValueError("Reference images need the VAE they are encoded with: connect `vae`.")
        images = [
            prepare_reference_image(context.images.get_pil(field.image.image_name), i) for i, field in enumerate(fields)
        ]
        check_reference_token_count([image.size for image in images])
        vae_info = context.models.load(self.vae.vae)
        tokens: list[torch.Tensor] = []
        grids: list[tuple[int, int]] = []
        for image in images:
            z = encode_reference_image(vae_info, image, tiling="if_attention_materializes")
            packed, grid = pack_reference_latents(z.to(device))
            tokens.append(packed)
            grids.append(grid)
        return torch.cat(tokens, dim=0), grids

    def _prep_inpaint_mask(self, context: InvocationContext, like: torch.Tensor) -> Optional[torch.Tensor]:
        """The mask on the latent grid, ``1`` where the image is regenerated, expanded to ``like``'s shape."""
        if self.denoise_mask is None:
            return None
        mask = 1.0 - context.tensors.load(self.denoise_mask.mask_name)
        mask = tv_resize(
            img=mask,
            size=list(like.shape[-2:]),
            interpolation=tv_transforms.InterpolationMode.BILINEAR,
            antialias=False,
        )
        return mask.to(device=like.device, dtype=like.dtype).expand_as(like)

    def _run_diffusion(self, context: InvocationContext) -> torch.Tensor:
        device = TorchDevice.choose_torch_device()
        check_image_size("The output image", self.width, self.height)
        grid_h, grid_w = self.height // PIXELS_PER_IMAGE_TOKEN, self.width // PIXELS_PER_IMAGE_TOKEN

        references = self._reference_fields()
        positive = self._load_conditioning(context, self.positive_conditioning)
        if positive.with_reference_images and not references:
            raise ValueError(
                "The prompt was encoded for reference images, but none are connected. Encode it again without "
                "`with_reference_images`."
            )
        if references and not positive.with_reference_images:
            raise ValueError(
                "Reference images are connected, but the prompt was encoded without `with_reference_images`. Encode it "
                "again with it on."
            )
        negative: Optional[Ideogram46ConditioningInfo] = None
        if self.guidance_scale != 1.0:
            if self.negative_conditioning is None:
                raise ValueError("A guidance scale above 1 needs a negative prompt: connect `negative_conditioning`.")
            negative = self._load_conditioning(context, self.negative_conditioning)
            if negative.with_reference_images:
                raise ValueError("The negative prompt must be encoded without `with_reference_images`.")

        transformer_config = context.models.get_config(self.transformer.transformer)
        if transformer_config.base is not BaseModelType.Ideogram46 or transformer_config.type is not ModelType.Main:
            raise ValueError(f"'{transformer_config.name}' is not an Ideogram 4.6 transformer.")

        reference_latents, reference_grids = self._encode_references(context, device)

        # Start latents: noise at the first sigma blended with the (normalized) init latents, as flow-matching
        # img2img does everywhere. Noise is N(0, 1) already and is never normalized.
        sigmas = ideogram46_sigmas(self.steps, self.height, self.width, self.denoising_start, self.denoising_end)
        generator = torch.Generator(device="cpu").manual_seed(self.seed)
        noise = torch.randn(1, grid_h * grid_w, LATENT_DIM, generator=generator, dtype=torch.float32).to(device)
        init: Optional[torch.Tensor] = None
        if self.latents is not None:
            init_latents = context.tensors.load(self.latents.latents_name).to(device=device, dtype=torch.float32)
            expected = (self.height // 8, self.width // 8)
            if tuple(init_latents.shape[-2:]) != expected or init_latents.shape[1] != 32:
                raise ValueError(
                    f"The init latents are {tuple(init_latents.shape)}, which is not a {self.width}x{self.height} "
                    f"image in the 32-channel latent space ({expected[1]}x{expected[0]} latents)."
                )
            init = normalize_packed(pack_latents(init_latents[:1]))
            x = sigmas[0] * noise + (1.0 - sigmas[0]) * init if self.add_noise else init
        else:
            if self.denoising_start > 1e-5:
                raise ValueError("denoising_start should be 0 when initial latents are not provided.")
            x = noise

        if len(sigmas) <= 1:
            # Nothing to step: hand the start latents back through the same denormalization.
            return unpack_latents(denormalize_packed(x), grid_h, grid_w)

        inpaint_extension: Optional[RectifiedFlowInpaintExtension] = None
        mask = self._prep_inpaint_mask(context, torch.empty(1, 32, grid_h * 2, grid_w * 2, device=device))
        if mask is not None:
            assert init is not None, "an inpaint mask needs init latents"
            inpaint_extension = RectifiedFlowInpaintExtension(
                init_latents=init, inpaint_mask=pack_latents(mask), noise=noise
            )

        def step_callback(state: PipelineIntermediateState) -> None:
            # The FLUX.2 preview space is the normalized one; see Ideogram 4's node for the measured agreement.
            state.latents = unpack_latents(state.latents.float(), grid_h, grid_w)
            context.util.sd_step_callback(state, BaseModelType.Ideogram46)

        with ExitStack() as stack:
            transformer_info = context.models.load(self.transformer.transformer)
            lora_patches = self._materialize_lora_patches(context)
            compute_dtype = transformer_compute_dtype(transformer_info.model)
            # The conditioning goes to the device in the dtype the transformer computes in, and only that: a float32
            # copy of 53248-wide features would sit there for the whole loop, to be cast again at every step.
            text_features = positive.prompt_embeds.to(device=device, dtype=compute_dtype)
            negative_features = (
                None if negative is None else negative.prompt_embeds.to(device=device, dtype=compute_dtype)
            )
            reference_tokens = 0 if reference_latents is None else int(reference_latents.shape[0])
            negative_tokens = 0 if negative_features is None else int(negative_features.shape[0])
            sidecar_bytes = 0
            if lora_patches:
                model = transformer_info.model
                assert isinstance(model, torch.nn.Module)
                sidecar_bytes = lora_sidecar_bytes(
                    [spec[0] for spec in lora_patches],
                    model,
                    transformer_config.format,
                    prefix=IDEOGRAM46_LORA_TRANSFORMER_PREFIX,
                    rows=attended_tokens(
                        grid_h * grid_w, int(text_features.shape[0]), reference_tokens, negative_tokens
                    ),
                    per_sample_rows={
                        name: 1 for name, _module in model.named_modules() if _PER_SAMPLE_LINEAR.fullmatch(name)
                    },
                    dtype=compute_dtype,
                )
            reservation = estimate_ideogram46_denoise_working_memory(
                transformer_info.model,
                image_tokens=grid_h * grid_w,
                text_tokens=int(text_features.shape[0]),
                reference_tokens=reference_tokens,
                negative_tokens=negative_tokens,
                lora_sidecar_bytes=sidecar_bytes,
                device=device,
                dtype=compute_dtype,
            ).reservation_bytes
            cached_weights, transformer = stack.enter_context(
                transformer_info.model_on_device(working_mem_bytes=reservation)
            )
            # Sidecar patches stay on the device for the whole loop. Quantized weights cannot be patched in place:
            # int8 and nf4 are packed, and an fp8-stored weight is cast per forward.
            use_sidecar = requires_sidecar_patching(transformer, transformer_config.format) or any(
                p.dtype in FP8_STORAGE_DTYPES for p in transformer.parameters()
            )
            # Cast to the dtype the transformer computes in: a model-level guess goes by the first parameter, which on
            # the nf4 build is a packed uint8 weight.
            stack.enter_context(
                LayerPatcher.apply_smart_model_patches(
                    model=transformer,
                    patches=self._materialize_lora_patches(context),
                    prefix=IDEOGRAM46_LORA_TRANSFORMER_PREFIX,
                    dtype=transformer_compute_dtype(transformer),
                    cached_weights=cached_weights,
                    force_sidecar_patching=use_sidecar,
                )
            )
            x = run_ideogram46_denoise(
                transformer=transformer,
                text_features=text_features,
                x=x,
                grid_h=grid_h,
                grid_w=grid_w,
                sigmas=sigmas,
                reference_latents=reference_latents,
                reference_grids=reference_grids,
                guidance_scale=self.guidance_scale,
                negative_features=negative_features,
                inpaint_extension=inpaint_extension,
                step_callback=step_callback,
            )

        return unpack_latents(denormalize_packed(x.float()), grid_h, grid_w)

    def _materialize_lora_patches(self, context: InvocationContext) -> list[PatchSpec]:
        """Every LoRA on 'Transformer' as (patch, weight, cache-pin). A pin can be entered once, so each patcher call
        gets a list of its own; one never entered (the sizing pass before the lock) takes nothing."""
        specs: list[PatchSpec] = []
        for lora in self.transformer.loras:
            lora_info = context.models.load(lora.lora)
            if not isinstance(lora_info.model, ModelPatchRaw):
                raise TypeError(
                    f"Expected ModelPatchRaw for LoRA '{lora.lora.key}', got {type(lora_info.model).__name__}."
                )
            # Copied per application: the cached object must not be moved by patching.
            patch = ModelPatchRaw({key: copy.copy(layer) for key, layer in lora_info.model.layers.items()})
            specs.append((patch, lora.weight, lora_info.model_in_ram()))
        return specs
