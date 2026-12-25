"""MiniMax-H3-Image denoise invocation (text-to-image, image-to-image, inpaint, reference edits).

One packed sequence ``[text | reference rows | generated rows]`` goes through one transformer forward per step. The
checkpoint is guidance-distilled and samples a fixed six-step grid with one output head per step: no CFG, no negative
prompt, no scheduler choice. Reference images are encoded here (not by a separate node), from the images the text
encoder presented to its vision tower, so the vision rows and the reference rows always describe the same images.
"""

from contextlib import ExitStack
from typing import Any, Optional

import torch
import torch.nn.functional as F
import torchvision.transforms as tv_transforms
from diffusers import AutoencoderKLMiniMaxH3Image, MiniMaxH3ImageTransformer2DModel
from diffusers.utils.torch_utils import randn_tensor
from PIL import Image
from torchvision.transforms.functional import resize as tv_resize
from tqdm import tqdm

from invokeai.app.invocations.baseinvocation import BaseInvocation, Classification, invocation
from invokeai.app.invocations.fields import (
    DenoiseMaskField,
    FieldDescriptions,
    Input,
    InputField,
    LatentsField,
    MetadataField,
    MiniMaxH3ImageConditioningField,
    WithMetadata,
)
from invokeai.app.invocations.metadata import LatentsMetaOutput, build_denoise_metadata, serialize_lora_metadata
from invokeai.app.invocations.minimax_h3.minimax_h3_denoise import load_preview_decoder
from invokeai.app.invocations.model import TransformerField, VAEField
from invokeai.app.services.session_processor.session_processor_common import CanceledException
from invokeai.app.services.shared.invocation_context import InvocationContext
from invokeai.backend.minimax_h3.denoise_working_memory import estimate_dit_working_memory
from invokeai.backend.minimax_h3.taehv_decoder import TAEH3Decoder
from invokeai.backend.minimax_h3_image.constants import (
    DIMENSION_GRID,
    MAX_DIMENSION,
    MAX_REFERENCES,
    NUM_STEPS,
    VAE_SCALE_FACTOR,
)
from invokeai.backend.minimax_h3_image.packing import build_layout, pack_latents, unpack_latents
from invokeai.backend.minimax_h3_image.references import GenerationInputs, draw_generation_inputs, prepare_references
from invokeai.backend.minimax_h3_image.sampling import (
    build_row_timestep_plan,
    build_schedule,
    euler_step,
    noise_to_step,
    step_range,
)
from invokeai.backend.minimax_h3_image.transformer_pruned import MiniMaxH3ImagePrunedTransformer2DModel
from invokeai.backend.minimax_h3_image.vae import estimate_minimax_h3_image_vae_working_memory
from invokeai.backend.model_manager.load.model_cache.utils import get_effective_device
from invokeai.backend.model_manager.taxonomy import BaseModelType
from invokeai.backend.patches.layer_patcher import LayerPatcher, PatchSpec
from invokeai.backend.patches.lora_conversions.minimax_h3_lora_constants import MINIMAX_H3_LORA_TRANSFORMER_PREFIX
from invokeai.backend.patches.lora_conversions.minimax_h3_lora_conversion_utils import is_minimax_h3_adaln_layer_path
from invokeai.backend.patches.model_patch_raw import ModelPatchRaw
from invokeai.backend.quantization.dequantizing_linear import peak_dequant_transient_bytes, requires_sidecar_patching
from invokeai.backend.rectified_flow.rectified_flow_inpaint_extension import RectifiedFlowInpaintExtension
from invokeai.backend.stable_diffusion.diffusers_pipeline import PipelineIntermediateState
from invokeai.backend.stable_diffusion.diffusion.conditioning_data import MiniMaxH3ImageConditioningInfo
from invokeai.backend.util.cancel_hooks import cancel_before_forward
from invokeai.backend.util.devices import TorchDevice

PREVIEW_MAX_PIXELS = 1024 * 1024
"""Pixel area a TAE preview is decoded at. The decoder's memory grows with the latent area, so decoding every step at
16 MP and more costs gigabytes for a thumbnail; the UI shows the preview scaled down anyway."""


def downscale_preview_latent(latents: torch.Tensor) -> torch.Tensor:
    """``[B, C, H, W]`` latents reduced, at the same aspect ratio, to at most ``PREVIEW_MAX_PIXELS`` of decoded pixels.

    Smaller latents are returned as they are.
    """
    height, width = latents.shape[-2:]
    max_area = PREVIEW_MAX_PIXELS / VAE_SCALE_FACTOR**2
    if height * width <= max_area:
        return latents
    scale = (max_area / (height * width)) ** 0.5
    size = (max(1, int(height * scale)), max(1, int(width * scale)))
    return F.interpolate(latents, size=size, mode="area")


@invocation(
    "minimax_h3_image_denoise",
    title="Denoise - MiniMax-H3-Image",
    tags=["latents", "image", "minimax"],
    category="latents",
    version="1.1.0",
    classification=Classification.Prototype,
)
class MiniMaxH3ImageDenoiseInvocation(BaseInvocation, WithMetadata):
    """Run the MiniMax-H3-Image denoising loop (six fixed steps, guidance distilled in)."""

    transformer: TransformerField = InputField(
        description=FieldDescriptions.transformer, input=Input.Connection, title="Transformer"
    )
    positive_conditioning: MiniMaxH3ImageConditioningField = InputField(
        description=FieldDescriptions.positive_cond, input=Input.Connection
    )
    vae: Optional[VAEField] = InputField(
        default=None,
        description="VAE that encodes the reference images of the conditioning. Required when the prompt was "
        "encoded with reference images.",
        input=Input.Connection,
        title="VAE",
    )
    latents: Optional[LatentsField] = InputField(
        default=None, description=FieldDescriptions.latents, input=Input.Connection
    )
    denoise_mask: Optional[DenoiseMaskField] = InputField(
        default=None, description=FieldDescriptions.denoise_mask, input=Input.Connection
    )
    denoising_start: float = InputField(default=0.0, ge=0, le=1, description=FieldDescriptions.denoising_start)
    denoising_end: float = InputField(default=1.0, ge=0, le=1, description=FieldDescriptions.denoising_end)
    width: int = InputField(
        default=2048,
        ge=DIMENSION_GRID,
        le=MAX_DIMENSION,
        multiple_of=DIMENSION_GRID,
        description="Width of the generated image. Images below 2048 x 2048 pixels are generated larger and "
        "resized back by the graph builder; this node generates at exactly this size.",
    )
    height: int = InputField(
        default=2048,
        ge=DIMENSION_GRID,
        le=MAX_DIMENSION,
        multiple_of=DIMENSION_GRID,
        description="Height of the generated image.",
    )
    seed: int = InputField(default=0, description="Randomness seed for reproducibility.")

    def _build_metadata(self) -> MetadataField:
        if self.denoise_mask is not None:
            generation_mode = "minimax_h3_image_inpaint"
        elif self.latents is not None:
            generation_mode = "minimax_h3_image_img2img"
        else:
            generation_mode = "minimax_h3_image_txt2img"
        updates: dict[str, Any] = {
            "generation_mode": generation_mode,
            "steps": NUM_STEPS,
            "seed": self.seed,
            "model": self.transformer.transformer,
            "loras": serialize_lora_metadata(self.transformer.loras),
        }
        incoming = getattr(self, "metadata", None)
        # A request below the model's minimum area is denoised on a larger canvas and the image resized back to it
        # (the frontend's Generate builder does this), so a size the graph already recorded is the image's and stays.
        if incoming is None or not {"width", "height"} <= incoming.root.keys():
            updates["width"] = self.width
            updates["height"] = self.height
        return build_denoise_metadata(incoming, updates, positive_conditioning=self.positive_conditioning)

    def _validate(self) -> range:
        """Check everything that needs no model or tensor; returns the absolute step indices to run."""
        if self.denoising_start >= self.denoising_end:
            raise ValueError("denoising_start must be less than denoising_end.")
        if self.latents is None and self.denoising_start > 0:
            raise ValueError("Initial latents are required when denoising_start is above 0.")
        if self.denoise_mask is not None and self.latents is None:
            raise ValueError("Initial latents are required when a denoise mask is provided.")
        steps = step_range(self.denoising_start, self.denoising_end)
        if not steps:
            raise ValueError(
                f"denoising_start {self.denoising_start} to denoising_end {self.denoising_end} covers none of the "
                f"{NUM_STEPS} steps of the fixed schedule."
            )
        return steps

    def _load_init_latents(
        self, context: InvocationContext, latent_height: int, latent_width: int, device: torch.device
    ) -> torch.Tensor | None:
        if self.latents is None:
            return None
        init_latents = context.tensors.load(self.latents.latents_name).to(device=device, dtype=torch.float32)
        if init_latents.dim() == 5:
            init_latents = init_latents.squeeze(2)
        if tuple(init_latents.shape[-2:]) != (latent_height, latent_width):
            raise ValueError(
                f"Initial latents are {tuple(init_latents.shape[-2:])}, not the {(latent_height, latent_width)} a "
                f"{self.width}x{self.height} image needs."
            )
        return init_latents

    def _load_inpaint_mask(self, context: InvocationContext, like: torch.Tensor) -> torch.Tensor | None:
        if self.denoise_mask is None:
            return None
        # The stored mask is 1 where the image is preserved; the extension wants 1 where it is regenerated.
        mask = 1.0 - context.tensors.load(self.denoise_mask.mask_name)
        mask = tv_resize(
            img=mask,
            size=list(like.shape[-2:]),
            interpolation=tv_transforms.InterpolationMode.BILINEAR,
            antialias=False,
        )
        return mask.to(device=like.device, dtype=like.dtype)

    def _encode_references(
        self,
        context: InvocationContext,
        image_names: tuple[str, ...],
        latent_height: int,
        latent_width: int,
        generator: torch.Generator,
    ) -> GenerationInputs:
        """Load, prepare and VAE-encode the references and draw every random tensor of the request, in the
        reference pipeline's generator order. The VAE is released when this returns, before the transformer is
        locked."""
        if self.vae is None:
            raise ValueError(
                "The prompt was encoded with reference images, which this node encodes with a VAE. Connect the "
                "VAE of the MiniMax-H3-Image model loader."
            )
        images: list[Image.Image] = [context.images.get_pil(name) for name in image_names]
        prepared = prepare_references(images)
        vae_images = [reference.vae_image for reference in prepared]

        vae_info = context.models.load(self.vae.vae)
        if not isinstance(vae_info.model, AutoencoderKLMiniMaxH3Image):
            raise TypeError(
                f"Expected AutoencoderKLMiniMaxH3Image for the MiniMax-H3-Image VAE, got {type(vae_info.model).__name__}."
            )
        # References are encoded one after the other, so the largest one sets the peak.
        working_memory = max(
            (
                estimate_minimax_h3_image_vae_working_memory(
                    "encode", vae_info.model, image.height, image.width, vae_info.compute_device
                )
                for image in vae_images
            ),
            key=lambda estimate: estimate.reservation_bytes,
        )
        with vae_info.model_on_device(working_memory=working_memory) as (_, vae):
            assert isinstance(vae, AutoencoderKLMiniMaxH3Image)
            return draw_generation_inputs(
                vae, vae_images, latent_height, latent_width, generator, get_effective_device(vae)
            )

    @staticmethod
    def _materialize_lora_patches(context: InvocationContext, transformer: TransformerField) -> list[PatchSpec]:
        """Load every LoRA of the transformer field into (patch, weight, cache-pin) specs. Done before any VRAM lock:
        the patches are read into the RAM cache first."""
        patch_specs: list[PatchSpec] = []
        for lora in transformer.loras:
            lora_info = context.models.load(lora.lora)
            if not isinstance(lora_info.model, ModelPatchRaw):
                raise TypeError(
                    f"Expected ModelPatchRaw for LoRA '{lora.lora.key}', got {type(lora_info.model).__name__}."
                )
            patch_specs.append((lora_info.model, lora.weight, lora_info.model_in_ram()))
        return patch_specs

    @staticmethod
    def _refuse_adaln_patches(patch_specs: list[PatchSpec]) -> None:
        """The AdaLN-pruned transformer has no silu(time embedding) input an AdaLN LoRA layer could be applied to."""
        prefix = MINIMAX_H3_LORA_TRANSFORMER_PREFIX
        for patch, *_ in patch_specs:
            for layer_key in patch.layers:
                layer_path = layer_key.removeprefix(prefix)
                if is_minimax_h3_adaln_layer_path(layer_path):
                    raise ValueError(
                        f"This LoRA updates the AdaLN time conditioning ({layer_path!r}), which the pruned "
                        "MiniMax-H3-Image transformer replaced by a precomputed curve, so the layer cannot be "
                        "applied. Use the full (non-pruned) transformer, or a LoRA without AdaLN layers."
                    )

    @torch.no_grad()
    def invoke(self, context: InvocationContext) -> LatentsMetaOutput:
        steps = self._validate()
        device = TorchDevice.choose_torch_device()

        cond_data = context.conditioning.load(self.positive_conditioning.conditioning_name)
        if len(cond_data.conditionings) != 1 or not isinstance(
            cond_data.conditionings[0], MiniMaxH3ImageConditioningInfo
        ):
            raise ValueError("Expected exactly one MiniMax-H3-Image conditioning.")
        cond_info = cond_data.conditionings[0]
        if len(cond_info.reference_image_names) > MAX_REFERENCES:
            raise ValueError(
                f"At most {MAX_REFERENCES} reference images are supported, the prompt was encoded with "
                f"{len(cond_info.reference_image_names)}."
            )
        if cond_info.reference_image_names and self.vae is None:
            raise ValueError(
                "The prompt was encoded with reference images, which this node encodes with a VAE. Connect the "
                "VAE of the MiniMax-H3-Image model loader."
            )

        latent_height, latent_width = self.height // VAE_SCALE_FACTOR, self.width // VAE_SCALE_FACTOR
        init_latents = self._load_init_latents(context, latent_height, latent_width, device)

        # The seed means the same image on every device: every random tensor comes from one CPU generator.
        generator = torch.Generator("cpu").manual_seed(self.seed)
        transformer_info = context.models.load(self.transformer.transformer)
        transformer_model = transformer_info.model
        if not isinstance(transformer_model, MiniMaxH3ImageTransformer2DModel):
            raise TypeError(
                f"Expected MiniMaxH3ImageTransformer2DModel for the MiniMax-H3-Image transformer, got "
                f"{type(transformer_model).__name__}."
            )
        channels = int(transformer_model.config.in_channels)
        if init_latents is not None and init_latents.shape[1] != channels:
            raise ValueError(
                f"Initial latents have {init_latents.shape[1]} channels; MiniMax-H3-Image reads {channels}."
            )

        if cond_info.reference_image_names:
            inputs = self._encode_references(
                context, cond_info.reference_image_names, latent_height, latent_width, generator
            )
            if inputs.target_noise.shape[1] != channels:
                raise ValueError(
                    f"The VAE has {inputs.target_noise.shape[1]} latent channels, the transformer reads {channels}."
                )
            noise = inputs.target_noise.to(device)
            reference_rows = inputs.reference_rows.to(device=device, dtype=torch.float32)
            reference_grids = inputs.reference_grids
        else:
            noise = randn_tensor(
                (1, channels, 1, latent_height, latent_width), generator=generator, device=device, dtype=torch.float32
            )[:, :, 0]
            reference_rows = torch.empty((0, channels * 4), device=device)
            reference_grids = []
        num_reference_rows = reference_rows.shape[0]

        timesteps, sigmas = build_schedule()
        first_step = steps.start
        target = noise if init_latents is None else noise_to_step(init_latents, noise, sigmas, first_step)
        inpaint_mask = self._load_inpaint_mask(context, noise)
        inpaint_extension = None
        if inpaint_mask is not None:
            assert init_latents is not None
            inpaint_extension = RectifiedFlowInpaintExtension(
                init_latents=init_latents, inpaint_mask=inpaint_mask, noise=noise
            )
        target_rows = pack_latents(target)

        layout = build_layout(cond_info.text_token_tags, reference_grids, latent_height, latent_width)
        assert layout.num_reference_rows == num_reference_rows
        num_text_rows = cond_info.prompt_embeds.shape[1]
        plan = build_row_timestep_plan(timesteps, num_text_rows, num_reference_rows, target_rows.shape[0], device)
        layout_kwargs = {name: value.to(device) for name, value in layout.transformer_kwargs().items()}
        prompt_embeds = cond_info.prompt_embeds.to(device)

        working_memory = estimate_dit_working_memory(
            layout.position_ids.shape[0],
            has_padding_rows=bool((layout.token_tags < 0).any()),
            num_loras=len(self.transformer.loras),
        )
        # An int8_convrot build materializes each linear's dequantized weight per forward, which the model's resident
        # size does not account for. It is alive inside the same forward, so it adds to the activations. Zero on bf16.
        working_memory += peak_dequant_transient_bytes(transformer_model, torch.bfloat16)

        lora_patch_specs = self._materialize_lora_patches(context, self.transformer)
        if lora_patch_specs and isinstance(transformer_model, MiniMaxH3ImagePrunedTransformer2DModel):
            self._refuse_adaln_patches(lora_patch_specs)
        transformer_config = context.models.get_config(self.transformer.transformer)
        preview_decoder_info = load_preview_decoder(context)

        total_steps = len(steps)
        with ExitStack() as stack:
            preview_decoder: TAEH3Decoder | None = None
            if preview_decoder_info is not None:
                try:
                    preview_model = stack.enter_context(preview_decoder_info)
                    assert isinstance(preview_model, TAEH3Decoder)
                    preview_decoder = preview_model
                except Exception:
                    context.logger.warning(
                        "Could not lock the MiniMax-H3-Image preview decoder; previews fall back to latent projection.",
                        exc_info=True,
                    )
            cached_weights, transformer = stack.enter_context(
                transformer_info.model_on_device(working_mem_bytes=working_memory)
            )
            assert isinstance(transformer, MiniMaxH3ImageTransformer2DModel)
            if lora_patch_specs:
                # Quantized (int8-convrot) layers cannot take direct weight patches; the float32 islands (the
                # output heads) are patched by whichever path the model's format selects.
                stack.enter_context(
                    LayerPatcher.apply_smart_model_patches(
                        model=transformer,
                        patches=lora_patch_specs,
                        prefix=MINIMAX_H3_LORA_TRANSFORMER_PREFIX,
                        dtype=torch.bfloat16,
                        cached_weights=cached_weights,
                        force_sidecar_patching=requires_sidecar_patching(transformer, transformer_config.format),
                    )
                )
            stack.enter_context(cancel_before_forward(transformer.transformer_blocks, context.util.is_canceled, device))
            context.util.signal_progress("Denoising MiniMax-H3-Image")

            def signal_preview(pred_x0: torch.Tensor, done: int) -> None:
                # The tiny decoder is best-effort; one failure switches to the linear projection for the rest.
                nonlocal preview_decoder
                if preview_decoder is not None:
                    try:
                        frame = preview_decoder.decode_preview_frame(downscale_preview_latent(pred_x0)[:, :, None])
                        image = Image.fromarray(frame.mul(255).round().byte().permute(1, 2, 0).cpu().numpy())
                        context.util.signal_progress(
                            "Denoising MiniMax-H3-Image", done / total_steps, image, (self.width, self.height)
                        )
                        return
                    except CanceledException:
                        raise
                    except Exception:
                        preview_decoder = None
                        context.logger.warning(
                            "MiniMax-H3-Image preview decode failed; falling back to latent-projection previews.",
                            exc_info=True,
                        )
                context.util.sd_step_callback(
                    PipelineIntermediateState(step=done, order=1, total_steps=total_steps, timestep=0, latents=pred_x0),
                    BaseModelType.MiniMaxH3Image,
                )

            for done, step in enumerate(tqdm(steps, desc="Denoising MiniMax-H3-Image"), start=1):
                if context.util.is_canceled():
                    raise CanceledException
                unique_timesteps, timestep_indices = plan[step]
                rows = torch.cat([reference_rows, target_rows]) if num_reference_rows else target_rows
                velocity = transformer(
                    hidden_states=rows[None],
                    encoder_hidden_states=prompt_embeds,
                    timestep=unique_timesteps,
                    timestep_indices=timestep_indices,
                    pdd_step_index=step,
                    return_dict=False,
                    **layout_kwargs,
                )[0][0, num_reference_rows:].float()
                # The step's predicted-clean latents, decodable at every step; taken before the Euler update.
                pred_x0 = target_rows.float() + sigmas[step].to(device) * velocity
                target_rows = euler_step(target_rows, velocity, sigmas, step)
                if inpaint_extension is not None:
                    merged = inpaint_extension.merge_intermediate_latents_with_init_latents(
                        unpack_latents(target_rows, latent_height, latent_width, channels), sigmas[step + 1].item()
                    )
                    target_rows = pack_latents(merged)
                signal_preview(unpack_latents(pred_x0, latent_height, latent_width, channels), done)

        latents = unpack_latents(target_rows, latent_height, latent_width, channels)
        name = context.tensors.save(tensor=latents.detach().to(device="cpu", dtype=torch.float32))
        # `LatentsOutput.build` assumes 8x latents; these are 16x, so report the requested size directly.
        return LatentsMetaOutput(
            latents=LatentsField(latents_name=name, seed=self.seed),
            width=self.width,
            height=self.height,
            metadata=self._build_metadata(),
        )
