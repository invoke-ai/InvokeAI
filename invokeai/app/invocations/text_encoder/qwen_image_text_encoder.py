import gc
import json
import math
import mmap
import traceback
from contextlib import ExitStack
from pathlib import Path
from typing import Any, Callable, Iterator, Literal

import torch
from PIL import Image as PILImage

from invokeai.app.invocations.baseinvocation import BaseInvocation, Classification, invocation
from invokeai.app.invocations.fields import (
    FieldDescriptions,
    ImageField,
    Input,
    InputField,
    UIComponent,
)
from invokeai.app.invocations.model import QwenVLEncoderField
from invokeai.app.invocations.primitives import QwenImageConditioningOutput
from invokeai.app.services.shared.invocation_context import InvocationContext
from invokeai.backend.model_manager.load.model_cache.model_cache import (
    MB,
    MODEL_LOAD_LOCK,
    cuda_device_allocation_lock,
)
from invokeai.backend.model_manager.load.model_cache.torch_module_autocast.torch_module_autocast import (
    AUTOCAST_MODULE_TYPE_MAPPING,
    BNB_LINEAR_TYPE_MAPPING,
    apply_custom_layers_to_model,
)
from invokeai.backend.model_manager.load.model_util import calc_model_size_by_fs
from invokeai.backend.model_manager.taxonomy import ModelFormat
from invokeai.backend.patches.layer_patcher import LayerPatcher, PatchSpec
from invokeai.backend.patches.lora_conversions.qwen_image_lora_constants import QWEN_IMAGE_LORA_QWEN_VL_PREFIX
from invokeai.backend.patches.model_patch_raw import ModelPatchRaw
from invokeai.backend.quantization.bnb_cast_notice import silence_int8_cast_notice
from invokeai.backend.quantization.dequantizing_linear import peak_dequant_transient_bytes, requires_sidecar_patching
from invokeai.backend.qwen2_5_vl.qwen2_5_vl_assets import (
    load_bundled_qwen2_5_vl_preprocessor_config_dict,
    tokenizer_can_encode,
)
from invokeai.backend.stable_diffusion.diffusion.conditioning_data import (
    ConditioningFieldData,
    QwenImageConditioningInfo,
)
from invokeai.backend.util.devices import TorchDevice, device_is_integrated_cuda

# Prompt templates and drop indices for the two Qwen Image model modes.
# These are taken directly from the diffusers pipelines.

# Image editing mode (QwenImagePipeline)
_EDIT_SYSTEM_PROMPT = (
    "Describe the key features of the input image (color, shape, size, texture, objects, background), "
    "then explain how the user's text instruction should alter or modify the image. "
    "Generate a new image that meets the user's requirements while maintaining consistency "
    "with the original input where appropriate."
)
_EDIT_DROP_IDX = 64

# Text-to-image mode (QwenImagePipeline)
_GENERATE_SYSTEM_PROMPT = (
    "Describe the image by detailing the color, shape, size, texture, quantity, "
    "text, spatial relationships of the objects and background:"
)
_GENERATE_DROP_IDX = 34

# Fraction of the on-disk (bf16) encoder that stays resident after BitsAndBytes quantization. Linear weights
# shrink to 8 or 4 bits, but embeddings, norms and biases stay in bf16, and nf4 carries per-block absmax scales, so
# the ratios sit above the pure 1/2 and 1/4. The folder's size also counts the lm_head, which is never loaded.
# Over-estimating only offloads a little more of the cached models to RAM, whereas under-estimating leaves the
# encoder without enough VRAM, so both values are deliberately conservative.
_QUANTIZED_SIZE_RATIO: dict[str, float] = {"int8": 0.6, "nf4": 0.4}

_IMAGE_PLACEHOLDER = "<|vision_start|><|image_pad|><|vision_end|>"

# How the reference images are presented to the VL encoder.
# - "legacy": unlabeled placeholders, each image fitted to about 512x512 pixels (QwenImageEditPipeline's prompt).
# - "edit_plus": "Picture N:" labels and about 384x384 pixels per image (QwenImageEditPlusPipeline's
#   CONDITION_IMAGE_SIZE).
ReferenceTemplate = Literal["legacy", "edit_plus"]
_EDIT_PLUS_CONDITION_PIXELS = 384 * 384

# The encoder as handed from a loader to `_encode`: the model, the device to run it on, and a callback that releases
# it when `_encode` is done.
_LoadedEncoder = tuple[torch.nn.Module, torch.device, Callable[[], None]]


def _make_bnb_layers_patchable(text_encoder: torch.nn.Module) -> None:
    """Give the BitsAndBytes Linears of a `from_pretrained`-built encoder the sidecar-patch API.

    transformers builds plain `bnb.nn.Linear8bitLt` / `Linear4bit` layers, which cannot hold a LoRA. Only this model is
    converted (the layers share state with the originals), and any Linear BnB left unconverted comes along through the
    standard mapping. Layers without a patch behave as before.
    Must run before the model's first forward: the plain int8 forward moves CB/SCB off the weight, where the custom
    layer reads them.
    """
    apply_custom_layers_to_model(text_encoder, type_mapping={**AUTOCAST_MODULE_TYPE_MAPPING, **BNB_LINEAR_TYPE_MAPPING})


def _read_checkpoint(encoder_path: Path) -> dict[str, torch.Tensor] | None:
    """Map the encoder's safetensors shards and pull their pages into memory.

    Returns `None` when the checkpoint has no safetensors shards (e.g. a `.bin` one); the caller then lets transformers
    read it. The tensors are zero-copy views onto the mapped files, so holding all of them costs page cache rather
    than RAM. Touching one byte per page is what makes the disk read happen *here*, outside the model-load lock,
    instead of lazily inside `from_pretrained`, which has to run under it: with the pages already cached the touch is
    nearly free (~60 ms for the 16 GB Qwen2.5-VL-7B checkpoint), and cold it runs at the disk's sequential speed.
    Call it *after* offloading cached models to RAM, not before: the offload's anonymous memory is what would evict
    freshly read pages on a RAM-constrained host, forcing a second read under the lock.
    """
    from safetensors.torch import load_file

    index_path = encoder_path / "model.safetensors.index.json"
    if index_path.is_file():
        with open(index_path) as index_file:
            shard_names = sorted(set(json.load(index_file)["weight_map"].values()))
    elif (encoder_path / "model.safetensors").is_file():
        shard_names = ["model.safetensors"]
    else:
        return None

    state_dict: dict[str, torch.Tensor] = {}
    for shard_name in shard_names:
        state_dict.update(load_file(encoder_path / shard_name))
    # The encoder is built without the LM head, so there is no point reading its pages from disk.
    state_dict.pop("lm_head.weight", None)
    for tensor in state_dict.values():
        # A strided read of one byte per page faults the whole tensor in through the very mapping transformers will
        # read from; the sum itself is discarded.
        tensor.reshape(-1).view(torch.uint8)[:: mmap.PAGESIZE].sum()
    return state_dict


def _build_prompt(user_prompt: str, num_images: int, reference_template: ReferenceTemplate = "legacy") -> str:
    """Build the full prompt with the appropriate template based on whether reference images are provided."""
    if num_images > 0:
        # Edit mode: include vision placeholders for reference images
        if reference_template == "edit_plus":
            image_tokens = "".join(f"Picture {i + 1}: {_IMAGE_PLACEHOLDER}" for i in range(num_images))
        else:
            image_tokens = _IMAGE_PLACEHOLDER * num_images
        return (
            f"<|im_start|>system\n{_EDIT_SYSTEM_PROMPT}<|im_end|>\n"
            f"<|im_start|>user\n{image_tokens}{user_prompt}<|im_end|>\n"
            "<|im_start|>assistant\n"
        )
    else:
        # Generate mode: text-only prompt
        return (
            f"<|im_start|>system\n{_GENERATE_SYSTEM_PROMPT}<|im_end|>\n"
            f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
            "<|im_start|>assistant\n"
        )


@invocation(
    "qwen_image_text_encoder",
    title="Prompt - Qwen Image",
    tags=["prompt", "conditioning", "qwen_image"],
    category="conditioning",
    version="1.3.0",
    classification=Classification.Prototype,
    idle_gpu_offloadable=True,
)
class QwenImageTextEncoderInvocation(BaseInvocation):
    """Encodes text and reference images for Qwen Image using Qwen2.5-VL."""

    prompt: str = InputField(description="Text prompt describing the desired edit.", ui_component=UIComponent.Textarea)
    reference_images: list[ImageField] = InputField(
        default=[],
        description="Reference images to guide the edit. The model can use multiple reference images.",
    )
    reference_template: ReferenceTemplate = InputField(
        default="legacy",
        description="How reference images are presented to the encoder. 'legacy' places unlabeled images at about "
        "512x512 pixels each. 'edit_plus' labels them 'Picture 1:', 'Picture 2:', ... and fits each to about "
        "384x384 pixels, as diffusers' QwenImageEditPlusPipeline does for several reference images.",
    )
    qwen_vl_encoder: QwenVLEncoderField = InputField(
        title="Qwen VL Encoder",
        description=FieldDescriptions.qwen_vl_encoder,
        input=Input.Connection,
    )
    quantization: Literal["none", "int8", "nf4"] = InputField(
        default="none",
        description="Quantize the Qwen VL encoder to reduce VRAM usage. "
        "'nf4' (4-bit) saves the most memory, 'int8' (8-bit) is a middle ground.",
    )

    @staticmethod
    def _resize_for_vl_encoder(image: PILImage.Image, target_pixels: int = 512 * 512) -> PILImage.Image:
        """Resize image to fit within target_pixels while preserving aspect ratio.

        Matches the diffusers pipeline's calculate_dimensions logic: the image is resized
        so its total pixel count is approximately target_pixels, with dimensions rounded to
        multiples of 32. This prevents large images from producing too many vision tokens
        which can overwhelm the text prompt.
        """
        w, h = image.size
        aspect = w / h
        # Compute dimensions that preserve aspect ratio at ~target_pixels total
        new_w = int((target_pixels * aspect) ** 0.5)
        new_h = int(target_pixels / new_w)
        # Round to multiples of 32
        new_w = max(32, (new_w // 32) * 32)
        new_h = max(32, (new_h // 32) * 32)
        if new_w != w or new_h != h:
            image = image.resize((new_w, new_h), resample=PILImage.LANCZOS)
        return image

    @staticmethod
    def _resize_for_edit_plus_encoder(image: PILImage.Image) -> PILImage.Image:
        """Fit an image to diffusers' QwenImageEditPlusPipeline condition size: `calculate_dimensions` of
        CONDITION_IMAGE_SIZE at the image's aspect ratio (each side rounded to a multiple of 32), Lanczos."""
        w, h = image.size
        new_w = math.sqrt(_EDIT_PLUS_CONDITION_PIXELS * (w / h))
        new_h = new_w / (w / h)
        new_size = (round(new_w / 32) * 32, round(new_h / 32) * 32)
        if min(new_size) <= 0:
            raise ValueError(f"A {w}x{h} reference image is too elongated to fit the encoder ({new_size}).")
        return image.resize(new_size, resample=PILImage.LANCZOS)

    @torch.no_grad()
    def invoke(self, context: InvocationContext) -> QwenImageConditioningOutput:
        if self.reference_images:
            self._raise_if_encoder_cannot_see_images(context)

        # Load and resize reference images to ~1M pixels (matching diffusers pipeline)
        pil_images: list[PILImage.Image] = []
        for img_field in self.reference_images:
            pil_img = context.images.get_pil(img_field.image_name)
            if self.reference_template == "edit_plus":
                pil_img = self._resize_for_edit_plus_encoder(pil_img.convert("RGB"))
            else:
                pil_img = self._resize_for_vl_encoder(pil_img.convert("RGB"))
            pil_images.append(pil_img)

        prompt_embeds, prompt_mask = self._encode(context, pil_images)
        prompt_embeds = prompt_embeds.detach().to("cpu")
        prompt_mask = prompt_mask.detach().to("cpu") if prompt_mask is not None else None

        conditioning_data = ConditioningFieldData(
            conditionings=[QwenImageConditioningInfo(prompt_embeds=prompt_embeds, prompt_embeds_mask=prompt_mask)]
        )
        conditioning_name = context.conditioning.save(conditioning_data)
        return QwenImageConditioningOutput.build(conditioning_name)

    def _raise_if_encoder_cannot_see_images(self, context: InvocationContext) -> None:
        """Refuse reference images for an encoder without a vision tower, before anything is loaded.

        A GGUF encoder is the language model alone: llama.cpp keeps the vision tower in a separate mmproj file,
        which InvokeAI does not load. Failing later would mean a multi-GB load and then an error from inside the
        vision branch that names neither the encoder nor the fix.
        """
        encoder_config = context.models.get_config(self.qwen_vl_encoder.text_encoder)
        if encoder_config.format is not ModelFormat.GGUFQuantized:
            return
        raise ValueError(
            f"The Qwen VL encoder '{encoder_config.name}' is a GGUF build, which holds only the language model, so "
            "it cannot read reference images. For Qwen-Image Edit with reference images, select a safetensors or "
            "Diffusers Qwen2.5-VL encoder (e.g. 'Qwen2.5-VL Encoder (fp8 scaled)'), or remove the reference images."
        )

    @staticmethod
    def _build_processor(tokenizer: Any, model_root: Path) -> Any:
        """Wrap an already-loaded tokenizer in the Qwen2.5-VL processor for this install.

        The tokenizer is passed in rather than built here: every encoder loader already serves it as
        a submodel, so the model cache owns exactly one copy. Re-deriving it from `model_root` cost
        a ~7MB vocabulary parse on every generation and produced a second copy the cache knew
        nothing about.

        What is left to decide is the image preprocessor, and that genuinely depends on the layout:
        a folder install may carry its own, a single-file checkpoint carries nothing.
        """
        from transformers import Qwen2_5_VLProcessor

        # Every tokenizer source converges here -- the standalone encoder loaders and the diffusers
        # main-model loader alike -- which is why the check belongs at this point rather than in any
        # one of them. A `tokenizer/` that lost its vocabulary does not make `from_pretrained` raise:
        # it yields a one-token vocabulary that encodes every prompt to an empty sequence, so the
        # image comes out of no prompt conditioning at all with nothing in the log.
        if not tokenizer_can_encode(tokenizer):
            raise RuntimeError(
                f"The Qwen2.5-VL tokenizer loaded for this encoder ({model_root}) cannot encode "
                "anything, which means its vocabulary files are missing. Reinstall the model: "
                "generating with it would silently produce images from no prompt conditioning at all."
            )

        try:
            from transformers import Qwen2_5_VLImageProcessor as _ImageProcessorCls
        except ImportError:
            from transformers.models.qwen2_vl.image_processing_qwen2_vl import (  # type: ignore[no-redef]
                Qwen2VLImageProcessor as _ImageProcessorCls,
            )

        try:
            from transformers import Qwen2_5_VLVideoProcessor as _VideoProcessorCls
        except ImportError:
            from transformers.models.qwen2_vl.video_processing_qwen2_vl import (  # type: ignore[no-redef]
                Qwen2VLVideoProcessor as _VideoProcessorCls,
            )

        image_processor = None
        if not model_root.is_file():
            # A folder install may ship its own; a single-file checkpoint has no folder to search.
            tokenizer_dir = model_root / "tokenizer"
            for search_dir in [model_root / "processor", tokenizer_dir, model_root, model_root / "image_processor"]:
                if (search_dir / "preprocessor_config.json").exists():
                    image_processor = _ImageProcessorCls.from_pretrained(str(search_dir), local_files_only=True)
                    break
        if image_processor is None:
            # The vendored config, never a bare constructor: transformers' class defaults cap a
            # reference image at 1,003,520 pixels against the release's 12,845,056, so a bare one
            # silently downscales by ~3.6x per side. `from_dict` also rewrites that class-level
            # default in place, so a bare constructor would return whichever budget the previously
            # loaded encoder happened to leave behind.
            image_processor = _ImageProcessorCls.from_dict(load_bundled_qwen2_5_vl_preprocessor_config_dict())

        return Qwen2_5_VLProcessor(
            tokenizer=tokenizer,
            image_processor=image_processor,
            video_processor=_VideoProcessorCls(),
        )

    def _encode(
        self, context: InvocationContext, images: list[PILImage.Image]
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Encode text prompt and reference images using Qwen2.5-VL.

        Matches the diffusers QwenImagePipeline._get_qwen_prompt_embeds logic:
        1. Format prompt with the edit-specific system template
        2. Run through Qwen2.5-VL to get hidden states
        3. Extract valid (non-padding) tokens and drop the system prefix
        4. Return padded embeddings + attention mask
        """
        # Format the prompt with one vision placeholder per reference image
        text = _build_prompt(self.prompt, len(images), self.reference_template)

        tokenizer_config = context.models.get_config(self.qwen_vl_encoder.tokenizer)
        # Through the model cache: both encoder loaders serve this tokenizer as a submodel, so
        # taking it from there keeps one copy per process instead of parsing a 7MB vocabulary on
        # every generation into a second copy the cache knew nothing about.
        #
        # `.model` rather than `model_on_device()`: a tokenizer has no device residency to lock or
        # move, and it has to outlive this statement anyway -- the processor holds it until the
        # encode below. Holding the reference is what keeps it alive; eviction only drops the cache
        # record.
        tokenizer = context.models.load(self.qwen_vl_encoder.tokenizer).model
        processor = self._build_processor(tokenizer, context.models.get_absolute_path(tokenizer_config))

        context.util.signal_progress("Running Qwen2.5-VL text/vision encoder")

        if self.quantization != "none":
            text_encoder, device, cleanup = self._load_quantized_encoder(context)
        else:
            text_encoder, device, cleanup = self._load_cached_encoder(context)

        try:
            model_inputs = processor(
                text=[text],
                images=images if images else None,
                padding=True,
                return_tensors="pt",
            ).to(device=device)
            prompt_embeds, encoder_attention_mask = self._run_encoder(text_encoder, model_inputs, bool(images))
        except BaseException as exc:
            # The in-flight traceback references the forward's frames, and through their locals the activations
            # and, on the quantized path, the model itself - so the release below would otherwise be a no-op
            # exactly when VRAM is scarcest (an OOM inside the forward is the likeliest error here). Clearing the
            # finished frames drops those references while keeping the traceback's line information, which is all
            # the error report uses. This applies to the cache-owned encoder too: the cache keeps the model, but the
            # activations are the forward's alone.
            traceback.clear_frames(exc.__traceback__)
            raise
        finally:
            # Drop this frame's references before `cleanup` runs: the quantized encoder is only released once
            # nothing holds it, and `cleanup` calls empty_cache() right after. With the model still alive here,
            # that empty_cache() ran too early and ~9 GB of encoder weights stayed *reserved* by torch after the
            # node finished. The cache budgets from allocated + driver-free VRAM, so reserved-but-unused memory
            # looked like it was in use and the next model (the transformer) was needlessly partial-loaded. The
            # activations live in `_run_encoder`'s frame and are gone by now for the same reason.
            del text_encoder
            cleanup()

        # If all tokens are valid (no padding), mask is not needed
        if encoder_attention_mask.all():
            encoder_attention_mask = None

        return prompt_embeds, encoder_attention_mask

    @staticmethod
    def _run_encoder(
        text_encoder: torch.nn.Module, model_inputs: Any, edit_mode: bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run the encoder and build the padded embeddings + mask.

        Runs the inner model rather than the full causal-LM forward: its `last_hidden_state` is the tensor the
        diffusers pipeline reads as `hidden_states[-1]`, and the LM head would only add a full-vocabulary logits
        tensor nothing reads (and is absent on a GGUF encoder). No KV cache either: Qwen2.5-VL's config enables it for
        generation, and one encode never reuses it.

        Kept out of `_encode` on purpose: the hidden states the forward returns are only referenced by this frame, so
        they are released as soon as it returns (or is cleared on error), before `_encode` empties the CUDA cache.
        """
        device = model_inputs.input_ids.device
        outputs = text_encoder.model(
            input_ids=model_inputs.input_ids,
            attention_mask=model_inputs.attention_mask,
            pixel_values=getattr(model_inputs, "pixel_values", None),
            image_grid_thw=getattr(model_inputs, "image_grid_thw", None),
            # Transformers 5 needs the processor's token types to build 3-D positions for image tokens.
            mm_token_type_ids=getattr(model_inputs, "mm_token_type_ids", None),
            use_cache=False,
        )
        hidden_states = outputs.last_hidden_state

        # Extract valid (non-padding) tokens using the attention mask,
        # then drop the system prompt prefix tokens.
        # The drop index differs between edit mode (64) and generate mode (34).
        drop_idx = _EDIT_DROP_IDX if edit_mode else _GENERATE_DROP_IDX

        attn_mask = model_inputs.attention_mask
        bool_mask = attn_mask.bool()
        valid_lengths = bool_mask.sum(dim=1)
        selected = hidden_states[bool_mask]
        split_hidden = torch.split(selected, valid_lengths.tolist(), dim=0)

        # Drop system prefix tokens and build padded output
        trimmed = [h[drop_idx:] for h in split_hidden]
        attn_mask_list = [torch.ones(h.size(0), dtype=torch.long, device=device) for h in trimmed]
        max_seq_len = max(h.size(0) for h in trimmed)

        prompt_embeds = torch.stack([torch.cat([h, h.new_zeros(max_seq_len - h.size(0), h.size(1))]) for h in trimmed])
        encoder_attention_mask = torch.stack(
            [torch.cat([m, m.new_zeros(max_seq_len - m.size(0))]) for m in attn_mask_list]
        )

        return prompt_embeds.to(dtype=torch.bfloat16), encoder_attention_mask

    def _load_cached_encoder(self, context: InvocationContext) -> _LoadedEncoder:
        """Load the text encoder through the model cache (no quantization). The cache stays the model's owner."""
        from transformers import Qwen2_5_VLForConditionalGeneration

        text_encoder_info = context.models.load(self.qwen_vl_encoder.text_encoder)
        # An nvfp4, int8 or GGUF build dequantizes each packed Linear per forward, a transient its resident size does not
        # cover. The cache holds back the larger of this and its default working memory, not their sum. Read from the
        # unlocked model, before the lock; zero for every other build.
        dequant_bytes = peak_dequant_transient_bytes(
            text_encoder_info.model, TorchDevice.choose_bfloat16_safe_dtype(text_encoder_info.compute_device)
        )
        encoder_format = context.models.get_config(self.qwen_vl_encoder.text_encoder).format
        # The stack holds the model lock and then the patches, so closing it undoes the patches before the lock is
        # released. `pop_all` hands that over to the caller only once everything succeeded; a failure while patching
        # still releases the lock here.
        with ExitStack() as stack:
            cached_weights, text_encoder = stack.enter_context(
                text_encoder_info.model_on_device(working_mem_bytes=dequant_bytes)
            )
            # Use the encoder's intended compute device, not its current parameter residency: partial loading may have
            # temporarily offloaded all weights to RAM, which would wrongly run the whole encode on the CPU.
            device = text_encoder_info.compute_device
            assert isinstance(text_encoder, Qwen2_5_VLForConditionalGeneration)
            # A packed build (nvfp4, GGUF) cannot be patched in place, so its LoRA goes in as a sidecar.
            self._apply_lora_patches(
                context,
                stack,
                text_encoder,
                device,
                cached_weights=cached_weights,
                force_sidecar_patching=requires_sidecar_patching(text_encoder, encoder_format),
            )
            release = stack.pop_all().close

        return text_encoder, device, release

    def _lora_iterator(self, context: InvocationContext) -> Iterator[PatchSpec]:
        """Iterate over the LoRA models to apply to the Qwen2.5-VL text encoder."""
        for lora in self.qwen_vl_encoder.loras:
            lora_info = context.models.load(lora.lora)
            if not isinstance(lora_info.model, ModelPatchRaw):
                raise TypeError(
                    f"Expected ModelPatchRaw for LoRA '{lora.lora.key}', got {type(lora_info.model).__name__}."
                )
            yield (lora_info.model, lora.weight, lora_info.model_in_ram())

    def _apply_lora_patches(
        self,
        context: InvocationContext,
        stack: ExitStack,
        text_encoder: torch.nn.Module,
        device: torch.device,
        *,
        cached_weights: dict[str, torch.Tensor] | None,
        force_sidecar_patching: bool,
        exclusive_model_load_lock: bool = False,
    ) -> None:
        """Patch the encoder with the connected LoRAs until `stack` closes. The caller says whether the layers are
        quantized (`force_sidecar_patching`): the patcher does not detect that itself."""
        stack.enter_context(
            LayerPatcher.apply_smart_model_patches(
                model=text_encoder,
                patches=self._lora_iterator(context),
                prefix=QWEN_IMAGE_LORA_QWEN_VL_PREFIX,
                dtype=TorchDevice.choose_bfloat16_safe_dtype(device),
                cached_weights=cached_weights,
                force_sidecar_patching=force_sidecar_patching,
                admission_device=device,
                exclusive_model_load_lock=exclusive_model_load_lock,
            )
        )

    def _load_quantized_encoder(self, context: InvocationContext) -> _LoadedEncoder:
        """Load the text encoder with BitsAndBytes quantization, bypassing the model cache.

        BnB-quantized models are pinned to GPU and can't be moved between devices,
        so they can't go through the standard model cache. The model is loaded fresh
        each time and freed after use via the cleanup callback.

        Because the load bypasses the cache, it also bypasses the cache's usual
        make-room-for-the-model-being-locked step, so this path has to ask the cache
        for VRAM explicitly. Without that, whatever the resident transformer/VAE left
        free is all the encoder gets: `device_map="auto"` then silently plans to spill
        layers to the CPU, which BnB int8 refuses with "Some modules are dispatched on
        the CPU or the disk" (issue #9147).
        """
        from transformers import BitsAndBytesConfig, Qwen2_5_VLConfig

        from invokeai.backend.qwen2_5_vl.headless import HeadlessQwen2_5_VLForConditionalGeneration

        encoder_config = context.models.get_config(self.qwen_vl_encoder.text_encoder)
        model_root = context.models.get_absolute_path(encoder_config)
        if model_root.is_file():
            # Single-file checkpoint (e.g. ComfyUI fp8_scaled, nvfp4 or int8): BnB can't load from a single file. Fall
            # back to the cached path, which folds fp8 layers to bf16 and keeps nvfp4 and int8 layers packed.
            return self._load_cached_encoder(context)
        encoder_path = model_root / "text_encoder"

        if self.quantization == "nf4":
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_quant_type="nf4",
            )
        else:  # int8
            bnb_config = BitsAndBytesConfig(load_in_8bit=True)
            silence_int8_cast_notice()

        # Load onto this worker's execution device, never `device_map="auto"`: "auto" sizes its plan from whatever
        # VRAM is free *right now* and quietly spills to the CPU when the cached models fill the card, and it shards
        # across every visible GPU - in multi-GPU mode onto cards that belong to other workers, whose caches never
        # learn of the intrusion. The encoder therefore lives on this session's device only, and a genuine shortfall
        # surfaces as an OOM carrying the numbers (below) instead of a misleading offload error.
        device = TorchDevice.choose_torch_device()
        quantized_bytes = int(calc_model_size_by_fs(encoder_path) * _QUANTIZED_SIZE_RATIO[self.quantization])
        if quantized_bytes == 0:
            context.logger.warning(
                f"Could not determine the size of the Qwen2.5-VL encoder weights in {encoder_path}, so no room will "
                "be made for the quantized encoder in VRAM; the load may fail if the cached models fill the device."
            )

        context.util.signal_progress("Loading Qwen2.5-VL encoder (quantized)")

        # Three steps, each under the lock its kind of work requires (see MODEL_LOAD_LOCK), so that the process-global
        # lock is held no longer than necessary - while a writer holds it, or waits for it, every VRAM move on every
        # worker stalls, and every reader delays every cold model construction. `make_room_in_vram` takes the model
        # read lock itself; CUDA device-allocation admission is acquired only after the model lock for construction.
        # 1. the offload is a VRAM move like any other (`load_state_dict(assign=True)` -> `register_parameter`), so it
        #    takes the read lock inside `make_room_in_vram`, before its cache lock, per the lock-ordering
        #    contract;
        # 2. the checkpoint read takes no lock: it creates no parameters and touches no global state, and it is the
        #    slow part on anything but NVMe. It runs after the offload so the offload's RAM cannot evict its pages;
        # 3. the construction takes the WRITE lock, like every construction. It cannot run alongside another
        #    construction: `from_pretrained` builds under process-global save/restore patches (`torch.set_default_dtype`,
        #    `PreTrainedModel.tie_weights`, `torch.linspace`), which two overlapping builds would restore in the wrong
        #    order and leave installed. It cannot run alongside VRAM moves either, in either direction: a cache
        #    construction's `accelerate.init_empty_weights` patch would strand the weights it assigns (through
        #    `setattr` -> `register_parameter`) on the meta device, and its own `torch.set_default_dtype` would change
        #    what a concurrent move allocates. TestTransformersLoadPathAssumptions pins both facts against the
        #    installed transformers.
        integrated_cuda = device_is_integrated_cuda(device)
        vram_available: int | None = None
        state_dict: dict[str, torch.Tensor] | None = None
        text_encoder: torch.nn.Module | None = None
        patches = ExitStack()

        def require_shared_memory(available: int, refusal: str) -> None:
            if available < quantized_bytes:
                raise torch.OutOfMemoryError(
                    f"Only {max(available, 0) / MB:.0f} MB of shared memory could be made available on {device} "
                    f"for the {self.quantization}-quantized Qwen2.5-VL encoder (~{quantized_bytes / MB:.0f} MB); "
                    f"refusing {refusal} while shared memory is below the estimated allocation."
                )

        try:
            # `make_room_in_vram` acquires MODEL_LOAD_LOCK before the cache/admission locks.
            if quantized_bytes > 0 and device.type != "cpu":
                vram_available = context.models.make_room_in_vram(quantized_bytes)
                if vram_available < quantized_bytes:
                    if integrated_cuda:
                        require_shared_memory(vram_available, "to read the checkpoint")
                    context.logger.warning(
                        f"Only {max(vram_available, 0) / MB:.0f} MB of VRAM could be made available on {device} for "
                        f"the {self.quantization}-quantized Qwen2.5-VL encoder (~{quantized_bytes / MB:.0f} MB); "
                        "locked (in-use) models cannot be offloaded. The load may run out of memory."
                    )

            model_config = Qwen2_5_VLConfig.from_pretrained(str(encoder_path), local_files_only=True)
            state_dict = _read_checkpoint(encoder_path)

            with MODEL_LOAD_LOCK.write_lock():
                with cuda_device_allocation_lock(device):
                    if integrated_cuda and quantized_bytes > 0:
                        vram_available = context.models.make_room_in_vram_with_write_lock(quantized_bytes)
                        require_shared_memory(vram_available, "construction")
                    text_encoder = HeadlessQwen2_5_VLForConditionalGeneration.from_pretrained(
                        None if state_dict is not None else str(encoder_path),
                        config=model_config,
                        state_dict=state_dict,
                        quantization_config=bnb_config,
                        device_map={"": device},
                        dtype=torch.bfloat16,
                        local_files_only=True,
                    )

            if self.qwen_vl_encoder.loras:
                _make_bnb_layers_patchable(text_encoder)
                # Quantized layers cannot be patched in place, and there are no cached weights to restore from.
                self._apply_lora_patches(
                    context,
                    patches,
                    text_encoder,
                    device,
                    cached_weights=None,
                    force_sidecar_patching=True,
                    exclusive_model_load_lock=integrated_cuda,
                )
        except BaseException as exc:
            # A failed load (an OOM is the expected way) leaves the partially built model referenced only by the
            # in-flight traceback's frames. Without releasing it here its weights stay allocated until the session
            # processor drops the exception, and *reserved* by torch after that, so the next load under-budgets -
            # the very leak `_encode` guards against on the success path. This frame is still executing and is
            # skipped by `clear_frames`, hence the explicit drop of the checkpoint.
            traceback.clear_frames(exc.__traceback__)
            load_failed = text_encoder is None
            state_dict = None
            text_encoder = None
            gc.collect()
            TorchDevice.empty_cache()
            # Only a failed load is reported as the encoder not fitting; an OOM while patching is not that.
            if load_failed and isinstance(exc, torch.OutOfMemoryError):
                raise torch.OutOfMemoryError(self._oom_message(device, quantized_bytes, vram_available)) from exc
            raise

        assert text_encoder is not None

        # Hand the model out without keeping a reference in this closure, so that once `_encode` drops its own the
        # weights are actually free by the time empty_cache() runs. The patches are undone first: their generators
        # hold the model, and are finished once the stack is closed.
        def cleanup() -> None:
            patches.close()
            gc.collect()
            TorchDevice.empty_cache()

        return text_encoder, device, cleanup

    def _oom_message(self, device: torch.device, quantized_bytes: int, vram_available: int | None) -> str:
        if quantized_bytes == 0:
            sizing = "its size could not be estimated, so no room was made for it"
        elif vram_available is None:
            sizing = (
                f"it needs about {quantized_bytes / MB:.0f} MB, and offloading the cached models to make room failed"
            )
        else:
            sizing = (
                f"it needs about {quantized_bytes / MB:.0f} MB and {vram_available / MB:.0f} MB was available after "
                "offloading the cached models (locked, in-use models cannot be offloaded)"
            )
        return (
            f"Not enough VRAM on {device} for the {self.quantization}-quantized Qwen2.5-VL encoder: {sizing}. Try "
            "'nf4' quantization, or 'none', which loads the encoder through the model cache and can partially "
            "offload it. In a multi-GPU setup the encoder is loaded onto this session's device only."
        )
