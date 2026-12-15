import re
from contextlib import ExitStack
from typing import Any, Literal, Optional

import torch

from invokeai.app.invocations.baseinvocation import BaseInvocation, Classification, invocation
from invokeai.app.invocations.fields import (
    FieldDescriptions,
    Ideogram4ConditioningField,
    Input,
    InputField,
    LatentsField,
    MetadataField,
    WithMetadata,
)
from invokeai.app.invocations.metadata import (
    LatentsMetaOutput,
    build_denoise_metadata,
    extract_conditioning_metadata,
    serialize_lora_metadata,
)
from invokeai.app.invocations.model import TransformerField
from invokeai.app.services.shared.invocation_context import InvocationContext
from invokeai.backend.ideogram4 import run_ideogram4_denoise
from invokeai.backend.ideogram4.modeling_ideogram4 import Ideogram4Transformer, compute_dtype_of
from invokeai.backend.ideogram4.sampler_configs import PRESETS
from invokeai.backend.ideogram4.sampling_utils import PIXELS_PER_IMAGE_TOKEN, unpatchify
from invokeai.backend.ideogram4.transformer_pair import Ideogram4TransformerPair
from invokeai.backend.model_manager.load.load_base import LoadedModel
from invokeai.backend.model_manager.taxonomy import BaseModelType, ModelFormat
from invokeai.backend.patches.layer_patcher import LayerPatcher, PatchSpec
from invokeai.backend.patches.lora_conversions.ideogram4_lora_constants import IDEOGRAM4_LORA_TRANSFORMER_PREFIX
from invokeai.backend.patches.model_patch_raw import ModelPatchRaw
from invokeai.backend.patches.sidecar_working_memory import lora_sidecar_bytes
from invokeai.backend.quantization.dequantizing_linear import peak_dequant_transient_bytes, requires_sidecar_patching
from invokeai.backend.quantization.fp8_rowwise import Fp8Linear
from invokeai.backend.stable_diffusion.diffusers_pipeline import PipelineIntermediateState
from invokeai.backend.stable_diffusion.diffusion.conditioning_data import Ideogram4ConditioningInfo
from invokeai.backend.util.devices import TorchDevice, device_is_integrated_cuda
from invokeai.backend.util.fp8 import FP8_STORAGE_DTYPES, get_model_compute_dtype

# Named sampler presets bundle step count, guidance schedule (with polish tail), and the
# logit-normal schedule mean/std. V4_QUALITY_48 is the reference default.
IDEOGRAM4_SAMPLER_PRESETS = Literal["V4_QUALITY_48", "V4_DEFAULT_20", "V4_TURBO_12"]

# The floor the derived residency target is clamped to, so a device short by more than a whole
# branch still keeps a working set instead of streaming every layer of every step. The same 2 GiB
# Wan holds its transformer to, and for the same reason.
IDEOGRAM4_MIN_RESIDENT_SECOND_BRANCH_BYTES = 2 * 2**30

# What the pair is asked to leave unclaimed for everything that is not this generation. On a
# workstation the generation GPU usually also drives the display: measured 1.2-1.8 GiB held by the
# desktop while idle here, and it spikes above that when a browser or the app's own UI repaints.
# It is a term in the target, not a guarantee -- see `_second_branch_residency_target` for what the
# reservation's own error does to it.
IDEOGRAM4_LEAVE_FREE_FOR_THE_SYSTEM_BYTES = 3 * 2**30

# The LoRAs on 'Transformer' are applied to both branches. Every published Ideogram 4 LoRA is one set of weights
# trained on the conditional model, and the references disagree on the unconditional pass: ai-toolkit samples both
# passes through one LoRA-patched transformer, diffusers loads LoRAs into the conditional transformer only. Rendered
# side by side (GGUF pair, same seeds), the conditional-only variant overshoots -- guidance scales the LoRA's whole
# effect, so a style LoRA comes out oversaturated and TurboTime's images crush to dark, high-contrast frames --
# while both-branch patching keeps the style at the same strength without that.
# Listed in patch order: a patch object both branches share ends up on the device of the branch patched last, and the
# conditional branch is the one partial loading and the residency cap leave on the GPU.
_LORA_BRANCHES = ("unconditional", "conditional")


# The Linears that read the timestep embedding: it has one row per sample, however long the sequence.
_PER_SAMPLE_LINEAR = re.compile(r"t_embedding\.mlp_(in|out)|adaln_proj|(layers\.\d+|final_layer)\.adaln_modulation")


def _branch_weights(
    cached_weights: Optional[dict[str, torch.Tensor]], branch: str
) -> Optional[dict[str, torch.Tensor]]:
    """A pair's RAM copy of its weights, narrowed to one branch and keyed like that branch's own parameters."""
    if cached_weights is None:
        return None
    prefix = f"{branch}."
    return {key[len(prefix) :]: value for key, value in cached_weights.items() if key.startswith(prefix)}


def _effective_guidance_schedule(
    base_schedule: tuple[float, ...], preset_num_steps: int, num_steps: int, guidance_scale: Optional[float]
) -> tuple[float, ...]:
    """Build the per-step guidance schedule for the (possibly overridden) step count.

    The preset schedule is ``(polish_gw,)*N_polish + (main_gw,)*N_main`` in loop-index order
    (index 0 = the final/polish step). A ``guidance_scale`` override replaces the main weight while
    the preset's polish tail is preserved; a changed step count rescales the polish tail
    proportionally (always keeping at least one polish and one main step).

    ``num_steps`` must be >= 2 (enforced by the invocation's ``steps`` field) so both a polish and a
    main step always exist — otherwise a single step would be all-polish and silently drop the
    ``guidance_scale`` override.
    """
    polish_gw = base_schedule[0]
    main_gw = float(guidance_scale) if guidance_scale is not None else float(base_schedule[-1])
    if num_steps == preset_num_steps and guidance_scale is None:
        return base_schedule
    n_polish_base = sum(1 for gw in base_schedule if gw == base_schedule[0])
    # Cap the polish tail at num_steps - 1 so at least one main step always remains and the
    # guidance_scale override is never silently dropped.
    polish_count = max(1, min(round(n_polish_base * num_steps / preset_num_steps), num_steps - 1))
    main_count = num_steps - polish_count
    return (polish_gw,) * polish_count + (main_gw,) * main_count


def _explicit_mu(mu: float | None) -> float | None:
    """The mu override the user set, or None when the node uses the sampler preset's.

    Negative mu is valid, so only exactly 0 reads as unset: the workflow editor sends 0 for an optional float field the
    user left alone. Both the schedule and the recorded metadata read the mu through here.
    """
    return mu if mu is not None and mu != 0.0 else None


@invocation(
    "ideogram4_denoise",
    title="Denoise - Ideogram 4",
    tags=["image", "ideogram4"],
    category="latents",
    version="1.4.0",
    classification=Classification.Prototype,
)
class Ideogram4DenoiseInvocation(BaseInvocation, WithMetadata):
    """Runs the Ideogram 4 dual-branch flow-matching denoising loop (text-to-image)."""

    transformer: TransformerField = InputField(
        description=FieldDescriptions.transformer, input=Input.Connection, title="Transformer"
    )
    unconditional_transformer: Optional[TransformerField] = InputField(
        default=None,
        description="The unconditional branch when it is a separate single-file model. Leave "
        "unconnected for a diffusers pipeline, whose Transformer submodel carries both branches.",
        input=Input.Connection,
        title="Transformer (Unconditional)",
    )
    positive_conditioning: Ideogram4ConditioningField = InputField(
        description=FieldDescriptions.positive_cond, input=Input.Connection
    )
    sampler_preset: IDEOGRAM4_SAMPLER_PRESETS = InputField(
        default="V4_QUALITY_48",
        description="Sampler preset (steps + guidance schedule + schedule mean/std).",
        title="Sampler Preset",
    )
    width: int = InputField(default=1024, multiple_of=16, description="Width of the generated image.")
    height: int = InputField(default=1024, multiple_of=16, description="Height of the generated image.")
    seed: int = InputField(default=0, description="Randomness seed for reproducibility.")
    # Optional advanced overrides of the sampler preset. None = use the preset's value.
    steps: Optional[int] = InputField(
        default=None,
        ge=2,
        le=100,
        description="Override the preset's step count (minimum 2, so a polish and a main step both "
        "exist). Leave empty to use the preset.",
    )
    guidance_scale: Optional[float] = InputField(
        default=None,
        ge=1.0,
        le=20.0,
        description="Override the main guidance weight (the preset's polish tail is preserved). "
        "Empty = use the preset.",
    )
    mu: Optional[float] = InputField(
        default=None,
        ge=-4.0,
        le=4.0,
        description="Override the logit-normal schedule mean (resolution-adjusted internally). "
        "Empty or 0 = use the preset (0 cannot be set as an override).",
    )

    def _build_metadata(self) -> MetadataField:
        preset = PRESETS[self.sampler_preset]
        # guidance_schedule is in loop-index order (index 0 = polish step, -1 = main weight).
        effective_guidance = (
            self.guidance_scale if self.guidance_scale is not None else float(preset.guidance_schedule[-1])
        )
        updates: dict[str, Any] = {
            "generation_mode": "ideogram4_txt2img",
            "width": self.width,
            "height": self.height,
            "steps": self.steps if self.steps is not None else preset.num_steps,
            "cfg_scale": effective_guidance,
            "guidance": effective_guidance,
            "ideogram4_sampler_preset": self.sampler_preset,
            "seed": self.seed,
        }
        if getattr(self, "transformer", None) is not None:
            updates["model"] = self.transformer.transformer
        if self.steps is not None:
            updates["ideogram4_steps"] = self.steps
        if self.guidance_scale is not None:
            updates["ideogram4_guidance_scale"] = self.guidance_scale
        if _explicit_mu(self.mu) is not None:
            updates["ideogram4_mu"] = self.mu
        if getattr(self, "unconditional_transformer", None) is not None:
            updates["ideogram4_unconditional_model"] = self.unconditional_transformer.transformer

        updates["loras"] = serialize_lora_metadata(
            getattr(self.transformer, "loras", None),
            getattr(self.unconditional_transformer, "loras", None)
            if self.unconditional_transformer is not None
            else None,
        )

        cond_updates = extract_conditioning_metadata(
            self.positive_conditioning, getattr(self, "negative_conditioning", None)
        )
        if "loras" in cond_updates and "loras" in updates:
            updates["loras"] = serialize_lora_metadata(updates.get("loras"), cond_updates.get("loras"))
        for k, v in cond_updates.items():
            if k not in updates:
                updates[k] = v

        metadata = build_denoise_metadata(getattr(self, "metadata", None), updates)
        if _explicit_mu(self.mu) is None:
            # The node runs the preset's mu, so a mu recorded by an upstream node does not describe this image.
            metadata.root.pop("ideogram4_mu", None)
        return metadata

    @torch.no_grad()
    def invoke(self, context: InvocationContext) -> LatentsMetaOutput:
        device = TorchDevice.choose_torch_device()
        preset = PRESETS[self.sampler_preset]

        # Apply optional advanced overrides on top of the preset.
        num_steps = self.steps if self.steps is not None else preset.num_steps
        mu = _explicit_mu(self.mu)
        if mu is None:
            mu = preset.mu
        guidance_schedule = _effective_guidance_schedule(
            preset.guidance_schedule, preset.num_steps, num_steps, self.guidance_scale
        )

        # Load conditioning (the stacked Qwen3-VL features).
        cond_data = context.conditioning.load(self.positive_conditioning.conditioning_name)
        assert len(cond_data.conditionings) == 1
        info = cond_data.conditionings[0]
        assert isinstance(info, Ideogram4ConditioningInfo)
        llm_features = info.prompt_embeds.to(device=device, dtype=torch.float32)

        def step_callback(state: PipelineIntermediateState) -> None:
            # No denormalize: the FLUX.2 preview space is normalized, and Ideogram's stats are close enough to the
            # FLUX.2 VAE's for previews (TAEF2 measured 21.0 dB against 22.7 with FLUX.2's own; raw scores 16.9).
            state.latents = unpatchify(state.latents.float())
            context.util.sd_step_callback(state, BaseModelType.Ideogram4)

        with ExitStack() as stack:
            conditional, unconditional = self._load_branches(
                context,
                stack,
                self._estimate_working_memory(int(llm_features.shape[0])),
                lora_rows=int(llm_features.shape[0])
                + (self.height // PIXELS_PER_IMAGE_TOKEN) * (self.width // PIXELS_PER_IMAGE_TOKEN),
            )
            packed = run_ideogram4_denoise(
                conditional_transformer=conditional,
                unconditional_transformer=unconditional,
                llm_features=llm_features,
                height=self.height,
                width=self.width,
                num_steps=num_steps,
                mu=mu,
                std=preset.std,
                guidance_schedule=guidance_schedule,
                seed=self.seed,
                device=device,
                step_callback=step_callback,
            )

        packed = packed.detach().to("cpu")
        name = context.tensors.save(tensor=packed)
        return LatentsMetaOutput(
            latents=LatentsField(latents_name=name, seed=self.seed),
            width=self.width,
            height=self.height,
            metadata=self._build_metadata(),
        )

    def _estimate_working_memory(self, num_text_tokens: int) -> int:
        """Activation headroom to reserve, in bytes, so the cache does not fill VRAM with weights.

        Without a reservation the cache loads both branches up to the last free byte, and the
        activations then evict the very weights being used: on a 24 GB card the single-file fp8
        pair (17.5 GB resident) spent minutes per step at 94 W, i.e. copying rather than computing.

        Two contributions, both linear in the sequence length:

        * the transformer's own activations (residual stream at 4608 plus one block's attention and
          SwiGLU intermediates) — Krea-2's estimator measures 0.5 MB/token for a comparable MMDiT and
          this model is the same order;
        * Ideogram's conditioning buffers, which are unusually large: `llm_features` is 53248 wide,
          and the loop materializes one buffer over the full packed sequence plus a second over the
          image tokens alone (2 x 53248 x 2 bytes ~ 0.2 MB/token).

        The fixed base covers what does not scale with resolution (fp8 weight-cast transients, the
        VAE-free denormalisation buffers, allocator slack).

        Deliberately not clamped, and the consequence is worth stating. Ideogram 4 is the only
        architecture here that keeps *two* transformers resident, so on a 24 GB card with the fp8
        pair (~17.4 GiB) the headroom runs out somewhere above 1300px: past that the cache cannot
        satisfy the reservation, the second branch loses residency and streams. That is not the
        estimate being wrong -- the memory genuinely is not there -- and reserving less would only
        exchange a slow generation for an out-of-memory error, and the remedy is fewer resident
        bytes rather than a smaller number here. The int8 build does not supply them: 8.9 GiB per
        branch against fp8's 8.7, and fp8 reaches that with `fp8_compute` *or* with FP8 Storage,
        which installation switches on for such a file and which keeps the same weights without the
        matmul. What int8 buys is that this holds on *every* device: with neither of those two the
        fp8 pair expands to 17.3 GiB per branch, and a 24 GB card then runs out of memory during the
        first step.
        """
        image_tokens = (self.height // PIXELS_PER_IMAGE_TOKEN) * (self.width // PIXELS_PER_IMAGE_TOKEN)
        per_token_bytes = 3 * 1024**2 // 4  # 0.75 MiB
        base_bytes = 3 * 1024**3 // 2  # 1.5 GiB
        return (image_tokens + num_text_tokens) * per_token_bytes + base_bytes

    @staticmethod
    def _dequant_transient(model: object) -> int:
        """What an int8 or GGUF build transiently needs to dequantize its largest layer, per forward.

        `Int8ConvrotLinear` keeps the stored codes and a GGUF Linear its packed blocks, and both
        materialize the dequantized weight inside `forward`, so that peak is not part of the model's
        resident size and has to fit inside the caller's reservation. Zero for a bf16 or fp8 build --
        which is why it is measured from the model rather than from the resolution: the two branches
        are separate models and may be different builds.

        The row-wise fp8 build's `Fp8Linear` dequantizes per forward as well, but one fp8 weight cast is
        what `_estimate_working_memory`'s fixed base was sized to hold, for this build and the scaled-fp8
        single files alike. Counting it again cost the 24 GB card its full residency: measured at
        1024x1024, V4_DEFAULT_20, the pair dropped from 100% to 96.8% resident and from 34.0 s to 41-42 s.
        """
        if not isinstance(model, torch.nn.Module):
            return 0
        if any(isinstance(module, Fp8Linear) for module in model.modules()):
            return 0
        return peak_dequant_transient_bytes(model, get_model_compute_dtype(model))

    def _load_branches(
        self, context: InvocationContext, stack: ExitStack, working_mem_bytes: int, lora_rows: int
    ) -> tuple[Ideogram4Transformer, Ideogram4Transformer]:
        """Put both transformer branches on the device and keep them there for the whole loop.

        A diffusers pipeline yields both in one cache entity (`Ideogram4TransformerPair`); single
        files are two models and are locked simultaneously, because every step runs both and
        releasing one between steps would make the cache stream it back for the next.

        Both locks reserve the same *activation* headroom, even though the dequantization transient
        is per branch and the two branches can be different builds. The cache recomputes what is
        free at each lock and the second cannot claw space back from the first, which is already
        locked: a first branch that reserved less has taken headroom the second one still needs,
        and with the second branch already resident from an earlier run there is nothing left to
        evict. The second lock is then given *more* than that, when the pair would otherwise fill
        the device -- see `_second_branch_residency_target` for what is added and why.

        Taking the maximum up front costs reading `LoadedModel.model` -- documented as returning the
        model unlocked, and it is already constructed by then -- and loading the second branch into
        RAM before the first is locked. When `keep_ram_copy_of_weights` is enabled, that is not a
        new peak, since both branches hold their RAM copies through the loop anyway; with RAM copies
        off it is one cold load's worth, which the cache absorbs the same way it absorbs any
        overshoot. Neither branch can be evicted meanwhile: `LoadedModel` takes a first-use hold the
        moment it is constructed, and `make_room` skips a record that has one.
        """
        conditional_info = context.models.load(self.transformer.transformer)
        both_in_one = isinstance(conditional_info.model, Ideogram4TransformerPair)

        # Checked before the second model is loaded, so a mis-wired graph costs an error rather than
        # a ~9 GiB read. Real checks, not asserts: a hand-built graph can wire anything here, and
        # under `python -O` an assert would vanish and leave the mismatch to surface inside the loop.
        if both_in_one and self.unconditional_transformer is not None:
            raise ValueError(
                "'Transformer' already carries both Ideogram 4 branches, so 'Transformer (Unconditional)' "
                "must not be connected. Disconnect it, or select a single-file checkpoint as the model."
            )
        if not both_in_one and self.unconditional_transformer is None:
            raise ValueError(
                "This Ideogram 4 transformer holds only one branch, so 'Transformer (Unconditional)' "
                "must be connected as well. The Ideogram 4 model loader emits it when the model is a "
                "single-file checkpoint."
            )

        second = self.unconditional_transformer
        if second is not None and second.loras:
            raise ValueError(
                "LoRAs on 'Transformer (Unconditional)' are not applied. Connect the LoRA loader to 'Transformer'; "
                "the node applies those LoRAs to both branches."
            )
        unconditional_info = None if second is None else context.models.load(second.transformer)
        reservation = working_mem_bytes + max(
            self._dequant_transient(conditional_info.model),
            0 if unconditional_info is None else self._dequant_transient(unconditional_info.model),
        )

        # How each branch takes the LoRAs, decided before the locks: sidecar patches stay on the device for the whole
        # loop, and a layer that partial loading leaves on the CPU is copied over for every forward, so the
        # reservation has to include them. One patch object serves both branches; each branch's own format decides
        # what it costs, and the dearer one is reserved.
        lora_branches = self._lora_branch_models(context, conditional_info, unconditional_info)
        sidecar = {
            branch: requires_sidecar_patching(model, model_format)
            or any(p.dtype in FP8_STORAGE_DTYPES for p in model.parameters())
            for branch, (model, model_format) in lora_branches.items()
        }
        if lora_branches:
            patches = [spec[0] for spec in self._materialize_lora_patches(context)]
            reservation += max(
                lora_sidecar_bytes(
                    patches,
                    model,
                    model_format,
                    prefix=IDEOGRAM4_LORA_TRANSFORMER_PREFIX,
                    rows=lora_rows,
                    per_sample_rows={
                        name: 1 for name, _module in model.named_modules() if _PER_SAMPLE_LINEAR.fullmatch(name)
                    },
                    dtype=compute_dtype_of(model.input_proj),
                )
                for model, model_format in lora_branches.values()
            )

        primary_cached, primary = stack.enter_context(conditional_info.model_on_device(working_mem_bytes=reservation))
        if unconditional_info is None:
            # Narrowing, not validation: `both_in_one` was decided from this same object above, and
            # locking it does not change what it is. The user-facing refusals are the two checks
            # further up, which is why they are `raise` and this is not.
            assert isinstance(primary, Ideogram4TransformerPair)
            # A pipeline's pair is ONE cache record holding both branches, so the residency cap
            # below does not apply to it: it has no second record to hold back, and bounding the
            # single record would stream both branches instead of one. Such a build is also the
            # smaller problem — `transformer_pair.py` notes its co-residency is what makes the nf4
            # build fit in 24 GB in the first place.
            for branch, use_sidecar in sidecar.items():
                branch_model = getattr(primary, branch)
                self._apply_loras(context, stack, branch_model, _branch_weights(primary_cached, branch), use_sidecar)
            return primary.conditional, primary.unconditional

        # Told to the cache *before* the lock, so the branch settles near its target instead of
        # loading whole and being pushed back. On integrated CUDA, the cache translates the total
        # residency target into a reservation using the same budget as the lock. On a dedicated
        # card, the estimate from driver-free memory can differ from the allocator's budget.
        # The correction after validation trims any overshoot.
        target = self._second_branch_residency_target(context, conditional_info, unconditional_info, reservation)
        second_reservation = reservation
        if target is not None:
            device = unconditional_info.compute_device
            if device_is_integrated_cuda(device):
                second_reservation = max(reservation, unconditional_info.working_mem_for_residency(target))
            else:
                free_bytes, _total = torch.cuda.mem_get_info(device)
                second_reservation = max(reservation, free_bytes - target)

        unconditional_cached, unconditional = stack.enter_context(
            unconditional_info.model_on_device(working_mem_bytes=second_reservation)
        )
        for role, branch in (("Transformer", primary), ("Transformer (Unconditional)", unconditional)):
            if not isinstance(branch, Ideogram4Transformer):
                raise ValueError(
                    f"'{role}' is a {type(branch).__name__}, not an Ideogram 4 transformer. Both inputs "
                    "must come from the Ideogram 4 model loader."
                )
        # After the cheap validation, so a mis-wired graph errors out instead of first paying an
        # unload it will never use.
        if target is not None:
            self._hold_the_second_branch_to(context, unconditional_info, target)
        # Patched only now: a weight patched in place and then streamed out by the hold above would come back from
        # the unpatched RAM copy.
        locked = {"conditional": (primary, primary_cached), "unconditional": (unconditional, unconditional_cached)}
        for branch, use_sidecar in sidecar.items():
            model, cached_weights = locked[branch]
            self._apply_loras(context, stack, model, cached_weights, use_sidecar)
        return primary, unconditional

    def _lora_branch_models(
        self, context: InvocationContext, conditional_info: LoadedModel, unconditional_info: Optional[LoadedModel]
    ) -> dict[str, tuple[torch.nn.Module, ModelFormat]]:
        """For each branch the LoRAs go to, its unlocked model and format.

        Read from the unlocked models. A branch that is no Ideogram 4 transformer gets nothing here; the check after
        the locks refuses it with a message.
        """
        if not self.transformer.loras:
            return {}
        if unconditional_info is not None and not all(
            isinstance(info.model, Ideogram4Transformer) for info in (conditional_info, unconditional_info)
        ):
            return {}
        if unconditional_info is None:
            pair = conditional_info.model
            assert isinstance(pair, Ideogram4TransformerPair)
            model_format = context.models.get_config(self.transformer.transformer).format
            branches = {branch: (getattr(pair, branch), model_format) for branch in _LORA_BRANCHES}
        else:
            assert self.unconditional_transformer is not None
            by_branch = {
                "conditional": (conditional_info.model, self.transformer.transformer),
                "unconditional": (unconditional_info.model, self.unconditional_transformer.transformer),
            }
            branches = {
                branch: (by_branch[branch][0], context.models.get_config(by_branch[branch][1]).format)
                for branch in _LORA_BRANCHES
            }
        return branches

    def _materialize_lora_patches(self, context: InvocationContext) -> list[PatchSpec]:
        """Load every LoRA on 'Transformer' into (patch, weight, cache-pin) specs.

        A pin can be entered only once, so every patcher call gets a list of its own. A pin that is never entered
        (the sizing pass before the locks) takes nothing.
        """
        patch_specs: list[PatchSpec] = []
        for lora in self.transformer.loras:
            lora_info = context.models.load(lora.lora)
            if not isinstance(lora_info.model, ModelPatchRaw):
                raise TypeError(
                    f"Expected ModelPatchRaw for LoRA '{lora.lora.key}', got {type(lora_info.model).__name__}."
                )
            patch_specs.append((lora_info.model, lora.weight, lora_info.model_in_ram()))
        return patch_specs

    def _apply_loras(
        self,
        context: InvocationContext,
        stack: ExitStack,
        model: torch.nn.Module,
        cached_weights: Optional[dict[str, torch.Tensor]],
        use_sidecar: bool,
    ) -> None:
        """Patch one branch for the rest of the loop.

        The patches are cast to the dtype the branch computes in, read the way the loop reads it. A model-level
        guess goes by the first parameter, and on the nf4 build that is a packed uint8 weight: the LoRA would be
        cast to uint8, and the cache's own copy of it come back from the patcher corrupted.
        """
        assert isinstance(model, Ideogram4Transformer)
        stack.enter_context(
            LayerPatcher.apply_smart_model_patches(
                model=model,
                patches=self._materialize_lora_patches(context),
                prefix=IDEOGRAM4_LORA_TRANSFORMER_PREFIX,
                dtype=compute_dtype_of(model.input_proj),
                cached_weights=cached_weights,
                force_sidecar_patching=use_sidecar,
            )
        )

    @staticmethod
    def _second_branch_residency_target(
        context: InvocationContext,
        first_branch: LoadedModel,
        second_branch: LoadedModel,
        reservation: int,
    ) -> Optional[int]:
        """How many of the unconditional branch's weight bytes may stay on the device, or None.

        Ideogram 4 is the only node here that keeps two transformers resident, and the fp8 pair is
        17.4 GiB. On a 24 GB card that plus the loop's reservation is the whole device: measured at
        1024x1024, the two branches settled at 100% and 96.8% residency and the card peaked at 23288
        of 24564 MiB, leaving nothing for whatever else owns the display. Nothing is wrong with the
        cache's arithmetic -- `capacity - working_mem - in_use` is exactly what it promised -- the
        pair simply does not leave room to be a good neighbour, so the node has to decide not to take
        it all. Same purpose as Wan's expert swapper, which bounds its transformer's residency
        through the reservation for the same reason.

        The target is derived, not chosen: on a discrete CUDA/ROCm device, whatever is left once
        the system's share, the reservation the cache will really apply, and the *other* branch
        are subtracted from the device. Integrated NVIDIA CUDA uses current allocation headroom
        plus the bytes already resident in the second branch, then subtracts the system share and
        reservation. That keeps the cost proportional to how badly the pair overflows, and it makes
        `device_working_mem_gb` the knob for it -- raising the reserve lowers the target one for one,
        with no second setting to discover. Measured on the reference card at 1024x1024, 8 steps:

            uncapped                      38.2s, peak 23288 MiB, 1.2 GiB free
            derived, reserve 5 GiB        35.8s, peak 22117 MiB, 2.4 GiB free (branch B at 84%)
            derived, reserve 8 GiB        40.2s, peak 19009 MiB, 5.4 GiB free (branch B at 50%)

        Stated plainly: at the default reserve this does *not* deliver the whole share the constant
        below names. The reservation is an estimate of the loop's activations and measurably a low
        one -- at 1024x1024 the non-weight bytes at peak were ~8 GiB against an estimate near 5 --
        so the target it yields is correspondingly generous. The arithmetic is still the right shape
        (more reserve, less residency, continuously), and the honest remedy for a machine that needs
        more is the reserve, not a fudge factor hidden in this method.

        Returns None when no cap is wanted or possible: a device that fits the pair with the
        system's share to spare, a branch the cache holds whole (partial loading off, where a
        partial unload would drop every weight instead), or a non-CUDA device.

        Both branch sizes are read rather than doubling one of them. The loader lets an int8 branch
        guide against an fp8 one, and `_estimate_working_memory` records the spread those builds
        have -- 8.7, 8.9, or 17.3 GiB when an fp8 file is expanded -- so a pair can be lopsided
        enough that doubling either side answers the wrong question.
        """
        device = second_branch.compute_device
        if not second_branch.supports_partial_loading or device.type != "cuda":
            return None
        # An explicit `max_cache_vram_gb` makes the cache budget from that cap rather than from the
        # device, so a target derived from physical memory describes a machine the cache is not
        # using: the inflated reservation would be subtracted from the cap a second time and push
        # the branch below the floor this method exists to hold. Such an install has already chosen
        # how much VRAM the cache may take, which is this policy by another route.
        if context.config.get().max_cache_vram_gb is not None:
            return None
        # The cache raises any reservation below its configured floor (`_get_vram_available`), so
        # the node's own estimate is not what will be held free. Asking with the smaller number
        # would clear the gate at low resolutions while the cache reserved more and the pair still
        # took everything.
        effective_reservation = max(reservation, int(context.config.get().device_working_mem_gb * 2**30))
        if device_is_integrated_cuda(device):
            free_headroom = TorchDevice.integrated_cuda_memory_free(device)
            room = (
                second_branch.resident_weight_bytes
                + free_headroom
                - IDEOGRAM4_LEAVE_FREE_FOR_THE_SYSTEM_BYTES
                - effective_reservation
            )
        else:
            _free, total = torch.cuda.mem_get_info(device)
            room = total - IDEOGRAM4_LEAVE_FREE_FOR_THE_SYSTEM_BYTES - effective_reservation - first_branch.weight_bytes
        if room >= second_branch.weight_bytes:
            return None
        return max(room, IDEOGRAM4_MIN_RESIDENT_SECOND_BRANCH_BYTES)

    @staticmethod
    def _hold_the_second_branch_to(context: InvocationContext, second_branch: LoadedModel, target: int) -> None:
        """Correct the second branch down to `target` if its lock still settled above it.

        The reservation handed to that lock is the primary lever and usually lands it there, but it
        is computed from `mem_get_info` while the cache decides from its own accounting, and another
        load can slip into a paced lock's gap. Without this the guarantee would be approximate; with
        it the reservation saves the transfer and this only ever trims what is left over.

        `hold_resident_bytes` leaves behind the tensors a streamed forward cannot fetch per layer,
        such as quantization scales, and keeps the VRAM that streaming the rest in needs (see
        `async_weight_streaming`) within `target`.
        """
        freed = second_branch.hold_resident_bytes(target)
        if freed <= 0:
            return
        # The cache moves the weights to RAM but does not return the blocks to the driver, so
        # without this the bytes stay in torch's reserve -- invisible to the display, which is who
        # the room was made for.
        TorchDevice.empty_cache()
        context.logger.info(
            f"Ideogram 4: streamed {freed / 2**30:.2f} GiB of the unconditional branch to leave room "
            f"for the rest of the system on {second_branch.compute_device}; this trades generation "
            f"time for VRAM and does not happen on a card that fits both branches."
        )
