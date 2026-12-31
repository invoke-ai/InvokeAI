import itertools
import re
import unicodedata
from contextlib import contextmanager
from typing import Iterable, Iterator, List, Optional, Tuple, Union, cast

import torch
from compel import Compel, ReturnedEmbeddingsType, SplitLongTextMode
from compel.prompt_parser import (
    BaseFragment,
    Blend,
    Conjunction,
    CrossAttentionControlSubstitute,
    FlattenedPrompt,
    Fragment,
)
from transformers import CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer

from invokeai.app.invocations.baseinvocation import BaseInvocation, BaseInvocationOutput, invocation, invocation_output
from invokeai.app.invocations.fields import (
    ConditioningField,
    FieldDescriptions,
    Input,
    InputField,
    OutputField,
    TensorField,
    UIComponent,
)
from invokeai.app.invocations.model import CLIPField
from invokeai.app.invocations.primitives import ConditioningOutput
from invokeai.app.services.shared.invocation_context import InvocationContext
from invokeai.app.util.ti_utils import load_textual_inversions
from invokeai.backend.model_manager.load.load_base import LoadedModel
from invokeai.backend.model_manager.taxonomy import BaseModelType
from invokeai.backend.model_patcher import ModelPatcher
from invokeai.backend.patches.layer_patcher import LayerPatcher, PatchSpec
from invokeai.backend.patches.model_patch_raw import ModelPatchRaw
from invokeai.backend.stable_diffusion.diffusion.conditioning_data import (
    BasicConditioningInfo,
    ConditioningFieldData,
    SDXLConditioningInfo,
)
from invokeai.backend.textual_inversion import TextualInversionManager, TextualInversionModelRaw
from invokeai.backend.util.devices import TorchDevice

# unconditioned: Optional[torch.Tensor]


# class ConditioningAlgo(str, Enum):
#    Compose = "compose"
#    ComposeEx = "compose_ex"
#    PerpNeg = "perp_neg"


# Token widths of SDXL's two text encoders, CLIP-L and CLIP-G, each mapped to the other's.
_OTHER_SDXL_ENCODER_WIDTH = {768: 1280, 1280: 768}


# What compel lets follow a word or a group to weight it. Only ".attend(...)" may have space before it and its bracket.
_WEIGHT_OPERATOR = re.compile(r"\++|-+|[ \n\t\r]*\.attend[ \n\t\r]*\([^()]*\)|-?\d*\.?\d+")


def _without_mark_in_fragments(fragments: list[BaseFragment], mark: str) -> list[BaseFragment]:
    """Remove `mark` from parsed fragments, joining neighbors of equal weight as compel's parser does."""
    result: list[BaseFragment] = []
    for fragment in fragments:
        if isinstance(fragment, CrossAttentionControlSubstitute):
            original = _without_mark_in_fragments(fragment.original, mark)
            edited = _without_mark_in_fragments(fragment.edited, mark)
            if original or edited:
                result.append(CrossAttentionControlSubstitute(original, edited, options=dict(fragment.options)))
            continue
        assert isinstance(fragment, Fragment)
        if mark in fragment.text:
            text = " ".join(word for word in fragment.text.replace(mark, "").split(" ") if word)
            if not text:
                continue
            fragment = Fragment(text, fragment.weight)
        previous = result[-1] if result else None
        if isinstance(previous, Fragment) and previous.weight == fragment.weight:
            result[-1] = Fragment(f"{previous.text} {fragment.text}", fragment.weight)
        else:
            result.append(fragment)
    return result


def _without_mark(conjunction: Conjunction, mark: str) -> Conjunction:
    """Remove `mark` from a parsed prompt. A clause with nothing left stays, as the empty clause "" parses."""

    def _clause(prompt: FlattenedPrompt) -> FlattenedPrompt:
        return FlattenedPrompt(_without_mark_in_fragments(prompt.children, mark) or [Fragment("")])

    prompts = [
        Blend([_clause(p) for p in prompt.prompts], prompt.weights, prompt.normalize_weights)
        if isinstance(prompt, Blend)
        else _clause(prompt)
        for prompt in conjunction.prompts
    ]
    return Conjunction(prompts, conjunction.weights, lora_weights=conjunction.lora_weights)


def _removal_candidates(text: str, at: int) -> Iterator[str]:
    """Ways to delete the mark at `text[at]`, the one that takes the most with it first.

    A candidate may take along a weight, or brackets or quotes that hold nothing else, or leave the empty clause "". It
    never takes space around them along: ", ," and ",," are different tokens. These are guesses: the caller keeps only
    what compel parses as intended.
    """
    spans: list[tuple[int, int]] = []
    start, end = at, at + 1
    while True:
        spans.append((start, end))
        if operator := _WEIGHT_OPERATOR.match(text, end):
            end = operator.end()
            spans.append((start, end))
        before, after = text[:start].rstrip(), text[end:].lstrip()
        brackets = before.endswith("(") and not before.endswith("\\(") and after.startswith(")")
        # An even number of unescaped quotes before a quote means that it opens a quoted part.
        quotes = before.endswith('"') and after.startswith('"') and before[:-1].replace('\\"', "").count('"') % 2 == 0
        if not (brackets or quotes):
            break
        start, end = len(before) - 1, len(text) - len(after) + 1

    for replacement in ("", '""'):
        # Each span holds the one before it.
        for start, end in reversed(spans):
            yield text[:start] + replacement + text[end:]


def _is_word_character(char: str) -> bool:
    """A letter, a number, or a mark, which belongs to the letter before it."""
    return unicodedata.category(char)[0] in "LMN"


def _layout(conjunction: Conjunction) -> str:
    """Describe a parsed prompt, keeping only those of its spaces that stand between two words.

    Removing a fragment joins its neighbors with a space, also where they touch in the text, as the commas in
    "a,()0.5,b" or the "!"s in "(a!()!b)1.2" do once the brackets and their weight are gone. Ignoring the space next to
    punctuation also ignores it between two punctuation marks, where CLIP does tell ", ," from ",,". That is safe: this
    only decides whether a deletion from the text is accepted. The text keeps the space it was typed with, and the
    encoded conditioning comes from the parsed prompt.
    """
    text = re.sub(r"\s+", " ", repr(conjunction))
    return "".join(
        char
        for i, char in enumerate(text)
        if char != " " or (_is_word_character(text[i - 1]) and _is_word_character(text[i + 1]))
    )


def _parses_as(text: str, conjunction: Conjunction, mark: str) -> bool:
    try:
        return _layout(_without_mark(Compel.parse_prompt_string(text), mark)) == _layout(conjunction)
    except Exception:
        # A candidate may be no valid prompt at all, and compel raises more than its own parsing errors for one.
        return False


def _remove_triggers(prompt: str, names: Iterable[str], with_text: bool) -> tuple[Conjunction, Optional[str]]:
    """Return `prompt` as if it had been written without the triggers of `names`, parsed and as text.

    The parsed form is what to encode: weights and clauses of everything else are those of the original prompt. A prompt
    of which nothing is left to encode in any clause counts as empty, and its text is "". That includes space and empties
    typed next to a trigger, as in `<x> ""`, `("" <x>)1.5`, `<x> " "` or `("<x>", "").and()`.

    Otherwise the text is what compel reads from text, the pooled output. Finding it takes a parse per candidate, so it
    is None unless `with_text`. It is a best effort, which the parsed form does not depend on.
    """
    # Stands in for the triggers while the prompt is parsed. To compel it is an ordinary word, like "<name>", but a
    # name may also hold characters that compel reads as syntax, such as "." or ",". The prompt must not contain it.
    mark = next(char for char in map(chr, itertools.count(0xE000)) if char not in prompt)
    for name in names:
        prompt = prompt.replace(f"<{name}>", mark)
    conjunction = _without_mark(Compel.parse_prompt_string(prompt), mark)
    clauses = [c for p in conjunction.prompts for c in (p.prompts if isinstance(p, Blend) else [p])]
    if all(clause == FlattenedPrompt([Fragment("")]) for clause in clauses):
        return conjunction, ""
    if not with_text:
        return conjunction, None

    while (at := prompt.find(mark)) >= 0:
        prompt = next(
            (text for text in _removal_candidates(prompt, at) if _parses_as(text, conjunction, mark)),
            # No candidate parses as intended: delete the trigger alone.
            prompt[:at] + prompt[at + 1 :],
        )
    return conjunction, prompt


def _skip_other_encoder_embeddings(
    context: InvocationContext, ti_list: list[tuple[str, TextualInversionModelRaw]], encoder_width: int
) -> list[str]:
    """Remove embeddings that only have vectors for the other SDXL text encoder from `ti_list`, and name them."""
    other_width = _OTHER_SDXL_ENCODER_WIDTH.get(encoder_width)
    # A dict keeps the prompt order and names a repeated trigger once. Any other width is left for apply_ti to reject.
    # The width is the last dimension: a file may store a single vector without the first.
    skipped = dict.fromkeys(
        name
        for name, ti in ti_list
        if {v.shape[-1:] for v in (ti.embedding, ti.embedding_2) if v is not None} == {(other_width,)}
    )
    if skipped:
        # In place: load_textual_inversions clears this list, so no other reference may keep the tensors alive.
        ti_list[:] = [(name, ti) for name, ti in ti_list if name not in skipped]
    for name in skipped:
        context.logger.warning(
            f'Skipping embedding "{name}" (token dimension {other_width}) for the text encoder with token dimension'
            f" {encoder_width}."
        )
    return list(skipped)


@contextmanager
def _patched_clip(
    context: InvocationContext,
    clip: CLIPField,
    text_encoder_info: LoadedModel,
    prompt: str,
    lora_prefix: str,
    with_text: bool,
) -> Iterator[
    tuple[
        CLIPTextModel | CLIPTextModelWithProjection,
        CLIPTokenizer,
        TextualInversionManager,
        Conjunction,
        Optional[str],
    ]
]:
    """Patch the encoder for `prompt`.

    The yielded conjunction and text are the prompt to encode with this encoder, parsed and as text. The text is "" if
    nothing of the prompt is left for this encoder, and may be None if `with_text` is False.
    """

    def _lora_loader() -> Iterator[PatchSpec]:
        for lora in clip.loras:
            lora_info = context.models.load(lora.lora)
            lora_model = lora_info.model
            assert isinstance(lora_model, ModelPatchRaw)
            yield lora_model, lora.weight, lora_info.model_in_ram()

    with (
        load_textual_inversions(prompt, text_encoder_info.config.base, context) as ti_list,
        # Apply all patches while the model is on the target device.
        text_encoder_info.model_on_device() as (cached_weights, text_encoder),
        context.models.load(clip.tokenizer) as tokenizer,
        LayerPatcher.apply_smart_model_patches(
            model=text_encoder,
            patches=_lora_loader(),
            prefix=lora_prefix,
            dtype=text_encoder.dtype,
            cached_weights=cached_weights,
        ),
        # Apply CLIP Skip after LoRA to prevent LoRA application from failing on skipped layers.
        ModelPatcher.apply_clip_skip(text_encoder, clip.skipped_layers),
    ):
        skipped: list[str] = []
        if ti_list and text_encoder_info.config.base == BaseModelType.StableDiffusionXL:
            encoder_width = text_encoder.get_input_embeddings().weight.shape[1]
            skipped = _skip_other_encoder_embeddings(context, ti_list, encoder_width)

        with ModelPatcher.apply_ti(
            tokenizer, text_encoder, ti_list, temporary_host_allocation=text_encoder_info.temporary_host_allocation
        ) as (patched_tokenizer, ti_manager):
            context.util.signal_progress("Building conditioning")
            assert isinstance(tokenizer, CLIPTokenizer)
            if skipped:
                conjunction, text = _remove_triggers(prompt, skipped, with_text)
            else:
                conjunction, text = Compel.parse_prompt_string(prompt), prompt
            yield text_encoder, patched_tokenizer, ti_manager, conjunction, text


@invocation(
    "compel",
    title="Prompt - SD1.5",
    tags=["prompt", "compel"],
    category="prompt",
    version="1.2.1",
    idle_gpu_offloadable=True,
)
class CompelInvocation(BaseInvocation):
    """Parse prompt using compel package to conditioning."""

    prompt: str = InputField(
        default="",
        description=FieldDescriptions.compel_prompt,
        ui_component=UIComponent.Textarea,
    )
    clip: CLIPField = InputField(
        title="CLIP",
        description=FieldDescriptions.clip,
    )
    mask: Optional[TensorField] = InputField(
        default=None, description="A mask defining the region that this conditioning prompt applies to."
    )

    @torch.no_grad()
    def invoke(self, context: InvocationContext) -> ConditioningOutput:
        text_encoder_info = context.models.load(self.clip.text_encoder)
        with _patched_clip(context, self.clip, text_encoder_info, self.prompt, "lora_te_", with_text=False) as (
            text_encoder,
            patched_tokenizer,
            ti_manager,
            conjunction,
            _,
        ):
            assert isinstance(text_encoder, CLIPTextModel)
            compel = Compel(
                tokenizer=patched_tokenizer,
                text_encoder=text_encoder,
                textual_inversion_manager=ti_manager,
                dtype_for_device_getter=TorchDevice.choose_torch_dtype,
                truncate_long_prompts=False,
                device=text_encoder_info.compute_device,
                split_long_text_mode=SplitLongTextMode.SENTENCES,
            )

            if context.config.get().log_tokenization:
                log_tokenization_for_conjunction(conjunction, patched_tokenizer)

            c, _options = compel.build_conditioning_tensor_for_conjunction(conjunction)

        del compel, patched_tokenizer, ti_manager, text_encoder, text_encoder_info

        c = c.detach().to("cpu")

        conditioning_data = ConditioningFieldData(conditionings=[BasicConditioningInfo(embeds=c)])

        conditioning_name = context.conditioning.save(conditioning_data)
        return ConditioningOutput(
            conditioning=ConditioningField(
                conditioning_name=conditioning_name,
                mask=self.mask,
            )
        )


def _pad_to_same_length(a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Append zero tokens to the shorter of two conditioning tensors."""
    length = max(a.shape[1], b.shape[1])
    a, b = (torch.nn.functional.pad(c, (0, 0, 0, length - c.shape[1])) for c in (a, b))
    return a, b


class SDXLPromptInvocationBase:
    """Prompt processor for SDXL models."""

    def _zero_conditioning(
        self, text_encoder_info: LoadedModel, get_pooled: bool
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        cpu_text_encoder = text_encoder_info.model
        assert isinstance(cpu_text_encoder, torch.nn.Module)
        c = torch.zeros(
            (
                1,
                cpu_text_encoder.config.max_position_embeddings,
                cpu_text_encoder.config.hidden_size,
            ),
            dtype=cpu_text_encoder.dtype,
        )
        if get_pooled:
            c_pooled = torch.zeros(
                (1, cpu_text_encoder.config.hidden_size),
                dtype=c.dtype,
            )
        else:
            c_pooled = None
        return c, c_pooled

    def run_clip_compel(
        self,
        context: InvocationContext,
        clip_field: CLIPField,
        prompt: str,
        get_pooled: bool,
        lora_prefix: str,
        zero_on_empty: bool,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        clauses, c_pooled = self._encode_clauses(context, clip_field, prompt, get_pooled, lora_prefix, zero_on_empty)
        return torch.cat(clauses, dim=1), c_pooled

    def _encode_clauses(
        self,
        context: InvocationContext,
        clip_field: CLIPField,
        prompt: str,
        get_pooled: bool,
        lora_prefix: str,
        zero_on_empty: bool,
    ) -> Tuple[list[torch.Tensor], Optional[torch.Tensor]]:
        """Like `run_clip_compel`, with one tensor per clause of an `.and()`."""
        text_encoder_info = context.models.load(clip_field.text_encoder)
        # return zero on empty
        if prompt == "" and zero_on_empty:
            c, c_pooled = self._zero_conditioning(text_encoder_info, get_pooled)
            return [c], c_pooled

        with _patched_clip(context, clip_field, text_encoder_info, prompt, lora_prefix, with_text=get_pooled) as (
            text_encoder,
            patched_tokenizer,
            ti_manager,
            conjunction,
            encoder_prompt,
        ):
            assert isinstance(text_encoder, (CLIPTextModel, CLIPTextModelWithProjection))
            # A prompt that held only left-out triggers is empty for this encoder.
            if encoder_prompt == "" and zero_on_empty:
                c, c_pooled = self._zero_conditioning(text_encoder_info, get_pooled)
                return [c], c_pooled

            text_encoder = cast(CLIPTextModel, text_encoder)
            compel = Compel(
                tokenizer=patched_tokenizer,
                text_encoder=text_encoder,
                textual_inversion_manager=ti_manager,
                dtype_for_device_getter=TorchDevice.choose_torch_dtype,
                truncate_long_prompts=False,  # TODO:
                returned_embeddings_type=ReturnedEmbeddingsType.PENULTIMATE_HIDDEN_STATES_NON_NORMALIZED,  # TODO: clip skip
                requires_pooled=get_pooled,
                device=text_encoder_info.compute_device,
                split_long_text_mode=SplitLongTextMode.SENTENCES,
            )

            if context.config.get().log_tokenization:
                # TODO: better logging for and syntax
                log_tokenization_for_conjunction(conjunction, patched_tokenizer)

            # TODO: ask for optimizations? to not run text_encoder twice
            # One clause at a time gives the parts that compel would concatenate.
            clauses = [
                compel.build_conditioning_tensor_for_conjunction(Conjunction([clause], [weight]))[0]
                for clause, weight in zip(conjunction.prompts, conjunction.weights, strict=True)
            ]
            if get_pooled:
                assert encoder_prompt is not None
                c_pooled = compel.conditioning_provider.get_pooled_embeddings([encoder_prompt])
            else:
                c_pooled = None

        del compel, patched_tokenizer, ti_manager, text_encoder, text_encoder_info

        clauses = [c.detach().to("cpu") for c in clauses]
        if c_pooled is not None:
            c_pooled = c_pooled.detach().to("cpu")

        return clauses, c_pooled


@invocation(
    "sdxl_compel_prompt",
    title="Prompt - SDXL",
    tags=["sdxl", "compel", "prompt"],
    category="prompt",
    version="1.2.1",
    idle_gpu_offloadable=True,
)
class SDXLCompelPromptInvocation(BaseInvocation, SDXLPromptInvocationBase):
    """Parse prompt using compel package to conditioning."""

    prompt: str = InputField(
        default="",
        description=FieldDescriptions.compel_prompt,
        ui_component=UIComponent.Textarea,
    )
    style: str = InputField(
        default="",
        description=FieldDescriptions.compel_prompt,
        ui_component=UIComponent.Textarea,
    )
    original_width: int = InputField(default=1024, description="")
    original_height: int = InputField(default=1024, description="")
    crop_top: int = InputField(default=0, description="")
    crop_left: int = InputField(default=0, description="")
    target_width: int = InputField(default=1024, description="")
    target_height: int = InputField(default=1024, description="")
    clip: CLIPField = InputField(description=FieldDescriptions.clip, input=Input.Connection, title="CLIP 1")
    clip2: CLIPField = InputField(description=FieldDescriptions.clip, input=Input.Connection, title="CLIP 2")
    mask: Optional[TensorField] = InputField(
        default=None, description="A mask defining the region that this conditioning prompt applies to."
    )

    @torch.no_grad()
    def invoke(self, context: InvocationContext) -> ConditioningOutput:
        # The UI sends the prompt as the style too, so a style that equals the prompt is not a second text.
        same_prompt = self.style.strip() in ("", self.prompt.strip())
        clauses1, _ = self._encode_clauses(context, self.clip, self.prompt, False, "lora_te1_", zero_on_empty=True)
        clauses2, c2_pooled = self._encode_clauses(
            context,
            self.clip2,
            self.style if self.style.strip() else self.prompt,
            True,
            "lora_te2_",
            zero_on_empty=True,
        )

        original_size = (self.original_height, self.original_width)
        crop_coords = (self.crop_top, self.crop_left)
        target_size = (self.target_height, self.target_width)

        add_time_ids = torch.tensor([original_size + crop_coords + target_size])

        # The encoders can need different numbers of 77-token blocks for a clause: one leaves a trigger out, or an
        # embedding has a different number of vectors per encoder. Pad clause by clause, so that each clause starts at
        # the same position for both. A different style prompt has clauses of its own.
        if same_prompt and len(clauses1) == len(clauses2):
            pairs = [_pad_to_same_length(a, b) for a, b in zip(clauses1, clauses2, strict=True)]
            clauses1, clauses2 = [a for a, _ in pairs], [b for _, b in pairs]

        # [1, 77, 768], [1, 154, 1280]
        c1, c2 = _pad_to_same_length(torch.cat(clauses1, dim=1), torch.cat(clauses2, dim=1))

        assert c2_pooled is not None
        conditioning_data = ConditioningFieldData(
            conditionings=[
                SDXLConditioningInfo(
                    embeds=torch.cat([c1, c2], dim=-1), pooled_embeds=c2_pooled, add_time_ids=add_time_ids
                )
            ]
        )

        conditioning_name = context.conditioning.save(conditioning_data)

        return ConditioningOutput(
            conditioning=ConditioningField(
                conditioning_name=conditioning_name,
                mask=self.mask,
            )
        )


@invocation(
    "sdxl_refiner_compel_prompt",
    title="Prompt - SDXL Refiner",
    tags=["sdxl", "compel", "prompt"],
    category="prompt",
    version="1.1.2",
    idle_gpu_offloadable=True,
)
class SDXLRefinerCompelPromptInvocation(BaseInvocation, SDXLPromptInvocationBase):
    """Parse prompt using compel package to conditioning."""

    style: str = InputField(
        default="",
        description=FieldDescriptions.compel_prompt,
        ui_component=UIComponent.Textarea,
    )  # TODO: ?
    original_width: int = InputField(default=1024, description="")
    original_height: int = InputField(default=1024, description="")
    crop_top: int = InputField(default=0, description="")
    crop_left: int = InputField(default=0, description="")
    aesthetic_score: float = InputField(default=6.0, description=FieldDescriptions.sdxl_aesthetic)
    clip2: CLIPField = InputField(description=FieldDescriptions.clip, input=Input.Connection)

    @torch.no_grad()
    def invoke(self, context: InvocationContext) -> ConditioningOutput:
        # TODO: if there will appear lora for refiner - write proper prefix
        c2, c2_pooled = self.run_clip_compel(context, self.clip2, self.style, True, "<NONE>", zero_on_empty=False)

        original_size = (self.original_height, self.original_width)
        crop_coords = (self.crop_top, self.crop_left)

        add_time_ids = torch.tensor([original_size + crop_coords + (self.aesthetic_score,)])

        assert c2_pooled is not None
        conditioning_data = ConditioningFieldData(
            conditionings=[SDXLConditioningInfo(embeds=c2, pooled_embeds=c2_pooled, add_time_ids=add_time_ids)]
        )

        conditioning_name = context.conditioning.save(conditioning_data)

        return ConditioningOutput.build(conditioning_name)


@invocation_output("clip_skip_output")
class CLIPSkipInvocationOutput(BaseInvocationOutput):
    """CLIP skip node output"""

    clip: Optional[CLIPField] = OutputField(default=None, description=FieldDescriptions.clip, title="CLIP")


@invocation(
    "clip_skip",
    title="Apply CLIP Skip - SD1.5, SDXL",
    tags=["clipskip", "clip", "skip"],
    category="prompt",
    version="1.1.1",
)
class CLIPSkipInvocation(BaseInvocation):
    """Skip layers in clip text_encoder model."""

    clip: CLIPField = InputField(description=FieldDescriptions.clip, input=Input.Connection, title="CLIP")
    skipped_layers: int = InputField(default=0, ge=0, description=FieldDescriptions.skipped_layers)

    def invoke(self, context: InvocationContext) -> CLIPSkipInvocationOutput:
        self.clip.skipped_layers += self.skipped_layers
        return CLIPSkipInvocationOutput(
            clip=self.clip,
        )


def get_max_token_count(
    tokenizer: CLIPTokenizer,
    prompt: Union[FlattenedPrompt, Blend, Conjunction],
    truncate_if_too_long: bool = False,
) -> int:
    if type(prompt) is Blend:
        blend: Blend = prompt
        return max([get_max_token_count(tokenizer, p, truncate_if_too_long) for p in blend.prompts])
    elif type(prompt) is Conjunction:
        conjunction: Conjunction = prompt
        return sum([get_max_token_count(tokenizer, p, truncate_if_too_long) for p in conjunction.prompts])
    else:
        return len(get_tokens_for_prompt_object(tokenizer, prompt, truncate_if_too_long))


def get_tokens_for_prompt_object(
    tokenizer: CLIPTokenizer, parsed_prompt: FlattenedPrompt, truncate_if_too_long: bool = True
) -> List[str]:
    if type(parsed_prompt) is Blend:
        raise ValueError("Blend is not supported here - you need to get tokens for each of its .children")

    text_fragments = [
        (
            x.text
            if type(x) is Fragment
            else (" ".join([f.text for f in x.original]) if type(x) is CrossAttentionControlSubstitute else str(x))
        )
        for x in parsed_prompt.children
    ]
    text = " ".join(text_fragments)
    tokens: List[str] = tokenizer.tokenize(text)
    if truncate_if_too_long:
        max_tokens_length = tokenizer.model_max_length - 2  # typically 75
        tokens = tokens[0:max_tokens_length]
    return tokens


def log_tokenization_for_conjunction(
    c: Conjunction, tokenizer: CLIPTokenizer, display_label_prefix: Optional[str] = None
) -> None:
    display_label_prefix = display_label_prefix or ""
    for i, p in enumerate(c.prompts):
        if len(c.prompts) > 1:
            this_display_label_prefix = f"{display_label_prefix}(conjunction part {i + 1}, weight={c.weights[i]})"
        else:
            assert display_label_prefix is not None
            this_display_label_prefix = display_label_prefix
        log_tokenization_for_prompt_object(p, tokenizer, display_label_prefix=this_display_label_prefix)


def log_tokenization_for_prompt_object(
    p: Union[Blend, FlattenedPrompt], tokenizer: CLIPTokenizer, display_label_prefix: Optional[str] = None
) -> None:
    display_label_prefix = display_label_prefix or ""
    if type(p) is Blend:
        blend: Blend = p
        for i, c in enumerate(blend.prompts):
            log_tokenization_for_prompt_object(
                c,
                tokenizer,
                display_label_prefix=f"{display_label_prefix}(blend part {i + 1}, weight={blend.weights[i]})",
            )
    elif type(p) is FlattenedPrompt:
        flattened_prompt: FlattenedPrompt = p
        if flattened_prompt.wants_cross_attention_control:
            original_fragments = []
            edited_fragments = []
            for f in flattened_prompt.children:
                if type(f) is CrossAttentionControlSubstitute:
                    original_fragments += f.original
                    edited_fragments += f.edited
                else:
                    original_fragments.append(f)
                    edited_fragments.append(f)

            original_text = " ".join([x.text for x in original_fragments])
            log_tokenization_for_text(
                original_text,
                tokenizer,
                display_label=f"{display_label_prefix}(.swap originals)",
            )
            edited_text = " ".join([x.text for x in edited_fragments])
            log_tokenization_for_text(
                edited_text,
                tokenizer,
                display_label=f"{display_label_prefix}(.swap replacements)",
            )
        else:
            text = " ".join([x.text for x in flattened_prompt.children])
            log_tokenization_for_text(text, tokenizer, display_label=display_label_prefix)


def log_tokenization_for_text(
    text: str,
    tokenizer: CLIPTokenizer,
    display_label: Optional[str] = None,
    truncate_if_too_long: Optional[bool] = False,
) -> None:
    """shows how the prompt is tokenized
    # usually tokens have '</w>' to indicate end-of-word,
    # but for readability it has been replaced with ' '
    """
    tokens = tokenizer.tokenize(text)
    tokenized = ""
    discarded = ""
    usedTokens = 0
    totalTokens = len(tokens)

    for i in range(0, totalTokens):
        token = tokens[i].replace("</w>", " ")
        # alternate color
        s = (usedTokens % 6) + 1
        if truncate_if_too_long and i >= tokenizer.model_max_length:
            discarded = discarded + f"\x1b[0;3{s};40m{token}"
        else:
            tokenized = tokenized + f"\x1b[0;3{s};40m{token}"
            usedTokens += 1

    if usedTokens > 0:
        print(f"\n>> [TOKENLOG] Tokens {display_label or ''} ({usedTokens}):")
        print(f"{tokenized}\x1b[0m")

    if discarded != "":
        print(f"\n>> [TOKENLOG] Tokens Discarded ({totalTokens - usedTokens}):")
        print(f"{discarded}\x1b[0m")
