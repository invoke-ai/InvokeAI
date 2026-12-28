"""These classes implement model patching with LoRAs and Textual Inversions."""

from __future__ import annotations

import math
import pickle
from collections.abc import Callable
from contextlib import AbstractContextManager, contextmanager, nullcontext
from typing import Any, Generator, Iterator, List, Optional, Tuple, Type, Union

import torch
from diffusers.models.unets.unet_2d_condition import UNet2DConditionModel
from transformers import CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer
from transformers.utils.output_capturing import maybe_install_capturing_hooks

from invokeai.app.shared.models import FreeUConfig
from invokeai.backend.model_manager.load.model_cache.model_cache import MODEL_LOAD_LOCK
from invokeai.backend.model_manager.load.model_util import TOKENIZER_RUNTIME_OVERHEAD_BYTES
from invokeai.backend.model_manager.load.optimizations import skip_torch_weight_init
from invokeai.backend.textual_inversion import TextualInversionManager, TextualInversionModelRaw
from invokeai.backend.util.ram import model_load_oom_boundary


class ModelPatcher:
    @staticmethod
    @contextmanager
    def patch_unet_attention_processor(unet: UNet2DConditionModel, processor_cls: Type[Any]):
        """A context manager that patches `unet` with the provided attention processor.

        Args:
            unet (UNet2DConditionModel): The UNet model to patch.
            processor (Type[Any]): Class which will be initialized for each key and passed to set_attn_processor(...).
        """
        unet_orig_processors = unet.attn_processors

        # create separate instance for each attention, to be able modify each attention separately
        unet_new_processors = {key: processor_cls() for key in unet_orig_processors.keys()}
        try:
            unet.set_attn_processor(unet_new_processors)
            yield None

        finally:
            unet.set_attn_processor(unet_orig_processors)

    @classmethod
    @contextmanager
    def apply_ti(
        cls,
        tokenizer: CLIPTokenizer,
        text_encoder: Union[CLIPTextModel, CLIPTextModelWithProjection],
        ti_list: List[Tuple[str, TextualInversionModelRaw]],
        *,
        temporary_host_allocation: Callable[[Callable[[], int]], AbstractContextManager[None]] | None = None,
    ) -> Iterator[Tuple[CLIPTokenizer, TextualInversionManager]]:
        if len(ti_list) == 0:
            yield tokenizer, TextualInversionManager(tokenizer)
            return

        # TODO: This is required since Transformers 4.32 see
        # https://github.com/huggingface/transformers/pull/25088
        # More information by NVIDIA:
        # https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/index.html#requirements-tc
        # This value might need to be changed in the future and take the GPUs model into account as there seem
        # to be ideal values for different GPUS. This value is temporary!
        # For references to the current discussion please see https://github.com/invoke-ai/InvokeAI/pull/4817
        pad_to_multiple_of = 8

        def _skip_init_weights(module: torch.nn.Module) -> None:
            pass

        def _resize_embeddings(
            new_num_tokens: int | None, *, restore: torch.Tensor | None = None
        ) -> torch.nn.Embedding:
            # Accelerate patches register_parameter to put new parameters on meta; skip-init also saves/restores
            # global reset_parameters functions. Exclude concurrent construction before installing skip-init.
            # Resizing copies retained rows. New TI rows are overwritten below; padding rows have no token.
            lock = (
                nullcontext() if MODEL_LOAD_LOCK.write_lock_held_by_current_thread() else MODEL_LOAD_LOCK.write_lock()
            )
            with lock, skip_torch_weight_init():
                if restore is not None:
                    # Rebind before the same-size resize refreshes metadata. Cleanup cannot assume room for a new table.
                    text_encoder.get_input_embeddings().weight.data = restore
                # mean_resizing=False still calls the model's _init_weights on the new table. Whether that reaches a
                # random init depends on the transformers version (CLIP's override ignores a bare embedding in 5.10
                # but chains to the base class's normal init in 5.24), so skip it explicitly.
                text_encoder._init_weights = _skip_init_weights
                try:
                    return text_encoder.resize_token_embeddings(new_num_tokens, pad_to_multiple_of, mean_resizing=False)
                finally:
                    del text_encoder._init_weights

        embedding_dim = text_encoder.get_input_embeddings().weight.shape[1]

        def _get_trigger(ti_name: str, index: int) -> str:
            return f"<{ti_name}-!pad-{index}>" if index else f"<{ti_name}>"

        def _vectors(ti: TextualInversionModelRaw) -> torch.Tensor:
            assert isinstance(ti, TextualInversionModelRaw)
            # SDXL stores one set of vectors for each encoder width.
            if ti.embedding_2 is not None and ti.embedding_2.shape[1] == embedding_dim:
                return ti.embedding_2
            return ti.embedding

        def _peak_bytes() -> int:
            # Count every vector before copying the tokenizer. Reused triggers can only reduce growth.
            weight = text_encoder.get_input_embeddings().weight
            rows = weight.shape[0]
            added = sum(_vectors(ti).shape[0] for _, ti in ti_list)
            padded = math.ceil(rows / pad_to_multiple_of) * pad_to_multiple_of
            grown = padded + math.ceil(added / pad_to_multiple_of) * pad_to_multiple_of
            # An unaligned table is first padded, then copied again into the expanded table.
            new_rows = grown + (padded if padded != rows else 0)
            return TOKENIZER_RUNTIME_OVERHEAD_BYTES + new_rows * embedding_dim * weight.element_size()

        new_tokens_added = 0
        saved_rows: dict[int, torch.Tensor] = {}
        try:
            allocation = temporary_host_allocation(_peak_bytes) if temporary_host_allocation else nullcontext()
            with model_load_oom_boundary("textual inversion"), allocation:
                # CLIPTokenizer cannot remove tokens. A pickle roundtrip is faster than deepcopy for the full vocabulary.
                ti_tokenizer = pickle.loads(pickle.dumps(tokenizer))
                ti_manager = TextualInversionManager(ti_tokenizer)
                padded_weights = _resize_embeddings(None).weight.detach()
                init_tokens_count = padded_weights.shape[0]
                new_tokens_added = sum(
                    ti_tokenizer.add_tokens(_get_trigger(name, i))
                    for name, ti in ti_list
                    for i in range(_vectors(ti).shape[0])
                )
                weights = _resize_embeddings(init_tokens_count + new_tokens_added).weight.detach()

            for name, ti in ti_list:
                vectors = _vectors(ti)
                ti_tokens = []
                for i in range(vectors.shape[0]):
                    trigger = _get_trigger(name, i)
                    token_id = ti_tokenizer.convert_tokens_to_ids(trigger)
                    if token_id == ti_tokenizer.unk_token_id:
                        raise RuntimeError(f"Unable to find token id for token '{trigger}'")

                    row = weights[token_id]
                    if row.shape != vectors.shape[1:]:
                        raise ValueError(
                            f"Cannot load embedding for {trigger}. It was trained on a model with token dimension"
                            f" {vectors.shape[1]}, but the current model has token dimension {row.shape[0]}."
                        )

                    # Without growth, reused tokens are patched directly in the original table.
                    if not new_tokens_added and token_id not in saved_rows:
                        saved_rows[token_id] = row.clone()
                    row.copy_(vectors[i].detach())
                    ti_tokens.append(token_id)

                if len(ti_tokens) > 1:
                    ti_manager.pad_tokens[ti_tokens[0]] = ti_tokens[1:]

            yield ti_tokenizer, ti_manager

        finally:
            # A retained traceback must not keep the expanded weight storage or source vectors alive.
            weights = row = vectors = ti = None
            ti_list = []
            try:
                if new_tokens_added:
                    _resize_embeddings(init_tokens_count, restore=padded_weights)
                else:
                    for token_id in saved_rows:
                        padded_weights[token_id].copy_(saved_rows[token_id])
            finally:
                padded_weights = None
                saved_rows.clear()

    @classmethod
    @contextmanager
    def apply_clip_skip(
        cls,
        text_encoder: Union[CLIPTextModel, CLIPTextModelWithProjection],
        clip_skip: int,
    ) -> Generator[None, Any, Any]:
        # transformers >=5.6 flattened CLIPTextModel (no `text_model` wrapper); CLIPTextModelWithProjection still wraps.
        clip_model = getattr(text_encoder, "text_model", text_encoder)
        if clip_skip > 0:
            # Transformers installs output-capture hooks lazily on the first hidden-state request. Install them on the
            # complete encoder first, or a request while layers are popped leaves the restored layers unhooked.
            maybe_install_capturing_hooks(clip_model)
        layers = clip_model.encoder.layers
        skipped_layers = []
        try:
            for _i in range(clip_skip):
                skipped_layers.append(layers.pop(-1))

            yield

        finally:
            while len(skipped_layers) > 0:
                layers.append(skipped_layers.pop())

    @classmethod
    @contextmanager
    def apply_freeu(
        cls,
        unet: UNet2DConditionModel,
        freeu_config: Optional[FreeUConfig] = None,
    ) -> Generator[None, Any, Any]:
        did_apply_freeu = False
        try:
            assert hasattr(unet, "enable_freeu")  # mypy doesn't pick up this attribute?
            if freeu_config is not None:
                unet.enable_freeu(b1=freeu_config.b1, b2=freeu_config.b2, s1=freeu_config.s1, s2=freeu_config.s2)
                did_apply_freeu = True

            yield

        finally:
            assert hasattr(unet, "disable_freeu")  # mypy doesn't pick up this attribute?
            if did_apply_freeu:
                unet.disable_freeu()
