"""State-dict conversion for MiniMax H3 single-file transformer checkpoints.

The MiniMax/Comfy-Org single-file H3 transformers (both bf16 and int8-convrot
quantized, full and AdaLN-pruned) use the original remote-code key layout. This
module renames it to the diffusers
``MiniMaxH3Transformer3DModel`` / ``MiniMaxH3PrunedTransformer3DModel`` layout:

- ``blocks.N.*``                     -> ``transformer_blocks.N.*``
- ``token_refiner.blocks.N.*``       -> ``token_refiner.refiner_blocks.N.*``
- ``attn.qkv_proj`` (fused)          -> row-split into ``attn.to_q/to_k/to_v``
  (``weight_scale`` rows split identically — scales are per output channel)
- ``attn.out_proj``                  -> ``attn.to_out.0``
- ``attn.q_norm`` / ``attn.k_norm``  -> ``attn.norm_q`` / ``attn.norm_k``
- ``mlp.fc1`` (fused SwiGLU)         -> ``ff.net.0.proj`` (halves SWAPPED: [gate; value] -> [value; gate])
- ``mlp.fc2``                        -> ``ff.net.2``
- ``final_layer.norm``               -> ``norm_out.norm``
- ``final_layer.adaln_proj.linear``  -> ``norm_out.linear``
- ``final_layer.video_out``          -> ``proj_out``
- ``final_layer.audio_out``          -> ``audio_proj_out``
- ``video_patch_proj``               -> ``proj_in``
- ``audio_patch_proj``               -> ``audio_proj_in``
- ``condition_proj``                 -> ``context_embedder``
- ``rope.inv_freq``                  -> dropped (computed, non-persistent buffer)
- ``adaln_t_table``                  -> unchanged (pruned checkpoints only)
- ``<layer>.comfy_quant``            -> removed from the state dict; returned as a
  parsed marker dict keyed by the CONVERTED module name (a fused qkv marker fans
  out to all three of ``to_q``/``to_k``/``to_v``).
- ``attn.comfy_attention.config``    -> dropped (image files; a byte blob without a module)

MiniMax-H3-Image files (``convert_minimax_h3_image_checkpoint``) additionally stack their six PDD output heads in
``final_layer.video_out`` as one bank (a full head plus offsets); it becomes ``pdd_proj_out.{0..5}``.
"""

from collections.abc import Mapping
from typing import Any

import torch

from invokeai.backend.quantization.int8_convrot import (
    dequantize_convrot_weight,
    extract_int8_convrot_markers,
    int8_precision_hints,
    marker_layout,
    parse_comfy_quant_marker,
    reject_unmarked_int8_weights,
)
from invokeai.backend.quantization.single_file_checkpoint import KeyConversion

_COMFY_QUANT_SUFFIX = ".comfy_quant"
_QKV_SUFFIXES = (".weight", ".weight_scale", _COMFY_QUANT_SUFFIX)

# Applied after the block-prefix renames; needles include the surrounding dots so they can
# only match whole path segments.
_SUBKEY_RENAMES = (
    (".attn.q_norm.", ".attn.norm_q."),
    (".attn.k_norm.", ".attn.norm_k."),
    (".attn.out_proj.", ".attn.to_out.0."),
    (".mlp.fc1.", ".ff.net.0.proj."),
    (".mlp.fc2.", ".ff.net.2."),
)

_PREFIX_RENAMES = (
    # Order matters: token_refiner.blocks. must be rewritten before the bare blocks. prefix.
    ("token_refiner.blocks.", "token_refiner.refiner_blocks."),
    ("blocks.", "transformer_blocks."),
    ("final_layer.adaln_proj.linear.", "norm_out.linear."),
    ("final_layer.norm.", "norm_out.norm."),
    ("final_layer.video_out.", "proj_out."),
    ("final_layer.audio_out.", "audio_proj_out."),
    ("video_patch_proj.", "proj_in."),
    ("audio_patch_proj.", "audio_proj_in."),
    ("condition_proj.", "context_embedder."),
    # Full (non-pruned) checkpoints only: the timestep MLP maps onto diffusers'
    # TimestepEmbedding attribute names (linear_1: freq_dim -> hidden, linear_2: hidden -> out).
    ("time_embedder.proj_in.", "time_embedder.linear_1."),
    ("time_embedder.proj_out.", "time_embedder.linear_2."),
)


def _rename_key(key: str) -> str:
    for old, new in _PREFIX_RENAMES:
        if key.startswith(old):
            key = new + key[len(old) :]
            break
    for old, new in _SUBKEY_RENAMES:
        key = key.replace(old, new)
    return key


def _split_quant_markers(
    layout: dict[str, torch.Tensor],
    header_layers: Mapping[str, Any] | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, dict[str, Any]]]:
    """Move the ``.comfy_quant`` blobs out of a converted layout, parsed, keyed by module name."""
    markers = extract_int8_convrot_markers(layout, header_layers=header_layers, allow_header_only=False)
    # The header gate reads raw bytes. Its marker can still be unreadable as a tensor (e.g. bfloat16).
    for key in layout:
        if key.endswith(_COMFY_QUANT_SUFFIX):
            raise ValueError(f"Unsupported comfy_quant format on {key.removesuffix(_COMFY_QUANT_SUFFIX)}")
    reject_unmarked_int8_weights(layout, markers, "MiniMax H3")
    return layout, markers


def _convert_layout(state_dict: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """The layout pass shared by the video and image transformers: renames, fused-qkv split, SwiGLU half swap.

    Quantization side channels travel with their weight: ``weight_scale`` rows split and swap with it, and a fused
    qkv's ``comfy_quant`` blob is copied to ``to_q``/``to_k``/``to_v``. Every ``comfy_quant`` stays in the result
    under its converted module path; the caller parses it out or leaves it for ``SingleFileCheckpoint``.
    ``rope.inv_freq`` (a computed buffer) and ``attn.comfy_attention.config`` (a byte blob without a module) are
    dropped.
    """
    converted: dict[str, torch.Tensor] = {}

    for key, tensor in state_dict.items():
        if key == "rope.inv_freq" or key.endswith(".attn.comfy_attention.config"):
            continue

        new_key = _rename_key(key)
        is_marker = new_key.endswith(_COMFY_QUANT_SUFFIX)

        qkv_at = new_key.find(".attn.qkv_proj")
        if qkv_at != -1:
            suffix = new_key[qkv_at + len(".attn.qkv_proj") :]
            if suffix not in _QKV_SUFFIXES:
                raise ValueError(f"Unexpected fused-qkv key {key!r} (suffix {suffix!r})")
            stem = new_key[: qkv_at + len(".attn.")]
            if is_marker:
                for proj in ("to_q", "to_k", "to_v"):
                    converted[stem + proj + suffix] = tensor
                continue
            if tensor.shape[0] % 3 != 0:
                raise ValueError(f"Fused qkv tensor {key!r} has {tensor.shape[0]} rows, not divisible by 3")
            rows = tensor.shape[0] // 3
            for i, proj in enumerate(("to_q", "to_k", "to_v")):
                converted[stem + proj + suffix] = tensor[i * rows : (i + 1) * rows]
            continue

        # The fused SwiGLU input projection's halves are ordered [gate; value] in the
        # remote-code layout (silu on the FIRST half) but [value; gate] in diffusers'
        # SwiGLU (silu on the SECOND half) - verified bit-exactly against the diffusers
        # folder: file[:H] == folder[H:] and file[H:] == folder[:H]. Swap the halves,
        # including the per-output-row scales of quantized fc1 layers. Without this swap
        # every block's MLP computes silu(value)*gate and the model emits garbage.
        if ".ff.net.0.proj." in new_key and not is_marker:
            if tensor.shape[0] % 2 != 0:
                raise ValueError(f"Fused SwiGLU tensor {key!r} has odd row count {tensor.shape[0]}")
            half = tensor.shape[0] // 2
            converted[new_key] = torch.cat([tensor[half:], tensor[:half]], dim=0)
            continue

        converted[new_key] = tensor

    return converted


def convert_minimax_h3_checkpoint_to_diffusers(
    state_dict: dict[str, torch.Tensor],
    *,
    header_layers: Mapping[str, Any] | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, dict[str, Any]]]:
    """Convert a remote-code-layout H3 state dict to the diffusers layout.

    Returns ``(converted_state_dict, quant_markers)`` where ``quant_markers`` maps each
    converted quantized MODULE name (e.g. ``transformer_blocks.0.attn.to_q``) to its parsed
    ``comfy_quant`` JSON dict. Non-quantized checkpoints return an empty marker dict.
    """
    hints = {
        target: hint
        for path, hint in int8_precision_hints(header_layers or {}).items()
        for target in _layer_targets(path)
    }
    return _split_quant_markers(_convert_layout(state_dict), hints)


# --- MiniMax-H3-Image single files (Comfy-Org minimax_h3_image_*) ---------------------------------

_IMAGE_PDD_HEADS = 6
_IMAGE_HEAD_BANK = "final_layer.video_out."


def split_pdd_head_offsets(stacked: torch.Tensor, *, num_heads: int = _IMAGE_PDD_HEADS) -> list[torch.Tensor]:
    """Split a ``[num_heads * rows, ...]`` bank whose block 0 is a full head and whose later blocks are OFFSETS from it
    into the per-head tensors: head ``k`` is ``R0 + Rk`` (``k >= 1``), head 0 is ``R0``. Computed in float32.

    The rule is linear, so it applies alike to head weights, biases and LoRA ``lora_up`` matrices.
    """
    if stacked.dim() == 0 or stacked.shape[0] % num_heads != 0:
        raise ValueError(
            f"A bank of {num_heads} PDD heads needs a row count divisible by {num_heads}, got {tuple(stacked.shape)}."
        )
    blocks = stacked.to(torch.float32).reshape(num_heads, stacked.shape[0] // num_heads, *stacked.shape[1:])
    return [blocks[0].clone() if k == 0 else blocks[0] + blocks[k] for k in range(num_heads)]


def decode_pdd_head_bank(
    weight: torch.Tensor, bias: torch.Tensor, *, patch_dim: int, num_heads: int = _IMAGE_PDD_HEADS
) -> dict[str, torch.Tensor]:
    """Split the single-file PDD output-head bank into diffusers' per-step ``pdd_proj_out.{k}`` heads.

    The file stores the ``num_heads`` heads as ``[num_heads * patch_dim, hidden]`` rows (see
    ``split_pdd_head_offsets`` for the offset rule), for the bias alike. The heads are a float32 island.
    """
    rows = patch_dim * num_heads
    if weight.dim() != 2 or weight.shape[0] != rows or bias.shape != (rows,):
        raise ValueError(
            f"The PDD head bank must have {num_heads} heads of {patch_dim} rows ({rows} in all), got weight "
            f"{tuple(weight.shape)} and bias {tuple(bias.shape)}."
        )
    out: dict[str, torch.Tensor] = {}
    for k, (w, b) in enumerate(
        zip(
            split_pdd_head_offsets(weight, num_heads=num_heads),
            split_pdd_head_offsets(bias, num_heads=num_heads),
            strict=True,
        )
    ):
        out[f"pdd_proj_out.{k}.weight"] = w
        out[f"pdd_proj_out.{k}.bias"] = b
    return out


def _pop_dense_weight(state_dict: dict[str, torch.Tensor], layer: str) -> torch.Tensor:
    """Take ``layer``'s weight and its quantization side channels out of ``state_dict``, an int8 weight decoded to
    float32."""
    weight = state_dict.pop(f"{layer}.weight")
    scale = state_dict.pop(f"{layer}.weight_scale", None)
    marker_blob = state_dict.pop(f"{layer}{_COMFY_QUANT_SUFFIX}", None)
    if weight.dtype != torch.int8:
        if scale is not None:
            raise ValueError(f"'{layer}' has a weight_scale, but its weight is {weight.dtype}, not int8.")
        return weight
    if scale is None or marker_blob is None:
        raise ValueError(f"The int8 layer '{layer}' has no weight_scale / comfy_quant marker beside it.")
    layout = marker_layout(parse_comfy_quant_marker(marker_blob))
    return dequantize_convrot_weight(
        weight, scale, layout.convrot, torch.float32, layout.group_size, packed_int4=layout.packed_int4
    )


def _is_image_fp32_layer(layer: str) -> bool:
    """Whether a file's layer is one the pruned transformer runs float32 (``_keep_in_fp32_modules``): the patch
    projection and every AdaLN projection. Their forwards cast the input to the weight's dtype, which would truncate
    it to int8 for a layer kept packed."""
    return layer == "video_patch_proj" or layer.endswith("adaln_proj.linear")


def _convert_image_layout(state_dict: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """The shared layout pass for an image checkpoint, with the head bank and the int8 float32 islands decoded; the
    other layers' markers stay as blobs."""
    audio = [key for key in state_dict if "audio" in key]
    if audio:
        raise ValueError(
            f"A MiniMax-H3-Image checkpoint has no audio stream, but this file has {audio[0]!r} "
            "(and may be a video checkpoint)."
        )
    if _IMAGE_HEAD_BANK + "weight" not in state_dict or "video_patch_proj.weight" not in state_dict:
        raise ValueError("Not a MiniMax-H3-Image checkpoint: no final_layer.video_out head bank or video_patch_proj.")
    patch_dim = state_dict["video_patch_proj.weight"].shape[1]
    state_dict = dict(state_dict)
    weight = _pop_dense_weight(state_dict, _IMAGE_HEAD_BANK[:-1])
    heads = decode_pdd_head_bank(weight, state_dict.pop(_IMAGE_HEAD_BANK + "bias"), patch_dim=patch_dim)
    for layer in [key[: -len(".weight")] for key in state_dict if key.endswith(".weight")]:
        if _is_image_fp32_layer(layer):
            state_dict[f"{layer}.weight"] = _pop_dense_weight(state_dict, layer)
    layout = _convert_layout(state_dict)
    layout.update(heads)
    return layout


def convert_minimax_h3_image_checkpoint(
    state_dict: Mapping[str, torch.Tensor],
) -> tuple[dict[str, torch.Tensor], dict[str, dict[str, Any]]]:
    """Convert a Comfy-layout MiniMax-H3-Image state dict (bf16 or int8-convrot, AdaLN-pruned) to the keys of
    ``MiniMaxH3ImagePrunedTransformer2DModel``.

    Same renames, fused-qkv split and SwiGLU swap as the video converter, plus the PDD head bank decoded into
    ``pdd_proj_out.{0..5}`` (see :func:`decode_pdd_head_bank`). Refuses a file with audio tensors or a head bank
    that is not six heads of ``patch_dim`` rows. Returns ``(converted, quant_markers)`` like the video converter.
    """
    return _split_quant_markers(_convert_image_layout(state_dict))


def _layer_targets(path: str, *, image: bool = False) -> list[str]:
    """The converted module paths a checkpoint layer path ends up as (none when it is dropped or decoded away)."""
    if (image and path.startswith(_IMAGE_HEAD_BANK[:-1])) or path == "rope" or path.endswith(".attn.comfy_attention"):
        return []
    renamed = _rename_key(path + ".weight")[: -len(".weight")]
    if renamed.endswith(".attn.qkv_proj"):
        stem = renamed[: -len("qkv_proj")]
        return [stem + proj for proj in ("to_q", "to_k", "to_v")]
    return [renamed]


def minimax_h3_image_key_conversion() -> KeyConversion:
    """The image checkpoint's conversion for ``SingleFileCheckpoint.recover(..., convert=...)``.

    ``state_dict`` is the layout pass with the head bank and the int8 float32 islands decoded and every other
    ``comfy_quant`` / ``weight_scale`` left beside its (split) weight, so ``recover`` reads the int8 markers from the
    converted dict. ``layers`` re-keys header entries the same way. The family does not decode nvfp4, so ``payloads`` is None.
    """
    return KeyConversion(
        state_dict=_convert_image_layout,
        layers=lambda entries: {
            target: entry for path, entry in entries.items() for target in _layer_targets(path, image=True)
        },
        payloads=None,
    )


# --- Quantized Qwen3-VL text encoder single files (Comfy-Org qwen3vl_32b_minimax_h3_*) ---------

_TE_PREFIX_RENAMES = (
    # Order matters: `model.` would also match `model.visual.` if visual came second.
    ("visual.", "model.visual."),
    ("model.", "model.language_model."),
)


def _rename_text_encoder_key(key: str) -> str:
    for old, new in _TE_PREFIX_RENAMES:
        if key.startswith(old):
            return new + key[len(old) :]
    return key


def minimax_h3_text_encoder_key_conversion() -> KeyConversion:
    """The text encoder checkpoint's conversion for ``SingleFileCheckpoint.recover(..., convert=...)``.

    Renames ``visual.*`` -> ``model.visual.*`` and ``model.*`` -> ``model.language_model.*`` across the state dict,
    header entries, and popped nvfp4 payloads, leaving ``.comfy_quant`` and ``.weight_scale`` intact in the state
    dict so ``SingleFileCheckpoint.recover`` extracts int8 markers and header precision hints.
    """
    return KeyConversion(
        state_dict=lambda sd: {_rename_text_encoder_key(key): tensor for key, tensor in sd.items()},
        layers=lambda entries: {_rename_text_encoder_key(path): entry for path, entry in entries.items()},
        payloads=lambda payloads: {_rename_text_encoder_key(path): payload for path, payload in payloads.items()},
    )


def convert_minimax_h3_text_encoder_checkpoint(
    state_dict: dict[str, torch.Tensor],
    *,
    header_layers: Mapping[str, Any] | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, dict[str, Any]]]:
    """Convert a Comfy-layout Qwen3-VL H3 text-encoder state dict to the transformers layout.

    The file uses the flat Qwen2-VL-style layout (``model.layers.*`` / ``visual.*``); installed
    transformers' ``Qwen3VLForConditionalGeneration`` nests these under ``model.language_model.*``
    and ``model.visual.*``. Unlike the H3 transformer repacks there are no fused projections -
    q/k/v are stored separately - so this is a pure prefix rename plus ``comfy_quant`` marker
    extraction (markers are returned keyed by the CONVERTED module name).

    The file intentionally omits ``model.norm`` (the conditioning contract is the UNNORMALIZED
    hidden state after layer 50) and ``lm_head`` (never used); the loader handles both.
    """
    hints = {_rename_text_encoder_key(path): hint for path, hint in int8_precision_hints(header_layers or {}).items()}
    return _split_quant_markers({_rename_text_encoder_key(k): t for k, t in state_dict.items()}, hints)
