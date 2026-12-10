"""Peak transformer activation memory of the MiniMax H3 DiT, shared by the video and the image denoise node.

Both checkpoints run the same 50-block packed-sequence transformer, so one estimate prices both: the packed row count
is the only thing that differs.
"""


def estimate_dit_working_memory(sequence_length: int, has_padding_rows: bool = False, num_loras: int = 0) -> int:
    """Estimate peak transformer activation memory (bytes) so the model cache reserves enough headroom.

    The 61.7 GiB bf16 transformer is partially loaded on most cards; without this hint the cache
    reserves only the small default working memory, packs the device with weights, and the first
    forward OOMs (a 124-frame 768x1344 t2v is a ~38k-row packed sequence).

    Attention runs through SDPA without materializing scores, so activations scale ~linearly with
    the packed row count. The dominant per-row bf16 terms concurrently alive inside one block are
    QKV/attention-out at the 7168-wide attention inner dim and the SwiGLU intermediates at
    ffn_dim 14336 (~0.16 MiB/row measured together with the residual stream and the fp32 output
    heads); 0.25 MiB/row leaves ~1.5x margin. Padding rows additionally materialize a boolean
    (seq x seq) attention mask - and SDPA's convert_boolean_attn_mask then allocates an
    additive copy at query dtype (2 bytes) plus a possible alignment-pad transient of the same
    size, so budget 5 bytes per mask entry, not 1. (No current code path emits padding rows;
    this arms the estimate for ref2va-style layouts.) The fixed base covers streamed block
    weights arriving on device under partial load (per-op transients up to ~0.5 GiB), the
    prompt embeds, rotary tables, per-step preview unpatchify, and allocator slack.

    Args:
        sequence_length: Rows of the packed sequence (text, references, generated rows, padding).
        has_padding_rows: Whether any row is padding (a negative modality tag).
        num_loras: LoRAs applied to the transformer.
    """
    MB = 1024**2
    GB = 1024**3
    estimated = sequence_length * int(0.25 * MB)
    if has_padding_rows:
        estimated += 5 * sequence_length**2
    estimated += 2 * GB
    if num_loras > 0:
        # Sidecar-patched layers (quantized bases) transiently hold a second copy of their
        # output for the low-rank residual — up to ~2.1 GiB bf16 for the fused-SwiGLU
        # ff.net.0.proj over a ~38k-row sequence — plus the on-device patch tensors.
        estimated += int(2.5 * GB)
    return estimated
