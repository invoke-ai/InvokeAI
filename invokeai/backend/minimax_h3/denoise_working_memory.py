"""Peak transformer activation memory of the MiniMax H3 DiT, shared by the video and the image denoise node.

Both checkpoints run the same 50-block packed-sequence transformer, so one estimate prices both: the packed row count
is the only thing that differs.
"""


def estimate_dit_working_memory(sequence_length: int, num_loras: int = 0) -> int:
    """Estimate peak transformer activation memory (bytes) so the model cache reserves enough headroom.

    The 61.7 GiB bf16 transformer is partially loaded on most cards; without this hint the cache
    reserves only the small default working memory, packs the device with weights, and the first
    forward OOMs (a 124-frame 768x1344 t2v is a ~38k-row packed sequence).

    Attention runs through SDPA without materializing scores, so activations scale ~linearly with
    the packed row count. The dominant per-row bf16 terms concurrently alive inside one block are
    QKV/attention-out at the 7168-wide attention inner dim and the SwiGLU intermediates at
    ffn_dim 14336 (~0.16 MiB/row measured together with the residual stream and the fp32 output
    heads); 0.25 MiB/row leaves ~1.5x margin. The sequence carries no padding, so there is no
    (seq x seq) attention mask to budget for. The fixed base covers streamed block weights
    arriving on device under partial load (per-op transients up to ~0.5 GiB), the prompt embeds,
    rotary tables, per-step preview unpatchify, and allocator slack.

    Args:
        sequence_length: Rows of the packed sequence (text, references, generated rows).
        num_loras: LoRAs applied to the transformer.
    """
    MB = 1024**2
    GB = 1024**3
    estimated = sequence_length * int(0.25 * MB)
    estimated += 2 * GB
    if num_loras > 0:
        # Room for the on-device patch tensors of sidecar-patched layers (quantized bases) and for a
        # second copy of a layer's output — up to ~2.1 GiB bf16 for the fused-SwiGLU ff.net.0.proj
        # over a ~38k-row sequence. That copy is an upper bound: plain LoRAs add their residual
        # straight onto the output.
        estimated += int(2.5 * GB)
    return estimated
