"""Reference-image ("edit") conditioning for the MOSS-Image transformer.

MOSS-Image edit LoRAs trained with ai-toolkit (e.g. thedeoxen's depth and pose adapters) condition on clean
reference latents. This is the layout ai-toolkit trains and ComfyUI core samples
(``comfy/ldm/moss_image/model.py``, methods ``index_timestep_zero`` and ``index_timestep_zero_isolated``;
ostris ``ComfyUI-MOSS-Image-Ostris-Edit``):

- each reference is a model-space latent (``sampling.to_model_space`` of a FLUX.2 VAE encode) embedded by the
  ``video_embedder`` like the target, and placed after ``[image | text]``;
- reference ``i`` gets rotary coordinates ``(r=i+1, f=0, h, w)`` with ``h``/``w`` centred. The image and text
  move down by the text length on ``f`` (image at ``f=0``, text at ``f=-L..-1``): relative positions between
  image and text are unchanged, and the references sit where their keys were trained;
- reference tokens are modulated as at t=0 (they are clean), image and text with the real timestep, and the
  final layer reads only the image tokens.

Two attention patterns, as ai-toolkit's ``kv_cache`` option selects; nothing in a LoRA file records which:

- joint (``kv_cache`` off): the references ride along in the sequence and attend to everything;
- isolated (``kv_cache`` on, the default and what thedeoxen's LoRAs were trained with): reference queries
  attend only to reference keys. Their hidden states then depend on neither the text nor the timestep, so
  :func:`precompute_reference_kv` runs them alone through the blocks once, and every step appends each block's
  cached post-RoPE keys/values to the live ones. That is exactly the isolated joint pass, at the cost of one
  pass over the references per guidance branch: a branch that skips blocks skips them for its references too,
  so their keys in later blocks differ, and it needs its own cache (ai-toolkit's sampler, ostris's node).

The vendored ``MOSSImageTransformer.forward`` has no seam for a second modulation or extra keys, so
:func:`forward_with_references` restates it from the model's own modules. Every projection is still called as a
module, so LoRA patches (direct or sidecar) and layer-wise casting apply unchanged.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from invokeai.backend.moss_image.pipeline_moss_image import (
    MOSSImageTransformer,
    _Block,
    _rotate,
    _situ,
    _supports_float64,
    _validate_skip_layers,
)


@dataclass(frozen=True)
class MossImageReferenceKV:
    """Per-block post-RoPE reference keys and values, each ``(1, heads, reference_len, head_dim)``; ``None`` for a
    block the cache was computed without."""

    keys: tuple[torch.Tensor | None, ...]
    values: tuple[torch.Tensor | None, ...]


def reference_token_count(reference_latents: list[torch.Tensor]) -> int:
    return sum(latent.shape[-2] * latent.shape[-1] for latent in reference_latents)


def _time_modulation(transformer: MOSSImageTransformer, timestep: torch.Tensor, batch: int, device: torch.device):
    """The vendored forward's block and head modulation, ``(B, 6, dim)`` and ``(B, 2, dim)``."""
    times = torch.as_tensor(timestep, device=device, dtype=torch.float32).reshape(-1).expand(batch)
    half = transformer.config.freq_dim // 2
    sinusoid_device = times.device if _supports_float64(times.device) else torch.device("cpu")
    freq = 10000 ** (-torch.arange(half, device=sinusoid_device, dtype=torch.float64) / half)
    phase = times.to(sinusoid_device).double()[:, None] * freq
    embedding = torch.cat((phase.cos(), phase.sin()), -1).float().to(times.device)
    time = transformer.time_embedding(embedding.to(transformer.time_embedding[0].weight.dtype)).float()
    mod = transformer.shared_block_modulation(time.to(transformer.shared_block_modulation.weight.dtype))
    head = transformer.video_head_modulation(time.to(transformer.video_head_modulation.weight.dtype))
    return mod.view(batch, 6, -1), head.view(batch, 2, -1)


def _bands(transformer: MOSSImageTransformer, device: torch.device) -> torch.Tensor:
    rope = transformer.rope
    # As the vendored `_RoPE.forward`: frequencies installed past the load hooks are rebuilt in float32.
    if rope.bands.dtype != torch.float32:
        rope.bands = rope._default_bands(device)
    return rope.bands


def _reference_coordinates(reference_shapes: list[tuple[int, int]], device: torch.device) -> torch.Tensor:
    coordinates = [torch.empty(0, 4, device=device)]
    for index, (height, width) in enumerate(reference_shapes):
        h, w = torch.meshgrid(
            torch.arange(height, device=device, dtype=torch.float32),
            torch.arange(width, device=device, dtype=torch.float32),
            indexing="ij",
        )
        r = torch.full_like(h, index + 1)
        coordinates.append(
            torch.stack((r, torch.zeros_like(h), h - (height - 1) / 2, w - (width - 1) / 2), -1).flatten(0, 1)
        )
    return torch.cat(coordinates, 0)


def reference_rope(
    transformer: MOSSImageTransformer,
    height: int,
    width: int,
    text_length: int,
    reference_shapes: list[tuple[int, int]],
    device: torch.device,
) -> torch.Tensor:
    """Rotary table for ``[image | text | references]`` with the image and text shifted by ``-text_length`` on f.

    ``height == width == text_length == 0`` gives the references' table alone (the K/V precompute).
    """
    h, w = torch.meshgrid(torch.arange(height, device=device), torch.arange(width, device=device), indexing="ij")
    image = torch.stack((torch.zeros_like(h), torch.zeros_like(h), h, w), -1).flatten(0, 1).float()
    image[:, 2] -= (height - 1) / 2
    image[:, 3] -= (width - 1) / 2
    text = torch.zeros(text_length, 4, device=device, dtype=torch.float32)
    text[:, 1] = torch.arange(text_length, device=device) - text_length
    coordinates = torch.cat((image, text, _reference_coordinates(reference_shapes, device)), 0)
    phase = coordinates.unsqueeze(-1) * _bands(transformer, device)
    return torch.cat((phase.sin(), phase.cos()), -2).flatten(-2).unsqueeze(0)


def _modulate(x: torch.Tensor, norm: torch.nn.Module, mod: torch.Tensor, index: int, split: tuple | None):
    """``norm(x) * (1 + scale) + shift``; tokens from ``split[0]`` on use the reference modulation ``split[1]``."""
    if split is None:
        return norm(x) * (1 + mod[:, index + 1, None]) + mod[:, index, None]
    start, ref_mod = split
    return torch.cat(
        (
            norm(x[:, :start]) * (1 + mod[:, index + 1, None]) + mod[:, index, None],
            norm(x[:, start:]) * (1 + ref_mod[:, index + 1, None]) + ref_mod[:, index, None],
        ),
        1,
    )


def _gate(y: torch.Tensor, mod: torch.Tensor, index: int, split: tuple | None) -> torch.Tensor:
    if split is None:
        return y * mod[:, index, None]
    start, ref_mod = split
    return torch.cat((y[:, :start] * mod[:, index, None], y[:, start:] * ref_mod[:, index, None]), 1)


def _block_forward(
    layer: _Block,
    x: torch.Tensor,
    rope: torch.Tensor,
    mod: torch.Tensor,
    *,
    split: tuple | None = None,
    reference_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    capture: bool = False,
):
    """``_Block.forward`` with optional reference modulation (joint), appended reference K/V (isolated), or the
    block's own post-RoPE K/V returned (``capture``)."""
    y = _modulate(x, layer.norm1, mod, 0, split)
    dtype = layer.proj["q"].weight.dtype
    y = y.to(dtype)
    q = layer.q_norm(layer.proj["q"](y).unflatten(-1, (layer.heads, -1)))
    k = layer.k_norm(layer.proj["k"](y).unflatten(-1, (layer.heads, -1)))
    v = layer.proj["v"](y).unflatten(-1, (layer.heads, -1)).transpose(1, 2)
    q = _rotate(q, rope).transpose(1, 2).to(v.dtype)
    k = _rotate(k, rope).transpose(1, 2).to(v.dtype)
    captured = (k, v) if capture else None
    if reference_kv is not None:
        k = torch.cat((k, reference_kv[0].to(v.dtype)), 2)
        v = torch.cat((v, reference_kv[1].to(v.dtype)), 2)
    attention = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(2)
    x = x + _gate(layer.proj["o"](attention), mod, 2, split)
    y = _modulate(x, layer.norm2, mod, 3, split)
    hidden, gate = layer.proj["ffn_up_gate"](y.to(dtype)).chunk(2, -1)
    x = x + _gate(layer.proj["ffn_down"](_situ(hidden, gate)), mod, 5, split)
    return x, captured


def _embed_references(transformer: MOSSImageTransformer, reference_latents: list[torch.Tensor]) -> torch.Tensor:
    embedder = transformer.video_embedder
    tokens = [latent[:1].flatten(2).transpose(1, 2).to(embedder.weight.dtype) for latent in reference_latents]
    return embedder(torch.cat(tokens, 1).contiguous())


def _validate_references(transformer: MOSSImageTransformer, reference_latents: list[torch.Tensor]) -> None:
    if not reference_latents:
        raise ValueError("At least one reference latent is required.")
    for latent in reference_latents:
        if latent.ndim != 4 or latent.shape[0] != 1 or latent.shape[1] != transformer.config.latent_channels:
            raise ValueError(
                f"MOSS-Image reference latents must be [1, {transformer.config.latent_channels}, H, W] in model "
                f"space, got {tuple(latent.shape)}."
            )


@torch.no_grad()
def precompute_reference_kv(
    transformer: MOSSImageTransformer, reference_latents: list[torch.Tensor], skip_layers=None
) -> MossImageReferenceKV:
    """Every block's post-RoPE K/V for the references alone at t=0 (ai-toolkit ``kv_cache``), skipping the blocks
    the guidance branch it serves skips.

    Run it with the edit LoRA applied: it changes the reference K/V.
    """
    skip_layers = _validate_skip_layers(skip_layers, len(transformer.layers))
    _validate_references(transformer, reference_latents)
    device = reference_latents[0].device
    x = _embed_references(transformer, reference_latents)
    mod, _ = _time_modulation(transformer, torch.zeros(1, device=device), 1, device)
    shapes = [(latent.shape[-2], latent.shape[-1]) for latent in reference_latents]
    rope = reference_rope(transformer, 0, 0, 0, shapes, device).to(x.dtype)
    keys: list[torch.Tensor | None] = []
    values: list[torch.Tensor | None] = []
    for layer_index, layer in enumerate(transformer.layers):
        if layer_index in skip_layers:
            keys.append(None)
            values.append(None)
            continue
        x, (k, v) = _block_forward(layer, x, rope, mod, capture=True)
        keys.append(k)
        values.append(v)
    return MossImageReferenceKV(tuple(keys), tuple(values))


def forward_with_references(
    transformer: MOSSImageTransformer,
    hidden_states: torch.Tensor,
    timestep: torch.Tensor,
    encoder_hidden_states: torch.Tensor,
    *,
    reference_latents: list[torch.Tensor] | None = None,
    reference_kv: MossImageReferenceKV | None = None,
    skip_layers=None,
) -> torch.Tensor:
    """The velocity for the image tokens with references in the sequence (joint) or as cached K/V (isolated).

    Exactly one of ``reference_latents`` and ``reference_kv`` is given. The arguments are the vendored forward's,
    without a text padding mask (the denoise loop passes unpadded embeddings).
    """
    if (reference_latents is None) == (reference_kv is None):
        raise ValueError("Pass either reference_latents or reference_kv.")
    skip_layers = _validate_skip_layers(skip_layers, len(transformer.layers))
    if hidden_states.ndim != 4 or hidden_states.shape[1] != transformer.config.latent_channels:
        raise ValueError("hidden_states must be [B, latent_channels, H, W].")
    batch, _, height, width = hidden_states.shape
    if encoder_hidden_states.ndim != 3 or encoder_hidden_states.shape[0] != batch:
        raise ValueError("encoder_hidden_states must be [B, S, text_dim].")
    device = hidden_states.device
    text_length = encoder_hidden_states.shape[1]
    if reference_kv is not None and len(reference_kv.keys) != len(transformer.layers):
        raise ValueError("The reference K/V cache does not cover every block.")

    shapes: list[tuple[int, int]] = []
    if reference_latents is not None:
        _validate_references(transformer, reference_latents)
        shapes = [(latent.shape[-2], latent.shape[-1]) for latent in reference_latents]
    mod, head = _time_modulation(transformer, timestep, batch, device)
    ref_mod = None
    if reference_latents is not None:
        ref_mod, _ = _time_modulation(transformer, torch.zeros(1, device=device), 1, device)
        references = _embed_references(transformer, reference_latents)

    image_end = height * width
    outputs = []
    for index in range(batch):
        context = encoder_hidden_states[index : index + 1]
        video = hidden_states[index : index + 1].flatten(2).transpose(1, 2)
        video = transformer.video_embedder(video.to(transformer.video_embedder.weight.dtype).contiguous())
        rope = reference_rope(transformer, height, width, text_length, shapes, device).to(video.dtype)
        text = transformer.text_embedder(context, rope[:, image_end : image_end + text_length])
        parts = [video, text] + ([references] if reference_latents is not None else [])
        x = torch.cat(parts, 1)
        split = None if ref_mod is None else (image_end + text_length, ref_mod)
        sample_mod = mod[index : index + 1]
        for layer_index, layer in enumerate(transformer.layers):
            if layer_index in skip_layers:
                continue
            layer_kv = None
            if reference_kv is not None:
                key, value = reference_kv.keys[layer_index], reference_kv.values[layer_index]
                if key is None or value is None:
                    raise ValueError(f"The reference K/V cache skipped block {layer_index}, which this pass runs.")
                layer_kv = (key, value)
            x, _ = _block_forward(layer, x, rope, sample_mod, split=split, reference_kv=layer_kv)
        x = transformer.final_norm_video(x[:, :image_end].to(transformer.final_norm_video.weight.dtype))
        x = x * (1 + head[index : index + 1, 1, None]) + head[index : index + 1, 0, None]
        x = transformer.final_linear_video(x.to(transformer.final_linear_video.weight.dtype))
        outputs.append(x.transpose(1, 2).reshape(1, -1, height, width))
    return torch.cat(outputs)


def reference_kv_cache_bytes(transformer_config, reference_tokens: int, element_size: int, blocks: int) -> int:
    """Memory retained reference K/V hold: one key and one value per cached block, over every cache."""
    return blocks * 2 * transformer_config.dim * reference_tokens * element_size
