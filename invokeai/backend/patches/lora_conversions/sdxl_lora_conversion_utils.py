import bisect
import functools
from typing import Dict, List, Tuple

import torch

from invokeai.backend.patches.layers.base_layer_patch import BaseLayerPatch
from invokeai.backend.patches.layers.lora_layer import LoRALayer
from invokeai.backend.patches.layers.merged_layer_patch import MergedLayerPatch
from invokeai.backend.patches.layers.utils import any_lora_layer_from_state_dict
from invokeai.backend.patches.model_patch_raw import ModelPatchRaw
from invokeai.backend.util import InvokeAILogger

# The two UNet key naming conventions that an SDXL LoRA may use. Used to group the keys of a state_dict that mixes both.
_STABILITY = "stability"
_DIFFUSERS = "diffusers"


def lora_model_from_sdxl_state_dict(state_dict: Dict[str, torch.Tensor], name: str) -> ModelPatchRaw:
    """Build a ModelPatchRaw from an SDXL LoRA state_dict in Stability AI format, diffusers format, or a mix of both.

    Unlike a plain key rename, which would let one half overwrite the other, this function accepts state_dicts that
    patch the same UNet layer under both naming conventions. Such files exist in the wild: they are produced by merge
    tools that concatenate the key sets of two LoRAs instead of normalizing the names and summing the weights. Both
    halves hold real - and different - weights, so neither can be dropped. We apply both, which is the merge that the
    file was trying to express. Loaders that key their patches by layer name instead silently apply whichever half
    they see last.

    The FLUX.3, MOSS, Krea-2, Ideogram 4 and MiniMax-H3 converters refuse a layer that a file names twice. There, a
    doubled name within one naming convention means a broken file. Here, the two names come from two conventions that
    merge tools concatenate, so summing applies the merge that the file encodes.

    Copies that hold the same weights, even if one stores its 1x1 factors as 2-D matrices and the other as 4-D
    tensors, collapse to a single copy (the one with the fewest 4-D tensors, else the first).

    Plain LoRA halves become one LoRALayer with the ranks concatenated, which keeps the low-rank sidecar path. Any
    other pairing (DoRA, LoKr, LoHa, Tucker, a half whose up and down ranks differ, ...) becomes a MergedLayerPatch
    that sums the residuals.

    Args:
        state_dict (Dict[str, torch.Tensor]): The SDXL LoRA state_dict.
        name (str): The LoRA's name, for messages.

    Raises:
        ValueError: If state_dict contains an unrecognized key prefix, or if two plain LoRA patches for the same layer
            have incompatible shapes.

    Returns:
        ModelPatchRaw: The patch model, with diffusers-format layer keys.
    """
    stability_unet_keys = _sorted_stability_unet_keys()

    # module key -> source format -> the module's sub-state_dict. The inner dict holds two entries only for modules
    # that this state_dict patches twice.
    grouped_state_dict: dict[str, dict[str, dict[str, torch.Tensor]]] = {}
    for full_key, value in state_dict.items():
        new_key, source_format = _convert_sdxl_key(full_key, stability_unet_keys)
        module_key, param_name = new_key.split(".", 1)
        grouped_state_dict.setdefault(module_key, {}).setdefault(source_format, {})[param_name] = value

    layers: dict[str, BaseLayerPatch] = {}
    summed_module_keys: list[str] = []
    duplicated_module_count = 0
    for module_key, sub_state_dicts_by_format in grouped_state_dict.items():
        sub_state_dicts = list(sub_state_dicts_by_format.values())
        if len(sub_state_dicts) == 1:
            layers[module_key] = any_lora_layer_from_state_dict(sub_state_dicts[0])
            continue

        if _all_values_are_equal(sub_state_dicts):
            # The same patch is simply stored under both naming conventions - the key set was copied rather than
            # renamed. Summing would double the layer's strength, so keep a single copy. Copies may differ in how
            # they store 1x1 tensors (2-D vs 4-D): keep the one with the fewest 4-D tensors (the first on a tie),
            # which decides the layout of keys such as a DoRA scale. The collapsed copy gets the same normalization
            # as a concatenated one (flat factors, dense bias), because the Linear sidecar's `F.linear` fast path
            # takes neither 4-D factors nor a sparse bias. A mixed pair of input-axis DoRA copies on a 1x1 Conv still
            # fails: the kept 2-D scale cannot broadcast against the conv weight.
            kept = dict(min(sub_state_dicts, key=lambda sd: sum(t.ndim == 4 for t in sd.values())))
            for factor in ("lora_up.weight", "lora_down.weight"):
                if factor in kept:
                    kept[factor] = _flatten_1x1(kept[factor])
            layer = any_lora_layer_from_state_dict(kept)
            if isinstance(layer, LoRALayer) and layer.bias is not None:
                layer.bias = _dense_bias(layer.bias)
            layers[module_key] = layer
            duplicated_module_count += 1
            continue

        sub_layers = [any_lora_layer_from_state_dict(sd) for sd in sub_state_dicts]
        if all(_is_plain_lora(layer) for layer in sub_layers):
            layers[module_key] = _concatenate_plain_loras(name, module_key, sub_layers)  # type: ignore[arg-type]
        else:
            # `None` ranges: every sub-layer patches the full module weight, so their residuals are summed rather
            # than written to disjoint slices.
            layers[module_key] = MergedLayerPatch(sub_layers, [None] * len(sub_layers))
        summed_module_keys.append(module_key)

    logger = InvokeAILogger.get_logger(__name__)
    if duplicated_module_count:
        logger.info(
            "The SDXL LoRA '%s' stores %d layer(s) under both the Stability AI and diffusers key naming conventions "
            "with identical weights. The redundant copies are ignored.",
            name,
            duplicated_module_count,
        )
    if summed_module_keys:
        logger.warning(
            "The SDXL LoRA '%s' patches %d layer(s) twice with different weights: once under Stability AI key names "
            "and once under diffusers key names (e.g. '%s'). This usually means the file was merged by a tool that "
            "did not normalize its key names. Both copies are applied (summed), so the LoRA may act stronger than "
            "expected and differ from loaders that apply only one copy. A lower weight may help.",
            name,
            len(summed_module_keys),
            summed_module_keys[0],
        )

    return ModelPatchRaw(layers=layers)


def _sorted_stability_unet_keys() -> List[str]:
    """Get a sorted list of Stability AI UNet keys so that we can efficiently search for keys with matching prefixes.

    For example, we want to efficiently find `input_blocks_4_1` in the list when searching for
    `input_blocks_4_1_proj_in`.
    """
    stability_unet_keys = list(SDXL_UNET_STABILITY_TO_DIFFUSERS_MAP)
    stability_unet_keys.sort()
    return stability_unet_keys


def _convert_sdxl_key(full_key: str, stability_unet_keys: List[str]) -> Tuple[str, str]:
    """Convert a single SDXL LoRA key to diffusers format.

    Returns:
        Tuple[str, str]: The converted key, and the naming convention that the input key was already in.
    """
    if full_key.startswith("lora_unet_"):
        search_key = full_key.replace("lora_unet_", "")
        # Use bisect to find the key in stability_unet_keys that *may* match the search_key's prefix.
        position = bisect.bisect_right(stability_unet_keys, search_key)
        map_key = stability_unet_keys[position - 1]
        # Now, check if the map_key *actually* matches the search_key.
        if search_key.startswith(map_key):
            return full_key.replace(map_key, SDXL_UNET_STABILITY_TO_DIFFUSERS_MAP[map_key]), _STABILITY
        return full_key, _DIFFUSERS
    if full_key.startswith("lora_te1_") or full_key.startswith("lora_te2_"):
        # The CLIP text encoders have the same keys in both Stability AI and diffusers formats.
        return full_key, _DIFFUSERS
    raise ValueError(f"Unrecognized SDXL LoRA key prefix: '{full_key}'.")


def _float8_as_float32(tensor: torch.Tensor) -> torch.Tensor:
    """Float8 supports neither comparison with another dtype, promotion nor CPU arithmetic, so work on a float32 copy.
    The loader casts the patch to the cache dtype later anyway."""
    return tensor.to(torch.float32) if tensor.dtype.is_floating_point and tensor.element_size() == 1 else tensor


def _flatten_1x1(tensor: torch.Tensor) -> torch.Tensor:
    """Reshape a 4-D tensor with trailing 1x1 dims, `(out, in, 1, 1)`, to the 2-D matrix `(out, in)`. Any other tensor
    is returned unchanged."""
    return (
        tensor.reshape(tensor.shape[0], tensor.shape[1]) if tensor.ndim == 4 and tensor.shape[2:] == (1, 1) else tensor
    )


def _dense_bias(bias: torch.Tensor) -> torch.Tensor:
    """A bias as a dense tensor. Upcast before densifying: a float8 sparse tensor cannot be densified."""
    bias = _float8_as_float32(bias)
    return bias.to_dense() if bias.is_sparse else bias


def _all_values_are_equal(sub_state_dicts: List[Dict[str, torch.Tensor]]) -> bool:
    """Check whether every sub-state_dict holds the same tensors, ignoring whether a tensor with trailing 1x1 dims is
    stored as a 2-D matrix or as a 4-D `(out, in, 1, 1)` tensor."""

    def normalized(tensor: torch.Tensor) -> torch.Tensor:
        return _flatten_1x1(_float8_as_float32(tensor))

    first, *rest = sub_state_dicts
    return all(
        sd.keys() == first.keys() and all(torch.equal(normalized(sd[name]), normalized(first[name])) for name in first)
        for sd in rest
    )


def _is_plain_lora(layer: BaseLayerPatch) -> bool:
    """Whether a layer is a LoRA/LoCon that rank concatenation can combine: exactly `LoRALayer` (its subclasses carry
    their own semantics), no Tucker core, and one rank shared by up and down."""
    return type(layer) is LoRALayer and layer.mid is None and layer.up.shape[1] == layer.down.shape[0]


def _concatenate_plain_loras(name: str, module_key: str, layers: List[LoRALayer]) -> LoRALayer:
    """Sum plain LoRA layers exactly, as one LoRALayer of the concatenated ranks.

    sum_i s_i * up_i @ down_i == s_ref * cat([(s_i / s_ref) * up_i], dim=1) @ cat([down_i], dim=0). The combined layer
    carries `s_ref` as its scale (alpha = s_ref * total rank) and only the ratios s_i / s_ref are folded into the
    factors, so halves that share a scale keep their stored values bit for bit. `s_ref` is the scale with the largest
    magnitude, which keeps every ratio within +-1 so no factor overflows. A half with a much smaller scale may go
    subnormal in half precision; that costs it relative precision, but its absolute error stays far below the step of
    an fp16 or bf16 weight. A single LoRALayer, rather than a MergedLayerPatch, also keeps the sidecar path on its
    low-rank forward, which is much cheaper than the dense residual a MergedLayerPatch builds on every forward.

    Raises:
        ValueError: If the layers do not target the same weight shape.
    """
    ups = [layer.up for layer in layers]
    downs = [layer.down for layer in layers]
    # Larger kernels stay 4-D, so the shape check below refuses a pairing with a 2-D or 1x1 half.
    ups = [_flatten_1x1(t) for t in ups]
    downs = [_flatten_1x1(t) for t in downs]

    targets = [
        (up.shape[0], down.shape[1], tuple(up.shape[2:]), tuple(down.shape[2:]))
        for up, down in zip(ups, downs, strict=True)
    ]
    if len(set(targets)) > 1:
        shapes = " vs ".join(
            "×".join(str(n) for n in (out_dim, in_dim, *down_kernel)) for out_dim, in_dim, _, down_kernel in targets
        )
        raise ValueError(
            f"The SDXL LoRA '{name}' patches '{module_key}' under both Stability AI and diffusers key names, but "
            f"the two copies have different shapes ({shapes}). The file was probably merged from LoRAs for "
            "different model families."
        )

    ups = [_float8_as_float32(t) for t in ups]
    downs = [_float8_as_float32(t) for t in downs]
    biases = [None if layer.bias is None else _dense_bias(layer.bias) for layer in layers]
    dtype = functools.reduce(
        torch.promote_types, (t.dtype for t in [*ups, *downs, *(b for b in biases if b is not None)])
    )

    scales = [layer.scale() for layer in layers]
    s_ref = max(scales, key=abs)
    ratios = [1.0 if s_ref == 0 else scale / s_ref for scale in scales]

    up = torch.cat(
        [t.to(dtype) if ratio == 1.0 else t.to(dtype) * ratio for t, ratio in zip(ups, ratios, strict=True)], dim=1
    )
    down = torch.cat([t.to(dtype) for t in downs], dim=0)

    # `get_parameters` multiplies the bias by the combined scale s_ref, so each bias folds in its ratio only.
    bias = None
    for layer_bias, ratio in zip(biases, ratios, strict=True):
        if layer_bias is not None:
            layer_bias = layer_bias.to(dtype) if ratio == 1.0 else layer_bias.to(dtype) * ratio
            bias = layer_bias if bias is None else bias + layer_bias

    return LoRALayer(up=up, mid=None, down=down, alpha=s_ref * down.shape[0], bias=bias)


# code from
# https://github.com/bmaltais/kohya_ss/blob/2accb1305979ba62f5077a23aabac23b4c37e935/networks/lora_diffusers.py#L15C1-L97C32
def _make_sdxl_unet_conversion_map() -> List[Tuple[str, str]]:
    """Create a dict mapping state_dict keys from Stability AI SDXL format to diffusers SDXL format."""
    unet_conversion_map_layer: list[tuple[str, str]] = []

    for i in range(3):  # num_blocks is 3 in sdxl
        # loop over downblocks/upblocks
        for j in range(2):
            # loop over resnets/attentions for downblocks
            hf_down_res_prefix = f"down_blocks.{i}.resnets.{j}."
            sd_down_res_prefix = f"input_blocks.{3 * i + j + 1}.0."
            unet_conversion_map_layer.append((sd_down_res_prefix, hf_down_res_prefix))

            if i < 3:
                # no attention layers in down_blocks.3
                hf_down_atn_prefix = f"down_blocks.{i}.attentions.{j}."
                sd_down_atn_prefix = f"input_blocks.{3 * i + j + 1}.1."
                unet_conversion_map_layer.append((sd_down_atn_prefix, hf_down_atn_prefix))

        for j in range(3):
            # loop over resnets/attentions for upblocks
            hf_up_res_prefix = f"up_blocks.{i}.resnets.{j}."
            sd_up_res_prefix = f"output_blocks.{3 * i + j}.0."
            unet_conversion_map_layer.append((sd_up_res_prefix, hf_up_res_prefix))

            # if i > 0: commentout for sdxl
            # no attention layers in up_blocks.0
            hf_up_atn_prefix = f"up_blocks.{i}.attentions.{j}."
            sd_up_atn_prefix = f"output_blocks.{3 * i + j}.1."
            unet_conversion_map_layer.append((sd_up_atn_prefix, hf_up_atn_prefix))

        if i < 3:
            # no downsample in down_blocks.3
            hf_downsample_prefix = f"down_blocks.{i}.downsamplers.0.conv."
            sd_downsample_prefix = f"input_blocks.{3 * (i + 1)}.0.op."
            unet_conversion_map_layer.append((sd_downsample_prefix, hf_downsample_prefix))

            # no upsample in up_blocks.3
            hf_upsample_prefix = f"up_blocks.{i}.upsamplers.0."
            sd_upsample_prefix = f"output_blocks.{3 * i + 2}.{2}."  # change for sdxl
            unet_conversion_map_layer.append((sd_upsample_prefix, hf_upsample_prefix))

    hf_mid_atn_prefix = "mid_block.attentions.0."
    sd_mid_atn_prefix = "middle_block.1."
    unet_conversion_map_layer.append((sd_mid_atn_prefix, hf_mid_atn_prefix))

    for j in range(2):
        hf_mid_res_prefix = f"mid_block.resnets.{j}."
        sd_mid_res_prefix = f"middle_block.{2 * j}."
        unet_conversion_map_layer.append((sd_mid_res_prefix, hf_mid_res_prefix))

    unet_conversion_map_resnet = [
        # (stable-diffusion, HF Diffusers)
        ("in_layers.0.", "norm1."),
        ("in_layers.2.", "conv1."),
        ("out_layers.0.", "norm2."),
        ("out_layers.3.", "conv2."),
        ("emb_layers.1.", "time_emb_proj."),
        ("skip_connection.", "conv_shortcut."),
    ]

    unet_conversion_map: list[tuple[str, str]] = []
    for sd, hf in unet_conversion_map_layer:
        if "resnets" in hf:
            for sd_res, hf_res in unet_conversion_map_resnet:
                unet_conversion_map.append((sd + sd_res, hf + hf_res))
        else:
            unet_conversion_map.append((sd, hf))

    for j in range(2):
        hf_time_embed_prefix = f"time_embedding.linear_{j + 1}."
        sd_time_embed_prefix = f"time_embed.{j * 2}."
        unet_conversion_map.append((sd_time_embed_prefix, hf_time_embed_prefix))

    for j in range(2):
        hf_label_embed_prefix = f"add_embedding.linear_{j + 1}."
        sd_label_embed_prefix = f"label_emb.0.{j * 2}."
        unet_conversion_map.append((sd_label_embed_prefix, hf_label_embed_prefix))

    unet_conversion_map.append(("input_blocks.0.0.", "conv_in."))
    unet_conversion_map.append(("out.0.", "conv_norm_out."))
    unet_conversion_map.append(("out.2.", "conv_out."))

    return unet_conversion_map


SDXL_UNET_STABILITY_TO_DIFFUSERS_MAP = {
    sd.rstrip(".").replace(".", "_"): hf.rstrip(".").replace(".", "_") for sd, hf in _make_sdxl_unet_conversion_map()
}
