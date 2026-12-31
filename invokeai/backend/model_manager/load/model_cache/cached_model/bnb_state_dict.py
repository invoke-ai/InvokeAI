"""Bitsandbytes serialized state that is not a registered device tensor."""

import torch

NF4_SERIALIZED_STATE_SUFFIX = ".quant_state.bitsandbytes__nf4"
# Per serialized NF4 path, bnb allocates a packed metadata marker tensor (77 B plain, 167 B with
# double quantization), clones the nested quant map (1024 B, shape-independent) when
# compress_statistics is on, and allocates Python objects (dicts, strings, tensor wrappers):
# measured 2.9 KiB plain and 5.4-5.8 KiB nested per path on CPU and CUDA (torch 2.13.0,
# bitsandbytes 0.50.2; six fresh-process runs of the bound-test fixture peaked at 2996 B plain
# and 5530 B nested, spread <= 115 B). Worst measured per-path total is 5.9 KiB (CUDA
# 4096x4096 nested). The bound is 8 KiB rather than the tightest 6 KiB because the
# Python-object component is the variable part and CI shards run different torch/bitsandbytes
# builds, leaving too little headroom at 6 KiB. Over-reserving 2 KiB per path only makes host
# admission marginally conservative; under-reserving risks a host OOM during partial unload.
NF4_SERIALIZER_SCRATCH_BYTES = 8 * 1024


def bnb_state_dict_metadata(
    model: torch.nn.Module, state_dict: dict[str, torch.Tensor]
) -> tuple[dict[str, torch.nn.Parameter], dict[str, int], int, set[str]]:
    """Identify NF4 owners, unique live offsets, shadow restore offsets, and serialized-only markers.

    One module registered at two paths has one live offset, but state_dict/load_state_dict visit both
    paths and can allocate a replacement offset at each. Separate modules sharing a weight each
    reconstruct an offset in their own slot.
    """
    nf4_parameters: dict[str, torch.nn.Parameter] = {}
    live_offsets: dict[str, int] = {}
    restore_offset_bytes = 0
    offset_slots: set[tuple[int, str]] = set()
    markers: set[str] = set()
    for prefix, module in model.named_modules(remove_duplicate=False):
        path = f"{prefix}." if prefix else ""
        for name, param in module._parameters.items():
            if param is None:
                continue
            key = path + name
            marker = key + NF4_SERIALIZED_STATE_SUFFIX
            if marker in state_dict:
                markers.add(marker)
                quant_state = getattr(param, "quant_state", None)
                if quant_state is not None:
                    nf4_parameters[key] = param
                    offset = getattr(quant_state, "offset", None)
                    if isinstance(offset, torch.Tensor):
                        restore_offset_bytes += offset.nbytes
                        slot = (id(module), name)
                        if slot not in offset_slots:
                            live_offsets[key] = offset.nbytes
                            offset_slots.add(slot)
            # LLM.int8's format byte is regenerated on CPU during serialization, unlike its row scales.
            if (
                name == "weight"
                and isinstance(getattr(param, "SCB", None), torch.Tensor)
                and path + "SCB" in state_dict
                and path + "weight_format" in state_dict
                and "weight_format" not in module._parameters
                and "weight_format" not in module._buffers
            ):
                markers.add(path + "weight_format")
    return nf4_parameters, live_offsets, restore_offset_bytes, markers
