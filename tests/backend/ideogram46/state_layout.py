"""A diffusers `Ideogram46Transformer2DModel` written out in Ideogram's original checkpoint layout."""

import torch


def original_layout(model: torch.nn.Module, *, prefix: str = "") -> dict[str, torch.Tensor]:
    """The model's state dict with q, k, v fused into `attention.qkv` and `to_out.0` named `o`, as the releases store it,
    plus the `comfy_attention.config` blob the Comfy files carry beside each block's attention."""
    sd = {k: v.clone() for k, v in model.state_dict().items()}
    out: dict[str, torch.Tensor] = {}
    for key, value in sd.items():
        if key.endswith(".attention.to_q.weight"):
            base = key.removesuffix("to_q.weight")
            out[f"{prefix}{base}qkv.weight"] = torch.cat(
                [sd[f"{base}to_q.weight"], sd[f"{base}to_k.weight"], sd[f"{base}to_v.weight"]]
            )
            out[f"{prefix}{base}comfy_attention.config"] = torch.zeros(37, dtype=torch.uint8)
        elif key.endswith((".attention.to_k.weight", ".attention.to_v.weight")):
            continue
        else:
            out[prefix + key.replace(".attention.to_out.0.", ".attention.o.")] = value
    return out
