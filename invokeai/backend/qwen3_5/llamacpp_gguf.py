"""Convert a llama.cpp Qwen3.5 GGUF to the names and values `Qwen35Encoder` holds.

llama.cpp's converter (`conversion/qwen.py`, architecture `qwen35`) does more than rename:

- Every norm but the Gated DeltaNet's own is stored as `1 + weight`, since ggml's RMS norm has no built-in one.
- `A_log` is stored as the `-exp(A_log)` the model computes from it.
- The value heads of a linear-attention layer are stored tiled, `[G0_v0, G1_v0, ..., G0_v1, G1_v1, ...]`, where
  transformers groups them by key head, `[G0_v0, G0_v1, ..., G1_v0, ...]`.

The first two are undone in float32 and rounded once. The reorder is undone by gathering rows, which keeps GGML
weights packed -- except in the output projection, whose value heads run along the columns. There GGML blocks span more
than one head (a K-quant super-block is 256 wide, a head 128), so `restore_output_head_order` reorders the
projection's input instead.
"""

import torch
from torch import nn
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

from invokeai.backend.quantization.gguf.ggml_tensor import GGMLTensor
from invokeai.backend.quantization.gguf.row_ops import split_rows, take_rows
from invokeai.backend.qwen3_5.qwen3_5_encoder import Qwen35Encoder

_EMBEDDING_KEY = "token_embd.weight"
_FINAL_NORM_KEY = "output_norm.weight"
_BLOCK_NAMES = {
    "attn_norm.weight": "input_layernorm.weight",
    "post_attention_norm.weight": "post_attention_layernorm.weight",
    "ffn_gate.weight": "mlp.gate_proj.weight",
    "ffn_up.weight": "mlp.up_proj.weight",
    "ffn_down.weight": "mlp.down_proj.weight",
    "attn_q.weight": "self_attn.q_proj.weight",
    "attn_k.weight": "self_attn.k_proj.weight",
    "attn_v.weight": "self_attn.v_proj.weight",
    "attn_output.weight": "self_attn.o_proj.weight",
    "attn_q_norm.weight": "self_attn.q_norm.weight",
    "attn_k_norm.weight": "self_attn.k_norm.weight",
    "attn_qkv.weight": "linear_attn.in_proj_qkv.weight",
    "attn_gate.weight": "linear_attn.in_proj_z.weight",
    "ssm_a": "linear_attn.A_log",
    "ssm_dt.bias": "linear_attn.dt_bias",
    "ssm_conv1d.weight": "linear_attn.conv1d.weight",
    "ssm_alpha.weight": "linear_attn.in_proj_a.weight",
    "ssm_beta.weight": "linear_attn.in_proj_b.weight",
    "ssm_norm.weight": "linear_attn.norm.weight",
    "ssm_out.weight": "linear_attn.out_proj.1.weight",
}
_ONE_PLUS_NORMS = (
    ".input_layernorm.weight",
    ".post_attention_layernorm.weight",
    ".self_attn.q_norm.weight",
    ".self_attn.k_norm.weight",
)


class _TiledValueHeads(nn.Module):
    """Reorders the last axis from value heads grouped by key head to llama.cpp's tiled order."""

    def __init__(self, num_key_heads: int, values_per_key: int):
        super().__init__()
        self.num_key_heads = num_key_heads
        self.values_per_key = values_per_key

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.unflatten(-1, (self.num_key_heads, self.values_per_key, -1)).transpose(-3, -2).flatten(-3)


def restore_output_head_order(model: Qwen35Encoder) -> None:
    """Make each linear-attention layer hand its output projection the value heads in the order the GGUF stores them.

    Exact for every quantization type, and the projection's weight stays packed. It moves to `out_proj.1`.
    """
    config = model.config
    heads = _TiledValueHeads(config.linear_num_key_heads, config.linear_num_value_heads // config.linear_num_key_heads)
    for layer in model.layers:
        if hasattr(layer, "linear_attn"):
            layer.linear_attn.out_proj = nn.Sequential(heads, layer.linear_attn.out_proj)


def is_encoder_gguf_key(key: str, num_layers: int, *, final_norm: bool) -> bool:
    """Whether the encoder reads this tensor: not an LM head, nor a multi-token-prediction block past the last layer."""
    if key.startswith("blk."):
        index = key.split(".", 2)[1]
        return index.isdigit() and int(index) < num_layers
    return key == _EMBEDDING_KEY or (final_norm and key == _FINAL_NORM_KEY)


def convert_llamacpp_qwen3_5(sd: dict[str, torch.Tensor], config: Qwen3_5TextConfig) -> dict[str, torch.Tensor]:
    """Rename a llama.cpp Qwen3.5 state dict for an encoder prepared by `restore_output_head_order`, and undo what the
    converter did to its values. Names it does not know pass through unchanged. Empties `sd`."""
    converted: dict[str, torch.Tensor] = {}
    while sd:
        key, value = sd.popitem()
        for name, tensor in _split_merged(key, value, config):
            if name == _EMBEDDING_KEY:
                converted["embed_tokens.weight"] = tensor
            elif name == _FINAL_NORM_KEY:
                converted["norm.weight"] = _minus_one(tensor)
            else:
                target = _block_target(name)
                converted[target or name] = _restore(target, tensor, config) if target else tensor
    return converted


def _split_merged(key: str, value: torch.Tensor, config: Qwen3_5TextConfig) -> tuple[tuple[str, torch.Tensor], ...]:
    """Take apart the two projection pairs newer converters store as one tensor, one after the other."""
    block, _, name = key.rpartition(".attn_qkv_gate.")
    if block:
        qkv, gate = split_rows(value, _key_rows(config) + _value_rows(config))
        return (f"{block}.attn_qkv.{name}", qkv), (f"{block}.attn_gate.{name}", gate)
    block, _, name = key.rpartition(".ssm_beta_alpha.")
    if block:
        beta, alpha = split_rows(value, config.linear_num_value_heads)
        return (f"{block}.ssm_beta.{name}", beta), (f"{block}.ssm_alpha.{name}", alpha)
    return ((key, value),)


def _block_target(key: str) -> str | None:
    parts = key.split(".", 2)
    if len(parts) != 3 or parts[0] != "blk" or parts[2] not in _BLOCK_NAMES:
        return None
    return f"layers.{parts[1]}.{_BLOCK_NAMES[parts[2]]}"


def _key_rows(config: Qwen3_5TextConfig) -> int:
    """The rows of a qkv projection that hold queries and keys."""
    return 2 * config.linear_num_key_heads * config.linear_key_head_dim


def _value_rows(config: Qwen3_5TextConfig) -> int:
    return config.linear_num_value_heads * config.linear_value_head_dim


def _restore(target: str, value: torch.Tensor, config: Qwen3_5TextConfig) -> torch.Tensor:
    if target.endswith(_ONE_PLUS_NORMS):
        return _minus_one(value)
    if target.endswith(".linear_attn.A_log"):
        dtype, value = _in_float32(value)
        return (-value).log()[_grouped_rows(config, 1)].to(dtype)
    if target.endswith((".in_proj_a.weight", ".in_proj_b.weight", ".dt_bias")):
        return take_rows(value, _grouped_rows(config, 1))
    if target.endswith(".in_proj_z.weight"):
        return take_rows(value, _grouped_rows(config, config.linear_value_head_dim))
    if target.endswith((".in_proj_qkv.weight", ".conv1d.weight")):
        keys = _key_rows(config)
        index = torch.cat([torch.arange(keys), keys + _grouped_rows(config, config.linear_value_head_dim)])
        if target.endswith(".conv1d.weight"):
            # One filter per channel, stored without the channel axis `nn.Conv1d` has.
            dtype, value = _in_float32(value)
            return value.reshape(index.numel(), 1, -1)[index].to(dtype)
        return take_rows(value, index)
    return value


def _grouped_rows(config: Qwen3_5TextConfig, rows_per_head: int) -> torch.Tensor:
    """For each value-head row in transformers' order, the row that llama.cpp stores it in."""
    keys = config.linear_num_key_heads
    stored = torch.arange(config.linear_num_value_heads * rows_per_head)
    return stored.reshape(-1, keys, rows_per_head).transpose(0, 1).reshape(-1)


def _in_float32(value: torch.Tensor) -> tuple[torch.dtype, torch.Tensor]:
    """The dtype `value` is to be used in, and its values at the precision the file stores them."""
    if not isinstance(value, GGMLTensor):
        return value.dtype, value.float()
    exact = GGMLTensor(value.quantized_data, value._ggml_quantization_type, value.tensor_shape, torch.float32)
    return value.compute_dtype, exact.get_dequantized_tensor()


def _minus_one(value: torch.Tensor) -> torch.Tensor:
    dtype, value = _in_float32(value)
    return (value - 1).to(dtype)
