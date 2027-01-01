"""Tiny SAM 3 folders in the layout of `facebook/sam3`: a `Sam3VideoModel` config, the detector's tensors under
`detector_model.`, and a few tracker tensors that the loader leaves out. The shapes come from a meta build of the tiny
config, so the files hold exactly the tensors `Sam3Model` has."""

import json
from pathlib import Path

import accelerate
import torch
from safetensors.torch import save_file
from transformers import Sam3Config, Sam3Model, Sam3VideoConfig

_HIDDEN = 16
_DETECTOR = {
    "vision_config": {
        "backbone_config": {
            "hidden_size": _HIDDEN,
            "intermediate_size": 32,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "image_size": 56,
            "patch_size": 14,
            "window_size": 2,
            "global_attn_indexes": [1],
            "pretrain_image_size": 56,
        },
        "fpn_hidden_size": _HIDDEN,
        "backbone_feature_sizes": [[16, 16], [8, 8], [4, 4]],
    },
    "text_config": {
        "hidden_size": _HIDDEN,
        "intermediate_size": 32,
        "projection_dim": 8,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        # The real tokenizer's vocabulary, so that the real processor's ids index the tiny embedding.
        "max_position_embeddings": 32,
        "vocab_size": 49408,
        "bos_token_id": 49406,
        "eos_token_id": 49407,
    },
    "geometry_encoder_config": {
        "hidden_size": _HIDDEN,
        "num_layers": 1,
        "num_attention_heads": 2,
        "intermediate_size": 32,
    },
    "detr_encoder_config": {
        "hidden_size": _HIDDEN,
        "num_layers": 1,
        "num_attention_heads": 2,
        "intermediate_size": 32,
    },
    "detr_decoder_config": {
        "hidden_size": _HIDDEN,
        "num_layers": 1,
        "num_queries": 4,
        "num_attention_heads": 2,
        "intermediate_size": 32,
    },
    "mask_decoder_config": {"hidden_size": _HIDDEN, "num_upsampling_stages": 3, "num_attention_heads": 2},
}


def tiny_sam3_config() -> Sam3Config:
    return Sam3Config(**_DETECTOR)


def write_sam3_folder(
    folder: Path,
    *,
    video: bool = True,
    drop_tensor: str | None = None,
    reshape_tensor: str | None = None,
    weights: bool = True,
    shards: bool = False,
    processor_config: bool = True,
    tokenizer: bool = True,
    tokenizer_config: bool = True,
    weight_name: str = "model.safetensors",
    dtype: torch.dtype = torch.float32,
) -> Path:
    """Write a tiny SAM 3 folder. `video` is `facebook/sam3`'s layout (`Sam3VideoModel`, prefixed tensors); otherwise
    a standalone `Sam3Model`. `drop_tensor` leaves one detector tensor out, `reshape_tensor` doubles one's first
    dimension. `shards` splits the weights over two files with an index; otherwise they are in `weight_name`, the
    detector's in `dtype`."""
    folder.mkdir(parents=True, exist_ok=True)
    config = (
        Sam3VideoConfig(detector_config=_DETECTOR, architectures=["Sam3VideoModel"])
        if video
        else Sam3Config(**_DETECTOR, architectures=["Sam3Model"])
    )
    (folder / "config.json").write_text(json.dumps(config.to_dict()), encoding="utf-8")
    if processor_config:
        (folder / "processor_config.json").write_text("{}", encoding="utf-8")
    if tokenizer:
        (folder / "tokenizer.json").write_text("{}", encoding="utf-8")
    if tokenizer_config:
        (folder / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    if not weights:
        return folder

    with accelerate.init_empty_weights():
        shapes = {key: tuple(t.shape) for key, t in Sam3Model(config).state_dict().items()}
    if drop_tensor is not None:
        del shapes[drop_tensor]
    if reshape_tensor is not None:
        shapes[reshape_tensor] = (shapes[reshape_tensor][0] * 2, *shapes[reshape_tensor][1:])
    prefix = "detector_model." if video else ""
    tensors = {f"{prefix}{key}": torch.zeros(shape, dtype=dtype) for key, shape in shapes.items()}
    if video:
        tensors["tracker_model.memory_attention.weight"] = torch.zeros(2, 2)
        tensors["tracker_neck.conv.weight"] = torch.zeros(2, 2)

    if not shards:
        save_file(tensors, folder / weight_name)
        return folder
    names = sorted(tensors)
    halves = {"model-00001-of-00002.safetensors": names[::2], "model-00002-of-00002.safetensors": names[1::2]}
    weight_map = {}
    for file, keys in halves.items():
        save_file({key: tensors[key] for key in keys}, folder / file)
        weight_map.update(dict.fromkeys(keys, file))
    (folder / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}), encoding="utf-8")
    return folder
