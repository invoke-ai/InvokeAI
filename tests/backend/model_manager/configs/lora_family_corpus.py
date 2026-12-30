"""Every LoRA layout the identification tests know, with the one outcome identification must give it.

`test_lora_family_corpus.py` runs each case through every LoRA config class. Keys map to a shape, or to a fixture's
captured `(shape, dtype)`. The fixtures in `lora_state_dicts/` are read from published files; the built layouts are
variations a family's probe has to tell apart from another family's.
"""

import importlib
import pkgutil
from dataclasses import dataclass, field
from typing import Any

import accelerate
import torch
from diffusers import SD3Transformer2DModel

import tests.backend.patches.lora_conversions.lora_state_dicts as fixtures
from invokeai.backend.model_manager.taxonomy import (
    BaseModelType,
    Flux2VariantType,
    ModelFormat,
    ModelType,
    SD3VariantType,
)
from tests.backend.model_manager.load.state_dicts import flux3_klein_keys

Keys = dict[str, Any]


@dataclass(frozen=True)
class Claimed:
    """Exactly one class accepts, with these config fields."""

    fields: dict[str, Any]


@dataclass(frozen=True)
class Refused:
    """Exactly one class, the family's own, refuses with an error naming every reason."""

    base: BaseModelType
    reasons: tuple[str, ...]


# No class accepts and none refuses: the file installs as an unknown model.
UNCLAIMED = None


@dataclass(frozen=True)
class Case:
    id: str
    keys: Keys
    expected: Claimed | Refused | None
    metadata: dict[str, str] = field(default_factory=dict)
    folder: bool = False
    # What the file is called where it is installed from; a few families read the name where the weights are silent.
    file_name: str = "lora.safetensors"


def lora(base: BaseModelType, **fields: Any) -> Claimed:
    return Claimed({"type": ModelType.LoRA, "format": ModelFormat.LyCORIS, "base": base, **fields})


def folder_lora(base: BaseModelType, **fields: Any) -> Claimed:
    return Claimed({"type": ModelType.LoRA, "format": ModelFormat.Diffusers, "base": base, **fields})


def refused(base: BaseModelType, *reasons: str) -> Refused:
    return Refused(base, reasons)


B = BaseModelType
MEDIUM, LARGE = SD3VariantType.Medium, SD3VariantType.Large
KLEIN_4B, KLEIN_9B = Flux2VariantType.Klein4B, Flux2VariantType.Klein9B

# --- Published files -------------------------------------------------------------------------------------------------

# A fixture is the family its longest matching name prefix says, except where `_FIXTURE_EXCEPTIONS` says otherwise.
_FIXTURE_FAMILIES = {
    "anima_lora_": lora(B.Anima),
    "ernie_image_": lora(B.ErnieImage),
    "flux_": lora(B.Flux),
    "flux1_": lora(B.Flux),
    "flux2_": lora(B.Flux2),
    "flux3_": lora(B.Flux3),
    "ideogram4_": lora(B.Ideogram4),
    "krea2_": lora(B.Krea2),
    "krea2_control_": Claimed({"type": ModelType.ControlLoRa, "format": ModelFormat.LyCORIS, "base": B.Krea2}),
    "minimax_h3_image_lora_": lora(B.MiniMaxH3Image),
    "moss_image_": lora(B.MossImage),
    "qwen_image_": lora(B.QwenImage),
    "qwen_image_2_1_": lora(B.QwenImage21),
    "sd3_": lora(B.StableDiffusion3, variant=MEDIUM),
    "sdxl_": lora(B.StableDiffusionXL),
    "wan_": lora(B.Wan),
    "z_image_": lora(B.ZImage),
}
_FIXTURE_EXCEPTIONS: dict[str, Claimed | Refused | None] = {
    "anima_ip_adapter": UNCLAIMED,
    "flux_control_lora": Claimed({"type": ModelType.ControlLoRa, "format": ModelFormat.LyCORIS, "base": B.Flux}),
    # Klein 4B is as wide as FLUX.1 (3072); this file came with FLUX.2 LoKR support (#8909) and reads as FLUX.2.
    "flux_lokr_bfl": lora(B.Flux2),
    # `txt_in` takes Klein 4B's 7680-wide text embedding (#10030).
    "flux2_lora_kohya_non_block": lora(B.Flux2, variant=KLEIN_4B),
    "flux3_lora_distilled_extract": refused(
        B.Flux3, "a distillation extract's norm-scale deltas", "'delta.", "install FLUX.3 Klein itself"
    ),
    "moss_image_lora_control": refused(B.MossImage, "are not LoRA parameters InvokeAI applies"),
    "moss_image_lora_norm_diff": refused(
        B.MossImage, "are not LoRA parameters InvokeAI applies", "patch a norm weight"
    ),
    # Edit LoRAs condition on reference images, which a plain LoRA would ignore.
    "moss_image_lora_edit": UNCLAIMED,
    # Flat SD 1.x/2.x names match SDXL's templates; only the transformer-block index tells them apart.
    "sd15_lycoris_flat_lokr": UNCLAIMED,
    "sd21_lycoris_flat_lokr": UNCLAIMED,
}


def _fixture(name: str) -> Any:
    return importlib.import_module(f"{fixtures.__name__}.{name}")


def _fixture_outcome(name: str) -> Claimed | Refused | None:
    if name in _FIXTURE_EXCEPTIONS:
        return _FIXTURE_EXCEPTIONS[name]
    prefixes = [prefix for prefix in _FIXTURE_FAMILIES if name.startswith(prefix)]
    if not prefixes:
        raise ValueError(f"give the lora_state_dicts fixture {name} an expected outcome")
    return _FIXTURE_FAMILIES[max(prefixes, key=len)]


def _fixture_cases() -> list[Case]:
    modules = {i.name: _fixture(i.name) for i in pkgutil.iter_modules(fixtures.__path__)}
    return [
        Case(
            name,
            module.state_dict_keys,
            _fixture_outcome(name),
            getattr(module, "metadata", {}),
            file_name=getattr(module, "file_name", "lora.safetensors"),
        )
        for name, module in sorted((n.removesuffix("_format"), m) for n, m in modules.items())
        if hasattr(module, "state_dict_keys")
    ]


def _keys(name: str) -> Keys:
    return _fixture(name).state_dict_keys


# --- Layout builders -------------------------------------------------------------------------------------------------


def _pair(layer: str, rows: int, cols: int, *, peft: bool = True, rank: int = 4) -> Keys:
    down, up = ("lora_A", "lora_B") if peft else ("lora_down", "lora_up")
    return {f"{layer}.{down}.weight": [rank, cols], f"{layer}.{up}.weight": [rows, rank]}


def _kohya(layer: str, in_dim: int, out_dim: int, rank: int = 16) -> Keys:
    return {f"lora_unet_{layer}.alpha": [], **_pair(f"lora_unet_{layer}", out_dim, in_dim, peft=False, rank=rank)}


def _kohya_z_image() -> Keys:
    """One Z-Image block's attention, in kohya's names."""
    return _pair("lora_unet__layers_0_attention_to_q", 3840, 3840, peft=False, rank=16)


def _z_image_original_names(prefix: str) -> Keys:
    """A block's attention and the embedders under Z-Image's original (ComfyUI) names, in dotted spelling."""
    return (
        _pair(f"{prefix}layers.0.attention.qkv", 11520, 3840, rank=16)
        | _pair(f"{prefix}layers.0.attention.out", 3840, 3840, rank=16)
        | _pair(f"{prefix}x_embedder", 3840, 64, rank=16)
        | _pair(f"{prefix}final_layer.linear", 64, 3840, rank=16)
        | _pair(f"{prefix}final_layer.adaLN_modulation.1", 3840, 256, rank=16)
    )


def _layers(keys: Keys, *layer_names: str) -> Keys:
    """The kohya layers named, alone: a LoRA that trains just those."""
    return {k: v for k, v in keys.items() if k.split(".")[0] in {f"lora_unet_{name}" for name in layer_names}}


def _reprefixed(keys: Keys, prefix: str) -> Keys:
    return {prefix + key.removeprefix("diffusion_model."): value for key, value in keys.items()}


def _shape(value: Any) -> list[int]:
    return list(value[0]) if isinstance(value, tuple) else list(value)


def _wan_native(blocks: int = 2, lightning: bool = False) -> Keys:
    """lightx2v's Lightning releases add `.alpha` and the FFN to the native attention layers."""
    keys: Keys = {}
    for block in range(blocks):
        for sub in ("self_attn", "cross_attn"):
            for proj in "qkvo":
                keys |= _pair(f"diffusion_model.blocks.{block}.{sub}.{proj}", 5120, 5120, peft=False, rank=64)
                if lightning:
                    keys[f"diffusion_model.blocks.{block}.{sub}.{proj}.alpha"] = []
        if lightning:
            for ffn in (0, 2):
                keys |= _pair(f"diffusion_model.blocks.{block}.ffn.{ffn}", 5120, 5120, peft=False, rank=64)
                keys[f"diffusion_model.blocks.{block}.ffn.{ffn}.alpha"] = []
    return keys


def _wan_kohya() -> Keys:
    keys: Keys = {}
    for block in range(2):
        for sub in ("self_attn", "cross_attn"):
            for proj in "qkvo":
                keys |= _pair(f"lora_unet_blocks_{block}_{sub}_{proj}", 5120, 5120, peft=False, rank=64)
    return keys


def _wan_diffusers(prefix: str, blocks: str, ffn: bool) -> Keys:
    keys: Keys = {}
    for block in range(2):
        for attn in ("attn1", "attn2"):
            for proj in ("to_q", "to_k", "to_v"):
                keys |= _pair(f"{prefix}{blocks}.{block}.{attn}.{proj}", 5120, 5120, rank=64)
        if ffn:
            keys |= _pair(f"{prefix}{blocks}.{block}.ffn.net.0.proj", 13824, 5120, rank=64)
    return keys


def _anima_peft() -> Keys:
    keys: Keys = {}
    for block in range(2):
        for sub in ("self_attn", "cross_attn"):
            for proj in ("q_proj", "k_proj", "v_proj", "output_proj"):
                keys |= _pair(f"transformer.blocks.{block}.{sub}.{proj}", 4096, 4096, rank=64)
        keys |= _pair(f"transformer.blocks.{block}.mlp.layer1", 4096, 4096, rank=64)
        keys |= _pair(f"transformer.blocks.{block}.adaln_modulation.linear", 4096, 4096, rank=64)
    return keys


def _anima_kohya(wide: bool) -> Keys:
    keys: Keys = {}
    for block in range(2):
        if wide:
            for sub in ("self_attn", "cross_attn"):
                for proj in ("q_proj", "k_proj", "v_proj", "output_proj"):
                    keys |= _pair(f"lora_unet_blocks_{block}_{sub}_{proj}", 4096, 4096, peft=False, rank=64)
            keys |= _pair(f"lora_unet_blocks_{block}_mlp_layer1", 4096, 4096, peft=False, rank=64)
        else:
            keys |= _pair(f"lora_unet_blocks_{block}_cross_attn_q_proj", 2048, 2048, peft=False, rank=16)
            keys |= _pair(f"lora_unet_blocks_{block}_mlp_layer1", 8192, 2048, peft=False, rank=16)
    return keys


def _h3_turbo(prefix: str = "", alpha: bool = False) -> Keys:
    """larryvrh/MiniMax-H3-Turbo-Lora; ComfyUI's export adds a per-layer alpha."""
    keys: Keys = {}
    for block in range(2):
        base = f"{prefix}blocks.{block}"
        keys |= _pair(f"{base}.attn.qkv_proj", 3 * 5376, 5376, rank=64)
        keys |= _pair(f"{base}.attn.out_proj", 5376, 7168, rank=64)
        keys |= _pair(f"{base}.mlp.fc1", 2 * 14336, 5376, rank=64)
        keys |= _pair(f"{base}.mlp.fc2", 5376, 14336, rank=64)
        keys |= _pair(f"{base}.adaln_proj.linear", 96768, 2688, rank=16)
    keys |= _pair(f"{prefix}token_refiner.blocks.0.attn.qkv_proj", 3 * 5376, 5376, rank=64)
    keys |= _pair(f"{prefix}final_layer.adaln_proj.linear", 10752, 2688, rank=16)
    if alpha:
        keys |= {k.removesuffix("lora_A.weight") + "alpha": [] for k in keys if k.endswith(".lora_A.weight")}
    return keys


def _h3_kohya() -> Keys:
    keys: Keys = {}
    for block in range(2):
        for module, out_dim, in_dim in (
            ("attn_qkv_proj", 21504, 5376),
            ("attn_out_proj", 5376, 7168),
            ("mlp_fc1", 28672, 5376),
            ("mlp_fc2", 5376, 14336),
        ):
            keys |= _pair(f"lora_unet_blocks_{block}_{module}", out_dim, in_dim, peft=False, rank=16)
            keys[f"lora_unet_blocks_{block}_{module}.alpha"] = []
    return keys


def _without(keys: Keys, *removed: str) -> Keys:
    return {k: v for k, v in keys.items() if k not in removed}


_LTX2_PREFIXES = ["", "diffusion_model.", "transformer.", "base_model.model.", "base_model.model.transformer."]


def _ltx2(prefix: str = "diffusion_model.") -> Keys:
    """ltx-2.5-22b-distilled-lora-450; the audio tower and cross-modal attentions are LTX-2's alone."""
    keys: Keys = {}
    for block in range(2):
        base = f"{prefix}transformer_blocks.{block}"
        for proj in ("to_q", "to_k", "to_v"):
            keys |= _pair(f"{base}.attn1.{proj}", 4096, 4096, rank=450)
        for proj in ("to_q", "to_k", "to_v"):
            keys |= _pair(f"{base}.audio_attn1.{proj}", 2048, 2048, rank=450)
            keys |= _pair(f"{base}.audio_to_video_attn.{proj}", 4096, 4096, rank=450)
            keys |= _pair(f"{base}.video_to_audio_attn.{proj}", 2048, 2048, rank=450)
        keys |= _pair(f"{base}.audio_ff.net.2", 2048, 8192, rank=450)
    keys |= _pair(f"{prefix}av_ca_a2v_gate_adaln_single.linear", 4096, 4096, rank=450)
    keys |= _pair(f"{prefix}audio_adaln_single.linear", 18432, 2048, rank=450)
    keys |= _pair(f"{prefix}patchify_proj", 4096, 128, rank=128)
    return keys


def _ltx2_diffusers_heads(prefix: str) -> Keys:
    """The modulation heads under the names PEFT saves around diffusers' `LTX2VideoTransformer3DModel`."""
    return {
        **_pair(f"{prefix}time_embed.linear", 36864, 4096, rank=8),
        **_pair(f"{prefix}audio_time_embed.linear", 18432, 2048, rank=8),
        **_pair(f"{prefix}av_cross_attn_video_a2v_gate.linear", 4096, 4096, rank=8),
    }


def _ltx_video(prefix: str) -> Keys:
    """LTX-Video 13B names and shapes its attention as LTX-2's video stream does."""
    keys: Keys = {}
    for name in ("attn1.to_q", "attn1.to_out.0", "attn2.to_q", "attn2.to_k", "attn2.to_v"):
        keys |= _pair(f"{prefix}transformer_blocks.0.{name}", 4096, 4096, rank=8)
    return keys


def _kohya_flattened(keys: Keys) -> Keys:
    """Kohya's names for the same layers: `lora_unet__layers_0_feed_forward_w1.lora_down.weight`."""
    flattened = {}
    for key, value in keys.items():
        module, _, param = key.removeprefix("diffusion_model.").rpartition(".lora_")
        flattened[f"lora_unet__{module.replace('.', '_')}.lora_{param.replace('A', 'down').replace('B', 'up')}"] = value
    return flattened


def _ernie_lokr(keys: Keys) -> Keys:
    """ai-toolkit's LoKR spelling over the same modules: `lokr_w1` [8, 8] and a whole `lokr_w2`."""
    out: Keys = {}
    for key, shape in keys.items():
        if key.endswith(".lora_A.weight"):
            module = key.removesuffix(".lora_A.weight")
            rows = keys[f"{module}.lora_B.weight"][0]
            out |= {f"{module}.lokr_w1": [8, 8], f"{module}.lokr_w2": [rows // 8, shape[1] // 8], f"{module}.alpha": []}
    return out


def _qwen_mlp(prefix: str) -> Keys:
    """Qwen3's MLP, named like ERNIE-Image's."""
    keys: Keys = {}
    for proj, (rows, cols) in {"gate_proj": (9728, 2560), "up_proj": (9728, 2560), "down_proj": (2560, 9728)}.items():
        keys |= _pair(f"{prefix}layers.0.mlp.{proj}", rows, cols, rank=16)
    return keys


def _widened(keys: Keys, width: int) -> Keys:
    """The same layout at another transformer width: every 1536 becomes `width`."""
    return {key: [width if dim == 1536 else dim for dim in _shape(value)] for key, value in keys.items()}


def _clip_layers() -> Keys:
    """kohya CLIP-L and CLIP-G layers, which `lora_token_vector_length` adds up to SDXL's 2048. Its scan resets on a
    `lora_up`, so both `lora_down` widths come first."""
    return {
        "lora_te1_text_model_encoder_layers_0_self_attn_k_proj.lora_down.weight": [4, 768],
        "lora_te2_text_model_encoder_layers_0_self_attn_k_proj.lora_down.weight": [4, 1280],
        "lora_te1_text_model_encoder_layers_0_self_attn_k_proj.lora_up.weight": [768, 4],
        "lora_te2_text_model_encoder_layers_0_self_attn_k_proj.lora_up.weight": [1280, 4],
    }


def _cogview4(kohya: bool) -> Keys:
    keys: Keys = {}
    for proj in ("to_q", "to_k", "to_v", "to_out.0"):
        layer = (
            f"lora_unet_transformer_blocks_0_attn1_{proj.replace('.', '_')}"
            if kohya
            else f"transformer.transformer_blocks.0.attn1.{proj}"
        )
        keys |= _pair(layer, 4096, 4096, peft=not kohya, rank=16)
    return keys


def _flux2_klein_diffusers() -> Keys:
    """Klein 4B in diffusers' names: the fused single-block projection and a 7680-wide text embedder."""
    return {
        **_pair("transformer.single_transformer_blocks.0.attn.to_qkv_mlp_proj", 27648, 3072, rank=16),
        **_pair("transformer.single_transformer_blocks.0.attn.to_out", 3072, 12288, rank=16),
        **_pair("transformer.transformer_blocks.0.ff.linear_in", 18432, 3072, rank=16),
        **_pair("transformer.context_embedder", 3072, 7680, rank=16),
    }


def _flux2_klein_native() -> Keys:
    """Klein 4B in BFL's names, single blocks only, as FLUX.3's ai-toolkit LoRAs are."""
    return {
        **_pair("diffusion_model.single_blocks.0.linear1", 27648, 3072, rank=16),
        **_pair("diffusion_model.single_blocks.0.linear2", 3072, 12288, rank=16),
        **_pair("diffusion_model.txt_in", 3072, 7680, rank=16),
    }


def _auraflow() -> Keys:
    """AuraFlow's single blocks share FLUX.3's diffusers attention names and width."""
    keys: Keys = {}
    for proj in ("to_q", "to_k", "to_v", "to_out.0"):
        keys |= _pair(f"transformer.single_transformer_blocks.0.attn.{proj}", 3072, 3072, rank=16)
    return keys


def _sd3_onetrainer_legacy() -> Keys:
    """OneTrainer's LEGACY_LORA names for SD 3's top-level layers and double blocks, which FLUX's share: each Linear's
    module path with the periods turned into underscores under `lora_transformer_`."""
    with accelerate.init_empty_weights():
        model = SD3Transformer2DModel(
            sample_size=8,
            patch_size=2,
            in_channels=4,
            num_layers=2,
            attention_head_dim=8,
            num_attention_heads=2,
            joint_attention_dim=16,
            caption_projection_dim=16,
            pooled_projection_dim=16,
            out_channels=4,
            pos_embed_max_size=8,
            dual_attention_layers=(0,),
        )
    keys: Keys = {}
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear):
            key = "lora_transformer_" + name.replace(".", "_")
            keys |= {
                f"{key}.lora_down.weight": [4, module.in_features],
                f"{key}.lora_up.weight": [module.out_features, 4],
            }
    return keys


def _sd_kohya(context_width: int) -> Keys:
    """A kohya SD 1 / SD 2 LoRA: a text-encoder layer and a UNet cross-attention layer, both reading the text
    embedding, 768 wide for SD 1's CLIP-L and 1024 for SD 2's OpenCLIP-H."""
    return _pair("lora_te_text_model_encoder_layers_0_self_attn_k_proj", context_width, context_width, peft=False) | (
        _pair("lora_unet_down_blocks_0_attentions_0_transformer_blocks_0_attn2_to_k", 320, context_width, peft=False)
    )


def _krea2_diffusers() -> Keys:
    """Krea-2 in diffusers' names: 6144-wide block attention (keys and values 1536 out) and the 2560-wide text-fusion
    stage, as `krea2_turbo_mxfp8_keys` has them."""
    keys: Keys = {}
    for block in range(2):
        for proj, rows in (("to_q", 6144), ("to_k", 1536), ("to_v", 1536), ("to_out.0", 6144)):
            keys |= _pair(f"transformer.transformer_blocks.{block}.attn.{proj}", rows, 6144, rank=16)
    for proj in ("to_q", "to_k", "to_v"):
        keys |= _pair(f"transformer.text_fusion.layerwise_blocks.0.attn.{proj}", 2560, 2560, rank=16)
    return keys


def _krea2_control() -> Keys:
    """The published Krea-2 depth Control LoRA (`test_krea2_control_lora_config`): native `.A`/`.B` halves on every
    block Linear and a `first` projection widened to 128 inputs."""
    widths = {
        "attn.wq": (6144, 6144),
        "attn.wk": (6144, 1536),
        "attn.wv": (6144, 1536),
        "attn.wo": (6144, 6144),
        "attn.gate": (6144, 6144),
        "mlp.gate": (6144, 16384),
        "mlp.up": (6144, 16384),
        "mlp.down": (16384, 6144),
    }
    keys: Keys = {"first.weight": [6144, 128], "first.bias": [6144]}
    for block in range(2):
        for module, (width_in, width_out) in widths.items():
            keys |= {f"blocks.{block}.{module}.A": [1, width_in], f"blocks.{block}.{module}.B": [width_out, 1]}
    return keys


def _qwen_image21(prefix: str, mlp: tuple[str, ...]) -> Keys:
    """Qwen-Image-2.1's blocks (`test_qwen_image_2_1_lora_conversion_utils`): 4096-wide attention and a gated MLP of
    12288, which ComfyUI fuses into one `gate_up` of both halves."""
    shapes = {
        "img_mlp.gate_layer": (12288, 4096),
        "img_mlp.proj": (12288, 4096),
        "img_mlp.gate_up": (24576, 4096),
        "img_mlp.out": (4096, 12288),
    }
    keys: Keys = {}
    for block in range(2):
        for proj in ("to_q", "to_k", "to_v", "to_out.0"):
            keys |= _pair(f"{prefix}transformer_blocks.{block}.attn.{proj}", 4096, 4096, rank=16)
        for module in mlp:
            keys |= _pair(f"{prefix}transformer_blocks.{block}.{module}", *shapes[module], rank=16)
    return keys


# --- Built layouts ---------------------------------------------------------------------------------------------------

_IDEOGRAM4 = _keys("ideogram4_lora_aitoolkit_format")
_ERNIE = _keys("ernie_image_lora_aitoolkit_format")
_ERNIE_Q = "diffusion_model.layers.5.self_attention.to_q"
_ERNIE_K = "diffusion_model.layers.5.self_attention.to_k"
_KLEIN_4B_KOHYA = _keys("flux2_lora_kohya_non_block_format")
_FLUX1_KOHYA = _keys("flux_lora_kohya_format")
_ATTN_PROJ = "double_blocks_0_img_attn_proj"  # 3072 x 3072 in FLUX.1 and Klein 4B: says nothing on its own
_MLP_OUT = "double_blocks_0_img_mlp_2"  # 12288 in, as FLUX.1's MLP output takes; Klein 9B's is 4096 out
_FLUX1_IMG_IN_128 = _kohya("img_in", 128, 3072)
_SD3_DIFFUSERS = _keys("sd3_lora_diffusers_format")
_SD3_KOHYA = _keys("sd3_lora_kohya_format")
_SD3_BLOCK = "transformer.transformer_blocks"
_MOSS_AITOOLKIT = _keys("moss_image_lora_aitoolkit_format")

_ERNIE_LOKR_TUCKER = {
    f"{_ERNIE_Q}.lokr_w1": [8, 8],
    f"{_ERNIE_Q}.lokr_t2": [2, 3, 1, 1],
    f"{_ERNIE_Q}.lokr_w2_a": [2, 512],
    f"{_ERNIE_Q}.lokr_w2_b": [3, 512],
}
_ERNIE_LOHA_TUCKER = {
    f"{_ERNIE_Q}.hada_t1": [2, 3, 1, 1],
    f"{_ERNIE_Q}.hada_w1_a": [2, 4096],
    f"{_ERNIE_Q}.hada_w1_b": [3, 4096],
    f"{_ERNIE_Q}.hada_t2": [2, 3, 1, 1],
    f"{_ERNIE_Q}.hada_w2_a": [2, 4096],
    f"{_ERNIE_Q}.hada_w2_b": [3, 4096],
}
_ERNIE_PLAIN_LOHA = {
    f"{_ERNIE_Q}.hada_w1_a": [4096, 4],
    f"{_ERNIE_Q}.hada_w1_b": [4, 4096],
    f"{_ERNIE_Q}.hada_w2_a": [4096, 4],
    f"{_ERNIE_Q}.hada_w2_b": [4, 4096],
}
_ERNIE_KOHYA_PAIR = {f"{_ERNIE_Q}.lora_down.weight": [4, 4096], f"{_ERNIE_Q}.lora_up.weight": [4096, 4]}


def _built_cases() -> list[Case]:
    wan, anima, h3, ltx2 = lora(B.Wan), lora(B.Anima), lora(B.MiniMaxH3), lora(B.LTX2)
    h3_image = lora(B.MiniMaxH3Image)
    ideogram4, ernie, z_image, qwen = lora(B.Ideogram4), lora(B.ErnieImage), lora(B.ZImage), lora(B.QwenImage)
    flux, flux2, sd3 = lora(B.Flux), lora(B.Flux2), lora(B.StableDiffusion3)
    return [
        # Krea-2 and Qwen-Image-2.1 name `transformer_blocks.N.attn` as Qwen-Image does, whose fingerprint fires on
        # their files and then refuses them by width: they must come first.
        Case("krea2-diffusers-peft", _krea2_diffusers(), lora(B.Krea2)),
        Case("krea2-control", _krea2_control(), _FIXTURE_FAMILIES["krea2_control_"]),
        *(
            Case(f"qwen-image-2.1-{name}", _qwen_image21(prefix, mlp), lora(B.QwenImage21))
            for name, prefix, mlp in (
                ("diffusers-peft", "transformer.", ("img_mlp.gate_layer", "img_mlp.proj", "img_mlp.out")),
                ("peft-attention-only", "transformer.", ()),
                ("comfyui", "diffusion_model.", ("img_mlp.gate_up", "img_mlp.out")),
            )
        ),
        Case("sd1-kohya", _sd_kohya(768), lora(B.StableDiffusion1)),
        Case("sd2-kohya", _sd_kohya(1024), lora(B.StableDiffusion2)),
        # Cosmos-derived DiT blocks beside an SD 1 text encoder: not SD's UNet, and not Anima's own modules.
        *(
            Case(f"cosmos-blocks-with-sd1-text-encoder-{name}", block | _sd_kohya(768), UNCLAIMED)
            for name, block in (
                ("kohya", _pair("lora_unet_blocks_0_mlp_gate", 2048, 2048, peft=False)),
                ("peft", _pair("transformer.blocks.0.self_attn.norm_q", 128, 128)),
            )
        ),
        # Wan / Anima / MiniMax H3 share `blocks.N.`; only module names and widths separate them.
        Case("wan-native", _wan_native(), wan),
        Case("wan-native-lightning", _wan_native(blocks=3, lightning=True), wan),
        Case("wan-kohya", _wan_kohya(), wan),
        Case("wan-diffusers-peft", _wan_diffusers("transformer.", "blocks", ffn=True), wan),
        # A foreign transformer weight can accompany recognizable Wan layers without claiming another LoRA family.
        Case(
            "wan-native-with-foreign-transformer-block",
            _wan_native() | {"diffusion_model.transformer_blocks.0.attn1.to_q.weight": [5120, 5120]},
            UNCLAIMED,
        ),
        # LTX-2's `transformer_blocks.N.attn1` at Wan's width, without the audio tower: no family's layout.
        Case(
            "transformer-blocks-attention-at-wan-width",
            _wan_diffusers("diffusion_model.", "transformer_blocks", ffn=False),
            UNCLAIMED,
        ),
        Case("anima-peft-4096", _anima_peft(), anima),
        Case("anima-kohya-4096", _anima_kohya(wide=True), anima),
        Case("anima-kohya-2048", _anima_kohya(wide=False), anima),
        *(
            Case(
                f"h3-turbo-prefix={prefix or '<none>'}-{'alpha' if alpha else 'no-alpha'}", _h3_turbo(prefix, alpha), h3
            )
            for prefix in ("", "diffusion_model.")
            for alpha in (False, True)
        ),
        # H3-Image LoRAs share H3's layout; the header, the output head's shape or the name tell them apart.
        Case("h3-image-header", _h3_turbo(), h3_image, {"ss_base_model_version": "minimax_h3_image"}),
        Case("h3-image-architecture-header", _h3_turbo(), h3_image, {"modelspec.architecture": "MiniMax-H3_Image"}),
        # "image" at the start of a longer word is not the image model.
        Case("h3-imagery-header", _h3_turbo(), h3, {"ss_base_model_version": "minimax_h3_imagery"}),
        Case("h3-image-six-heads", _h3_turbo() | _pair("final_layer.video_out", 6 * 96, 5376, rank=16), h3_image),
        Case("h3-video-single-head", _h3_turbo() | _pair("final_layer.video_out", 96, 5376, rank=16), h3),
        # The audio modules exist only in the video transformer, whatever the file is called.
        Case(
            "h3-audio-keys-beat-the-name",
            _h3_turbo() | _pair("audio_patch_proj", 5376, 64, rank=16),
            h3,
            file_name="h3_image_lora.safetensors",
        ),
        Case("h3-image-name-only", _h3_turbo(), h3_image, file_name="my_H3-Image_style.safetensors"),
        Case(
            "h3-video-header-beats-the-name",
            _h3_turbo(),
            h3,
            {"ss_base_model_version": "minimax_h3"},
            file_name="h3_image_lora.safetensors",
        ),
        # "Image to video" is a mode of the video model.
        *(
            Case(f"h3-image-to-video-name={name}", _h3_turbo(), h3, file_name=f"{name}.safetensors")
            for name in (
                "minimax_h3_image_to_video_lora",
                "MiniMax-H3-Image-to-Video-Turbo",
                "h3 image 2 video",
                "minimax_h3_image2video",
                "h3_image_to_vid",
                "h3_image_to_videos_v2",
                "h3_image_to_video2",
                "h3_image_and_text_to_video",
                "h3_image_text_to_video",
                "h3-image-text2video",
            )
        ),
        Case("h3-image-to-video-header", _h3_turbo(), h3, {"ss_base_model_version": "minimax_h3_image_to_video"}),
        # A header naming the video model in this way also beats a file name that says image.
        Case(
            "h3-image-to-video-header-beats-the-name",
            _h3_turbo(),
            h3,
            {"ss_base_model_version": "minimax_h3_image_to_video"},
            file_name="h3_image_lora.safetensors",
        ),
        Case("h3-image-to-image-name", _h3_turbo(), h3_image, file_name="h3_image_to_image.safetensors"),
        Case("h3-image-text-to-image-name", _h3_turbo(), h3_image, file_name="h3_image_text_to_image.safetensors"),
        Case("h3-image-name-joined", _h3_turbo(), h3_image, file_name="MiniMaxH3Image_style.safetensors"),
        # The modules the file holds beat what its header says.
        Case(
            "h3-image-heads-beat-a-video-header",
            _h3_turbo() | _pair("final_layer.video_out", 6 * 96, 5376, rank=16),
            h3_image,
            {"ss_base_model_version": "minimax_h3"},
        ),
        Case(
            "h3-audio-keys-beat-an-image-header",
            _h3_turbo() | _pair("audio_patch_proj", 5376, 64, rank=16),
            h3,
            {"ss_base_model_version": "minimax_h3_image"},
        ),
        Case("h3-image-name-with-separator-variants", _h3_turbo(), h3_image, file_name="h3.image.v2.safetensors"),
        Case("h3-name-inside-a-longer-word", _h3_turbo(), h3, file_name="h3imagery.safetensors"),
        Case("h3-name-without-image", _h3_turbo(), h3, file_name="minimax_h3_turbo.safetensors"),
        Case("h3-kohya", _h3_kohya(), h3),
        Case("h3-kohya-alpha-on-some-layers", _without(_h3_kohya(), "lora_unet_blocks_0_attn_qkv_proj.alpha"), h3),
        Case(
            "h3-attention-and-modulation-only",
            {
                k: v
                for k, v in _h3_turbo().items()
                if k.startswith("blocks.") and ".mlp." not in k and "out_proj" not in k
            }
            | _pair("final_layer.adaln_proj.linear", 10752, 2688, rank=16),
            h3,
        ),
        Case(
            "h3-checkpoint",
            {"blocks.0.attn.qkv_proj.weight": [3 * 5376, 5376], "blocks.0.adaln_proj.linear.weight": [96768, 2688]},
            UNCLAIMED,
        ),
        # H3's fused qkv / SwiGLU tensors cannot take LoKR, LoHA or DoRA.
        Case(
            "h3-lokr",
            {"blocks.0.attn.qkv_proj.lokr_w1": [64, 64], "blocks.0.attn.qkv_proj.lokr_w2": [252, 84]},
            UNCLAIMED,
        ),
        Case("h3-dora", _h3_turbo() | {"blocks.0.attn.qkv_proj.dora_scale": [3 * 5376, 1]}, UNCLAIMED),
        Case("h3-peft-dora", _h3_turbo() | {"blocks.0.attn.out_proj.lora_magnitude_vector.weight": [5376]}, UNCLAIMED),
        # The converter strips one prefix; a nested one would apply nothing.
        Case("h3-nested-prefix", _h3_turbo("diffusion_model.transformer."), UNCLAIMED),
        Case("h3-diffusers-names", _pair("transformer_blocks.0.attn.to_q", 5376, 5376, rank=64), UNCLAIMED),
        Case("h3-kohya-half-pair", _without(_h3_kohya(), "lora_unet_blocks_0_attn_out_proj.lora_up.weight"), UNCLAIMED),
        Case("h3-peft-half-pair", _without(_h3_turbo(), "blocks.1.mlp.fc2.lora_B.weight"), UNCLAIMED),
        Case(
            "h3-layer-under-two-prefixes",
            _h3_turbo() | _pair("diffusion_model.blocks.0.attn.qkv_proj", 3 * 5376, 5376, rank=64),
            UNCLAIMED,
        ),
        Case(
            "h3-layer-dotted-and-kohya",
            _h3_kohya() | _pair("blocks.0.attn.qkv_proj", 21504, 5376, peft=False, rank=16),
            UNCLAIMED,
        ),
        Case(
            "h3-layer-peft-and-kohya-suffixes",
            _h3_turbo() | _pair("lora_unet_blocks_0_attn_qkv_proj", 3 * 5376, 5376, peft=False, rank=64),
            UNCLAIMED,
        ),
        # LTX-2: the audio and cross-modal towers set it apart from Wan, Qwen-Image and LTX-Video.
        *(Case(f"ltx2-prefix={p or '<none>'}", _ltx2(p), ltx2) for p in [*_LTX2_PREFIXES, "model.diffusion_model."]),
        *(
            Case(f"ltx2-with-diffusers-heads-prefix={p or '<none>'}", _ltx2(p) | _ltx2_diffusers_heads(p), ltx2)
            for p in _LTX2_PREFIXES
        ),
        *(
            Case(f"ltx2-diffusers-heads-only-prefix={p or '<none>'}", _ltx2_diffusers_heads(p), ltx2)
            for p in _LTX2_PREFIXES
        ),
        *(Case(f"ltx-video-prefix={p or '<none>'}", _ltx_video(p), UNCLAIMED) for p in _LTX2_PREFIXES),
        Case(
            "ltx2-checkpoint",
            {k.replace(".lora_A.weight", ".weight").replace(".lora_B.weight", ".bias"): v for k, v in _ltx2().items()},
            UNCLAIMED,
        ),
        *(
            Case(
                f"ltx2-dora-{key}",
                _ltx2() | {f"diffusion_model.transformer_blocks.0.attn1.to_q.{key}": [4096]},
                UNCLAIMED,
            )
            for key in ("dora_scale", "lora_magnitude_vector.weight", "magnitude")
        ),
        Case("ltx2-nested-prefix", _ltx2("diffusion_model.transformer."), UNCLAIMED),
        # LTX-Video's diffusers transformer has `time_embed` too.
        Case("ltx-time-embed-only", _pair("transformer.time_embed.linear", 36864, 4096, rank=8), UNCLAIMED),
        # Ideogram 4 names its blocks as Z-Image does; the patched widths (4608 / 13824 / 12288) tell them apart.
        Case("ideogram4-kohya", _kohya_flattened(_IDEOGRAM4), ideogram4),
        *(
            Case(f"ideogram4-prefix={p or '<none>'}", _reprefixed(_IDEOGRAM4, p), ideogram4)
            for p in (
                "base_model.model.transformer.",
                "model.diffusion_model.",
                "conditional_transformer.",
                "base_model.model.",
                "transformer.",
                "",
            )
        ),
        Case(
            "ideogram4-block-modulation-only",
            _pair("diffusion_model.layers.0.adaln_modulation", 18432, 512, rank=16),
            ideogram4,
        ),
        Case(
            "ideogram4-dora",
            _IDEOGRAM4 | {"diffusion_model.layers.0.attention.o.lora_magnitude_vector.weight": [4608]},
            refused(B.Ideogram4, "lora_magnitude_vector"),
        ),
        Case(
            "ideogram4-stray-text-encoder-layer",
            _IDEOGRAM4 | _pair("text_encoders.layers.0.mlp.gate_proj", 12288, 4096, rank=16),
            refused(B.Ideogram4, "text_encoders"),
        ),
        Case(
            "ideogram4-header-with-per-module-alpha",
            _keys("ideogram4_lora_diffusers_format"),
            refused(B.Ideogram4, "This Ideogram 4 LoRA sets its rank or alpha per module"),
            {
                "lora_adapter_metadata": '{"transformer.r": 4, "transformer.alpha_pattern": {"layers.0.attention.to_q": 2}}'
            },
        ),
        Case(
            "ideogram4-checkpoint",
            {
                "layers.0.attention.qkv.weight": [13824, 4608],
                "layers.0.attention.o.weight": [4608, 4608],
                "layers.0.feed_forward.w1.weight": [12288, 4608],
            },
            UNCLAIMED,
        ),
        # Kohya names are unflattened for the blocks only, so Ideogram 4 cannot read it; its widths keep Z-Image off.
        Case(
            "ideogram4-kohya-with-top-level-layers",
            _kohya_flattened(_keys("ideogram4_lora_aitoolkit_unconditional_format")),
            UNCLAIMED,
        ),
        *(
            Case(f"ideogram4-folder-{name}", _keys(fixture), folder_lora(B.Ideogram4), folder=True)
            for name, fixture in (
                ("diffusers", "ideogram4_lora_diffusers_format"),
                ("ai-toolkit", "ideogram4_lora_aitoolkit_format"),
                ("ai-toolkit-lokr", "ideogram4_lokr_aitoolkit_format"),
            )
        ),
        Case(
            "ideogram4-folder-dora",
            _IDEOGRAM4 | {"diffusion_model.layers.0.attention.o.lora_magnitude_vector.weight": [4608]},
            refused(B.Ideogram4, "lora_magnitude_vector"),
            folder=True,
        ),
        # Z-Image's original (ComfyUI) names: the fused attention is cut into the diffusers transformer's three.
        Case("z-image-original-names", _z_image_original_names("transformer."), z_image),
        Case(
            "z-image-original-names-dora-magnitude",
            _z_image_original_names("diffusion_model.")
            | {"diffusion_model.layers.0.attention.qkv.lora_magnitude_vector.weight": [11520]},
            z_image,
        ),
        *(
            Case(
                f"z-image-original-names-dora-scale={'x'.join(map(str, shape))}",
                _pair("diffusion_model.layers.0.attention.qkv", 11520, 3840, peft=False, rank=16)
                | {"diffusion_model.layers.0.attention.qkv.dora_scale": shape},
                z_image,
            )
            for shape in ([11520, 1], [11520])
        ),
        *(
            Case(
                f"z-image-original-names-{name}",
                _z_image_original_names("diffusion_model.") | extra,
                refused(B.ZImage, reason),
            )
            for name, extra, reason in (
                *(
                    (
                        f"dora-scale-per-column={'x'.join(map(str, shape))}",
                        {"diffusion_model.layers.0.attention.qkv.dora_scale": shape},
                        "one entry per input column",
                    )
                    for shape in ([1, 3840], [3840])
                ),
                (
                    "qkv-and-to-q-in-another-spelling",
                    _pair("lora_unet_layers_0_attention_to_q", 3840, 3840, peft=False, rank=16),
                    "name one layer more than once",
                ),
                (
                    "qkv-of-the-wrong-width",
                    _pair("diffusion_model.layers.1.attention.qkv", 3840, 2304, rank=16),
                    "do not update a weight of the shape",
                ),
                (
                    "musubi-qkv-loha",
                    {
                        "lora_unet_layers_1_attention_qkv.hada_w1_a": [11520, 8],
                        "lora_unet_layers_1_attention_qkv.hada_w1_b": [8, 3840],
                        "lora_unet_layers_1_attention_qkv.hada_w2_a": [11520, 8],
                        "lora_unet_layers_1_attention_qkv.hada_w2_b": [8, 3840],
                        "lora_unet_layers_1_attention_qkv.alpha": [],
                    },
                    "belong to LoKr, LoHa or full-diff",
                ),
            )
        ),
        Case(
            "z-image-kohya",
            {
                **_pair("lora_unet__layers_0_attention_to_k", 3840, 3840, peft=False, rank=16),
                **_pair("lora_unet__layers_0_feed_forward_w1", 10240, 3840, peft=False, rank=16),
                **_pair("lora_unet__context_refiner_0_feed_forward_w1", 10240, 3840, peft=False, rank=16),
            },
            z_image,
        ),
        Case(
            "z-image-kohya-out-and-modulation",
            {
                **_pair("lora_unet__layers_0_attention_to_out_0", 3840, 3840, peft=False, rank=16),
                **_pair("lora_unet__layers_0_adaLN_modulation_0", 15360, 256, peft=False, rank=16),
                **_pair("lora_unet__noise_refiner_1_adaLN_modulation_0", 15360, 256, peft=False, rank=16),
            },
            z_image,
        ),
        Case(
            "z-image-kohya-original-names",
            _pair("lora_unet__layers_0_attention_qkv", 11520, 3840, peft=False, rank=16)
            | _pair("lora_unet__layers_0_attention_out", 3840, 3840, peft=False, rank=16)
            | _pair("lora_unet__x_embedder", 3840, 64, peft=False, rank=16)
            | _pair("lora_unet__final_layer_linear", 64, 3840, peft=False, rank=16),
            z_image,
        ),
        Case("z-image-with-text-encoder", _keys("z_image_lora_aitoolkit_format") | _qwen_mlp("text_encoder."), z_image),
        Case(
            "z-image-with-text-encoder-model-prefix",
            _keys("z_image_lora_aitoolkit_format") | _qwen_mlp("text_encoder.model."),
            z_image,
        ),
        Case(
            "z-image-with-peft-text-encoder",
            _keys("z_image_lora_aitoolkit_format") | _qwen_mlp("base_model.model.text_encoder.model."),
            z_image,
        ),
        *(
            Case(f"z-image-prefix={p}", _reprefixed(_keys("z_image_lora_aitoolkit_format"), p), z_image)
            for p in (
                "transformer.",
                "transformer.diffusion_model.",
                "base_model.model.transformer.",
                "base_model.model.transformer.diffusion_model.",
            )
        ),
        Case(
            "z-image-context-refiner-under-transformer",
            _pair("transformer.context_refiner.0.attention.to_q", 3840, 3840, rank=16),
            z_image,
        ),
        Case(
            "z-image-top-level-modules",
            {
                **_pair("diffusion_model.layers.0.attention.to_q", 3840, 3840, rank=16),
                **_pair("diffusion_model.all_x_embedder.2-1", 3840, 64, rank=16),
                **_pair("diffusion_model.all_final_layer.2-1.linear", 64, 3840, rank=16),
                **_pair("diffusion_model.all_final_layer.2-1.adaLN_modulation.1", 3840, 256, rank=16),
                **_pair("diffusion_model.t_embedder.mlp.0", 1024, 256, rank=16),
                **_pair("diffusion_model.t_embedder.mlp.2", 256, 1024, rank=16),
                **_pair("diffusion_model.cap_embedder.1", 3840, 2560, rank=16),
            },
            z_image,
        ),
        Case(
            "z-image-dora",
            _keys("z_image_lora_aitoolkit_format")
            | {"diffusion_model.layers.0.attention.to_q.lora_magnitude_vector.weight": [3840]},
            z_image,
        ),
        Case(
            "z-image-comfyui-down-up-with-alpha",
            {
                **_pair("diffusion_model.layers.0.attention.to_q", 3840, 3840, peft=False, rank=16),
                "diffusion_model.layers.0.attention.to_q.alpha": [],
            },
            z_image,
        ),
        # Bare diffusers paths do not make a file Z-Image's, but beside a prefixed layer they are read as the module's.
        Case(
            "z-image-with-bare-module",
            _keys("z_image_lora_aitoolkit_format") | _pair("layers.1.attention.to_q", 3840, 3840, rank=16),
            z_image,
        ),
        Case("z-image-kohya-with-alpha", {**_kohya_z_image(), "lora_unet__layers_0_attention_to_q.alpha": []}, z_image),
        Case(
            "z-image-ai-toolkit-dora",
            _keys("z_image_lora_aitoolkit_format") | {"diffusion_model.layers.0.attention.to_q.magnitude": [3840]},
            z_image,
        ),
        *(
            Case(
                f"z-image-dora-scale-{'x'.join(map(str, shape))}",
                _pair("diffusion_model.layers.0.feed_forward.w1", 10240, 3840, peft=False, rank=16)
                | {"diffusion_model.layers.0.feed_forward.w1.dora_scale": shape},
                z_image,
            )
            for shape in ([10240, 1], [10240])
        ),
        Case(
            "z-image-with-bundled-embedding",
            _keys("z_image_lora_aitoolkit_format") | {"bundle_emb.emb_params.string_to_param.*": [4, 2560]},
            z_image,
        ),
        *(
            Case(f"z-image-{name}", _keys("z_image_lora_aitoolkit_format") | extra, refused(B.ZImage, reason))
            for name, extra, reason in (
                (
                    "half-a-pair",
                    {"diffusion_model.layers.1.attention.to_q.lora_A.weight": [16, 3840]},
                    "do not make exactly one complete layer",
                ),
                (
                    "wrong-width-layer",
                    _pair("diffusion_model.layers.1.attention.to_q", 3840, 2304, rank=16),
                    "do not update a weight of the shape",
                ),
                (
                    "wrong-magnitude",
                    {"diffusion_model.layers.0.attention.to_q.lora_magnitude_vector.weight": [100]},
                    "do not update a weight of the shape",
                ),
                (
                    "lokr-in-dotted-names",
                    {
                        "diffusion_model.layers.1.attention.to_q.lokr_w1": [8, 8],
                        "diffusion_model.layers.1.attention.to_q.lokr_w2": [480, 480],
                    },
                    "LoKr, LoHa or full-diff",
                ),
                (
                    "no-prefix",
                    _pair("layers.1.attention.qkv", 11520, 3840, rank=16),
                    "are not under a prefix Z-Image LoRAs use",
                ),
                (
                    "layer-bare-and-prefixed",
                    _pair("layers.0.attention.to_q", 3840, 3840, rank=16),
                    "name one layer more than once",
                ),
                (
                    "norm-weight",
                    {"diffusion_model.layers.0.attention.norm_q.weight": [128]},
                    "are not LoRA parameters InvokeAI applies",
                ),
                (
                    "block-beyond-the-model",
                    _pair("diffusion_model.layers.30.attention.to_q", 3840, 3840, rank=16),
                    "name no Linear layer",
                ),
                (
                    "layer-as-lora-a-and-lora-down",
                    _pair("diffusion_model.layers.1.attention.to_q", 3840, 3840, rank=16)
                    | _pair("diffusion_model.layers.1.attention.to_q", 3840, 3840, peft=False, rank=16),
                    "name one layer more than once",
                ),
                (
                    "text-encoder-output-head",
                    _pair("text_encoder.lm_head", 151936, 2560, rank=16),
                    "name no Linear layer",
                ),
                (
                    "layer-under-two-prefixes",
                    _pair("transformer.layers.0.attention.to_q", 3840, 3840, rank=16),
                    "name one layer more than once",
                ),
            )
        ),
        # Lumina-2's blocks are named as Z-Image's, at 2304.
        Case(
            "z-image-lumina-width",
            _pair("diffusion_model.layers.0.attention.to_q", 2304, 2304, rank=16)
            | _pair("diffusion_model.layers.0.feed_forward.w1", 6144, 2304, rank=16),
            UNCLAIMED,
        ),
        # Lumina-2's original names (`attention.qkv`, `attention.out`) are Z-Image's, at 2304 wide with 24 query
        # and 8 key/value heads of 96 (a 3840-row qkv): no layer fits.
        Case(
            "z-image-lumina-original-names",
            _pair("diffusion_model.layers.0.attention.qkv", 3840, 2304, rank=16)
            | _pair("diffusion_model.layers.0.attention.out", 2304, 2304, rank=16),
            UNCLAIMED,
        ),
        Case("z-image-checkpoint", {"diffusion_model.layers.0.attention.to_q.weight": [3840, 3840]}, UNCLAIMED),
        # musubi-tuner as it trains: one underscore and the diffusers names.
        Case(
            "z-image-musubi-raw",
            {
                key: shape
                for leaf, rows, cols in (
                    ("attention_to_q", 3840, 3840),
                    ("attention_to_k", 3840, 3840),
                    ("attention_to_v", 3840, 3840),
                    ("attention_to_out_0", 3840, 3840),
                    ("feed_forward_w2", 3840, 10240),
                )
                for key, shape in _pair(f"lora_unet_layers_0_{leaf}", rows, cols, peft=False, rank=16).items()
            }
            | {"lora_unet_layers_0_attention_to_q.alpha": []},
            z_image,
        ),
        Case(
            "z-image-musubi-unknown-module",
            _pair("lora_unet_layers_0_attention_to_q", 3840, 3840, peft=False, rank=16)
            | _pair("lora_unet_layers_0_attention_q_norm", 3840, 3840, peft=False, rank=16),
            refused(B.ZImage, "name no Linear layer"),
        ),
        *(
            Case(f"folder-{name}", _keys(fixture), UNCLAIMED, folder=True)
            for name, fixture in (
                ("z-image", "z_image_lora_aitoolkit_format"),
                ("qwen-image", "qwen_image_lora_diffusers_format"),
                ("krea2", "krea2_lora_kohya_format"),
            )
        ),
        # ERNIE-Image keeps `layers.N` like Z-Image; `self_attention`, `linear_fc2` and its top-level modules differ.
        *(
            Case(f"ernie-prefix={p or '<none>'}", _reprefixed(_ERNIE, p), ernie)
            for p in (
                "model.diffusion_model.",
                "transformer.",
                "base_model.model.",
                "base_model.model.transformer.",
                "",
            )
        ),
        Case("ernie-lokr", _ernie_lokr(_ERNIE), ernie),
        Case(
            "ernie-complete-loha-and-lokr",
            _ERNIE
            | _ERNIE_PLAIN_LOHA
            | {f"{_ERNIE_K}.lokr_w1_a": [8, 2], f"{_ERNIE_K}.lokr_w1_b": [2, 8], f"{_ERNIE_K}.lokr_w2": [512, 512]},
            ernie,
        ),
        Case(
            "ernie-mlp-and-modulation-only",
            {
                **_pair("transformer.layers.0.mlp.gate_proj", 12288, 4096, rank=16),
                **_pair("transformer.adaLN_modulation.1", 24576, 4096, rank=16),
            },
            ernie,
        ),
        Case("llm-mlp-under-peft-prefix", _qwen_mlp("base_model.model."), UNCLAIMED),
        Case(
            "ernie-checkpoint",
            {
                "layers.0.self_attention.to_q.weight": [4096, 4096],
                "layers.0.mlp.gate_proj.weight": [12288, 4096],
                "layers.0.mlp.linear_fc2.weight": [4096, 12288],
            },
            UNCLAIMED,
        ),
        Case(
            "ernie-stray-text-encoder-layer",
            _ERNIE | _pair("text_encoders.layers.0.mlp.gate_proj", 12288, 4096, rank=16),
            refused(B.ErnieImage, "text_encoders"),
        ),
        Case(
            "ernie-dora",
            _ERNIE | {"diffusion_model.layers.0.self_attention.to_q.lora_magnitude_vector.weight": [4096]},
            refused(B.ErnieImage, "lora_magnitude_vector"),
        ),
        *(
            Case(f"ernie-{name}", _ERNIE | extra, refused(B.ErnieImage, reason))
            for name, extra, reason in (
                ("half-pair", {f"{_ERNIE_Q}.lora_A.weight": [4, 4096]}, "low-rank pair"),
                ("orphan-alpha", {f"{_ERNIE_K}.alpha": []}, "incomplete or inconsistent"),
                (
                    "lora-mid-beside-a-pair",
                    {"diffusion_model.layers.0.self_attention.to_q.lora_mid.weight": [32, 32, 1, 1]},
                    "cannot be applied",
                ),
                (
                    "low-rank-and-loha",
                    _pair(_ERNIE_Q, 4096, 4096, rank=32) | {k: v for k, v in _ERNIE_PLAIN_LOHA.items() if "w1" in k},
                    "mixes layer types",
                ),
                (
                    "low-rank-and-second-loha-half",
                    _pair(_ERNIE_Q, 4096, 4096, rank=32) | {k: v for k, v in _ERNIE_PLAIN_LOHA.items() if "w2" in k},
                    "mixes layer types",
                ),
                ("hada-w1-a-only", {f"{_ERNIE_Q}.hada_w1_a": [4096, 4]}, "incomplete or inconsistent"),
                ("lokr-w1-only", {f"{_ERNIE_Q}.lokr_w1": [8, 8]}, "incomplete or inconsistent"),
                ("lokr-w2-only", {f"{_ERNIE_Q}.lokr_w2": [512, 512]}, "incomplete or inconsistent"),
                (
                    "block-beyond-36",
                    _pair("diffusion_model.layers.99.self_attention.to_q", 4096, 4096, rank=32),
                    "beyond the model's 36",
                ),
                (
                    "wrong-input-width",
                    {f"{_ERNIE_Q}.lora_A.weight": [32, 3072], f"{_ERNIE_Q}.lora_B.weight": [4096, 32]},
                    "shape",
                ),
                ("wrong-output-width", _pair(_ERNIE_Q, 12288, 4096, rank=32), "shape"),
                ("lokr-product-too-small", {f"{_ERNIE_Q}.lokr_w1": [8, 8], f"{_ERNIE_Q}.lokr_w2": [256, 256]}, "shape"),
                (
                    "patch-embedding-conv",
                    _pair("diffusion_model.x_embedder.proj", 4096, 128, rank=32),
                    "x_embedder.proj",
                ),
            )
        ),
        # Read from a saved file: one-element alpha tensors on the meta device, which a probe must not `.item()`.
        *(
            Case(f"ernie-saved-{name}-with-alpha", keys, ernie)
            for name, keys in (
                ("kohya", _ERNIE_KOHYA_PAIR | {f"{_ERNIE_Q}.alpha": [1]}),
                (
                    "peft",
                    _pair("base_model.model.layers.3.self_attention.to_q", 4096, 4096)
                    | {"base_model.model.layers.3.self_attention.to_q.alpha": [1]},
                ),
                ("loha", _ERNIE_PLAIN_LOHA | {f"{_ERNIE_Q}.alpha": [1]}),
                (
                    "factored-lokr",
                    {
                        f"{_ERNIE_Q}.lokr_w1_a": [8, 2],
                        f"{_ERNIE_Q}.lokr_w1_b": [2, 8],
                        f"{_ERNIE_Q}.lokr_w2_a": [512, 2],
                        f"{_ERNIE_Q}.lokr_w2_b": [2, 512],
                        f"{_ERNIE_Q}.alpha": [1],
                    },
                ),
                ("tucker-lokr", _ERNIE_LOKR_TUCKER | {f"{_ERNIE_Q}.alpha": [1]}),
                ("tucker-loha", _ERNIE_LOHA_TUCKER | {f"{_ERNIE_Q}.alpha": [1]}),
            )
        ),
        *(
            Case(f"ernie-saved-{name}", keys, refused(B.ErnieImage, reason))
            for name, keys, reason in (
                ("multi-value-alpha", _ERNIE_KOHYA_PAIR | {f"{_ERNIE_Q}.alpha": [2]}, "alpha holds 2 values"),
                ("orphan-alpha", {f"{_ERNIE_Q}.alpha": [1]}, "incomplete or inconsistent"),
                (
                    "half-pair-with-alpha",
                    {f"{_ERNIE_Q}.lora_down.weight": [4, 4096], f"{_ERNIE_Q}.alpha": [1]},
                    "low-rank pair",
                ),
                (
                    "wrong-input-width-with-alpha",
                    {
                        f"{_ERNIE_Q}.lora_down.weight": [4, 3072],
                        f"{_ERNIE_Q}.lora_up.weight": [4096, 4],
                        f"{_ERNIE_Q}.alpha": [1],
                    },
                    "shape",
                ),
                ("tucker-lokr-factor", _ERNIE_LOKR_TUCKER | {f"{_ERNIE_Q}.lokr_w2_a": [5, 512]}, "Tucker"),
                ("tucker-lokr-kernel", _ERNIE_LOKR_TUCKER | {f"{_ERNIE_Q}.lokr_t2": [2, 3, 3, 3]}, "kernel"),
                ("tucker-loha-factor", _ERNIE_LOHA_TUCKER | {f"{_ERNIE_Q}.hada_w1_b": [7, 4096]}, "Tucker"),
                ("tucker-loha-product", _ERNIE_LOHA_TUCKER | {f"{_ERNIE_Q}.hada_w2_a": [2, 2048]}, "Tucker"),
                (
                    "tucker-lokr-core-without-factors",
                    {k: v for k, v in _ERNIE_LOKR_TUCKER.items() if "w2_" not in k},
                    "incomplete or inconsistent",
                ),
                # Sized (4096, 4096) as a product, but the patcher's einsum wants the core's axes on the factors.
                (
                    "tucker-lokr-plain-factors",
                    _ERNIE_LOKR_TUCKER | {f"{_ERNIE_Q}.lokr_w2_a": [512, 4], f"{_ERNIE_Q}.lokr_w2_b": [4, 512]},
                    "Tucker",
                ),
                ("tucker-loha-plain-factors", _ERNIE_LOHA_TUCKER | _ERNIE_PLAIN_LOHA, "Tucker"),
            )
        ),
        # FLUX.1 / FLUX.2: a layer outside the blocks, or a single block's width, decides between them.
        Case("flux2-klein-diffusers", _flux2_klein_diffusers(), flux2),
        Case("flux2-klein-native", _flux2_klein_native(), flux2),
        *(
            Case(f"flux-kohya-{name}", keys, lora(B.Flux2, variant=variant) if variant else flux)
            for name, keys, variant in (
                (
                    "klein-single-block-and-modulation",
                    _layers(
                        _KLEIN_4B_KOHYA,
                        "single_blocks_0_linear1",
                        "single_blocks_0_linear2",
                        "single_stream_modulation_lin",
                    ),
                    KLEIN_4B,
                ),
                (
                    "klein-single-block-only",
                    _layers(_KLEIN_4B_KOHYA, "single_blocks_0_linear1", "single_blocks_0_linear2"),
                    KLEIN_4B,
                ),
                (
                    "klein-modulation-and-txt-attn",
                    _layers(_KLEIN_4B_KOHYA, "double_stream_modulation_img_lin", "double_blocks_0_txt_attn_qkv"),
                    KLEIN_4B,
                ),
                (
                    "flux1-single-block-only",
                    _layers(_FLUX1_KOHYA, "single_blocks_0_linear1", "single_blocks_0_linear2"),
                    None,
                ),
                # A whole `lokr_w1` carries both widths: 4 x 6912 is Klein 4B's linear1, 4 x 5376 FLUX.1's.
                (
                    "klein-lokr-whole-w1",
                    {
                        "lora_unet_single_blocks_0_linear1.lokr_w1": [4, 4],
                        "lora_unet_single_blocks_0_linear1.lokr_w2": [6912, 768],
                        "lora_unet_single_blocks_0_linear1.alpha": [],
                    },
                    KLEIN_4B,
                ),
                (
                    "flux1-lokr-whole-w1",
                    {
                        "lora_unet_single_blocks_0_linear1.lokr_w1": [4, 4],
                        "lora_unet_single_blocks_0_linear1.lokr_w2": [5376, 768],
                        "lora_unet_single_blocks_0_linear1.alpha": [],
                    },
                    None,
                ),
                # A FLUX.1-only block outweighs a 128-wide `img_in` (FLUX.1 Fill and Control take 128 too).
                *(
                    (f"flux1-{block}-with-img-in-128", _layers(_FLUX1_KOHYA, block) | _FLUX1_IMG_IN_128, None)
                    for block in ("single_blocks_0_linear1", "double_blocks_0_img_mlp_0", "double_blocks_0_img_mod_lin")
                ),
                ("klein-img-in", _layers(_KLEIN_4B_KOHYA, "img_in", _ATTN_PROJ), KLEIN_4B),
                ("klein-final-layer-linear", _layers(_KLEIN_4B_KOHYA, "final_layer_linear", _ATTN_PROJ), KLEIN_4B),
                ("flux1-img-in", _kohya("img_in", 64, 3072) | _kohya(_ATTN_PROJ, 3072, 3072), None),
                (
                    "flux1-final-layer-linear",
                    _kohya("final_layer_linear", 3072, 64) | _kohya(_ATTN_PROJ, 3072, 3072),
                    None,
                ),
                ("flux1-fill-img-in", _kohya("img_in", 384, 3072) | _kohya(_ATTN_PROJ, 3072, 3072), None),
                # Shapes FLUX.1 and Klein 4B share leave FLUX.1 the answer.
                (
                    "shared-shapes-stay-flux1",
                    _layers(
                        _KLEIN_4B_KOHYA,
                        "time_in_in_layer",
                        "time_in_out_layer",
                        "final_layer_adaLN_modulation_1",
                        _ATTN_PROJ,
                    ),
                    None,
                ),
                ("klein9b-time-in", _kohya("time_in_out_layer", 4096, 4096) | _kohya(_MLP_OUT, 12288, 4096), KLEIN_9B),
                ("klein9b-img-in", _kohya("img_in", 128, 4096) | _kohya(_MLP_OUT, 12288, 4096), KLEIN_9B),
                (
                    "klein9b-final-layer-adaln",
                    _kohya("final_layer_adaLN_modulation_1", 4096, 8192) | _kohya(_MLP_OUT, 12288, 4096),
                    KLEIN_9B,
                ),
                ("klein-variant-from-img-in", _kohya("img_in", 128, 3072) | _kohya(_MLP_OUT, 9216, 3072), KLEIN_4B),
                (
                    "klein-loha-img-in",
                    {
                        "lora_unet_img_in.hada_w1_a": [3072, 4],
                        "lora_unet_img_in.hada_w1_b": [4, 128],
                        "lora_unet_img_in.hada_w2_a": [3072, 4],
                        "lora_unet_img_in.hada_w2_b": [4, 128],
                    }
                    | _kohya(_ATTN_PROJ, 3072, 3072),
                    KLEIN_4B,
                ),
                (
                    "klein-lokr-img-in-whole",
                    {"lora_unet_img_in.lokr_w1": [3, 2], "lora_unet_img_in.lokr_w2": [1024, 64]}
                    | _kohya(_ATTN_PROJ, 3072, 3072),
                    KLEIN_4B,
                ),
                (
                    "klein-lokr-img-in-factorized",
                    {
                        "lora_unet_img_in.lokr_w1_a": [3, 4],
                        "lora_unet_img_in.lokr_w1_b": [4, 2],
                        "lora_unet_img_in.lokr_w2_a": [1024, 4],
                        "lora_unet_img_in.lokr_w2_b": [4, 64],
                    }
                    | _kohya(_ATTN_PROJ, 3072, 3072),
                    KLEIN_4B,
                ),
                (
                    "klein9b-lokr-img-in",
                    {"lora_unet_img_in.lokr_w1": [4, 2], "lora_unet_img_in.lokr_w2": [1024, 64]}
                    | _kohya(_MLP_OUT, 12288, 4096),
                    KLEIN_9B,
                ),
                (
                    "flux1-lokr-img-in",
                    {"lora_unet_img_in.lokr_w1": [3, 2], "lora_unet_img_in.lokr_w2": [1024, 32]}
                    | _kohya(_ATTN_PROJ, 3072, 3072),
                    None,
                ),
                (
                    "klein-lokr-final-layer-linear",
                    {"lora_unet_final_layer_linear.lokr_w1": [2, 3], "lora_unet_final_layer_linear.lokr_w2": [64, 1024]}
                    | _kohya(_ATTN_PROJ, 3072, 3072),
                    KLEIN_4B,
                ),
            )
        ),
        # The BFL PEFT layout also admits the native single_blocks keys. FLUX.3 must own the file first.
        Case("flux3-ai-toolkit-without-header", _keys("flux3_lora_aitoolkit_format"), lora(B.Flux3)),
        # Only FLUX.3's single-block MLP is its own; the attention alone could be AuraFlow's.
        Case("auraflow-single-block-attention", _auraflow(), UNCLAIMED),
        Case("flux3-checkpoint", flux3_klein_keys.state_dict_keys, UNCLAIMED),
        Case("sd3-onetrainer-legacy-with-top-level-layers", _sd3_onetrainer_legacy(), UNCLAIMED),
        # A 1-D `dora_scale` of the output width, on layers that are not square: read per output row.
        Case(
            "flux3-dora-scale-per-output-row",
            _pair("transformer.mode_blocks.image.0.ff.linear_in", 18432, 3072, peft=False, rank=16)
            | {"transformer.mode_blocks.image.0.ff.linear_in.dora_scale": [18432]},
            lora(B.Flux3),
        ),
        Case(
            "moss-image-dora-scale-per-output-row",
            _pair("diffusion_model.layers.0.proj.ffn_down", 3072, 8192, peft=False, rank=16)
            | {"diffusion_model.layers.0.proj.ffn_down.dora_scale": [3072]},
            lora(B.MossImage),
        ),
        Case("flux3-folder", _keys("flux3_lora_diffusers_format"), folder_lora(B.Flux3), folder=True),
        Case("flux1-folder", _keys("flux_lora_diffusers_format"), folder_lora(B.Flux), folder=True),
        Case("flux2-klein-folder", _flux2_klein_diffusers(), folder_lora(B.Flux2), folder=True),
        # SD 3 names its last layer `final_layer_linear` too, at 1536: no Klein hidden size.
        Case(
            "sd3-kohya-folder-with-final-layer",
            _kohya("joint_blocks_0_x_block_attn_qkv", 1536, 4608) | _kohya("final_layer_linear", 1536, 64),
            folder_lora(B.StableDiffusion3),
            folder=True,
        ),
        # MOSS-Image keeps `layers.N` like Z-Image and kohya `lora_unet_` names like the SD families.
        *(
            Case(
                f"moss-image-folder-{name}",
                _keys(fixture),
                folder_lora(B.MossImage),
                getattr(_fixture(fixture), "metadata", {}),
                folder=True,
            )
            for name, fixture in (
                ("diffusers", "moss_image_lora_diffusers_format"),
                ("ai-toolkit", "moss_image_lora_aitoolkit_format"),
            )
        ),
        Case(
            "moss-image-control-without-header",
            _keys("moss_image_lora_control_format"),
            refused(B.MossImage, "are not LoRA parameters InvokeAI applies"),
        ),
        Case("moss-image-edit-without-header", _keys("moss_image_lora_edit_format"), UNCLAIMED),
        Case(
            "moss-image-stray-text-encoder-layer",
            _MOSS_AITOOLKIT
            | {
                k: (v, "F16")
                for k, v in _pair("lora_te_text_model_layers_0_mlp_fc1", 4096, 4096, peft=False, rank=16).items()
            },
            refused(B.MossImage, "lora_te_text_model_layers_0_mlp_fc1"),
        ),
        Case(
            "moss-image-header-with-per-module-alpha",
            _keys("moss_image_lora_diffusers_format"),
            refused(B.MossImage, "This MOSS-Image LoRA sets its rank or alpha per module"),
            {"lora_adapter_metadata": '{"transformer.r": 4, "transformer.alpha_pattern": {"layers.0.proj.q": 2}}'},
        ),
        Case(
            "moss-image-checkpoint",
            {
                "layers.0.proj.q.weight": [3072, 3072],
                "layers.0.proj.ffn_down.weight": [3072, 8192],
                "video_embedder.bias": [3072],
            },
            UNCLAIMED,
        ),
        # Z-Image admits `base_model.model.transformer.layers.`; MOSS-Image says why it refuses raw PEFT keys.
        *(
            Case(
                f"moss-image-raw-peft-prefix={p}",
                _reprefixed(_MOSS_AITOOLKIT, p),
                refused(B.MossImage, "are raw PEFT keys"),
            )
            for p in ("base_model.model.", "base_model.model.transformer.")
        ),
        # SD 3 names attention modules as Qwen-Image does; widths (1536 / 2432 against 3072) tell them apart.
        Case("sd3-diffusers-large", _widened(_SD3_DIFFUSERS, 2432), lora(B.StableDiffusion3, variant=LARGE)),
        Case("sd3-kohya-large", _widened(_SD3_KOHYA, 2432), lora(B.StableDiffusion3, variant=LARGE)),
        Case("sd3-kohya-with-both-clips", _clip_layers() | _SD3_KOHYA, sd3),
        Case(
            "sdxl-with-both-clips",
            _clip_layers()
            | _pair("lora_unet_down_blocks_1_attentions_0_transformer_blocks_0_attn2_to_k", 640, 2048, peft=False),
            lora(B.StableDiffusionXL),
        ),
        Case("cogview4-diffusers", _cogview4(kohya=False), UNCLAIMED),
        Case("cogview4-kohya", _cogview4(kohya=True), UNCLAIMED),
        Case(
            "sd3-dora",
            _SD3_DIFFUSERS | {"transformer.transformer_blocks.0.attn.to_q.lora_magnitude_vector.weight": [1536]},
            refused(B.StableDiffusion3, "lora_magnitude_vector"),
        ),
        # The DreamBooth script's output, the most common SD 3 LoRA on the Hub.
        Case(
            "sd3-dreambooth-folder",
            _keys("sd3_lora_diffusers_te_format"),
            folder_lora(B.StableDiffusion3, variant=MEDIUM),
            folder=True,
        ),
        # OneTrainer's flat FLUX spelling, at SD 3's width: no published SD 3 file uses it.
        Case(
            "onetrainer-flat-attention-at-sd3-width",
            {
                k: v
                for proj in ("to_q", "to_k", "to_v")
                for k, v in _pair(f"lora_transformer_transformer_blocks_0_attn_{proj}", 1536, 1536, peft=False).items()
            },
            flux,
        ),
        Case(
            "kohya-diffusers-names-at-sd3-width",
            _pair("lora_unet_transformer_blocks_0_attn_to_q", 1536, 1536, peft=False),
            lora(B.StableDiffusion3, variant=MEDIUM),
        ),
        Case(
            "kohya-diffusers-names-at-qwen-width",
            _pair("lora_unet_transformer_blocks_0_attn_to_q", 3072, 3072, peft=False),
            qwen,
        ),
        Case(
            "sd3-mlp-only", _pair(f"{_SD3_BLOCK}.0.ff.net.0.proj", 6144, 1536), lora(B.StableDiffusion3, variant=MEDIUM)
        ),
        Case("sd3-modulation-only", _pair(f"{_SD3_BLOCK}.0.norm1.linear", 9216, 1536), sd3),
        Case(
            "sd3-large-modulation-only",
            _pair(f"{_SD3_BLOCK}.0.norm1.linear", 14592, 2432),
            lora(B.StableDiffusion3, variant=LARGE),
        ),
        Case(
            "sd3-attention-in-a-qwen-width-file",
            _pair(f"{_SD3_BLOCK}.0.attn.to_q", 1536, 1536) | _pair(f"{_SD3_BLOCK}.0.attn.to_k", 3072, 3072),
            refused(B.StableDiffusion3, "different widths"),
        ),
        *(
            Case(
                f"sd3-lone-half-attention-{name}",
                {key: [4, 1536]},
                refused(B.StableDiffusion3, "no complete attention"),
            )
            for name, key in (
                ("peft", "transformer.transformer_blocks.0.attn.to_q.lora_A.weight"),
                ("kohya", "lora_unet_transformer_blocks_0_attn_to_q.lora_down.weight"),
            )
        ),
        # Generic top-level names are no evidence of SD 3.
        *(
            Case(f"top-level-only-{name}", keys, UNCLAIMED)
            for name, keys in (
                ("proj-out", _pair("transformer.proj_out", 64, 1536)),
                ("context-embedder", _pair("transformer.context_embedder", 1536, 4096)),
                ("norm-out", _pair("transformer.norm_out.linear", 3072, 1536)),
                ("pos-embed", _pair("transformer.pos_embed.proj", 1536, 16)),
                ("time-embed", _pair("transformer.time_text_embed.timestep_embedder.linear_1", 1536, 256)),
                ("half-a-layer", {"transformer.proj_out.lora_A.weight": [4, 1536]}),
            )
        ),
        *(
            Case(f"sd3-{name}", keys, refused(B.StableDiffusion3, reason))
            for name, keys, reason in (
                (
                    "attention-of-two-widths",
                    _pair(f"{_SD3_BLOCK}.0.attn.to_q", 1536, 1536) | _pair(f"{_SD3_BLOCK}.1.attn.to_q", 2432, 2432),
                    "different widths",
                ),
                (
                    "mlp-and-attention-of-two-widths",
                    _pair(f"{_SD3_BLOCK}.0.ff.net.0.proj", 6144, 1536) | _pair(f"{_SD3_BLOCK}.0.attn.to_q", 2432, 2432),
                    "different widths",
                ),
                ("block-99", _pair(f"{_SD3_BLOCK}.99.attn.to_q", 1536, 1536), "block 99"),
                ("block-24", _pair(f"{_SD3_BLOCK}.24.attn.to_q", 1536, 1536), "block 24"),
                ("mlp-block-30", _pair(f"{_SD3_BLOCK}.30.ff.net.0.proj", 6144, 1536), "block 30"),
            )
        ),
        # A 1-D full LoKR factor is one row to `torch.kron`.
        Case(
            "sd3-lokr-1d-factor",
            {
                "lycoris_transformer_blocks_0_attn_to_q.lokr_w1": [3],
                "lycoris_transformer_blocks_0_attn_to_q.lokr_w2": [1536, 512],
            },
            lora(B.StableDiffusion3, variant=MEDIUM),
        ),
        Case("flux-width-mlp-only", _pair(f"{_SD3_BLOCK}.0.ff.net.0.proj", 12288, 3072), UNCLAIMED),
    ]


CASES: list[Case] = _fixture_cases() + _built_cases()
