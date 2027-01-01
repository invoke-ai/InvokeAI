from typing import (
    Literal,
    Self,
)

from pydantic import BaseModel, ConfigDict, Field
from typing_extensions import Any

from invokeai.backend.flux.controlnet.state_dict_utils import (
    is_state_dict_instantx_controlnet,
    is_state_dict_xlabs_controlnet,
)
from invokeai.backend.model_manager.configs.base import Checkpoint_Config_Base, Config_Base, Diffusers_Config_Base
from invokeai.backend.model_manager.configs.identification_utils import (
    InvalidMatchError,
    NotAMatchError,
    common_config_paths,
    get_config_dict_or_raise,
    raise_for_class_name,
    raise_for_override_fields,
    raise_if_not_dir,
    raise_if_not_file,
    state_dict_has_any_keys_starting_with,
)
from invokeai.backend.model_manager.configs.main import _bare_sd_unet_base, _has_ggml_tensors
from invokeai.backend.model_manager.model_on_disk import ModelOnDisk
from invokeai.backend.model_manager.qwen_image_controlnet_keys import is_qwen_image_instantx_controlnet
from invokeai.backend.model_manager.taxonomy import (
    BaseModelType,
    ModelFormat,
    ModelType,
)

MODEL_NAME_TO_PREPROCESSOR = {
    "canny": "canny_image_processor",
    "mlsd": "mlsd_image_processor",
    "depth": "depth_anything_image_processor",
    "bae": "normalbae_image_processor",
    "normal": "normalbae_image_processor",
    "sketch": "pidi_image_processor",
    "scribble": "lineart_image_processor",
    "lineart anime": "lineart_anime_image_processor",
    "lineart_anime": "lineart_anime_image_processor",
    "lineart": "lineart_image_processor",
    "soft": "hed_image_processor",
    "softedge": "hed_image_processor",
    "hed": "hed_image_processor",
    "shuffle": "content_shuffle_image_processor",
    "pose": "dw_openpose_image_processor",
    "mediapipe": "mediapipe_face_processor",
    "pidi": "pidi_image_processor",
    "zoe": "zoe_depth_image_processor",
    "color": "color_map_image_processor",
}


class ControlAdapterDefaultSettings(BaseModel):
    # This could be narrowed to controlnet processor nodes, but they change. Leaving this a string is safer.
    preprocessor: str | None
    fp8_storage: bool | None = Field(
        default=None,
        description="Store weights in FP8 to reduce VRAM usage (~50% savings). Weights are cast to compute dtype during inference.",
    )
    model_config = ConfigDict(extra="forbid")

    @classmethod
    def from_model_name(cls, model_name: str) -> Self:
        for k, v in MODEL_NAME_TO_PREPROCESSOR.items():
            model_name_lower = model_name.lower()
            if k in model_name_lower:
                return cls(preprocessor=v)
        return cls(preprocessor=None)


class ControlNet_Diffusers_Config_Base(Diffusers_Config_Base):
    """Model config for ControlNet models (diffusers version)."""

    type: Literal[ModelType.ControlNet] = Field(default=ModelType.ControlNet)
    format: Literal[ModelFormat.Diffusers] = Field(default=ModelFormat.Diffusers)
    default_settings: ControlAdapterDefaultSettings | None = Field(None)

    @classmethod
    def from_model_on_disk(cls, mod: ModelOnDisk, override_fields: dict[str, Any]) -> Self:
        raise_if_not_dir(mod)

        raise_for_override_fields(cls, override_fields)

        raise_for_class_name(
            common_config_paths(mod.path),
            {
                "ControlNetModel",
                "FluxControlNetModel",
            },
        )

        cls._validate_base(mod)

        repo_variant = {"repo_variant": override_fields.get("repo_variant", cls._get_repo_variant_or_raise(mod))}
        args = override_fields | repo_variant
        return cls(**args)

    @classmethod
    def _validate_base(cls, mod: ModelOnDisk) -> None:
        """Raise `NotAMatch` if the model base does not match this config class."""
        expected_base = cls.model_fields["base"].default
        recognized_base = cls._get_base_or_raise(mod)
        if expected_base is not recognized_base:
            raise NotAMatchError(f"base is {recognized_base}, not {expected_base}")

    @classmethod
    def _get_base_or_raise(cls, mod: ModelOnDisk) -> BaseModelType:
        config_dict = get_config_dict_or_raise(common_config_paths(mod.path))

        if config_dict.get("_class_name") == "FluxControlNetModel":
            return BaseModelType.Flux

        dimension = config_dict.get("cross_attention_dim")

        match dimension:
            case 768:
                return BaseModelType.StableDiffusion1
            case 1024:
                # No obvious way to distinguish between sd2-base and sd2-768, but we don't really differentiate them
                # anyway.
                return BaseModelType.StableDiffusion2
            case 2048:
                return BaseModelType.StableDiffusionXL
            case _:
                raise NotAMatchError(f"unrecognized cross_attention_dim {dimension}")


class ControlNet_Diffusers_SD1_Config(ControlNet_Diffusers_Config_Base, Config_Base):
    base: Literal[BaseModelType.StableDiffusion1] = Field(default=BaseModelType.StableDiffusion1)


class ControlNet_Diffusers_SD2_Config(ControlNet_Diffusers_Config_Base, Config_Base):
    base: Literal[BaseModelType.StableDiffusion2] = Field(default=BaseModelType.StableDiffusion2)


class ControlNet_Diffusers_SDXL_Config(ControlNet_Diffusers_Config_Base, Config_Base):
    base: Literal[BaseModelType.StableDiffusionXL] = Field(default=BaseModelType.StableDiffusionXL)


class ControlNet_Diffusers_FLUX_Config(ControlNet_Diffusers_Config_Base, Config_Base):
    base: Literal[BaseModelType.Flux] = Field(default=BaseModelType.Flux)


class ControlNet_Checkpoint_Config_Base(Checkpoint_Config_Base):
    """Model config for ControlNet models (diffusers version)."""

    type: Literal[ModelType.ControlNet] = Field(default=ModelType.ControlNet)
    format: Literal[ModelFormat.Checkpoint] = Field(default=ModelFormat.Checkpoint)
    default_settings: ControlAdapterDefaultSettings | None = Field(None)

    @classmethod
    def from_model_on_disk(cls, mod: ModelOnDisk, override_fields: dict[str, Any]) -> Self:
        raise_if_not_file(mod)

        raise_for_override_fields(cls, override_fields)

        cls._validate_looks_like_controlnet(mod)

        cls._validate_base(mod)

        return cls(**override_fields)

    @classmethod
    def _validate_base(cls, mod: ModelOnDisk) -> None:
        """Raise `NotAMatch` if the model base does not match this config class."""
        expected_base = cls.model_fields["base"].default
        recognized_base = cls._get_base_or_raise(mod)
        if expected_base is not recognized_base:
            raise NotAMatchError(f"base is {recognized_base}, not {expected_base}")

    @classmethod
    def _validate_looks_like_controlnet(cls, mod: ModelOnDisk) -> None:
        state_dict = mod.load_state_dict()
        if not state_dict_has_any_keys_starting_with(
            state_dict,
            {
                "controlnet",
                "control_model",
                "input_blocks",
                # XLabs FLUX ControlNet models have keys starting with "controlnet_blocks."
                # For example: https://huggingface.co/XLabs-AI/flux-controlnet-collections/blob/86ab1e915a389d5857135c00e0d350e9e38a9048/flux-canny-controlnet_v2.safetensors
                # TODO(ryand): This is very fragile. XLabs FLUX ControlNet models also contain keys starting with
                # "double_blocks.", which we check for above. But, I'm afraid to modify this logic because it is so
                # delicate.
                "controlnet_blocks",
            },
        ):
            raise NotAMatchError("state dict does not look like a ControlNet checkpoint")

        # A bare SD UNet in GGUF has `input_blocks.*` keys too. The main-model configs refuse it with their reason;
        # claimed here, it would install as a ControlNet that fails to load.
        if _bare_sd_unet_base(state_dict) is not None and _has_ggml_tensors(state_dict):
            raise NotAMatchError("state dict is a GGUF Stable Diffusion UNet, not a ControlNet")

    @classmethod
    def _get_base_or_raise(cls, mod: ModelOnDisk) -> BaseModelType:
        state_dict = mod.load_state_dict()

        if is_state_dict_xlabs_controlnet(state_dict) or is_state_dict_instantx_controlnet(state_dict):
            # TODO(ryand): Should I distinguish between XLabs, InstantX and other ControlNet models by implementing
            # get_format()?
            return BaseModelType.Flux

        for key in (
            "control_model.input_blocks.2.1.transformer_blocks.0.attn2.to_k.weight",
            "controlnet_mid_block.bias",
            "input_blocks.2.1.transformer_blocks.0.attn2.to_k.weight",
            "down_blocks.1.attentions.0.transformer_blocks.0.attn2.to_k.weight",
        ):
            if key not in state_dict:
                continue
            width = state_dict[key].shape[-1]
            match width:
                case 768:
                    return BaseModelType.StableDiffusion1
                case 1024:
                    return BaseModelType.StableDiffusion2
                case 2048:
                    return BaseModelType.StableDiffusionXL
                case 1280:
                    return BaseModelType.StableDiffusionXL
                case _:
                    pass

        raise NotAMatchError("unable to determine base type from state dict")


class ControlNet_Checkpoint_SD1_Config(ControlNet_Checkpoint_Config_Base, Config_Base):
    base: Literal[BaseModelType.StableDiffusion1] = Field(default=BaseModelType.StableDiffusion1)


class ControlNet_Checkpoint_SD2_Config(ControlNet_Checkpoint_Config_Base, Config_Base):
    base: Literal[BaseModelType.StableDiffusion2] = Field(default=BaseModelType.StableDiffusion2)


class ControlNet_Checkpoint_SDXL_Config(ControlNet_Checkpoint_Config_Base, Config_Base):
    base: Literal[BaseModelType.StableDiffusionXL] = Field(default=BaseModelType.StableDiffusionXL)


class ControlNet_Checkpoint_FLUX_Config(ControlNet_Checkpoint_Config_Base, Config_Base):
    base: Literal[BaseModelType.Flux] = Field(default=BaseModelType.Flux)


def _has_z_image_control_keys(state_dict: dict) -> bool:
    """Check if state dict contains Z-Image Control specific keys."""
    z_image_control_keys = {"control_layers", "control_all_x_embedder", "control_noise_refiner"}
    for key in state_dict.keys():
        if isinstance(key, str):
            prefix = key.split(".")[0]
            if prefix in z_image_control_keys:
                return True
    return False


class ControlNet_Checkpoint_ZImage_Config(Checkpoint_Config_Base, Config_Base):
    """Model config for Z-Image Control adapter models (Safetensors checkpoint).

    Z-Image Control models are standalone adapters containing only the control layers
    (control_layers, control_all_x_embedder, control_noise_refiner) that extend
    the base Z-Image transformer with spatial conditioning capabilities.

    Supports: Canny, HED, Depth, Pose, MLSD.
    Recommended control_context_scale: 0.65-0.80.
    """

    type: Literal[ModelType.ControlNet] = Field(default=ModelType.ControlNet)
    format: Literal[ModelFormat.Checkpoint] = Field(default=ModelFormat.Checkpoint)
    base: Literal[BaseModelType.ZImage] = Field(default=BaseModelType.ZImage)
    default_settings: ControlAdapterDefaultSettings | None = Field(None)

    @classmethod
    def from_model_on_disk(cls, mod: ModelOnDisk, override_fields: dict[str, Any]) -> Self:
        raise_if_not_file(mod)

        raise_for_override_fields(cls, override_fields)

        cls._validate_looks_like_z_image_control(mod)

        return cls(**override_fields)

    @classmethod
    def _validate_looks_like_z_image_control(cls, mod: ModelOnDisk) -> None:
        state_dict = mod.load_state_dict()
        if not _has_z_image_control_keys(state_dict):
            raise NotAMatchError("state dict does not look like a Z-Image Control model")
        from invokeai.backend.fun_controlnet.z_image import ZImageFunControl
        from invokeai.backend.quantization.fp8_scaled import reject_quantized_side_channel

        try:
            # The loader's two checks, in its order: a scale key would otherwise be reported as an unexpected key.
            reject_quantized_side_channel(state_dict, f"Z-Image ControlNet checkpoint {mod.path.name}")
            ZImageFunControl.check_layout(state_dict)
        except (ValueError, RuntimeError) as e:
            # Recognised and refused with the loader's own reason, instead of installing a model every generation
            # that uses it would fail to load. `RuntimeError` is torch's shape mismatch.
            raise InvalidMatchError(str(e)) from None


# `control_img_in` takes 132 packed channels into Qwen-Image's 3072-wide stream. The Qwen-Image-2.1 Fun branch
# takes 129 into 4096 and the FLUX.2 one 260 into 6144, so the shape alone tells the three apart.
_QWEN_IMAGE_FUN_CONTROL_IMG_IN_SHAPE = (3072, 132)


def _has_qwen_image_fun_control_keys(state_dict: dict) -> bool:
    """Check if state dict is a Qwen-Image Fun-ControlNet branch (alibaba-pai's VACE-style union adapter).

    The branch is `control_img_in` plus `control_blocks.N`, copies of Qwen-Image's dual-stream
    `QwenImageTransformerBlock` with `before_proj`/`after_proj` taps. Its siblings reuse the naming, so the
    fingerprint is the projection shape and the dual-stream `img_mod`, which the single-stream Qwen-Image-2.1
    branch lacks.
    """
    control_img_in = state_dict.get("control_img_in.weight")
    shape = getattr(control_img_in, "shape", None)
    if shape is None or tuple(shape) != _QWEN_IMAGE_FUN_CONTROL_IMG_IN_SHAPE:
        return False
    return "control_blocks.0.img_mod.1.weight" in state_dict


QwenImageControlArchitecture = Literal["fun_union", "instantx_union"]
"""The two Qwen-Image ControlNet designs, which share a config and a loader but not a recipe.

`fun_union` is alibaba-pai's branch hooked into the transformer's blocks, conditioned on control and inpaint latents;
`instantx_union` is InstantX's five-block copy of the transformer run beside it, conditioned on control latents only.
"""

# InstantX's `controlnet_x_embedder` projects the 64 packed features of a 16-channel latent into Qwen-Image's
# 3072-wide stream; its inpainting sibling adds the 4 packed features of a mask (68).
_QWEN_IMAGE_INSTANTX_WIDTH = 3072
_QWEN_IMAGE_INSTANTX_CONTROL_FEATURES = 64


def _qwen_image_instantx_control_features(state_dict: dict) -> int | None:
    """The features per token an InstantX-layout Qwen-Image ControlNet takes, or None when it is not one.

    The key signature is shared with the probes that have to refuse the file (`qwen_image_controlnet_keys.py`); the
    width is what makes it a ControlNet for this base.
    """
    if not is_qwen_image_instantx_controlnet(state_dict):
        return None
    shape = getattr(state_dict["controlnet_x_embedder.weight"], "shape", None)
    if shape is None or len(shape) != 2 or shape[0] != _QWEN_IMAGE_INSTANTX_WIDTH:
        return None
    return int(shape[1])


class ControlNet_Checkpoint_QwenImage_Config(Checkpoint_Config_Base, Config_Base):
    """Model config for Qwen-Image ControlNet models (Safetensors checkpoint), in either of two designs.

    alibaba-pai's Fun-ControlNet-Union is a control branch (control_img_in, control_blocks) hooked into the base
    Qwen-Image transformer. Supports Canny, HED, Depth, Pose, MLSD, Scribble, Gray and inpainting; recommended
    control_context_scale 0.70-0.95.

    InstantX's ControlNet-Union is a five-block copy of the transformer (controlnet_x_embedder, transformer_blocks,
    controlnet_blocks) whose block outputs are added to the base image stream. Supports Canny, Soft Edge, Depth and
    Pose; recommended control_context_scale 0.80-1.00 on the original Qwen Image it was trained on, about 1.5-2.0 on
    Qwen Image 2512. It takes no inpainting condition.
    """

    type: Literal[ModelType.ControlNet] = Field(default=ModelType.ControlNet)
    format: Literal[ModelFormat.Checkpoint] = Field(default=ModelFormat.Checkpoint)
    base: Literal[BaseModelType.QwenImage] = Field(default=BaseModelType.QwenImage)
    default_settings: ControlAdapterDefaultSettings | None = Field(None)
    control_architecture: QwenImageControlArchitecture = Field(
        default="fun_union",
        description="Which Qwen-Image ControlNet design the file holds: 'fun_union' (alibaba-pai Fun-ControlNet-Union, "
        "control and inpainting) or 'instantx_union' (InstantX ControlNet-Union, control only). Records written "
        "before the field existed are Fun-ControlNets.",
    )

    @classmethod
    def from_model_on_disk(cls, mod: ModelOnDisk, override_fields: dict[str, Any]) -> Self:
        raise_if_not_file(mod)

        raise_for_override_fields(cls, override_fields)

        architecture = cls._get_control_architecture_or_raise(mod.load_state_dict())
        return cls(**{**override_fields, "control_architecture": architecture})

    @classmethod
    def _get_control_architecture_or_raise(cls, state_dict: dict) -> QwenImageControlArchitecture:
        if _has_qwen_image_fun_control_keys(state_dict):
            return "fun_union"
        features = _qwen_image_instantx_control_features(state_dict)
        if features is None:
            raise NotAMatchError("state dict does not look like a Qwen-Image Fun or InstantX ControlNet")
        if features != _QWEN_IMAGE_INSTANTX_CONTROL_FEATURES:
            # Recognised and refused, so the installer shows why instead of registering a model nothing can run.
            raise InvalidMatchError(
                "This is the InstantX Qwen-Image inpainting ControlNet, which Invoke does not support yet. Install the "
                "InstantX Qwen-Image ControlNet Union instead."
            )
        return "instantx_union"


# `control_img_in` takes 260 packed channels into FLUX.2 [dev]'s 6144-wide stream. Klein is 3072 or 4096 wide, so
# no Klein branch could carry this shape.
_FLUX2_FUN_CONTROL_IMG_IN_SHAPE = (6144, 260)


def _has_flux2_fun_control_keys(state_dict: dict) -> bool:
    """Check if state dict is a FLUX.2 Fun-ControlNet branch (alibaba-pai's VACE-style union adapter).

    The branch is `control_img_in` plus `control_transformer_blocks.N`, copies of FLUX.2's double-stream
    `Flux2TransformerBlock` with `before_proj`/`after_proj` taps. The Qwen-Image siblings name their blocks
    `control_blocks`, so the fingerprint is the projection shape and block 0's `before_proj` under the FLUX.2 name.
    """
    control_img_in = state_dict.get("control_img_in.weight")
    shape = getattr(control_img_in, "shape", None)
    if shape is None or tuple(shape) != _FLUX2_FUN_CONTROL_IMG_IN_SHAPE:
        return False
    return "control_transformer_blocks.0.before_proj.weight" in state_dict


class ControlNet_Checkpoint_Flux2_Config(Checkpoint_Config_Base, Config_Base):
    """Model config for FLUX.2 [dev] Fun-ControlNet adapter models (Safetensors checkpoint).

    FLUX.2 Fun-ControlNets are standalone adapters containing only the control branch
    (control_img_in, control_transformer_blocks) that extends the FLUX.2 [dev] transformer with
    spatial conditioning capabilities. Klein transformers are narrower and cannot take it.

    Supports: Canny, HED, Depth, Pose, MLSD, Scribble, Gray, inpainting.
    Recommended control_context_scale: 0.65-0.80.
    """

    type: Literal[ModelType.ControlNet] = Field(default=ModelType.ControlNet)
    format: Literal[ModelFormat.Checkpoint] = Field(default=ModelFormat.Checkpoint)
    base: Literal[BaseModelType.Flux2] = Field(default=BaseModelType.Flux2)
    default_settings: ControlAdapterDefaultSettings | None = Field(None)

    @classmethod
    def from_model_on_disk(cls, mod: ModelOnDisk, override_fields: dict[str, Any]) -> Self:
        raise_if_not_file(mod)

        raise_for_override_fields(cls, override_fields)

        if not _has_flux2_fun_control_keys(mod.load_state_dict()):
            raise NotAMatchError("state dict does not look like a FLUX.2 Fun-ControlNet")

        return cls(**override_fields)


def _has_anima_lllite_keys(state_dict: dict) -> bool:
    """Check if state dict contains Anima ControlNet-LLLite specific keys.

    Anima LLLite adapters (v2 named-key format) have a shared conditioning trunk under
    `lllite_conditioning1.*` and per-module weights under `lllite_dit_blocks_*`. SDXL
    ControlNet-LLLite models use `lllite_unet_*` keys instead and do not match.
    """
    return state_dict_has_any_keys_starting_with(
        state_dict, "lllite_conditioning1."
    ) and state_dict_has_any_keys_starting_with(state_dict, "lllite_dit_blocks_")


class ControlNet_Checkpoint_Anima_Config(Checkpoint_Config_Base, Config_Base):
    """Model config for Anima ControlNet-LLLite adapter models (Safetensors checkpoint).

    Anima LLLite adapters are standalone adapters consisting of a shared conditioning trunk
    (lllite_conditioning1) that encodes a conditioning image, plus tiny per-Linear modules
    (lllite_dit_blocks_*) that perturb the inputs of target Linears in the Anima DiT.
    """

    type: Literal[ModelType.ControlNet] = Field(default=ModelType.ControlNet)
    format: Literal[ModelFormat.Checkpoint] = Field(default=ModelFormat.Checkpoint)
    base: Literal[BaseModelType.Anima] = Field(default=BaseModelType.Anima)
    default_settings: ControlAdapterDefaultSettings | None = Field(None)
    cond_in_channels: int | None = Field(
        default=None,
        description="Number of conditioning image channels (3 = RGB control image, 4 = RGB + inpaint mask). None for "
        "models installed before this field was recorded.",
    )

    @classmethod
    def from_model_on_disk(cls, mod: ModelOnDisk, override_fields: dict[str, Any]) -> Self:
        raise_if_not_file(mod)

        raise_for_override_fields(cls, override_fields)

        cls._validate_looks_like_anima_lllite(mod)

        args = dict(override_fields)
        if "cond_in_channels" not in args:
            args["cond_in_channels"] = cls._get_cond_in_channels(mod)
        return cls(**args)

    @classmethod
    def _get_cond_in_channels(cls, mod: ModelOnDisk) -> int:
        # Mirrors AnimaControlNetLLLite.from_state_dict: prefer the saved `lllite.*` hyperparam, falling back to
        # the conv1 weight shape (ch_half, cond_in_channels, 4, 4).
        meta_value = mod.metadata().get("lllite.cond_in_channels")
        if meta_value is not None:
            return int(meta_value)
        conv1_weight = mod.load_state_dict().get("lllite_conditioning1.conv1.weight")
        if conv1_weight is None:
            raise NotAMatchError("state dict has Anima ControlNet-LLLite keys but no lllite_conditioning1.conv1.weight")
        return int(conv1_weight.shape[1])

    @classmethod
    def _validate_looks_like_anima_lllite(cls, mod: ModelOnDisk) -> None:
        state_dict = mod.load_state_dict()
        if not _has_anima_lllite_keys(state_dict):
            raise NotAMatchError("state dict does not look like an Anima ControlNet-LLLite model")
