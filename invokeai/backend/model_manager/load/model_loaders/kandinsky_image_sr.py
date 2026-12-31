"""Loaders for Kandinsky ImageSR 2.0.

- Diffusers folder: `transformer` (the vendored baked transformer) and `vae` (the FLUX.1 `AutoencoderKL`). The
  generic loader cannot resolve the transformer: `model_index.json` names kandinskylab's own package for it.
- GGUF, INT8 ConvRot and FP8 single files: the transformer only, built from the config the file embeds
  (`kandinsky_image_sr/checkpoint.py`). Their VAE is a separately installed FLUX.1 VAE.

The transformer is held in bf16, except the modules its class keeps in float32 (the output modulation and the
time and cross-attention tables), as diffusers' `_keep_in_fp32_modules` does for the folder: the baked forward runs
only under bf16 autocast, so no other dtype would run.
"""

from collections.abc import Callable
from pathlib import Path
from typing import Any, Optional, TypeVar

import gguf
import torch
from diffusers import AutoencoderKL

from invokeai.backend.kandinsky_image_sr.checkpoint import (
    build_empty_transformer,
    check_marked_layer,
    keeps_float32,
    translate_table_layout,
)
from invokeai.backend.kandinsky_image_sr.transformer import KandinskyImageSRBakedTransformer3DModel
from invokeai.backend.model_manager.configs.factory import AnyModelConfig
from invokeai.backend.model_manager.configs.kandinsky_image_sr import (
    KandinskyImageSR_Checkpoint_Config,
    KandinskyImageSR_Diffusers_Config,
    KandinskyImageSR_GGUF_Config,
    raise_for_unloadable_transformer_file,
    raise_for_unloadable_transformer_folder,
    raise_for_unloadable_vae_folder,
)
from invokeai.backend.model_manager.load.load_default import ModelLoader, _model_declared_skip_patterns
from invokeai.backend.model_manager.load.model_loader_registry import ModelLoaderRegistry
from invokeai.backend.model_manager.model_on_disk import ModelOnDisk
from invokeai.backend.model_manager.taxonomy import AnyModel, BaseModelType, ModelFormat, ModelType, SubModelType
from invokeai.backend.quantization.fp8_scaled import (
    attach_fp8_scales,
    cast_state_dict,
    dequantize_fp8_scaled,
    extract_comfy_quant_hints,
    extract_fp8_scaled_layers,
    load_safetensors_checkpoint,
    parse_quantization_metadata,
    safetensors_backend,
    split_fp8_scaled_layers,
    strip_layer_path_prefix,
    warn_on_unattached_scales,
)
from invokeai.backend.quantization.gguf.ggml_tensor import HOST_DEQUANT_PEAK_COPIES, GGMLTensor
from invokeai.backend.quantization.gguf.loaders import UNQUANTIZED_GGML_TYPES, gguf_sd_loader, unpack_ggml_at_load
from invokeai.backend.quantization.int8_convrot import (
    dequantize_convrot_host_bytes,
    dequantize_convrot_weight,
    extract_int8_convrot_markers,
    install_int8_convrot_layers,
    int8_precision_hints,
)
from invokeai.backend.quantization.load_plan import reserve_for_load
from invokeai.backend.util.devices import TorchDevice
from invokeai.backend.util.ram import HostMemoryReserver

_ARCHITECTURE = "Kandinsky ImageSR"
_T = TypeVar("_T")


class _KandinskyImageSRLoader(ModelLoader):
    """The dtype policy shared by every layout: the transformer in bf16, a VAE in the configured dtype but float16."""

    def _select_model_dtype(
        self, config: AnyModelConfig, submodel_type: Optional[SubModelType], device: torch.device
    ) -> torch.dtype:
        if submodel_type is SubModelType.VAE:
            return TorchDevice.dtype_avoiding_float16(self._torch_dtype, device)
        return torch.bfloat16

    def _cache_key_variant(self, config: AnyModelConfig, submodel_type: Optional[SubModelType] = None) -> str:
        # The VAE's dtype depends on the device; only devices that build the same weights share a CPU copy.
        if submodel_type in self._fp8_checkpoint_submodels:
            # Kept in fp8 or folded into bf16, by what the device supports.
            return super()._cache_key_variant(config, submodel_type)
        return str(self._decision(config, submodel_type).dtype).removeprefix("torch.")


@ModelLoaderRegistry.register(base=BaseModelType.Any, type=ModelType.KandinskyImageSR, format=ModelFormat.Diffusers)
class KandinskyImageSRDiffusersLoader(_KandinskyImageSRLoader):
    """Loads the transformer or the VAE of a Kandinsky ImageSR Diffusers folder."""

    def _load_model(self, config: AnyModelConfig, submodel_type: Optional[SubModelType] = None) -> AnyModel:
        if not isinstance(config, KandinskyImageSR_Diffusers_Config):
            raise ValueError(f"Unexpected config type {type(config).__name__} for the Kandinsky ImageSR loader.")
        model_path = Path(config.path)
        dtype = self._decision(config, submodel_type).dtype
        match submodel_type:
            case SubModelType.Transformer:
                # Files change after install, and `from_pretrained` neither fails on a missing table (a persistent
                # buffer, left at zeros), nor on a tensor a shard holds beyond what the index assigns to it, nor on
                # integer codes, which it casts.
                _raise_if_changed(model_path / "transformer", model_path, raise_for_unloadable_transformer_folder)
                return KandinskyImageSRBakedTransformer3DModel.from_pretrained(
                    model_path / "transformer", torch_dtype=dtype, local_files_only=True
                )
            case SubModelType.VAE:
                if not (model_path / "vae").is_dir():
                    raise ValueError(
                        f"{config.name} has no vae folder. Connect a FLUX.1 VAE to the Kandinsky ImageSR Upscale node."
                    )
                _raise_if_changed(model_path / "vae", model_path, raise_for_unloadable_vae_folder)
                return AutoencoderKL.from_pretrained(model_path / "vae", torch_dtype=dtype, local_files_only=True)
            case _:
                raise ValueError(
                    f"A Kandinsky ImageSR model has a transformer and a VAE, not {submodel_type!r}. Load one of those."
                )


@ModelLoaderRegistry.register(base=BaseModelType.Any, type=ModelType.KandinskyImageSR, format=ModelFormat.GGUFQuantized)
class KandinskyImageSRGGUFLoader(_KandinskyImageSRLoader):
    """Loads a GGUF Kandinsky ImageSR transformer. Its quantized block Linears stay packed and dequantize per
    forward; every other tensor is unpacked at load."""

    _default_submodel_type = SubModelType.Transformer

    def _load_model(self, config: AnyModelConfig, submodel_type: Optional[SubModelType] = None) -> AnyModel:
        if not isinstance(config, KandinskyImageSR_GGUF_Config):
            raise ValueError(f"Unexpected config type {type(config).__name__} for the Kandinsky ImageSR GGUF loader.")
        _raise_unless_transformer(submodel_type)
        model_path = Path(config.path)
        model_config = _raise_if_changed(model_path, model_path, raise_for_unloadable_transformer_file)
        sd = gguf_sd_loader(model_path, compute_dtype=torch.bfloat16)
        model = build_empty_transformer(model_config, sd.keys())
        # Decoded to float32 before the unpack below, which would round them through bf16. F32 comes back as a view;
        # anything else allocates its result, a quantized type with the kernels' temporaries beside it. The room is
        # asked before that allocation.
        to_decode = [key for key in sd if keeps_float32(key) and isinstance(sd[key], GGMLTensor)]
        results = transient = 0
        for key in to_decode:
            value = sd[key]
            qtype = value._ggml_quantization_type
            if qtype is gguf.GGMLQuantizationType.F32:
                continue
            output = value.tensor_shape.numel() * 4
            results += output
            if qtype not in UNQUANTIZED_GGML_TYPES:
                transient = max(transient, HOST_DEQUANT_PEAK_COPIES * output)
        if results:
            self._ram_cache.memory_manager.admit_construction(0, host_bytes_needed=results + transient)
        for key in to_decode:
            sd[key] = sd[key].get_dequantized_tensor(torch.float32)
        unpack_ggml_at_load(
            sd, model, _model_declared_skip_patterns(model), self._ram_cache.memory_manager.admit_construction
        )
        model.load_state_dict(sd, strict=True, assign=True)
        return model


@ModelLoaderRegistry.register(base=BaseModelType.Any, type=ModelType.KandinskyImageSR, format=ModelFormat.Checkpoint)
class KandinskyImageSRCheckpointLoader(_KandinskyImageSRLoader):
    """Loads a single-file Kandinsky ImageSR transformer: the INT8 ConvRot build keeps its block Linears in int8 as
    `Int8ConvrotLinear`, the FP8 build keeps them in float8 with their scales; dense tensors take the transformer's
    dtypes."""

    _default_submodel_type = SubModelType.Transformer
    # The FP8 build is a standalone model whose type has no FP8 Storage setting, so it is kept in fp8 as the
    # standalone encoders are: whenever the device supports fp8 storage, folded into bf16 otherwise. The build
    # exists to halve the memory, and every layer carries `full_precision_matrix_mult`, so the fp8 matmul would
    # not run faster on it. Both flags only act on fp8 weights; the INT8 build's are unchanged.
    _fp8_checkpoint_submodels = frozenset({SubModelType.Transformer})
    _encoder_fp8_storage = True
    # The file is read through a mapping unless it holds float8 weights, which the size estimate has to know to admit
    # the mapping's commit cost on integrated CUDA under Windows.
    _safetensors_readers = {SubModelType.Transformer: "auto"}

    def _load_model(self, config: AnyModelConfig, submodel_type: Optional[SubModelType] = None) -> AnyModel:
        if not isinstance(config, KandinskyImageSR_Checkpoint_Config):
            raise ValueError(
                f"Unexpected config type {type(config).__name__} for the Kandinsky ImageSR single-file loader."
            )
        _raise_unless_transformer(submodel_type)
        model_path = Path(config.path)
        model_config = _raise_if_changed(model_path, model_path, raise_for_unloadable_transformer_file)
        if model_config["baked_out_modulation"]:
            # Only the table layout bakes the output modulation.
            return self._load_table_layout(config, model_path, model_config)
        source_tensors_mapped = safetensors_backend(model_path) == "mmap"
        metadata: dict[str, str] = {}
        sd = load_safetensors_checkpoint(model_path, metadata_out=metadata)
        model = build_empty_transformer(model_config, sd.keys())
        # A layer is marked by its `comfy_quant` marker only; the header can add that it needs full precision. The
        # header names layers in its producer's scheme, which may carry a checkpoint prefix the tensors do not.
        markers = extract_int8_convrot_markers(
            sd,
            header_layers=strip_layer_path_prefix(int8_precision_hints(parse_quantization_metadata(metadata))),
            allow_header_only=False,
        )
        # `install_int8_convrot_layers` casts every dense tensor to bf16; these keep their float32. That includes a
        # marked layer of those modules (the published build leaves them dense, a repack may not): decoded to float32
        # here, since the install would widen it to bf16.
        for layer in [layer for layer in markers if keeps_float32(f"{layer}.weight")]:
            _decode_to_float32(sd, layer, markers.pop(layer), self._ram_cache.memory_manager.admit_construction)
        float32 = {key: sd.pop(key) for key in [key for key in sd if keeps_float32(key)]}
        install_int8_convrot_layers(
            model,
            sd,
            markers,
            torch.bfloat16,
            architecture=_ARCHITECTURE,
            reserve=self._ram_cache.memory_manager.admit_construction,
            skip_patterns=_model_declared_skip_patterns(model),
            extra_reserved_bytes=sum(tensor.nelement() * 4 for tensor in float32.values()),
            source_tensors_mapped=source_tensors_mapped,
        )
        sd.update({key: tensor.to(torch.float32) for key, tensor in float32.items()})
        model.load_state_dict(sd, strict=True, assign=True)
        return model

    def _load_table_layout(
        self, config: KandinskyImageSR_Checkpoint_Config, model_path: Path, model_config: dict[str, Any]
    ) -> AnyModel:
        """The FP8 file: its tensors under the transformer's names, the scaled layers kept in float8 where the
        device supports it and folded into bf16 otherwise."""
        sd = translate_table_layout(load_safetensors_checkpoint(model_path), model_config)
        model = build_empty_transformer(model_config, sd.keys())
        fp8_layers = extract_fp8_scaled_layers(sd, layer_hints=extract_comfy_quant_hints(sd))
        # Already float32 in the file, and the cast below would round them through bf16.
        float32 = {key: sd.pop(key) for key in [key for key in sd if keeps_float32(key)]}
        float32_bytes = sum(tensor.nelement() * 4 for tensor in float32.values())
        scaled = len(fp8_layers)
        keep_fp8 = self._keep_fp8_weights(config, SubModelType.Transformer)
        skip_patterns = _model_declared_skip_patterns(model)

        def reserve(cache_bytes: int, /, *, host_bytes_needed: int) -> Any:
            # The tables are out of `sd` by now. They stay resident at float32, so the cache counts them, but they
            # are already read and take no new host room, as with the INT8 build's `extra_reserved_bytes`.
            return self._ram_cache.memory_manager.admit_construction(
                cache_bytes + float32_bytes, host_bytes_needed=host_bytes_needed
            )

        reserve_for_load(
            reserve,
            sd,
            torch.bfloat16,
            keep_fp8=keep_fp8,
            model=model,
            skip_patterns=skip_patterns,
            fp8_layers=fp8_layers,
            nvfp4_payloads={},
        )
        if not keep_fp8:
            dequantize_fp8_scaled(sd, fp8_layers, torch.bfloat16)
            fp8_layers = {}
        fp8_layers = split_fp8_scaled_layers(sd, fp8_layers, torch.bfloat16, model=model, skip_patterns=skip_patterns)
        cast_state_dict(sd, torch.bfloat16, keep_fp8=keep_fp8, model=model, skip_patterns=skip_patterns)
        sd.update({key: tensor.to(torch.float32) for key, tensor in float32.items()})
        model.load_state_dict(sd, strict=True, assign=True)
        attached = attach_fp8_scales(model, fp8_layers)
        warn_on_unattached_scales(self._logger, _ARCHITECTURE, attached, fp8_layers)
        if attached:
            on_tensor_cores = 0
            if self._decision(config, SubModelType.Transformer).fp8_compute:
                # With fp8_compute, `CustomLinear` multiplies in fp8 the layers no full-precision hint holds back.
                on_tensor_cores = sum(
                    getattr(module, "_fp8_full_precision_matmul", True) is False for module in model.modules()
                )
            self._logger.info(
                f"{_ARCHITECTURE}: kept {attached} layer(s) in fp8: {on_tensor_cores} on the fp8 tensor cores, "
                f"{attached - on_tensor_cores} dequantized per forward"
            )
        elif scaled:
            self._logger.info(f"{_ARCHITECTURE}: folded {scaled} fp8 layer(s) into bf16 (this device cannot store fp8)")
        return model


def _raise_if_changed(what: Path, model_path: Path, check: Callable[[ModelOnDisk], _T]) -> _T:
    """Run identification's `check` again before anything is read or cast, as files change after install. A read error
    is not a change, so an `OSError` propagates as itself."""
    try:
        return check(ModelOnDisk(model_path))
    except ValueError as e:
        raise ValueError(
            f"{what} no longer matches what was installed as a Kandinsky ImageSR model: {e}. "
            "Reinstall or re-download the model."
        ) from None


def _decode_to_float32(sd: dict[str, torch.Tensor], layer: str, marker: dict, admit: HostMemoryReserver) -> None:
    """Replace the marked layer's int8 weight and scale in `sd` by its decoded float32 weight. The decode's peak is
    admitted first: the weight it leaves is already counted by the caller, as the cache entry's reserved bytes."""
    weight, scale = sd.pop(f"{layer}.weight"), sd.pop(f"{layer}.weight_scale")
    layout = check_marked_layer(layer, marker, weight, scale)
    admit(0, host_bytes_needed=dequantize_convrot_host_bytes(weight, scale, layout, torch.float32))
    sd[f"{layer}.weight"] = dequantize_convrot_weight(
        weight, scale, layout.convrot, torch.float32, layout.group_size, packed_int4=layout.packed_int4
    )


def _raise_unless_transformer(submodel_type: Optional[SubModelType]) -> None:
    if submodel_type not in (None, SubModelType.Transformer):
        raise ValueError(
            f"A single-file Kandinsky ImageSR model holds only the transformer, not {submodel_type!r}; "
            "its VAE is a separately installed FLUX.1 VAE."
        )
