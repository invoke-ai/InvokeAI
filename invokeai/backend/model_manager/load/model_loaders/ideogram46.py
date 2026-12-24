"""Model loading for Ideogram 4.6 dev in InvokeAI.

The transformer is diffusers' ``Ideogram46Transformer2DModel`` in every format. Only the bf16 folder stores it in that
model's own key layout; the nf4 and fp8 folders and both ComfyUI single files keep Ideogram's original one (fused
``attention.qkv``), which ``ideogram46.state_dict`` converts, side channel included. Text encoder, tokenizer and VAE of
a diffusers folder load as Ideogram 4's do: through InvokeAI's own nf4 and fp8 layers, never through the
bitsandbytes integration of transformers, because the model cache can only move InvokeAI's own layers between devices.
"""

import json
from pathlib import Path
from typing import Any, Optional

import accelerate
import torch

from invokeai.app.util.path_safety import is_plain_filename
from invokeai.backend.ideogram46.state_dict import (
    convert_ideogram46_layer_paths,
    convert_ideogram46_state_dict,
    ideogram46_config_from_state_dict,
)
from invokeai.backend.model_manager.configs.factory import AnyModelConfig
from invokeai.backend.model_manager.configs.main import (
    Main_Checkpoint_Ideogram46_Config,
    Main_Diffusers_Ideogram46_Config,
)
from invokeai.backend.model_manager.load.load_default import ModelLoader, _model_declared_skip_patterns
from invokeai.backend.model_manager.load.model_loader_registry import ModelLoaderRegistry
from invokeai.backend.model_manager.load.model_loaders.ideogram4 import Ideogram4DiffusersModel
from invokeai.backend.model_manager.taxonomy import AnyModel, BaseModelType, ModelFormat, ModelType, SubModelType
from invokeai.backend.quantization.fp8_scaled import (
    full_precision_hints_respected,
    load_safetensors_checkpoint,
    parse_quantization_metadata,
    read_safetensors_metadata,
    reject_quantized_side_channel,
    safetensors_backend,
)
from invokeai.backend.quantization.int8_convrot import reject_int8_layers_a_plain_fold_cannot_decode
from invokeai.backend.quantization.single_file_checkpoint import KeyConversion, SingleFileCheckpoint
from invokeai.backend.util.devices import TorchDevice
from invokeai.backend.util.ram import state_dict_cast_bytes
from invokeai.backend.util.state_dict_loading import load_state_dict_ignoring_extras


def _cast_keeping_rope_float32(model: torch.nn.Module, dtype: torch.dtype) -> torch.nn.Module:
    """``model.to(dtype)`` that leaves the MRoPE frequencies in float32.

    ``rotary_emb.inv_freq`` is a non-persistent buffer, so no checkpoint carries it and a cast would round it. In bf16
    that moves the angles at the image positions (65536 and up) by radians. Weights are cast; the buffer is put back.
    """
    inv_freq = model.rotary_emb.inv_freq.detach().clone()  # type: ignore[union-attr]
    # `Module.to`, not the diffusers mixin's: that one logs a "kept in float32" warning for the empty list on every call.
    torch.nn.Module.to(model, dtype)
    model.rotary_emb.inv_freq = inv_freq  # type: ignore[union-attr]
    return model


def _cast_dense_to_compute_dtype(model: torch.nn.Module, dtype: torch.dtype) -> None:
    """Puts the floating tensors a quantized build stores densely (norms, biases, embeddings, bf16 `adaln_modulation`
    Linears) in the dtype the quantized layers compute in. The file stores them in bf16; with float16 or float32 compute
    the first matmul would meet mixed dtypes. Packed payloads are integers and stay; the MRoPE table stays float32.
    """
    for module in model.modules():
        for parameter in module._parameters.values():
            if parameter is not None and parameter.is_floating_point() and parameter.dtype != dtype:
                parameter.data = parameter.data.to(dtype)
        for name, buffer in module._buffers.items():
            if buffer is not None and buffer.is_floating_point() and buffer.dtype != dtype and name != "inv_freq":
                module._buffers[name] = buffer.to(dtype)


def _read_transformer_state_dict(folder: Path) -> dict[str, torch.Tensor]:
    """The folder's (possibly sharded) transformer weights, read by the reader the single-file loaders use.

    ``load_safetensors_checkpoint`` maps a dense shard and reads an fp8 one with ``pread``, so a bf16 folder's 17 GiB is
    not copied into process memory before ``admit_construction`` below has been asked about it: the loader base class
    made room for the folder's size before ``_load_model`` ran, and the mapped pages are what that room is for.
    """
    index = folder / "diffusion_pytorch_model.safetensors.index.json"
    if index.exists():
        names = json.loads(index.read_text(encoding="utf-8"))["weight_map"].values()
        # The index is a file on disk like any other; a name that is not a bare filename would read outside the folder.
        for name in names:
            if not isinstance(name, str) or not is_plain_filename(name):
                raise ValueError(f"{index} names {name!r} as a shard, which is not a file in {folder}.")
        shards = sorted(set(names))
    else:
        shards = ["diffusion_pytorch_model.safetensors"]
    state_dict: dict[str, torch.Tensor] = {}
    for shard in shards:
        state_dict.update(load_safetensors_checkpoint(folder / shard))
    return state_dict


def _build_transformer(config: dict[str, Any]) -> torch.nn.Module:
    from diffusers import Ideogram46Transformer2DModel

    return Ideogram46Transformer2DModel.from_config(config)


@ModelLoaderRegistry.register(
    base=BaseModelType.Ideogram46,
    type=ModelType.Main,
    format=ModelFormat.Diffusers,
)
class Ideogram46DiffusersModel(Ideogram4DiffusersModel):
    """Loads Ideogram 4.6 main models (bf16, nf4, fp8) from a diffusers pipeline folder.

    Every submodel is built in `choose_bfloat16_safe_dtype`'s dtype, which `_bfloat16_safe` tells the cache key and the
    load decision too: left at the session dtype, an fp16 session keyed the weights it builds in bf16 as float16.

    The text encoder and the tokenizer are Ideogram 4's (same Qwen3-VL 8B, same nf4/fp8 layouts), so those load through
    the parent's methods; the transformer and the VAE are 4.6's own.
    """

    _bfloat16_safe = True

    def _load_model(self, config: AnyModelConfig, submodel_type: Optional[SubModelType] = None) -> AnyModel:
        if not isinstance(config, Main_Diffusers_Ideogram46_Config):
            raise ValueError(f"Expected Main_Diffusers_Ideogram46_Config, got {type(config).__name__}.")
        if submodel_type is None:
            raise Exception("A submodel type must be provided when loading Ideogram 4.6 main pipelines.")

        model_path = Path(config.path)
        match submodel_type:
            case SubModelType.Transformer:
                return self._load_one_transformer(model_path / "transformer", config)
            case SubModelType.TextEncoder:
                return self._load_text_encoder(model_path)
            case SubModelType.Tokenizer:
                from transformers import AutoTokenizer

                return AutoTokenizer.from_pretrained(model_path / "tokenizer", local_files_only=True)
            case SubModelType.VAE:
                return self._load_vae(model_path)
        raise ValueError(
            f"Unsupported submodel for Ideogram 4.6: {submodel_type.value}. "
            "Supported: Transformer, TextEncoder, Tokenizer, VAE."
        )

    def _load_one_transformer(self, folder: Path, config: AnyModelConfig) -> torch.nn.Module:
        """The folder's transformer in whichever build it holds.

        FP8 Storage applies to the bf16 build, as to the single file. The fp8 and nf4 builds are quantized already: the
        fp8 one keeps `Fp8Linear` whatever the record says (casting it again would drop its scales), and casting the nf4
        payload would corrupt it. A record that asks for the setting on one of them is told so; identification does not
        set it there by itself.
        """
        from diffusers import Ideogram46Transformer2DModel

        from invokeai.backend.ideogram4.quantized_loading import (
            is_bnb4bit_state_dict,
            is_fp8_state_dict,
            load_fp8_state_dict,
            reject_scale_spellings_this_path_drops,
            swap_linears_to_fp8,
        )

        target_device = TorchDevice.choose_torch_device()
        compute_dtype = TorchDevice.choose_bfloat16_safe_dtype(target_device)
        model_config = Ideogram46Transformer2DModel.load_config(str(folder))

        sd = _read_transformer_state_dict(folder)
        # Before admission can evict other models for a load that cannot finish; see the Ideogram 4 loader.
        reject_int8_layers_a_plain_fold_cannot_decode(sd, f"Ideogram 4.6 transformer {folder.name}")
        reject_scale_spellings_this_path_drops(sd, f"Ideogram 4.6 transformer {folder.name}")
        sd = convert_ideogram46_state_dict(sd)

        if is_bnb4bit_state_dict(sd):
            reserved_bytes = sum(t.nelement() * t.element_size() for t in sd.values())
            # Already packed: assign=True does not create another host copy.
            # Packed payloads are assigned as they are; the dense tensors are copied into the compute dtype after.
            self._ram_cache.memory_manager.admit_construction(
                reserved_bytes, host_bytes_needed=_nf4_dense_cast_bytes(sd, compute_dtype)
            )
            from invokeai.backend.quantization.bnb_nf4 import quantize_model_nf4

            with accelerate.init_empty_weights():
                model = _build_transformer(model_config)
                # `adaln_modulation` is the one Linear the build keeps in bf16: convert what the file quantized.
                dense = {
                    name
                    for name, module in model.named_modules()
                    if isinstance(module, torch.nn.Linear) and f"{name}.weight.absmax" not in sd
                }
                model = quantize_model_nf4(model, modules_to_not_convert=dense, compute_dtype=compute_dtype)
            load_state_dict_ignoring_extras(model, sd, source="Ideogram 4.6 nf4 transformer", assign=True)
            _cast_dense_to_compute_dtype(model, compute_dtype)
            self._note_fp8_storage_skipped(config)
            return model

        if is_fp8_state_dict(sd):
            reserved_bytes = sum(t.nelement() * t.element_size() for t in sd.values())
            additional_bytes = _fp8_dense_cast_bytes(sd, compute_dtype)
            raw_fp8 = [
                key
                for key, tensor in sd.items()
                if tensor.dtype == torch.float8_e4m3fn and not (key.endswith(".weight") and f"{key}_scale" in sd)
            ]
            additional_bytes += sum(sd[key].nelement() * compute_dtype.itemsize for key in raw_fp8)
            self._ram_cache.memory_manager.admit_construction(reserved_bytes, host_bytes_needed=additional_bytes)
            with accelerate.init_empty_weights():
                model = _cast_keeping_rope_float32(_build_transformer(model_config), compute_dtype)
            with accelerate.init_empty_weights(include_buffers=True):
                swap_linears_to_fp8(model, sd, compute_dtype=compute_dtype)
            for key in raw_fp8:
                sd[key] = sd[key].to(dtype=compute_dtype)
            load_fp8_state_dict(model, sd, device=torch.device("cpu"), dtype=compute_dtype, assign=True)
            model.eval()
            self._note_fp8_storage_skipped(config)
            return model

        reserved_bytes = sum(t.nelement() * t.element_size() for t in sd.values())
        _, additional_bytes = state_dict_cast_bytes(sd, compute_dtype, in_place=False)
        self._ram_cache.memory_manager.admit_construction(reserved_bytes, host_bytes_needed=additional_bytes)
        with accelerate.init_empty_weights():
            model = _build_transformer(model_config)
        load_state_dict_ignoring_extras(model, sd, source="Ideogram 4.6 transformer", assign=True)
        model = _cast_keeping_rope_float32(model, compute_dtype)
        return self._apply_fp8_layerwise_casting(model, config, SubModelType.Transformer)

    def _note_fp8_storage_skipped(self, config: AnyModelConfig) -> None:
        if self._should_use_fp8(config, SubModelType.Transformer):
            self._logger.info(
                f"FP8 Storage skipped for {config.name} - this quantized build keeps its quantized layers as stored "
                "and its other layers in the precision the build chose."
            )

    def _load_vae(self, model_path: Path) -> AnyModel:
        from diffusers import AutoencoderKLFlux2
        from safetensors.torch import load_file

        dtype = TorchDevice.choose_bfloat16_safe_dtype(TorchDevice.choose_torch_device())
        folder = model_path / "vae"
        reject_quantized_side_channel(load_file(folder / "diffusion_pytorch_model.safetensors"), "Ideogram 4.6 VAE")
        return AutoencoderKLFlux2.from_pretrained(folder, torch_dtype=dtype, local_files_only=True)


_NF4_QUANT_STATE_MARKERS = (".absmax", ".quant_map", ".nested_")


def _nf4_dense_cast_bytes(sd: dict[str, torch.Tensor], compute_dtype: torch.dtype) -> int:
    """The host copies `_cast_dense_to_compute_dtype` makes: every floating tensor that is a parameter (not a
    quantization state) and not in the compute dtype already."""
    return sum(
        tensor.nelement() * compute_dtype.itemsize
        for key, tensor in sd.items()
        if tensor.is_floating_point()
        and tensor.dtype != compute_dtype
        and not any(marker in key for marker in _NF4_QUANT_STATE_MARKERS)
    )


def _fp8_dense_cast_bytes(sd: dict[str, torch.Tensor], compute_dtype: torch.dtype) -> int:
    return sum(
        tensor.nelement() * (torch.float32.itemsize if key.endswith(".weight_scale") else compute_dtype.itemsize)
        for key, tensor in sd.items()
        if tensor.is_floating_point()
        and tensor.dtype != torch.float8_e4m3fn
        and tensor.dtype != (torch.float32 if key.endswith(".weight_scale") else compute_dtype)
    )


@ModelLoaderRegistry.register(base=BaseModelType.Ideogram46, type=ModelType.Main, format=ModelFormat.Checkpoint)
class Ideogram46CheckpointModel(ModelLoader):
    """Loads Ideogram 4.6's transformer from a single file (ComfyUI's layout or diffusers').

    Same storage schemes as Ideogram 4's single files -- plain bf16/fp16, ComfyUI scaled fp8, ComfyUI
    ``int8_tensorwise`` + ``convrot`` (kept in ``Int8ConvrotLinear``, dequantized per forward) -- on diffusers'
    transformer. nvfp4 is refused at identification.
    """

    _safetensors_readers = {SubModelType.Transformer: "auto"}
    _fp8_checkpoint_submodels = frozenset({SubModelType.Transformer})

    def _load_model(self, config: AnyModelConfig, submodel_type: Optional[SubModelType] = None) -> AnyModel:
        if not isinstance(config, Main_Checkpoint_Ideogram46_Config):
            raise ValueError(f"Expected Main_Checkpoint_Ideogram46_Config, got {type(config).__name__}.")
        if submodel_type is not SubModelType.Transformer:
            raise ValueError(
                "A single-file Ideogram 4.6 checkpoint holds only a transformer; "
                f"'{submodel_type.value if submodel_type else 'None'}' is not in it. Select a standalone "
                "Qwen3-VL 8B encoder and VAE on the model loader node, or install the diffusers pipeline."
            )

        model_path = Path(config.path)
        source_tensors_mapped = safetensors_backend(model_path) == "mmap"
        _keep, model_dtype = self._storage_format(config, SubModelType.Transformer)

        sd: dict[str, torch.Tensor] = load_safetensors_checkpoint(model_path)
        checkpoint = SingleFileCheckpoint.recover(
            sd,
            what="Ideogram 4.6",
            header_layers=parse_quantization_metadata(read_safetensors_metadata(model_path, self._logger)),
            int8_in_header=False,
            int8=True,
            accept_int4=False,
            nvfp4=False,
            scaled_fp8=True,
            convert=KeyConversion(
                state_dict=_convert_with_side_channel,
                layers=convert_ideogram46_layer_paths,
                payloads=None,
            ),
            reserve=self._ram_cache.memory_manager.admit_construction,
        )
        keep_fp8 = self._keep_fp8_weights(config, SubModelType.Transformer)

        # Hyperparameters from the weights: a finetune that changes the depth would otherwise fill the first blocks.
        with accelerate.init_empty_weights():
            model = _build_transformer(ideogram46_config_from_state_dict(checkpoint.state_dict))

        installed = checkpoint.install(
            model,
            model_dtype,
            keep_fp8=keep_fp8,
            reserve=self._ram_cache.memory_manager.admit_construction,
            # Strict: the released files are key-for-key this model once converted.
            load=lambda state_dict: model.load_state_dict(state_dict, strict=True, assign=True),
            logger=self._logger,
            skip_patterns=_model_declared_skip_patterns(model),
            source_tensors_mapped=source_tensors_mapped,
        )

        if installed.int8_marked:
            self._logger.info(
                f"Ideogram 4.6: kept {len(installed.int8_layers)} layer(s) in int8 (int8_tensorwise checkpoint, "
                "dequantized per forward)"
            )
            return model

        fp8_layers = installed.fp8_layers
        if fp8_layers:
            self._logger.info(
                f"Ideogram 4.6: kept {installed.fp8_attached} layer(s) in fp8 (scaled fp8 checkpoint, kept for "
                f"{self._fp8_kept_reason()})"
            )
            marked = sum(1 for layer in fp8_layers.values() if layer.full_precision_matmul)
            if marked and self._uses_fp8_compute(self._torch_device) and not full_precision_hints_respected():
                self._logger.info(
                    f"Ideogram 4.6: ignoring the full_precision_matrix_mult marker on {marked} layer(s) "
                    "(fp8_compute_full_precision_hints=false)."
                )
            # Already fp8: the layerwise-casting path would restore the compute dtype without applying the scale.
            return model

        return self._apply_fp8_layerwise_casting(model, config, SubModelType.Transformer)


def _convert_with_side_channel(sd: dict[str, Any]) -> dict[str, Any]:
    return convert_ideogram46_state_dict(sd)
