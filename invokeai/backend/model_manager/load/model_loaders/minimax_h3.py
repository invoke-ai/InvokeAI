"""Loader registrations for MiniMax H3 (Hailuo 3.0) audio-video generation models.

Covers the Modular Diffusers folder (the layout at the root of the ``MiniMaxAI/MiniMax-H3`` HF repo)
and single-file transformers and text encoders. The model classes are diffusers' own. The folder
loader dispatches submodels explicitly instead of subclassing ``GenericDiffusersLoader``: dtypes,
class patches and missing-weight messages differ per submodel.

Submodel map of the folder (subfolder == ``SubModelType`` value):
- ``transformer``  -> ``MiniMaxH3Transformer3DModel`` (33B DiT, bf16)
- ``text_encoder`` -> ``transformers.Qwen3VLForConditionalGeneration`` (Qwen3-VL-32B, bf16; H3
  conditions on layer-50 hidden states and never uses the LM head, but the checkpoint is the full
  model per the repo's modular_model_index.json)
- ``tokenizer``    -> ``AutoTokenizer`` (Qwen2TokenizerFast)
- ``processor``    -> ``AutoProcessor`` (Qwen3VLProcessor; needed even for text-only encoding,
  which uses its multimodal token-type ids)
- ``vae``          -> ``AutoencoderKLMiniMaxH3`` (video VAE, fp32)
- ``audio_vae``    -> ``AutoencoderKLMiniMaxH3Audio`` (kept fp32: it is ~0.6 GB and
  half-precision artifacts in decoded audio are audible)

The two ``MiniMaxH3Scheduler`` instances (video shift 12.0, audio shift 3.0) are constructed
directly by the denoise invocation - they are stateless configs, not loaded weights.
"""

from collections import Counter
from pathlib import Path
from typing import Any, Optional

import torch

from invokeai.backend.model_manager.configs.factory import AnyModelConfig
from invokeai.backend.model_manager.configs.main import (
    Main_Checkpoint_MiniMaxH3_Config,
    Main_Diffusers_MiniMaxH3_Config,
)
from invokeai.backend.model_manager.load.fp8_capability import Unimplemented
from invokeai.backend.model_manager.load.load_default import ModelLoader
from invokeai.backend.model_manager.load.model_loader_registry import ModelLoaderRegistry
from invokeai.backend.model_manager.load.model_loaders._single_file_guards import (
    reject_float8_weights,
    reject_formats_declared_in_the_header,
)
from invokeai.backend.model_manager.load.model_util import (
    TOKENIZER_RUNTIME_OVERHEAD_BYTES,
    TokenizerSizing,
)
from invokeai.backend.model_manager.taxonomy import (
    AnyModel,
    BaseModelType,
    ModelFormat,
    ModelType,
    SubModelType,
)
from invokeai.backend.model_manager.util.qwen3_vl import normalize_qwen3vl_rope_config
from invokeai.backend.util.devices import TorchDevice

_H3_SUPPORTED_NOTE = "Only unquantized and Comfy 'int8_tensorwise' (int8/int8-convrot) single files are supported."


def _reject_formats_declared_in_the_header(model_path: Path, what: str, logger: Any) -> dict[str, dict[str, Any]]:
    """H3's gate: only ``int8_tensorwise`` may be declared (see the shared guard for the rules)."""
    from invokeai.backend.quantization.int8_convrot import INT8_TENSORWISE_FORMAT

    return reject_formats_declared_in_the_header(model_path, what, logger, {INT8_TENSORWISE_FORMAT}, _H3_SUPPORTED_NOTE)


def _reject_float8_weights(sd: dict[str, Any], what: str, model_path: Path) -> None:
    """H3's undeclared-fp8 refusal (see the shared guard for why it exists)."""
    reject_float8_weights(sd, what, model_path, _H3_SUPPORTED_NOTE)


def _stream_dtype(sd: dict[str, torch.Tensor], quant_markers: dict[str, Any], fp32_modules: list[str]) -> torch.dtype:
    """The dtype of the packed sequence, which the forward takes from the text projection's weight.

    A quantized text projection is decoded, so the dtype is chosen here, from what would refuse any other: the
    dense linears of the token refiner, which reads the text projection's output first, and of the block stack.
    They need their input in their own dtype; the cache's wrappers would cast them on every forward instead.
    Norms return their input's dtype, block AdaLN modulation is cast to it (see stream_adaln), and
    quantized layers cast their bias to it, so none has a say; a float32 island casts its own input. With
    every such linear quantized nothing constrains it, and it is bfloat16, the width the working-memory estimate
    prices the dequantized weights at.
    """
    if "context_embedder" not in quant_markers:
        return sd["context_embedder.weight"].dtype
    stored: Counter[torch.dtype] = Counter()
    for key, tensor in sd.items():
        parts = key.split(".")
        if (
            parts[0] in ("token_refiner", "transformer_blocks")
            and tensor.dim() == 2
            and tensor.is_floating_point()
            and key.rsplit(".", 1)[0] not in quant_markers
            and "adaln_proj" not in parts
            and not any(module in parts for module in fp32_modules)
        ):
            stored[tensor.dtype] += tensor.nelement() * tensor.element_size()
    return max(stored, key=stored.__getitem__, default=torch.bfloat16)


def raise_if_no_weight_shards(submodel_path: Path, submodel_label: str, remedy: str) -> None:
    """Fail with an actionable message when a components-only (slim) install is asked for a
    submodel whose weights it does not carry.

    A slim MiniMax H3 install ships the shared components (tokenizer, processor, VAEs) plus bare
    config JSONs, so a generic from_pretrained() here would otherwise die on a cryptic
    missing-shard error deep inside diffusers/transformers. ``remedy`` says what to select instead.
    """
    if not any(any(submodel_path.glob(pattern)) for pattern in ("*.safetensors", "*.bin", "*.pth", "*.pt", "*.ckpt")):
        raise ValueError(
            f"This MiniMax H3 model folder has no {submodel_label} weights - it is a components-only "
            f"(slim) install. {remedy}"
        )


def _video_remedy(submodel_label: str) -> str:
    return (
        f"In the MiniMax H3 Model Loader, select a single-file {submodel_label} "
        "(for example the Comfy-Org int8 release) to use with it."
    )


def load_minimax_h3_text_submodel(
    submodel_type: SubModelType, submodel_path: Path, dtype: torch.dtype, *, no_weights_remedy: str
) -> AnyModel | None:
    """The Qwen3-VL text encoder, tokenizer and processor that MiniMax H3 (video) and MiniMax-H3-Image share.

    Both repos carry the same conditioner (the full 64-layer Qwen3-VL-32B; only layer 50's hidden state is used).
    Returns None for any other submodel type, which the calling loader owns. ``no_weights_remedy`` is the loader's
    wording for what to select instead when the text encoder folder holds no weights (a components-only install).
    """
    match submodel_type:
        case SubModelType.TextEncoder:
            raise_if_no_weight_shards(submodel_path, "text encoder", no_weights_remedy)

            from transformers import AutoConfig, Qwen3VLForConditionalGeneration

            te_config = normalize_qwen3vl_rope_config(AutoConfig.from_pretrained(submodel_path, local_files_only=True))
            return Qwen3VLForConditionalGeneration.from_pretrained(
                submodel_path,
                config=te_config,
                torch_dtype=dtype,
                low_cpu_mem_usage=True,
                local_files_only=True,
            )
        case SubModelType.Tokenizer:
            from transformers import AutoTokenizer

            return AutoTokenizer.from_pretrained(submodel_path, local_files_only=True)
        case SubModelType.Processor:
            from transformers import AutoProcessor

            return AutoProcessor.from_pretrained(submodel_path, local_files_only=True)
        case _:
            return None


@ModelLoaderRegistry.register(
    base=BaseModelType.MiniMaxH3,
    type=ModelType.Main,
    format=ModelFormat.Diffusers,
    fp8_storage=Unimplemented(
        "the transformer aligns its inputs with the dtype of `context_embedder` and the AdaLN projections "
        "(`get_parameter_dtype`), so an fp8 weight would turn those inputs into fp8 before the cast hook widens it"
    ),
)
class MiniMaxH3DiffusersModel(ModelLoader):
    """Loader for MiniMax H3 diffusers-format models (FL2VA)."""

    def _tokenizer_sizing(
        self, config: AnyModelConfig, model_path: Path, submodel_type: Optional[SubModelType]
    ) -> TokenizerSizing | None:
        if submodel_type in (SubModelType.Tokenizer, SubModelType.Processor):
            return TokenizerSizing(model_path / submodel_type.value, TOKENIZER_RUNTIME_OVERHEAD_BYTES)
        return super()._tokenizer_sizing(config, model_path, submodel_type)

    def _load_model(
        self,
        config: AnyModelConfig,
        submodel_type: Optional[SubModelType] = None,
    ) -> AnyModel:
        if not isinstance(config, Main_Diffusers_MiniMaxH3_Config):
            raise ValueError(f"Unexpected config type {type(config).__name__} for a MiniMax H3 loader.")
        if submodel_type is None:
            raise Exception("A submodel type must be provided when loading MiniMax H3 main models.")

        model_path = Path(config.path)
        submodel_path = model_path / submodel_type.value

        target_device = TorchDevice.choose_torch_device()
        dtype = TorchDevice.choose_bfloat16_safe_dtype(target_device)

        text_submodel = load_minimax_h3_text_submodel(
            submodel_type, submodel_path, dtype, no_weights_remedy=_video_remedy("text encoder")
        )
        if text_submodel is not None:
            return text_submodel

        match submodel_type:
            case SubModelType.Transformer:
                raise_if_no_weight_shards(submodel_path, "transformer", _video_remedy("transformer"))

                from diffusers import MiniMaxH3Transformer3DModel

                from invokeai.backend.minimax_h3.contiguous_attention import (
                    patch_minimax_h3_attention_contiguous_qkv,
                )

                # The attention kernel is ~2x slower on ROCm (and ~1.3x on CUDA) at video
                # sequence lengths when fed the processor's sequence-major Q/K/V layout; see
                # contiguous_attention for the measurements.
                patch_minimax_h3_attention_contiguous_qkv()
                return MiniMaxH3Transformer3DModel.from_pretrained(
                    submodel_path, torch_dtype=dtype, local_files_only=True
                )
            case SubModelType.VAE:
                from diffusers import AutoencoderKLMiniMaxH3

                from invokeai.backend.minimax_h3.rocm_causal_conv3d import patch_minimax_h3_causal_conv3d_for_rocm

                # The convolutional encoder hits MIOpen's Im3d2Col conv3d fallback on ROCm
                # (~48x, same failure as the Wan VAE); decompose to per-temporal-tap conv2d.
                # The ViT decoder is unaffected either way.
                patch_minimax_h3_causal_conv3d_for_rocm()
                # float32 whatever the compute dtype: the decode recipe is fp16 autocast over float32 weights, and
                # `_keep_in_fp32_modules` leaves the decoder's block stack out.
                return AutoencoderKLMiniMaxH3.from_pretrained(
                    submodel_path, torch_dtype=torch.float32, local_files_only=True
                )
            case SubModelType.AudioVAE:
                from diffusers import AutoencoderKLMiniMaxH3Audio

                return AutoencoderKLMiniMaxH3Audio.from_pretrained(
                    submodel_path, torch_dtype=torch.float32, local_files_only=True
                )
            case _:
                raise ValueError(f"Unsupported submodel type {submodel_type} for MiniMax H3 models.")


@ModelLoaderRegistry.register(
    base=BaseModelType.MiniMaxH3,
    type=ModelType.Main,
    format=ModelFormat.Checkpoint,
    fp8_storage=Unimplemented(
        "the same mixed-precision islands as the diffusers path, and the int8-convrot build additionally "
        "keeps packed int8 linears resident"
    ),
)
class MiniMaxH3CheckpointModel(ModelLoader):
    """Loader for MiniMax H3 single-file transformer checkpoints (bf16 or Comfy int8-convrot,
    full or AdaLN-pruned).

    The file holds ONLY the transformer. The modules in the model class's `_keep_in_fp32_modules`
    load float32 whatever the file stores, decoded if it quantizes them, as on the diffusers-folder
    path. The text projection and the full model's output AdaLN are decoded if quantized. Every other
    quantized linear keeps its int8 weight + per-channel scale resident
    (`Int8ConvrotLinear` dequantizes and derotates per forward call unless `int8_compute` covers the layer), and
    everything else, the block
    stack included, loads at the dtype stored in the file.
    """

    _safetensors_readers = {SubModelType.Transformer: "mmap"}

    def _load_model(
        self,
        config: AnyModelConfig,
        submodel_type: Optional[SubModelType] = None,
    ) -> AnyModel:
        if not isinstance(config, Main_Checkpoint_MiniMaxH3_Config):
            raise ValueError(f"Unexpected config type {type(config).__name__} for a MiniMax H3 checkpoint loader.")
        if submodel_type is not SubModelType.Transformer:
            raise ValueError(
                "MiniMax H3 single-file checkpoints contain only the transformer. Install the MiniMax H3 "
                "diffusers folder and select it as the main model; the single file can then be used as the "
                f"transformer override. Received: {submodel_type.value if submodel_type else 'None'}"
            )
        return self._load_transformer_from_singlefile(config)

    def _load_transformer_from_singlefile(self, config: Main_Checkpoint_MiniMaxH3_Config) -> AnyModel:
        import accelerate
        from diffusers import MiniMaxH3Transformer3DModel
        from safetensors.torch import load_file

        from invokeai.backend.minimax_h3.contiguous_attention import (
            patch_minimax_h3_attention_contiguous_qkv,
        )
        from invokeai.backend.minimax_h3.stream_adaln import replace_block_adaln
        from invokeai.backend.minimax_h3.transformer_minimax_h3_pruned import (
            MiniMaxH3PrunedTransformer3DModel,
            set_curve_modulation_dtype,
        )
        from invokeai.backend.model_manager.load.model_loaders.minimax_h3_state_dict_utils import (
            convert_minimax_h3_checkpoint_to_diffusers,
        )
        from invokeai.backend.quantization.int8_convrot import install_int8_convrot_layers, swap_in_int8_linears

        model_path = Path(config.path)

        # Same attention-layout patch as the diffusers-folder path (the pruned subclass reuses
        # the same attention classes); see contiguous_attention for the measurements.
        patch_minimax_h3_attention_contiguous_qkv()

        header_layers = _reject_formats_declared_in_the_header(model_path, "MiniMax H3 checkpoint", self._logger)
        sd = load_file(model_path)
        _reject_float8_weights(sd, "MiniMax H3 checkpoint", model_path)
        rope_freq_dim = sd["rope.inv_freq"].shape[0] if "rope.inv_freq" in sd else 16
        sd, quant_markers = convert_minimax_h3_checkpoint_to_diffusers(sd, header_layers=header_layers)

        # Architecture from tensor shapes; patch_size is not recoverable from shapes and is
        # constant across every released H3 checkpoint.
        model_params = {
            "hidden_size": sd["transformer_blocks.0.norm1.weight"].shape[0],
            "attention_head_dim": sd["transformer_blocks.0.attn.norm_q.weight"].shape[0],
            "num_attention_heads": sd["transformer_blocks.0.attn.to_q.weight"].shape[0]
            // sd["transformer_blocks.0.attn.norm_q.weight"].shape[0],
            "ffn_dim": sd["transformer_blocks.0.ff.net.0.proj.weight"].shape[0] // 2,
            "num_layers": 1 + max(int(k.split(".")[1]) for k in sd if k.startswith("transformer_blocks.")),
            "num_refiner_layers": 1
            + max(int(k.split(".")[2]) for k in sd if k.startswith("token_refiner.refiner_blocks.")),
            "text_dim": sd["context_embedder.weight"].shape[1],
            "audio_in_channels": sd["audio_proj_in.weight"].shape[1],
            "in_channels": sd["proj_in.weight"].shape[1] // 4,
            "patch_size": (1, 2, 2),
            "rope_freq_dim": rope_freq_dim,
        }

        with accelerate.init_empty_weights():
            if config.pruned:
                grid, curve_dim = sd["adaln_t_table"].shape
                model = MiniMaxH3PrunedTransformer3DModel(
                    **model_params, adaln_curve_grid=grid, adaln_curve_dim=curve_dim
                )
            else:
                model = MiniMaxH3Transformer3DModel(**model_params)

        # Swap each quantized nn.Linear for an Int8ConvrotLinear sized from the state dict. Its
        # persistent buffers are named `weight`/`weight_scale`, so the strict load below consumes
        # the quantized tensors directly. Through the shared helper, not a second copy of it: that
        # is what applies the scale-layout check and reads each marker's own `convrot_groupsize`
        # instead of assuming 256 -- a 64-wide repack derotated with a 256-wide Hadamard runs and
        # generates noise.
        def in_modules(name: str, modules: list[str]) -> bool:
            return any(module in name.split(".") for module in modules)

        def install_dense(modules: list[str], dtype: torch.dtype, keys: list[str]) -> None:
            """Cast `keys` to `dtype`, decoding the marked ones. Reserves for the whole model before it allocates."""
            dense = {key: sd.pop(key) for key in keys}
            markers = {path: quant_markers.pop(path) for path in list(quant_markers) if in_modules(path, modules)}
            install_int8_convrot_layers(
                model,
                dense,
                markers,
                dtype,
                architecture="MiniMax H3",
                reserve=self._ram_cache.memory_manager.admit_construction,
                skip_patterns=modules,
                extra_reserved_bytes=sum(t.nelement() * t.element_size() for t in sd.values()),
                source_tensors_mapped=True,
            )
            sd.update(dense)

        # The forwards cast the input of these modules, and of the float32 islands below, to the module's dtype.
        # Kept packed, that reads as int8 (`weight.dtype`) or as the float32 of its scales (`get_parameter_dtype`),
        # and the latter would run the whole packed sequence float32. So a marked one is decoded, at the packed
        # sequence's dtype. They are ~60 MB each in bf16. The full model's block AdaLN has the same problem but is
        # 13 GB, so it stays packed behind its own forward (see stream_adaln).
        fp32_modules = model._keep_in_fp32_modules
        stream_dtype = _stream_dtype(sd, quant_markers, fp32_modules)
        stream_modules = [m for m in ("context_embedder", "norm_out") if m not in fp32_modules]
        marked = [key for key in sd if key.rsplit(".", 1)[0] in quant_markers and in_modules(key, stream_modules)]
        if marked:
            install_dense(stream_modules, stream_dtype, marked)

        # `assign=True` below keeps the file's dtype, so the float32 islands are widened here. Stored bf16,
        # the curve table makes `torch.lerp` refuse the first denoise step and the heads lose precision
        # silently.
        install_dense(fp32_modules, torch.float32, [key for key in sd if in_modules(key, fp32_modules)])
        swap_in_int8_linears(model, sd, quant_markers)
        replace_block_adaln(model, stream_dtype)

        model.load_state_dict(sd, strict=True, assign=True)

        if isinstance(model, MiniMaxH3PrunedTransformer3DModel):
            # Modulate in the packed sequence's dtype, not the device's preferred compute dtype or any one
            # block tensor's: either can differ from the stream and promote every block's activations to fp32.
            set_curve_modulation_dtype(model, stream_dtype)

        return model


@ModelLoaderRegistry.register(
    base=BaseModelType.MiniMaxH3, type=ModelType.Qwen3VLEncoder, format=ModelFormat.Checkpoint
)
class MiniMaxH3TextEncoderCheckpointModel(ModelLoader):
    """Loader for MiniMax H3's truncated Qwen3-VL-32B conditioning-encoder single files
    (Comfy-Org ``qwen3vl_32b_minimax_h3_bf16/int8_convrot/nvfp4`` and mirrors).

    The file holds a 50-layer truncation of the language stack (H3 conditions on the
    UNNORMALIZED hidden state after layer 50 and never runs the final norm or LM head, so
    neither is stored) plus the full bf16 vision tower. Quantized files keep their int8
    weights + per-channel scales resident (``Int8ConvrotLinear``) or their packed 4-bit
    weights resident (``NVFP4Linear``); the tokenizer and processor still come from the H3
    diffusers folder selected as the main model.

    Both quantized linear types are wrapped as ``CustomDequantizingLinear`` subclasses by the
    model cache, so partial-load weight streaming works on GPUs smaller than the full encoder
    (e.g. ``nvfp4`` repacks at ~15 GiB resident on 16 GiB GPUs).
    """

    _safetensors_readers = {SubModelType.TextEncoder: "mmap"}
    _bfloat16_safe = True

    def _load_model(
        self,
        config: AnyModelConfig,
        submodel_type: Optional[SubModelType] = None,
    ) -> AnyModel:
        from invokeai.backend.model_manager.configs.qwen3_vl_encoder import (
            Qwen3VLEncoder_Checkpoint_MiniMaxH3_Config,
        )

        if not isinstance(config, Qwen3VLEncoder_Checkpoint_MiniMaxH3_Config):
            raise ValueError(f"Unexpected config type {type(config).__name__} for a MiniMax H3 encoder loader.")
        if submodel_type is not SubModelType.TextEncoder:
            raise ValueError(
                "MiniMax H3 single-file encoders contain only the text-encoder weights. The tokenizer and "
                "processor come from the MiniMax H3 diffusers folder selected as the main model. "
                f"Received: {submodel_type.value if submodel_type else 'None'}"
            )
        return self._load_text_encoder_from_singlefile(config)

    def _load_text_encoder_from_singlefile(self, config: AnyModelConfig) -> AnyModel:
        import json

        import accelerate
        from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration

        from invokeai.backend.minimax_h3.text_conditioning import MINIMAX_H3_TEXT_ENCODER_LAYER
        from invokeai.backend.model_manager.load.model_loaders.minimax_h3_state_dict_utils import (
            minimax_h3_text_encoder_key_conversion,
        )
        from invokeai.backend.quantization.compute_report import packed_storage_line
        from invokeai.backend.quantization.dense_decode import require_finite_dense_weight
        from invokeai.backend.quantization.fp8_scaled import load_safetensors_checkpoint, safetensors_backend
        from invokeai.backend.quantization.int8_convrot import INT8_TENSORWISE_FORMAT
        from invokeai.backend.quantization.nvfp4 import NVFP4_FORMAT, NVFP4Linear
        from invokeai.backend.quantization.single_file_checkpoint import SingleFileCheckpoint

        model_path = Path(config.path)
        supported_note = (
            "Only unquantized, Comfy 'int8_tensorwise' (int8/int8-convrot), and Comfy 'nvfp4' "
            "single files are supported."
        )

        header_layers = reject_formats_declared_in_the_header(
            model_path,
            "MiniMax H3 text encoder",
            self._logger,
            {INT8_TENSORWISE_FORMAT, NVFP4_FORMAT},
            supported_note,
        )
        # Reject files whose header contains float8 weights before reading any tensors (including
        # FNUZ and E8M0 variants that reject_float8_weights misses), keeping accepted files on mmap
        # to match `_safetensors_readers` and the admission policy.
        if safetensors_backend(model_path) == "pread":
            raise ValueError(
                f"MiniMax H3 text encoder '{model_path.name}' contains float8 weights, which are not supported. "
                f"{supported_note}"
            )
        sd = load_safetensors_checkpoint(model_path)
        # Check for undeclared float8 weights before recover() so scaled-fp8 files are diagnosed as
        # float8 rather than hitting recover()'s generic side-channel refusal. Exclude nvfp4's
        # float8_e4m3fn block scales (`<layer>.weight_scale` paired with `<layer>.weight_scale_2`);
        # recover() validates those payloads strictly.
        non_nvfp4_sd = {k: v for k, v in sd.items() if not (k.endswith(".weight_scale") and f"{k}_2" in sd)}
        reject_float8_weights(non_nvfp4_sd, "MiniMax H3 text encoder", model_path, supported_note)

        checkpoint = SingleFileCheckpoint.recover(
            sd,
            what="MiniMax H3 text encoder",
            header_layers=header_layers,
            int8_in_header=False,
            int8=True,
            accept_int4=False,
            nvfp4=True,
            scaled_fp8=False,
            convert=minimax_h3_text_encoder_key_conversion(),
            reserve=self._ram_cache.memory_manager.admit_construction,
        )

        layer_prefix = "model.language_model.layers."
        all_keys = (*checkpoint.state_dict.keys(), *checkpoint.nvfp4_payloads.keys())
        num_layers = 1 + max(
            int(k.removeprefix(layer_prefix).split(".")[0]) for k in all_keys if k.startswith(layer_prefix)
        )
        if num_layers != MINIMAX_H3_TEXT_ENCODER_LAYER:
            raise ValueError(
                f"MiniMax H3 conditions on the unnormalized hidden state after layer "
                f"{MINIMAX_H3_TEXT_ENCODER_LAYER}; this file has {num_layers} layers. Only the H3-truncated "
                f"{MINIMAX_H3_TEXT_ENCODER_LAYER}-layer conditioning encoders are supported."
            )

        # The bundled config is the Apache-2.0 Qwen3-VL-32B config from the H3 repo, truncated to
        # the stored layer count. tie_word_embeddings avoids materializing a dead 1.5 GB LM head
        # (H3 never runs it - conditioning is hidden states only).
        bundled_config = (
            Path(__file__).parents[4] / "backend" / "minimax_h3" / "qwen3vl_32b_h3_text_encoder_config.json"
        )
        config_dict = json.loads(bundled_config.read_text(encoding="utf-8"))
        config_dict["text_config"]["num_hidden_layers"] = num_layers
        config_dict["tie_word_embeddings"] = True
        te_config = normalize_qwen3vl_rope_config(Qwen3VLConfig.from_dict(config_dict))

        with accelerate.init_empty_weights():
            model = Qwen3VLForConditionalGeneration._from_config(te_config)

        # The file stores no final norm: the conditioning contract is the UNNORMALIZED hidden
        # state after layer 50. With the truncated stack, transformers appends the post-"norm"
        # output as hidden_states[num_layers] - an Identity norm makes that entry exactly the
        # unnormalized tensor the folder model exposes at the same index. encode_prompt() checks
        # for this Identity before accepting a truncated encoder.
        model.model.language_model.norm = torch.nn.Identity()

        int8_paths = tuple(checkpoint.int8_layers)
        nvfp4_paths = tuple(checkpoint.nvfp4_payloads)
        model_dtype = self._decision(config, SubModelType.TextEncoder).dtype

        def load(state_dict: dict[str, Any]) -> None:
            missing, unexpected = model.load_state_dict(state_dict, strict=False, assign=True)
            if unexpected:
                raise RuntimeError(f"Unexpected keys loading MiniMax H3 text encoder: {sorted(unexpected)[:5]}...")
            if set(missing) != {"lm_head.weight"}:
                raise RuntimeError(
                    f"Missing keys loading MiniMax H3 text encoder (expected only the tied lm_head): {sorted(missing)[:5]}"
                )

        installed = checkpoint.install(
            model,
            model_dtype,
            keep_fp8=False,
            reserve=self._ram_cache.memory_manager.admit_construction,
            load=load,
            logger=self._logger,
            skip_patterns=(),
            source_tensors_mapped=True,
        )

        # The shared decoders only check finiteness when `dense=True`. In mixed checkpoints,
        # non-linear layers (such as embeddings or norms) are widened to `model_dtype` while
        # projections stay packed, so validate every widened weight here to reject
        # NaN/inf/overflowing scales before the model can run.
        for path in int8_paths:
            if path not in installed.int8_layers:
                require_finite_dense_weight(
                    model.get_submodule(path).weight,
                    architecture="MiniMax H3 text encoder",
                    path=path,
                    source="int8",
                    dtype=model_dtype,
                )
        for path in nvfp4_paths:
            module = model.get_submodule(path)
            if not isinstance(module, NVFP4Linear):
                require_finite_dense_weight(
                    module.weight,
                    architecture="MiniMax H3 text encoder",
                    path=path,
                    source="nvfp4",
                    dtype=model_dtype,
                )

        # Re-tie now that embed_tokens holds the loaded tensor (assign=True replaced the meta
        # parameter the original tie pointed at). The head is never run; tying keeps the module
        # free of meta tensors and adds no RAM (aliased storage), and the model cache keeps the
        # alias on the compute device too (see `tensor_aliases`).
        model.tie_weights()

        if installed.nvfp4_marked:
            self._logger.info(
                packed_storage_line(
                    "MiniMax H3 text encoder",
                    "nvfp4",
                    kept=installed.nvfp4_packed,
                    marked=installed.nvfp4_marked,
                    dtype=model_dtype,
                )
            )
        if installed.int8_marked:
            self._logger.info(
                packed_storage_line(
                    "MiniMax H3 text encoder",
                    "int8",
                    kept=len(installed.int8_layers),
                    marked=installed.int8_marked,
                    dtype=model_dtype,
                    decoded_reason="non-linear layers",
                )
            )

        return model
