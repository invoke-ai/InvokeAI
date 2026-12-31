"""Default implementation of model loading in InvokeAI."""

import copy
import itertools
import re
import traceback
from contextlib import nullcontext
from dataclasses import dataclass
from logging import Logger
from pathlib import Path
from typing import Callable, ContextManager, Literal, Mapping, Optional

import torch

from invokeai.app.services.config import InvokeAIAppConfig
from invokeai.backend.model_manager.configs.base import Diffusers_Config_Base
from invokeai.backend.model_manager.configs.default_settings import resolve_weight_storage
from invokeai.backend.model_manager.configs.factory import AnyModelConfig
from invokeai.backend.model_manager.load.fp8_capability import (
    fp8_storage_verdict,
    weight_storage_options,
    weight_storage_options_for_config,
)
from invokeai.backend.model_manager.load.load_base import LoadedModel, ModelLoaderBase, StaleModelConfigError
from invokeai.backend.model_manager.load.memory_snapshot import GB, MemorySnapshot
from invokeai.backend.model_manager.load.model_cache.cache_record import CacheRecord
from invokeai.backend.model_manager.load.model_cache.memory_manager import HostMemoryEstimate, MappedSafetensors
from invokeai.backend.model_manager.load.model_cache.model_cache import (
    MODEL_LOAD_LOCK,
    FirstUseClaim,
    ModelCache,
    get_model_cache_key,
)
from invokeai.backend.model_manager.load.model_cache.shared_cpu_weights import SharedCpuWeightsPin
from invokeai.backend.model_manager.load.model_util import TokenizerSizing, calc_model_size_by_fs
from invokeai.backend.model_manager.load.optimizations import skip_torch_weight_init
from invokeai.backend.model_manager.taxonomy import (
    AnyModel,
    BaseModelType,
    SubModelType,
)
from invokeai.backend.quantization.compute_report import packed_compute_summary
from invokeai.backend.quantization.dense_weights import DenseWeightsRecipe
from invokeai.backend.quantization.dequantizing_linear import DequantizingLinear
from invokeai.backend.quantization.fp8_scaled import count_fp8_weights, safetensors_backend, should_keep_fp8_weights
from invokeai.backend.util.devices import TorchDevice
from invokeai.backend.util.fp8 import FP8_COMPUTE_DTYPE_ATTR, FP8_STORAGE_DTYPES, set_fp8_compute_dtype
from invokeai.backend.util.ram import model_load_oom_boundary


def _clear_exception_tracebacks(error: BaseException) -> None:
    """Release loader locals held by a failed cold load while retaining traceback locations."""
    pending = [error]
    seen: set[int] = set()
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        traceback.clear_frames(current.__traceback__)
        if current.__cause__ is not None:
            pending.append(current.__cause__)
        if current.__context__ is not None:
            pending.append(current.__context__)


# Probe results keyed by concrete device (e.g. "xpu:1"). float8 support is build/driver
# dependent, so it is a per-device property: a discrete Arc may be paired with an integrated
# GPU that answers differently, and keying on the device *type* would let whichever probed
# first decide for both.
_FP8_STORAGE_SUPPORTED: set[str] = set()

# Devices whose probe failure has already been reported. Deliberately separate from the result
# cache above: the probe is retried on every request (a failure may be transient), but repeating
# the warning on every model load would bury the log.
_FP8_PROBE_FAILURE_REPORTED: set[str] = set()

# Components FP8 storage is never applied to, whatever the model asks for.
#
# The prompt enhancer is a causal LM run autoregressively (one full forward per generated token), so
# layerwise casting would pay the bf16<->fp8 round trip on every token — and its entire job is text
# quality, which fp8 rounding degrades. Its tokenizer is listed for symmetry (it is not an nn.Module,
# so casting is a no-op today only by accident).
#
# The vision tower follows the text encoder it attaches to. It also could not take the cast as it stands:
# `Qwen3VLModel` casts the pixels to `visual.dtype`, which a cast tower reports as float8.
#
# Unlike the model-kind rules in `fp8_capability.py`, these are about which *component* of a model is
# being loaded, which no client can see and nothing outside this file asks about.
_FP8_EXCLUDED_SUBMODEL_TYPES: frozenset[SubModelType] = frozenset(
    {
        SubModelType.TextEncoder,
        SubModelType.TextEncoder2,
        SubModelType.TextEncoder3,
        SubModelType.VisionEncoder,
        SubModelType.Tokenizer,
        SubModelType.Tokenizer2,
        SubModelType.Tokenizer3,
        SubModelType.PromptEnhancer,
        SubModelType.PromptEnhancerTokenizer,
        SubModelType.Scheduler,
        SubModelType.SafetyChecker,
        SubModelType.VAE,
        SubModelType.VAEDecoder,
        SubModelType.VAEEncoder,
    }
)


def put_in_eval_mode(model: AnyModel) -> AnyModel:
    """Put a freshly constructed model into inference mode.

    Applied once here rather than in each loader, because it is the loaders that keep getting this
    wrong and there are dozens of them. `from_pretrained` calls `.eval()` on what it returns, but a
    great many loaders build the module themselves — `accelerate.init_empty_weights()` plus
    `load_state_dict()` — which leaves `training` True. Anything dropout- or batchnorm-sensitive in
    such a tree then behaves as if it were training, silently, during inference.

    `_load_model` is the single construction choke point every loader passes through, so covering it
    here also covers loaders that do not exist yet. `.eval()` is idempotent, so the loaders that
    already call it are unaffected. Non-module returns (tokenizers, schedulers, IP-Adapter wrappers,
    pipelines) pass through untouched.
    """
    if isinstance(model, torch.nn.Module):
        model.eval()
    return model


def resolve_submodel_path(config: AnyModelConfig, submodel_type: SubModelType, fallback: Path) -> Path:
    """Where a pipeline component actually lives, preferring what identification recorded.

    `model_index.json` names its components with arbitrary keys, and discovery stores the key it saw
    in `submodels[...].path_or_prefix`. Reconstructing `model_path / "<slot name>"` at load time
    instead assumes the key always equals the slot name, so a pipeline that calls its CLIP encoder
    something else passes discovery and is then loaded from a directory that does not exist.

    `fallback` is used when the config carries no such entry — configs persisted before submodel
    discovery existed, and the layouts where the component folder *is* the model path.

    The recorded path is relative to the model folder (`config.path`, absolute by load time).
    Records written before that convention hold the absolute path seen at identification — for an
    installed model, the staging or source folder it was moved out of. Its last component is the
    component key, so the model's own folder of that name wins; the recorded path is kept only when
    the model has no such folder (a component that was a symlink was recorded by its target).
    """
    discovered = (getattr(config, "submodels", None) or {}).get(submodel_type)
    if not discovered:
        return fallback
    recorded = Path(discovered.path_or_prefix)
    rebased = Path(config.path) / (recorded.name if recorded.is_absolute() else recorded)
    if recorded.is_absolute() and recorded.exists() and not rebased.exists():
        return recorded
    return rebased


def _device_supports_fp8_storage(device: torch.device, logger: Optional[Logger] = None) -> bool:
    """Whether FP8 layerwise casting (float8 weight storage + upcast) is usable on this device.

    The feature needs only float8 *storage* and casting to the compute dtype -- not native FP8
    matmul -- so it is within reach of CUDA and, for current torch builds, of Intel XPU. Neither is
    assumed: float8 support is build- and driver-dependent on both ("emerging" on Xe2), and ROCm
    reports ``device.type == "cuda"`` while its float8 coverage varies by architecture -- gfx90a
    prefers ``e4m3fnuz``, and older gfx has no ``e4m3fn`` conversion at all. Exempting the CUDA
    branch let such a build pass the gate, have its weights cast on the CPU (which always works) and
    moved to VRAM, and then raise "not implemented for 'Float8_e4m3fn'" on the first forward --
    after the VRAM was committed, rather than here where the fallback lives.

    The probe allocates on the *given* device rather than an index-less ``"xpu"``, which would
    resolve through the thread's current XPU device -- not necessarily the device the caller is
    loading onto (see the idle-GPU encoder offload, which re-pins the session device).

    The probe mirrors the runtime path rather than approximating it. At runtime the storage cast
    happens on CPU (``_apply_fp8_to_nn_module`` runs while params are still CPU-resident), the fp8
    tensor is then copied host->device, and the pre-hook upcasts fp8 -> compute_dtype on the
    device. Probing all three steps on the device would pass on a build where the fp8 host->device
    copy or a particular upcast fails, and then break at forward time.

    Only successes are cached. The probe runs during a model load, i.e. exactly when the device
    may be transiently out of memory, and a cached failure would silently disable FP8 for the
    lifetime of the process with no remedy short of a restart.
    """
    if device.type not in ("cuda", "xpu"):
        return False

    device = TorchDevice.normalize(device)
    key = str(device)
    if key in _FP8_STORAGE_SUPPORTED:
        return True

    try:
        # 1. Storage cast, on CPU, as _apply_fp8_to_nn_module does.
        stored = torch.zeros(2).to(torch.float8_e4m3fn)
        # 2. fp8 host->device copy.
        stored = stored.to(device)
        # 3. Pre-hook upcast, on device. Both targets are exercised: compute_dtype is bfloat16 for
        #    several supported models (Krea-2, FLUX) and float16 for others, and a build can
        #    support one without the other.
        stored.to(torch.bfloat16)
        stored.to(torch.float16)
    except Exception as exc:
        if logger is not None and key not in _FP8_PROBE_FAILURE_REPORTED:
            _FP8_PROBE_FAILURE_REPORTED.add(key)
            logger.warning(f"FP8 storage probe failed on {device} ({type(exc).__name__}: {exc}); not using FP8.")
        return False

    _FP8_STORAGE_SUPPORTED.add(key)
    return True


# Layer classes that benefit from FP8 storage. Mirrors diffusers'
# `_GO_LC_SUPPORTED_PYTORCH_LAYERS` so the plain-nn.Module fallback path makes the same
# precision/quality trade-offs as the ModelMixin path. Notably excludes norm and embedding
# wrapper modules — those are handled by their direct param types (Embedding is included
# but pos_embed/patch_embed are filtered by `_FP8_DEFAULT_SKIP_PATTERNS`).
_FP8_SUPPORTED_PYTORCH_LAYERS: tuple[type[torch.nn.Module], ...] = (
    torch.nn.Linear,
    torch.nn.Conv1d,
    torch.nn.Conv2d,
    torch.nn.Conv3d,
    torch.nn.ConvTranspose1d,
    torch.nn.ConvTranspose2d,
    torch.nn.ConvTranspose3d,
    torch.nn.Embedding,
)

# Where a hooked module parks the params as stored while its forward runs on widened copies. Lives
# in the module's `__dict__`, which `wrap_custom_layer` shares with the `Custom*` instance it swaps
# in, so the pair survives `apply_custom_layers_to_model`. Not a buffer: `state_dict()` must not see it.
#
# It is only ever live inside a single `__call__`, and that is what keeps it safe: everything that
# copies or rebinds a module's params — `_build_meta_shell`, `apply_custom_layers_to_model`,
# partial load/unload, eviction — runs outside any forward on the same model. Worth preserving if
# that ordering is ever changed: a *live* stash reaching `_build_meta_shell` would be deep-copied
# as a real tensor, materializing the weight inside a shell whose whole point is to hold no data.
_FP8_STORED_WEIGHTS_ATTR = "_invokeai_fp8_stored_weights"

# Module-path regexes (matched against `named_modules()` dotted paths) for precision-sensitive
# layers that should never be cast to FP8. Mirrors diffusers' `DEFAULT_SKIP_MODULES_PATTERN`
# — without these, FLUX RMSNorm.scale and similar tiny learned scalars get crushed to FP8 and
# inference quality degrades. Includes anything named `norm`, position/patch embeddings, and
# the in/out projection of transformer blocks.
_FP8_DEFAULT_SKIP_PATTERNS: tuple[str, ...] = (
    "pos_embed",
    "patch_embed",
    "norm",
    r"^proj_in$",
    r"^proj_out$",
)


def _is_quantized_param(param: torch.nn.Parameter) -> bool:
    """Whether `param` holds a quantized payload that must not be re-encoded as FP8.

    Two signals, both observed in practice:

    - Not floating point. bnb's NF4/INT8 weights are packed `uint8` (and `bnb.nn.LinearNF4`
      subclasses `nn.Linear`, so a class check alone does not catch them). Casting those to float8
      succeeds silently and the layer then returns finite garbage.
    - A `torch.Tensor` *subclass*, e.g. `GGMLTensor`, which keeps its quantized payload plus
      metadata and rejects dtype changes outright.
    """
    return not param.data.is_floating_point() or type(param.data) is not torch.Tensor


def _declared_patterns(model: torch.nn.Module, attr: str) -> tuple[str, ...]:
    """The string entries of a class attribute that lists module-name patterns, tolerating odd declarations."""
    declared = getattr(model, attr, None) or ()
    # Diffusers stores these as lists of strings, but a subclass could set a bare string.
    if isinstance(declared, str):
        declared = (declared,)
    return tuple(p for p in declared if isinstance(p, str))


def _model_declared_skip_patterns(model: torch.nn.Module) -> tuple[str, ...]:
    """The precision-sensitive modules a model declares for itself, as skip patterns.

    Diffusers' `enable_layerwise_casting()` unions two class attributes before casting:
    `_skip_layerwise_casting_patterns` and `_keep_in_fp32_modules`. We no longer call it (see
    `_apply_fp8_layerwise_casting`), so we have to read both ourselves — this is not cosmetic.
    Z-Image's `TimestepEmbedder.forward` reads `self.mlp[0].weight.dtype` and casts its *input* to
    it; with an fp8 weight the input becomes float8 before our pre-hook can restore the weight, and
    `F.linear` dies with `"addmm_cuda" not implemented for 'Float8_e4m3fn'`. Hence
    `['t_embedder', 'cap_embedder']` for that model.

    `_keep_in_fp32_modules` protects nothing extra on any model we currently load — verified on
    Krea-2, Wan 14B, Z-Image and FLUX.1. Wan's `time_embedder` sits under `condition_embedder`,
    which its `_skip_layerwise_casting_patterns` already names; `scale_shift_table` is a bare
    Parameter, not a castable layer; and Krea-2's entries are all `norm*`, already covered by
    `_FP8_DEFAULT_SKIP_PATTERNS`. It is read anyway so the next model to declare one does not lose
    it silently.
    """
    patterns: list[str] = []
    for attr in ("_skip_layerwise_casting_patterns", "_keep_in_fp32_modules"):
        patterns.extend(p for p in _declared_patterns(model, attr) if p not in patterns)
    return tuple(patterns)


def dense_skip_patterns(model: torch.nn.Module, recipe: DenseWeightsRecipe) -> tuple[str, ...]:
    """The modules dense conversion leaves alone: what the model declares plus the recipe's own."""
    return (*_model_declared_skip_patterns(model), *recipe.extra_skip_patterns)


@dataclass(frozen=True)
class _LoadDecision:
    config: AnyModelConfig
    submodel_type: Optional[SubModelType]
    device: torch.device
    dtype: torch.dtype
    fp8_compute: bool
    weight_storage: str
    storage_supported: bool
    layerwise_storage: bool
    keep_checkpoint_fp8: bool
    nvfp4_storage: bool
    int8_storage: bool

    @property
    def scaled_fp8_storage(self) -> bool:
        """Whether this migrated load may encode dense weights into scaled FP8."""
        return self.weight_storage == "fp8_invokeai" and self.storage_supported


# Construction patches process-global torch state, serialized by MODEL_LOAD_LOCK in _load_and_cache.
class ModelLoader(ModelLoaderBase):
    """Default implementation of ModelLoaderBase."""

    # Opt in only for one mapped file with separately admitted conversions. "mmap" sizes the
    # whole file in get_size_fs. "auto" uses safetensors_backend on the model path.
    _safetensors_readers: Mapping[SubModelType | None, Literal["mmap", "auto"]] = {}
    # Components whose checkpoint loaders inspect or retain published FP8 weights.
    # Other components retain their ordinary keys, including tokenizers and VAEs.
    _fp8_checkpoint_submodels: frozenset[SubModelType] = frozenset()
    # Only these single-file transformer loaders admit dense NVFP4 conversion without the source-size preflight.
    _nvfp4_storage_supported = False
    # Only loaders where None aliases one component declare this. Whole pipelines retain None.
    _default_submodel_type: Optional[SubModelType] = None
    _fixed_dtype: Optional[torch.dtype] = None
    _bfloat16_safe = False
    # These standalone models (encoders, Kandinsky ImageSR's transformer) retain checkpoint fp8 whenever the execution
    # device supports storage, independently of a denoiser's FP8 Storage setting. Qwen3-VL also casts its dense
    # remainder.
    _encoder_fp8_storage = False
    _encoder_layerwise_storage = False
    _load_decision: Optional[_LoadDecision] = None
    # Runtime consumer policy, set on the fresh loader by ModelLoadService; never persisted in the model record.
    model_family: Optional[BaseModelType] = None

    # Optionally set on an instance before `load_model()`: on a cache miss, entered with the caller's config
    # before MODEL_LOAD_LOCK is taken (entering may block) and exited after it is released; the callable it
    # yields is called once construction is serialized against cache invalidation, must not block, and False
    # rejects the load with StaleModelConfigError. An attribute
    # rather than a constructor argument so that registered loaders overriding `__init__` keep working.
    config_check: Optional[Callable[[AnyModelConfig], ContextManager[Callable[[], bool]]]] = None

    def __init__(
        self,
        app_config: InvokeAIAppConfig,
        logger: Logger,
        ram_cache: ModelCache,
    ):
        """Initialize the loader."""
        self._app_config = app_config
        self._logger = logger
        self._ram_cache = ram_cache
        self._torch_dtype = TorchDevice.choose_torch_dtype()
        self._torch_device = TorchDevice.choose_torch_device()

    @classmethod
    def dense_weights_recipe(
        cls, config: AnyModelConfig, source_path: Path | None, logger: Logger
    ) -> DenseWeightsRecipe | None:
        """How this loader converts the record's dense transformer weights, or None when it does not.

        Convert-on-load and "Save quantized copy" both read the recipe, so a loader that offers dense storage
        conversion overrides this and nothing else repeats it. `source_path` is the transformer file when the
        caller has one (a copy source or the file being loaded), else None. Raises `DenseWeightsUnavailable` when
        the record or file cannot use the conversion and `ValueError` when the record is inconsistent with the path.
        """
        return None

    def load_model(self, model_config: AnyModelConfig, submodel_type: Optional[SubModelType] = None) -> LoadedModel:
        """
        Return a model given its configuration.

        Given a model's configuration as returned by the ModelRecordConfigStore service,
        return a LoadedModel object that can be used for inference.

        :param model config: Configuration record for this model
        :param submodel_type: an ModelType enum indicating the portion of
               the model to retrieve (e.g. ModelType.Vae)
        """
        model_path = self._get_model_path(model_config)

        if not model_path.exists():
            raise FileNotFoundError(f"Files for model '{model_config.name}' not found at {model_path}")

        # ModelLoadService creates a fresh loader per load; also bound the snapshot if a caller reuses one.
        self._load_decision = None
        cache_record, first_use_claim = self._load_and_cache(model_config, submodel_type)
        return LoadedModel(
            config=model_config,
            model_path=model_path,
            cache_record=cache_record,
            cache=self._ram_cache,
            first_use_claim=first_use_claim,
        )

    @property
    def ram_cache(self) -> ModelCache:
        """Return the ram cache associated with this loader."""
        return self._ram_cache

    def _get_model_path(self, config: AnyModelConfig) -> Path:
        model_base = self._app_config.models_path
        return (model_base / config.path).resolve()

    def _torch_dtype_avoiding_float16(self) -> torch.dtype:
        """The configured dtype on this loader's device, except float16 (`TorchDevice.dtype_avoiding_float16`)."""
        return TorchDevice.dtype_avoiding_float16(self._torch_dtype, self._torch_device)

    def _get_execution_device(
        self, config: AnyModelConfig, submodel_type: Optional[SubModelType] = None
    ) -> Optional[torch.device]:
        """Determine the execution device for a model based on its configuration.

        CPU-only execution is only applied to text encoder submodels to save VRAM while keeping
        the denoiser on GPU for performance. Conditioning tensors are moved to GPU after encoding.

        Returns:
            torch.device("cpu") if the model should run on CPU only, None otherwise (use cache default).
        """
        # Check if this is a text encoder submodel of a main model with cpu_only setting
        if hasattr(config, "default_settings") and config.default_settings is not None:
            if hasattr(config.default_settings, "cpu_only") and config.default_settings.cpu_only is True:
                # Only apply CPU execution to text encoder submodels. The vision encoder is the text encoder's own
                # tower, run inside its forward, so it has to execute on the same device.
                if submodel_type in [
                    SubModelType.TextEncoder,
                    SubModelType.TextEncoder2,
                    SubModelType.TextEncoder3,
                    SubModelType.VisionEncoder,
                ]:
                    return torch.device("cpu")

        # Check if this is a standalone text encoder config with cpu_only field (T5Encoder, Qwen3Encoder, etc.)
        if hasattr(config, "cpu_only") and config.cpu_only is True:
            return torch.device("cpu")

        return None

    def _cache_key_variant(self, config: AnyModelConfig, submodel_type: Optional[SubModelType] = None) -> str:
        """A suffix for the cache key when the weights this loader builds depend on its device.

        Device caches share one canonical CPU copy per key, which a second device adopts instead of rerunning the
        loader. Include the selected storage token, any device capability that can change retained source weights,
        and compute dtype before reading the file, so only devices that build the same weights share a copy.
        """
        decision = self._decision(config, submodel_type)
        migrated_checkpoint = submodel_type == SubModelType.Transformer and (
            "dense" in weight_storage_options(config.base, config.type, config.format)
            or (self._nvfp4_storage_supported and submodel_type in self._fp8_checkpoint_submodels)
        )
        if migrated_checkpoint:
            capability = (
                "unused" if decision.weight_storage == "dense" else "fp8" if decision.storage_supported else "no-fp8"
            )
            return f"weights-{decision.weight_storage}-{capability}-{str(decision.dtype).removeprefix('torch.')}"
        if decision.nvfp4_storage:
            return f"nvfp4-{str(decision.dtype).removeprefix('torch.')}"
        use_storage = decision.layerwise_storage
        checkpoint = submodel_type in self._fp8_checkpoint_submodels
        if checkpoint:
            keep, dtype = decision.keep_checkpoint_fp8, decision.dtype
            use_storage |= self._encoder_layerwise_storage and decision.storage_supported
        elif (
            self._fp8_storage_asked_for(config, submodel_type)
            and fp8_storage_verdict(config.base, config.type, config.format).supported
        ):
            keep, dtype = use_storage, decision.dtype
        elif (
            self._bfloat16_safe
            and self._fixed_dtype is None
            and submodel_type
            not in {
                SubModelType.Tokenizer,
                SubModelType.Tokenizer2,
                SubModelType.Tokenizer3,
                SubModelType.PromptEnhancerTokenizer,
                SubModelType.Processor,
                SubModelType.Scheduler,
            }
        ):
            keep, dtype = False, decision.dtype
        else:
            return ""
        return f"{'fp8' if keep else 'full'}-{str(dtype).removeprefix('torch.')}{'-layerwise' if use_storage else ''}"

    def _select_model_dtype(
        self, config: AnyModelConfig, submodel_type: Optional[SubModelType], device: torch.device
    ) -> torch.dtype:
        if self._fixed_dtype is not None:
            return self._fixed_dtype
        if self._bfloat16_safe or submodel_type in self._fp8_checkpoint_submodels:
            return TorchDevice.choose_bfloat16_safe_dtype(device)
        return self._torch_dtype

    def _decision(self, config: AnyModelConfig, submodel_type: Optional[SubModelType]) -> _LoadDecision:
        """One immutable answer for cache lookup and construction, before either can consume weights.

        Only the active component is retained, not a config-id cache. Single-file pipeline prefetch saves
        and restores its requested component's snapshot while admitting the other components.
        """
        decision = self._load_decision
        if decision is not None and decision.config is config and decision.submodel_type == submodel_type:
            return decision
        device = self._get_execution_device(config, submodel_type) or self._torch_device
        checkpoint = submodel_type in self._fp8_checkpoint_submodels
        weight_storage = resolve_weight_storage(getattr(config, "default_settings", None))
        migrated_checkpoint = False
        nvfp4_storage = False
        transformer_conversion = submodel_type == SubModelType.Transformer and self._nvfp4_storage_supported
        # LTX-2 converts dense 2.5 transformer weights and preserves its generated scaled-FP8 files.
        conversion_requested = transformer_conversion and weight_storage not in ("default", "fp8")
        if submodel_type == SubModelType.Transformer and (checkpoint or conversion_requested):
            available_storage = weight_storage_options_for_config(config)
            migrated_checkpoint = checkpoint and ("dense" in available_storage or self._nvfp4_storage_supported)
            if (weight_storage == "dense" or conversion_requested) and weight_storage not in available_storage:
                choices = ", ".join(available_storage)
                raise ValueError(
                    f"Model '{config.name}' does not support {weight_storage} weight storage. Available choices: {choices}."
                )
            nvfp4_storage = conversion_requested and weight_storage == "nvfp4"
        int8_storage = migrated_checkpoint and weight_storage == "int8"
        layerwise_requested = (
            self._fp8_storage_asked_for(config, submodel_type)
            and fp8_storage_verdict(config.base, config.type, config.format).supported
        )
        # Migrated checkpoint retention follows device storage support, independently of the
        # optional native FP8 matmul. Dense explicitly decodes and needs neither FP8 probe.
        compute = (
            checkpoint
            and not nvfp4_storage
            and not int8_storage
            and not migrated_checkpoint
            and should_keep_fp8_weights(device)
        )
        # Do not initialize accelerator runtimes for unrelated components. A failed probe gives this
        # load a conservative full-width key; a later load may retry and keep a separate copy until eviction.
        storage_requested = (
            layerwise_requested
            or (checkpoint and self._encoder_fp8_storage)
            or (migrated_checkpoint and weight_storage != "dense")
        )
        storage = storage_requested and _device_supports_fp8_storage(device, self._logger)
        keep_checkpoint_fp8 = (storage if migrated_checkpoint else compute or storage) and weight_storage != "dense"
        decision = _LoadDecision(
            config=config,
            submodel_type=submodel_type,
            device=device,
            dtype=self._select_model_dtype(config, submodel_type, device),
            fp8_compute=compute,
            weight_storage=weight_storage,
            storage_supported=storage,
            layerwise_storage=layerwise_requested and storage,
            keep_checkpoint_fp8=keep_checkpoint_fp8,
            nvfp4_storage=nvfp4_storage,
            int8_storage=int8_storage,
        )
        self._load_decision = decision
        return decision

    def _storage_format(
        self, config: AnyModelConfig, submodel_type: Optional[SubModelType]
    ) -> tuple[bool, torch.dtype]:
        decision = self._decision(config, submodel_type)
        return decision.keep_checkpoint_fp8, decision.dtype

    def _get_cache_key(self, config: AnyModelConfig, submodel_type: Optional[SubModelType] = None) -> str:
        if submodel_type is None:
            submodel_type = self._default_submodel_type
        # A role view loads the same files through a different loader and needs its own cache entry.
        role = config.type if getattr(config, "role_of", None) is not None else None
        return get_model_cache_key(
            config.key, submodel_type, role=role, variant=self._cache_key_variant(config, submodel_type)
        )

    def _load_and_cache(
        self, config: AnyModelConfig, submodel_type: Optional[SubModelType] = None
    ) -> tuple[CacheRecord, Optional[FirstUseClaim]]:
        """Return the model's cache record together with the first-use claim shielding it.

        The claim is armed inside the cache lookup itself (see ModelCache.get_with_first_use_claim)
        and belongs to the LoadedModel this record is about to be wrapped in, which releases it at
        its first lock. It is carried out of here rather than being armed at the wrapper's
        construction so that the record cannot be evicted anywhere along the way — this method's
        two returns, the shell registration below, and load_model()'s own frame. If the load
        raises after the claim is armed, the claim dies with the frame that holds it and releases
        the hold itself.
        """
        if submodel_type is None:
            submodel_type = self._default_submodel_type
        stats_name = ":".join([config.base, config.type, config.name, (submodel_type or "")])
        cache_key = self._get_cache_key(config, submodel_type)
        try:
            return self._ram_cache.get_with_first_use_claim(key=cache_key, stats_name=stats_name)
        except IndexError:
            pass

        # Cache miss: construct the model from disk. This path holds the MODEL_LOAD_LOCK *write*
        # lock because it relies on process-global, non-thread-safe monkey-patches
        # (skip_torch_weight_init and, inside the loaders, accelerate.init_empty_weights / diffusers
        # low_cpu_mem_usage). The write lock excludes both other constructions AND concurrent VRAM
        # load/unload on other workers (which take the read lock); without that, a concurrent move's
        # load_state_dict(assign=True) -> register_parameter gets hijacked onto the `meta` device.
        # See MODEL_LOAD_LOCK for the full explanation.
        #
        # Lock-ordering: the write lock is acquired before any ModelCache._lock taken below
        # (get/make_room/put), matching the readers' order, so there is no AB-BA deadlock.
        #
        # The caller read `config` before this point. A record edit commits first and then invalidates the
        # cache under this lock; building from a record superseded by an edit that has already invalidated
        # would re-admit what that edit evicted, so the config check is finished under the lock.
        config_check = self.config_check(config) if self.config_check is not None else nullcontext(None)
        load_name = f"{config.name} ({submodel_type.value})" if submodel_type is not None else config.name
        with model_load_oom_boundary(load_name), config_check as still_current, MODEL_LOAD_LOCK.write_lock():
            # Double-checked locking: another worker sharing this cache may have loaded the same
            # entry while we waited for the mutex. (Workers on other devices use a different cache,
            # so they will still miss here and construct their own copy — which is intended.)
            try:
                return self._ram_cache.get_with_first_use_claim(key=cache_key, stats_name=stats_name)
            except IndexError:
                pass

            if still_current is not None and not still_current():
                raise StaleModelConfigError(
                    f"Model '{config.name}' was modified while it was being loaded; retry with the updated model."
                )

            config.path = str(self._get_model_path(config))
            defer_conversion_admission = False
            if submodel_type == SubModelType.Transformer:
                decision = self._decision(config, submodel_type)
                defer_conversion_admission = (
                    decision.nvfp4_storage or decision.scaled_fp8_storage or decision.int8_storage
                )
            self._report_inert_fp8_request(config, submodel_type)

            # Fast path (multi-GPU): if another device already loaded this exact model, its canonical
            # CPU weights are still resident in the shared store along with an empty (meta-weight)
            # clone of the built module. Adopt those weights instead of re-reading the model from
            # disk — this avoids both the redundant disk read and the large transient second copy
            # that would otherwise spike RAM (and, on a RAM-constrained box, drive the system into
            # swap). If the shell cannot be materialized, fall back to the normal disk load.
            execution_device = self._get_execution_device(config, submodel_type)
            shared_store = self._ram_cache.shared_cpu_weights
            selection = shared_store.pin_for_adoption(cache_key) if shared_store is not None else nullcontext(None)
            with selection as adoption:
                adopted_model = self._try_adopt_shared_weights(cache_key, adoption) if adoption is not None else None
                if adopted_model is not None:
                    self._log_packed_compute(adopted_model, load_name, execution_device)
                    admission_claim = self._ram_cache.put(
                        cache_key,
                        model=adopted_model,
                        execution_device=execution_device,
                        claim_admission=True,
                        adoption=adoption,
                    )

            shell_to_register: Optional[torch.nn.Module] = None
            if adopted_model is None:
                # Optional RAM instrumentation for the cold disk-load path (the only place that runs
                # `from_pretrained`, whose construction transient can briefly spike RAM past the
                # cache's retained budget). Gated on `log_memory_usage`; captures process RAM before
                # make_room, after make_room (retained baseline), and after construction (transient
                # peak) so the surge can be attributed without guessing.
                log_mem = self._app_config.log_memory_usage
                ram_before = MemorySnapshot.capture().process_ram if log_mem else 0
                model_path = Path(config.path)
                if not defer_conversion_admission:
                    self._admit_cold_load(config, model_path, submodel_type)
                ram_after_room = MemorySnapshot.capture().process_ram if log_mem else 0
                try:
                    with skip_torch_weight_init():
                        loaded_model = put_in_eval_mode(self._load_model(config, submodel_type))
                except BaseException as exc:
                    _clear_exception_tracebacks(exc)
                    raise
                self._log_packed_compute(loaded_model, load_name, execution_device)
                if log_mem:
                    ram_peak = MemorySnapshot.capture().process_ram
                    self._logger.info(
                        f"Cold load RAM for '{cache_key}': "
                        f"make_room {ram_before / GB:.2f}->{ram_after_room / GB:.2f}GB "
                        f"({(ram_after_room - ram_before) / GB:+.2f}), "
                        f"construct {ram_after_room / GB:.2f}->{ram_peak / GB:.2f}GB "
                        f"({(ram_peak - ram_after_room) / GB:+.2f}) [transient peak]"
                    )
                # Snapshot a meta-weight clone now — before put() applies custom layers or any VRAM
                # move — so the next device to load this model can adopt these weights (see above).
                # Skipped in single-device setups, where no other cache will ever adopt it.
                if shared_store is not None and shared_store.enable_shell_capture:
                    shell_to_register = self._build_meta_shell(loaded_model)

                admission_claim = self._ram_cache.put(
                    cache_key,
                    model=loaded_model,
                    execution_device=execution_device,
                    claim_admission=True,
                )
                del loaded_model
            del adopted_model
            # Retrieve immediately, and hold the admission claim across the retrieval: the claim
            # shields the new record until this frame's own claim takes over, so nothing — a peer's
            # reconcile, another model's make-room, the cache's shutdown() — can evict the model
            # this loader is still holding, and a load that dies in between releases the shield by
            # dropping the claim rather than leaving a flag standing that nothing can clear.
            try:
                cache_record, first_use_claim = self._ram_cache.get_with_first_use_claim(
                    key=cache_key, stats_name=stats_name
                )
            except BaseException as exc:
                # Drop the lookup frames' references to the record before abandoning the claim
                # triggers stale-entry cleanup. Keep the traceback locations for error reporting.
                _clear_exception_tracebacks(exc)
                admission_claim = None
                raise
            if admission_claim is not None:
                admission_claim.release()

            # Register the shell only after put() has created the shared entry (via the wrapper's
            # acquire); it is dropped automatically when that entry's last reference is released.
            if shell_to_register is not None and shared_store is not None:
                shared_store.set_shell(cache_key, shell_to_register)

            return cache_record, first_use_claim

    def _log_packed_compute(self, model: AnyModel, load_name: str, execution_device: Optional[torch.device]) -> None:
        """State what the packed layers of a freshly built or adopted model may do on this device.

        Reporting never makes a load decision: not every loader asks for one, and a decision can probe devices. The
        device is the one the load already resolved. The activation dtype is not guessed (see
        `packed_compute_summary`), and a model without packed layers costs one module walk and logs nothing.
        """
        if isinstance(model, torch.nn.Module):
            for sentence in packed_compute_summary(model, execution_device or self._torch_device):
                self._logger.info(f"{load_name}: {sentence}")

    def _get_load_size_estimates(
        self,
        config: AnyModelConfig,
        model_path: Path,
        submodel_type: Optional[SubModelType] = None,
        *,
        include_host: bool,
    ) -> tuple[int, HostMemoryEstimate]:
        """Return cache and host estimates together so loaders can share metadata reads."""
        tokenizer = self._tokenizer_sizing(config, model_path, submodel_type)
        if tokenizer is not None:
            return tokenizer.estimates(include_host=include_host)
        size_fs = self.get_size_fs(config, model_path, submodel_type)
        host_bytes_needed = self._get_host_bytes_needed(config, model_path, submodel_type) if include_host else None
        # The mapped-read demand is reported without `include_host`: every Windows device needs it for the commit
        # check, while the loader-specific integer peaks above bind only where host admission applies.
        if size_fs and host_bytes_needed is None:
            host_bytes_needed = self._mapped_safetensors_demand(config, model_path, submodel_type, size_fs)
        return size_fs, host_bytes_needed

    def _mapped_safetensors_demand(
        self, config: AnyModelConfig, model_path: Path, submodel_type: Optional[SubModelType], size_fs: int
    ) -> MappedSafetensors | None:
        """The Windows demand of reading this file through safetensors' mmap, per `_safetensors_readers`."""
        if not MappedSafetensors.applies():
            return None
        reader = self._safetensors_readers.get(submodel_type)
        if reader == "mmap" or (
            reader == "auto"
            and model_path.suffix.lower() == ".safetensors"
            and safetensors_backend(model_path) == "mmap"
        ):
            # A selected subset (e.g. Anima) can retain a view of the entire mapped file.
            file_bytes = model_path.stat().st_size if reader == "auto" else size_fs
            return MappedSafetensors.for_load(
                file_bytes,
                layerwise_storage=self._decision(config, submodel_type).layerwise_storage,
                file_name=model_path.name,
            )
        return None

    def _tokenizer_sizing(
        self, config: AnyModelConfig, model_path: Path, submodel_type: Optional[SubModelType]
    ) -> TokenizerSizing | None:
        """Return the tokenizer's directory and cold allowance, or None for other sizing policies."""
        return None

    def get_size_fs(
        self, config: AnyModelConfig, model_path: Path, submodel_type: Optional[SubModelType] = None
    ) -> int:
        """Get the size of the model on disk."""
        tokenizer = self._tokenizer_sizing(config, model_path, submodel_type)
        if tokenizer is not None:
            return tokenizer.estimates(include_host=False)[0]
        # Size the folder the model will actually be loaded from. This has to track
        # `resolve_submodel_path`, or a pipeline whose index calls its CLIP encoder `clip_encoder`
        # gets sized at the non-existent `text_encoder/` — 0 bytes — and `make_room()` reserves
        # nothing before a multi-GB component is read. The conventional case is unchanged: only a
        # component recorded somewhere other than its slot name takes the branch below.
        subfolder = submodel_type.value if submodel_type else None
        if submodel_type is not None:
            conventional = model_path / submodel_type.value
            resolved = resolve_submodel_path(config, submodel_type, conventional)
            if resolved != conventional:
                try:
                    subfolder = resolved.relative_to(model_path).as_posix()
                except ValueError:
                    # Recorded outside this model's directory — size that directory directly.
                    model_path, subfolder = resolved, None

        return calc_model_size_by_fs(
            model_path=model_path,
            subfolder=subfolder,
            variant=config.repo_variant if isinstance(config, Diffusers_Config_Base) else None,
        )

    def _admit_cold_load(
        self, config: AnyModelConfig, model_path: Path, submodel_type: Optional[SubModelType] = None
    ) -> None:
        self._ram_cache.memory_manager.admit_load(
            lambda include_host: self._get_load_size_estimates(
                config, model_path, submodel_type, include_host=include_host
            )
        )

    def _get_host_bytes_needed(
        self, config: AnyModelConfig, model_path: Path, submodel_type: Optional[SubModelType] = None
    ) -> int | None:
        """Total cold-load host peak for work done before a loader can make its normal reservation."""
        tokenizer = self._tokenizer_sizing(config, model_path, submodel_type)
        return tokenizer.estimates(include_host=True)[1] if tokenizer is not None else None

    @staticmethod
    def _fp8_storage_asked_for(config: AnyModelConfig, submodel_type: Optional[SubModelType]) -> bool:
        """Whether this record asks for FP8 Storage on a component that could take it.

        The half of the gate that is about the *request* rather than about the model kind or the
        device. Shared with `_report_inert_fp8_request`, which has to ask the same question from the
        other side: restating it there is how two answers drift apart, which is the defect this whole
        change is about.

        `getattr`, because `AnyModelConfig` is a union and only some members carry default settings.
        Text encoders, tokenizers, schedulers and VAEs never take the cast whatever the record says.
        """
        if submodel_type in _FP8_EXCLUDED_SUBMODEL_TYPES:
            return False
        return resolve_weight_storage(getattr(config, "default_settings", None)) == "fp8"

    def _should_use_fp8(self, config: AnyModelConfig, submodel_type: Optional[SubModelType] = None) -> bool:
        """Check if FP8 layerwise casting should be applied to a model."""
        return self._decision(config, submodel_type).layerwise_storage

    def _report_inert_fp8_request(self, config: AnyModelConfig, submodel_type: Optional[SubModelType]) -> None:
        """Say so when a record asks for FP8 Storage that this kind of model cannot take.

        Nothing else would. A loader that does not implement the cast never calls `_should_use_fp8`
        either, so until now the setting was ignored without a word -- the failure mode this whole
        change is about. The control is no longer offered for such models, and identification no longer
        writes one, but records from before this change still carry the value. Those are left alone: the
        setting is inert, and if such a loader later implements the cast the stored request starts being
        honoured, which is what its owner asked for.

        Once per cold load, and only for the submodel that would have been cast, so a Main model does
        not repeat it for its tokenizer and its VAE.
        """
        if not self._fp8_storage_asked_for(config, submodel_type):
            return
        verdict = fp8_storage_verdict(config.base, config.type, config.format)
        if not verdict.supported:
            self._logger.info(f"FP8 Storage is set for '{config.name}' but does nothing here: {verdict.reason}")

    def _keep_fp8_weights(self, config: AnyModelConfig, submodel_type: Optional[SubModelType] = None) -> bool:
        """Whether a checkpoint's fp8 weights should stay packed rather than be folded into bf16.

        Two consumers want them packed, and either is enough:

        - the fp8 matmul (`fp8_compute`), which runs on them directly;
        - FP8 Storage asked of this model, because the checkpoint's own per-tensor scale is exact
          while the layerwise cast of a *folded* weight has no scale at all and rounds to unscaled
          fp8 -- measured on FLUX.2 Klein 4B, that loses ~3% of the weights to underflow for the
          same one byte per weight.

        Kept weights are dequantized with their scale on each forward (`CustomLinear`), so the
        storage branch trades a little speed for half the VRAM -- the cost is not measured here, but
        it replaces the upcast the storage cast used to perform per forward anyway. With neither
        consumer asking, folding is right: packed weights would pay that per-forward work to save
        memory nobody asked to save. `_should_use_fp8` already requires the device to support fp8
        storage, so an unsupported device keeps the folding path.
        """
        return self._decision(config, submodel_type).keep_checkpoint_fp8

    def _uses_fp8_compute(self, device: torch.device) -> bool:
        assert self._load_decision is not None
        return self._load_decision.device == device and self._load_decision.fp8_compute

    def _fp8_kept_reason(self) -> str:
        """Why checkpoint FP8 weights remain packed, for the load diagnostic.

        Legacy paths distinguish native compute from storage-only retention. Migrated transformers
        retain published FP8 by storage policy and device support, while compute selection remains
        independent. Do not imply retained weights always dequantize because native dispatch may be on.
        """
        decision = self._load_decision
        if (
            decision is not None
            and "dense" in weight_storage_options(decision.config.base, decision.config.type, decision.config.format)
            and decision.submodel_type == SubModelType.Transformer
        ):
            return (
                f"{decision.weight_storage} selection preserved published FP8 storage; "
                "fp8_compute selects execution independently"
            )
        if self._uses_fp8_compute(self._torch_device):
            return "fp8_compute, so eligible layers can run on the fp8 tensor cores"
        return "FP8 Storage, dequantized per forward"

    def _apply_fp8_layerwise_casting(
        self, model: AnyModel, config: AnyModelConfig, submodel_type: Optional[SubModelType] = None
    ) -> AnyModel:
        """Apply FP8 layerwise casting to a model if enabled in its config."""
        if not self._should_use_fp8(config, submodel_type):
            return model

        # The cast is not idempotent: on a second pass the first parameter is already fp8, so the
        # compute dtype below would be derived as float8. The marker is set by
        # `_apply_fp8_to_nn_module`, so its presence means this model has already been cast.
        if isinstance(model, torch.nn.Module) and getattr(model, FP8_COMPUTE_DTYPE_ATTR, None) is not None:
            return model

        # A checkpoint that already ships fp8 weights has nothing to gain from this cast -- they are
        # already one byte per parameter -- and everything to lose. The cast installs hooks that
        # restore the compute dtype before every forward, so:
        #   - with the fp8 matmul, `CustomLinear._can_use_fp8_matmul` no longer sees an fp8 weight
        #     and silently falls back to the dequantized path, making the VRAM toggle *slower*;
        #   - without it, a scaled-fp8 weight is upcast with its `weight_scale` never applied, i.e.
        #     off by 1/weight_scale on every kept layer, and a model whose first parameter is fp8
        #     derives an fp8 `compute_dtype`, which `set_fp8_compute_dtype` refuses outright.
        # It therefore keys on the weights the model actually holds, not on which consumer kept
        # them: FP8 Storage keeps scaled weights packed too, so the matmul is no longer the only
        # way to arrive here.
        if isinstance(model, torch.nn.Module):
            already_fp8 = count_fp8_weights(model)
            if already_fp8:
                self._logger.info(
                    f"FP8 storage skipped for {config.name}: {already_fp8} weight(s) are already fp8, so there is "
                    "no further VRAM to save and casting them would drop the scales they are stored with."
                )
                return model

        # A quantized build leaves its timestep, input/output, modulation and text layers dense, at the precision the
        # build chose. For int8 an unscaled e4m3 cast flushes small weights there to zero (94.8% of MOSS-Image int8's
        # `time_embedding.2`) and moved Krea-2 int8's step-0 output error from 1.9% to 2.8%, for a saving of 0-7% of
        # the model, so a scheme keeps its build as shipped unless it sets `leaves_dense_layers_to_fp8_storage`. After
        # the fp8 check so that a model holding fp8 weights gets the single "already fp8" notice.
        if isinstance(model, torch.nn.Module) and any(
            isinstance(module, DequantizingLinear) and not module.leaves_dense_layers_to_fp8_storage
            for module in model.modules()
        ):
            self._logger.info(
                f"FP8 Storage skipped for {config.name} - this quantized build keeps its quantized layers as "
                "stored and its other layers in the precision the build chose."
            )
            return model

        storage_dtype = torch.float8_e4m3fn
        compute_dtype = self._torch_dtype

        # Detect the model's current dtype to use as compute dtype, since models
        # (e.g. Flux) may require a specific dtype (bf16) that differs from the global torch dtype (fp16).
        #
        # The first *floating-point* param, and never a float8 one. A bare `next(model.parameters())`
        # reads whatever comes first, and `_is_quantized_param` below exists precisely because a
        # checkpoint quantized by an external tool can reach here with packed `uint8` weights. One of
        # those as the leading param would be recorded as the compute dtype, so the cast hooks would
        # widen every other layer to `uint8` and `get_model_compute_dtype` would hand `uint8` to the
        # denoise loop — finite garbage, nothing logged. A float8 leading param is skipped for the
        # same reason `set_fp8_compute_dtype` rejects one: it is storage, not arithmetic.
        #
        # Parameters of `_keep_in_fp32_modules` are skipped too, by the same name rule as diffusers'
        # `get_parameter_dtype`: they stay float32 on purpose and say nothing about the dtype the
        # other layers compute in (Wan's `scale_shift_table` is registered first and would make
        # every fp8 weight widen to float32).
        if isinstance(model, torch.nn.Module):
            keep_fp32 = _declared_patterns(model, "_keep_in_fp32_modules")
            float_params = [
                (name, p)
                for name, p in model.named_parameters()
                if p.is_floating_point() and p.dtype not in FP8_STORAGE_DTYPES
            ]
            # When every float is kept in float32 there is nothing else to read; like diffusers, take the first.
            compute_dtype = next(
                (p.dtype for name, p in float_params if not any(m in name for m in keep_fp32)),
                float_params[0][1].dtype if float_params else compute_dtype,
            )

        # We use our own hook-based path for every nn.Module — including diffusers ModelMixin —
        # rather than `model.enable_layerwise_casting()`. Diffusers' LayerwiseCastingHook installs
        # an instance-level `forward` attribute that captures the original `Linear.forward` in a
        # closure. `ModelCache.put()` later runs `apply_custom_layers_to_model`, which constructs a
        # new `CustomLinear` sharing the original Linear's `__dict__` — so the diffusers wrapper
        # carries over and routes calls back to the captured original forward, silently bypassing
        # `CustomLinear.forward` and its `cast_to_device` autocast. With partial loading (e.g. FLUX.2
        # Klein 9B) some weights stay on CPU, the diffusers pre_forward only casts dtype, and
        # `F.linear` then sees input on cuda and weight on cpu. Our `register_forward_pre_hook` /
        # `register_forward_hook` path fires around `nn.Module._call_impl` without replacing
        # `forward`, so `CustomLinear.forward` is still reached.
        if isinstance(model, torch.nn.Module):
            self._apply_fp8_to_nn_module(
                model,
                storage_dtype=storage_dtype,
                compute_dtype=compute_dtype,
                extra_skip_patterns=_model_declared_skip_patterns(model),
            )
        else:
            return model

        param_bytes = sum(p.nelement() * p.element_size() for p in model.parameters())
        self._logger.info(
            f"FP8 layerwise casting enabled for {config.name} "
            f"(storage=float8_e4m3fn, compute={compute_dtype}, "
            f"param_size={param_bytes / (1024**2):.0f}MB)"
        )
        return model

    @staticmethod
    def _apply_fp8_to_nn_module(
        model: torch.nn.Module,
        storage_dtype: torch.dtype,
        compute_dtype: torch.dtype,
        extra_skip_patterns: tuple[str, ...] = (),
        skip: Optional[Callable[[str, torch.nn.Module], bool]] = None,
    ) -> None:
        """Apply FP8 layerwise casting to a plain nn.Module.

        Mirrors diffusers' `apply_layerwise_casting` semantics: only the layer classes in
        `_FP8_SUPPORTED_PYTORCH_LAYERS` are cast, and modules whose dotted path matches any of
        `_FP8_DEFAULT_SKIP_PATTERNS` (norm, pos_embed, patch_embed, proj_in/out) are skipped.
        Without the skip list, precision-sensitive tiny learned scalars (e.g. FLUX RMSNorm.scale)
        get crushed to FP8 and quality degrades noticeably.

        `extra_skip_patterns` carries the model's own declared exclusions (see
        `_model_declared_skip_patterns`), which are model-specific and cannot be inferred from
        layer types or generic name patterns.

        `skip` excludes further modules by (dotted name, module). Its one caller uses it to leave
        scaled-fp8 layers alone: those already hold fp8 weights plus a `weight_scale`, and the cast
        hooks installed here would upcast them *without* applying that scale — a silently wrong
        weight. Casting only the remainder lets a partly-quantized checkpoint (fp8 language model,
        bf16 visual tower) end up fully fp8-resident.

        Modules holding already-quantized weights are skipped regardless of their class. This is a
        backstop behind the format check in `_should_use_fp8`, which cannot see quantization that
        is not reflected in the model's format (e.g. a `diffusers`-format checkpoint whose weights
        were quantized by an external tool).

        Records the compute dtype on the model. After the cast, `model.dtype` reports the float8
        storage dtype, which must never be used to create or cast tensors — torch has no arithmetic
        kernels for it (see `get_model_compute_dtype`). The marker is set here rather than at the
        call sites so a new caller cannot forget it.
        """
        set_fp8_compute_dtype(model, compute_dtype)

        skip_patterns = _FP8_DEFAULT_SKIP_PATTERNS + tuple(extra_skip_patterns)
        for module_name, module in model.named_modules():
            if not isinstance(module, _FP8_SUPPORTED_PYTORCH_LAYERS):
                continue
            if any(re.search(pattern, module_name) for pattern in skip_patterns):
                # A pattern skip means "this module computes in `compute_dtype`", so a weight that
                # arrived already float8 contradicts it: nothing casts it back and no pre-hook is
                # installed here. What that costs depends on the layer class, because only some of
                # them get an fp8-capable wrapper from `apply_custom_layers_to_model`:
                #
                #  - `Linear` and `Conv2d` need nothing. `CustomLinear` dequantizes an unscaled fp8
                #    weight and `CustomConv2d` casts it; both round-trips are value-exact.
                #  - `Conv1d`'s wrapper only moves the weight to the device, and `Conv3d` plus the
                #    three `ConvTranspose` classes have no wrapper at all. Their forward raises
                #    "Input type ... and weight type ... should be the same", mid-generation.
                #  - `CustomEmbedding` never touches the dtype, so the lookup hands a float8 tensor
                #    to the next op, which has no kernel for it.
                #
                # So six of the eight classes in `_FP8_SUPPORTED_PYTORCH_LAYERS` do need the weights
                # put back, and the default patterns name exactly where they live: `patch_embed.proj`
                # is a `Conv3d` in video and VL towers, `pos_embed` an `Embedding`. Reachable
                # whenever a loader keeps checkpoint fp8 weights and then asks for fp8 storage on
                # the remainder (the Qwen3-VL encoder does exactly this), so restore here rather
                # than rely on the loader's own skip list never naming the same module as this one.
                ModelLoader._restore_compute_dtype(module, compute_dtype)
                continue
            if skip is not None and skip(module_name, module):
                # A caller-supplied skip is different: its one user excludes scaled-fp8 layers,
                # which are *meant* to stay quantized and go through `_scaled_mm` with their
                # `weight_scale`. Upcasting those would drop the scale. Leave them exactly as they
                # are.
                continue
            params = list(module.parameters(recurse=False))
            if not params:
                continue
            if any(_is_quantized_param(p) for p in params):
                continue

            for param in params:
                param.data = param.data.to(storage_dtype)

            ModelLoader._wrap_forward_with_fp8_cast(module, compute_dtype)

    @staticmethod
    def _restore_compute_dtype(module: torch.nn.Module, compute_dtype: torch.dtype) -> None:
        """Cast a skipped module's float8 params back to the dtype it is expected to compute in.

        Only float8 params are touched, and only the storage dtypes — a quantized param (GGUF, NF4,
        bitsandbytes) is left to its own kernels. A scaled-fp8 layer (fp8 weight plus `weight_scale`)
        is not raw codes either: `CustomLinear` dequantizes it with its scale, while a plain upcast
        here would drop the scale.

        The widened params cost more than `predict_cast_state_dict_size(keep_fp8=True)` reserved for
        them, since a caller that keeps checkpoint fp8 does not know this pass will give some of it
        back. It is bounded by the pattern-skipped modules, and it buys a forward that runs at all
        for the layer classes with no fp8-capable wrapper — see the call site for which those are.
        """
        if getattr(module, "weight_scale", None) is not None:
            return
        for param in module.parameters(recurse=False):
            if param.data.dtype in FP8_STORAGE_DTYPES and not _is_quantized_param(param):
                param.data = param.data.to(compute_dtype)

    @staticmethod
    def _wrap_forward_with_fp8_cast(module: torch.nn.Module, compute_dtype: torch.dtype) -> None:
        """Register pre/post forward hooks that widen params to compute dtype on entry and put the
        stored ones back on exit.

        The exit puts back the *same tensors*, rather than re-quantizing to the storage dtype. Both
        end with a param of the storage dtype, and the difference is the whole point:

        - `.to(storage_dtype)` allocates new storage. When `keep_ram_copy_of_weights` is enabled,
          `CachedModelWithPartialLoad` keeps `_cpu_state_dict = model.state_dict()`, so after
          the first forward the param pointed at a private copy while that RAM copy pinned the
          original — both live, 2 bytes per element for every param still CPU-resident, against a
          budget snapshotted at `put()` that still said 1. It healed only when the model moved to
          VRAM or was evicted, so it lasted a whole generation, and multi-GPU multiplied it: the
          `SharedCpuWeightsStore` canonical tensor stayed pinned while each device detached its own.
        - Putting the stored tensor back also skips the fp8 round trip entirely. Only the widening
          cast remains, one per forward instead of two, and the exit allocates nothing at all.

        The cost is that the stored tensor stays alive for the duration of the forward, so the module
        in flight holds storage + compute dtype at once rather than just compute. That is one module
        at a time and bounded by the largest layer.

        We use hooks (rather than overriding `module.forward`) for two reasons:

        1. **Correct dispatch after `apply_custom_layers_to_model`.** `ModelCache.put()` calls
           `apply_custom_layers_to_model`, which creates a NEW `CustomLinear` instance and
           shares the original `Linear.__dict__` (see `wrap_custom_layer`). Anything stored in
           that dict — including an instance-level `forward` attribute — gets carried over to
           the new object. An overridden `forward` would close over the OLD instance, so calls
           to the new `CustomLinear` would silently route to `Linear.forward(old_instance, ...)`
           and bypass the LoRA-patch-aware branch in `CustomLinear.forward`. Hooks, by contrast,
           live in `_forward_hooks` / `_forward_pre_hooks` and are dispatched by
           `nn.Module.__call__` with the *actual* called instance — so they run on the new
           `CustomLinear` and the class's `forward` is still resolved normally.

        2. **Exception safety.** `register_forward_hook(..., always_call=True)` fires the
           post-hook even when `forward` raises. The plain pre-hook/post-hook pair without
           `always_call` would leave params in compute dtype on exception, defeating FP8
           storage savings and making cache size accounting stale.
        """

        def pre_hook(mod: torch.nn.Module, _args: object) -> None:
            state = getattr(mod, _FP8_STORED_WEIGHTS_ATTR, None)
            if state is not None:
                # Already inside a forward on this module. The outermost call owns the restore;
                # widening again would stash the *widened* tensor as if it were the stored one.
                state["depth"] += 1
                return
            stored = [(p, p.data) for p in mod.parameters(recurse=False)]
            # Installed *before* the widening, not after. The widening asks for twice the param's
            # storage on a device the cache deliberately drives to its ceiling, so it is the most
            # likely allocation here to raise; `always_call=True` then runs the post-hook, and if
            # the record were not in place yet it would find nothing to put back and leave the
            # already-widened params in compute dtype — permanently, because the next forward would
            # record *those* as the stored ones.
            setattr(mod, _FP8_STORED_WEIGHTS_ATTR, {"depth": 1, "stored": stored})
            for p, data in stored:
                p.data = data.to(compute_dtype)

        def post_hook(mod: torch.nn.Module, _args: object, _output: object) -> None:
            state = getattr(mod, _FP8_STORED_WEIGHTS_ATTR, None)
            if state is None:
                return
            state["depth"] -= 1
            if state["depth"] > 0:
                return
            setattr(mod, _FP8_STORED_WEIGHTS_ATTR, None)
            for p, data in state["stored"]:
                p.data = data

        module.register_forward_pre_hook(pre_hook)
        module.register_forward_hook(post_hook, always_call=True)

    def _try_adopt_shared_weights(self, cache_key: str, adoption: SharedCpuWeightsPin) -> torch.nn.Module | None:
        """Build this model by adopting another device's already-resident CPU weights, skipping the
        disk read entirely.

        Returns the constructed model, or None if adoption is unavailable or fails for any reason (in
        which case the caller loads the model from disk normally). Loader-agnostic: it deep-copies the
        meta-weight shell that the first device registered (`_build_meta_shell`) and assigns the
        shared canonical weights into the copy — no per-loader architecture knowledge required, and
        fp8 cast hooks carried by the shell are preserved automatically.

        The pin protects shell and weights during the clone. Admission keeps the pin only when
        the cache can use a zero reservation. Peer eviction may run under the model load lock.
        """
        try:
            # Independent module per device (its params will be moved to its own GPU); deep-copying an
            # all-meta shell is cheap (no weight data). assign=True then re-points the copy's
            # parameters at the shared canonical tensors with no allocation.
            model = copy.deepcopy(adoption.shell)
            model.load_state_dict(adoption.state_dict, assign=True)
            # Safety net: if anything is left on the meta device (e.g. a persistent buffer somehow
            # missing from the canonical state dict) the model would silently produce wrong results.
            for tensor in itertools.chain(model.parameters(), model.buffers()):
                if tensor.is_meta:
                    raise RuntimeError("adopted model has tensors left on the meta device")
        except Exception as e:
            # Adoption is best-effort; never let it break a load. Fall back to a normal disk load.
            self._logger.warning(
                f"Could not adopt shared CPU weights for '{cache_key}' ({e!r}); loading from disk instead."
            )
            return None

        self._logger.info(
            f"Adopted shared CPU weights for '{cache_key}' from another device's cache (skipped disk load)."
        )
        return model

    @staticmethod
    def _build_meta_shell(model: AnyModel) -> Optional[torch.nn.Module]:
        """Return an empty, meta-weight structural clone of `model`, or None if it can't be cloned.

        The clone has the identical module structure, registered hooks (e.g. the fp8 layerwise-cast
        hooks), and non-persistent buffers as `model`, but every parameter and persistent buffer is
        replaced by a 0-byte tensor on the `meta` device. A second device adopts it by deep-copying
        and assigning the shared canonical weights — so this works for every model family (diffusers,
        single-file checkpoint, GGUF, transformers) without any per-loader code.

        Best-effort: returns None on any failure (the model then simply isn't adoptable, and the next
        device loads it from disk as before).
        """
        if not isinstance(model, torch.nn.Module):
            return None

        def _meta_like(t: torch.Tensor) -> torch.Tensor:
            # A 0-byte stand-in with the same logical shape/dtype as `t`; replaced by the canonical
            # tensor on adoption (load_state_dict(assign=True)), so only its shape needs to match.
            # `torch.empty_like` is preferred (preserves layout etc.) but is NOT implemented by some
            # tensor subclasses — notably the GGUF `GGMLTensor`, whose `__torch_dispatch__` returns
            # NotImplemented for `aten.empty_like`. That made `_build_meta_shell` throw on the first
            # parameter of every GGUF model (e.g. a Q8_0 quantized transformer), silently disabling
            # cross-device adoption for exactly the largest models. For those, fall back to a plain
            # meta tensor built from the subclass's reported (dequantized) shape and dtype.
            try:
                return torch.empty_like(t, device="meta")
            except TypeError:
                return torch.empty(t.shape, dtype=t.dtype, device="meta")

        try:
            # Persistent buffers come from the canonical state dict on adoption, so they (like params)
            # are replaced by meta placeholders. Non-persistent buffers are NOT in the state dict, so
            # they must be carried over with real data (deepcopy copies them); they are typically
            # small (e.g. rotary-embedding tables, attention masks).
            persistent_names = set(model.state_dict().keys())
            persistent_buffer_ids = {id(b) for n, b in model.named_buffers() if n in persistent_names}

            memo: dict[int, object] = {}
            for param in model.parameters(recurse=True):
                memo[id(param)] = torch.nn.Parameter(_meta_like(param), requires_grad=param.requires_grad)
            for buffer in model.buffers(recurse=True):
                if id(buffer) in persistent_buffer_ids:
                    memo[id(buffer)] = _meta_like(buffer)

            return copy.deepcopy(model, memo)
        except Exception as e:
            # Best-effort: an un-clonable model simply isn't adoptable (the next device loads it from
            # disk). Log at debug so a newly-unadoptable model family can be diagnosed rather than
            # silently double-loading on every device.
            from invokeai.backend.util.logging import InvokeAILogger

            InvokeAILogger.get_logger().debug(
                f"Could not build meta-weight shell for {type(model).__name__} ({e!r}); model won't be adopted."
            )
            return None

    # This needs to be implemented in the subclass
    def _load_model(
        self,
        config: AnyModelConfig,
        submodel_type: Optional[SubModelType] = None,
    ) -> AnyModel:
        raise NotImplementedError
