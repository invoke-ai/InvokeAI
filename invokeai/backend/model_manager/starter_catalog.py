"""Resolve the install catalog against the running server's hardware and model library."""

import shutil
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal, Self

import psutil
import torch
from pydantic import BaseModel

from invokeai.backend.model_manager.configs.factory import AnyModelConfig
from invokeai.backend.model_manager.configs.roles import role_variant, serves_as
from invokeai.backend.model_manager.starter_metadata import SERIES, WEIGHTS, Series, Weight
from invokeai.backend.model_manager.starter_models import STARTER_MODELS, common, wan
from invokeai.backend.model_manager.starter_models.flux import flux_fill
from invokeai.backend.model_manager.starter_models.sd_1 import deliberate_inpainting_sd1, dreamshaper_8_inpainting_sd1
from invokeai.backend.model_manager.starter_models.sdxl import juggernaut_sdxl
from invokeai.backend.model_manager.starter_models.types import StarterModel, StarterModelWithoutDependencies
from invokeai.backend.model_manager.starter_models.z_image import z_image_turbo_int8
from invokeai.backend.model_manager.taxonomy import (
    BaseModelType,
    ModelFormat,
    ModelType,
    Qwen3VariantType,
    WanVariantType,
)
from invokeai.backend.util.devices import TorchDevice, device_has_dedicated_vram

if TYPE_CHECKING:
    from invokeai.app.services.config.config_default import InvokeAIAppConfig


class UnknownGenerationDevice(ValueError):
    """The requested preview device has no worker on this server."""


class StarterDevice(BaseModel):
    id: str
    name: str
    kind: str
    memory_bytes: int | None


class StarterOffer(BaseModel):
    source: str
    width: int
    height: int
    steps: int
    evidence: str


class StarterFile(BaseModel):
    source: str
    role: str
    size_bytes: int | None
    installed_key: str | None
    missing_key: str | None = None


Fit = Literal["fits", "slower", "blocked", "unknown"]


class StarterBuild(BaseModel):
    source: str
    label: str
    meaning: str
    memory_bytes: int | None
    download_bytes: int | None
    fit: Fit
    reason: str | None
    estimated: bool
    gated: bool | None
    files: list[StarterFile]
    storage_format: ModelFormat | None = None


class StarterRow(BaseModel):
    name: str
    summary: str
    scope: Literal["models", "addons", "components"]
    task: str
    license: str | None
    builds: list[StarterBuild]


class StarterCatalog(BaseModel):
    devices: list[StarterDevice]
    ram_bytes: int | None
    free_bytes: int | None
    rows: list[StarterRow]
    offer: StarterOffer | None


_GIB = 2**30

_ADD_ONS = {
    ModelType.ControlNet: "Control",
    ModelType.ControlLoRa: "Control",
    ModelType.T2IAdapter: "Control",
    ModelType.IPAdapter: "Reference",
    ModelType.FluxRedux: "Reference",
    ModelType.LoRA: "LoRA",
    ModelType.TextualInversion: "Embedding",
    ModelType.PiDDecoder: "Upscale",
    ModelType.SpandrelImageToImage: "Upscale",
}

_COMPONENTS = {
    ModelType.VAE: "VAE",
    ModelType.TinyAutoencoder: "Live previews",
    ModelType.CLIPVision: "Image encoder",
    ModelType.SigLIP: "Image encoder",
    ModelType.Qwen3VLVisionTower: "Vision tower",
    ModelType.TextLLM: "Prompt expansion",
    ModelType.LlavaOnevision: "Image to prompt",
    ModelType.LTX2DurationHead: "Duration",
}

_QWEN3_VARIANTS = {
    common.z_image_qwen3_encoder.source: Qwen3VariantType.Qwen3_4B,
    common.z_image_qwen3_encoder_fp4.source: Qwen3VariantType.Qwen3_4B,
    common.z_image_qwen3_encoder_int8.source: Qwen3VariantType.Qwen3_4B,
    common.z_image_qwen3_encoder_quantized.source: Qwen3VariantType.Qwen3_4B,
    common.flux2_klein_qwen3_4b_encoder.source: Qwen3VariantType.Qwen3_4B,
    common.flux2_klein_qwen3_4b_encoder_fp4.source: Qwen3VariantType.Qwen3_4B,
    common.flux2_klein_qwen3_8b_encoder.source: Qwen3VariantType.Qwen3_8B,
    common.flux2_klein_qwen3_8b_encoder_fp4.source: Qwen3VariantType.Qwen3_8B,
    common.flux2_klein_qwen3_8b_encoder_int8.source: Qwen3VariantType.Qwen3_8B,
    common.anima_qwen3_encoder.source: Qwen3VariantType.Qwen3_06B,
}


class InstalledStarters:
    """Index one library read. A compatible companion does not mean every build of it is installed."""

    def __init__(self, models: list[AnyModelConfig], is_missing: Callable[[AnyModelConfig], bool] = lambda _: False):
        self._is_missing = is_missing
        self._missing: dict[str, bool] = {}
        self.sources: dict[str, list[AnyModelConfig]] = {}
        self.names = {(m.name, m.base, m.type): m for m in models}
        self.qwen3: dict[str, list[AnyModelConfig]] = {}
        for model in models:
            self.sources.setdefault(model.source, []).append(model)
            if serves_as(model, ModelType.Qwen3Encoder) and (variant := role_variant(model, ModelType.Qwen3Encoder)):
                self.qwen3.setdefault(variant, []).append(model)

    def _matches(
        self, starter: StarterModelWithoutDependencies, *, companion: bool, legacy: bool
    ) -> Iterator[AnyModelConfig]:
        for source in (starter.source, *starter.previous_sources):
            for record in self.sources.get(source, ()):
                if serves_as(record, starter.type):
                    yield record
        # Qwen3-VL edit encoders, paired transformers and other roles require their exact source.
        if companion or legacy:
            if variant := _QWEN3_VARIANTS.get(starter.source):
                yield from self.qwen3.get(variant, ())
        if legacy:
            for name in (starter.name, *starter.previous_names):
                if record := self.names.get((name, starter.base, starter.type)):
                    yield record

    def find(
        self, starter: StarterModelWithoutDependencies, *, companion: bool = False, legacy: bool = False
    ) -> tuple[AnyModelConfig | None, str | None]:
        """Return a usable record, or the first matching record needing recovery if none are usable."""
        missing_key = None
        for record in self._matches(starter, companion=companion, legacy=legacy):
            if record.key not in self._missing:
                self._missing[record.key] = self._is_missing(record)
            if not self._missing[record.key]:
                return record, None
            missing_key = missing_key or record.key
        return None, missing_key

    def legacy_model(self, model: StarterModel) -> StarterModel:
        return model.model_copy(
            update={
                "is_installed": self.find(model, legacy=True)[0] is not None,
                "dependencies": [d for d in model.dependencies or [] if self.find(d, companion=True)[0] is None],
            }
        )


def _device_info(device: torch.device) -> StarterDevice:
    kind = "rocm" if device.type == "cuda" and torch.version.hip else device.type
    memory = None
    # Reading properties avoids reserving a CUDA context on every worker device for this HTTP request.
    try:
        if device_has_dedicated_vram(device):
            backend = torch.cuda if device.type == "cuda" else torch.xpu
            memory = backend.get_device_properties(device).total_memory
        elif device.type == "mps":
            memory = torch.mps.recommended_max_memory()
    except (AssertionError, AttributeError, OSError, RuntimeError, ValueError):
        pass
    name = "Apple Silicon" if kind == "mps" else TorchDevice.get_device_name(device)
    return StarterDevice(id=str(device), name=name, kind=kind, memory_bytes=memory or None)


@dataclass(frozen=True)
class StarterHardware:
    devices: tuple[StarterDevice, ...]
    ram: int | None
    free: int | None
    fp16: bool
    working_memory: int
    partial_loading: bool

    @classmethod
    def measure(cls, devices: tuple[torch.device, ...], config: "InvokeAIAppConfig") -> Self:
        devices = devices or (TorchDevice.choose_torch_device(),)
        try:
            free = shutil.disk_usage(config.models_path).free
        except OSError:
            free = None
        try:
            ram = psutil.virtual_memory().total
        except OSError:
            ram = None
        try:
            # Match the installer's repository variant. Fall back to the larger download when unavailable.
            fp16 = TorchDevice.choose_torch_dtype() == torch.float16
        except (AssertionError, AttributeError, OSError, RuntimeError, ValueError):
            fp16 = False
        return cls(
            devices=tuple(_device_info(device) for device in devices),
            ram=ram,
            free=free,
            fp16=fp16,
            working_memory=int((config.device_working_mem_gb + config.reserve_vram_gb) * _GIB),
            partial_loading=config.enable_partial_loading,
        )


def _reference_offer(hardware: StarterHardware) -> StarterOffer | None:
    # These reference profiles are for a single image. Keep estimates off the first-image path.
    if not hardware.devices or hardware.free is None or not hardware.ram:
        return None
    if (
        all(device.kind == "cuda" and round((device.memory_bytes or 0) / _GIB) == 12 for device in hardware.devices)
        and hardware.ram >= 30 * _GIB
    ):
        return StarterOffer(
            source=z_image_turbo_int8.source,
            width=1024,
            height=1024,
            steps=8,
            evidence="Reference setup · 12 GB NVIDIA",
        )
    if all(device.kind == "mps" for device in hardware.devices) and round(hardware.ram / _GIB) == 16:
        return StarterOffer(
            source=juggernaut_sdxl.source,
            width=1024,
            height=1024,
            steps=30,
            evidence="Reference setup · 16 GB Apple Silicon",
        )
    return None


def _shared_components(model: StarterModelWithoutDependencies) -> bool:
    return (
        model.type == ModelType.Main
        and model.base in (BaseModelType.LTX2, BaseModelType.MiniMaxH3)
        and model.format == ModelFormat.Diffusers
    )


def _role(model: StarterModelWithoutDependencies, primary: bool) -> str:
    if model.type == ModelType.Main:
        if _shared_components(model):
            return "Shared components"
        if model.base == BaseModelType.Ideogram4 and model.format in (
            ModelFormat.Checkpoint,
            ModelFormat.GGUFQuantized,
        ):
            return "Conditional" if primary else "Unconditional"
        if (
            model.base == BaseModelType.Wan
            and model.variant != WanVariantType.TI2V_5B
            and model.format == ModelFormat.GGUFQuantized
        ):
            return "High-noise expert" if primary else "Low-noise expert"
        return "Model"
    if model.source in _WAN_LORA_PAIRS:
        return "High-noise LoRA"
    if model.source in _WAN_LORA_PAIRS.values():
        return "Low-noise LoRA"
    return _ADD_ONS.get(model.type) or _COMPONENTS.get(model.type, "Text encoder")


_WAN_LORA_PAIRS = {
    wan.wan_22_t2v_lightning_high.source: wan.wan_22_t2v_lightning_low.source,
    wan.wan_22_i2v_lightning_high.source: wan.wan_22_i2v_lightning_low.source,
}


def _series() -> Iterator[Series]:
    yield from SERIES
    grouped = {w.model.source for series in SERIES for w in series.builds}
    partners = {
        d.source
        for m in STARTER_MODELS
        for d in m.dependencies or []
        if d.type == ModelType.Main and d.base in (BaseModelType.Wan, BaseModelType.Ideogram4)
    }
    for model in STARTER_MODELS:
        if (
            model.type == ModelType.ExternalImageGenerator
            or model.source in grouped
            or model.source in partners
            or model.source in _WAN_LORA_PAIRS.values()
        ):
            continue
        weight = WEIGHTS[model.source]
        name = model.name
        task = _role(model, True)
        if model.base == BaseModelType.StableDiffusionXLRefiner:
            task = "Refine"
        elif model.source in _WAN_LORA_PAIRS:
            task = "LoRA"
            name = name.replace(" High Noise", "")
        elif model.type == ModelType.Main and not _shared_components(model):
            inpainting = {flux_fill.source, dreamshaper_8_inpainting_sd1.source, deliberate_inpainting_sd1.source}
            task = "Edit" if model.source in inpainting else "Image"
        yield Series(name, model.description, task, weight.license, (weight,))


_CATALOG = tuple(_series())
_FIT_RANK = {"fits": 0, "slower": 1, "unknown": 2, "blocked": 3}


def _meaning(weight: Weight) -> str:
    label = weight.label
    if label.startswith("GGUF"):
        if weight.model.type == ModelType.Qwen3VLEncoder:
            return "Text only. Editing also needs a matching vision tower."
        return (
            "High fidelity, slower per step" if label.startswith("GGUF Q8") else "Compact weights, decoded at each step"
        )
    if label.startswith("FP8"):
        return "Smaller weights with FP8 storage on supported devices"
    if label.startswith("int8"):
        return "Lower memory with near-full quality"
    if label.startswith("NF4"):
        return "Compact 4-bit weights for CUDA"
    if label in ("NVFP4", "FP4 mixed"):
        return "Packed 4-bit weights, decoded per layer"
    if label == "SDNQ uint4":
        return "Compact pipeline including encoder and VAE"
    if label == "Full pipeline":
        return "Complete model folder"
    if label in ("Full", "BF16"):
        return "Reference precision"
    return weight.model.description


def _verdict(
    weights: list[Weight], hardware: StarterHardware, download: int | None, memory: int | None
) -> tuple[Fit, str | None]:
    if download is not None and hardware.free is not None and download > hardware.free:
        return "blocked", "Not enough free space in the models folder"
    if any(w.cuda_only for w in weights) and any(device.kind != "cuda" for device in hardware.devices):
        return "blocked", "Requires NVIDIA CUDA on every generation device"
    if download is None:
        return "unknown", "Download size is unavailable"
    if download and hardware.free is None:
        return "unknown", "Free space in the models folder is unavailable"
    if memory is None or not hardware.devices or not hardware.ram:
        return "unknown", "Memory requirements are unknown"
    if any(device.kind != "cpu" and not device.memory_bytes for device in hardware.devices):
        return "unknown", "Device memory is unavailable"
    # A preview can narrow this set. Normal jobs must be safe on every worker, including mixed backends.
    reason = None
    for device in hardware.devices:
        if device.kind == "cpu":
            if memory > hardware.ram:
                return "unknown", "Estimated weights exceed system memory"
            reason = "Runs on the CPU"
        elif memory + hardware.working_memory > (device.memory_bytes or 0):
            if hardware.partial_loading and device.kind in ("cuda", "rocm", "xpu") and memory < hardware.ram:
                reason = f"May stream weights from system memory on {device.name}"
            else:
                return "unknown", f"May exceed memory on {device.name}"
    return ("slower", reason) if reason else ("fits", None)


def _build(weight: Weight, installed: InstalledStarters, hardware: StarterHardware) -> StarterBuild:
    model = weight.model
    weights = [weight, *(WEIGHTS[d.source] for d in model.dependencies or [])]
    if partner := _WAN_LORA_PAIRS.get(model.source):
        weights.append(WEIGHTS[partner])
    files = []
    sizes: list[int] = []
    gates: list[bool | None] = []
    for w in weights:
        primary = w is weight
        record, missing_key = installed.find(w.model, companion=not primary)
        size = w.fp16_size if hardware.fp16 and w.fp16_size else w.size
        files.append(
            StarterFile(
                source=w.model.source,
                role=_role(w.model, primary),
                size_bytes=size,
                installed_key=record.key if record else None,
                missing_key=missing_key,
            )
        )
        resident = record.file_size if record and record.file_size else size
        if resident is not None:
            sizes.append(resident)
        if record is None:
            gates.append(w.gated)
    missing = [file.size_bytes for file in files if file.installed_key is None]
    download = None if None in missing else sum(size for size in missing if size is not None)
    # Encoder and denoiser run in sequence. Both Ideogram branches stay resident throughout denoising.
    memory = max(sizes) if len(sizes) == len(weights) else None
    if model.base == BaseModelType.Ideogram4 and model.dependencies and memory is not None:
        memory = max(
            memory, sum(size for w, size in zip(weights, sizes, strict=True) if w.model.type == ModelType.Main)
        )
    fit, reason = _verdict(weights, hardware, download, memory)
    return StarterBuild(
        source=model.source,
        label=weight.label,
        storage_format=model.format or weight.storage_format,
        meaning=_meaning(weight),
        memory_bytes=memory,
        download_bytes=download,
        fit=fit,
        reason=reason,
        estimated=fit in ("fits", "slower"),
        gated=True if any(gates) else None if None in gates else False,
        files=files,
    )


def resolve_catalog(
    installed: InstalledStarters, hardware: StarterHardware, device: str | None = None
) -> StarterCatalog:
    selected = hardware
    if device is not None:
        devices = tuple(d for d in hardware.devices if d.id == device)
        if not devices:
            raise UnknownGenerationDevice(device)
        selected = replace(hardware, devices=devices)
    reference = _reference_offer(hardware) if device is None else None
    offer = None
    rows = []
    for series in _CATALOG:
        model = series.builds[0].model
        scope = "components"
        if model.type in _ADD_ONS or model.base == BaseModelType.StableDiffusionXLRefiner:
            scope = "addons"
        elif model.type == ModelType.Main and not _shared_components(model):
            scope = "models"
        builds = [_build(w, installed, selected) for w in series.builds]
        for build in builds:
            if reference and reference.source == build.source and build.fit == "fits" and build.gated is False:
                offer = reference
                build.estimated = False
        builds.sort(key=lambda b: (_FIT_RANK[b.fit], b.download_bytes != 0, b.estimated, b.gated is not False))
        rows.append(
            StarterRow(
                name=series.name,
                summary=series.summary,
                scope=scope,
                task=series.task,
                license=series.license,
                builds=builds,
            )
        )
    rows.sort(
        key=lambda row: (_FIT_RANK[row.builds[0].fit], row.builds[0].download_bytes != 0, row.builds[0].estimated)
    )
    return StarterCatalog(
        devices=list(hardware.devices), ram_bytes=hardware.ram, free_bytes=hardware.free, rows=rows, offer=offer
    )
