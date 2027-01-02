"""What the node and transformer tests of region LoRAs share, for every family whose transformer sees text and image
as a sequence: random LoRAs, recorders of what a LoRA adds, and stand-ins for the services a denoise node uses."""

from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from typing import Any

import torch

from invokeai.app.invocations.fields import TensorField
from invokeai.app.invocations.model import LoRAField, ModelIdentifierField, RegionalLoRAField, TransformerField
from invokeai.backend.model_manager.taxonomy import BaseModelType, ModelType
from invokeai.backend.patches.layers.lora_layer import LoRALayer
from invokeai.backend.patches.model_patch_raw import ModelPatchRaw


def random_lora_layer(out_features: int, in_features: int, generator: torch.Generator) -> LoRALayer:
    rank = min(2, out_features, in_features)
    return LoRALayer(
        up=torch.randn((out_features, rank), generator=generator) * 0.3,
        mid=None,
        down=torch.randn((rank, in_features), generator=generator) * 0.3,
        alpha=None,
        bias=None,
    )


def random_lora(transformer: torch.nn.Module, prefix: str, seed: int, names: list[str]) -> ModelPatchRaw:
    """A rank 2 (rank 1 where a side is 1) LoRA on the named linears, keyed under `prefix`."""
    generator = torch.Generator().manual_seed(seed)
    return ModelPatchRaw(
        {prefix + name: random_lora_layer(*transformer.get_submodule(name).weight.shape, generator) for name in names}
    )


def bf16_lora(transformer: torch.nn.Module, prefix: str, seed: int, names: list[str]) -> ModelPatchRaw:
    """A `random_lora` with weights that bf16 holds exactly, for a node that always computes in bf16. It casts copies of
    the layers, which would leave the recorders with more precise weights than the ones that ran.

    Not for a node that takes its dtype from the device: the tests run it in fp32, and a LoRA that it cast to another
    dtype would go unnoticed."""
    lora = random_lora(transformer, prefix, seed, names)
    for layer in lora.layers.values():
        layer.to(dtype=torch.bfloat16)
    return lora


def _record_residuals(module: torch.nn.Module, record) -> None:
    def hook(module: torch.nn.Module, inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
        x = inputs[0][..., : module.in_features]
        residual = output - torch.nn.functional.linear(x, module.weight, module.bias)
        record(x.flatten(0, -2), residual.flatten(0, -2))

    module.register_forward_hook(hook)


def record_token_factors(module: torch.nn.Module, layer: LoRALayer) -> list[list[float]]:
    """Per forward of the linear `module`, each token's residual as a multiple of the residual of `layer` alone."""
    records: list[list[float]] = []

    def record(x: torch.Tensor, residual: torch.Tensor) -> None:
        full = x @ layer.down.to(x.dtype).T @ layer.up.to(x.dtype).T
        records.append(
            [round(float((r * f).sum() / (f * f).sum()), 3) + 0.0 for r, f in zip(residual, full, strict=True)]
        )

    _record_residuals(module, record)
    return records


# Two regions of a 96x64 image, whose token grid is 6 wide and 4 high, with a LoRA each, and a LoRA for the whole image.
TWO_REGION_LORAS = (("left", "left_third", 1.0), ("top", "top_half", 0.5))
GLOBAL_LORA = ("global", 0.75)
_TWO_REGION_FACTORS = [
    [1.0, 1.0, 0.0, 0.0, 0.0, 0.0] * 4,
    [0.5] * 12 + [0.0] * 12,
    [0.75] * 24,
]


def region_masks() -> dict[str, torch.Tensor]:
    """`left` and `right` halves of a 64x64 image, and the regions of `TWO_REGION_LORAS`."""
    masks = {name: torch.zeros(1, 64, 64, dtype=torch.bool) for name in ("left", "right")}
    masks["left"][:, :, :32] = True
    masks["right"][:, :, 32:] = True
    masks.update({name: torch.zeros(1, 64, 96, dtype=torch.bool) for name in ("left_third", "top_half")})
    masks["left_third"][:, :, :32] = True
    masks["top_half"][:, :32, :] = True
    return masks


def two_region_patches(module: torch.nn.Linear, prefix: str, name: str) -> dict[str, ModelPatchRaw]:
    """The LoRAs of `TWO_REGION_LORAS` and `GLOBAL_LORA` by key. Each adds to one output channel of its own, which
    tells apart what each of them adds to every token."""
    out_features, in_features = module.weight.shape
    patches = {}
    for channel, key in enumerate([*(key for key, _, _ in TWO_REGION_LORAS), GLOBAL_LORA[0]]):
        up = torch.zeros(out_features, 1)
        up[channel] = 1.0
        layer = LoRALayer(up=up, mid=None, down=torch.ones(1, in_features), alpha=None, bias=None)
        patches[key] = ModelPatchRaw({prefix + name: layer})
    return patches


def record_two_region_factors(module: torch.nn.Module) -> list[torch.Tensor]:
    """Per forward of `module`, `(LoRA, token)`: the weight with which each of `two_region_patches` reached it."""
    records: list[torch.Tensor] = []

    def record(x: torch.Tensor, residual: torch.Tensor) -> None:
        records.append((residual[:, :3] / x.sum(dim=-1, keepdim=True)).T)

    _record_residuals(module, record)
    return records


def assert_two_region_factors(records: list[torch.Tensor]) -> None:
    assert records
    for factors in records:
        torch.testing.assert_close(factors, torch.tensor(_TWO_REGION_FACTORS), atol=1e-3, rtol=0)


class ModelInfo:
    """Stands in for the model cache's `LoadedModel`."""

    def __init__(self, model: Any, file_size: int = 0) -> None:
        self.model = model
        self.config = SimpleNamespace(file_size=file_size)
        self.working_memory: Any = None

    def model_in_ram(self) -> Any:
        return nullcontext(self.model)

    @contextmanager
    def model_on_device(self, **kwargs: Any):
        self.working_memory = kwargs.get("working_memory")
        yield ({}, self.model)


def model_id(key: str, base: BaseModelType, model_type: ModelType = ModelType.LoRA) -> ModelIdentifierField:
    return ModelIdentifierField(key=key, hash=f"hash-{key}", name=key, base=base, type=model_type)


def regional_lora_field(
    base: BaseModelType, weight: float = 1.0, mask: str = "left", key: str = "lora"
) -> RegionalLoRAField:
    return RegionalLoRAField(lora=model_id(key, base), weight=weight, mask=TensorField(tensor_name=mask))


def transformer_field(
    base: BaseModelType, *regional_loras: RegionalLoRAField, loras: list[LoRAField] | None = None
) -> TransformerField:
    main = model_id("main", base, ModelType.Main)
    return TransformerField(transformer=main, loras=loras or [], regional_loras=list(regional_loras))


def two_region_transformer_field(base: BaseModelType) -> TransformerField:
    key, weight = GLOBAL_LORA
    return transformer_field(
        base,
        *(regional_lora_field(base, weight, mask, key) for key, mask, weight in TWO_REGION_LORAS),
        loras=[LoRAField(lora=model_id(key, base), weight=weight)],
    )


def node_context(
    *,
    transformer: ModelInfo,
    loras: dict[str, ModelPatchRaw],
    config: Any,
    conditionings: dict[str, Any],
    tensors: dict[str, torch.Tensor] | None = None,
    step=lambda *_: None,
    lora_file_size: int = 0,
) -> SimpleNamespace:
    """The services a denoise node uses. `context.models.loads` lists the keys of the models it loaded."""
    all_tensors = {**region_masks(), **(tensors or {})}
    loads: list[str] = []

    def load(identifier: ModelIdentifierField) -> ModelInfo:
        loads.append(identifier.key)
        return ModelInfo(loras[identifier.key], lora_file_size) if identifier.key in loras else transformer

    return SimpleNamespace(
        models=SimpleNamespace(load=load, loads=loads, get_config=lambda _identifier: config),
        conditioning=SimpleNamespace(load=lambda name: conditionings[name]),
        tensors=SimpleNamespace(load=lambda name: all_tensors[name]),
        util=SimpleNamespace(sd_step_callback=step, flux_step_callback=step, flux2_step_callback=step),
        logger=SimpleNamespace(warning=lambda _message: None, debug=lambda _message: None),
    )
