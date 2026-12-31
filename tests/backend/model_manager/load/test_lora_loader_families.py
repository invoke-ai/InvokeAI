"""`LoRALoader` converts with the family registered for a model's stored type and base."""

import importlib
from collections.abc import Iterator
from logging import Logger
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from safetensors.torch import save_file

import invokeai.backend.model_manager.load.model_loaders.lora as lora_loader_module
import invokeai.backend.patches.lora_conversions.lora_families as lora_families
from invokeai.app.services.config.config_default import InvokeAIAppConfig, get_config
from invokeai.backend.model_manager.configs.factory import ModelConfigFactory
from invokeai.backend.model_manager.load.model_cache.model_cache import ModelCache
from invokeai.backend.model_manager.load.model_loaders.lora import LoRALoader
from invokeai.backend.model_manager.taxonomy import BaseModelType, ModelFormat, ModelType
from invokeai.backend.patches.lora_conversions.lora_families import LoRAFamily
from invokeai.backend.patches.model_patch_raw import ModelPatchRaw
from invokeai.backend.util.logging import InvokeAILogger
from tests.backend.model_manager.configs.lora_family_corpus import CASES

_LAYOUTS = {case.id: case.keys for case in CASES}
_CONVERSIONS = "invokeai.backend.patches.lora_conversions"
B = BaseModelType

# Every conversion a family's converter may call, by the name the table below uses.
_CONVERTERS = {
    "flux-control": (f"{_CONVERSIONS}.flux_control_lora_utils", "lora_model_from_flux_control_state_dict"),
    "flux-kohya": (f"{_CONVERSIONS}.flux_kohya_lora_conversion_utils", "lora_model_from_flux_kohya_state_dict"),
    "flux-diffusers": (
        f"{_CONVERSIONS}.flux_diffusers_lora_conversion_utils",
        "lora_model_from_flux_diffusers_state_dict",
    ),
    "flux2-diffusers": (
        f"{_CONVERSIONS}.flux_diffusers_lora_conversion_utils",
        "lora_model_from_flux2_diffusers_state_dict",
    ),
    "flux-aitoolkit": (
        f"{_CONVERSIONS}.flux_aitoolkit_lora_conversion_utils",
        "lora_model_from_flux_aitoolkit_state_dict",
    ),
    "flux-xlabs": (f"{_CONVERSIONS}.flux_xlabs_lora_conversion_utils", "lora_model_from_flux_xlabs_state_dict"),
    "flux-onetrainer": (
        f"{_CONVERSIONS}.flux_onetrainer_lora_conversion_utils",
        "lora_model_from_flux_onetrainer_state_dict",
    ),
    "flux-bfl-peft": (
        f"{_CONVERSIONS}.flux_bfl_peft_lora_conversion_utils",
        "lora_model_from_flux_bfl_peft_state_dict",
    ),
    "flux2-bfl-peft": (
        f"{_CONVERSIONS}.flux_bfl_peft_lora_conversion_utils",
        "lora_model_from_flux2_bfl_peft_state_dict",
    ),
    "krea2-control": ("invokeai.backend.krea2.control_lora", "krea2_control_lora_from_state_dict"),
    "flux3": (f"{_CONVERSIONS}.flux3_lora_conversion_utils", "lora_model_from_flux3_state_dict"),
    "moss-image": (f"{_CONVERSIONS}.moss_image_lora_conversion_utils", "lora_model_from_moss_image_state_dict"),
    "ernie-image": (f"{_CONVERSIONS}.ernie_image_lora_conversion_utils", "lora_model_from_ernie_image_state_dict"),
    "ideogram4": (f"{_CONVERSIONS}.ideogram4_lora_conversion_utils", "lora_model_from_ideogram4_state_dict"),
    "sd3": (f"{_CONVERSIONS}.sd3_lora_conversion_utils", "lora_model_from_sd3_state_dict"),
    "ltx2": (f"{_CONVERSIONS}.ltx2_lora_conversion_utils", "lora_model_from_ltx2_state_dict"),
    "minimax-h3": (f"{_CONVERSIONS}.minimax_h3_lora_conversion_utils", "lora_model_from_minimax_h3_state_dict"),
    "krea2": (f"{_CONVERSIONS}.krea2_lora_conversion_utils", "lora_model_from_krea2_state_dict"),
    "qwen-image-2.1": (
        f"{_CONVERSIONS}.qwen_image_2_1_lora_conversion_utils",
        "lora_model_from_qwen_image_21_state_dict",
    ),
    "anima": (f"{_CONVERSIONS}.anima_lora_conversion_utils", "lora_model_from_anima_state_dict"),
    "wan": (f"{_CONVERSIONS}.wan_lora_conversion_utils", "lora_model_from_wan_state_dict"),
    "z-image": (f"{_CONVERSIONS}.z_image_lora_conversion_utils", "lora_model_from_z_image_state_dict"),
    "qwen-image": (f"{_CONVERSIONS}.qwen_image_lora_conversion_utils", "lora_model_from_qwen_image_state_dict"),
    "sd": (f"{_CONVERSIONS}.sd_lora_conversion_utils", "lora_model_from_sd_state_dict"),
    "sdxl": (f"{_CONVERSIONS}.sdxl_lora_conversion_utils", "lora_model_from_sdxl_state_dict"),
}

_LORA, _CONTROL = ModelType.LoRA, ModelType.ControlLoRa
_TRANSFORMER_ONLY = {
    "transformer.transformer_blocks.0.attn.to_q.lora_A.weight": [16, 6144],
    "transformer.transformer_blocks.0.attn.to_q.lora_B.weight": [6144, 16],
}

# (layout: a corpus case id, or keys; stored type and base; the conversions that must run on it)
_DISPATCH = [
    ("flux_control_lora", _CONTROL, B.Flux, {"flux-control"}),
    ("krea2-control", _CONTROL, B.Krea2, {"krea2-control"}),
    ("flux3_lora_aitoolkit", _LORA, B.Flux3, {"flux3"}),
    ("flux_lora_kohya", _LORA, B.Flux, {"flux-kohya"}),
    ("flux_lora_diffusers", _LORA, B.Flux, {"flux-diffusers"}),
    ("flux_lora_diffusers_attention_only", _LORA, B.Flux, {"flux-diffusers"}),
    ("flux2-klein-diffusers", _LORA, B.Flux2, {"flux2-diffusers"}),
    ("flux_lora_aitoolkit", _LORA, B.Flux, {"flux-aitoolkit"}),
    ("flux_lora_xlabs", _LORA, B.Flux, {"flux-xlabs"}),
    ("flux_dora_onetrainer", _LORA, B.Flux, {"flux-onetrainer"}),
    ("flux_lokr_bfl", _LORA, B.Flux2, {"flux2-bfl-peft"}),
    ("moss_image_lora_aitoolkit", _LORA, B.MossImage, {"moss-image"}),
    ("ernie_image_lora_aitoolkit", _LORA, B.ErnieImage, {"ernie-image"}),
    ("ideogram4_lora_aitoolkit", _LORA, B.Ideogram4, {"ideogram4"}),
    ("sd3_lora_diffusers", _LORA, B.StableDiffusion3, {"sd3"}),
    ("ltx2-prefix=diffusion_model.", _LORA, B.LTX2, {"ltx2"}),
    ("h3-turbo-prefix=<none>-no-alpha", _LORA, B.MiniMaxH3, {"minimax-h3"}),
    ("krea2_lora_kohya", _LORA, B.Krea2, {"krea2"}),
    ("qwen-image-2.1-comfyui", _LORA, B.QwenImage21, {"qwen-image-2.1"}),
    ("anima_lora_peft", _LORA, B.Anima, {"anima"}),
    ("wan-native", _LORA, B.Wan, {"wan"}),
    ("z_image_lora_aitoolkit", _LORA, B.ZImage, {"z-image"}),
    ("qwen_image_lora_diffusers", _LORA, B.QwenImage, {"qwen-image"}),
    ("sd1-kohya", _LORA, B.StableDiffusion1, {"sd"}),
    ("sdxl-with-both-clips", _LORA, B.StableDiffusionXL, {"sdxl"}),
    # The stored base decides, not what the file reads as: Krea-2's explicit override installs this file.
    (_TRANSFORMER_ONLY, _LORA, B.Krea2, {"krea2"}),
    # The same BFL file under FLUX.1: its names apply as they are, where FLUX.2 renames them onto its diffusers model.
    ("flux_lokr_bfl", _LORA, B.Flux, {"flux-bfl-peft"}),
]


def _tensors(keys: dict) -> dict[str, torch.Tensor]:
    return {k: torch.zeros(()).expand(list(v[0] if isinstance(v, tuple) else v)) for k, v in keys.items()}


def _load(
    tmp_path,
    state_dict: dict[str, torch.Tensor],
    monkeypatch: pytest.MonkeyPatch,
    base: BaseModelType,
    model_type: ModelType = ModelType.LoRA,
):
    monkeypatch.setattr(lora_loader_module, "load_file", lambda *_args, **_kwargs: state_dict)
    loader = LoRALoader.__new__(LoRALoader)
    loader._logger = MagicMock(spec=Logger)
    loader._torch_dtype = torch.float32
    config = SimpleNamespace(
        path=tmp_path / "lora.safetensors", name="lora", type=model_type, base=base, format=ModelFormat.LyCORIS
    )
    return loader._load_model(config)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("layout", "model_type", "base", "conversions"),
    _DISPATCH,
    ids=[
        f"{layout if isinstance(layout, str) else 'transformer-only'}-as-{base.value}"
        for layout, _, base, _ in _DISPATCH
    ],
)
def test_the_stored_type_and_base_choose_the_conversion(
    layout: str | dict,
    model_type: ModelType,
    base: BaseModelType,
    conversions: set[str],
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    called: list[str] = []

    def spy(name: str):
        def converted(*args, **kwargs):
            called.append(name)
            return ModelPatchRaw({})

        return converted

    for name, (module, function) in _CONVERTERS.items():
        monkeypatch.setattr(importlib.import_module(module), function, spy(name))
    keys = _LAYOUTS[layout] if isinstance(layout, str) else layout

    _load(tmp_path, _tensors(keys), monkeypatch, base, model_type)

    assert sorted(called) == sorted(conversions)


def _family(name: str, marker: str, base: BaseModelType) -> LoRAFamily:
    return LoRAFamily(
        name,
        ModelType.LoRA,
        (base,),
        owns=lambda p: any(marker in key for key in p.keys),
        judge=lambda p: pytest.fail("loading never judges"),
        convert=lambda state_dict, load: ModelPatchRaw({}),
    )


def test_a_base_no_family_records_is_refused(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(lora_families, "LORA_FAMILIES", (_family("Older", "block", BaseModelType.Flux),))

    with pytest.raises(ValueError, match="Unsupported LoRA base model"):
        _load(tmp_path, {"block.lora_A.weight": torch.zeros(1, 1)}, monkeypatch, BaseModelType.Wan)


@pytest.fixture
def lora_loader(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[LoRALoader]:
    """A `LoRALoader` on the CPU whose models directory is `tmp_path`."""
    monkeypatch.setattr(get_config(), "device", "cpu")
    logger = InvokeAILogger.get_logger("test")
    cache = ModelCache(
        execution_device_working_mem_gb=0.0,
        enable_partial_loading=False,
        keep_ram_copy_of_weights=True,
        execution_device="cpu",
        max_ram_cache_size_gb=0.01,
        max_vram_cache_size_gb=0.0,
        logger=logger,
        shared_cpu_weights=None,
    )
    try:
        yield LoRALoader(InvokeAIAppConfig(models_dir=tmp_path, use_memory_db=True), logger, cache)
    finally:
        cache.shutdown()


@pytest.mark.parametrize(
    ("with_safetensors", "expected_base", "expected_block"),
    [(True, B.StableDiffusion1, 1), (False, B.StableDiffusion2, 2)],
    ids=["safetensors-wins", "bin-only"],
)
def test_diffusers_folder_identification_and_loading_use_the_same_weights(
    tmp_path: Path,
    lora_loader: LoRALoader,
    with_safetensors: bool,
    expected_base: BaseModelType,
    expected_block: int,
) -> None:
    def layer_name(block: int) -> str:
        return f"lora_unet_down_blocks_{block}_attentions_0_transformer_blocks_0_attn2_to_k"

    def weights(block: int, width: int) -> dict[str, torch.Tensor]:
        layer = layer_name(block)
        return {f"{layer}.lora_down.weight": torch.ones(1, width), f"{layer}.lora_up.weight": torch.ones(2, 1)}

    folder = tmp_path / "lora"
    folder.mkdir()
    torch.save(weights(2, 1024), folder / "pytorch_lora_weights.bin")
    if with_safetensors:
        save_file(weights(1, 768), folder / "pytorch_lora_weights.safetensors")

    config = ModelConfigFactory.from_model_on_disk(folder, allow_unknown=False).config
    assert config is not None
    assert config.base is expected_base
    assert config.format is ModelFormat.Diffusers

    with lora_loader.load_model(config) as model:
        assert isinstance(model, ModelPatchRaw)
        assert set(model.layers) == {layer_name(expected_block)}


def _peft_pairs(prefix: str, layers: dict[str, tuple[int, int]]) -> dict[str, torch.Tensor]:
    """Rank-1 `lora_A`/`lora_B` pairs for `{layer: (out_features, in_features)}`, as diffusers saves them."""
    weights: dict[str, torch.Tensor] = {}
    for layer, (out_features, in_features) in layers.items():
        weights[f"{prefix}{layer}.lora_A.weight"] = torch.ones(1, in_features)
        weights[f"{prefix}{layer}.lora_B.weight"] = torch.ones(out_features, 1)
    return weights


# FLUX.1's diffusers transformer keeps q, k and v apart; the BFL model the LoRA patches fuses them.
_FLUX1_FOLDER = _peft_pairs(
    "transformer.",
    {
        **{f"single_transformer_blocks.0.attn.{name}": (3072, 3072) for name in ("to_q", "to_k", "to_v")},
        **{f"transformer_blocks.0.attn.{name}": (3072, 3072) for name in ("add_q_proj", "add_k_proj", "add_v_proj")},
    },
)
# Klein 4B's widths. FLUX.2 runs on the diffusers transformer, so its layers keep their names.
_FLUX2_KLEIN_FOLDER = _peft_pairs(
    "transformer.",
    {
        "single_transformer_blocks.0.attn.to_qkv_mlp_proj": (27648, 3072),
        "transformer_blocks.0.ff.linear_in": (18432, 3072),
        "context_embedder": (3072, 7680),
    },
)


@pytest.mark.parametrize(
    ("weights", "expected_base", "expected_layers"),
    [
        (
            _FLUX1_FOLDER,
            B.Flux,
            {"lora_transformer-single_blocks.0.linear1", "lora_transformer-double_blocks.0.txt_attn.qkv"},
        ),
        (
            _FLUX2_KLEIN_FOLDER,
            B.Flux2,
            {
                "lora_transformer-single_transformer_blocks.0.attn.to_qkv_mlp_proj",
                "lora_transformer-transformer_blocks.0.ff.linear_in",
                "lora_transformer-context_embedder",
            },
        ),
    ],
    ids=["flux1", "flux2-klein"],
)
def test_a_flux_diffusers_folder_loads_under_the_base_it_is_identified_as(
    tmp_path: Path,
    lora_loader: LoRALoader,
    weights: dict[str, torch.Tensor],
    expected_base: BaseModelType,
    expected_layers: set[str],
) -> None:
    folder = tmp_path / "lora"
    folder.mkdir()
    save_file(weights, folder / "pytorch_lora_weights.safetensors")

    config = ModelConfigFactory.from_model_on_disk(folder, allow_unknown=False).config
    assert config is not None
    assert (config.type, config.base, config.format) == (ModelType.LoRA, expected_base, ModelFormat.Diffusers)

    with lora_loader.load_model(config) as model:
        assert isinstance(model, ModelPatchRaw)
        assert set(model.layers) == expected_layers
