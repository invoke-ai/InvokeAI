"""The SD and ControlNet single-file loaders hand diffusers a bundled config only for types that have one.

diffusers is the external boundary, so `from_single_file` is replaced by a fake that records its kwargs and, while it
runs, checks the staged config folder is there.
"""

from pathlib import Path

import torch
from diffusers import ControlNetModel
from diffusers.pipelines.stable_diffusion.pipeline_stable_diffusion import StableDiffusionPipeline

from invokeai.backend.model_manager.configs.controlnet import ControlNet_Checkpoint_SD1_Config
from invokeai.backend.model_manager.configs.main import Main_Checkpoint_SD1_Config
from invokeai.backend.model_manager.load.model_loaders.controlnet import ControlNetLoader
from invokeai.backend.model_manager.load.model_loaders.stable_diffusion import StableDiffusionDiffusersModel
from invokeai.backend.model_manager.taxonomy import ModelVariantType
from invokeai.backend.stable_diffusion import bundled_diffusers_configs
from tests.backend.model_manager.load.state_dicts.utils import (
    write_header_only_safetensors,
    write_sd1_checkpoint_header,
)


def _fake_from_single_file(monkeypatch, cls, staged_file: str) -> dict:
    """Replace `cls.from_single_file`; the returned dict gets the call's kwargs and whether `staged_file` existed."""
    seen: dict = {}

    def fake(path, **kwargs):
        seen.update(kwargs)
        config = kwargs.get("config")
        seen["staged_file_existed"] = config is not None and (Path(config) / staged_file).is_file()
        return torch.nn.Linear(1, 1)

    monkeypatch.setattr(cls, "from_single_file", fake)
    return seen


def _loader(cls):
    loader = object.__new__(cls)
    loader._torch_dtype = torch.float32
    loader._should_use_fp8 = lambda *_a: False
    return loader


def _sd1_config(path: Path) -> Main_Checkpoint_SD1_Config:
    return Main_Checkpoint_SD1_Config.model_construct(
        key="k", name="n", path=str(path), variant=ModelVariantType.Normal
    )


def _controlnet_config(path: Path) -> ControlNet_Checkpoint_SD1_Config:
    return ControlNet_Checkpoint_SD1_Config.model_construct(key="k", name="n", path=str(path))


def test_sd_loader_passes_the_bundled_config_and_stays_offline(monkeypatch, tmp_path):
    seen = _fake_from_single_file(monkeypatch, StableDiffusionPipeline, "model_index.json")
    _loader(StableDiffusionDiffusersModel)._load_model(
        _sd1_config(write_sd1_checkpoint_header(tmp_path / "m.safetensors"))
    )
    assert seen["staged_file_existed"]
    assert seen["local_files_only"] is True


def test_sd_loader_keeps_diffusers_default_lookup_for_an_unbundled_type(monkeypatch, tmp_path):
    seen = _fake_from_single_file(monkeypatch, StableDiffusionPipeline, "model_index.json")
    # Playground v2.5 is an SDXL checkpoint with `edm_mean`; its license keeps it out of the bundle.
    header = {
        "conditioner.embedders.1.model.transformer.resblocks.9.mlp.c_proj.bias": ([4], "F16"),
        "edm_mean": ([4], "F32"),
    }
    path = write_header_only_safetensors(tmp_path / "m.safetensors", header)
    _loader(StableDiffusionDiffusersModel)._load_model(_sd1_config(path))
    assert seen["torch_dtype"] == torch.float32  # the fake was reached
    assert "config" not in seen
    assert "local_files_only" not in seen


def test_controlnet_loader_passes_the_bundled_config_and_stays_offline(monkeypatch, tmp_path):
    seen = _fake_from_single_file(monkeypatch, ControlNetModel, "config.json")
    path = write_header_only_safetensors(
        tmp_path / "c.safetensors", {"control_model.time_embed.0.weight": ([4], "F16")}
    )
    _loader(ControlNetLoader)._load_model(_controlnet_config(path))
    assert seen["staged_file_existed"]
    assert seen["local_files_only"] is True


def test_controlnet_loader_keeps_diffusers_default_lookup_for_an_unbundled_type(monkeypatch, tmp_path):
    seen = _fake_from_single_file(monkeypatch, ControlNetModel, "config.json")
    # Every ControlNet type diffusers detects is bundled, so drop one from the mapping to reach the other branch.
    monkeypatch.delitem(bundled_diffusers_configs._BUNDLED_FOLDERS, "controlnet")
    path = write_header_only_safetensors(
        tmp_path / "c.safetensors", {"control_model.time_embed.0.weight": ([4], "F16")}
    )
    _loader(ControlNetLoader)._load_model(_controlnet_config(path))
    assert seen["torch_dtype"] == torch.float32  # the fake was reached
    assert "config" not in seen
    assert "local_files_only" not in seen
