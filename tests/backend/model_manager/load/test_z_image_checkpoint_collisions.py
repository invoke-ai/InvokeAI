"""Z-Image quantized-copy preflight rejects ambiguous transformer key aliases."""

from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from invokeai.backend.model_manager.configs.main import Main_Checkpoint_ZImage_Config
from invokeai.backend.model_manager.load import quantized_copy
from invokeai.backend.model_manager.load.model_loaders import z_image
from invokeai.backend.model_manager.taxonomy import ZImageVariantType


class _TinyZImageTransformer(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = torch.nn.ModuleList([torch.nn.Module()])
        self.layers[0].attention = torch.nn.Module()
        self.layers[0].attention.to_q = torch.nn.Linear(256, 128, bias=False)


def _meta_model() -> torch.nn.Module:
    with torch.device("meta"):
        return _TinyZImageTransformer()


@pytest.mark.parametrize(
    "collision",
    [
        "bare-alias",
        "alternate-wrapper",
        "nested-weight",
        "nested-sidechannel",
        "attention-out",
        "x-embedder",
        "fused-qkv",
        "fused-qkv-scale",
    ],
)
def test_collisions_are_reported_and_export_writes_no_stage(monkeypatch, tmp_path, collision: str) -> None:
    monkeypatch.setattr(z_image, "_build_z_image_transformer", _meta_model)
    source_path = tmp_path / f"z_image_{collision}.safetensors"
    bare_key = "layers.0.attention.to_q.weight"
    if collision in ("bare-alias", "alternate-wrapper"):
        alias_prefix = "" if collision == "bare-alias" else "diffusion_model."
        alias_key = f"{alias_prefix}{bare_key}"
        entries = [
            (f"model.diffusion_model.{bare_key}", torch.ones((128, 256), dtype=torch.bfloat16)),
            (alias_key, torch.full((128, 256), 3, dtype=torch.float8_e4m3fn)),
            (f"{alias_prefix}{bare_key.removesuffix('.weight')}.weight_scale", torch.tensor(0.5)),
        ]
        expected_keys = (entries[0][0], entries[1][0])
        match = "both normalize to"
    elif collision == "nested-weight":
        nested_prefix = "diffusion_model.model.diffusion_model."
        nested_key = f"{nested_prefix}{bare_key}"
        entries = [
            (bare_key, torch.ones((128, 256), dtype=torch.bfloat16)),
            (nested_key, torch.full((128, 256), 3, dtype=torch.float16)),
        ]
        expected_keys = (nested_key,)
        match = "nested ComfyUI wrappers"
    elif collision == "nested-sidechannel":
        nested_prefix = "model.diffusion_model.diffusion_model.model.diffusion_model."
        bare_layer = bare_key.removesuffix(".weight")
        nested_scale_key = f"{nested_prefix}{bare_layer}.weight_scale"
        entries = [
            (bare_key, torch.ones((128, 256), dtype=torch.float8_e4m3fn)),
            (f"{bare_layer}.weight_scale", torch.tensor(0.5)),
            (nested_scale_key, torch.tensor(0.75)),
        ]
        expected_keys = (nested_scale_key,)
        match = "nested ComfyUI wrappers"
    else:
        entries = [("x_embedder.weight", torch.ones((4, 4), dtype=torch.bfloat16))]
        match = "both map to"
        match collision:
            case "attention-out":
                entries.extend(
                    [
                        ("layers.0.attention.out.weight", torch.ones((2, 2), dtype=torch.bfloat16)),
                        ("layers.0.attention.to_out.0.weight", torch.ones((2, 2), dtype=torch.bfloat16)),
                    ]
                )
                expected_keys = (entries[1][0], entries[2][0])
            case "x-embedder":
                entries.append(("all_x_embedder.2-1.weight", torch.ones((4, 4), dtype=torch.bfloat16)))
                expected_keys = (entries[0][0], entries[1][0])
            case "fused-qkv":
                entries.extend(
                    [
                        ("layers.0.attention.qkv.weight", torch.ones((3, 256), dtype=torch.bfloat16)),
                        ("layers.0.attention.to_q.weight", torch.ones((1, 256), dtype=torch.bfloat16)),
                    ]
                )
                expected_keys = (entries[1][0], entries[2][0])
            case "fused-qkv-scale":
                entries.extend(
                    [
                        ("layers.0.attention.qkv.weight_scale", torch.ones((3, 1))),
                        ("layers.0.attention.to_q.weight_scale", torch.ones((1, 1))),
                    ]
                )
                expected_keys = (entries[1][0], entries[2][0])
            case _:
                raise AssertionError(collision)
    save_file(dict(entries), source_path)
    config = Main_Checkpoint_ZImage_Config.model_construct(path=str(source_path), variant=ZImageVariantType.Turbo)

    options = quantized_copy.quantized_copy_options(config, source_path, execution_device=torch.device("cpu"))
    assert set(options) == {"fp8_scaled", "int8", "nvfp4"}
    for reason in options.values():
        assert reason is not None
        assert match in reason
        assert all(key in reason for key in expected_keys)

    stage_path = tmp_path / "staged_z_image.safetensors"
    ram_cache = SimpleNamespace(
        execution_device=torch.device("cpu"),
        memory_manager=SimpleNamespace(
            host_admission_applies=lambda: False,
            admit_construction=lambda *_args, **_kwargs: None,
        ),
    )
    with pytest.raises(ValueError, match=match):
        quantized_copy.write_quantized_copy(
            config,
            source_path,
            stage_path,
            "fp8_scaled",
            ram_cache=ram_cache,
            check_cancelled=lambda: None,
            report_progress=lambda _progress: None,
        )

    assert not stage_path.exists()
