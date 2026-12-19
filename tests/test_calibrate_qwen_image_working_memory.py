"""scripts/calibrate_qwen_image_working_memory.py: the forwards it plans, what it hands the transformer and the estimate
for them, and the point files it writes for the data builder.

The measurement needs a CUDA or ROCm device and runs by hand (see the script's docstring). These cover what decides the
points it writes: which forwards a run measures, that a measured forward is the one its features describe, that the
node's loaders build the real file it measures, and that a run's points replace the legacy `denoise.qwen_image` entry
of their platform when the builder reads them. The plumbing it shares with the other calibration scripts is
`scripts/working_memory/fresh_points.py`'s, tested in `tests/test_fresh_points_working_memory.py`.
"""

import json
import shutil
import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import gguf
import pytest
import torch
from diffusers.models.transformers.transformer_qwenimage import QwenImageTransformer2DModel
from safetensors.torch import save_file

from invokeai.backend.model_manager.load.model_cache.torch_module_autocast.custom_modules.custom_linear import (
    CustomLinear,
)
from invokeai.backend.quantization.gguf.ggml_tensor import GGMLTensor
from invokeai.backend.qwen_image.denoise_working_memory import QWEN_IMAGE_DENOISE_SPEC
from invokeai.backend.working_memory.coefficients import load_data
from invokeai.backend.working_memory.counters import CounterReading
from invokeai.backend.working_memory.measurement import fresh_window
from scripts.working_memory import fresh_points
from scripts.working_memory.build_shipped import DATA_DIR, main, write_data

SCRIPT = Path(__file__).parents[1] / "scripts" / "calibrate_qwen_image_working_memory.py"
MIB = 2**20


def _load_script():
    spec = spec_from_file_location("calibrate_qwen_image_working_memory", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


script = _load_script()
Point = script.Point

GRID = {
    "sizes": [512, 1024, 1328],
    "non_square": [(768, 1344)],
    "text_tokens": 256,
    "text_sweep": [64, 512],
    "short_text_sizes": [1024],
    "references": [(1024, 1024), (1024, 512)],
    "large_references": [(1536, 1536), (2048, 1024)],
}
TRANSFORMER = script._transformer(2, True)
CPU = torch.device("cpu")


def _features(point):
    return dict(script._estimate(point, TRANSFORMER, CPU, torch.bfloat16).features)


def test_the_fit_grid_runs_squares_other_shapes_the_caption_sweep_and_the_references() -> None:
    points = script.plan("fit", **GRID, extra_blocks=4)

    assert [(p.kind, p.width, p.height, p.text_tokens, p.ref_width, p.blocks) for p in points] == [
        ("fit", 512, 512, 256, 0, 2),
        ("fit", 1024, 1024, 256, 0, 2),
        ("fit", 1328, 1328, 256, 0, 2),
        ("fit", 768, 1344, 256, 0, 2),
        ("fit", 1024, 1024, 64, 0, 2),
        ("fit", 1024, 1024, 512, 0, 2),
        ("fit", 1024, 1024, 256, 1024, 2),
        ("fit", 1024, 1024, 256, 512, 2),
        ("blocks", 1024, 1024, 256, 0, 4),
    ]
    assert [point.fit for point in points] == [True] * 8 + [False]


def test_a_plain_or_reference_forward_fits_the_line_over_every_token() -> None:
    """A 1024px generation with a 512px reference beside it: the noisy and the reference tokens are image tokens, and
    the caption's join them on the one line."""
    point = Point("fit", 1024, 1024, 256, ref_width=512, ref_height=512)
    features = _features(point)
    line = QWEN_IMAGE_DENOISE_SPEC.line(features)

    assert (features["image_tokens"], features["text_tokens"]) == (4096 + 1024, 256)
    assert (line.suffix, line.size, line.fits) == ("denoise_bf16", 4096 + 1024 + 256, True)


def test_the_node_probes_sizes_run_the_tokens_it_measured() -> None:
    """768px with a reference, 1024px with and without, 1328px with and without: the hand-measured probe's 4608, 4096,
    8192, 6889 and 13778 image tokens."""
    points = script.plan("model", model="model.gguf", **GRID)

    assert [script.image_tokens(point) for point in points[:5]] == [4608, 4096, 8192, 6889, 13778]
    assert [point.fit for point in points] == [False] * len(points)
    assert [point.text_tokens for point in points[5:7]] == [64, 512]


def test_the_large_grid_reaches_past_20000_tokens_on_the_line() -> None:
    points = script.plan("large", **GRID)
    lines = [QWEN_IMAGE_DENOISE_SPEC.line(_features(point)) for point in points]

    assert [line.size for line in lines] == [9216 + 9216 + 256, 16384 + 4096 + 256, 16384 + 256]
    assert all(point.fit for point in points) and all(line.fits for line in lines)


def _tiny_state_dict() -> dict[str, torch.Tensor]:
    """The Qwen-Image transformer at one head of 128 and a narrow caption, the smallest the loaders' detection takes."""
    torch.manual_seed(0)
    model = QwenImageTransformer2DModel(
        num_layers=1, num_attention_heads=1, attention_head_dim=128, joint_attention_dim=16
    )
    return {name: tensor.contiguous() for name, tensor in model.state_dict().items()}


def _tiny_file(tmp_path: Path, name: str) -> Path:
    path = tmp_path / name
    state_dict = _tiny_state_dict()
    if path.suffix == ".gguf":
        writer = gguf.GGUFWriter(str(path), "qwen_image")
        for key, tensor in state_dict.items():
            writer.add_tensor(key, tensor.to(torch.float16).numpy())
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
    else:
        save_file(state_dict, str(path))
    return path


@pytest.mark.parametrize("suffix", [".safetensors", ".gguf"])
@pytest.mark.parametrize(
    ("name", "variant", "zero_cond_t"),
    [
        # Only Edit 2511 has zero_cond_t; these files carry no marker, so its name says 2511.
        ("qwen_edit_2511", "edit", True),
        ("qwen_edit", "edit", False),
        ("qwen_image", "generate", False),
    ],
)
def test_a_real_file_is_built_by_the_nodes_loader_with_its_zero_cond_t(
    tmp_path, suffix, name, variant, zero_cond_t
) -> None:
    path = _tiny_file(tmp_path, name + suffix)

    assert script.file_variant(path) == variant
    model = script.load_model(path, variant, fp8_storage=False)
    script.place_on_device(model, CPU)

    assert isinstance(model, QwenImageTransformer2DModel)
    assert model.zero_cond_t is zero_cond_t
    assert model.config.num_attention_heads == 1 and model.config.joint_attention_dim == 16
    # Placed as the model cache places it: the block linears are its custom layers, which dequantize a GGML weight on
    # the fly, and a quantized weight stays a GGMLTensor on the device.
    linear = model.transformer_blocks[0].attn.to_q
    assert isinstance(linear, CustomLinear)
    assert isinstance(linear.weight, GGMLTensor) is (suffix == ".gguf")
    assert script.weight_bytes(model) > 0
    assert len(model.transformer_blocks) == 1


def test_a_masked_point_hands_the_transformer_and_the_estimate_a_mask_and_the_default_none() -> None:
    """The node's encoder drops an all-valid mask, so a point passes none unless `--mask` asks, and its features say
    which, so the two never share a point."""
    model = QwenImageTransformer2DModel(
        num_layers=1, attention_head_dim=8, num_attention_heads=2, joint_attention_dim=8, axes_dims_rope=(2, 4, 2)
    ).eval()
    masks = []
    model.register_forward_pre_hook(
        lambda _, args, kwargs: masks.append(kwargs["encoder_hidden_states_mask"]), with_kwargs=True
    )

    for mask in (False, True):
        point = Point("fit", 64, 64, 7, dtype="float32", mask=mask)
        with torch.no_grad():
            script.forward(point, model, CPU)()
        assert (
            script._estimate(Point("fit", 64, 64, 7, mask=mask), TRANSFORMER, CPU, torch.bfloat16).features[
                "has_attention_mask"
            ]
            is mask
        )

    assert masks[0] is None and masks[1].tolist() == [[1] * 7]
    assert Point("fit", 64, 64, 7).mask is False


def test_the_caption_checks_run_long_captions_with_and_without_a_reference_off_the_line() -> None:
    points = script.plan("captions", **GRID, long_captions=[768, 1536])
    features = [_features(point) for point in points]

    assert [(p.kind, p.width, p.ref_width, p.text_tokens, p.fit) for p in points] == [
        ("caption", px, ref, text, False) for px, ref in script.CAPTION_GRID for text in (768, 1536)
    ]
    assert [f["text_tokens"] for f in features] == [768, 1536] * 3
    assert all(f["text_tokens"] > 512 for f in features)
    # With a real file the same grid runs it, as `model` points.
    assert {p.kind for p in script.plan("captions", **GRID, model="model.gguf")} == {"model"}


@pytest.mark.parametrize(
    "point",
    [
        Point("fit", 64, 64, 7, dtype="float32"),
        Point("fit", 64, 64, 7, dtype="float32", ref_width=32, ref_height=32),
        Point("fit", 64, 48, 7, dtype="float32", ref_width=32, ref_height=32),
    ],
    ids=["plain", "reference", "non-square"],
)
def test_the_measured_operation_runs_the_tokens_its_features_name(point) -> None:
    """The node's inputs: the image's tokens and the reference's, concatenated, and the caption's, which the output
    leaves out: the model returns one row per image token."""
    model = QwenImageTransformer2DModel(
        num_layers=2,
        attention_head_dim=8,
        num_attention_heads=2,
        joint_attention_dim=8,
        axes_dims_rope=(2, 4, 2),
        zero_cond_t=True,
    ).eval()
    tokens = script.image_tokens(point)

    with torch.inference_mode():
        output = script.forward(point, model, CPU)()[0]

    assert output.shape == (1, tokens, 64)
    assert tokens == (16 if point.width == 64 and point.height == 64 else 12) + (4 if point.has_reference else 0)


def _reading(**values) -> CounterReading:
    fields = {
        "reserved": 1000,
        "allocated": 800,
        "peak_reserved": 1000,
        "peak_allocated": 800,
        "num_ooms": 0,
        "num_alloc_retries": 0,
        "driver": 1200,
        "peak_driver": None,
        "paged": 0,
        "device_used": None,
        "method": "windows-d3dkmt",
    }
    return CounterReading(**(fields | values))


SLOPE = 150_000
"""Bytes per attended token the synthetic points below lie on, over a 300 MiB base."""


def _record(point) -> dict:
    """The file record a measuring process on an RTX 4090 prints for `point`, after the JSON round trip from the
    measuring process to the driving one: its demand on the synthetic line."""
    features = _features(point)
    demand = SLOPE * features["tokens"] + 300 * MIB
    window = fresh_window(
        _reading(), _reading(peak_reserved=1000 + demand, driver=1200 + demand), oom=False, spill=False
    )
    common = {
        "estimator": QWEN_IMAGE_DENOISE_SPEC.id,
        "version": QWEN_IMAGE_DENOISE_SPEC.version,
        "platform": {"conv_backend": "cudnn", "allocator": "native", "os": "windows"},
        "features": features,
        "device": "NVIDIA GeForce RTX 4090",
    }
    line = fresh_points.point_line(point, common=common, provenance="test", windows=[window, window], raw={})
    record = fresh_points.file_record(json.loads(json.dumps(line)))
    assert record is not None
    return record


CUDNN_NATIVE = {"conv_backend": "cudnn", "allocator": "native"}
LEGACY_VALUES = {"k_denoise_bf16": 2**18, "b_denoise_bf16": 2**30}
"""The hand-set constants of a `legacy` Qwen-Image denoise entry."""


def _legacy_data_copy(tmp_path: Path) -> Path:
    """The shipped data as it was before the RTX 4090's native-allocator points shipped: that entry hand-set and
    `legacy` again, without its points."""
    data_dir = tmp_path / "data"
    shutil.copytree(DATA_DIR, data_dir)
    data = load_data(data_dir)["denoise.json"]

    def reverted(entry) -> bool:
        return entry.estimator == QWEN_IMAGE_DENOISE_SPEC.id and entry.platform == CUDNN_NATIVE

    entries = [
        entry.model_copy(update={"values": LEGACY_VALUES, "legacy": True}) if reverted(entry) else entry
        for entry in data.coefficients
    ]
    points = [point for point in data.points if not reverted(point)]
    write_data(data_dir / "denoise.json", data.model_copy(update={"coefficients": entries, "points": points}))
    return data_dir


def test_a_runs_points_replace_the_legacy_entry_of_their_platform(tmp_path: Path, capsys) -> None:
    """The default fit grid spans the line, references included, so the builder fits it and the RTX 4090's
    native-allocator entry is legacy no more. Its floors for the platforms it prices unmeasured stay, and so does every
    other entry. The extra-blocks forward joins out of the fit."""
    grid = GRID | {
        "sizes": list(script.DEFAULT_SIZES),
        "non_square": list(script.DEFAULT_NON_SQUARE),
        "short_text_sizes": [1024, 1328],
        "references": list(script.DEFAULT_REFERENCES),
    }
    records = [_record(point) for point in script.plan("fit", **grid, extra_blocks=4)]
    assert [record["in_fit"] for record in records] == [True] * (len(records) - 1) + [False]
    point_file = tmp_path / "qwen_image.jsonl"
    point_file.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
    data_dir = _legacy_data_copy(tmp_path)

    assert main(["--points", str(point_file), "--data-dir", str(data_dir), "--write"]) == 0

    # The extra-blocks forward has the features of the 1024px fit point, of which the builder keeps the larger.
    assert f"{len(records) - 1} fresh-process points from 1 point files" in capsys.readouterr().out

    def entries(directory: Path) -> dict:
        return {
            ",".join(entry.platform.values()): entry
            for entry in load_data(directory)["denoise.json"].coefficients
            if entry.estimator == QWEN_IMAGE_DENOISE_SPEC.id
        }

    fitted, shipped = entries(data_dir), entries(DATA_DIR)
    native, shipped_native = fitted.pop("cudnn,native"), shipped.pop("cudnn,native")
    assert not native.legacy
    # The synthetic line plus the shipped fit's 5%, the base rounded up to a whole MiB.
    assert native.values == {"k_denoise_bf16": SLOPE * 21 // 20, "b_denoise_bf16": 315 * MIB}
    assert native.unmeasured_floor == shipped_native.unmeasured_floor != {}
    assert fitted == shipped


def _main(monkeypatch, *argv: str) -> None:
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), *argv])
    script.main()


def test_a_dry_run_prices_every_planned_point(monkeypatch, capsys) -> None:
    _main(monkeypatch, "--mode", "large", "--dry-run")

    rows = capsys.readouterr().out.splitlines()
    assert rows[-1] == "4 forwards, one process each"
    assert [row.split()[2:4] for row in rows[1:-1]] == [
        ["1536x1536", "256"],
        ["1664x1664", "256"],
        ["2048x2048", "256"],
        ["2048x2048", "256"],
    ]


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["--mode", "model"], "--mode model needs --model"),
        (["--model", "x.gguf"], "--model and --fp8-storage need --mode model or captions"),
        (["--fp8-storage"], "--model and --fp8-storage need --mode model or captions"),
        (["--blocks", "0"], "--blocks: must be positive"),
        (["--extra-blocks", "-1"], "--extra-blocks: must not be negative"),
        (["--text-tokens", "0"], "--text-tokens: must be positive"),
    ],
    ids=["model-without-file", "file-without-model-mode", "fp8-without-model-mode", "no-blocks", "negative", "no-text"],
)
def test_a_run_refuses_what_would_not_measure_what_it_names(argv, message, monkeypatch, capsys, tmp_path) -> None:
    with pytest.raises(SystemExit) as refused:
        _main(monkeypatch, "--dry-run", *argv)

    assert refused.value.code == 2
    assert message in capsys.readouterr().err


def test_a_real_files_fp8_storage_is_refused_for_gguf(monkeypatch, capsys, tmp_path) -> None:
    path = _tiny_file(tmp_path, "qwen_edit.gguf")

    with pytest.raises(SystemExit) as refused:
        _main(monkeypatch, "--mode", "model", "--model", str(path), "--fp8-storage", "--dry-run")

    assert refused.value.code == 2
    assert "--fp8-storage applies to safetensors" in capsys.readouterr().err
