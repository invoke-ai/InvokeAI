"""Boundary tests for the MiniMax H3 diffusers loader's components-only guards.

A slim ("components-only") install carries tokenizer/processor/VAEs plus bare config JSONs, but no
transformer or text-encoder weights - those come from single-file installs selected in the model
loader node. Requesting the missing submodels must fail with an actionable message instead of a
cryptic missing-shard error from inside diffusers/transformers.
"""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from invokeai.backend.model_manager.configs.main import Main_Diffusers_MiniMaxH3_Config
from invokeai.backend.model_manager.load.model_loaders.minimax_h3 import MiniMaxH3DiffusersModel
from invokeai.backend.model_manager.taxonomy import SubModelType


@pytest.fixture
def slim_model_dir(tmp_path: Path) -> Path:
    (tmp_path / "transformer").mkdir()
    (tmp_path / "transformer" / "config.json").write_text("{}")
    # No text_encoder directory at all - the slim source does not download one.
    return tmp_path


@pytest.fixture
def loader(monkeypatch) -> MiniMaxH3DiffusersModel:
    monkeypatch.setattr(
        "invokeai.backend.model_manager.load.model_loaders.minimax_h3.TorchDevice.choose_torch_device",
        lambda: torch.device("cpu"),
    )
    monkeypatch.setattr(
        "invokeai.backend.model_manager.load.model_loaders.minimax_h3.TorchDevice.choose_bfloat16_safe_dtype",
        lambda _device: torch.float32,
    )
    return object.__new__(MiniMaxH3DiffusersModel)


@pytest.mark.parametrize("submodel_type", [SubModelType.Transformer, SubModelType.TextEncoder])
def test_components_only_install_raises_actionable_error(
    loader: MiniMaxH3DiffusersModel, slim_model_dir: Path, submodel_type: SubModelType
) -> None:
    config = Main_Diffusers_MiniMaxH3_Config.model_construct(path=str(slim_model_dir), components_only=True)

    with pytest.raises(ValueError, match="components-only"):
        loader._load_model(config, submodel_type)


def test_transformer_with_weight_shards_passes_guard(
    loader: MiniMaxH3DiffusersModel, slim_model_dir: Path, monkeypatch
) -> None:
    (slim_model_dir / "transformer" / "diffusion_pytorch_model-00001-of-00002.safetensors").write_bytes(b"")

    import invokeai.backend.minimax_h3 as minimax_h3_module

    sentinel = object()
    monkeypatch.setattr(
        minimax_h3_module.MiniMaxH3Transformer3DModel,
        "from_pretrained",
        classmethod(lambda _cls, *_args, **_kwargs: sentinel),
    )

    config = Main_Diffusers_MiniMaxH3_Config.model_construct(path=str(slim_model_dir))
    assert loader._load_model(config, SubModelType.Transformer) is sentinel


@pytest.mark.parametrize("fits", [True, False], ids=["exact-fit", "one-byte-short"])
@pytest.mark.parametrize(
    "submodel_type", [SubModelType.Tokenizer, SubModelType.Processor], ids=["tokenizer", "processor"]
)
def test_processor_cold_load_is_admitted_before_parsing(
    fits: bool, submodel_type: SubModelType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from transformers import AutoProcessor, AutoTokenizer, Qwen2Tokenizer, Qwen2VLImageProcessor, Qwen3VLProcessor
    from transformers.models.qwen3_vl.video_processing_qwen3_vl import Qwen3VLVideoProcessor

    from invokeai.backend.model_manager.load.model_util import (
        QWEN3VL_PROCESSOR_PARSE_OVERLAP_COPIES,
        TOKENIZER_RUNTIME_OVERHEAD_BYTES,
        calc_tokenizer_host_bytes_needed_by_fs,
        calc_tokenizer_size_by_fs,
    )

    model_path = tmp_path / "minimax-h3"
    processor_path = model_path / SubModelType.Processor.value
    processor_path.mkdir(parents=True)
    tokenizer = Qwen2Tokenizer(vocab={"<|endoftext|>": 0, "a": 1})
    processor = Qwen3VLProcessor(
        image_processor=Qwen2VLImageProcessor(patch_size=16, merge_size=2, temporal_patch_size=2),
        tokenizer=tokenizer,
        video_processor=Qwen3VLVideoProcessor(),
    )
    processor.save_pretrained(processor_path)
    tokenizer_path = model_path / SubModelType.Tokenizer.value
    tokenizer_path.mkdir(parents=True)
    tokenizer.save_pretrained(tokenizer_path)

    config = Main_Diffusers_MiniMaxH3_Config.model_construct(path=str(model_path), name="minimax-h3", key="minimax-h3")
    is_processor = submodel_type is SubModelType.Processor
    expected_disk_bytes = calc_tokenizer_size_by_fs(
        model_path,
        submodel_type.value,
        include_processor_config=is_processor,
        model_type="qwen3_vl" if is_processor else None,
    )
    expected_host_bytes = calc_tokenizer_host_bytes_needed_by_fs(
        model_path,
        submodel_type.value,
        runtime_overhead_bytes=TOKENIZER_RUNTIME_OVERHEAD_BYTES,
        include_chat_template_json=is_processor,
        chat_template_json_parse_overlap_copies=(QWEN3VL_PROCESSOR_PARSE_OVERLAP_COPIES if is_processor else 0),
        include_processor_config=is_processor,
        processor_config_parse_overlap_copies=QWEN3VL_PROCESSOR_PARSE_OVERLAP_COPIES,
        model_type="qwen3_vl" if is_processor else None,
        allow_inline_vocabulary=True,
        allow_external_vocabulary_symlinks=True,
        require_inspectable_files=True,
    )
    assert expected_disk_bytes > 0
    assert expected_host_bytes > TOKENIZER_RUNTIME_OVERHEAD_BYTES

    loader = object.__new__(MiniMaxH3DiffusersModel)
    loader._app_config = SimpleNamespace(log_memory_usage=False)
    loader._logger = MagicMock()
    loader.config_check = None
    loader._torch_dtype = torch.float32
    loader._get_model_path = lambda model_config: Path(model_config.path)
    loader._get_execution_device = lambda *_args: torch.device("cpu")

    parser_type = AutoProcessor if is_processor else AutoTokenizer
    real_from_pretrained = parser_type.from_pretrained
    parser = MagicMock(wraps=real_from_pretrained)
    monkeypatch.setattr(parser_type, "from_pretrained", parser)
    available = expected_host_bytes if fits else expected_host_bytes - 1
    loader._ram_cache = SimpleNamespace(
        get_with_first_use_claim=MagicMock(side_effect=[IndexError, IndexError, (object(), None)]),
        shared_cpu_weights=None,
        execution_device=torch.device("cpu"),
        host_admission_applies=lambda: True,
        make_room=MagicMock(
            side_effect=lambda _size, *, host_bytes_needed: SimpleNamespace(
                ram_headroom_satisfied=host_bytes_needed <= available
            )
        ),
        put=MagicMock(return_value=None),
    )

    if fits:
        loader._load_and_cache(config, submodel_type)
        expected_type = Qwen3VLProcessor if is_processor else type(tokenizer)
        assert isinstance(loader._ram_cache.put.call_args.kwargs["model"], expected_type)
        parser.assert_called_once_with(model_path / submodel_type.value, local_files_only=True)
    else:
        with pytest.raises(torch.OutOfMemoryError, match="host memory"):
            loader._load_and_cache(config, submodel_type)
        parser.assert_not_called()
        loader._ram_cache.put.assert_not_called()

    loader._ram_cache.make_room.assert_called_once_with(expected_disk_bytes, host_bytes_needed=expected_host_bytes)
