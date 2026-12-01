"""Guards for Z-Image's FP8-storage wiring in the single-file loader.

`_load_from_singlefile` is the only place Z-Image checkpoints reach the layerwise cast, and nothing
else in the suite observes it: deleting the `_apply_fp8_layerwise_casting` call leaves the whole
`tests/backend/model_manager` suite green, so the toggle can go back to being rendered-and-inert
with CI passing.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import diffusers
import torch

from invokeai.backend.model_manager.configs.main import Main_Checkpoint_ZImage_Config
from invokeai.backend.model_manager.load.model_loaders.z_image import ZImageCheckpointModel
from invokeai.backend.model_manager.taxonomy import SubModelType, ZImageVariantType
from tests.fixtures.safetensors_files import served_checkpoint


class _TinyZImageTransformer(torch.nn.Module):
    def __init__(self, **_kwargs) -> None:
        super().__init__()
        # `x_pad_token` is one of the loader's `valid_exact` keys, so it survives key filtering.
        self.x_pad_token = torch.nn.Parameter(torch.empty(2, 2))


def _prepare_loader(monkeypatch, tmp_path, state_dict: dict[str, torch.Tensor]):
    checkpoint_path = tmp_path / "z_image.safetensors"
    checkpoint_path.touch()
    config = Main_Checkpoint_ZImage_Config.model_construct(
        path=str(checkpoint_path), variant=ZImageVariantType.Turbo, fp8_storage=True
    )

    monkeypatch.setattr(diffusers, "ZImageTransformer2DModel", _TinyZImageTransformer, raising=False)
    monkeypatch.setattr(
        "invokeai.backend.model_manager.load.model_loaders.z_image.load_safetensors_checkpoint",
        served_checkpoint(state_dict),
    )
    monkeypatch.setattr(
        "invokeai.backend.model_manager.load.model_loaders.z_image.TorchDevice.choose_torch_device",
        lambda: torch.device("cpu"),
    )
    monkeypatch.setattr(
        "invokeai.backend.model_manager.load.model_loaders.z_image.TorchDevice.choose_bfloat16_safe_dtype",
        lambda _device: torch.float32,
    )

    loader = object.__new__(ZImageCheckpointModel)
    loader._ram_cache = SimpleNamespace(make_room=MagicMock())
    # The scaled-fp8 path reads the safetensors header (logging if it cannot) and asks the device
    # whether the fp8 matmul is usable, so the stub needs both of those too.
    loader._logger = MagicMock()
    loader._torch_device = torch.device("cpu")
    return loader, config


def test_single_file_loader_applies_fp8_layerwise_casting(monkeypatch, tmp_path) -> None:
    """The `fp8_storage` toggle has to reach the cast for Z-Image checkpoints at all."""
    cast_calls: list[tuple[object, object]] = []

    loader, config = _prepare_loader(monkeypatch, tmp_path, {"x_pad_token": torch.ones(2, 2)})
    loader._apply_fp8_layerwise_casting = lambda model, cfg, submodel: (
        cast_calls.append((cfg, submodel)),
        model,
    )[1]

    model = loader._load_from_singlefile(config)

    assert isinstance(model, _TinyZImageTransformer)
    assert torch.equal(model.x_pad_token, torch.ones(2, 2))
    assert cast_calls == [(config, SubModelType.Transformer)]
