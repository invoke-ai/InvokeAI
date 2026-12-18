"""`moss_image_edit_lora`: the size a reference is encoded at, as ai-toolkit trains it, and the edit it hands on."""

from types import SimpleNamespace

import pytest
import torch

from invokeai.app.invocations.fields import ImageField
from invokeai.app.invocations.model import ModelIdentifierField, VAEField
from invokeai.app.invocations.moss_image import moss_image_edit_lora as node_module
from invokeai.app.invocations.moss_image.moss_image_edit_lora import MossImageEditLoRAInvocation, fit_reference
from invokeai.backend.model_manager.taxonomy import BaseModelType, ModelType, SubModelType


@pytest.mark.parametrize(
    ("size", "expected"),
    [
        # Under 1 MP: kept, snapped to the 16 px grid.
        ((100, 70), (96, 64)),
        ((512, 768), (512, 768)),
        # 2000x1500 is 3 MP: scaled to sqrt(1 MP * 4/3) = 1182.4 x 886.8, snapped to 1184 x 880.
        ((2000, 1500), (1184, 880)),
        # Never below one grid cell.
        ((4, 4), (16, 16)),
    ],
)
def test_a_reference_is_fitted_to_one_megapixel_on_the_16px_grid(
    size: tuple[int, int], expected: tuple[int, int]
) -> None:
    fitted = fit_reference(torch.rand(1, 3, *size))

    assert tuple(fitted.shape) == (1, 3, *expected)


def _identifier(key: str, model_type: ModelType, submodel: SubModelType | None = None) -> ModelIdentifierField:
    return ModelIdentifierField(
        key=key, hash=key, name=key, base=BaseModelType.MossImage, type=model_type, submodel_type=submodel
    )


def _invocation(**overrides) -> MossImageEditLoRAInvocation:
    fields = {
        "lora": _identifier("edit", ModelType.LoRA),
        "reference_images": [ImageField(image_name="depth"), ImageField(image_name="pose")],
        "vae": VAEField(vae=_identifier("vae", ModelType.VAE, SubModelType.VAE)),
        "weight": 0.7,
        "begin_step_percent": 0.1,
        "end_step_percent": 0.6,
        "reference_kv_cache": False,
    }
    fields.update(overrides)
    return MossImageEditLoRAInvocation(**fields)


def _encode(monkeypatch: pytest.MonkeyPatch, invocation: MossImageEditLoRAInvocation, images: dict):
    """Run the node on `images`, returning its edit and the pixels it VAE-encoded."""
    encoded: list[torch.Tensor] = []

    def vae_encode(*, image_tensor: torch.Tensor, **_kwargs) -> torch.Tensor:
        encoded.append(image_tensor)
        return torch.zeros(1, 32, image_tensor.shape[2] // 8, image_tensor.shape[3] // 8)

    monkeypatch.setattr(node_module.Flux2VaeEncodeInvocation, "vae_encode", staticmethod(vae_encode))
    saved: list[torch.Tensor] = []
    context = SimpleNamespace(
        models=SimpleNamespace(
            exists=lambda key: True,
            get_config=lambda key: SimpleNamespace(type=ModelType.LoRA, base=BaseModelType.MossImage, name=key),
            load=lambda identifier: SimpleNamespace(),
        ),
        images=SimpleNamespace(get_pil=images.__getitem__),
        tensors=SimpleNamespace(save=lambda tensor: saved.append(tensor) or f"latents-{len(saved)}"),
        util=SimpleNamespace(signal_progress=lambda _message: None),
        config=SimpleNamespace(get=lambda: SimpleNamespace(force_tiled_decode=False)),
    )
    return invocation.invoke(context).edit_lora, encoded  # type: ignore[arg-type]


def test_each_reference_is_encoded_in_order_as_minus_one_to_one_pixels(monkeypatch: pytest.MonkeyPatch) -> None:
    from PIL import Image

    images = {"depth": Image.new("RGB", (48, 32), (255, 255, 255)), "pose": Image.new("RGB", (32, 64), (0, 0, 0))}

    edit, encoded = _encode(monkeypatch, _invocation(), images)

    assert [tuple(t.shape) for t in encoded] == [(1, 3, 32, 48), (1, 3, 64, 32)]
    assert encoded[0].min() == encoded[0].max() == 1.0 and encoded[1].max() == -1.0
    assert [field.latents_name for field in edit.reference_latents] == ["latents-1", "latents-2"]
    assert (edit.weight, edit.begin_step_percent, edit.end_step_percent) == (0.7, 0.1, 0.6)
    assert edit.reference_kv_cache is False


def test_a_set_size_stretches_every_reference_to_it(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fitting alone would encode the 2000x500 reference at 2000x496 and keep the other's aspect."""
    from PIL import Image

    images = {"depth": Image.new("RGB", (2000, 500)), "pose": Image.new("RGB", (32, 64))}

    _, encoded = _encode(monkeypatch, _invocation(width=1536, height=640), images)

    assert [tuple(t.shape) for t in encoded] == [(1, 3, 640, 1536), (1, 3, 640, 1536)]


@pytest.mark.parametrize("size", [{"width": 512}, {"height": 512}])
def test_a_size_with_only_one_side_is_refused(size: dict[str, int]) -> None:
    with pytest.raises(ValueError, match="Set both width and height"):
        _invocation(**size).invoke(SimpleNamespace())  # type: ignore[arg-type]


def test_an_empty_interval_is_refused() -> None:
    with pytest.raises(ValueError, match="begin_step_percent must be less than end_step_percent"):
        _invocation(begin_step_percent=0.5, end_step_percent=0.5).invoke(SimpleNamespace())  # type: ignore[arg-type]
